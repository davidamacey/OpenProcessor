//! Models that are not loaded when they are asked for.

use std::sync::Arc;
use std::time::{Duration, Instant};

use frame_engine::proto::{ModelConfig, ModelStatistics};
use frame_engine::repository::{IndexEntry, ModelRepository, RepositoryError};
use frame_engine::wire::contract::TensorModel;
use op_vision_proto::v1beta1::{
    self as pb, AnalyzeRequest, DetectRequest, DetectSpec, FacesSpec, Task, TaskState,
};

use crate::door_host::within;
use crate::host::{DETECTOR, Engine, LINES, PHOTO, Setup, app, bytes, refusal};

const SLOW: &str = "scrfd_10g_bnkps_uint8";
const TOO_BIG: &str = "pe_image_encoder";

/// The repository with one model that never finishes loading and one the card has no room for.
struct Stubborn(Arc<dyn ModelRepository>);

#[tonic::async_trait]
impl ModelRepository for Stubborn {
    async fn index(&self, ready_only: bool) -> Result<Vec<IndexEntry>, RepositoryError> {
        self.0.index(ready_only).await
    }

    async fn load(&self, name: &str) -> Result<(), RepositoryError> {
        match name {
            SLOW | LINES => std::future::pending().await,
            TOO_BIG => Err(RepositoryError::OverBudget(format!("{name}: no room"))),
            _ => self.0.load(name).await,
        }
    }

    async fn unload(&self, name: &str) -> Result<(), RepositoryError> {
        self.0.unload(name).await
    }

    async fn config(&self, name: &str, version: &str) -> Result<ModelConfig, RepositoryError> {
        self.0.config(name, version).await
    }

    async fn statistics(&self, name: &str) -> Result<Vec<ModelStatistics>, RepositoryError> {
        self.0.statistics(name).await
    }

    async fn tensor_model(&self, name: &str) -> Result<Option<Arc<TensorModel>>, RepositoryError> {
        self.0.tensor_model(name).await
    }

    fn is_ready(&self, name: &str) -> bool {
        self.0.is_ready(name)
    }
}

pub async fn stubborn() -> Engine {
    Engine::with(Setup {
        repository: Some(|inner| Arc::new(Stubborn(inner))),
        ..Setup::default()
    })
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls_that_ask_for_the_same_model_at_once_all_get_it() {
    let engine = Engine::start().await;
    let ask = || async {
        engine
            .detect(DetectRequest {
                image: Some(bytes(PHOTO)),
                ..DetectRequest::default()
            })
            .await
    };
    let (one, two) = tokio::join!(ask(), ask());
    assert_eq!(one.expect("an answer"), two.expect("an answer"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_load_that_takes_too_long_is_told_with_a_hint_before_the_deadline() {
    let engine = stubborn().await;
    let mut client = engine.client().await;
    let mut request = app(pb::FacesRequest {
        image: Some(bytes(PHOTO)),
        ..pb::FacesRequest::default()
    });
    request.set_timeout(Duration::from_secs(1));
    let sent = Instant::now();
    let status = client.faces(request).await.expect_err("it loads");
    let (reason, _, retry) = refusal(&status);
    assert_eq!(reason, "MODEL_LOADING");
    assert!(retry.is_some_and(|wait| !wait.is_zero()), "{retry:?}");
    assert!(sent.elapsed() >= Duration::from_millis(800));
    assert_eq!(engine.held(), (0, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_that_waits_for_its_model_leaves_the_engine_to_the_others() {
    let engine = Engine::with(Setup {
        repository: Some(|inner| Arc::new(Stubborn(inner))),
        max_in_flight: 1,
        ..Setup::default()
    })
    .await;
    let waiting = tokio::spawn({
        let mut client = engine.client().await;
        let request = app(pb::FacesRequest {
            image: Some(bytes(PHOTO)),
            ..pb::FacesRequest::default()
        });
        async move { client.faces(request).await }
    });
    // the app's own count says that the call has come in
    assert!(within(Duration::from_secs(5), || engine.held().1 == 1).await);
    let other = engine
        .detect(DetectRequest {
            image: Some(bytes(PHOTO)),
            ..DetectRequest::default()
        })
        .await;
    assert!(other.is_ok(), "{other:?}");
    assert!(!waiting.is_finished());
    waiting.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_model_the_card_has_no_room_for_costs_its_own_task_alone() {
    let engine = stubborn().await;
    let answer = engine
        .analyze(AnalyzeRequest {
            image: Some(bytes(PHOTO)),
            detect: Some(DetectSpec::default()),
            embed_image: Some(pb::EmbedImageSpec::default()),
            ..AnalyzeRequest::default()
        })
        .await
        .expect("an answer");
    assert_eq!(
        answer.detect.expect("boxes").model.expect("a model").name,
        DETECTOR
    );
    let vector = &answer.outcomes[1];
    assert_eq!(
        (vector.task(), vector.state()),
        (Task::EmbedImage, TaskState::Failed)
    );
    assert_eq!(vector.reason, "MEMORY_BUDGET");
    assert!(vector.retry_delay.is_some());
    assert_eq!(engine.pipeline.last().plan.branches, ["detect"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_model_that_loads_for_ever_leaves_the_other_tasks_their_time() {
    let engine = stubborn().await;
    let mut client = engine.client().await;
    let mut request = app(AnalyzeRequest {
        image: Some(bytes(PHOTO)),
        detect: Some(DetectSpec::default()),
        faces: Some(FacesSpec::default()),
        ..AnalyzeRequest::default()
    });
    request.set_timeout(Duration::from_secs(30));
    let sent = Instant::now();
    let answer = client.analyze(request).await.expect("boxes").into_inner();
    let took = sent.elapsed();
    assert!(
        took >= Duration::from_secs(9) && took < Duration::from_secs(20),
        "{took:?}"
    );
    let states: Vec<_> = answer
        .outcomes
        .iter()
        .map(|o| (o.state(), &*o.reason))
        .collect();
    assert_eq!(
        states,
        [(TaskState::Ok, ""), (TaskState::Failed, "MODEL_LOADING")]
    );
}

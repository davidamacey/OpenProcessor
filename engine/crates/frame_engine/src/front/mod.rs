//! The KServe v2 gRPC front of protocol version 1 (`frame_engine/front.py`), on tonic.
//!
//! It answers the five calls the API's KServe v2 client makes: `ModelInfer` (unary, one image) and
//! `ServerLive`, `ServerReady`, `ModelReady` and `ModelMetadata` for the model `frame_engine`;
//! every other call is `UNIMPLEMENTED` (`build.rs` leaves the rest out of the router). Beside it the
//! same ports serve the task layer of the shared engine, `op.vision.v1beta1` ([`vision`]), over the same
//! pipeline and cap.
//!
//! The statuses and the order of the checks are the Python front's, which the API's retry policy
//! (`src/clients/frame_engine.py`) is written against: an unknown model is `NOT_FOUND`; a
//! malformed request or plan `INVALID_ARGUMENT` (the plan fault's name first); an engine that is
//! not ready or is draining `UNAVAILABLE`; more photos than `OP_FRAME_ENGINE_MAX_IN_FLIGHT`
//! `RESOURCE_EXHAUSTED`. A failure inside the photo is `RESOURCE_EXHAUSTED` (an overload),
//! `UNAVAILABLE` (the model server, or a lost CUDA context) or `INTERNAL` whose details start
//! with the engine's error prefix (an `INTERNAL` without it was made by the transport, and the API
//! sends that one again). A photo still running at the request deadline is `DEADLINE_EXCEEDED`,
//! logged and counted with the stage it was in.
//!
//! A message above `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` is `OUT_OF_RANGE` in tonic
//! (`tonic::codec::decode`); a response layer turns that one status into `RESOURCE_EXHAUSTED`, as
//! gRPC C-core answers (the API retries it). Channel settings are plan 17 section 2.4: HTTP/2
//! windows of 1 MiB per stream and 2 MiB per connection for a 10 MB body, and no ping policy: h2
//! answers every ping (so the API's idle pings every 30 s never draw a GOAWAY). The server pings a
//! silent connection too ([`Keepalive`]), so a caller that died does not hold its calls for ever.
//!
//! Every call comes through the [`door`]: who calls, in which class, and how many calls the client has.

pub mod door;
mod repository;
mod response;
pub(crate) mod serve;
mod severable;
mod tensor;
pub mod vision;

use std::sync::Arc;
use std::time::Instant;

use tonic::{Request, Response, Status};

use self::response::{build_response, failure_status};
pub use self::serve::{Keepalive, Ports, PublishedListener, ServeConfig, serve};
use self::vision::clips::Desk;
use self::vision::masks::MaskDesk;
use self::vision::{Vision, VisionFront};
use crate::admission::{InFlightCap, RequestClock};
use crate::metrics::Metrics;
use crate::pipeline::{ImageInput, Photo, Pipeline, RequestState};
use crate::proto::grpc_inference_service_server::GrpcInferenceService;
use crate::proto::model_metadata_response::TensorMetadata;
use crate::proto::{
    ModelConfigRequest, ModelConfigResponse, ModelInferRequest, ModelInferResponse,
    ModelMetadataRequest, ModelMetadataResponse, ModelReadyRequest, ModelReadyResponse,
    ModelStatisticsRequest, ModelStatisticsResponse, RepositoryIndexRequest,
    RepositoryIndexResponse, RepositoryModelLoadRequest, RepositoryModelLoadResponse,
    RepositoryModelUnloadRequest, RepositoryModelUnloadResponse, ServerLiveRequest,
    ServerLiveResponse, ServerReadyRequest, ServerReadyResponse,
};
use crate::pyfmt::repr_str;
use crate::repository::ModelRepository;
use crate::wire::contract::contract;
use crate::wire::request::parse_request;

/// What the front reads from the settings.
#[derive(Debug, Clone, Copy)]
pub struct FrontConfig {
    /// Photos admitted at once, `OP_FRAME_ENGINE_MAX_IN_FLIGHT` (and a few more of a person's,
    /// [`crate::admission::PERSONS_ROOM`]); more are answered `RESOURCE_EXHAUSTED`.
    pub max_in_flight: u32,
    /// Seconds from arrival that a request may take, `OP_FRAME_ENGINE_REQUEST_DEADLINE_SECONDS`.
    pub request_deadline_seconds: f64,
}

struct State<P> {
    pipeline: Arc<P>,
    /// The model repository behind the repository calls; none answers them `UNIMPLEMENTED`.
    repository: Option<Arc<dyn ModelRepository>>,
    metrics: Arc<Metrics>,
    cap: Arc<InFlightCap>,
    draining: std::sync::atomic::AtomicBool,
    request_deadline_seconds: f64,
}

impl<P: Pipeline> State<P> {
    fn ready(&self) -> bool {
        !self.draining.load(std::sync::atomic::Ordering::Acquire) && self.pipeline.ready()
    }
}

/// The service; hand it to [`serve`].
pub struct Front<P> {
    state: Arc<State<P>>,
    /// The task layer served beside the engine protocol; none answers its methods `UNIMPLEMENTED`.
    vision: Option<Arc<Vision>>,
    /// What takes the clips of the task layer; `None` where they are off.
    desk: Option<Arc<Desk>>,
    /// What makes the masks of the task layer; `None` where there is no segmenter.
    masks: Option<Arc<MaskDesk>>,
}

/// A handle on a running front: drain it, ask whether it is idle.
pub struct FrontHandle<P> {
    state: Arc<State<P>>,
}

impl<P> Clone for FrontHandle<P> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<P: Pipeline> Front<P> {
    /// The service over `pipeline`, and the handle used to drain it and to watch its in-flight count.
    pub fn new(
        pipeline: Arc<P>,
        metrics: Arc<Metrics>,
        config: FrontConfig,
    ) -> (Self, FrontHandle<P>) {
        Self::build(pipeline, metrics, config, None)
    }

    /// [`Front::new`] that also answers the repository calls and the readiness of the models in
    /// `repository` (plan 6.4).
    pub fn with_repository(
        pipeline: Arc<P>,
        metrics: Arc<Metrics>,
        config: FrontConfig,
        repository: Arc<dyn ModelRepository>,
    ) -> (Self, FrontHandle<P>) {
        Self::build(pipeline, metrics, config, Some(repository))
    }

    /// The front that also serves `op.vision.v1beta1` as `vision` says, over the same pipeline and cap.
    #[must_use]
    pub fn with_vision(mut self, vision: Arc<Vision>) -> Self {
        self.vision = Some(vision);
        self
    }

    /// The front whose task layer takes clips at `desk`.
    #[must_use]
    pub fn with_clips(mut self, desk: Option<Arc<Desk>>) -> Self {
        self.desk = desk;
        self
    }

    /// The front whose task layer makes masks at `masks`.
    #[must_use]
    pub fn with_masks(mut self, masks: Option<Arc<MaskDesk>>) -> Self {
        self.masks = masks;
        self
    }

    /// The task layer's service, where this front has one.
    fn vision(&self) -> Option<VisionFront<P>> {
        let vision = self.vision.as_ref()?;
        Some(VisionFront::new(
            Arc::clone(&self.state),
            Arc::clone(vision),
            self.desk.clone(),
            self.masks.clone(),
        ))
    }

    fn build(
        pipeline: Arc<P>,
        metrics: Arc<Metrics>,
        config: FrontConfig,
        repository: Option<Arc<dyn ModelRepository>>,
    ) -> (Self, FrontHandle<P>) {
        let cap = InFlightCap::new(config.max_in_flight);
        metrics.set_in_flight_source({
            let cap = Arc::clone(&cap);
            move || cap.current()
        });
        let state = Arc::new(State {
            pipeline,
            repository,
            metrics,
            cap,
            draining: std::sync::atomic::AtomicBool::new(false),
            request_deadline_seconds: config.request_deadline_seconds,
        });
        (
            Self {
                state: Arc::clone(&state),
                vision: None,
                desk: None,
                masks: None,
            },
            FrontHandle { state },
        )
    }
}

impl<P: Pipeline> FrontHandle<P> {
    /// Readiness turns false and new photos are refused `UNAVAILABLE`; photos in flight go on.
    pub fn begin_drain(&self) {
        self.state
            .draining
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Completes when no photo is in flight; used during shutdown after `begin_drain`.
    pub async fn wait_idle(&self) {
        self.state.cap.wait_idle().await;
    }

    /// Photos admitted and not yet answered.
    pub fn in_flight(&self) -> u32 {
        self.state.cap.current()
    }
}

fn unknown_model(name: &str) -> Status {
    Status::not_found(format!("unknown model {}", repr_str(name)))
}

fn tensor_metadata(name: &str, datatype: &str, shape: &[i64]) -> TensorMetadata {
    TensorMetadata {
        name: name.to_owned(),
        datatype: datatype.to_owned(),
        shape: shape.to_vec(),
    }
}

/// Cancels the request when the handler is dropped before the photo was answered (the caller's
/// stream ended) or the deadline passed; every stage then releases what the photo holds.
struct CancelUnlessDone {
    request: Arc<RequestState>,
    done: bool,
}

impl Drop for CancelUnlessDone {
    fn drop(&mut self) {
        if !self.done {
            self.request.cancel();
        }
    }
}

#[tonic::async_trait]
impl<P: Pipeline> GrpcInferenceService for Front<P> {
    async fn server_live(
        &self,
        _request: Request<ServerLiveRequest>,
    ) -> Result<Response<ServerLiveResponse>, Status> {
        Ok(Response::new(ServerLiveResponse { live: true }))
    }

    async fn server_ready(
        &self,
        _request: Request<ServerReadyRequest>,
    ) -> Result<Response<ServerReadyResponse>, Status> {
        Ok(Response::new(ServerReadyResponse {
            ready: self.state.ready(),
        }))
    }

    async fn model_ready(
        &self,
        request: Request<ModelReadyRequest>,
    ) -> Result<Response<ModelReadyResponse>, Status> {
        let request = request.into_inner();
        let c = contract();
        let ready = if request.name == c.model.name {
            c.model_ready.versions_accepted.contains(&request.version) && self.state.ready()
        } else if tensor::shipped(&request.name).is_some() {
            self.state.pipeline.tensor_model_ready(&request.name)
                && c.model_ready.versions_accepted.contains(&request.version)
                && self.state.ready()
        } else {
            self.repository_ready(&request.name)
        };
        Ok(Response::new(ModelReadyResponse { ready }))
    }

    async fn model_metadata(
        &self,
        request: Request<ModelMetadataRequest>,
    ) -> Result<Response<ModelMetadataResponse>, Status> {
        let request = request.into_inner();
        let c = contract();
        if let Some(model) = self.tensor_table(&request.name).await? {
            let shaped = |t: &crate::wire::contract::Tensor| {
                tensor_metadata(&t.name, &t.datatype, &tensor::metadata_shape(t))
            };
            return Ok(Response::new(ModelMetadataResponse {
                name: model.name.clone(),
                versions: vec![c.model.version.clone()],
                platform: c.model.platform.clone(),
                inputs: model.inputs.iter().map(shaped).collect(),
                outputs: model.outputs.iter().map(shaped).collect(),
            }));
        }
        if request.name != c.model.name {
            return Err(unknown_model(&request.name));
        }
        Ok(Response::new(ModelMetadataResponse {
            name: c.model.name.clone(),
            versions: vec![c.model.version.clone()],
            platform: c.model.platform.clone(),
            inputs: c
                .inputs
                .iter()
                .chain([&c.read_by_key.input])
                .map(|t| tensor_metadata(&t.name, &t.datatype, &t.shape))
                .collect(),
            outputs: c
                .outputs
                .iter()
                .map(|t| tensor_metadata(&t.name, &t.datatype, &t.shape))
                .collect(),
        }))
    }

    async fn model_config(
        &self,
        request: Request<ModelConfigRequest>,
    ) -> Result<Response<ModelConfigResponse>, Status> {
        self.repository_model_config(request.into_inner())
            .await
            .map(Response::new)
    }

    async fn model_statistics(
        &self,
        request: Request<ModelStatisticsRequest>,
    ) -> Result<Response<ModelStatisticsResponse>, Status> {
        self.repository_model_statistics(request.into_inner())
            .await
            .map(Response::new)
    }

    async fn repository_index(
        &self,
        request: Request<RepositoryIndexRequest>,
    ) -> Result<Response<RepositoryIndexResponse>, Status> {
        self.repository_model_index(request.into_inner())
            .await
            .map(Response::new)
    }

    async fn repository_model_load(
        &self,
        request: Request<RepositoryModelLoadRequest>,
    ) -> Result<Response<RepositoryModelLoadResponse>, Status> {
        self.repository_load(request.into_inner())
            .await
            .map(Response::new)
    }

    async fn repository_model_unload(
        &self,
        request: Request<RepositoryModelUnloadRequest>,
    ) -> Result<Response<RepositoryModelUnloadResponse>, Status> {
        self.repository_unload(request.into_inner())
            .await
            .map(Response::new)
    }

    async fn model_infer(
        &self,
        request: Request<ModelInferRequest>,
    ) -> Result<Response<ModelInferResponse>, Status> {
        let arrived = Instant::now();
        let turn = door::turn_of(door::caller(request.extensions())?);
        let request = request.into_inner();
        let state = &self.state;
        if let Some(model) = self.tensor_table(&request.model_name).await? {
            return self
                .infer_tensor(&model, request, arrived, turn)
                .await
                .map(Response::new);
        }
        if request.model_name != contract().model.name {
            return Err(unknown_model(&request.model_name));
        }
        let parsed =
            parse_request(&request).map_err(|e| Status::invalid_argument(e.to_string()))?;
        if let ImageInput::File(file) = &parsed.image {
            state
                .pipeline
                .check_source(file)
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
        }
        if let Some(derived) = &parsed.derived {
            state
                .pipeline
                .check_derived(derived)
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
        }
        if !state.ready() {
            return Err(Status::unavailable("frame engine not ready"));
        }
        let permit = state.cap.try_admit(turn.class).map_err(|in_flight| {
            state.metrics.count_overload("in_flight");
            Status::resource_exhausted(format!(
                "overload: {in_flight} requests in flight (cap {})",
                state.cap.limit(turn.class)
            ))
        })?;
        let clock = RequestClock::start(arrived, state.request_deadline_seconds);
        let shared = Arc::new(RequestState::new(clock).with_turn(turn));
        let mut guard = CancelUnlessDone {
            request: Arc::clone(&shared),
            done: false,
        };
        let photo = Photo {
            image: parsed.image,
            plan: parsed.plan,
            boxes: parsed.boxes,
            derived: parsed.derived,
            request: Arc::clone(&shared),
        };
        let outcome = tokio::time::timeout_at(
            tokio::time::Instant::from_std(clock.deadline),
            state.pipeline.process(photo),
        )
        .await;
        // the slot is free before the status is sent, so a client that sees the answer and asks
        // again is not refused for the request it just finished
        drop(permit);
        match outcome {
            Err(_elapsed) => {
                let stage = shared.stage();
                state.metrics.count_deadline(stage);
                tracing::error!(
                    "request answered DEADLINE_EXCEEDED after {:.1} s in stage {stage}",
                    state.request_deadline_seconds
                );
                Err(Status::deadline_exceeded(format!(
                    "{}{}",
                    contract().model.engine_error_prefix,
                    clock.exceeded_message(stage)
                )))
            }
            Ok(Err(failure)) => Err(failure_status(failure, &state.metrics)),
            Ok(Ok(answer)) => {
                guard.done = true;
                build_response(&request, answer).map(Response::new)
            }
        }
    }
}

#[cfg(test)]
mod tests;

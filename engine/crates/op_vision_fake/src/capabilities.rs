//! What the fake serves: every task with a fake model, the limits it was started with and who is
//! asking.

use op_vision_proto::limits::{MAX_PROMPTS, MAX_RESULTS_PER_IMAGE};
use op_vision_proto::metadata::QueueClass;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{
    Caller, CapabilitiesResponse, Card, Executor, ModelCapability, ModelState, Precision, Task,
    TaskCapability,
};

use crate::State;
use crate::auth::Client;
use crate::models::{
    CLASSES, IDENTITY_SPACE, IMAGE_SPACE, KEYPOINTS, identity_space, image_space, model_names,
    model_ref,
};

const CONTRACT_MAJOR: i32 = 1;
const CONTRACT_MINOR: i32 = 0;

fn owned(names: &[&str]) -> Vec<String> {
    names.iter().copied().map(str::to_owned).collect()
}

fn models(task: Task, served: bool) -> Vec<ModelCapability> {
    let state = if served {
        ModelState::Loaded
    } else {
        ModelState::Off
    };
    let classes: &[&str] = match task {
        Task::Detect
        | Task::Segment
        | Task::Oriented
        | Task::Classify
        | Task::Analyze
        | Task::AnalyzeVideo => &CLASSES,
        _ => &[],
    };
    let keypoints: &[&str] = if task == Task::Pose { &KEYPOINTS } else { &[] };
    model_names(task)
        .iter()
        .enumerate()
        .map(|(i, name)| ModelCapability {
            model: Some(model_ref(name)),
            state: state.into(),
            executor: Executor::Native.into(),
            precision: Precision::Fp16.into(),
            default_model: i == 0,
            class_names: owned(classes),
            keypoint_names: owned(keypoints),
        })
        .collect()
}

fn capability(task: Task, state: &State) -> TaskCapability {
    let served = !(task == Task::Pose && planted!(state, EmptyForUnserved));
    let limits = &state.limits;
    let max_items = match task {
        Task::Text => limits.max_text_images,
        Task::EmbedText => limits.max_texts,
        Task::Score => limits.max_score_images,
        Task::Classify | Task::EmbedBoxes => MAX_RESULTS_PER_IMAGE as i32,
        Task::SegmentPrompt => MAX_PROMPTS as i32,
        _ => 0,
    };
    TaskCapability {
        task: task.into(),
        served,
        reason: if served {
            String::new()
        } else {
            Reason::TaskDisabled.as_str().to_owned()
        },
        models: models(task, served),
        max_items,
    }
}

pub(crate) fn answer(state: &State, client: &Client) -> CapabilitiesResponse {
    CapabilitiesResponse {
        contract_major: CONTRACT_MAJOR,
        contract_minor: CONTRACT_MINOR,
        engine_version: env!("CARGO_PKG_VERSION").to_owned(),
        tasks: (1..)
            .map_while(|number| Task::try_from(number).ok())
            .map(|task| capability(task, state))
            .collect(),
        spaces: vec![image_space(), identity_space()],
        default_image_space: IMAGE_SPACE.to_owned(),
        identity_space: IDENTITY_SPACE.to_owned(),
        limits: Some(state.limits.clone()),
        queue_classes: QueueClass::ALL
            .into_iter()
            .map(|class| class.as_str().to_owned())
            .collect(),
        caller: Some(Caller {
            name: client.name.clone(),
            max_queue_class: client.max_class.as_str().to_owned(),
            max_in_flight: i32::try_from(client.max_in_flight).unwrap_or(i32::MAX),
            mounts: client.mounts.clone(),
            operator: client.operator,
        }),
        card: Some(Card {
            name: "fake".to_owned(),
            memory_total_bytes: 0,
            memory_budget_bytes: 0,
            memory_held_bytes: 0,
        }),
    }
}

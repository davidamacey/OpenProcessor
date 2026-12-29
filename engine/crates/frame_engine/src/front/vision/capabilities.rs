//! What this engine serves now, for the caller that asks: the one table of the tasks that are built,
//! which the methods refuse by too, and the models, spaces, limits and card behind them as they are at
//! this moment.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use op_vision_proto::limits::{
    MAX_CHUNK_BYTES, MAX_PROMPT_POINTS, MAX_RESULTS_PER_IMAGE, MAX_SCORE_IMAGES, MAX_TEXTS,
};
use op_vision_proto::metadata::QueueClass;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{
    self as pb, CapabilitiesResponse, ModelCapability, ModelState, Task, TaskCapability,
};
use op_vision_server::clients::Caller;

use super::Vision;
use super::call::awake;
use super::labels::{COCO_KEYPOINTS, Labels, model_ref};
use super::masks::MaskState;
use super::models::Kind;
use super::plan::most_rows;
use super::source::is_served;
use super::spaces::Subject;
use crate::front::State;
use crate::pipeline::Pipeline;
use crate::scale::MAX_SOURCE_PIXELS;
use crate::settings::Settings;

/// The tasks this engine has built. A method of any other task answers `TASK_NOT_BUILT`, and its
/// capability says the same.
const BUILT: [Task; 13] = [
    Task::Detect,
    Task::Pose,
    Task::Classify,
    Task::Faces,
    Task::Text,
    Task::Plates,
    Task::EmbedImage,
    Task::EmbedBoxes,
    Task::EmbedText,
    Task::Score,
    Task::SegmentPrompt,
    Task::Analyze,
    Task::AnalyzeVideo,
];

/// Whether the engine has `task`.
pub(super) fn built(task: Task) -> bool {
    BUILT.contains(&task)
}

const MIB: i64 = 1024 * 1024;
/// The largest message of the task layer: a bigger file is named by key.
const MAX_MESSAGE_BYTES: i64 = 16 * MIB;
/// The deadline of a call that sets none, and the longest a call may ask for.
const DEFAULT_DEADLINE: prost_types::Duration = seconds(30);
const MAX_DEADLINE: prost_types::Duration = seconds(300);
/// The most of each list the contract lets an answer hold.
const MAX_MODELS: usize = 64;
const MAX_CLASSES: usize = 10_000;

const fn seconds(seconds: i64) -> prost_types::Duration {
    prost_types::Duration { seconds, nanos: 0 }
}

/// The video files the engine reads and the codecs it decodes, as the contract writes them.
const CONTAINERS: [&str; 4] = ["mp4", "mov", "webm", "matroska"];
const CODECS: [&str; 4] = ["h264", "hevc", "vp9", "av1"];

/// The pictures one `Text` call takes.
const MAX_TEXT_IMAGES: i32 = 16;

/// The limits the task layer refuses by, from the settings that already bound the engine. The video
/// ones hold where clips are switched off too, so that a client written against them holds; the kinds
/// of files are those it takes now ([`of`]).
pub(super) fn limits(settings: &Settings) -> pb::Limits {
    let message = MAX_MESSAGE_BYTES.min(i64::from(settings.max_message_mib) * MIB);
    pb::Limits {
        max_message_bytes: message,
        // the rest is room for the spec, whose lists are at most a thousand boxes
        max_image_bytes: message - message / 16,
        max_image_pixels: i64::try_from(MAX_SOURCE_PIXELS).unwrap_or(i64::MAX),
        max_clip_bytes: 200_000_000,
        max_chunk_bytes: MAX_CHUNK_BYTES as i32,
        max_video_frames: 10_000,
        max_text_images: MAX_TEXT_IMAGES,
        max_texts: MAX_TEXTS as i32,
        max_score_images: MAX_SCORE_IMAGES as i32,
        default_deadline: Some(DEFAULT_DEADLINE),
        max_deadline: Some(MAX_DEADLINE),
        image_formats: settings.decoders.clone(),
        video_containers: Vec::new(),
        video_codecs: Vec::new(),
        max_detections: i32::try_from(most_rows()).unwrap_or(i32::MAX),
        max_prompt_points: MAX_PROMPT_POINTS as i32,
        // no served model takes a box
        max_prompt_boxes: 0,
    }
}

/// A model of the repository, as its files name it.
struct Installed {
    state: ModelState,
    model: pb::ModelRef,
    labels: Option<Arc<Labels>>,
}

/// The models of the repository by name. The index and the files are read off the async workers.
type Repository = BTreeMap<String, Installed>;

/// What `Capabilities` answers `caller`, on an engine that takes `clips` or not and whose segmenter,
/// where it has one, last said `masks`. It is not queued, takes no place of a photo and calls nobody.
pub(super) async fn of<P: Pipeline>(
    state: &State<P>,
    vision: &Vision,
    clips: bool,
    masks: Option<MaskState>,
    caller: &Caller,
) -> CapabilitiesResponse {
    let asleep = awake(state).err().map(|refusal| refusal.reason());
    let models = if asleep.is_none() {
        installed(state, vision.model_dir.as_deref()).await
    } else {
        Repository::new()
    };
    let view = View {
        vision,
        models: &models,
        asleep,
        clips,
        masks,
        executor: &|model| executor(state, model),
    };
    let mut tasks: Vec<TaskCapability> = (1..)
        .map_while(|number| Task::try_from(number).ok())
        .map(|task| view.task(task))
        .collect();
    fill_analyze(view.asleep.is_some(), &mut tasks);
    let mut limits = vision.limits.clone();
    if vision.clips_on {
        limits.video_containers = CONTAINERS.map(str::to_owned).into();
        limits.video_codecs = CODECS.map(str::to_owned).into();
    }
    let frame = vision.default_space(Subject::Frame);
    CapabilitiesResponse {
        contract_major: 1,
        contract_minor: 0,
        engine_version: env!("CARGO_PKG_VERSION").to_owned(),
        tasks,
        spaces: view.spaces(),
        default_image_space: frame.map_or_else(String::new, |space| space.space.clone()),
        identity_space: vision.spaces.face().space.clone(),
        limits: Some(limits),
        queue_classes: QueueClass::ALL.map(|c| c.as_str().to_owned()).into(),
        caller: Some(caller_of(state, caller)),
        card: state.pipeline.card().map(card_of),
    }
}

/// The caller's own rights, its mounts less those no folder of this engine is behind.
fn caller_of<P: Pipeline>(state: &State<P>, caller: &Caller) -> pb::Caller {
    let mounts = caller.mounts().iter();
    pb::Caller {
        name: caller.name().to_owned(),
        max_queue_class: caller.max_class().as_str().to_owned(),
        max_in_flight: i32::try_from(caller.max_in_flight().get()).unwrap_or(i32::MAX),
        mounts: mounts
            .filter(|mount| is_served(mount, &*state.pipeline))
            .cloned()
            .collect(),
        operator: caller.operator(),
    }
}

fn card_of(card: crate::pipeline::CardFacts) -> pb::Card {
    let bytes = |n: u64| i64::try_from(n).unwrap_or(i64::MAX);
    pb::Card {
        name: card.name,
        memory_total_bytes: bytes(card.total_bytes),
        memory_budget_bytes: bytes(card.budget_bytes),
        memory_held_bytes: bytes(card.held_bytes),
    }
}

fn executor<P: Pipeline>(state: &State<P>, model: &str) -> pb::Executor {
    match state.metrics.models.executor_of(model).as_deref() {
        Some("rust") => pb::Executor::Native,
        Some("tensorrt") => pb::Executor::Vendor,
        _ => pb::Executor::Unspecified,
    }
}

async fn installed<P: Pipeline>(state: &State<P>, root: Option<&Path>) -> Repository {
    let (Some(repository), Some(root)) = (&state.repository, root) else {
        return Repository::new();
    };
    let rows = repository.index(false).await.unwrap_or_else(|e| {
        tracing::warn!("the repository index could not be read: {e}");
        Vec::new()
    });
    let mut states = BTreeMap::new();
    for row in rows {
        let state = match (row.version.is_empty(), row.state) {
            // a version on disk that is not the one served
            (false, "") => continue,
            (false, "READY") => ModelState::Loaded,
            (false, _) => ModelState::OnDemand,
            (true, _) => ModelState::NotInstalled,
        };
        states.insert(row.name, state);
    }
    let root = root.to_owned();
    tokio::task::spawn_blocking(move || {
        states
            .into_iter()
            .map(|(name, state)| (name.clone(), read(&root, name, state)))
            .collect()
    })
    .await
    .unwrap_or_else(|e| {
        tracing::error!("the installed models could not be read: {e}");
        Repository::new()
    })
}

fn read(root: &Path, name: String, state: ModelState) -> Installed {
    let labels = Labels::of(root, &name).ok();
    let known = match &labels {
        Some(labels) => Some(labels.model_ref()),
        None => model_ref(root, &name).ok(),
    };
    // a version folder without a manifest cannot be named, and no call is answered with it
    let state = if known.is_some() {
        state
    } else {
        ModelState::NotInstalled
    };
    Installed {
        state,
        model: known.unwrap_or_else(|| nameless(name)),
        labels,
    }
}

/// A model with no revision to state: it is not installed.
fn nameless(name: String) -> pb::ModelRef {
    pb::ModelRef {
        name,
        revision: String::new(),
    }
}

struct View<'a> {
    vision: &'a Vision,
    models: &'a Repository,
    /// Why the engine takes no work at all now.
    asleep: Option<Reason>,
    /// Whether what looks at the frames of a clip runs.
    clips: bool,
    /// What the segmenter last said; `None` where this engine has none.
    masks: Option<MaskState>,
    executor: &'a dyn Fn(&str) -> pb::Executor,
}

impl View<'_> {
    fn task(&self, task: Task) -> TaskCapability {
        let t = &self.vision.templates;
        let models = match task {
            Task::Detect => self.labelled(Kind::Detector, &t.detector.model),
            Task::Pose => self.labelled(Kind::Pose, &t.pose.model),
            Task::Classify => self.labelled(Kind::Classifier, &t.classify.model),
            Task::Faces => {
                let expressions = &t.expressions;
                let names = [
                    &*t.faces.detector,
                    &t.faces.recogniser,
                    &expressions.landmarker,
                    &expressions.blendshapes,
                ];
                self.switched(&names, self.vision.faces_on)
            }
            Task::Text => [&t.ocr.detector, &t.ocr.recogniser]
                .map(|name| self.model(name, true))
                .into(),
            Task::Plates => self.switched(&t.plates.models(), self.vision.plates_on),
            Task::EmbedImage | Task::Score => self.image_towers(Subject::Frame),
            Task::EmbedBoxes => self.image_towers(Subject::Crop),
            Task::EmbedText => self.text_towers(),
            Task::SegmentPrompt => self.segmenter_model(),
            _ => Vec::new(),
        };
        // the faces need their detector, which is the first, text and plates need both of their models;
        // any other task needs one of its models
        let ready = match task {
            Task::Faces => models.first().is_some_and(answers),
            Task::Text | Task::Plates => models.iter().all(answers),
            _ => models.iter().any(answers),
        };
        let off = match task {
            Task::Faces => !self.vision.faces_on,
            Task::Plates => !self.vision.plates_on,
            // switched on and not started is off too, once the engine takes work
            Task::AnalyzeVideo => !self.vision.clips_on || (self.asleep.is_none() && !self.clips),
            Task::SegmentPrompt => self.masks.is_none(),
            _ => false,
        };
        // the segmenter says why itself: a model that is loading is listed and takes no call
        let waits = || match &self.masks {
            Some(masks) if task == Task::SegmentPrompt => masks.refusal().map(|r| r.reason()),
            _ => (!ready).then_some(Reason::ModelNotInstalled),
        };
        let reason = if !built(task) {
            Some(Reason::TaskNotBuilt)
        } else if off {
            Some(Reason::TaskDisabled)
        } else {
            self.asleep.or_else(waits)
        };
        TaskCapability {
            task: task.into(),
            served: reason.is_none(),
            reason: reason.map_or("", Reason::as_str).to_owned(),
            models,
            max_items: match task {
                Task::Classify | Task::EmbedBoxes => MAX_RESULTS_PER_IMAGE as i32,
                Task::Text => MAX_TEXT_IMAGES,
                Task::EmbedText => MAX_TEXTS as i32,
                Task::Score => MAX_SCORE_IMAGES as i32,
                _ => 0,
            },
        }
    }

    fn model(&self, name: &str, default_model: bool) -> ModelCapability {
        let held = self.models.get(name);
        let labels = held.and_then(|held| held.labels.as_ref());
        ModelCapability {
            model: Some(held.map_or_else(|| nameless(name.to_owned()), |held| held.model.clone())),
            state: held
                .map_or(ModelState::NotInstalled, |held| held.state)
                .into(),
            executor: (self.executor)(name).into(),
            precision: pb::Precision::Unspecified.into(),
            default_model,
            class_names: labels
                .iter()
                .flat_map(|labels| labels.names())
                .take(MAX_CLASSES)
                .map(str::to_owned)
                .collect(),
            keypoint_names: labels
                .filter(|labels| Some(labels.task()) == Kind::Pose.task())
                .map_or_else(Vec::new, |_| COCO_KEYPOINTS.map(str::to_owned).into()),
        }
    }

    /// The model of the segmenter, once it has said its name.
    fn segmenter_model(&self) -> Vec<ModelCapability> {
        let Some(masks) = &self.masks else {
            return Vec::new();
        };
        let state = match masks {
            MaskState::Ready(_) => ModelState::Loaded,
            // installed and not in memory yet
            MaskState::OnDemand(_) | MaskState::Loading(_) => ModelState::OnDemand,
            MaskState::Failed(_) | MaskState::Unreachable => ModelState::NotInstalled,
        };
        let model = |name: &str| ModelCapability {
            model: Some(nameless(name.to_owned())),
            state: state.into(),
            executor: pb::Executor::Sidecar.into(),
            precision: pb::Precision::Unspecified.into(),
            default_model: true,
            class_names: Vec::new(),
            keypoint_names: Vec::new(),
        };
        masks.model().into_iter().map(model).collect()
    }

    /// The models whose manifest names the task of `kind`, the default first.
    fn labelled(&self, kind: Kind, default: &str) -> Vec<ModelCapability> {
        let others = self.models.iter().filter(|(name, held)| {
            let task = held.labels.as_ref().map(|labels| labels.task());
            name.as_str() != default && task.is_some() && task == kind.task()
        });
        std::iter::once(self.model(default, true))
            .chain(others.map(|(name, _)| self.model(name, false)))
            .take(MAX_MODELS)
            .collect()
    }

    /// The models `names` of a task the operator can switch off, which is `on` or not.
    fn switched(&self, names: &[&str], on: bool) -> Vec<ModelCapability> {
        let model = |name: &&str| {
            let mut model = self.model(name, true);
            if !on && model.state() != ModelState::NotInstalled {
                model.set_state(ModelState::Off);
            }
            model
        };
        names.iter().map(model).collect()
    }

    /// The text towers of the image spaces, one each: two spaces may share a tower.
    fn text_towers(&self) -> Vec<ModelCapability> {
        let default = self.vision.default_space(Subject::Frame);
        let default = default.map(|space| space.text.model.as_str());
        let mut names: Vec<&str> = Vec::new();
        for space in self.vision.spaces.image() {
            if !names.contains(&space.text.model.as_str()) {
                names.push(&space.text.model);
            }
        }
        names
            .into_iter()
            .map(|name| self.model(name, default == Some(name)))
            .collect()
    }

    /// The image towers of the spaces that hold vectors of `subject`.
    fn image_towers(&self, subject: Subject) -> Vec<ModelCapability> {
        let default = self.vision.default_space(subject);
        let spaces = self.vision.spaces.image().iter();
        spaces
            .filter(|space| space.holds(subject))
            .map(|space| {
                let is_default = default.is_some_and(|d| d.space == space.space);
                self.model(&space.image_model, is_default)
            })
            .collect()
    }

    /// The spaces whose tower is installed: a space travels with the revision of its model.
    fn spaces(&self) -> Vec<pb::VectorSpace> {
        let tower = |name: &str| {
            let held = self.models.get(name)?;
            (held.state != ModelState::NotInstalled).then(|| held.model.clone())
        };
        let face = self.vision.spaces.face();
        let images = self.vision.spaces.image().iter();
        images
            .filter_map(|space| Some(space.message(tower(&space.image_model)?)))
            .chain(tower(&face.image_model).map(|model| face.message(model)))
            .collect()
    }
}

/// `Analyze` is served while any task it can ask is, by the models of those, and a clip while any
/// task on a frame is. Neither while the engine takes no work (`asleep`).
fn fill_analyze(asleep: bool, tasks: &mut [TaskCapability]) {
    let on_a_frame = [Task::Detect, Task::Faces, Task::Text, Task::EmbedImage];
    fill(asleep, tasks, Task::AnalyzeVideo, |task| {
        on_a_frame.contains(&task)
    });
    // the methods over words and over prompts are no part of `Analyze`, nor are their models
    let apart = [
        Task::EmbedText,
        Task::Score,
        Task::SegmentPrompt,
        Task::AnalyzeVideo,
    ];
    fill(asleep, tasks, Task::Analyze, |task| !apart.contains(&task));
}

/// `method` by the models of the served tasks it is `made_of`.
fn fill(asleep: bool, tasks: &mut [TaskCapability], method: Task, made_of: impl Fn(Task) -> bool) {
    let mut models: Vec<ModelCapability> = Vec::new();
    let asked = |task: &&TaskCapability| task.served && made_of(task.task());
    for served in tasks.iter().filter(asked) {
        for model in &served.models {
            if !models.iter().any(|held| held.model == model.model) {
                models.push(ModelCapability {
                    default_model: false,
                    class_names: Vec::new(),
                    keypoint_names: Vec::new(),
                    ..model.clone()
                });
            }
        }
    }
    models.truncate(MAX_MODELS);
    let off = Reason::TaskDisabled.as_str();
    let method = tasks.iter_mut().find(|task| task.task() == method);
    if let Some(method) = method.filter(|method| !asleep && method.reason != off)
        && models.iter().any(answers)
    {
        method.served = true;
        method.reason.clear();
        method.models = models;
    }
}

/// Whether a call can be answered by the model.
fn answers(model: &ModelCapability) -> bool {
    matches!(model.state(), ModelState::Loaded | ModelState::OnDemand)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_of_the_task_layer_is_never_over_its_own_ceiling_or_the_engines() {
        let of = |mib: &'static str| {
            let set = |name: &str| (name == "OP_FRAME_ENGINE_MAX_MESSAGE_MIB").then(|| mib.into());
            let settings = Settings::from_lookup(&set).expect("settings");
            let limits = limits(&settings);
            (limits.max_message_bytes / MIB, limits.max_image_bytes)
        };
        assert_eq!(of("100"), (16, 15 * MIB));
        assert_eq!(of("8"), (8, 15 * MIB / 2));
    }

    /// The tasks of the contract with `served` answered by a loaded model of its own, and no other.
    fn only(served: Task) -> Vec<TaskCapability> {
        let model = ModelCapability {
            model: Some(nameless("the-model".to_owned())),
            state: ModelState::Loaded.into(),
            ..ModelCapability::default()
        };
        (1..)
            .map_while(|number| Task::try_from(number).ok())
            .map(|task| TaskCapability {
                task: task.into(),
                served: task == served,
                models: if task == served {
                    vec![model.clone()]
                } else {
                    Vec::new()
                },
                ..TaskCapability::default()
            })
            .collect()
    }

    #[test]
    fn a_prompt_segmenter_alone_does_not_make_analyze() {
        let analyze = |alone: Task| {
            let mut tasks = only(alone);
            fill_analyze(false, &mut tasks);
            let found = tasks.iter().find(|task| task.task() == Task::Analyze);
            found.expect("Analyze").served
        };
        assert!(!analyze(Task::SegmentPrompt));
        assert!(analyze(Task::Detect));
    }

    #[test]
    fn every_task_of_the_contract_has_a_capability() {
        let last = (1..).map_while(|n| Task::try_from(n).ok()).count();
        assert_eq!(last, 15);
        assert!(BUILT.iter().all(|task| built(*task)) && !built(Task::Segment));
    }
}

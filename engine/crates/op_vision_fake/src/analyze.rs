//! `Analyze`: several tasks over one image. Its rows are those of the single-task methods, so that
//! a caller gets the same answer either way.

use op_vision_proto::limits::{MAX_RESULTS_PER_IMAGE, MAX_VEHICLE_BOXES};
use op_vision_proto::v1beta1::{
    AnalyzeRequest, AnalyzeResponse, Box as Rect, BoxOrigin, ClassifyResult, ClassifySpec,
    DetectResult, EmbedBoxesResult, EmbedBoxesSpec, PlatesResult, PlatesSpec, PoseResult, Task,
    TaskOutcome, TaskState,
};
use tonic::Status;

use crate::State;
use crate::answers::{self, origin, own_boxes};
use crate::models::{IMAGE, image_space};
use crate::replies::Answer;
use crate::source::{Call, Item, Seed, only};

/// The outcomes of the call, one per asked task.
#[derive(Default)]
struct Outcomes(Vec<TaskOutcome>);

impl Outcomes {
    /// Runs one asked task, or records that its condition did not hold.
    fn step<S, T>(
        &mut self,
        task: Task,
        spec: Option<&S>,
        holds: bool,
        run: impl FnOnce(&S) -> T,
    ) -> Option<T> {
        let spec = spec?;
        let state = if holds {
            TaskState::Ok
        } else {
            TaskState::Skipped
        };
        self.0.push(TaskOutcome {
            task: task.into(),
            state: state.into(),
            reason: String::new(),
            retry_delay: None,
        });
        holds.then(|| run(spec))
    }
}

/// The boxes a task with no boxes of its own works on: the rows of `detect`, then of `pose`.
fn derived(
    detect: Option<&DetectResult>,
    pose: Option<&PoseResult>,
) -> (Vec<(Rect, BoxOrigin)>, bool) {
    let detected = detect.into_iter().flat_map(|result| {
        result
            .detections
            .iter()
            .enumerate()
            .filter_map(|(i, row)| Some((row.r#box?, origin(Task::Detect, i))))
    });
    let posed = pose.into_iter().flat_map(|result| {
        result
            .people
            .iter()
            .enumerate()
            .filter_map(|(i, row)| Some((row.r#box?, origin(Task::Pose, i))))
    });
    let mut boxes: Vec<_> = detected.chain(posed).collect();
    let truncated = boxes.len() > MAX_RESULTS_PER_IMAGE;
    boxes.truncate(MAX_RESULTS_PER_IMAGE);
    (boxes, truncated)
}

/// The rows of `detect` of one of `classes`, best first.
fn vehicles(detect: Option<&DetectResult>, classes: &[String]) -> (Vec<(Rect, BoxOrigin)>, bool) {
    let mut boxes: Vec<_> = detect
        .into_iter()
        .flat_map(|result| result.detections.iter().enumerate())
        .filter(|(_, row)| classes.contains(&row.class_name))
        .filter_map(|(i, row)| Some((row.r#box?, origin(Task::Detect, i))))
        .collect();
    let truncated = boxes.len() > MAX_VEHICLE_BOXES;
    boxes.truncate(MAX_VEHICLE_BOXES);
    (boxes, truncated)
}

/// Whether `task` has no condition, or `detect` found one of its classes.
fn gate(request: &AnalyzeRequest, detect: Option<&DetectResult>, task: Task) -> bool {
    request
        .conditions
        .iter()
        .find(|condition| condition.task() == task)
        .is_none_or(|condition| {
            detect.is_some_and(|result| {
                result
                    .detections
                    .iter()
                    .any(|row| condition.class_names.contains(&row.class_name))
            })
        })
}

/// The boxes of a task that takes boxes: its own, or the derived rows.
fn boxes_of(
    own: &[Rect],
    derived: &(Vec<(Rect, BoxOrigin)>, bool),
) -> (Vec<(Rect, BoxOrigin)>, bool) {
    if own.is_empty() {
        derived.clone()
    } else {
        (own_boxes(own), false)
    }
}

fn classified(
    spec: &ClassifySpec,
    derived: &(Vec<(Rect, BoxOrigin)>, bool),
    seed: &Seed,
    state: &State,
) -> ClassifyResult {
    let (boxes, truncated) = boxes_of(&spec.boxes, derived);
    let regions = boxes.into_iter().map(Some).collect();
    let mut result = answers::classify(seed, regions, spec.top_k, state);
    result.truncated = truncated;
    result
}

pub(crate) fn plated(
    spec: &PlatesSpec,
    detect: Option<&DetectResult>,
    seed: &Seed,
    state: &State,
) -> PlatesResult {
    let (searched, truncated) = if !spec.vehicle_boxes.is_empty() {
        (Some(own_boxes(&spec.vehicle_boxes)), false)
    } else if spec.vehicle_classes.is_empty() {
        (None, false)
    } else {
        let (boxes, truncated) = vehicles(detect, &spec.vehicle_classes);
        (Some(boxes), truncated)
    };
    let mut result = answers::plates(seed, searched, state);
    result.truncated = truncated;
    result
}

fn boxed(
    spec: &EmbedBoxesSpec,
    derived: &(Vec<(Rect, BoxOrigin)>, bool),
    seed: &Seed,
) -> EmbedBoxesResult {
    let (boxes, truncated) = boxes_of(&spec.boxes, derived);
    EmbedBoxesResult {
        space: Some(image_space()),
        vectors: answers::box_vectors(seed, boxes),
        truncated,
    }
}

fn run(request: &AnalyzeRequest, call: &Call<'_>, seed: Seed) -> AnalyzeResponse {
    let state = call.state;
    let mut outcomes = Outcomes::default();
    let detect_seed = if planted!(state, AnalyzeDiffers) {
        call.seed_of(&seed)
    } else {
        seed
    };
    let detect = outcomes.step(Task::Detect, request.detect.as_ref(), true, |spec| {
        answers::detect(&detect_seed, Some(spec), state)
    });
    let holds = |task| planted!(state, ConditionIgnored) || gate(request, detect.as_ref(), task);
    let pose = outcomes.step(
        Task::Pose,
        request.pose.as_ref(),
        holds(Task::Pose),
        |spec| answers::pose(&seed, Some(spec), state),
    );
    let rows = derived(detect.as_ref(), pose.as_ref());
    let segment = outcomes.step(
        Task::Segment,
        request.segment.as_ref(),
        holds(Task::Segment),
        |spec| answers::segment(&seed, Some(spec)),
    );
    let oriented = outcomes.step(
        Task::Oriented,
        request.oriented.as_ref(),
        holds(Task::Oriented),
        |spec| answers::oriented(&seed, Some(spec), state),
    );
    let classify = outcomes.step(
        Task::Classify,
        request.classify.as_ref(),
        holds(Task::Classify),
        |spec| classified(spec, &rows, &seed, state),
    );
    let text = outcomes.step(
        Task::Text,
        request.text.as_ref(),
        holds(Task::Text),
        |spec| answers::text(&seed, spec.max_lines),
    );
    let plates = outcomes.step(
        Task::Plates,
        request.plates.as_ref(),
        holds(Task::Plates),
        |spec| plated(spec, detect.as_ref(), &seed, state),
    );
    let faces = outcomes.step(
        Task::Faces,
        request.faces.as_ref(),
        holds(Task::Faces),
        |spec| answers::faces(&seed, Some(spec), state),
    );
    let mut embed_image = outcomes.step(
        Task::EmbedImage,
        request.embed_image.as_ref(),
        holds(Task::EmbedImage),
        |_| answers::embed_image(&seed, state),
    );
    let embed_boxes = outcomes.step(
        Task::EmbedBoxes,
        request.embed_boxes.as_ref(),
        holds(Task::EmbedBoxes),
        |spec| boxed(spec, &rows, &seed),
    );
    let mut outcomes = outcomes.0;
    if planted!(state, OutcomeMissing) && embed_image.is_some() {
        outcomes.retain(|outcome| outcome.task() != Task::EmbedImage);
        embed_image = None;
    }
    AnalyzeResponse {
        client_ref: call.echo(&request.client_ref),
        image: Some(IMAGE),
        outcomes,
        detect,
        pose,
        segment,
        oriented,
        classify,
        text,
        plates,
        faces,
        embed_image,
        embed_boxes,
    }
}

impl Answer for AnalyzeRequest {
    type Reply = AnalyzeResponse;

    fn answer(&self, call: &Call<'_>, items: &[Item]) -> Result<Self::Reply, Status> {
        Ok(run(self, call, only(items)?.seed))
    }
}

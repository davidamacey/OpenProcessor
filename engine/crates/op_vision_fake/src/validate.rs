//! What a request may name and ask, beyond how much it holds (`bounds`): models, spaces, class
//! names, and the rules that join the fields of one request.

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{
    AnalyzeRequest, Box as Rect, BoxFilter, ClassifyRequest, DetectRequest, EmbedBoxesRequest,
    EmbedImageRequest, EmbedTextRequest, FacesRequest, ImageSource, OrientedRequest, PlatesRequest,
    PlatesSpec, PoseRequest, Prompt, ScoreRequest, SegmentPromptRequest, SegmentRequest, Task,
    TextRequest, VideoStart, video_start,
};
use tonic::Status;

use crate::State;
use crate::bounds::Bounded;
use crate::errors::{refuse_field, refuse_saying};
use crate::models::{CLASSES, IMAGE_SPACE, model_names};

/// The images a request works on.
pub(crate) enum Images<'a> {
    /// The one image of a single-image method, which must be set.
    One(Option<&'a ImageSource>),
    /// A batch.
    Many(&'a [ImageSource]),
    /// A text call.
    None,
}

/// A request that can be answered: it says what is wrong with it and what it works on.
pub(crate) trait Checked: Bounded {
    /// # Errors
    ///
    /// The refusal of the first rule the request breaks.
    fn check(&self, state: &State) -> Result<(), Status>;
    fn images(&self) -> Images<'_>;
}

fn malformed(field: &str) -> Status {
    refuse_field(Reason::RequestMalformed, field)
}

fn require(holds: bool, field: &str) -> Result<(), Status> {
    holds.then_some(()).ok_or_else(|| malformed(field))
}

/// At least one text, and none of them blank.
fn words(texts: &[String]) -> Result<(), Status> {
    let blank = texts.iter().any(|text| text.trim().is_empty());
    require(!texts.is_empty() && !blank, "texts")
}

fn model(state: &State, name: &str, task: Task) -> Result<(), Status> {
    if name.is_empty() || model_names(task).contains(&name) {
        return Ok(());
    }
    if planted!(state, UnknownModelAccepted) {
        return Ok(());
    }
    Err(refuse_field(Reason::ModelUnknown, "spec.model"))
}

fn space(state: &State, name: &str) -> Result<(), Status> {
    if name.is_empty() || name == IMAGE_SPACE || planted!(state, UnknownModelAccepted) {
        Ok(())
    } else {
        Err(refuse_field(Reason::SpaceUnknown, "space"))
    }
}

/// Every name must be one the model has.
fn class_names(names: &[String], known: &[&str], field: &str) -> Result<(), Status> {
    if names.iter().all(|name| known.contains(&name.as_str())) {
        Ok(())
    } else {
        Err(refuse_field(Reason::ClassNameUnknown, field))
    }
}

fn detector(
    state: &State,
    spec: Option<(&str, Option<&BoxFilter>)>,
    task: Task,
) -> Result<(), Status> {
    let Some((name, filter)) = spec else {
        return Ok(());
    };
    model(state, name, task)?;
    // A pose model has no class list.
    let known: &[&str] = if task == Task::Pose { &[] } else { &CLASSES };
    filter.map_or(Ok(()), |filter| {
        class_names(&filter.class_names, known, "spec.filter.class_names")
    })
}

/// The four detectors: a model and a filter over one image.
macro_rules! detector_request {
    ($request:ident, $task:ident) => {
        impl Checked for $request {
            fn check(&self, state: &State) -> Result<(), Status> {
                let spec = self
                    .spec
                    .as_ref()
                    .map(|spec| (spec.model.as_str(), spec.filter.as_ref()));
                detector(state, spec, Task::$task)
            }
            fn images(&self) -> Images<'_> {
                Images::One(self.image.as_ref())
            }
        }
    };
}
detector_request!(DetectRequest, Detect);
detector_request!(PoseRequest, Pose);
detector_request!(SegmentRequest, Segment);
detector_request!(OrientedRequest, Oriented);

impl Checked for ClassifyRequest {
    fn check(&self, state: &State) -> Result<(), Status> {
        self.spec
            .as_ref()
            .map_or(Ok(()), |spec| model(state, &spec.model, Task::Classify))
    }
    fn images(&self) -> Images<'_> {
        Images::One(self.image.as_ref())
    }
}

impl Checked for TextRequest {
    fn check(&self, _state: &State) -> Result<(), Status> {
        require(!self.images.is_empty(), "images")
    }
    fn images(&self) -> Images<'_> {
        Images::Many(&self.images)
    }
}

impl Checked for PlatesRequest {
    fn check(&self, _state: &State) -> Result<(), Status> {
        let classes = self
            .spec
            .as_ref()
            .is_some_and(|spec| !spec.vehicle_classes.is_empty());
        require(!classes, "spec.vehicle_classes")
    }
    fn images(&self) -> Images<'_> {
        Images::One(self.image.as_ref())
    }
}

impl Checked for FacesRequest {
    fn check(&self, _state: &State) -> Result<(), Status> {
        Ok(())
    }
    fn images(&self) -> Images<'_> {
        Images::One(self.image.as_ref())
    }
}

impl Checked for EmbedImageRequest {
    fn check(&self, state: &State) -> Result<(), Status> {
        self.spec
            .as_ref()
            .map_or(Ok(()), |spec| space(state, &spec.space))
    }
    fn images(&self) -> Images<'_> {
        Images::One(self.image.as_ref())
    }
}

impl Checked for EmbedBoxesRequest {
    fn check(&self, state: &State) -> Result<(), Status> {
        let spec = self.spec.as_ref().ok_or_else(|| malformed("spec"))?;
        require(!spec.boxes.is_empty(), "spec.boxes")?;
        space(state, &spec.space)
    }
    fn images(&self) -> Images<'_> {
        Images::One(self.image.as_ref())
    }
}

impl Checked for EmbedTextRequest {
    fn check(&self, state: &State) -> Result<(), Status> {
        words(&self.texts)?;
        space(state, &self.space)
    }
    fn images(&self) -> Images<'_> {
        Images::None
    }
}

impl Checked for ScoreRequest {
    fn check(&self, state: &State) -> Result<(), Status> {
        require(!self.images.is_empty(), "images")?;
        words(&self.texts)?;
        space(state, &self.space)
    }
    fn images(&self) -> Images<'_> {
        Images::Many(&self.images)
    }
}

/// A prompt is words or a shape: a point on the object or a box, with points that are not on it beside
/// them or not.
fn one_kind(prompt: &Prompt) -> bool {
    let words = !prompt.text.is_empty();
    let shape = !prompt.include.is_empty() || prompt.r#box.is_some();
    if words {
        !shape && prompt.exclude.is_empty()
    } else {
        shape
    }
}

/// The named model is one of the task's, and the refusal of another says which are.
fn prompt_model(state: &State, name: &str) -> Result<(), Status> {
    let served = model_names(Task::SegmentPrompt);
    if name.is_empty() || served.contains(&name) || planted!(state, UnknownModelAccepted) {
        return Ok(());
    }
    let message = if planted!(state, ModelNamesNotListed) {
        Reason::ModelUnknown.as_str().to_owned()
    } else {
        format!("the models served are: {}", served.join(", "))
    };
    Err(refuse_saying(Reason::ModelUnknown, "model", message))
}

/// A box is refused where no model takes one: never answered as words or as points.
fn prompt_boxes(state: &State, prompts: &[Prompt]) -> Result<(), Status> {
    if state.limits.max_prompt_boxes > 0 || planted!(state, BoxAnsweredAtZero) {
        return Ok(());
    }
    let Some(index) = prompts.iter().position(|prompt| prompt.r#box.is_some()) else {
        return Ok(());
    };
    let models = model_names(Task::SegmentPrompt).join(", ");
    Err(refuse_saying(
        Reason::PromptNotSupported,
        &format!("prompts[{index}].box"),
        format!("the model {models} takes points and words, not a box"),
    ))
}

impl Checked for SegmentPromptRequest {
    fn check(&self, state: &State) -> Result<(), Status> {
        require(!self.prompts.is_empty(), "prompts")?;
        require(
            self.prompts.iter().all(one_kind) || planted!(state, PromptKindsMixed),
            "prompts.text",
        )?;
        prompt_model(state, &self.model)?;
        prompt_boxes(state, &self.prompts)
    }
    fn images(&self) -> Images<'_> {
        Images::One(self.image.as_ref())
    }
}

/// The tasks an `Analyze` asks for.
fn asked(request: &AnalyzeRequest) -> Vec<Task> {
    [
        (Task::Detect, request.detect.is_some()),
        (Task::Pose, request.pose.is_some()),
        (Task::Segment, request.segment.is_some()),
        (Task::Oriented, request.oriented.is_some()),
        (Task::Classify, request.classify.is_some()),
        (Task::Text, request.text.is_some()),
        (Task::Plates, request.plates.is_some()),
        (Task::Faces, request.faces.is_some()),
        (Task::EmbedImage, request.embed_image.is_some()),
        (Task::EmbedBoxes, request.embed_boxes.is_some()),
    ]
    .into_iter()
    .filter_map(|(task, set)| set.then_some(task))
    .collect()
}

/// A condition needs `detect`, names another asked task once, and names classes the detector has.
fn conditions(request: &AnalyzeRequest, asked: &[Task]) -> Result<(), Status> {
    let mut seen = Vec::new();
    for condition in &request.conditions {
        let task = condition.task();
        require(request.detect.is_some(), "conditions")?;
        require(
            task != Task::Detect && asked.contains(&task) && !seen.contains(&task),
            "conditions.task",
        )?;
        require(!condition.class_names.is_empty(), "conditions.class_names")?;
        class_names(&condition.class_names, &CLASSES, "conditions.class_names")?;
        seen.push(task);
    }
    Ok(())
}

/// Whether the spec names the vehicles by the classes of the detector's rows.
fn by_class(plates: Option<&PlatesSpec>) -> bool {
    plates.is_some_and(|spec| spec.vehicle_boxes.is_empty() && !spec.vehicle_classes.is_empty())
}

/// The rules of the fields that take their boxes from another task of the same call.
fn derived(request: &AnalyzeRequest) -> Result<(), Status> {
    let rows = request.detect.is_some() || request.pose.is_some();
    // a task on boxes takes the rows of the call or boxes of its own, never both and never none
    let one_source = |boxes: Option<&Vec<Rect>>| boxes.is_none_or(|b| b.is_empty() == rows);
    let classify = request.classify.as_ref().map(|s| &s.boxes);
    require(one_source(classify), "classify.boxes")?;
    let embed = request.embed_boxes.as_ref().map(|s| &s.boxes);
    require(one_source(embed), "embed_boxes.boxes")?;
    require(
        request.detect.is_some() || !by_class(request.plates.as_ref()),
        "plates.vehicle_classes",
    )
}

impl Checked for AnalyzeRequest {
    fn check(&self, state: &State) -> Result<(), Status> {
        let asked = asked(self);
        require(!asked.is_empty(), "detect")?;
        conditions(self, &asked)?;
        derived(self)?;
        let specs = [
            self.detect.as_ref().map(|s| (&s.model, s.filter.as_ref())),
            self.pose.as_ref().map(|s| (&s.model, s.filter.as_ref())),
            self.segment.as_ref().map(|s| (&s.model, s.filter.as_ref())),
            self.oriented
                .as_ref()
                .map(|s| (&s.model, s.filter.as_ref())),
        ];
        let tasks = [Task::Detect, Task::Pose, Task::Segment, Task::Oriented];
        for (spec, task) in specs.into_iter().zip(tasks) {
            detector(state, spec.map(|(name, f)| (name.as_str(), f)), task)?;
        }
        if let Some(spec) = &self.classify {
            model(state, &spec.model, Task::Classify)?;
        }
        if let Some(spec) = &self.embed_image {
            space(state, &spec.space)?;
        }
        self.embed_boxes
            .as_ref()
            .map_or(Ok(()), |spec| space(state, &spec.space))
    }
    fn images(&self) -> Images<'_> {
        Images::One(self.image.as_ref())
    }
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The rules of a video call's `start`.
pub(crate) fn video_start(start: &VideoStart, state: &State) -> Result<(), Status> {
    match &start.source {
        None => return Err(malformed("source")),
        Some(video_start::Source::Key(_)) => {}
        Some(video_start::Source::Upload(upload)) => {
            require(upload.size_bytes > 0, "upload.size_bytes")?;
            require(is_sha256(&upload.sha256), "upload.sha256")?;
            if upload.size_bytes > state.limits.max_clip_bytes && !planted!(state, ClipCapIgnored) {
                return Err(refuse_field(Reason::ClipTooLarge, "upload.size_bytes"));
            }
        }
    }
    require(!start.tracks || start.detect.is_some(), "tracks")?;
    require(
        start.detect.is_some() || !by_class(start.plates.as_ref()),
        "plates.vehicle_classes",
    )?;
    let spec = start
        .detect
        .as_ref()
        .map(|s| (s.model.as_str(), s.filter.as_ref()));
    detector(state, spec, Task::Detect)?;
    if let Some(spec) = &start.embed_frame {
        space(state, &spec.space)?;
    }
    space(state, &start.track_space)
}

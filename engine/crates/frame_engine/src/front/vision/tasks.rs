//! What a call asks for, judged before the engine works on it: the rules between its fields, then the
//! models, spaces and classes it names. Every one-image method is an `Analyze` of one task here, so
//! there is one reading of each spec.

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use op_vision_proto::limits::MAX_TEXT_LINES;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{self as pb, AnalyzeRequest, Task, TaskState};
use op_vision_server::refusal::{Refusal, item_status};

use super::Vision;
use super::capabilities::built;
use super::labels::Labels;
use super::map::{FaceModels, Filter};
use super::models::{Facts, Found, Kind, NoModel};
use super::plan::{FaceWork, OcrWork, Templates, Work, suppression};
use super::plates::{self, PlateTask};
use super::spaces::{ImageSpace, Subject};
use crate::wire::plan::{CropClassifySpec, CropEmbedSpec, DetectorSpec, EmbedSpec, PoseSpec};

/// The box of a whole picture, which a `Classify` call without boxes is about.
const WHOLE: pb::Box = pb::Box {
    x1: 0.0,
    y1: 0.0,
    x2: 1.0,
    y2: 1.0,
};

/// Why a task has no result while the call goes on. In a call of one task it is the refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Miss {
    /// Its condition did not hold.
    Skipped,
    /// Its model is off or not installed.
    Disabled(Reason),
    /// It failed, with the hint where the cause passes.
    Failed(Reason, Option<Duration>),
}

impl Miss {
    pub(super) const DEPENDENCY: Self = Self::Failed(Reason::DependencyFailed, None);

    pub(super) fn refusal(self) -> Refusal {
        match self {
            // a condition is a field of `Analyze` alone
            Self::Skipped => Refusal::new(Reason::EngineFault),
            Self::Disabled(reason) | Self::Failed(reason, None) => Refusal::new(reason),
            Self::Failed(reason, Some(wait)) => Refusal::new(reason).retry_after(wait),
        }
    }
}

/// The outcome of `task` in an `Analyze` answer; `None` is a task that ran.
pub(super) fn outcome(task: Task, miss: Option<Miss>) -> pb::TaskOutcome {
    let (state, reason, retry) = match miss {
        None => (TaskState::Ok, None, None),
        Some(Miss::Skipped) => (TaskState::Skipped, None, None),
        Some(Miss::Disabled(reason)) => (TaskState::Disabled, Some(reason), None),
        Some(Miss::Failed(reason, retry)) => (TaskState::Failed, Some(reason), retry),
    };
    let item = item_status(reason, retry);
    pb::TaskOutcome {
        task: task.into(),
        state: state.into(),
        reason: item.reason,
        retry_delay: item.retry_delay,
    }
}

/// A task of the call: `None` was not asked.
pub(super) type Slot<T> = Option<Result<T, Miss>>;

/// A detector or a pose model, and what of its rows is answered.
#[derive(Clone)]
pub(super) struct BoxTask<S> {
    pub(super) spec: S,
    pub(super) labels: Arc<Labels>,
    pub(super) filter: Filter,
    /// The class numbers of the filter; `None` keeps every class.
    classes: Option<BTreeSet<u32>>,
}

/// A task on boxes: the call's own (their places in [`Asked::own`]) or, with none, the rows of
/// `detect` and `pose`.
#[derive(Clone)]
pub(super) struct CropTask<S, N> {
    pub(super) spec: S,
    pub(super) named: N,
    pub(super) own: Option<Range<usize>>,
}

/// The faces of the picture.
#[derive(Clone)]
pub(super) struct FaceTask {
    work: FaceWork,
    pub(super) asked: pb::FacesSpec,
    pub(super) made_by: FaceModels,
}

/// The text of the picture.
#[derive(Clone)]
pub(super) struct TextTask {
    work: OcrWork,
    pub(super) asked: pb::TextSpec,
    /// The detector, then the reader.
    pub(super) models: Vec<pb::ModelRef>,
}

/// The tasks of a call with their models found. A batch runs a copy of it for each picture.
#[derive(Clone)]
pub(super) struct Asked {
    pub(super) detect: Slot<BoxTask<DetectorSpec>>,
    pub(super) pose: Slot<BoxTask<PoseSpec>>,
    pub(super) classify: Slot<CropTask<CropClassifySpec, Arc<Labels>>>,
    pub(super) faces: Slot<FaceTask>,
    pub(super) text: Slot<TextTask>,
    pub(super) plates: Slot<PlateTask>,
    pub(super) embed_image: Slot<(EmbedSpec, pb::VectorSpace)>,
    pub(super) embed_boxes: Slot<CropTask<CropEmbedSpec, pb::VectorSpace>>,
    /// The boxes the call sent, those of `classify` first.
    pub(super) own: Vec<pb::Box>,
    /// Whether `classify` is about the whole picture.
    pub(super) whole: bool,
    pub(super) conditions: Vec<pb::Condition>,
}

/// Where a spec's field is in the message: `spec` in a call of one task, the task's own name in an
/// `Analyze`.
#[derive(Clone, Copy)]
struct Paths {
    one: bool,
}

impl Paths {
    fn field(self, task: Task, rest: &str) -> String {
        let at = if self.one { "spec" } else { field_of(task) };
        format!("{at}.{rest}")
    }
}

/// The field of `AnalyzeRequest` that asks for `task`.
const fn field_of(task: Task) -> &'static str {
    match task {
        Task::Detect => "detect",
        Task::Pose => "pose",
        Task::Segment => "segment",
        Task::Oriented => "oriented",
        Task::Classify => "classify",
        Task::Text => "text",
        Task::Plates => "plates",
        Task::Faces => "faces",
        Task::EmbedImage => "embed_image",
        Task::EmbedBoxes => "embed_boxes",
        _ => "",
    }
}

fn malformed(field: &str) -> Refusal {
    Refusal::new(Reason::RequestMalformed).field(field)
}

/// The tasks of `request`, in the contract's order.
pub(super) fn asked(request: &AnalyzeRequest) -> impl Iterator<Item = Task> {
    [
        (request.detect.is_some(), Task::Detect),
        (request.pose.is_some(), Task::Pose),
        (request.segment.is_some(), Task::Segment),
        (request.oriented.is_some(), Task::Oriented),
        (request.classify.is_some(), Task::Classify),
        (request.text.is_some(), Task::Text),
        (request.plates.is_some(), Task::Plates),
        (request.faces.is_some(), Task::Faces),
        (request.embed_image.is_some(), Task::EmbedImage),
        (request.embed_boxes.is_some(), Task::EmbedBoxes),
    ]
    .into_iter()
    .filter_map(|(asked, task)| asked.then_some(task))
}

/// The rules between the fields of a call, which its ceilings (`op_vision_server::bounds`) do not
/// know: a task this engine has, conditions that can hold, and boxes a crop can be cut from.
///
/// # Errors
///
/// The first rule that is broken, naming the field.
pub(super) fn check(request: &AnalyzeRequest, one: Option<Task>) -> Result<(), Refusal> {
    let tasks: Vec<Task> = asked(request).collect();
    if tasks.is_empty() {
        return Err(Refusal::new(Reason::RequestMalformed));
    }
    if let Some(task) = tasks.iter().find(|task| !built(**task)) {
        return Err(Refusal::new(Reason::TaskNotBuilt).field(field_of(*task)));
    }
    for (at, condition) in request.conditions.iter().enumerate() {
        let task = condition.task();
        let twice = request.conditions[..at].iter().any(|c| c.task() == task);
        let holds = request.detect.is_some() && task != Task::Detect && tasks.contains(&task);
        if !holds || twice || condition.class_names.is_empty() {
            return Err(malformed("conditions"));
        }
    }
    let paths = Paths { one: one.is_some() };
    let rows = request.detect.is_some() || request.pose.is_some();
    let classify = request.classify.as_ref().map(|spec| &spec.boxes);
    let embed = request.embed_boxes.as_ref().map(|spec| &spec.boxes);
    for (task, boxes) in [(Task::Classify, classify), (Task::EmbedBoxes, embed)] {
        let Some(boxes) = boxes else { continue };
        let field = paths.field(task, "boxes");
        if boxes.is_empty() {
            // a `Classify` call without boxes is about the whole picture
            if !rows && one != Some(Task::Classify) {
                return Err(malformed(&field));
            }
        } else if rows {
            // the engine cuts crops from one list a photo: its own rows, or boxes it was given
            return Err(malformed(&field));
        } else if !boxes.iter().all(is_a_box) {
            return Err(malformed(&field));
        }
    }
    let plates = request.plates.as_ref();
    match plates
        .and_then(|spec| plates::broken_field(spec, one.is_some(), request.detect.is_some()))
    {
        Some(field) => Err(malformed(&paths.field(Task::Plates, field))),
        None => Ok(()),
    }
}

pub(super) fn is_a_box(b: &pb::Box) -> bool {
    [b.x1, b.y1, b.x2, b.y2].iter().all(|v| v.is_finite()) && b.x1 <= b.x2 && b.y1 <= b.y2
}

/// The name a spec asks for, or the default where it asks for none.
fn or_default<'a>(asked: &'a str, default: &'a str) -> &'a str {
    if asked.is_empty() { default } else { asked }
}

/// The space `name` asks for of `subject`.
pub(super) fn space_of<'a>(
    vision: &'a Vision,
    subject: Subject,
    name: &str,
    field: &str,
) -> Result<&'a ImageSpace, Refusal> {
    let space = if name.is_empty() {
        vision.default_space(subject)
    } else {
        vision.spaces.named(name)
    };
    space
        .filter(|space| space.holds(subject))
        .ok_or_else(|| Refusal::new(Reason::SpaceUnknown).field(field))
}

/// The two spaces of a call, before a model is looked at.
pub(super) struct Named<'a> {
    frame: Option<&'a ImageSpace>,
    crop: Option<&'a ImageSpace>,
}

/// The spaces `request` names, and every model whose files have to be read for it.
///
/// # Errors
///
/// A space the engine does not know, or that holds no such vector.
pub(super) fn names<'a>(
    vision: &'a Vision,
    request: &AnalyzeRequest,
    one: Option<Task>,
) -> Result<(Named<'a>, Vec<(String, Kind)>), Refusal> {
    let paths = Paths { one: one.is_some() };
    let t = &vision.templates;
    let mut models: Vec<(&str, Kind)> = Vec::new();
    if let Some(spec) = &request.detect {
        models.push((or_default(&spec.model, &t.detector.model), Kind::Detector));
    }
    if let Some(spec) = &request.pose {
        models.push((or_default(&spec.model, &t.pose.model), Kind::Pose));
    }
    if let Some(spec) = &request.classify {
        models.push((or_default(&spec.model, &t.classify.model), Kind::Classifier));
    }
    if let Some(spec) = request.faces.as_ref().filter(|_| vision.faces_on) {
        models.extend(face_models(t, spec).map(|name| (name, Kind::Plain)));
    }
    if request.text.is_some() {
        models.extend(text_models(t).map(|name| (name, Kind::Plain)));
    }
    if request.plates.is_some() && vision.plates_on {
        models.extend(t.plates.models().map(|name| (name, Kind::Plain)));
    }
    let frame = request.embed_image.as_ref().map(|spec| {
        let field = paths.field(Task::EmbedImage, "space");
        space_of(vision, Subject::Frame, &spec.space, &field)
    });
    let crop = request.embed_boxes.as_ref().map(|spec| {
        let field = paths.field(Task::EmbedBoxes, "space");
        space_of(vision, Subject::Crop, &spec.space, &field)
    });
    let named = Named {
        frame: frame.transpose()?,
        crop: crop.transpose()?,
    };
    let towers = [named.frame, named.crop].into_iter().flatten();
    models.extend(towers.map(|space| (space.image_model.as_str(), Kind::Plain)));
    let models = models.into_iter().map(|(n, k)| (n.to_owned(), k)).collect();
    Ok((named, models))
}

/// The models a faces spec runs: the detector, the recogniser for identity vectors, and the two of the
/// expressions.
fn face_models<'a>(t: &'a Templates, spec: &pb::FacesSpec) -> impl Iterator<Item = &'a str> {
    [
        Some(&t.faces.detector),
        spec.identity_vectors.then_some(&t.faces.recogniser),
        spec.expressions.then_some(&t.expressions.landmarker),
        spec.expressions.then_some(&t.expressions.blendshapes),
    ]
    .into_iter()
    .flatten()
    .map(String::as_str)
}

/// The models a text spec runs: the detector of the lines, then their reader.
fn text_models(t: &Templates) -> [&str; 2] {
    [&t.ocr.detector, &t.ocr.recogniser]
}

/// The models found for a call, and how a name that found none is answered.
struct Models<'a> {
    found: &'a Found,
    paths: Paths,
}

impl Models<'_> {
    /// The model `asked` names for `task`, or its default: a name the caller wrote and the engine does
    /// not have refuses the call, a default that is missing misses the task.
    fn of(
        &self,
        task: Task,
        kind: Kind,
        asked: &str,
        default: &str,
    ) -> Result<Result<&Facts, Miss>, Refusal> {
        let name = or_default(asked, default);
        match self.get(name, kind) {
            Ok(facts) => Ok(Ok(facts)),
            Err(NoModel::Unknown) if !asked.is_empty() => {
                let field = self.paths.field(task, "model");
                Err(Refusal::new(Reason::ModelUnknown).field(&field))
            }
            Err(_) => Ok(Err(Miss::Disabled(Reason::ModelNotInstalled))),
        }
    }

    fn get(&self, name: &str, kind: Kind) -> Result<&Facts, NoModel> {
        self.found
            .get(&(name.to_owned(), kind))
            .map_or(Err(NoModel::NotInstalled), |found| {
                found.as_ref().map_err(|why| *why)
            })
    }

    /// The model a deployment's own settings name.
    fn own(&self, name: &str) -> Result<&Facts, Miss> {
        self.get(name, Kind::Plain)
            .map_err(|_| Miss::Disabled(Reason::ModelNotInstalled))
    }

    /// A detector or a pose model: `spec_of` its settings, with the class filter of the call.
    fn boxes<S>(
        &self,
        task: Task,
        (kind, asked, default): (Kind, &str, &str),
        filter: Option<&pb::BoxFilter>,
        spec_of: impl FnOnce(&Facts) -> S,
    ) -> Result<Result<BoxTask<S>, Miss>, Refusal> {
        let facts = match self.of(task, kind, asked, default)? {
            Ok(facts) => facts,
            Err(miss) => return Ok(Err(miss)),
        };
        let Some(labels) = facts.labels.clone() else {
            return Ok(Err(Miss::Disabled(Reason::ModelNotInstalled)));
        };
        let kept = Filter::of(filter, &labels).map_err(|reason| {
            Refusal::new(reason).field(&self.paths.field(task, "filter.class_names"))
        })?;
        let names = filter.map_or(&[][..], |f| &f.class_names);
        let classes = (!names.is_empty()).then(|| labels.numbers(names).collect());
        Ok(Ok(BoxTask {
            spec: spec_of(facts),
            labels,
            filter: kept,
            classes,
        }))
    }
}

/// The tasks of `request` with the settings the engine runs them by.
///
/// # Errors
///
/// A model or a class name the caller wrote and the engine does not have.
pub(super) fn resolve(
    vision: &Vision,
    request: AnalyzeRequest,
    one: Option<Task>,
    (named, found): (&Named<'_>, &Found),
) -> Result<Asked, Refusal> {
    let paths = Paths { one: one.is_some() };
    let models = Models { found, paths };
    let t = &vision.templates;
    let detect = request.detect.as_ref().map(|spec| {
        let names = (
            Kind::Detector,
            spec.model.as_str(),
            t.detector.model.as_str(),
        );
        let filter = spec.filter.as_ref();
        models.boxes(Task::Detect, names, filter, |facts| DetectorSpec {
            model: facts.model.name.clone(),
            input_size: facts.side(t.detector.input_size),
            letterbox_fill: t.detector.letterbox_fill,
            suppression: suppression(t.detector.suppression, filter),
        })
    });
    let detect = detect.transpose()?;
    let pose = request.pose.as_ref().map(|spec| {
        let names = (Kind::Pose, spec.model.as_str(), t.pose.model.as_str());
        let filter = spec.filter.as_ref();
        models.boxes(Task::Pose, names, filter, |facts| PoseSpec {
            model: facts.model.name.clone(),
            input_size: facts.side(t.pose.input_size),
            letterbox_fill: t.pose.letterbox_fill,
            suppression: suppression(t.pose.suppression, filter),
        })
    });
    let pose = pose.transpose()?;
    known_classes(&request.conditions, detect.as_ref())?;
    let mut own = Vec::new();
    let whole = one == Some(Task::Classify)
        && request
            .classify
            .as_ref()
            .is_some_and(|spec| spec.boxes.is_empty());
    let classify = match request.classify {
        None => None,
        Some(mut spec) => {
            if whole {
                spec.boxes.push(WHOLE);
            }
            let model = models.of(
                Task::Classify,
                Kind::Classifier,
                &spec.model,
                &t.classify.model,
            )?;
            Some(model.and_then(|facts| classifier(t, &spec, facts, &mut own)))
        }
    };
    let embed_boxes = request.embed_boxes.zip(named.crop).map(|(spec, space)| {
        let facts = models.own(&space.image_model)?;
        let crop = space
            .crop
            .as_ref()
            .ok_or(Miss::Failed(Reason::EngineFault, None))?;
        let mut settings = t.crop_embed(space, crop);
        settings.batch = facts.batch(settings.batch);
        Ok(CropTask {
            spec: settings,
            named: space.message(facts.model.clone()),
            own: places(&mut own, spec.boxes),
        })
    });
    let embed_image = named.frame.map(|space| {
        let facts = models.own(&space.image_model)?;
        let frame = space
            .frame
            .as_ref()
            .ok_or(Miss::Failed(Reason::EngineFault, None))?;
        let settings = Templates::embed(space, frame);
        Ok((settings, space.message(facts.model.clone())))
    });
    let faces = request
        .faces
        .map(|spec| face_task(vision, spec, &models, &request.conditions, detect.as_ref()));
    let text = request
        .text
        .map(|spec| text_task(vision, spec, &models, &request.conditions, detect.as_ref()));
    let plates = request
        .plates
        .map(|spec| plate_task(vision, spec, &models, &request.conditions, detect.as_ref()))
        .transpose()?;
    let mut asked = Asked {
        detect,
        pose,
        classify,
        faces,
        text,
        plates,
        embed_image,
        embed_boxes,
        own,
        whole,
        conditions: request.conditions,
    };
    asked.follow_sources();
    Ok(asked)
}

fn classifier(
    t: &Templates,
    asked: &pb::ClassifySpec,
    facts: &Facts,
    own: &mut Vec<pb::Box>,
) -> Result<CropTask<CropClassifySpec, Arc<Labels>>, Miss> {
    let labels = facts
        .labels
        .clone()
        .ok_or(Miss::Disabled(Reason::ModelNotInstalled))?;
    Ok(CropTask {
        spec: CropClassifySpec {
            model: facts.model.name.clone(),
            size: facts.side(t.classify.size),
            batch: facts.batch(t.classify.batch),
            crop_recipe: t.classify.crop_recipe.clone(),
            top_k: u32::try_from(asked.top_k)
                .ok()
                .filter(|&k| k > 0)
                .unwrap_or(t.classify.top_k),
        },
        named: labels,
        own: places(own, asked.boxes.clone()),
    })
}

/// Puts `boxes` in the call's one list and says where they are; the same list twice is held once.
/// `None` for no boxes.
fn places(own: &mut Vec<pb::Box>, boxes: Vec<pb::Box>) -> Option<Range<usize>> {
    if boxes.is_empty() {
        return None;
    }
    if *own != boxes {
        let from = own.len();
        own.extend(boxes);
        return Some(from..own.len());
    }
    Some(0..own.len())
}

/// The classes a condition names are ones the detector of the call has.
fn known_classes(
    conditions: &[pb::Condition],
    detect: Option<&Result<BoxTask<DetectorSpec>, Miss>>,
) -> Result<(), Refusal> {
    let Some(Ok(detector)) = detect else {
        return Ok(());
    };
    let known = |name: &String| detector.labels.has(name);
    if conditions.iter().all(|c| c.class_names.iter().all(known)) {
        return Ok(());
    }
    Err(Refusal::new(Reason::ClassNameUnknown).field("conditions.class_names"))
}

fn text_task(
    vision: &Vision,
    asked: pb::TextSpec,
    models: &Models<'_>,
    conditions: &[pb::Condition],
    detect: Option<&Result<BoxTask<DetectorSpec>, Miss>>,
) -> Result<TextTask, Miss> {
    let t = &vision.templates;
    let [detector, reader] = text_models(t).map(|name| models.own(name));
    let (detector, reader) = (detector?, reader?);
    let mut spec = t.ocr.clone();
    spec.batch = reader.batch(spec.batch);
    // the engine keeps the lines the call asked for, or every line a detector can find
    let most = u32::try_from(MAX_TEXT_LINES).unwrap_or(u32::MAX);
    spec.max_lines = asked
        .max_lines
        .and_then(|n| u32::try_from(n).ok())
        .map_or(most, |n| n.clamp(1, most));
    Ok(TextTask {
        work: OcrWork {
            spec,
            if_detected: condition_of(Task::Text, conditions, detect),
        },
        asked,
        models: vec![detector.model.clone(), reader.model.clone()],
    })
}

/// # Errors
///
/// A vehicle class the detector of the call does not have.
fn plate_task(
    vision: &Vision,
    asked: pb::PlatesSpec,
    models: &Models<'_>,
    conditions: &[pb::Condition],
    detect: Option<&Result<BoxTask<DetectorSpec>, Miss>>,
) -> Result<Result<PlateTask, Miss>, Refusal> {
    if !vision.plates_on {
        return Ok(Err(Miss::Disabled(Reason::TaskDisabled)));
    }
    let mut classes = BTreeSet::new();
    if let Some(Ok(detector)) = detect {
        let names = &asked.vehicle_classes;
        if !names.iter().all(|name| detector.labels.has(name)) {
            let field = models.paths.field(Task::Plates, "vehicle_classes");
            return Err(Refusal::new(Reason::ClassNameUnknown).field(&field));
        }
        // a class the filter of `detect` leaves out gives no row that is answered
        let kept = |class: &u32| {
            detector
                .classes
                .as_ref()
                .is_none_or(|kept| kept.contains(class))
        };
        classes = detector.labels.numbers(names).filter(kept).collect();
    }
    let defaults = &vision.templates.plates;
    let refs = defaults.models();
    let refs = refs.map(|name| models.own(name).map(|facts| facts.model.clone()));
    Ok(refs
        .into_iter()
        .collect::<Result<Vec<_>, Miss>>()
        .map(|refs| {
            let seen = condition_of(Task::Plates, conditions, detect);
            let seen = seen.map(|classes| classes.into_iter().collect());
            PlateTask::new(defaults, asked, classes, seen, refs)
        }))
}

/// The class numbers of `detect` a condition on `task` waits for.
fn condition_of(
    task: Task,
    conditions: &[pb::Condition],
    detect: Option<&Result<BoxTask<DetectorSpec>, Miss>>,
) -> Option<Vec<u32>> {
    let condition = conditions.iter().find(|c| c.task() == task)?;
    let detector = detect?.as_ref().ok()?;
    Some(detector.labels.numbers(&condition.class_names).collect())
}

fn face_task(
    vision: &Vision,
    asked: pb::FacesSpec,
    models: &Models<'_>,
    conditions: &[pb::Condition],
    detect: Option<&Result<BoxTask<DetectorSpec>, Miss>>,
) -> Result<FaceTask, Miss> {
    if !vision.faces_on {
        return Err(Miss::Disabled(Reason::TaskDisabled));
    }
    let t = &vision.templates;
    let refs = face_models(t, &asked)
        .map(|name| models.own(name).map(|facts| facts.model.clone()))
        .collect::<Result<Vec<_>, Miss>>()?;
    let mut spec = t.faces.clone();
    if let Some(floor) = asked.score_min {
        spec.score_min = floor.into();
    }
    if let Some(most) = asked.max_faces.and_then(|n| u32::try_from(n).ok()) {
        spec.max_faces = most;
    }
    let mut identity_space = vision.spaces.face().message(pb::ModelRef::default());
    if asked.identity_vectors {
        let recogniser = models.own(&spec.recogniser)?;
        spec.batch = recogniser.batch(spec.batch);
        identity_space.model = Some(recogniser.model.clone());
    }
    let mut expressions = asked.expressions.then(|| t.expressions.clone());
    if let Some(judge) = &mut expressions {
        judge.batch = models.own(&judge.landmarker)?.batch(judge.batch);
    }
    Ok(FaceTask {
        work: FaceWork {
            spec,
            identity: asked.identity_vectors,
            expressions,
            if_detected: condition_of(Task::Faces, conditions, detect),
        },
        asked,
        made_by: FaceModels {
            models: refs,
            identity_space,
        },
    })
}

fn failed<T>(slot: Option<&Result<T, Miss>>) -> bool {
    matches!(slot, Some(Err(_)))
}

/// The task of a slot, while it would run.
fn runs<T>(slot: Option<&Result<T, Miss>>) -> Option<&T> {
    slot?.as_ref().ok()
}

/// Misses a task that would run, because what it feeds from has no result.
fn starve<T>(slot: &mut Slot<T>) {
    if matches!(slot, Some(Ok(_))) {
        *slot = Some(Err(Miss::DEPENDENCY));
    }
}

impl Asked {
    /// Fails every task whose source task is asked and has no result: the rows of `detect` and `pose`
    /// for the crops, those of `detect` for the plates of its vehicles, the classes of `detect` for a condition.
    fn follow_sources(&mut self) {
        if failed(self.detect.as_ref()) {
            for condition in &self.conditions {
                match condition.task() {
                    Task::Pose => starve(&mut self.pose),
                    Task::Classify => starve(&mut self.classify),
                    Task::Faces => starve(&mut self.faces),
                    Task::Text => starve(&mut self.text),
                    Task::Plates => starve(&mut self.plates),
                    Task::EmbedImage => starve(&mut self.embed_image),
                    Task::EmbedBoxes => starve(&mut self.embed_boxes),
                    _ => {}
                }
            }
        }
        if failed(self.detect.as_ref())
            && runs(self.plates.as_ref()).is_some_and(PlateTask::on_rows)
        {
            starve(&mut self.plates);
        }
        if failed(self.detect.as_ref()) || failed(self.pose.as_ref()) {
            starve(&mut self.classify);
            starve(&mut self.embed_boxes);
        }
    }

    /// Looks for the plates of named classes in `rows`, which `detect` gave before this picture is run.
    pub(super) fn plates_in(&mut self, rows: &[pb::TrackedDetection]) {
        if let Some(Ok(task)) = &mut self.plates {
            task.look_in(rows);
        }
    }

    /// Whether any task is left to run.
    pub(super) fn any(&self) -> bool {
        self.models().next().is_some()
    }

    /// The models of the tasks left to run.
    fn models(&self) -> impl Iterator<Item = &str> {
        let faces = runs(self.faces.as_ref());
        let text = runs(self.text.as_ref());
        let plates = runs(self.plates.as_ref());
        let refs = faces
            .into_iter()
            .flat_map(|task| &task.made_by.models)
            .chain(text.into_iter().flat_map(|task| &task.models))
            .chain(plates.into_iter().flat_map(|task| &task.models));
        [
            runs(self.detect.as_ref()).map(|task| task.spec.model.as_str()),
            runs(self.pose.as_ref()).map(|task| task.spec.model.as_str()),
            runs(self.classify.as_ref()).map(|task| task.spec.model.as_str()),
            runs(self.embed_image.as_ref()).map(|(spec, _)| spec.model.as_str()),
            runs(self.embed_boxes.as_ref()).map(|task| task.spec.model.as_str()),
        ]
        .into_iter()
        .flatten()
        .chain(refs.map(|model| model.name.as_str()))
    }

    /// The models of the tasks left to run, each once.
    pub(super) fn needed(&self) -> BTreeSet<String> {
        self.models().map(str::to_owned).collect()
    }

    /// Why the first task without a result has none: what refuses a batch, which has one task.
    pub(super) fn missed(&self) -> Option<Miss> {
        fn of<T>(slot: Option<&Result<T, Miss>>) -> Option<Miss> {
            slot?.as_ref().err().copied()
        }
        of(self.text.as_ref()).or_else(|| of(self.embed_image.as_ref()))
    }

    /// Misses every task that needs `model`, and what feeds from it.
    pub(super) fn without(&mut self, model: &str, miss: Miss) {
        fn lose<T>(slot: &mut Slot<T>, miss: Miss, uses: impl Fn(&T) -> bool) {
            if matches!(slot, Some(Ok(task)) if uses(task)) {
                *slot = Some(Err(miss));
            }
        }
        lose(&mut self.detect, miss, |task| task.spec.model == model);
        lose(&mut self.pose, miss, |task| task.spec.model == model);
        lose(&mut self.classify, miss, |task| task.spec.model == model);
        lose(&mut self.embed_image, miss, |(spec, _)| spec.model == model);
        lose(&mut self.embed_boxes, miss, |task| task.spec.model == model);
        lose(&mut self.faces, miss, |task| {
            task.made_by.models.iter().any(|m| m.name == model)
        });
        lose(&mut self.text, miss, |task| {
            task.models.iter().any(|m| m.name == model)
        });
        lose(&mut self.plates, miss, |task| {
            task.models.iter().any(|m| m.name == model)
        });
        self.follow_sources();
    }

    /// The settings of the tasks left to run, and the boxes they are cut from where the call sent any.
    pub(super) fn work(&self) -> (Work, Option<Vec<[f64; 4]>>) {
        let (detect, faces) = (runs(self.detect.as_ref()), runs(self.faces.as_ref()));
        let work = Work {
            detect: detect.map(|task| task.spec.clone()),
            pose: runs(self.pose.as_ref()).map(|task| task.spec.clone()),
            classify: runs(self.classify.as_ref()).map(|task| task.spec.clone()),
            faces: faces.map(|task| task.work.clone()),
            text: runs(self.text.as_ref()).map(|task| task.work.clone()),
            plates: runs(self.plates.as_ref()).map(|task| task.spec.clone()),
            embed_image: runs(self.embed_image.as_ref()).map(|(spec, _)| spec.clone()),
            embed_boxes: runs(self.embed_boxes.as_ref()).map(|task| task.spec.clone()),
            embed_classes: detect.and_then(|task| task.classes.clone()),
        };
        let cropped = work.classify.is_some() || work.embed_boxes.is_some();
        let boxes = (cropped && !self.own.is_empty()).then(|| {
            let corners = |b: &pb::Box| [b.x1, b.y1, b.x2, b.y2].map(f64::from);
            self.own.iter().map(corners).collect()
        });
        (work, boxes)
    }
}

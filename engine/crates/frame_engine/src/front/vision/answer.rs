//! From the engine's answer for one photo to the results of the tasks that asked for it: which
//! branch failed, whose condition did not hold, and which of the engine's crop rows belongs to which
//! answered box.

use op_vision_proto::limits::MAX_RESULTS_PER_IMAGE;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{self as pb, AnalyzeResponse, Task};
use op_vision_server::refusal::Refusal;

use super::map::{
    Answered, Floors, MapFault, Region, box_vectors, branch_outcome, classes, detections, faces,
    image_vector, people, text,
};
use super::tasks::{Asked, CropTask, Miss, Slot, outcome};
use crate::pipeline::PhotoAnswer;
use crate::wire::branch_status::BranchState;

/// The results of a call, one slot a task.
#[derive(Default)]
struct Results {
    image: Option<pb::ImageInfo>,
    detect: Slot<pb::DetectResult>,
    pose: Slot<pb::PoseResult>,
    classify: Slot<pb::ClassifyResult>,
    faces: Slot<pb::FacesResult>,
    text: Slot<pb::TextResult>,
    plates: Slot<pb::PlatesResult>,
    embed_image: Slot<pb::EmbedImageResult>,
    embed_boxes: Slot<pb::EmbedBoxesResult>,
}

/// The answer of a call whose photo gave `photo`; `None` when no task was left to run. In a call of
/// one task (`one`) a task without a result is the refusal of the call, or of its item in a batch.
/// `floors` are the scores under which no line of text is answered.
///
/// # Errors
///
/// The refusal of a one-task call, or an answer of the engine that cannot be read at all.
pub(super) fn respond(
    asked: Asked,
    photo: Option<&PhotoAnswer>,
    client_ref: String,
    one: bool,
    floors: Floors,
) -> Result<AnalyzeResponse, Refusal> {
    let results = match photo {
        Some(photo) => {
            let answered = Answered::of(&photo.outputs).map_err(|e| fault(&e).refusal())?;
            let reading = Reading {
                photo,
                answered,
                floors,
            };
            reading.results(asked)
        }
        None => missed(asked),
    };
    let mut outcomes = Vec::new();
    let mut first = None;
    let mut settle = |task, miss: Option<Miss>| {
        outcomes.push(outcome(task, miss));
        first = first.or(miss);
    };
    let response = AnalyzeResponse {
        client_ref,
        image: results.image,
        detect: settled(Task::Detect, results.detect, &mut settle),
        pose: settled(Task::Pose, results.pose, &mut settle),
        classify: settled(Task::Classify, results.classify, &mut settle),
        faces: settled(Task::Faces, results.faces, &mut settle),
        text: settled(Task::Text, results.text, &mut settle),
        plates: settled(Task::Plates, results.plates, &mut settle),
        embed_image: settled(Task::EmbedImage, results.embed_image, &mut settle),
        embed_boxes: settled(Task::EmbedBoxes, results.embed_boxes, &mut settle),
        ..AnalyzeResponse::default()
    };
    match first {
        Some(miss) if one => Err(miss.refusal()),
        _ => Ok(AnalyzeResponse {
            outcomes,
            ..response
        }),
    }
}

/// The result of an asked task, its outcome handed to `settle`.
fn settled<T>(task: Task, slot: Slot<T>, settle: &mut impl FnMut(Task, Option<Miss>)) -> Option<T> {
    match slot? {
        Ok(result) => {
            settle(task, None);
            Some(result)
        }
        Err(miss) => {
            settle(task, Some(miss));
            None
        }
    }
}

/// The results of a call none of whose tasks ran.
fn missed(asked: Asked) -> Results {
    fn why<T, R>(slot: Slot<T>) -> Slot<R> {
        slot.map(|task| task.and(Err(Miss::Failed(Reason::EngineFault, None))))
    }
    Results {
        image: None,
        detect: why(asked.detect),
        pose: why(asked.pose),
        classify: why(asked.classify),
        faces: why(asked.faces),
        text: why(asked.text),
        plates: why(asked.plates),
        embed_image: why(asked.embed_image),
        embed_boxes: why(asked.embed_boxes),
    }
}

/// An answer that does not hold what the plan asked for: a defect, logged without what was seen in
/// the picture.
fn fault(why: &MapFault) -> Miss {
    match why {
        MapFault::ClassName { model, .. } => {
            tracing::error!("{model} answered a class it has no name for");
        }
        other => tracing::error!("an answer of the engine cannot be read: {other}"),
    }
    Miss::Failed(MapFault::REASON, None)
}

/// The boxes a crop task answers for: per box its row in the engine's answer, in the order of the
/// answer.
struct Rows {
    order: Vec<(usize, Region)>,
    /// The rows the engine answered, those no box is answered for included.
    count: usize,
    truncated: bool,
}

impl Rows {
    /// A region for every row of the engine, so the readers hold its count to the outputs.
    fn unnamed(&self) -> Vec<Region> {
        let blank = Region {
            area: None,
            origin: None,
        };
        vec![blank; self.count]
    }

    /// The rows of the answer, each `named` after its box.
    fn pick<T>(self, all: Vec<T>, name: impl Fn(&mut T, Region)) -> Vec<T> {
        let mut all: Vec<Option<T>> = all.into_iter().map(Some).collect();
        self.order
            .into_iter()
            .filter_map(|(row, region)| {
                let mut taken = all.get_mut(row)?.take()?;
                name(&mut taken, region);
                Some(taken)
            })
            .collect()
    }
}

fn image_info((width, height): (u32, u32)) -> pb::ImageInfo {
    pb::ImageInfo {
        width_px: i32::try_from(width).unwrap_or(i32::MAX),
        height_px: i32::try_from(height).unwrap_or(i32::MAX),
    }
}

/// The detections or the people of an answer and the engine's row of each.
type Found<R> = Slot<(R, Vec<usize>)>;

struct Reading<'a> {
    photo: &'a PhotoAnswer,
    answered: Answered<'a>,
    floors: Floors,
}

impl Reading<'_> {
    fn results(&self, asked: Asked) -> Results {
        let Asked {
            detect,
            pose,
            classify,
            faces: face_task,
            text: text_task,
            plates: plate_task,
            embed_image,
            embed_boxes,
            own,
            whole,
            conditions,
        } = asked;
        let a = &self.answered;
        let detect: Found<_> = detect.map(|task| {
            let task = task?;
            self.ran(&["detect"])?;
            detections(a, &task.labels, &task.filter).map_err(|e| fault(&e))
        });
        let holds = |task: Task| {
            let condition = conditions.iter().find(|c| c.task() == task);
            match (condition, &detect) {
                (None, _) | (_, None) => Ok(()),
                (Some(_), Some(Err(_))) => Err(Miss::DEPENDENCY),
                (Some(condition), Some(Ok((found, _)))) => found
                    .detections
                    .iter()
                    .any(|d| condition.class_names.contains(&d.class_name))
                    .then_some(())
                    .ok_or(Miss::Skipped),
            }
        };
        let pose: Found<_> = pose.map(|task| {
            let task = task?;
            holds(Task::Pose)?;
            self.ran(&["pose"])?;
            people(a, &task.labels, &task.filter).map_err(|e| fault(&e))
        });
        let classify = classify.map(|task| {
            let task = task?;
            holds(Task::Classify)?;
            let rows = self.rows(&task, &own, whole, (&detect, &pose))?;
            self.ran(&["classify_crops"])?;
            let mut result =
                classes(a, &task.named, &rows.unnamed(), rows.truncated).map_err(|e| fault(&e))?;
            result.regions = rows.pick(result.regions, |to, region| {
                (to.r#box, to.origin) = (region.area, region.origin);
            });
            Ok(result)
        });
        let faces = face_task.map(|task| {
            let task = task?;
            holds(Task::Faces)?;
            let mut branches = vec!["faces"];
            branches.extend(task.asked.identity_vectors.then_some("face_embed"));
            branches.extend(task.asked.expressions.then_some("expressions"));
            self.ran(&branches)?;
            faces(a, &task.asked, &task.made_by).map_err(|e| fault(&e))
        });
        let text = text_task.map(|task| {
            let task = task?;
            holds(Task::Text)?;
            self.ran(&["ocr"])?;
            text(a, &task.asked, self.floors, task.models).map_err(|e| fault(&e))
        });
        let plates = plate_task.map(|task| {
            let task = task?;
            holds(Task::Plates)?;
            task.result(self.photo.plates.as_ref(), detect.as_ref())
        });
        let embed_image = embed_image.map(|task| {
            let (_, space) = task?;
            holds(Task::EmbedImage)?;
            self.ran(&["embed_frame"])?;
            image_vector(a, space).map_err(|e| fault(&e))
        });
        let embed_boxes = embed_boxes.map(|task| {
            let task = task?;
            holds(Task::EmbedBoxes)?;
            let rows = self.rows(&task, &own, false, (&detect, &pose))?;
            self.ran(&["embed_crops"])?;
            let mut result = box_vectors(a, task.named, &rows.unnamed(), rows.truncated)
                .map_err(|e| fault(&e))?;
            result.vectors = rows.pick(result.vectors, |to, region| {
                (to.r#box, to.origin) = (region.area, region.origin);
            });
            Ok(result)
        });
        Results {
            image: Some(image_info(a.size)),
            detect: detect.map(|found| found.map(|(result, _)| result)),
            pose: pose.map(|found| found.map(|(result, _)| result)),
            classify,
            faces,
            text,
            plates,
            embed_image,
            embed_boxes,
        }
    }

    /// Whether every branch of a task ran. A branch the engine left out by its condition is a skipped
    /// task; one it does not report at all is a defect.
    fn ran(&self, branches: &[&str]) -> Result<(), Miss> {
        for branch in branches {
            let Some(state) = self.photo.branches.get(*branch) else {
                return Err(Miss::Failed(Reason::EngineFault, None));
            };
            if let Some(reason) = branch_outcome(state) {
                return Err(Miss::Failed(reason, None));
            }
            if matches!(state, BranchState::NotRun) {
                return Err(Miss::Skipped);
            }
        }
        Ok(())
    }

    /// The boxes of a crop task: the call's own, or the answered rows of `detect`, then of `pose`. The
    /// engine cuts its crops in the order of its own rows, those of the detector first.
    fn rows<S, N>(
        &self,
        task: &CropTask<S, N>,
        own: &[pb::Box],
        whole: bool,
        (detect, pose): (&Found<pb::DetectResult>, &Found<pb::PoseResult>),
    ) -> Result<Rows, Miss> {
        if let Some(places) = &task.own {
            let named = own.iter().enumerate().skip(places.start).take(places.len());
            let region = |at: usize, area: &pb::Box| Region {
                area: (!whole).then(|| clamped(area)),
                origin: (!whole).then(|| origin(Task::Unspecified, at)),
            };
            return Ok(Rows {
                order: named
                    .map(|(row, area)| (row, region(row - places.start, area)))
                    .collect(),
                count: own.len(),
                truncated: false,
            });
        }
        let mut order = Vec::new();
        let mut count = 0;
        match detect {
            Some(Err(_)) => return Err(Miss::DEPENDENCY),
            Some(Ok((result, rows))) => {
                let areas = result.detections.iter().map(|d| d.r#box);
                order.extend(derived(Task::Detect, count, rows, areas));
                count += self.answered.count("det_boxes").map_err(|e| fault(&e))?;
            }
            None => {}
        }
        match pose {
            None => {}
            Some(Ok((result, rows))) => {
                let areas = result.people.iter().map(|p| p.r#box);
                order.extend(derived(Task::Pose, count, rows, areas));
                count += self.answered.count("pose_boxes").map_err(|e| fault(&e))?;
            }
            // left out by its condition: it gives no rows, and the engine cut its crops all the same
            Some(Err(Miss::Skipped)) => {
                count += self.answered.count("pose_boxes").map_err(|e| fault(&e))?;
            }
            Some(Err(_)) => return Err(Miss::DEPENDENCY),
        }
        let truncated = order.len() > MAX_RESULTS_PER_IMAGE;
        order.truncate(MAX_RESULTS_PER_IMAGE);
        Ok(Rows {
            order,
            count,
            truncated,
        })
    }
}

/// The answered rows of `task`, whose crops begin at `from` in the engine's list.
fn derived<'a>(
    task: Task,
    from: usize,
    rows: &'a [usize],
    areas: impl Iterator<Item = Option<pb::Box>> + 'a,
) -> impl Iterator<Item = (usize, Region)> + 'a {
    rows.iter()
        .zip(areas)
        .enumerate()
        .map(move |(at, (row, area))| {
            let region = Region {
                area,
                origin: Some(origin(task, at)),
            };
            (from + row, region)
        })
}

pub(super) fn origin(task: Task, at: usize) -> pb::BoxOrigin {
    pb::BoxOrigin {
        task: task.into(),
        index: i32::try_from(at).unwrap_or(i32::MAX),
    }
}

/// A box the call sent, as an answer states boxes.
pub(super) fn clamped(area: &pb::Box) -> pb::Box {
    let [x1, y1, x2, y2] = [area.x1, area.y1, area.x2, area.y2].map(|v| v.clamp(0.0, 1.0));
    pb::Box { x1, y1, x2, y2 }
}

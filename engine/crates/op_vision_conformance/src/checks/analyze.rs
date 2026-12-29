//! A1 to A3: one outcome per asked task, results equal to the single-task methods', and a
//! condition that skips.

use op_vision_proto::limits::MAX_REASON_BYTES;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{
    AnalyzeRequest, AnalyzeResponse, Box as Rect, BoxOrigin, Condition, DetectSpec, Task,
    TaskOutcome, TaskState,
};
use prost::Message;

use super::{Found, Verdict, looked, not_served};
use crate::compare::{TOLERANCE, equal};
use crate::context::{Context, refused};
use crate::wire::{Answer, Call, analyze, boxes, every_task, reflect};

/// The tasks `Analyze` can ask, in the order of the contract.
const ASKABLE: [Task; 10] = [
    Task::Detect,
    Task::Pose,
    Task::Segment,
    Task::Oriented,
    Task::Classify,
    Task::Text,
    Task::Plates,
    Task::Faces,
    Task::EmbedImage,
    Task::EmbedBoxes,
];
/// The tasks a condition can skip that need no other task's rows.
const CONDITIONABLE: [Task; 4] = [Task::Pose, Task::EmbedImage, Task::Faces, Task::Segment];

fn full(context: &Context) -> AnalyzeRequest {
    every_task(context.image(), |task| context.served(task))
}

async fn ask(context: &Context, request: AnalyzeRequest) -> Result<AnalyzeResponse, String> {
    match context.answer(Call::Analyze(Box::new(request))).await? {
        Answer::Analyze(response) => Ok(*response),
        _ => Err("the answer of another method".to_owned()),
    }
}

/// The result of `task` as a message of its own type, when it is set.
fn result_of(
    context: &Context,
    response: &AnalyzeResponse,
    task: Task,
) -> Option<prost_reflect::DynamicMessage> {
    fn of<M: Message>(
        context: &Context,
        name: &str,
        m: Option<&M>,
    ) -> Option<prost_reflect::DynamicMessage> {
        reflect(&context.pool, name, m?)
    }
    match task {
        Task::Detect => of(context, "DetectResult", response.detect.as_ref()),
        Task::Pose => of(context, "PoseResult", response.pose.as_ref()),
        Task::Segment => of(context, "SegmentResult", response.segment.as_ref()),
        Task::Oriented => of(context, "OrientedResult", response.oriented.as_ref()),
        Task::Classify => of(context, "ClassifyResult", response.classify.as_ref()),
        Task::Text => of(context, "TextResult", response.text.as_ref()),
        Task::Plates => of(context, "PlatesResult", response.plates.as_ref()),
        Task::Faces => of(context, "FacesResult", response.faces.as_ref()),
        Task::EmbedImage => of(context, "EmbedImageResult", response.embed_image.as_ref()),
        Task::EmbedBoxes => of(context, "EmbedBoxesResult", response.embed_boxes.as_ref()),
        _ => None,
    }
}

fn detector_class(context: &Context) -> String {
    context
        .capability(Task::Detect)
        .and_then(|c| c.models.first())
        .and_then(|model| model.class_names.first())
        .cloned()
        .unwrap_or_default()
}

fn outcomes_and_results(
    context: &Context,
    request: &AnalyzeRequest,
    response: &AnalyzeResponse,
) -> Result<(), String> {
    // In the order of `ASKABLE`.
    let set = [
        request.detect.is_some(),
        request.pose.is_some(),
        request.segment.is_some(),
        request.oriented.is_some(),
        request.classify.is_some(),
        request.text.is_some(),
        request.plates.is_some(),
        request.faces.is_some(),
        request.embed_image.is_some(),
        request.embed_boxes.is_some(),
    ];
    let asked: Vec<Task> = ASKABLE
        .into_iter()
        .zip(set)
        .filter_map(|(task, set)| set.then_some(task))
        .collect();
    let mut answered: Vec<Task> = response.outcomes.iter().map(TaskOutcome::task).collect();
    answered.sort_by_key(|task| *task as i32);
    if answered != asked {
        return Err(format!("asked {asked:?}, outcomes for {answered:?}"));
    }
    for outcome in &response.outcomes {
        if outcome.reason.len() > MAX_REASON_BYTES {
            return Err(format!("a reason of {} bytes", outcome.reason.len()));
        }
        let set = result_of(context, response, outcome.task()).is_some();
        if set != (outcome.state() == TaskState::Ok) {
            return Err(format!(
                "{:?} is {:?} with {} result",
                outcome.task(),
                outcome.state(),
                if set { "a" } else { "no" }
            ));
        }
    }
    Ok(())
}

pub(super) async fn a1(context: &Context) -> Found {
    if !context.served(Task::Analyze) {
        return Ok(not_served("Analyze is not served"));
    }
    let request = full(context);
    let response = ask(context, request.clone()).await?;
    outcomes_and_results(context, &request, &response)?;
    let Some(other) = CONDITIONABLE.into_iter().find(|t| context.served(*t)) else {
        return Ok(Verdict::Passed);
    };
    let condition = Condition {
        task: other.into(),
        class_names: vec![detector_class(context)],
    };
    let without_detect = analyze(context.image(), |task| task == other);
    let not_asked = analyze(context.image(), |task| task == Task::Detect);
    for (mut request, what) in [
        (without_detect, "a condition with no detect"),
        (not_asked, "a condition on a task not asked"),
    ] {
        request.conditions = vec![condition.clone()];
        let answer = context.send(Call::Analyze(Box::new(request))).await;
        refused(answer, Reason::RequestMalformed, what)?;
    }
    if context.served(Task::Detect) && context.served(Task::EmbedBoxes) {
        let mut both = analyze(context.image(), |task| {
            matches!(task, Task::Detect | Task::EmbedBoxes)
        });
        both.embed_boxes.get_or_insert_default().boxes = boxes();
        let answer = context.send(Call::Analyze(Box::new(both))).await;
        refused(
            answer,
            Reason::RequestMalformed,
            "own boxes beside a detector",
        )?;
    }
    Ok(Verdict::Passed)
}

/// The rows of `detect` then `pose`, which a task with no boxes of its own works on.
fn derived(response: &AnalyzeResponse) -> Vec<(Task, usize, Rect)> {
    let detected = response.detect.iter().flat_map(|result| {
        result
            .detections
            .iter()
            .enumerate()
            .filter_map(|(i, row)| Some((Task::Detect, i, row.r#box?)))
    });
    let posed = response.pose.iter().flat_map(|result| {
        result
            .people
            .iter()
            .enumerate()
            .filter_map(|(i, row)| Some((Task::Pose, i, row.r#box?)))
    });
    detected.chain(posed).collect()
}

fn near(a: Rect, b: Rect) -> bool {
    [(a.x1, b.x1), (a.y1, b.y1), (a.x2, b.x2), (a.y2, b.y2)]
        .iter()
        .all(|(a, b)| (a - b).abs() <= TOLERANCE)
}

/// Each derived row says which row its box came from, and holds that box.
fn origins(
    method: &str,
    rows: &[(Task, usize, Rect)],
    answered: &[(Option<Rect>, Option<BoxOrigin>)],
) -> Result<(), String> {
    for (area, origin) in answered {
        let Some((area, origin)) = area.zip(*origin) else {
            return Err(format!("{method}: a derived row with no box or origin"));
        };
        let index = usize::try_from(origin.index).unwrap_or(usize::MAX);
        let source = rows
            .iter()
            .find(|(task, i, _)| *task == origin.task() && *i == index);
        if !source.is_some_and(|(_, _, from)| near(*from, area)) {
            return Err(format!(
                "{method}: the origin {:?} {index} is not the row of this box",
                origin.task()
            ));
        }
    }
    Ok(())
}

/// The single-task call that must answer what `Analyze` answered for `task`.
fn single(context: &Context, response: &AnalyzeResponse, task: Task) -> Option<Call> {
    let mut call = context.sample(task, context.image())?;
    let rows: Vec<Rect> = derived(response).iter().map(|(_, _, area)| *area).collect();
    match &mut call {
        Call::Detect(m) => m.spec = Some(DetectSpec::default()),
        Call::Classify(m) => {
            let spec = m.spec.get_or_insert_default();
            spec.boxes = rows;
            spec.top_k = 0;
            if spec.boxes.is_empty() {
                return None;
            }
        }
        Call::EmbedBoxes(m) => {
            let spec = m.spec.get_or_insert_default();
            spec.boxes = rows;
            if spec.boxes.is_empty() {
                return None;
            }
        }
        _ => {}
    }
    Some(call)
}

fn single_result(context: &Context, answer: Answer) -> Option<prost_reflect::DynamicMessage> {
    fn of(
        context: &Context,
        name: &str,
        m: Option<impl Message>,
    ) -> Option<prost_reflect::DynamicMessage> {
        reflect(&context.pool, name, &m?)
    }
    match answer {
        Answer::Detect(r) => of(context, "DetectResult", r.result),
        Answer::Pose(r) => of(context, "PoseResult", r.result),
        Answer::Segment(r) => of(context, "SegmentResult", r.result),
        Answer::Oriented(r) => of(context, "OrientedResult", r.result),
        Answer::Classify(r) => of(context, "ClassifyResult", r.result),
        Answer::Text(r) => of(
            context,
            "TextResult",
            r.pages.into_iter().next().and_then(|page| page.result),
        ),
        Answer::Plates(r) => of(context, "PlatesResult", r.result),
        Answer::Faces(r) => of(context, "FacesResult", r.result),
        Answer::EmbedImage(r) => of(context, "EmbedImageResult", r.result),
        Answer::EmbedBoxes(r) => of(context, "EmbedBoxesResult", r.result),
        _ => None,
    }
}

pub(super) async fn a2(context: &Context) -> Found {
    if !context.served(Task::Analyze) {
        return Ok(not_served("Analyze is not served"));
    }
    let response = ask(context, full(context)).await?;
    let rows = derived(&response);
    if let Some(result) = &response.classify
        && !rows.is_empty()
    {
        let answered: Vec<_> = result.regions.iter().map(|r| (r.r#box, r.origin)).collect();
        origins("Classify", &rows, &answered)?;
    }
    if let Some(result) = &response.embed_boxes {
        let answered: Vec<_> = result.vectors.iter().map(|v| (v.r#box, v.origin)).collect();
        origins("EmbedBoxes", &rows, &answered)?;
    }
    let mut checked = false;
    for task in ASKABLE {
        let Some(mine) = result_of(context, &response, task) else {
            continue;
        };
        let Some(call) = single(context, &response, task) else {
            continue;
        };
        let answer = context.answer(call).await?;
        let alone = single_result(context, answer).ok_or("a single-task answer with no result")?;
        // A derived row's origin says where its box came from, which the single call cannot.
        equal(&mine, &alone, &["origin"])
            .map_err(|why| format!("Analyze and {task:?} differ: {task:?}{why}"))?;
        checked = true;
    }
    Ok(looked(checked))
}

pub(super) async fn a3(context: &Context) -> Found {
    let served = context.served(Task::Analyze) && context.served(Task::Detect);
    let other = CONDITIONABLE.into_iter().find(|t| context.served(*t));
    let Some(other) = other.filter(|_| served) else {
        return Ok(not_served(
            "Analyze, Detect and a task to skip are not all served",
        ));
    };
    let mut request = analyze(context.image(), |task| {
        task == Task::Detect || task == other
    });
    // A score of 1.0 is one no detector gives, so nothing is found.
    let detect = request.detect.get_or_insert_default();
    detect.filter.get_or_insert_default().score_min = Some(1.0);
    request.conditions = vec![Condition {
        task: other.into(),
        class_names: vec![detector_class(context)],
    }];
    let response = ask(context, request).await?;
    let outcome = response
        .outcomes
        .iter()
        .find(|outcome| outcome.task() == other)
        .ok_or_else(|| format!("no outcome for {other:?}"))?;
    let skipped =
        outcome.state() == TaskState::Skipped && result_of(context, &response, other).is_none();
    if skipped {
        Ok(Verdict::Passed)
    } else {
        Err(format!(
            "{other:?} with a condition that cannot hold is {:?}",
            outcome.state()
        ))
    }
}

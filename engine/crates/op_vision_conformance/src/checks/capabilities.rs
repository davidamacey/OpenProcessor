//! C1 and C2: what the engine says it serves, and that it does as it says.

use op_vision_proto::limits::{
    MAX_CHUNK_BYTES, MAX_PROMPT_BOXES, MAX_PROMPT_POINTS, MAX_RESULTS_PER_IMAGE, MAX_SCORE_IMAGES,
    MAX_TEXT_IMAGES, MAX_TEXTS,
};
use op_vision_proto::v1beta1::{ModelState, Task};
use tonic::Code;

use super::{Found, Verdict, video};
use crate::context::{Context, describe};
use crate::wire::UNARY;

const CONTRACT_MAJOR: i32 = 1;

fn ensure(holds: bool, what: &str) -> Result<(), String> {
    holds.then_some(()).ok_or_else(|| what.to_owned())
}

fn limits(context: &Context) -> Result<(), String> {
    let limits = context.capabilities.limits.as_ref().ok_or("no limits")?;
    let bounded = [
        ("max_message_bytes", limits.max_message_bytes, i64::MAX),
        ("max_image_bytes", limits.max_image_bytes, i64::MAX),
        ("max_image_pixels", limits.max_image_pixels, i64::MAX),
        ("max_clip_bytes", limits.max_clip_bytes, i64::MAX),
        (
            "max_chunk_bytes",
            limits.max_chunk_bytes.into(),
            MAX_CHUNK_BYTES as i64,
        ),
        ("max_video_frames", limits.max_video_frames.into(), i64::MAX),
        (
            "max_text_images",
            limits.max_text_images.into(),
            MAX_TEXT_IMAGES as i64,
        ),
        ("max_texts", limits.max_texts.into(), MAX_TEXTS as i64),
        (
            "max_score_images",
            limits.max_score_images.into(),
            MAX_SCORE_IMAGES as i64,
        ),
        (
            "max_detections",
            limits.max_detections.into(),
            MAX_RESULTS_PER_IMAGE as i64,
        ),
        (
            "max_prompt_points",
            limits.max_prompt_points.into(),
            MAX_PROMPT_POINTS as i64,
        ),
    ];
    for (name, value, ceiling) in bounded {
        ensure(
            value > 0 && value <= ceiling,
            &format!("limit {name}: {value}"),
        )?;
    }
    // the one limit whose zero has a meaning: no model takes a box
    let boxes = limits.max_prompt_boxes;
    ensure(
        (0..=MAX_PROMPT_BOXES as i32).contains(&boxes),
        &format!("limit max_prompt_boxes: {boxes}"),
    )?;
    let seconds = |d: Option<prost_types::Duration>| d.map_or(0, |d| d.seconds);
    let (usual, longest) = (
        seconds(limits.default_deadline),
        seconds(limits.max_deadline),
    );
    ensure(usual > 0 && usual <= longest, "the deadlines of the limits")
}

pub(super) async fn c1(context: &Context) -> Found {
    let capabilities = &context.capabilities;
    ensure(
        capabilities.contract_major == CONTRACT_MAJOR,
        "contract_major is not 1",
    )?;
    let tasks: Vec<Task> = (1..).map_while(|n| Task::try_from(n).ok()).collect();
    ensure(
        capabilities.tasks.len() == tasks.len(),
        "not one entry per task",
    )?;
    for task in tasks {
        let entries: Vec<_> = capabilities
            .tasks
            .iter()
            .filter(|entry| entry.task() == task)
            .collect();
        let [entry] = entries.as_slice() else {
            return Err(format!("{task:?} appears {} times", entries.len()));
        };
        let ready = entry
            .models
            .iter()
            .any(|model| matches!(model.state(), ModelState::Loaded | ModelState::OnDemand));
        ensure(
            !entry.served || ready,
            &format!("{task:?} is served with no model loaded or on demand"),
        )?;
    }
    limits(context)?;
    let caller = capabilities
        .caller
        .as_ref()
        .is_some_and(|caller| caller.name == context.target.client);
    ensure(caller, "the caller is not the client the kit named")?;
    Ok(Verdict::Passed)
}

/// A served method is built; one that is not refuses and never answers an empty success.
fn honest(served: bool, code: Option<Code>, name: &str) -> Result<(), String> {
    match (served, code) {
        (true, Some(Code::Unimplemented)) => {
            Err(format!("{name} is marked served and answers UNIMPLEMENTED"))
        }
        (true, _) | (false, Some(Code::FailedPrecondition | Code::Unimplemented)) => Ok(()),
        (false, None) => Err(format!("{name} is marked not served and answers")),
        (false, Some(code)) => Err(format!("{name} is marked not served and answers {code:?}")),
    }
}

pub(super) async fn c2(context: &Context) -> Found {
    for task in UNARY {
        let Some(call) = context.sample(*task, context.image()) else {
            continue;
        };
        let name = call.name();
        let code = context.send(call).await.err().map(|status| status.code());
        honest(context.served(*task), code, name)?;
    }
    let run = video::junk_clip(context).await;
    if run.hung {
        return Err("AnalyzeVideo does not end".to_owned());
    }
    let served = context.served(Task::AnalyzeVideo);
    let code = run.refusal.as_ref().map(tonic::Status::code);
    honest(served, code, "AnalyzeVideo").map_err(|why| {
        let said = run.refusal.as_ref().map_or_default(describe);
        format!("{why} {said}")
    })?;
    Ok(Verdict::Passed)
}

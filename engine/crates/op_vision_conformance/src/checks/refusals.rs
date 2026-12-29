//! E1 to E4: the form of every refusal, and the refusals of an unknown name, of bytes that are no
//! image and of a message above the limit.

use std::str::FromStr;

use op_vision_proto::reason::{ERROR_DOMAIN, Reason};
use op_vision_proto::v1beta1::{ItemState, Task};
use tonic::{Code, Status};
use tonic_types::StatusExt;

use super::{Found, Verdict, image_tasks, looked, not_served, served_calls};
use crate::context::{Context, describe, refused};
use crate::wire::{Answer, Call, content};

const NO_SUCH_NAME: &str = "op-conformance-no-such-name";
/// Bytes that are no image. A fake reads the word in them.
const JUNK: &[u8] = b"fake:corrupt";

/// The codes a gRPC library answers on its own, with no `ErrorInfo`.
const LIBRARY_CODES: [Code; 6] = [
    Code::Unimplemented,
    Code::Cancelled,
    Code::DeadlineExceeded,
    Code::Unavailable,
    Code::Internal,
    Code::Unknown,
];

fn well_formed(status: &Status) -> Result<(), String> {
    let Some(info) = status.get_details_error_info() else {
        return LIBRARY_CODES
            .contains(&status.code())
            .then_some(())
            .ok_or_else(|| format!("{} with no ErrorInfo", describe(status)));
    };
    if info.domain != ERROR_DOMAIN {
        return Err(format!("the domain `{}`", info.domain));
    }
    let reason = Reason::from_str(&info.reason)
        .map_err(|_| format!("the reason `{}` is not of the list", info.reason))?;
    if status.code() != reason.code() {
        return Err(format!("{} is on {:?}", info.reason, status.code()));
    }
    if status.get_details_retry_info().is_some() != reason.retryable() {
        let said = if reason.retryable() {
            "carries no retry hint"
        } else {
            "carries a retry hint"
        };
        return Err(format!("{} {said}", info.reason));
    }
    Ok(())
}

pub(super) async fn e1(context: &Context) -> Found {
    context.refusals(|refusals| {
        if refusals.is_empty() {
            return Ok(not_served("no refusal was seen"));
        }
        refusals.iter().try_for_each(|refused| {
            well_formed(&refused.status).map_err(|why| format!("{}: {why}", refused.method))
        })?;
        Ok(Verdict::Passed)
    })
}

/// The call with a model or a space the engine does not have, and the reason it must get.
fn unknown_name(mut call: Call) -> Option<(Call, Reason)> {
    let name = NO_SUCH_NAME.to_owned();
    let reason = match &mut call {
        Call::Detect(m) => {
            m.spec.get_or_insert_default().model = name;
            Reason::ModelUnknown
        }
        Call::Pose(m) => {
            m.spec.get_or_insert_default().model = name;
            Reason::ModelUnknown
        }
        Call::Segment(m) => {
            m.spec.get_or_insert_default().model = name;
            Reason::ModelUnknown
        }
        Call::Oriented(m) => {
            m.spec.get_or_insert_default().model = name;
            Reason::ModelUnknown
        }
        Call::Classify(m) => {
            m.spec.get_or_insert_default().model = name;
            Reason::ModelUnknown
        }
        Call::Analyze(m) => {
            m.detect.as_mut()?.model = name;
            Reason::ModelUnknown
        }
        Call::EmbedImage(m) => {
            m.spec.get_or_insert_default().space = name;
            Reason::SpaceUnknown
        }
        Call::EmbedBoxes(m) => {
            m.spec.get_or_insert_default().space = name;
            Reason::SpaceUnknown
        }
        Call::EmbedText(m) => {
            m.space = name;
            Reason::SpaceUnknown
        }
        Call::Score(m) => {
            m.space = name;
            Reason::SpaceUnknown
        }
        Call::Text(_) | Call::Plates(_) | Call::Faces(_) | Call::SegmentPrompt(_) => return None,
    };
    Some((call, reason))
}

pub(super) async fn e2(context: &Context) -> Found {
    let mut checked = false;
    for (call, reason) in served_calls(context).filter_map(unknown_name) {
        let name = call.name();
        refused(context.send(call).await, reason, name)?;
        checked = true;
    }
    Ok(looked(checked))
}

/// The states and reasons of the items of a batch answer.
fn item_states(answer: &Answer) -> Vec<(ItemState, String)> {
    let states = match answer {
        Answer::Text(response) => response
            .pages
            .iter()
            .map(|page| page.status.clone().unwrap_or_default())
            .collect(),
        Answer::Score(response) => response.image_status.clone(),
        _ => Vec::new(),
    };
    states
        .into_iter()
        .map(|status| (status.state(), status.reason))
        .collect()
}

/// A batch of a good image, a bad one and a good one: only the middle one fails.
async fn bad_item(context: &Context, mut call: Call) -> Result<(), String> {
    let images = [context.image(), JUNK, context.image()].map(content);
    match &mut call {
        Call::Text(m) => m.images = images.to_vec(),
        Call::Score(m) => m.images = images.to_vec(),
        _ => return Ok(()),
    }
    let name = call.name();
    let answer = context.answer(call).await?;
    let states = item_states(&answer);
    let expected = [
        (ItemState::Ok, String::new()),
        (ItemState::Failed, Reason::ImageCorrupt.as_str().to_owned()),
        (ItemState::Ok, String::new()),
    ];
    (states == expected)
        .then_some(())
        .ok_or_else(|| format!("{name} with a bad item in the middle: {states:?}"))
}

pub(super) async fn e3(context: &Context) -> Found {
    let mut checked = false;
    for task in image_tasks(context) {
        let Some(mut call) = context.sample(task, context.image()) else {
            continue;
        };
        if matches!(task, Task::Text | Task::Score) {
            bad_item(context, call).await?;
        } else {
            call.set_image(content(JUNK));
            let name = call.name();
            refused(context.send(call).await, Reason::ImageCorrupt, name)?;
        }
        checked = true;
    }
    Ok(looked(checked))
}

pub(super) async fn e4(context: &Context) -> Found {
    let limit = context
        .capabilities
        .limits
        .as_ref()
        .and_then(|limits| usize::try_from(limits.max_message_bytes).ok())
        .ok_or("no message limit")?;
    let large = content(&vec![0u8; limit + 1]);
    let mut checked = false;
    for task in image_tasks(context) {
        let Some(mut call) = context.sample(task, context.image()) else {
            continue;
        };
        call.set_image(large.clone());
        let name = call.name();
        let status = refused(context.send(call).await, Reason::MessageTooLarge, name)?;
        if status.code() != Code::ResourceExhausted {
            return Err(format!("{name}: {}", describe(&status)));
        }
        checked = true;
    }
    Ok(looked(checked))
}

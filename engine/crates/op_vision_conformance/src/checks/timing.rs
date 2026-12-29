//! D1 and Q1: a call that is held ends at its deadline, and a caller cannot have more calls in
//! flight than it is given. Both hold calls with the fake's `hold_ms`; an engine that reads no
//! such word refuses the bytes as no image.

use std::time::{Duration, Instant};

use op_vision_proto::reason::Reason;
use tonic::Status;
use tonic_types::StatusExt;

use super::{Found, Verdict, image_tasks, looked, not_served};
use crate::context::{Context, describe, metadata_of, reason_of};
use crate::wire::{Answer, Call, content};

const HELD: &[u8] = b"fake:hold_ms=2000";
const BRIEFLY_HELD: &[u8] = b"fake:hold_ms=1000";
const DEADLINE: Duration = Duration::from_millis(200);
const ENDED_WITHIN: Duration = Duration::from_secs(1);
/// The caller's own timer runs beside the engine's, which answers a few milliseconds before it: on a
/// busy host the caller's can win. An engine that keeps deadlines wins one of these, one that does not
/// wins none.
pub(super) const TRIES: usize = 5;
const PATIENCE: Duration = Duration::from_secs(60);
/// Calls sent beyond the caller's places.
const EXTRA: usize = 4;

fn corrupt(status: &Status) -> bool {
    reason_of(status) == Reason::ImageCorrupt.as_str()
}

/// The sample of `task` over `bytes`.
fn over(context: &Context, task: op_vision_proto::v1beta1::Task, bytes: &[u8]) -> Option<Call> {
    let mut call = context.sample(task, bytes)?;
    call.set_image(content(bytes));
    Some(call)
}

/// What became of a call that is held past its deadline.
enum Held {
    /// The engine said that the deadline passed.
    Ended,
    /// The bytes were read as a picture or refused as none.
    CannotHold,
    /// It did not end the call, or too late; the text says how.
    NotEnded(String),
}

async fn hold(context: &Context, call: Call) -> Result<Held, String> {
    let name = call.name();
    let began = Instant::now();
    let answer = context.send_as(&context.me(), call, DEADLINE).await;
    let took = began.elapsed();
    let status = match answer {
        Ok(Answer::Text(_) | Answer::Score(_)) => return Ok(Held::CannotHold),
        Ok(_) => return Err(format!("{name}: a held call was answered")),
        Err(status) if corrupt(&status) => return Ok(Held::CannotHold),
        Err(status) => status,
    };
    if reason_of(&status) != Reason::Deadline.as_str() {
        return Ok(Held::NotEnded(format!(
            "{name}: the engine did not end the call: {}",
            describe(&status)
        )));
    }
    if took >= ENDED_WITHIN {
        return Ok(Held::NotEnded(format!(
            "{name}: a held call ended after {took:?}"
        )));
    }
    Ok(Held::Ended)
}

pub(super) async fn d1(context: &Context) -> Found {
    let mut checked = false;
    for task in image_tasks(context) {
        let Some(call) = over(context, task, HELD) else {
            continue;
        };
        let mut held = hold(context, call.clone()).await?;
        for _ in 1..TRIES {
            if !matches!(held, Held::NotEnded(_)) {
                break;
            }
            held = hold(context, call.clone()).await?;
        }
        match held {
            Held::Ended => {}
            Held::CannotHold => {
                return Ok(not_served(
                    "client-side only: the engine cannot hold a call",
                ));
            }
            Held::NotEnded(why) => return Err(why),
        }
        if let Some(next) = context.sample(task, context.image()) {
            context.answer(next).await?;
        }
        checked = true;
    }
    Ok(looked(checked))
}

/// Sends `count` of the same call at once.
async fn at_once(
    context: &Context,
    call: &Call,
    count: usize,
) -> Result<Vec<Result<(), Status>>, String> {
    let metadata = metadata_of(&context.me()).map_err(|error| error.to_string())?;
    let sent: Vec<_> = (0..count)
        .map(|_| {
            let (call, metadata, mut client) = (call.clone(), metadata.clone(), context.client());
            tokio::spawn(
                async move { call.send(&mut client, metadata, PATIENCE).await.map(|_| ()) },
            )
        })
        .collect();
    let mut ended = Vec::with_capacity(count);
    for handle in sent {
        ended.push(handle.await.map_err(|error| error.to_string())?);
    }
    Ok(ended)
}

pub(super) async fn q1(context: &Context) -> Found {
    let Some(places) = context.places() else {
        return Ok(not_served(
            "the caller's places are not a number the kit can fill",
        ));
    };
    let Some(task) = image_tasks(context).next() else {
        return Ok(looked(false));
    };
    let Some(held) = over(context, task, BRIEFLY_HELD) else {
        return Ok(looked(false));
    };
    let name = held.name();
    let ended = at_once(context, &held, places + EXTRA).await?;
    let limit = Reason::ClientInFlightLimit.as_str();
    let mut extra = None;
    let mut unheld = false;
    for status in ended.into_iter().filter_map(Result::err) {
        context.keep(name, &status);
        if reason_of(&status) == limit {
            extra = Some(status);
        } else if corrupt(&status) {
            unheld = true;
        } else {
            return Err(format!("{name} among many: {}", describe(&status)));
        }
    }
    let Some(extra) = extra else {
        if unheld {
            return Ok(not_served(
                "the engine cannot hold a call, so its places were never all taken",
            ));
        }
        return Err(format!(
            "{} calls in flight and none was refused with {limit}",
            places + EXTRA
        ));
    };
    let Some(hint) = extra
        .get_details_retry_info()
        .and_then(|info| info.retry_delay)
    else {
        return Err(format!("{limit} carries no retry hint"));
    };
    tokio::time::sleep(hint.min(PATIENCE)).await;
    if let Some(next) = context.sample(task, context.image()) {
        context.answer(next).await?;
    }
    Ok(Verdict::Passed)
}

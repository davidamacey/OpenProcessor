//! I1 and I2: no answer without the secret, and no class above the caller's.

use std::str::FromStr;
use std::time::Duration;

use op_vision_proto::metadata::QueueClass;
use op_vision_proto::reason::Reason;

use super::{Found, Verdict, video};
use crate::context::{Context, Identity, describe, refused};
use crate::wire::UNARY;

const DEADLINE: Duration = Duration::from_secs(10);
const STRANGER: &str = "op-conformance-stranger";
const NO_SUCH_CLASS: &str = "urgent";

/// Holds that every method refuses `who` with `reason`.
async fn every_method_refuses(
    context: &Context,
    who: &Identity,
    reason: Reason,
    what: &str,
) -> Result<(), String> {
    let capabilities = context.capabilities_as(who).await;
    refused(capabilities, reason, &format!("Capabilities {what}"))?;
    for task in UNARY {
        let Some(call) = context.sample(*task, context.image()) else {
            continue;
        };
        let name = format!("{} {what}", call.name());
        let answer = context.send_as(who, call, DEADLINE).await;
        refused(answer, reason, &name)?;
    }
    let run = context
        .video(who, video::junk_parts(), Some(DEADLINE))
        .await;
    match run.refusal {
        Some(status) => {
            refused::<()>(Err(status), reason, &format!("AnalyzeVideo {what}")).map(|_| ())
        }
        None => Err(format!(
            "AnalyzeVideo {what}: not refused, expected {}",
            reason.as_str()
        )),
    }
}

pub(super) async fn i1(context: &Context) -> Found {
    let me = context.me();
    let strangers = [
        (
            "with no secret",
            Identity {
                secret: None,
                ..me.clone()
            },
        ),
        (
            "with a wrong secret",
            Identity {
                secret: Some(format!("{}-not", context.target.secret)),
                ..me.clone()
            },
        ),
        (
            "by an unknown client",
            Identity {
                client: STRANGER.to_owned(),
                ..me
            },
        ),
    ];
    for (what, who) in strangers {
        every_method_refuses(context, &who, Reason::CredentialsRefused, what).await?;
    }
    Ok(Verdict::Passed)
}

pub(super) async fn i2(context: &Context) -> Found {
    let caller = context.capabilities.caller.clone().unwrap_or_default();
    let most = QueueClass::from_str(&caller.max_queue_class)
        .map_err(|error| format!("the caller's class: {error}"))?;
    let as_class = |class: &str| Identity {
        class: Some(class.to_owned()),
        ..context.me()
    };
    every_method_refuses(
        context,
        &as_class(NO_SUCH_CLASS),
        Reason::QueueClassUnknown,
        "with an unknown class",
    )
    .await?;
    if !QueueClass::Live.outranks(most) {
        return Ok(Verdict::Passed);
    }
    every_method_refuses(
        context,
        &as_class(QueueClass::Live.as_str()),
        Reason::QueueClassNotAllowed,
        "with a class above the caller's",
    )
    .await?;
    // The caller's own class is still accepted.
    context
        .capabilities_as(&as_class(most.as_str()))
        .await
        .map_err(|status| format!("the caller's own class: {}", describe(&status)))?;
    Ok(Verdict::Passed)
}

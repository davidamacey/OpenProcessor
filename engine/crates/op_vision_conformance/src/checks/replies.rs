//! R1 and R2: the caller's reference comes back, and the same request gets the same answer.

use super::{Found, looked, served_calls};
use crate::compare::equal;
use crate::context::Context;

const REFERENCE: &str = "conformance-r1";

pub(super) async fn r1(context: &Context) -> Found {
    let mut checked = false;
    for mut call in served_calls(context) {
        REFERENCE.clone_into(call.client_ref_mut());
        let name = call.name();
        let answer = context.answer(call).await?;
        if answer.client_ref() != REFERENCE {
            return Err(format!("{name} echoes `{}`", answer.client_ref()));
        }
        checked = true;
    }
    Ok(looked(checked))
}

pub(super) async fn r2(context: &Context) -> Found {
    let mut checked = false;
    for call in served_calls(context) {
        let name = call.name();
        let first = context.answer(call.clone()).await?;
        let second = context.answer(call).await?;
        let pair = first
            .dynamic(&context.pool)
            .zip(second.dynamic(&context.pool));
        let (first, second) = pair.ok_or("an answer the descriptors do not read")?;
        equal(&first, &second, &[]).map_err(|why| format!("{name} twice: {name}{why}"))?;
        checked = true;
    }
    Ok(looked(checked))
}

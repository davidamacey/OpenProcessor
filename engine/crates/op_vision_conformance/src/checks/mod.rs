//! The checks and the one table that lists them. A check is a function named after its id in the
//! file of its group; a test fails when such a function is not in the table.

mod analyze;
mod batches;
mod bounds;
mod capabilities;
mod geometry;
mod identity;
mod keys;
mod layer1;
mod masks;
mod names;
mod plates;
mod refusals;
mod replies;
mod sampling;
mod timing;
mod vectors;
mod video;

use std::future::Future;
use std::pin::Pin;

use op_vision_proto::v1beta1::Task;
use prost_reflect::DynamicMessage;

use crate::context::Context;
use crate::report::{CheckResult, Outcome, Report};
use crate::wire::{Call, UNARY, reflect};

/// How a check ended when nothing was wrong.
pub(crate) enum Verdict {
    Passed,
    /// Nothing to look at, with what stands in the way.
    NotServed(Option<String>),
}

/// A check's end: the error is what did not hold.
pub(crate) type Found = Result<Verdict, String>;

type Run = for<'a> fn(&'a Context) -> Pin<Box<dyn Future<Output = Found> + 'a>>;

struct Check {
    id: &'static str,
    applies_to: &'static str,
    run: Run,
}

/// A check as the table calls it.
fn boxed<'a, F: Future<Output = Found> + 'a>(
    check: impl FnOnce(&'a Context) -> F,
    context: &'a Context,
) -> Pin<Box<dyn Future<Output = Found> + 'a>> {
    Box::pin(check(context))
}

macro_rules! check {
    ($id:literal, $applies_to:literal, $module:ident::$function:ident) => {
        Check {
            id: $id,
            applies_to: $applies_to,
            run: |context| boxed($module::$function, context),
        }
    };
}

/// In the order they run. V4 is after every check that needs the caller's places, because an engine
/// that fails it keeps them; E1 is last, because it looks at every refusal seen.
const CHECKS: [Check; 42] = [
    check!("C1", "Capabilities", capabilities::c1),
    check!("C2", "every method", capabilities::c2),
    check!("I1", "every method", identity::i1),
    check!("I2", "every method", identity::i2),
    check!("E2", "models and spaces", refusals::e2),
    check!("E3", "image methods", refusals::e3),
    check!("E4", "image methods", refusals::e4),
    check!("B1", "bounded fields", bounds::b1),
    check!("D1", "unary methods", timing::d1),
    check!("R1", "every method", replies::r1),
    check!("R2", "every method", replies::r2),
    check!("G1", "clamped geometry", geometry::g1),
    check!("G2", "unclamped geometry", geometry::g2),
    check!("N1", "class names", names::n1),
    check!("S1", "vectors", vectors::s1),
    check!("S2", "one image space", vectors::s2),
    check!("T1", "batches", batches::t1),
    check!("X1", "rows per request item", batches::x1),
    check!("MK1", "masks of a prompt", masks::mk1),
    check!("MK2", "exclude points", masks::mk2),
    check!("MK3", "malformed prompts", masks::mk3),
    check!("MK4", "mask and box", masks::mk4),
    check!("MK5", "prompts with a box", masks::mk5),
    check!("MK6", "prompt models", masks::mk6),
    check!("K1", "file keys", keys::k1),
    check!("K2", "mounts of file keys", keys::k2),
    check!("Q1", "calls in flight", timing::q1),
    check!("A1", "Analyze outcomes", analyze::a1),
    check!("A2", "Analyze results", analyze::a2),
    check!("A3", "Analyze conditions", analyze::a3),
    check!("V1", "video events", video::v1),
    check!("V2", "video chunks", video::v2),
    check!("V3", "video size", video::v3),
    check!("V5", "video deadline", video::v5),
    check!("P1", "video plates", video::p1),
    check!("P2", "plates of vehicles", plates::p2),
    check!("M1", "video range", sampling::m1),
    check!("M2", "every video frame", sampling::m2),
    check!("M3", "video in parts", sampling::m3),
    check!("L1", "tensor layer", layer1::l1),
    check!("V4", "video cancel", video::v4),
    check!("E1", "every refusal", refusals::e1),
];

pub(crate) async fn run(context: &Context, only: &[String]) -> Report {
    let mut results = Vec::new();
    for check in &CHECKS {
        if !only.is_empty() && !only.iter().any(|id| id == check.id) {
            continue;
        }
        let (outcome, note) = match (check.run)(context).await {
            Ok(Verdict::Passed) => (Outcome::Passed, None),
            Ok(Verdict::NotServed(note)) => (Outcome::NotServed, note),
            Err(why) => (Outcome::Failed(why), None),
        };
        results.push(CheckResult {
            id: check.id,
            applies_to: check.applies_to,
            outcome,
            note,
        });
    }
    Report { results }
}

/// Nothing to look at, for the reason given.
pub(crate) fn not_served(why: &str) -> Verdict {
    Verdict::NotServed(Some(why.to_owned()))
}

/// `Passed` when the check looked at something.
pub(crate) fn looked(at_something: bool) -> Verdict {
    if at_something {
        Verdict::Passed
    } else {
        not_served("no served task gives anything to look at")
    }
}

/// A valid request of every served unary method, over the first image.
pub(crate) fn served_calls(context: &Context) -> impl Iterator<Item = Call> {
    UNARY
        .iter()
        .filter(|task| context.served(**task))
        .filter_map(|task| context.sample(*task, context.image()))
}

/// The served unary methods that take an image.
pub(crate) fn image_tasks(context: &Context) -> impl Iterator<Item = Task> {
    UNARY
        .iter()
        .copied()
        .filter(|task| *task != Task::EmbedText && context.served(*task))
}

/// The answers of every served method over every image, and the events of the clip, for the checks
/// that hold for any answer.
pub(crate) async fn sampled(context: &Context) -> Result<Vec<DynamicMessage>, String> {
    let mut answers = Vec::new();
    let no_descriptor = || "an answer the contract's descriptors do not read".to_owned();
    for image in &context.inputs.images {
        for task in UNARY.iter().filter(|task| context.served(**task)) {
            if let Some(call) = context.sample(*task, image) {
                let answer = context.answer(call).await?;
                answers.push(answer.dynamic(&context.pool).ok_or_else(no_descriptor)?);
            }
        }
    }
    for event in video::events_of_clip(context).await? {
        let message = op_vision_proto::v1beta1::AnalyzeVideoResponse { event: Some(event) };
        answers.push(
            reflect(&context.pool, "AnalyzeVideoResponse", &message).ok_or_else(no_descriptor)?,
        );
    }
    Ok(answers)
}

#[cfg(test)]
mod tests {
    use super::CHECKS;

    #[test]
    fn every_check_function_is_in_the_table() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/checks");
        let mut defined = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.ends_with("mod.rs") {
                continue;
            }
            let source = std::fs::read_to_string(path).unwrap();
            for part in source.split("pub(super) async fn ").skip(1) {
                let name = part.split('(').next().unwrap();
                defined.push(name.to_uppercase());
            }
        }
        defined.sort();
        let mut listed: Vec<String> = CHECKS.iter().map(|c| c.id.to_owned()).collect();
        listed.sort();
        assert_eq!(defined, listed);
    }
}

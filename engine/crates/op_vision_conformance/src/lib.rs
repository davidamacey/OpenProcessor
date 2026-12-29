//! The conformance kit of `op.vision.v1beta1`: thirty-five checks that hold any implementation of
//! the contract to the form and the rules of its answers. It cannot say whether a detection is right:
//! that needs the real models and their recorded answers.
//!
//! | Module | Concern |
//! |---|---|
//! | `target` | the engine under test and who the kit says it is |
//! | `context` | the calls, and every refusal seen |
//! | `wire` | the unary methods as one type |
//! | `compare`, `walk` | two answers against each other; every message of one answer |
//! | `checks` | the checks, one file per group, and the table that lists them |
//! | `report` | the outcome per check |
#![forbid(unsafe_code)]

mod checks;
mod compare;
mod context;
mod report;
mod target;
mod walk;
mod wire;

/// The client of the tensor layer, for check L1.
mod tensor {
    #![expect(
        clippy::allow_attributes_without_reason,
        clippy::all,
        clippy::pedantic,
        clippy::nursery,
        dead_code,
        reason = "generated code"
    )]
    tonic::include_proto!("inference");
}

pub use report::{CheckResult, Outcome, Report};
pub use target::{Inputs, Options, SetupError, Target};

/// Runs the checks of `options` against `target` and reports what held.
///
/// # Errors
///
/// The engine cannot be reached or does not answer its capabilities, or the inputs are not usable.
/// A check that fails is in the report, not an error.
pub async fn run(target: Target, inputs: Inputs, options: Options) -> Result<Report, SetupError> {
    let context = context::Context::connect(target, inputs, options.layer_1).await?;
    Ok(checks::run(&context, &options.only).await)
}

//! What `permodel_timing_device` takes from the environment, so that a timing sitting edits no
//! source. A value that cannot be read is refused by the variable's name, never replaced by the
//! default.

use gpu_parity::inputs::optional;

/// A comma-separated list of batch sizes, timed by every table in place of its own.
const BATCHES_VAR: &str = "OP_PERMODEL_BATCHES";
/// `both` or `rust`.
const EXECUTORS_VAR: &str = "OP_PERMODEL_EXECUTORS";

/// Which executors a table times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Executors {
    /// The native kernels, the TensorRT engine, and the comparison of their answers.
    Both,
    /// The native kernels alone.
    Rust,
}

fn parse_executors(value: &str) -> Result<Executors, String> {
    match value {
        "both" => Ok(Executors::Both),
        "rust" => Ok(Executors::Rust),
        other => Err(format!("{EXECUTORS_VAR}=`{other}`: not `both` or `rust`")),
    }
}

fn parse_batches(value: &str) -> Result<Vec<usize>, String> {
    value
        .split(',')
        .map(|part| match part.trim().parse::<usize>() {
            Ok(batch) if batch > 0 => Ok(batch),
            _ => Err(format!(
                "{BATCHES_VAR}=`{value}`: `{part}` is not a batch size above 0"
            )),
        })
        .collect()
}

/// The executors `OP_PERMODEL_EXECUTORS` names, `None` when it is not set.
///
/// # Panics
///
/// On a value that is neither `both` nor `rust`.
pub fn executors() -> Option<Executors> {
    optional(EXECUTORS_VAR).map(|value| parse_executors(&value).unwrap_or_else(|e| panic!("{e}")))
}

/// The batch sizes `OP_PERMODEL_BATCHES` lists, `None` when it is not set.
///
/// # Panics
///
/// On a part that is not a number above 0.
pub fn batches() -> Option<Vec<usize>> {
    optional(BATCHES_VAR).map(|value| parse_batches(&value).unwrap_or_else(|e| panic!("{e}")))
}

/// `wanted` without the sizes above `max_batch` (the model's `max_batch_size`), which its sessions
/// refuse; each one left out is printed as a `NOTE` line.
///
/// # Panics
///
/// When none is left: a run that times nothing must not pass.
pub fn fitting(wanted: &[usize], max_batch: usize, model: &str) -> Vec<usize> {
    let (fit, over): (Vec<usize>, Vec<usize>) = wanted
        .iter()
        .copied()
        .partition(|&batch| batch <= max_batch);
    for batch in over {
        println!("NOTE|{model}|batch {batch} is above max_batch_size {max_batch}: not timed");
    }
    assert!(
        !fit.is_empty(),
        "{model}: no batch of {wanted:?} is within its max_batch_size {max_batch}"
    );
    fit
}

// not a device test: reads text
#[test]
fn a_batch_list_is_read_and_a_bad_one_is_refused_by_name() {
    assert_eq!(parse_batches("1, 2,16"), Ok(vec![1, 2, 16]));
    for bad in ["", "0", "8,x", "1,,2", "-1"] {
        let refused = parse_batches(bad).expect_err(bad);
        assert!(refused.starts_with(BATCHES_VAR), "{refused}");
    }
}

// not a device test: reads text
#[test]
fn an_executor_choice_is_both_or_rust_and_nothing_else() {
    assert_eq!(parse_executors("both"), Ok(Executors::Both));
    assert_eq!(parse_executors("rust"), Ok(Executors::Rust));
    for bad in ["", "tensorrt", "Both", "rust "] {
        let refused = parse_executors(bad).expect_err(bad);
        assert!(refused.starts_with(EXECUTORS_VAR), "{refused}");
    }
}

// not a device test: sorts numbers
#[test]
fn a_batch_above_the_model_is_left_out() {
    assert_eq!(fitting(&[1, 8, 16, 32], 16, "m"), [1, 8, 16]);
}

// not a device test: sorts numbers
#[test]
#[should_panic(expected = "no batch")]
fn a_run_with_no_batch_left_does_not_pass() {
    fitting(&[8, 16], 1, "m");
}

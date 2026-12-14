//! The inputs of the device tests, read in one place so that a missing one fails the test.
//!
//! A device test needs a card and often data that is not in the repository (a converted model, a
//! folder of photos, a list of clips). Cargo has no runtime "skip": a test that returns early is
//! reported as passed, and a gate run then shows green for a path that never ran. So a device test
//! reads every input here, and a missing one panics with `missing input <VAR>: <what it is>`;
//! the test is also `#[ignore]`d (or its target needs the `kernels` feature), so an ordinary
//! `cargo test` reports it as ignored, never as passed.
//!
//! This module uses only `std`; the crate stays CUDA-free (`half`, `serde`, `thiserror`, `toml`), so a test of an
//! `op_*` crate can read its inputs through it too (its layering row then lists `gpu_parity`).
//!
//! The card itself is an input: [`require_gpu_switch`] fails unless `CUDAKIT_REQUIRE_GPU=1`, the
//! one switch of the device tests (`scripts/test/gpu_device_tests.sh` sets it).
//! `scripts/codegen/check_device_tests.py` fails a device test that reads an `OP_` variable
//! without this module.

use std::path::PathBuf;

/// The switch that says this run is meant to use the card.
pub const GPU_SWITCH: &str = "CUDAKIT_REQUIRE_GPU";

/// The value of the environment variable `var`.
///
/// # Panics
///
/// When `var` is not set (or not text): `missing input <var>: <what>`.
#[must_use]
pub fn required(var: &str, what: &str) -> String {
    std::env::var(var).unwrap_or_else(|_| panic!("missing input {var}: {what}"))
}

/// [`required`] as a path.
///
/// # Panics
///
/// When `var` is not set.
#[must_use]
pub fn required_path(var: &str, what: &str) -> PathBuf {
    PathBuf::from(required(var, what))
}

/// A tuning knob that has a default: its value when set.
#[must_use]
pub fn optional(var: &str) -> Option<String> {
    std::env::var(var).ok()
}

/// Fails the test unless `CUDAKIT_REQUIRE_GPU=1`.
///
/// # Panics
///
/// When the switch is not `1`.
pub fn require_gpu_switch() {
    assert!(
        std::env::var_os(GPU_SWITCH).is_some_and(|v| v == "1"),
        "missing input {GPU_SWITCH}: set it to 1 to run a device test on the card \
         (scripts/test/gpu_device_tests.sh does)"
    );
}

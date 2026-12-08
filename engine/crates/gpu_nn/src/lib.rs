//! Launchers and blocks of the engine's neural-network kernels, on cudakit.
//!
//! The device code is `engine/kernels/op-nn-kernels`, built offline by `cargo xtask kernels build`
//! into the `gpu_kernels_ptx_<tier>` crates; [`kernels`] embeds it and opens it through
//! `cudakit::Runtime`. Plan: `docs/design/v080_rust/00_plan.md` section 4.1 (`gpu_nn`).

#![forbid(unsafe_code)]

pub mod kernels;

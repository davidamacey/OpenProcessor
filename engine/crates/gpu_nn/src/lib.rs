//! Launchers and blocks of the engine's neural-network kernels, on cudakit.
//!
//! The device code is `engine/kernels/op-nn-kernels`, built offline by `cargo xtask kernels build`
//! into the `gpu_kernels_ptx_<tier>` crates; [`kernels`] embeds it and opens it through
//! `cudakit::Runtime`. [`mod@reference`] holds the host side of every kernel: the f64 oracle and the
//! FP32 emulation of the kernel as written, which the numerics tests judge against the tolerance
//! rows of `engine/kernels/tolerances.toml`. Plan: `docs/design/v080_rust/00_plan.md` section 4.1
//! (`gpu_nn`).

#![deny(unsafe_code)]

pub mod kernels;
pub mod net;
pub mod reference;
pub mod shape;

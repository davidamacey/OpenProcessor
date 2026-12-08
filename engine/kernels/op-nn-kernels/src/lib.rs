// SPDX-License-Identifier: AGPL-3.0-or-later
//! cuda-oxide device kernels of the OpenProcessor GPU engine (`gpu_nn`).
//!
//! Each area is a module behind its own feature, compiled by `cargo xtask kernels build` into its
//! own PTX module (`<area>.<tier>.ptx` in the `gpu_kernels_ptx_<tier>` crates) plus
//! exact-architecture cubins. Entry names carry the area prefix, because the host looks kernels up
//! by name; `engine/kernels/manifest.toml` lists every entry, and `cargo xtask kernels check`
//! fails when that list and the `#[kernel]` functions of an area differ.
//!
//! The baseline variant of an area targets `sm_75` with no tier feature; a higher variant turns on
//! `tier-sm80` or `tier-sm120`. Every variant of an area exports the same kernels with the same
//! parameters, because the host picks one variant at run time.
//!
//! cuda-oxide passes every `&[T]` and `DisjointSlice<T>` parameter as two PTX parameters, a device
//! pointer and a `u64` element count; the host launchers push both.

#[cfg(feature = "ncopy")]
pub mod ncopy;

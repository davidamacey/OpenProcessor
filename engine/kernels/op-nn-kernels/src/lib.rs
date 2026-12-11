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
//! Storage is FP16 (travelling as `u16` bits, entries ending `_f16`) or FP32 (`_f32`); arithmetic
//! is FP32, and an FP16 store rounds once. The host reference and emulation of every kernel is in
//! `gpu_nn::reference`, its launcher in `gpu_nn::kernels`, its tolerance row in
//! `engine/kernels/tolerances.toml`.
//!
//! cuda-oxide passes every `&[T]` and `DisjointSlice<T>` parameter as two PTX parameters, a device
//! pointer and a `u64` element count; the host launchers push both.

#![feature(f16)]

pub mod common;

#[cfg(feature = "anchor")]
pub mod anchor;
#[cfg(feature = "attn")]
pub mod attn;
#[cfg(feature = "clip")]
pub mod clip;
#[cfg(feature = "conv")]
pub mod conv;
#[cfg(feature = "convmma")]
pub mod convmma;
#[cfg(feature = "elementwise")]
pub mod elementwise;
#[cfg(any(feature = "conv", feature = "convmma"))]
pub mod first;
#[cfg(feature = "gelu")]
pub mod gelu;
#[cfg(feature = "ncopy")]
pub mod ncopy;
#[cfg(feature = "ocr16")]
pub mod ocr16;
#[cfg(feature = "norm")]
pub mod norm;
#[cfg(feature = "obb")]
pub mod obb;
#[cfg(feature = "track")]
pub mod track;
#[cfg(feature = "vprep")]
pub mod vprep;
#[cfg(feature = "vit16")]
pub mod vit16;
#[cfg(feature = "yolo")]
pub mod yolo;

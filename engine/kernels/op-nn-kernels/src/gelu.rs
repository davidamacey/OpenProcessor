// SPDX-License-Identifier: Apache-2.0
//! Exact-erf GELU, `nn.GELU()` with its default `approximate="none"`.
//!
//! cuBLASLt's GELU epilogue is the tanh approximation, so the exact one is a kernel.
//!
//! # Why libdevice, and why its own area
//!
//! PyTorch's CUDA kernel computes `x * 0.5 * (1 + erf(x * M_SQRT1_2))` in FP32 and rounds once to
//! FP16, with CUDA's `erff`, which is libdevice's `__nv_erff`. Calling the same function with the
//! same FP32 expression makes this kernel equal PyTorch's table bit for bit, including the
//! negative tail where `1 + erf` cancels and an ulp of `erf` moves the FP16 result; a port of
//! another `erff` differs there. cuda-oxide has no Rust intrinsic for `erf`, but resolves a
//! declared `__nv_` symbol against libdevice. A libdevice call changes how cuda-oxide links an
//! area (its `compiler/lowering-pipeline.md`, "If the lowered module calls CUDA libdevice"), so
//! the GELU lives in its own area and the others keep the plain `llc` path.
//!
//! If the device leg finds this kernel off PyTorch's FP16 table, the fallbacks are, in order, a
//! device port of `libm`'s `erff` and a 65,536-entry table built on the host.
//!
//! Source: `engine/kernels/ot-whisper-kernels/src/wgelu.rs` of the sibling transcription project
//! (`release/v0.8.0`, commit `748d2d78e`, Apache-2.0), on elements instead of packed pairs and
//! with an FP32 entry.

use cuda_device::{DisjointSlice, device, kernel, thread};

use crate::common::Act;

unsafe extern "C" {
    /// libdevice's single-precision error function, CUDA's `erff`.
    fn __nv_erff(x: f32) -> f32;
}

/// PyTorch's `GeluCUDAKernelImpl` expression for one FP32 value.
#[inline(always)]
fn gelu(x: f32) -> f32 {
    // SAFETY: `__nv_erff` is a pure libdevice function defined for every `f32`.
    let erf = unsafe { __nv_erff(x * core::f32::consts::FRAC_1_SQRT_2) };
    x * 0.5 * (1.0 + erf)
}

#[device]
fn run<A: Act>(x: &mut DisjointSlice<A>) {
    if let Some(slot) = x.get_mut(thread::index_1d()) {
        *slot = A::store(gelu((*slot).load()));
    }
}

/// GELU in place over FP16 values; one thread per element, any 1-D grid that covers `x`.
#[kernel]
pub fn gelu_erf_f16(mut x: DisjointSlice<u16>) {
    run(&mut x);
}

/// GELU in place over FP32 values; one thread per element, any 1-D grid that covers `x`.
#[kernel]
pub fn gelu_erf_f32(mut x: DisjointSlice<f32>) {
    run(&mut x);
}

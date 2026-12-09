//! FP16 weights, made from the FP32 file at load (`weights` module docs: one file serves every
//! precision). The conversion itself, and the refusal of a weight FP16 cannot hold, are
//! [`gpu_nn::net::half`]'s; this module says which of this crate's tensors are dense convolution
//! weights.
//!
//! Only the dense convolution weights go to FP16, because only the tensor-core convolution (K1)
//! reads FP16 weights: the depthwise filters, the linear layer and every bias keep FP32 until
//! their FP16 kernels exist. The layout is the one [`super::layout`] made: `[oc][ky][kx][wc]`
//! with the input-channel stride `wc` a multiple of 8 and zero padding, so a row of the GEMM's
//! `B` matrix is a whole number of 16-byte `cp.async` segments.

use gpu_nn::net::fp16::Fp16Program;
use gpu_nn::net::half;
pub use gpu_nn::net::half::{HalfError, Stored};

use crate::arch::{WeightLayout, WeightPlan};

/// `host` (re-laid, in `plan` order) with the dense convolution weights as FP16.
///
/// # Errors
///
/// [`HalfError::OutOfRange`] for a weight FP16 cannot hold, [`HalfError::Count`] when the lists
/// differ.
pub fn to_fp16(plan: &[WeightPlan], host: Vec<Vec<f32>>) -> Result<Vec<Stored>, HalfError> {
    if plan.len() != host.len() {
        return Err(HalfError::Count {
            values: host.len(),
            planned: plan.len(),
        });
    }
    plan.iter()
        .zip(host)
        .map(|(w, values)| match w.layout {
            WeightLayout::Dense { .. } => half::to_bits(&w.name, &values).map(Stored::F16),
            _ => Ok(Stored::F32(values)),
        })
        .collect()
}

/// The weights of the FP16 program: every tensor it reads as FP16 stored as FP16 and every other as
/// FP32, so the uploaded bytes are the ones its launchers read.
///
/// # Errors
///
/// As [`half::for_program`].
pub fn for_program(
    fp: &Fp16Program,
    plan: &[WeightPlan],
    host: Vec<Vec<f32>>,
) -> Result<Vec<Stored>, HalfError> {
    let names: Vec<&str> = plan.iter().map(|w| w.name.as_str()).collect();
    half::for_program(fp, &names, host)
}

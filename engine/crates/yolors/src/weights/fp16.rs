//! FP16 weights, made from the FP32 file at load (`weights` module docs: one file serves every
//! precision).
//!
//! Only the dense convolution weights go to FP16, because only the tensor-core convolution (K1)
//! reads FP16 weights: the depthwise filters, the linear layer and every bias keep FP32 until
//! their FP16 kernels exist. The layout is the one [`super::layout`] made: `[oc][ky][kx][wc]`
//! with the input-channel stride `wc` a multiple of 8 and zero padding, so a row of the GEMM's
//! `B` matrix is a whole number of 16-byte `cp.async` segments. The conversion rounds to nearest
//! even (IEEE binary16) and refuses a value that does not fit: a finite weight above 65504 would
//! become infinity and poison every output it reaches.

use half::f16;

use crate::arch::{WeightLayout, WeightPlan};

/// One weight tensor as the kernels read it.
#[derive(Debug, Clone, PartialEq)]
pub enum Stored {
    /// FP32 values.
    F32(Vec<f32>),
    /// FP16 bits.
    F16(Vec<u16>),
}

impl Stored {
    /// Elements.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16(v) => v.len(),
        }
    }

    /// Bytes the tensor takes on the card.
    #[must_use]
    pub fn bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * 4,
            Self::F16(v) => v.len() * 2,
        }
    }

    /// Whether the tensor is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Why a weight could not be stored as FP16.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum HalfError {
    /// A weight is NaN, infinite or past the largest FP16.
    #[error("tensor `{name}`: element {index} is {value}, which FP16 cannot hold")]
    OutOfRange {
        /// The tensor.
        name: String,
        /// The element.
        index: usize,
        /// Its FP32 value.
        value: f32,
    },
    /// The dense layout's channel stride is not a multiple of 8 (a 16-byte row).
    #[error("tensor `{name}`: channel stride {wc} is not a multiple of 8")]
    Unaligned {
        /// The tensor.
        name: String,
        /// The stride.
        wc: usize,
    },
    /// The values and the plan disagree.
    #[error("{0} tensors for {1} planned")]
    Count(usize, usize),
}

/// `host` (re-laid, in `plan` order) with the dense convolution weights as FP16.
///
/// # Errors
///
/// [`HalfError::OutOfRange`] for a weight FP16 cannot hold, [`HalfError::Unaligned`] for a dense
/// layout whose channel stride is not a multiple of 8, [`HalfError::Count`] when the lists differ.
pub fn to_fp16(plan: &[WeightPlan], host: Vec<Vec<f32>>) -> Result<Vec<Stored>, HalfError> {
    if plan.len() != host.len() {
        return Err(HalfError::Count(host.len(), plan.len()));
    }
    plan.iter()
        .zip(host)
        .map(|(w, values)| match w.layout {
            WeightLayout::Dense { wc } => {
                if !wc.is_multiple_of(8) {
                    return Err(HalfError::Unaligned {
                        name: w.name.clone(),
                        wc,
                    });
                }
                values
                    .iter()
                    .enumerate()
                    .map(|(index, v)| {
                        let h = f16::from_f32(*v);
                        if h.is_finite() {
                            Ok(h.to_bits())
                        } else {
                            Err(HalfError::OutOfRange {
                                name: w.name.clone(),
                                index,
                                value: *v,
                            })
                        }
                    })
                    .collect::<Result<Vec<u16>, _>>()
                    .map(Stored::F16)
            }
            _ => Ok(Stored::F32(values)),
        })
        .collect()
}

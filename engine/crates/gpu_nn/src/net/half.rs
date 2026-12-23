//! FP16 weights, made from the FP32 file at load (one file serves every precision).
//!
//! Which tensor goes to FP16 is the [`Fp16Program`]'s decision ([`Fp16Program::weight_formats`]): the
//! dense and first-layer convolution weights, because only the tensor-core kernels read FP16 weights;
//! the depthwise filters, the slopes, the linear layers and every bias keep FP32. A family crate lays
//! its tensors out for the kernels (a dense weight is `[oc][ky][kx][wc]` with the input-channel stride
//! `wc` a multiple of 8 and zero padding, so a row of the GEMM's `B` matrix is a whole number of
//! 16-byte `cp.async` segments) and hands the values here in the order of the program's weights. The
//! conversion rounds to nearest even (IEEE binary16) and refuses a value that does not fit: a finite
//! weight above 65504 would become infinity and poison every output it reaches, so the tensor is named
//! and the caller decides (the FP32 path serves it).

use gpu_runtime::parallel;
use half::f16;

use super::fp16::{Format, Fp16Program};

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
    /// The values, the names and the program's weights disagree in number.
    #[error("{values} tensors for {planned} planned")]
    Count {
        /// Tensors given.
        values: usize,
        /// Weights the program reads.
        planned: usize,
    },
}

/// `values` as FP16 bits, or the first element FP16 cannot hold.
///
/// # Errors
///
/// [`HalfError::OutOfRange`] naming `name`.
pub fn to_bits(name: &str, values: &[f32]) -> Result<Vec<u16>, HalfError> {
    values
        .iter()
        .enumerate()
        .map(|(index, v)| {
            let h = f16::from_f32(*v);
            if h.is_finite() {
                Ok(h.to_bits())
            } else {
                Err(HalfError::OutOfRange {
                    name: name.to_owned(),
                    index,
                    value: *v,
                })
            }
        })
        .collect()
}

/// The weights of `fp` as the kernels read them: the ones the program reads as FP16 converted, the
/// others kept. `names` and `host` are in the order of the program's weights.
///
/// # Errors
///
/// [`HalfError::OutOfRange`] naming a weight FP16 cannot hold, [`HalfError::Count`] when the lists
/// and the program differ in length.
pub fn for_program(
    fp: &Fp16Program,
    names: &[&str],
    host: Vec<Vec<f32>>,
) -> Result<Vec<Stored>, HalfError> {
    let planned = fp.weight_formats.len();
    if names.len() != planned || host.len() != planned {
        return Err(HalfError::Count {
            values: host.len().min(names.len()),
            planned,
        });
    }
    let work = names.iter().zip(host).zip(&fp.weight_formats).collect();
    parallel::map(work, |((name, values), format)| match format {
        Format::F16 => to_bits(name, &values).map(Stored::F16),
        Format::F32 => Ok(Stored::F32(values)),
    })
    .into_iter()
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_fp16_cannot_hold_is_refused_by_tensor_and_element() {
        assert_eq!(to_bits("w", &[1.0, -2.0]).expect("fits"), [0x3C00, 0xC000]);
        for bad in [65_520.0, f32::INFINITY, f32::NAN] {
            match to_bits("stem.weight", &[0.5, bad]) {
                Err(HalfError::OutOfRange { name, index, .. }) => {
                    assert_eq!((name.as_str(), index), ("stem.weight", 1));
                }
                other => panic!("{bad}: {other:?}"),
            }
        }
        // The largest FP16 is held.
        assert!(to_bits("w", &[65_504.0]).is_ok());
    }

    #[test]
    fn a_stored_tensor_says_its_bytes() {
        assert_eq!(Stored::F16(vec![0; 3]).bytes(), 6);
        assert_eq!(Stored::F32(vec![0.0; 3]).bytes(), 12);
        assert!(Stored::F32(Vec::new()).is_empty());
    }
}

//! The weights a session holds on the card, at the one precision it serves.
//!
//! An FP32 session holds the FP32 tensors. An FP16 session holds what its program reads
//! ([`Fp16Program::weight_formats`]): the FP16 tensors converted at load and the FP32 tensors of its
//! head island (the class heads, the biases, the depthwise filters), nothing else. No FP32 copy of
//! an FP16 tensor is uploaded: FP16 sessions are overflow-safe by construction and a flagged image
//! fails ([`super::PrecisionError::NonFinite`]) instead of running again on another copy.
//!
//! Generic over the device, so the accounting is proved on `gpu_runtime`'s fake card.

use std::sync::Arc;

use gpu_runtime::weights::HostTensor;
use gpu_runtime::{DeviceBackend, ModelId, ResidentTensor, WeightStore, parallel};

use super::PrecisionError;
use crate::net::fp16::Fp16Program;
use crate::net::half::{HalfError, Stored, for_program};

/// The weights of a session resident through `store` (a tensor two models share is resident once),
/// in the program's order: FP32 for an FP32 session (`fp` is `None`), the formats of `fp` for an
/// FP16 one. `labels` are the store labels of `host`, the FP32 values laid out for the kernels.
///
/// # Errors
///
/// [`PrecisionError::Half`] naming a weight FP16 cannot hold or lists of another length than the
/// program's; [`PrecisionError::Store`] for a tensor the store refused.
pub fn resident_weights<D: DeviceBackend>(
    store: &WeightStore<D>,
    owner: &ModelId,
    fp: Option<&Fp16Program>,
    labels: &[&str],
    host: Vec<Vec<f32>>,
) -> Result<Vec<Arc<ResidentTensor<D>>>, PrecisionError> {
    let stored = match fp {
        Some(fp) => for_program(fp, labels, host)?,
        None if labels.len() == host.len() => host.into_iter().map(Stored::F32).collect(),
        None => {
            return Err(HalfError::Count {
                values: host.len().min(labels.len()),
                planned: labels.len().max(host.len()),
            }
            .into());
        }
    };
    let tensors = parallel::map(stored, |stored| match stored {
        Stored::F16(bits) => HostTensor::f16(&bits),
        Stored::F32(values) => HostTensor::f32(&values),
    });
    labels
        .iter()
        .zip(&tensors)
        .map(|(label, tensor)| Ok(store.load_host(owner, label, tensor)?))
        .collect()
}

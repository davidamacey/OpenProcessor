//! The weight store: tensors resident on the card once, whoever uses them (plan 6.3).
//!
//! Tensors are **content-addressed**: the key is the SHA-256 of the tensor's bytes (the per-tensor
//! digest `model.json` carries), its dtype and its shape. Two models that carry the same tensor
//! (PE Core at two input sizes, a detector shared by the photo and video paths) share one copy on
//! the card; the copy is freed when the last model holding it drops it. Loading
//!
//! 1. reads the tensor from the mapped safetensors file (no copy),
//! 2. **hashes it and refuses a mismatch**, naming both digests (fail closed),
//! 3. returns the resident copy when there is one, else leases its bytes from the governor
//!    (a refusal carries the budget arithmetic) and stages it through pinned memory.
//!
//! Residency is counted by `Arc`: a [`ResidentTensor`] owns its device buffer and its governor
//! lease, so dropping the last `Arc` frees both, in that order of fields.

mod file;

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

pub use file::{Sha256Digest, WeightFile};
pub use safetensors::Dtype;
use safetensors::tensor::TensorView;

use crate::GpuError;
use crate::device::DeviceBackend;
use crate::governor::{EvictingGovernor, Lease, ModelId, VramError};
use crate::staging::{PinnedPool, TransferSink, Upload};

/// A tensor a family made at load, as the bytes the card gets and their digest. Making one hashes
/// it, which is most of the host's work for a large model, so a family makes its tensors on several
/// threads ([`crate::parallel::map`]) and hands them to [`WeightStore::load_host`] one by one.
#[derive(Debug)]
pub struct HostTensor {
    dtype: Dtype,
    len: usize,
    bytes: Vec<u8>,
    digest: Sha256Digest,
}

impl HostTensor {
    /// `values` as an F32 tensor.
    #[must_use]
    pub fn f32(values: &[f32]) -> Self {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self::new(Dtype::F32, values.len(), bytes)
    }

    /// `bits` (FP16 values as `u16` bits) as an F16 tensor.
    #[must_use]
    pub fn f16(bits: &[u16]) -> Self {
        let bytes = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self::new(Dtype::F16, bits.len(), bytes)
    }

    fn new(dtype: Dtype, len: usize, bytes: Vec<u8>) -> Self {
        let digest = Sha256Digest::of(&bytes);
        Self {
            dtype,
            len,
            bytes,
            digest,
        }
    }
}

/// Why a tensor did not load.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum WeightError {
    /// A weight file could not be opened or mapped.
    #[error("{}: {source}", path.display())]
    Io {
        /// The file.
        path: PathBuf,
        /// The operating system's answer.
        source: std::io::Error,
    },
    /// A weight file is not valid safetensors.
    #[error("{}: not a valid safetensors file: {message}", path.display())]
    Format {
        /// The file.
        path: PathBuf,
        /// The parser's message.
        message: String,
    },
    /// A digest is not 64 hex digits.
    #[error("`{0}` is not a SHA-256 digest of 64 hex digits")]
    BadDigest(String),
    /// A tensor named by the manifest is not in the file.
    #[error("tensor `{0}` is not in the weight file")]
    Missing(String),
    /// The tensor's bytes are not the ones the manifest declares.
    #[error("tensor `{tensor}`: manifest declares sha256 {declared}, the file holds {actual}")]
    HashMismatch {
        /// The tensor name.
        tensor: String,
        /// The digest the manifest declares.
        declared: Sha256Digest,
        /// The digest of the bytes read.
        actual: Sha256Digest,
    },
    /// The governor refused the tensor's bytes.
    #[error("tensor `{tensor}`: {source}")]
    Vram {
        /// The tensor name.
        tensor: String,
        /// Why the lease was refused.
        source: VramError,
    },
    /// The card or the staging path failed.
    #[error("tensor `{tensor}`: {source}")]
    Gpu {
        /// The tensor name.
        tensor: String,
        /// What failed.
        source: GpuError,
    },
}

/// What identifies a tensor on the card.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct TensorKey {
    digest: Sha256Digest,
    dtype: Dtype,
    shape: Vec<usize>,
}

/// A tensor resident on the card. Its memory and its lease go when the last `Arc` drops.
pub struct ResidentTensor<D: DeviceBackend> {
    // Field order is drop order: the buffer is freed before its lease is given back.
    buffer: D::Buffer,
    _lease: Lease,
    digest: Sha256Digest,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: usize,
}

impl<D: DeviceBackend> fmt::Debug for ResidentTensor<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResidentTensor")
            .field("digest", &self.digest)
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl<D: DeviceBackend> ResidentTensor<D> {
    /// The device memory holding the tensor's raw bytes.
    #[must_use]
    pub fn buffer(&self) -> &D::Buffer {
        &self.buffer
    }

    /// The content address.
    #[must_use]
    pub fn digest(&self) -> Sha256Digest {
        self.digest
    }

    /// The element type.
    #[must_use]
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// The shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Size in bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// The content-addressed store of one card (module docs).
pub struct WeightStore<D: DeviceBackend> {
    dev: Arc<D>,
    gov: Arc<EvictingGovernor>,
    staging: Arc<PinnedPool<D, Upload>>,
    sink: Arc<dyn TransferSink>,
    block_wait: Duration,
    resident: Mutex<BTreeMap<TensorKey, Weak<ResidentTensor<D>>>>,
}

impl<D: DeviceBackend> fmt::Debug for WeightStore<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightStore")
            .field("resident_tensors", &self.resident_tensors())
            .finish_non_exhaustive()
    }
}

impl<D: DeviceBackend> WeightStore<D> {
    /// A store that stages through `staging` and leases from `gov`; `block_wait` bounds the wait
    /// for a staging block.
    #[must_use]
    pub fn new(
        dev: Arc<D>,
        gov: Arc<EvictingGovernor>,
        staging: Arc<PinnedPool<D, Upload>>,
        sink: Arc<dyn TransferSink>,
        block_wait: Duration,
    ) -> Self {
        Self {
            dev,
            gov,
            staging,
            sink,
            block_wait,
            resident: Mutex::default(),
        }
    }

    /// Where the engine's copies are counted: a session that reads its outputs through its own
    /// pinned block reports them here too, so the transfer metrics see every copy.
    #[must_use]
    pub fn sink(&self) -> &Arc<dyn TransferSink> {
        &self.sink
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<TensorKey, Weak<ResidentTensor<D>>>> {
        self.resident.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Tensors with a live holder.
    #[must_use]
    pub fn resident_tensors(&self) -> usize {
        self.lock()
            .values()
            .filter(|w| w.strong_count() > 0)
            .count()
    }

    /// Bytes of the tensors with a live holder (`op_frame_engine_weight_store_bytes`).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.lock()
            .values()
            .filter_map(Weak::upgrade)
            .map(|t| t.bytes as u64)
            .sum()
    }

    /// The workspace leased for the load of `owner` is on the card: a session says so as soon as
    /// it has allocated its arena, so that the rest of the load, its weights first, is checked
    /// against the free memory as it is and not with the arena counted a second time.
    pub fn workspace_allocated(&self, owner: &ModelId) {
        self.gov.settle(owner);
    }

    /// The tensor `name` a family made at load (re-laid, converted, a table) rather than read from a
    /// file, resident on the card. Its digest is of the bytes it holds, so it is keyed, shared and
    /// freed like one of a file.
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub fn load_host(
        &self,
        owner: &ModelId,
        name: &str,
        tensor: &HostTensor,
    ) -> Result<Arc<ResidentTensor<D>>, WeightError> {
        let view = TensorView::new(tensor.dtype, vec![tensor.len], &tensor.bytes).map_err(|e| {
            WeightError::Format {
                path: PathBuf::from(name),
                message: e.to_string(),
            }
        })?;
        self.resident_or_upload(owner, name, &view, tensor.digest)
    }

    /// The tensor `name` of `view`, resident on the card, verified against `declared`.
    ///
    /// The bytes are always hashed, even when a resident copy exists: the manifest's claim about
    /// *this* file is what is checked, and the copy is only reused once it holds. The store's lock
    /// is held across the upload, so two loads of one tensor never upload it twice.
    ///
    /// # Errors
    ///
    /// [`WeightError::HashMismatch`] naming both digests; [`WeightError::Vram`] when the governor
    /// refuses the bytes; [`WeightError::Gpu`] when the card or staging fails.
    pub fn load(
        &self,
        owner: &ModelId,
        name: &str,
        view: &TensorView<'_>,
        declared: Sha256Digest,
    ) -> Result<Arc<ResidentTensor<D>>, WeightError> {
        let actual = Sha256Digest::of(view.data());
        if actual != declared {
            return Err(WeightError::HashMismatch {
                tensor: name.to_owned(),
                declared,
                actual,
            });
        }
        self.resident_or_upload(owner, name, view, declared)
    }

    /// The resident copy of the tensor of `view` whose bytes hash to `digest`, uploaded when none
    /// is held. The caller has the digest of these very bytes: [`Self::load`] by checking a file's
    /// claim, a [`HostTensor`] by computing it, so the bytes are hashed
    /// once (a second hash of bytes just hashed proves nothing, and a new OCR shape re-supplies
    /// every weight of its network: about 0.5 s of SHA-256 per load on a CPU without SHA
    /// instructions).
    fn resident_or_upload(
        &self,
        owner: &ModelId,
        name: &str,
        view: &TensorView<'_>,
        digest: Sha256Digest,
    ) -> Result<Arc<ResidentTensor<D>>, WeightError> {
        let key = TensorKey {
            digest,
            dtype: view.dtype(),
            shape: view.shape().to_vec(),
        };
        let mut resident = self.lock();
        if let Some(tensor) = resident.get(&key).and_then(Weak::upgrade) {
            return Ok(tensor);
        }
        resident.retain(|_, w| w.strong_count() > 0);
        let tensor = Arc::new(self.upload(owner, name, view, key.clone())?);
        resident.insert(key, Arc::downgrade(&tensor));
        Ok(tensor)
    }

    fn upload(
        &self,
        owner: &ModelId,
        name: &str,
        view: &TensorView<'_>,
        key: TensorKey,
    ) -> Result<ResidentTensor<D>, WeightError> {
        let gpu = |source| WeightError::Gpu {
            tensor: name.to_owned(),
            source,
        };
        let data = view.data();
        let lease = self
            .gov
            .lease_weights(owner, data.len() as u64)
            .map_err(|source| WeightError::Vram {
                tensor: name.to_owned(),
                source,
            })?;
        let mut buffer = self.dev.alloc(data.len()).map_err(gpu)?;
        self.staging
            .upload_all(data, &mut buffer, self.block_wait, self.sink.as_ref())
            .map_err(gpu)?;
        Ok(ResidentTensor {
            buffer,
            _lease: lease,
            digest: key.digest,
            dtype: key.dtype,
            shape: key.shape,
            bytes: data.len(),
        })
    }
}

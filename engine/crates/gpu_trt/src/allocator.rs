//! The GPU allocator TensorRT gets (`IRuntime::setGpuAllocator`: "All GPU memory acquired will use this
//! allocator"): every allocation is a weights lease from the VRAM governor plus device memory from the
//! caller, held until TensorRT frees it (plan 09 section 3.3, "Weights").
//!
//! A refused lease answers null, so the deserialization fails, and the refusal is kept for the caller
//! to report as the governor's out-of-budget error ([`gpu_runtime::LoadError::Vram`] through
//! `From<TrtError>`). The allocator must be thread safe ("How TensorRT Works", Threading: TensorRT may
//! allocate from worker threads).
//!
//! **Alignment.** `IGpuAllocator::allocate` (TensorRT 11.5 C++ API) says the alignment asked for is
//! zero or a power of two "not exceeding the alignment guaranteed by cudaMalloc". On the card TensorRT
//! 11.5.0.63 asked 512 bytes for an engine's weights (10 Dec 2026 device check, RTX 3080 Ti), more than
//! the 256 bytes the CUDA documentation promises for `cudaMalloc`. So any power of two up to
//! [`MAX_ALIGNMENT`] is served: a block whose address misses it is given back and taken again padded
//! by the alignment, with the lease covering the padding. A non-power of two, a larger alignment and a
//! null block are refused.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gpu_runtime::{EvictingGovernor, GpuError, Lease, ModelId};

use crate::errors::AllocError;

/// The largest alignment served: 2 MiB, the CUDA driver's large-page granularity. TensorRT has
/// asked for 512 bytes.
pub const MAX_ALIGNMENT: u64 = 1 << 21;

/// Device memory for TensorRT, given by the caller (the frame engine allocates on its card through
/// `gpu_runtime::DeviceBackend`). Must be thread safe.
pub trait DeviceMemory: Send + Sync + 'static {
    /// `bytes` of device memory.
    ///
    /// # Errors
    ///
    /// The device could not allocate it ([`GpuError::OutOfMemory`] when it is full).
    fn allocate(&self, bytes: u64) -> Result<DeviceBlock, GpuError>;
}

/// A block of device memory: its address, and whatever frees it when dropped.
pub struct DeviceBlock {
    address: u64,
    _owner: Box<dyn Send>,
}

impl DeviceBlock {
    /// A block at `address`, kept alive (and freed on drop) by `owner`.
    pub fn new(address: u64, owner: impl Send + 'static) -> Self {
        Self {
            address,
            _owner: Box::new(owner),
        }
    }

    /// Where the block starts on the device.
    pub fn address(&self) -> u64 {
        self.address
    }
}

impl fmt::Debug for DeviceBlock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceBlock")
            .field("address", &format_args!("{:#x}", self.address))
            .finish_non_exhaustive()
    }
}

/// One live allocation. Fields drop in order: the memory is freed before its lease is released.
struct Grant {
    _block: DeviceBlock,
    lease: Lease,
}

/// The weights allocator of one model's runtime (module docs).
pub struct Allocator {
    governor: Arc<EvictingGovernor>,
    model: ModelId,
    memory: Arc<dyn DeviceMemory>,
    live: Mutex<HashMap<u64, Grant>>,
    refusal: Mutex<Option<AllocError>>,
}

impl fmt::Debug for Allocator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Allocator")
            .field("model", &self.model)
            .field("live_bytes", &self.live_bytes())
            .finish_non_exhaustive()
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // Every update is one insert, remove or replace, so a panic elsewhere leaves no half-written state.
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Allocator {
    /// Allocations for `model`, leased from `governor`, from `memory`.
    pub fn new(
        governor: Arc<EvictingGovernor>,
        model: ModelId,
        memory: Arc<dyn DeviceMemory>,
    ) -> Self {
        Self {
            governor,
            model,
            memory,
            live: Mutex::default(),
            refusal: Mutex::default(),
        }
    }

    /// The model the leases are for.
    pub fn model(&self) -> &ModelId {
        &self.model
    }

    /// Bytes TensorRT holds now.
    pub fn live_bytes(&self) -> u64 {
        lock(&self.live)
            .values()
            .map(|g| g.lease.bytes())
            .fold(0, u64::saturating_add)
    }

    /// [`EvictingGovernor::settle`] for the model the leases are for.
    pub(crate) fn workspace_allocated(&self) {
        self.governor.settle(&self.model);
    }

    /// Allocations TensorRT holds now.
    #[cfg(any(test, feature = "test-support"))]
    pub fn live_allocations(&self) -> usize {
        lock(&self.live).len()
    }

    /// `IGpuAllocator::allocateAsync`: the address, or 0 (null) with the refusal kept.
    pub(crate) fn allocate(&self, size: u64, alignment: u64) -> u64 {
        match self.try_allocate(size, alignment) {
            Ok(address) => address,
            Err(refusal) => {
                tracing::warn!(model = %self.model, size, alignment, %refusal, "TensorRT allocation refused");
                *lock(&self.refusal) = Some(refusal);
                0
            }
        }
    }

    fn try_allocate(&self, size: u64, alignment: u64) -> Result<u64, AllocError> {
        if alignment > MAX_ALIGNMENT || (alignment != 0 && !alignment.is_power_of_two()) {
            return Err(AllocError::Alignment { alignment });
        }
        let align = alignment.max(1);
        let (mut lease, mut block) = self.grant(size)?;
        if !block.address().is_multiple_of(align) {
            // Given back before the padded block is taken, so the budget never holds both.
            drop((block, lease));
            let padded = size
                .checked_add(align - 1)
                .ok_or(AllocError::Alignment { alignment })?;
            (lease, block) = self.grant(padded)?;
        }
        if block.address() == 0 {
            return Err(AllocError::Null);
        }
        let address = block.address().next_multiple_of(align);
        lock(&self.live).insert(
            address,
            Grant {
                _block: block,
                lease,
            },
        );
        Ok(address)
    }

    /// A lease and the device memory of `bytes`.
    fn grant(&self, bytes: u64) -> Result<(Lease, DeviceBlock), AllocError> {
        let lease = self.governor.lease_weights(&self.model, bytes)?;
        let block = self
            .memory
            .allocate(bytes)
            .map_err(|source| AllocError::Device { bytes, source })?;
        Ok((lease, block))
    }

    /// `IGpuAllocator::deallocateAsync`: frees the block and releases its lease; `false` for an
    /// address this allocator did not give.
    pub(crate) fn deallocate(&self, address: u64) -> bool {
        let grant = lock(&self.live).remove(&address);
        grant.is_some()
    }

    /// The device memory callback panicked during an allocation.
    pub(crate) fn note_panic(&self) {
        *lock(&self.refusal) = Some(AllocError::Panicked);
    }

    /// Forget an earlier refusal (before a call).
    pub(crate) fn clear_refusal(&self) {
        lock(&self.refusal).take();
    }

    /// The refusal of the last failed allocation, if any since [`Self::clear_refusal`].
    pub(crate) fn take_refusal(&self) -> Option<AllocError> {
        lock(&self.refusal).take()
    }
}

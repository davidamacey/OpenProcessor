//! The scratch arena: K slots of planned activation memory shared by every model on the card.
//!
//! A forward pass takes one slot for its duration and addresses its tensors inside it by the
//! offsets of its [`crate::MemoryPlan`], so the activations of a batch are never allocated per
//! call. K comes from the footprint table of the deployment: K = 1 serialises the models of a tiny
//! card, a bigger card runs K models at once. Every slot is as large as the largest plan of any
//! loaded model ([`ScratchArena::ensure`]); the arena holds one governor lease for all K slots, so
//! a load that would not fit is refused before anything is allocated (plan 6.3).

use std::fmt;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::GpuError;
use crate::device::DeviceBackend;
use crate::governor::{EvictingGovernor, Lease, ModelId, VramError};
use crate::planner::ALIGNMENT;

/// Why the arena could not serve a request.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ArenaError {
    /// The arena needs at least one slot.
    #[error("a scratch arena needs at least one slot")]
    NoSlots,
    /// The slots do not fit the budget.
    #[error("scratch arena: {0}")]
    Vram(#[from] VramError),
    /// The device refused an allocation.
    #[error("scratch arena: {0}")]
    Gpu(#[from] GpuError),
    /// A slot size does not fit the address space.
    #[error("{slots} slots of {bytes} bytes do not fit the address space")]
    TooLarge {
        /// Slot count.
        slots: usize,
        /// Bytes per slot.
        bytes: u64,
    },
    /// Every slot stayed busy for the whole wait.
    #[error("no scratch slot came free within {waited:?}")]
    Busy {
        /// How long the caller waited.
        waited: Duration,
    },
}

struct State<D: DeviceBackend> {
    slot_bytes: u64,
    free: Vec<D::Buffer>,
    busy: usize,
    /// Held while the slots exist; dropped before a resize takes the new one.
    lease: Option<Lease>,
}

struct Inner<D: DeviceBackend> {
    dev: Arc<D>,
    gov: Arc<EvictingGovernor>,
    owner: ModelId,
    slots: usize,
    state: Mutex<State<D>>,
    changed: Condvar,
}

impl<D: DeviceBackend> Inner<D> {
    fn lock(&self) -> MutexGuard<'_, State<D>> {
        // Every update is a push, a pop or a counter step, so a poisoned state is whole.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// K scratch slots on one card (module docs). Clones share the slots.
pub struct ScratchArena<D: DeviceBackend>(Arc<Inner<D>>);

impl<D: DeviceBackend> Clone for ScratchArena<D> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<D: DeviceBackend> fmt::Debug for ScratchArena<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let st = self.0.lock();
        f.debug_struct("ScratchArena")
            .field("slots", &self.0.slots)
            .field("slot_bytes", &st.slot_bytes)
            .field("busy", &st.busy)
            .finish_non_exhaustive()
    }
}

impl<D: DeviceBackend> ScratchArena<D> {
    /// An arena of `slots` slots with no memory yet; the first [`Self::ensure`] sizes it.
    ///
    /// # Errors
    ///
    /// [`ArenaError::NoSlots`] for zero slots.
    pub fn new(dev: Arc<D>, gov: Arc<EvictingGovernor>, slots: usize) -> Result<Self, ArenaError> {
        if slots == 0 {
            return Err(ArenaError::NoSlots);
        }
        Ok(Self(Arc::new(Inner {
            dev,
            gov,
            owner: ModelId::new("scratch-arena"),
            slots,
            state: Mutex::new(State {
                slot_bytes: 0,
                free: Vec::new(),
                busy: 0,
                lease: None,
            }),
            changed: Condvar::new(),
        })))
    }

    /// Slots in the arena.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.0.slots
    }

    /// Bytes of each slot now.
    #[must_use]
    pub fn slot_bytes(&self) -> u64 {
        self.0.lock().slot_bytes
    }

    /// Slots in use now (`op_frame_engine_scratch_slots_busy`).
    #[must_use]
    pub fn busy_slots(&self) -> usize {
        self.0.lock().busy
    }

    /// Make every slot at least `bytes` large (a request of nothing is one [`ALIGNMENT`]). A bigger size waits up to `wait` for every slot to
    /// come back, then swaps the old slots for new ones; when the new ones are refused the old
    /// size is restored, so a refused load changes nothing.
    ///
    /// # Errors
    ///
    /// [`ArenaError::Busy`] when a slot stayed in use; [`ArenaError::Vram`] when the budget or the
    /// device cannot hold the slots; [`ArenaError::Gpu`] when an allocation failed.
    pub fn ensure(&self, bytes: u64, wait: Duration) -> Result<(), ArenaError> {
        // A model that owns its activations plans no scratch, but its runner still takes a slot
        // for every unit, so a plan of nothing asks for one allocation unit.
        let bytes = if bytes == 0 { ALIGNMENT } else { bytes };
        let start = Instant::now();
        let mut st = self.0.lock();
        if bytes <= st.slot_bytes {
            return Ok(());
        }
        while st.busy > 0 {
            let left = wait.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(ArenaError::Busy { waited: wait });
            }
            st = self
                .0
                .changed
                .wait_timeout(st, left)
                .map_or_else(|e| e.into_inner().0, |(guard, _)| guard);
        }
        let old = st.slot_bytes;
        st.free.clear();
        st.lease = None;
        st.slot_bytes = 0;
        match self.fill(&mut st, bytes) {
            Ok(()) => Ok(()),
            Err(e) => {
                if old > 0 && self.fill(&mut st, old).is_err() {
                    tracing::error!(old, "the scratch arena could not restore its old size");
                }
                Err(e)
            }
        }
    }

    /// Lease and allocate `slots` buffers of `bytes` into `st`.
    fn fill(&self, st: &mut State<D>, bytes: u64) -> Result<(), ArenaError> {
        let too_large = ArenaError::TooLarge {
            slots: self.0.slots,
            bytes,
        };
        let each = usize::try_from(bytes).map_err(|_| too_large)?;
        let total = bytes
            .checked_mul(self.0.slots as u64)
            .ok_or(ArenaError::TooLarge {
                slots: self.0.slots,
                bytes,
            })?;
        let lease = self.0.gov.lease_workspace(&self.0.owner, total)?;
        let free = (0..self.0.slots)
            .map(|_| self.0.dev.alloc(each))
            .collect::<Result<Vec<_>, _>>()?;
        st.free = free;
        st.lease = Some(lease);
        st.slot_bytes = bytes;
        Ok(())
    }

    /// Take a slot, waiting up to `wait` while every slot is in use.
    ///
    /// # Errors
    ///
    /// [`ArenaError::Busy`] when none came free in time; [`ArenaError::NoSlots`] while the arena
    /// has no memory (nothing was ensured yet, or a resize could not be restored).
    pub fn acquire(&self, wait: Duration) -> Result<ScratchSlot<D>, ArenaError> {
        let start = Instant::now();
        let mut st = self.0.lock();
        loop {
            if st.slot_bytes == 0 {
                return Err(ArenaError::NoSlots);
            }
            if let Some(buffer) = st.free.pop() {
                st.busy += 1;
                let bytes = st.slot_bytes;
                return Ok(ScratchSlot {
                    arena: Arc::clone(&self.0),
                    buffer: Some(buffer),
                    bytes,
                });
            }
            let left = wait.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(ArenaError::Busy { waited: wait });
            }
            st = self
                .0
                .changed
                .wait_timeout(st, left)
                .map_or_else(|e| e.into_inner().0, |(guard, _)| guard);
        }
    }
}

/// One slot of the arena, held for one forward pass; it goes back when dropped.
pub struct ScratchSlot<D: DeviceBackend> {
    arena: Arc<Inner<D>>,
    /// `None` only while `drop` hands it back.
    buffer: Option<D::Buffer>,
    bytes: u64,
}

impl<D: DeviceBackend> fmt::Debug for ScratchSlot<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScratchSlot")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl<D: DeviceBackend> ScratchSlot<D> {
    /// Bytes the slot holds.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The slot's device memory.
    #[must_use]
    pub fn buffer(&self) -> Option<&D::Buffer> {
        self.buffer.as_ref()
    }

    /// The slot's device memory, for kernel launches.
    pub fn buffer_mut(&mut self) -> Option<&mut D::Buffer> {
        self.buffer.as_mut()
    }
}

impl<D: DeviceBackend> Drop for ScratchSlot<D> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let mut st = self.arena.lock();
            st.free.push(buffer);
            st.busy = st.busy.saturating_sub(1);
            drop(st);
            self.arena.changed.notify_all();
        }
    }
}

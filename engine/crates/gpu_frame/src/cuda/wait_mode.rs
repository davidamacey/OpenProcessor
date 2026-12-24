//! How the host threads wait for the card: the scheduling flag of the primary context.

use std::fmt;

use cudakit::cudarc::driver::sys;

use super::{Context, CudaError};

/// What a thread does while it waits for a stream or for the whole context
/// (`cuStreamSynchronize`, `cuCtxSynchronize`).
///
/// It does not cover a wait on an event: `cuEventSynchronize` follows the event's own flag and
/// busy-waits on an event made without `CU_EVENT_BLOCKING_SYNC`, as
/// [`Event::synchronize`](super::Event::synchronize) does in every mode (CUDA Driver API, "Event
/// Management": <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html>).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WaitMode {
    /// The driver's own choice (`CU_CTX_SCHED_AUTO`): it spins, and yields only when the process
    /// has more active contexts than the host has logical processors.
    #[default]
    Auto,
    /// The thread sleeps until the card is done (`CU_CTX_SCHED_BLOCKING_SYNC`): no core is burned,
    /// and each wait pays the wake-up.
    Block,
    /// The thread spins (`CU_CTX_SCHED_SPIN`): the shortest wait, at the price of one core per
    /// waiting thread.
    Spin,
}

impl WaitMode {
    /// The flag to set, or `None` to leave the context as the driver made it.
    fn flag(self) -> Option<sys::CUctx_flags> {
        match self {
            Self::Auto => None,
            Self::Block => Some(sys::CUctx_flags::CU_CTX_SCHED_BLOCKING_SYNC),
            Self::Spin => Some(sys::CUctx_flags::CU_CTX_SCHED_SPIN),
        }
    }
}

impl fmt::Display for WaitMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::Block => "block",
            Self::Spin => "spin",
        })
    }
}

impl Context {
    /// Set how every thread of the process waits for this context's card; [`WaitMode::Auto`]
    /// changes nothing. The primary context is one per card and process, so the mode also holds for
    /// the streams other crates make on it. Call it once, right after [`Context::new`], before any
    /// thread waits: the call overwrites the context's flags (`cuCtxSetFlags`, CUDA Driver API,
    /// "Context Management": <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html>).
    ///
    /// # Errors
    ///
    /// [`CudaError::Driver`] when the driver refuses the call (cuCtxSetFlags or the binding of the
    /// context); a sticky code marks the context lost.
    pub fn set_wait_mode(&self, mode: WaitMode) -> Result<(), CudaError> {
        match mode.flag() {
            None => Ok(()),
            Some(flag) => self.check("cuCtxSetFlags", self.inner.set_flags(flag)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_leaves_the_context_alone_and_each_other_mode_names_its_flag() {
        assert_eq!(WaitMode::default(), WaitMode::Auto);
        assert_eq!(WaitMode::Auto.flag(), None);
        assert_eq!(
            WaitMode::Block.flag(),
            Some(sys::CUctx_flags::CU_CTX_SCHED_BLOCKING_SYNC)
        );
        assert_eq!(
            WaitMode::Spin.flag(),
            Some(sys::CUctx_flags::CU_CTX_SCHED_SPIN)
        );
    }
}

//! The residency state machine of one model (plan 6.3): absent, loading, ready, draining,
//! unloaded.
//!
//! Calls hold a [`Lease`] (a refcount); a lease is granted only in `Ready`. Unload drains: the
//! state turns `Draining` (no new lease), existing leases finish, and the unload completes once
//! none is out, within a grace period that the caller checks against its own clock. This removes
//! the unload race of a repository that unloads under a running request. An unload whose grace
//! runs out is given up, so no model stays `Draining` with nobody to finish it. The machine is
//! pure bookkeeping: the weights, the VRAM ledger and the repository API are `gpu_runtime`'s.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::sync::lock;

/// Where a model is in its life on a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidencyState {
    /// Never loaded.
    Absent,
    /// Weights are being read and warmed.
    Loading,
    /// Serving: leases are granted.
    Ready,
    /// Unload requested; no new leases, the existing ones are finishing.
    Draining,
    /// Its device memory is released; it can be loaded again.
    Unloaded,
}

impl ResidencyState {
    /// The label value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Absent => "absent",
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Draining => "draining",
            Self::Unloaded => "unloaded",
        }
    }
}

/// A transition or lease the state machine refuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ResidencyError {
    /// The action does not apply in the current state.
    #[error("cannot {action} a model that is {}", .from.as_str())]
    InvalidTransition {
        /// What was attempted.
        action: &'static str,
        /// The state it was attempted in.
        from: ResidencyState,
    },
    /// The unload cannot finish while calls still hold leases.
    #[error("{leases} call(s) still hold the model")]
    StillLeased {
        /// Leases out now.
        leases: usize,
    },
}

/// How far a drain has got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrainStatus {
    /// No lease is out: the unload can finish.
    Drained,
    /// Leases are still out and the grace period has not run out.
    Waiting {
        /// Leases out now.
        leases: usize,
        /// When the grace period ends.
        until: Instant,
    },
    /// The grace period ran out with leases out. [`Residency::advance_unload`] gives the unload
    /// up (the model serves again); the caller reports the stuck calls (nothing is forced).
    TimedOut {
        /// Leases out now.
        leases: usize,
    },
}

#[derive(Debug)]
struct Inner {
    state: ResidencyState,
    /// `Absent` or `Unloaded`: where a failed load returns to.
    resting: ResidencyState,
    leases: usize,
    drain_until: Option<Instant>,
}

impl Inner {
    fn drain_status(&self, now: Instant) -> DrainStatus {
        if self.leases == 0 {
            return DrainStatus::Drained;
        }
        match self.drain_until {
            Some(until) if now < until => DrainStatus::Waiting {
                leases: self.leases,
                until,
            },
            _ => DrainStatus::TimedOut {
                leases: self.leases,
            },
        }
    }
}

/// The residency of one model. Cheap to clone; clones share the state.
#[derive(Debug, Clone)]
pub struct Residency {
    inner: Arc<Mutex<Inner>>,
}

impl Default for Residency {
    fn default() -> Self {
        Self::new()
    }
}

/// A call's hold on a ready model. Dropping it returns the refcount.
#[derive(Debug)]
pub struct Lease {
    inner: Arc<Mutex<Inner>>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut st = lock(&self.inner);
        st.leases = st.leases.saturating_sub(1);
    }
}

impl Residency {
    /// A model that was never loaded.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                state: ResidencyState::Absent,
                resting: ResidencyState::Absent,
                leases: 0,
                drain_until: None,
            })),
        }
    }

    /// The state now.
    #[must_use]
    pub fn state(&self) -> ResidencyState {
        lock(&self.inner).state
    }

    /// Leases out now.
    #[must_use]
    pub fn leases(&self) -> usize {
        lock(&self.inner).leases
    }

    /// `Absent | Unloaded` to `Loading`.
    ///
    /// # Errors
    ///
    /// [`ResidencyError::InvalidTransition`] from any other state.
    pub fn begin_load(&self) -> Result<(), ResidencyError> {
        let mut st = lock(&self.inner);
        match st.state {
            ResidencyState::Absent | ResidencyState::Unloaded => {
                st.resting = st.state;
                st.state = ResidencyState::Loading;
                Ok(())
            }
            from => Err(ResidencyError::InvalidTransition {
                action: "load",
                from,
            }),
        }
    }

    /// `Loading` to `Ready`.
    ///
    /// # Errors
    ///
    /// [`ResidencyError::InvalidTransition`] from any other state.
    pub fn finish_load(&self) -> Result<(), ResidencyError> {
        let mut st = lock(&self.inner);
        if st.state != ResidencyState::Loading {
            return Err(ResidencyError::InvalidTransition {
                action: "finish loading",
                from: st.state,
            });
        }
        st.state = ResidencyState::Ready;
        Ok(())
    }

    /// `Loading` back to where the load started (`Absent` or `Unloaded`).
    ///
    /// # Errors
    ///
    /// [`ResidencyError::InvalidTransition`] from any other state.
    pub fn fail_load(&self) -> Result<(), ResidencyError> {
        let mut st = lock(&self.inner);
        if st.state != ResidencyState::Loading {
            return Err(ResidencyError::InvalidTransition {
                action: "fail the load of",
                from: st.state,
            });
        }
        st.state = st.resting;
        Ok(())
    }

    /// A lease on the model, only while it is `Ready`: a loading, draining or absent model
    /// refuses the call (fail closed).
    ///
    /// # Errors
    ///
    /// [`ResidencyError::InvalidTransition`] in any state but `Ready`.
    pub fn acquire(&self) -> Result<Lease, ResidencyError> {
        let mut st = lock(&self.inner);
        if st.state != ResidencyState::Ready {
            return Err(ResidencyError::InvalidTransition {
                action: "call",
                from: st.state,
            });
        }
        st.leases += 1;
        Ok(Lease {
            inner: Arc::clone(&self.inner),
        })
    }

    /// `Ready` to `Draining`, with `grace` from `now` for the leases to end.
    ///
    /// # Errors
    ///
    /// [`ResidencyError::InvalidTransition`] from any other state.
    pub fn begin_unload(&self, now: Instant, grace: Duration) -> Result<(), ResidencyError> {
        let mut st = lock(&self.inner);
        if st.state != ResidencyState::Ready {
            return Err(ResidencyError::InvalidTransition {
                action: "unload",
                from: st.state,
            });
        }
        st.state = ResidencyState::Draining;
        st.drain_until = Some(now + grace);
        Ok(())
    }

    /// How the drain stands at `now`: `Drained` when no lease is out, else waiting or timed out
    /// against the grace given to [`Self::begin_unload`] (a model not draining has no grace, so
    /// its leases read as timed out).
    #[must_use]
    pub fn drain_status(&self, now: Instant) -> DrainStatus {
        lock(&self.inner).drain_status(now)
    }

    /// [`Self::drain_status`] for the caller that drives the unload: refused in any state but
    /// `Draining`, and a drain that has run out of its grace is given up here, so the model goes
    /// back to `Ready` and serves again (nothing is forced and nothing stays half unloaded).
    ///
    /// # Errors
    ///
    /// [`ResidencyError::InvalidTransition`] from any state but `Draining`.
    pub fn advance_unload(&self, now: Instant) -> Result<DrainStatus, ResidencyError> {
        let mut st = lock(&self.inner);
        if st.state != ResidencyState::Draining {
            return Err(ResidencyError::InvalidTransition {
                action: "finish unloading",
                from: st.state,
            });
        }
        let status = st.drain_status(now);
        if matches!(status, DrainStatus::TimedOut { .. }) {
            st.state = ResidencyState::Ready;
            st.drain_until = None;
        }
        Ok(status)
    }

    /// `Draining` to `Unloaded`, once no lease is out.
    ///
    /// # Errors
    ///
    /// [`ResidencyError::InvalidTransition`] from any state but `Draining`;
    /// [`ResidencyError::StillLeased`] while a call holds the model.
    pub fn finish_unload(&self) -> Result<(), ResidencyError> {
        let mut st = lock(&self.inner);
        if st.state != ResidencyState::Draining {
            return Err(ResidencyError::InvalidTransition {
                action: "finish unloading",
                from: st.state,
            });
        }
        if st.leases > 0 {
            return Err(ResidencyError::StillLeased { leases: st.leases });
        }
        st.state = ResidencyState::Unloaded;
        st.drain_until = None;
        Ok(())
    }
}

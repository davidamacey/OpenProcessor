// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/clock.rs` and the `ManualClock` of its
// `fake.rs`, branch release/v0.8.0 at 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the manual clock lives here so every test of this crate and of the runtime reads one.

//! Time for the admission controller and for tests, behind a trait so the policy is tested on a
//! manual clock instead of with sleeps. The batcher takes the time as an argument and needs no clock.

use std::fmt;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::sync::lock;

/// Where the admission controller reads the time.
pub trait Clock: Send + Sync + fmt::Debug {
    /// The time now.
    fn now(&self) -> Instant;
}

/// The monotonic system clock.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }
}

/// A clock that moves only when told to.
#[derive(Debug)]
pub struct ManualClock {
    now: Mutex<Instant>,
}

impl Default for ManualClock {
    fn default() -> Self {
        Self {
            now: Mutex::new(Instant::now()),
        }
    }
}

impl ManualClock {
    /// Moves the clock forward by `by`.
    pub fn advance(&self, by: Duration) {
        let mut now = lock(&self.now);
        *now += by;
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Instant {
        *lock(&self.now)
    }
}

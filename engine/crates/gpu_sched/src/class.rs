// Adapted from transcribe-app `engine/crates/ot-engine-core/src/class.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the four classes are named as the shared service's contract names them (live, interactive, bulk,
// backfill); the audio-second unit becomes `WorkUnits`, whose meaning the caller picks.

//! Request classes, fairness keys and the unit admission counts in.

use std::fmt;

/// Dispatch order, highest first (plan 6.2: strict at dispatch, but for the turn a starved class is owed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    /// A live source that drops what comes late (a camera).
    Live,
    /// A person is waiting for the answer (a route call).
    Interactive,
    /// Work nobody waits for by the second (photos being ingested).
    Bulk,
    /// Reprocessing and backfills.
    Backfill,
}

impl Class {
    /// Every class, highest priority first. The order is the dispatch order.
    pub const ALL: [Self; 4] = [Self::Live, Self::Interactive, Self::Bulk, Self::Backfill];

    /// Index into per-class arrays (`ALL[c.index()] == c`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Live => 0,
            Self::Interactive => 1,
            Self::Bulk => 2,
            Self::Backfill => 3,
        }
    }

    /// The label value used in metrics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Interactive => "interactive",
            Self::Bulk => "bulk",
            Self::Backfill => "backfill",
        }
    }
}

impl fmt::Display for Class {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Opaque round-robin key inside a class (the owner of a call; the scheduler never interprets it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FairnessKey(pub [u8; 16]);

impl FairnessKey {
    /// Reads a key from the wire: empty means the shared default key; otherwise exactly 16
    /// bytes. `None` for any other length, which the caller refuses as an invalid argument.
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_wire(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return Some(Self::default());
        }
        <[u8; 16]>::try_from(bytes).ok().map(Self)
    }
}

/// The amount of work a request costs: the unit of the admission budget. The caller picks what
/// one unit is (photos, megapixels); admission only adds and compares.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct WorkUnits(pub f64);

impl WorkUnits {
    /// The value, clamped to a finite, non-negative number (a NaN or negative cost is zero).
    #[must_use]
    pub fn sanitized(self) -> f64 {
        if self.0.is_finite() && self.0 > 0.0 {
            self.0
        } else {
            0.0
        }
    }
}

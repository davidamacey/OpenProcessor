//! The one id counter a video's trackers draw from (plan 14 section 4.2): ids are monotonic from 1 and
//! never reused, so trackers of several class groups never hand out the same id.

use std::sync::atomic::{AtomicU64, Ordering};

/// A monotonic source of target ids, shared by reference between the trackers of one video.
#[derive(Debug)]
pub struct IdSource {
    next: AtomicU64,
}

impl IdSource {
    /// A source whose first id is 1.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next: AtomicU64::new(1),
        }
    }

    /// The next id; no two calls on one source, from any thread, return the same value.
    pub fn next_id(&self) -> u64 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }
}

impl Default for IdSource {
    fn default() -> Self {
        Self::new()
    }
}

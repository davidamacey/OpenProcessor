//! The change signal: a counter that goes up whenever rows the screens read changed, and one
//! observer that is told what changed.
//!
//! The store is changed by the sync engine (a page of the feed, a reset) and by the favourite act.
//! A shell that shows a list wants to know at once, so a withdrawn photo leaves every open view; it
//! also wants a number to compare when a screen appears later or an event arrives late. Both live
//! here. [`Changes::publish`] is called only after the store lock is released and the cached files
//! of a withdrawn photo are gone, and it runs the observer on the calling thread with no lock of
//! its own held, so an observer may read the core (or replace itself) inside the callback. No task
//! and no queue are involved, so there is nothing unbounded to hold.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// What one store change touched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreChange {
    /// The counter after this change (the first change is 1).
    pub version: u64,
    /// Photo rows were added, changed or removed.
    pub photos: bool,
    /// Album rows or memberships were added, changed or removed.
    pub albums: bool,
    /// The whole store was emptied (a reset): every view reloads.
    pub reset: bool,
    /// The photos the feed withdrew; their files are already removed.
    pub withdrawn: Vec<String>,
}

/// What to call when the store changed. Must return quickly and be safe to call from any thread.
pub type Observer = Arc<dyn Fn(&StoreChange) + Send + Sync>;

/// The counter and the observer slot of one open core.
#[derive(Default)]
pub struct Changes {
    version: AtomicU64,
    observer: RwLock<Option<Observer>>,
}

impl std::fmt::Debug for Changes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Changes")
            .field("version", &self.version())
            .finish_non_exhaustive()
    }
}

impl Changes {
    /// A counter at zero with no observer.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::default()
    }

    /// The counter now: the number of changes published so far.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::SeqCst)
    }

    /// Replace the observer (`None` removes it).
    pub fn set_observer(&self, observer: Option<Observer>) {
        *self
            .observer
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = observer;
    }

    /// Count one change and tell the observer. The observer is cloned out of its slot first, so it
    /// runs with no lock held. Returns the change.
    pub fn publish(
        &self,
        photos: bool,
        albums: bool,
        reset: bool,
        withdrawn: Vec<String>,
    ) -> StoreChange {
        let change = StoreChange {
            version: self.version.fetch_add(1, Ordering::SeqCst) + 1,
            photos,
            albums,
            reset,
            withdrawn,
        };
        let observer = self
            .observer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(observer) = observer {
            observer(&change);
        }
        change
    }
}

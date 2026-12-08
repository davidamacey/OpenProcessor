//! The one way this crate takes a lock.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// Locks `m`, using the guard of a poisoned lock.
///
/// A panic inside a caller's closure while a lock is held (a predicate handed to the queue, say)
/// must not turn every later call into a panic. Every mutation under these locks is one push, pop
/// or counter step, finished before any closure of the caller runs again, so the state a panic
/// leaves behind is whole.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

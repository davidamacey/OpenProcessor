//! A guard that makes the host wait for a stream before the slots and buffers that stream writes
//! are given back, on every way out of a function: an error, a panic that unwinds, a normal
//! return (`engine.py`'s rule, made a guard).

use std::sync::Arc;

use crate::cuda::Stream;

/// What a host can wait for until its queued device work is done.
pub trait HostWait {
    /// Block until the queued work is done. A failed wait is not reported: the guard runs on the
    /// way out of an error, and a lost context frees nothing the device could still write.
    fn host_wait(&self);
}

impl HostWait for Stream {
    fn host_wait(&self) {
        let _ = self.synchronize();
    }
}

impl<W: HostWait + ?Sized> HostWait for Arc<W> {
    fn host_wait(&self) {
        (**self).host_wait();
    }
}

/// Waits when dropped, unless the work was handed off by event ([`Self::disarm`]) or already waited
/// for.
///
/// Declare it after the slots and buffers the work writes: locals drop in reverse order, so the
/// wait comes before they go back to their arena.
pub struct WaitOnDrop<W: HostWait>(W, bool);

impl<W: HostWait> WaitOnDrop<W> {
    /// A guard that waits for `target` when it is dropped.
    pub fn new(target: W) -> Self {
        Self(target, true)
    }

    /// The work was handed off or already waited for: nothing is left to wait for at drop.
    pub fn disarm(&mut self) {
        self.1 = false;
    }
}

impl<W: HostWait> Drop for WaitOnDrop<W> {
    fn drop(&mut self) {
        if self.1 {
            self.0.host_wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[derive(Default)]
    struct Waits(AtomicUsize);

    impl HostWait for Waits {
        fn host_wait(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn work(target: &Arc<Waits>, fails: bool) -> Result<(), &'static str> {
        let _wait = WaitOnDrop::new(Arc::clone(target));
        if fails {
            Err("a launch failed")
        } else {
            Ok(())
        }
    }

    #[test]
    fn the_host_waits_when_the_work_ends_in_an_error_or_a_normal_return() {
        let target = Arc::new(Waits::default());
        assert!(work(&target, true).is_err());
        assert_eq!(target.0.load(Ordering::SeqCst), 1);
        assert!(work(&target, false).is_ok());
        assert_eq!(target.0.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn the_host_waits_while_a_panic_unwinds() {
        let target = Arc::new(Waits::default());
        let t = Arc::clone(&target);
        let caught = std::panic::catch_unwind(move || {
            let _wait = WaitOnDrop::new(t);
            panic!("the launch panicked");
        });
        assert!(caught.is_err());
        assert_eq!(target.0.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_disarmed_guard_waits_for_nothing() {
        let target = Arc::new(Waits::default());
        let mut wait = WaitOnDrop::new(Arc::clone(&target));
        wait.disarm();
        drop(wait);
        assert_eq!(target.0.load(Ordering::SeqCst), 0);
    }
}

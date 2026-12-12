//! The reuse rule of the pinned upload block: the host may write it again only after the copy that
//! read it has completed on the card.
//!
//! A call used to end with a wait for its stream, which covered the block. A learning call now
//! returns with its copy and kernels queued, so the rule is kept by an event instead (CUDA
//! Programming Guide 13.x, "Asynchronous Concurrent Execution": events, `cudaEventRecord` and
//! `cudaEventSynchronize`; the same calls as cudakit 0.3.0's `cudarc` `CudaEvent::record` and
//! `CudaEvent::synchronize`): one event is recorded right after each host-to-device copy and
//! waited for by the host, on that event only and never on the stream, before the block is written
//! again. The copy is the first thing a call queues, so the event is normally complete long before
//! the next call writes.
//!
//! cudarc's own pinned slice already carries such an event (`PinnedHostSlice::as_mut_slice` waits
//! for it, in cudakit 0.3.0's `cudarc` 0.19.10), but it is private and only cudarc's own copy calls
//! record it, as `stream_synced_slice` does; they take a `CudaSlice` and add a `cuStreamWaitEvent`
//! and the slice's events to each copy, which is the cost this backend avoids by copying to raw
//! device addresses. So the copy records an event of its own, and the accessor's wait on the
//! slice's never recorded event returns at once.

use super::DeviceError;

/// What the guard needs of a copy's marker: record it behind the copy just queued, and wait for
/// the copy it last marked.
pub(super) trait CopyMark {
    /// Marks the end of the copies queued on the stream so far.
    fn mark(&self) -> Result<(), DeviceError>;

    /// Returns once the work before the last mark has completed on the card.
    fn wait_done(&self) -> Result<(), DeviceError>;
}

/// The pinned block's reuse rule over a marker `M`.
pub(super) struct BlockGuard<M> {
    mark: M,
    copy_in_flight: bool,
}

impl<M: CopyMark> BlockGuard<M> {
    pub(super) fn new(mark: M) -> Self {
        Self {
            mark,
            copy_in_flight: false,
        }
    }

    /// Called before the host writes the block.
    ///
    /// # Errors
    ///
    /// The wait failed: the block is not safe to write, and the next call waits again.
    pub(super) fn before_write(&mut self) -> Result<(), DeviceError> {
        if self.copy_in_flight {
            self.mark.wait_done()?;
            self.copy_in_flight = false;
        }
        Ok(())
    }

    /// Called right after a copy that reads the block was queued.
    ///
    /// # Errors
    ///
    /// The marker could not be recorded; the caller drains the stream before it goes on.
    pub(super) fn after_copy(&mut self) -> Result<(), DeviceError> {
        self.copy_in_flight = true;
        self.mark.mark()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;

    /// A marker that logs its calls into a shared script and can be made to fail its wait.
    struct Stub {
        log: Rc<RefCell<Vec<&'static str>>>,
        fail_wait: Rc<RefCell<bool>>,
    }

    impl CopyMark for Stub {
        fn mark(&self) -> Result<(), DeviceError> {
            self.log.borrow_mut().push("mark");
            Ok(())
        }

        fn wait_done(&self) -> Result<(), DeviceError> {
            self.log.borrow_mut().push("wait");
            if *self.fail_wait.borrow() {
                return Err(super::super::fault("the wait failed"));
            }
            Ok(())
        }
    }

    type Log = Rc<RefCell<Vec<&'static str>>>;

    fn guard() -> (BlockGuard<Stub>, Log, Rc<RefCell<bool>>) {
        let log: Log = Rc::default();
        let fail = Rc::default();
        let guard = BlockGuard::new(Stub {
            log: Rc::clone(&log),
            fail_wait: Rc::clone(&fail),
        });
        (guard, log, fail)
    }

    /// One write of the block: the guard's call, then the host's write.
    fn write(guard: &mut BlockGuard<Stub>, log: &Log) -> Result<(), DeviceError> {
        guard.before_write()?;
        log.borrow_mut().push("write");
        Ok(())
    }

    #[test]
    fn the_block_is_not_written_again_before_the_copy_that_read_it_has_completed() {
        let (mut guard, log, _) = guard();
        write(&mut guard, &log).expect("the first write");
        guard.after_copy().expect("copy marked");
        write(&mut guard, &log).expect("the second write");
        assert_eq!(*log.borrow(), ["write", "mark", "wait", "write"]);
    }

    #[test]
    fn a_block_no_copy_has_read_is_written_without_a_wait() {
        let (mut guard, log, _) = guard();
        write(&mut guard, &log).expect("write");
        write(&mut guard, &log).expect("write");
        assert_eq!(*log.borrow(), ["write", "write"]);
    }

    #[test]
    fn a_wait_that_fails_refuses_the_write_and_the_next_call_waits_again() {
        let (mut guard, log, fail) = guard();
        guard.after_copy().expect("copy marked");
        *fail.borrow_mut() = true;
        assert!(
            write(&mut guard, &log).is_err(),
            "a failed wait refuses the write"
        );
        *fail.borrow_mut() = false;
        write(&mut guard, &log).expect("the retry");
        assert_eq!(*log.borrow(), ["mark", "wait", "wait", "write"]);
    }

    #[test]
    fn a_second_write_after_one_wait_needs_no_second_wait() {
        let (mut guard, log, _) = guard();
        guard.after_copy().expect("copy marked");
        write(&mut guard, &log).expect("write");
        write(&mut guard, &log).expect("write");
        assert_eq!(*log.borrow(), ["mark", "wait", "write", "write"]);
    }
}

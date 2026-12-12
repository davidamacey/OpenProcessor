//! Input that is already on the card: the region slices a kernel of the frame engine wrote.
//!
//! A frame-engine model call carries the device address of the slice that `prep.cu` filled
//! (card P2.4); a batch of several calls has several slices. [`Runner::copy_input_from_device`]
//! copies them one after another into the session's own [`DeviceInput`] on the runner's stream
//! (device to device, no host round trip), where the captured graph or the bound launch list reads
//! it. A later step may let the first layer read the slices in place; that is an optimisation to
//! take on evidence, not part of this contract.
//!
//! A part may carry the event its writer recorded ([`ReadyEvent`]) and a place for the event of
//! the read ([`Consumed`]): the runner's stream waits for the first on the device before it copies
//! the part, and records the second after the copy, so the host never waits for the writer and the
//! writer learns when the slot may be reused (see [`super::handoff`]).
//!
//! Docs read: cudarc 0.19.10 `CudaStream::upgrade_device_ptr` ("Useful in conjunction with
//! `CudaSlice::leak()`"), `CudaStream::memcpy_dtod`, `CudaStream::record_event`,
//! `result::stream::wait_event`, `CudaSlice::leak`; cudakit 0.3.0 `Gpu` (one stream). The pattern
//! is the one `views.rs` uses for the arena aliases.

use std::sync::Arc;

use cudakit::cudarc::driver::{CudaEvent, CudaSlice, result, sys};

use super::handoff::{Completion, Consumed, ReadyEvent};
use super::{CudaRunError, DeviceInput, Runner};

/// A range of device memory another stage wrote, to be read as part of a session's input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceSource {
    /// The device address of the first byte (`CUdeviceptr`).
    pub addr: u64,
    /// The bytes to read.
    pub bytes: usize,
    /// The event the writer recorded after it filled the range, which the runner's stream waits
    /// for before it reads; `None` when the writer's work is already done.
    pub ready: Option<ReadyEvent>,
    /// Where the runner leaves the event of its read, for the writer's slot to be gated on.
    pub consumed: Option<Arc<Consumed>>,
}

impl DeviceSource {
    /// A range the writer has finished with.
    #[must_use]
    pub fn new(addr: u64, bytes: usize) -> Self {
        Self {
            addr,
            bytes,
            ready: None,
            consumed: None,
        }
    }

    /// The same range, still being written until `ready` completes on the device.
    #[must_use]
    pub fn after(mut self, ready: ReadyEvent) -> Self {
        self.ready = Some(ready);
        self
    }

    /// The same range, the runner's read of it reported in `consumed`.
    #[must_use]
    pub fn reporting(mut self, consumed: Arc<Consumed>) -> Self {
        self.consumed = Some(consumed);
        self
    }
}

/// The runner's own event, recorded on its stream after a copy.
struct Recorded(CudaEvent);

impl Completion for Recorded {
    /// Asked from any thread, so the context is bound first. An event whose state cannot be read
    /// (a lost context) counts as complete: nothing there is left to protect, and a slot held
    /// behind it forever would starve the region.
    fn is_complete(&self) -> bool {
        self.0.context().bind_to_thread().is_err() || self.0.try_is_complete().unwrap_or(true)
    }
}

/// Refuses parts that do not add up to exactly `expected` bytes, or that start at no address, so a
/// wrong shape never reaches a kernel.
///
/// # Errors
///
/// [`CudaRunError::Operands`] naming both sizes.
pub fn expect_total(parts: &[DeviceSource], expected: usize) -> Result<(), CudaRunError> {
    let total = parts
        .iter()
        .try_fold(0usize, |sum, p| sum.checked_add(p.bytes));
    if total == Some(expected) && !parts.is_empty() && parts.iter().all(|p| p.addr != 0) {
        return Ok(());
    }
    Err(CudaRunError::Operands(format!(
        "a device input of {total:?} bytes in {} part(s), {expected} bytes expected",
        parts.len()
    )))
}

impl Runner {
    /// Copies `parts` one after another to the front of `input` on the runner's stream (one
    /// device-to-device copy each) and sets the input's length.
    ///
    /// The runner's stream waits, on the device, for each part's [`ReadyEvent`] before its copy,
    /// and after the copy records an event into the part's [`Consumed`]. The caller guarantees that
    /// the parts stay allocated until the queued copies have run, which the part's consumed event
    /// (or the runner's next synchronisation, the output read) ends.
    ///
    /// On an error the stream is synchronised before it is returned: a copy queued before the
    /// failure may still be reading a part, and the writer reuses the part's slot once the call has
    /// ended.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] when the parts do not fit `input`; [`CudaRunError::Driver`] on a
    /// failed copy.
    pub fn copy_input_from_device(
        &self,
        parts: &[DeviceSource],
        input: &mut DeviceInput,
    ) -> Result<(), CudaRunError> {
        let queued = self.queue_input_copies(parts, input, true);
        if queued.is_err() {
            // A failed wait leaves nothing more to do than return the first error.
            let _ = self.stream.synchronize();
        }
        queued
    }

    /// [`Self::copy_input_from_device`] that leaves every part's [`Consumed`] alone: the caller
    /// keeps the parts' slots held past the copy (a launched batch may read them again for its
    /// FP32 rerun) and reports the read itself, with an event of [`Self::record_read`], once it
    /// no longer needs them.
    ///
    /// # Errors
    ///
    /// As [`Self::copy_input_from_device`].
    pub(in crate::net::cuda) fn copy_input_holding(
        &self,
        parts: &[DeviceSource],
        input: &mut DeviceInput,
    ) -> Result<(), CudaRunError> {
        let queued = self.queue_input_copies(parts, input, false);
        if queued.is_err() {
            // As `copy_input_from_device`.
            let _ = self.stream.synchronize();
        }
        queued
    }

    /// An event recorded on the runner's stream now, as the completion of every read queued
    /// before it: what a part's [`Consumed`] is given.
    ///
    /// # Errors
    ///
    /// The driver's error when the event cannot be made or recorded.
    pub(in crate::net::cuda) fn record_read(&self) -> Result<Arc<dyn Completion>, CudaRunError> {
        Ok(Arc::new(Recorded(self.stream.record_event(None)?)))
    }

    #[expect(
        unsafe_code,
        reason = "a source is a raw device address of another stage's allocation; it is wrapped for the copy and given back, never freed"
    )]
    fn queue_input_copies(
        &self,
        parts: &[DeviceSource],
        input: &mut DeviceInput,
        report: bool,
    ) -> Result<(), CudaRunError> {
        let capacity = input.buffer.len();
        let total = parts.iter().map(|p| p.bytes).sum::<usize>();
        if total > capacity {
            return Err(CudaRunError::Operands(format!(
                "a device input of {total} bytes for a buffer of {capacity}"
            )));
        }
        let mut at = 0;
        let mut waited: Option<ReadyEvent> = None;
        for part in parts {
            if let Some(ready) = part.ready.filter(|r| waited != Some(*r)) {
                self.wait_for(ready)?;
                waited = Some(ready);
            }
            let mut dst = input
                .buffer
                .try_slice_mut(at..at + part.bytes)
                .ok_or_else(|| {
                    CudaRunError::Operands(format!(
                        "a device input part of {} bytes at {at} for a buffer of {capacity}",
                        part.bytes
                    ))
                })?;
            // SAFETY: the caller's contract is that `part.addr` is the start of `part.bytes` bytes
            // of live device memory of this context. The slice made here is only read by the copy
            // and is handed back with `leak`, below, on every path, so it never frees memory it
            // does not own.
            let from: CudaSlice<u8> =
                unsafe { self.stream.upgrade_device_ptr(part.addr, part.bytes) };
            let copied = self.stream.memcpy_dtod(&from, &mut dst);
            let _pointer = from.leak();
            copied?;
            if let Some(consumed) = part.consumed.as_ref().filter(|_| report) {
                consumed.queued(Arc::new(Recorded(self.stream.record_event(None)?)));
            }
            at += part.bytes;
        }
        input.len = total;
        Ok(())
    }
}

impl Runner {
    /// Copies the `images` (positions in a batch of `per_image` bytes each) of `from`, in that
    /// order, to the front of `to` on the runner's stream (device to device), and sets `to`'s
    /// length: the input of an FP32 rerun of the images of a batch that overflowed FP16.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for an image outside what `from` holds or more than `to` holds;
    /// [`CudaRunError::Driver`] on a failed copy.
    pub fn gather_images(
        &self,
        from: &DeviceInput,
        (images, per_image): (&[usize], usize),
        to: &mut DeviceInput,
    ) -> Result<(), CudaRunError> {
        let total = images.len() * per_image;
        if total > to.buffer.len() {
            return Err(CudaRunError::Operands(format!(
                "{} images of {per_image} bytes for a buffer of {}",
                images.len(),
                to.buffer.len()
            )));
        }
        for (at, image) in images.iter().enumerate() {
            let range = image * per_image..(image + 1) * per_image;
            if range.end > from.len {
                return Err(CudaRunError::Operands(format!(
                    "image {image} of {per_image} bytes outside the {} bytes uploaded",
                    from.len
                )));
            }
            let source = from.buffer.slice(range);
            let mut dst = to.buffer.slice_mut(at * per_image..(at + 1) * per_image);
            self.stream.memcpy_dtod(&source, &mut dst)?;
        }
        to.len = total;
        Ok(())
    }
}

impl Runner {
    /// Make the runner's stream wait, on the device, for `ready` (`cuStreamWaitEvent`).
    #[expect(
        unsafe_code,
        reason = "the event is another stage's raw CUevent; ReadyEvent::from_raw's contract keeps it alive until this call returns"
    )]
    fn wait_for(&self, ready: ReadyEvent) -> Result<(), CudaRunError> {
        self.stream.context().bind_to_thread()?;
        // SAFETY: the stream is live (owned by the runner); `ready` is a live CUevent of this
        // context (`ReadyEvent::from_raw`), which only has to exist at the time of the call.
        unsafe {
            result::stream::wait_event(
                self.stream.cu_stream(),
                ready.raw() as sys::CUevent,
                sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
        }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(addr: u64, bytes: usize) -> DeviceSource {
        DeviceSource::new(addr, bytes)
    }

    #[test]
    fn parts_must_add_up_to_the_input_and_each_have_an_address() {
        assert!(expect_total(&[part(0x1000, 12)], 12).is_ok());
        assert!(expect_total(&[part(0x1000, 5), part(0x2000, 7)], 12).is_ok());
        for (parts, want) in [
            (vec![part(0x1000, 12)], 13),
            (vec![part(0x1000, 12)], 11),
            (vec![part(0, 12)], 12),
            (vec![part(0x1000, 5), part(0, 7)], 12),
            (vec![], 0),
            (vec![part(0x1000, usize::MAX), part(0x2000, 2)], 1),
        ] {
            let why = expect_total(&parts, want).expect_err("refused").to_string();
            assert!(why.contains("expected"), "{why}");
        }
    }
}

//! Input that is already on the card: the region slices a kernel of the frame engine wrote.
//!
//! A frame-engine model call carries the device address of the slice that `prep.cu` filled
//! (card P2.4); a batch of several calls has several slices. [`Runner::copy_input_from_device`]
//! copies them one after another into the session's own [`DeviceInput`] on the runner's stream
//! (device to device, no host round trip), where the captured graph or the bound launch list reads
//! it. A later step may let the first layer read the slices in place; that is an optimisation to
//! take on evidence, not part of this contract.
//!
//! Docs read: cudarc 0.19.10 `CudaStream::upgrade_device_ptr` ("Useful in conjunction with
//! `CudaSlice::leak()`"), `CudaStream::memcpy_dtod`, `CudaSlice::leak`; cudakit 0.3.0 `Gpu` (one
//! stream). The pattern is the one `views.rs` uses for the arena aliases.

use cudakit::cudarc::driver::CudaSlice;

use super::{CudaRunError, DeviceInput, Runner};

/// A range of device memory another stage wrote, to be read as part of a session's input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceSource {
    /// The device address of the first byte (`CUdeviceptr`).
    pub addr: u64,
    /// The bytes to read.
    pub bytes: usize,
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
    /// The caller guarantees the writer of each part is done (the model call's ready event was
    /// waited for) and that the parts stay allocated until the queued copies have run, which the
    /// runner's next synchronisation (the output read) ends.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] when the parts do not fit `input`; [`CudaRunError::Driver`] on a
    /// failed copy.
    #[expect(
        unsafe_code,
        reason = "a source is a raw device address of another stage's allocation; it is wrapped for the copy and given back, never freed"
    )]
    pub fn copy_input_from_device(
        &self,
        parts: &[DeviceSource],
        input: &mut DeviceInput,
    ) -> Result<(), CudaRunError> {
        let capacity = input.buffer.len();
        let total = parts.iter().map(|p| p.bytes).sum::<usize>();
        if total > capacity {
            return Err(CudaRunError::Operands(format!(
                "a device input of {total} bytes for a buffer of {capacity}"
            )));
        }
        let mut at = 0;
        for part in parts {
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
            at += part.bytes;
        }
        input.len = total;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(addr: u64, bytes: usize) -> DeviceSource {
        DeviceSource { addr, bytes }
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

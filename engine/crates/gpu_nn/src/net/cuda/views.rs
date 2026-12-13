//! Device slices at raw addresses of the arena: the only `unsafe` of the runner besides the
//! launchers' own.
//!
//! cudarc lends views of a `CudaSlice` under Rust's borrow rules: any number of `CudaView`s or one
//! `CudaViewMut`. A step of a program reads and writes channel ranges of the same buffers
//! (the inputs of a concatenation are written into one buffer and the next convolution reads it
//! whole), so its views overlap in address and cannot be lent from the arena's slice. Each distinct
//! span of a [`LaunchPlan`](super::LaunchPlan) is therefore its own `CudaSlice`, made from a raw
//! device pointer with `CudaStream::upgrade_device_ptr` ("Useful in conjunction with
//! `CudaSlice::leak()`", cudarc 0.19.10) and handed back with `CudaSlice::leak` instead of freed.
//!
//! **Invariant**: every [`Alias`] covers bytes inside the arena allocation it was cut from, aligned
//! for its element type, and is dropped before that allocation (an `Alias` never frees; [`Table`]
//! is declared before the arena `Arc` in [`super::Bound`]). [`Table::new`] checks the first two for
//! every span before it makes any slice; the third is the field order. Aliases of one stream are
//! ordered by the stream, so overlapping aliases are never in flight on two streams.

use std::mem::{ManuallyDrop, align_of, size_of};
use std::sync::Arc;

use cudakit::cudarc::driver::{CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr};

use super::lower::{Pools, Span, Spans};
use super::run::CudaRunError;

/// A slice that borrows device memory it does not own: dropping it releases its events and its
/// stream handle but leaves the memory to the arena.
pub(super) struct Alias<T>(ManuallyDrop<CudaSlice<T>>);

impl<T> Alias<T> {
    pub(super) fn view(&self) -> CudaView<'_, T> {
        self.0.as_view()
    }

    pub(super) fn view_mut(&mut self) -> CudaViewMut<'_, T> {
        self.0.as_view_mut()
    }

    /// The borrowed memory as a slice of the alias's own stream.
    pub(super) fn slice(&self) -> &CudaSlice<T> {
        &self.0
    }
}

impl<T> Drop for Alias<T> {
    fn drop(&mut self) {
        // SAFETY: `drop` runs once and nothing touches the field afterwards.
        let slice = unsafe { ManuallyDrop::take(&mut self.0) };
        // `leak` hands back the device pointer without freeing it: the arena owns the memory.
        let _pointer = slice.leak();
    }
}

/// Aliases on `stream` of device buffers another context object allocated (the weight store's).
///
/// Needed, not defensive. cudarc decides whether a slice waits for its write event by the slice's
/// OWN context object (`DevicePtr::device_ptr`: `self.stream.context()`), and records the slice's read
/// event on the using stream when the use ends. A weight tensor belongs to the store's context
/// object, whose event tracking stays on while a session captures on a context of its own, so a
/// view of the tensor would make the capturing stream wait on the tensor's upload event (a capture
/// refuses it: `CUDA_ERROR_STREAM_CAPTURE_ISOLATION`; this driver happens to let it pass) and would
/// record the shared tensor's read event into the capture, an event a later free of the tensor
/// then waits on. An alias is a slice of the session's own stream at the tensor's address: its
/// events belong to the session's context, which the capture pauses. The stream waits for the
/// upload here, once, before any capture. The aliases are dropped before the buffers (the caller
/// keeps the owners beside them).
pub(super) fn alias_buffers(
    stream: &Arc<CudaStream>,
    buffers: &[&CudaSlice<u8>],
) -> Vec<Alias<u8>> {
    buffers
        .iter()
        .map(|buffer| {
            let (base, _guard) = buffer.device_ptr(stream);
            // SAFETY: `base` is the start of `buffer`, which holds `buffer.len()` bytes; the caller
            // keeps `buffer` allocated for the life of the alias, and the alias never frees it
            // (`Alias` hands the pointer back with `leak`). Every `u8` pattern is valid.
            let slice = unsafe { stream.upgrade_device_ptr::<u8>(base, buffer.len()) };
            Alias(ManuallyDrop::new(slice))
        })
        .collect()
}

/// The aliases of every span of a launch plan, by pool.
pub(super) struct Table {
    pub(super) f32_read: Vec<Alias<f32>>,
    pub(super) f32_write: Vec<Alias<f32>>,
    pub(super) u32_read: Vec<Alias<u32>>,
    pub(super) u32_write: Vec<Alias<u32>>,
    pub(super) u64_write: Vec<Alias<u64>>,
    pub(super) u16_read: Vec<Alias<u16>>,
    pub(super) u16_write: Vec<Alias<u16>>,
}

impl Table {
    /// The aliases of `pools` inside `arena`.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::OutsideArena`] for a span outside the allocation or unaligned for its type;
    /// nothing is made in that case.
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        arena: &CudaSlice<u8>,
        pools: &Pools,
    ) -> Result<Self, CudaRunError> {
        let bytes = arena.num_bytes() as u64;
        check::<f32>(&pools.f32_read, bytes)?;
        check::<f32>(&pools.f32_write, bytes)?;
        check::<u32>(&pools.u32_read, bytes)?;
        check::<u32>(&pools.u32_write, bytes)?;
        check::<u64>(&pools.u64_write, bytes)?;
        check::<u16>(&pools.u16_read, bytes)?;
        check::<u16>(&pools.u16_write, bytes)?;
        let (base, _guard) = arena.device_ptr(stream);
        Ok(Self {
            f32_read: make(stream, base, &pools.f32_read),
            f32_write: make(stream, base, &pools.f32_write),
            u32_read: make(stream, base, &pools.u32_read),
            u32_write: make(stream, base, &pools.u32_write),
            u64_write: make(stream, base, &pools.u64_write),
            u16_read: make(stream, base, &pools.u16_read),
            u16_write: make(stream, base, &pools.u16_write),
        })
    }
}

/// Fails unless every span lies inside `arena_bytes` and starts aligned for `T`.
fn check<T>(spans: &Spans, arena_bytes: u64) -> Result<(), CudaRunError> {
    for span in spans.as_slice() {
        let bytes = (span.len as u64).checked_mul(size_of::<T>() as u64);
        let end = bytes.and_then(|b| span.byte.checked_add(b));
        if end.is_none_or(|e| e > arena_bytes) || !span.byte.is_multiple_of(align_of::<T>() as u64)
        {
            return Err(CudaRunError::OutsideArena {
                byte: span.byte,
                len: span.len,
                element_bytes: size_of::<T>(),
                arena_bytes,
            });
        }
    }
    Ok(())
}

fn make<T>(stream: &Arc<CudaStream>, base: u64, spans: &Spans) -> Vec<Alias<T>> {
    spans
        .as_slice()
        .iter()
        .map(|span: &Span| {
            // SAFETY: `check` proved `[span.byte, span.byte + len * size_of::<T>())` lies inside
            // the arena allocation `base` points into and starts aligned for `T`, so the pointer is
            // valid for `len` elements of `T`. The memory is zeroed or written by earlier launches
            // before a kernel reads it (the arena is allocated with `alloc_zeros`) and every `f32`,
            // `u32`, `u64` and `u16` bit pattern is valid. The slice is wrapped in an `Alias` at once,
            // which never frees it.
            let slice = unsafe { stream.upgrade_device_ptr::<T>(base + span.byte, span.len) };
            Alias(ManuallyDrop::new(slice))
        })
        .collect()
}

/// `bytes` as `len` `f32` values: a weight tensor of the weight store, whose buffers are raw
/// bytes.
pub(super) fn f32_weights(bytes: &CudaSlice<u8>, len: usize) -> Option<CudaView<'_, f32>> {
    // SAFETY: the caller loaded the tensor as an `F32` tensor of `len` elements through the weight
    // store (`transmute` returns `None` if the buffer is shorter than `len` floats); device
    // allocations are 256-byte aligned and every bit pattern is a valid `f32`.
    unsafe { bytes.transmute::<f32>(len) }
}

/// `bytes` as `len` FP16 values (as `u16` bits): a tensor-core convolution's weights, uploaded as FP16.
pub(super) fn f16_weights(bytes: &CudaSlice<u8>, len: usize) -> Option<CudaView<'_, u16>> {
    // SAFETY: the caller uploaded the tensor as an FP16 tensor of `len` elements (`transmute`
    // returns `None` if the buffer is shorter than `len` halves); device allocations are 256-byte
    // aligned and every bit pattern is a valid `u16`.
    unsafe { bytes.transmute::<u16>(len) }
}

/// `bytes` as `len` `i32` token ids: the program's token input, uploaded as little-endian words.
pub(super) fn i32_ids(bytes: &CudaSlice<u8>, len: usize) -> Option<CudaView<'_, i32>> {
    // SAFETY: the caller uploaded `len` `i32` words with `Bound::upload_ids` (`transmute` returns
    // `None` if the buffer is shorter than `len` words); device allocations are 256-byte aligned
    // and every bit pattern is a valid `i32`.
    unsafe { bytes.transmute::<i32>(len) }
}

/// `bytes` as `len` `f32` input values: the program's values input, uploaded as little-endian words.
pub(super) fn f32_values(bytes: &CudaSlice<u8>, len: usize) -> Option<CudaView<'_, f32>> {
    // SAFETY: the caller uploaded `len` `f32` words as the session's input (`transmute` returns
    // `None` if the buffer is shorter than `len` words); device allocations are 256-byte aligned
    // and every bit pattern is a valid `f32`.
    unsafe { bytes.transmute::<f32>(len) }
}

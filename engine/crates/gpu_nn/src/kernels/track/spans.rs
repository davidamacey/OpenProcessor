//! Device memory named by address: what the `track` launchers take when the caller orders its work
//! itself and wants no per-buffer bookkeeping.
//!
//! A cudarc `CudaSlice` or `CudaView` made while the context tracks events carries two events, and
//! every launch that names one waits on and records them (cuStreamWaitEvent, cuEventRecord;
//! `PushKernelArg` in cudarc 0.19.10 `driver/safe/launch.rs`). Memory that is lent to a call from
//! outside has to be wrapped in a fresh slice first, which creates two more events and destroys
//! them again (`upgrade_device_ptr` and `leak`, `driver/safe/core.rs`). The context-wide
//! `disable_event_tracking` switch would remove both, and with them the protection of every other
//! user of the context. A [`Span`] is the address and the length only: the launcher checks the
//! length, and the caller's rule is the one the CUDA Programming Guide gives for a stream: work
//! queued on one stream runs in order (section "Streams"), so buffers that every launch of a call
//! names on the same stream need no event between them.

use std::fmt;
use std::marker::PhantomData;

use cudakit::cudarc::driver::{
    CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut, SyncOnDrop,
};

/// `len` elements of device memory at an address, read by the launches they are passed to.
pub struct Span<'a, T> {
    ptr: u64,
    len: usize,
    lent: PhantomData<&'a [T]>,
}

impl<T> Clone for Span<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Span<'_, T> {}

impl<T> fmt::Debug for Span<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Span({:#x}, {})", self.ptr, self.len)
    }
}

impl<'a, T> Span<'a, T> {
    /// `len` elements of `T` at device address `ptr`.
    ///
    /// # Safety
    ///
    /// `ptr` addresses `len` initialised elements of device memory of the launching context. They
    /// stay allocated for `'a`, and nothing outside the stream of the launch that takes the span
    /// writes them while it runs (the caller orders every other writer before the launch).
    #[must_use]
    pub unsafe fn from_device(ptr: u64, len: usize) -> Self {
        Self {
            ptr,
            len,
            lent: PhantomData,
        }
    }

    /// Elements in the span.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the span holds no element.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The device address of the first element.
    #[must_use]
    pub fn address(&self) -> u64 {
        self.ptr
    }

    /// The `len` elements from `offset`, or `None` when they do not fit.
    #[must_use]
    pub fn sub(&self, offset: usize, len: usize) -> Option<Self> {
        let end = offset.checked_add(len)?;
        if end > self.len {
            return None;
        }
        Some(Self {
            ptr: self.ptr + (offset * size_of::<T>()) as u64,
            len,
            lent: PhantomData,
        })
    }

    /// The same memory as elements of `U`, which must have the size and alignment of `T` (a
    /// buffer of words that holds `f32` and `u32` sections).
    #[must_use]
    pub fn cast<U>(self) -> Span<'a, U> {
        const { assert!(size_of::<T>() == size_of::<U>() && align_of::<T>() == align_of::<U>()) };
        Span {
            ptr: self.ptr,
            len: self.len,
            lent: PhantomData,
        }
    }
}

/// `len` elements of device memory at an address, written (and read) by the launches they are
/// passed to.
pub struct SpanMut<'a, T> {
    ptr: u64,
    len: usize,
    lent: PhantomData<&'a mut [T]>,
}

impl<T> fmt::Debug for SpanMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SpanMut({:#x}, {})", self.ptr, self.len)
    }
}

impl<T> SpanMut<'_, T> {
    /// `len` elements of `T` at device address `ptr`.
    ///
    /// # Safety
    ///
    /// As [`Span::from_device`], and nothing else reads or writes the elements while a launch that
    /// takes the span runs, other than launches on the same stream.
    #[must_use]
    pub unsafe fn from_device(ptr: u64, len: usize) -> Self {
        Self {
            ptr,
            len,
            lent: PhantomData,
        }
    }

    /// Elements in the span.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the span holds no element.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The device address of the first element.
    #[must_use]
    pub fn address(&self) -> u64 {
        self.ptr
    }

    /// The same elements for a read.
    #[must_use]
    pub fn as_span(&self) -> Span<'_, T> {
        Span {
            ptr: self.ptr,
            len: self.len,
            lent: PhantomData,
        }
    }

    /// The same elements, lent for a shorter time, so the span can be passed again afterwards.
    #[must_use]
    pub fn reborrow(&mut self) -> SpanMut<'_, T> {
        SpanMut {
            ptr: self.ptr,
            len: self.len,
            lent: PhantomData,
        }
    }

    /// The first `mid` elements and the rest, or `None` when `mid` is past the end.
    #[must_use]
    pub fn split_at(self, mid: usize) -> Option<(Self, Self)> {
        if mid > self.len {
            return None;
        }
        let head = Self {
            ptr: self.ptr,
            len: mid,
            lent: PhantomData,
        };
        let tail = Self {
            ptr: self.ptr + (mid * size_of::<T>()) as u64,
            len: self.len - mid,
            lent: PhantomData,
        };
        Some((head, tail))
    }
}

/// A view as a read span for the length of a launch. Dropping the guard records the view's read
/// event, so cudarc's own ordering between streams stays what it was for the view-taking launchers.
pub(super) fn read<'a, T>(
    view: &'a CudaView<'_, T>,
    stream: &'a CudaStream,
) -> (Span<'a, T>, SyncOnDrop<'a>) {
    let (ptr, guard) = view.device_ptr(stream);
    // SAFETY: `view` addresses `view.len()` elements of live device memory for the borrow `'a`, and
    // cudarc made the stream wait for the view's last write.
    (unsafe { Span::from_device(ptr, view.len()) }, guard)
}

/// A mutable view as a write span for the length of a launch; the guard records the view's write
/// event on drop.
pub(super) fn write<'a, T>(
    view: &'a mut CudaViewMut<'_, T>,
    stream: &'a CudaStream,
) -> (SpanMut<'a, T>, SyncOnDrop<'a>) {
    let len = view.len();
    let (ptr, guard) = view.device_ptr_mut(stream);
    // SAFETY: `view` addresses `len` elements of live device memory, borrowed exclusively for
    // `'a`, and cudarc made the stream wait for the view's last reads and writes.
    (unsafe { SpanMut::from_device(ptr, len) }, guard)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(len: usize) -> Span<'static, f32> {
        // SAFETY: the tests only do arithmetic on the address; nothing dereferences it.
        unsafe { Span::from_device(0x1000, len) }
    }

    #[test]
    fn a_sub_span_moves_the_address_by_whole_elements() {
        let sub = span(10).sub(3, 4).expect("fits");
        assert_eq!((sub.address(), sub.len()), (0x1000 + 12, 4));
    }

    #[test]
    fn a_sub_span_past_the_end_is_refused() {
        assert!(span(10).sub(7, 4).is_none());
        assert!(span(10).sub(10, 0).is_some(), "an empty tail is a span");
        assert!(span(10).sub(usize::MAX, 2).is_none(), "no overflow");
    }

    #[test]
    fn a_cast_keeps_the_address_and_the_length() {
        let words = span(6).cast::<u32>();
        assert_eq!((words.address(), words.len()), (0x1000, 6));
    }

    #[test]
    fn a_split_covers_the_span_once() {
        // SAFETY: arithmetic only, as above.
        let all = unsafe { SpanMut::<f32>::from_device(0x2000, 8) };
        let (head, tail) = all.split_at(3).expect("fits");
        assert_eq!((head.address(), head.len()), (0x2000, 3));
        assert_eq!((tail.address(), tail.len()), (0x2000 + 12, 5));
    }

    #[test]
    fn a_split_past_the_end_is_refused() {
        // SAFETY: arithmetic only, as above.
        let all = unsafe { SpanMut::<u8>::from_device(0x2000, 8) };
        assert!(all.split_at(9).is_none());
    }
}

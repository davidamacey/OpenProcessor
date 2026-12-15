//! The size a camera RAW develops to: what a full LibRaw decode of it yields, read from the headers.
//!
//! A RAW served by the JPEG inside it is stored with the preview's own size, so the photo row must
//! be given the full size separately: zoom, print and export size their requests from it
//! (plan 08 section 4.7). ExifTool's nominal `ImageSize` is not that number (a Fujifilm sensor
//! with rotated pixels, a pixel aspect other than one, an inset crop all change it), so the size
//! comes from LibRaw itself: `libraw_open_file` reads the headers through a file stream, and
//! `libraw_adjust_sizes_info_only` then applies, without unpacking a single sample, the same
//! pixel-aspect and flip rules `libraw_dcraw_process` applies, so `iwidth` and `iheight` are the
//! upright size of the decode. Reference: <https://www.libraw.org/docs/API-C.html> and
//! <https://www.libraw.org/docs/API-datastruct.html> (`libraw_image_sizes_t`).
//!
//! This is the one place `op_media` calls into C; the crate otherwise forbids unsafe code.

use std::ffi::{CStr, CString, c_int};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use libraw_sys::{
    LIBRAW_FILE_UNSUPPORTED, LIBRAW_SUCCESS, libraw_adjust_sizes_info_only, libraw_close,
    libraw_data_t, libraw_init, libraw_open_file, libraw_strerror,
};

/// Why no size came out of a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawSizeError {
    /// LibRaw does not read this file as a camera RAW it supports.
    NotRaw,
    /// LibRaw could not read the headers (the file is cut, damaged or unreadable).
    Unreadable(String),
    /// The path cannot be handed to C (it holds a NUL byte).
    BadPath,
}

impl std::fmt::Display for RawSizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotRaw => f.write_str("LibRaw does not read this file as a camera RAW"),
            Self::Unreadable(why) => write!(f, "LibRaw could not read the file: {why}"),
            Self::BadPath => f.write_str("the path holds a NUL byte"),
        }
    }
}

impl std::error::Error for RawSizeError {}

/// A LibRaw handle, closed when it goes out of scope.
struct Handle(*mut libraw_data_t);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `libraw_init`, is not null (checked in `open`) and is
        // closed exactly once, here.
        unsafe { libraw_close(self.0) };
    }
}

fn describe(code: c_int) -> String {
    // SAFETY: `libraw_strerror` returns a pointer to a static NUL-terminated string for any code.
    unsafe { CStr::from_ptr(libraw_strerror(code)) }
        .to_string_lossy()
        .into_owned()
}

/// The upright width and height a full decode of the RAW at `path` yields.
///
/// Blocking file I/O: call it from a blocking task. It reads headers only, so its cost does not
/// grow with the sensor size.
///
/// # Errors
///
/// [`RawSizeError::NotRaw`] when LibRaw refuses the format, [`RawSizeError::Unreadable`] when it
/// cannot read the headers, [`RawSizeError::BadPath`] for a path with a NUL byte.
pub fn developed_size(path: &Path) -> Result<(u32, u32), RawSizeError> {
    let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| RawSizeError::BadPath)?;
    // SAFETY: `libraw_init(0)` takes no pointer; the handle is checked for null and owned by `Handle`.
    let raw = unsafe { libraw_init(0) };
    if raw.is_null() {
        return Err(RawSizeError::Unreadable(
            "LibRaw could not allocate its handle".to_owned(),
        ));
    }
    let handle = Handle(raw);
    // SAFETY: `handle.0` is a live handle and `c_path` is a NUL-terminated string that outlives the call.
    let opened = unsafe { libraw_open_file(handle.0, c_path.as_ptr()) };
    if opened == LIBRAW_FILE_UNSUPPORTED {
        return Err(RawSizeError::NotRaw);
    }
    if opened != LIBRAW_SUCCESS {
        return Err(RawSizeError::Unreadable(describe(opened)));
    }
    // SAFETY: `handle.0` is a handle whose file is open (`libraw_open_file` succeeded), the only state
    // `libraw_adjust_sizes_info_only` requires.
    let adjusted = unsafe { libraw_adjust_sizes_info_only(handle.0) };
    if adjusted != LIBRAW_SUCCESS {
        return Err(RawSizeError::Unreadable(describe(adjusted)));
    }
    // SAFETY: `handle.0` is live; `sizes` is plain data that the calls above filled.
    let (width, height) = unsafe { ((*handle.0).sizes.iwidth, (*handle.0).sizes.iheight) };
    if width == 0 || height == 0 {
        return Err(RawSizeError::Unreadable(
            "the headers give no picture size".to_owned(),
        ));
    }
    Ok((u32::from(width), u32::from(height)))
}

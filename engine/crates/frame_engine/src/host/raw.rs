//! Camera RAW photos on the host route (plan 08 part A), through LibRaw 0.22.3 (`libraw_sys`).
//!
//! The engine finds a RAW by its content ([`identify`]: LibRaw opens it), never by its name. The frame
//! is developed neutrally, as plan 08 section 3.2 fixes it: camera white balance, the camera matrix to
//! sRGB, the sRGB tone curve, LibRaw's automatic brightness, highlights clipped, AHD demosaicing (one
//! pass for an X-Trans sensor), 8-bit RGB, no crop. LibRaw is asked for no rotation (`user_flip` 0): the
//! engine orients the pixels itself, with the tag [`probe`] read, as for every other container.
//!
//! Memory is bounded twice: by the photo's need ([`peak`] and `need::with_peak`, the reserve the host
//! budget grants) and by LibRaw's own documented `rawparams.max_raw_memory_mb`.
//!
//! References: the LibRaw C API (<https://www.libraw.org/docs/API-C.html>: `libraw_open_buffer`,
//! `libraw_unpack`, `libraw_dcraw_process`, `libraw_dcraw_make_mem_image`, `libraw_recycle`) and the data
//! structures (<https://www.libraw.org/docs/API-datastruct.html>: `libraw_output_params_t`,
//! `libraw_raw_unpack_params_t`, `libraw_image_sizes_t`).
//!
//! Every `unsafe` call into LibRaw is in this file, each with a `// SAFETY:` note. A [`Handle`] owns
//! one `libraw_data_t` and one decode uses one handle, so the library's reentrancy is all it needs.

use std::ffi::{CStr, c_int, c_void};
use std::marker::PhantomData;
use std::ptr::NonNull;

use libraw_sys as lr;

use super::{Pixels, Refusal, need};
use crate::scale::Scale;

/// The pixel filter value LibRaw gives a Fujifilm X-Trans sensor (`idata.filters`).
const XTRANS_FILTERS: u32 = 9;
/// LibRaw's AHD interpolation (`user_qual` 3) and PPG (2, one pass on an X-Trans sensor).
const AHD: c_int = 3;
const PPG: c_int = 2;
/// The EXIF orientation of each dcraw flip value 0 to 7 (bit 1 mirrors columns, 2 rows, 4 transposes).
const EXIF_OF_FLIP: [u32; 8] = [1, 2, 4, 3, 5, 8, 6, 7];

/// Bytes the process peaks higher by after LibRaw has identified a TIFF (its handle and the tags it read),
/// measured on a 2,500 x 2,000 TIFF by `tests/host_need.rs`: the peak rose from 46.5 MB to 47.8 MB. The
/// need of a TIFF counts it, so the estimate stays above the peak.
pub const IDENTIFY_PEAK: u64 = 2 * need::MIB;

/// What LibRaw reports about a file once it is opened: sizes, orientation and the raw buffer it will
/// allocate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Geometry {
    /// Developed size before orientation (`sizes.iwidth`, `sizes.iheight`, unrotated).
    width: u32,
    height: u32,
    /// The EXIF orientation 1 to 8 of the file.
    tag: u32,
    /// 16-bit samples in the raw buffer: `raw_width * raw_height` per colour plane.
    raw_samples: u64,
}

/// A LibRaw error code as a refusal (plan 08 section 4.6).
fn refusal(code: c_int, step: &str) -> Refusal {
    let (status, reason) = match code {
        lr::LIBRAW_FILE_UNSUPPORTED
        | lr::LIBRAW_REQUEST_FOR_NONEXISTENT_IMAGE
        | lr::LIBRAW_OUT_OF_ORDER_CALL => ("decoder", "unsupported"),
        lr::LIBRAW_DATA_ERROR | lr::LIBRAW_IO_ERROR | lr::LIBRAW_CANCELLED_BY_CALLBACK => {
            ("corrupt", "corrupt")
        }
        lr::LIBRAW_TOO_BIG | lr::LIBRAW_UNSUFFICIENT_MEMORY => ("huge", "too_large"),
        _ => ("decoder", "other"),
    };
    // SAFETY: `libraw_strerror` returns a pointer to a static NUL-terminated string for any code.
    let text = unsafe { CStr::from_ptr(lr::libraw_strerror(code)) }.to_string_lossy();
    Refusal {
        status,
        reason,
        detail: format!("LibRaw {step}: {text} ({code})"),
    }
}

fn check(code: c_int, step: &str) -> Result<(), Refusal> {
    if code == lr::LIBRAW_SUCCESS {
        Ok(())
    } else {
        Err(refusal(code, step))
    }
}

/// One `libraw_data_t`, closed when dropped. The lifetime is the file's bytes: `libraw_open_buffer`
/// keeps the pointer it is given until `libraw_unpack` has read the data or the handle is closed.
struct Handle<'a> {
    raw: NonNull<lr::libraw_data_t>,
    file: PhantomData<&'a [u8]>,
}

impl<'a> Handle<'a> {
    /// A handle with the file opened: metadata and sizes are read, no pixel is.
    fn open(data: &'a [u8]) -> Result<Self, Refusal> {
        // SAFETY: `libraw_init` takes flags by value and returns a new handle or null.
        let raw = unsafe { lr::libraw_init(0) };
        let raw = NonNull::new(raw).ok_or_else(|| Refusal {
            status: "decoder",
            reason: "other",
            detail: "libraw_init failed".into(),
        })?;
        let handle = Self {
            raw,
            file: PhantomData,
        };
        // SAFETY: the handle is live and owned here; `data` is a slice of exactly the length passed
        // and outlives the handle (`'a`), and LibRaw only reads it.
        let code = unsafe {
            lr::libraw_open_buffer(
                handle.raw.as_ptr(),
                data.as_ptr().cast::<c_void>(),
                data.len(),
            )
        };
        check(code, "open")?;
        Ok(handle)
    }

    fn data(&self) -> &lr::libraw_data_t {
        // SAFETY: the pointer is live (owned by this handle until drop) and LibRaw does not run
        // concurrently on it, because every call goes through `&mut self` or this shared borrow.
        unsafe { self.raw.as_ref() }
    }

    fn data_mut(&mut self) -> &mut lr::libraw_data_t {
        // SAFETY: as in `data`; the exclusive borrow of the handle is the exclusive access.
        unsafe { self.raw.as_mut() }
    }

    /// 16-bit samples of the raw buffer LibRaw allocates when it unpacks: one plane for a mosaic, one per
    /// colour for a file that is already full colour.
    fn raw_samples(&self) -> u64 {
        let d = self.data();
        let planes = if d.idata.filters == 0 {
            u64::try_from(d.idata.colors).unwrap_or(0)
        } else {
            1
        };
        u64::from(d.sizes.raw_width) * u64::from(d.sizes.raw_height) * planes
    }

    /// The sizes and the raw buffer after `libraw_adjust_sizes_info_only`, which also folds a flip given
    /// in degrees into 0 to 7. LibRaw swaps the sides of a transposed file there; the geometry is the
    /// stored one, because the engine orients afterwards. The call moves the handle past the point
    /// where `libraw_unpack` is allowed, so a handle that goes on to decode never calls this.
    fn geometry(&mut self) -> Result<Geometry, Refusal> {
        // SAFETY: the handle is live and was opened; the call reads and writes only its own fields.
        let code = unsafe { lr::libraw_adjust_sizes_info_only(self.raw.as_ptr()) };
        check(code, "sizes")?;
        let d = self.data();
        let flip = usize::try_from(d.sizes.flip & 7).unwrap_or(0);
        let (iw, ih) = (u32::from(d.sizes.iwidth), u32::from(d.sizes.iheight));
        let (width, height) = if flip & 4 == 0 { (iw, ih) } else { (ih, iw) };
        Ok(Geometry {
            width,
            height,
            tag: EXIF_OF_FLIP[flip],
            raw_samples: self.raw_samples(),
        })
    }

    /// The development parameters of plan 08 section 3.2.
    fn develop(&mut self, half: bool, memory_mib: u32) {
        let filters = self.data().idata.filters;
        let d = self.data_mut();
        d.params.user_flip = 0;
        d.params.half_size = c_int::from(half);
        d.params.use_camera_wb = 1;
        d.params.output_color = 1;
        d.params.gamm[0] = 1.0 / 2.4;
        d.params.gamm[1] = 12.92;
        d.params.output_bps = 8;
        d.params.user_qual = if filters == XTRANS_FILTERS { PPG } else { AHD };
        d.rawparams.max_raw_memory_mb = memory_mib;
    }

    /// Unpack, develop and copy the picture out as 8-bit RGB.
    fn pixels(&mut self) -> Result<Pixels, Refusal> {
        // SAFETY: the handle is live and was opened; the data it reads is the `'a` buffer.
        let unpacked = unsafe { lr::libraw_unpack(self.raw.as_ptr()) };
        check(unpacked, "unpack")?;
        // SAFETY: as above, after a successful unpack.
        let developed = unsafe { lr::libraw_dcraw_process(self.raw.as_ptr()) };
        check(developed, "develop")?;
        let mut error: c_int = 0;
        // SAFETY: as above; `error` is a live `c_int` the call writes.
        let made = unsafe { lr::libraw_dcraw_make_mem_image(self.raw.as_ptr(), &raw mut error) };
        let made = Made::new(made).ok_or_else(|| refusal(error, "make image"))?;
        // the raw and `image` buffers are freed before the copy, so the copy is not added to them
        // SAFETY: the handle is live; the made image is a separate allocation, freed by `Made`.
        unsafe { lr::libraw_recycle(self.raw.as_ptr()) };
        made.rgb()
    }
}

impl Drop for Handle<'_> {
    fn drop(&mut self) {
        // SAFETY: the handle came from `libraw_init` and is closed once, here.
        unsafe { lr::libraw_close(self.raw.as_ptr()) }
    }
}

/// A picture made by `libraw_dcraw_make_mem_image`, freed with `libraw_dcraw_clear_mem` when dropped.
struct Made(NonNull<lr::libraw_processed_image_t>);

impl Made {
    fn new(image: *mut lr::libraw_processed_image_t) -> Option<Self> {
        NonNull::new(image).map(Self)
    }

    /// The picture as `Pixels`, when it is the 8-bit three-colour bitmap that was asked for.
    fn rgb(&self) -> Result<Pixels, Refusal> {
        // SAFETY: the pointer is live until `Drop`; the header fields are plain integers.
        let image = unsafe { self.0.as_ref() };
        let (width, height) = (u32::from(image.width), u32::from(image.height));
        let len = u64::from(width) * u64::from(height) * 3;
        if image.type_ != lr::LIBRAW_IMAGE_BITMAP
            || image.colors != 3
            || image.bits != 8
            || u64::from(image.data_size) != len
        {
            return Err(Refusal {
                status: "decoder",
                reason: "other",
                detail: format!(
                    "LibRaw made type {} with {} colours of {} bits and {} bytes, not an 8-bit RGB bitmap",
                    image.type_, image.colors, image.bits, image.data_size
                ),
            });
        }
        // SAFETY: `data_size` bytes follow the header in the same allocation (the C flexible array
        // member `data`), and `len` is that size, checked just above.
        let bytes = unsafe { std::slice::from_raw_parts(image.data.as_ptr(), len as usize) };
        Ok(Pixels {
            rgb: bytes.to_vec(),
            width,
            height,
        })
    }
}

impl Drop for Made {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `libraw_dcraw_make_mem_image` and is cleared once, here.
        unsafe { lr::libraw_dcraw_clear_mem(self.0.as_ptr()) }
    }
}

/// Whether LibRaw opens `data` as a camera RAW (metadata only, no unpack). Every refusal is `false`,
/// so a file that is not a RAW stays with the container its first bytes name.
pub fn identify(data: &[u8]) -> bool {
    Handle::open(data).is_ok()
}

/// The developed size before orientation and the EXIF orientation of the file, from the header alone.
pub fn probe(data: &[u8]) -> Result<(u32, u32, u32), Refusal> {
    let g = Handle::open(data)?.geometry()?;
    Ok((g.width, g.height, g.tag))
}

/// Whether the decode at `scale` is LibRaw's half-size mode (a 2 x 2 superpixel, no demosaic): from a
/// scale of 1/2 or less the photo is shrunk anyway, and the mode costs a quarter of the time and memory.
fn half_size(scale: Scale) -> bool {
    scale.num * 2 <= scale.denom
}

/// The pixels the decode makes before any shrinking.
fn developed_pixels(g: &Geometry, scale: Scale) -> u64 {
    if half_size(scale) {
        u64::from(g.width.div_ceil(2)) * u64::from(g.height.div_ceil(2))
    } else {
        u64::from(g.width) * u64::from(g.height)
    }
}

/// The decode path's bytes beyond what `need::base` counts (the file, the frame, the oriented copy), at
/// the moment the made image exists beside the raw buffer and LibRaw's four-channel `image`:
///
/// ```text
/// 2 * raw_samples        the raw buffer (16-bit samples)
/// + 8 * developed_px     imgdata.image, four u16 per pixel
/// + 3 * developed_px     the made 8-bit RGB picture
/// + 3 * developed_px     the copy in `Pixels`, only when the frame is then shrunk to another size
/// ```
///
/// # Errors
///
/// The refusal of a file LibRaw does not open.
pub fn peak(data: &[u8], frame: (u32, u32), scale: Scale) -> Result<u64, Refusal> {
    let g = Handle::open(data)?.geometry()?;
    let pixels = developed_pixels(&g, scale);
    let shrunk_copy = if u64::from(frame.0) * u64::from(frame.1) == pixels {
        0
    } else {
        3 * pixels
    };
    Ok(2 * g.raw_samples + 11 * pixels + shrunk_copy)
}

/// The upright-less frame (stored order) at `scale`: half-size from 1/2 down, full size above it. The
/// caller shrinks to the exact target and orients.
///
/// `memory` is the photo's need in bytes; LibRaw's own limit is the raw buffer it may allocate, which is
/// never more than the need, and `max_raw_memory_mb` is set to that buffer plus a MiB of slack.
///
/// # Errors
///
/// The refusal of a file LibRaw does not open, unpack or develop.
pub fn decode(data: &[u8], scale: Scale, memory: u64) -> Result<Pixels, Refusal> {
    let mut handle = Handle::open(data)?;
    let raw_mib = (2 * handle.raw_samples()).div_ceil(need::MIB) + 1;
    let limit = raw_mib.min(memory.div_ceil(need::MIB).max(1));
    handle.develop(half_size(scale), u32::try_from(limit).unwrap_or(u32::MAX));
    handle.pixels()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flip_table_lists_the_exif_orientation_of_each_dcraw_value() {
        // dcraw's own map from the EXIF tag to the flip is "50132467"[tag & 7]; this table is its inverse
        let dcraw = b"50132467";
        for tag in 1u32..=8 {
            let flip = usize::from(dcraw[(tag & 7) as usize] - b'0');
            assert_eq!(
                EXIF_OF_FLIP[flip], tag,
                "EXIF tag {tag} is dcraw flip {flip}"
            );
        }
    }

    #[test]
    fn libraw_error_codes_become_the_plain_statuses_of_plan_08() {
        for (code, status, reason) in [
            (lr::LIBRAW_FILE_UNSUPPORTED, "decoder", "unsupported"),
            (
                lr::LIBRAW_REQUEST_FOR_NONEXISTENT_IMAGE,
                "decoder",
                "unsupported",
            ),
            (lr::LIBRAW_OUT_OF_ORDER_CALL, "decoder", "unsupported"),
            (lr::LIBRAW_DATA_ERROR, "corrupt", "corrupt"),
            (lr::LIBRAW_IO_ERROR, "corrupt", "corrupt"),
            (lr::LIBRAW_CANCELLED_BY_CALLBACK, "corrupt", "corrupt"),
            (lr::LIBRAW_TOO_BIG, "huge", "too_large"),
            (lr::LIBRAW_UNSUFFICIENT_MEMORY, "huge", "too_large"),
            (lr::LIBRAW_UNSPECIFIED_ERROR, "decoder", "other"),
        ] {
            let r = refusal(code, "test");
            assert_eq!((r.status, r.reason), (status, reason), "code {code}");
            assert!(r.detail.contains("LibRaw test"), "{}", r.detail);
        }
    }

    #[test]
    fn half_size_is_chosen_from_one_half_down() {
        let scale = |num, denom| Scale { num, denom };
        assert!(half_size(scale(1, 2)));
        assert!(half_size(scale(3, 8)));
        assert!(!half_size(scale(5, 8)));
        assert!(!half_size(Scale::ONE));
    }
}

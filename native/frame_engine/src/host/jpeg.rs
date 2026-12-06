//! The host JPEG decode: libjpeg-turbo through its TurboJPEG 3 API, as `src/utils/image_decode.py`
//! decodes a JPEG (plan 17 section 3, "Host JPEG").
//!
//! * A JPEG Pillow opens as `RGB` or `L` (one or three components) goes to simplejpeg 1.9.0:
//!   `tjDecompressHeader3`, then `tjDecompress2` to RGB with `TJFLAG_STOPONWARNING`, accurate DCT
//!   and fancy upsampling (TurboJPEG's defaults). Strict: every libjpeg warning (a truncated file,
//!   corrupt entropy data) fails the decode. Two failures take Pillow's path instead, as the API
//!   does: the header read's "Could not determine subsampling level" (`tjDecompressHeader3`
//!   throws it for `TJSAMP_UNKNOWN`) and the warning "Invalid SOS parameters for sequential JPEG".
//!   A third does too, which the API did not have: "extraneous bytes before marker" (the blocks of
//!   a restart interval are all decoded and bytes are left over, an encoder fault of Samsung's
//!   phone previews). The decode that follows lets every libjpeg warning through, as Pillow's does,
//!   so damage elsewhere in the same file is not told apart (TurboJPEG reports no warning count).
//! * Pillow's path (those three, and a CMYK or YCCK file, which Pillow opens as `CMYK`): libjpeg
//!   without the stop on warnings, as Pillow's decoder runs it, except that a file without its
//!   end-of-image marker is refused (Pillow raises "image file is truncated" with
//!   `LOAD_TRUNCATED_IMAGES` off). CMYK samples are always inverted (Pillow's raw mode `CMYK;I`,
//!   "assume adobe conventions", whatever the file's segments say), then converted as
//!   `Image.convert('RGB')` does.
//!
//! * Every decode is bounded and may be reduced (`docs/design/large_photo_decode_plan.md`
//!   section 5): `TJPARAM_MAXPIXELS` refuses a source past the engine's pixel ceiling,
//!   `TJPARAM_SCANLIMIT` a progressive file of more than [`SCAN_LIMIT`] scans, `TJPARAM_MAXMEMORY`
//!   caps libjpeg's own pool at the photo's reserve (an allocation past it fails the decode), and
//!   `tj3SetScalingFactor` decodes at a fraction of the table `tj3GetScalingFactors` reports, to
//!   exactly `TJSCALED` size.
//!
//! TurboJPEG documents `TJPARAM_STOPONWARNING`, `TJPARAM_MAXPIXELS`, `TJPARAM_MAXMEMORY`,
//! `TJPARAM_SCANLIMIT`, `tj3SetScalingFactor` and `tj3Decompress8` in the TurboJPEG C API of
//! libjpeg-turbo 3.1 (<https://libjpeg-turbo.org/Documentation/Documentation> links it; the
//! `turbojpeg-sys` 1.2.0 bindings carry the same text); the handle is one per call, so nothing is
//! shared between threads.

use std::ffi::CStr;
use std::ptr::NonNull;

use turbojpeg_sys as tj;

use super::modes::cmyk_to_rgb;
use super::need;
use crate::scale::{MAX_SOURCE_PIXELS, Scale};

/// The most scans a progressive file may have. Real encoders write tens at most (libjpeg's default
/// script writes 10); more is the exploit `TJPARAM_SCANLIMIT` guards against.
pub const SCAN_LIMIT: i32 = 500;

/// `tjDecompressHeader3`'s refusal that sends simplejpeg's caller to Pillow.
const HEADER_REJECTED: &str = "Could not determine subsampling level";
/// The libjpeg warning Pillow decodes through (`image_decode.SOS_WARNING`).
const SOS_WARNING: &str = "Invalid SOS parameters for sequential JPEG";
/// libjpeg's `JWRN_EXTRANEOUS_DATA` ("Corrupt JPEG data: N extraneous bytes before marker 0xNN"):
/// bytes between the last block of a restart interval and the next marker. The blocks are all
/// decoded; Samsung's phone DNGs carry a full-size preview with this encoder fault.
const EXTRANEOUS_WARNING: &str = "extraneous bytes before marker";

/// One TurboJPEG decompressor, destroyed when dropped.
struct Handle(NonNull<std::ffi::c_void>);

impl Handle {
    /// A decompressor bounded by the engine's ceilings and, when `memory` is given, by that many
    /// bytes of libjpeg pool (whole MiB, at least one).
    fn new(memory: Option<u64>) -> Result<Self, String> {
        Self::with_limits(memory, SCAN_LIMIT)
    }

    /// [`Handle::new`] with the progressive scan limit given.
    fn with_limits(memory: Option<u64>, scans: i32) -> Result<Self, String> {
        // SAFETY: `tj3Init` takes the init type by value and returns a new handle or null.
        let raw = unsafe { tj::tj3Init(tj::TJINIT_TJINIT_DECOMPRESS as i32) };
        let mut handle = NonNull::new(raw)
            .map(Handle)
            .ok_or_else(|| "tj3Init failed".to_owned())?;
        let pixels = i32::try_from(MAX_SOURCE_PIXELS).map_err(|e| e.to_string())?;
        handle.set(tj::TJPARAM_TJPARAM_MAXPIXELS, pixels)?;
        handle.set(tj::TJPARAM_TJPARAM_SCANLIMIT, scans)?;
        if let Some(bytes) = memory {
            handle.set(tj::TJPARAM_TJPARAM_MAXMEMORY, need::limit_mib(bytes))?;
        }
        Ok(handle)
    }

    /// Decode at `scale` from now on (an entry of the library's table).
    fn scale(&mut self, scale: Scale) -> Result<(), String> {
        let factor = tj::tjscalingfactor {
            num: i32::try_from(scale.num).map_err(|e| e.to_string())?,
            denom: i32::try_from(scale.denom).map_err(|e| e.to_string())?,
        };
        // SAFETY: the handle is live and owned by this value; the factor is passed by value.
        if unsafe { tj::tj3SetScalingFactor(self.0.as_ptr(), factor) } != 0 {
            return Err(self.error());
        }
        Ok(())
    }

    fn error(&self) -> String {
        // SAFETY: the handle is live; `tj3GetErrorStr` returns a NUL-terminated string owned by
        // the handle (or a static one), read before the handle is used again.
        unsafe { CStr::from_ptr(tj::tj3GetErrorStr(self.0.as_ptr())) }
            .to_string_lossy()
            .into_owned()
    }

    fn set(&mut self, param: tj::TJPARAM, value: i32) -> Result<(), String> {
        // SAFETY: the handle is live and owned by this value; parameters are plain integers.
        if unsafe { tj::tj3Set(self.0.as_ptr(), param as i32, value) } != 0 {
            return Err(self.error());
        }
        Ok(())
    }

    fn get(&mut self, param: tj::TJPARAM) -> i32 {
        // SAFETY: the handle is live and owned by this value.
        unsafe { tj::tj3Get(self.0.as_ptr(), param as i32) }
    }

    /// A failed call's error, unless it was only a warning and warnings are allowed (TurboJPEG
    /// returns -1 with `TJERR_WARNING` when the stop on warnings is off and the call completed).
    fn check(&mut self, rc: i32, warnings_allowed: bool) -> Result<(), String> {
        if rc == 0 {
            return Ok(());
        }
        // SAFETY: the handle is live and owned by this value.
        let code = unsafe { tj::tj3GetErrorCode(self.0.as_ptr()) };
        if warnings_allowed && code == tj::TJERR_TJERR_WARNING as i32 {
            return Ok(());
        }
        Err(self.error())
    }

    fn header(&mut self, data: &[u8], warnings_allowed: bool) -> Result<(), String> {
        // SAFETY: `data` is a live slice of exactly the length passed; the library only reads it.
        let rc = unsafe {
            tj::tj3DecompressHeader(self.0.as_ptr(), data.as_ptr(), data.len() as tj::size_t)
        };
        self.check(rc, warnings_allowed)
    }

    /// Decode into `out`, `width * height * channels` bytes of `format`.
    fn decompress(
        &mut self,
        data: &[u8],
        out: &mut [u8],
        width: usize,
        format: tj::TJPF,
        channels: usize,
        warnings_allowed: bool,
    ) -> Result<(), String> {
        let pitch = i32::try_from(width * channels).map_err(|_| "row too wide".to_owned())?;
        // SAFETY: `data` is live for the call; `out` holds `pitch * height` bytes for the header
        // just read (checked by the caller), so the library writes inside it.
        let rc = unsafe {
            tj::tj3Decompress8(
                self.0.as_ptr(),
                data.as_ptr(),
                data.len() as tj::size_t,
                out.as_mut_ptr(),
                pitch,
                format,
            )
        };
        self.check(rc, warnings_allowed)
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle came from `tj3Init` and is destroyed once, here.
        unsafe { tj::tj3Destroy(self.0.as_ptr()) }
    }
}

/// What a decode gives: interleaved RGB rows of `width x height`.
#[derive(Debug)]
pub struct Rgb {
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// How a decode is reduced and bounded: the fraction of the source size and the bytes libjpeg may
/// allocate (`None`: no limit, for the photo nvJPEG refused, which is unadmitted).
#[derive(Debug, Clone, Copy)]
pub struct Bounds {
    /// The decode scale.
    pub scale: Scale,
    /// The pool limit in bytes.
    pub memory: Option<u64>,
}

/// Pillow's mode for a JPEG with `components` components: `RGB`/`L` take simplejpeg, the rest
/// (`CMYK`) Pillow's own decoder.
pub fn decode(data: &[u8], components: u32, has_end: bool, bounds: Bounds) -> Result<Rgb, String> {
    if matches!(components, 1 | 3) {
        match strict(data, bounds) {
            Ok(rgb) => Ok(rgb),
            Err(e)
                if e.contains(HEADER_REJECTED)
                    || e.contains(SOS_WARNING)
                    || e.contains(EXTRANEOUS_WARNING) =>
            {
                lenient(data, has_end, bounds)
            }
            Err(e) => Err(e),
        }
    } else {
        lenient(data, has_end, bounds)
    }
}

/// The size the decode writes: the header's, at the scale just set (`TJSCALED`).
fn dims(h: &mut Handle, scale: Scale) -> Result<(usize, usize), String> {
    let mut side = |param| -> Result<usize, String> {
        let v = u32::try_from(h.get(param)).map_err(|e| e.to_string())?;
        usize::try_from(scale.scaled(v)).map_err(|e| e.to_string())
    };
    Ok((
        side(tj::TJPARAM_TJPARAM_JPEGWIDTH)?,
        side(tj::TJPARAM_TJPARAM_JPEGHEIGHT)?,
    ))
}

fn rgb(pixels: Vec<u8>, w: usize, h: usize) -> Result<Rgb, String> {
    Ok(Rgb {
        pixels,
        width: u32::try_from(w).map_err(|e| e.to_string())?,
        height: u32::try_from(h).map_err(|e| e.to_string())?,
    })
}

/// simplejpeg's `decode_jpeg(data, colorspace='RGB')` with its default `strict=True`.
fn strict(data: &[u8], bounds: Bounds) -> Result<Rgb, String> {
    let mut h = Handle::new(bounds.memory)?;
    h.set(tj::TJPARAM_TJPARAM_STOPONWARNING, 1)?;
    h.header(data, false)?;
    if h.get(tj::TJPARAM_TJPARAM_SUBSAMP) == tj::TJSAMP_TJSAMP_UNKNOWN {
        return Err(format!("{HEADER_REJECTED} of JPEG image"));
    }
    h.scale(bounds.scale)?;
    let (w, ht) = dims(&mut h, bounds.scale)?;
    let mut out = vec![0u8; w * ht * 3];
    h.decompress(data, &mut out, w, tj::TJPF_TJPF_RGB, 3, false)?;
    rgb(out, w, ht)
}

/// Pillow's decoder: warnings do not stop it; a missing end-of-image marker does.
fn lenient(data: &[u8], has_end: bool, bounds: Bounds) -> Result<Rgb, String> {
    if !has_end {
        return Err("image file is truncated".into());
    }
    let mut h = Handle::new(bounds.memory)?;
    h.header(data, true)?;
    h.scale(bounds.scale)?;
    let (w, ht) = dims(&mut h, bounds.scale)?;
    let cs = h.get(tj::TJPARAM_TJPARAM_COLORSPACE);
    let cmyk_space = [tj::TJCS_TJCS_CMYK, tj::TJCS_TJCS_YCCK].map(|c| c as i32);
    if cmyk_space.contains(&cs) {
        let mut cmyk = vec![0u8; w * ht * 4];
        h.decompress(data, &mut cmyk, w, tj::TJPF_TJPF_CMYK, 4, true)?;
        for v in &mut cmyk {
            *v = 255 - *v;
        }
        return rgb(cmyk_to_rgb(&cmyk), w, ht);
    }
    let mut out = vec![0u8; w * ht * 3];
    h.decompress(data, &mut out, w, tj::TJPF_TJPF_RGB, 3, true)?;
    rgb(out, w, ht)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jpeg_header::jpeg_header;

    fn set(handle: tj::tjhandle, param: tj::TJPARAM, value: i32) {
        // SAFETY: `handle` is a live compressor of the caller; parameters are plain integers.
        let rc = unsafe { tj::tj3Set(handle, param as i32, value) };
        assert_eq!(rc, 0, "tj3Set {param}");
    }

    /// A 4:2:0 progressive JPEG of `width x height` made with TurboJPEG.
    fn progressive(width: usize, height: usize) -> Vec<u8> {
        let rgb: Vec<u8> = (0..width * height * 3).map(|i| (i % 251) as u8).collect();
        // SAFETY: `tj3Init` takes the init type by value and returns a handle or null.
        let handle = unsafe { tj::tj3Init(tj::TJINIT_TJINIT_COMPRESS as i32) };
        assert!(!handle.is_null());
        set(handle, tj::TJPARAM_TJPARAM_QUALITY, 80);
        set(handle, tj::TJPARAM_TJPARAM_PROGRESSIVE, 1);
        set(handle, tj::TJPARAM_TJPARAM_SUBSAMP, tj::TJSAMP_TJSAMP_420);
        let mut out: *mut u8 = std::ptr::null_mut();
        let mut size: tj::size_t = 0;
        // SAFETY: `rgb` holds `width * height * 3` bytes read with a pitch of 0; `out` and `size`
        // are live locals the call fills with a library-owned buffer.
        let rc = unsafe {
            tj::tj3Compress8(
                handle,
                rgb.as_ptr(),
                i32::try_from(width).expect("a width"),
                0,
                i32::try_from(height).expect("a height"),
                tj::TJPF_TJPF_RGB,
                &raw mut out,
                &raw mut size,
            )
        };
        assert_eq!(rc, 0, "tj3Compress8");
        // SAFETY: on success `out` points to `size` bytes owned by the library; they are copied
        // before the buffer and the handle are freed, each once.
        let jpeg = unsafe { std::slice::from_raw_parts(out, size as usize) }.to_vec();
        // SAFETY: `out` came from `tj3Compress8`; `handle` from `tj3Init`.
        unsafe {
            tj::tj3Free(out.cast());
            tj::tj3Destroy(handle);
        }
        jpeg
    }

    #[test]
    fn the_memory_limit_is_the_reserve_and_a_decode_that_needs_more_fails_closed() {
        let file = progressive(2048, 1536);
        let coefficients = need::coefficient_bytes(&jpeg_header(&file));
        assert!(coefficients > 8 << 20, "{coefficients}");
        let bounds = |memory| Bounds {
            scale: Scale::ONE,
            memory: Some(memory),
        };
        let ok =
            decode(&file, 3, true, bounds(coefficients + (2 << 20))).expect("within the limit");
        assert_eq!((ok.width, ok.height), (2048, 1536));
        let refused = decode(&file, 3, true, bounds(coefficients / 2));
        assert!(refused.is_err(), "decoded past its memory limit");
    }

    #[test]
    fn a_progressive_file_with_more_scans_than_the_limit_is_refused() {
        let file = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/golden/host/jpeg_progressive.jpg"
        ))
        .expect("the corpus file");
        let scans = file.windows(2).filter(|w| *w == [0xFF, 0xDA]).count();
        assert!(scans > 2, "{scans} scans");
        let mut out = vec![0u8; 23 * 15 * 3];
        for (limit, decodes) in [(i32::try_from(scans).expect("few"), true), (2, false)] {
            let mut h = Handle::with_limits(None, limit).expect("a handle");
            h.header(&file, false).expect("header");
            let rc = h.decompress(&file, &mut out, 23, tj::TJPF_TJPF_RGB, 3, false);
            assert_eq!(rc.is_ok(), decodes, "a limit of {limit} scans: {rc:?}");
        }
    }
}

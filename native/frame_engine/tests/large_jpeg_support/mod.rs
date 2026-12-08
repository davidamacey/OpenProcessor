//! JPEG photos made at test time (never committed) for the reduced-decode tests: a smooth gradient
//! with one bright square at a known place, encoded by TurboJPEG as progressive or baseline 4:2:0
//! at quality 80, with an EXIF orientation when asked. Shared by `reduced_decode.rs` (lane size)
//! and `large_photo.rs` (150 MP).

use std::ffi::c_void;

use turbojpeg_sys as tj;

/// The square's centre as a fraction of the stored picture, across and down.
pub const SQUARE_AT: (f64, f64) = (0.30, 0.65);

/// A `width x height` RGB picture: a dark gradient, and a white square a twentieth of the width
/// wide centred at [`SQUARE_AT`].
pub fn picture(width: usize, height: usize) -> Vec<u8> {
    let side = (width / 20).max(2);
    let left = (SQUARE_AT.0 * width as f64) as usize - side / 2;
    let top = (SQUARE_AT.1 * height as f64) as usize - side / 2;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let inside = (left..left + side).contains(&x) && (top..top + side).contains(&y);
            rgb.extend_from_slice(&if inside {
                [255, 255, 255]
            } else {
                [(x * 150 / width) as u8, (y * 150 / height) as u8, 60]
            });
        }
    }
    rgb
}

fn set(handle: *mut c_void, param: tj::TJPARAM, value: i32) {
    // SAFETY: `handle` is a live compressor of the caller; parameters are plain integers.
    let rc = unsafe { tj::tj3Set(handle, param as i32, value) };
    assert_eq!(rc, 0, "tj3Set {param}");
}

/// `rgb` encoded as a 4:2:0 JPEG at quality 80, progressive or baseline.
pub fn encode(rgb: &[u8], width: usize, height: usize, progressive: bool) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * 3);
    let (w, h) = (
        i32::try_from(width).expect("a width"),
        i32::try_from(height).expect("a height"),
    );
    // SAFETY: `tj3Init` takes the init type by value and returns a handle or null.
    let handle = unsafe { tj::tj3Init(tj::TJINIT_TJINIT_COMPRESS as i32) };
    assert!(!handle.is_null(), "tj3Init");
    set(handle, tj::TJPARAM_TJPARAM_QUALITY, 80);
    set(handle, tj::TJPARAM_TJPARAM_SUBSAMP, tj::TJSAMP_TJSAMP_420);
    set(
        handle,
        tj::TJPARAM_TJPARAM_PROGRESSIVE,
        i32::from(progressive),
    );
    let mut out: *mut u8 = std::ptr::null_mut();
    let mut size: tj::size_t = 0;
    // SAFETY: `rgb` holds `width * height * 3` bytes (asserted) read with a pitch of 0 (tight
    // rows); `out` and `size` are live locals the call fills with a library-owned buffer.
    let rc = unsafe {
        tj::tj3Compress8(
            handle,
            rgb.as_ptr(),
            w,
            0,
            h,
            tj::TJPF_TJPF_RGB,
            &raw mut out,
            &raw mut size,
        )
    };
    assert_eq!(rc, 0, "tj3Compress8");
    // SAFETY: on success `out` points to `size` bytes owned by the library; they are copied
    // before the buffer and the handle are freed, each once.
    let jpeg = unsafe { std::slice::from_raw_parts(out, size as usize) }.to_vec();
    // SAFETY: `out` came from `tj3Compress8` with the library's allocator; `handle` from `tj3Init`.
    unsafe {
        tj::tj3Free(out.cast());
        tj::tj3Destroy(handle);
    }
    jpeg
}

/// `jpeg` with an EXIF APP1 segment that holds `orientation`, right after the start marker.
pub fn with_orientation(jpeg: &[u8], orientation: u16) -> Vec<u8> {
    let mut exif = b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
    exif.extend_from_slice(&orientation.to_le_bytes());
    exif.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    let mut out = jpeg[..2].to_vec();
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(
        &u16::try_from(exif.len() + 2)
            .expect("a short segment")
            .to_be_bytes(),
    );
    out.extend_from_slice(&exif);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// Where the square's centre is in the upright picture, as a fraction across and down, for an
/// EXIF `orientation` of 1 (as stored) or 6 (turned a quarter clockwise to display).
pub fn upright_square(orientation: u16) -> (f64, f64) {
    let (u, v) = SQUARE_AT;
    match orientation {
        1 => (u, v),
        6 => (1.0 - v, u),
        other => panic!("no expectation for orientation {other}"),
    }
}

/// The centre of the bright pixels (all channels at least 200) of an upright RGB frame, as a
/// fraction across and down.
pub fn bright_centre(rgb: &[u8], width: u32, height: u32) -> (f64, f64) {
    let (mut sx, mut sy, mut n) = (0.0, 0.0, 0.0);
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        if px.iter().all(|c| *c >= 200) {
            sx += (i % width as usize) as f64 + 0.5;
            sy += (i / width as usize) as f64 + 0.5;
            n += 1.0;
        }
    }
    assert!(n > 0.0, "the square is not in the frame");
    (sx / n / f64::from(width), sy / n / f64::from(height))
}

/// `rgb` as a CMYK JPEG at quality 80 (4:4:4), the four ink samples being `255 - rgb` and a zero
/// key, progressive or baseline.
pub fn encode_cmyk(rgb: &[u8], width: usize, height: usize, progressive: bool) -> Vec<u8> {
    let cmyk: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [255 - p[0], 255 - p[1], 255 - p[2], 0])
        .collect();
    let (w, h) = (
        i32::try_from(width).expect("a width"),
        i32::try_from(height).expect("a height"),
    );
    // SAFETY: `tj3Init` takes the init type by value and returns a handle or null.
    let handle = unsafe { tj::tj3Init(tj::TJINIT_TJINIT_COMPRESS as i32) };
    assert!(!handle.is_null(), "tj3Init");
    set(handle, tj::TJPARAM_TJPARAM_QUALITY, 80);
    set(handle, tj::TJPARAM_TJPARAM_SUBSAMP, tj::TJSAMP_TJSAMP_444);
    set(
        handle,
        tj::TJPARAM_TJPARAM_COLORSPACE,
        tj::TJCS_TJCS_CMYK as i32,
    );
    set(
        handle,
        tj::TJPARAM_TJPARAM_PROGRESSIVE,
        i32::from(progressive),
    );
    let mut out: *mut u8 = std::ptr::null_mut();
    let mut size: tj::size_t = 0;
    // SAFETY: `cmyk` holds `width * height * 4` bytes read with a pitch of 0 (tight rows); `out`
    // and `size` are live locals the call fills with a library-owned buffer.
    let rc = unsafe {
        tj::tj3Compress8(
            handle,
            cmyk.as_ptr(),
            w,
            0,
            h,
            tj::TJPF_TJPF_CMYK,
            &raw mut out,
            &raw mut size,
        )
    };
    assert_eq!(rc, 0, "tj3Compress8 CMYK");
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

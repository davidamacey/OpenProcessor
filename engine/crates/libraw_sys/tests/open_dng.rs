//! The bindings against the LibRaw this crate builds: the pin, a 24 x 24 RGGB DNG built in memory
//! (the way `frame_engine/tests/host_tiff_sinar.rs` builds a TIFF; LibRaw refuses a frame under 22 px
//! on a side) that opens, unpacks and develops, its orientation as `sizes.flip`, a DNG cut short, and a
//! buffer that is not a RAW file.

use std::ffi::{CStr, c_int, c_void};

use libraw_sys::{
    LIBRAW_FILE_UNSUPPORTED, LIBRAW_IMAGE_BITMAP, LIBRAW_SUCCESS, libraw_close,
    libraw_dcraw_clear_mem, libraw_dcraw_make_mem_image, libraw_dcraw_process, libraw_init,
    libraw_open_buffer, libraw_recycle, libraw_strerror, libraw_unpack, libraw_version,
};

const BYTE: u16 = 1;
const ASCII: u16 = 2;
const SHORT: u16 = 3;
const LONG: u16 = 4;
const RATIONAL: u16 = 5;
const SRATIONAL: u16 = 10;
const SIDE: usize = 24;
const WHITE_LEVEL: u16 = 4095;

/// One IFD entry: tag, TIFF type, value count and the value's bytes.
struct Entry(u16, u16, u32, Vec<u8>);

fn shorts(tag: u16, values: &[u16]) -> Entry {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Entry(tag, SHORT, values.len() as u32, bytes)
}

fn long(tag: u16, value: u32) -> Entry {
    Entry(tag, LONG, 1, value.to_le_bytes().to_vec())
}

fn ascii(tag: u16, text: &str) -> Entry {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    Entry(tag, ASCII, bytes.len() as u32, bytes)
}

fn fractions(tag: u16, kind: u16, pairs: &[(i32, i32)]) -> Entry {
    let bytes = pairs
        .iter()
        .flat_map(|(n, d)| [n.to_le_bytes(), d.to_le_bytes()].concat())
        .collect();
    Entry(tag, kind, pairs.len() as u32, bytes)
}

/// A little-endian DNG of `SIDE x SIDE` uncompressed 12-bit samples in an RGGB mosaic, with the EXIF
/// orientation `orientation`: header, strip, IFD, then the values that do not fit an entry.
fn dng(orientation: u16) -> Vec<u8> {
    let strip_at = 8u32;
    let strip: Vec<u8> = (0..SIDE * SIDE)
        .flat_map(|i| {
            (((i % SIDE) as u16 * 241 + (i / SIDE) as u16 * 97) % WHITE_LEVEL).to_le_bytes()
        })
        .collect();
    let side = SIDE as u16;
    let identity = [
        (1, 1),
        (0, 1),
        (0, 1),
        (0, 1),
        (1, 1),
        (0, 1),
        (0, 1),
        (0, 1),
        (1, 1),
    ];
    let mut entries = vec![
        long(254, 0),
        shorts(256, &[side]),
        shorts(257, &[side]),
        shorts(258, &[16]),
        shorts(259, &[1]),
        shorts(262, &[32803]),
        ascii(271, "OpenProcessor"),
        ascii(272, "Test RGGB"),
        long(273, strip_at),
        shorts(274, &[orientation]),
        shorts(277, &[1]),
        shorts(278, &[side]),
        long(279, strip.len() as u32),
        shorts(33421, &[2, 2]),
        Entry(33422, BYTE, 4, vec![0, 1, 1, 2]),
        Entry(50706, BYTE, 4, vec![1, 4, 0, 0]),
        Entry(50707, BYTE, 4, vec![1, 1, 0, 0]),
        ascii(50708, "OpenProcessor Test RGGB"),
        long(50717, u32::from(WHITE_LEVEL)),
        fractions(50721, SRATIONAL, &identity),
        fractions(50728, RATIONAL, &[(1, 1), (1, 1), (1, 1)]),
        shorts(50778, &[21]),
    ];
    entries.sort_by_key(|e| e.0);

    let ifd_at = strip_at + strip.len() as u32;
    let mut extra_at = ifd_at + 2 + entries.len() as u32 * 12 + 4;
    let mut ifd = (entries.len() as u16).to_le_bytes().to_vec();
    let mut extra: Vec<u8> = Vec::new();
    for Entry(tag, kind, count, bytes) in &entries {
        ifd.extend(tag.to_le_bytes());
        ifd.extend(kind.to_le_bytes());
        ifd.extend(count.to_le_bytes());
        if bytes.len() <= 4 {
            ifd.extend(bytes);
            ifd.extend(std::iter::repeat_n(0, 4 - bytes.len()));
        } else {
            ifd.extend(extra_at.to_le_bytes());
            extra.extend(bytes);
            extra_at += bytes.len() as u32;
        }
    }
    ifd.extend([0; 4]);

    let mut out = b"II*\0".to_vec();
    out.extend(ifd_at.to_le_bytes());
    out.extend(strip);
    debug_assert_eq!(out.len() as u32, ifd_at);
    out.extend(ifd);
    out.extend(extra);
    out
}

fn describe(code: c_int) -> String {
    // SAFETY: `libraw_strerror` returns a pointer to a static NUL-terminated string for any code.
    unsafe { CStr::from_ptr(libraw_strerror(code)) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn the_linked_library_is_the_bundled_0_22_3() {
    // SAFETY: `libraw_version` returns a pointer to a static NUL-terminated string.
    let version = unsafe { CStr::from_ptr(libraw_version()) }
        .to_str()
        .unwrap();
    assert_eq!(version, "0.22.3-Release");
}

#[test]
fn a_24_by_24_rggb_dng_opens_unpacks_and_develops_to_8_bit_rgb() {
    let data = dng(1);
    // SAFETY: `handle` comes from `libraw_init` and is closed once at the end; `data` outlives every
    // call that reads it (LibRaw reads the buffer only inside `libraw_open_buffer` and `libraw_unpack`);
    // the made image is freed with `libraw_dcraw_clear_mem` once.
    unsafe {
        let handle = libraw_init(0);
        assert!(!handle.is_null());
        let opened = libraw_open_buffer(handle, data.as_ptr().cast::<c_void>(), data.len());
        assert_eq!(opened, LIBRAW_SUCCESS, "open: {}", describe(opened));
        assert_eq!(
            ((*handle).sizes.raw_width, (*handle).sizes.raw_height),
            (SIDE as u16, SIDE as u16)
        );
        let unpacked = libraw_unpack(handle);
        assert_eq!(unpacked, LIBRAW_SUCCESS, "unpack: {}", describe(unpacked));
        let processed = libraw_dcraw_process(handle);
        assert_eq!(
            processed,
            LIBRAW_SUCCESS,
            "process: {}",
            describe(processed)
        );
        let mut error = 0;
        let image = libraw_dcraw_make_mem_image(handle, &raw mut error);
        assert!(!image.is_null(), "make_mem_image: {}", describe(error));
        assert_eq!((*image).type_, LIBRAW_IMAGE_BITMAP);
        assert_eq!(((*image).colors, (*image).bits), (3, 8));
        assert_eq!(
            ((*image).width, (*image).height),
            (SIDE as u16, SIDE as u16)
        );
        assert_eq!((*image).data_size as usize, SIDE * SIDE * 3);
        libraw_dcraw_clear_mem(image);
        libraw_recycle(handle);
        libraw_close(handle);
    }
}

#[test]
fn a_buffer_that_is_not_a_raw_file_is_refused_as_unsupported() {
    let data: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
    // SAFETY: as above; the handle is closed once.
    unsafe {
        let handle = libraw_init(0);
        let opened = libraw_open_buffer(handle, data.as_ptr().cast::<c_void>(), data.len());
        assert_eq!(opened, LIBRAW_FILE_UNSUPPORTED, "got: {}", describe(opened));
        libraw_close(handle);
    }
}

#[test]
fn the_exif_orientation_is_the_flip_of_the_sizes() {
    for (orientation, flip) in [(1u16, 0), (6, 6), (3, 3), (8, 5)] {
        let data = dng(orientation);
        // SAFETY: as above; the handle is closed once.
        unsafe {
            let handle = libraw_init(0);
            let opened = libraw_open_buffer(handle, data.as_ptr().cast::<c_void>(), data.len());
            assert_eq!(opened, LIBRAW_SUCCESS, "open: {}", describe(opened));
            assert_eq!((*handle).sizes.flip, flip, "orientation {orientation}");
            libraw_close(handle);
        }
    }
}

#[test]
fn a_dng_cut_inside_its_pixels_is_refused_not_developed() {
    let mut data = dng(1);
    data.truncate(8 + SIDE * SIDE);
    // SAFETY: as above; the handle is closed once.
    unsafe {
        let handle = libraw_init(0);
        let opened = libraw_open_buffer(handle, data.as_ptr().cast::<c_void>(), data.len());
        let refused = if opened == LIBRAW_SUCCESS {
            libraw_unpack(handle)
        } else {
            opened
        };
        assert_ne!(refused, LIBRAW_SUCCESS, "a cut DNG must not unpack");
        libraw_close(handle);
    }
}

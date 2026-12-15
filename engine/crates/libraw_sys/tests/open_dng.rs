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

#[path = "common/dng.rs"]
mod dng;
use dng::dng_of;

const SIDE: usize = 24;

/// The 24 x 24 file with the EXIF orientation `orientation`.
fn dng(orientation: u16) -> Vec<u8> {
    dng_of(SIDE, SIDE, orientation)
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

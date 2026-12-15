//! The bytes one host decode needs (`docs/design/large_photo_decode_plan.md` section 6): the
//! encoded file, the peak of the decode path, the frame the lane uploads and, when the EXIF tag
//! turns the picture, a second frame (`orient_host` allocates one). The same number is the limit
//! handed to the decoder, so the estimate and the allocation cannot drift apart.
//!
//! The path peaks are upper bounds read from the code of each decoder.

use crate::jpeg_header::JpegHeader;

/// One MiB.
pub const MIB: u64 = 1 << 20;

/// What a decoder holds beyond its pixels and buffers: libjpeg's row buffers (a few MB, inside its
/// pool), the decoders' tables and the stack of the thread it runs on. Measured at 1 to 1.2 MB
/// over the sum of the other terms on 4000 x 3000 JPEGs (`tests/host_need.rs`); three MiB keeps
/// the estimate above the measured peak under the noise of a shared host.
const SLACK: u64 = 3 * MIB;

/// `JBLOCK`: 64 coefficients of 2 bytes (`jdcoefct.c`).
const BLOCK_BYTES: u64 = 128;
/// What every container's need shares: the file, the frame and the oriented copy.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    /// Bytes of the encoded file.
    pub file_len: u64,
    /// `(width, height)` of the frame as stored (reduced, before the orientation).
    pub frame: (u32, u32),
    /// Whether the EXIF tag moves pixels, so a second frame is held.
    pub reorients: bool,
}

fn frame_bytes((w, h): (u32, u32)) -> u64 {
    u64::from(w) * u64::from(h) * 3
}

fn base(shape: Shape) -> u64 {
    let copies = if shape.reorients { 2 } else { 1 };
    SLACK + shape.file_len + copies * frame_bytes(shape.frame)
}

fn blocks_up(blocks: u64, factor: u64) -> u64 {
    blocks.div_ceil(factor) * factor
}

/// Whether libjpeg keeps the whole image as coefficients: a progressive file, or one whose first
/// scan carries fewer components than the frame (`jdinput.c`, `has_multiple_scans`).
#[must_use]
pub fn needs_coefficients(h: &JpegHeader) -> bool {
    h.progressive || h.first_scan_components < h.components
}

/// Bytes of the whole-image coefficient buffer (`jdcoefct.c`): per component
/// `jround_up(width_in_blocks, h) x jround_up(height_in_blocks, v)` blocks of 128 bytes, from the
/// source size and the SOF sampling factors.
#[must_use]
pub fn coefficient_bytes(h: &JpegHeader) -> u64 {
    let max_h = h.sampling.iter().map(|s| u64::from(s.0)).max().unwrap_or(1);
    let max_v = h.sampling.iter().map(|s| u64::from(s.1)).max().unwrap_or(1);
    let (w, ht) = (u64::from(h.width), u64::from(h.height));
    h.sampling
        .iter()
        .map(|&(sh, sv)| {
            let (sh, sv) = (u64::from(sh.max(1)), u64::from(sv.max(1)));
            let across = (w * sh).div_ceil(max_h.max(1) * 8);
            let down = (ht * sv).div_ceil(max_v.max(1) * 8);
            blocks_up(across, sh) * blocks_up(down, sv) * BLOCK_BYTES
        })
        .sum()
}

/// The need of a JPEG decoded at the frame size in `shape`, from its header.
#[must_use]
pub fn jpeg(h: &JpegHeader, shape: Shape) -> u64 {
    let coefficients = if needs_coefficients(h) {
        coefficient_bytes(h)
    } else {
        0
    };
    // the CMYK samples are held beside the RGB they are converted to
    let cmyk = if h.components == 4 {
        u64::from(shape.frame.0) * u64::from(shape.frame.1) * 4
    } else {
        0
    };
    base(shape) + coefficients + cmyk
}

/// The need of a container whose decoder peaks at `peak` bytes beyond the frame (the path peaks
/// of the plan's table, each from its own decoder module).
#[must_use]
pub fn with_peak(peak: u64, shape: Shape) -> u64 {
    base(shape) + peak
}

/// Bytes of `width x height` pixels at `bytes_per_pixel`.
#[must_use]
pub fn pixels((width, height): (u32, u32), bytes_per_pixel: u64) -> u64 {
    u64::from(width) * u64::from(height) * bytes_per_pixel
}

/// Bytes per pixel the heaviest decode path peaks at beyond the frame: JPEG 2000 with four
/// components, whose `i32` samples and narrower pixel buffer are 4 + 2 bytes each.
const WORST_PEAK_BYTES_PER_PIXEL: u64 = 24;

/// The need of the most expensive container path for a photo of exactly `cap_pixels` pixels whose
/// file is `file_len` bytes: the shared terms (file, frame, oriented copy) and the worst path
/// peak. A host decode budget below it could refuse a photo that imports without it.
#[must_use]
pub fn floor_bytes(cap_pixels: u64, file_len: u64) -> u64 {
    let frame_and_copy = 2 * 3;
    SLACK + file_len + cap_pixels * (frame_and_copy + WORST_PEAK_BYTES_PER_PIXEL)
}

/// `MAXMEMORY` of TurboJPEG for a reserve: whole MiB, rounded up, at least 1 (the parameter is an
/// `int` of megabytes, 0 meaning no limit).
#[must_use]
pub fn limit_mib(reserve: u64) -> i32 {
    i32::try_from(reserve.div_ceil(MIB).max(1)).unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jpeg_header::Kind;

    fn header(w: u32, h: u32, sampling: &[(u32, u32)], progressive: bool, ns: u32) -> JpegHeader {
        JpegHeader {
            kind: Kind::Jpeg,
            width: w,
            height: h,
            components: u32::try_from(sampling.len()).unwrap(),
            precision: 8,
            progressive,
            orientation: 1,
            lossless: false,
            sampling: sampling.to_vec(),
            first_scan_components: ns,
            end: 0,
            icc: None,
        }
    }

    #[test]
    fn coefficients_of_a_420_frame_are_the_three_planes_in_blocks() {
        // 4000 x 3000 at 2x2/1x1/1x1: luma 500 x 375 blocks, chroma 250 x 188 (rounded up to
        // the sampling factor: 250 and 188 are already whole multiples of 1)
        let h = header(4000, 3000, &[(2, 2), (1, 1), (1, 1)], true, 3);
        let luma = 500 * 376 * BLOCK_BYTES;
        let chroma = 250 * 188 * BLOCK_BYTES;
        assert_eq!(coefficient_bytes(&h), luma + 2 * chroma);
    }

    #[test]
    fn a_baseline_file_with_every_component_in_one_scan_needs_no_coefficients() {
        let baseline = header(640, 480, &[(1, 1); 3], false, 3);
        assert!(!needs_coefficients(&baseline));
        assert!(needs_coefficients(&header(
            640,
            480,
            &[(1, 1); 3],
            false,
            1
        )));
        assert!(needs_coefficients(&header(640, 480, &[(1, 1); 3], true, 3)));
        assert!(needs_coefficients(&header(
            640,
            480,
            &[(1, 1); 3],
            false,
            0
        )));
    }

    #[test]
    fn the_need_counts_the_file_the_frame_and_the_turned_copy() {
        let h = header(4000, 3000, &[(1, 1); 3], false, 3);
        let frame = (1000, 750);
        let plain = Shape {
            file_len: 1000,
            frame,
            reorients: false,
        };
        let turned = Shape {
            reorients: true,
            ..plain
        };
        assert_eq!(jpeg(&h, plain), SLACK + 1000 + 1000 * 750 * 3);
        assert_eq!(jpeg(&h, turned), SLACK + 1000 + 2 * 1000 * 750 * 3);
    }

    #[test]
    fn the_memory_limit_is_whole_megabytes_rounded_up_and_never_zero() {
        assert_eq!(limit_mib(0), 1);
        assert_eq!(limit_mib(MIB), 1);
        assert_eq!(limit_mib(MIB + 1), 2);
        assert_eq!(limit_mib(u64::MAX), i32::MAX);
    }

    #[test]
    fn no_path_peaks_above_the_worst_the_floor_assumes() {
        let source = (1000, 1000);
        let per_pixel = |bytes: u64| bytes.div_ceil(1_000_000);
        // PNG: every colour type at both depths
        for colour in [0u8, 2, 3, 4, 6] {
            for depth in [8u8, 16] {
                let mut file = vec![0; 33];
                file[24] = depth;
                file[25] = colour;
                let peak = super::super::png::peak(&file, source).expect("an IHDR");
                assert!(
                    per_pixel(peak) <= WORST_PEAK_BYTES_PER_PIXEL,
                    "png {colour} {depth}"
                );
            }
        }
        assert!(per_pixel(super::super::heic::peak(source)) <= WORST_PEAK_BYTES_PER_PIXEL);
        assert!(per_pixel(super::super::svg::peak(source)) <= WORST_PEAK_BYTES_PER_PIXEL);
        // JPEG: CMYK 4:4:4 progressive, the whole-image coefficients and the CMYK samples
        let cmyk = header(1000, 1000, &[(1, 1); 4], true, 4);
        let shape = Shape {
            file_len: 0,
            frame: source,
            reorients: false,
        };
        assert!(per_pixel(jpeg(&cmyk, shape) - base(shape)) <= WORST_PEAK_BYTES_PER_PIXEL);
    }

    #[test]
    fn a_raw_peaks_at_13_bytes_a_pixel_for_a_mosaic_and_19_for_four_colours_inside_the_floor() {
        use crate::scale::Scale;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/raw");
        for (name, per_pixel) in [("rggb_o1.dng", 13), ("linear4_o1.dng", 19)] {
            let data = std::fs::read(format!("{dir}/{name}")).expect("a fixture");
            let peak = super::super::raw::peak(&data, (32, 24), Scale::ONE).expect("opens");
            assert_eq!(peak, per_pixel * 32 * 24, "{name}");
            assert!(per_pixel <= WORST_PEAK_BYTES_PER_PIXEL);
        }
    }

    #[test]
    fn the_floor_is_the_shared_terms_and_the_worst_path_for_a_photo_at_the_cap() {
        let floor = floor_bytes(100_000_000, 256 * MIB);
        assert_eq!(floor, 3 * MIB + 256 * MIB + 100_000_000 * 30);
    }
}

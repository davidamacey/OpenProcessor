use gpu_video::session::{ColourSpec, Matrix, PixelFormat};

use super::*;
use crate::video::sampling::{FrameSize, Geometry};

const STUDIO_709: ColourSpec = ColourSpec {
    matrix: Matrix::Bt709,
    full_range: false,
};

/// A frame whose luma is `luma(x, y)` and whose chroma is one `(cb, cr)` everywhere, in 8-bit
/// values; P016 stores each as the high byte of a 16-bit sample.
fn frame(
    format: PixelFormat,
    (w, h): (u32, u32),
    pad: usize,
    luma: impl Fn(u32, u32) -> u8,
    (cb, cr): (u8, u8),
) -> (Vec<u8>, Planes) {
    let bytes_per = if format == PixelFormat::Nv12 { 1 } else { 2 };
    let pitch = w as usize * bytes_per + pad;
    let planes = Planes {
        format,
        pitch,
        coded_width: w,
        coded_height: h,
    };
    let mut data = vec![0u8; planes.bytes()];
    let put = |data: &mut [u8], at: usize, v: u8| match format {
        PixelFormat::Nv12 => data[at] = v,
        PixelFormat::P016 => data[at + 1] = v,
    };
    for y in 0..h {
        for x in 0..w {
            put(
                &mut data,
                y as usize * pitch + x as usize * bytes_per,
                luma(x, y),
            );
        }
    }
    for y in 0..h.div_ceil(2) {
        for x in 0..w.div_ceil(2) {
            let base = planes.chroma_offset() + y as usize * pitch + x as usize * 2 * bytes_per;
            put(&mut data, base, cb);
            put(&mut data, base + bytes_per, cr);
        }
    }
    (data, planes)
}

fn whole(w: u32, h: u32, turns: u32) -> Geometry {
    let shown = if turns % 2 == 1 {
        FrameSize {
            width: h,
            height: w,
        }
    } else {
        FrameSize {
            width: w,
            height: h,
        }
    };
    Geometry {
        left: 0,
        top: 0,
        width: w,
        height: h,
        shown,
    }
}

fn rgb_at(rgb: &[u8], width: u32, x: u32, y: u32) -> [u8; 3] {
    let i = (y as usize * width as usize + x as usize) * 3;
    [rgb[i], rgb[i + 1], rgb[i + 2]]
}

#[test]
fn studio_swing_black_grey_and_white_with_neutral_chroma() {
    for (luma, want) in [(16u8, 0u8), (126, 128), (235, 255)] {
        let (data, planes) = frame(PixelFormat::Nv12, (4, 4), 0, |_, _| luma, (128, 128));
        let rgb = to_rgb_host(&data, &planes, &whole(4, 4, 0), 0, STUDIO_709);
        for px in rgb.chunks(3) {
            for c in px {
                assert!(c.abs_diff(want) <= 1, "luma {luma}: {px:?} not near {want}");
            }
        }
    }
}

#[test]
fn full_swing_maps_luma_straight_through() {
    let spec = ColourSpec {
        matrix: Matrix::Bt601,
        full_range: true,
    };
    for luma in [0u8, 1, 77, 254, 255] {
        let (data, planes) = frame(PixelFormat::Nv12, (2, 2), 0, |_, _| luma, (128, 128));
        let rgb = to_rgb_host(&data, &planes, &whole(2, 2, 0), 0, spec);
        assert_eq!(rgb_at(&rgb, 2, 1, 1), [luma; 3]);
    }
}

#[test]
fn the_matrices_disagree_on_a_saturated_colour() {
    // Cr well above neutral: red-ish. Rec. 601 and 709 weight green differently.
    let (data, planes) = frame(PixelFormat::Nv12, (2, 2), 0, |_, _| 100, (110, 200));
    let at = |matrix| {
        let spec = ColourSpec {
            matrix,
            full_range: false,
        };
        rgb_at(
            &to_rgb_host(&data, &planes, &whole(2, 2, 0), 0, spec),
            2,
            0,
            0,
        )
    };
    let (a, b, c) = (at(Matrix::Bt601), at(Matrix::Bt709), at(Matrix::Bt2020));
    assert_ne!(a, b);
    assert_ne!(b, c);
    for px in [a, b, c] {
        assert!(px[0] > px[2], "red leads blue for a high Cr: {px:?}");
    }
}

#[test]
fn rec709_studio_red_is_red() {
    // Y 63, Cb 102, Cr 240 is Rec. 709's studio-swing red.
    let (data, planes) = frame(PixelFormat::Nv12, (2, 2), 0, |_, _| 63, (102, 240));
    let rgb = to_rgb_host(&data, &planes, &whole(2, 2, 0), 0, STUDIO_709);
    let [r, g, b] = rgb_at(&rgb, 2, 0, 0);
    assert_eq!(r, 255);
    assert!(g <= 2 && b <= 2, "got {g} {b}");
}

#[test]
fn a_ten_bit_frame_gives_the_pixels_of_the_same_eight_bit_values() {
    let luma = |x: u32, y: u32| 16 + (x * 20 + y * 7) as u8;
    let (nv, nv_planes) = frame(PixelFormat::Nv12, (8, 6), 8, luma, (90, 170));
    let (p16, p16_planes) = frame(PixelFormat::P016, (8, 6), 16, luma, (90, 170));
    let cut = whole(8, 6, 0);
    assert_eq!(
        to_rgb_host(&nv, &nv_planes, &cut, 0, STUDIO_709),
        to_rgb_host(&p16, &p16_planes, &cut, 0, STUDIO_709)
    );
}

#[test]
fn a_ten_bit_sample_keeps_its_low_bits() {
    // 10-bit luma 512 is P016 0x8000; 513 is 0x8040. One 10-bit step is a quarter of an 8-bit one.
    let planes = Planes {
        format: PixelFormat::P016,
        pitch: 4,
        coded_width: 2,
        coded_height: 2,
    };
    let spec = ColourSpec {
        matrix: Matrix::Bt709,
        full_range: true,
    };
    let make = |luma: u16| {
        let mut data = vec![0u8; planes.bytes()];
        for y in 0..2 {
            for x in 0..2 {
                let at = y * 4 + x * 2;
                data[at..at + 2].copy_from_slice(&luma.to_le_bytes());
            }
        }
        let c = planes.chroma_offset();
        data[c..c + 2].copy_from_slice(&0x8000u16.to_le_bytes());
        data[c + 2..c + 4].copy_from_slice(&0x8000u16.to_le_bytes());
        to_rgb_host(&data, &planes, &whole(2, 2, 0), 0, spec)[0]
    };
    // 0x8000 / 256 = 128; 0x8180 / 256 = 129.5 rounds to the even 130
    assert_eq!(make(0x8000), 128);
    assert_eq!(make(0x8180), 130);
}

#[test]
fn the_crop_is_taken_from_the_given_corner_with_the_pitch_padding_skipped() {
    let luma = |x: u32, y: u32| (10 * x + 40 * y) as u8;
    let (data, planes) = frame(PixelFormat::Nv12, (8, 6), 24, luma, (128, 128));
    let spec = ColourSpec {
        matrix: Matrix::Bt709,
        full_range: true,
    };
    let cut = Geometry {
        left: 2,
        top: 1,
        width: 4,
        height: 3,
        shown: FrameSize {
            width: 4,
            height: 3,
        },
    };
    let rgb = to_rgb_host(&data, &planes, &cut, 0, spec);
    assert_eq!(rgb.len(), 4 * 3 * 3);
    for y in 0..3 {
        for x in 0..4 {
            assert_eq!(rgb_at(&rgb, 4, x, y), [luma(x + 2, y + 1); 3], "({x},{y})");
        }
    }
}

#[test]
fn each_quarter_turn_moves_the_corners_clockwise() {
    // 3 wide, 2 high; luma marks the pixels: row 0 is 20 30 40, row 1 is 50 60 70.
    let luma = |x: u32, y: u32| (20 + 10 * (x + 3 * y)) as u8;
    let (data, planes) = frame(PixelFormat::Nv12, (3, 2), 1, luma, (128, 128));
    let spec = ColourSpec {
        matrix: Matrix::Bt709,
        full_range: true,
    };
    let grid = |turns: u32| {
        let cut = whole(3, 2, turns);
        let rgb = to_rgb_host(&data, &planes, &cut, turns, spec);
        let (w, h) = (cut.shown.width, cut.shown.height);
        (0..h)
            .map(|y| (0..w).map(|x| rgb_at(&rgb, w, x, y)[0]).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    assert_eq!(grid(0), vec![vec![20, 30, 40], vec![50, 60, 70]]);
    // clockwise 90: the left column, bottom to top, is the top row
    assert_eq!(grid(1), vec![vec![50, 20], vec![60, 30], vec![70, 40]]);
    assert_eq!(grid(2), vec![vec![70, 60, 50], vec![40, 30, 20]]);
    assert_eq!(grid(3), vec![vec![40, 70], vec![30, 60], vec![20, 50]]);
}

#[test]
fn odd_sizes_clamp_their_chroma_taps_inside_the_plane() {
    // a pitch holds the chroma row of an odd width: two bytes per sample, rounded up
    let (data, planes) = frame(PixelFormat::Nv12, (5, 3), 1, |_, _| 120, (128, 128));
    let rgb = to_rgb_host(&data, &planes, &whole(5, 3, 0), 0, STUDIO_709);
    assert_eq!(rgb.len(), 5 * 3 * 3);
}

#[test]
fn the_conversion_holds_the_published_coefficients() {
    let c = Conversion::of(ColourSpec {
        matrix: Matrix::Bt709,
        full_range: true,
    });
    assert!((c.rv - 1.5748).abs() < 1e-4);
    assert!((c.bu - 1.8556).abs() < 1e-4);
    assert!((c.gu - 0.187_32).abs() < 1e-4);
    assert!((c.gv - 0.468_12).abs() < 1e-4);
    assert_eq!((c.y_off, c.y_mul, c.c_mul), (0.0, 1.0, 1.0));
    let s = Conversion::of(STUDIO_709);
    assert_eq!(s.y_off, 16.0);
    assert!((s.y_mul - 255.0 / 219.0).abs() < 1e-6);
    assert!((s.c_mul - 255.0 / 224.0).abs() < 1e-6);
    let bt601 = Conversion::of(ColourSpec {
        matrix: Matrix::Bt601,
        full_range: true,
    });
    assert!((bt601.rv - 1.402).abs() < 1e-4);
    assert!((bt601.bu - 1.772).abs() < 1e-4);
}

#[test]
fn quarter_turns_follow_the_request_angle() {
    assert_eq!(
        [0, 90, 180, 270, 360, -90].map(quarter_turns),
        [0, 1, 2, 3, 0, 3]
    );
}

#[test]
fn the_plane_layout_sizes_both_planes() {
    let planes = Planes {
        format: PixelFormat::Nv12,
        pitch: 128,
        coded_width: 100,
        coded_height: 5,
    };
    assert_eq!(planes.chroma_offset(), 640);
    assert_eq!(planes.bytes(), 640 + 128 * 3);
}

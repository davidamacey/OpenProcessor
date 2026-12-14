//! The `vprep` conversion kernels against their host reference on a card (measured bit-identical, so the bar is exact): random NV12 and P016 planes, every rotation,
//! crops, both ranges and the three matrices, odd sizes and padded rows. Needs a card:
//! `CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test video_convert_device`.
#![cfg(feature = "gpu-tests")]

use gpu_frame::{Context, DeviceCap, DeviceRange, FramePool, Stream};
use gpu_video::session::{ColourSpec, DecodedFrame, Matrix, PixelFormat, Rect};

use frame_engine::video::convert::{Planes, quarter_turns, to_rgb_host};
use frame_engine::video::kernel::VideoKernels;
use frame_engine::video::sampling::{FrameSize, Geometry, displayed_size};

/// Bytes from a fixed-seed xorshift, so a failure repeats.
fn noise(len: usize, mut x: u64) -> Vec<u8> {
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

struct Case {
    format: PixelFormat,
    coded: (u32, u32),
    pad: usize,
    /// left, top, width, height
    crop: (u32, u32, u32, u32),
    rotation: i32,
    spec: ColourSpec,
}

/// The largest per-channel difference between the card's picture and the host's.
fn max_difference(case: &Case) -> u8 {
    let ctx = Context::new(0).expect("a card");
    let stream = Stream::new(&ctx).expect("stream");
    let pool = FramePool::new(&ctx, DeviceCap::new(256 << 20)).expect("pool");
    let kernels = VideoKernels::load(ctx.ordinal()).expect("kernels");
    let bytes_per = if case.format == PixelFormat::Nv12 {
        1
    } else {
        2
    };
    let planes = Planes {
        format: case.format,
        pitch: case.coded.0 as usize * bytes_per + case.pad,
        coded_width: case.coded.0,
        coded_height: case.coded.1,
    };
    let host = noise(planes.bytes(), 0x9E37_79B9_7F4A_7C15);
    let src = pool.alloc(host.len(), &stream).expect("alloc");
    stream.copy_from_host(&src, 0, &host).expect("upload");
    let (left, top, width, height) = case.crop;
    let geometry = Geometry {
        left,
        top,
        width,
        height,
        shown: displayed_size(FrameSize { width, height }, case.rotation),
    };
    let out_bytes = geometry.shown.width as usize * geometry.shown.height as usize * 3;
    let dst = pool.alloc(out_bytes, &stream).expect("alloc");
    let frame = DecodedFrame {
        pts_us: 0,
        format: case.format,
        coded_width: case.coded.0,
        coded_height: case.coded.1,
        display: Rect {
            left: 0,
            top: 0,
            right: case.coded.0,
            bottom: case.coded.1,
        },
        colour: case.spec,
        luma_ptr: src.device_addr(),
        pitch: planes.pitch,
        ready_event: 0,
        decode_surfaces: 0,
    };
    kernels
        .convert(&stream, &frame, &geometry, case.rotation, &dst)
        .expect("launch");
    let got = stream.read_to_host(&dst).expect("read back");
    let want = to_rgb_host(
        &host,
        &planes,
        &geometry,
        quarter_turns(case.rotation),
        case.spec,
    );
    assert_eq!(got.len(), want.len());
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    println!(
        "{:?} {:?} crop {:?} turn {}: max difference {worst}, {off} of {} bytes differ",
        case.format,
        case.coded,
        case.crop,
        case.rotation,
        got.len()
    );
    worst
}

const BT709: ColourSpec = ColourSpec {
    matrix: Matrix::Bt709,
    full_range: false,
};

fn nv12(coded: (u32, u32), pad: usize, crop: (u32, u32, u32, u32), rotation: i32) -> Case {
    Case {
        format: PixelFormat::Nv12,
        coded,
        pad,
        crop,
        rotation,
        spec: BT709,
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn every_rotation_of_a_padded_nv12_frame_matches_the_host() {
    for rotation in [0, 90, 180, 270] {
        let d = max_difference(&nv12((100, 70), 28, (0, 0, 100, 70), rotation));
        assert!(d == 0, "rotation {rotation}: differs by {d}");
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn crops_and_odd_sizes_match_the_host() {
    for (coded, crop) in [
        ((101, 57), (0, 0, 101, 57)),
        ((128, 96), (6, 4, 100, 70)),
        ((65, 33), (1, 1, 63, 31)),
    ] {
        for rotation in [0, 90, 270] {
            let d = max_difference(&nv12(coded, 2, crop, rotation));
            assert!(
                d == 0,
                "{coded:?} crop {crop:?} rotation {rotation}: differs by {d}"
            );
        }
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn p016_frames_match_the_host() {
    for rotation in [0, 90] {
        let d = max_difference(&Case {
            format: PixelFormat::P016,
            coded: (96, 64),
            pad: 32,
            crop: (2, 2, 90, 60),
            rotation,
            spec: BT709,
        });
        assert!(d == 0, "rotation {rotation}: differs by {d}");
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn each_matrix_and_range_matches_the_host() {
    for matrix in [Matrix::Bt601, Matrix::Bt709, Matrix::Bt2020] {
        for full_range in [false, true] {
            let spec = ColourSpec { matrix, full_range };
            let d = max_difference(&Case {
                spec,
                ..nv12((64, 48), 0, (0, 0, 64, 48), 0)
            });
            assert!(d == 0, "{matrix:?} full={full_range}: differs by {d}");
        }
    }
}

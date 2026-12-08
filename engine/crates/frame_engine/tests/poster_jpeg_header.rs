//! The JPEG a poster-class thumbnail is encoded as, read back from its own header: the sampling
//! factors of the frame header (SOF0) and the luma quantisation table (DQT), against a photo-class
//! encode of the same pixels. Needs a card, so it is `#[ignore]`d offline and runs at the wave:
//!
//! ```text
//! CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --test poster_jpeg_header -- --ignored --nocapture
//! ```
//!
//! nvJPEG sets the quantisation tables from `nvjpegEncoderParamsSetQuality` and the sampling from
//! `nvjpegEncoderParamsSetSamplingFactors` (<https://docs.nvidia.com/cuda/nvjpeg/index.html>, the
//! encoder helper API); the JPEG layout is ITU-T T.81 (B.2.4.1 DQT, B.2.2 SOF).

use std::sync::Arc;

use frame_engine::photo::derived_files::{JpegClass, RENDITIONS};
use gpu_frame::{ByteCount, Context, DeviceCap, FramePool, Lanes, Stream};

const SIDE: u32 = 128;

/// The segments of a baseline JPEG that start with `marker`, their bodies (after the length).
fn segments(jpeg: &[u8], marker: u8) -> Vec<&[u8]> {
    let mut found = Vec::new();
    let mut at = 2;
    while at + 4 <= jpeg.len() && jpeg[at] == 0xFF {
        let kind = jpeg[at + 1];
        let len = usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
        if kind == 0xDA {
            break;
        }
        if kind == marker {
            found.push(&jpeg[at + 4..at + 2 + len]);
        }
        at += 2 + len;
    }
    found
}

/// The sampling factor byte (`H << 4 | V`) of the first component, and the sum of the first
/// quantisation table's 64 entries.
fn header(jpeg: &[u8]) -> (u8, u32) {
    let sof = segments(jpeg, 0xC0).pop().expect("a baseline frame header");
    // precision, height (2), width (2), components, then (id, sampling, table) per component
    let sampling = sof[1 + 2 + 2 + 1 + 1];
    let dqt = segments(jpeg, 0xDB).remove(0);
    assert_eq!(dqt[0] >> 4, 0, "8-bit quantisation entries");
    (sampling, dqt[1..65].iter().map(|v| u32::from(*v)).sum())
}

#[test]
#[ignore = "needs a CUDA card"]
fn a_poster_is_encoded_q90_in_444_and_a_photo_q80_in_420() {
    let ctx = Context::new(0).expect("a CUDA device");
    let frames = FramePool::new(&ctx, DeviceCap::new(1 << 28)).expect("a frame pool");
    let lanes = Lanes::new(
        &frames,
        &Arc::new(ByteCount::default()),
        &Arc::new(ByteCount::default()),
        1,
        None,
    )
    .expect("an nvJPEG lane");
    let stream = Stream::new(&ctx).expect("a stream");
    let mut encoder = lanes.encoders().create(&stream).expect("an encoder");
    let rgb: Vec<u8> = (0..SIDE * SIDE)
        .flat_map(|i| {
            let (x, y) = (i % SIDE, i / SIDE);
            // saturated colour edges, where chroma subsampling shows
            if (x / 8 + y / 8) % 2 == 0 {
                [220, 20, 20]
            } else {
                [20, 20, 220]
            }
        })
        .collect();
    let buf = frames.upload(&rgb, &stream).expect("upload");
    let grid = &RENDITIONS[0];
    let mut encode = |class: JpegClass| {
        let jpeg = encoder
            .encode(
                &buf,
                (SIDE, SIDE),
                u32::from(class.quality(grid)),
                class.chroma(),
            )
            .expect("a JPEG");
        header(&jpeg)
    };
    let photo = encode(JpegClass::Photo);
    let poster = encode(JpegClass::Poster);
    println!("photo (sampling, luma table sum) {photo:?}, poster {poster:?}");
    assert_eq!(photo.0, 0x22, "4:2:0: luma sampled 2 x 2");
    assert_eq!(poster.0, 0x11, "4:4:4: luma sampled 1 x 1");
    assert!(
        poster.1 < photo.1,
        "q90 quantises finer than q80: {} vs {}",
        poster.1,
        photo.1
    );
}

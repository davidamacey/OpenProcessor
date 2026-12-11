//! The linear-light renditions on a GPU, held to the float64 reference and to the CPU twin
//! (`tests/golden/linear/renditions.json`, `scripts/codegen/frame_engine_pixel_goldens.py`), and the
//! encoded-value kernels to the twin: the `signals` picture and the model inputs keep their scale.
//! Every test needs a card, so they are `#[ignore]`d offline and run at the wave:
//!
//! ```text
//! CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --test golden_linear_renditions \
//!     -- --ignored --test-threads 1 --nocapture
//! ```
//!
//! The kernels fuse each multiply with its add, the twin does not, so the bar is the card's: at most
//! one level per sample and 0.25 on average. The line `signals picture sha256` is the encoded
//! kernels' picture; the coordinator runs the same test at the base commit and compares the two.

use std::sync::Arc;

use base64::Engine as _;
use frame_engine::branches::derivatives::{self, host_resample, interleave_host};
use frame_engine::branches::signals;
use frame_engine::kernels::{FrameRef, Light, PrepKernels, WEIGHT_CACHE_BYTES, WeightCache};
use frame_engine::wire::plan::RenditionSpec;
use gpu_frame::{Context, DeviceBuf, DeviceCap, DeviceRange, FramePool, Kernels, Stream};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[path = "golden/linear/support.rs"]
mod support;

const RENDITIONS: &str = include_str!("golden/linear/renditions.json");
const SIGNALS: &str = include_str!("golden/linear/signals_picture.json");
const MAX_LEVELS: u8 = 1;
const MEAN_LEVELS: f64 = 0.25;
const CAP_BYTES: usize = 2 << 30;

/// An uploaded interleaved RGB frame.
struct Frame {
    buf: DeviceBuf,
    size: (u32, u32),
}

impl DeviceRange for Frame {
    fn device_addr(&self) -> u64 {
        self.buf.device_addr()
    }

    fn byte_len(&self) -> usize {
        self.buf.byte_len()
    }
}

impl FrameRef for Frame {
    fn width(&self) -> u32 {
        self.size.0
    }

    fn height(&self) -> u32 {
        self.size.1
    }
}

/// The card, its kernels and a stream.
struct Card {
    pool: FramePool,
    stream: Arc<Stream>,
    kernels: PrepKernels,
    weights: WeightCache<DeviceBuf>,
}

impl Card {
    fn open() -> Self {
        let ctx = Context::new(0).expect("a CUDA device (CUDA_VISIBLE_DEVICES picks the card)");
        let pool = FramePool::new(&ctx, DeviceCap::new(CAP_BYTES)).expect("a frame pool");
        let stream = Stream::new(&ctx).expect("a stream");
        let kernels =
            PrepKernels::load(&Kernels::new(&ctx).expect("kernel loader")).expect("kernels");
        Self {
            pool,
            stream,
            kernels,
            weights: WeightCache::new(WEIGHT_CACHE_BYTES),
        }
    }

    /// The interleaved RGB the rendition writer (or, over `Light::Encoded`, `signals`) makes of
    /// `rgb` at the long side `side`, read back.
    fn render(
        &mut self,
        rgb: &[u8],
        size: (u32, u32),
        side: u32,
        light: Light,
    ) -> ((u32, u32), Vec<u8>) {
        let spec = RenditionSpec {
            name: "t".into(),
            side,
            quality: 0,
            format: "jpeg".into(),
        };
        let planned = derivatives::plan(size.0, size.1, &[spec], gpu_frame::Chroma::default())
            .expect("a plan")
            .pop()
            .expect("one");
        let r = planned.resample.expect("a resample");
        let frame = Frame {
            buf: self.pool.upload(rgb, &self.stream).expect("upload"),
            size,
        };
        let sets = self
            .kernels
            .weights(&mut self.weights, &self.pool, &self.stream, &r)
            .expect("weights");
        let pixels = planned.size.0 as usize * planned.size.1 as usize;
        let planar = self.pool.alloc(3 * pixels, &self.stream).expect("alloc");
        match light {
            Light::Encoded => {
                self.kernels
                    .resample(&self.pool, &self.stream, &frame, &planar, &r, &sets)
            }
            Light::Linear => {
                self.kernels
                    .resample_linear(&self.pool, &self.stream, &frame, &planar, &r, &sets)
            }
        }
        .expect("resample");
        let bytes = self.stream.read_to_host(&planar).expect("read back");
        (planned.size, interleave_host(&bytes))
    }
}

/// The largest and the mean absolute difference in levels.
fn distance(got: &[u8], want: &[u8]) -> (u8, f64) {
    assert_eq!(got.len(), want.len());
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    let total: u64 = got
        .iter()
        .zip(want)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    (worst, total as f64 / got.len() as f64)
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
#[ignore = "owed to the wave: needs a GPU"]
fn the_linear_kernels_are_within_a_level_of_the_float64_reference_and_the_twin() {
    let doc: Value = serde_json::from_str(RENDITIONS).expect("JSON");
    let mut card = Card::open();
    for case in doc["cases"].as_array().expect("cases") {
        let n = |k: &str| u32::try_from(case[k].as_u64().expect("a size")).expect("fits");
        let name = case["pattern"].as_str().expect("a pattern");
        let (size, out) = ((n("w"), n("h")), (n("out_w"), n("out_h")));
        let want = base64::engine::general_purpose::STANDARD
            .decode(case["linear_rgb_b64"].as_str().expect("pixels"))
            .expect("base64");
        let src = support::make(name, size.0 as usize, size.1 as usize);
        let (got_size, got) = card.render(&src, size, out.0.max(out.1), Light::Linear);
        assert_eq!(got_size, out, "{name}");
        let (worst, mean) = distance(&got, &want);
        assert!(
            worst <= MAX_LEVELS,
            "{name}: {worst} levels from the reference"
        );
        assert!(
            mean <= MEAN_LEVELS,
            "{name}: {mean} levels on average from the reference"
        );
        let twin = host_resample(&src, size, out, Light::Linear).expect("twin");
        assert!(
            distance(&got, &twin).0 <= MAX_LEVELS,
            "{name}: the card and the twin differ"
        );
    }
}

#[test]
#[ignore = "owed to the wave: needs a GPU"]
fn the_encoded_kernels_still_make_the_signals_picture() {
    let g: Value = serde_json::from_str(SIGNALS).expect("JSON");
    let n = |k: &str| u32::try_from(g[k].as_u64().expect("a size")).expect("fits");
    let (size, out) = ((n("w"), n("h")), (n("out_w"), n("out_h")));
    let src = support::make("noise", size.0 as usize, size.1 as usize);
    let mut card = Card::open();
    let (got_size, got) = card.render(&src, size, signals::LONG_EDGE, Light::Encoded);
    assert_eq!(got_size, out);
    let twin = host_resample(&src, size, out, Light::Encoded).expect("twin");
    assert!(
        distance(&got, &twin).0 <= MAX_LEVELS,
        "the encoded kernels moved"
    );
    println!("signals picture sha256 {}", hex(&got));
}

#[test]
#[ignore = "owed to the wave: needs a GPU and OP_LINEAR_PHOTO_REFS made by frame_engine_pixel_goldens.py --photos"]
fn the_linear_kernels_are_within_a_level_of_the_reference_on_public_photos() {
    let photos = support::photo_refs();
    assert!(photos.len() >= 20, "{} photos", photos.len());
    let mut card = Card::open();
    for photo in photos {
        for (side, want) in &photo.renditions {
            let (_, got) = card.render(&photo.rgb, photo.size, *side, Light::Linear);
            let (worst, mean) = distance(&got, want);
            assert!(
                worst <= MAX_LEVELS,
                "{} at {side}: {worst} levels off",
                photo.stem
            );
            assert!(
                mean <= MEAN_LEVELS,
                "{} at {side}: {mean} on average",
                photo.stem
            );
        }
    }
}

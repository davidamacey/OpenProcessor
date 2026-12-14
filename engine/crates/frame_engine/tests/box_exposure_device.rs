//! `exposure_rects` of `kernels/signals.cu` against its CPU reference (`signals::host_rect_exposure`)
//! on a card. Integers only, so the bar is exact: every dark and bright count equals the host's.
//! Needs a card:
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 cargo test -p frame_engine --features gpu-tests --test box_exposure_device`.
#![cfg(feature = "gpu-tests")]

use frame_engine::branches::signals::{host_rect_exposure, host_sums};
use frame_engine::kernels::{FrameRef, PrepKernels, Staging};
use gpu_frame::{Context, DeviceBuf, DeviceCap, DeviceRange, FramePool, Kernels, Stream};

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

/// A fixed-seed xorshift, so a failure repeats.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 11
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Channels from values on both sides of the bounds, so colours land on and off them.
const LEVELS: [u8; 9] = [0, 4, 5, 6, 40, 128, 206, 249, 255];

fn picture(w: usize, h: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed);
    (0..w * h * 3)
        .map(|_| LEVELS[rng.below(LEVELS.len() as u64) as usize])
        .collect()
}

/// Rectangles inside a `w x h` frame: the whole frame, each corner pixel, a one-row and a
/// one-column strip, then random ones of every size.
fn rects(w: i64, h: i64, count: usize, seed: u64) -> Vec<[i64; 4]> {
    let mut out = vec![
        [0, 0, w, h],
        [0, 0, 1, 1],
        [w - 1, h - 1, w, h],
        [0, 0, w, 1],
        [w - 1, 0, w, h],
    ];
    let mut rng = Rng(seed);
    while out.len() < count {
        let x1 = rng.below(w as u64) as i64;
        let y1 = rng.below(h as u64) as i64;
        let x2 = x1 + 1 + rng.below((w - x1) as u64) as i64;
        let y2 = y1 + 1 + rng.below((h - y1) as u64) as i64;
        out.push([x1, y1, x2, y2]);
    }
    out
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_card_counts_every_rectangle_as_the_host_does() {
    let ctx = Context::new(0).expect("a card");
    let stream = Stream::new(&ctx).expect("stream");
    let pool = FramePool::new(&ctx, DeviceCap::new(1 << 30)).expect("pool");
    let kernels = PrepKernels::load(&Kernels::new(&ctx).expect("loader")).expect("kernels");
    let mut staging = Staging::new(&ctx);
    let mut checked = 0;
    for (w, h, seed, count) in [
        (1usize, 1usize, 1u64, 1usize),
        (3, 2, 2, 5),
        (97, 61, 3, 120),
        (640, 480, 4, 300),
        (1031, 769, 5, 64),
    ] {
        let rgb = picture(w, h, seed);
        let frame = Frame {
            buf: pool.upload(&rgb, &stream).expect("upload"),
            size: (w as u32, h as u32),
        };
        let rects = rects(w as i64, h as i64, count, seed);
        let with = kernels
            .rect_sums(&pool, &stream, &mut staging, &frame, &rects, true)
            .expect("sums with exposure");
        assert_eq!(with.exposure.len(), rects.len(), "{w} x {h}");
        for (rect, got) in rects.iter().zip(&with.exposure) {
            let want = host_rect_exposure(&rgb, w, h, *rect).expect("host counts");
            assert_eq!(*got, want, "{w} x {h} {rect:?}");
            checked += 1;
        }
        let whole = host_sums(&rgb, w, h).expect("host sums");
        assert_eq!(
            with.exposure[0],
            [whole[3], whole[4]],
            "{w} x {h} whole frame"
        );
        let without = kernels
            .rect_sums(&pool, &stream, &mut staging, &frame, &rects, false)
            .expect("sums without exposure");
        assert!(without.exposure.is_empty());
        assert_eq!(
            without.laplacian, with.laplacian,
            "the exposure launch leaves the Laplacian sums alone"
        );
    }
    assert!(checked > 480, "{checked} rectangles");
}

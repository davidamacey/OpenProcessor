//! Film grain and sensor noise must not score as sharpness (the `signals` branch's Laplacian sums).
//!
//! The picture the sums are taken from is the frame at a coarse long edge ([`signals::LONG_EDGE`]):
//! the Lanczos downscale averages white grain away while a real edge stays an edge, which is the
//! scale-space argument of a noise-robust focus measure (Immerkaer 1996 reports the 4-neighbour
//! Laplacian's variance is 20 sigma^2 for white noise of deviation sigma, so a measure taken at the
//! frame's own scale rates a grainy blur as detail). The pictures are seeded synthetic scenes of
//! sharp-edged shapes, blurred by a box filter run three times, with Gaussian-like grain added at
//! the capture size, taken to the signals picture by the engine's CPU twin of the Lanczos resample
//! (`derivatives::host_resample`) and summed by `host_sums`.

use frame_engine::branches::derivatives::host_resample;
use frame_engine::branches::signals::{self, host_sums};
use frame_engine::kernels::Light;

const W: usize = 3000;
const H: usize = 2000;
/// Grain deviation in levels per channel (ISO 3200 to 6400 on a small sensor).
const GRAIN: f64 = 8.0;
/// Radius of each of the three box passes of the blur (a deviation of about 5 px at capture size).
const BLUR_RADIUS: usize = 5;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// Irwin-Hall: the sum of twelve uniforms less six has deviation 1.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// A smooth background with 600 sharp-edged rectangles of random colour on it.
fn scene() -> Vec<u8> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut rgb = vec![0_u8; W * H * 3];
    for y in 0..H {
        for x in 0..W {
            for c in 0..3 {
                rgb[(y * W + x) * 3 + c] = (60 + (x * 90) / W + (y * 60) / H + 10 * c) as u8;
            }
        }
    }
    for _ in 0..600 {
        let (w, h) = (20 + rng.below(300), 20 + rng.below(300));
        let (x0, y0) = (rng.below(W - w), rng.below(H - h));
        let colour = [
            rng.below(256) as u8,
            rng.below(256) as u8,
            rng.below(256) as u8,
        ];
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                rgb[(y * W + x) * 3..][..3].copy_from_slice(&colour);
            }
        }
    }
    rgb
}

/// One box pass of radius `r` along rows (`stride` 3) or columns (`stride` `3 * W`), edges clamped.
fn box_pass(src: &[u8], rows: bool, r: usize) -> Vec<u8> {
    let (lines, len, line_step, step) = if rows {
        (H, W, 3 * W, 3)
    } else {
        (W, H, 3, 3 * W)
    };
    let mut out = vec![0_u8; src.len()];
    let taps = (2 * r + 1) as i64;
    for line in 0..lines {
        for c in 0..3 {
            let at = |i: i64| {
                let i = i.clamp(0, len as i64 - 1) as usize;
                i64::from(src[line * line_step + i * step + c])
            };
            let mut sum: i64 = (-(r as i64)..=r as i64).map(at).sum();
            for i in 0..len as i64 {
                out[line * line_step + i as usize * step + c] = ((sum + taps / 2) / taps) as u8;
                sum += at(i + r as i64 + 1) - at(i - r as i64);
            }
        }
    }
    out
}

fn blurred(rgb: &[u8]) -> Vec<u8> {
    let mut out = rgb.to_vec();
    for _ in 0..3 {
        out = box_pass(&box_pass(&out, true, BLUR_RADIUS), false, BLUR_RADIUS);
    }
    out
}

fn grainy(rgb: &[u8], seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed);
    rgb.iter()
        .map(|v| {
            (f64::from(*v) + GRAIN * rng.normal())
                .round()
                .clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// The sharpness the engine's reader derives from the sums of the signals picture of a `W x H` frame.
fn sharpness(rgb: &[u8]) -> f64 {
    let picture = signals::plan(W as u32, H as u32).expect("plan");
    let (ow, oh) = picture.size;
    let grey = if picture.resample.is_some() {
        host_resample(rgb, (W as u32, H as u32), picture.size, Light::Encoded).expect("resample")
    } else {
        rgb.to_vec()
    };
    let [n, sum, squares, ..] = host_sums(&grey, ow as usize, oh as usize).expect("sums");
    (n as f64 * squares as f64 - (sum as f64).powi(2)) / (n as f64).powi(2)
}

struct Scores {
    sharp: f64,
    sharp_grain: f64,
    soft: f64,
    soft_grain: f64,
}

fn scores() -> Scores {
    let sharp = scene();
    let soft = blurred(&sharp);
    let (sharp_grain, soft_grain) = (grainy(&sharp, 1), grainy(&soft, 2));
    let s = Scores {
        sharp: sharpness(&sharp),
        sharp_grain: sharpness(&sharp_grain),
        soft: sharpness(&soft),
        soft_grain: sharpness(&soft_grain),
    };
    eprintln!(
        "sharp {:.1}  sharp+grain {:.1}  blurred {:.1}  blurred+grain {:.1}",
        s.sharp, s.sharp_grain, s.soft, s.soft_grain
    );
    s
}

#[test]
fn a_sharp_grainy_photo_scores_far_above_the_same_photo_blurred_with_the_same_grain() {
    let s = scores();
    assert!(
        s.sharp_grain > 4.0 * s.soft_grain,
        "{} against {}",
        s.sharp_grain,
        s.soft_grain
    );
}

#[test]
fn a_clean_sharp_photo_still_scores_far_above_the_same_photo_blurred() {
    let s = scores();
    assert!(s.sharp > 20.0 * s.soft, "{} against {}", s.sharp, s.soft);
}

#[test]
fn grain_does_not_lift_a_photo_by_more_than_the_detail_it_already_has() {
    let s = scores();
    assert!(
        s.sharp_grain < 1.5 * s.sharp,
        "{} against {}",
        s.sharp_grain,
        s.sharp
    );
    assert!(
        s.soft_grain < 0.5 * s.sharp,
        "a blurred grainy photo scored {} against the clean sharp one's {}",
        s.soft_grain,
        s.sharp
    );
}

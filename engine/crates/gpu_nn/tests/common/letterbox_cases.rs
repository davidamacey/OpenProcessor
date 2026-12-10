//! The cases and the golden fixture of the letterbox kernel (`vprep_letterbox_u8`; plan 06 K4b,
//! lane v8-vp-kernels), shared by the host test `vprep_letterbox.rs` and the device leg
//! `gpu/vprep_letterbox.rs`.
//!
//! `tests/fixtures/vprep/letterbox.bin` holds eight cases. Each is a header of 17 little-endian
//! `i32` (frame width and height, canvas width and height, window left, top, width and height, the
//! fill, the rectangle's x0 and y0, the horizontal weights' count and `kmax`, the vertical's count
//! and `kmax`, the case number, zero), the horizontal weight blob, the vertical one, then the canvas
//! `[3][height][width]` that `memset` + `resample_h` + `resample_v` of the frame engine's `prep.cu`
//! wrote on an RTX A6000 (the frame engine's `prep_device` checks that cubin against its own host
//! reference). The frame is `noise(width * height * 3, SEED_BASE + case)`. The fixture was written
//! once, before the port, and must not be regenerated from the kernel under test.

use std::path::PathBuf;

use gpu_nn::reference::vprep::{Canvas, WeightBlob};

/// The frame of case `n` is made with the seed `SEED_BASE + n`.
pub const SEED_BASE: u64 = 0x5EED_0000;

/// One case of the fixture.
pub struct Letterbox {
    pub frame_size: (usize, usize),
    pub canvas_size: (usize, usize),
    /// `left, top, width, height`.
    pub window: [usize; 4],
    pub fill: u8,
    pub roi: [i64; 2],
    pub x: Blob,
    pub y: Blob,
    pub canvas: Vec<u8>,
    pub seed: u64,
}

/// A packed weight set read from the fixture.
pub struct Blob {
    pub bytes: Vec<u8>,
    pub n: usize,
    pub kmax: usize,
}

fn word(all: &[u8], at: &mut usize) -> i64 {
    let v = i32::from_le_bytes(all[*at..*at + 4].try_into().expect("four bytes"));
    *at += 4;
    i64::from(v)
}

fn take(all: &[u8], at: &mut usize, len: usize) -> Vec<u8> {
    let v = all[*at..*at + len].to_vec();
    *at += len;
    v
}

impl Blob {
    pub fn view(&self) -> WeightBlob<'_> {
        WeightBlob {
            blob: &self.bytes,
            n: self.n,
            kmax: self.kmax,
        }
    }
}

impl Letterbox {
    /// The canvas as the host form takes it.
    pub fn canvas(&self) -> Canvas<'_> {
        Canvas {
            width: self.canvas_size.0,
            height: self.canvas_size.1,
            window: self.window,
            fill: self.fill,
            roi: self.roi,
            x: self.x.view(),
            y: self.y.view(),
        }
    }
}

/// Every case of the fixture, in order.
pub fn cases() -> Vec<Letterbox> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vprep/letterbox.bin");
    let all = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (mut at, mut out) = (0, Vec::new());
    while at < all.len() {
        let h: Vec<i64> = (0..17).map(|_| word(&all, &mut at)).collect();
        let size = |i: usize| h[i] as usize;
        let roi = [h[9], h[10]];
        let (nx, kx, ny, ky) = (size(11), size(12), size(13), size(14));
        let x = Blob {
            bytes: take(&all, &mut at, 8 * nx + 4 * nx * kx),
            n: nx,
            kmax: kx,
        };
        let y = Blob {
            bytes: take(&all, &mut at, 8 * ny + 4 * ny * ky),
            n: ny,
            kmax: ky,
        };
        let canvas = take(&all, &mut at, 3 * size(2) * size(3));
        out.push(Letterbox {
            frame_size: (size(0), size(1)),
            canvas_size: (size(2), size(3)),
            window: [size(4), size(5), size(6), size(7)],
            fill: h[8] as u8,
            roi,
            x,
            y,
            canvas,
            seed: SEED_BASE + size(15) as u64,
        });
    }
    out
}

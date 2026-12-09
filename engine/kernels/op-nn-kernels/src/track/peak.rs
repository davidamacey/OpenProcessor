// SPDX-License-Identifier: AGPL-3.0-or-later
//! The response maximum: sub-pixel position, and value.
//!
//! The response map of a target is `n x n` complex samples (the real part is the response); the
//! origin is the sample `(0, 0)` and a position above `n / 2` is a negative displacement (the
//! correlation is circular). The first maximum in row-major order wins a tie. The position is
//! refined on each axis by the parabola through the maximum and its two circular neighbours, limited
//! to half a pixel, and the value reported is the sample plus the parabola's rise to that position on
//! each axis (so a peak between two samples is not reported lower than one on a sample).

use cuda_device::{DisjointSlice, kernel, thread};

/// The sample of the real part at row `y`, column `x`.
fn real_at(resp: &[f32], base: usize, n: usize, y: usize, x: usize) -> f32 {
    resp[(base + y * n + x) * 2]
}

/// The parabola's vertex offset from `centre` given its neighbours, limited to half a sample, and the
/// parabola's rise from `centre` to it; `(0, 0)` unless `centre` is a strict local maximum on this
/// axis.
fn vertex(before: f32, centre: f32, after: f32) -> (f32, f32) {
    let curvature = before - 2.0 * centre + after;
    if curvature < 0.0 {
        let offset = (0.5 * (before - after) / curvature).max(-0.5).min(0.5);
        (
            offset,
            0.5 * (after - before) * offset + 0.5 * curvature * offset * offset,
        )
    } else {
        (0.0, 0.0)
    }
}

/// A circular position as a displacement in `(-n / 2, n / 2]`.
fn wrapped(p: usize, n: usize) -> f32 {
    if p > n / 2 { p as f32 - n as f32 } else { p as f32 }
}

/// One thread per target over a 1-D grid of `targets` threads: `out[4t..4t+4] = [dx, dy, peak, 0]`
/// with `dx`, `dy` the displacement in feature pixels (columns, rows) in `(-n / 2, n / 2]` and `peak` the
/// interpolated maximum.
#[kernel]
pub fn track_peak_f32(resp: &[f32], mut out: DisjointSlice<f32>, targets: u32, n: u32) {
    let t = thread::index_1d().get();
    if t >= targets as usize {
        return;
    }
    let n = n as usize;
    let base = t * n * n;
    let mut best = real_at(resp, base, n, 0, 0);
    let (mut by, mut bx) = (0usize, 0usize);
    let mut y = 0usize;
    while y < n {
        let mut x = 0usize;
        while x < n {
            let v = real_at(resp, base, n, y, x);
            if v > best {
                best = v;
                by = y;
                bx = x;
            }
            x += 1;
        }
        y += 1;
    }
    let (left, right) = ((bx + n - 1) % n, (bx + 1) % n);
    let (up, down) = ((by + n - 1) % n, (by + 1) % n);
    let (fx, rise_x) = vertex(
        real_at(resp, base, n, by, left),
        best,
        real_at(resp, base, n, by, right),
    );
    let (fy, rise_y) = vertex(
        real_at(resp, base, n, up, bx),
        best,
        real_at(resp, base, n, down, bx),
    );
    // SAFETY: the launcher sizes `out` for four floats per target; this thread owns its four.
    unsafe {
        let p = out.as_mut_ptr().add(4 * t);
        *p = wrapped(bx, n) + fx;
        *p.add(1) = wrapped(by, n) + fy;
        *p.add(2) = best + rise_x + rise_y;
        *p.add(3) = 0.0;
    }
}

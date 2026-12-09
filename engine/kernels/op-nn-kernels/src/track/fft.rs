// SPDX-License-Identifier: AGPL-3.0-or-later
//! The radix-2 decimation-in-time FFT, in place, one thread per line.
//!
//! A feature image is `n x n` complex samples with `n` a power of two (`n = 1 << log2n`); a 2-D
//! transform is a launch over the rows (`axis` 0) and one over the columns (`axis` 1). Each thread
//! permutes its line into bit-reversed order and runs the `log2n` butterfly stages in global
//! memory; at `n` of 16 or 32 a line is at most 256 bytes and stays in cache, and no thread waits
//! for another. `tw` holds the host's twiddle table, `tw[2k] = cos(2 pi k / n)` and
//! `tw[2k + 1] = sin(2 pi k / n)` for `k` below `n / 2`. The forward transform multiplies by
//! `exp(-i 2 pi jk / n)`; the inverse by `exp(+i ...)` and scales each pass by `1 / n`, so a forward
//! 2-D transform followed by an inverse one is the identity.

use cuda_device::{DisjointSlice, kernel, thread};

/// `log2n` low bits of `i`, reversed.
fn reverse_bits(i: usize, log2n: u32) -> usize {
    let mut r = 0usize;
    let mut v = i;
    let mut b = 0u32;
    while b < log2n {
        r = (r << 1) | (v & 1);
        v >>= 1;
        b += 1;
    }
    r
}

/// One thread per line over a 1-D grid of `lines` threads; line `l` is item `l / n`, row or
/// column `l % n`. `data` is `[item][n][n]` complex.
#[kernel]
pub fn track_fft_lines_f32(
    mut data: DisjointSlice<f32>,
    tw: &[f32],
    lines: u32,
    n: u32,
    log2n: u32,
    axis: u32,
    inverse: u32,
) {
    let l = thread::index_1d().get();
    if l >= lines as usize {
        return;
    }
    let n = n as usize;
    let (item, idx) = (l / n, l % n);
    let (start, stride) = if axis == 0 {
        (item * n * n + idx * n, 1usize)
    } else {
        (item * n * n + idx, n)
    };
    let sign = if inverse != 0 { 1.0f32 } else { -1.0f32 };
    let a = data.as_mut_ptr();
    let mut i = 0usize;
    while i < n {
        let j = reverse_bits(i, log2n);
        if i < j {
            // SAFETY: the launcher sizes `data` for `lines / n` items of `n * n` complex samples;
            // this thread owns line `l`, whose samples are `start + k * stride` for `k < n`.
            unsafe {
                let (pi, pj) = (a.add((start + i * stride) * 2), a.add((start + j * stride) * 2));
                let (re, im) = (*pi, *pi.add(1));
                *pi = *pj;
                *pi.add(1) = *pj.add(1);
                *pj = re;
                *pj.add(1) = im;
            }
        }
        i += 1;
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let step = n / len;
        let mut block = 0usize;
        while block < n {
            let mut j = 0usize;
            while j < half {
                let wr = tw[2 * j * step];
                let wi = sign * tw[2 * j * step + 1];
                // SAFETY: both samples belong to this thread's line (indices below `n`).
                unsafe {
                    let p = a.add((start + (block + j) * stride) * 2);
                    let q = a.add((start + (block + j + half) * stride) * 2);
                    let (qr, qi) = (*q, *q.add(1));
                    let vr = qr * wr - qi * wi;
                    let vi = qr * wi + qi * wr;
                    let (ur, ui) = (*p, *p.add(1));
                    *p = ur + vr;
                    *p.add(1) = ui + vi;
                    *q = ur - vr;
                    *q.add(1) = ui - vi;
                }
                j += 1;
            }
            block += len;
        }
        len *= 2;
    }
    if inverse != 0 {
        let scale = 1.0 / n as f32;
        let mut k = 0usize;
        while k < n {
            // SAFETY: as above.
            unsafe {
                let p = a.add((start + k * stride) * 2);
                *p *= scale;
                *p.add(1) *= scale;
            }
            k += 1;
        }
    }
}

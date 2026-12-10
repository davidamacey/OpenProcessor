// SPDX-License-Identifier: AGPL-3.0-or-later
//! The radix-2 decimation-in-time 2-D FFT, one block per image, in shared memory.
//!
//! A feature image is `n x n` complex samples with `n` a power of two (`n = 1 << log2n`, at most
//! [`MAX_SIDE`]). A block of `n * n / 2` threads loads an image into shared memory with each row
//! bit-reversed, runs the `log2n` butterfly stages of the row pass (one butterfly per thread per
//! stage, a barrier between stages), moves the rows into bit-reversed order for the column pass
//! (scaling by `1 / n` there for the inverse), runs the column stages and writes the image back
//! (scaling again for the inverse). The butterflies are the ones the host emulation
//! (`gpu_nn::reference::track::fft2`) runs, in the same stage order, so the result does not depend on
//! the thread mapping. `tw` holds the host's twiddle table, `tw[2k] = cos(2 pi k / n)` and
//! `tw[2k + 1] = sin(2 pi k / n)` for `k` below `n / 2`. The forward transform multiplies by
//! `exp(-i 2 pi jk / n)`; the inverse by `exp(+i ...)` and scales each pass by `1 / n`, so a forward
//! 2-D transform followed by an inverse one is the identity.

use cuda_device::{DisjointSlice, SharedArray, kernel, thread};

/// The largest side the kernel holds in shared memory.
pub const MAX_SIDE: usize = 32;

/// Floats of one image buffer: `MAX_SIDE^2` complex samples.
const TILE_FLOATS: usize = 2 * MAX_SIDE * MAX_SIDE;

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

/// One butterfly stage of `len`-point blocks over the lines of an `n x n` image in `tile`:
/// thread-slot `p` of `n / 2` per line works on line `p / (n / 2)`. `along` is the distance between
/// consecutive samples of a line and `across` the distance between lines (`1` and `n` for the row
/// pass, `n` and `1` for the column pass).
///
/// # Safety
///
/// `tile` points at `n * n` complex samples of shared memory, `p < n * n / 2`, and no other thread
/// of the block touches the two samples of this slot's butterfly meanwhile.
unsafe fn butterfly(
    tile: *mut f32,
    tw: &[f32],
    (p, n, len): (usize, usize, usize),
    (along, across): (usize, usize),
    sign: f32,
) {
    let half = len / 2;
    let step = n / len;
    let (line, q) = (p / (n / 2), p % (n / 2));
    let (block, j) = ((q / half) * len, q % half);
    let wr = tw[2 * j * step];
    let wi = sign * tw[2 * j * step + 1];
    // SAFETY: the caller's contract; both samples are inside the line `line` of the image.
    unsafe {
        let a = tile.add((line * across + (block + j) * along) * 2);
        let b = tile.add((line * across + (block + j + half) * along) * 2);
        let (qr, qi) = (*b, *b.add(1));
        let vr = qr * wr - qi * wi;
        let vi = qr * wi + qi * wr;
        let (ur, ui) = (*a, *a.add(1));
        *a = ur + vr;
        *a.add(1) = ui + vi;
        *b = ur - vr;
        *b.add(1) = ui - vi;
    }
}

/// One block of `n * n / 2` threads per image over a 1-D grid of `items` blocks. `data` is
/// `[item][n][n]` complex. A side above [`MAX_SIDE`] writes nothing (the launcher refuses it).
#[kernel]
pub fn track_fft2_f32(
    mut data: DisjointSlice<f32>,
    tw: &[f32],
    items: u32,
    n: u32,
    log2n: u32,
    inverse: u32,
) {
    static mut FIRST: SharedArray<f32, TILE_FLOATS> = SharedArray::UNINIT;
    static mut SECOND: SharedArray<f32, TILE_FLOATS> = SharedArray::UNINIT;
    // SAFETY: raw pointers to the block's two shared arrays; every access below stays inside the
    // `n * n` complex samples of the image, `n <= MAX_SIDE`.
    let (first, second) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut FIRST),
            SharedArray::as_raw_mut_ptr(&raw mut SECOND),
        )
    };
    let item = thread::blockIdx_x() as usize;
    let n = n as usize;
    // The same for the whole block, so a return never splits a barrier.
    if item >= items as usize || n > MAX_SIDE {
        return;
    }
    let (tid, threads) = (
        thread::threadIdx_x() as usize,
        thread::blockDim_x() as usize,
    );
    let plane = n * n;
    let base = item * plane;
    let sign = if inverse != 0 { 1.0f32 } else { -1.0f32 };
    let scale = 1.0 / n as f32;
    let image = data.as_mut_ptr();
    // Rows into `first`, each row bit-reversed.
    let mut s = tid;
    while s < plane {
        let (row, col) = (s / n, s % n);
        let to = (row * n + reverse_bits(col, log2n)) * 2;
        // SAFETY: the launcher sizes `data` for `items` images of `n * n` complex samples; `s` and
        // `to` are below `plane`, and this block owns the image.
        unsafe {
            *first.add(to) = *image.add((base + s) * 2);
            *first.add(to + 1) = *image.add((base + s) * 2 + 1);
        }
        s += threads;
    }
    thread::sync_threads();
    let mut len = 2usize;
    while len <= n {
        let mut p = tid;
        while p < plane / 2 {
            // SAFETY: slot `p` of the stage owns its two samples; `first` holds the image.
            unsafe { butterfly(first, tw, (p, n, len), (1, n), sign) };
            p += threads;
        }
        thread::sync_threads();
        len *= 2;
    }
    // Rows done: into `second` with each column's rows in bit-reversed order, scaled for the inverse.
    let mut s = tid;
    while s < plane {
        let (row, col) = (s / n, s % n);
        let to = (reverse_bits(row, log2n) * n + col) * 2;
        // SAFETY: as above.
        unsafe {
            let (re, im) = (*first.add(s * 2), *first.add(s * 2 + 1));
            *second.add(to) = if inverse != 0 { re * scale } else { re };
            *second.add(to + 1) = if inverse != 0 { im * scale } else { im };
        }
        s += threads;
    }
    thread::sync_threads();
    let mut len = 2usize;
    while len <= n {
        let mut p = tid;
        while p < plane / 2 {
            // SAFETY: slot `p` of the stage owns its two samples; `second` holds the image.
            unsafe { butterfly(second, tw, (p, n, len), (n, 1), sign) };
            p += threads;
        }
        thread::sync_threads();
        len *= 2;
    }
    let mut s = tid;
    while s < plane {
        // SAFETY: as above; this thread owns sample `s` of the image.
        unsafe {
            let (re, im) = (*second.add(s * 2), *second.add(s * 2 + 1));
            *image.add((base + s) * 2) = if inverse != 0 { re * scale } else { re };
            *image.add((base + s) * 2 + 1) = if inverse != 0 { im * scale } else { im };
        }
        s += threads;
    }
}

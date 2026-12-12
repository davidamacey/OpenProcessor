// SPDX-License-Identifier: AGPL-3.0-or-later
//! The squeeze-excite gate of a block in one launch (plan 12 K2 c): the global average pool of the map
//! and the two 1 x 1 convolutions after it (`ReLU`, then the hard sigmoid) make the gate that the
//! per-channel product `ocr16_scale_f16` then applies. One launch replaces `ocr16_gpool_f16` and the two
//! tensor-core convolutions on a one-pixel map; the pooled vector and the hidden one stay in shared memory.
//!
//! Every value is the one the three launches store. The pool is [`crate::common::avgpool_sum`], the body
//! of `ocr16_gpool_f16`, rounded to FP16 as it stores. Each convolution is the tensor-core kernel's own
//! arithmetic for one output row: `mma.m16n8k16` slices of 16 products in order of `K` from a zero
//! accumulator (the instruction's result for a row does not depend on the other rows of the tile, so the
//! rows this kernel leaves at zero change nothing), then `acc * 1 + bias`, the activation and one FP16
//! rounding, the epilogue of `convmma_f16_t*` ([`crate::common::epilogue`]). Channels past the real ones
//! and `K` past the weight row read as zero, as the convolution's zero-filled copies do.
//!
//! Launch: one block of [`SE_THREADS`] threads per image, [`se_shared_bytes`] of dynamic shared memory.
//! The tensor-core body is sm_80 and newer; the sm_75 variant traps and the host never loads it.

use cuda_device::{DisjointSlice, kernel};

use crate::common::AVGPOOL_THREADS;
#[cfg(feature = "tier-sm80")]
use crate::common::{avgpool_sum, f16_of};

/// The codes of `common::activate`: `ReLU` after the squeeze, the hard sigmoid after the excite.
#[cfg(feature = "tier-sm80")]
const RELU: u32 = 3;
#[cfg(feature = "tier-sm80")]
const HARD_SIGMOID: u32 = 5;

/// Threads per block: the global average pool's own, which the pool body's barriers and rows assume.
pub const SE_THREADS: usize = 256;
const _: () = assert!(SE_THREADS == AVGPOOL_THREADS);

/// Dynamic shared memory of a block, in bytes: the pool's group sums (`SE_THREADS` FP32 values), then
/// the pooled vector and the hidden one as FP16, each padded to a whole `k16` slice of `mma`.
pub const fn se_shared_bytes(wc1: usize, wc2: usize) -> usize {
    SE_THREADS * 4 + (wc1.next_multiple_of(16) + wc2.next_multiple_of(16)) * 2
}

/// One product `out[n] = act(sum_k vec[k] * w[n][k] + bias[n])` of a vector held in shared memory
/// (`$vec`, `K` = `$wc` values and zeros up to a multiple of 16) with the rows of an FP16 weight matrix,
/// the 8-wide tiles of the rows shared out over the block's warps; each finished value, rounded to FP16,
/// goes to `$store` as `($n, $v)`. A macro because shared-memory pointers cannot cross a function.
#[cfg(feature = "tier-sm80")]
macro_rules! row_product {
    ($vec:expr, ($w:expr, $wc:expr, $bias:expr), ($rows:expr, $act:expr), ($n:ident, $v:ident) => $store:block) => {{
        let tid = cuda_device::thread::threadIdx_x() as usize;
        let (warp_id, lane) = (tid / 32, tid % 32);
        let (group, quad) = (lane >> 2, lane & 3);
        let slices = $wc.div_ceil(16);
        let mut tile = warp_id;
        while tile < $rows.div_ceil(8) {
            let mut acc = [0.0f32; 4];
            let row = tile * 8 + group;
            let mut s = 0;
            while s < slices {
                let k = s * 16 + quad * 2;
                // A: row 0 only, which lanes 0 to 3 hold, at `k` and `k + 8`; every other row is zero.
                let mut a = [0u32; 4];
                if group == 0 {
                    // SAFETY: `k + 9 < 16 * slices`, the padded length of the vector.
                    unsafe {
                        a[0] = u32::from(*$vec.add(k)) | (u32::from(*$vec.add(k + 1)) << 16);
                        a[2] = u32::from(*$vec.add(k + 8)) | (u32::from(*$vec.add(k + 9)) << 16);
                    }
                }
                // B: weight row `row`, the pairs at `k` and `k + 8`; zero past the rows and past `K`.
                let mut b = [0u32; 2];
                let mut half = 0;
                while half < 2 {
                    let at = k + half * 8;
                    if row < $rows && at < $wc {
                        b[half] = u32::from($w[row * $wc + at])
                            | (u32::from($w[row * $wc + at + 1]) << 16);
                    }
                    half += 1;
                }
                // SAFETY: all 32 lanes of the warp run the mma together.
                acc = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(acc, a, b) };
                s += 1;
            }
            if group == 0 {
                let mut e = 0;
                while e < 2 {
                    let $n = tile * 8 + quad * 2 + e;
                    if $n < $rows {
                        let $v = $crate::common::f16_of($crate::common::epilogue(
                            acc[e] * 1.0 + $bias[$n],
                            $act,
                            0.0,
                            false,
                        ));
                        $store
                    }
                    e += 1;
                }
            }
            tile += SE_THREADS / 32;
        }
    }};
}

/// The squeeze-excite gate of `batch` maps: `gate[n][ch] = hard_sigmoid(w2 relu(w1 mean(x[n]) + b1) + b2)`.
///
/// `x` is `pixels` pixels of `c` channels per image at `src_pix` and `src_img`; `w1` is `[se][wc1]` and
/// `w2` `[c][wc2]` FP16 (`wc` the input channels of each, a multiple of 8 at least `c` and `se`); the gate
/// is one pixel of `c` channels `gate_img` apart.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn convmma_se_gate_f16(
    x: &[u16],
    w1: &[u16],
    b1: &[f32],
    w2: &[u16],
    b2: &[f32],
    mut gate: DisjointSlice<u16>,
    pixels: u32,
    c: u32,
    se: u32,
    wc1: u32,
    wc2: u32,
    src_pix: u32,
    src_img: u32,
    gate_img: u32,
) {
    #[cfg(feature = "tier-sm80")]
    {
        use cuda_device::{DynamicSharedArray, thread};

        let tid = thread::threadIdx_x() as usize;
        let n = thread::blockIdx_x() as usize;
        let (pixels, c, se) = (pixels as usize, c as usize, se as usize);
        let (wc1, wc2) = (wc1 as usize, wc2 as usize);
        let groups: *mut f32 = DynamicSharedArray::<f32>::get();
        // The launcher sizes the dynamic shared memory with `se_shared_bytes`: the group sums, then the
        // pooled vector padded to a multiple of 16 halves, then the hidden one.
        let pooled: *mut u16 = DynamicSharedArray::<u16>::offset(SE_THREADS * 4);
        // SAFETY: the pooled vector holds `wc1` rounded up to 16 halves.
        let hidden: *mut u16 = unsafe { pooled.add(wc1.next_multiple_of(16)) };
        let (pad1, pad2) = (wc1.next_multiple_of(16), wc2.next_multiple_of(16));
        // The padding past the real channels is zero; the pool writes the real ones below.
        let mut i = tid;
        while i < pad1 + pad2 {
            // SAFETY: `i < pad1 + pad2`, the two vectors' halves.
            unsafe { *pooled.add(i) = 0 };
            i += SE_THREADS;
        }
        thread::sync_threads();
        let mut tile = 0;
        while tile < c.div_ceil(crate::common::AVGPOOL_CHANNELS) {
            let ch = tile * crate::common::AVGPOOL_CHANNELS + tid % crate::common::AVGPOOL_CHANNELS;
            let live = ch < c;
            let sum = avgpool_sum!(u16, x, groups, (n, ch, live), (pixels, src_pix, src_img));
            if tid < crate::common::AVGPOOL_CHANNELS && live {
                // SAFETY: `ch < c <= pad1`; row 0 of the block owns the channel.
                unsafe { *pooled.add(ch) = f16_of(sum / pixels as f32) };
            }
            tile += 1;
        }
        thread::sync_threads();
        row_product!(pooled, (w1, wc1, b1), (se, RELU), (j, v) => {
            // SAFETY: `j < se <= pad2`, a channel of the hidden vector, written by this thread alone.
            unsafe { *hidden.add(j) = v };
        });
        thread::sync_threads();
        row_product!(hidden, (w2, wc2, b2), (c, HARD_SIGMOID), (j, v) => {
            // SAFETY: `j < c`, a channel of image `n`'s gate, which the launcher sized `gate` for.
            unsafe { *gate.as_mut_ptr().add(n * gate_img as usize + j) = v };
        });
    }
    #[cfg(not(feature = "tier-sm80"))]
    {
        let _ = (x, w1, b1, w2, b2, &mut gate, pixels, c, se, wc1, wc2, src_pix, src_img, gate_img);
        cuda_device::debug::trap();
    }
}

// SPDX-License-Identifier: AGPL-3.0-or-later
//! K1: the FP16 implicit-GEMM convolution on tensor cores. See the area's module docs for the
//! source and the differences from yolo.cu.
//!
//! The GEMM is `C[M, N] = A[M, K] * B[N, K]^T` with `M = batch * oh * ow` output pixels, `N` the
//! output channels and `K = k * k * wc`, walked in steps of [`super::BK`] = 32 (two `k16` mma
//! slices). `A` is gathered on the fly from the NHWC input (an im2col that is never
//! materialised); `B` is the weight matrix `[oc][ky][kx][wc]` read through `w_stride`. Per
//! output element the K products are added in the same fixed order whatever the block tile is:
//! slice by slice, each `mma` adding 16 products to the FP32 accumulator, so a tile choice
//! never changes a bit (batch invariance).
//!
//! The tiles run from 32 x 32 to 128 x 256 (plan 12 K1): CUTLASS's SM80 implicit-GEMM defaults are
//! 128 x 128 and 128 x 256 threadblock tiles with 64 x 64 warp tiles (CUTLASS 4.9
//! `media/docs/cpp/implicit_gemm_convolution.md`, `efficient_gemm.md`), which fill the card when
//! `M = batch * oh * ow` is large. A warp tile of 64 x 64 holds 128 accumulators per thread: `ptxas`
//! reports no spill for any entry (`engine/kernels/README.md`).
//!
//! Shared memory holds `STAGES` stages (3, or 4 for the 128-row tiles, whose deeper pipeline hides more
//! of the global-load latency behind their larger mma work per stage; CUTLASS's SM80 defaults run 3 to 5
//! stages, `efficient_gemm.md`) of `A` (`bm x 32` halves) and `B` (`bn x 32` halves) as
//! rows of four 16-byte segments, the segment index xor-swizzled with the row (`row & 3`) so the
//! eight rows of one `ldmatrix` hit distinct banks. Loads are `cp.async.cg` of 16 bytes with the
//! zero-fill form for padding, rows past `M` or `N`, taps outside the image and `K` past the end,
//! so no thread stores zeros by hand while copies are in flight. Input channels past `c_in`
//! inside the padded stride `wc` read as zero (the weights there are zero too).
//!
//! Epilogue: after the mainloop the stage buffers are free, so each thread writes its rounded FP16 values
//! into a `BM x (BN + 8)` staging tile in shared memory and the block then stores 16 bytes per thread
//! (`U16x8`, one `st.global.v4`-wide access, `cuda_device::vector`) when the output view's pixel, image and
//! group strides are multiples of 8 elements and its base is on a 16-byte address; a channel group
//! that is not whole, or a view that does not allow it, takes single-`u16` stores of the same values.
//!
//! A per-channel `PReLU` can follow in the same epilogue (plan 12 K2, `act` = [`super::ACT_PRELU`], the
//! slope read like the bias): the sum is rounded to FP16 first and the negative results are scaled by
//! the channel's FP32 slope and rounded again, which is what the convolution followed by the separate
//! `convmma_prelu_f16` layer stores, so the two forms are one byte apart nowhere. It takes no residual.
//!
//! Views: pixel `(y, x)` of image `n` of group `z`, channel `c` of the input is at
//! `z * src_z + n * src_img + (y * w + x) * src_pix + c` once the slice starts at the view's
//! first channel; the output likewise with `dst_*`. `z = blockIdx.z` is the group of a grouped
//! product (zero for a convolution, the only caller since the two-product attention was retired);
//! `w_z` steps the weight matrix per group.

use cuda_device::{DisjointSlice, kernel};

/// The launch ABI shared by every tile entry, mirrored by the launcher.
#[derive(Clone, Copy)]
pub struct Geometry {
    pub batch: u32,
    pub h: u32,
    pub w: u32,
    pub c_in: u32,
    pub wc: u32,
    pub oh: u32,
    pub ow: u32,
    pub c_out: u32,
    pub k: u32,
    pub stride: u32,
    pub pad: u32,
    pub src_pix: u32,
    pub src_img: u32,
    pub src_z: u32,
    pub w_stride: u32,
    pub w_z: u32,
    pub dst_pix: u32,
    pub dst_img: u32,
    pub dst_z: u32,
    pub res_pix: u32,
    pub res_img: u32,
    pub act: u32,
    pub has_res: u32,
    pub alpha: f32,
}

#[cfg(feature = "tier-sm80")]
mod body {
    use cuda_device::async_copy::{
        cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group,
    };
    use cuda_device::shared::cvta_generic_to_shared_u32;
    use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k16_f32_f16};
    use cuda_device::vector::U16x8;
    use cuda_device::{DynamicSharedArray, device, thread};

    use super::Geometry;
    use crate::common::{epilogue, f16_of, f32_of};
    use crate::convmma::{ACT_PRELU, BK};

    /// Physical half offset of segment `seg` (0..4, eight halves each) of row `row` in a
    /// `[rows][32]` tile.
    #[inline(always)]
    fn swz(row: usize, seg: usize) -> usize {
        row * 32 + ((seg ^ (row & 3)) << 3)
    }

    /// One block tile: `BM x BN` outputs, `WARPS_M x WARPS_N` warps, `MI x NI` mma tiles per
    /// warp, `ASLOTS` 16-byte A slots per thread, `STAGES` (3 or 4) `cp.async` stages.
    #[device]
    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        reason = "one function because the dynamic shared pointer cannot cross a call"
    )]
    pub(super) fn run<
        const BM: usize,
        const BN: usize,
        const WARPS_M: usize,
        const WARPS_N: usize,
        const MI: usize,
        const NI: usize,
        const ASLOTS: usize,
        const STAGES: usize,
    >(
        x: &[u16],
        wt: &[u16],
        (bias, slope): (&[f32], &[f32]),
        res: &[u16],
        y: &mut cuda_device::DisjointSlice<u16>,
        g: Geometry,
    ) {
        const { assert!(STAGES == 3 || STAGES == 4) };
        const THREADS_PER_WARP: usize = 32;
        let threads = WARPS_M * WARPS_N * THREADS_PER_WARP;
        let wm_tile = BM / WARPS_M;
        let wn_tile = BN / WARPS_N;
        let tid = thread::threadIdx_x() as usize;
        let (warp, lane) = (tid / 32, tid % 32);
        let (wm, wn) = ((warp % WARPS_M) * wm_tile, (warp / WARPS_M) * wn_tile);
        let (k, stride, pad) = (g.k as usize, g.stride as usize, g.pad as usize);
        let (oh, ow) = (g.oh as usize, g.ow as usize);
        let (wc, c_out) = (g.wc as usize, g.c_out as usize);
        let pixels = oh * ow;
        let m_total = g.batch as usize * pixels;
        let bm0 = thread::blockIdx_x() as usize * BM;
        let bn0 = thread::blockIdx_y() as usize * BN;
        let z = thread::blockIdx_z() as usize;
        let k_total = k * k * wc;
        let ksteps = k_total.div_ceil(BK);
        let (src_z, w_z, dst_z) = (
            z * g.src_z as usize,
            z * g.w_z as usize,
            z * g.dst_z as usize,
        );

        let a_tiles: *mut u16 = DynamicSharedArray::<u16>::get();
        // SAFETY: the launcher sizes dynamic shared memory with `tile_shared_bytes(BM, BN)`:
        // `STAGES` A tiles of `BM * BK` halves, then `STAGES` B tiles of `BN * BK` halves.
        let b_tiles: *mut u16 = unsafe { a_tiles.add(STAGES * BM * BK) };
        // The shared-window addresses of the two tile arrays, converted once: `ldmatrix` takes them as
        // `u32` in the typed `_shared_u32` form, which lets ptxas fold the offsets into the `LDS`
        // immediate (cuda-rust #1465, `04_kernel_lessons.md`).
        // SAFETY: `a_tiles` is a generic pointer into this block's dynamic shared memory.
        let a_shared = unsafe { cvta_generic_to_shared_u32(a_tiles.cast::<u8>()) };
        let b_shared = a_shared + (STAGES * BM * BK * 2) as u32;

        let mut acc = [[[0.0f32; 4]; NI]; MI];

        // This thread's A segment and the incremental (ky, kx, ci) of its K index.
        let seg_a = tid & 3;
        let mut a_ci = (seg_a * 8) % wc;
        let tap0 = (seg_a * 8) / wc;
        let (mut a_ky, mut a_kx) = (tap0 / k, tap0 % k);
        let mut a_kg = seg_a * 8;
        let mut y_base = [0i32; ASLOTS];
        let mut x_base = [0i32; ASLOTS];
        let mut img_off = [0usize; ASLOTS];
        let mut row_ok = [false; ASLOTS];
        let mut i = 0;
        while i < ASLOTS {
            let slot = tid + i * threads;
            let m = bm0 + (slot >> 2);
            row_ok[i] = slot < BM * 4 && m < m_total;
            let (img, rem) = (m / pixels, m % pixels);
            y_base[i] = ((rem / ow) as u32 * stride as u32) as i32 - pad as i32;
            x_base[i] = ((rem % ow) as u32 * stride as u32) as i32 - pad as i32;
            img_off[i] = src_z + img * g.src_img as usize;
            i += 1;
        }

        let mut ks = 0;
        // Prologue: the first STAGES - 1 stages, one commit group each.
        while ks < STAGES - 1 {
            if ks < ksteps {
                load_stage::<BM, BN, ASLOTS, STAGES>(
                    x,
                    wt,
                    a_tiles,
                    b_tiles,
                    ks,
                    (tid, threads, bn0, w_z),
                    (&y_base, &x_base, &img_off, &row_ok),
                    (&mut a_ci, &mut a_ky, &mut a_kx, &mut a_kg),
                    &g,
                    k_total,
                );
            }
            // SAFETY: every thread commits, so group counts stay equal across the block.
            unsafe { cp_async_commit_group() };
            ks += 1;
        }

        ks = 0;
        while ks < ksteps {
            // SAFETY: waits for this thread's older copies, all but the `STAGES - 2` newest groups
            // (the operand is a literal in each arm: it must be a compile-time constant); the
            // barrier below makes every thread's stage visible to the block.
            unsafe {
                if STAGES == 4 {
                    cp_async_wait_group(2);
                } else {
                    cp_async_wait_group(1);
                }
            };
            thread::sync_threads();
            let next = ks + STAGES - 1;
            if next < ksteps {
                load_stage::<BM, BN, ASLOTS, STAGES>(
                    x,
                    wt,
                    a_tiles,
                    b_tiles,
                    next,
                    (tid, threads, bn0, w_z),
                    (&y_base, &x_base, &img_off, &row_ok),
                    (&mut a_ci, &mut a_ky, &mut a_kx, &mut a_kg),
                    &g,
                    k_total,
                );
            }
            // SAFETY: as in the prologue.
            unsafe { cp_async_commit_group() };
            let stage = ks % STAGES;
            let a_st = a_shared + (stage * BM * BK * 2) as u32;
            let b_st = b_shared + (stage * BN * BK * 2) as u32;
            let mut kh = 0;
            while kh < 2 {
                let mut a = [[0u32; 4]; MI];
                let mut mi = 0;
                while mi < MI {
                    let row = wm + mi * 16 + (lane & 15);
                    let seg = kh * 2 + (lane >> 4);
                    // SAFETY: a 16-byte row of the resident A stage; all lanes take part.
                    a[mi] = unsafe { ldmatrix_x4_shared_u32(a_st + (swz(row, seg) * 2) as u32) };
                    mi += 1;
                }
                let mut b = [[0u32; 2]; NI];
                let mut nj = 0;
                while nj < NI / 2 {
                    let (j, row_in) = (lane >> 3, lane & 7);
                    let n = wn + nj * 16 + (j >> 1) * 8 + row_in;
                    let seg = kh * 2 + (j & 1);
                    // SAFETY: as above, for the B stage.
                    let r = unsafe { ldmatrix_x4_shared_u32(b_st + (swz(n, seg) * 2) as u32) };
                    b[nj * 2] = [r[0], r[1]];
                    b[nj * 2 + 1] = [r[2], r[3]];
                    nj += 1;
                }
                mi = 0;
                while mi < MI {
                    let mut ni = 0;
                    while ni < NI {
                        // SAFETY: all 32 lanes of the warp run the mma together, with their own
                        // fragments in the documented layout.
                        acc[mi][ni] = unsafe { mma_m16n8k16_f32_f16(acc[mi][ni], a[mi], b[ni]) };
                        ni += 1;
                    }
                    mi += 1;
                }
                kh += 1;
            }
            ks += 1;
        }

        // Epilogue: alpha * acc + bias, activation, residual, one rounding to FP16 per element. The
        // finished tile goes through the stage buffers (free once every warp has left the mainloop) so
        // that a thread can store 16 bytes of one pixel's channels instead of single halves.
        // SAFETY: waits for this thread's last copies; the barrier below orders every warp's last
        // `ldmatrix` read of a stage before any warp overwrites it.
        unsafe { cp_async_wait_group(0) };
        thread::sync_threads();
        // Halves per staged row: `BN` and one 16-byte segment more, which spreads the rows over the
        // banks of the fragment writes below.
        let row_halves = BN + 8;
        const { assert!(BM * (BN + 8) * 2 <= STAGES * (BM + BN) * BK * 2) };
        let mut mi = 0;
        while mi < MI {
            let mut ni = 0;
            while ni < NI {
                let mut half = 0;
                while half < 2 {
                    let row = wm + mi * 16 + (lane >> 2) + half * 8;
                    let m = bm0 + row;
                    let (img, rem) = (m / pixels, m % pixels);
                    let mut e = 0;
                    while e < 2 {
                        let col = wn + ni * 8 + (lane & 3) * 2 + e;
                        let n = bn0 + col;
                        // Rows past `M` and channels past `N` are never stored; they hold zero.
                        let mut bits = 0u16;
                        if m < m_total && n < c_out {
                            let sum = acc[mi][ni][half * 2 + e] * g.alpha + bias[n];
                            if g.act == ACT_PRELU {
                                // The stored result of the convolution, then the separate layer's
                                // multiply of the negative ones.
                                bits = f16_of(sum);
                                let stored = f32_of(bits);
                                if stored < 0.0 {
                                    bits = f16_of(stored * slope[n]);
                                }
                            } else {
                                let residual = if g.has_res != 0 {
                                    f32_of(
                                        res[img * g.res_img as usize + rem * g.res_pix as usize + n],
                                    )
                                } else {
                                    0.0
                                };
                                bits = f16_of(epilogue(sum, g.act, residual, g.has_res != 0));
                            }
                        }
                        // SAFETY: `row < BM` and `col < BN`, inside the `BM x row_halves` staging area
                        // that the assertion above fits in the stage buffers.
                        unsafe { *a_tiles.add(row * row_halves + col) = bits };
                        e += 1;
                    }
                    half += 1;
                }
                ni += 1;
            }
            mi += 1;
        }
        thread::sync_threads();

        // 16-byte stores need a view whose pixel, image and group strides are whole 16-byte steps and whose
        // base sits on a 16-byte address; any other view takes single-half stores of the same values.
        let dst = y.as_mut_ptr();
        let wide_ok = g.dst_pix % 8 == 0
            && g.dst_img % 8 == 0
            && g.dst_z % 8 == 0
            && (dst as usize) % 16 == 0;
        let chunks = BN / 8;
        let mut chunk = tid;
        while chunk < BM * chunks {
            let (row, c8) = (chunk / chunks, chunk % chunks);
            let m = bm0 + row;
            let n0 = bn0 + c8 * 8;
            if m < m_total && n0 < c_out {
                let (img, rem) = (m / pixels, m % pixels);
                let at = dst_z + img * g.dst_img as usize + rem * g.dst_pix as usize + n0;
                // SAFETY: the chunk is 16 bytes at a 16-byte offset of the staging area.
                let staged = unsafe { a_tiles.add(row * row_halves + c8 * 8) };
                if wide_ok && n0 + 8 <= c_out {
                    // SAFETY: `at` is a multiple of 8 on a 16-byte base, so the address is 16-byte
                    // aligned; the eight channels are this thread's own, inside the output view the
                    // launcher sized for `batch * oh * ow` pixels of `c_out` channels per group.
                    unsafe {
                        *dst.add(at).cast::<U16x8>() = *staged.cast::<U16x8>();
                    }
                } else {
                    let mut e = 0;
                    while e < 8 && n0 + e < c_out {
                        // SAFETY: as above, one channel at a time, inside `c_out`.
                        unsafe { *dst.add(at + e) = *staged.add(e) };
                        e += 1;
                    }
                }
            }
            chunk += threads;
        }
    }

    /// Queues the `cp.async` copies of K step `ks` into its stage of both tiles.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        clippy::cast_possible_wrap,
        reason = "state carried between steps is passed by reference so the loop body stays one place"
    )]
    fn load_stage<const BM: usize, const BN: usize, const ASLOTS: usize, const STAGES: usize>(
        x: &[u16],
        wt: &[u16],
        a_tiles: *mut u16,
        b_tiles: *mut u16,
        ks: usize,
        (tid, threads, bn0, w_z): (usize, usize, usize, usize),
        (y_base, x_base, img_off, row_ok): (
            &[i32; ASLOTS],
            &[i32; ASLOTS],
            &[usize; ASLOTS],
            &[bool; ASLOTS],
        ),
        (a_ci, a_ky, a_kx, a_kg): (&mut usize, &mut usize, &mut usize, &mut usize),
        g: &Geometry,
        k_total: usize,
    ) {
        let stage = ks % STAGES;
        let (k, wc, c_in) = (g.k as usize, g.wc as usize, g.c_in as usize);
        let (h, w) = (g.h as usize, g.w as usize);
        let seg_a = tid & 3;
        let mut i = 0;
        while i < ASLOTS {
            let slot = tid + i * threads;
            if slot < BM * 4 {
                let row = slot >> 2;
                let iy = y_base[i] + *a_ky as i32;
                let ix = x_base[i] + *a_kx as i32;
                let ok = row_ok[i]
                    && iy >= 0
                    && (iy as u32) < h as u32
                    && ix >= 0
                    && (ix as u32) < w as u32
                    && *a_kg < k_total
                    && *a_ci < c_in;
                // SAFETY: the destination is a 16-byte segment of this stage's A tile; a copy of
                // size 0 reads nothing, so an invalid slot may point anywhere in `x`.
                unsafe {
                    let dst = a_tiles.add(stage * BM * BK + swz(row, seg_a)).cast::<u32>();
                    if ok {
                        let at = img_off[i]
                            + (iy as usize * w + ix as usize) * g.src_pix as usize
                            + *a_ci;
                        cp_async_cg_zfill_16(dst, x.as_ptr().add(at).cast::<u8>(), 16);
                    } else {
                        cp_async_cg_zfill_16(dst, x.as_ptr().cast::<u8>(), 0);
                    }
                }
            }
            i += 1;
        }
        // B: BN rows of four segments.
        let mut slot = tid;
        while slot < BN * 4 {
            let (row, seg) = (slot >> 2, slot & 3);
            let n = bn0 + row;
            let kg = ks * BK + seg * 8;
            let ok = n < g.c_out as usize && kg < k_total;
            // SAFETY: as for A, in the B tile.
            unsafe {
                let dst = b_tiles.add(stage * BN * BK + swz(row, seg)).cast::<u32>();
                if ok {
                    let at = w_z + n * g.w_stride as usize + kg;
                    cp_async_cg_zfill_16(dst, wt.as_ptr().add(at).cast::<u8>(), 16);
                } else {
                    cp_async_cg_zfill_16(dst, wt.as_ptr().cast::<u8>(), 0);
                }
            }
            slot += threads;
        }
        // Advance this thread's A coordinates to the next K step.
        *a_kg += BK;
        *a_ci += BK;
        while *a_ci >= wc {
            *a_ci -= wc;
            *a_kx += 1;
            if *a_kx == k {
                *a_kx = 0;
                *a_ky += 1;
            }
        }
    }
}

/// One block-tile entry of the convolution. The first argument is the entry's name (`cargo xtask
/// kernels check` reads it from the invocation lines below, see `kernels/README.md`), then the
/// tile `BM`, `BN`, the warp grid `WARPS_M`, `WARPS_N`, the mma tiles per warp `MI`, `NI`, the
/// 16-byte A slots per thread and the `cp.async` stages (`Tile::stages` of the launcher).
macro_rules! tile_entry {
    ($name:ident, $bm:literal, $bn:literal, $wm:literal, $wn:literal, $mi:literal, $ni:literal, $slots:literal, $stages:literal) => {
        /// One block tile of the convolution: the entry's name says which.
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            x: &[u16],
            wt: &[u16],
            bias: &[f32],
            slope: &[f32],
            res: &[u16],
            mut y: DisjointSlice<u16>,
            batch: u32,
            h: u32,
            w: u32,
            c_in: u32,
            wc: u32,
            oh: u32,
            ow: u32,
            c_out: u32,
            k: u32,
            stride: u32,
            pad: u32,
            src_pix: u32,
            src_img: u32,
            src_z: u32,
            w_stride: u32,
            w_z: u32,
            dst_pix: u32,
            dst_img: u32,
            dst_z: u32,
            res_pix: u32,
            res_img: u32,
            act: u32,
            has_res: u32,
            alpha: f32,
        ) {
            let g = Geometry {
                batch,
                h,
                w,
                c_in,
                wc,
                oh,
                ow,
                c_out,
                k,
                stride,
                pad,
                src_pix,
                src_img,
                src_z,
                w_stride,
                w_z,
                dst_pix,
                dst_img,
                dst_z,
                res_pix,
                res_img,
                act,
                has_res,
                alpha,
            };
            #[cfg(feature = "tier-sm80")]
            body::run::<$bm, $bn, $wm, $wn, $mi, $ni, $slots, $stages>(
                x,
                wt,
                (bias, slope),
                res,
                &mut y,
                g,
            );
            #[cfg(not(feature = "tier-sm80"))]
            {
                let _ = (x, wt, bias, slope, res, &mut y, g);
                cuda_device::debug::trap();
            }
        }
    };
}

tile_entry!(convmma_f16_t64x128, 64, 128, 2, 4, 2, 4, 1, 3);
tile_entry!(convmma_f16_t64x64w8, 64, 64, 2, 4, 2, 2, 1, 3);
tile_entry!(convmma_f16_t64x64w4, 64, 64, 2, 2, 2, 4, 2, 3);
tile_entry!(convmma_f16_t64x32, 64, 32, 2, 2, 2, 2, 2, 3);
tile_entry!(convmma_f16_t32x32, 32, 32, 2, 2, 1, 2, 1, 3);
// Plan 12 K1: 128-row tiles for a batch whose rows fill the card (`gpu_nn::net::tune::choose`).
// The warp tile is at most 64 x 64 (`MI = 4`, `NI = 8`: 128 accumulators), the largest that keeps
// the accumulators in registers (`04_kernel_lessons.md`: shrink a spilling warp tile).
tile_entry!(convmma_f16_t128x128, 128, 128, 2, 2, 4, 8, 4, 4);
tile_entry!(convmma_f16_t128x64, 128, 64, 2, 2, 4, 4, 4, 4);
tile_entry!(convmma_f16_t128x256, 128, 256, 2, 4, 4, 8, 2, 4);

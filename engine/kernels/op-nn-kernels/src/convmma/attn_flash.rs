// SPDX-License-Identifier: Apache-2.0
//! K7 arm B: the position-sensitive attention of `Attention` (`C2PSA`, the `attn` form of
//! `C3k2`) fused flash-style on tensor cores, for the YOLO11 and YOLO26 shape (key dimension
//! 32, value dimension 64 per head).
//!
//! The structure is the sibling transcription engine's `nattn_flash_lens_h64` (Apache-2.0,
//! `engine/kernels/ot-nn-kernels/src/nattn/flash.rs`, release/v0.8.0 commit `748d2d78e`: the
//! fragment layouts of `mma.m16n8k16`, the online softmax over 64-key tiles, double-buffered
//! `cp.async` staging) with three changes the detector needs: the query/key width (32) differs
//! from the value width (64); the input is the fused `qkv` map read through a pixel and image
//! stride (a head's channels are `q` 32, `k` 32, `v` 64); and the value channels are copied to
//! `v_out` in head-major order, as `yolo_attn_f32` does, because the module's positional
//! encoding is a depthwise convolution over them.
//!
//! FP32 scores from `mma` (scaled by `scale = key_dim^-0.5`), an online softmax in FP32 with
//! `exp`, probabilities rounded to FP16 for `P V`, the output divided by the row sum and rounded
//! once. Grid `(ceil(n / 64), heads, batch)`, [`ATTN_WARPS`] x 32 threads, dynamic shared memory
//! [`attn_shared_bytes`]. Tokens past `n` are zeros in the staged tiles and `-inf` scores.

use cuda_device::{DisjointSlice, kernel};

/// Query and key channels per head the kernel is built for.
pub const ATTN_KEY_DIM: usize = 32;
/// Value channels per head the kernel is built for.
pub const ATTN_HEAD_DIM: usize = 64;
/// Keys per tile of the online softmax.
pub const ATTN_KEY_TILE: usize = 64;
/// Warps per block; a block owns `16 * ATTN_WARPS` query rows of one head.
pub const ATTN_WARPS: usize = 4;

/// Dynamic shared memory of a block, in bytes: the query rows, then double-buffered key and
/// value tiles, rows padded by 8 halves (16-byte aligned, eight `ldmatrix` rows in distinct banks).
pub const fn attn_shared_bytes() -> usize {
    let q = 16 * ATTN_WARPS * (ATTN_KEY_DIM + 8);
    let k = 2 * ATTN_KEY_TILE * (ATTN_KEY_DIM + 8);
    let v = 2 * ATTN_KEY_TILE * (ATTN_HEAD_DIM + 8);
    (q + k + v) * 2
}

#[cfg(feature = "tier-sm80")]
mod body {
    use cuda_device::async_copy::{
        cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group,
    };
    use cuda_device::convert::cvt_f16x2_f32;
    use cuda_device::wmma::{ldmatrix_x4, ldmatrix_x4_trans, mma_m16n8k16_f32_f16};
    use cuda_device::{DisjointSlice, DynamicSharedArray, device, thread, warp};

    use super::{ATTN_HEAD_DIM as VD, ATTN_KEY_DIM as KD, ATTN_KEY_TILE as TILE, ATTN_WARPS};
    use crate::common::f16_of;

    /// The launch ABI of the entry, in one place.
    #[derive(Clone, Copy)]
    pub(super) struct Args {
        pub n: usize,
        pub scale: f32,
        pub qkv_pix: usize,
        pub qkv_img: usize,
        pub ctx_pix: usize,
        pub ctx_img: usize,
        pub v_pix: usize,
        pub v_img: usize,
    }

    /// Queues 16-byte `cp.async` copies of `rows` rows of `$width` halves into a staged tile of
    /// row stride `$width + 8`: tile row `r` takes `src[(first + r) * pix ..]` when
    /// `first + r < limit`, zeros otherwise. A macro because cuda-oxide types the shared pointer
    /// in the shared address space, which a function parameter does not accept.
    macro_rules! stage_tile {
        ($width:expr, $dst:expr, $src:expr, $pix:expr, $first:expr, $rows:expr, $limit:expr) => {{
            let (width, dst, src, pix): (usize, *mut u16, *const u16, usize) =
                ($width, $dst, $src, $pix);
            let (first, rows, limit): (usize, usize, usize) = ($first, $rows, $limit);
            let threads = thread::blockDim_x() as usize;
            let mut chunk = thread::threadIdx_x() as usize;
            while chunk < rows * (width / 8) {
                let (r, part) = (chunk / (width / 8), chunk % (width / 8));
                let valid = first + r < limit;
                let source = if valid {
                    src.add((first + r) * pix + part * 8)
                } else {
                    src
                };
                cp_async_cg_zfill_16(
                    dst.add(r * (width + 8) + part * 8).cast::<u32>(),
                    source.cast::<u8>(),
                    if valid { 16 } else { 0 },
                );
                chunk += threads;
            }
        }};
    }

    #[device]
    #[expect(
        clippy::too_many_lines,
        reason = "one function because the shared pointer cannot cross a call"
    )]
    pub(super) fn run(
        qkv: &[u16],
        ctx: &mut DisjointSlice<u16>,
        v_out: &mut DisjointSlice<u16>,
        a: Args,
    ) {
        let (q_row, k_row, v_row) = (KD + 8, KD + 8, VD + 8);
        let tid = thread::threadIdx_x() as usize;
        let block_rows = 16 * ATTN_WARPS;
        let q0 = thread::blockIdx_x() as usize * block_rows;
        let (head, g) = (thread::blockIdx_y() as usize, thread::blockIdx_z() as usize);
        let (w, lane) = (tid / 32, tid % 32);
        let (gr, tq) = (lane / 4, lane % 4);
        let span = 2 * KD + VD;
        let n = a.n;
        // SAFETY: the launcher checks `qkv` holds `batch` images of `n` tokens and `head` is
        // below the head count.
        let base = unsafe { qkv.as_ptr().add(g * a.qkv_img + head * span) };

        // The value channels in head-major order, for this block's own tokens.
        let mut i = tid;
        while i < block_rows * VD {
            let (token, c) = (q0 + i / VD, i % VD);
            if token < n {
                // SAFETY: a value channel of a token this block owns; the launcher checks the
                // source holds it and `v_out` holds `batch * n` tokens of `heads * VD` channels.
                unsafe {
                    *v_out
                        .as_mut_ptr()
                        .add(g * a.v_img + token * a.v_pix + head * VD + c) =
                        *base.add(token * a.qkv_pix + 2 * KD + c);
                }
            }
            i += 32 * ATTN_WARPS;
        }

        let q_tile: *mut u16 = DynamicSharedArray::<u16>::get();
        // SAFETY: the launcher sizes dynamic shared memory with `attn_shared_bytes()`: the query
        // rows, then keys [2][TILE], then values [2][TILE].
        let k_tiles = unsafe { q_tile.add(block_rows * q_row) };
        // SAFETY: as above.
        let v_tiles = unsafe { k_tiles.add(2 * TILE * k_row) };
        let tiles = n.div_ceil(TILE);

        // SAFETY: the rows staged are inside `qkv` (tokens below `n`); every address is 16-byte
        // aligned (the launcher checks the strides and the head span are multiples of 8 halves).
        unsafe {
            stage_tile!(KD, q_tile, base, a.qkv_pix, q0, block_rows, n);
            stage_tile!(KD, k_tiles, base.add(KD), a.qkv_pix, 0, TILE, n);
            stage_tile!(VD, v_tiles, base.add(2 * KD), a.qkv_pix, 0, TILE, n);
            cp_async_commit_group();
        }

        let mut qa = [[0u32; 4]; KD / 16];
        let mut o = [[0f32; 4]; VD / 8];
        let mut m = [f32::NEG_INFINITY; 2];
        let mut l = [0f32; 2];
        let mut kt = 0;
        while kt < tiles {
            let cur = kt % 2;
            // SAFETY: the next tile goes to the other buffer, which every warp finished reading
            // before the barrier that ended the previous iteration.
            unsafe {
                if kt + 1 < tiles {
                    let next = (kt + 1) * TILE;
                    let kn = k_tiles.add((1 - cur) * TILE * k_row);
                    let vn = v_tiles.add((1 - cur) * TILE * v_row);
                    stage_tile!(KD, kn, base.add(KD), a.qkv_pix, next, TILE, n);
                    stage_tile!(VD, vn, base.add(2 * KD), a.qkv_pix, next, TILE, n);
                }
                // Always commit, so "all but the newest group" is always this tile's group.
                cp_async_commit_group();
                cp_async_wait_group(1);
            }
            thread::sync_threads();
            // SAFETY: buffer `cur` of each double-buffered tile, inside dynamic shared memory.
            let keys = unsafe { k_tiles.add(cur * TILE * k_row) };
            // SAFETY: as above.
            let values = unsafe { v_tiles.add(cur * TILE * v_row) };
            if kt == 0 {
                let mut kk = 0;
                while kk < KD / 16 {
                    let at = (w * 16 + lane % 16) * q_row + kk * 16 + (lane / 16) * 8;
                    // SAFETY: a 16-byte row of this warp's staged queries, after the barrier.
                    qa[kk] = unsafe { ldmatrix_x4(q_tile.add(at).cast::<u32>()) };
                    kk += 1;
                }
            }

            // S = Q K^T for this warp's 16 rows and the tile's 64 keys: 8 tiles of 8 keys.
            let mut sc = [[0f32; 4]; TILE / 8];
            let mut kk = 0;
            while kk < KD / 16 {
                let mut np = 0;
                while np < TILE / 16 {
                    let r = np * 16 + lane % 8 + (lane / 16) * 8;
                    let c = kk * 16 + ((lane / 8) % 2) * 8;
                    // SAFETY: a row of the resident key tile; all lanes run the mma together.
                    unsafe {
                        let b = ldmatrix_x4(keys.add(r * k_row + c).cast::<u32>());
                        sc[2 * np] = mma_m16n8k16_f32_f16(sc[2 * np], qa[kk], [b[0], b[1]]);
                        sc[2 * np + 1] = mma_m16n8k16_f32_f16(sc[2 * np + 1], qa[kk], [b[2], b[3]]);
                    }
                    np += 1;
                }
                kk += 1;
            }

            // Online softmax. This lane holds rows gr (elements 0, 1) and gr + 8 (2, 3).
            let mut tmax = [f32::NEG_INFINITY; 2];
            let mut nt = 0;
            while nt < TILE / 8 {
                let mut e = 0;
                while e < 4 {
                    let key = kt * TILE + nt * 8 + 2 * tq + e % 2;
                    sc[nt][e] = if key < n {
                        sc[nt][e] * a.scale
                    } else {
                        f32::NEG_INFINITY
                    };
                    tmax[e / 2] = tmax[e / 2].max(sc[nt][e]);
                    e += 1;
                }
                nt += 1;
            }
            let mut corr = [0f32; 2];
            let mut r = 0;
            while r < 2 {
                tmax[r] = tmax[r].max(warp::shuffle_xor_f32(tmax[r], 1));
                tmax[r] = tmax[r].max(warp::shuffle_xor_f32(tmax[r], 2));
                let mn = m[r].max(tmax[r]);
                corr[r] = (m[r] - mn).exp();
                m[r] = mn;
                l[r] *= corr[r];
                r += 1;
            }
            let mut j = 0;
            while j < VD / 8 {
                o[j][0] *= corr[0];
                o[j][1] *= corr[0];
                o[j][2] *= corr[1];
                o[j][3] *= corr[1];
                j += 1;
            }
            let mut pa = [[0u32; 4]; TILE / 16];
            nt = 0;
            while nt < TILE / 8 {
                let p0 = (sc[nt][0] - m[0]).exp();
                let p1 = (sc[nt][1] - m[0]).exp();
                let p2 = (sc[nt][2] - m[1]).exp();
                let p3 = (sc[nt][3] - m[1]).exp();
                l[0] += p0 + p1;
                l[1] += p2 + p3;
                // The C layout of 8-key tiles 2kk and 2kk + 1 is the A layout of 16-key chunk kk.
                pa[nt / 2][(nt % 2) * 2] = cvt_f16x2_f32(p0, p1);
                pa[nt / 2][(nt % 2) * 2 + 1] = cvt_f16x2_f32(p2, p3);
                nt += 1;
            }

            // O += P V, the values read transposed.
            kk = 0;
            while kk < TILE / 16 {
                let mut dp = 0;
                while dp < VD / 16 {
                    let r = kk * 16 + lane % 8 + ((lane / 8) % 2) * 8;
                    let c = dp * 16 + (lane / 16) * 8;
                    // SAFETY: a row of the resident value tile; all lanes run the mma together.
                    unsafe {
                        let b = ldmatrix_x4_trans(values.add(r * v_row + c).cast::<u32>());
                        o[2 * dp] = mma_m16n8k16_f32_f16(o[2 * dp], pa[kk], [b[0], b[1]]);
                        o[2 * dp + 1] = mma_m16n8k16_f32_f16(o[2 * dp + 1], pa[kk], [b[2], b[3]]);
                    }
                    dp += 1;
                }
                kk += 1;
            }
            // Every warp is done with this tile before the next iteration refills the other
            // buffer and, one iteration later, this one.
            thread::sync_threads();
            kt += 1;
        }

        let mut r = 0;
        while r < 2 {
            l[r] += warp::shuffle_xor_f32(l[r], 1);
            l[r] += warp::shuffle_xor_f32(l[r], 2);
            let row = q0 + w * 16 + gr + r * 8;
            if row < n {
                let mut j = 0;
                while j < VD / 8 {
                    let col = head * VD + j * 8 + 2 * tq;
                    let at = g * a.ctx_img + row * a.ctx_pix + col;
                    // SAFETY: this lane's two columns of a row this block owns; the launcher
                    // checks `ctx` holds `batch * n` tokens of at least `heads * VD` channels.
                    unsafe {
                        let out = ctx.as_mut_ptr().add(at);
                        *out = f16_of(o[j][2 * r] / l[r]);
                        *out.add(1) = f16_of(o[j][2 * r + 1] / l[r]);
                    }
                    j += 1;
                }
            }
            r += 1;
        }
    }
}

/// Fused attention over `n` tokens of the fused `qkv` map (FP16), context into `ctx` and the
/// value channels in head-major order into `v_out`.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn convmma_attn_f16(
    qkv: &[u16],
    mut ctx: DisjointSlice<u16>,
    mut v_out: DisjointSlice<u16>,
    n: u32,
    scale: f32,
    qkv_pix: u32,
    qkv_img: u32,
    ctx_pix: u32,
    ctx_img: u32,
    v_pix: u32,
    v_img: u32,
) {
    #[cfg(feature = "tier-sm80")]
    body::run(
        qkv,
        &mut ctx,
        &mut v_out,
        body::Args {
            n: n as usize,
            scale,
            qkv_pix: qkv_pix as usize,
            qkv_img: qkv_img as usize,
            ctx_pix: ctx_pix as usize,
            ctx_img: ctx_img as usize,
            v_pix: v_pix as usize,
            v_img: v_img as usize,
        },
    );
    #[cfg(not(feature = "tier-sm80"))]
    {
        let _ = (
            qkv, &mut ctx, &mut v_out, n, scale, qkv_pix, qkv_img, ctx_pix, ctx_img, v_pix, v_img,
        );
        cuda_device::debug::trap();
    }
}

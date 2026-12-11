// SPDX-License-Identifier: Apache-2.0
//! Scaled dot-product attention on tensor cores for head widths 64 and 32.
//!
//! The algorithm is FlashAttention-2's forward pass (Dao, "FlashAttention-2: Faster Attention with
//! Better Parallelism and Work Partitioning", 2023, Algorithm 1; the paper's online softmax with the
//! unnormalised output rescaled per key tile and divided by the row sum once at the end), with the
//! structure of the sibling transcription engine's `nattn_flash_lens_h64` (Apache-2.0,
//! `engine/kernels/ot-nn-kernels/src/nattn/flash.rs`, `integration/dec-next` commit `616b934b3`: the
//! fragment layouts of `mma.m16n8k16.row.col`, PTX ISA "Matrix Fragments for mma.m16n8k16", 64-key
//! tiles double-buffered through `cp.async`, probabilities rounded to FP16 as the `A` operand of
//! `P V`) and of this repository's `convmma_attn_f16`. Differences, on purpose: queries, keys and
//! values are three strided views (the heads of a fused `qkv` buffer, or of a query buffer apart
//! from a key and value buffer: the pooling head), the query count and the key count are separate
//! (`lq` and `lk`), the output is a strided view, and the score scale is a parameter.
//!
//! `S = scale * Q K^T` is accumulated in FP32 by `mma`; the running maximum, the running sum and
//! the output accumulators are FP32; `exp` is the FP32 one; the row sum adds the FP32 probabilities
//! while `P V` takes them rounded to FP16 (what FlashAttention-2 does). A query row past `lq` is a
//! zero row that no thread stores; a key past `lk` is `-inf`. Grid `(ceil(lq / (16 * FLASH_WARPS)),
//! heads, batch)`, `32 * FLASH_WARPS` threads, dynamic shared memory [`super::shared_bytes`].

use cuda_device::{DisjointSlice, kernel};

#[cfg(feature = "tier-sm80")]
mod body {
    use cuda_device::async_copy::{
        cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group,
    };
    use cuda_device::convert::cvt_f16x2_f32;
    use cuda_device::wmma::{ldmatrix_x4, ldmatrix_x4_trans, mma_m16n8k16_f32_f16};
    use cuda_device::{DisjointSlice, DynamicSharedArray, device, thread, warp};

    use crate::common::{f16_of, stage_tile};
    use crate::vit16::{FLASH_WARPS, KEY_TILE as TILE};

    /// The launch ABI of the entries, in one place.
    #[derive(Clone, Copy)]
    pub(super) struct Args {
        pub lq: usize,
        pub lk: usize,
        pub scale: f32,
        pub q_pix: usize,
        pub q_img: usize,
        pub kv_pix: usize,
        pub kv_img: usize,
        pub o_pix: usize,
        pub o_img: usize,
    }

    /// Runs `$body` once for each literal index with `$i` a constant of that value. Every fragment
    /// array below is then indexed by constants, so it lives in registers: cuda-oxide keeps an array
    /// that a loop variable indexes in local memory (the first build of this area had a 144 and a
    /// 208 byte stack frame per thread).
    macro_rules! unroll {
        ($i:ident in [$($n:literal),*] $body:block) => {
            $({
                const $i: usize = $n;
                $body
            })*
        };
    }

    /// The body at head width `$hd` (a multiple of 16, at most 64), named `$name`: block
    /// `(query tile, head, image)`. A macro and not a generic function: cuda-oxide takes the
    /// `#[device]` functions of this crate as plain items, and the fragment arrays below are sized
    /// for width 64 with every loop bounded by the width.
    macro_rules! flash_body {
        ($name:ident, $hd:expr) => {
            #[device]
            #[expect(
                clippy::too_many_lines,
                reason = "one function because the shared pointer cannot cross a call"
            )]
            pub(super) fn $name(
                (q, k, v): (&[u16], &[u16], &[u16]),
                out: &mut DisjointSlice<u16>,
                a: Args,
            ) {
                const HD: usize = $hd;
                let tile_row = HD + 8;
                let tid = thread::threadIdx_x() as usize;
                let block_rows = 16 * FLASH_WARPS;
                let q0 = thread::blockIdx_x() as usize * block_rows;
                let (head, g) = (thread::blockIdx_y() as usize, thread::blockIdx_z() as usize);
                let (w, lane) = (tid / 32, tid % 32);
                let (gr, tq) = (lane / 4, lane % 4);
                let (lq, lk) = (a.lq, a.lk);
                // SAFETY: the launcher checks each view holds `batch` images of its tokens and
                // `head` is below the head count; every address is 16-byte aligned (it checks the
                // views start on 16 bytes and the strides are multiples of 8 halves).
                let (q_base, k_base, v_base) = unsafe {
                    (
                        q.as_ptr().add(g * a.q_img + head * HD),
                        k.as_ptr().add(g * a.kv_img + head * HD),
                        v.as_ptr().add(g * a.kv_img + head * HD),
                    )
                };

                let q_tile: *mut u16 = DynamicSharedArray::<u16>::get();
                // SAFETY: the launcher sizes dynamic shared memory with `shared_bytes(HD)`: the
                // query rows, then keys [2][TILE], then values [2][TILE].
                let k_tiles = unsafe { q_tile.add(block_rows * tile_row) };
                // SAFETY: as above.
                let v_tiles = unsafe { k_tiles.add(2 * TILE * tile_row) };
                let tiles = lk.div_ceil(TILE);

                // SAFETY: the rows staged are inside the views (queries below `lq`, keys and
                // values below `lk`).
                unsafe {
                    stage_tile!(HD, q_tile, q_base, a.q_pix, q0, block_rows, lq);
                    stage_tile!(HD, k_tiles, k_base, a.kv_pix, 0, TILE, lk);
                    stage_tile!(HD, v_tiles, v_base, a.kv_pix, 0, TILE, lk);
                    cp_async_commit_group();
                }

                let mut qa = [[0u32; 4]; 4];
                let mut o = [[0f32; 4]; 8];
                let mut m = [f32::NEG_INFINITY; 2];
                let mut l = [0f32; 2];
                let mut kt = 0;
                while kt < tiles {
                    let cur = kt % 2;
                    // SAFETY: the next tile goes to the other buffer, which every warp finished
                    // reading before the barrier that ended the previous iteration.
                    unsafe {
                        if kt + 1 < tiles {
                            let next = (kt + 1) * TILE;
                            let kn = k_tiles.add((1 - cur) * TILE * tile_row);
                            let vn = v_tiles.add((1 - cur) * TILE * tile_row);
                            stage_tile!(HD, kn, k_base, a.kv_pix, next, TILE, lk);
                            stage_tile!(HD, vn, v_base, a.kv_pix, next, TILE, lk);
                        }
                        // Always commit, so "all but the newest group" is always this tile's.
                        cp_async_commit_group();
                        cp_async_wait_group(1);
                    }
                    thread::sync_threads();
                    // SAFETY: buffer `cur` of each double-buffered tile, inside dynamic shared
                    // memory.
                    let keys = unsafe { k_tiles.add(cur * TILE * tile_row) };
                    // SAFETY: as above.
                    let values = unsafe { v_tiles.add(cur * TILE * tile_row) };
                    if kt == 0 {
                        unroll!(KK in [0, 1, 2, 3] {
                            if KK < HD / 16 {
                                let at = (w * 16 + lane % 16) * tile_row + KK * 16 + (lane / 16) * 8;
                                // SAFETY: a 16-byte row of this warp's staged queries, after the
                                // barrier.
                                qa[KK] = unsafe { ldmatrix_x4(q_tile.add(at).cast::<u32>()) };
                            }
                        });
                    }

                    // S = Q K^T for this warp's 16 rows and the tile's 64 keys: 8 tiles of 8 keys.
                    let mut sc = [[0f32; 4]; TILE / 8];
                    unroll!(KK in [0, 1, 2, 3] {
                        if KK < HD / 16 {
                            unroll!(NP in [0, 1, 2, 3] {
                                let r = NP * 16 + lane % 8 + (lane / 16) * 8;
                                let c = KK * 16 + ((lane / 8) % 2) * 8;
                                // SAFETY: a row of the resident key tile; all lanes run the mma
                                // together.
                                unsafe {
                                    let b = ldmatrix_x4(keys.add(r * tile_row + c).cast::<u32>());
                                    sc[2 * NP] =
                                        mma_m16n8k16_f32_f16(sc[2 * NP], qa[KK], [b[0], b[1]]);
                                    sc[2 * NP + 1] =
                                        mma_m16n8k16_f32_f16(sc[2 * NP + 1], qa[KK], [b[2], b[3]]);
                                }
                            });
                        }
                    });

                    // Online softmax. This lane holds rows gr (elements 0, 1) and gr + 8 (2, 3).
                    let mut tmax = [f32::NEG_INFINITY; 2];
                    unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] {
                        unroll!(E in [0, 1, 2, 3] {
                            let key = kt * TILE + NT * 8 + 2 * tq + E % 2;
                            sc[NT][E] = if key < lk {
                                sc[NT][E] * a.scale
                            } else {
                                f32::NEG_INFINITY
                            };
                            tmax[E / 2] = tmax[E / 2].max(sc[NT][E]);
                        });
                    });
                    let mut corr = [0f32; 2];
                    unroll!(R in [0, 1] {
                        tmax[R] = tmax[R].max(warp::shuffle_xor_f32(tmax[R], 1));
                        tmax[R] = tmax[R].max(warp::shuffle_xor_f32(tmax[R], 2));
                        let mn = m[R].max(tmax[R]);
                        corr[R] = (m[R] - mn).exp();
                        m[R] = mn;
                        l[R] *= corr[R];
                    });
                    unroll!(J in [0, 1, 2, 3, 4, 5, 6, 7] {
                        if J < HD / 8 {
                            o[J][0] *= corr[0];
                            o[J][1] *= corr[0];
                            o[J][2] *= corr[1];
                            o[J][3] *= corr[1];
                        }
                    });
                    let mut pa = [[0u32; 4]; TILE / 16];
                    unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] {
                        let p0 = (sc[NT][0] - m[0]).exp();
                        let p1 = (sc[NT][1] - m[0]).exp();
                        let p2 = (sc[NT][2] - m[1]).exp();
                        let p3 = (sc[NT][3] - m[1]).exp();
                        l[0] += p0 + p1;
                        l[1] += p2 + p3;
                        // The C layout of 8-key tiles 2kk and 2kk + 1 is the A layout of 16-key
                        // chunk kk.
                        pa[NT / 2][(NT % 2) * 2] = cvt_f16x2_f32(p0, p1);
                        pa[NT / 2][(NT % 2) * 2 + 1] = cvt_f16x2_f32(p2, p3);
                    });

                    // O += P V, the values read transposed.
                    unroll!(KK in [0, 1, 2, 3] {
                        unroll!(DP in [0, 1, 2, 3] {
                            if DP < HD / 16 {
                                let r = KK * 16 + lane % 8 + ((lane / 8) % 2) * 8;
                                let c = DP * 16 + (lane / 16) * 8;
                                // SAFETY: a row of the resident value tile; all lanes run the mma
                                // together.
                                unsafe {
                                    let b =
                                        ldmatrix_x4_trans(values.add(r * tile_row + c).cast::<u32>());
                                    o[2 * DP] = mma_m16n8k16_f32_f16(o[2 * DP], pa[KK], [b[0], b[1]]);
                                    o[2 * DP + 1] =
                                        mma_m16n8k16_f32_f16(o[2 * DP + 1], pa[KK], [b[2], b[3]]);
                                }
                            }
                        });
                    });
                    // Every warp is done with this tile before the next iteration refills the other
                    // buffer and, one iteration later, this one.
                    thread::sync_threads();
                    kt += 1;
                }

                unroll!(R in [0, 1] {
                    l[R] += warp::shuffle_xor_f32(l[R], 1);
                    l[R] += warp::shuffle_xor_f32(l[R], 2);
                    let row = q0 + w * 16 + gr + R * 8;
                    if row < lq {
                        unroll!(J in [0, 1, 2, 3, 4, 5, 6, 7] {
                            if J < HD / 8 {
                                let col = head * HD + J * 8 + 2 * tq;
                                let at = g * a.o_img + row * a.o_pix + col;
                                // SAFETY: this lane's two columns of a row this block owns; the
                                // launcher checks `out` holds `batch` images of `lq` rows.
                                unsafe {
                                    let dst = out.as_mut_ptr().add(at);
                                    *dst = f16_of(o[J][2 * R] / l[R]);
                                    *dst.add(1) = f16_of(o[J][2 * R + 1] / l[R]);
                                }
                            }
                        });
                    }
                });
            }
        };
    }

    flash_body!(run_h64, 64);
    flash_body!(run_h32, 32);
}

// Defines the kernel entry `$name` over the body `$run` (one per head width): the launch ABI in one
// place, the body only on the sm_80 tier and a trap below it.
macro_rules! flash_entry {
    ($name:ident, $run:ident) => {
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            q: &[u16],
            k: &[u16],
            v: &[u16],
            mut out: DisjointSlice<u16>,
            lq: u32,
            lk: u32,
            scale: f32,
            q_pix: u32,
            q_img: u32,
            kv_pix: u32,
            kv_img: u32,
            o_pix: u32,
            o_img: u32,
        ) {
            #[cfg(feature = "tier-sm80")]
            body::$run(
                (q, k, v),
                &mut out,
                body::Args {
                    lq: lq as usize,
                    lk: lk as usize,
                    scale,
                    q_pix: q_pix as usize,
                    q_img: q_img as usize,
                    kv_pix: kv_pix as usize,
                    kv_img: kv_img as usize,
                    o_pix: o_pix as usize,
                    o_img: o_img as usize,
                },
            );
            #[cfg(not(feature = "tier-sm80"))]
            {
                let _ = (
                    q, k, v, &mut out, lq, lk, scale, q_pix, q_img, kv_pix, kv_img, o_pix, o_img,
                );
                cuda_device::debug::trap();
            }
        }
    };
}

// Attention at head width 64. Queries `q` (`lq` tokens), keys `k` and values `v` (`lk` tokens, one
// layout) are views of `heads` heads of 64 channels: element `(image, token, channel)` is at
// `image * img + token * pix + channel`; `out` is written in the same way.
flash_entry!(vit16_attn_h64_f16, run_h64);

// Attention at head width 32; see `vit16_attn_h64_f16`.
flash_entry!(vit16_attn_h32_f16, run_h32);

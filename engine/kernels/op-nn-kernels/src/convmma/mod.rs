// SPDX-License-Identifier: AGPL-3.0-or-later
//! The tensor-core half-precision kernels of the detection family (card P2.3, kernels K1 and
//! K7): the implicit-GEMM convolution on `mma.sync.m16n8k16` and the fused attention.
//!
//! - [`conv_mma`]: `convmma_f16_t<BM>x<BN>[w<warps>]`, one entry per block tile (32 to 128 rows,
//!   32 to 256 channels), FP16 in and
//!   out, FP32 accumulate (yolo.cu's `ACC32` path), bias + SiLU + residual in the epilogue into
//!   strided NHWC views. 1x1 and 3x3 (any square kernel), stride 1 or 2 (any stride).
//! - [`attn_flash`]: `convmma_attn_f16`, the position-sensitive attention of `C2PSA` fused
//!   flash-style (arm B of K7).
//! - [`layers`]: the FP16 first layer, depthwise convolution, max pool, upsample and the two casts
//!   to and from the FP32 island of the heads, which the FP16 lowering needs around the convolution.
//! - [`se_gate`]: `convmma_se_gate_f16`, a squeeze-excite block's global pool and its two 1 x 1
//!   convolutions in one launch, the bytes of the three launches it replaces (plan 12 K2).
//! - [`vtrans`]: `convmma_vtrans_f16`, the value transpose arm A of K7 needs, so the
//!   attention's two products run on [`conv_mma`] through the stride trick.
//!
//! The kernels need `mma.sync` and `cp.async`, which cuda-oxide only emits for sm_80 and newer:
//! the sm_75 variant of this area traps and the host never loads it (`gpu_nn::kernels::convmma`
//! refuses a card below compute capability 8.0 with a typed error).
//!
//! Source: yolo.cu `engine/engine.cu` (MIT, https://github.com/Soju06/yolo.cu, API commit
//! `473b87da395e339ecaf31986c3aa779278e5b0f6`, read 8 Dec 2026): `k_conv_mma` (tile and warp
//! layout, the xor swizzle, the incremental im2col coordinates, the epilogue), `k_attn`
//! and the `ATTN` case of `runOp` (the stride trick); fragment layouts of the PTX ISA
//! `mma.m16n8k16`. The three-stage `cp.async.cg` pipeline is yolo.cu's; its measured
//! rejections (two-pass im2col for stride 2, 64x256 tiles, `cp.async.ca`, `cuda::pipeline`) are
//! not retried. Differences from yolo.cu, all on purpose: FP16 weights use the manifest layout
//! `[oc][ky][kx][wc]` (the input-channel stride `wc` is a multiple of 8) read through a row
//! stride; the epilogue stages the rounded tile in shared memory and a thread stores 16 bytes
//! of one pixel's channels where the output view's strides and base are 16-byte aligned, one `u16` per
//! element otherwise (the strided views are not promised to be aligned); a `z` grid axis with element strides makes the kernel a
//! batched GEMM (zero for a convolution); `alpha` scales the accumulator before the bias;
//! `1x1 stride 1` has no separate path (the general path is the same arithmetic).
//!
//! Host emulation of the arithmetic: `gpu_nn::reference::convmma`; launchers:
//! `gpu_nn::kernels::convmma`.

pub mod attn_flash;
pub mod conv_mma;
pub mod layers;
pub mod se_gate;
pub mod vtrans;

/// The `act` code of the convolution's per-channel `PReLU` epilogue (the codes 0 to 5 are
/// `common::activate`'s and `epilogue`'s); the slope operand is read only with this code.
pub const ACT_PRELU: u32 = 6;

/// `K` elements per pipeline stage: two `k16` slices.
pub const BK: usize = 32;

/// Dynamic shared memory of one block tile of the convolution, in bytes: `stages` stages of a
/// `bm x BK` A tile and a `bn x BK` B tile of FP16. The stage count is the tile entry's own
/// (`tile_entry!` in [`conv_mma`], `Tile::stages` on the host).
pub const fn tile_shared_bytes(bm: usize, bn: usize, stages: usize) -> usize {
    stages * (bm + bn) * BK * 2
}

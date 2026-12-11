// SPDX-License-Identifier: AGPL-3.0-or-later
//! The tensor-core attention of the FP16 vision transformers: PE-Core and the
//! MobileCLIP attention stages, whose heads are 64 and 32 wide.
//!
//! - [`flash`]: `vit16_attn_h64_f16` and `vit16_attn_h32_f16`, scaled dot-product attention fused
//!   flash-style on `mma.sync.m16n8k16`: FP16 queries, keys and values in strided views, FP32 scores
//!   and accumulators, an online softmax, one rounding of the output to FP16.
//!
//! The kernels need `mma.sync` and `cp.async`, which cuda-oxide only emits for sm_80 and newer: the
//! sm_75 variant of this area traps and the host never loads it (`gpu_nn::kernels::vit16` refuses
//! a card below compute capability 8.0 with a typed error). Heads of any other width (the pooling
//! head's 128, the plate reader's 56 and 28) stay on the scalar `attn_sdpa_f16`.

pub mod flash;

/// Keys per tile of the online softmax.
pub const KEY_TILE: usize = 64;
/// Warps per block; a block owns `16 * FLASH_WARPS` query rows of one head.
pub const FLASH_WARPS: usize = 4;

/// Dynamic shared memory of a block at head width `head_dim`, in bytes: its query rows and two
/// double-buffered key tiles and two value tiles, rows of `head_dim + 8` halves (16-byte aligned,
/// and the eight rows one `ldmatrix` reads fall in distinct banks). The host launch
/// (`gpu_nn::kernels::vit16::shared_bytes`) computes the same number.
pub const fn shared_bytes(head_dim: usize) -> usize {
    (16 * FLASH_WARPS + 4 * KEY_TILE) * (head_dim + 8) * 2
}

// SPDX-License-Identifier: AGPL-3.0-or-later
//! The vision transformer's token-side kernels (card P3.1, `vit_rs`):
//!
//! - [`rope`]: the 2-D rotary embedding of the queries and keys, half-split layout, in place;
//! - [`sdpa`]: scaled dot-product attention with an online softmax, FP32 or FP16 storage;
//! - [`rows`]: the class token and the absolute position embedding, as row tables added to or
//!   written into a token buffer.
//!
//! Every kernel works on row-major token buffers read through a view: element `(image, token,
//! channel)` is at `image * img + token * pix + channel`, the launcher having advanced the slice
//! to the view's first channel and row (`gpu_nn::shape::Layout`). Host references and
//! emulations: `gpu_nn::reference::attn`; launchers: `gpu_nn::kernels::attn`. Layer norm, the
//! exact-erf GELU and the final L2 normalisation are the `norm`, `gelu` and `elementwise` areas';
//! the products are cuBLASLt through cudakit's `MatmulPlan`.

pub mod rope;
pub mod rows;
pub mod sdpa;

/// Warps per block of [`sdpa`]; one warp owns one query row. The host launch
/// (`gpu_nn::kernels::attn::SDPA_WARPS`) and the host emulation assume it.
pub const SDPA_WARPS: usize = 4;

/// The widest head [`sdpa`] takes: four elements per lane. A head is 1 to this many channels;
/// a lane past the end of a head that is not a multiple of 32 holds one element fewer.
pub const MAX_HEAD_DIM: usize = 128;

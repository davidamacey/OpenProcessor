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

/// Warps per block of [`sdpa`]. The host launch (`gpu_nn::kernels::attn::SDPA_WARPS`) assumes it.
pub const SDPA_WARPS: usize = 8;

/// Query rows one warp of [`sdpa`] owns, so a block owns `SDPA_WARPS * SDPA_QUERIES` rows and
/// every staged key and value row serves all of them. The host launch
/// (`gpu_nn::kernels::attn::SDPA_QUERIES`) assumes it.
pub const SDPA_QUERIES: usize = 4;

/// Floats of each of the two staged tiles of [`sdpa`], keys then values in dynamic shared
/// memory: `SDPA_TILE_FLOATS / (32 * ceil(head_dim / 32))` rows of one head (64 rows of a
/// 64-wide head, 16 of a 128-wide one). The host launch sizes the dynamic shared memory from
/// it (`gpu_nn::kernels::attn::SDPA_TILE_FLOATS`).
pub const SDPA_TILE_FLOATS: usize = 4096;

/// The widest head [`sdpa`] takes: four elements per lane. A head is 1 to this many channels;
/// a lane past the end of a head that is not a multiple of 32 holds one element fewer.
pub const MAX_HEAD_DIM: usize = 128;

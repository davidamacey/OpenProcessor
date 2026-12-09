// SPDX-License-Identifier: AGPL-3.0-or-later
//! The CLIP family's own kernels (card P4.4, `vit_rs`: the MobileCLIP2-S2 image tower and the two
//! text towers), FP32 like the `conv` and `yolo` areas:
//!
//! - [`pixels`]: the per-channel product of a map with a vector (the excite of a squeeze-excite
//!   block; its squeeze and the head's pooling are the `yolo` area's global average pool);
//! - [`tokens`]: the gather of token embeddings from `i32` ids and the pooling of the row at the
//!   largest id (the end-of-text token) of every image.
//!
//! Every kernel reads and writes strided views of NHWC (`[image][pixel][channel]`) buffers the way
//! the `conv` kernels do: element `(image, pixel, channel)` is at `image * img + pixel * pix +
//! channel` once the launcher has advanced the slice to the view's first channel and row. One
//! thread per output element and a fixed order of every sum, so a result does not depend on the
//! batch. Host references and emulations: `gpu_nn::reference::clip`; launchers:
//! `gpu_nn::kernels::clip`.

pub mod pixels;
pub mod tokens;

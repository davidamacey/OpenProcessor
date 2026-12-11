// SPDX-License-Identifier: AGPL-3.0-or-later
//! The FP16 forms of three layers the convolutional families share, which no FP16 kernel of
//! another area covers (lane `v8-ocr-fp16`, the FP16 forms of PP-OCRv6's detector and recogniser;
//! MobileCLIP's squeeze-excite uses the pool and the gate product too):
//!
//! - [`window`]: the pooling window (maximum, or mean over the positions inside the map, with the
//!   end padding and the stride of an ONNX `MaxPool` or `AveragePool`; a 1 x 1 window is a strided
//!   pick);
//! - [`gpool`]: the global average pool of a map, one value per image and channel;
//! - [`scale`]: the per-channel product of a map with a gate, in place.
//!
//! Storage is FP16 (`u16` bits), arithmetic FP32, one rounding on each store, as every FP16
//! kernel of the engine; they use no `mma` and no `cp.async`, so every tier runs them. The views
//! are strided NHWC (`[image][pixel][channel]`): element `(n, p, ch)` is at `n * img + p * pix +
//! ch` once the launcher has advanced the slice to the view's first channel and row. The order of
//! every sum is fixed, so a result does not depend on the batch. Host emulations:
//! `gpu_nn::reference::ocr16`; launchers: `gpu_nn::kernels::ocr16`.

pub mod gpool;
pub mod scale;
pub mod window;

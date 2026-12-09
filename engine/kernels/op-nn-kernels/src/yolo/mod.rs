// SPDX-License-Identifier: AGPL-3.0-or-later
//! The detection family's own FP32 kernels (phase 2 of `docs/design/v080_rust/01_lane_cards.md`):
//!
//! - [`pool`]: the 5x5 max pool of SPPF (K5) and the nearest 2x upsample (K6);
//! - [`attn`]: position-sensitive attention of C2PSA and the C3k2 `attn` blocks (K7);
//! - [`avgpool`]: the global average pool of the classification head's tail (K13);
//! - [`dfl`]: the distribution-focal box decode of the YOLO11 head (K8);
//! - [`decode`]: the end-to-end head's candidate gather and box rows (K9; the two top-k selections
//!   are the `norm` area's `norm_topk_*` and `norm_argmax_*`);
//! - [`convt`]: the prototype head's 2x transposed convolution (`Proto.upsample`);
//! - [`rows_extra`]: the one-to-one rows with the mask coefficients or keypoints of the same anchor;
//! - [`kpts`]: the pose heads' keypoint decode (K11);
//! - [`masks`]: instance masks from coefficients and prototypes, `process_mask` of Ultralytics (K11);
//! - [`nms`]: the YOLO11 head's axis-aligned NMS as `NMSModel` serves it (K10): box decode of every
//!   anchor, greedy suppression (one block per image) and the kept rows with their extras.
//!
//! Every kernel works on FP32 NHWC views as the `conv` area does: pixel `(y, x)` of image `n` at
//! element `n * img + (y * width + x) * pix`, the launcher having advanced the slice to the
//! view's first channel and row. Host references and emulations: `gpu_nn::reference::yolo`;
//! launchers: `gpu_nn::kernels::yolo`.

pub mod attn;
pub mod avgpool;
pub mod convt;
pub mod decode;
pub mod dfl;
pub mod kpts;
pub mod masks;
pub mod nms;
pub mod pool;
pub mod rows_extra;

/// Threads per block of [`attn::yolo_attn_f32`]; the host launch and the host emulation
/// (`gpu_nn::reference::emulate::ROW_THREADS` is the same number) assume it.
pub const ATTN_THREADS: usize = 256;

/// Threads per block of [`nms::yolo_nms_f32`]; the host launch assumes it (a multiple of 32 for the
/// block reductions).
pub const NMS_THREADS: usize = 256;

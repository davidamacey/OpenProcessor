// SPDX-License-Identifier: AGPL-3.0-or-later
//! Max pool 5x5 (stride 1, padding 2) and nearest-neighbour upsample by 2.
//!
//! Both are pure data movement and comparison, so they are bit-exact against any reference.
//! The pool pads with `-inf`, as `torch.nn.MaxPool2d` does, and keeps a NaN. Written from
//! PyTorch's semantics as one thread per output element over strided views; the tuned versions
//! of yolo.cu's `k_maxpool5` and `k_upsample2` (<https://github.com/Soju06/yolo.cu>, MIT) are the
//! card of the FP16 path (P2.3), not copied here.

use cuda_device::{DisjointSlice, kernel};

use crate::common::{maxpool5_entry, upsample2_entry};

maxpool5_entry!(yolo_maxpool5_f32, f32);
upsample2_entry!(yolo_upsample2_f32, f32);

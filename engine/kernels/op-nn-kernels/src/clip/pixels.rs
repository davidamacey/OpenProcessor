// SPDX-License-Identifier: AGPL-3.0-or-later
//! The per-channel product that applies a squeeze-excite gate to a feature map.
//!
//! A squeeze-excite block is the global average pool (`yolo_avgpool_f32`), two 1x1 convolutions on
//! the `[1][c]` result (the `conv` area, ReLU then sigmoid) and `clip_scale_f32`.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::scale_entry;

scale_entry!(clip_scale_f32, f32);

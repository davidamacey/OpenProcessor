// SPDX-License-Identifier: AGPL-3.0-or-later
//! The per-channel product of a map with a gate in FP16 (the excite of a squeeze-excite block):
//! `clip_scale_f32` of the `clip` area with FP16 storage.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::scale_entry;

scale_entry!(ocr16_scale_f16, u16);

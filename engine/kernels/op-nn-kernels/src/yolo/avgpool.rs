// SPDX-License-Identifier: AGPL-3.0-or-later
//! Global average pool (`nn.AdaptiveAvgPool2d(1)`), the pooling of the classification head's tail
//! (K13, Ultralytics 8.4.220 `nn/modules/head.py` `Classify.forward`: `Conv`, pool, flatten, `Linear`,
//! `softmax(1)`; the `Conv` is the conv area's, the `Linear` is cuBLASLt and the softmax the `norm`
//! area's).
//!
//! The pixels are summed in groups of `ACC_BLOCK * ACC_GROUP`, each group in blocks of `ACC_BLOCK`,
//! and the group sums are added in order into the total, which is divided once by the pixel count.
//! A block of [`AVGPOOL_THREADS`] threads owns [`AVGPOOL_CHANNELS`] channels of one image: its
//! [`AVGPOOL_ROWS`] rows of threads sum that many groups at once (neighbouring lanes read
//! neighbouring channels of one pixel, coalesced), park the group sums in shared memory, and the
//! first row adds them to the total in group order. A map of many groups is then summed by many
//! threads, where one thread per `(image, channel)` left a few hundred threads walking the whole
//! map; every output adds the same group sums in the same order, so its bits do not change.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::avgpool_entry;

avgpool_entry!(yolo_avgpool_f32, f32);

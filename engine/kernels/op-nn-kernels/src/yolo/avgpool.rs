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

use cuda_device::{DisjointSlice, SharedArray, kernel, thread};

/// Threads per block (eight warps); the launcher mirrors this value (`tests/kernel_abi.rs`).
pub const AVGPOOL_THREADS: usize = 256;
/// Channels one block covers, one per lane.
pub const AVGPOOL_CHANNELS: usize = 32;
/// Groups a block sums at once: one per row of [`AVGPOOL_CHANNELS`] threads.
const AVGPOOL_ROWS: usize = AVGPOOL_THREADS / AVGPOOL_CHANNELS;

/// Pixels summed in sequence into a block sum.
const ACC_BLOCK: usize = 16;

/// Block sums added in sequence into a group sum.
const ACC_GROUP: usize = 16;

/// `dst[n][0][c] = mean over the pixels of src[n][pixel][c]`.
///
/// Launch: blocks of [`AVGPOOL_THREADS`] over a grid of `ceil(c / AVGPOOL_CHANNELS)` by `batch`.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_avgpool_f32(
    src: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    pixels: u32,
    c: u32,
    src_pix: u32,
    src_img: u32,
    dst_img: u32,
) {
    static mut GROUPS: SharedArray<f32, AVGPOOL_THREADS> = SharedArray::UNINIT;
    // SAFETY: a raw pointer to this block's shared group sums, written and read behind barriers.
    let groups = unsafe { SharedArray::as_raw_mut_ptr(&raw mut GROUPS) };
    let tid = thread::threadIdx_x() as usize;
    let (lane, row) = (tid % AVGPOOL_CHANNELS, tid / AVGPOOL_CHANNELS);
    let ch = thread::blockIdx_x() as usize * AVGPOOL_CHANNELS + lane;
    let n = thread::blockIdx_y() as usize;
    let (pixels, c) = (pixels as usize, c as usize);
    let live = ch < c && n < batch as usize;
    let span = ACC_BLOCK * ACC_GROUP;
    let count = pixels.div_ceil(span);
    // `gpu_nn::reference::yolo::avgpool` is the host copy of this order.
    let mut sum = 0.0f32;
    let mut first = 0;
    while first < count {
        let g = first + row;
        let mut group = 0.0f32;
        if live && g < count {
            let mut p = g * span;
            let end = if p + span < pixels { p + span } else { pixels };
            while p < end {
                let stop = if p + ACC_BLOCK < end { p + ACC_BLOCK } else { end };
                let mut block = 0.0f32;
                while p < stop {
                    block += src[n * src_img as usize + p * src_pix as usize + ch];
                    p += 1;
                }
                group += block;
            }
        }
        // SAFETY: `tid < AVGPOOL_THREADS`, the array's length; one writer per slot.
        unsafe { *groups.add(tid) = group };
        thread::sync_threads();
        if row == 0 {
            let mut j = 0;
            while j < AVGPOOL_ROWS && first + j < count {
                // SAFETY: `j * AVGPOOL_CHANNELS + lane < AVGPOOL_THREADS`, written before the barrier.
                sum += unsafe { *groups.add(j * AVGPOOL_CHANNELS + lane) };
                j += 1;
            }
        }
        // The next round overwrites the group sums.
        thread::sync_threads();
        first += AVGPOOL_ROWS;
    }
    if row == 0 && live {
        // SAFETY: `ch < c` and `n < batch`: an output the launcher sized `dst` for, owned by this
        // thread alone (the first row of the one block of its channel and image).
        unsafe { *dst.as_mut_ptr().add(n * dst_img as usize + ch) = sum / pixels as f32 };
    }
}

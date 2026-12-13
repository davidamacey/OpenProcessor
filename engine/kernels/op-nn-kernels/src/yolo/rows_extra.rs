// SPDX-License-Identifier: AGPL-3.0-or-later
//! The one-to-one head's rows with the values a task carries beside the box (card P4.1: the mask
//! coefficients of `Segment`, the decoded keypoints of `Pose`), Ultralytics 8.4.220 `Detect.postprocess`:
//! `torch.cat([boxes, scores, conf, *(gather(e, idx) for e in extra)], dim=-1)`.
//!
//! The box, score and class columns come from [`super::decode::yolo_decode_rows_f32`]; this kernel
//! copies them into the answer's rows and appends the extras of the same anchor, found through the
//! same two selections. The answer row may be longer than `6 + e`: `out_stride` is its width, and the
//! columns past the extras belong to the mask words the mask kernel writes.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::NO_INDEX;

/// `out[n][r][0..6] = rows6[n][r]`, `out[n][r][6 + j] = extra[n][anchor][j]` with `anchor` the rank's
/// anchor (`sel1[sel2[r] / nc]`). One thread per `(image, rank, column)`, `batch * k * (6 + e)` threads.
/// A rank with no candidate ([`NO_INDEX`], a zero row in `rows6`) has zero extras.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_rows_extra_f32(
    rows6: &[f32],
    sel1: &[u32],
    sel2: &[u32],
    extra: &[f32],
    mut out: DisjointSlice<f32>,
    batch: u32,
    anchors: u32,
    nc: u32,
    k: u32,
    e: u32,
    out_stride: u32,
) {
    let i = thread::index_1d().get();
    let (k, e, nc, anchors) = (k as usize, e as usize, nc as usize, anchors as usize);
    let width = 6 + e;
    if i >= batch as usize * k * width {
        return;
    }
    let (col, rest) = (i % width, i / width);
    let (rank, image) = (rest % k, rest / k);
    let value = if col < 6 {
        rows6[(image * k + rank) * 6 + col]
    } else {
        let picked = sel2[2 * (image * k + rank)];
        if picked == NO_INDEX {
            0.0
        } else {
            let anchor = sel1[2 * (image * k + picked as usize / nc)] as usize;
            extra[(image * anchors + anchor) * e + col - 6]
        }
    };
    // SAFETY: `i` is below the `batch * k * (6 + e)` values the launcher sized `out` for (its rows are
    // `out_stride >= 6 + e` wide); this thread owns element `(image, rank, col)`.
    unsafe {
        *out.as_mut_ptr()
            .add((image * k + rank) * out_stride as usize + col) = value
    };
}

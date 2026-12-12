// SPDX-License-Identifier: AGPL-3.0-or-later
//! The oriented rows `[x, y, w, h, score, class, angle]`, boxes in input pixels, best score first.
//!
//! Two writers, one per head form; both are index lookups and copies, so bit-exact:
//! [`obb_rows_nms_f32`] after the top-k over the suppression's output (YOLO11's one-to-many head, the
//! NMS recipe) and [`obb_rows_topk_f32`] after the one-to-one head's two selections (YOLO26's
//! `OBB26`, `Detect.postprocess` with the angle gathered beside the box). A rank whose score is not
//! above zero (a suppressed or missing survivor) is a zero row, as `NMSModel` pads.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::NO_INDEX;

/// Writes `row` as row `i` of `out`.
#[inline(always)]
fn put(out: &mut DisjointSlice<f32>, i: usize, row: [f32; 7]) {
    let mut e = 0;
    while e < 7 {
        // SAFETY: row `i` is below the `batch * k` rows the launcher sized `out` for; the calling
        // thread owns its seven elements.
        unsafe { *out.as_mut_ptr().add(i * 7 + e) = row[e] };
        e += 1;
    }
}

/// One thread per `(image, rank)`; `sel` is the top-k's `(anchor, score bits)` pairs, `2 * k` words
/// per image; `boxes` `[image][anchor][5]`, `class` `[image][anchor]`, `out` `[image][k][7]`.
#[kernel]
pub fn obb_rows_nms_f32(
    boxes: &[f32],
    class: &[u32],
    sel: &[u32],
    mut out: DisjointSlice<f32>,
    batch: u32,
    anchors: u32,
    k: u32,
) {
    let i = thread::index_1d().get();
    let (anchors, k) = (anchors as usize, k as usize);
    if i >= batch as usize * k {
        return;
    }
    let image = i / k;
    let score = f32::from_bits(sel[2 * i + 1]);
    let mut row = [0.0f32; 7];
    if score > 0.0 {
        let at = image * anchors + sel[2 * i] as usize;
        row = [
            boxes[at * 5],
            boxes[at * 5 + 1],
            boxes[at * 5 + 2],
            boxes[at * 5 + 3],
            score,
            class[at] as f32,
            boxes[at * 5 + 4],
        ];
    }
    put(&mut out, i, row);
}

/// One thread per `(image, rank)`; `sel1` and `sel2` are the two selections' `(id, score bits)` pairs
/// (the second ranks the candidates `[k][nc]` of the first's anchors), `out` `[image][k][7]`. A rank
/// with no candidate ([`NO_INDEX`], which an overflowed FP16 pass can leave) is a zero row.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn obb_rows_topk_f32(
    boxes: &[f32],
    sel1: &[u32],
    sel2: &[u32],
    mut out: DisjointSlice<f32>,
    batch: u32,
    anchors: u32,
    nc: u32,
    k: u32,
) {
    let i = thread::index_1d().get();
    let (anchors, nc, k) = (anchors as usize, nc as usize, k as usize);
    if i >= batch as usize * k {
        return;
    }
    let image = i / k;
    let picked = sel2[2 * i];
    let mut row = [0.0f32; 7];
    if picked != NO_INDEX {
        let candidate = picked as usize;
        let anchor = sel1[2 * (image * k + candidate / nc)] as usize;
        let at = image * anchors + anchor;
        row = [
            boxes[at * 5],
            boxes[at * 5 + 1],
            boxes[at * 5 + 2],
            boxes[at * 5 + 3],
            f32::from_bits(sel2[2 * i + 1]),
            (candidate % nc) as f32,
            boxes[at * 5 + 4],
        ];
    }
    put(&mut out, i, row);
}

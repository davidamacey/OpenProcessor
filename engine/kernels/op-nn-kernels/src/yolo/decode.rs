// SPDX-License-Identifier: AGPL-3.0-or-later
//! The end-to-end (NMS-free) head's decode, after the two top-k selections of the `norm` area
//! (`Detect.postprocess` and `get_topk_index` of Ultralytics 8.4.220, `nn/modules/head.py`):
//!
//! 1. the per-anchor maximum class probability (`norm_argmax_f32` over rows of `nc`);
//! 2. the `k = min(300, anchors)` best anchors (`norm_topk_*`), best first, ties to the lower
//!    anchor;
//! 3. [`yolo_gather_scores_f32`]: those anchors' class probabilities as `[k * nc]` candidates;
//! 4. the `k` best candidates among them (`norm_topk_*`, ties to the lower candidate);
//! 5. [`yolo_decode_rows_f32`]: per output rank `j`, candidate `f`: anchor `sel1[f / nc]`, class
//!    `f % nc`, score the candidate's, and the box `(anchor point -+ distances) * stride`
//!    (`dist2bbox` with `xywh = False`, anchor points at cell centres `(x + 0.5, y + 0.5)`).
//!
//! The flat buffers are `cls` `[image][anchor][nc]` and `box` `[image][anchor][4]` with anchors
//! level by level, each in `y * width + x` order (the `view(bs, c, -1)` and `cat` of the module).
//! All arithmetic is one IEEE operation per step (`(a - d) * s`), so the rows are bit-exact
//! against the module in FP32.
//!
//! A selection can hold ranks with nothing to select ([`NO_INDEX`]: a NaN is never selected, so an
//! image whose FP16 pass overflowed can leave fewer than `k` scores). The gather then writes NaN
//! candidates, which the second selection skips in turn, and the decode writes a zero row for such a
//! rank, as the NMS head pads (`yolo_rows_nms_f32`). The host reruns that image in FP32.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::{NO_INDEX, cell};

/// `cand[i][r * nc + c] = cls[i][sel1[i][r]][c]`; one thread per candidate element, over
/// `batch * k * nc` threads. `sel1` is the first selection's `(id, score bits)` pairs, `2 * k`
/// words per image, the id first. A rank with no id ([`NO_INDEX`]) gathers NaN.
#[kernel]
pub fn yolo_gather_scores_f32(
    cls: &[f32],
    sel1: &[u32],
    mut cand: DisjointSlice<f32>,
    batch: u32,
    anchors: u32,
    nc: u32,
    k: u32,
) {
    let i = thread::index_1d().get();
    let (nc, k, anchors) = (nc as usize, k as usize, anchors as usize);
    if i >= batch as usize * k * nc {
        return;
    }
    let (c, rest) = (i % nc, i / nc);
    let (rank, image) = (rest % k, rest / k);
    let id = sel1[2 * (image * k + rank)];
    let value = if id == NO_INDEX {
        f32::NAN
    } else {
        cls[(image * anchors + id as usize) * nc + c]
    };
    // SAFETY: `i` is below the candidate count the launcher sized `cand` for; this thread owns it.
    unsafe { *cand.as_mut_ptr().add(i) = value };
}

/// One output row `[x1, y1, x2, y2, score, class]` per `(image, rank)`; one thread per row, over
/// `batch * k` threads. `sel1` and `sel2` are the two selections' `(id, score bits)` pairs; `out`
/// is `[image][k][6]`. A rank with no candidate ([`NO_INDEX`]) is a zero row.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_decode_rows_f32(
    boxes: &[f32],
    sel1: &[u32],
    sel2: &[u32],
    mut out: DisjointSlice<f32>,
    batch: u32,
    anchors: u32,
    nc: u32,
    k: u32,
    width0: u32,
    width1: u32,
    width2: u32,
    offset1: u32,
    offset2: u32,
    stride0: f32,
    stride1: f32,
    stride2: f32,
) {
    let i = thread::index_1d().get();
    let (nc, k, anchors) = (nc as usize, k as usize, anchors as usize);
    if i >= batch as usize * k {
        return;
    }
    let (rank, image) = (i % k, i / k);
    let picked = sel2[2 * (image * k + rank)];
    let mut row = [0.0f32; 6];
    if picked != NO_INDEX {
        let candidate = picked as usize;
        let score = f32::from_bits(sel2[2 * (image * k + rank) + 1]);
        let anchor = sel1[2 * (image * k + candidate / nc)] as usize;
        let widths = [width0 as usize, width1 as usize, width2 as usize];
        let offsets = [0, offset1 as usize, offset2 as usize];
        let (stride, x, y) = cell(anchor, widths, offsets, [stride0, stride1, stride2]);
        let (ax, ay) = (x as f32 + 0.5, y as f32 + 0.5);
        let b = (image * anchors + anchor) * 4;
        row = [
            (ax - boxes[b]) * stride,
            (ay - boxes[b + 1]) * stride,
            (ax + boxes[b + 2]) * stride,
            (ay + boxes[b + 3]) * stride,
            score,
            (candidate % nc) as f32,
        ];
    }
    let mut e = 0;
    while e < 6 {
        // SAFETY: row `i` is below the `batch * k` rows the launcher sized `out` for; this thread
        // owns its six elements.
        unsafe { *out.as_mut_ptr().add(i * 6 + e) = row[e] };
        e += 1;
    }
}

// SPDX-License-Identifier: AGPL-3.0-or-later
//! Axis-aligned NMS as the Ultralytics `NMSModel` export serves it (K10), the one-to-many head of
//! YOLO11 (`Detect`, `Segment`, `Pose`), Ultralytics 8.4.220 `engine/exporter.py` `NMSModel.forward`
//! with `torchvision.ops.nms` (ONNX `NonMaxSuppression`):
//!
//! - [`yolo_boxes_f32`]: `dist2bbox` times the stride for every anchor, `[x1, y1, x2, y2]` in input
//!   pixels (the arithmetic of [`super::decode::yolo_decode_rows_f32`], for all anchors);
//! - [`yolo_nms_f32`]: the candidates are the anchors whose best class score is above `conf`
//!   (`score > args.conf`); their boxes are scaled by `multiplier * (box / size)` with
//!   `multiplier = 1 / max(classes, 1)` and `size` the longer side of the input, and with class-wise
//!   NMS shifted by `class * multiplier`; then GREEDY suppression: the best remaining candidate is
//!   kept and every remaining candidate whose overlap with it is above `iou` is dropped, until
//!   `max_det` are kept (`nms(...)[: max_det]`, at most `k`, the rows the answer has room for).
//!   Equal scores go to the lower anchor (ONNX Runtime's order). `conf`, `iou`, class-wise or
//!   agnostic and `max_det` are read per image from the `params` buffer, four `f32` an image, so one
//!   captured graph serves a batch whose images ask for different values;
//! - [`yolo_rows_nms_f32`]: the kept rows `[x1, y1, x2, y2, score, class, extras..]`, the box in
//!   input pixels as the head produced it (`box[keep]`, not the scaled one), a missing rank a zero
//!   row (`out` is zero padded to `max_det`).
//!
//! The 8.4.220 detect path has no `max_det * 5` top-k before the NMS (that is the TensorFlow and
//! OBB-ONNX branch of `NMSModel`): every candidate above the floor takes part.
//!
//! Greedy NMS is sequential in its decisions, so one block takes one image and repeats at most `k`
//! rounds: a block-wide arg-max of the live candidates (no sort, no candidate cap), then every
//! thread drops the candidates the winner overlaps. A round costs `anchors / threads` reads per
//! thread; `k` is 300. No libdevice call is involved (min, max, one division), so this is the
//! `yolo` area, unlike the rotated NMS (`obb`: sin, cos and ln).

use cuda_device::{DisjointSlice, SharedArray, kernel, thread};

use crate::common::{MAX_WARPS, block_max, block_reduce};

/// The most levels a box decode reads (P3 to P6).
const MAX_LEVELS: usize = 4;

/// The level of anchor `a` and its cell: `(stride, x, y)` from the first `count` of the four levels' widths,
/// the anchor offsets (level 0 starts at 0) and the strides.
#[inline(always)]
fn level_cell(
    a: usize,
    count: usize,
    widths: [usize; MAX_LEVELS],
    offsets: [usize; MAX_LEVELS],
    strides: [f32; MAX_LEVELS],
) -> (f32, usize, usize) {
    let mut level = 0;
    let mut l = 1;
    while l < count && l < MAX_LEVELS {
        if a >= offsets[l] {
            level = l;
        }
        l += 1;
    }
    let local = a - offsets[level];
    (strides[level], local % widths[level], local / widths[level])
}

/// One thread per anchor: `[x1, y1, x2, y2]` from the four side distances, anchors level by level in
/// `y * width + x` order, anchor points at cell centres. `levels` of the four (P3 to P6) are live: the
/// detectors of the P6 yamls (stride 64) read four.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_boxes_f32(
    dist: &[f32],
    mut out: DisjointSlice<f32>,
    batch: u32,
    anchors: u32,
    levels: u32,
    width0: u32,
    width1: u32,
    width2: u32,
    width3: u32,
    offset1: u32,
    offset2: u32,
    offset3: u32,
    stride0: f32,
    stride1: f32,
    stride2: f32,
    stride3: f32,
) {
    let t = thread::index_1d().get();
    let anchors = anchors as usize;
    if t >= batch as usize * anchors {
        return;
    }
    let widths = [width0 as usize, width1 as usize, width2 as usize, width3 as usize];
    let offsets = [0, offset1 as usize, offset2 as usize, offset3 as usize];
    let (stride, x, y) = level_cell(
        t % anchors,
        levels as usize,
        widths,
        offsets,
        [stride0, stride1, stride2, stride3],
    );
    let (ax, ay) = (x as f32 + 0.5, y as f32 + 0.5);
    let d = t * 4;
    let b = [
        (ax - dist[d]) * stride,
        (ay - dist[d + 1]) * stride,
        (ax + dist[d + 2]) * stride,
        (ay + dist[d + 3]) * stride,
    ];
    let mut e = 0;
    while e < 4 {
        // SAFETY: `t` is below the `batch * anchors` anchors the launcher sized `out` for; this
        // thread owns its four elements.
        unsafe { *out.as_mut_ptr().add(t * 4 + e) = b[e] };
        e += 1;
    }
}

/// The box of anchor `at` as `NMSModel` hands it to NMS: `multiplier * (box / size)`, and for
/// class-wise NMS (`agnostic` zero) shifted by `class * multiplier`.
#[inline(always)]
fn nms_box(
    boxes: &[f32],
    class: &[u32],
    at: usize,
    (multiplier, size, agnostic): (f32, f32, bool),
) -> [f32; 4] {
    let b = at * 4;
    let shift = if agnostic {
        0.0
    } else {
        class[at] as f32 * multiplier
    };
    let mut out = [0.0f32; 4];
    let mut i = 0;
    while i < 4 {
        let v = multiplier * (boxes[b + i] / size);
        out[i] = if agnostic { v } else { v + shift };
        i += 1;
    }
    out
}

/// `torchvision.ops.nms`'s overlap of two boxes: intersection over the sum of the areas minus it; a
/// pair with no area at all is NaN, which suppresses nothing (`NaN > iou` is false).
#[inline(always)]
fn overlap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
}

/// Greedy NMS of one image per block of [`super::NMS_THREADS`] threads (`gridDim.x = batch`).
///
/// `boxes` is `[image][anchor][4]` (`yolo_boxes_f32`), `best` and `class` `[image][anchor]` (the
/// `norm_argmax_f32` outputs). `params` is `[image][4]`: `conf`, `iou`, `agnostic` (zero or one) and
/// `max_det` of the image, which the launcher checked (`conf` and `iou` within 0 to 1, `max_det` a
/// whole number from 1). `work` is `[image][anchor]` scratch: the score of every live candidate
/// and `-inf` for the others. `sel` is `[image][k]` pairs of `(anchor, score bits)`, best first; a
/// rank without a survivor is `(0, 0.0)`, and so is every rank past `max_det`.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_nms_f32(
    boxes: &[f32],
    best: &[f32],
    class: &[u32],
    params: &[f32],
    mut work: DisjointSlice<f32>,
    mut sel: DisjointSlice<u32>,
    batch: u32,
    anchors: u32,
    k: u32,
    multiplier: f32,
    size: f32,
) {
    static mut SCRATCH: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
    // SAFETY: a raw pointer to the block's shared array; only the block reductions touch it.
    let scratch = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCRATCH) };
    let image = thread::blockIdx_x() as usize;
    // The whole block leaves together, so no barrier below is skipped by some threads only.
    if image >= batch as usize {
        return;
    }
    let (tid, threads) = (
        thread::threadIdx_x() as usize,
        thread::blockDim_x() as usize,
    );
    let (anchors, k) = (anchors as usize, k as usize);
    let base = image * anchors;
    // SAFETY: `work` holds `batch * anchors` scores (the launcher checks) and this block owns the
    // `anchors` of its image; `sel` likewise `batch * k` pairs.
    let (live, picked) = unsafe { (work.as_mut_ptr().add(base), sel.as_mut_ptr().add(image * k * 2)) };
    // Four words an image; the launcher checked `params` holds them for all `batch` images.
    let at = image * 4;
    let (conf, iou) = (params[at], params[at + 1]);
    let scaling = (multiplier, size, params[at + 2] != 0.0);
    // The rows this image keeps at most: its `max_det`, never past the `k` the answer has room for.
    let wanted = params[at + 3];
    let limit = if wanted >= k as f32 { k } else { wanted as usize };

    let mut i = tid;
    while i < anchors {
        let score = best[base + i];
        // SAFETY: `i < anchors`, an element of this block's image, owned by this thread.
        unsafe { *live.add(i) = if score > conf { score } else { f32::NEG_INFINITY } };
        i += threads;
    }
    thread::sync_threads();

    let mut rank = 0;
    while rank < limit {
        let mut top = f32::NEG_INFINITY;
        let mut i = tid;
        while i < anchors {
            // SAFETY: `i < anchors`; the writes of the previous round are behind a barrier.
            let score = unsafe { *live.add(i) };
            if score > top {
                top = score;
            }
            i += threads;
        }
        // SAFETY: every thread of the block reaches this call; `scratch` is the block's.
        let top = unsafe { block_max(top, scratch) };
        if top == f32::NEG_INFINITY {
            break;
        }
        // The lowest anchor holding that score: each thread's first hit, then the minimum. Anchor
        // numbers are exact in an `f32` below 2^24.
        let mut first = f32::INFINITY;
        let mut i = tid;
        while i < anchors {
            // SAFETY: as above.
            if unsafe { *live.add(i) } == top {
                first = i as f32;
                break;
            }
            i += threads;
        }
        // SAFETY: as above.
        let winner = unsafe { block_reduce(first, f32::INFINITY, scratch, f32::min) } as usize;
        if tid == 0 {
            // SAFETY: `rank < k`, this block's pair `rank`, written by thread 0 only.
            unsafe {
                *picked.add(rank * 2) = winner as u32;
                *picked.add(rank * 2 + 1) = top.to_bits();
            }
        }
        let chosen = nms_box(boxes, class, base + winner, scaling);
        let mut i = tid;
        while i < anchors {
            // SAFETY: `i < anchors`, owned by this thread in this pass.
            let score = unsafe { *live.add(i) };
            if i == winner
                || (score > f32::NEG_INFINITY
                    && overlap(&chosen, &nms_box(boxes, class, base + i, scaling)) > iou)
            {
                // SAFETY: as above.
                unsafe { *live.add(i) = f32::NEG_INFINITY };
            }
            i += threads;
        }
        thread::sync_threads();
        rank += 1;
    }
    let mut r = rank + tid;
    while r < k {
        // SAFETY: `r < k`, this block's pair `r`, owned by this thread.
        unsafe {
            *picked.add(r * 2) = 0;
            *picked.add(r * 2 + 1) = 0;
        }
        r += threads;
    }
}

/// The kept rows `[x1, y1, x2, y2, score, class, extras..]` from the NMS's selection: one thread per
/// `(image, rank, column)` over `batch * k * (6 + e)` threads. `extra` is `[image][anchor][e]`; `out`
/// has `out_stride >= 6 + e` columns, the ones past `6 + e` belong to the mask words.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_rows_nms_f32(
    boxes: &[f32],
    class: &[u32],
    extra: &[f32],
    sel: &[u32],
    mut out: DisjointSlice<f32>,
    batch: u32,
    anchors: u32,
    k: u32,
    e: u32,
    out_stride: u32,
) {
    let i = thread::index_1d().get();
    let (anchors, k, e) = (anchors as usize, k as usize, e as usize);
    let width = 6 + e;
    if i >= batch as usize * k * width {
        return;
    }
    let (col, rest) = (i % width, i / width);
    let (rank, image) = (rest % k, rest / k);
    let score = f32::from_bits(sel[2 * (image * k + rank) + 1]);
    let value = if score > 0.0 {
        let at = image * anchors + sel[2 * (image * k + rank)] as usize;
        if col < 4 {
            boxes[at * 4 + col]
        } else if col == 4 {
            score
        } else if col == 5 {
            class[at] as f32
        } else {
            extra[at * e + col - 6]
        }
    } else {
        0.0
    };
    // SAFETY: `i` is below the `batch * k * (6 + e)` values the launcher sized `out` for (its rows
    // are `out_stride >= 6 + e` wide); this thread owns element `(image, rank, col)`.
    unsafe {
        *out.as_mut_ptr()
            .add((image * k + rank) * out_stride as usize + col) = value
    };
}

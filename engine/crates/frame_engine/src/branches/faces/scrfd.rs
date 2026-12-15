//! SCRFD post-processing (`frame_engine/faces/scrfd.py`: `anchor_centers`, `decode`,
//! `to_source`, `nms`, `merge`), run on the finish pool.
//!
//! The arithmetic is numpy's float32, operation for operation: per stride, anchor centres on the
//! stride grid, two anchors per centre, distances times the stride; each axis mapped back by its
//! own scale; one greedy NMS over every pass with the `+1` area convention, stable descending
//! order. A Python float meeting a float32 array (`score_min`, `nms`, the edge margin) is cast to
//! float32 first, as `NumPy` 2 does for a Python scalar (NEP 50).

use super::passes::DetPass;

/// The detector's strides.
pub const FPN_STRIDES: [usize; 3] = [8, 16, 32];
/// Anchors per grid centre.
pub const NUM_ANCHORS: usize = 2;
/// Output names of the batch-patched SCRFD (`export/scrfd_onnx.py`), scores, boxes and landmarks
/// per stride, in this order.
pub const OUTPUT_NAMES: [&str; 9] = [
    "score_8", "score_16", "score_32", "bbox_8", "bbox_16", "bbox_32", "kps_8", "kps_16", "kps_32",
];
/// A detection this close to an inner tile edge (input pixels) is left to the neighbour.
pub const EDGE_MARGIN: f32 = 2.0;

/// Detections as rows: scores, boxes `x1, y1, x2, y2`, five landmarks `x, y` each.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dets {
    /// One score per detection.
    pub scores: Vec<f32>,
    /// One box per detection: `x1, y1, x2, y2`.
    pub boxes: Vec<[f32; 4]>,
    /// Five landmarks per detection: `x, y` each.
    pub landmarks: Vec<[f32; 10]>,
}

impl Dets {
    /// The number of detections.
    pub fn len(&self) -> usize {
        self.scores.len()
    }

    /// Whether there is no detection.
    pub fn is_empty(&self) -> bool {
        self.scores.is_empty()
    }

    /// Add one detection at the end.
    pub fn push(&mut self, score: f32, b: [f32; 4], k: [f32; 10]) {
        self.scores.push(score);
        self.boxes.push(b);
        self.landmarks.push(k);
    }

    /// One anchor's detection at `centre` (input pixels) of a level of stride `s`: `d` its four
    /// distances, `kps` its ten landmark offsets, in strides.
    fn push_anchor(
        &mut self,
        score: f32,
        (d, kps): (&[f32], &[f32]),
        (centre, s): ((f32, f32), f32),
    ) {
        let (cx, cy) = centre;
        let b = [cx - d[0] * s, cy - d[1] * s, cx + d[2] * s, cy + d[3] * s];
        let mut k = [0f32; 10];
        for (j, v) in k.iter_mut().enumerate() {
            let c = if j % 2 == 0 { cx } else { cy };
            *v = kps[j] * s + c;
        }
        self.push(score, b, k);
    }

    fn extend(&mut self, other: &Self) {
        self.scores.extend_from_slice(&other.scores);
        self.boxes.extend_from_slice(&other.boxes);
        self.landmarks.extend_from_slice(&other.landmarks);
    }

    fn pick(&self, rows: &[usize]) -> Self {
        let mut out = Self::default();
        for &r in rows {
            out.push(self.scores[r], self.boxes[r], self.landmarks[r]);
        }
        out
    }
}

/// One stride's outputs for one detector input: `anchors` scores, `anchors x 4` distances,
/// `anchors x 10` landmark offsets.
#[derive(Debug, Clone, Copy)]
pub struct StrideOut<'a> {
    /// One score per anchor.
    pub scores: &'a [f32],
    /// Four distances per anchor: left, top, right, bottom, in strides.
    pub boxes: &'a [f32],
    /// Ten landmark offsets per anchor, in strides.
    pub kps: &'a [f32],
}

/// The faces of a photo, best score first, and how many past the cap were dropped.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Faces {
    /// The faces kept, best score first.
    pub dets: Dets,
    /// Faces past the cap, dropped.
    pub overflow: usize,
}

/// `decode`: one input's detections at or above `threshold`, in input pixels, stride by stride
/// and anchor by anchor. `outputs` is per stride of [`FPN_STRIDES`]; an output whose length does
/// not match the input's anchor grid is an error.
///
/// # Errors
///
/// A stride's outputs do not have one row per anchor of the input's grid.
pub fn decode(
    outputs: &[StrideOut<'_>; 3],
    net_w: usize,
    net_h: usize,
    threshold: f32,
) -> Result<Dets, String> {
    let mut out = Dets::default();
    for (stride, o) in FPN_STRIDES.iter().zip(outputs) {
        let cols = net_w / stride;
        let anchors = (net_h / stride) * cols * NUM_ANCHORS;
        if o.scores.len() != anchors || o.boxes.len() != anchors * 4 || o.kps.len() != anchors * 10
        {
            return Err(format!(
                "stride {stride}: {} scores, {} box and {} landmark values for {anchors} anchors",
                o.scores.len(),
                o.boxes.len(),
                o.kps.len()
            ));
        }
        let s = *stride as f32;
        for (a, &score) in o.scores.iter().enumerate() {
            if score < threshold || score.is_nan() {
                continue;
            }
            let centre = anchor_centre(a / NUM_ANCHORS, cols, *stride);
            out.push_anchor(
                score,
                (&o.boxes[a * 4..a * 4 + 4], &o.kps[a * 10..a * 10 + 10]),
                (centre, s),
            );
        }
    }
    Ok(out)
}

/// The floats of one cell of the session's output: per anchor a score, then four box distances
/// and ten landmark offsets, laid out as the scores of both anchors, their boxes, their landmarks.
pub const CELL_FLOATS: usize = 15 * NUM_ANCHORS;

/// The cells of the three levels of an input of `net_h` x `net_w`: the rows of the session's output.
#[cfg(test)]
pub fn cells_in(net_h: usize, net_w: usize) -> usize {
    FPN_STRIDES.iter().map(|s| (net_h / s) * (net_w / s)).sum()
}

/// The centre of the cell `cell` of a level `cols` wide, in input pixels.
fn anchor_centre(cell: usize, cols: usize, stride: usize) -> (f32, f32) {
    (
        ((cell % cols) * stride) as f32,
        ((cell / cols) * stride) as f32,
    )
}

/// `decode` over the cells a compact read kept: `row_ids` are cell indices of the session's output
/// (levels one after the other, row by row inside a level), strictly ascending, and `values` their
/// [`CELL_FLOATS`] each. The detections are those `decode` makes of the whole grid, in the same
/// order, provided every cell with an anchor at or above `threshold` is among the rows: the stride
/// comes from the row's range and the centre from its index, with the arithmetic of `decode`.
///
/// # Errors
///
/// An input that is not a multiple of 32, ids that do not ascend or lie outside the grid, or values
/// of another length than the rows.
pub fn decode_rows(
    row_ids: &[u32],
    values: &[f32],
    net_h: usize,
    net_w: usize,
    threshold: f32,
) -> Result<Dets, String> {
    let multiple = FPN_STRIDES[FPN_STRIDES.len() - 1];
    if net_h == 0
        || net_w == 0
        || !net_h.is_multiple_of(multiple)
        || !net_w.is_multiple_of(multiple)
    {
        return Err(format!("a detector input of {net_h}x{net_w}"));
    }
    if values.len() != row_ids.len() * CELL_FLOATS {
        return Err(format!(
            "{} values for {} rows of {CELL_FLOATS}",
            values.len(),
            row_ids.len()
        ));
    }
    let mut out = Dets::default();
    let mut level = 0;
    let (mut first, mut end) = (0usize, 0usize);
    let mut last: Option<usize> = None;
    for (&id, cell) in row_ids.iter().zip(values.as_chunks::<CELL_FLOATS>().0) {
        let id = id as usize;
        if last.is_some_and(|l| id <= l) {
            return Err(format!(
                "row {id} does not follow row {}",
                last.unwrap_or(0)
            ));
        }
        last = Some(id);
        while id >= end {
            let Some(stride) = FPN_STRIDES.get(level) else {
                return Err(format!("row {id} is outside the {net_h}x{net_w} grid"));
            };
            first = end;
            end += (net_h / stride) * (net_w / stride);
            level += 1;
        }
        let stride = FPN_STRIDES[level - 1];
        let (cols, s) = (net_w / stride, stride as f32);
        let centre = anchor_centre(id - first, cols, stride);
        let (scores, rest) = cell.split_at(NUM_ANCHORS);
        let (boxes, kps) = rest.split_at(4 * NUM_ANCHORS);
        for (j, &score) in scores.iter().enumerate() {
            if score < threshold || score.is_nan() {
                continue;
            }
            out.push_anchor(
                score,
                (&boxes[j * 4..j * 4 + 4], &kps[j * 10..j * 10 + 10]),
                (centre, s),
            );
        }
    }
    Ok(out)
}

/// The rows of a compact read in the order [`decode_rows`] needs: by cell index, a cell the read
/// kept twice (both anchors' key columns) once. A kernel's rows come in no fixed order.
///
/// # Errors
///
/// Values of another length than the ids, or two copies of one cell that differ.
pub fn order_rows(row_ids: &[u32], values: &[f32]) -> Result<(Vec<u32>, Vec<f32>), String> {
    if values.len() != row_ids.len() * CELL_FLOATS {
        return Err(format!(
            "{} values for {} rows of {CELL_FLOATS}",
            values.len(),
            row_ids.len()
        ));
    }
    let mut order: Vec<usize> = (0..row_ids.len()).collect();
    order.sort_by_key(|&i| row_ids[i]);
    let (mut ids, mut cells) = (Vec::new(), Vec::new());
    for i in order {
        let cell = &values[i * CELL_FLOATS..(i + 1) * CELL_FLOATS];
        if ids.last() == Some(&row_ids[i]) {
            let kept: &[f32] = &cells[cells.len() - CELL_FLOATS..];
            if !kept
                .iter()
                .zip(cell)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return Err(format!(
                    "cell {} was read twice with other values",
                    row_ids[i]
                ));
            }
            continue;
        }
        ids.push(row_ids[i]);
        cells.extend_from_slice(cell);
    }
    Ok((ids, cells))
}

/// Whether a box survives the pass's inner edges (a tile drops what one of them cuts).
fn inside_edges(p: &DetPass, b: &[f32; 4]) -> bool {
    let [il, it, ir, ib] = p.inner;
    let (ww, wh) = ((p.window[2] - 2) as f32, (p.window[3] - 2) as f32);
    (!il || b[0] > EDGE_MARGIN)
        && (!it || b[1] > EDGE_MARGIN)
        && (!ir || b[2] < ww)
        && (!ib || b[3] < wh)
}

/// `to_source`: one pass's detections in source pixels, without those an inner tile edge cuts.
pub fn to_source(p: &DetPass, w: i64, h: i64, dets: &Dets) -> Dets {
    let (sx, sy) = (
        (p.scaled[0] as f64 / w as f64) as f32,
        (p.scaled[1] as f64 / h as f64) as f32,
    );
    let (ox, oy) = (p.window[0] as f32, p.window[1] as f32);
    let mut out = Dets::default();
    for ((score, b), k) in dets.scores.iter().zip(&dets.boxes).zip(&dets.landmarks) {
        if !inside_edges(p, b) {
            continue;
        }
        let mut kk = [0f32; 10];
        for (j, v) in kk.iter_mut().enumerate() {
            *v = if j % 2 == 0 {
                (k[j] + ox) / sx
            } else {
                (k[j] + oy) / sy
            };
        }
        out.push(
            *score,
            [
                (b[0] + ox) / sx,
                (b[1] + oy) / sy,
                (b[2] + ox) / sx,
                (b[3] + oy) / sy,
            ],
            kk,
        );
    }
    out
}

/// `argsort(-scores, kind='stable')`: descending, ties in their order, NaN last.
fn descending(scores: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        let (x, y) = (-scores[a], -scores[b]);
        match (x.is_nan(), y.is_nan()) {
            (false, false) => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal),
            (nx, ny) => nx.cmp(&ny),
        }
    });
    order
}

/// `np.minimum` and `np.maximum`: a NaN on either side gives NaN (`f32::min` would drop it).
fn np_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.min(b)
    }
}

fn np_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

/// `nms`: the rows kept by greedy NMS, best first (the reference's `SCRFD.nms`).
pub fn nms(boxes: &[[f32; 4]], scores: &[f32], threshold: f32) -> Vec<usize> {
    let area = |b: &[f32; 4]| (b[2] - b[0] + 1.0) * (b[3] - b[1] + 1.0);
    let mut order = descending(scores);
    let mut keep = Vec::new();
    while let Some((&i, rest)) = order.split_first() {
        keep.push(i);
        let bi = &boxes[i];
        let ai = area(bi);
        order = rest
            .iter()
            .copied()
            .filter(|&r| {
                let br = &boxes[r];
                let w = np_max(0.0, np_min(bi[2], br[2]) - np_max(bi[0], br[0]) + 1.0);
                let h = np_max(0.0, np_min(bi[3], br[3]) - np_max(bi[1], br[1]) + 1.0);
                let inter = w * h;
                inter / (ai + area(br) - inter) <= threshold
            })
            .collect();
    }
    keep
}

/// `merge`: NMS over every pass's source-pixel detections; the best `cap` are kept, the rest
/// counted.
pub fn merge(parts: &[Dets], nms_threshold: f32, cap: usize) -> Faces {
    let mut all = Dets::default();
    for p in parts {
        all.extend(p);
    }
    let keep = nms(&all.boxes, &all.scores, nms_threshold);
    Faces {
        dets: all.pick(&keep[..keep.len().min(cap)]),
        overflow: keep.len().saturating_sub(cap),
    }
}

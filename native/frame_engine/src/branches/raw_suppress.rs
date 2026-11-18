//! Suppression of the boxes of a raw-output detector: the engine's copy of what
//! `apply_ensemble_nms` (`src/services/detection/ensemble_nms.py`) does for a run of that model
//! alone, pinned by `tests/golden/raw_suppression_cases.json`.
//!
//! The model answers `[batch, N, 5 + nc]`: `cx, cy, w, h`, an objectness and `nc` class scores, in
//! the letterboxed input pixels. Per image (the first batch): keep the rows whose objectness is
//! above the floor; the class confidence is `class score * objectness` and its best class is the
//! row's class (single label, the first on a tie), kept when above the floor; boxes become
//! `x1, y1, x2, y2`; the best `MAX_CANDIDATES` by confidence go on; a class-aware non-maximum
//! suppression (every box moved by `class * CLASS_OFFSET`) drops a box whose overlap with a better
//! kept one is above `IOU_THRESHOLD`; at most `MAX_DETECTIONS` are kept, best first. The
//! arithmetic is float32 as in the original, and the floor is compared as a float32.

/// A box is dropped when its overlap with a better kept box is above this.
pub const IOU_THRESHOLD: f64 = 0.45;
/// Boxes kept at most.
pub const MAX_DETECTIONS: usize = 300;
/// Candidates that enter the suppression at most, the best by confidence.
pub const MAX_CANDIDATES: usize = 30_000;
/// Larger than any network input side: boxes of two classes never overlap after the move.
const CLASS_OFFSET: f32 = 7680.0;

/// One kept box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kept {
    /// `x1, y1, x2, y2` in the letterboxed input pixels.
    pub rect: [f32; 4],
    /// The class confidence.
    pub score: f32,
    /// The best class's index.
    pub class: i32,
}

/// The kept boxes of one image's raw rows, best first.
///
/// `values` holds the rows one after another, `cols` = 5 + the number of classes values each;
/// `floor` is the detector's confidence floor.
///
/// # Errors
///
/// `cols` is below 6, `values` is not a whole number of rows, or `floor` is not within 0 to 1.
pub fn suppress(values: &[f32], cols: usize, floor: f64) -> Result<Vec<Kept>, String> {
    if cols < 6 || !values.len().is_multiple_of(cols) {
        return Err(format!(
            "{} raw values do not make rows of {cols} (5 + classes, at least 1 class)",
            values.len()
        ));
    }
    if !(0.0..=1.0).contains(&floor) {
        return Err(format!("confidence floor {floor} is not within 0 to 1"));
    }
    let floor = floor as f32;
    let mut candidates: Vec<Kept> = values
        .chunks_exact(cols)
        .filter(|row| row[4] > floor)
        .filter_map(|row| candidate(row, floor))
        .collect();
    // stable, as the sort the original's suppression does on equal scores
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    candidates.truncate(MAX_CANDIDATES);
    Ok(non_max_suppression(&candidates))
}

/// A row's best class and box, when its confidence is above the floor.
fn candidate(row: &[f32], floor: f32) -> Option<Kept> {
    let objectness = row[4];
    let mut best: Option<(f32, usize)> = None;
    for (k, score) in row[5..].iter().enumerate() {
        let conf = score * objectness;
        if conf.is_nan() {
            return None;
        }
        if best.is_none_or(|(b, _)| conf > b) {
            best = Some((conf, k));
        }
    }
    let (score, class) = best?;
    (score > floor).then(|| {
        let (cx, cy, w, h) = (row[0], row[1], row[2], row[3]);
        Kept {
            rect: [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
            score,
            class: i32::try_from(class).unwrap_or(i32::MAX),
        }
    })
}

/// Greedy suppression over `sorted` (best first); stops at `MAX_DETECTIONS` kept boxes, which is
/// the original's cap on the full result, since a later box never changes an earlier verdict.
fn non_max_suppression(sorted: &[Kept]) -> Vec<Kept> {
    let moved: Vec<[f32; 4]> = sorted
        .iter()
        .map(|k| {
            let offset = k.class as f32 * CLASS_OFFSET;
            k.rect.map(|v| v + offset)
        })
        .collect();
    let area = |r: &[f32; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    let areas: Vec<f32> = moved.iter().map(area).collect();
    let mut suppressed = vec![false; sorted.len()];
    let mut kept = Vec::new();
    for i in 0..sorted.len() {
        if suppressed[i] {
            continue;
        }
        kept.push(sorted[i]);
        if kept.len() == MAX_DETECTIONS {
            break;
        }
        let a = &moved[i];
        for j in (i + 1)..sorted.len() {
            if suppressed[j] {
                continue;
            }
            let b = &moved[j];
            let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
            let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let inter = w * h;
            let overlap = inter / (areas[i] + areas[j] - inter);
            if f64::from(overlap) > IOU_THRESHOLD {
                suppressed[j] = true;
            }
        }
    }
    kept
}

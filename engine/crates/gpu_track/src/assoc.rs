//! Association: the pair score of the Gst-nvtracker documentation (Data Association) and the greedy
//! matcher its stages use.
//!
//! The documentation: "size similarity = size of the smaller box over the larger", the total score
//! is the weighted sum of the terms (`IoU`, size, a visual one for `NvDCF`, an appearance one for
//! `NvDeepSORT`), each term and the
//! total have a floor, and "each stage uses greedy matching". The matcher takes scores, not costs,
//! and is greedy, not optimal: with scores 0.9, 0.8, 0.85 and 0.1 on a 2x2 grid it takes 0.9 and
//! then 0.1, where the Hungarian assignment would take 0.8 and 0.85 (the tests show it). A pair
//! must overlap whatever the floors say, so a floor of 0 (the documentation's default) does not
//! match boxes that share no area.

use crate::BBox;

/// Intersection over union of two boxes; zero when either is empty or they do not overlap.
#[must_use]
pub fn iou(a: &BBox, b: &BBox) -> f32 {
    let width = (a.left + a.width).min(b.left + b.width) - a.left.max(b.left);
    let height = (a.top + a.height).min(b.top + b.height) - a.top.max(b.top);
    if width <= 0.0 || height <= 0.0 {
        return 0.0;
    }
    let intersection = width * height;
    let union = a.area() + b.area() - intersection;
    if union > 0.0 {
        intersection / union
    } else {
        0.0
    }
}

/// Size of the smaller box over the size of the larger (areas); zero when either is empty.
#[must_use]
pub fn size_similarity(a: &BBox, b: &BBox) -> f32 {
    let (small, large) = if a.area() <= b.area() {
        (a.area(), b.area())
    } else {
        (b.area(), a.area())
    };
    if large > 0.0 { small / large } else { 0.0 }
}

/// How a pair of boxes is scored and when it is a valid match.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoreRule {
    /// Weight of the `IoU` term in the total score.
    pub weight_iou: f32,
    /// Weight of the size-similarity term in the total score.
    pub weight_size: f32,
    /// Smallest `IoU` of a valid pair.
    pub min_iou: f32,
    /// Smallest size similarity of a valid pair.
    pub min_size: f32,
    /// Smallest total score of a valid pair.
    pub min_overall: f32,
    /// Weight of the visual-similarity term, used for a pair that has one.
    pub weight_visual: f32,
    /// Smallest visual similarity of a valid pair that has one.
    pub min_visual: f32,
    /// Weight of the appearance-similarity term, used for a pair that has one.
    pub weight_reid: f32,
    /// Smallest appearance similarity of a valid pair that has one.
    pub min_reid: f32,
}

impl ScoreRule {
    /// The rule of a stage that uses overlap only: the score is the `IoU`.
    #[must_use]
    pub const fn iou_only(min_iou: f32) -> Self {
        Self {
            weight_iou: 1.0,
            weight_size: 0.0,
            min_iou,
            min_size: 0.0,
            min_overall: 0.0,
            weight_visual: 0.0,
            min_visual: 0.0,
            weight_reid: 0.0,
            min_reid: 0.0,
        }
    }

    /// The total score of a target box and a detection box, or `None` when the pair is not valid:
    /// no overlap, or any term or the total under its floor. No visual term.
    #[must_use]
    pub fn score(&self, target: &BBox, det: &BBox) -> Option<f32> {
        self.score_with(target, det, None)
    }

    /// As [`Self::score`], with the pair's visual similarity (0 to 1) when a visual tracker located
    /// the target: the term is weighted into the total and has its floor. A pair with no visual
    /// similarity is scored on overlap and size alone.
    #[must_use]
    pub fn score_with(&self, target: &BBox, det: &BBox, visual: Option<f32>) -> Option<f32> {
        self.score_with_reid(target, det, visual, None)
    }

    /// As [`Self::score_with`], with the pair's appearance similarity when the target has a gallery and
    /// the detection a feature (`NvDeepSORT`'s `ReID` term of the Gst-nvtracker documentation, Data
    /// Association): weighted into the total, with its floor. The similarity is taken as 0 to 1, the
    /// documentation's range, so an opposite feature adds nothing and does not subtract. A pair missing
    /// either side is scored without the term.
    #[must_use]
    pub fn score_with_reid(
        &self,
        target: &BBox,
        det: &BBox,
        visual: Option<f32>,
        reid: Option<f32>,
    ) -> Option<f32> {
        let overlap = iou(target, det);
        let size = size_similarity(target, det);
        if overlap <= 0.0 || overlap < self.min_iou || size < self.min_size {
            return None;
        }
        let mut total = self.weight_iou * overlap + self.weight_size * size;
        if let Some(similarity) = visual {
            if similarity < self.min_visual {
                return None;
            }
            total += self.weight_visual * similarity;
        }
        if let Some(similarity) = reid {
            let similarity = similarity.clamp(0.0, 1.0);
            if similarity < self.min_reid {
                return None;
            }
            total += self.weight_reid * similarity;
        }
        (total >= self.min_overall).then_some(total)
    }
}

/// One valid pair: row `row` (a target) with column `col` (a detection) at `score`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Row index.
    pub row: usize,
    /// Column index.
    pub col: usize,
    /// Total score; higher is better.
    pub score: f32,
}

/// The outcome of a matching: pairs, and the indices left over (ascending).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Matching {
    /// `(row, col)` pairs in the order they were accepted.
    pub pairs: Vec<(usize, usize)>,
    /// Rows without a pair.
    pub unmatched_rows: Vec<usize>,
    /// Columns without a pair.
    pub unmatched_cols: Vec<usize>,
}

/// Accepts pairs best score first while both ends are free; ties go to the lower `(row, col)`.
/// Candidates with a non-finite score or an index outside `rows` and `cols` are ignored.
#[must_use]
pub fn greedy_match(mut candidates: Vec<Candidate>, rows: usize, cols: usize) -> Matching {
    candidates.retain(|c| c.score.is_finite() && c.row < rows && c.col < cols);
    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.row.cmp(&b.row))
            .then(a.col.cmp(&b.col))
    });
    let mut row_taken = vec![false; rows];
    let mut col_taken = vec![false; cols];
    let mut pairs = Vec::new();
    for c in candidates {
        if !row_taken[c.row] && !col_taken[c.col] {
            row_taken[c.row] = true;
            col_taken[c.col] = true;
            pairs.push((c.row, c.col));
        }
    }
    let free = |taken: &[bool]| (0..taken.len()).filter(|&i| !taken[i]).collect();
    Matching {
        pairs,
        unmatched_rows: free(&row_taken),
        unmatched_cols: free(&col_taken),
    }
}

/// Scores every row box against every column box by `rule`, skips pairs `allowed` refuses
/// (a class mismatch), and matches greedily.
pub fn match_boxes(
    rule: &ScoreRule,
    rows: &[BBox],
    cols: &[BBox],
    allowed: impl Fn(usize, usize) -> bool,
) -> Matching {
    match_boxes_visual(rule, rows, cols, allowed, |_, _| None)
}

/// As [`match_boxes`], with `visual(row, col)` the pair's visual similarity where the row has one.
pub fn match_boxes_visual(
    rule: &ScoreRule,
    rows: &[BBox],
    cols: &[BBox],
    allowed: impl Fn(usize, usize) -> bool,
    visual: impl Fn(usize, usize) -> Option<f32>,
) -> Matching {
    match_boxes_reid(rule, rows, cols, allowed, visual, |_, _| None)
}

/// As [`match_boxes_visual`], with `reid(row, col)` the pair's appearance similarity where the row has a
/// gallery and the column a feature.
pub fn match_boxes_reid(
    rule: &ScoreRule,
    rows: &[BBox],
    cols: &[BBox],
    allowed: impl Fn(usize, usize) -> bool,
    visual: impl Fn(usize, usize) -> Option<f32>,
    reid: impl Fn(usize, usize) -> Option<f32>,
) -> Matching {
    let mut candidates = Vec::new();
    for (row, target) in rows.iter().enumerate() {
        for (col, det) in cols.iter().enumerate() {
            if !allowed(row, col) {
                continue;
            }
            if let Some(score) = rule.score_with_reid(target, det, visual(row, col), reid(row, col))
            {
                candidates.push(Candidate { row, col, score });
            }
        }
    }
    greedy_match(candidates, rows.len(), cols.len())
}

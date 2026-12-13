//! The `DataAssociator` group.

use super::ConfigError;
use super::entry::Entry;

/// `associationMatcherType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatcherType {
    /// One greedy matching of every detection against every target.
    Greedy,
    /// The three-stage cascade (confirmed, tentative, probation targets).
    Cascaded,
}

/// The `DataAssociator` group.
#[derive(Debug, Clone, PartialEq)]
pub struct DataAssociation {
    /// `associationMatcherType`.
    pub matcher: MatcherType,
    /// `minMatchingScore4Overall`.
    pub min_overall: f32,
    /// `minMatchingScore4SizeSimilarity`.
    pub min_size_similarity: f32,
    /// `minMatchingScore4Iou`.
    pub min_iou: f32,
    /// `minMatchingScore4VisualSimilarity`. Applies to a pair a visual tracker scored; the
    /// `NvSORT`-equivalent has no visual term.
    pub min_visual_similarity: f32,
    /// `matchingScoreWeight4VisualSimilarity`. As above.
    pub weight_visual_similarity: f32,
    /// `matchingScoreWeight4ReIDSimilarity` (NVIDIA's `NvDeepSORT` key table) or
    /// `matchingScoreWeight4ReidSimilarity` (its sample): the weight of the appearance term.
    pub weight_reid_similarity: f32,
    /// `minMatchingScore4ReidSimilarity`: smallest appearance similarity of a valid pair.
    pub min_reid_similarity: f32,
    /// `matchingScoreWeight4SizeSimilarity`.
    pub weight_size_similarity: f32,
    /// `matchingScoreWeight4Iou`.
    pub weight_iou: f32,
    /// `tentativeDetectorConfidence`: a detection below it (and not below the detector floor) is
    /// tentative.
    pub tentative_detector_confidence: f32,
    /// `minMatchingScore4TentativeIou`.
    pub min_tentative_iou: f32,
    /// `thresholdMahalanobis`: a pair whose squared Mahalanobis distance (the detection to the
    /// target's predicted state and covariance) is over it is refused. The key's default, -1, is
    /// `None`: no gate. Read by the `NvDeepSORT`-equivalent mode only.
    pub threshold_mahalanobis: Option<f64>,
}

impl Default for DataAssociation {
    fn default() -> Self {
        Self {
            matcher: MatcherType::Greedy,
            min_overall: 0.0,
            min_size_similarity: 0.0,
            min_iou: 0.0,
            min_visual_similarity: 0.0,
            weight_visual_similarity: 0.0,
            weight_reid_similarity: 0.0,
            min_reid_similarity: 0.0,
            weight_size_similarity: 0.0,
            weight_iou: 1.0,
            tentative_detector_confidence: 0.5,
            min_tentative_iou: 0.0,
            threshold_mahalanobis: None,
        }
    }
}

impl DataAssociation {
    pub(super) fn apply(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "DataAssociator";
        let a = self;
        match e.key.as_str() {
            "dataAssociatorType" => {
                if e.count(s)? != 0 {
                    return Err(e.unsupported(s, "only the default associator (0) exists"));
                }
            }
            "associationMatcherType" => {
                a.matcher = match e.count(s)? {
                    0 => MatcherType::Greedy,
                    1 => MatcherType::Cascaded,
                    _ => return Err(e.bad(s, "0 (greedy) or 1 (cascaded)")),
                };
            }
            "minMatchingScore4Overall" => a.min_overall = e.unit(s)?,
            "minMatchingScore4SizeSimilarity" => a.min_size_similarity = e.unit(s)?,
            "minMatchingScore4Iou" => a.min_iou = e.unit(s)?,
            "minMatchingScore4VisualSimilarity" => a.min_visual_similarity = e.unit(s)?,
            "matchingScoreWeight4VisualSimilarity" => a.weight_visual_similarity = e.weight(s)?,
            "matchingScoreWeight4ReIDSimilarity" | "matchingScoreWeight4ReidSimilarity" => {
                a.weight_reid_similarity = e.weight(s)?;
            }
            "minMatchingScore4ReidSimilarity" => a.min_reid_similarity = e.unit(s)?,
            "matchingScoreWeight4SizeSimilarity" => a.weight_size_similarity = e.weight(s)?,
            "matchingScoreWeight4Iou" => a.weight_iou = e.weight(s)?,
            "tentativeDetectorConfidence" => a.tentative_detector_confidence = e.unit(s)?,
            "minMatchingScore4TentativeIou" => a.min_tentative_iou = e.unit(s)?,
            "thresholdMahalanobis" => {
                let gate = e.float(s)?;
                a.threshold_mahalanobis = if (gate + 1.0).abs() < f64::EPSILON {
                    None
                } else if gate > 0.0 {
                    Some(gate)
                } else {
                    return Err(e.bad(s, "-1 (off) or a number above 0"));
                };
            }
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }
}

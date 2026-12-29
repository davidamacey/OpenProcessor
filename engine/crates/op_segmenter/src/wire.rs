//! The bodies of the routes. `POST /segment` and `GET /health` are today's (the Python service's)
//! bodies; `POST /segment/prompts` is new.

use op_segment::{
    Candidate, DEFAULT_MAX_CANDIDATES, DEFAULT_MIN_SCORE, MAX_CANDIDATES, PromptSpec, SegmentError,
};
use serde::{Deserialize, Serialize};

/// The most prompts one `POST /segment/prompts` takes.
pub const MAX_PROMPTS: usize = 32;

/// `POST /segment`.
#[derive(Debug, Deserialize)]
pub struct SegmentRequest {
    /// Base64 JPEG or PNG; a `data:` prefix is tolerated.
    pub crop_jpeg_b64: String,
    /// What to segment for; required.
    pub text_prompt: String,
    /// Top-K, 1 to 128; 4 when omitted.
    pub max_candidates: Option<i64>,
    /// Score floor, 0 to 1; the model's own 0.5 when omitted.
    pub min_score: Option<f64>,
    /// Also return each candidate's polygon.
    #[serde(default)]
    pub return_masks: bool,
}

/// One prompt of `POST /segment/prompts`.
#[derive(Debug, Deserialize)]
pub struct PromptItem {
    /// What to segment for.
    pub text_prompt: String,
    /// As in [`SegmentRequest`].
    pub max_candidates: Option<i64>,
    /// As in [`SegmentRequest`].
    pub min_score: Option<f64>,
}

/// `POST /segment/prompts`: one image, up to [`MAX_PROMPTS`] prompts.
#[derive(Debug, Deserialize)]
pub struct PromptsRequest {
    /// Base64 JPEG or PNG; a `data:` prefix is tolerated.
    pub crop_jpeg_b64: String,
    /// The prompts, 1 to 32.
    pub prompts: Vec<PromptItem>,
    /// Also return each candidate's polygon.
    #[serde(default)]
    pub return_masks: bool,
}

/// The prompt of a request, validated: its numbers in range, its text usable.
///
/// # Errors
///
/// [`SegmentError::BadPrompt`] naming what is wrong.
pub fn prompt_spec(
    text: &str,
    max_candidates: Option<i64>,
    min_score: Option<f64>,
) -> Result<PromptSpec, SegmentError> {
    let max_candidates = match max_candidates {
        None => DEFAULT_MAX_CANDIDATES,
        Some(n) => usize::try_from(n)
            .ok()
            .filter(|n| (1..=MAX_CANDIDATES).contains(n))
            .ok_or_else(|| {
                SegmentError::BadPrompt(format!("max_candidates must be 1 to {MAX_CANDIDATES}"))
            })?,
    };
    let spec = PromptSpec {
        text: text.to_owned(),
        min_score: min_score.map_or(DEFAULT_MIN_SCORE, |v| v as f32),
        max_candidates,
    };
    spec.validate()?;
    Ok(spec)
}

/// One candidate, as the callers read it.
#[derive(Debug, Serialize)]
pub struct WireCandidate {
    /// `[x1, y1, x2, y2]` in the submitted image's frame.
    pub bbox_norm: [f64; 4],
    /// The model's score.
    pub score: f32,
    /// Rectangularity of the mask.
    pub mask_iou: f64,
    /// The mask's polygon; only with `return_masks`, and null when the contour degenerates.
    pub mask_polygon: Option<Vec<[f64; 2]>>,
}

impl From<Candidate> for WireCandidate {
    fn from(c: Candidate) -> Self {
        Self {
            bbox_norm: c.bbox_norm,
            score: c.score,
            mask_iou: c.mask_iou,
            mask_polygon: c.mask_polygon,
        }
    }
}

/// The answer of `POST /segment`.
#[derive(Debug, Serialize)]
pub struct SegmentResponse {
    /// Best first.
    pub candidates: Vec<WireCandidate>,
    /// Milliseconds from the decoded image to the answer.
    pub elapsed_ms: f64,
    /// `[width, height]` of the submitted image.
    pub crop_size: [usize; 2],
    /// The prompt, echoed.
    pub prompt: String,
}

/// One prompt's answer in `POST /segment/prompts`.
#[derive(Debug, Serialize)]
pub struct PromptResult {
    /// The prompt, echoed.
    pub prompt: String,
    /// Best first; empty when `error` is set.
    pub candidates: Vec<WireCandidate>,
    /// Why this prompt alone failed; null otherwise.
    pub error: Option<String>,
}

/// The answer of `POST /segment/prompts`.
#[derive(Debug, Serialize)]
pub struct PromptsResponse {
    /// One per prompt, in the request's order.
    pub results: Vec<PromptResult>,
    /// `[width, height]` of the submitted image.
    pub crop_size: [usize; 2],
    /// Milliseconds from the decoded image to the answer.
    pub elapsed_ms: f64,
}

/// The answer of `GET /health`.
#[derive(Debug, Serialize)]
pub struct HealthResponse {
    /// `healthy`, `loading` or `not_ready`; of a model loaded on demand also `idle` (not on the card)
    /// and `waiting_for_memory` (not on the card, and its last load was refused).
    pub status: &'static str,
    /// Why the service is not ready and will not become so without an operator.
    pub reason: Option<String>,
    /// Always `sam3`.
    pub model: &'static str,
    /// The device label.
    pub device: String,
    /// Whether jobs are accepted.
    pub loaded: bool,
    /// 1 when loaded, else 0.
    pub instances: u8,
    /// The top-K ceiling.
    pub max_candidates: usize,
    /// The score floor of a request that omits `min_score`.
    pub default_min_score: f32,
    /// The model is loaded when it is needed; said only then.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub on_demand: bool,
}

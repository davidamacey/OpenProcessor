//! The routes: thin adapters over the [`Segmenter`].

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use op_segment::{
    DEFAULT_MIN_SCORE, DecodedImage, Job, MAX_CANDIDATES, PromptOutcome, PromptSpec, SegmentError,
    Segmenter, Status, decode_image,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;

use crate::wait;
use crate::wire::{
    HealthResponse, MAX_PROMPTS, PromptResult, PromptsRequest, PromptsResponse, SegmentRequest,
    SegmentResponse, prompt_spec,
};

/// The largest request body (a base64 photo of a few tens of megapixels).
pub const BODY_LIMIT: usize = 64 << 20;
/// How long a request waits for its answer before it is given up with 504.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
/// How long a request waits for the load of an on-demand model before it is told to come again. The
/// Python callers give up at 30 s.
pub const LOAD_WAIT: Duration = Duration::from_secs(20);
/// `Retry-After` of a full queue, in seconds.
const QUEUE_RETRY_AFTER: &str = "1";
/// `Retry-After` of a model that is not loaded yet, in seconds.
const LOAD_RETRY_AFTER: &str = "5";
/// How many requests are in flight at once, decoding or waiting for the model: the model thread's second
/// queue, one running job and two decoding. A request beyond it answers 503 before its body is decoded.
pub const MAX_IN_FLIGHT: usize = crate::QUEUE_CAPACITY + 3;

/// What the handlers share.
pub struct App {
    segmenter: Arc<dyn Segmenter>,
    in_flight: Arc<Semaphore>,
    timeout: Duration,
}

impl App {
    /// The shared state over `segmenter` with the service's bounds.
    pub fn new(segmenter: Arc<dyn Segmenter>) -> Self {
        Self::with_bounds(segmenter, MAX_IN_FLIGHT, REQUEST_TIMEOUT)
    }

    /// The shared state with other bounds (the tests shrink them).
    pub fn with_bounds(
        segmenter: Arc<dyn Segmenter>,
        max_in_flight: usize,
        timeout: Duration,
    ) -> Self {
        Self {
            segmenter,
            in_flight: Arc::new(Semaphore::new(max_in_flight)),
            timeout,
        }
    }
}

/// The router of the service.
pub fn router(app: App) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/segment", post(segment))
        .route("/segment/prompts", post(prompts))
        .layer(DefaultBodyLimit::max(BODY_LIMIT))
        .with_state(Arc::new(app))
}

/// An error answer: FastAPI's `{"detail": ...}` body, so the callers read it as they did.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    detail: String,
    retry_after: Option<&'static str>,
}

#[derive(Serialize)]
struct Detail<'a> {
    detail: &'a str,
}

impl ApiError {
    fn new(status: StatusCode, detail: impl Into<String>) -> Self {
        Self {
            status,
            detail: detail.into(),
            retry_after: None,
        }
    }

    /// 503 that says when to come again: busy, not broken.
    fn busy(detail: impl Into<String>, retry_after: &'static str) -> Self {
        Self {
            retry_after: Some(retry_after),
            ..Self::new(StatusCode::SERVICE_UNAVAILABLE, detail)
        }
    }

    fn unprocessable(detail: impl Into<String>) -> Self {
        Self::new(StatusCode::UNPROCESSABLE_ENTITY, detail)
    }
}

impl From<SegmentError> for ApiError {
    fn from(error: SegmentError) -> Self {
        let detail = error.to_string();
        match error {
            SegmentError::NotReady(_) | SegmentError::Stopped => {
                Self::new(StatusCode::SERVICE_UNAVAILABLE, detail)
            }
            SegmentError::QueueFull => Self::busy(detail, QUEUE_RETRY_AFTER),
            SegmentError::WaitingForMemory => Self::busy(detail, LOAD_RETRY_AFTER),
            SegmentError::BadImage(_) => Self::new(StatusCode::BAD_REQUEST, detail),
            SegmentError::BadPrompt(_) | SegmentError::TooManyRuns => Self::unprocessable(detail),
            SegmentError::Model(_) => {
                // the model's text can hold words of the prompt: it goes to their sender, not to the log
                tracing::error!("the model failed on a request");
                Self::new(StatusCode::INTERNAL_SERVER_ERROR, detail)
            }
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = (
            self.status,
            Json(Detail {
                detail: &self.detail,
            }),
        )
            .into_response();
        if let Some(seconds) = self.retry_after {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static(seconds));
        }
        response
    }
}

fn parse<T: for<'de> Deserialize<'de>>(body: &Bytes) -> Result<T, ApiError> {
    serde_json::from_slice(body).map_err(|e| ApiError::unprocessable(format!("invalid body: {e}")))
}

async fn health(State(app): State<Arc<App>>) -> Json<HealthResponse> {
    let (status, reason, loaded) = match app.segmenter.status() {
        Status::Ready => ("healthy", None, true),
        Status::Loading => ("loading", None, false),
        Status::Idle => ("idle", None, false),
        Status::WaitingForMemory => ("waiting_for_memory", None, false),
        Status::NotReady(reason) => ("not_ready", Some(reason), false),
    };
    Json(HealthResponse {
        status,
        reason,
        model: crate::grpc::MODEL,
        device: app.segmenter.device(),
        loaded,
        instances: u8::from(loaded),
        max_candidates: MAX_CANDIDATES,
        default_min_score: DEFAULT_MIN_SCORE,
        on_demand: app.segmenter.on_demand(),
    })
}

/// 503 before any work when the model is not ready, and a slot for the request's whole life.
fn admit(app: &App) -> Result<tokio::sync::OwnedSemaphorePermit, ApiError> {
    match app.segmenter.status() {
        Status::Ready => {}
        Status::NotReady(reason) => return Err(SegmentError::NotReady(reason).into()),
        // a model loaded on demand is loaded for the job
        Status::Loading | Status::Idle | Status::WaitingForMemory if app.segmenter.on_demand() => {}
        _ => return Err(SegmentError::NotReady("model still loading".into()).into()),
    }
    Arc::clone(&app.in_flight)
        .try_acquire_owned()
        .map_err(|_| SegmentError::QueueFull.into())
}

/// Decode on the blocking pool: base64 and pixels are CPU work, never done on a runtime thread.
async fn decode(encoded: String) -> Result<DecodedImage, ApiError> {
    Ok(tokio::task::spawn_blocking(move || decode_image(&encoded))
        .await
        .map_err(|e| SegmentError::BadImage(format!("decoding stopped: {e}")))??)
}

/// Queue the job and wait for its answer within the timeout; the milliseconds are from the queueing.
async fn run(
    app: &App,
    image: DecodedImage,
    prompts: Vec<PromptSpec>,
    return_masks: bool,
) -> Result<(Vec<PromptOutcome>, f64), ApiError> {
    let started = Instant::now();
    let reply = app.segmenter.submit(Job {
        image,
        prompts,
        return_masks,
    })?;
    let answered = wait::answered(app.segmenter.changes(), reply, LOAD_WAIT);
    let outcomes = tokio::time::timeout(app.timeout, answered)
        .await
        .map_err(|_| ApiError::new(StatusCode::GATEWAY_TIMEOUT, "segmentation timed out"))?
        .ok_or_else(|| ApiError::busy("the model is still loading", LOAD_RETRY_AFTER))?
        .map_err(|_| SegmentError::Stopped)??;
    Ok((outcomes, started.elapsed().as_secs_f64() * 1000.0))
}

async fn segment(
    State(app): State<Arc<App>>,
    body: Bytes,
) -> Result<Json<SegmentResponse>, ApiError> {
    let request: SegmentRequest = parse(&body)?;
    let spec = prompt_spec(
        &request.text_prompt,
        request.max_candidates,
        request.min_score,
    )?;
    let _slot = admit(&app)?;
    let image = decode(request.crop_jpeg_b64).await?;
    let size = [image.width, image.height];
    let (outcomes, elapsed_ms) = run(&app, image, vec![spec], request.return_masks).await?;
    let candidates = outcomes
        .into_iter()
        .next()
        .ok_or_else(|| SegmentError::Model("the model answered no prompt".into()))??;
    Ok(Json(SegmentResponse {
        candidates: candidates.into_iter().map(Into::into).collect(),
        elapsed_ms,
        crop_size: size,
        prompt: request.text_prompt,
    }))
}

async fn prompts(
    State(app): State<Arc<App>>,
    body: Bytes,
) -> Result<Json<PromptsResponse>, ApiError> {
    let request: PromptsRequest = parse(&body)?;
    if !(1..=MAX_PROMPTS).contains(&request.prompts.len()) {
        return Err(ApiError::unprocessable(format!(
            "prompts must hold 1 to {MAX_PROMPTS} entries"
        )));
    }
    let specs: Vec<Result<PromptSpec, SegmentError>> = request
        .prompts
        .iter()
        .map(|p| prompt_spec(&p.text_prompt, p.max_candidates, p.min_score))
        .collect();
    let _slot = admit(&app)?;
    let valid: Vec<PromptSpec> = specs
        .iter()
        .filter_map(|s| s.as_ref().ok().cloned())
        .collect();
    let image = decode(request.crop_jpeg_b64).await?;
    let size = [image.width, image.height];
    // nothing valid to run: the image was still checked, and the answer is the prompts' errors
    let (mut outcomes, elapsed_ms) = if valid.is_empty() {
        (Vec::new(), 0.0)
    } else {
        run(&app, image, valid, request.return_masks).await?
    };
    outcomes.reverse();
    let results = request
        .prompts
        .into_iter()
        .zip(specs)
        .map(|(item, spec)| {
            let outcome = match spec {
                Ok(_) => outcomes.pop().unwrap_or_else(|| {
                    Err(SegmentError::Model(
                        "the model answered fewer prompts".into(),
                    ))
                }),
                Err(e) => Err(e),
            };
            match outcome {
                Ok(candidates) => PromptResult {
                    prompt: item.text_prompt,
                    candidates: candidates.into_iter().map(Into::into).collect(),
                    error: None,
                },
                Err(e) => PromptResult {
                    prompt: item.text_prompt,
                    candidates: Vec::new(),
                    error: Some(e.to_string()),
                },
            }
        })
        .collect();
    Ok(Json(PromptsResponse {
        results,
        crop_size: size,
        elapsed_ms,
    }))
}

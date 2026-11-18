//! A pipeline that needs no CUDA and no model server: it answers every branch of the plan with
//! deterministic tensors of the right shapes and types. It is the subject of the contract test,
//! which drives the release binary (`--pipeline stub`) with the API's own client.
//!
//! The photo steers it. An image whose bytes start with `stub:` is a list of `key=value` words
//! separated by commas; any other image is a plain photo and gets the plain answer.
//!
//! | word | effect |
//! |---|---|
//! | `fail=overload`, `unavailable`, `context_lost`, `internal` | the photo fails that way |
//! | `hold_ms=N` | the photo takes N ms, in the stage named by `stage=` (default `detect`) |
//! | `stage=NAME` | the stage the held photo is in (a name of the contract's stage list) |
//! | `status=NAME` | the photo is not decoded: that status, route `none`, every branch `image_failed` |
//!
//! Readiness follows a file: while the file named by `--stub-not-ready-file` exists the pipeline
//! is not ready. The health tick reads it, as it probes the model server in the real pipeline.
//!
//! With `--stub-decode` a photo that is not `stub:` text is decoded and answered from its pixels
//! ([`crate::stub_picture`]): its real size, one detection, vectors that follow its colours, real
//! crop files, and the status `corrupt` for bytes no decoder opens. Without the flag every plain
//! photo gets the same fixed answer.
//!
//! A plan with `more_detectors` is answered with each later detector's boxes: the main detector's
//! two boxes again under that detector's own letterbox (so two detectors give two boxes each), the
//! `det_source` of each, one `det_letterbox` row per detector and no `detector_errors`; a plan with
//! `region` is answered with one box inside each given box. `--stub-decode` answers one detector
//! only: its crops are cut from that detector's boxes, so it refuses a plan with `more_detectors`.
//!
//! A request with `derived` is answered with the names of the files it asks for (`derived_names`)
//! and without `crop_jpegs` and `derivative_jpegs`, as the engine answers; the stub writes no file.
//! It refuses `derived` (`derived_store_missing`) unless it was given a store with
//! [`StubPipeline::with_store`].
//!
//! The live harness steers the stub from outside with `--stub-mode-file`: one word in a file,
//! read at every `ready()` call and at the start of every `process()` call (no health tick, so a
//! change is seen at once). No file, or an empty one, is normal operation.
//!
//! | mode word | effect |
//! |---|---|
//! | `not_ready` | `ready()` is false |
//! | `unavailable` | every photo fails as `ModelServerUnavailable` (gRPC `UNAVAILABLE`) |
//! | `overloaded` | every photo fails as `Overload`, cause `budget` (gRPC `RESOURCE_EXHAUSTED`) |
//! | any other word | every photo fails as `Engine`, naming the word (fail closed) |

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use bytes::Bytes;
use tokio::sync::Notify;

use crate::admission::Overload;
use crate::branches::detect::Detections;
use crate::geometry::{crop_rect, letterbox_geometry, stored_box_rects, undo_letterbox};
use crate::photo::derived_files::{DerivedRequest, DerivedStore};
use crate::photo::read::KeyedRoots;
use crate::pipeline::{ImageInput, Photo, PhotoAnswer, Pipeline, PipelineError, Tensor};
use crate::stub_picture::{self, RenderError, Rendered};
use crate::wire::EnginePlan;
use crate::wire::branch_status::{BranchState, IMAGE_FAILED};
use crate::wire::contract::contract;
use crate::wire::plan::DetectorSpec;
use crate::wire::request::RequestError;
use op_local_file::FileRef;
use std::sync::Arc;

#[path = "stub_detectors.rs"]
mod detectors;
use detectors::{Found, detect_tensor, given_blur_tensor, region_tensor};

const PREFIX: &[u8] = b"stub:";
/// The number of detections the stub finds, and of faces, text lines and vectors it makes.
const DETECTIONS: usize = 2;
/// The stub's photo is this many pixels wide and high (the `size` answer).
const FRAME: (u32, u32) = (96, 64);
/// Width of the frame and crop vectors: the width of the API's `pe_embedding` index field
/// (`encoder_embedding_dim` in `src/config/curation.py`). The real pipeline takes it from the
/// encoder's answer; the stub has no encoder, so it must say the width the API stores.
const ENCODER_DIM: usize = 1024;
/// Width of the face vectors: the API's `embedding` field (`embedding_dim`, same file).
const FACE_DIM: usize = 512;

#[derive(Debug, Default, PartialEq, Eq)]
struct Script {
    fail: Option<String>,
    hold: Option<Duration>,
    stage: Option<&'static str>,
    status: Option<String>,
}

fn script(image: &[u8]) -> Result<Script, PipelineError> {
    let mut out = Script::default();
    let Some(words) = image.strip_prefix(PREFIX) else {
        return Ok(out);
    };
    let bad = |what: String| PipelineError::Engine(format!("stub photo: {what}"));
    let text = std::str::from_utf8(words).map_err(|e| bad(e.to_string()))?;
    for word in text.split(',').filter(|w| !w.is_empty()) {
        let (key, value) = word
            .split_once('=')
            .ok_or_else(|| bad(format!("{word:?} is no key=value")))?;
        match key {
            "fail" => out.fail = Some(value.to_owned()),
            "hold_ms" => {
                let ms: u64 = value
                    .parse()
                    .map_err(|_| bad(format!("hold_ms={value:?}")))?;
                out.hold = Some(Duration::from_millis(ms));
            }
            "stage" => {
                let stage = contract().stages.iter().find(|s| s.as_str() == value);
                out.stage = Some(
                    stage
                        .map(String::as_str)
                        .ok_or_else(|| bad(format!("stage={value:?}")))?,
                );
            }
            "status" => out.status = Some(value.to_owned()),
            other => return Err(bad(format!("unknown word {other:?}"))),
        }
    }
    Ok(out)
}

fn fp32(shape: &[i64], value: f32) -> Tensor {
    let n: i64 = shape.iter().product();
    Tensor::Fp32 {
        shape: shape.to_vec(),
        data: vec![value; usize::try_from(n).unwrap_or(0)],
    }
}

/// `rows` unit-length vectors of width `dim`, each a different direction, so that a search over
/// them has something to rank and the API's L2 normalisation divides by a non-zero norm.
fn vectors(rows: usize, dim: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| (0..dim).map(move |c| if (c + r) % 2 == 0 { 1.0 } else { -1.0 }))
        .collect()
}

fn embeddings(rows: usize, dim: usize) -> Tensor {
    Tensor::Fp32 {
        shape: vec![rows as i64, dim as i64],
        data: vectors(rows, dim),
    }
}

/// The two detections of a frame: boxes in letterboxed input pixels inside the canvas, as the
/// detector's `settle` keeps them, with the rectangles the blur sums read.
fn detections(spec: &DetectorSpec) -> Result<Detections, PipelineError> {
    let (w, h) = (f64::from(FRAME.0), f64::from(FRAME.1));
    let lb = letterbox_geometry(
        i64::from(FRAME.0),
        i64::from(FRAME.1),
        i64::from(spec.input_size),
    )
    .map_err(|e| PipelineError::Engine(format!("stub letterbox: {e}")))?;
    let mut d = Detections {
        boxes: Vec::new(),
        scores: vec![0.9; DETECTIONS],
        classes: vec![1, 2],
        rects: Vec::new(),
        letterbox: lb,
    };
    for [x1, y1, x2, y2] in [[0.1, 0.1, 0.5, 0.6], [0.5, 0.3, 0.9, 0.9]] {
        let canvas = [
            x1 * w * lb.scale + lb.pad_w,
            y1 * h * lb.scale + lb.pad_h,
            x2 * w * lb.scale + lb.pad_w,
            y2 * h * lb.scale + lb.pad_h,
        ];
        d.rects.push(crop_rect(
            undo_letterbox(canvas, lb.scale, (lb.pad_w, lb.pad_h)),
            i64::from(FRAME.0),
            i64::from(FRAME.1),
        ));
        d.boxes.push(canvas.map(|v| v as f32));
    }
    Ok(d)
}

/// Laplacian sums (sum, sum of squares) of a rectangle of `pixels`: a mean response of 8 and a
/// variance of 36, a plausible sharp photo, so `(n * squares - sum^2) / n^2` is positive.
fn sums_of(pixels: i64) -> [i64; 2] {
    [8 * pixels, 100 * pixels]
}

/// The two faces, in frame pixels inside the frame, five landmarks inside each box, and the
/// `[pixels, sum, squares]` rows of their rectangles.
fn face_tensor(name: &str) -> Option<Tensor> {
    let boxes = [[8.0_f32, 8.0, 40.0, 40.0], [48.0, 16.0, 88.0, 56.0]];
    let d = DETECTIONS as i64;
    Some(match name {
        "face_boxes" => Tensor::Fp32 {
            shape: vec![d, 4],
            data: boxes.concat(),
        },
        "face_landmarks" => Tensor::Fp32 {
            shape: vec![d, 10],
            data: boxes
                .iter()
                .flat_map(|[x1, y1, x2, y2]| {
                    let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
                    [
                        cx - 4.0,
                        cy - 4.0,
                        cx + 4.0,
                        cy - 4.0,
                        cx,
                        cy,
                        cx - 3.0,
                        cy + 6.0,
                        cx + 3.0,
                        cy + 6.0,
                    ]
                })
                .collect(),
        },
        "face_blur_sums" => Tensor::Int64 {
            shape: vec![d, 3],
            data: boxes
                .iter()
                .flat_map(|[x1, y1, x2, y2]| {
                    let pixels = ((x2 - x1) * (y2 - y1)) as i64;
                    let [s, q] = sums_of(pixels);
                    [pixels, s, q]
                })
                .collect(),
        },
        _ => return None,
    })
}

/// The stub's value for the tensor `name`; `rows` is the number of crops (the stored boxes, or
/// the stub's detections); `det` the detections of a plan that has the `detect` branch.
fn tensor(
    name: &str,
    rows: usize,
    plan: &EnginePlan,
    det: Option<&Found>,
    given: Option<&[[i64; 4]]>,
    pic: Option<&Rendered>,
) -> Tensor {
    let n = i64::try_from(rows).unwrap_or(0);
    let d = i64::try_from(DETECTIONS).unwrap_or(0);
    let bytes =
        |items: &[&[u8]]| Tensor::Bytes(items.iter().map(|b| Bytes::copy_from_slice(b)).collect());
    if let Some(t) = pic.and_then(|p| p.tensor(name)) {
        return t;
    }
    let frame = pic.map_or(FRAME, |p| p.frame);
    if let Some(t) = det
        .and_then(|det| detect_tensor(name, det, frame))
        .or_else(|| given.and_then(|rects| given_blur_tensor(name, rects, frame)))
        .or_else(|| face_tensor(name))
        .or_else(|| region_tensor(name, rows))
    {
        return t;
    }
    match name {
        "whole_embedding" => Tensor::Fp32 {
            shape: vec![ENCODER_DIM as i64],
            data: vectors(1, ENCODER_DIM),
        },
        "crop_embeddings" => embeddings(rows, ENCODER_DIM),
        "crop_embedded" => Tensor::Bool {
            shape: vec![n],
            data: vec![true; rows],
        },
        "crop_jpegs" => Tensor::Bytes(
            (0..rows)
                .map(|r| Bytes::from([b"\xff\xd8".as_slice(), r.to_string().as_bytes()].concat()))
                .collect(),
        ),
        "face_scores" => fp32(&[d], 0.9),
        "face_overflow" | "ocr_overflow" => Tensor::Int32 {
            shape: vec![1],
            data: vec![0],
        },
        "face_embeddings" => embeddings(DETECTIONS, FACE_DIM),
        "face_embedded" => Tensor::Bool {
            shape: vec![d],
            data: vec![true; DETECTIONS],
        },
        "ocr_quads" => fp32(&[d, 8], 0.0),
        "ocr_texts" => bytes(&[b"STOP".as_slice(), "caf\u{e9}".as_bytes()]),
        "ocr_scores" => fp32(&[d], 0.9),
        "ocr_char_min" => fp32(&[d], 0.8),
        "ocr_det_scores" => fp32(&[d], 0.7),
        "derivative_jpegs" => Tensor::Bytes(
            plan.derivatives
                .iter()
                .map(|r| Bytes::from([b"\xff\xd8".as_slice(), r.name.as_bytes()].concat()))
                .collect(),
        ),
        other => {
            unreachable!("{other} is a branch output of the contract, and the stub knows them all")
        }
    }
}

/// The boxes the photo's objects are cut from, normalised: the stored boxes of the request, or
/// the detections' rectangles over the frame.
fn normalised_boxes(photo: &Photo, det: Option<&Found>, frame: (u32, u32)) -> Vec<[f64; 4]> {
    if let Some(stored) = &photo.boxes {
        return stored.clone();
    }
    let (w, h) = (f64::from(frame.0), f64::from(frame.1));
    det.map_or_else(Vec::new, |d| {
        d.rects()
            .iter()
            .map(|[x1, y1, x2, y2]| {
                [
                    *x1 as f64 / w,
                    *y1 as f64 / h,
                    *x2 as f64 / w,
                    *y2 as f64 / h,
                ]
            })
            .collect()
    })
}

fn plain_answer(photo: &Photo, pic: Option<&Rendered>) -> Result<PhotoAnswer, PipelineError> {
    let plan = &photo.plan;
    if pic.is_some() && !plan.more_detectors.is_empty() {
        return Err(PipelineError::Engine(
            "the stub's decode mode answers one detector: its crops are cut from one detector's boxes"
                .into(),
        ));
    }
    let frame = pic.map_or(FRAME, |p| p.frame);
    let main = match pic {
        Some(p) => p.detections.clone(),
        None => plan.detector.as_ref().map(detections).transpose()?,
    };
    let det = main.map(|d| Found::new(plan, d, frame)).transpose()?;
    let rows = match (pic, &photo.boxes) {
        (Some(p), _) => p.rows(),
        (None, Some(stored)) => stored.len(),
        (None, None) => DETECTIONS * det.as_ref().map_or(1, |f| 1 + f.later.len()),
    };
    let mut outputs = vec![(
        contract().size_output.clone(),
        Tensor::Int32 {
            shape: vec![2],
            data: vec![
                i32::try_from(frame.0).unwrap_or(0),
                i32::try_from(frame.1).unwrap_or(0),
            ],
        },
    )];
    // a request with `derived` has its crops and thumbnails written, not answered
    let answered = |name: &&str| {
        photo.derived.is_none() || !matches!(*name, "crop_jpegs" | "derivative_jpegs")
    };
    let given = photo
        .boxes
        .as_ref()
        .map(|boxes| stored_box_rects(boxes, i64::from(frame.0), i64::from(frame.1)));
    outputs.extend(
        plan.expected_outputs()
            .into_iter()
            .filter(answered)
            .map(|name| {
                let t = tensor(name, rows, plan, det.as_ref(), given.as_deref(), pic);
                (name.to_owned(), t)
            }),
    );
    if let Some(derived) = &photo.derived {
        let names = derived.names(&normalised_boxes(photo, det.as_ref(), frame));
        outputs.push((
            "derived_names".to_owned(),
            Tensor::Bytes(names.into_iter().map(Bytes::from).collect()),
        ));
    }
    Ok(PhotoAnswer {
        status: "ok".into(),
        decode_route: "gpu".into(),
        branches: plan
            .reported()
            .into_iter()
            .map(|b| (b, BranchState::Ok))
            .collect(),
        outputs,
    })
}

fn refused_answer(plan: &EnginePlan, status: String) -> PhotoAnswer {
    PhotoAnswer {
        status,
        decode_route: "none".into(),
        branches: plan
            .reported()
            .into_iter()
            .map(|b| (b, BranchState::Error(IMAGE_FAILED)))
            .collect::<BTreeMap<_, _>>(),
        outputs: Vec::new(),
    }
}

/// What the mode file says (see the module documentation).
#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Normal,
    NotReady,
    Unavailable,
    Overloaded,
    Unknown(String),
}

impl Mode {
    fn parse(word: &str) -> Self {
        match word.trim() {
            "" => Self::Normal,
            "not_ready" => Self::NotReady,
            "unavailable" => Self::Unavailable,
            "overloaded" => Self::Overloaded,
            other => Self::Unknown(other.to_owned()),
        }
    }
}

/// See the module documentation.
pub struct StubPipeline {
    ready: AtomicBool,
    not_ready_file: Option<PathBuf>,
    mode_file: Option<PathBuf>,
    decode: bool,
    wake: Notify,
    roots: Arc<KeyedRoots>,
    store: Option<Arc<DerivedStore>>,
}

impl StubPipeline {
    /// A stub whose health check reports not ready while `not_ready_file` is set and exists.
    pub fn new(not_ready_file: Option<PathBuf>) -> Self {
        Self {
            ready: AtomicBool::new(true),
            not_ready_file,
            mode_file: None,
            decode: false,
            wake: Notify::new(),
            roots: Arc::new(KeyedRoots::none()),
            store: None,
        }
    }

    /// The same stub, reading photos named by a key under `roots` (a file's bytes steer the stub
    /// as a request's do). The read runs on tokio's blocking pool: the stub has no finish pool,
    /// and a stand-in for the contract test is not the product's CPU path.
    #[must_use]
    pub fn with_roots(mut self, roots: KeyedRoots) -> Self {
        self.roots = Arc::new(roots);
        self
    }

    /// The same stub, taking requests that carry `derived` (it answers their file names and writes
    /// nothing).
    #[must_use]
    pub fn with_store(mut self, store: Option<Arc<DerivedStore>>) -> Self {
        self.store = store;
        self
    }

    /// The same stub, steered by the word in `mode_file` (see the module documentation).
    #[must_use]
    pub fn with_mode_file(mut self, mode_file: PathBuf) -> Self {
        self.mode_file = Some(mode_file);
        self
    }

    /// The same stub, answering a photo that is not `stub:` text from its decoded pixels (see
    /// [`crate::stub_picture`]).
    #[must_use]
    pub fn with_decode(mut self) -> Self {
        self.decode = true;
        self
    }

    /// The answer of a photo with no steering: fixed, or from its pixels when decoding is on. The
    /// decode and the vectors run on tokio's blocking pool, as the read does.
    async fn answer(&self, photo: &Photo, image: &Bytes) -> Result<PhotoAnswer, PipelineError> {
        if !self.decode || image.starts_with(PREFIX) {
            return plain_answer(photo, None);
        }
        let (data, plan, boxes) = (image.clone(), photo.plan.clone(), photo.boxes.clone());
        let rendered = tokio::task::spawn_blocking(move || {
            stub_picture::render(&data, &plan, boxes.as_deref(), ENCODER_DIM)
        })
        .await
        .map_err(|e| PipelineError::Engine(format!("stub decode: {e}")))?;
        match rendered {
            Ok(pic) => plain_answer(photo, Some(&pic)),
            Err(RenderError::Corrupt) => Ok(refused_answer(&photo.plan, "corrupt".into())),
            Err(RenderError::Engine(why)) => Err(PipelineError::Engine(why)),
        }
    }

    /// The mode now: a missing file is normal; a file that cannot be read is an error text.
    fn mode(&self) -> Result<Mode, String> {
        let Some(path) = &self.mode_file else {
            return Ok(Mode::Normal);
        };
        match std::fs::read_to_string(path) {
            Ok(word) => Ok(Mode::parse(&word)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Mode::Normal),
            Err(e) => Err(format!("stub mode file {}: {e}", path.display())),
        }
    }

    async fn image_of(&self, photo: &Photo) -> Result<Result<Bytes, &'static str>, PipelineError> {
        let file = match &photo.image {
            ImageInput::Bytes(bytes) => return Ok(Ok(bytes.clone())),
            ImageInput::File(file) => file.clone(),
        };
        let roots = Arc::clone(&self.roots);
        let read = tokio::task::spawn_blocking(move || roots.read(&file))
            .await
            .map_err(|e| PipelineError::Engine(format!("stub read: {e}")))?;
        Ok(read.map_err(|refusal| refusal.status))
    }
}

impl Pipeline for StubPipeline {
    fn ready(&self) -> bool {
        self.ready.load(Ordering::Acquire) && !matches!(self.mode(), Ok(Mode::NotReady) | Err(_))
    }

    fn lost(&self) -> bool {
        false
    }

    fn wake(&self) -> &Notify {
        &self.wake
    }

    async fn check(&self) {
        let blocked = self.not_ready_file.as_ref().is_some_and(|p| p.exists());
        self.ready.store(!blocked, Ordering::Release);
    }

    fn check_source(&self, file: &FileRef) -> Result<(), RequestError> {
        self.roots.check(file)
    }

    fn check_derived(&self, _derived: &DerivedRequest) -> Result<(), RequestError> {
        self.store
            .as_ref()
            .map(|_| ())
            .ok_or_else(RequestError::missing_store)
    }

    async fn process(&self, photo: Photo) -> Result<PhotoAnswer, PipelineError> {
        match self.mode().map_err(PipelineError::Engine)? {
            Mode::Normal | Mode::NotReady => {}
            Mode::Unavailable => {
                self.wake.notify_one();
                return Err(PipelineError::ModelServerUnavailable("stub: mode".into()));
            }
            Mode::Overloaded => {
                return Err(PipelineError::Overload(Overload {
                    cause: "budget".into(),
                    detail: "stub: mode".into(),
                }));
            }
            Mode::Unknown(word) => {
                return Err(PipelineError::Engine(format!(
                    "stub mode file: unknown word {word:?}"
                )));
            }
        }
        let image = match self.image_of(&photo).await? {
            Ok(image) => image,
            Err(status) => return Ok(refused_answer(&photo.plan, status.to_owned())),
        };
        let script = script(&image)?;
        if let Some(hold) = script.hold {
            photo.request.enter(script.stage.unwrap_or("detect"));
            tokio::time::sleep(hold).await;
        }
        match script.fail.as_deref() {
            None => {}
            Some("overload") => {
                return Err(PipelineError::Overload(Overload {
                    cause: "budget".into(),
                    detail: "stub".into(),
                }));
            }
            Some("unavailable") => {
                self.wake.notify_one();
                return Err(PipelineError::ModelServerUnavailable("stub: down".into()));
            }
            Some("context_lost") => return Err(PipelineError::ContextLost("stub: lost".into())),
            Some("internal") => return Err(PipelineError::Engine("stub failure".into())),
            Some(other) => {
                return Err(PipelineError::Engine(format!("stub photo: fail={other:?}")));
            }
        }
        Ok(match script.status {
            Some(status) => refused_answer(&photo.plan, status),
            None => self.answer(&photo, &image).await?,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Instant;

    use super::*;
    use crate::admission::RequestClock;
    use crate::pipeline::RequestState;
    use crate::wire::parse_plan;

    const FRAME: &str = r#"{"version": 1, "branches": ["detect", "embed_frame"], "detector": {"model": "d", "input_size": 640, "letterbox_fill": 114}, "embed": {"model": "pe", "size": 336}}"#;
    const INGEST: &str = r#"{"version": 1, "branches": ["detect", "embed_frame", "embed_crops"], "crops": "inline", "detector": {"model": "d", "input_size": 640, "letterbox_fill": 114}, "embed": {"model": "pe", "size": 336}, "crop_embed": {"model": "c", "size": 224, "batch": 32}}"#;

    fn photo(image: &[u8], plan: &str, boxes: Option<Vec<[f64; 4]>>) -> Photo {
        let clock = RequestClock::start(Instant::now(), 30.0);
        Photo {
            image: ImageInput::Bytes(Bytes::copy_from_slice(image)),
            plan: parse_plan(plan.as_bytes(), boxes.is_some(), false).expect("plan"),
            boxes,
            derived: None,
            request: Arc::new(RequestState::new(clock)),
        }
    }

    #[tokio::test]
    async fn a_plain_photo_gets_every_tensor_of_its_plan_with_the_contracts_types() {
        let stub = StubPipeline::new(None);
        for plan in [FRAME, INGEST] {
            let p = photo(b"\xff\xd8x", plan, None);
            let expected = p.plan.expected_outputs();
            let answer = stub.process(p).await.expect("answer");
            assert_eq!(
                (answer.status.as_str(), answer.decode_route.as_str()),
                ("ok", "gpu")
            );
            let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
            assert_eq!(names[0], "size");
            assert_eq!(&names[1..], expected.as_slice());
            for (name, tensor) in &answer.outputs {
                let declared = contract().tensor(name).expect("a protocol tensor");
                assert_eq!(tensor.datatype(), declared.datatype, "{name}");
            }
        }
    }

    #[tokio::test]
    async fn given_boxes_get_the_frames_blur_row_then_one_per_box() {
        const BOXES: &str = r#"{"version": 1, "branches": ["embed_crops"], "crops": "inline", "crop_embed": {"model": "c", "size": 224, "batch": 32}}"#;
        let stub = StubPipeline::new(None);
        let boxes = vec![[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]];
        let answer = stub
            .process(photo(b"\xff\xd8x", BOXES, Some(boxes)))
            .await
            .expect("answer");
        let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "size",
                "crop_embeddings",
                "crop_embedded",
                "blur_sums",
                "crop_jpegs"
            ]
        );
        let Some((_, Tensor::Int64 { shape, data })) =
            answer.outputs.iter().find(|(n, _)| n == "blur_sums")
        else {
            panic!("blur_sums is INT64")
        };
        assert_eq!(shape, &vec![3, 3]);
        let pixels: Vec<i64> = data.chunks(3).map(|r| r[0]).collect();
        let (w, h) = (i64::from(super::FRAME.0), i64::from(super::FRAME.1));
        assert_eq!(pixels, [w * h, (w / 2) * (h / 2), (w / 2) * (h / 2)]);
    }

    /// What the API does with an answer (`src/services/curation/ingest_gpu_decode.py`): it
    /// divides by the blur pixel counts, L2-normalises the vectors and stores them in indexes of
    /// fixed width, and indexes the crop JPEGs by detection row.
    #[tokio::test]
    async fn a_plain_answer_is_one_the_api_can_store() {
        let stub = StubPipeline::new(None);
        for plan in [FRAME, INGEST] {
            let answer = stub
                .process(photo(b"\xff\xd8x", plan, None))
                .await
                .expect("answer");
            let get = |name: &str| {
                answer
                    .outputs
                    .iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, t)| t)
            };
            let Some(Tensor::Int32 { data: size, .. }) = get("size") else {
                panic!("size")
            };
            let (w, h) = (i64::from(size[0]), i64::from(size[1]));
            let Some(Tensor::Fp32 { data: whole, .. }) = get("whole_embedding") else {
                panic!("whole_embedding")
            };
            assert_eq!(whole.len(), 1024, "the width of the pe_embedding index");
            assert!(
                whole.iter().any(|v| *v != 0.0),
                "a zero vector has no direction"
            );
            let Some(Tensor::Int64 { shape, data: blur }) = get("blur_sums") else {
                panic!("blur_sums")
            };
            let detections = usize::try_from(shape[0]).expect("rows") - 1;
            for (i, row) in blur.chunks(3).enumerate() {
                let [n, total, squares] = [row[0], row[1], row[2]];
                assert!(n > 0, "row {i}: the API divides by the pixel count");
                assert!(n <= w * h, "row {i}: more pixels than the frame has");
                assert!(
                    n * squares - total * total > 0,
                    "row {i}: a flat photo, no variance"
                );
            }
            let Some(Tensor::Fp64 { data: lb, .. }) = get("letterbox") else {
                panic!("letterbox")
            };
            let canvas = 640.0;
            let Some(Tensor::Fp32 { data: boxes, .. }) = get("det_boxes") else {
                panic!("det_boxes")
            };
            assert_eq!(boxes.len(), 4 * detections);
            for b in boxes.chunks(4) {
                assert!(b[0] < b[2] && b[1] < b[3], "{b:?} is empty");
                assert!(
                    b.iter().all(|v| (0.0..=canvas).contains(&f64::from(*v))),
                    "{b:?} is outside the canvas"
                );
                assert!(
                    f64::from(b[0]) >= lb[1] && f64::from(b[1]) >= lb[2] - 1e-3,
                    "{b:?} is in the padding"
                );
            }
            let Some(Tensor::Fp32 { shape, data }) = get("crop_embeddings") else {
                continue;
            };
            assert_eq!(shape, &vec![detections as i64, 1024]);
            assert!(data.iter().any(|v| *v != 0.0));
            let Some(Tensor::Bytes(jpegs)) = get("crop_jpegs") else {
                panic!("crop_jpegs")
            };
            assert_eq!(
                jpegs.len(),
                detections,
                "the API indexes the JPEGs by detection row"
            );
        }
    }

    #[tokio::test]
    async fn the_rows_follow_the_stored_boxes_or_the_two_detections() {
        let stub = StubPipeline::new(None);
        let plan = r#"{"version": 1, "branches": ["embed_crops"], "crop_embed": {"model": "c", "size": 224, "batch": 32}, "crops": "inline"}"#;
        let rows = vec![[0.1, 0.1, 0.5, 0.5]; 3];
        let answer = stub
            .process(photo(b"x", plan, Some(rows)))
            .await
            .expect("answer");
        let get = |name: &str| {
            answer
                .outputs
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, t)| t.clone())
                .expect(name)
        };
        assert_eq!(
            get("crop_embeddings"),
            Tensor::Fp32 {
                shape: vec![3, 1024],
                data: vectors(3, 1024)
            }
        );
        let Tensor::Bytes(jpegs) = get("crop_jpegs") else {
            panic!("bytes")
        };
        assert_eq!(jpegs.len(), 3, "one crop JPEG per stored box");
        let answer = stub
            .process(photo(b"x", INGEST, None))
            .await
            .expect("answer");
        let Some((_, Tensor::Fp32 { shape, .. })) =
            answer.outputs.iter().find(|(n, _)| n == "crop_embeddings")
        else {
            panic!("crop_embeddings");
        };
        assert_eq!(shape, &vec![2, 1024]);
    }

    #[test]
    fn the_scripts_in_the_image_are_read() {
        assert_eq!(script(b"\xff\xd8").expect("plain"), Script::default());
        let s =
            script(b"stub:fail=overload,hold_ms=40,stage=embed_pe,status=corrupt").expect("script");
        assert_eq!(s.fail.as_deref(), Some("overload"));
        assert_eq!(s.hold, Some(Duration::from_millis(40)));
        assert_eq!(s.stage, Some("embed_pe"));
        assert_eq!(s.status.as_deref(), Some("corrupt"));
        for bad in [
            &b"stub:nonsense"[..],
            b"stub:hold_ms=x",
            b"stub:stage=nope",
            b"stub:what=1",
        ] {
            assert!(
                matches!(script(bad), Err(PipelineError::Engine(_))),
                "{bad:?}"
            );
        }
    }

    #[tokio::test]
    async fn each_failure_word_is_its_error_class() {
        let stub = StubPipeline::new(None);
        let fail = |word: &'static str| {
            let stub = &stub;
            async move {
                stub.process(photo(format!("stub:fail={word}").as_bytes(), FRAME, None))
                    .await
                    .expect_err(word)
            }
        };
        assert!(matches!(fail("overload").await, PipelineError::Overload(_)));
        assert!(matches!(
            fail("unavailable").await,
            PipelineError::ModelServerUnavailable(_)
        ));
        assert!(matches!(
            fail("context_lost").await,
            PipelineError::ContextLost(_)
        ));
        assert!(matches!(fail("internal").await, PipelineError::Engine(_)));
    }

    #[tokio::test]
    async fn a_refused_photo_reports_image_failed_for_every_branch_and_no_tensor() {
        let answer = StubPipeline::new(None)
            .process(photo(b"stub:status=corrupt", INGEST, None))
            .await
            .expect("answer");
        assert_eq!(
            (answer.status.as_str(), answer.decode_route.as_str()),
            ("corrupt", "none")
        );
        assert!(answer.outputs.is_empty());
        assert_eq!(answer.branches.len(), 3);
        assert!(
            answer
                .branches
                .values()
                .all(|b| *b == BranchState::Error(IMAGE_FAILED))
        );
    }

    #[tokio::test]
    async fn a_held_photo_is_in_the_named_stage_and_a_failed_call_wakes_the_health_tick() {
        let stub = Arc::new(StubPipeline::new(None));
        let p = photo(b"stub:hold_ms=300,stage=embed_pe", FRAME, None);
        let state = Arc::clone(&p.request);
        let running = tokio::spawn({
            let stub = Arc::clone(&stub);
            async move { stub.process(p).await }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(state.stage(), "embed_pe");
        running.await.expect("joined").expect("answered");
        let waiting = tokio::time::timeout(Duration::from_millis(50), stub.wake().notified()).await;
        assert!(waiting.is_err(), "no call failed yet");
        let _ = stub
            .process(photo(b"stub:fail=unavailable", FRAME, None))
            .await;
        tokio::time::timeout(Duration::from_secs(1), stub.wake().notified())
            .await
            .expect("woken");
    }

    #[tokio::test]
    async fn readiness_follows_the_file_when_the_health_tick_reads_it() {
        let file = std::env::temp_dir().join(format!("fe-stub-notready-{}", std::process::id()));
        let _ = std::fs::remove_file(&file);
        let stub = StubPipeline::new(Some(file.clone()));
        assert!(stub.ready());
        std::fs::write(&file, b"").expect("create");
        assert!(
            stub.ready(),
            "readiness is one atomic: it changes when the tick has probed"
        );
        stub.check().await;
        assert!(!stub.ready());
        std::fs::remove_file(&file).expect("remove");
        stub.check().await;
        assert!(stub.ready());
        assert!(!stub.lost());
    }

    const DERIVED: &str = r#"{"crops": true, "cuts": [{"box": [0.1, 0.2, 0.5, 0.6], "max_side": 0, "min_side": 0, "pad": 0.5}], "dir": "projects/12/derived", "image_id": "0123456789abcdef0123456789abcdef", "renditions": ["grid_360"]}"#;

    fn photo_asking(plan: &str, boxes: Option<Vec<[f64; 4]>>) -> Photo {
        let request = crate::wire::derived::parse_derived(DERIVED.as_bytes()).expect("derived");
        Photo {
            image: ImageInput::Bytes(Bytes::from_static(b"\xff\xd8x")),
            plan: parse_plan(plan.as_bytes(), boxes.is_some(), request.has_work()).expect("plan"),
            boxes,
            derived: Some(request),
            request: Arc::new(RequestState::new(RequestClock::start(Instant::now(), 30.0))),
        }
    }

    fn names_of(answer: &PhotoAnswer) -> Vec<String> {
        let Some((_, Tensor::Bytes(items))) =
            answer.outputs.iter().find(|(n, _)| n == "derived_names")
        else {
            panic!("no derived_names in {:?}", answer.outputs);
        };
        items
            .iter()
            .map(|b| String::from_utf8(b.to_vec()).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn a_request_with_derived_is_answered_with_the_names_and_without_the_jpegs() {
        let stub = StubPipeline::new(None);
        let answer = stub
            .process(photo_asking(INGEST, None))
            .await
            .expect("answer");
        let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
        assert!(!names.contains(&"crop_jpegs"));
        assert_eq!(names.last(), Some(&"derived_names"));
        // two detections, then the one cut, then the thumbnail
        let written = names_of(&answer);
        assert_eq!(written.len(), 4);
        assert_eq!(
            &written[2..],
            [
                crate::photo::derived_files::crop_name([0.1, 0.2, 0.5, 0.6], 0.5, 0, 0),
                "grid_360.jpg".to_owned()
            ]
        );
    }

    #[tokio::test]
    async fn stored_boxes_are_what_the_plain_crops_are_cut_from() {
        let stub = StubPipeline::new(None);
        let boxes = vec![[0.0, 0.0, 0.5, 0.5]];
        let answer = stub
            .process(photo_asking(
                r#"{"version": 1, "branches": ["embed_crops"], "crop_embed": {"model": "c", "size": 224, "batch": 32}}"#,
                Some(boxes.clone()),
            ))
            .await
            .expect("answer");
        let written = names_of(&answer);
        assert_eq!(
            written[0],
            crate::photo::derived_files::crop_name(boxes[0], 0.0, 0, 0)
        );
        assert_eq!(written.len(), 3);
    }

    #[tokio::test]
    async fn a_plan_with_no_branch_decodes_and_names_without_a_model() {
        let stub = StubPipeline::new(None);
        let answer = stub
            .process(photo_asking(r#"{"version": 1, "branches": []}"#, None))
            .await
            .expect("answer");
        assert_eq!(answer.status, "ok");
        assert!(answer.branches.is_empty());
        // no detector and no stored boxes: the plain crops have nothing to cut
        assert_eq!(names_of(&answer).len(), 2);
    }

    #[test]
    fn a_stub_without_a_store_refuses_derived_and_names_the_setting() {
        let request = crate::wire::derived::parse_derived(DERIVED.as_bytes()).expect("derived");
        let refusal = StubPipeline::new(None)
            .check_derived(&request)
            .expect_err("no store");
        assert_eq!(
            refusal.to_string(),
            "derived_store_missing: 'OP_STORAGE_URL'"
        );
    }
}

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
//! is not ready. The health tick reads it, as it probes the context in the real pipeline.
//!
//! With `--stub-decode` a photo that is not `stub:` text is decoded and answered from its pixels
//! ([`crate::stub_picture`]): its real size, one detection, vectors that follow its colours, real
//! crop files, and the status `corrupt` for bytes no decoder opens. Without the flag every plain
//! photo gets the same fixed answer.
//!
//! A plan with `more_detectors` is answered with each later detector's boxes: the main detector's
//! two boxes again under that detector's own letterbox (so two detectors give two boxes each), the
//! `det_source` of each, one `det_letterbox` row per detector and no `detector_errors`; a plan with
//! `region` is answered with one box inside each given box, and one with `classify_crops` with the
//! first `top_k` classes of every box. `--stub-decode` answers one detector
//! only: its crops are cut from that detector's boxes, so it refuses a plan with `more_detectors`.
//!
//! A request with `derived` is answered with the names of the files it asks for (`derived_names`)
//! and without `crop_jpegs` and `derivative_jpegs`, as the engine answers, and the stub writes
//! each of those files to the store as a tiny valid JPEG, through the engine's own write
//! ([`DerivedStore::write`]); a failed write answers the photo `derived_failed`. The same answer
//! carries a `thumbhash`: the ThumbHash of a flat grey picture. It refuses
//! `derived` (`derived_store_missing`) unless it was given a store with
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
use gpu_frame::OutputTensor;
use tokio::sync::Notify;

use crate::admission::Overload;
use crate::branches::derivatives::{Pixels, thumbhash, thumbhash_output};
use crate::branches::detect::Detections;
use crate::branches::faces::region;
use crate::branches::{colour_names, crops, signals};
use crate::geometry::{crop_rect, letterbox_geometry, stored_box_rects, undo_letterbox};
use crate::photo::cut::plain_boxes;
use crate::photo::derived_files::{DerivedRequest, DerivedStore, WriteError};
use crate::photo::read::KeyedRoots;
use crate::pipeline::{
    ImageInput, Photo, PhotoAnswer, Pipeline, PipelineError, Tensor, TensorCall,
};
use crate::repository::ModelRepository;
use crate::stub_picture::{self, RenderError, Rendered};
use crate::wire::EnginePlan;
use crate::wire::branch_status::{BranchState, IMAGE_FAILED};
use crate::wire::contract::{TensorModel, contract};
use crate::wire::plan::DetectorSpec;
use crate::wire::request::RequestError;
use op_local_file::FileRef;
use op_storage::keys::DerivedKind;
use std::sync::Arc;

#[path = "stub_detectors.rs"]
mod detectors;
use detectors::{
    Found, classify_tensor, detect_tensor, given_rect_tensor, obb_tensor, pose_tensor,
    region_tensor,
};

const PREFIX: &[u8] = b"stub:";
/// The number of detections the stub finds, and of faces, text lines and vectors it makes.
const DETECTIONS: usize = 2;
/// The stub's photo is this many pixels wide and high (the `size` answer).
const FRAME: (u32, u32) = (96, 64);
/// The orientation a photo with no pixels to read answers as `frame` (`tests/native/engines.py` `STUB_FRAME`).
const STORED_ORDER: u32 = 1;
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

/// Dark and bright counts of a rectangle of `pixels`: one grey value in 16 dark and one in 32 bright.
fn exposure_of(pixels: i64) -> [i64; 2] {
    [pixels / 16, pixels / 32]
}

/// The `quality_sums` of the stub's photo: the Laplacian sums of a plausible sharp photo
/// ([`sums_of`]) and its exposure counts ([`exposure_of`]).
fn quality_tensor(frame: (u32, u32)) -> Tensor {
    let pixels = i64::from(frame.0) * i64::from(frame.1);
    let [sum, squares] = sums_of(pixels);
    let [dark, bright] = exposure_of(pixels);
    Tensor::Int64 {
        shape: vec![1, 5],
        data: vec![pixels, sum, squares, dark, bright],
    }
}

/// The `colour_counts` of the stub's photo: half of its pixels red and the rest blue, in the whole
/// picture and in its centre box alike, nothing unnamed.
fn colour_tensor(frame: (u32, u32)) -> Tensor {
    let (x0, x1, y0, y1) = colour_names::centre_box(frame.0, frame.1);
    let row = |pixels: i64| {
        let mut row = vec![0; colour_names::CLASSES];
        row[3] = pixels / 2;
        row[7] = pixels - pixels / 2;
        row
    };
    let whole = row(i64::from(frame.0) * i64::from(frame.1));
    let centre = row(i64::from(x1 - x0) * i64::from(y1 - y0));
    Tensor::Int64 {
        shape: vec![2, colour_names::CLASSES as i64],
        data: [whole, centre].concat(),
    }
}

/// The `sharpness_grid` of the stub's photo: every cell of the frame's grid with the Laplacian sums
/// of [`sums_of`] for its pixels (`signals::grid_of`).
fn grid_tensor(frame: (u32, u32)) -> Tensor {
    let lap: Vec<[i64; 2]> = signals::grid_rects(frame.0, frame.1)
        .iter()
        .map(|[x1, y1, x2, y2]| sums_of((x2 - x1) * (y2 - y1)))
        .collect();
    match signals::grid_of(frame.0, frame.1, &lap) {
        Ok(grid) => Tensor::Int64 {
            shape: vec![
                i64::from(grid.rows),
                i64::from(grid.cols),
                signals::GRID_SUMS as i64,
            ],
            data: grid.cells.concat(),
        },
        Err(e) => unreachable!("one pair per cell of the stub frame: {e}"),
    }
}

/// The stub's faces: two in frame pixels inside the frame, five landmarks around each centre, at
/// 0.9; then, as the engine answers `faces.regions`, one template face per region at 0
/// (`branches/faces/region.rs`).
fn stub_faces(plan: &EnginePlan, frame: (u32, u32)) -> Vec<(f32, [f32; 4], [f32; 10])> {
    let boxes = [[8.0_f32, 8.0, 40.0, 40.0], [48.0, 16.0, 88.0, 56.0]];
    let mut faces: Vec<(f32, [f32; 4], [f32; 10])> = boxes
        .iter()
        .map(|&[x1, y1, x2, y2]| {
            let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
            let points = [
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
            ];
            (0.9, [x1, y1, x2, y2], points)
        })
        .collect();
    let regions = plan
        .faces
        .as_ref()
        .map_or(&[][..], |f| f.regions.as_slice());
    for r in regions {
        let (b, points) = region::template_face(r, i64::from(frame.0), i64::from(frame.1));
        faces.push((0.0, b, points));
    }
    faces
}

/// The face tensors of the stub's faces, and the `[pixels, sum, squares]` rows of their boxes.
fn face_tensor(name: &str, plan: &EnginePlan, frame: (u32, u32)) -> Option<Tensor> {
    let faces = stub_faces(plan, frame);
    let n = faces.len();
    let d = n as i64;
    Some(match name {
        "face_boxes" => Tensor::Fp32 {
            shape: vec![d, 4],
            data: faces.iter().flat_map(|f| f.1).collect(),
        },
        "face_landmarks" => Tensor::Fp32 {
            shape: vec![d, 10],
            data: faces.iter().flat_map(|f| f.2).collect(),
        },
        "face_scores" => Tensor::Fp32 {
            shape: vec![d],
            data: faces.iter().map(|f| f.0).collect(),
        },
        "face_blur_sums" => Tensor::Int64 {
            shape: vec![d, 3],
            data: faces
                .iter()
                .flat_map(|(_, [x1, y1, x2, y2], _)| {
                    let pixels = ((x2 - x1) * (y2 - y1)) as i64;
                    let [s, q] = sums_of(pixels);
                    [pixels, s, q]
                })
                .collect(),
        },
        "face_embeddings" => embeddings(n, FACE_DIM),
        "face_embedded" => Tensor::Bool {
            shape: vec![d],
            data: vec![true; n],
        },
        _ => return None,
    })
}

/// The `expressions` tensors: one row per face (the plan's `given` faces, else the stub's faces),
/// `[0.25, 0.75]` for a face with the detector's points and NaN (not judged) for one without.
fn expression_tensor(name: &str, plan: &EnginePlan, frame: (u32, u32)) -> Option<Tensor> {
    let judged: Vec<bool> = match plan.expressions.as_ref().and_then(|e| e.given.as_ref()) {
        Some(given) => given.iter().map(|g| g.landmarks.is_some()).collect(),
        None => vec![true; stub_faces(plan, frame).len()],
    };
    let n = judged.len() as i64;
    Some(match name {
        "face_expressions" => Tensor::Fp32 {
            shape: vec![n, 2],
            data: judged
                .iter()
                .flat_map(|j| if *j { [0.25, 0.75] } else { [f32::NAN; 2] })
                .collect(),
        },
        "face_expressed" => Tensor::Bool {
            shape: vec![n],
            data: judged,
        },
        _ => return None,
    })
}

/// One quad per stub line, in frame pixels as the engine answers: the 10% to 90% rectangle of the
/// frame, corners clockwise from the top left.
fn ocr_quads(frame: (u32, u32)) -> Tensor {
    let (w, h) = (frame.0 as f32, frame.1 as f32);
    let quad = [
        0.1 * w,
        0.1 * h,
        0.9 * w,
        0.1 * h,
        0.9 * w,
        0.9 * h,
        0.1 * w,
        0.9 * h,
    ];
    Tensor::Fp32 {
        shape: vec![DETECTIONS as i64, 8],
        data: quad.repeat(DETECTIONS),
    }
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
        .or_else(|| given.and_then(|rects| given_rect_tensor(name, rects, frame)))
        .or_else(|| face_tensor(name, plan, frame))
        .or_else(|| expression_tensor(name, plan, frame))
        .or_else(|| region_tensor(name, rows))
        .or_else(|| pose_tensor(name))
        .or_else(|| obb_tensor(name))
        .or_else(|| classify_tensor(name, rows, plan))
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
        "face_overflow" | "ocr_overflow" => Tensor::Int32 {
            shape: vec![1],
            data: vec![0],
        },
        "ocr_quads" => ocr_quads(frame),
        "ocr_texts" => bytes(&[b"STOP".as_slice(), "caf\u{e9}".as_bytes()]),
        "ocr_scores" => fp32(&[d], 0.9),
        "ocr_char_min" => fp32(&[d], 0.8),
        "ocr_det_scores" => fp32(&[d], 0.7),
        "quality_sums" => quality_tensor(frame),
        "colour_counts" => colour_tensor(frame),
        "sharpness_grid" => grid_tensor(frame),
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
    let frame_boxes = det.map_or_else(Vec::new, Found::frame_boxes);
    plain_boxes(photo.boxes.as_deref(), &frame_boxes, frame)
}

/// The answer of a photo with no steering, and the derived files its request asks for.
fn plain_answer(
    photo: &Photo,
    pic: Option<&Rendered>,
) -> Result<(PhotoAnswer, Vec<(DerivedKind, String)>), PipelineError> {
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
    // a plan with `pose` or `obb` and no detector cuts its crops from what the stub finds: nothing
    let own_only = pic.is_none() && det.is_none() && (plan.runs("pose") || plan.runs("obb"));
    let rows = match (pic, &photo.boxes) {
        (Some(p), _) => p.rows(),
        (None, Some(stored)) => stored.len(),
        (None, None) if own_only => 0,
        (None, None) => DETECTIONS * det.as_ref().map_or(1, |f| 1 + f.later.len()),
    };
    let orientation = pic.map_or(STORED_ORDER, |p| p.orientation);
    let mut outputs = vec![
        (
            contract().size_output.clone(),
            Tensor::Int32 {
                shape: vec![2],
                data: vec![
                    i32::try_from(frame.0).unwrap_or(0),
                    i32::try_from(frame.1).unwrap_or(0),
                ],
            },
        ),
        (
            "frame".to_owned(),
            Tensor::Int32 {
                shape: vec![1],
                data: vec![i32::try_from(orientation).unwrap_or(1)],
            },
        ),
    ];
    // a request with `derived` has its crops and thumbnails written, not answered
    let answered = |name: &&str| {
        photo.derived.is_none() || !matches!(*name, "crop_jpegs" | "derivative_jpegs")
    };
    let given = match &photo.boxes {
        Some(boxes) => Some(stored_box_rects(
            boxes,
            i64::from(frame.0),
            i64::from(frame.1),
        )),
        None if own_only => Some(Vec::new()),
        None => None,
    };
    outputs.extend(
        plan.expected_outputs()
            .into_iter()
            .filter(answered)
            .map(|name| {
                let t = tensor(name, rows, plan, det.as_ref(), given.as_deref(), pic);
                (name.to_owned(), t)
            }),
    );
    let files = photo.derived.as_ref().map_or_else(Vec::new, |d| {
        d.files(&normalised_boxes(photo, det.as_ref(), frame))
    });
    if photo.derived.is_some() {
        outputs.push((
            "derived_names".to_owned(),
            Tensor::Bytes(files.iter().map(|(_, n)| Bytes::from(n.clone())).collect()),
        ));
        outputs.extend(grey_placeholder().map(thumbhash_output));
    }
    let answer = PhotoAnswer {
        status: "ok".into(),
        decode_route: "gpu".into(),
        branches: plan
            .reported()
            .into_iter()
            .map(|b| (b, BranchState::Ok))
            .collect(),
        outputs,
    };
    Ok((answer, files))
}

/// The stub's placeholder: the ThumbHash of a flat mid-grey picture.
fn grey_placeholder() -> Option<Vec<u8>> {
    thumbhash(&Pixels {
        size: (8, 8),
        rgb: vec![128; 8 * 8 * 3],
    })
}

/// A valid JPEG of a few pixels: what the stub writes for every derived file.
fn tiny_jpeg() -> Result<Bytes, PipelineError> {
    let side = 8;
    let mut encoder = crops::encoder(90).map_err(PipelineError::Engine)?;
    let pixels = vec![128; side * side * 3];
    crops::encode(&mut encoder, &pixels, side, side)
        .map(Bytes::from)
        .map_err(PipelineError::Engine)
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
    repository: Option<Arc<dyn ModelRepository>>,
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
            repository: None,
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

    /// The same stub, taking requests that carry `derived`: it writes their files to `store` and
    /// answers their names.
    #[must_use]
    pub fn with_store(mut self, store: Option<Arc<DerivedStore>>) -> Self {
        self.store = store;
        self
    }

    /// The same stub, serving `repository` for the repository calls (index, load, unload, model
    /// config and readiness), as the real engine does; without one they answer `UNIMPLEMENTED`.
    #[must_use]
    pub fn with_repository(mut self, repository: Arc<dyn ModelRepository>) -> Self {
        self.repository = Some(repository);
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
            return self.written(photo, plain_answer(photo, None)?).await;
        }
        let (data, plan, boxes) = (image.clone(), photo.plan.clone(), photo.boxes.clone());
        let rendered = tokio::task::spawn_blocking(move || {
            stub_picture::render(&data, &plan, boxes.as_deref(), ENCODER_DIM)
        })
        .await
        .map_err(|e| PipelineError::Engine(format!("stub decode: {e}")))?;
        match rendered {
            Ok(pic) => self.written(photo, plain_answer(photo, Some(&pic))?).await,
            Err(RenderError::Corrupt) => Ok(refused_answer(&photo.plan, "corrupt".into())),
            Err(RenderError::Engine(why)) => Err(PipelineError::Engine(why)),
        }
    }

    /// The answer once the request's derived files are in the store (none without a store: the
    /// front refuses such a request before it reaches the stub).
    async fn written(
        &self,
        photo: &Photo,
        (answer, files): (PhotoAnswer, Vec<(DerivedKind, String)>),
    ) -> Result<PhotoAnswer, PipelineError> {
        let (Some(store), Some(request)) = (&self.store, &photo.derived) else {
            return Ok(answer);
        };
        let jpeg = tiny_jpeg()?;
        for (kind, name) in files {
            match store.write(request, kind, &name, jpeg.clone()).await {
                Ok(()) => {}
                Err(e @ WriteError::Store(_)) => {
                    tracing::warn!("{e}");
                    return Ok(refused_answer(&photo.plan, "derived_failed".into()));
                }
                Err(e @ WriteError::Key(_)) => return Err(PipelineError::Engine(e.to_string())),
            }
        }
        Ok(answer)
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
        let store = self.store.as_ref().map(|s| &s.durable);
        if let Some(bucket) = roots.bucket_store(&file, store) {
            return Ok(roots
                .read_stored(bucket, &file)
                .await
                .map_err(|refusal| refusal.status));
        }
        let read = tokio::task::spawn_blocking(move || roots.read(&file))
            .await
            .map_err(|e| PipelineError::Engine(format!("stub read: {e}")))?;
        Ok(read.map_err(|refusal| refusal.status))
    }
}

/// The stub's answer to a tensor call: each row of the first input is summed byte by byte, and
/// element `column` of the row's output is `(sum + column) % 97` (an `INT32` output as that
/// integer, an `FP32` one over 97), in the output's declared shape. A free output dimension (the
/// OCR maps and recogniser steps) is the first input's dimension in the same place counted from
/// the end, so a detector's map has the size of its image. The numbers follow the bytes the request
/// carried, so a test sees whether the tensor arrived whole and in order.
fn tensor_answer(
    model: &TensorModel,
    call: &TensorCall,
) -> Result<Vec<OutputTensor>, PipelineError> {
    let engine = |why: String| PipelineError::Engine(format!("stub tensor model: {why}"));
    let input = call
        .inputs
        .first()
        .ok_or_else(|| engine("no input".into()))?;
    let rows = usize::try_from(input.shape.first().copied().unwrap_or(0))
        .ok()
        .filter(|rows| *rows > 0)
        .ok_or_else(|| engine("no rows".into()))?;
    let row_bytes = input.data.len() / rows;
    call.outputs
        .iter()
        .map(|name| {
            let declared = model
                .outputs
                .iter()
                .find(|d| &d.name == name)
                .ok_or_else(|| engine(format!("unknown output {name}")))?;
            let mut shape = vec![i64::try_from(rows).map_err(|e| engine(e.to_string()))?];
            for (at, &dim) in declared.shape.iter().enumerate() {
                shape.push(if dim >= 0 {
                    dim
                } else {
                    let from_end = declared.shape.len() - at;
                    input
                        .shape
                        .len()
                        .checked_sub(from_end)
                        .and_then(|k| input.shape.get(k))
                        .copied()
                        .ok_or_else(|| engine(format!("{name}: no input dimension to follow")))?
                });
            }
            let width = usize::try_from(shape[1..].iter().product::<i64>())
                .map_err(|e| engine(e.to_string()))?;
            let mut data = Vec::with_capacity(rows * width * 4);
            for row in input.data.chunks(row_bytes.max(1)) {
                let seed: usize = row.iter().map(|b| usize::from(*b)).sum();
                for column in 0..width {
                    let value = u8::try_from((seed + column) % 97).unwrap_or(0);
                    match declared.datatype.as_str() {
                        "FP32" => data.extend_from_slice(&(f32::from(value) / 97.0).to_le_bytes()),
                        "INT32" => data.extend_from_slice(&i32::from(value).to_le_bytes()),
                        other => {
                            return Err(engine(format!("{name}: no stub answer of {other}")));
                        }
                    }
                }
            }
            Ok(OutputTensor {
                name: name.clone(),
                datatype: declared.datatype.clone(),
                shape,
                data: Bytes::from(data),
            })
        })
        .collect()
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
        self.roots
            .check(file, self.store.as_ref().map(|s| &s.durable))
    }

    fn check_derived(&self, _derived: &DerivedRequest) -> Result<(), RequestError> {
        self.store
            .as_ref()
            .map(|_| ())
            .ok_or_else(RequestError::missing_store)
    }

    fn repository(&self) -> Option<Arc<dyn ModelRepository>> {
        self.repository.clone()
    }

    fn tensor_model_ready(&self, model: &str) -> bool {
        let loaded = || self.repository.as_ref().is_some_and(|r| r.is_ready(model));
        if contract().tensor_model(model).is_none() {
            return loaded();
        }
        self.repository.is_none() || loaded()
    }

    async fn infer_tensors(&self, call: TensorCall) -> Result<Vec<OutputTensor>, PipelineError> {
        match self.mode().map_err(PipelineError::Engine)? {
            Mode::Normal | Mode::NotReady => {}
            Mode::Unavailable => {
                return Err(PipelineError::ModelServerUnavailable("stub: mode".into()));
            }
            Mode::Overloaded => {
                return Err(PipelineError::Overload(Overload {
                    cause: "model".into(),
                    detail: "stub: mode".into(),
                }));
            }
            Mode::Unknown(word) => {
                return Err(PipelineError::Engine(format!(
                    "stub mode file: unknown word {word:?}"
                )));
            }
        }
        let held;
        let model = if let Some(shipped) = contract().tensor_model(&call.model) {
            shipped
        } else {
            let from_repository = match &self.repository {
                Some(repository) => repository.tensor_model(&call.model).await,
                None => Ok(None),
            };
            held = from_repository
                .map_err(|e| PipelineError::Engine(format!("stub tensor model: {e}")))?
                .ok_or_else(|| {
                    PipelineError::Engine(format!(
                        "stub tensor model: {} is not a tensor model",
                        call.model
                    ))
                })?;
            &*held
        };
        tensor_answer(model, &call)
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
#[path = "stub_tests.rs"]
mod tests;

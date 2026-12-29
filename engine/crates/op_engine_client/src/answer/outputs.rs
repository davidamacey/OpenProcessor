//! The tensor groups of the branches: names, datatypes and shapes are
//! `frame_engine_outputs.OUTPUT_DATATYPES`, `BRANCH_OUTPUTS` and the contract's shapes.

use serde::Deserialize;

use super::tensor::{Matrix, Outputs};
use super::{Answer, AnswerError, CropClasses, CropEmbeddings};
use crate::plan::{Branch, CropsMode, EnginePlan};

/// The decoded frame's size in pixels (`size`, INT32 `[2]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameSize {
    /// Pixels across.
    pub width: u32,
    /// Pixels down.
    pub height: u32,
}

/// The detector's letterbox of the frame (`letterbox`, FP64 `[3]`): the scale and the pad of
/// the canvas, to put boxes back in frame pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Letterbox {
    /// The frame's scale on the canvas.
    pub scale: f64,
    /// Horizontal pad of the canvas.
    pub pad_w: f64,
    /// Vertical pad of the canvas.
    pub pad_h: f64,
}

/// `detect`: boxes as `x1, y1, x2, y2` on the letterboxed canvas of the detector that gave them,
/// with a score and a class each; the main detector's boxes first, then each later detector's.
#[derive(Debug, Clone, PartialEq)]
pub struct Detections {
    /// One box per detection, in the canvas pixels of its own detector.
    pub boxes: Vec<[f32; 4]>,
    /// One score per detection.
    pub scores: Vec<f32>,
    /// One class id per detection, of the detector that gave it.
    pub classes: Vec<i32>,
    /// One per detection: the index of the detector that gave it (0 is the main one).
    pub source: Vec<i32>,
    /// How the frame sits on the main detector's canvas (`letterboxes[0]`).
    pub letterbox: Letterbox,
    /// One per detector of the plan, in plan order; a detector that failed has a zero row.
    pub letterboxes: Vec<Letterbox>,
    /// The later detectors that failed.
    pub errors: Vec<DetectorError>,
    /// `[pixels, sum, sum of squares]` of the Laplacian: row 0 the whole frame, then one per box.
    pub blur_sums: Vec<[i64; 3]>,
    /// `[pixels, dark, bright]`, the grey values at or below 5 and at or above 250: the rows of
    /// `blur_sums`.
    pub box_exposure: Vec<[i64; 3]>,
}

/// A later detector that failed (`detector_errors`); the boxes of the others are still answered.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct DetectorError {
    /// Its index in the plan's detector list (the main detector is 0).
    pub detector: u32,
    /// What failed, as the engine words it.
    pub error: String,
}

/// `region`: the detector run inside each given box; a box's rows are normalised to it.
#[derive(Debug, Clone, PartialEq)]
pub struct Regions {
    /// One box per detection, `x1, y1, x2, y2` normalised to the given box it was found in.
    pub boxes: Vec<[f64; 4]>,
    /// One score per detection.
    pub scores: Vec<f64>,
    /// One class id per detection.
    pub classes: Vec<i32>,
    /// How many detections each given box has, in the request's order.
    pub counts: Vec<i32>,
}

/// `pose`: a key-point model's people, normalised to the oriented photo (each value 0 to 1).
#[derive(Debug, Clone, PartialEq)]
pub struct Poses {
    /// `x1, y1, x2, y2` per person.
    pub boxes: Vec<[f32; 4]>,
    /// The key points of each person in the model's order: `x, y, visibility` per point, so a row
    /// is `3 * K` wide (`K` is the model's `kpt_shape[0]`).
    pub keypoints: Matrix,
    /// One score per person.
    pub scores: Vec<f32>,
    /// One class id per person, in the pose model's own classes.
    pub classes: Vec<i32>,
}

/// `obb`: an oriented-box model's objects, one row each in every field. The rows are aligned and
/// come best score first, at most the plan's `max_det` of them, 300 when it gives none. Two rows
/// may hold one box (one object scored as two classes): the engine merges none. A box with a
/// clamped side under 2e-6 of the displayed photo's is in none of the fields.
#[derive(Debug, Clone, PartialEq)]
pub struct OrientedBoxes {
    /// The four corners `x, y` of each box, normalised to the oriented photo and **not** clamped (a
    /// box across the edge has corners outside 0 to 1): `c+u+v, c+u-v, c-u-v, c-u+v`, `u` half the
    /// longer side and `v` half the shorter one.
    pub corners: Vec<[f32; 8]>,
    /// The upright bounds `x1, y1, x2, y2` of each box, clamped to 0 to 1.
    pub boxes: Vec<[f32; 4]>,
    /// One score per box.
    pub scores: Vec<f32>,
    /// One class id per box, in the oriented-box model's own classes.
    pub classes: Vec<i32>,
}

/// `signals`: the five integers of the photo's quality picture, at a long edge of at most 1024 px,
/// and the pixels of that picture in each of the eleven basic colours and unnamed, counted for the
/// whole picture and for its centre box.
/// A sharpness and an exposure follow from them (the reduction is the reader's, not the engine's):
/// sharpness is `(pixels * squares - sum^2) / pixels^2` (0.0 under 2 pixels on a side), and the
/// photo is badly exposed when `max(dark, bright) / pixels` is above 0.25.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QualitySums {
    /// Pixels of the picture.
    pub pixels: i64,
    /// Sum of the 4-neighbour Laplacian of its grey values.
    pub laplacian_sum: i64,
    /// Sum of the squares of that Laplacian.
    pub laplacian_squares: i64,
    /// Pixels whose grey value is at most 5.
    pub dark: i64,
    /// Pixels whose grey value is at least 250.
    pub bright: i64,
    /// Pixels of each class, in the order of `src/domain/colours.py` then unnamed: row 0 the whole
    /// picture, row 1 its centre box.
    pub colours: [[i64; 12]; 2],
}

/// `faces`: boxes and five landmarks each, in pixels of the oriented frame, best score first.
#[derive(Debug, Clone, PartialEq)]
pub struct Faces {
    /// `x1, y1, x2, y2` per face.
    pub boxes: Vec<[f32; 4]>,
    /// One score per face.
    pub scores: Vec<f32>,
    /// Five `x, y` pairs per face.
    pub landmarks: Vec<[f32; 10]>,
    /// `[pixels, sum, sum of squares]` per face.
    pub blur_sums: Vec<[i64; 3]>,
    /// Faces past `max_faces`, detected and dropped.
    pub overflow: i32,
}

/// `face_embed`: a vector per embedded face (a degenerate landmark set is not embedded).
#[derive(Debug, Clone, PartialEq)]
pub struct FaceEmbeddings {
    /// One row per embedded face, in face order. `0 x 0` when no call was made.
    pub vectors: Matrix,
    /// Per face, whether it was embedded.
    pub embedded: Vec<bool>,
}

/// `expressions`: per face, in face order, its eyes-closed and smile scores and whether it was judged.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceExpressions {
    /// `[eyes_closed, smile]` per face; NaN for a face that was not judged.
    pub scores: Vec<[f32; 2]>,
    /// Per face, whether it was judged.
    pub expressed: Vec<bool>,
}

/// `ocr`: one row per text line, in reading order.
#[derive(Debug, Clone, PartialEq)]
pub struct TextLines {
    /// `x, y` of the top-left, top-right, bottom-right and bottom-left corner, in pixels of the
    /// oriented frame.
    pub quads: Vec<[f32; 8]>,
    /// The text of each line.
    pub texts: Vec<String>,
    /// Mean probability of the decoded characters.
    pub scores: Vec<f32>,
    /// The lowest character probability.
    pub char_min: Vec<f32>,
    /// The detector's mean map value in the box.
    pub det_scores: Vec<f32>,
    /// Lines past `max_lines`, detected and dropped.
    pub overflow: i32,
}

const DETECT: [&str; 9] = [
    "det_boxes",
    "det_scores",
    "det_classes",
    "letterbox",
    "blur_sums",
    "box_exposure",
    "det_source",
    "det_letterbox",
    "detector_errors",
];
const POSE: [&str; 4] = [
    "pose_boxes",
    "pose_keypoints",
    "pose_scores",
    "pose_classes",
];
const OBB: [&str; 4] = ["obb_corners", "obb_boxes", "obb_scores", "obb_classes"];
const REGION: [&str; 4] = [
    "region_boxes",
    "region_scores",
    "region_classes",
    "region_counts",
];
const EMBED_FRAME: [&str; 1] = ["whole_embedding"];
const EMBED_CROPS: [&str; 2] = ["crop_embeddings", "crop_embedded"];
const CLASSIFY_CROPS: [&str; 3] = ["crop_class_ids", "crop_class_scores", "crop_classified"];
const BOXES_CROPS: [&str; 2] = ["blur_sums", "box_exposure"];
const CROPS: [&str; 1] = ["crop_jpegs"];
const FACES: [&str; 5] = [
    "face_boxes",
    "face_scores",
    "face_landmarks",
    "face_blur_sums",
    "face_overflow",
];
const FACE_EMBED: [&str; 2] = ["face_embeddings", "face_embedded"];
const EXPRESSIONS: [&str; 2] = ["face_expressions", "face_expressed"];
const OCR: [&str; 6] = [
    "ocr_quads",
    "ocr_texts",
    "ocr_scores",
    "ocr_char_min",
    "ocr_det_scores",
    "ocr_overflow",
];
const SIGNALS: [&str; 3] = ["quality_sums", "colour_counts", "sharpness_grid"];
const DERIVATIVES: [&str; 1] = ["derivative_jpegs"];

/// Whether `plan` cuts its crops from the request's `boxes` (it runs `embed_crops` or has `crops:
/// inline`, and not `detect`), so the engine answers the given boxes' blur sums.
fn cuts_given_boxes(plan: &EnginePlan) -> bool {
    !plan.runs(Branch::Detect) && (plan.runs(Branch::EmbedCrops) || plan.crops == CropsMode::Inline)
}

/// The outputs a decoded answer to `plan` carries besides the four always present, in the order of
/// `frame_engine_wire.expected_outputs` (the branches in vocabulary order, the given boxes' blur
/// sums, crops, renditions).
#[must_use]
pub fn expected_outputs(plan: &EnginePlan) -> Vec<&'static str> {
    let mut names: Vec<&'static str> = Vec::new();
    for branch in &plan.branches {
        names.extend(match branch {
            Branch::Detect => DETECT.as_slice(),
            Branch::Pose => POSE.as_slice(),
            Branch::Obb => OBB.as_slice(),
            Branch::EmbedFrame => EMBED_FRAME.as_slice(),
            Branch::EmbedCrops => EMBED_CROPS.as_slice(),
            Branch::ClassifyCrops => CLASSIFY_CROPS.as_slice(),
            Branch::Faces => FACES.as_slice(),
            Branch::FaceEmbed => FACE_EMBED.as_slice(),
            Branch::Expressions => EXPRESSIONS.as_slice(),
            Branch::Ocr => OCR.as_slice(),
            Branch::Region => REGION.as_slice(),
            Branch::Signals => SIGNALS.as_slice(),
        });
    }
    if cuts_given_boxes(plan) {
        names.extend(BOXES_CROPS);
    }
    if plan.crops == CropsMode::Inline {
        names.extend(CROPS);
    }
    if plan.has_derivatives() {
        names.extend(DERIVATIVES);
    }
    names
}

/// Reads a group when the engine sent it: all of its outputs, or none (a branch that failed
/// sends none); some without the others is refused.
fn group<T>(
    tensors: &Outputs<'_>,
    names: &[&'static str],
    read: impl FnOnce() -> Result<T, AnswerError>,
) -> Result<Option<T>, AnswerError> {
    let missing = names.iter().copied().find(|name| !tensors.has(name));
    match missing {
        None => read().map(Some),
        Some(_) if names.iter().all(|name| !tensors.has(name)) => Ok(None),
        Some(name) => Err(AnswerError::Missing(name)),
    }
}

fn same_length(name: &'static str, lengths: &[usize]) -> Result<(), AnswerError> {
    if lengths.windows(2).all(|pair| pair[0] == pair[1]) {
        Ok(())
    } else {
        Err(AnswerError::Shape {
            name,
            detail: format!("row counts differ: {lengths:?}"),
        })
    }
}

fn read_detections(t: &Outputs<'_>) -> Result<Detections, AnswerError> {
    let boxes = t.rows::<f32, 4>("det_boxes")?;
    let scores = t.list::<f32>("det_scores")?;
    let classes = t.list::<i32>("det_classes")?;
    same_length("det_scores", &[boxes.len(), scores.len(), classes.len()])?;
    let source = t.list::<i32>("det_source")?;
    same_length("det_source", &[boxes.len(), source.len()])?;
    let [scale, pad_w, pad_h] = t.fixed::<f64, 3>("letterbox")?;
    let letterbox = Letterbox {
        scale,
        pad_w,
        pad_h,
    };
    let letterboxes: Vec<Letterbox> = t
        .rows::<f64, 3>("det_letterbox")?
        .into_iter()
        .map(|[scale, pad_w, pad_h]| Letterbox {
            scale,
            pad_w,
            pad_h,
        })
        .collect();
    if letterboxes.first() != Some(&letterbox) {
        return Err(AnswerError::Shape {
            name: "det_letterbox",
            detail: "row 0 is not the main detector's `letterbox`".into(),
        });
    }
    let errors =
        serde_json::from_str(&t.text("detector_errors")?).map_err(|e| AnswerError::Shape {
            name: "detector_errors",
            detail: e.to_string(),
        })?;
    let blur_sums = t.rows::<i64, 3>("blur_sums")?;
    let box_exposure = t.rows::<i64, 3>("box_exposure")?;
    same_length("box_exposure", &[blur_sums.len(), box_exposure.len()])?;
    Ok(Detections {
        boxes,
        scores,
        classes,
        source,
        letterbox,
        letterboxes,
        errors,
        blur_sums,
        box_exposure,
    })
}

fn read_poses(t: &Outputs<'_>) -> Result<Poses, AnswerError> {
    let boxes = t.rows::<f32, 4>("pose_boxes")?;
    let keypoints = t.matrix("pose_keypoints")?;
    let scores = t.list::<f32>("pose_scores")?;
    let classes = t.list::<i32>("pose_classes")?;
    same_length(
        "pose_scores",
        &[boxes.len(), keypoints.rows, scores.len(), classes.len()],
    )?;
    if keypoints.dim % 3 != 0 {
        return Err(AnswerError::Shape {
            name: "pose_keypoints",
            detail: format!(
                "rows of {} values are not x, y, visibility triples",
                keypoints.dim
            ),
        });
    }
    Ok(Poses {
        boxes,
        keypoints,
        scores,
        classes,
    })
}

fn read_oriented(t: &Outputs<'_>) -> Result<OrientedBoxes, AnswerError> {
    let corners = t.rows::<f32, 8>("obb_corners")?;
    let boxes = t.rows::<f32, 4>("obb_boxes")?;
    let scores = t.list::<f32>("obb_scores")?;
    let classes = t.list::<i32>("obb_classes")?;
    same_length(
        "obb_scores",
        &[corners.len(), boxes.len(), scores.len(), classes.len()],
    )?;
    Ok(OrientedBoxes {
        corners,
        boxes,
        scores,
        classes,
    })
}

fn read_regions(t: &Outputs<'_>) -> Result<Regions, AnswerError> {
    let boxes = t.rows::<f64, 4>("region_boxes")?;
    let scores = t.list::<f64>("region_scores")?;
    let classes = t.list::<i32>("region_classes")?;
    same_length("region_scores", &[boxes.len(), scores.len(), classes.len()])?;
    Ok(Regions {
        boxes,
        scores,
        classes,
        counts: t.list::<i32>("region_counts")?,
    })
}

fn read_quality(t: &Outputs<'_>) -> Result<QualitySums, AnswerError> {
    let rows = t.rows::<i64, 5>("quality_sums")?;
    let colours = t.rows::<i64, 12>("colour_counts")?;
    match (rows.as_slice(), colours.as_slice()) {
        ([[pixels, laplacian_sum, laplacian_squares, dark, bright]], [whole, centre]) => {
            Ok(QualitySums {
                pixels: *pixels,
                laplacian_sum: *laplacian_sum,
                laplacian_squares: *laplacian_squares,
                dark: *dark,
                bright: *bright,
                colours: [*whole, *centre],
            })
        }
        (other, _) if other.len() != 1 => Err(AnswerError::Shape {
            name: "quality_sums",
            detail: format!("{} rows, expected 1", other.len()),
        }),
        (_, other) => Err(AnswerError::Shape {
            name: "colour_counts",
            detail: format!("{} rows, expected 2", other.len()),
        }),
    }
}

fn read_faces(t: &Outputs<'_>) -> Result<Faces, AnswerError> {
    let boxes = t.rows::<f32, 4>("face_boxes")?;
    let scores = t.list::<f32>("face_scores")?;
    let landmarks = t.rows::<f32, 10>("face_landmarks")?;
    let blur_sums = t.rows::<i64, 3>("face_blur_sums")?;
    same_length(
        "face_scores",
        &[boxes.len(), scores.len(), landmarks.len(), blur_sums.len()],
    )?;
    let [overflow] = t.fixed::<i32, 1>("face_overflow")?;
    Ok(Faces {
        boxes,
        scores,
        landmarks,
        blur_sums,
        overflow,
    })
}

fn read_text(t: &Outputs<'_>) -> Result<TextLines, AnswerError> {
    let quads = t.rows::<f32, 8>("ocr_quads")?;
    let texts = t.texts("ocr_texts")?;
    let scores = t.list::<f32>("ocr_scores")?;
    let char_min = t.list::<f32>("ocr_char_min")?;
    let det_scores = t.list::<f32>("ocr_det_scores")?;
    same_length(
        "ocr_texts",
        &[
            quads.len(),
            texts.len(),
            scores.len(),
            char_min.len(),
            det_scores.len(),
        ],
    )?;
    let [overflow] = t.fixed::<i32, 1>("ocr_overflow")?;
    Ok(TextLines {
        quads,
        texts,
        scores,
        char_min,
        det_scores,
        overflow,
    })
}

fn read_crop_classes(t: &Outputs<'_>) -> Result<CropClasses, AnswerError> {
    let (rows, width, ids) = t.table::<i32>("crop_class_ids")?;
    let scores = t.matrix("crop_class_scores")?;
    let classified = t.list::<bool>("crop_classified")?;
    same_length("crop_classified", &[rows, scores.rows, classified.len()])?;
    if scores.dim != width {
        return Err(AnswerError::Shape {
            name: "crop_class_scores",
            detail: format!("rows of {} scores for rows of {width} classes", scores.dim),
        });
    }
    Ok(CropClasses {
        ids,
        scores,
        classified,
    })
}

fn read_size(t: &Outputs<'_>) -> Result<FrameSize, AnswerError> {
    let [width, height] = t.fixed::<i32, 2>("size")?;
    match (u32::try_from(width), u32::try_from(height)) {
        (Ok(width), Ok(height)) => Ok(FrameSize { width, height }),
        _ => Err(AnswerError::Shape {
            name: "size",
            detail: format!("{width} x {height}"),
        }),
    }
}

/// The groups of the models that find objects in the whole photo.
fn read_objects(
    answer: &mut Answer,
    t: &Outputs<'_>,
    plan: &EnginePlan,
) -> Result<(), AnswerError> {
    if plan.runs(Branch::Detect) {
        answer.detections = group(t, &DETECT, || read_detections(t))?;
    }
    if plan.runs(Branch::Pose) {
        answer.poses = group(t, &POSE, || read_poses(t))?;
    }
    if plan.runs(Branch::Obb) {
        answer.oriented = group(t, &OBB, || read_oriented(t))?;
    }
    Ok(())
}

/// Fills the answer's tensor groups from the response, for the branches `plan` asked for.
pub(super) fn read_into(
    answer: &mut Answer,
    t: &Outputs<'_>,
    plan: &EnginePlan,
) -> Result<(), AnswerError> {
    answer.size = Some(read_size(t)?);
    read_objects(answer, t, plan)?;
    if plan.runs(Branch::EmbedFrame) {
        answer.whole_embedding = group(t, &EMBED_FRAME, || t.list::<f32>("whole_embedding"))?;
    }
    if plan.runs(Branch::EmbedCrops) {
        answer.crop_embeddings = group(t, &EMBED_CROPS, || {
            Ok(CropEmbeddings {
                vectors: t.matrix("crop_embeddings")?,
                embedded: t.list::<bool>("crop_embedded")?,
            })
        })?;
    }
    if plan.runs(Branch::ClassifyCrops) {
        answer.crop_classes = group(t, &CLASSIFY_CROPS, || read_crop_classes(t))?;
    }
    if cuts_given_boxes(plan) {
        let rows = group(t, &BOXES_CROPS, || {
            let blur = t.rows::<i64, 3>("blur_sums")?;
            let exposure = t.rows::<i64, 3>("box_exposure")?;
            same_length("box_exposure", &[blur.len(), exposure.len()])?;
            Ok((blur, exposure))
        })?;
        (answer.box_blur_sums, answer.box_exposure) = rows.unzip();
    }
    if plan.crops == CropsMode::Inline {
        answer.crop_jpegs = group(t, &CROPS, || t.byte_items("crop_jpegs"))?;
    }
    if plan.runs(Branch::Faces) {
        answer.faces = group(t, &FACES, || read_faces(t))?;
    }
    if plan.runs(Branch::FaceEmbed) {
        answer.face_embeddings = group(t, &FACE_EMBED, || {
            Ok(FaceEmbeddings {
                vectors: t.matrix("face_embeddings")?,
                embedded: t.list::<bool>("face_embedded")?,
            })
        })?;
    }
    if plan.runs(Branch::Expressions) {
        answer.face_expressions = group(t, &EXPRESSIONS, || {
            let scores = t.rows::<f32, 2>("face_expressions")?;
            let expressed = t.list::<bool>("face_expressed")?;
            same_length("face_expressed", &[scores.len(), expressed.len()])?;
            Ok(FaceExpressions { scores, expressed })
        })?;
    }
    if plan.runs(Branch::Ocr) {
        answer.text = group(t, &OCR, || read_text(t))?;
    }
    if plan.runs(Branch::Region) {
        answer.regions = group(t, &REGION, || read_regions(t))?;
    }
    if plan.runs(Branch::Signals) {
        answer.quality = group(t, &SIGNALS, || read_quality(t))?;
    }
    if plan.has_derivatives() {
        answer.derivative_jpegs = group(t, &DERIVATIVES, || t.byte_items("derivative_jpegs"))?;
    }
    Ok(())
}

/// An answer in which the photo was decoded and every branch ran carries every output the plan
/// asked for.
pub(super) fn require_all(answer: &Answer, plan: &EnginePlan) -> Result<(), AnswerError> {
    let present = [
        (
            plan.runs(Branch::Detect),
            answer.detections.is_some(),
            DETECT[0],
        ),
        (plan.runs(Branch::Pose), answer.poses.is_some(), POSE[0]),
        (plan.runs(Branch::Obb), answer.oriented.is_some(), OBB[0]),
        (
            plan.runs(Branch::EmbedFrame),
            answer.whole_embedding.is_some(),
            EMBED_FRAME[0],
        ),
        (
            plan.runs(Branch::EmbedCrops),
            answer.crop_embeddings.is_some(),
            EMBED_CROPS[0],
        ),
        (
            plan.runs(Branch::ClassifyCrops),
            answer.crop_classes.is_some(),
            CLASSIFY_CROPS[0],
        ),
        (
            cuts_given_boxes(plan),
            answer.box_blur_sums.is_some(),
            BOXES_CROPS[0],
        ),
        (
            plan.crops == CropsMode::Inline,
            answer.crop_jpegs.is_some(),
            CROPS[0],
        ),
        (plan.runs(Branch::Faces), answer.faces.is_some(), FACES[0]),
        (
            plan.runs(Branch::FaceEmbed),
            answer.face_embeddings.is_some(),
            FACE_EMBED[0],
        ),
        (
            plan.runs(Branch::Expressions),
            answer.face_expressions.is_some(),
            EXPRESSIONS[0],
        ),
        (plan.runs(Branch::Ocr), answer.text.is_some(), OCR[0]),
        (
            plan.runs(Branch::Region),
            answer.regions.is_some(),
            REGION[0],
        ),
        (
            plan.runs(Branch::Signals),
            answer.quality.is_some(),
            SIGNALS[0],
        ),
        (
            plan.has_derivatives(),
            answer.derivative_jpegs.is_some(),
            DERIVATIVES[0],
        ),
    ];
    match present.iter().find(|(wanted, got, _)| *wanted && !*got) {
        Some((_, _, name)) => Err(AnswerError::Missing(name)),
        None => Ok(()),
    }
}

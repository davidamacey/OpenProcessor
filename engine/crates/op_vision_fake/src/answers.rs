//! The fake's results: pure functions of a seed (the SHA-256 of the image or the text) and of the
//! spec. The geometry follows the rules of the proto, so the conformance kit can hold the fake to
//! what it holds the engine to.

use op_vision_proto::limits::MAX_RESULTS_PER_IMAGE;
use op_vision_proto::v1beta1::{
    Box as Rect, BoxFilter, BoxOrigin, BoxVector, ClassScore, ClassifiedRegion, ClassifyResult,
    DetectResult, DetectSpec, Detection, EmbedImageResult, Expressions, Face, FacesResult,
    FacesSpec, Keypoint, MaskGrid, OrientedBox, OrientedResult, OrientedSpec, Person, Plate,
    PlatesResult, Point, PoseResult, PoseSpec, Prompt, PromptCandidate, PromptResult, Quad,
    SegmentResult, SegmentSpec, SegmentedObject, Task, TextLine, TextResult, Vector,
};
use sha2::{Digest, Sha256};

use crate::State;
use crate::errors::item_status;
use crate::models::{
    CLASSES, DIMENSION, IMAGE, KEYPOINTS, identity_space, image_space, model_refs, primary,
};
use crate::source::Seed;

const MASK_SIDE: usize = 160;
const FACES: usize = 2;
const TEXT_LINES: usize = 2;

/// A number in 0 to 1 (1 excluded) for one named value of one seed.
fn unit(seed: &Seed, tag: &str, index: usize) -> f32 {
    let mut hash = Sha256::new();
    hash.update(seed);
    hash.update(tag.as_bytes());
    hash.update(index.to_le_bytes());
    let out: [u8; 32] = hash.finalize().into();
    f32::from(u16::from_le_bytes([out[0], out[1]])) / 65_536.0
}

/// A box with area, inside the image.
fn rect(seed: &Seed, tag: &str, index: usize) -> Rect {
    let x1 = unit(seed, tag, index * 4) * 0.5;
    let y1 = unit(seed, tag, index * 4 + 1) * 0.5;
    Rect {
        x1,
        y1,
        x2: x1 + 0.1 + unit(seed, tag, index * 4 + 2) * 0.4,
        y2: y1 + 0.1 + unit(seed, tag, index * 4 + 3) * 0.4,
    }
}

/// A point of `area`, at the fractions `u` and `v` of it.
fn at(area: &Rect, u: f32, v: f32) -> Point {
    Point {
        x: area.x1 + (area.x2 - area.x1) * u,
        y: area.y1 + (area.y2 - area.y1) * v,
    }
}

fn score(seed: &Seed, tag: &str, index: usize) -> f32 {
    0.5 + unit(seed, tag, index) * 0.49
}

/// A vector of length one.
pub(crate) fn vector(seed: &Seed, tag: &str) -> Vector {
    let mut values: Vec<f32> = (0..DIMENSION)
        .map(|i| unit(seed, tag, i) * 2.0 - 1.0)
        .collect();
    let length = values.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    for value in &mut values {
        *value /= length;
    }
    Vector { values }
}

/// The vector of an image in the image space.
pub(crate) fn image_vector(seed: &Seed) -> Vector {
    vector(seed, "image")
}

/// The vector of a text in the image space.
pub(crate) fn text_vector(seed: &Seed) -> Vector {
    vector(seed, "text")
}

/// The cosine of two vectors of length one.
pub(crate) fn similarity(a: &Vector, b: &Vector) -> f32 {
    a.values
        .iter()
        .zip(&b.values)
        .map(|(a, b)| a * b)
        .sum::<f32>()
        .clamp(-1.0, 1.0)
}

/// A detector row, as the request's filter sees it.
trait Row {
    fn score(&self) -> f32;
    /// Empty for a row with no class.
    fn class(&self) -> &str;
}

macro_rules! row {
    ($type:ty, $class:expr) => {
        impl Row for $type {
            fn score(&self) -> f32 {
                self.score
            }
            fn class(&self) -> &str {
                let class: fn(&Self) -> &str = $class;
                class(self)
            }
        }
    };
}
row!(Detection, |row| &row.class_name);
row!(SegmentedObject, |row| &row.class_name);
row!(OrientedBox, |row| &row.class_name);
row!(Person, |_| "");

/// Best first, then the request's score floor, class list and count.
fn filtered<R: Row>(mut rows: Vec<R>, filter: Option<&BoxFilter>) -> Vec<R> {
    rows.sort_by(|a, b| b.score().total_cmp(&a.score()));
    if let Some(filter) = filter {
        let floor = filter.score_min.unwrap_or(0.0);
        let classes = &filter.class_names;
        rows.retain(|row| {
            row.score() >= floor && (classes.is_empty() || classes.iter().any(|c| c == row.class()))
        });
        if let Some(most) = filter.max_results {
            rows.truncate(usize::try_from(most).unwrap_or(0));
        }
    }
    rows.truncate(MAX_RESULTS_PER_IMAGE);
    rows
}

pub(crate) fn detect(seed: &Seed, spec: Option<&DetectSpec>, state: &State) -> DetectResult {
    let mut rows: Vec<Detection> = CLASSES
        .iter()
        .enumerate()
        .map(|(i, class)| Detection {
            r#box: Some(rect(seed, "detect", i)),
            class_name: (*class).to_owned(),
            score: score(seed, "detect", i),
        })
        .collect();
    if let Some(first) = rows.first_mut() {
        if planted!(state, BoxAboveOne)
            && let Some(area) = &mut first.r#box
        {
            area.x2 = 1.5;
        }
        if planted!(state, UnknownClassName) {
            "unicorn".clone_into(&mut first.class_name);
        }
    }
    DetectResult {
        model: primary(Task::Detect),
        detections: filtered(rows, spec.and_then(|s| s.filter.as_ref())),
    }
}

pub(crate) fn pose(seed: &Seed, spec: Option<&PoseSpec>, state: &State) -> PoseResult {
    let area = rect(seed, "pose", 0);
    let keypoints = KEYPOINTS
        .iter()
        .enumerate()
        .map(|(i, name)| Keypoint {
            name: (*name).to_owned(),
            point: Some(at(
                &area,
                unit(seed, "keypoint-x", i),
                unit(seed, "keypoint-y", i),
            )),
            score: score(seed, "keypoint", i),
        })
        .collect();
    let person = Person {
        r#box: Some(area),
        score: score(seed, "pose", 0),
        keypoints,
    };
    let people = if planted!(state, EmptyForUnserved) {
        Vec::new()
    } else {
        vec![person]
    };
    PoseResult {
        model: primary(Task::Pose),
        people: filtered(people, spec.and_then(|s| s.filter.as_ref())),
    }
}

/// A grid with its inner part set, over the object's box.
fn mask(area: Rect) -> MaskGrid {
    let mut bits = vec![0u8; (MASK_SIDE * MASK_SIDE).div_ceil(8)];
    let inner = MASK_SIDE / 10..MASK_SIDE - MASK_SIDE / 10;
    for row in inner.clone() {
        for column in inner.clone() {
            let point = row * MASK_SIDE + column;
            if let Some(byte) = bits.get_mut(point / 8) {
                *byte |= 1 << (point % 8);
            }
        }
    }
    MaskGrid {
        width_cells: MASK_SIDE as i32,
        height_cells: MASK_SIDE as i32,
        bits,
        grid_box: Some(area),
    }
}

pub(crate) fn segment(seed: &Seed, spec: Option<&SegmentSpec>) -> SegmentResult {
    let rows = CLASSES
        .iter()
        .take(2)
        .enumerate()
        .map(|(i, class)| {
            let area = rect(seed, "segment", i);
            SegmentedObject {
                r#box: Some(area),
                class_name: (*class).to_owned(),
                score: score(seed, "segment", i),
                mask_grid: Some(mask(area)),
            }
        })
        .collect();
    SegmentResult {
        model: primary(Task::Segment),
        objects: filtered(rows, spec.and_then(|s| s.filter.as_ref())),
    }
}

/// One rotated box in its canonical form: the longer side first, the corners `c+u+v`, `c+u-v`,
/// `c-u-v`, `c-u+v`. It is laid out in pixels, so that the sides stay at right angles.
fn oriented_box(seed: &Seed, index: usize, class: &str) -> OrientedBox {
    let (width, height) = (IMAGE.width_px as f32, IMAGE.height_px as f32);
    let centre_x = width * (0.3 + unit(seed, "oriented-x", index) * 0.4);
    let centre_y = height * (0.3 + unit(seed, "oriented-y", index) * 0.4);
    let long = 60.0 + unit(seed, "oriented-w", index) * 80.0;
    let short = long * 0.5;
    let angle = (unit(seed, "oriented-a", index) - 0.5) * std::f32::consts::FRAC_PI_2;
    let (sin, cos) = angle.sin_cos();
    let along = (cos * long * 0.5, sin * long * 0.5);
    let across = (-sin * short * 0.5, cos * short * 0.5);
    let corners: Vec<Point> = [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)]
        .iter()
        .map(|(u, v)| Point {
            x: (centre_x + u * along.0 + v * across.0) / width,
            y: (centre_y + u * along.1 + v * across.1) / height,
        })
        .collect();
    let mut bounds = Rect {
        x1: 1.0,
        y1: 1.0,
        x2: 0.0,
        y2: 0.0,
    };
    for corner in &corners {
        let (x, y) = (corner.x.clamp(0.0, 1.0), corner.y.clamp(0.0, 1.0));
        bounds.x1 = bounds.x1.min(x);
        bounds.y1 = bounds.y1.min(y);
        bounds.x2 = bounds.x2.max(x);
        bounds.y2 = bounds.y2.max(y);
    }
    OrientedBox {
        corners,
        bounds: Some(bounds),
        class_name: class.to_owned(),
        score: score(seed, "oriented", index),
    }
}

pub(crate) fn oriented(seed: &Seed, spec: Option<&OrientedSpec>, state: &State) -> OrientedResult {
    let mut rows: Vec<OrientedBox> = CLASSES
        .iter()
        .take(2)
        .enumerate()
        .map(|(i, class)| oriented_box(seed, i, class))
        .collect();
    if planted!(state, OrientedBoundsWrong) {
        for row in &mut rows {
            if let Some(bounds) = &mut row.bounds {
                bounds.x2 = bounds.x1;
            }
        }
    }
    OrientedResult {
        model: primary(Task::Oriented),
        boxes: filtered(rows, spec.and_then(|s| s.filter.as_ref())),
    }
}

/// A region to work on: the whole image, or a box and where it came from.
pub(crate) type Region = Option<(Rect, BoxOrigin)>;

/// The regions of a request's own boxes.
pub(crate) fn own_boxes(boxes: &[Rect]) -> Vec<(Rect, BoxOrigin)> {
    boxes
        .iter()
        .enumerate()
        .map(|(i, area)| (*area, origin(Task::Unspecified, i)))
        .collect()
}

pub(crate) fn origin(task: Task, index: usize) -> BoxOrigin {
    BoxOrigin {
        task: task.into(),
        index: i32::try_from(index).unwrap_or(i32::MAX),
    }
}

/// A region is used when it has area inside the image.
fn usable(area: &Rect) -> bool {
    area.x1.max(0.0) < area.x2.min(1.0) && area.y1.max(0.0) < area.y2.min(1.0)
}

pub(crate) fn classify(
    seed: &Seed,
    mut regions: Vec<Region>,
    top_k: i32,
    state: &State,
) -> ClassifyResult {
    if planted!(state, RegionMissing) {
        regions.pop();
    }
    let most = usize::try_from(top_k).unwrap_or(0).max(1);
    let regions = regions
        .into_iter()
        .enumerate()
        .map(|(i, region)| {
            let classified = region.as_ref().is_none_or(|(area, _)| usable(area));
            let mut classes: Vec<ClassScore> = CLASSES
                .iter()
                .enumerate()
                .map(|(c, class)| ClassScore {
                    class_name: (*class).to_owned(),
                    score: unit(seed, "classify", i * CLASSES.len() + c),
                })
                .collect();
            classes.sort_by(|a, b| b.score.total_cmp(&a.score));
            classes.truncate(if classified { most } else { 0 });
            ClassifiedRegion {
                r#box: region.as_ref().map(|(area, _)| *area),
                origin: region.map(|(_, origin)| origin),
                classes,
                classified,
            }
        })
        .collect();
    ClassifyResult {
        model: primary(Task::Classify),
        regions,
        truncated: false,
    }
}

pub(crate) fn box_vectors(seed: &Seed, boxes: Vec<(Rect, BoxOrigin)>) -> Vec<BoxVector> {
    boxes
        .into_iter()
        .enumerate()
        .map(|(i, (area, origin))| {
            let embedded = usable(&area);
            BoxVector {
                r#box: Some(area),
                vector: Some(if embedded {
                    vector(seed, &format!("box-{i}"))
                } else {
                    Vector { values: Vec::new() }
                }),
                embedded,
                origin: Some(origin),
            }
        })
        .collect()
}

pub(crate) fn embed_image(seed: &Seed, state: &State) -> EmbedImageResult {
    let mut vector = image_vector(seed);
    if planted!(state, ShortVector) {
        vector.values.pop();
    }
    EmbedImageResult {
        space: Some(image_space()),
        vector: Some(vector),
    }
}

fn face(seed: &Seed, index: usize, spec: &FacesSpec, state: &State) -> Face {
    let area = rect(seed, "face", index);
    let mut five_points: Vec<Point> = [
        (0.3, 0.35),
        (0.7, 0.35),
        (0.5, 0.55),
        (0.35, 0.75),
        (0.65, 0.75),
    ]
    .iter()
    .map(|(u, v)| at(&area, *u, *v))
    .collect();
    if planted!(state, FacePointOutOfRange)
        && let Some(first) = five_points.first_mut()
    {
        first.x = 5.0;
    }
    Face {
        r#box: Some(area),
        five_points,
        score: score(seed, "face", index),
        quality: unit(seed, "quality", index),
        sharpness: Some(unit(seed, "sharpness", index)),
        identity: spec
            .identity_vectors
            .then(|| vector(seed, &format!("identity-{index}"))),
        expressions: spec.expressions.then(|| Expressions {
            eyes_closed: unit(seed, "eyes", index),
            smile: unit(seed, "smile", index),
        }),
    }
}

pub(crate) fn faces(seed: &Seed, spec: Option<&FacesSpec>, state: &State) -> FacesResult {
    let spec = spec.copied().unwrap_or_default();
    let mut faces: Vec<Face> = (0..FACES).map(|i| face(seed, i, &spec, state)).collect();
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let floor = spec.score_min.unwrap_or(0.0);
    faces.retain(|face| face.score >= floor);
    if let Some(most) = spec.max_faces {
        faces.truncate(usize::try_from(most).unwrap_or(0));
    }
    FacesResult {
        models: model_refs(Task::Faces),
        faces,
        identity_space: spec.identity_vectors.then(identity_space),
        truncated: false,
    }
}

pub(crate) fn text(seed: &Seed, max_lines: Option<i32>) -> TextResult {
    let most = max_lines.map_or(TEXT_LINES, |n| usize::try_from(n).unwrap_or(0));
    let lines = (0..TEXT_LINES)
        .take(most)
        .map(|i| {
            let area = rect(seed, "text", i);
            TextLine {
                quad: Some(Quad {
                    top_left: Some(at(&area, 0.0, 0.0)),
                    top_right: Some(at(&area, 1.0, 0.0)),
                    bottom_right: Some(at(&area, 1.0, 1.0)),
                    bottom_left: Some(at(&area, 0.0, 1.0)),
                }),
                text: format!("line {}", i + 1),
                score: score(seed, "text", i),
                detector_score: score(seed, "text-place", i),
            }
        })
        .collect();
    TextResult {
        models: model_refs(Task::Text),
        lines,
        truncated: most < TEXT_LINES,
    }
}

/// One plate per vehicle, or one in the whole image when no vehicle is named.
pub(crate) fn plates(
    seed: &Seed,
    vehicles: Option<Vec<(Rect, BoxOrigin)>>,
    state: &State,
) -> PlatesResult {
    let regions: Vec<Region> = match vehicles {
        None => vec![None],
        Some(vehicles) => vehicles.into_iter().map(Some).collect(),
    };
    let plates = regions
        .into_iter()
        .enumerate()
        .map(|(i, region)| {
            let inside = match &region {
                Some(_) if planted!(state, PlateInVehicleCoordinates) => Rect {
                    x1: 0.3,
                    y1: 0.7,
                    x2: 0.7,
                    y2: 0.9,
                },
                Some((area, _)) => Rect {
                    x1: at(area, 0.3, 0.7).x,
                    y1: at(area, 0.3, 0.7).y,
                    x2: at(area, 0.7, 0.9).x,
                    y2: at(area, 0.7, 0.9).y,
                },
                None => rect(seed, "plate", i),
            };
            Plate {
                r#box: Some(inside),
                text: format!("FAKE{:03}", i % 1000),
                score: score(seed, "plate", i),
                detector_score: score(seed, "plate-place", i),
                vehicle: region.map(|(_, origin)| origin),
            }
        })
        .collect();
    PlatesResult {
        models: model_refs(Task::Plates),
        plates,
        truncated: false,
    }
}

/// The candidates of one prompt over one image.
pub(crate) fn prompted(seed: &Seed, prompt: &Prompt, outlines: bool) -> PromptResult {
    let mut hash = Sha256::new();
    hash.update(seed);
    hash.update(prompt.text.as_bytes());
    let seed: Seed = hash.finalize().into();
    let most = prompt
        .max_candidates
        .map_or(2, |n| usize::try_from(n).unwrap_or(0));
    let floor = prompt.score_min.unwrap_or(0.0);
    let candidates = (0..2)
        .map(|i| {
            let area = rect(&seed, "prompt", i);
            PromptCandidate {
                r#box: Some(area),
                score: score(&seed, "prompt", i),
                outline: if outlines {
                    [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
                        .iter()
                        .map(|(u, v)| at(&area, *u, *v))
                        .collect()
                } else {
                    Vec::new()
                },
            }
        })
        .filter(|candidate| candidate.score >= floor)
        .take(most)
        .collect();
    PromptResult {
        candidates,
        status: Some(item_status(None)),
    }
}

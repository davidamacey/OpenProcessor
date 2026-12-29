//! `Faces`: the rules of the product's reader (`src/services/engine_faces.py`): the box clamped and
//! a face with no area left dropped, the quality from the box before it was clamped, the sharpness
//! from the engine's sums. Layer 2 keeps a face that has no vector and answers it with an empty one.

use op_vision_proto::limits::MAX_FACES;
use op_vision_proto::v1beta1 as pb;

use super::vectors::flagged_vectors;
use super::{Answered, MapFault, at_most, clamped_box, point, ranked};
use crate::geometry::blur_rect;

/// A face this close to an edge, as a share of the side, loses quality.
const EDGE_MARGIN: f64 = 0.02;
/// What is left of the quality of a face at the edge.
const AT_EDGE: f64 = 0.8;
/// A face of a tenth of the picture or more has the full size share.
const SIZE_GAIN: f32 = 10.0;
/// The smallest side a sharpness is measured on.
const MIN_SHARP_SIDE: i64 = 2;

/// What made the faces of an answer.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceModels {
    /// The detector, and the other models the request's options ran.
    pub models: Vec<pb::ModelRef>,
    /// The space of the identity vectors; read only with `identity_vectors`.
    pub identity_space: pb::VectorSpace,
}

/// From the pixel box before clamping: its share of the picture, its distance to the edge and its
/// aspect. The arithmetic is single precision where the product's is.
fn quality([x1, y1, x2, y2]: [f32; 4], (width, height): (u32, u32)) -> f32 {
    let (face_w, face_h) = (x2 - x1, y2 - y1);
    let picture = (u64::from(width) * u64::from(height)) as f32;
    let size = (face_w * face_h / picture * SIZE_GAIN).clamp(0.0, 1.0);
    let low = |side: u32| (f64::from(side) * EDGE_MARGIN) as f32;
    let high = |side: u32| (f64::from(side) * (1.0 - EDGE_MARGIN)) as f32;
    let at_edge = x1 < low(width) || x2 > high(width) || y1 < low(height) || y2 > high(height);
    let edge = if at_edge { AT_EDGE } else { 1.0 };
    let aspect = face_w.min(face_h) / (face_w.max(face_h) + 1e-6);
    (f64::from(size) * edge * f64::from(aspect)).clamp(0.0, 1.0) as f32
}

/// The variance of the Laplacian of the face box from `pixels, sum, sum of squares`; 0 under two
/// pixels on a side.
fn sharpness([pixels, sum, squares]: [i64; 3], corners: [f32; 4], (w, h): (u32, u32)) -> f32 {
    let measured = blur_rect(corners.map(f64::from), i64::from(w), i64::from(h))
        .is_some_and(|[x1, y1, x2, y2]| x2 - x1 >= MIN_SHARP_SIDE && y2 - y1 >= MIN_SHARP_SIDE);
    if pixels <= 0 || !measured {
        return 0.0;
    }
    let (n, sum) = (i128::from(pixels), i128::from(sum));
    ((n * i128::from(squares) - sum * sum) as f64 / (n * n) as f64) as f32
}

/// Per face the scores of a judged one, `None` for the others: never 0 for "not measured".
fn judged(answered: &Answered<'_>, faces: usize) -> Result<Vec<Option<pb::Expressions>>, MapFault> {
    let scores = answered.rows_of::<f32, 2>("face_expressions", faces)?;
    let expressed = answered.list::<bool>("face_expressed", faces)?;
    Ok(scores
        .iter()
        .zip(expressed)
        .map(|(&[eyes_closed, smile], &judged)| {
            (judged && eyes_closed.is_finite() && smile.is_finite())
                .then_some(pb::Expressions { eyes_closed, smile })
        })
        .collect())
}

/// The faces, best first.
///
/// # Errors
///
/// [`MapFault`] for a missing or misshapen output.
pub fn faces(
    answered: &Answered<'_>,
    spec: &pb::FacesSpec,
    made_by: &FaceModels,
) -> Result<pb::FacesResult, MapFault> {
    let boxes = answered.rows::<f32, 4>("face_boxes")?;
    let count = boxes.len();
    let scores = answered.list::<f32>("face_scores", count)?;
    let landmarks = answered.rows_of::<f32, 10>("face_landmarks", count)?;
    let sums = answered.rows_of::<i64, 3>("face_blur_sums", count)?;
    let [overflow] = answered.array::<i32, 1>("face_overflow")?;
    let identities = spec
        .identity_vectors
        .then(|| {
            flagged_vectors(
                answered,
                ("face_embeddings", "face_embedded"),
                count,
                made_by.identity_space.dimension,
            )
        })
        .transpose()?;
    let expressions = spec
        .expressions
        .then(|| judged(answered, count))
        .transpose()?;

    let size = answered.size;
    let mut faces = Vec::with_capacity(count);
    for (at, &corners) in boxes.iter().enumerate() {
        let area = clamped_box(corners.map(f64::from), size);
        if area.x2 <= area.x1 || area.y2 <= area.y1 {
            continue;
        }
        let five = landmarks[at].as_chunks::<2>().0;
        faces.push(pb::Face {
            r#box: Some(area),
            five_points: five
                .iter()
                .map(|&[x, y]| point([f64::from(x), f64::from(y)], size))
                .collect(),
            score: scores[at],
            quality: quality(corners, size),
            sharpness: Some(sharpness(sums[at], corners, size)),
            identity: identities.as_ref().map(|all| pb::Vector {
                values: all[at].clone(),
            }),
            expressions: expressions.as_ref().and_then(|all| all[at]),
        });
    }
    let cut = ranked(&mut faces, at_most(spec.max_faces, MAX_FACES), |f| f.score);
    Ok(pb::FacesResult {
        models: made_by.models.clone(),
        faces,
        identity_space: spec
            .identity_vectors
            .then(|| made_by.identity_space.clone()),
        truncated: cut || overflow > 0,
    })
}

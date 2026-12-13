//! `expressions` (plan 17 section 3.2): per face, the eyes-closed and smile scores of MediaPipe's
//! Face Landmarker. Each face judged is cut from the full-resolution frame by MediaPipe's crop
//! ([`landmark_crop`], warped by `faces_warp.cu` into its slot of a landmarker batch, the crop turned
//! 180 degrees as the landmarker reads it); the landmarker answers 478 points and a presence score;
//! the 146 points of MediaPipe's subset go back to frame pixels and become the blendshape model's
//! values on the host ([`values`]); the blendshape model answers the two scores, reduced by name.
//!
//! A face is judged when it has the detector's five points, its box is at least `min_side_px` on both
//! sides (in the photo's pixels, the units of `face_boxes`), its crop exists and the landmarker finds
//! a face in it: presence above MediaPipe's `min_face_presence_confidence` of 0.5
//! (`face_landmarker.h` line 61; `thresholding_calculator.cc` lines 121-124 accept a score strictly
//! above it). A face not judged has no score: its `face_expressed` is false and its
//! `face_expressions` row is NaN, never a zero a reader could store.
//!
//! Faces come from the `faces` branch (ingest mode) or from the plan's `given` list (backfill
//! mode: stored faces in the photo's pixels, mapped here to the frame's).

use faces_rs::blendshape::points::{INPUT_CHANNELS, INPUT_ROWS, LANDMARK_SUBSET, input_values};
use faces_rs::facemesh::LANDMARK_VALUES;

use super::InputSpec;
use super::faces::align::{LANDMARK_SIZE, LandmarkCrop, landmark_crop};
use super::faces::scrfd::Faces;
use super::faces::warp::FaceWarps;
use crate::models::rows::{EXPRESSIONS, INPUT_BYTES, LANDMARKS, PRESENCE};
use crate::photo::device::ValuesSpec;
use crate::pipeline::Tensor;
use crate::wire::plan::{ExpressionSpec, GivenFace};

/// The landmarker's input name (`models/facemesh_v2/config.pbtxt`).
pub const LANDMARK_INPUT: &str = "images";
/// The blendshape model's input name (`models/blendshape_v2/config.pbtxt`).
pub const VALUES_INPUT: &str = "values";
/// What the landmarker call reads back.
pub const LANDMARK_OUTPUTS: [&str; 2] = [LANDMARKS, PRESENCE];
/// What the blendshape call reads back.
pub const SCORE_OUTPUTS: [&str; 1] = [EXPRESSIONS];
/// The presence a face must pass to be judged (MediaPipe's `min_face_presence_confidence`).
pub const PRESENCE_MIN: f32 = 0.5;

/// One face the branch may judge, in frame pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    /// `x1, y1, x2, y2`.
    pub bbox: [f32; 4],
    /// The detector's five points; `None` for a face a person drew.
    pub landmarks: Option<[f32; 10]>,
}

/// The faces the `faces` branch found, in its order.
#[must_use]
pub fn faces_of(found: &Faces) -> Vec<Face> {
    found
        .dets
        .boxes
        .iter()
        .zip(&found.dets.landmarks)
        .map(|(b, l)| Face {
            bbox: *b,
            landmarks: Some(*l),
        })
        .collect()
}

/// `x, y` pairs scaled by `rx` and `ry`, as `f32`.
fn scaled<const N: usize>(v: &[f64; N], rx: f64, ry: f64) -> [f32; N] {
    std::array::from_fn(|i| (v[i] * if i % 2 == 0 { rx } else { ry }) as f32)
}

/// The plan's `given` faces (photo pixels) in the frame's pixels, in the plan's order; `photo` and
/// `frame` are upright `(width, height)`.
#[must_use]
pub fn given_faces(given: &[GivenFace], photo: (u32, u32), frame: (u32, u32)) -> Vec<Face> {
    let rx = f64::from(frame.0) / f64::from(photo.0.max(1));
    let ry = f64::from(frame.1) / f64::from(photo.1.max(1));
    given
        .iter()
        .map(|g| Face {
            bbox: scaled(&g.bbox, rx, ry),
            landmarks: g.landmarks.map(|l| scaled(&l, rx, ry)),
        })
        .collect()
}

/// One landmarker call: the faces it holds (by index), its input and its warps.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    /// The faces, by index into the photo's face list, in batch order.
    pub faces: Vec<usize>,
    /// `[faces, 3, 256, 256]` uint8.
    pub input: InputSpec,
    /// Each face's turned crop.
    pub warps: FaceWarps,
}

/// The landmarker work of one photo: each face's crop (`None`: not judged) and the calls.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Per face, its crop, or `None` when the face is not judged.
    pub crops: Vec<Option<LandmarkCrop>>,
    /// The landmarker calls, in chunks of the plan's `batch`.
    pub chunks: Vec<Chunk>,
}

/// The crops and landmarker calls of `faces`; `scale` is `(photo / frame)` per axis, so the box's
/// sides are compared with `min_side_px` in the photo's pixels.
#[must_use]
pub fn plan(faces: &[Face], spec: &ExpressionSpec, scale: (f64, f64)) -> Plan {
    let min = f64::from(spec.min_side_px);
    let crops: Vec<Option<LandmarkCrop>> = faces
        .iter()
        .map(|f| {
            let [x1, y1, x2, y2] = f.bbox.map(f64::from);
            let large = (x2 - x1) * scale.0 >= min && (y2 - y1) * scale.1 >= min;
            let points = f.landmarks.as_ref().filter(|_| large)?;
            landmark_crop(f.bbox, points)
        })
        .collect();
    let judged: Vec<usize> = (0..crops.len()).filter(|&i| crops[i].is_some()).collect();
    let side = i64::from(LANDMARK_SIZE);
    let chunks = judged
        .chunks(spec.batch.max(1) as usize)
        .map(|group| Chunk {
            faces: group.to_vec(),
            input: InputSpec {
                name: LANDMARK_INPUT,
                shape: [group.len() as i64, 3, side, side],
            },
            warps: FaceWarps {
                inv: group
                    .iter()
                    .filter_map(|&i| crops[i].map(|c| c.warp().inv))
                    .collect(),
                taps: vec![1; group.len()],
                size: LANDMARK_SIZE,
            },
        })
        .collect();
    Plan { crops, chunks }
}

/// One face's landmarker answer: its 1434 landmark values (straight crop pixels) and presence.
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    /// `x, y, z` of the 478 points.
    pub landmarks: Vec<f32>,
    /// The probability that a face is in the crop.
    pub presence: f32,
}

/// The meshes of one landmarker answer of `n` faces.
///
/// # Errors
///
/// An output is missing, is not FP32 or has another shape.
pub fn meshes(outputs: &[gpu_frame::OutputTensor], n: usize) -> Result<Vec<Mesh>, String> {
    let (_, points) = super::fp32_output(outputs, LANDMARKS)?;
    let (_, presence) = super::fp32_output(outputs, PRESENCE)?;
    if points.len() != n * LANDMARK_VALUES || presence.len() != n {
        return Err(format!(
            "the landmarker answered {} values and {} presences for {n} faces",
            points.len(),
            presence.len()
        ));
    }
    Ok(points
        .chunks(LANDMARK_VALUES)
        .zip(presence)
        .map(|(l, p)| Mesh {
            landmarks: l.to_vec(),
            presence: p,
        })
        .collect())
}

/// The blendshape model's input of one face: the 146 points of MediaPipe's subset
/// ([`LANDMARK_SUBSET`], `face_blendshapes_graph.cc` lines 52-63) projected to frame pixels by the
/// face's crop, normalised as the model's first operators do, as the call's little-endian bytes.
///
/// `None` (the face is not judged) when a point or a value is not finite, as when every point is at
/// one place, or the mesh has another length.
#[must_use]
pub fn values(crop: &LandmarkCrop, mesh: &Mesh) -> Option<Vec<u8>> {
    if mesh.landmarks.len() != LANDMARK_VALUES {
        return None;
    }
    let points: Vec<[f32; 2]> = LANDMARK_SUBSET
        .iter()
        .map(|&i| crop.project(mesh.landmarks[3 * i], mesh.landmarks[3 * i + 1]))
        .collect();
    let words = input_values(&points).ok()?;
    words
        .iter()
        .all(|v| v.is_finite())
        .then(|| words.iter().flat_map(|v| v.to_le_bytes()).collect())
}

/// The blendshape call's input of `faces` faces.
#[must_use]
pub fn values_input(faces: usize) -> ValuesSpec {
    debug_assert_eq!(INPUT_BYTES, INPUT_ROWS * INPUT_CHANNELS * 4);
    ValuesSpec {
        name: VALUES_INPUT,
        shape: [faces as i64, INPUT_BYTES as i64],
    }
}

/// The two scores of each face of one blendshape answer of `n` faces.
///
/// # Errors
///
/// The output is missing, is not FP32 or has another shape.
pub fn scores(outputs: &[gpu_frame::OutputTensor], n: usize) -> Result<Vec<[f32; 2]>, String> {
    let (_, values) = super::fp32_output(outputs, EXPRESSIONS)?;
    if values.len() != 2 * n {
        return Err(format!(
            "the blendshape model answered {} values for {n} faces",
            values.len()
        ));
    }
    Ok(values.chunks(2).map(|c| [c[0], c[1]]).collect())
}

/// `face_expressions` `[n, 2]` (NaN rows for the faces not judged) and `face_expressed` `[n]`.
#[must_use]
pub fn outputs(scored: &[Option<[f32; 2]>]) -> Vec<(&'static str, Tensor)> {
    let n = scored.len() as i64;
    vec![
        (
            "face_expressions",
            Tensor::Fp32 {
                shape: vec![n, 2],
                data: scored
                    .iter()
                    .flat_map(|s| s.unwrap_or([f32::NAN; 2]))
                    .collect(),
            },
        ),
        (
            "face_expressed",
            Tensor::Bool {
                shape: vec![n],
                data: scored.iter().map(Option::is_some).collect(),
            },
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::contract::contract;

    fn spec(min_side_px: u32, batch: u32) -> ExpressionSpec {
        ExpressionSpec {
            landmarker: "facemesh_v2".into(),
            blendshapes: "blendshape_v2".into(),
            batch,
            min_side_px,
            given: None,
        }
    }

    fn face(bbox: [f32; 4]) -> Face {
        let [x1, y1, x2, y2] = bbox;
        let (w, h) = (x2 - x1, y2 - y1);
        let at = |fx: f32, fy: f32| [x1 + fx * w, y1 + fy * h];
        let [a, b, c, d, e] = [
            at(0.3, 0.4),
            at(0.7, 0.4),
            at(0.5, 0.55),
            at(0.35, 0.75),
            at(0.65, 0.75),
        ];
        Face {
            bbox,
            landmarks: Some([a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1], e[0], e[1]]),
        }
    }

    #[test]
    fn the_columns_are_the_contracts_and_an_absent_face_is_nan_not_zero() {
        let names: Vec<&str> = contract()
            .plan
            .expression_columns
            .iter()
            .map(String::as_str)
            .collect();
        assert_eq!(names, crate::models::rows::COLUMNS);
        let out = outputs(&[Some([0.1, 0.9]), None]);
        let Tensor::Fp32 { shape, data } = &out[0].1 else {
            panic!("FP32");
        };
        assert_eq!(
            (out[0].0, shape.as_slice()),
            ("face_expressions", [2, 2].as_slice())
        );
        assert_eq!(data[..2], [0.1, 0.9]);
        assert!(data[2].is_nan() && data[3].is_nan());
        assert_eq!(
            out[1].1,
            Tensor::Bool {
                shape: vec![2],
                data: vec![true, false]
            }
        );
    }

    #[test]
    fn the_smallest_side_is_in_photo_pixels_and_a_face_without_points_is_not_judged() {
        // 100 frame pixels a side, the photo twice the frame: 200 photo pixels
        let faces = [
            face([0.0, 0.0, 100.0, 100.0]),
            face([200.0, 0.0, 260.0, 100.0]),
            Face {
                landmarks: None,
                ..face([300.0, 0.0, 400.0, 100.0])
            },
        ];
        let p = plan(&faces, &spec(150, 16), (2.0, 2.0));
        assert_eq!(
            p.crops.iter().map(Option::is_some).collect::<Vec<_>>(),
            [true, false, false]
        );
        let p = plan(&faces, &spec(200, 16), (2.0, 2.0));
        assert!(
            p.crops[0].is_some(),
            "a side equal to the smallest is judged"
        );
        let p = plan(&faces, &spec(201, 16), (2.0, 2.0));
        assert!(p.chunks.is_empty());
    }

    #[test]
    fn the_judged_faces_go_in_chunks_of_the_batch_in_face_order() {
        let faces: Vec<Face> = (0..5)
            .map(|i| face([i as f32 * 100.0, 0.0, i as f32 * 100.0 + 90.0, 90.0]))
            .collect();
        let p = plan(&faces, &spec(0, 2), (1.0, 1.0));
        let groups: Vec<Vec<usize>> = p.chunks.iter().map(|c| c.faces.clone()).collect();
        assert_eq!(groups, [vec![0, 1], vec![2, 3], vec![4]]);
        assert_eq!(p.chunks[0].input.shape, [2, 3, 256, 256]);
        assert_eq!(
            p.chunks[2].warps.inv,
            [p.crops[4].expect("a crop").warp().inv]
        );
        assert_eq!(values_input(3).shape, [3, 4864]);
    }

    #[test]
    fn given_faces_go_from_the_photos_pixels_to_the_frames() {
        let given = [GivenFace {
            bbox: [100.0, 50.0, 300.0, 250.0],
            landmarks: Some([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]),
        }];
        // the frame is the photo halved on each axis
        let faces = given_faces(&given, (4000, 3000), (2000, 1500));
        assert_eq!(faces[0].bbox, [50.0, 25.0, 150.0, 125.0]);
        assert_eq!(
            faces[0].landmarks,
            Some([5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0])
        );
    }

    #[test]
    fn a_mesh_with_every_point_at_one_place_has_no_values() {
        let crop = landmark_crop(
            [0.0, 0.0, 100.0, 100.0],
            &face([0.0, 0.0, 100.0, 100.0]).landmarks.expect("points"),
        )
        .expect("a crop");
        let flat = Mesh {
            landmarks: vec![5.0; LANDMARK_VALUES],
            presence: 0.9,
        };
        assert!(values(&crop, &flat).is_none());
        let short = Mesh {
            landmarks: vec![5.0; 3],
            presence: 0.9,
        };
        assert!(values(&crop, &short).is_none());
    }
}

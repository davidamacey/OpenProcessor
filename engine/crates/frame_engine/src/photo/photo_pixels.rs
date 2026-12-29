//! The answer's coordinates (`docs/design/large_photo_decode_plan.md` section 7). The engine
//! computes in the pixels of the frame it holds, which for a photo larger than the cap is the
//! photo reduced. The answer is in the photo's own pixels, so Python and the database learn no new
//! coordinate space: [`to_photo`] maps the pixel-unit outputs once, where the outputs are put in
//! the wire's order.
//!
//! Every output of the wire contract is in exactly one of three classes (`PIXEL_UNIT`,
//! `UNIT_FREE`, [`BYTES`]); a test walks the contract and fails on a name in none or in two.
//! At `photo == frame` nothing is touched, so the answer of a photo at or under the cap is
//! byte-identical to what it was.

use crate::pipeline::Tensor;

/// How an output in photo pixels is made from the frame's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mapping {
    /// The photo's upright size, written by the answer itself.
    PhotoSize,
    /// Pairs of `x, y` along the last axis: `x` by the width ratio, `y` by the height ratio.
    Axes,
    /// `[scale, pad_w, pad_h]` rows: the scale by `frame_long / photo_long`, the pads unchanged.
    Letterbox,
    /// In letterbox pixels, so it follows the letterbox: unchanged.
    FollowsLetterbox,
}

/// Outputs in pixel units, and how each reaches the photo's pixels.
#[cfg(test)]
pub const PIXEL_UNIT: [(&str, Mapping); 7] = [
    ("size", Mapping::PhotoSize),
    ("face_boxes", Mapping::Axes),
    ("face_landmarks", Mapping::Axes),
    ("ocr_quads", Mapping::Axes),
    ("letterbox", Mapping::Letterbox),
    ("det_letterbox", Mapping::Letterbox),
    ("det_boxes", Mapping::FollowsLetterbox),
];

/// Tensors with no unit, or normalised to something that does not change with the frame.
#[cfg(test)]
pub const UNIT_FREE: [&str; 38] = [
    "frame",
    "det_scores",
    "det_classes",
    "det_source",
    "whole_embedding",
    "crop_embeddings",
    "crop_embedded",
    "crop_class_ids",
    "crop_class_scores",
    "crop_classified",
    "blur_sums",
    "box_exposure",
    "face_scores",
    "face_blur_sums",
    "face_overflow",
    "face_embeddings",
    "face_embedded",
    "face_expressions",
    "face_expressed",
    "ocr_scores",
    "ocr_char_min",
    "ocr_det_scores",
    "ocr_overflow",
    "region_boxes",
    "region_scores",
    "region_classes",
    "region_counts",
    "quality_sums",
    "colour_counts",
    "sharpness_grid",
    "pose_boxes",
    "pose_keypoints",
    "pose_scores",
    "pose_classes",
    "obb_corners",
    "obb_boxes",
    "obb_scores",
    "obb_classes",
];

/// Outputs that are bytes, whatever the frame.
pub const BYTES: [&str; 9] = [
    "status",
    "decode_route",
    "branch_status",
    "detector_errors",
    "crop_jpegs",
    "ocr_texts",
    "derivative_jpegs",
    "derived_names",
    "thumbhash",
];

fn ratio(photo: u32, frame: u32) -> f64 {
    f64::from(photo) / f64::from(frame.max(1))
}

/// `data` with every even element (an `x`) times `rx` and every odd one (a `y`) times `ry`.
fn scale_axes(data: &mut [f32], rx: f64, ry: f64) {
    for (i, v) in data.iter_mut().enumerate() {
        let k = if i % 2 == 0 { rx } else { ry };
        *v = (f64::from(*v) * k) as f32;
    }
}

/// `outputs` with the pixel-unit tensors mapped from the frame's pixels to the photo's, both given
/// as upright `(width, height)`. A tensor of the wrong type or shape is left as it is.
pub fn to_photo(outputs: &mut [(&'static str, Tensor)], photo: (u32, u32), frame: (u32, u32)) {
    if photo == frame {
        return;
    }
    let (rx, ry) = (ratio(photo.0, frame.0), ratio(photo.1, frame.1));
    let long = f64::from(frame.0.max(frame.1)) / f64::from(photo.0.max(photo.1).max(1));
    for (name, tensor) in outputs.iter_mut() {
        match (*name, tensor) {
            ("face_boxes" | "face_landmarks" | "ocr_quads", Tensor::Fp32 { data, .. }) => {
                scale_axes(data, rx, ry);
            }
            ("letterbox" | "det_letterbox", Tensor::Fp64 { data, .. }) => {
                for row in data.as_chunks_mut::<3>().0 {
                    row[0] *= long;
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::contract::contract;

    fn fp32(shape: &[i64], data: &[f32]) -> Tensor {
        Tensor::Fp32 {
            shape: shape.to_vec(),
            data: data.to_vec(),
        }
    }

    fn outputs() -> Vec<(&'static str, Tensor)> {
        vec![
            ("face_boxes", fp32(&[1, 4], &[10.0, 20.0, 30.0, 40.0])),
            (
                "face_landmarks",
                fp32(
                    &[1, 10],
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                ),
            ),
            (
                "ocr_quads",
                fp32(&[1, 8], &[0.0, 0.0, 8.0, 0.0, 8.0, 4.0, 0.0, 4.0]),
            ),
            (
                "letterbox",
                Tensor::Fp64 {
                    shape: vec![3],
                    data: vec![640.0 / 11250.0, 0.0, 117.0],
                },
            ),
            (
                "det_letterbox",
                Tensor::Fp64 {
                    shape: vec![2, 3],
                    data: vec![0.05, 1.0, 2.0, 0.0, 0.0, 0.0],
                },
            ),
            ("det_boxes", fp32(&[1, 4], &[5.0, 6.0, 7.0, 8.0])),
            ("det_scores", fp32(&[1], &[0.9])),
            ("whole_embedding", fp32(&[2], &[0.5, -0.5])),
        ]
    }

    #[test]
    fn a_photo_at_its_frame_is_answered_byte_for_byte() {
        let mut got = outputs();
        to_photo(&mut got, (9999, 14999), (9999, 14999));
        assert_eq!(got, outputs());
    }

    #[test]
    fn pixel_pairs_are_mapped_per_axis() {
        let mut got = outputs();
        // the frame is half as wide and a third as tall as the photo
        to_photo(&mut got, (400, 600), (200, 200));
        let find = |name: &str| got.iter().find(|(n, _)| *n == name).expect(name).1.clone();
        assert_eq!(
            find("face_boxes"),
            fp32(&[1, 4], &[20.0, 60.0, 60.0, 120.0])
        );
        assert_eq!(
            find("face_landmarks"),
            fp32(
                &[1, 10],
                &[2.0, 6.0, 6.0, 12.0, 10.0, 18.0, 14.0, 24.0, 18.0, 30.0]
            )
        );
        assert_eq!(
            find("ocr_quads"),
            fp32(&[1, 8], &[0.0, 0.0, 16.0, 0.0, 16.0, 12.0, 0.0, 12.0])
        );
    }

    #[test]
    fn what_has_no_photo_pixel_unit_is_left_alone() {
        let mut got = outputs();
        to_photo(&mut got, (400, 600), (200, 200));
        for name in ["det_boxes", "det_scores", "whole_embedding"] {
            let before = outputs().into_iter().find(|(n, _)| *n == name).expect(name);
            let after = got.iter().find(|(n, _)| *n == name).expect(name);
            assert_eq!(&before, after, "{name}");
        }
    }

    #[test]
    fn the_letterbox_scale_is_that_of_the_photo_on_the_long_axis_and_a_zero_row_stays_zero() {
        // the plan's 150 MP photo and its frame at 3/4
        let (photo, frame) = ((9999, 14999), (7500, 11250));
        let mut got = outputs();
        to_photo(&mut got, photo, frame);
        let lb = |name: &str| match &got.iter().find(|(n, _)| *n == name).expect(name).1 {
            Tensor::Fp64 { data, .. } => data.clone(),
            other => panic!("{other:?}"),
        };
        let one = lb("letterbox");
        assert!((one[0] - 640.0 / 14999.0).abs() < 1e-15, "{}", one[0]);
        assert_eq!(&one[1..], &[0.0, 117.0], "the pads are unchanged");
        let rows = lb("det_letterbox");
        assert!((rows[0] - 0.05 * 11250.0 / 14999.0).abs() < 1e-15);
        assert_eq!(&rows[3..], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn every_output_of_the_contract_is_in_exactly_one_class() {
        let mut classed: Vec<&str> = PIXEL_UNIT.iter().map(|(n, _)| *n).collect();
        classed.extend(UNIT_FREE);
        classed.extend(BYTES);
        for out in &contract().outputs {
            let n = classed.iter().filter(|c| **c == out.name).count();
            assert_eq!(n, 1, "{} is in {n} classes", out.name);
        }
        let named: Vec<&str> = contract().outputs.iter().map(|o| o.name.as_str()).collect();
        for c in classed {
            assert!(named.contains(&c), "{c} is not an output of the contract");
        }
    }
}

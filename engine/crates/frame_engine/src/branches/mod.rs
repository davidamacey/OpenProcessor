//! The branches of phase N0 (`frame_engine/branches/`): what each cuts from the frame, the model
//! call it makes and how its answer becomes the photo's tensors. These modules are the plan-level
//! arithmetic only (geometry, chunking, the settle, the output tensors); the photo flow
//! (`photo.rs`) schedules them and the device runs their kernels.
//!
//! Built: `detect`, `embed_frame` and `embed_crops` with `crops: inline` (N0), `faces` and
//! `face_embed` (N1b), `expressions` (the face landmarker's eyes-closed and smile scores, plan 17
//! section 3.2), `ocr` and the renditions (`derivatives`, N1c), `signals` (the quality sums), `pose` (a key-point
//! model run on the whole photo, plan 13 section 4.6), `obb` (an oriented-box model run on the whole
//! photo), `classify_crops` (a classification model over the boxes of the crop list); every other
//! branch the protocol knows answers `unsupported_branch`.
//! `plates` and `square` are no branches of the protocol: the task layer alone asks for them.

pub mod area;
pub mod classify;
pub mod colour_names;
pub mod crops;
pub mod derivatives;
pub mod detect;
pub mod embed;
pub mod expressions;
pub mod faces;
pub mod obb;
pub mod ocr;
pub mod plates;
pub mod pose;
pub mod region;
pub mod signals;
pub mod square;

use std::borrow::Cow;

use gpu_frame::OutputTensor;

/// The branches this engine builds, each a `branch_status` entry.
pub const BUILT: [&str; 13] = [
    "detect",
    "pose",
    "obb",
    "embed_frame",
    "embed_crops",
    "classify_crops",
    "faces",
    "face_embed",
    "expressions",
    "ocr",
    "region",
    "derivatives",
    "signals",
];

/// One model call's input tensor as the model server is told it: a uint8 CHW batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputSpec {
    /// The model's input tensor name.
    pub name: &'static str,
    /// The input shape as `[batch, channels, height, width]`.
    pub shape: [i64; 4],
}

impl InputSpec {
    /// KServe v2 datatype of every input the engine sends.
    pub const DATATYPE: &'static str = "UINT8";

    /// Its bytes (uint8, so the element count).
    pub fn bytes(&self) -> usize {
        self.shape
            .iter()
            .map(|d| usize::try_from(*d).unwrap_or(0))
            .product()
    }
}

/// The named output of a call: its shape and its 4-byte elements, checked against both.
fn output_words<'a>(
    outputs: &'a [OutputTensor],
    name: &str,
    datatype: &str,
) -> Result<(&'a [i64], &'a [[u8; 4]]), String> {
    let t = outputs
        .iter()
        .find(|o| o.name == name)
        .ok_or_else(|| format!("the answer has no output {name}"))?;
    if t.datatype != datatype {
        return Err(format!("output {name} is {}, not {datatype}", t.datatype));
    }
    let count: usize = t
        .shape
        .iter()
        .map(|d| usize::try_from(*d).unwrap_or(0))
        .product();
    let (values, rest) = t.data.as_chunks::<4>();
    if !rest.is_empty() || values.len() != count {
        return Err(format!(
            "output {name}: {} bytes for shape {:?}",
            t.data.len(),
            t.shape
        ));
    }
    Ok((&t.shape, values))
}

/// The named output of a call as float32 values, with its shape: the answer's own bytes when they
/// sit where an `f32` may (an in-process model's map does), a copy of them when they do not. The
/// bytes are little-endian and so is every host the engine builds for (`models/wired.rs`).
///
/// # Errors
///
/// As [`fp32_output`].
pub(crate) fn fp32_values<'a>(
    outputs: &'a [OutputTensor],
    name: &str,
) -> Result<(&'a [i64], Cow<'a, [f32]>), String> {
    let (shape, words) = output_words(outputs, name, "FP32")?;
    let values = bytemuck::try_cast_slice(words).map_or_else(
        |_| Cow::Owned(words.iter().map(|b| f32::from_le_bytes(*b)).collect()),
        Cow::Borrowed,
    );
    Ok((shape, values))
}

/// The named output of a call as float32 values, with its shape.
///
/// # Errors
///
/// The output is missing, is not FP32, or its byte length does not match its shape.
pub fn fp32_output<'a>(
    outputs: &'a [OutputTensor],
    name: &str,
) -> Result<(&'a [i64], Vec<f32>), String> {
    let (shape, values) = fp32_values(outputs, name)?;
    Ok((shape, values.into_owned()))
}

/// The rows of the first batch of the answer's `output0`: the width of a row and the values, row
/// after row. The answer is `[batch, rows, cols]` or `[rows, cols]`; `expected` names the shape the
/// caller wants, for the error.
///
/// # Errors
///
/// The output is missing, is not FP32, or has another shape.
pub fn first_batch_rows(
    outputs: &[OutputTensor],
    output: &str,
    expected: &str,
) -> Result<(usize, Vec<f32>), String> {
    let (shape, mut values) = fp32_output(outputs, output)?;
    let (rows, cols) = match shape {
        [_, rows, cols] | [rows, cols] => (
            usize::try_from(*rows).unwrap_or(0),
            usize::try_from(*cols).unwrap_or(0),
        ),
        other => return Err(format!("{output} has shape {other:?}, not {expected}")),
    };
    values.truncate(rows * cols);
    Ok((cols, values))
}

/// The named output of a call as int32 values, with its shape (the OCR recogniser's `indices`).
///
/// # Errors
///
/// The output is missing, is not INT32, or its byte length does not match its shape.
pub fn int32_output<'a>(
    outputs: &'a [OutputTensor],
    name: &str,
) -> Result<(&'a [i64], Vec<i32>), String> {
    let (shape, words) = output_words(outputs, name, "INT32")?;
    Ok((
        shape,
        words.iter().map(|b| i32::from_le_bytes(*b)).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::*;

    fn tensor(datatype: &str, shape: Vec<i64>, data: Vec<u8>) -> OutputTensor {
        OutputTensor {
            name: "o".into(),
            datatype: datatype.into(),
            shape,
            data: Bytes::from(data),
        }
    }

    #[test]
    fn an_fp32_output_is_read_little_endian_and_checked_against_its_shape() {
        let data: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let outputs = [tensor("FP32", vec![1, 2], data.clone())];
        let (shape, values) = fp32_output(&outputs, "o").expect("read");
        assert_eq!((shape, values), (&[1i64, 2][..], vec![1.5, -2.0]));
        assert!(fp32_output(&outputs, "missing").is_err());
        assert!(fp32_output(&[tensor("FP16", vec![1, 2], data.clone())], "o").is_err());
        assert!(fp32_output(&[tensor("FP32", vec![1, 3], data)], "o").is_err());
        let ints = [tensor(
            "INT32",
            vec![2],
            [7i32, -1].iter().flat_map(|v| v.to_le_bytes()).collect(),
        )];
        assert_eq!(int32_output(&ints, "o").expect("read").1, vec![7, -1]);
        assert!(
            int32_output(&outputs, "o").is_err(),
            "an FP32 output is not INT32"
        );
        assert_eq!(
            InputSpec {
                name: "images",
                shape: [2, 3, 224, 224]
            }
            .bytes(),
            2 * 3 * 224 * 224
        );
    }

    #[test]
    fn values_are_borrowed_where_an_f32_may_sit_and_copied_where_it_may_not() {
        let values = [1.5f32, -2.0, f32::MIN_POSITIVE];
        // the same bytes four times in one allocation, 13 bytes apart: exactly one copy is aligned
        let mut four = Vec::new();
        for _ in 0..4 {
            four.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            four.push(0);
        }
        let four = Bytes::from(four);
        let mut borrowed = 0;
        for copy in 0..4 {
            let outputs = [OutputTensor {
                name: "o".into(),
                datatype: "FP32".into(),
                shape: vec![3],
                data: four.slice(copy * 13..copy * 13 + 12),
            }];
            let (_, read) = fp32_values(&outputs, "o").expect("read");
            assert_eq!(read[..], values, "copy {copy}");
            if matches!(read, Cow::Borrowed(_)) {
                assert_eq!(read.as_ptr().cast::<u8>(), outputs[0].data.as_ptr());
                borrowed += 1;
            }
        }
        assert_eq!(
            borrowed, 1,
            "the aligned copy, and no other, is read in place"
        );
    }
}

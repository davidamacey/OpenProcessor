//! The detector's compact answer: per image the cells of the output that hold an anchor at or above
//! a floor (`face_cell_*`, plan 06 K3), in place of the nine head tensors of every anchor.
//!
//! The model writes it ([`tensors`]) and [`super::settle`] reads it ([`read`]). Four tensors, the
//! images of a call one after another with no padding:
//!
//! * `face_cell_counts` `INT32 [images]`: how many cells each image has;
//! * `face_cell_floor` `FP32 [images]`: the floor the image's cells were gathered at, `0` for an
//!   image that holds every cell (a crowd above the cap, an FP32 rerun, a session with no compact
//!   read). A reader whose threshold is below an image's floor cannot use it and says so;
//! * `face_cell_ids` `INT32 [cells]`: each cell's index in the detector's output, ascending inside
//!   an image;
//! * `face_cell_values` `FP32 [cells, 30]`: each cell's scores, boxes and landmarks.

use gpu_frame::OutputTensor;

use super::scrfd::CELL_FLOATS;
use crate::branches::{fp32_output, int32_output};

/// The four tensors' names, in the order [`tensors`] writes them.
pub const NAMES: [&str; 4] = [
    "face_cell_counts",
    "face_cell_floor",
    "face_cell_ids",
    "face_cell_values",
];

/// One image's cells.
#[derive(Debug, Clone, PartialEq)]
pub struct CellImage {
    /// The floor the cells were gathered at; `0` when the image holds every cell.
    pub floor: f32,
    /// The cells' indices, ascending.
    pub ids: Vec<u32>,
    /// [`CELL_FLOATS`] values per cell, in the order of `ids`.
    pub values: Vec<f32>,
}

impl CellImage {
    /// An image that holds all of its cells, `values` being the output buffer of the image.
    ///
    /// # Panics
    ///
    /// When `values` is not whole cells, or holds more than `u32::MAX` of them.
    #[must_use]
    pub fn whole(values: Vec<f32>) -> Self {
        assert!(values.len().is_multiple_of(CELL_FLOATS), "whole cells");
        let cells = u32::try_from(values.len() / CELL_FLOATS).expect("a cell count");
        Self {
            floor: 0.0,
            ids: (0..cells).collect(),
            values,
        }
    }
}

fn dim(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The answer of a call whose images are `images`.
///
/// # Panics
///
/// When an image holds a cell index past `i32::MAX`, which a detector's grid never does.
#[must_use]
pub fn tensors(images: &[CellImage]) -> Vec<OutputTensor> {
    let counts: Vec<i32> = images
        .iter()
        .map(|i| i32::try_from(i.ids.len()).expect("a cell count"))
        .collect();
    let floors: Vec<f32> = images.iter().map(|i| i.floor).collect();
    let ids: Vec<i32> = images
        .iter()
        .flat_map(|i| {
            i.ids
                .iter()
                .map(|id| i32::try_from(*id).expect("a cell index"))
        })
        .collect();
    let values: Vec<f32> = images
        .iter()
        .flat_map(|i| i.values.iter().copied())
        .collect();
    let cells = ids.len();
    let int32 = |name: &str, shape: Vec<i64>, v: &[i32]| OutputTensor {
        name: name.to_owned(),
        datatype: "INT32".to_owned(),
        shape,
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let fp32 = |name: &str, shape: Vec<i64>, v: &[f32]| OutputTensor {
        name: name.to_owned(),
        datatype: "FP32".to_owned(),
        shape,
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    vec![
        int32(NAMES[0], vec![dim(images.len())], &counts),
        fp32(NAMES[1], vec![dim(images.len())], &floors),
        int32(NAMES[2], vec![dim(cells)], &ids),
        fp32(NAMES[3], vec![dim(cells), dim(CELL_FLOATS)], &values),
    ]
}

/// Whether a call's requested output names ask for the compact answer.
#[must_use]
pub fn asked(requested: &[String]) -> bool {
    NAMES.iter().all(|n| requested.iter().any(|r| r == n))
}

/// Whether `outputs` is a compact answer.
#[must_use]
pub fn is_compact(outputs: &[OutputTensor]) -> bool {
    outputs.iter().any(|t| t.name == NAMES[0])
}

/// The images of a compact answer.
///
/// # Errors
///
/// A tensor is missing, of another type or shape, or the counts do not add up to the cells.
pub fn read(outputs: &[OutputTensor]) -> Result<Vec<CellImage>, String> {
    let (_, counts) = int32_output(outputs, NAMES[0])?;
    let (_, floors) = fp32_output(outputs, NAMES[1])?;
    let (_, ids) = int32_output(outputs, NAMES[2])?;
    let (_, values) = fp32_output(outputs, NAMES[3])?;
    let counts: Vec<usize> = counts
        .iter()
        .map(|c| usize::try_from(*c).map_err(|_| format!("a negative cell count {c}")))
        .collect::<Result<_, _>>()?;
    if floors.len() != counts.len()
        || counts.iter().sum::<usize>() != ids.len()
        || values.len() != ids.len() * CELL_FLOATS
    {
        return Err(format!(
            "{} counts, {} floors, {} cell ids and {} values do not describe one answer",
            counts.len(),
            floors.len(),
            ids.len(),
            values.len()
        ));
    }
    let (mut at, mut images) = (0, Vec::with_capacity(counts.len()));
    for (count, floor) in counts.into_iter().zip(floors) {
        let ids = ids[at..at + count]
            .iter()
            .map(|id| u32::try_from(*id).map_err(|_| format!("a negative cell index {id}")))
            .collect::<Result<Vec<_>, _>>()?;
        images.push(CellImage {
            floor,
            ids,
            values: values[at * CELL_FLOATS..(at + count) * CELL_FLOATS].to_vec(),
        });
        at += count;
    }
    Ok(images)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(floor: f32, ids: &[u32]) -> CellImage {
        CellImage {
            floor,
            ids: ids.to_vec(),
            values: ids
                .iter()
                .flat_map(|id| (0..CELL_FLOATS).map(move |j| *id as f32 + j as f32 / 100.0))
                .collect(),
        }
    }

    #[test]
    fn the_images_of_a_call_round_trip_without_padding() {
        let images = [image(0.3, &[2, 9]), image(0.0, &[0, 1, 2]), image(0.3, &[])];
        let answer = tensors(&images);
        assert_eq!(
            answer.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
            NAMES
        );
        assert!(is_compact(&answer));
        assert_eq!(read(&answer).expect("reads"), images);
    }

    #[test]
    fn a_whole_image_holds_every_cell_at_floor_zero() {
        let values: Vec<f32> = (0..3 * CELL_FLOATS).map(|v| v as f32).collect();
        let whole = CellImage::whole(values.clone());
        assert_eq!((whole.floor, whole.ids.as_slice()), (0.0, &[0, 1, 2][..]));
        assert_eq!(whole.values, values);
    }

    #[test]
    fn an_answer_whose_tensors_disagree_is_refused() {
        let mut answer = tensors(&[image(0.3, &[1, 2])]);
        answer[0] = tensors(&[image(0.3, &[1, 2, 3])]).remove(0);
        assert!(read(&answer).is_err());
        assert!(read(&answer[..2]).is_err(), "a tensor missing");
        assert!(!is_compact(&[]));
    }
}

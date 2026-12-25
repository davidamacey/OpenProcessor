//! `embed_frame` (round 1) and `embed_crops` (round 2) (`frame_engine/branches/embed.py`):
//! encoder squares cut from the frame, each encoder a model of its own.
//!
//! The whole-frame square is the frame resampled (antialiased) with its shorter edge at the
//! encoder size, centre crop (`whole_square_geometry`). A crop square is the whole rectangle
//! scaled to fit the square with its aspect kept, on a square of the plan's fill
//! (`letterbox_geometry`), antialiased when the rectangle is larger than the square and plain
//! bilinear when it is smaller (the same filter, `filter_weights`). The squares go to the
//! encoder in calls of the plan's batch; `embed_classes` picks which detections get one.
//!
//! MobileCLIP's two recipes cut the same way with OpenCV's plain bilinear instead:
//! `whole_frame_bilinear` is the whole-frame square with `Filter::Bilinear`, and
//! `center_crop_bilinear` cuts the box, takes its shorter side to the size and keeps the centred
//! square (`whole_square_geometry` of the box), so every byte of the square is written and no
//! fill is needed.
//!
//! `center_crop_antialias` is the input of a classifier (`classify.rs`): the box is resampled
//! antialiased and cut where torchvision cuts it (`classifier_square_geometry`).

use std::collections::BTreeSet;

use gpu_frame::OutputTensor;

use super::{InputSpec, fp32_output};
use crate::geometry::{
    GeometryError, classifier_square_geometry, letterbox_geometry, whole_square_geometry,
};
use crate::kernels::{Filter, Resample};
use crate::pipeline::Tensor;
use crate::wire::plan::{CropEmbedSpec, EmbedSpec};

/// Name of the embedding model's input tensor.
pub const INPUT: &str = "images";
/// Name of the embedding model's output tensor, `[rows, dim]` float32.
pub const OUTPUT: &str = "image_embeddings";

/// The filter of the frame square under a `frame_recipe` word.
fn frame_filter(recipe: &str) -> Result<Filter, GeometryError> {
    match recipe {
        "whole_frame" => Ok(Filter::Antialias),
        "whole_frame_bilinear" => Ok(Filter::Bilinear),
        // the wire has checked the word against the contract; a word that got here is refused
        _ => Err(GeometryError::EmptyWindow),
    }
}

/// How a box becomes its square: the `crop_recipe` words.
#[derive(Clone, Copy)]
enum BoxCut {
    /// The whole box scaled to fit, on the fill.
    Letterbox,
    /// The shorter side to the size, the centred square kept.
    CenterCrop,
    /// A classifier's cut: antialiased, placed as torchvision places it.
    CenterCropAntialias,
}

impl BoxCut {
    fn of(recipe: &str) -> Result<Self, GeometryError> {
        match recipe {
            "letterbox" => Ok(Self::Letterbox),
            "center_crop_bilinear" => Ok(Self::CenterCrop),
            "center_crop_antialias" => Ok(Self::CenterCropAntialias),
            // as `frame_filter`
            _ => Err(GeometryError::EmptyWindow),
        }
    }

    /// The resample of the `k`-th rectangle of a chunk into its square of `t x t` pixels.
    fn resample(self, rect: &[i64; 4], k: usize, t: i64) -> Result<Resample, GeometryError> {
        let [x1, y1, x2, y2] = *rect;
        let (rw, rh) = (x2 - x1, y2 - y1);
        let square = usize_of(3 * t * t)?;
        let (g, window, offset, filter) = match self {
            Self::Letterbox => {
                let g = letterbox_geometry(rw, rh, t)?;
                (
                    (g.new_w, g.new_h),
                    [0, 0, g.new_w, g.new_h],
                    usize_of(g.top * t + g.left)?,
                    Filter::Antialias,
                )
            }
            Self::CenterCrop => {
                let g = whole_square_geometry(rw, rh, t)?;
                (
                    (g.new_w, g.new_h),
                    [g.left, g.top, t, t],
                    0,
                    Filter::Bilinear,
                )
            }
            Self::CenterCropAntialias => {
                let g = classifier_square_geometry(rw, rh, t)?;
                (
                    (g.new_w, g.new_h),
                    [g.left, g.top, t, t],
                    0,
                    Filter::Antialias,
                )
            }
        };
        Ok(Resample {
            roi: [x1, y1, rw, rh],
            size: g.into(),
            window,
            dst_offset: k * square + offset,
            plane: t * t,
            row_stride: t,
            filter,
        })
    }
}

fn usize_of(v: i64) -> Result<usize, GeometryError> {
    usize::try_from(v).map_err(|_| GeometryError::EmptyWindow)
}

/// The frame encoder's input for a frame of `w x h`: one square, one resample.
///
/// # Errors
///
/// The frame has a degenerate size, the square window is empty or the recipe is not one of the
/// contract's.
pub fn frame_square(
    spec: &EmbedSpec,
    w: u32,
    h: u32,
) -> Result<(InputSpec, Resample), GeometryError> {
    let t = i64::from(spec.size);
    let g = whole_square_geometry(i64::from(w), i64::from(h), t)?;
    Ok((
        InputSpec {
            name: INPUT,
            shape: [1, 3, t, t],
        },
        Resample {
            roi: [0, 0, i64::from(w), i64::from(h)],
            size: [g.new_w, g.new_h],
            window: [g.left, g.top, t, t],
            dst_offset: 0,
            plane: t * t,
            row_stride: t,
            filter: frame_filter(&spec.frame_recipe)?,
        },
    ))
}

/// One crop encoder call: its rectangles' squares in one input, on the fill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    /// The encoder input tensor for this chunk: name and `[n, 3, size, size]` shape.
    pub input: InputSpec,
    /// Letterbox padding value, 0 to 255.
    pub fill: u8,
    /// One resample per rectangle, each writing into its own square of the input.
    pub resamples: Vec<Resample>,
}

/// What a branch over boxes sends: which of them are picked, and the calls of their squares.
#[derive(Debug, Clone, PartialEq)]
pub struct CropPlan {
    /// One flag per detection: whether its crop is sent to the model.
    pub picked: Vec<bool>,
    /// The model calls, in detection order, each at most the plan's batch in size.
    pub chunks: Vec<Chunk>,
}

/// How a plan's boxes become model inputs: the input's name and side, the calls' size, the cut and
/// the padding of a letterbox.
#[derive(Debug, Clone, Copy)]
pub struct Squares<'a> {
    /// The model's input tensor name.
    pub input: &'static str,
    /// Side of each square, pixels.
    pub size: u32,
    /// Squares per call, at most.
    pub batch: u32,
    /// One of the contract's `crop_recipes`.
    pub recipe: &'a str,
    /// Letterbox padding value.
    pub fill: u8,
}

/// The calls of the picked rectangles' squares, in rectangle order, each at most the batch in size.
///
/// # Errors
///
/// A picked rectangle has a degenerate size, the square size does not fit the address range, or
/// the recipe is not one of the contract's.
pub fn square_chunks(
    squares: Squares<'_>,
    rects: &[[i64; 4]],
    picked: Vec<bool>,
) -> Result<CropPlan, GeometryError> {
    let t = i64::from(squares.size);
    let cut = BoxCut::of(squares.recipe)?;
    let batch = usize::try_from(squares.batch.max(1)).unwrap_or(1);
    let chosen: Vec<&[i64; 4]> = rects
        .iter()
        .zip(&picked)
        .filter_map(|(r, keep)| keep.then_some(r))
        .collect();
    let mut chunks = Vec::new();
    for group in chosen.chunks(batch) {
        let mut resamples = Vec::with_capacity(group.len());
        for (k, rect) in group.iter().copied().enumerate() {
            resamples.push(cut.resample(rect, k, t)?);
        }
        chunks.push(Chunk {
            input: InputSpec {
                name: squares.input,
                shape: [group.len() as i64, 3, t, t],
            },
            fill: squares.fill,
            resamples,
        });
    }
    Ok(CropPlan { picked, chunks })
}

/// `EmbedCrops.round2`'s cut: the picked rectangles, in chunks of the plan's batch. A rectangle
/// is picked when the set of the detector that gave it (`embed_classes[sources[k]]`, the main
/// detector's first) is absent, or holds its class; stored boxes have no `sources` and no classes
/// and are all picked.
///
/// # Errors
///
/// A picked rectangle has a degenerate size, the square size does not fit the address range, or
/// the recipe is not one of the contract's.
pub fn crop_plan(
    spec: &CropEmbedSpec,
    embed_classes: &[Option<&BTreeSet<u32>>],
    rects: &[[i64; 4]],
    classes: Option<&[i32]>,
    sources: &[usize],
) -> Result<CropPlan, GeometryError> {
    let picked: Vec<bool> = match classes {
        Some(classes) => classes
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let wanted = sources
                    .get(k)
                    .and_then(|source| embed_classes.get(*source))
                    .copied()
                    .flatten();
                wanted.is_none_or(|w| u32::try_from(*c).is_ok_and(|c| w.contains(&c)))
            })
            .collect(),
        None => vec![true; rects.len()],
    };
    let squares = Squares {
        input: INPUT,
        size: spec.size,
        batch: spec.batch,
        recipe: &spec.crop_recipe,
        fill: u8::try_from(spec.fill).unwrap_or(u8::MAX),
    };
    square_chunks(squares, rects, picked)
}

/// The vectors of one encoder answer: output `name`, `[rows, dim]` float32.
///
/// # Errors
///
/// The output is missing, is not FP32, or is not `[rows, dim]`.
pub fn vectors(outputs: &[OutputTensor], name: &str) -> Result<(usize, usize, Vec<f32>), String> {
    let (shape, values) = fp32_output(outputs, name)?;
    match shape {
        [rows, dim] => Ok((
            usize::try_from(*rows).unwrap_or(0),
            usize::try_from(*dim).unwrap_or(0),
            values,
        )),
        other => Err(format!("{name} has shape {other:?}, not [rows, dim]")),
    }
}

/// The vectors of several calls of one encoder stacked (`np.concatenate(axis=0)`): rows, width
/// (0 when there is no row: no row tells the encoder's width) and the values.
///
/// # Errors
///
/// An answer's output is invalid (see `vectors`) or two answers have different widths.
pub fn stacked(
    answers: &[Vec<OutputTensor>],
    name: &str,
) -> Result<(usize, usize, Vec<f32>), String> {
    let mut data = Vec::new();
    let (mut rows, mut width) = (0usize, None);
    for answer in answers {
        let (n, dim, values) = vectors(answer, name)?;
        if width.is_some_and(|w| w != dim) {
            return Err(format!("{name} widths differ between calls"));
        }
        width = Some(dim);
        rows += n;
        data.extend(values);
    }
    let dim = if rows == 0 { 0 } else { width.unwrap_or(0) };
    Ok((rows, dim, data))
}

/// `whole_embedding`: the first (only) row of the frame encoder's answer.
///
/// # Errors
///
/// The output is invalid (see `vectors`) or has no row.
pub fn whole_embedding(outputs: &[OutputTensor]) -> Result<Tensor, String> {
    let (rows, dim, mut data) = vectors(outputs, OUTPUT)?;
    if rows == 0 {
        return Err(format!("{OUTPUT} has no row"));
    }
    data.truncate(dim);
    Ok(Tensor::Fp32 {
        shape: vec![dim as i64],
        data,
    })
}

/// A vectors tensor (`[rows, dim]` float32) and its flags (one per candidate: whether it has a
/// row), under `names`.
pub fn flagged(
    names: [&'static str; 2],
    flags: &[bool],
    (rows, dim, data): (usize, usize, Vec<f32>),
) -> [(&'static str, Tensor); 2] {
    [
        (
            names[0],
            Tensor::Fp32 {
                shape: vec![rows as i64, dim as i64],
                data,
            },
        ),
        (
            names[1],
            Tensor::Bool {
                shape: vec![flags.len() as i64],
                data: flags.to_vec(),
            },
        ),
    ]
}

/// `crop_embeddings` (`[picked, dim]`, `(0, 0)` when nothing was picked: no row tells the crop
/// encoder's width) and `crop_embedded`, one flag per detection.
///
/// # Errors
///
/// As [`stacked`].
pub fn crop_outputs(
    picked: &[bool],
    answers: &[Vec<OutputTensor>],
) -> Result<[(&'static str, Tensor); 2], String> {
    Ok(flagged(
        ["crop_embeddings", "crop_embedded"],
        picked,
        stacked(answers, OUTPUT)?,
    ))
}

#[cfg(test)]
#[path = "embed_tests.rs"]
mod tests;

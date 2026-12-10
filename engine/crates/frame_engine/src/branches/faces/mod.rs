//! `faces` (round 1, settle on the finish pool) and `face_embed` (round 2)
//! (`frame_engine/branches/faces.py`): SCRFD on passes cut from the frame, then ArcFace on
//! five-point aligned faces sampled from the full-resolution frame.
//!
//! `faces`: every pass of the photo ([`passes::plan_passes`]: the whole frame in the detector's
//! input, the optional coarse square and tiles) is resampled from the frame, plain bilinear as
//! the reference's `cv2.resize`, into its own zero-filled input at the top-left; the passes go to
//! the detector in calls of [`PASSES_PER_CALL`]. The settle decodes each pass (anchors, the score
//! threshold), maps it to source pixels and runs one NMS over every pass, the `max_faces` cap
//! counted in `face_overflow`. The face blur sums are `blur_sums`' arithmetic over each face box.
//!
//! `face_embed`: each face's similarity to the ArcFace template, its crop warped from the frame
//! into its slot of the recogniser batch (calls of the plan's `batch` faces), the vectors
//! L2-normalised. A face whose landmarks give no transform is not embedded (`face_embedded`); a
//! photo with no face makes no call.
//!
//! With `faces.regions` ([`region`]), each region adds a pass over itself after the others, and
//! the settle ends with one template face per region, so a drawn box always has a face to embed.
//!
//! Both models are the uint8-input builds (input `images`, the normalisation in the graph).

pub mod align;
pub mod cells;
pub mod embed;
pub mod passes;
pub mod region;
pub mod scrfd;
pub mod warp;

use gpu_frame::OutputTensor;

use self::passes::DetPass;
use self::scrfd::{Dets, Faces, StrideOut};
use super::InputSpec;
use crate::geometry::blur_rect;
use crate::kernels::{Filter, Resample};
use crate::pipeline::Tensor;
use crate::wire::plan::FaceSpec;

/// Both models' input name.
pub const INPUT: &str = "images";
/// The recogniser's output name.
pub const OUTPUT: &str = "output";
/// Detector inputs per call: a 20 MP photo with tiles is a few tens of passes, never one call.
pub const PASSES_PER_CALL: usize = 8;

/// One detector call: its input, the passes it holds (in batch order) and their resamples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetCall {
    /// The detector's input: `[passes, 3, net_h, net_w]` uint8.
    pub input: InputSpec,
    /// The detector input's width, pixels: the anchor grid the settle decodes against.
    pub net_w: i64,
    /// The detector input's height, pixels.
    pub net_h: i64,
    /// The passes, in batch order.
    pub passes: Vec<DetPass>,
    /// Each pass's resample into its batch element.
    pub resamples: Vec<Resample>,
}

/// `Faces.round1`'s cut for a frame of `w x h`: the passes in calls of [`PASSES_PER_CALL`], each
/// pass's window at the top-left of its zero-filled `net x net` input.
///
/// # Errors
///
/// The frame size or the overlap gives no pass (the plan parser refuses such an overlap first).
pub fn detector_calls(spec: &FaceSpec, w: u32, h: u32) -> Result<Vec<DetCall>, String> {
    let net = i64::from(spec.input_size);
    let no_pass = || format!("no face passes for a {w}x{h} frame");
    let mut all = passes::plan_passes(
        i64::from(w),
        i64::from(h),
        net,
        i64::from(spec.coarse),
        i64::from(spec.tile_side),
        i64::from(spec.overlap),
    )
    .ok_or_else(no_pass)?;
    for r in &spec.regions {
        all.push(region::region_pass(i64::from(w), i64::from(h), net, r).ok_or_else(no_pass)?);
    }
    all.chunks(PASSES_PER_CALL)
        .map(|chunk| call_of(chunk, (net, net), (w, h)))
        .collect()
}

/// A call of `passes` into `net` (`(width, height)`) inputs, each pass's window at the top-left
/// of its own zero-filled input, cut from a frame of `frame` (`(width, height)`).
fn call_of(passes: &[DetPass], net: (i64, i64), frame: (u32, u32)) -> Result<DetCall, String> {
    let (net_w, net_h) = net;
    let square = usize::try_from(3 * net_w * net_h).map_err(|_| "a face input past usize")?;
    Ok(DetCall {
        input: InputSpec {
            name: INPUT,
            shape: [passes.len() as i64, 3, net_h, net_w],
        },
        net_w,
        net_h,
        resamples: passes
            .iter()
            .enumerate()
            .map(|(i, p)| Resample {
                roi: [0, 0, i64::from(frame.0), i64::from(frame.1)],
                size: p.scaled,
                window: p.window,
                dst_offset: i * square,
                plane: net_w * net_h,
                row_stride: net_w,
                filter: Filter::Bilinear,
            })
            .collect(),
        passes: passes.to_vec(),
    })
}

/// The one call of a video's face detector at a rectangle of its shape set: the whole frame fitted
/// into `net_w` x `net_h` at the input's top-left ([`passes::whole_pass_rect`]); no coarse pass,
/// no tiles. The settle maps its faces back by the one scale per axis.
///
/// # Errors
///
/// The frame or the input has no area.
pub fn rect_call(w: u32, h: u32, net_w: u32, net_h: u32) -> Result<DetCall, String> {
    let pass = passes::whole_pass_rect(
        i64::from(w),
        i64::from(h),
        i64::from(net_w),
        i64::from(net_h),
    )
    .ok_or_else(|| format!("no face pass for a {w}x{h} frame in {net_w}x{net_h}"))?;
    call_of(&[pass], (i64::from(net_w), i64::from(net_h)), (w, h))
}

/// Batch element `i` of a `[batch, ...]` float32 output, checked to split evenly.
fn element<'a>(shape: &[i64], values: &'a [f32], i: usize) -> Result<&'a [f32], String> {
    let batch = shape
        .first()
        .and_then(|b| usize::try_from(*b).ok())
        .filter(|b| *b > 0 && values.len().is_multiple_of(*b))
        .ok_or_else(|| format!("a face detector output of shape {shape:?}"))?;
    let per = values.len() / batch;
    values
        .get(i * per..(i + 1) * per)
        .ok_or_else(|| format!("no batch element {i} in shape {shape:?}"))
}

/// One float32 output: its shape and values.
type Fp32Output = (Vec<i64>, Vec<f32>);

/// One call's nine outputs, in [`scrfd::OUTPUT_NAMES`] order.
fn call_outputs(outputs: &[OutputTensor]) -> Result<Vec<Fp32Output>, String> {
    scrfd::OUTPUT_NAMES
        .iter()
        .map(|name| super::fp32_output(outputs, name).map(|(s, v)| (s.to_vec(), v)))
        .collect()
}

/// What one call's answer holds: the nine head tensors of every anchor, or the cells a compact
/// read kept ([`cells`]).
enum Source {
    Grid(Vec<Fp32Output>),
    Cells(Vec<cells::CellImage>),
}

/// Pass `i` of `call` decoded at `threshold`. A compact answer made at a floor above the
/// threshold lacks anchors the threshold would keep: it is refused, never decoded.
fn decode_pass(
    source: &Source,
    (i, call): (usize, &DetCall),
    threshold: f32,
) -> Result<Dets, String> {
    let (net_w, net_h) = (call.net_w as usize, call.net_h as usize);
    match source {
        Source::Grid(outs) => {
            let part = |k: usize| element(&outs[k].0, &outs[k].1, i);
            let strides = [0, 1, 2].map(|level| {
                Ok::<_, String>(StrideOut {
                    scores: part(level)?,
                    boxes: part(3 + level)?,
                    kps: part(6 + level)?,
                })
            });
            let [a, b, c] = strides;
            scrfd::decode(&[a?, b?, c?], net_w, net_h, threshold)
        }
        Source::Cells(images) => {
            let image = &images[i];
            if image.floor > threshold {
                return Err(format!(
                    "cells gathered at the floor {} cannot serve the threshold {threshold}",
                    image.floor
                ));
            }
            scrfd::decode_rows(&image.ids, &image.values, net_h, net_w, threshold)
        }
    }
}

/// `Faces.settle`: every pass of every call decoded at `score_min`, mapped to source pixels,
/// merged by one NMS at `nms` and capped at `max_faces`, then one template face per region. `answers` holds one answer per call of
/// `calls`, in order. Runs on the finish pool.
///
/// # Errors
///
/// The answers do not match the calls: a missing answer or output, a non-FP32 output, or a
/// batch element whose anchors do not match the input's grid.
pub fn settle(
    spec: &FaceSpec,
    w: u32,
    h: u32,
    calls: &[DetCall],
    answers: &[Vec<OutputTensor>],
) -> Result<Faces, String> {
    if calls.len() != answers.len() {
        return Err(format!(
            "{} detector answers for {} calls",
            answers.len(),
            calls.len()
        ));
    }
    let threshold = spec.score_min as f32;
    let mut parts = Vec::new();
    for (call, answer) in calls.iter().zip(answers) {
        let source = if cells::is_compact(answer) {
            Source::Cells(cells::read(answer)?)
        } else {
            Source::Grid(call_outputs(answer)?)
        };
        if let Source::Cells(images) = &source
            && images.len() != call.passes.len()
        {
            return Err(format!(
                "{} images of cells for {} passes",
                images.len(),
                call.passes.len()
            ));
        }
        for (i, p) in call.passes.iter().enumerate() {
            let found = decode_pass(&source, (i, call), threshold)?;
            parts.push(scrfd::to_source(p, i64::from(w), i64::from(h), &found));
        }
    }
    let mut found = scrfd::merge(&parts, spec.nms as f32, spec.max_faces as usize);
    for r in &spec.regions {
        let (b, points) = region::template_face(r, i64::from(w), i64::from(h));
        found.dets.push(0.0, b, points);
    }
    Ok(found)
}

/// The settle's tensors: `face_boxes [n, 4]`, `face_scores [n]`, `face_landmarks [n, 10]` in
/// source pixels, best score first, and `face_overflow [1]`.
pub fn outputs(f: &Faces) -> Vec<(&'static str, Tensor)> {
    let d: &Dets = &f.dets;
    let n = d.len() as i64;
    vec![
        (
            "face_boxes",
            Tensor::Fp32 {
                shape: vec![n, 4],
                data: d.boxes.iter().flatten().copied().collect(),
            },
        ),
        (
            "face_scores",
            Tensor::Fp32 {
                shape: vec![n],
                data: d.scores.clone(),
            },
        ),
        (
            "face_landmarks",
            Tensor::Fp32 {
                shape: vec![n, 10],
                data: d.landmarks.iter().flatten().copied().collect(),
            },
        ),
        (
            "face_overflow",
            Tensor::Int32 {
                shape: vec![1],
                data: vec![i32::try_from(f.overflow).unwrap_or(i32::MAX)],
            },
        ),
    ]
}

/// Each face box clamped to the frame (`blur_rect`), `None` where nothing is inside; the
/// non-empty ones are what the blur kernel sums, in order.
pub fn blur_rects(f: &Faces, w: u32, h: u32) -> Vec<Option<[i64; 4]>> {
    f.dets
        .boxes
        .iter()
        .map(|b| blur_rect(b.map(f64::from), i64::from(w), i64::from(h)))
        .collect()
}

/// `face_blur_sums`, `int64 [faces, 3]`: (pixels, sum, sum of squares) of each clamped face box,
/// `(0, 0, 0)` for an empty one. `sums` holds one pair per non-empty rectangle, in order.
///
/// # Errors
///
/// `sums` does not hold exactly one pair per non-empty rectangle.
pub fn blur_sums(clamped: &[Option<[i64; 4]>], sums: &[[i64; 2]]) -> Result<Tensor, String> {
    let mut next = sums.iter();
    let mut data = Vec::with_capacity(3 * clamped.len());
    for r in clamped {
        data.extend(match r {
            Some([x1, y1, x2, y2]) => {
                let [s, q] = next.next().ok_or("fewer face blur sums than boxes")?;
                [(x2 - x1) * (y2 - y1), *s, *q]
            }
            None => [0, 0, 0],
        });
    }
    if next.next().is_some() {
        return Err("more face blur sums than boxes".into());
    }
    Ok(Tensor::Int64 {
        shape: vec![clamped.len() as i64, 3],
        data,
    })
}

#[cfg(test)]
mod rows_tests;
#[cfg(test)]
mod tests;

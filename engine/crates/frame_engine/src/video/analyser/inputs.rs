//! The input shapes of a video's two detectors (plan 06a F1): the square the models were converted
//! at, or the shape of the fixed set of three that the video's own frame size picks.

use super::{AnalyseError, ObjectModel, fault};
use crate::branches::faces::DetCall;
use crate::branches::{detect, faces};
use crate::geometry::DetShape;
use crate::kernels::Filter;
use crate::video::sampling::FrameSize;
use crate::video::settings::{DetectorShapes, FaceInput};
use crate::wire::plan::FaceSpec;

/// The object detector's resample of a video frame: OpenCV's `INTER_LINEAR` (the plain triangle),
/// what Ultralytics' `LetterBox` and its training loader resize with (ultralytics 8.4.220,
/// `data/augment.py` `LetterBox`, `data/base.py` `load_image`). The photo path's canvas uses the
/// antialiased triangle; on the video gate's measurements (lane v8-video-perf) the two score the
/// same on COCO val and on the judged faces, and the plain one agrees more with the other engine.
const OBJECT_FILTER: Filter = Filter::Bilinear;

/// The input of a detector converted at `side` for a shown frame, `(width, height)`: the square,
/// or the shape of the fixed set the frame's own size picks ([`DetShape::of_frame`]), which never
/// depends on what else runs.
fn net_of(rect: bool, side: u32, shown: FrameSize) -> (u32, u32) {
    let shape = if rect {
        DetShape::of_frame(i64::from(shown.width), i64::from(shown.height))
    } else {
        DetShape::Square
    };
    let (w, h) = shape.wh(side as usize);
    // a side of the set is at most `side` (a u32), so both fit
    (
        u32::try_from(w).unwrap_or(side),
        u32::try_from(h).unwrap_or(side),
    )
}

/// The object detector's input for a shown frame: the photo path's letterbox into the input
/// `shapes` gives, resampled with `OBJECT_FILTER`.
///
/// # Errors
///
/// [`AnalyseError`] for a frame size the letterbox cannot place.
pub fn object_canvas(
    model: &ObjectModel,
    shapes: DetectorShapes,
    shown: FrameSize,
) -> Result<detect::Canvas, AnalyseError> {
    let (net_w, net_h) = net_of(shapes == DetectorShapes::Rect, model.input_size, shown);
    let mut canvas =
        detect::canvas_rect(net_w, net_h, model.fill, shown.width, shown.height).map_err(fault)?;
    canvas.resample.filter = OBJECT_FILTER;
    Ok(canvas)
}

/// The face detector's calls for a shown frame: the photo path's whole-frame call at the model's
/// square, or with [`FaceInput::Rect`] one call at the shape the frame's size picks.
///
/// # Errors
///
/// The frame or the input has no area.
pub fn face_calls(
    spec: &FaceSpec,
    input: FaceInput,
    shown: FrameSize,
) -> Result<Vec<DetCall>, String> {
    match input {
        FaceInput::Square => faces::detector_calls(spec, shown.width, shown.height),
        FaceInput::Rect => {
            let (net_w, net_h) = net_of(true, spec.input_size, shown);
            faces::rect_call(shown.width, shown.height, net_w, net_h).map(|call| vec![call])
        }
    }
}

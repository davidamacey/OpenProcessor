//! The input shapes of the two detectors under the arms of plan 06a F1: the square, and the shape
//! the frame's own size picks.

use super::*;
use crate::branches::faces;
use crate::video::settings::{DetectorInputs, DetectorShapes, FaceInput};

fn rect_inputs() -> DetectorInputs {
    DetectorInputs {
        objects: DetectorShapes::Rect,
        faces: FaceInput::Rect,
    }
}

fn frame_of(width: u32, height: u32) -> DecodedFrame {
    DecodedFrame {
        coded_width: width,
        coded_height: height,
        display: Rect {
            left: 0,
            top: 0,
            right: width,
            bottom: height,
        },
        pitch: width as usize,
        ..frame()
    }
}

fn model() -> ObjectModel {
    ObjectModel {
        name: "yolo".into(),
        input_size: 640,
        fill: 114,
        threshold: 0.25,
    }
}

fn size(width: u32, height: u32) -> FrameSize {
    FrameSize { width, height }
}

#[test]
fn the_square_arm_keeps_the_square_input_for_every_frame_shape() {
    for (w, h) in [(1920, 1080), (1080, 1920), (1000, 750)] {
        let c = object_canvas(&model(), DetectorShapes::Square, size(w, h)).expect("canvas");
        assert_eq!(c.input.shape, [1, 3, 640, 640], "{w}x{h}");
        assert_eq!(c.resample.filter, Filter::Bilinear);
    }
}

#[test]
fn the_rect_arm_gives_each_frame_the_shape_its_own_size_picks() {
    let at = |w, h| {
        object_canvas(&model(), DetectorShapes::Rect, size(w, h))
            .expect("canvas")
            .input
            .shape
    };
    assert_eq!(at(1920, 1080), [1, 3, 384, 640]);
    assert_eq!(at(1080, 1920), [1, 3, 640, 384]);
    assert_eq!(at(1000, 750), [1, 3, 640, 640]);
    // the boundaries of 5:3 and 3:5 are exact
    assert_eq!(at(1000, 600), [1, 3, 384, 640]);
    assert_eq!(at(1000, 601), [1, 3, 640, 640]);
    assert_eq!(at(600, 1000), [1, 3, 640, 384]);
    assert_eq!(at(601, 1000), [1, 3, 640, 640]);
    // the letterbox is the rect one: 1920 x 1080 is 640 x 360 with 12 rows above and below
    let c = object_canvas(&model(), DetectorShapes::Rect, size(1920, 1080)).expect("canvas");
    assert_eq!(c.resample.size, [640, 360]);
    assert_eq!(c.resample.dst_offset, 12 * 640);
    assert_eq!(c.resample.filter, Filter::Bilinear);
}

#[test]
fn the_face_square_input_is_the_photo_paths_call() {
    let spec = config(0).faces.spec.clone();
    for (w, h) in [(1920, 1080), (1080, 1920)] {
        let calls = face_calls(&spec, FaceInput::Square, size(w, h)).expect("calls");
        let photo = faces::detector_calls(&spec, w, h).expect("calls");
        assert_eq!(calls.len(), photo.len());
        assert_eq!(calls[0].input.shape, [1, 3, 640, 640]);
        assert_eq!(calls[0].resamples, photo[0].resamples);
    }
}

#[test]
fn the_face_rect_input_is_one_whole_frame_call_at_the_shape_of_the_frame() {
    let spec = config(0).faces.spec.clone();
    let at = |w, h| face_calls(&spec, FaceInput::Rect, size(w, h)).expect("calls");
    for (w, h, shape) in [
        (1920, 1080, [1, 3, 384, 640]),
        (1080, 1920, [1, 3, 640, 384]),
        (1000, 750, [1, 3, 640, 640]),
    ] {
        let calls = at(w, h);
        assert_eq!(calls.len(), 1, "{w}x{h}");
        assert_eq!(calls[0].input.shape, shape, "{w}x{h}");
        assert_eq!(calls[0].passes.len(), 1);
    }
    assert!(face_calls(&spec, FaceInput::Rect, size(0, 10)).is_err());
}

#[test]
fn the_analyser_calls_both_detectors_at_the_shape_of_the_frame_under_the_rect_arm() {
    let mut cfg = (*config(0)).clone();
    cfg.inputs = rect_inputs();
    let stub = |log| Stub {
        log,
        objects: vec![],
        face_score: 0.0,
        fail_load: false,
        fail_stills: Vec::new(),
        step: 0,
    };
    // a 640 x 360 frame is wide (16:9): both detectors take the 640 x 384 rectangle
    let log = Arc::new(Mutex::new(cells_log()));
    let mut wide = Driver::new(stub(Arc::clone(&log)), Arc::new(cfg.clone()), &faces(true))
        .expect("an analyser");
    wide.observe(&frame_of(640, 360)).expect("observes");
    assert_eq!(log.lock().expect("log").inputs, [[1, 3, 384, 640]; 2]);
    // a 640 x 480 frame is neither wide nor tall: the square
    let log = Arc::new(Mutex::new(cells_log()));
    let mut square =
        Driver::new(stub(Arc::clone(&log)), Arc::new(cfg), &faces(true)).expect("an analyser");
    square.observe(&frame()).expect("observes");
    assert_eq!(log.lock().expect("log").inputs, [[1, 3, 640, 640]; 2]);
    // the square arm keeps the square for the wide frame
    let log = Arc::new(Mutex::new(cells_log()));
    let mut today = Driver::new(stub(Arc::clone(&log)), config(0), &faces(true)).expect("analyser");
    today.observe(&frame_of(640, 360)).expect("observes");
    assert_eq!(log.lock().expect("log").inputs, [[1, 3, 640, 640]; 2]);
}

/// A log whose detector offers a floor the faces' threshold is above, so the face answer is the
/// compact cells (empty here) that do not depend on the input's anchor count.
fn cells_log() -> Log {
    Log {
        floor: Some(0.1),
        ..Log::default()
    }
}

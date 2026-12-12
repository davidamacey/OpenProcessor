//! The native detectors of the video gate on a card side's shown frame, called the way the
//! analyser calls them (same canvas, settle, threshold and class filter).
#![allow(
    dead_code,
    reason = "each test binary uses its own part of this module"
)]

use std::io::Write;
use std::time::{Duration, Instant};

use frame_engine::branches::{detect, faces};
use frame_engine::kernels::Filter;
use frame_engine::video::analyser::{
    AnalyserConfig, DeviceCall, FrontCard, face_calls, object_canvas,
};
use frame_engine::video::card::{GpuPixels, GpuSlots};
use frame_engine::video::ring::Lease;
use frame_engine::video::sampling::FrameSize;
use frame_engine::video::stage::Halt;
use serde_json::{Value, json};

/// The card side of the rig's models.
pub type Cuda = frame_engine::models::InProcess<gpu_runtime::CudaDevice>;

/// The resample filter `var` names (`antialias`, `bilinear`), when set: the filter experiments of
/// the video gate override the detectors' own.
pub fn filter_override(var: &str) -> Option<Filter> {
    let name = std::env::var(var).ok()?;
    Some(match name.as_str() {
        "antialias" => Filter::Antialias,
        "bilinear" => Filter::Bilinear,
        other => panic!("{var}={other}: antialias or bilinear"),
    })
}

/// One model call on the shown frame `from`, waited for.
pub fn infer(
    pixels: &mut GpuPixels<Cuda>,
    from: &Lease<GpuSlots>,
    call: &DeviceCall<'_>,
) -> Result<Vec<gpu_frame::OutputTensor>, String> {
    let answer = pixels
        .submit(
            from,
            std::slice::from_ref(call),
            &Halt::new(Box::new(|| None)),
        )
        .map_err(|e| e.to_string())?
        .pop()
        .ok_or("no answer")?;
    answer
        .wait_until(Instant::now() + Duration::from_secs(60))
        .map_err(|e| e.to_string())
}

/// The native detectors on the shown frame `from`, the way the analyser calls them (same canvas,
/// settle, threshold and class filter), as `(class, score, [x1, y1, x2, y2])`.
/// `OP_GATE_OBJECT_FILTER` and `OP_GATE_FACE_FILTER` override each detector's resample filter.
pub fn native_detections(
    pixels: &mut GpuPixels<Cuda>,
    from: &Lease<GpuSlots>,
    config: &AnalyserConfig,
    shown: FrameSize,
) -> Vec<(i32, f32, [f64; 4])> {
    let model = config
        .objects
        .as_ref()
        .expect("the default object detector");
    let mut canvas = object_canvas(model, config.inputs.objects, shown).expect("canvas");
    if let Some(f) = filter_override("OP_GATE_OBJECT_FILTER") {
        canvas.resample.filter = f;
    }
    let outputs = infer(
        pixels,
        from,
        &DeviceCall {
            model: &model.name,
            input: &canvas.input,
            fill: canvas.fill,
            resamples: std::slice::from_ref(&canvas.resample),
            outputs: &[detect::OUTPUT],
        },
    )
    .expect("object detector");
    let found =
        detect::settle(&outputs, &canvas.letterbox, shown.width, shown.height).expect("settle");
    let classes = config.labels.len();
    let mut out: Vec<(i32, f32, [f64; 4])> = found
        .frame_boxes()
        .into_iter()
        .zip(&found.scores)
        .zip(&found.classes)
        .filter(|&((_, s), &c)| {
            *s >= model.threshold && usize::try_from(c).is_ok_and(|c| c < classes)
        })
        .map(|((b, &s), &c)| (c, s, b))
        .collect();
    let spec = &config.faces.spec;
    let mut calls = face_calls(spec, config.inputs.faces, shown).expect("face calls");
    if let Some(f) = filter_override("OP_GATE_FACE_FILTER") {
        for r in calls.iter_mut().flat_map(|c| c.resamples.iter_mut()) {
            r.filter = f;
        }
    }
    let answers: Vec<_> = calls
        .iter()
        .map(|call| {
            infer(
                pixels,
                from,
                &DeviceCall {
                    model: &spec.detector,
                    input: &call.input,
                    fill: 0,
                    resamples: &call.resamples,
                    outputs: &faces::scrfd::OUTPUT_NAMES,
                },
            )
            .expect("face detector")
        })
        .collect();
    let faces_found =
        faces::settle(spec, shown.width, shown.height, &calls, &answers).expect("face settle");
    let face_class = i32::try_from(classes).expect("class count");
    out.extend(
        faces_found
            .dets
            .boxes
            .iter()
            .zip(&faces_found.dets.scores)
            .map(|(b, &s)| (face_class, s, b.map(f64::from))),
    );
    out
}

/// One line of the native detectors' output on the shown frame `from`, at `(clip, frame, t)`.
pub fn write_detections(
    out: &mut impl Write,
    (clip, frame, t): (usize, usize, f64),
    pixels: &mut GpuPixels<Cuda>,
    from: &Lease<GpuSlots>,
    config: &AnalyserConfig,
    shown: FrameSize,
) {
    let dets: Vec<Value> = native_detections(pixels, from, config, shown)
        .into_iter()
        .map(|(c, score, b)| json!({"class": c, "conf": score, "xyxy": b}))
        .collect();
    writeln!(
        out,
        "{}",
        json!({"ref": clip, "frame": frame, "t": t, "detections": dets})
    )
    .expect("write");
}

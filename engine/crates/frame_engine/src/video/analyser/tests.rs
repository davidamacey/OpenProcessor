use std::sync::Mutex;

use bytes::Bytes;
use gpu_video::session::{ColourSpec, PixelFormat, Rect};

use super::*;
use crate::video::sampling::frame_geometry;

const W: u32 = 640;
const H: u32 = 480;

fn tensor(name: &str, shape: &[i64], values: &[f32]) -> OutputTensor {
    OutputTensor {
        name: name.to_owned(),
        datatype: "FP32".to_owned(),
        shape: shape.to_vec(),
        data: Bytes::from(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
    }
}

/// The detector's `output0`: rows are `[x1, y1, x2, y2, score, class]` in letterboxed pixels
/// (a 640x480 frame sits at rows 80 to 560 of the 640 square), zero padded to 300.
fn yolo(rows: &[[f32; 6]]) -> Vec<OutputTensor> {
    let mut values = vec![0.0; 300 * 6];
    for (i, r) in rows.iter().enumerate() {
        values[i * 6..(i + 1) * 6].copy_from_slice(r);
    }
    vec![tensor("output0", &[1, 300, 6], &values)]
}

/// The nine SCRFD tensors with one face: stride 8 anchor 2450 is the grid cell (25, 15), centre
/// (200, 120), and distances of 2 strides give the box (184, 104, 216, 136).
fn scrfd(score: f32) -> Vec<OutputTensor> {
    let mut out = Vec::new();
    for (stride, anchors) in [(8usize, 12800usize), (16, 3200), (32, 800)] {
        let mut s = vec![0.0f32; anchors];
        let mut b = vec![0.0f32; anchors * 4];
        if stride == 8 {
            s[2450] = score;
            b[2450 * 4..2450 * 4 + 4].copy_from_slice(&[2.0; 4]);
        }
        out.push((format!("score_{stride}"), vec![1, anchors as i64, 1], s));
        out.push((format!("bbox_{stride}"), vec![1, anchors as i64, 4], b));
        out.push((
            format!("kps_{stride}"),
            vec![1, anchors as i64, 10],
            vec![0.0; anchors * 10],
        ));
    }
    let order = [
        "score_8", "score_16", "score_32", "bbox_8", "bbox_16", "bbox_32", "kps_8", "kps_16",
        "kps_32",
    ];
    order
        .iter()
        .map(|name| {
            let (n, shape, v) = out.iter().find(|(n, _, _)| n == name).expect("built above");
            tensor(n, shape, v)
        })
        .collect()
}

#[derive(Default)]
struct Log {
    loads: u32,
    models: Vec<String>,
    inputs: Vec<[i64; 4]>,
    fills: Vec<u8>,
    rois: Vec<[i64; 4]>,
    encodes: u32,
}

struct Stub {
    log: Arc<Mutex<Log>>,
    objects: Vec<[f32; 6]>,
    face_score: f32,
    fail_load: bool,
}

impl Pixels for Stub {
    fn load(&mut self, _: &DecodedFrame, _: &Geometry) -> Result<(), AnalyseError> {
        if self.fail_load {
            return Err(AnalyseError("the card is gone".into()));
        }
        self.log.lock().expect("log").loads += 1;
        Ok(())
    }

    fn infer(&mut self, call: &DeviceCall<'_>) -> Result<Vec<OutputTensor>, AnalyseError> {
        let mut log = self.log.lock().expect("log");
        log.models.push(call.model.to_owned());
        log.inputs.push(call.input.shape);
        log.fills.push(call.fill);
        log.rois.extend(call.resamples.iter().map(|r| r.roi));
        Ok(if call.model == "yolo" {
            yolo(&self.objects)
        } else {
            scrfd(self.face_score)
        })
    }

    fn encode_jpeg(&mut self) -> Result<Vec<u8>, AnalyseError> {
        self.log.lock().expect("log").encodes += 1;
        Ok(vec![0xFF, 0xD8])
    }
}

fn config(interval: u32) -> Arc<AnalyserConfig> {
    let mut tracker = TrackerConfig::default();
    tracker.targets.probation_age = 1;
    Arc::new(AnalyserConfig {
        objects: ObjectModel {
            name: "yolo".into(),
            input_size: 640,
            fill: 114,
            threshold: 0.25,
        },
        faces: FaceModel {
            spec: FaceSpec {
                detector: "scrfd".into(),
                input_size: 640,
                recogniser: String::new(),
                batch: 1,
                score_min: 0.5,
                nms: 0.4,
                max_faces: 50,
                coarse: 0,
                tile_side: 0,
                overlap: 0,
                regions: Vec::new(),
            },
        },
        labels: vec!["person".into(), "car".into()],
        interval,
        tracker,
    })
}

fn analyser(
    objects: Vec<[f32; 6]>,
    face_score: f32,
    interval: u32,
    want_faces: bool,
) -> (VideoAnalyser<Stub>, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log::default()));
    let stub = Stub {
        log: Arc::clone(&log),
        objects,
        face_score,
        fail_load: false,
    };
    (VideoAnalyser::new(stub, config(interval), want_faces), log)
}

fn frame() -> DecodedFrame {
    DecodedFrame {
        pts_us: 0,
        format: PixelFormat::Nv12,
        coded_width: W,
        coded_height: H,
        display: Rect {
            left: 0,
            top: 0,
            right: W,
            bottom: H,
        },
        colour: ColourSpec::from_signal([0; 4], H),
        luma_ptr: 1,
        pitch: W as usize,
    }
}

fn geometry(rotation: i32) -> Geometry {
    frame_geometry(
        (0, 0, W, H),
        FrameSize {
            width: W,
            height: H,
        },
        rotation,
    )
}

/// A person at frame pixels (100, 100) to (200, 200).
const PERSON: [f32; 6] = [100.0, 180.0, 200.0, 280.0, 0.9, 0.0];

#[test]
fn a_detection_becomes_a_tracked_box_in_frame_pixels() {
    let (mut a, _) = analyser(vec![PERSON], 0.0, 0, false);
    let g = geometry(0);
    let mut seen = None;
    for _ in 0..4 {
        let o = a.observe(&frame(), &g, 0.0).expect("observes");
        assert!(o.inferred);
        if let Some(b) = o.objects.iter().find(|b| b.target_id.is_some()) {
            seen = Some(*b);
            break;
        }
    }
    let b = seen.expect("a target is reported after its probation");
    assert_eq!(b.source, Source::Objects);
    assert_eq!(b.class_id, 0);
    assert_eq!(b.target_id, Some(1));
    for (got, want) in [
        (b.left, 100.0),
        (b.top, 100.0),
        (b.width, 100.0),
        (b.height, 100.0),
    ] {
        assert!((got - want).abs() < 1.5, "{got} vs {want}");
    }
    assert!((b.confidence - 0.9).abs() < 1e-6);
}

#[test]
fn a_detection_no_target_took_is_a_box_with_no_track_on_a_detector_frame_only() {
    let (mut a, _) = analyser(vec![PERSON], 0.0, 1, false);
    let g = geometry(0);
    let first = a.observe(&frame(), &g, 0.0).expect("observes");
    assert!(first.inferred);
    assert_eq!(first.objects.len(), 1, "the detection shows at once");
    let b = first.objects[0];
    assert_eq!(b.target_id, None, "no target is confirmed yet");
    assert!(
        (b.left - 100.0).abs() < 0.5 && (b.width - 100.0).abs() < 0.5,
        "{b:?}"
    );
    assert!((b.confidence - 0.9).abs() < 1e-6);
    let skipped = a.observe(&frame(), &g, 0.0).expect("observes");
    assert!(!skipped.inferred);
    assert!(
        skipped.objects.is_empty(),
        "a frame the detectors skip shows only targets"
    );
}

#[test]
fn a_confirmed_target_sits_on_the_box_of_its_detection_not_the_filters() {
    let (mut a, _) = analyser(vec![PERSON], 0.0, 0, false);
    let g = geometry(0);
    let mut tracked = None;
    for _ in 0..5 {
        let o = a.observe(&frame(), &g, 0.0).expect("observes");
        assert_eq!(o.objects.len(), 1, "one detection, one box: {o:?}");
        tracked = Some(o.objects[0])
            .filter(|b| b.target_id.is_some())
            .or(tracked);
    }
    let b = tracked.expect("confirmed");
    assert_eq!(
        (b.left, b.top, b.width, b.height),
        (100.0, 100.0, 100.0, 100.0)
    );
}

#[test]
fn the_same_object_keeps_its_target_id_from_frame_to_frame() {
    let (mut a, _) = analyser(vec![PERSON], 0.0, 0, false);
    let g = geometry(0);
    let ids: Vec<Option<u64>> = (0..6)
        .filter_map(|_| {
            a.observe(&frame(), &g, 0.0)
                .expect("observes")
                .objects
                .iter()
                .find(|o| o.target_id.is_some())
                .map(|o| o.target_id)
        })
        .collect();
    assert!(ids.len() >= 3, "{ids:?}");
    assert!(ids.iter().all(|id| *id == Some(1)), "{ids:?}");
}

#[test]
fn the_detectors_run_on_every_other_frame_and_the_tracker_carries_the_rest() {
    let (mut a, log) = analyser(vec![PERSON], 0.0, 1, false);
    let g = geometry(0);
    let inferred: Vec<bool> = (0..6)
        .map(|_| a.observe(&frame(), &g, 0.0).expect("observes").inferred)
        .collect();
    assert_eq!(inferred, [true, false, true, false, true, false]);
    let log = log.lock().expect("log");
    assert_eq!(
        log.loads, 3,
        "a frame the detectors skip is never converted"
    );
    assert_eq!(log.models.len(), 3);
}

#[test]
fn the_object_detector_gets_the_letterbox_the_photo_path_uses() {
    let (mut a, log) = analyser(vec![], 0.0, 0, false);
    a.observe(&frame(), &geometry(0), 0.0).expect("observes");
    let log = log.lock().expect("log");
    assert_eq!(log.models, ["yolo"]);
    assert_eq!(log.inputs, [[1, 3, 640, 640]]);
    assert_eq!(log.fills, [114]);
}

#[test]
fn a_detection_under_the_threshold_or_of_an_unknown_class_is_dropped() {
    let weak = [300.0, 200.0, 400.0, 300.0, 0.2, 0.0];
    let unknown = [10.0, 100.0, 60.0, 160.0, 0.9, 7.0];
    let (mut a, _) = analyser(vec![weak, unknown], 0.0, 0, false);
    for _ in 0..4 {
        let o = a.observe(&frame(), &geometry(0), 0.0).expect("observes");
        assert!(o.objects.is_empty(), "{o:?}");
    }
}

#[test]
fn faces_are_detected_only_when_asked_and_tracked_as_their_own_class() {
    let (mut off, log) = analyser(vec![], 0.9, 0, false);
    off.observe(&frame(), &geometry(0), 0.0).expect("observes");
    assert_eq!(log.lock().expect("log").models, ["yolo"]);

    let (mut on, log) = analyser(vec![], 0.9, 0, true);
    let mut face = None;
    for _ in 0..4 {
        let o = on.observe(&frame(), &geometry(0), 0.0).expect("observes");
        face = face.or_else(|| o.objects.iter().find(|b| b.target_id.is_some()).copied());
    }
    let f = face.expect("the face is tracked");
    assert_eq!(f.source, Source::Faces);
    assert_eq!(f.class_id, 2, "one past the two object classes");
    assert!(
        (f.left - 184.0).abs() < 1.5 && (f.width - 32.0).abs() < 1.5,
        "{f:?}"
    );
    let log = log.lock().expect("log");
    assert_eq!(&log.models[..2], ["yolo", "scrfd"]);
    assert_eq!(log.inputs[1], [1, 3, 640, 640]);
    assert_eq!(log.fills[1], 0, "the face input starts zeroed");
}

#[test]
fn a_face_under_the_score_floor_is_not_tracked() {
    let (mut a, _) = analyser(vec![], 0.4, 0, true);
    for _ in 0..4 {
        let o = a.observe(&frame(), &geometry(0), 0.0).expect("observes");
        assert!(o.objects.is_empty());
    }
}

#[test]
fn a_target_that_stops_being_seen_is_ended_by_the_tracker() {
    let (mut a, _) = analyser(vec![PERSON], 0.0, 0, false);
    let g = geometry(0);
    for _ in 0..4 {
        a.observe(&frame(), &g, 0.0).expect("observes");
    }
    // the person leaves: the stub now answers nothing
    a.pixels.objects.clear();
    let mut ended = Vec::new();
    for _ in 0..80 {
        ended.extend(a.observe(&frame(), &g, 0.0).expect("observes").terminated);
    }
    assert_eq!(ended, [1]);
}

#[test]
fn a_still_is_the_resident_frame_and_only_after_a_run() {
    let (mut a, log) = analyser(vec![], 0.0, 1, false);
    let g = geometry(0);
    a.observe(&frame(), &g, 0.0).expect("observes");
    assert_eq!(a.encode_still().expect("encodes"), [0xFF, 0xD8]);
    a.observe(&frame(), &g, 0.0).expect("a skipped frame");
    let err = a.encode_still().expect_err("nothing was loaded for it");
    assert!(err.0.contains("no frame"), "{err}");
    assert_eq!(log.lock().expect("log").encodes, 1);
}

#[test]
fn a_fault_of_the_card_comes_back_as_an_analysis_error() {
    let log = Arc::new(Mutex::new(Log::default()));
    let stub = Stub {
        log,
        objects: vec![],
        face_score: 0.0,
        fail_load: true,
    };
    let mut a = VideoAnalyser::new(stub, config(0), false);
    let err = a
        .observe(&frame(), &geometry(0), 0.0)
        .expect_err("the load fails");
    assert_eq!(err.0, "the card is gone");
}

#[test]
fn a_rotated_video_is_detected_in_its_shown_size() {
    let (mut a, log) = analyser(vec![], 0.0, 0, false);
    a.observe(&frame(), &geometry(90), 0.0).expect("observes");
    // the detector sees the shown frame, 480 wide and 640 high, not the coded one
    assert_eq!(log.lock().expect("log").rois, [[0, 0, 480, 640]]);
}

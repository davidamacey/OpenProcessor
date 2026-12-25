use std::sync::Mutex;

use gpu_frame::OutputTensor;
use gpu_track::dcf::RgbFrame;
use gpu_video::session::{ColourSpec, DecodedFrame, PixelFormat, ReadsDone, Rect};

use super::*;
use crate::branches::faces::cells::{self, CellImage};
use crate::branches::faces::scrfd::{CELL_FLOATS, OUTPUT_NAMES};
use crate::kernels::Filter;
use crate::video::proto::AnalyseRequest;
use crate::video::ring::Lease;
use crate::video::sampling::{FrameObs, Geometry, ObjectObs, Source, StillOutcome};
use crate::video::stage::{Answer, DecodeStage, Next, TrackStage};
use crate::video::test_support::{
    HostBuf, HostSlots, HostTrack, shipped_profile_with, tensor, yolo,
};

const W: u32 = 640;
const H: u32 = 480;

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

/// The compact answer for the one anchor [`scrfd`] fires: its cell, when its score is at or above
/// `floor`.
fn scrfd_cells(score: f32, floor: f32) -> Vec<OutputTensor> {
    let (anchor, mut values) = (2450usize, vec![0.0f32; CELL_FLOATS]);
    values[0] = score;
    values[2..6].copy_from_slice(&[2.0; 4]);
    let (ids, values) = if score >= floor {
        (vec![u32::try_from(anchor / 2).expect("a cell")], values)
    } else {
        (Vec::new(), Vec::new())
    };
    cells::tensors(&[CellImage { floor, ids, values }])
}

fn blank() -> RgbFrame {
    RgbFrame::new(
        W as usize,
        H as usize,
        vec![90; W as usize * H as usize * 3],
    )
    .expect("sized")
}

#[derive(Default)]
struct Log {
    loads: u32,
    models: Vec<String>,
    inputs: Vec<[i64; 4]>,
    fills: Vec<u8>,
    rois: Vec<[i64; 4]>,
    filters: Vec<Filter>,
    encodes: u32,
    /// The floor the stub's face detector offers.
    floor: Option<f32>,
    /// The outputs each face detector call asked for.
    face_outputs: Vec<Vec<&'static str>>,
    /// The objects left the scene: the detector answers nothing.
    gone: bool,
    /// Pixels each object's far corner moves outward per object detector call, so a track's best
    /// box keeps improving.
    grow: f32,
    /// The object detector calls so far.
    detects: u32,
}

struct Stub {
    log: Arc<Mutex<Log>>,
    objects: Vec<[f32; 6]>,
    face_score: f32,
    fail_load: bool,
    /// Frames (numbered by `pts_us / 100_000`) whose still encode fails.
    fail_stills: Vec<i64>,
    /// The number of the frame last converted.
    step: i64,
}

/// What the track side gave for one frame.
#[derive(Debug)]
pub struct Seen {
    /// The frame's boxes.
    pub obs: FrameObs,
    /// What the still step did.
    pub still: StillOutcome,
}

/// One video's two stages driven a frame at a time on the test's thread: the decode side tickets
/// the frame, then the track side takes it (one frame per decode call fits the ticket channel).
pub struct Driver {
    decode: Box<dyn DecodeStage>,
    track: Box<dyn TrackStage>,
}

impl Driver {
    /// The stages of `front` with the host track side, for a 640 x 480 video and `request`.
    pub fn new<F: FrontCard<Memory = HostSlots>>(
        front: F,
        config: Arc<AnalyserConfig>,
        request: &AnalyseRequest,
    ) -> Result<Self, AnalyseError> {
        Self::with_track(front, HostTrack::default(), config, request)
    }

    /// The stages of `front` and `track`, for a 640 x 480 video and `request`.
    pub fn with_track<F, T>(
        front: F,
        track: T,
        config: Arc<AnalyserConfig>,
        request: &AnalyseRequest,
    ) -> Result<Self, AnalyseError>
    where
        F: FrontCard<Memory = HostSlots>,
        T: TrackCard<Memory = HostSlots>,
    {
        let pair = stages(
            front,
            track,
            StageSetup {
                config,
                request: request.clone(),
                container: FrameSize {
                    width: W,
                    height: H,
                },
                halt: Halt::new(Box::new(|| None)),
                bounds: crate::video::stage::Bounds::for_idle(std::time::Duration::from_secs(5)),
                active_videos: Arc::new(|| 1),
            },
        )
        .map_err(|e| AnalyseError(e.to_string()))?;
        Ok(Self {
            decode: pair.decode,
            track: pair.track,
        })
    }

    /// The boxes and the still of `frame`.
    pub fn observe(&mut self, frame: &DecodedFrame) -> Result<Seen, AnalyseError> {
        self.decode.frame(frame).map_err(|e| match e {
            gpu_video::VideoError::Sink(why) => AnalyseError(why),
            other => AnalyseError(other.to_string()),
        })?;
        match self.track.next().map_err(|e| AnalyseError(e.to_string()))? {
            Next::Frame { obs, still, .. } => Ok(Seen { obs, still }),
            Next::End(_) => Err(AnalyseError("the stream ended".into())),
        }
    }
}

impl FrontCard for Stub {
    type Memory = HostSlots;

    fn memory(&self) -> Arc<HostSlots> {
        Arc::new(HostSlots::default())
    }

    fn convert(
        &mut self,
        frame: &DecodedFrame,
        _: &Geometry,
        into: &mut HostBuf,
    ) -> Result<Option<Box<dyn ReadsDone>>, AnalyseError> {
        if self.fail_load {
            return Err(AnalyseError("the card is gone".into()));
        }
        self.log.lock().expect("log").loads += 1;
        self.step = frame.pts_us / 100_000;
        into.frame = Some(blank());
        Ok(None)
    }

    fn detector_floor(&self, _model: &str) -> Option<f32> {
        self.log.lock().expect("log").floor
    }

    fn submit(
        &mut self,
        _from: &Lease<HostSlots>,
        calls: &[DeviceCall<'_>],
        _halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        let mut log = self.log.lock().expect("log");
        Ok(calls
            .iter()
            .map(|call| {
                log.models.push(call.model.to_owned());
                if call.model != "yolo" {
                    log.face_outputs.push(call.outputs.to_vec());
                }
                log.inputs.push(call.input.shape);
                log.fills.push(call.fill);
                log.rois.extend(call.resamples.iter().map(|r| r.roi));
                log.filters.extend(call.resamples.iter().map(|r| r.filter));
                Answer::given(Ok(if call.model == "yolo" {
                    let grown = log.grow * log.detects as f32;
                    log.detects += 1;
                    let objects: Vec<[f32; 6]> = self
                        .objects
                        .iter()
                        .map(|o| [o[0], o[1], o[2] + grown, o[3] + grown, o[4], o[5]])
                        .collect();
                    yolo(if log.gone { &[] } else { &objects })
                } else if let (true, Some(floor)) = (call.outputs == cells::NAMES, log.floor) {
                    scrfd_cells(self.face_score, floor)
                } else {
                    scrfd(self.face_score)
                }))
            })
            .collect())
    }

    fn encode_still(
        &mut self,
        _from: &Lease<HostSlots>,
        _halt: &Halt,
    ) -> Result<Vec<u8>, AnalyseError> {
        if self.fail_stills.contains(&self.step) {
            return Err(AnalyseError("the stub encoder failed".into()));
        }
        self.log.lock().expect("log").encodes += 1;
        Ok(vec![0xFF, 0xD8])
    }
}

/// A request that asks for faces or not and no still.
fn faces(want_faces: bool) -> AnalyseRequest {
    AnalyseRequest {
        want_faces,
        ..AnalyseRequest::default()
    }
}

fn config(interval: u32) -> Arc<AnalyserConfig> {
    config_with(interval, interval)
}

fn config_with(interval: u32, faces_interval: u32) -> Arc<AnalyserConfig> {
    Arc::new(AnalyserConfig {
        objects: Some(ObjectModel {
            name: "yolo".into(),
            input_size: 640,
            fill: 114,
            threshold: 0.25,
        }),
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
        faces_interval,
        profile: crate::video::test_support::profile("TargetManagement:\n  probationAge: 1\n"),
        encoders: Arc::default(),
        inputs: crate::video::settings::DetectorInputs::default(),
    })
}

fn analyser(
    objects: Vec<[f32; 6]>,
    face_score: f32,
    interval: u32,
    want_faces: bool,
) -> (Driver, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log::default()));
    let stub = Stub {
        log: Arc::clone(&log),
        objects,
        face_score,
        fail_load: false,
        fail_stills: Vec::new(),
        step: 0,
    };
    (
        Driver::new(stub, config(interval), &faces(want_faces)).expect("an analyser"),
        log,
    )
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
        ready_event: 0,
        decode_surfaces: 0,
    }
}

/// A person at frame pixels (100, 100) to (200, 200).
const PERSON: [f32; 6] = [100.0, 180.0, 200.0, 280.0, 0.9, 0.0];

#[test]
fn a_detection_becomes_a_tracked_box_in_frame_pixels() {
    let (mut a, _) = analyser(vec![PERSON], 0.0, 0, false);
    let mut seen = None;
    for _ in 0..4 {
        let o = a.observe(&frame()).expect("observes").obs;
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
    let first = a.observe(&frame()).expect("observes").obs;
    assert!(first.inferred);
    assert_eq!(first.objects.len(), 1, "the detection shows at once");
    let b = first.objects[0];
    assert_eq!(b.target_id, None, "no target is confirmed yet");
    assert!(
        (b.left - 100.0).abs() < 0.5 && (b.width - 100.0).abs() < 0.5,
        "{b:?}"
    );
    assert!((b.confidence - 0.9).abs() < 1e-6);
    let skipped = a.observe(&frame()).expect("observes").obs;
    assert!(!skipped.inferred);
    assert!(
        skipped.objects.is_empty(),
        "a frame the detectors skip shows only targets"
    );
}

#[test]
fn a_confirmed_target_sits_on_the_box_of_its_detection_not_the_filters() {
    let (mut a, _) = analyser(vec![PERSON], 0.0, 0, false);
    let mut tracked = None;
    for _ in 0..5 {
        let o = a.observe(&frame()).expect("observes").obs;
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
    let ids: Vec<Option<u64>> = (0..6)
        .filter_map(|_| {
            a.observe(&frame())
                .expect("observes")
                .obs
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
    let inferred: Vec<bool> = (0..6)
        .map(|_| a.observe(&frame()).expect("observes").obs.inferred)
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
    a.observe(&frame()).expect("observes");
    let log = log.lock().expect("log");
    assert_eq!(log.models, ["yolo"]);
    assert_eq!(log.inputs, [[1, 3, 640, 640]]);
    assert_eq!(log.fills, [114]);
}

#[test]
fn both_detectors_see_the_frame_resampled_as_they_were_trained() {
    // Ultralytics' LetterBox and SCRFD's training resize are OpenCV INTER_LINEAR, no antialias
    let (mut a, log) = analyser(vec![PERSON], 0.9, 0, true);
    a.observe(&frame()).expect("observes");
    let log = log.lock().expect("log");
    assert_eq!(log.models, ["yolo", "scrfd"]);
    assert_eq!(log.filters, [Filter::Bilinear, Filter::Bilinear]);
}

#[test]
fn a_detection_under_the_threshold_or_of_an_unknown_class_is_dropped() {
    let weak = [300.0, 200.0, 400.0, 300.0, 0.2, 0.0];
    let unknown = [10.0, 100.0, 60.0, 160.0, 0.9, 7.0];
    let (mut a, _) = analyser(vec![weak, unknown], 0.0, 0, false);
    for _ in 0..4 {
        let o = a.observe(&frame()).expect("observes").obs;
        assert!(o.objects.is_empty(), "{o:?}");
    }
}

#[test]
fn faces_are_detected_only_when_asked_and_tracked_as_their_own_class() {
    let (mut off, log) = analyser(vec![], 0.9, 0, false);
    off.observe(&frame()).expect("observes");
    assert_eq!(log.lock().expect("log").models, ["yolo"]);

    let (mut on, log) = analyser(vec![], 0.9, 0, true);
    let mut face = None;
    for _ in 0..4 {
        let o = on.observe(&frame()).expect("observes").obs;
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
        let o = a.observe(&frame()).expect("observes").obs;
        assert!(o.objects.is_empty());
    }
}

#[test]
fn a_target_that_stops_being_seen_is_ended_by_the_tracker() {
    let (mut a, log) = analyser(vec![PERSON], 0.0, 0, false);
    for _ in 0..4 {
        a.observe(&frame()).expect("observes");
    }
    // the person leaves: the stub now answers nothing
    log.lock().expect("log").gone = true;
    let mut ended = Vec::new();
    for _ in 0..80 {
        ended.extend(a.observe(&frame()).expect("observes").obs.terminated);
    }
    assert_eq!(ended, [1]);
}

#[test]
fn a_fault_of_the_card_comes_back_as_an_analysis_error() {
    let log = Arc::new(Mutex::new(Log::default()));
    let stub = Stub {
        log,
        objects: vec![],
        face_score: 0.0,
        fail_load: true,
        fail_stills: Vec::new(),
        step: 0,
    };
    let mut a = Driver::new(stub, config(0), &faces(false)).expect("an analyser");
    let err = a.observe(&frame()).expect_err("the load fails");
    assert_eq!(err.0, "the card is gone");
}

#[test]
fn a_rotated_video_is_detected_in_its_shown_size() {
    let log = Arc::new(Mutex::new(Log::default()));
    let stub = Stub {
        log: Arc::clone(&log),
        objects: vec![],
        face_score: 0.0,
        fail_load: false,
        fail_stills: Vec::new(),
        step: 0,
    };
    let turned = AnalyseRequest {
        rotation_deg: 90,
        ..faces(false)
    };
    let mut a = Driver::new(stub, config(0), &turned).expect("an analyser");
    a.observe(&frame()).expect("observes");
    // the detector sees the shown frame, 480 wide and 640 high, not the coded one
    assert_eq!(log.lock().expect("log").rois, [[0, 0, 480, 640]]);
}

/// The shipped tracker configuration, the one the engine runs: it selects the correlation filter.
fn visual_config(interval: u32) -> Arc<AnalyserConfig> {
    let mut c = (*config(interval)).clone();
    c.profile = shipped_profile_with(&[("probationAge", "1")]);
    Arc::new(c)
}

fn lattice(ix: u32, iy: u32, channel: u32) -> f32 {
    let mut h = ix.wrapping_mul(0x9E37_79B1)
        ^ iy.wrapping_mul(0x85EB_CA77)
        ^ channel.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0
}

/// A smooth colour field of 12-pixel cells, a function of the position inside the object.
fn texture(u: u32, v: u32, channel: u32) -> u8 {
    let (x, y) = (u as f32 / 12.0, v as f32 / 12.0);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let at = |dx: u32, dy: u32| lattice(x0 as u32 + dx, y0 as u32 + dy, channel);
    let top = at(0, 0) * (1.0 - fx) + at(1, 0) * fx;
    let bottom = at(0, 1) * (1.0 - fx) + at(1, 1) * fx;
    (40.0 + 190.0 * (top * (1.0 - fy) + bottom * fy)) as u8
}

const SIDE: u32 = 100;
const TOP: u32 = 150;

/// A grey frame with the textured object's square at `left`.
fn scene(left: u32) -> RgbFrame {
    let mut data = vec![90u8; W as usize * H as usize * 3];
    for y in 0..SIDE {
        for x in 0..SIDE {
            let at = ((TOP + y) as usize * W as usize + (left + x) as usize) * 3;
            for c in 0..3 {
                data[at + c as usize] = texture(x, y, c);
            }
        }
    }
    RgbFrame::new(W as usize, H as usize, data).expect("sized")
}

/// An object that moves 4 pixels a frame until frame 5, then stands still at `STOP`; the detector
/// sees it on the frames it runs on until `last_seen` and not after.
struct Moving {
    step: i64,
    last_seen: i64,
    loads: Arc<std::sync::atomic::AtomicU32>,
    slots: HostSlots,
}

const STOP: u32 = 120;

impl Moving {
    fn left(&self) -> u32 {
        STOP - 4 * u32::try_from((5 - self.step).max(0)).expect("small")
    }

    fn answer(&self, call: &DeviceCall<'_>) -> Vec<OutputTensor> {
        if call.model != "yolo" {
            return scrfd(0.0);
        }
        if self.step > self.last_seen {
            return yolo(&[]);
        }
        let left = self.left() as f32;
        // the detector's rows are in the letterboxed square: the 480-row frame starts at row 80
        yolo(&[[
            left,
            TOP as f32 + 80.0,
            left + SIDE as f32,
            (TOP + SIDE) as f32 + 80.0,
            0.9,
            0.0,
        ]])
    }
}

impl FrontCard for Moving {
    type Memory = HostSlots;

    fn memory(&self) -> Arc<HostSlots> {
        Arc::new(self.slots.clone())
    }

    fn convert(
        &mut self,
        frame: &DecodedFrame,
        _: &Geometry,
        into: &mut HostBuf,
    ) -> Result<Option<Box<dyn ReadsDone>>, AnalyseError> {
        // the test numbers its frames in `pts_us`
        self.step = frame.pts_us;
        self.loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        into.frame = Some(scene(self.left()));
        Ok(None)
    }

    fn submit(
        &mut self,
        _from: &Lease<HostSlots>,
        calls: &[DeviceCall<'_>],
        _halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        Ok(calls
            .iter()
            .map(|call| Answer::given(Ok(self.answer(call))))
            .collect())
    }

    fn encode_still(
        &mut self,
        _from: &Lease<HostSlots>,
        _halt: &Halt,
    ) -> Result<Vec<u8>, AnalyseError> {
        Ok(vec![0xFF, 0xD8])
    }
}

fn moving(config: Arc<AnalyserConfig>, last_seen: i64) -> Driver {
    moving_counted(config, last_seen).0
}

/// As [`moving`], with the count of frames converted.
fn moving_counted(
    config: Arc<AnalyserConfig>,
    last_seen: i64,
) -> (Driver, Arc<std::sync::atomic::AtomicU32>) {
    let loads = Arc::default();
    let pixels = Moving {
        step: -1,
        last_seen,
        loads: Arc::clone(&loads),
        slots: HostSlots::default(),
    };
    (
        Driver::new(pixels, config, &faces(false)).expect("an analyser"),
        loads,
    )
}

/// The left edge of the reported target on each of `frames` frames (`None` when it is not
/// reported).
fn lefts(a: &mut Driver, frames: usize) -> Vec<Option<f32>> {
    (0..frames)
        .map(|i| {
            let numbered = DecodedFrame {
                pts_us: i as i64,
                ..frame()
            };
            let o = a.observe(&numbered).expect("observes").obs;
            o.objects
                .iter()
                .find(|b| b.target_id.is_some())
                .map(|b| b.left)
        })
        .collect()
}

#[test]
fn with_the_visual_tracker_every_frame_is_converted_and_the_detector_still_runs_every_other() {
    let (mut a, loads) = moving_counted(visual_config(1), 100);
    for _ in 0..6 {
        a.observe(&frame()).expect("observes");
    }
    assert_eq!(loads.load(std::sync::atomic::Ordering::SeqCst), 6);

    let (mut plain, log) = analyser(vec![PERSON], 0.0, 1, false);
    for _ in 0..6 {
        plain.observe(&frame()).expect("observes");
    }
    // without it, only the three frames the detector ran on
    assert_eq!(log.lock().expect("log").loads, 3);
}

#[test]
fn the_visual_tracker_holds_a_target_on_its_object_after_the_detector_stops_seeing_it() {
    // the object stands still from frame 5 on; the detector saw it last on frame 4
    let mut a = moving(visual_config(1), 4);
    let reported = lefts(&mut a, 14);
    for (i, left) in reported.iter().enumerate().skip(7) {
        let left = left.unwrap_or_else(|| panic!("frame {i}: the target is gone"));
        assert!(
            (left - STOP as f32).abs() <= 8.0,
            "frame {i}: the box is at {left}, the object at {STOP}"
        );
    }
}

#[test]
fn without_the_visual_tracker_the_unseen_target_goes_to_shadow_mode_and_is_not_reported() {
    let mut a = moving(config(1), 4);
    let reported = lefts(&mut a, 14);
    assert!(
        reported[7..].iter().all(Option::is_none),
        "the velocity model alone puts the unseen target in shadow mode: {reported:?}"
    );
}

#[test]
fn faces_every_frame_with_objects_every_other_frame_runs_each_detector_on_its_own_frames() {
    let log = Arc::new(Mutex::new(Log::default()));
    let stub = Stub {
        log: Arc::clone(&log),
        objects: vec![PERSON],
        face_score: 0.9,
        fail_load: false,
        fail_stills: Vec::new(),
        step: 0,
    };
    let mut a = Driver::new(stub, config_with(1, 0), &faces(true)).expect("an analyser");
    let mut inferred = Vec::new();
    for _ in 0..6 {
        let o = a.observe(&frame()).expect("observes").obs;
        inferred.push(o.inferred);
    }
    let models = log.lock().expect("log").models.clone();
    let count = |name: &str| models.iter().filter(|m| m.as_str() == name).count();
    assert_eq!(count("scrfd"), 6, "faces on every frame");
    assert_eq!(count("yolo"), 3, "objects on every other frame");
    assert!(
        inferred.iter().all(|&i| i),
        "every frame had a detector on it"
    );
}

#[test]
fn a_person_survives_the_frames_only_the_face_detector_ran_on() {
    let log = Arc::new(Mutex::new(Log::default()));
    let stub = Stub {
        log,
        objects: vec![PERSON],
        face_score: 0.9,
        fail_load: false,
        fail_stills: Vec::new(),
        step: 0,
    };
    let mut cfg = (*config_with(1, 0)).clone();
    cfg.profile = crate::video::test_support::profile(
        "TargetManagement:\n  probationAge: 1\n  maxShadowTrackingAge: 2\n",
    );
    let mut a = Driver::new(stub, Arc::new(cfg), &faces(true)).expect("an analyser");
    let mut person_frames = 0;
    for _ in 0..40 {
        let o = a.observe(&frame()).expect("observes").obs;
        person_frames += usize::from(
            o.objects
                .iter()
                .any(|b| b.source == Source::Objects && b.target_id == Some(1)),
        );
    }
    // reported on nearly every frame: the odd frames (no object detector) do not count as misses
    assert!(person_frames >= 36, "{person_frames}");
}

/// A stub whose still encode fails on the frames whose number is in `fail_stills`.
fn still_analyser(fail_stills: &[i64], every_s: f64, max_stills: u32) -> Driver {
    let stub = Stub {
        log: Arc::new(Mutex::new(Log::default())),
        objects: vec![PERSON],
        face_score: 0.0,
        fail_load: false,
        fail_stills: fail_stills.to_vec(),
        step: 0,
    };
    let request = AnalyseRequest {
        sample_every_s: every_s,
        max_stills,
        ..AnalyseRequest::default()
    };
    Driver::new(stub, config(0), &request).expect("an analyser")
}

/// The still outcome of each of `frames` frames 0.1 s apart.
fn outcomes(a: &mut Driver, frames: i64) -> Vec<StillOutcome> {
    (0..frames)
        .map(|n| {
            let numbered = DecodedFrame {
                pts_us: n * 100_000,
                ..frame()
            };
            a.observe(&numbered).expect("observes").still
        })
        .collect()
}

#[test]
fn a_skipped_still_waits_for_the_next_mark_and_the_cap_counts_only_encoded_ones() {
    use StillOutcome::{Encoded as E, None as N, Skipped as S};
    // a still every 0.3 s: frames 0, 3, 6, 9 are due; the encode of frame 3 fails, so frame 4
    // (inside the same mark) gets none, and the cap of two is reached at frame 6
    let mut a = still_analyser(&[3], 0.3, 2);
    assert_eq!(outcomes(&mut a, 10), [E, N, N, S, N, N, E, N, N, N]);
}

#[test]
fn the_last_frame_gets_its_still_when_it_is_due() {
    use StillOutcome::{Encoded as E, None as N};
    let mut a = still_analyser(&[], 0.4, 0);
    // the stream ends on frame 4, a mark: its still is decided with the frame, before the end
    assert_eq!(outcomes(&mut a, 5), [E, N, N, N, E]);
}

mod convert_done;
mod fences;
mod golden;
mod groups;
mod inputs;
mod lookahead;
mod tasks;
mod wanted;

/// A card whose convert fails from the second frame on; it counts every convert.
struct FailsFromSecond {
    converts: Arc<std::sync::atomic::AtomicU32>,
}

impl FrontCard for FailsFromSecond {
    type Memory = HostSlots;

    fn memory(&self) -> Arc<HostSlots> {
        Arc::new(HostSlots::default())
    }

    fn convert(
        &mut self,
        _: &DecodedFrame,
        _: &Geometry,
        into: &mut HostBuf,
    ) -> Result<Option<Box<dyn ReadsDone>>, AnalyseError> {
        let n = self
            .converts
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        if n >= 2 {
            return Err(AnalyseError("the card is gone".into()));
        }
        into.frame = Some(blank());
        Ok(None)
    }

    fn submit(
        &mut self,
        _from: &Lease<HostSlots>,
        calls: &[DeviceCall<'_>],
        _halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        Ok(calls.iter().map(|_| Answer::given(Ok(yolo(&[])))).collect())
    }

    fn encode_still(
        &mut self,
        _from: &Lease<HostSlots>,
        _halt: &Halt,
    ) -> Result<Vec<u8>, AnalyseError> {
        Ok(vec![0xFF, 0xD8])
    }
}

/// Plan 06b test 12: NVDEC may call display again after the sink's error in the same call; the
/// sink answers its first error and takes no slot, converts nothing, calls no model.
#[test]
fn after_its_first_error_the_sink_answers_it_again_and_touches_nothing() {
    let converts = Arc::default();
    let mut a = Driver::new(
        FailsFromSecond {
            converts: Arc::clone(&converts),
        },
        config(0),
        &faces(false),
    )
    .expect("an analyser");
    a.observe(&frame()).expect("the first frame");
    let first = a.decode.frame(&frame()).expect_err("the card fails");
    for _ in 0..3 {
        let again = a.decode.frame(&frame()).expect_err("the latched error");
        assert_eq!(again.to_string(), first.to_string());
    }
    assert_eq!(
        converts.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "nothing converted after the error"
    );
}

/// What the faces of three frames were, with the detector's floor set to `floor`, and the outputs
/// its calls asked for.
fn faces_with_floor(floor: Option<f32>) -> (Vec<Vec<ObjectObs>>, Vec<Vec<&'static str>>) {
    let (mut a, log) = analyser(vec![], 0.9, 0, true);
    log.lock().expect("log").floor = floor;
    let boxes = (0..3)
        .map(|_| a.observe(&frame()).expect("observes").obs.objects)
        .collect();
    let asked = log.lock().expect("log").face_outputs.clone();
    (boxes, asked)
}

#[test]
fn a_detector_that_offers_a_floor_under_the_threshold_is_asked_for_cells_and_the_faces_are_the_same()
 {
    let (want, grid) = faces_with_floor(None);
    let (got, compact) = faces_with_floor(Some(0.3));
    assert!(
        grid.iter().all(|o| *o == OUTPUT_NAMES),
        "no floor: the grid"
    );
    assert!(
        !compact.is_empty() && compact.iter().all(|o| *o == cells::NAMES),
        "a floor: the cells"
    );
    assert!(want.iter().any(|f| !f.is_empty()), "a face is seen");
    assert_eq!(got, want);
}

#[test]
fn a_detector_whose_floor_is_above_the_threshold_is_read_in_full() {
    // the face threshold is 0.5: a floor of 0.6 would drop a face at 0.55
    let (_, asked) = faces_with_floor(Some(0.6));
    assert!(!asked.is_empty() && asked.iter().all(|o| *o == OUTPUT_NAMES));
}

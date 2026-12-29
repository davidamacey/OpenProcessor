//! The golden of the video path: every observation and every event of scripted clips, run through
//! the analyser and the service over a stub card whose detectors answer as a pure function of their
//! input bytes, so a change that only reorders the work (plan 06b section 7) must leave both byte
//! for byte equal. The fixture is `golden_clips.txt`, written once from the single-thread path
//! (`OP_VIDEO_GOLDEN_WRITE=1` rewrites it; never do that to make a change pass).
//!
//! The clips: still marks with two objects and a face; a burst of shown frames at a key frame with
//! a frame before the presentation start; a size change with a quarter turn; a run of skipped
//! frames under the visual tracker; pictures the decoder reports as failed, a damaged sample and
//! errors after the last frame; frames far apart (windows closed by media time); and one clip on
//! the tracker without its visual part.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use gpu_frame::{CallTurn, OutputTensor};
use gpu_track::dcf::RgbFrame;
use gpu_video::VideoError;
use gpu_video::demux::{Packet, PacketSource, StreamInfo, VideoCodec};
use gpu_video::session::{
    ColourSpec, DecodedFrame, Decoder, FrameSink, PixelFormat, ReadsDone, Rect,
};
use tokio_stream::StreamExt;

use crate::kernels::Resample;
use crate::video::analyser::{
    AnalyserConfig, DeviceCall, FaceModel, FrontCard, ObjectModel, StageSetup, stages,
};
use crate::video::analysers::{Detectors, EngineAnalysers, PixelsFactory};
use crate::video::encoders::GroupEncoder;
use crate::video::models::{DetectorFacts, ModelFactsError};
use crate::video::proto::AnalyseRequest;
use crate::video::proto::video_engine_server::VideoEngine;
use crate::video::ring::Lease;
use crate::video::sampling::{FrameSize, Geometry};
use crate::video::service::{
    AnalyseError, Decoders, Deps, Facts, ServiceConfig, Sources, TASKS_VERSION, VideoService,
};
use crate::video::settings::{DetectorInputs, TrackerProfile};
use crate::video::slots::Admission;
use crate::video::stage::{Answer, Bounds, Halt, Next, StageError, StagePair};
use crate::video::test_support::SHIPPED_PROFILES;
use crate::video::test_support::{HostBuf, HostSlots, HostTrack, held, show};
use crate::video::wiring::tracker_profile;
use crate::wire::plan::FaceSpec;

const FIXTURE: &str = include_str!("golden_clips.txt");
const FIXTURE_PATH: &str = "src/video/analyser/tests/golden_clips.txt";
const ROOT: &str = "/golden";
const GREY: u8 = 90;
/// The marker values that make a pixel part of an object or of a face (green for the objects' two
/// classes, blue for the face), so the stub detectors find them in any resampled input.
const PERSON_G: u8 = 250;
const CAR_G: u8 = 10;
const FACE_B: u8 = 250;

// -- the scripted clips -------------------------------------------------------------------------

/// One shown picture: its time and the size of its display rectangle.
#[derive(Debug, Clone, Copy)]
pub struct Pic {
    pub pts_us: i64,
    pub width: u32,
    pub height: u32,
}

/// What one decode call does: errors the card reports, the pictures it shows, and whether the
/// sample was damaged (a bitstream error after the pictures).
#[derive(Debug, Clone, Default)]
pub struct Call {
    pub errors: u32,
    pub shows: Vec<Pic>,
    pub damaged: bool,
}

/// A clip: its decode calls, the errors the flush reports, and how it is analysed.
#[derive(Debug, Clone)]
pub struct Clip {
    pub name: &'static str,
    pub container: FrameSize,
    pub calls: Vec<Call>,
    pub flush_errors: u32,
    pub rotation: i32,
    pub interval: u32,
    pub visual: bool,
    pub want_faces: bool,
    pub sample_every_s: f64,
    pub max_stills: u32,
}

const FRAME_US: i64 = 40_000;

fn pic(n: i64, width: u32, height: u32) -> Pic {
    Pic {
        pts_us: n * FRAME_US,
        width,
        height,
    }
}

fn one_each(frames: std::ops::Range<i64>, width: u32, height: u32) -> Vec<Call> {
    frames
        .map(|n| Call {
            shows: vec![pic(n, width, height)],
            ..Call::default()
        })
        .collect()
}

fn base(name: &'static str, calls: Vec<Call>) -> Clip {
    Clip {
        name,
        container: FrameSize {
            width: 640,
            height: 480,
        },
        calls,
        flush_errors: 0,
        rotation: 0,
        interval: 1,
        visual: true,
        want_faces: true,
        sample_every_s: 0.2,
        max_stills: 0,
    }
}

/// The scripted clips, in fixture order.
pub fn clips() -> Vec<Clip> {
    let marks = base("marks", one_each(0..40, 640, 480));
    let burst = {
        let mut calls = vec![Call {
            shows: vec![Pic {
                pts_us: -FRAME_US,
                width: 640,
                height: 480,
            }],
            ..Call::default()
        }];
        // a key frame whose decode shows nothing, then a call that shows its reorder backlog
        calls.push(Call::default());
        calls.push(Call {
            shows: (0..7).map(|n| pic(n, 640, 480)).collect(),
            ..Call::default()
        });
        calls.extend(one_each(7..20, 640, 480));
        calls.push(Call::default());
        calls.push(Call {
            shows: (20..26).map(|n| pic(n, 640, 480)).collect(),
            ..Call::default()
        });
        let mut c = base("burst", calls);
        c.interval = 2;
        c
    };
    let size = {
        let mut calls = one_each(0..20, 640, 480);
        calls.extend(one_each(20..40, 480, 360));
        let mut c = base("size", calls);
        c.rotation = 90;
        c
    };
    let skips = {
        let mut c = base("skips", one_each(0..45, 640, 480));
        c.interval = 4;
        c.sample_every_s = 0.5;
        c.max_stills = 3;
        c
    };
    let errors = {
        let mut calls = one_each(0..30, 640, 480);
        calls[5].errors = 2;
        calls[9].errors = 1;
        calls[12].shows.clear();
        calls[12].damaged = true;
        calls[20].errors = 1;
        calls[20].shows.clear();
        let mut c = base("errors", calls);
        c.flush_errors = 3;
        c
    };
    let far = {
        let calls = (0..24)
            .map(|n| Call {
                shows: vec![Pic {
                    pts_us: n * 7_000_000,
                    width: 640,
                    height: 480,
                }],
                ..Call::default()
            })
            .collect();
        let mut c = base("far", calls);
        c.interval = 0;
        c.sample_every_s = 5.0;
        c
    };
    let sort = {
        let mut c = base("sort", one_each(0..30, 640, 480));
        c.visual = false;
        c
    };
    vec![marks, burst, size, skips, errors, far, sort]
}

// -- the scene ----------------------------------------------------------------------------------

fn lattice(ix: u32, iy: u32, channel: u32) -> f32 {
    let mut h = ix.wrapping_mul(0x9E37_79B1)
        ^ iy.wrapping_mul(0x85EB_CA77)
        ^ channel.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0
}

fn texture(u: u32, v: u32, channel: u32) -> u8 {
    let (x, y) = (u as f32 / 12.0, v as f32 / 12.0);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let at = |dx: u32, dy: u32| lattice(x0 as u32 + dx, y0 as u32 + dy, channel);
    let top = at(0, 0) * (1.0 - fx) + at(1, 0) * fx;
    let bottom = at(0, 1) * (1.0 - fx) + at(1, 1) * fx;
    (40.0 + 190.0 * (top * (1.0 - fy) + bottom * fy)) as u8
}

/// The shown frame of picture number `n` at `size`: a textured person (with a face patch) that
/// walks right and then stands, and a car that crosses until frame 24, on grey. Positions scale
/// with the frame, so a size change keeps both in view.
pub fn scene(n: i64, size: FrameSize) -> RgbFrame {
    let (w, h) = (size.width as usize, size.height as usize);
    let mut data = vec![GREY; w * h * 3];
    let scale = |v: i64, of: u32| (v * i64::from(of) / 640).max(0) as usize;
    let mut paint = |left: usize, top: usize, side: usize, marker: (usize, u8)| {
        for y in 0..side {
            for x in 0..side {
                let (px, py) = (left + x, top + y);
                if px >= w || py >= h {
                    continue;
                }
                let at = (py * w + px) * 3;
                for c in 0..3 {
                    data[at + c] = texture(x as u32, y as u32, c as u32);
                }
                data[at + marker.0] = marker.1;
            }
        }
    };
    let step = n.clamp(0, 30);
    let person_left = scale(60 + 5 * step, size.width);
    let person_top = scale(120 + step, size.width);
    let side = scale(110, size.width);
    paint(person_left, person_top, side, (1, PERSON_G));
    if n < 24 {
        let car = scale(520 - 12 * n.max(0), size.width);
        paint(
            car,
            scale(260, size.width),
            scale(90, size.width),
            (1, CAR_G),
        );
    }
    let face = scale(28, size.width);
    paint(
        person_left + side / 2 - face / 2,
        person_top + scale(8, size.width),
        face,
        (2, FACE_B),
    );
    RgbFrame::new(w, h, data).expect("sized")
}

// -- the stub card: host inputs and detectors of their bytes ----------------------------------

/// The input a call's fill and resamples write from `frame` (nearest sample: the stub's resample).
pub fn write_input(frame: &RgbFrame, size: FrameSize, call: &DeviceCall<'_>) -> Vec<u8> {
    let mut input = vec![call.fill; call.input.bytes()];
    for r in call.resamples {
        resample_into(frame, size, r, &mut input);
    }
    input
}

fn resample_into(frame: &RgbFrame, size: FrameSize, r: &Resample, input: &mut [u8]) {
    let (fw, fh) = (i64::from(size.width), i64::from(size.height));
    let data = frame.data();
    for wy in 0..r.window[3] {
        for wx in 0..r.window[2] {
            let ox = r.window[0] + wx;
            let oy = r.window[1] + wy;
            let sx = r.roi[0] + ((2 * ox + 1) * r.roi[2]) / (2 * r.size[0]);
            let sy = r.roi[1] + ((2 * oy + 1) * r.roi[3]) / (2 * r.size[1]);
            for c in 0..3i64 {
                let v = if (0..fw).contains(&sx) && (0..fh).contains(&sy) {
                    data[((sy * fw + sx) * 3 + c) as usize]
                } else {
                    0
                };
                let at = r.dst_offset as i64 + c * r.plane + wy * r.row_stride + wx;
                input[at as usize] = v;
            }
        }
    }
}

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

/// The box `[x0, y0, x1, y1]` (exclusive ends) of the pixels of plane `marker.0` equal to
/// `marker.1`, in one `[3, h, w]` element, with the mean of its first plane there.
fn marked(element: &[u8], w: usize, h: usize, marker: (usize, u8)) -> Option<([usize; 4], f32)> {
    let plane = &element[marker.0 * w * h..(marker.0 + 1) * w * h];
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    let (mut sum, mut count) = (0u64, 0u64);
    for y in 0..h {
        for x in 0..w {
            if plane[y * w + x] == marker.1 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
                sum += u64::from(element[y * w + x]);
                count += 1;
            }
        }
    }
    (count > 0).then(|| ([x0, y0, x1, y1], sum as f32 / count as f32))
}

/// A detector's answer to `input`, a pure function of its bytes: the object detector's rows (a
/// person, a car) and the face detector's nine tensors (one face at the blue patch).
pub fn answer(model: &str, shape: [i64; 4], input: &[u8]) -> Vec<OutputTensor> {
    let (h, w) = (shape[2] as usize, shape[3] as usize);
    assert_eq!(shape[0], 1, "the golden's calls carry one image");
    if model == "yolo" {
        let mut values = vec![0.0f32; 300 * 6];
        let mut row = 0;
        for (class, marker) in [(0.0, (1, PERSON_G)), (1.0, (1, CAR_G))] {
            if let Some((b, mean)) = marked(input, w, h, marker) {
                let score = 0.5 + mean / 512.0;
                values[row * 6..row * 6 + 6].copy_from_slice(&[
                    b[0] as f32,
                    b[1] as f32,
                    b[2] as f32,
                    b[3] as f32,
                    score,
                    class,
                ]);
                row += 1;
            }
        }
        return vec![tensor("output0", &[1, 300, 6], &values)];
    }
    let face = marked(input, w, h, (2, FACE_B));
    let mut out = Vec::new();
    for stride in [8usize, 16, 32] {
        let (gw, gh) = (w / stride, h / stride);
        let anchors = gw * gh * 2;
        let mut s = vec![0.0f32; anchors];
        let mut b = vec![0.0f32; anchors * 4];
        if let (8, Some((bx, mean))) = (stride, face) {
            let (cx, cy) = ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2);
            let (col, row) = ((cx / 8).min(gw - 1), (cy / 8).min(gh - 1));
            let a = (row * gw + col) * 2;
            s[a] = 0.6 + mean / 1024.0;
            let (ax, ay) = ((col * 8) as f32, (row * 8) as f32);
            b[a * 4..a * 4 + 4].copy_from_slice(&[
                (ax - bx[0] as f32) / 8.0,
                (ay - bx[1] as f32) / 8.0,
                (bx[2] as f32 - ax) / 8.0,
                (bx[3] as f32 - ay) / 8.0,
            ]);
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

/// The still of a shown frame: a JPEG marker and the frame's FNV-1a hash; the encode fails on a
/// frame whose hash is a multiple of 5, so the clips have skipped stills.
///
/// # Errors
///
/// The stub's failed encode.
pub fn still_of(frame: &RgbFrame) -> Result<Vec<u8>, AnalyseError> {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in frame.data() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    if hash.is_multiple_of(5) {
        return Err(AnalyseError("the stub encoder failed".into()));
    }
    let mut jpeg = vec![0xFF, 0xD8];
    jpeg.extend_from_slice(&hash.to_le_bytes());
    Ok(jpeg)
}

/// The stub card of the golden: the shown frame is the scene of the picture's number, in `slots`;
/// with `scramble`, the answers come back out of order.
#[derive(Debug, Default, Clone)]
pub struct GoldenCard {
    /// The memory of the ring.
    pub slots: HostSlots,
    /// The order the answers are given in, when not at once.
    pub scramble: Option<Arc<Scramble>>,
}

/// Answers each call on a thread of its own after a delay that falls with its submit number in
/// runs of four, so a later call's answer often comes before an earlier one's.
#[derive(Debug, Default)]
pub struct Scramble {
    submitted: AtomicU64,
    answered: Mutex<Vec<u64>>,
}

impl Scramble {
    fn give(self: &Arc<Self>, result: Vec<OutputTensor>) -> Answer {
        let (answer, responder) = Answer::channel();
        let n = self.submitted.fetch_add(1, Ordering::SeqCst);
        let scramble = Arc::clone(self);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10 * (3 - n % 4)));
            scramble.answered.lock().expect("answered").push(n);
            let _ = responder.result.send(Ok(result));
        });
        answer
    }

    /// Whether some answer came before the answer of a call submitted earlier.
    pub fn reordered(&self) -> bool {
        let answered = self.answered.lock().expect("answered");
        answered.windows(2).any(|w| w[1] < w[0])
    }
}

impl FrontCard for GoldenCard {
    type Memory = HostSlots;

    fn memory(&self) -> Arc<HostSlots> {
        Arc::new(self.slots.clone())
    }

    fn convert(
        &mut self,
        frame: &DecodedFrame,
        geometry: &Geometry,
        into: &mut HostBuf,
    ) -> Result<Option<Box<dyn ReadsDone>>, AnalyseError> {
        into.frame = Some(scene(frame.pts_us / FRAME_US, geometry.shown));
        Ok(None)
    }

    fn submit(
        &mut self,
        from: &Lease<HostSlots>,
        calls: &[DeviceCall<'_>],
        _halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        Ok(calls
            .iter()
            .map(|call| {
                let result = answer(
                    call.model,
                    call.input.shape,
                    &write_input(held(from), from.size(), call),
                );
                match &self.scramble {
                    Some(scramble) => scramble.give(result),
                    None => Answer::given(Ok(result)),
                }
            })
            .collect())
    }

    fn encode_still(
        &mut self,
        from: &Lease<HostSlots>,
        _halt: &Halt,
    ) -> Result<Vec<u8>, AnalyseError> {
        still_of(held(from))
    }
}

struct GoldenFactory;

impl PixelsFactory for GoldenFactory {
    type Front = GoldenCard;
    type Track = HostTrack;

    fn open(&self, _: i32, _: Option<CallTurn>) -> Result<(GoldenCard, HostTrack), AnalyseError> {
        Ok((GoldenCard::default(), HostTrack::default()))
    }
}

/// The detectors of the golden's stub card: the one object detector its config names.
pub struct GoldenDetectors;

#[tonic::async_trait]
impl Detectors for GoldenDetectors {
    fn is_ready(&self, name: &str) -> bool {
        name == "yolo"
    }

    fn facts(&self, name: &str) -> Result<DetectorFacts, ModelFactsError> {
        Err(ModelFactsError::Missing(format!(
            "{name}: the golden holds one detector"
        )))
    }

    fn crop_encoder(&self, name: &str) -> Result<GroupEncoder, String> {
        Err(format!(
            "crop_encoder `{name}`: the golden makes no track vectors"
        ))
    }

    async fn load(&self, _name: &str) -> Result<bool, String> {
        Ok(false)
    }
}

/// The settings of a clip: the shipped tracker with the service's rules, stub detector names.
pub fn config(clip: &Clip) -> AnalyserConfig {
    let profile = tracker_profile(
        &TrackerProfile::Shipped(if clip.visual { "default" } else { "sort" }.to_owned()),
        Path::new(SHIPPED_PROFILES),
    )
    .expect("the shipped profile");
    AnalyserConfig {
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
                max_faces: 300,
                coarse: 0,
                tile_side: 0,
                overlap: 0,
                regions: Vec::new(),
            },
        },
        labels: vec!["person".into(), "car".into()],
        interval: clip.interval,
        faces_interval: clip.interval,
        profile: Arc::new(profile),
        encoders: Arc::default(),
        inputs: DetectorInputs::default(),
    }
}

pub fn decoded(p: &Pic) -> DecodedFrame {
    DecodedFrame {
        pts_us: p.pts_us,
        format: PixelFormat::Nv12,
        coded_width: p.width,
        coded_height: p.height,
        display: Rect {
            left: 0,
            top: 0,
            right: p.width,
            bottom: p.height,
        },
        colour: ColourSpec::from_signal([0; 4], p.height),
        luma_ptr: 1,
        pitch: p.width as usize,
        ready_event: 0,
        decode_surfaces: 0,
    }
}

// -- the observations ---------------------------------------------------------------------------

/// Every observation of the clip, one line each, from its two stages on two threads: the clip's
/// decode calls drive the decode side, the track side's frames are written down in order.
fn observations(clip: &Clip) -> Vec<String> {
    observations_on(clip, GoldenCard::default(), 1)
}

/// [`observations`] over `card`, as one of `active` videos on the card.
pub fn observations_on(clip: &Clip, card: GoldenCard, active: u32) -> Vec<String> {
    observations_with(
        clip,
        config(clip),
        card,
        HostTrack::default(),
        Bounds::for_idle(Duration::from_secs(5)),
        active,
    )
}

/// [`observations_on`] with the settings and the track side given.
pub fn observations_with(
    clip: &Clip,
    config: AnalyserConfig,
    card: GoldenCard,
    track: HostTrack,
    bounds: Bounds,
    active: u32,
) -> Vec<String> {
    let StagePair { decode, track } = stages(
        card,
        track,
        StageSetup {
            config: Arc::new(config),
            request: request(clip),
            container: clip.container,
            halt: Halt::new(Box::new(|| None)),
            bounds,
            active_videos: Arc::new(move || active),
        },
    )
    .expect("the stages");
    std::thread::scope(|s| {
        let lines = s.spawn(move || {
            let mut track = track;
            let mut lines = Vec::new();
            loop {
                match track.next().expect("a frame") {
                    Next::Frame { obs, .. } => lines.push(format!(
                        "{} Observation {{ inferred: {:?}, objects: {:?}, terminated: {:?} }}",
                        (obs.t_s * 1e6).round() as i64,
                        obs.inferred,
                        obs.objects,
                        obs.terminated
                    )),
                    Next::End(_) => return lines,
                }
            }
        });
        let mut decode = decode;
        let mut decoder = ClipDecoder {
            calls: clip.calls.clone(),
            flush_errors: clip.flush_errors,
        };
        for at in 0..clip.calls.len() {
            let packet = Packet {
                data: Vec::new(),
                pts_us: at as i64,
                key: at == 0,
                discontinuity: false,
            };
            // a damaged sample is the events' concern; the observations go on
            let _ = decoder.decode(&packet, &mut *decode);
        }
        decoder.flush(&mut *decode).expect("flush");
        decode.end().expect("the end");
        drop(decode);
        lines.join().expect("the track side")
    })
}

// -- the events ---------------------------------------------------------------------------------

struct ClipSource {
    info: StreamInfo,
    calls: usize,
    next: usize,
}

impl PacketSource for ClipSource {
    fn info(&self) -> &StreamInfo {
        &self.info
    }

    fn seek(&mut self, _t_s: f64) -> f64 {
        0.0
    }

    fn next_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        let at = self.next;
        self.next += 1;
        Ok((at < self.calls).then(|| Packet {
            data: vec![0; 4],
            pts_us: at as i64,
            key: at == 0,
            discontinuity: false,
        }))
    }
}

struct ClipSources(BTreeMap<String, Clip>);

impl Sources for ClipSources {
    fn open(&self, path: &std::path::Path) -> Result<Box<dyn PacketSource>, VideoError> {
        let clip = &self.0[path.to_str().expect("utf-8")];
        Ok(Box::new(ClipSource {
            info: StreamInfo {
                codec: VideoCodec::H264,
                width: clip.container.width,
                height: clip.container.height,
                duration_s: 10.0,
                samples: clip.calls.len(),
                start_s: 0.0,
            },
            calls: clip.calls.len(),
            next: 0,
        }))
    }
}

/// Plays a clip's decode calls: each packet's number is its call.
pub struct ClipDecoder {
    pub calls: Vec<Call>,
    pub flush_errors: u32,
}

impl Decoder for ClipDecoder {
    fn decode(&mut self, packet: &Packet, sink: &mut dyn FrameSink) -> Result<(), VideoError> {
        let call = &self.calls[usize::try_from(packet.pts_us).expect("a call number")];
        if call.errors > 0 {
            sink.decode_errors(call.errors);
        }
        for p in &call.shows {
            show(sink, &decoded(p))?;
        }
        if call.damaged {
            return Err(VideoError::Bitstream("the golden's damaged sample".into()));
        }
        Ok(())
    }

    fn flush(&mut self, sink: &mut dyn FrameSink) -> Result<(), VideoError> {
        if self.flush_errors > 0 {
            sink.decode_errors(self.flush_errors);
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        "golden"
    }
}

struct ClipDecoders(Clip);

impl Decoders for ClipDecoders {
    fn create(&self, _info: &StreamInfo) -> Result<Box<dyn Decoder>, VideoError> {
        Ok(Box::new(ClipDecoder {
            calls: self.0.calls.clone(),
            flush_errors: self.0.flush_errors,
        }))
    }
}

pub fn request(clip: &Clip) -> AnalyseRequest {
    AnalyseRequest {
        video_ref: clip.name.into(),
        path: format!("{ROOT}/{}.mp4", clip.name),
        rotation_deg: clip.rotation,
        sample_every_s: clip.sample_every_s,
        max_stills: clip.max_stills,
        want_faces: clip.want_faces,
        tasks_version: TASKS_VERSION,
        run_objects: true,
        object_model: "yolo".into(),
        ..AnalyseRequest::default()
    }
}

/// The service over the golden's stub card for `clip`.
pub fn service(clip: &Clip) -> VideoService {
    service_with(clip, crate::video::metrics::log_sink())
}

/// [`service`], each run's totals handed to `on_run_end`.
pub fn service_with(clip: &Clip, on_run_end: crate::video::metrics::RunSink) -> VideoService {
    let deps = Deps {
        sources: Arc::new(ClipSources(
            [(format!("{ROOT}/{}.mp4", clip.name), clip.clone())].into(),
        )),
        decoders: Arc::new(ClipDecoders(clip.clone())),
        analysers: Arc::new(EngineAnalysers::new(
            GoldenFactory,
            config(clip),
            Arc::new(GoldenDetectors),
        )),
    };
    VideoService::new(
        ServiceConfig {
            admission: Admission::new(4, 0).expect("slot counts"),
            media_roots: vec![ROOT.into()],
            idle: Duration::from_secs(5),
            queue: 4,
            on_run_end,
        },
        deps,
        Arc::new(|| Facts {
            ready: true,
            registry_ok: true,
            ..Facts::default()
        }),
    )
}

/// Every event the service streams for `clip`, one line each, and the status that ended it.
pub async fn events(service: &VideoService, clip: &Clip) -> Vec<String> {
    let response = VideoEngine::analyse(service, tonic::Request::new(request(clip)))
        .await
        .expect("admitted");
    let mut stream = response.into_inner();
    let mut lines = Vec::new();
    while let Some(item) = stream.next().await {
        match item {
            Ok(e) => lines.push(format!("{:?}", e.event)),
            Err(status) => lines.push(format!("status {:?} {}", status.code(), status.message())),
        }
    }
    lines
}

/// The fixture's text for every clip: its observations, then its events.
async fn dump() -> String {
    let mut out = String::new();
    for clip in clips() {
        writeln!(out, "== {} observations", clip.name).expect("string");
        for l in observations(&clip) {
            writeln!(out, "{l}").expect("string");
        }
        writeln!(out, "== {} events", clip.name).expect("string");
        for l in events(&service(&clip), &clip).await {
            writeln!(out, "{l}").expect("string");
        }
    }
    out
}

/// The fixture's observation lines of the clip named `name`.
pub fn fixture_observations(name: &str) -> Vec<&'static str> {
    FIXTURE
        .split("== ")
        .find(|s| s.starts_with(&format!("{name} observations\n")))
        .unwrap_or_else(|| panic!("{name} has observations"))
        .lines()
        .skip(1)
        .collect()
}

/// Fails with the first line that differs from the fixture.
pub fn assert_golden(got: &str) {
    if got == FIXTURE {
        return;
    }
    let (g, f): (Vec<&str>, Vec<&str>) = (got.lines().collect(), FIXTURE.lines().collect());
    let at = g
        .iter()
        .zip(&f)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| g.len().min(f.len()));
    panic!(
        "the golden differs at line {} ({} lines against {}):\n got: {}\nwant: {}",
        at + 1,
        g.len(),
        f.len(),
        g.get(at).unwrap_or(&"<end>"),
        f.get(at).unwrap_or(&"<end>")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_scripted_clips_give_the_golden_observations_and_events() {
    let got = dump().await;
    if std::env::var_os("OP_VIDEO_GOLDEN_WRITE").is_some() {
        std::fs::write(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_PATH),
            &got,
        )
        .expect("write the fixture");
        return;
    }
    assert_golden(&got);
}

/// The fixture pins what it should: every clip shows frames, tracks, stills and the errors.
#[test]
fn the_fixture_covers_tracks_stills_skips_errors_and_windows() {
    for clip in clips() {
        let section = FIXTURE
            .split("== ")
            .find(|s| s.starts_with(&format!("{} events", clip.name)))
            .unwrap_or_else(|| panic!("{} has events", clip.name));
        assert!(section.contains("WindowEnd"), "{}", clip.name);
        assert!(section.contains("track_no: 1"), "{}: a track", clip.name);
    }
    assert!(
        FIXTURE.contains("decode_errors: 8"),
        "the errors clip's counters"
    );
    assert!(FIXTURE.contains("stills_skipped: 1") && FIXTURE.contains("Still(Still"));
    assert!(
        FIXTURE.contains("window_no: 3"),
        "windows closed by media time"
    );
    assert!(FIXTURE.contains("Faces"), "faces are observed");
    assert!(FIXTURE.contains("terminated: [") && !FIXTURE.contains("Err("));
}

/// A run's totals reach the service's sink: the frames and detector frames the golden shows,
/// every stage of both threads, and one host wait per convert, still, answer and visual step.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_hands_its_stage_totals_to_the_sink() {
    let clip = clips()
        .into_iter()
        .find(|c| c.name == "marks")
        .expect("marks");
    assert!(clip.visual);
    let got = Arc::new(Mutex::new(Vec::new()));
    let sink = {
        let got = Arc::clone(&got);
        Arc::new(move |t: &crate::video::metrics::RunTotals| {
            got.lock().expect("totals").push(t.clone());
        })
    };
    events(&service_with(&clip, sink), &clip).await;
    let totals = got.lock().expect("totals").clone();
    let [t] = totals.as_slice() else {
        panic!("one run, one total: {totals:?}");
    };
    let shown = fixture_observations(clip.name);
    let detector = shown
        .iter()
        .filter(|l| l.contains("inferred: true"))
        .count() as u64;
    assert_eq!(
        (t.video_ref.as_str(), t.frames),
        (clip.name, shown.len() as u64)
    );
    assert_eq!(t.detector_frames, detector);
    assert_eq!((t.outcome, t.decode_errors), ("finished", 0));
    let stages: Vec<&str> = t.stages.iter().map(|s| s.stage).collect();
    for stage in [
        "vdec.demux",
        "vdec.decode",
        "vdec.convert",
        "vdec.inputs",
        "vdec.submit",
        "vdec.still",
        "vtrk.wait",
        "vtrk.answers",
        "vtrk.track",
        "vtrk.windows",
        "vtrk.send",
    ] {
        assert!(stages.contains(&stage), "{stage} in {stages:?}");
    }
    // the visual tracker: every frame is converted and stepped; the decode side waits for the
    // card only for a still (a convert waits for nothing), the track side once per detector
    // frame's answers and once per step
    let stills = t
        .stages
        .iter()
        .find(|s| s.stage == "vdec.still")
        .map_or(0, |s| s.count);
    assert_eq!(t.blocking_dec, stills, "{t:?}");
    assert_eq!(t.blocking_trk, detector + t.frames, "{t:?}");
    assert!(t.ring.bytes_peak > 0, "{t:?}");
}

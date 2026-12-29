//! A device on host threads for the photo tests: `gpu_frame`'s own worker pool (so cancellation
//! at the hand-off and panic isolation are the real ones), `gpu_frame`'s slab over offsets (so the
//! region's bounded waits are the real ones), frames that count themselves, model calls that
//! answer from a script and log what they were sent.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use gpu_frame::input_arena::free_list::Slab;
use gpu_frame::{
    CallError, CallTurn, CancelToken, JobError, JobHandle, OutputTensor, Refused, SliceError,
    WorkerPool,
};
use tokio::sync::{Notify, watch};
use tokio::time::Instant;

use super::device::{
    CallInput, CutSpec, DecodeJob, Decoded, Device, JobResult, LaunchJob, Launched, ModelCall,
    Upload, WarpKind,
};
use super::source::Origin;
use crate::admission::FrameHold;
use crate::branches::colour_names;
use crate::branches::crops::CropJpeg;
use crate::branches::derivatives::{Pixels, Rendered, RenditionJob};
use crate::branches::expressions::{LANDMARK_OUTPUTS, SCORE_OUTPUTS};
use crate::branches::faces::cells::{self, CellImage};
use crate::branches::faces::scrfd::{CELL_FLOATS, FPN_STRIDES, OUTPUT_NAMES};
use crate::branches::faces::warp::FaceWarps;
use crate::branches::signals::{self, Signals};
use crate::fault::GpuFault;
use crate::kernels::{orient_host, oriented_dims};
use crate::photo::clock::{DERIVATIVE_JPEG, DERIVATIVE_RENDER, SIGNALS, SQUARE};
use crate::pipeline::RequestState;

mod pixels;

/// What the fake does, set by each test.
#[derive(Default)]
pub struct Script {
    /// The detector's rows (`x1, y1, x2, y2, score, class` in canvas pixels).
    pub detections: Vec<[f32; 6]>,
    /// A model's own `output0` (shape and values) in place of `detections`: a fused answer or a
    /// raw one.
    pub outputs_by_model: HashMap<String, (Vec<i64>, Vec<f32>)>,
    /// A classifier's rows by model, in the order its crops are sent: a call of `n` crops is
    /// answered with the next `n` as `output0`, `[n, classes]`.
    pub class_rows: HashMap<String, Vec<Vec<f32>>>,
    /// What a line reader reads, in the order its calls are sent: a character class per slot. Past the
    /// list it reads what a recogniser of one line does.
    pub readings: VecDeque<Vec<i32>>,
    /// Calls to these models fail so.
    pub fail: HashMap<String, CallError>,
    /// The decode refuses with this status, or fails with this fault.
    pub refuse: Option<&'static str>,
    pub decode_fault: Option<GpuFault>,
    pub launch_fault: Option<GpuFault>,
    /// A launch that carries a `signals` picture fails with this fault.
    pub signals_fault: Option<GpuFault>,
    /// The rendition job fails with this fault (an encode that failed).
    pub encode_fault: Option<GpuFault>,
    /// The rendition job reads no placeholder back (a picture the card could not give).
    pub no_placeholder: bool,
    pub panic_in_decode: bool,
    /// Model calls answer after this long.
    pub call_hold: Option<Duration>,
    /// Model calls answer only once this holds `true`.
    pub call_gate: Option<watch::Receiver<bool>>,
    /// The decode job blocks until this is set, and fails after [`DECODE_GATE_LIMIT`].
    pub decode_gate: Option<Arc<AtomicBool>>,
    /// The stored pixels (rows of RGB) a decode of the GPU route gives, before the orientation. The host
    /// route decodes its file.
    pub stored: Option<Vec<u8>>,
    /// A read-back fails with this fault.
    pub read_fault: Option<GpuFault>,
    /// A read-back says when it runs, then blocks until it is let go.
    pub read_gate: Option<Arc<ReadGate>>,
    /// The caller of this request leaves as a read-back is asked for.
    pub leaves_at_read: Option<Arc<RequestState>>,
    /// Face detector anchors that fire in the first input of every detector call: stride-8
    /// anchor, score, distances (in strides) and landmark offsets (in strides).
    pub face_fires: Vec<(usize, f32, [f32; 4], [f32; 10])>,
    /// The floor the fake detector offers for a compact read (`None`: it offers none).
    pub detector_floor: Option<f32>,
    /// Bright bars `x0, x1, y0, y1, value` in the text detector's probability map.
    pub text_bars: Vec<(usize, usize, usize, usize, f32)>,
    /// The landmarker's presence for each face it is sent, in call order; 0.9 past the list.
    pub presence: Vec<f32>,
}

/// Holds a read-back on its pool thread.
#[derive(Default)]
pub struct ReadGate {
    /// Told once when the job runs.
    pub begun: Notify,
    /// The job goes on when this is set, and fails after [`DECODE_GATE_LIMIT`].
    pub open: AtomicBool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Decode {
        bytes: Vec<usize>,
        fills: Vec<Option<u8>>,
    },
    Launch {
        writes: usize,
        blur: usize,
    },
    Crop([i64; 4]),
    /// A rendition job: the size and whether a resample makes it, per rendition.
    Renditions(Vec<((u32, u32), bool)>),
    /// A launch's warps: the faces of each.
    Warps(Vec<usize>),
    /// A colour table uploaded (its bytes), and a decode that gathers through one.
    ColourTable(usize),
    /// Host bytes written into a slice (their count).
    Upload(usize),
    /// Bytes of a slice read back to the host.
    ReadBack(usize),
    Gather,
    Call {
        model: String,
        /// The call's input dimensions; a values call's `[batch, bytes]` padded with ones.
        shape: [i64; 4],
        deadline: Instant,
        region_in_use: usize,
    },
}

pub struct Slice {
    slab: Arc<Slab>,
    off: usize,
    len: usize,
}

impl Drop for Slice {
    fn drop(&mut self) {
        self.slab.give(self.off, self.len);
    }
}

/// A colour table that only knows its size.
struct HostTable(usize);

impl gpu_frame::DeviceRange for HostTable {
    fn device_addr(&self) -> u64 {
        0
    }

    fn byte_len(&self) -> usize {
        self.0
    }
}

/// The longest a test keeps its decodes blocked.
const DECODE_GATE_LIMIT: Duration = Duration::from_secs(20);

/// Blocks a lane until the test opens `gate`. Bounded: the pool joins its lanes when it is dropped, so
/// a test that failed with its gate closed would hang there and never say why.
fn wait_open(gate: &AtomicBool) {
    let since = std::time::Instant::now();
    while !gate.load(Ordering::SeqCst) {
        assert!(
            since.elapsed() < DECODE_GATE_LIMIT,
            "the test left its decode gate closed for {DECODE_GATE_LIMIT:?}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The picture the fake reads back for a placeholder of `size`: a diagonal colour ramp, so the
/// hash differs with the size and is not flat.
pub fn placeholder_pixels(size: (u32, u32)) -> Pixels {
    let (w, h) = size;
    let rgb = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| [(x * 255 / w.max(1)) as u8, (y * 255 / h.max(1)) as u8, 96])
        })
        .collect();
    Pixels { size, rgb }
}

pub struct Frame {
    alive: Arc<AtomicUsize>,
    _hold: Box<dyn FrameHold>,
}

/// The hold of a frame with no budget behind it.
impl FrameHold for () {
    fn shrink_to(&mut self, _bytes: u64) {}
}

impl Drop for Frame {
    fn drop(&mut self) {
        self.alive.fetch_sub(1, Ordering::SeqCst);
    }
}

pub struct Fake {
    pub slab: Arc<Slab>,
    pool: WorkerPool<()>,
    pub script: Mutex<Script>,
    pub log: Mutex<Vec<Event>>,
    /// The variant cuts asked of the device, in order.
    pub cuts: Mutex<Vec<CutSpec>>,
    /// The `signals` pictures asked of the device, in order: their size and whether a resample
    /// makes them.
    pub pictures: Mutex<Vec<((u32, u32), bool)>>,
    /// The output names each model call asked for, in order.
    pub requested: Mutex<Vec<(String, Vec<&'static str>)>>,
    /// How each model call asked to be queued, in order.
    pub turns: Mutex<Vec<(String, CallTurn)>>,
    /// The face warps of every launch, in order.
    pub face_warps: Mutex<Vec<FaceWarps>>,
    /// The bytes of every upload, in order.
    pub uploads: Mutex<Vec<Vec<u8>>>,
    /// Read-backs that ran: one cancelled before its thread took it does not.
    pub reads: Arc<AtomicUsize>,
    /// The landmarker faces answered so far (the index into `Script::presence`).
    meshed: AtomicUsize,
    /// What each slot of the region holds after an upload or the write of a square, by its offset.
    uploaded: Arc<Mutex<HashMap<usize, Vec<u8>>>>,
    pub frames: Arc<AtomicUsize>,
    pub lost: AtomicBool,
    pub wakes: AtomicUsize,
    /// Host jobs (`Device::host`) running now.
    host_active: Arc<AtomicUsize>,
    /// The most host jobs that ran at once.
    pub host_peak: Arc<AtomicUsize>,
    /// Vector width of both encoders.
    pub dim: usize,
}

impl Fake {
    pub fn new(region: usize, threads: usize) -> Arc<Self> {
        Arc::new(Self {
            slab: Arc::new(Slab::new(region).expect("a region of whole 256-byte blocks")),
            pool: WorkerPool::new("fake", threads, |_| Ok::<(), String>(())).expect("pool"),
            script: Mutex::new(Script::default()),
            log: Mutex::new(Vec::new()),
            cuts: Mutex::new(Vec::new()),
            pictures: Mutex::new(Vec::new()),
            requested: Mutex::new(Vec::new()),
            turns: Mutex::new(Vec::new()),
            face_warps: Mutex::new(Vec::new()),
            uploads: Mutex::new(Vec::new()),
            reads: Arc::default(),
            meshed: AtomicUsize::new(0),
            uploaded: Arc::default(),
            frames: Arc::new(AtomicUsize::new(0)),
            lost: AtomicBool::new(false),
            wakes: AtomicUsize::new(0),
            host_active: Arc::new(AtomicUsize::new(0)),
            host_peak: Arc::new(AtomicUsize::new(0)),
            dim: 8,
        })
    }

    /// A decoded frame with no budget behind it, counted like a decoded one.
    pub fn frame(&self) -> Arc<Frame> {
        self.frames.fetch_add(1, Ordering::SeqCst);
        Arc::new(Frame {
            alive: Arc::clone(&self.frames),
            _hold: Box::new(()),
        })
    }

    pub fn set(&self, f: impl FnOnce(&mut Script)) {
        f(&mut self.script.lock().expect("script"));
    }

    pub fn events(&self) -> Vec<Event> {
        self.log.lock().expect("log").clone()
    }

    pub fn calls(&self) -> Vec<(String, [i64; 4])> {
        self.events()
            .into_iter()
            .filter_map(|e| match e {
                Event::Call { model, shape, .. } => Some((model, shape)),
                _ => None,
            })
            .collect()
    }

    fn note(&self, e: Event) {
        self.log.lock().expect("log").push(e);
    }

    fn submit<T: Send + 'static>(
        &self,
        cancel: &CancelToken,
        job: impl FnOnce() -> T + Send + 'static,
    ) -> Result<JobHandle<T>, JobError> {
        self.pool.submit(cancel, move |(): &mut ()| job())
    }
}

/// The fake landmarker's 478 points (`x, y, z`, crop pixels): a grid over the crop, so the 146 of
/// the blendshape model's subset spread out.
pub fn fake_mesh() -> Vec<f32> {
    (0..478)
        .flat_map(|i| {
            [
                32.0 + (i % 23) as f32 * 8.0,
                40.0 + (i / 23) as f32 * 9.0,
                0.0,
            ]
        })
        .collect()
}

/// The fake blendshape model's answer of each face: the first value of its x row and of its y row
/// (the first normalised point), so a test reads back what the host made.
fn first_points(values: &[u8], n: usize) -> Vec<f32> {
    let word = |k: usize| f32::from_le_bytes(values[4 * k..4 * k + 4].try_into().expect("a word"));
    let per = crate::models::rows::INPUT_BYTES / 4;
    let channels = faces_rs::blendshape::points::INPUT_CHANNELS;
    (0..n)
        .flat_map(|f| [word(f * per), word(f * per + channels)])
        .collect()
}

fn tensor(name: &str, shape: Vec<i64>, values: &[f32]) -> OutputTensor {
    OutputTensor {
        name: name.into(),
        datatype: "FP32".into(),
        shape,
        data: Bytes::from(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
    }
}

/// The text detector's probability map `[1, 1, h, w]` with `bars` lit.
pub fn text_map(h: usize, w: usize, bars: &[(usize, usize, usize, usize, f32)]) -> OutputTensor {
    let mut pred = vec![0f32; h * w];
    for &(x0, x1, y0, y1, v) in bars {
        for y in y0..y1.min(h) {
            for x in x0..x1.min(w) {
                pred[y * w + x] = v;
            }
        }
    }
    tensor("fetch_name_0", vec![1, 1, h as i64, w as i64], &pred)
}

/// The recogniser's answer for `n` lines: line `k` reads the dictionary's class `k % 5 + 1`.
fn rec_answer(n: usize) -> Vec<OutputTensor> {
    slots_answer(n, (0..n).flat_map(|k| [(k % 5 + 1) as i32, 0, 0]).collect())
}

/// `n` lines of these classes, each slot with the probability 0.875.
fn slots_answer(n: usize, indices: Vec<i32>) -> Vec<OutputTensor> {
    let steps = indices.len() / n.max(1);
    let scores = vec![0.875f32; n * steps];
    vec![
        OutputTensor {
            name: "indices".into(),
            datatype: "INT32".into(),
            shape: vec![n as i64, steps as i64],
            data: Bytes::from(
                indices
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
        },
        tensor("scores", vec![n as i64, steps as i64], &scores),
    ]
}

/// The compact SCRFD answer for `batch` inputs of `net` with the same `fires` as [`scrfd_answer`]:
/// each image's cells with an anchor at or above `floor`.
fn scrfd_cells_answer(
    batch: usize,
    net: usize,
    fires: &[(usize, f32, [f32; 4], [f32; 10])],
    floor: f32,
) -> Vec<OutputTensor> {
    let cells: usize = FPN_STRIDES.iter().map(|s| (net / s) * (net / s)).sum();
    let images: Vec<CellImage> = (0..batch)
        .map(|image| {
            let mut rows = vec![0f32; cells * CELL_FLOATS];
            for (anchor, score, ltrb, kps) in fires.iter().filter(|_| image == 0) {
                let (at, j) = ((anchor / 2) * CELL_FLOATS, anchor % 2);
                rows[at + j] = *score;
                rows[at + 2 + 4 * j..at + 6 + 4 * j].copy_from_slice(ltrb);
                rows[at + 10 + 10 * j..at + 20 + 10 * j].copy_from_slice(kps);
            }
            let (mut ids, mut values) = (Vec::new(), Vec::new());
            for (id, cell) in rows.chunks(CELL_FLOATS).enumerate() {
                if cell[..2].iter().any(|s| *s >= floor) {
                    ids.push(u32::try_from(id).expect("a cell"));
                    values.extend_from_slice(cell);
                }
            }
            CellImage { floor, ids, values }
        })
        .collect();
    cells::tensors(&images)
}

/// The nine SCRFD outputs for `batch` inputs of `net`: zeros, except `fires` at stride 8 of the
/// first input.
fn scrfd_answer(
    batch: usize,
    net: usize,
    fires: &[(usize, f32, [f32; 4], [f32; 10])],
) -> Vec<OutputTensor> {
    OUTPUT_NAMES
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let stride = FPN_STRIDES[k % 3];
            let anchors = (net / stride) * (net / stride) * 2;
            let d = [1, 4, 10][k / 3];
            let mut v = vec![0f32; batch * anchors * d];
            for (anchor, score, ltrb, kps) in fires.iter().filter(|_| stride == 8) {
                let at = anchor * d;
                match k / 3 {
                    0 => v[at] = *score,
                    1 => v[at..at + 4].copy_from_slice(ltrb),
                    _ => v[at..at + 10].copy_from_slice(kps),
                }
            }
            tensor(name, vec![batch as i64, anchors as i64, d as i64], &v)
        })
        .collect()
}

impl Fake {
    /// The next `crops` scripted rows of the classifier `model` as `output0`; `None` when the
    /// script holds no rows for it.
    fn class_answer(&self, model: &str, crops: i64) -> Option<OutputTensor> {
        let mut script = self.script.lock().expect("script");
        let rows = script.class_rows.get_mut(model)?;
        let n = usize::try_from(crops).unwrap_or(0).min(rows.len());
        let rows: Vec<Vec<f32>> = rows.drain(..n).collect();
        let width = rows.first().map_or(0, Vec::len);
        Some(tensor(
            "output0",
            vec![rows.len() as i64, width as i64],
            &rows.concat(),
        ))
    }

    /// The landmarker's answer for `n` faces: [`fake_mesh`] each, the script's presences in order.
    fn mesh_answer(&self, n: usize) -> Vec<OutputTensor> {
        let first = self.meshed.fetch_add(n, Ordering::SeqCst);
        let script = self.script.lock().expect("script");
        let presence: Vec<f32> = (first..first + n)
            .map(|i| script.presence.get(i).copied().unwrap_or(0.9))
            .collect();
        let points: Vec<f32> = (0..n).flat_map(|_| fake_mesh()).collect();
        vec![
            tensor("landmarks", vec![n as i64, 1434], &points),
            tensor("presence", vec![n as i64, 1], &presence),
        ]
    }
}

impl Device for Fake {
    type Frame = Frame;
    type Input = Slice;

    fn lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    fn detector_floor(&self, _model: &str) -> Option<f32> {
        self.script.lock().expect("script").detector_floor
    }

    async fn slice(&self, bytes: usize, wait: Duration) -> Result<Slice, SliceError> {
        let off = self.slab.take(bytes, wait).await?;
        Ok(Slice {
            slab: Arc::clone(&self.slab),
            off,
            len: bytes,
        })
    }

    fn slice_now(&self, bytes: usize) -> Result<Slice, Refused> {
        let off = self.slab.take_now(bytes)?;
        Ok(Slice {
            slab: Arc::clone(&self.slab),
            off,
            len: bytes,
        })
    }

    fn decode(
        &self,
        job: DecodeJob<Slice>,
        cancel: &CancelToken,
    ) -> JobResult<Decoded<Frame, Slice>> {
        let script = self.script.lock().expect("script");
        let (stored, refuse, fault, panic, gate) = (
            script.stored.clone(),
            script.refuse,
            script.decode_fault.clone(),
            script.panic_in_decode,
            script.decode_gate.clone(),
        );
        drop(script);
        if job.colour.is_some() {
            self.note(Event::Gather);
        }
        self.note(Event::Decode {
            bytes: job.writes.iter().map(|w| w.input.len).collect(),
            fills: job.writes.iter().map(|w| w.fill).collect(),
        });
        let alive = Arc::clone(&self.frames);
        let region = Arc::clone(&self.uploaded);
        self.submit(cancel, move || {
            if let Some(gate) = gate {
                wait_open(&gate);
            }
            assert!(!panic, "a decode blew up");
            if let Some(f) = fault {
                return Err(f);
            }
            let mut stages = vec![("decode", 0.001)];
            stages.extend(job.writes.iter().map(|w| (w.stage, 0.001)));
            if let Some(status) = refuse {
                return Ok(Decoded::Refused { status, stages });
            }
            // the host route's decode is CPU work: run it, as the lane does, and give the host
            // bytes back once the frame is made
            let host_hold = job.host_hold;
            let frame = match job.origin {
                Origin::Host { scale } => {
                    match crate::host::decode_checked(&job.image, job.size, scale) {
                        Ok(frame) => Some(frame.rgb),
                        Err(status) => return Ok(Decoded::Refused { status, stages }),
                    }
                }
                Origin::Gpu { orientation } => stored.map(|rgb| {
                    let (w, h) = oriented_dims(job.size.0, job.size.1, orientation);
                    orient_host(&rgb, w, h, orientation).0
                }),
            };
            drop(host_hold);
            // the scripted models read no pixels: the square alone is written as the card would
            if let Some(rgb) = &frame {
                for write in job.writes.iter().filter(|w| w.stage == SQUARE) {
                    let planes = pixels::written(rgb, job.size, write.input.len, &write.resamples);
                    let mut region = region.lock().expect("region");
                    region.insert(write.input.off, planes);
                }
            }
            // where the lane has waited for its stream
            let mut hold = job.hold;
            if let Some(bytes) = job.keep {
                hold.shrink_to(bytes);
            }
            alive.fetch_add(1, Ordering::SeqCst);
            Ok(Decoded::Frame {
                frame: Arc::new(Frame { alive, _hold: hold }),
                inputs: job.writes.into_iter().map(|w| w.input).collect(),
                stages,
            })
        })
    }

    fn launch(
        &self,
        job: LaunchJob<Frame, Slice>,
        cancel: &CancelToken,
    ) -> JobResult<Launched<Slice>> {
        let (launch_fault, signals_fault) = {
            let script = self.script.lock().expect("script");
            (script.launch_fault.clone(), script.signals_fault.clone())
        };
        let fault = launch_fault.or_else(|| job.signals.as_ref().and(signals_fault));
        if let Some(p) = &job.signals {
            self.pictures
                .lock()
                .expect("pictures")
                .push((p.size, p.resample.is_some()));
        }
        self.note(Event::Launch {
            writes: job.writes.len(),
            blur: job.blur.len(),
        });
        for w in &job.warps {
            if let WarpKind::Faces(f) = &w.kind {
                self.face_warps.lock().expect("warps").push(f.clone());
            }
        }
        if !job.warps.is_empty() {
            let faces = job.warps.iter().map(|w| match &w.kind {
                WarpKind::Faces(f) => f.inv.len(),
                WarpKind::Text(t) => t.lines(),
            });
            self.note(Event::Warps(faces.collect()));
        }
        self.submit(cancel, move || {
            let _frame = job.frame;
            if let Some(f) = fault {
                return Err(f);
            }
            let mut stages: Vec<(&'static str, f64)> =
                job.writes.iter().map(|w| (w.stage, 0.001)).collect();
            stages.extend(job.warps.iter().map(|w| (w.stage, 0.001)));
            if !job.blur.is_empty() {
                stages.push((job.blur_stage, 0.001));
            }
            if job.signals.is_some() {
                stages.push((SIGNALS, 0.001));
            }
            Ok(Launched {
                blur: job.blur.iter().map(|[x1, _, x2, _]| [*x1, *x2]).collect(),
                exposure: if job.exposure {
                    job.blur.iter().map(|[x1, _, x2, _]| [*x2, *x1]).collect()
                } else {
                    Vec::new()
                },
                signals: job.signals.as_ref().map(|p| {
                    let pixels = i64::from(p.size.0) * i64::from(p.size.1);
                    let (x0, x1, y0, y1) = colour_names::centre_box(p.size.0, p.size.1);
                    let centre = i64::from(x1 - x0) * i64::from(y1 - y0);
                    // a plain red picture
                    let red = |n: i64| {
                        let mut row = [0; colour_names::CLASSES];
                        row[3] = n;
                        row
                    };
                    let n = signals::grid_rects(p.size.0, p.size.1).len();
                    Signals {
                        sums: [pixels, 7, 49, 1, 2],
                        colours: [red(pixels), red(centre)],
                        grid: signals::grid_of(p.size.0, p.size.1, &vec![[7, 49]; n])
                            .expect("one pair per cell"),
                    }
                }),
                inputs: job.writes.into_iter().map(|w| w.input).collect(),
                warped: job.warps.into_iter().map(|w| w.input).collect(),
                stages,
            })
        })
    }

    fn crop_jpeg(
        &self,
        frame: Arc<Frame>,
        rect: [i64; 4],
        cancel: &CancelToken,
    ) -> JobResult<CropJpeg> {
        self.note(Event::Crop(rect));
        self.submit(cancel, move || {
            let _frame = frame;
            Ok(CropJpeg {
                data: Bytes::from(format!("jpeg {rect:?}")),
                copy_seconds: 0.001,
                encode_seconds: 0.002,
            })
        })
    }

    fn cut_jpeg(
        &self,
        frame: Arc<Frame>,
        cut: CutSpec,
        cancel: &CancelToken,
    ) -> JobResult<CropJpeg> {
        self.cuts.lock().expect("cuts").push(cut);
        self.submit(cancel, move || {
            let _frame = frame;
            Ok(CropJpeg {
                data: Bytes::from(format!(
                    "cut {:?} {} {}",
                    cut.rect, cut.min_side, cut.max_side
                )),
                copy_seconds: 0.001,
                encode_seconds: 0.002,
            })
        })
    }

    fn renditions(&self, job: RenditionJob<Frame>, cancel: &CancelToken) -> JobResult<Rendered> {
        let (fault, no_placeholder) = {
            let script = self.script.lock().expect("script");
            (script.encode_fault.clone(), script.no_placeholder)
        };
        self.note(Event::Renditions(
            job.renditions
                .iter()
                .map(|r| (r.size, r.resample.is_some()))
                .collect(),
        ));
        self.submit(cancel, move || {
            let _frame = job.frame;
            if let Some(f) = fault {
                return Err(f);
            }
            Ok(Rendered {
                jpegs: job
                    .renditions
                    .iter()
                    .map(|r| {
                        Bytes::from(format!("jpeg {:?} q{} {:?}", r.size, r.quality, r.chroma))
                    })
                    .collect(),
                placeholder: job
                    .placeholder
                    .filter(|_| !no_placeholder)
                    .map(|r| placeholder_pixels(r.size)),
                stages: vec![(DERIVATIVE_RENDER, 0.001), (DERIVATIVE_JPEG, 0.002)],
            })
        })
    }

    fn host<T: Send + 'static>(
        &self,
        f: impl FnOnce() -> T + Send + 'static,
        cancel: &CancelToken,
    ) -> JobResult<T> {
        let (active, peak) = (Arc::clone(&self.host_active), Arc::clone(&self.host_peak));
        self.submit(cancel, move || {
            peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            let out = f();
            active.fetch_sub(1, Ordering::SeqCst);
            Ok(out)
        })
    }

    fn colour_table(&self, host: &[u8]) -> Result<crate::colour::Table, GpuFault> {
        self.note(Event::ColourTable(host.len()));
        Ok(Arc::new(HostTable(host.len())))
    }

    fn upload(&self, job: Upload<Slice>, cancel: &CancelToken) -> JobResult<Slice> {
        self.note(Event::Upload(job.bytes.len()));
        self.uploads
            .lock()
            .expect("uploads")
            .push(job.bytes.clone());
        self.uploaded
            .lock()
            .expect("uploaded")
            .insert(job.slice.off, job.bytes.clone());
        self.submit(cancel, move || {
            if job.bytes.len() > job.slice.len {
                return Err(GpuFault::Failed("bytes past the slice".into()));
            }
            Ok(job.slice)
        })
    }

    fn read_back(
        &self,
        slice: Slice,
        bytes: usize,
        cancel: &CancelToken,
    ) -> JobResult<(Vec<u8>, Slice)> {
        self.note(Event::ReadBack(bytes));
        let (fault, gate, leaves) = {
            let script = self.script.lock().expect("script");
            (
                script.read_fault.clone(),
                script.read_gate.clone(),
                script.leaves_at_read.clone(),
            )
        };
        if let Some(caller) = leaves {
            caller.cancel();
        }
        let region = Arc::clone(&self.uploaded);
        let reads = Arc::clone(&self.reads);
        self.submit(cancel, move || {
            reads.fetch_add(1, Ordering::SeqCst);
            if let Some(gate) = gate {
                gate.begun.notify_one();
                wait_open(&gate.open);
            }
            if let Some(fault) = fault {
                return Err(fault);
            }
            if bytes > slice.len {
                return Err(GpuFault::Failed("bytes past the slice".into()));
            }
            let written = region.lock().expect("region").remove(&slice.off);
            let mut read = written.unwrap_or_else(|| vec![0; bytes]);
            read.truncate(bytes);
            Ok((read, slice))
        })
    }

    fn infer(
        self: Arc<Self>,
        call: ModelCall<Slice>,
    ) -> impl Future<Output = (Result<Vec<OutputTensor>, CallError>, Slice)> + Send + 'static {
        self.requested
            .lock()
            .expect("requested")
            .push((call.model.clone(), call.outputs.clone()));
        // what the card's call would carry, not only what the photo handed over
        self.turns
            .lock()
            .expect("turns")
            .push((call.model.clone(), call.as_infer(&[]).turn));
        let shape = match &call.input {
            CallInput::Pixels(s) => s.shape,
            CallInput::Values(v) => [v.shape[0], v.shape[1], 1, 1],
        };
        self.note(Event::Call {
            model: call.model.clone(),
            shape,
            deadline: call.deadline,
            region_in_use: self.slab.usage().in_use,
        });
        // taken when the call is sent, so the rows follow the order of the sends
        let classes = self.class_answer(&call.model, shape[0]);
        let reading = if call.outputs == ["indices", "scores"] {
            self.script.lock().expect("script").readings.pop_front()
        } else {
            None
        };
        async move {
            let (fail, hold, gate, rows, fires, bars, own, floor) = {
                let script = self.script.lock().expect("script");
                (
                    script.fail.get(&call.model).cloned(),
                    script.call_hold,
                    script.call_gate.clone(),
                    script.detections.clone(),
                    script.face_fires.clone(),
                    script.text_bars.clone(),
                    script.outputs_by_model.get(&call.model).cloned(),
                    script.detector_floor,
                )
            };
            if let Some(hold) = hold {
                tokio::time::sleep(hold).await;
            }
            if let Some(mut gate) = gate {
                gate.wait_for(|open| *open)
                    .await
                    .expect("the test opens it");
            }
            if let Some(e) = fail {
                return (Err(e), call.slice);
            }
            let n = usize::try_from(shape[0]).unwrap_or(0);
            if let Some(out) = classes {
                return (Ok(vec![out]), call.slice);
            }
            if call.outputs == LANDMARK_OUTPUTS {
                return (Ok(self.mesh_answer(n)), call.slice);
            }
            if call.outputs == SCORE_OUTPUTS {
                let values = self
                    .uploaded
                    .lock()
                    .expect("uploaded")
                    .remove(&call.slice.off);
                let rows = first_points(&values.unwrap_or_default(), n);
                let out = tensor("expressions", vec![n as i64, 2], &rows);
                return (Ok(vec![out]), call.slice);
            }
            if let (true, Some(floor)) = (call.outputs == cells::NAMES, floor) {
                let net = usize::try_from(shape[2]).unwrap_or(0);
                return (Ok(scrfd_cells_answer(n, net, &fires, floor)), call.slice);
            }
            if call.outputs.first() == Some(&"score_8") {
                let net = usize::try_from(shape[2]).unwrap_or(0);
                return (Ok(scrfd_answer(n, net, &fires)), call.slice);
            }
            let [_, _, ih, iw] = shape.map(|d| usize::try_from(d).unwrap_or(0));
            if call.outputs == ["fetch_name_0"] {
                return (Ok(vec![text_map(ih, iw, &bars)]), call.slice);
            }
            if call.outputs == ["indices", "scores"] {
                let read = reading.map_or_else(|| rec_answer(n), |r| slots_answer(1, r));
                return (Ok(read), call.slice);
            }
            if call.outputs == ["output"] {
                let values: Vec<f32> = (0..n * self.dim).map(|v| (v + 1) as f32).collect();
                let out = tensor("output", vec![n as i64, self.dim as i64], &values);
                return (Ok(vec![out]), call.slice);
            }
            let out = if let (true, Some((shape, values))) = (call.outputs == ["output0"], own) {
                tensor("output0", shape, &values)
            } else if call.outputs == ["output0"] {
                let mut values: Vec<f32> = rows.iter().flatten().copied().collect();
                values.resize(300 * 6, 0.0);
                tensor("output0", vec![1, 300, 6], &values)
            } else {
                let values: Vec<f32> = (0..n * self.dim).map(|v| v as f32).collect();
                tensor("image_embeddings", vec![n as i64, self.dim as i64], &values)
            };
            (Ok(vec![out]), call.slice)
        }
    }

    fn call_failed(&self, error: &CallError) {
        if error.suspects_server() {
            self.wakes.fetch_add(1, Ordering::SeqCst);
        }
    }
}

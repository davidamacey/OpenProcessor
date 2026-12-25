//! What the video tree's tests share: host slots for the ring, the host track side, and the
//! detectors' output tensors.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use gpu_frame::OutputTensor;
use gpu_track::dcf::{CpuBackend, DcfParams, RgbFrame};
use gpu_track::profile::Profile;
use gpu_video::VideoError;
use gpu_video::session::{DecodedFrame, FrameSink, ReadsDone};

use super::analyser::{EmbedCall, TrackCard};
use super::encoders::CallCut;
use super::ring::{Fence, Lease, Release, RingError, SlotMemory, rgb_bytes};
use super::sampling::FrameSize;
use super::service::AnalyseError;
use super::stage::{Answer, Halt, StageError};

/// Slots on the host: a shown frame is an RGB frame, a host reader needs no fence; the slots
/// alive are counted, and slots and charges share a cap (unbounded by default).
#[derive(Debug, Clone)]
pub struct HostSlots {
    /// Slots allocated and not yet dropped.
    pub live: Arc<AtomicUsize>,
    /// The most slots alive at once.
    pub peak: Arc<AtomicUsize>,
    /// The cap slots and charges share.
    pub cap: Arc<HostCap>,
    /// The fences the writer was ordered after.
    pub fences: FenceLog,
}

impl Default for HostSlots {
    fn default() -> Self {
        Self::capped(usize::MAX)
    }
}

impl HostSlots {
    /// Host slots under a cap of `limit` bytes.
    #[must_use]
    pub fn capped(limit: usize) -> Self {
        Self {
            live: Arc::default(),
            peak: Arc::default(),
            cap: Arc::new(HostCap {
                limit,
                in_use: AtomicUsize::new(0),
                low: AtomicUsize::new(usize::MAX),
            }),
            fences: FenceLog::default(),
        }
    }

    /// Host slots whose ordering of the writer is written to `fences`.
    #[must_use]
    pub fn observed(fences: &FenceLog) -> Self {
        Self {
            fences: fences.clone(),
            ..Self::default()
        }
    }
}

/// The fences a host track side issued and the writer of the ring was ordered after, by number, so a
/// test sees a fence lost between the two: the host's reads are complete when they return, so
/// nothing else would show it.
#[derive(Debug, Default, Clone)]
pub struct FenceLog {
    issued: Arc<Mutex<Vec<u64>>>,
    ordered: Arc<Mutex<Vec<u64>>>,
}

impl FenceLog {
    /// A new fence, numbered by the order of issue.
    ///
    /// # Panics
    ///
    /// When another test thread panicked holding the log.
    #[must_use]
    pub fn issue(&self) -> HostFence {
        let mut issued = self.issued.lock().expect("log");
        let id = issued.len() as u64;
        issued.push(id);
        HostFence(id)
    }

    /// The numbers of the fences issued, in order.
    ///
    /// # Panics
    ///
    /// When another test thread panicked holding the log.
    #[must_use]
    pub fn issued(&self) -> Vec<u64> {
        self.issued.lock().expect("log").clone()
    }

    /// The numbers of the fences the writer was ordered after, in order.
    ///
    /// # Panics
    ///
    /// When another test thread panicked holding the log.
    #[must_use]
    pub fn ordered(&self) -> Vec<u64> {
        self.ordered.lock().expect("log").clone()
    }
}

/// A byte cap on the host, as the frame pool's on the card.
#[derive(Debug)]
pub struct HostCap {
    limit: usize,
    /// Bytes counted now.
    pub in_use: AtomicUsize,
    /// The fewest bytes a release left counted, `usize::MAX` before the first release: what another
    /// video could have found free.
    pub low: AtomicUsize,
}

impl HostCap {
    /// Counts `bytes`, or refuses them without counting.
    ///
    /// # Errors
    ///
    /// [`RingError::Busy`] past the limit.
    pub fn reserve(&self, bytes: usize) -> Result<(), RingError> {
        self.in_use
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |used| {
                used.checked_add(bytes).filter(|&n| n <= self.limit)
            })
            .map(drop)
            .map_err(|used| {
                RingError::Busy(format!(
                    "{bytes} bytes asked with {used} of {} in use",
                    self.limit
                ))
            })
    }

    /// Gives back bytes counted by [`HostCap::reserve`].
    pub fn release(&self, bytes: usize) {
        let left = self.in_use.fetch_sub(bytes, Ordering::SeqCst) - bytes;
        self.low.fetch_min(left, Ordering::SeqCst);
    }
}

/// Bytes counted against a [`HostCap`] until dropped.
#[derive(Debug)]
pub struct HostCharge {
    cap: Arc<HostCap>,
    /// The bytes held.
    pub bytes: usize,
}

impl Drop for HostCharge {
    fn drop(&mut self) {
        self.cap.release(self.bytes);
    }
}

/// One host slot.
#[derive(Debug)]
pub struct HostBuf {
    /// The shown frame, once converted.
    pub frame: Option<RgbFrame>,
    live: Arc<AtomicUsize>,
    cap: Arc<HostCap>,
    bytes: usize,
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
        self.cap.release(self.bytes);
    }
}

/// The fence of a host reader: complete when it exists.
#[derive(Debug)]
pub struct HostFence(u64);

impl Fence for HostFence {
    fn is_complete(&self) -> bool {
        true
    }

    fn wait_host(&self) -> Result<(), RingError> {
        Ok(())
    }
}

impl SlotMemory for HostSlots {
    type Buf = HostBuf;
    type Fence = HostFence;
    type Charge = HostCharge;

    fn alloc(&self, size: FrameSize) -> Result<HostBuf, RingError> {
        let bytes = rgb_bytes(size);
        self.cap.reserve(bytes)?;
        let live = self.live.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(live, Ordering::SeqCst);
        Ok(HostBuf {
            frame: None,
            live: Arc::clone(&self.live),
            cap: Arc::clone(&self.cap),
            bytes,
        })
    }

    fn slot_bytes(&self, size: FrameSize) -> usize {
        rgb_bytes(size)
    }

    fn limit(&self) -> usize {
        self.cap.limit
    }

    fn charge(&self, bytes: usize) -> Result<HostCharge, RingError> {
        self.cap.reserve(bytes)?;
        Ok(HostCharge {
            cap: Arc::clone(&self.cap),
            bytes,
        })
    }

    fn order_writer_after(&self, fences: &[HostFence]) -> Result<(), RingError> {
        self.fences
            .ordered
            .lock()
            .expect("log")
            .extend(fences.iter().map(|f| f.0));
        Ok(())
    }
}

/// Shows `frame` to `sink` as the card's decoder does: asked for first, and given only when wanted.
///
/// # Errors
///
/// The sink's.
pub fn show(
    sink: &mut dyn FrameSink,
    frame: &DecodedFrame,
) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
    if sink.wants(&frame.picture())? {
        sink.frame(frame)
    } else {
        Ok(None)
    }
}

/// The frame a host slot holds.
///
/// # Panics
///
/// When the slot was never converted into.
#[must_use]
pub fn held(slot: &Lease<HostSlots>) -> &RgbFrame {
    slot.buf().frame.as_ref().expect("a converted slot")
}

/// An appearance-encoder call as the host track side saw it.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbedSeen {
    /// The encoder's name.
    pub model: String,
    /// The crops of the call.
    pub rows: usize,
    /// The frame rectangle each resampled crop is cut from (none for a face warp).
    pub rois: Vec<[i64; 4]>,
    /// The input shape.
    pub shape: [i64; 4],
}

/// The longest the first encoder call waits for the ring to grow ([`HostTrack::first_embed_waits_for_slots_past`]).
const FIRST_EMBED_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// The calls the host track side's encoder stub got, in order.
pub type EmbedLog = Arc<Mutex<Vec<EmbedSeen>>>;

/// The track side's card on the host: the correlation filter's host backend over host slots. Each
/// step releases its slot with a numbered fence, as the card's does with its event. Its encoder
/// answers every crop with a unit vector of `width` values (row `r` is axis `r % width`) and notes
/// the call in [`EmbedLog`]; each embed releases the slot with a fence of its own.
#[derive(Debug)]
pub struct HostTrack {
    fences: FenceLog,
    embeds: EmbedLog,
    width: usize,
    /// The width of the vectors of the models that answer another width.
    widths: Vec<(String, usize)>,
    delay: std::time::Duration,
    first_delay: std::time::Duration,
    /// The first encoder call waits until this many slots have been live at once.
    first_waits_for: Option<(Arc<AtomicUsize>, usize)>,
    output: EmbedOutput,
}

/// What the host encoder stub gives for a crop.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EmbedOutput {
    /// A unit vector (row `r` is axis `r % width`).
    #[default]
    UnitVectors,
    /// Zeros: a model that gave nothing.
    Zeros,
    /// Not a number.
    NotANumber,
}

impl Default for HostTrack {
    fn default() -> Self {
        Self {
            fences: FenceLog::default(),
            embeds: EmbedLog::default(),
            width: 2,
            widths: Vec::new(),
            delay: std::time::Duration::ZERO,
            first_delay: std::time::Duration::ZERO,
            first_waits_for: None,
            output: EmbedOutput::default(),
        }
    }
}

impl HostTrack {
    /// A host track side whose fences are numbered in `fences`.
    #[must_use]
    pub fn observed(fences: &FenceLog) -> Self {
        Self {
            fences: fences.clone(),
            ..Self::default()
        }
    }

    /// A host track side whose encoder calls are noted in `log`, answering `width` values a crop,
    /// and whose fences are numbered in `fences`.
    #[must_use]
    pub fn embedding(log: &EmbedLog, fences: &FenceLog, width: usize) -> Self {
        Self {
            fences: fences.clone(),
            embeds: Arc::clone(log),
            width,
            ..Self::default()
        }
    }

    /// The same track side whose encoder `model` answers `width` values a crop.
    #[must_use]
    pub fn model_width(mut self, model: &str, width: usize) -> Self {
        self.widths.push((model.to_owned(), width));
        self
    }

    /// The same track side whose every encoder call takes `delay` to be written.
    #[must_use]
    pub fn slow_embeds(mut self, delay: std::time::Duration) -> Self {
        self.delay = delay;
        self
    }

    /// The same track side whose first encoder call alone takes `delay` to be written.
    #[must_use]
    pub fn slow_first_embed(mut self, delay: std::time::Duration) -> Self {
        self.first_delay = delay;
        self
    }

    /// The same track side whose first encoder call waits until `peak` (a ring's most live slots) is past
    /// `slots`: the decode side is then ahead of the track side by a fact the test reads, not by a pause the
    /// scheduler may stretch. The wait is bounded; when it runs out the call goes on and the test's own
    /// assertion on the peak fails.
    #[must_use]
    pub fn first_embed_waits_for_slots_past(
        mut self,
        peak: &Arc<AtomicUsize>,
        slots: usize,
    ) -> Self {
        self.first_waits_for = Some((Arc::clone(peak), slots));
        self
    }

    /// The same track side whose encoder answers `output` for every crop.
    #[must_use]
    pub fn answering(mut self, output: EmbedOutput) -> Self {
        self.output = output;
        self
    }
}

impl TrackCard for HostTrack {
    type Memory = HostSlots;
    type Backend = CpuBackend;

    fn backend(&mut self, params: DcfParams) -> Result<CpuBackend, AnalyseError> {
        Ok(CpuBackend::new(params))
    }

    fn embed(
        &mut self,
        from: &mut Lease<HostSlots>,
        calls: &[EmbedCall<'_>],
        _halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        let mut seen = self.embeds.lock().expect("log");
        if let (true, Some((peak, slots))) = (seen.is_empty(), &self.first_waits_for) {
            let deadline = std::time::Instant::now() + FIRST_EMBED_WAIT;
            while peak.load(Ordering::SeqCst) <= *slots && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        std::thread::sleep(if seen.is_empty() {
            self.first_delay + self.delay
        } else {
            self.delay
        });
        let answers = calls
            .iter()
            .map(|call| {
                let rows = usize::try_from(call.call.input.shape[0]).unwrap_or(0);
                let rois = match &call.call.cut {
                    CallCut::Resamples(resamples) => resamples.iter().map(|r| r.roi).collect(),
                    CallCut::Warps(_) => Vec::new(),
                };
                seen.push(EmbedSeen {
                    model: call.model.to_owned(),
                    rows,
                    rois,
                    shape: call.call.input.shape,
                });
                let width = self
                    .widths
                    .iter()
                    .find(|(model, _)| model == call.model)
                    .map_or(self.width, |(_, width)| *width);
                let mut values = vec![0.0; rows * width];
                match self.output {
                    EmbedOutput::UnitVectors => {
                        for row in 0..rows {
                            values[row * width + row % width] = 1.0;
                        }
                    }
                    EmbedOutput::Zeros => {}
                    EmbedOutput::NotANumber => values.fill(f32::NAN),
                }
                let shape = [rows as i64, width as i64];
                Answer::given(Ok(vec![tensor(call.outputs[0], &shape, &values)]))
            })
            .collect();
        from.add_reader(Release::After(self.fences.issue()));
        Ok(answers)
    }

    fn await_convert(
        &self,
        _slot: &Lease<HostSlots>,
        _backend: &CpuBackend,
    ) -> Result<(), AnalyseError> {
        Ok(())
    }

    fn step_with<R>(&self, slot: &Lease<HostSlots>, step: impl FnOnce(&RgbFrame) -> R) -> R {
        step(held(slot))
    }

    fn release_of_step(&self, _backend: &CpuBackend) -> Result<Release<HostFence>, AnalyseError> {
        Ok(Release::After(self.fences.issue()))
    }
}

/// An FP32 output tensor.
#[must_use]
pub fn tensor(name: &str, shape: &[i64], values: &[f32]) -> OutputTensor {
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

/// The object detector's `output0`: rows `[x1, y1, x2, y2, score, class]` in letterboxed
/// pixels, zero padded to 300.
#[must_use]
pub fn yolo(rows: &[[f32; 6]]) -> Vec<OutputTensor> {
    let mut values = vec![0.0; 300 * 6];
    for (i, r) in rows.iter().enumerate() {
        values[i * 6..(i + 1) * 6].copy_from_slice(r);
    }
    vec![tensor("output0", &[1, 300, 6], &values)]
}

/// The folder of the profiles the engine image ships.
pub const SHIPPED_PROFILES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/configs/tracker");

/// A profile of one cascade group, `default`, over the tracker file `yaml`.
///
/// # Panics
///
/// When the file or the profile does not parse.
#[must_use]
pub fn profile(yaml: &str) -> Arc<Profile> {
    profile_of(
        "[[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"t.yml\"\nrules = \"previous\"\n",
        &[("t.yml", yaml)],
    )
}

/// The profile `toml` over the tracker files `files` (name, text), parsed from a folder made for it.
///
/// # Panics
///
/// When a file cannot be written or the profile does not parse.
#[must_use]
pub fn profile_of(toml: &str, files: &[(&str, &str)]) -> Arc<Profile> {
    let dir = tempfile::tempdir().expect("a folder");
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).expect("a tracker file");
    }
    Arc::new(Profile::parse(toml, dir.path()).expect("a profile"))
}

/// The shipped group file with each `key: value` line of `edits` given its value.
///
/// # Panics
///
/// When a key is not in the file.
#[must_use]
pub fn shipped_group_with(edits: &[(&str, &str)]) -> String {
    let mut text = std::fs::read_to_string(format!("{SHIPPED_PROFILES}/default_group.yml"))
        .expect("the shipped group file");
    for (key, value) in edits {
        let prefix = format!("  {key}:");
        let line = text
            .lines()
            .find(|l| l.starts_with(&prefix))
            .unwrap_or_else(|| panic!("{key} is not in the shipped group file"))
            .to_owned();
        let comment = line
            .find('#')
            .map_or(String::new(), |at| format!("    {}", &line[at..]));
        text = text.replace(&line, &format!("{prefix} {value}{comment}"));
    }
    text
}

/// The shipped default profile, the correlation filter's tracker included, with `edits` made in its
/// group file.
#[must_use]
pub fn shipped_profile_with(edits: &[(&str, &str)]) -> Arc<Profile> {
    profile_of(
        "[[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"t.yml\"\nrules = \"adopted\"\n",
        &[("t.yml", &shipped_group_with(edits))],
    )
}

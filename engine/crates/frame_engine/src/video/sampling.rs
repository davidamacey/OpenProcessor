//! What the video service decides about frames: the geometry of the shown frame, when a still is
//! taken, the tracks a request saw, and the windows the events are grouped in. The rules of the C++
//! engine's `core/` (`box_math`, `still_schedule`, `track_state`, `window_builder`), ported with
//! their tests; the tracker's expiry rule is `gpu_track`'s.
//!
//! A frame comes in as a [`FrameObs`]: boxes in pixels of the displayed frame (the codec's crop
//! cut, the container's size fitted, the rotation applied), each with the tracker's target id.
//! Every still of a window is returned before that window's end; a track ended in a window is
//! listed in that window once; at the end of the stream every live track ends in the last window,
//! which carries `done`.

use std::collections::BTreeMap;

use gpu_track::appearance::Feature;
use gpu_track::lifecycle::{ExpiryNet, LifecycleError, TRACK_EXPIRY_FRAMES};

use super::proto::{
    AnalyseRequest, Box as ProtoBox, Still, TrackEnded, TrackedBox, WindowCounters, WindowEnd,
};
use super::vectors::{TrackVectors, VectorRule, VectorSource};

/// A window closes at this much media time, or at [`WINDOW_MAX_STILLS`] stills, whichever comes
/// first. The numbers of `WINDOW_MAX_S` and `WINDOW_MAX_FRAMES` in `src/domain/video_analysis.py`.
pub const WINDOW_MAX_S: f64 = 60.0;
/// See [`WINDOW_MAX_S`].
pub const WINDOW_MAX_STILLS: u32 = 64;
/// The class name of a face box.
pub const FACE_CLASS: &str = "face";

/// Width and height in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameSize {
    /// Columns.
    pub width: u32,
    /// Rows.
    pub height: u32,
}

/// Quarter turns of a clockwise rotation; an angle that is not a multiple of 90 counts as none.
fn quarter_turns(rotation_deg: i32) -> i32 {
    let r = rotation_deg.rem_euclid(360);
    if r % 90 == 0 { r / 90 } else { 0 }
}

/// The displayed size of a coded frame after the clockwise display rotation.
#[must_use]
pub fn displayed_size(coded: FrameSize, rotation_deg: i32) -> FrameSize {
    if quarter_turns(rotation_deg) % 2 == 1 {
        FrameSize {
            width: coded.height,
            height: coded.width,
        }
    } else {
        coded
    }
}

/// The part of a decoded frame a video shows, and its size once turned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContainerFit {
    /// From the top-left corner, in decoded pixels.
    pub crop: FrameSize,
    /// The crop after the rotation.
    pub shown: FrameSize,
}

/// A decoder emits the coded picture less the codec's own crop. Some encoders leave that crop out
/// and write the shown size only in the container: set V's GoPro clips code 864x480 and their MP4
/// sample entry says 854x480. FFmpeg's H.264 decoder then shows the container's size when it is
/// not larger and lies on the same 16-pixel grid, cutting the right and bottom
/// (`libavcodec/h264_slice.c`, `init_dimensions`, "handle container cropping"); this is that rule,
/// so a still matches the playback copy. `None` when the container adds nothing or names another size.
#[must_use]
pub fn fit_to_container(
    decoded: FrameSize,
    container: FrameSize,
    rotation_deg: i32,
) -> Option<ContainerFit> {
    let grid = |v: u32| (v + 15) & !15;
    if container.width == 0
        || container.height == 0
        || container.width > decoded.width
        || container.height > decoded.height
        || grid(container.width) != grid(decoded.width)
        || grid(container.height) != grid(decoded.height)
        || container == decoded
    {
        return None;
    }
    Some(ContainerFit {
        crop: container,
        shown: displayed_size(container, rotation_deg),
    })
}

/// The crop of a decoded frame the video shows and the size of what is shown, for one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// Columns cut from the left of the coded picture.
    pub left: u32,
    /// Rows cut from the top.
    pub top: u32,
    /// Width of the cut-out.
    pub width: u32,
    /// Height of the cut-out.
    pub height: u32,
    /// The cut-out after the rotation: the displayed frame, whose pixels the boxes are in.
    pub shown: FrameSize,
}

/// The displayed frame of a decoded one: the codec's display rectangle, further cut to the
/// container's size where [`fit_to_container`] says so, then turned by the request's rotation.
#[must_use]
pub fn frame_geometry(
    display: (u32, u32, u32, u32),
    container: FrameSize,
    rotation_deg: i32,
) -> Geometry {
    let (left, top, right, bottom) = display;
    let area = FrameSize {
        width: right.saturating_sub(left),
        height: bottom.saturating_sub(top),
    };
    let cut = fit_to_container(area, container, rotation_deg).map_or(area, |fit| fit.crop);
    Geometry {
        left,
        top,
        width: cut.width,
        height: cut.height,
        shown: displayed_size(cut, rotation_deg),
    }
}

/// A box in displayed-frame pixels as x1 y1 x2 y2 in 0 to 1.
#[must_use]
pub fn normalise_box(left: f32, top: f32, width: f32, height: f32, frame: FrameSize) -> ProtoBox {
    if frame.width == 0 || frame.height == 0 {
        return ProtoBox::default();
    }
    let (w, h) = (frame.width as f32, frame.height as f32);
    ProtoBox {
        x1: (left / w).clamp(0.0, 1.0),
        y1: (top / h).clamp(0.0, 1.0),
        x2: ((left + width) / w).clamp(0.0, 1.0),
        y2: ((top + height) / h).clamp(0.0, 1.0),
    }
}

/// When a still is taken: on the first inferred frame at or after each `sample_every_s` mark of
/// media time, at most `max_stills` per request. Only inferred frames qualify, so every box a still
/// carries is a detection of that frame, not a box the tracker carried over between detections. A
/// video that runs no detector has no inferred frame and no box: its schedule takes the first shown
/// frame at or after each mark ([`StillSchedule::at_any_frame`]).
#[derive(Debug, Clone)]
pub struct StillSchedule {
    every_s: f64,
    max_stills: u32,
    next_mark_s: f64,
    count: u32,
    any_frame: bool,
}

impl StillSchedule {
    /// `every_s <= 0` takes no still; `max_stills` 0 sets no cap.
    #[must_use]
    pub fn new(every_s: f64, max_stills: u32) -> Self {
        Self {
            every_s,
            max_stills,
            next_mark_s: 0.0,
            count: 0,
            any_frame: false,
        }
    }

    /// As [`StillSchedule::new`], for a video with no detector: any shown frame qualifies.
    #[must_use]
    pub fn at_any_frame(every_s: f64, max_stills: u32) -> Self {
        Self {
            any_frame: true,
            ..Self::new(every_s, max_stills)
        }
    }

    /// Whether a still is due on a frame at `t_s`.
    #[must_use]
    pub fn due(&self, t_s: f64, inferred: bool) -> bool {
        if !(inferred || self.any_frame) || self.every_s <= 0.0 {
            return false;
        }
        if self.max_stills != 0 && self.count >= self.max_stills {
            return false;
        }
        t_s >= self.next_mark_s
    }

    /// The still due at `t_s` was encoded (it counts against `max_stills`).
    pub fn taken(&mut self, t_s: f64) {
        self.count += 1;
        self.advance(t_s);
    }

    /// The still due at `t_s` was skipped (it does not); the next waits for the next mark.
    pub fn skipped(&mut self, t_s: f64) {
        self.advance(t_s);
    }

    fn advance(&mut self, t_s: f64) {
        // Marks sit on multiples of `every_s` from media time 0, so a resumed request keeps the
        // marks of the run it continues.
        self.next_mark_s = ((t_s / self.every_s).floor() + 1.0) * self.every_s;
    }
}

/// Which detector made a box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The object detector.
    Objects,
    /// The face detector.
    Faces,
}

/// One box of a frame, in displayed-frame pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectObs {
    /// The tracker's target id; `None` for a box with no track.
    pub target_id: Option<u64>,
    /// A face of face path P: its person's target id.
    pub parent_target_id: Option<u64>,
    /// Which detector made it.
    pub source: Source,
    /// Class index into the object detector's labels (unused for faces).
    pub class_id: i32,
    /// Left edge.
    pub left: f32,
    /// Top edge.
    pub top: f32,
    /// Width.
    pub width: f32,
    /// Height.
    pub height: f32,
    /// The detector's confidence.
    pub confidence: f32,
}

/// One frame at the end of the analysis.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrameObs {
    /// Presentation time in seconds.
    pub t_s: f64,
    /// The displayed frame.
    pub size: FrameSize,
    /// The detectors ran on this frame (not a frame the tracker only carried over).
    pub inferred: bool,
    /// Its boxes.
    pub objects: Vec<ObjectObs>,
    /// Target ids the tracker ended at this frame.
    pub terminated: Vec<u64>,
    /// The appearance feature each reported target took at this frame, by target id (a profile
    /// group with an encoder and `outputReidTensor`).
    pub features: Vec<(u64, Feature)>,
    /// The summary of the gallery of each target in `terminated` that had one: the track vector.
    pub ended_appearance: Vec<(u64, Feature)>,
    /// The vector the crop encoder made of each target this frame (a group whose track vector is
    /// not its gallery's).
    pub track_vectors: Vec<(u64, Feature)>,
    /// Decoder errors reported since the previous frame.
    pub decode_errors: u32,
}

/// What the still step did for a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StillOutcome {
    /// No still was asked for.
    None,
    /// A JPEG came back.
    Encoded,
    /// A still was due and could not be made (the encoder failed or the JPEG was too large).
    Skipped,
}

/// Quality of a detection as a track's best box: larger, further from the frame edges and more
/// confident is better; a box touching an edge scores 0 (an object cut by the frame is a poor
/// picture of it). `-1` for a box with no area.
#[must_use]
pub fn best_box_score(
    left: f32,
    top: f32,
    width: f32,
    height: f32,
    confidence: f32,
    frame: FrameSize,
) -> f32 {
    if width <= 0.0 || height <= 0.0 || frame.width == 0 || frame.height == 0 {
        return -1.0;
    }
    let (fw, fh) = (frame.width as f32, frame.height as f32);
    // Area, square-root compressed and capped at a quarter of the frame, so a box four times
    // larger counts twice, and one huge box does not win every track.
    let area = (width * height) / (fw * fh);
    let area_term = (area.min(0.25) / 0.25).sqrt();
    // Edge distance: 0 at an edge, 1 from 2 percent of the frame inwards.
    let margin = (left / fw)
        .min(top / fh)
        .min((fw - (left + width)) / fw)
        .min((fh - (top + height)) / fh);
    let edge_term = (margin / 0.02).clamp(0.0, 1.0);
    let conf_term = confidence.clamp(0.0, 1.0);
    area_term * edge_term * (0.5 + 0.5 * conf_term)
}

#[derive(Debug, Clone)]
struct Track {
    no: u32,
    class_name: String,
    start_s: f64,
    end_s: f64,
    n_frames: u32,
    best_score: f32,
    best_t_s: f64,
    best_box: ProtoBox,
    best_confidence: f32,
    /// How the track gets its vector, `None` for a class that has none.
    rule: Option<VectorRule>,
    /// The latest vector: the tracker's feature of a gallery track, the crop encoder's of any other.
    appearance: Option<Feature>,
}

impl Track {
    fn summary(&self, vector: Option<Feature>) -> TrackEnded {
        let mut ended = TrackEnded {
            track_no: self.no,
            class_name: self.class_name.clone(),
            start_s: self.start_s,
            end_s: self.end_s,
            n_frames: self.n_frames,
            ..TrackEnded::default()
        };
        if self.best_score >= 0.0 {
            ended.best_t_s = self.best_t_s;
            ended.best_box = Some(self.best_box);
            ended.score = self.best_confidence;
        }
        if let (Some(vector), Some(rule)) = (vector, &self.rule) {
            ended.appearance = vector.as_slice().to_vec();
            ended.appearance_model.clone_from(&rule.model);
        }
        ended
    }
}

/// One sighting of a tracked object.
struct Sighting<'a> {
    target_id: u64,
    class_name: &'a str,
    t_s: f64,
    obs: &'a ObjectObs,
    /// A detection of an inferred frame, not a box the tracker carried.
    detected: bool,
    frame: FrameSize,
}

/// One request's tracks: one [`TrackEnded`] per tracker target, however many frames saw it.
///
/// The tracker's 64-bit target id never leaves the engine: a request numbers its tracks from 1 in
/// order of first sight. A track ends when the tracker lists it as terminated, at the end of the
/// stream, or, as a safety net ([`ExpiryNet`]), when it has not been seen for the expiry's detector frames.
#[derive(Debug)]
pub struct TrackBook {
    net: ExpiryNet,
    next_track_no: u32,
    live: BTreeMap<u64, Track>,
    /// The latest track number of every target seen.
    numbers: BTreeMap<u64, u32>,
    /// How each class's tracks get their vector.
    rules: TrackVectors,
}

impl TrackBook {
    /// # Errors
    ///
    /// [`LifecycleError`] when the expiry does not exceed the tracker's shadow age.
    pub fn new(expiry_frames: u32, max_shadow_tracking_age: u32) -> Result<Self, LifecycleError> {
        Ok(Self {
            net: ExpiryNet::new(expiry_frames, max_shadow_tracking_age)?,
            next_track_no: 1,
            live: BTreeMap::new(),
            numbers: BTreeMap::new(),
            rules: TrackVectors::default(),
        })
    }

    /// Keeps the latest feature of a live target of a gallery track; the feature of any other track
    /// is only its tracker's and never its vector.
    fn observe_feature(&mut self, target_id: u64, feature: &Feature) {
        self.keep(target_id, feature, VectorSource::Gallery);
    }

    /// Keeps the latest crop-encoder vector of a live target of a crop-encoder track.
    fn observe_vector(&mut self, target_id: u64, vector: &Feature) {
        self.keep(target_id, vector, VectorSource::CropEncoder);
    }

    fn keep(&mut self, target_id: u64, feature: &Feature, source: VectorSource) {
        if let Some(track) = self.live.get_mut(&target_id)
            && track
                .rule
                .as_ref()
                .is_some_and(|rule| rule.source == source)
        {
            track.appearance = Some(feature.clone());
        }
    }

    /// The track ends: its summary with its appearance vector, the tracker's gallery summary of a
    /// gallery track (else its latest feature) or the latest crop-encoder vector of any other.
    fn close_track(track: Track, summary: Option<Feature>) -> TrackEnded {
        let vector = match track.rule.as_ref().map(|rule| rule.source) {
            Some(VectorSource::Gallery) => summary.or_else(|| track.appearance.clone()),
            Some(VectorSource::CropEncoder) => track.appearance.clone(),
            None => None,
        };
        track.summary(vector)
    }

    fn observe(&mut self, s: &Sighting<'_>, frame_no: u64) -> u32 {
        self.net.observe(s.target_id, frame_no);
        let next = &mut self.next_track_no;
        let numbers = &mut self.numbers;
        let rules = &self.rules;
        let track = self.live.entry(s.target_id).or_insert_with(|| {
            // Each track number ends once: a target the safety net ended that shows again (which
            // the expiry rule makes the tracker's own mistake) starts a new track.
            let no = *next;
            *next += 1;
            numbers.insert(s.target_id, no);
            Track {
                no,
                class_name: s.class_name.to_owned(),
                start_s: s.t_s,
                end_s: s.t_s,
                n_frames: 0,
                best_score: -1.0,
                best_t_s: 0.0,
                best_box: ProtoBox::default(),
                best_confidence: 0.0,
                rule: rules.of(s.class_name).cloned(),
                appearance: None,
            }
        });
        track.end_s = s.t_s;
        track.n_frames += 1;
        if s.detected {
            let o = s.obs;
            let score = best_box_score(o.left, o.top, o.width, o.height, o.confidence, s.frame);
            if score > track.best_score {
                track.best_score = score;
                track.best_t_s = s.t_s;
                track.best_box = normalise_box(o.left, o.top, o.width, o.height, s.frame);
                track.best_confidence = o.confidence;
            }
        }
        track.no
    }

    fn track_no_of(&self, target_id: u64) -> Option<u32> {
        self.numbers.get(&target_id).copied()
    }

    /// Ends the target if it is live; `None` when it is not (never seen, or already ended).
    fn end(&mut self, target_id: u64, summary: Option<Feature>) -> Option<TrackEnded> {
        self.net.end(target_id);
        let track = self.live.remove(&target_id)?;
        Some(Self::close_track(track, summary))
    }

    fn reap(&mut self, frame_no: u64) -> Vec<TrackEnded> {
        let stale = self.net.reap(frame_no);
        self.collect(stale)
    }

    fn end_all(&mut self) -> Vec<TrackEnded> {
        let all = self.net.end_all();
        self.collect(all)
    }

    fn collect(&mut self, ids: Vec<u64>) -> Vec<TrackEnded> {
        let tracks: Vec<Track> = ids
            .into_iter()
            .filter_map(|id| self.live.remove(&id))
            .collect();
        let mut out: Vec<TrackEnded> = tracks
            .into_iter()
            .map(|track| Self::close_track(track, None))
            .collect();
        out.sort_by_key(|t| t.track_no);
        out
    }

    /// Live tracks.
    #[must_use]
    pub fn live(&self) -> usize {
        self.live.len()
    }
}

/// What the window builder hands on.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// A still with its boxes.
    Still(Still),
    /// A window's end.
    WindowEnd(WindowEnd),
}

/// The still of `frame` with its boxes.
fn still_of(frame: &FrameObs, jpeg: Vec<u8>, kept: &[(&ObjectObs, String, u32)]) -> Still {
    let mut s = Still {
        t_s: frame.t_s,
        jpeg,
        width: frame.size.width,
        height: frame.size.height,
        ..Still::default()
    };
    for (o, class_name, track_no) in kept {
        let b = TrackedBox {
            track_no: *track_no,
            class_name: class_name.clone(),
            r#box: Some(normalise_box(o.left, o.top, o.width, o.height, frame.size)),
            score: o.confidence.clamp(0.0, 1.0),
        };
        match o.source {
            Source::Faces => s.faces.push(b),
            Source::Objects => s.objects.push(b),
        }
    }
    s
}

#[derive(Debug, Default)]
struct Window {
    no: u32,
    start_s: f64,
    end_s: f64,
    counters: WindowCounters,
    tracks: Vec<TrackEnded>,
}

/// One request's frames in, its events out: stills, window ends and the final window.
#[derive(Debug)]
pub struct WindowBuilder {
    labels: Vec<String>,
    /// Class names asked for; empty means every class.
    classes: Vec<String>,
    want_faces: bool,
    tracks: TrackBook,
    decoder: String,
    window: Option<Window>,
    next_window_no: u32,
    frame_no: u64,
    detector_frames: u64,
    last_t_s: f64,
    closed: bool,
    /// See [`WindowBuilder::report_at_once`].
    at_once: bool,
}

impl WindowBuilder {
    /// `labels` are the object detector's class names in index order; `max_shadow_tracking_age`
    /// is the tracker's, counted in the frames this builder counts (frames any detector ran on),
    /// which the track expiry must exceed. The expiry is [`TRACK_EXPIRY_FRAMES`], or one frame
    /// more than the shadow age where that is longer (a detector that runs less often than
    /// another holds its targets for more of the counted frames).
    ///
    /// # Errors
    ///
    /// [`LifecycleError`] when the expiry does not exceed the shadow age.
    pub fn new(
        request: &AnalyseRequest,
        labels: Vec<String>,
        max_shadow_tracking_age: u32,
    ) -> Result<Self, LifecycleError> {
        Self::with_expiry(
            request,
            labels,
            max_shadow_tracking_age,
            TRACK_EXPIRY_FRAMES.max(max_shadow_tracking_age.saturating_add(1)),
        )
    }

    /// As [`WindowBuilder::new`] with an explicit track expiry.
    ///
    /// # Errors
    ///
    /// [`LifecycleError`] when the expiry does not exceed the shadow age.
    pub fn with_expiry(
        request: &AnalyseRequest,
        labels: Vec<String>,
        max_shadow_tracking_age: u32,
        expiry_frames: u32,
    ) -> Result<Self, LifecycleError> {
        Ok(Self {
            labels,
            classes: request.classes.clone(),
            want_faces: request.want_faces,
            tracks: TrackBook::new(expiry_frames, max_shadow_tracking_age)?,
            decoder: String::new(),
            window: None,
            next_window_no: 1,
            frame_no: 0,
            detector_frames: 0,
            last_t_s: 0.0,
            closed: false,
            at_once: false,
        })
    }

    /// A window ends as soon as a track of it does, so nobody waits a minute to hear of it, and a frame
    /// whose still could not be made comes as a still with no picture.
    pub fn report_at_once(&mut self) {
        self.at_once = true;
    }

    /// Says which classes' tracks have an appearance vector and where it comes from; the
    /// [`TrackEnded`] of a track of any other class carries none.
    pub fn set_track_vectors(&mut self, rules: TrackVectors) {
        self.tracks.rules = rules;
    }

    /// The decoder's name, reported in every window's counters.
    pub fn set_decoder(&mut self, decoder: &str) {
        decoder.clone_into(&mut self.decoder);
    }

    /// Frames seen so far.
    #[must_use]
    pub fn frames_seen(&self) -> u64 {
        self.frame_no
    }

    /// True once the last window or a refusal ended the request.
    #[must_use]
    pub fn closed(&self) -> bool {
        self.closed
    }

    /// The class name of a wanted box, `None` for one the request does not want.
    fn wanted(&self, o: &ObjectObs) -> Option<String> {
        match o.source {
            Source::Faces => self.want_faces.then(|| FACE_CLASS.to_owned()),
            Source::Objects => {
                let name = usize::try_from(o.class_id)
                    .ok()
                    .and_then(|i| self.labels.get(i))?;
                (self.classes.is_empty() || self.classes.contains(name)).then(|| name.clone())
            }
        }
    }

    /// Takes the next frame of the request. `jpeg` is the encoded still when `still` is
    /// [`StillOutcome::Encoded`]. Returns the events the frame made, in stream order.
    pub fn add_frame(
        &mut self,
        frame: &FrameObs,
        still: StillOutcome,
        jpeg: Vec<u8>,
    ) -> Vec<Event> {
        let mut events = Vec::new();
        if self.closed {
            return events;
        }
        self.frame_no += 1;
        // The safety net counts detector frames, the unit of the tracker's shadow age.
        self.detector_frames += u64::from(frame.inferred);
        self.last_t_s = frame.t_s;
        if self
            .window
            .as_ref()
            .is_some_and(|w| frame.t_s - w.start_s >= WINDOW_MAX_S)
        {
            events.push(self.close_window(false));
        }
        let window = self.window.get_or_insert_with(|| {
            let no = self.next_window_no;
            self.next_window_no += 1;
            Window {
                no,
                start_s: frame.t_s,
                end_s: frame.t_s,
                ..Window::default()
            }
        });
        window.end_s = frame.t_s;
        let c = &mut window.counters;
        c.frames_decoded += 1;
        c.frames_inferred += u64::from(frame.inferred);
        c.decode_errors += u64::from(frame.decode_errors);

        // Tracked boxes first, so a face of face path P finds its person's number whatever the
        // order of the object list.
        let mut kept: Vec<(&ObjectObs, String, u32)> = Vec::with_capacity(frame.objects.len());
        for o in &frame.objects {
            let Some(class_name) = self.wanted(o) else {
                continue;
            };
            let track_no = o.target_id.map_or(0, |target_id| {
                let sighting = Sighting {
                    target_id,
                    class_name: &class_name,
                    t_s: frame.t_s,
                    obs: o,
                    detected: frame.inferred && o.confidence > 0.0,
                    frame: frame.size,
                };
                self.tracks.observe(&sighting, self.detector_frames)
            });
            kept.push((o, class_name, track_no));
        }
        for (o, _, track_no) in &mut kept {
            if *track_no == 0
                && let Some(parent) = o.parent_target_id
            {
                *track_no = self.tracks.track_no_of(parent).unwrap_or(0);
            }
        }

        // The window is open: `get_or_insert_with` above made it.
        if let Some(window) = self.window.as_mut() {
            for (id, feature) in &frame.features {
                self.tracks.observe_feature(*id, feature);
            }
            for (id, vector) in &frame.track_vectors {
                self.tracks.observe_vector(*id, vector);
            }
            for id in &frame.terminated {
                let summary = frame
                    .ended_appearance
                    .iter()
                    .find(|(target, _)| target == id)
                    .map(|(_, feature)| feature.clone());
                if let Some(ended) = self.tracks.end(*id, summary) {
                    window.tracks.push(ended);
                }
            }
            window.tracks.extend(self.tracks.reap(self.detector_frames));
        }
        self.finish_still(frame, still, jpeg, &kept, &mut events);
        let ended = |window: &Window| !window.tracks.is_empty();
        if self.at_once && self.window.as_ref().is_some_and(ended) {
            events.push(self.close_window(false));
        }
        events
    }

    fn finish_still(
        &mut self,
        frame: &FrameObs,
        still: StillOutcome,
        jpeg: Vec<u8>,
        kept: &[(&ObjectObs, String, u32)],
        events: &mut Vec<Event>,
    ) {
        match still {
            StillOutcome::None => {}
            StillOutcome::Skipped => {
                if let Some(w) = self.window.as_mut() {
                    w.counters.stills_skipped += 1;
                }
                if self.at_once {
                    events.push(Event::Still(still_of(frame, Vec::new(), kept)));
                }
            }
            StillOutcome::Encoded => {
                let s = still_of(frame, jpeg, kept);
                let stills = self.window.as_mut().map_or(0, |w| {
                    w.counters.stills += 1;
                    w.counters.stills
                });
                events.push(Event::Still(s));
                if stills >= WINDOW_MAX_STILLS {
                    events.push(self.close_window(false));
                }
            }
        }
    }

    fn close_window(&mut self, done: bool) -> Event {
        let mut w = self.window.take().unwrap_or_default();
        w.counters.decoder.clone_from(&self.decoder);
        if done {
            self.closed = true;
        }
        Event::WindowEnd(WindowEnd {
            window_no: w.no,
            start_s: w.start_s,
            end_s: w.end_s,
            tracks: w.tracks,
            counters: Some(w.counters),
            done,
        })
    }

    /// End of stream: ends every live track in the last window and returns it with `done`.
    /// `None`, sending nothing, when no frame was seen (the caller refuses the video instead).
    pub fn finish(&mut self) -> Option<Event> {
        if self.closed {
            return None;
        }
        if self.frame_no == 0 {
            return None;
        }
        let at = self.last_t_s;
        let window = self.window.get_or_insert_with(|| {
            let no = self.next_window_no;
            self.next_window_no += 1;
            Window {
                no,
                start_s: at,
                end_s: at,
                ..Window::default()
            }
        });
        window.tracks.extend(self.tracks.end_all());
        Some(self.close_window(true))
    }

    /// A refusal ends the request; nothing follows it.
    pub fn refuse(&mut self) {
        self.closed = true;
        self.window = None;
    }
}

#[cfg(test)]
mod tests;

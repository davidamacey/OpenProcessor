//! A clip in the video service of this process: its facts from the container, the frames the call picks,
//! one run of the service over them, and the run's events as the call tells them.

use std::collections::VecDeque;
use std::io::ErrorKind;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll, ready};
use std::time::Duration;

use bytes::{BufMut, Bytes, BytesMut};
use gpu_frame::TurnClass;
use gpu_video::facts::{ClipFacts, Orientation};
use gpu_video::{Refusal as VideoRefusal, VideoError};
use op_vision_proto::reason::Reason;
use op_vision_server::refusal::Refusal;
use tokio::sync::Semaphore;
use tokio_stream::Stream;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Code, Status};

use super::frames::{Picked, pick};
use super::tracks::{Boxes, micros};
use super::{ClipAsk, ClipEnd, ClipEvent, ClipEvents, ClipFile, ClipFrame, Clips, MAX_MEDIA};
use crate::video::clip::{ClipFrames, ClipRun};
use crate::video::proto::analyse_event::Event;
use crate::video::proto::{AnalyseEvent, AnalyseRequest, Priority, RefusalCode, Still, WindowEnd};
use crate::video::service::{CARD_BUSY, Item, TASKS_VERSION, VideoService};
use crate::video::settings::DRAIN;
use crate::video::wiring::Serving;

/// How long a run waits for a call that does not take its events: the caller stopped reading.
pub(super) const SERVING_IDLE: Duration = Duration::from_secs(60);
/// The events of a run in flight to its call.
const SERVING_QUEUE: usize = 4;
/// The hint of a clip the card had no memory for.
const MEMORY_RETRY: Duration = Duration::from_secs(5);
/// The rate of stills of a request, which a run of picked frames does not go by.
const NO_RATE: f64 = 1.0;

/// The containers read at once: what one says of its frames is held in memory before the clip has a slot.
const READS: usize = 4;

/// The clips of the task layer in the video service of this process.
pub struct VideoClips {
    service: VideoService,
    reads: Arc<Semaphore>,
    /// Numbers the runs: the service knows a video by its reference, and a clip has none.
    runs: AtomicU64,
}

impl VideoClips {
    /// The clips in `service`, whose media root is the scratch folder.
    #[must_use]
    pub fn new(service: VideoService) -> Self {
        Self {
            service,
            reads: Arc::new(Semaphore::new(READS)),
            runs: AtomicU64::new(0),
        }
    }

    /// How the service of the clips takes them: from the scratch folder `root`, for a caller that reads,
    /// each with the detector its call names.
    #[must_use]
    pub fn serving(root: String) -> Serving {
        Serving {
            media_roots: vec![root],
            idle: SERVING_IDLE,
            queue: SERVING_QUEUE,
            default_models: false,
            slots: None,
        }
    }

    /// The facts of the clip in `file`, read off the async workers. A read cannot be stopped: one whose
    /// caller left keeps its place among the [`READS`], and the file, until it ends.
    async fn facts(&self, file: ClipFile) -> Result<(ClipFacts, Orientation), Refusal> {
        let failed = |why: String| {
            tracing::error!("a clip's container could not be read: {why}");
            Refusal::new(Reason::EngineFault)
        };
        let place = Arc::clone(&self.reads).acquire_owned().await;
        let place = place.map_err(|e| failed(e.to_string()))?;
        let service = self.service.clone();
        let read = tokio::task::spawn_blocking(move || {
            let facts = service.clip_facts(&file);
            drop((file, place));
            facts
        });
        let facts = read.await.map_err(|e| failed(e.to_string()))?;
        let facts = facts.map_err(|e| unreadable(&e))?;
        if facts.frames.is_empty() {
            return Err(Refusal::new(Reason::VideoUnreadable));
        }
        if facts.end_us > i64::try_from(MAX_MEDIA.as_micros()).unwrap_or(i64::MAX) {
            let most = MAX_MEDIA.as_secs().to_string();
            return Err(Refusal::new(Reason::ClipTooLarge).fact("limit_seconds", most));
        }
        // an angle between the quarters: no box of such a picture would be right
        let turned = facts.orientation;
        let turned = turned.ok_or_else(|| Refusal::new(Reason::VideoUnreadable))?;
        Ok((facts, turned))
    }

    fn request(
        &self,
        path: &Path,
        ask: &ClipAsk,
        turned: Orientation,
        (facts, frames): (&ClipFacts, &ClipFrames),
    ) -> Result<AnalyseRequest, Refusal> {
        let path = path.to_str().ok_or_else(|| {
            tracing::error!("the scratch folder of the clips has no name in UTF-8");
            Refusal::new(Reason::EngineFault)
        })?;
        let run = self.runs.fetch_add(1, Ordering::Relaxed);
        let objects = ask.objects.as_ref();
        let duration_s = facts.end_us as f64 / 1e6;
        Ok(AnalyseRequest {
            video_ref: format!("clip-{run}"),
            path: path.to_owned(),
            start_s: frames.start_s(),
            rotation_deg: turned.rotation_deg,
            duration_s,
            frame_rate: facts.frames.len() as f64 / duration_s,
            sample_every_s: NO_RATE,
            max_stills: 0,
            classes: objects.map_or_else(Vec::new, |objects| objects.classes.clone()),
            want_faces: false, // the faces of a frame come from the photo path
            priority: match ask.turn.class {
                TurnClass::Live | TurnClass::Interactive => Priority::Fresh,
                TurnClass::Bulk | TurnClass::Backfill => Priority::Backlog,
            }
            .into(),
            solo: false,
            run_objects: objects.is_some(),
            object_model: objects.map_or_else(String::new, |objects| objects.model.clone()),
            tasks_version: TASKS_VERSION,
            crop_encoder: objects
                .and_then(|objects| objects.encoder.clone())
                .unwrap_or_default(),
        })
    }
}

#[tonic::async_trait]
impl Clips for VideoClips {
    async fn run(&self, clip: ClipFile, ask: ClipAsk) -> Result<ClipEvents, Refusal> {
        let (facts, turned) = self.facts(Arc::clone(&clip)).await?;
        let follow = ask.objects.as_ref().is_some_and(|objects| objects.follow);
        let picked = pick(&facts, &ask.sampling, ask.most, follow);
        let Some(frames) = &picked.frames else {
            let end = ClipEvent::End(ending(&facts, &picked));
            return Ok(Box::pin(tokio_stream::once(Ok(end))));
        };
        let request = self.request((*clip).as_ref(), &ask, turned, (&facts, frames))?;
        let run = ClipRun {
            frames: Arc::new(frames.clone()),
            turn: ask.turn,
            client: ask.client,
            file: clip,
        };
        let events = self.service.run(request, Some(run)).await;
        let vectors = ask.objects.is_some_and(|objects| objects.encoder.is_some());
        Ok(Box::pin(Told {
            events: events.map_err(|status| refused(&status))?,
            ready: VecDeque::new(),
            boxes: Boxes {
                mirrored: turned.mirrored,
            },
            follow,
            vectors,
            last_us: frames.last_us,
            facts,
            picked,
            decoded: 0,
            over: false,
        }))
    }

    fn places(&self) -> usize {
        self.service.slots().clip_places()
    }

    async fn finished(&self) {
        self.service.drain(DRAIN).await;
    }
}

/// What the end of the clip says before a frame is decoded.
fn ending(facts: &ClipFacts, picked: &Picked) -> ClipEnd {
    ClipEnd {
        decoded: 0,
        next: picked.next,
        cut_us: picked.cut_us,
        end_us: facts.end_us,
    }
}

/// The refusal of a file the container reader or the decoder could not take. The words of the error
/// name the scratch file and nothing of the caller; they stay in the log.
fn unreadable(error: &VideoError) -> Refusal {
    let reason = match error.refusal() {
        Some(VideoRefusal::Codec) => Reason::VideoCodec,
        Some(_) => Reason::VideoUnreadable,
        // the file ends inside something it needs to be opened
        None if matches!(error, VideoError::Io { source, .. } if source.kind() == ErrorKind::UnexpectedEof) => {
            Reason::VideoUnreadable
        }
        None => {
            tracing::error!("a clip could not be read: {error}");
            Reason::EngineFault
        }
    };
    Refusal::new(reason)
}

/// The refusal of a run the video service did not start or did not end.
fn refused(status: &Status) -> Refusal {
    match status.code() {
        Code::ResourceExhausted => Refusal::new(Reason::QueueFull),
        Code::Unavailable if status.message().starts_with(CARD_BUSY) => {
            Refusal::new(Reason::MemoryBudget).retry_after(MEMORY_RETRY)
        }
        // a model that left between the call's own look and the run
        Code::Unavailable => Refusal::new(Reason::EngineNotReady),
        Code::FailedPrecondition | Code::InvalidArgument => unfit(status.message()),
        Code::DeadlineExceeded => Refusal::new(Reason::Deadline).fact("stage", "reading"),
        code => {
            tracing::error!("a clip's run ended with {code:?}");
            Refusal::new(Reason::EngineFault)
        }
    }
}

/// The refusal of a run whose models do not serve it, by the word its text begins with. Only a model that is
/// not loaded can be by the next call: the others need the operator, and a caller that sent its clip again
/// would be refused again.
fn unfit(why: &str) -> Refusal {
    let of_detector = |reason| Refusal::new(reason).field("detect.model");
    match why.split(':').next().unwrap_or_default() {
        "model_not_loaded" => Refusal::new(Reason::EngineNotReady),
        "object_model_not_detect" => of_detector(Reason::ModelUnknown),
        "object_model_unreadable" => of_detector(Reason::ModelNotInstalled),
        "crop_encoder_unreadable" => Refusal::new(Reason::ModelNotInstalled).field("track_space"),
        "too_many_detectors" | "tracker_profile_refused" => {
            tracing::error!("a clip's detector cannot run: {why}");
            of_detector(Reason::TaskDisabled)
        }
        _ => {
            tracing::error!("a clip's run was refused: {why}");
            Refusal::new(Reason::EngineFault)
        }
    }
}

/// The events of a run as the call tells them.
struct Told {
    events: ReceiverStream<Item>,
    ready: VecDeque<ClipEvent>,
    boxes: Boxes,
    follow: bool,
    vectors: bool,
    /// The last frame the run looks at.
    last_us: i64,
    facts: ClipFacts,
    picked: Picked,
    decoded: u64,
    over: bool,
}

impl Told {
    /// Takes one event of the run.
    fn take(&mut self, event: AnalyseEvent) -> Result<(), Refusal> {
        match event.event {
            Some(Event::Still(still)) => {
                let frame = self.frame(still);
                self.ready.push_back(ClipEvent::Frame(frame));
            }
            Some(Event::WindowEnd(window)) => self.window(window),
            Some(Event::Refusal(refusal)) => {
                let reason = match refusal.code() {
                    RefusalCode::VideoCodec | RefusalCode::VideoTooLarge => Reason::VideoCodec,
                    RefusalCode::VideoTooLong => Reason::ClipTooLarge,
                    _ => Reason::VideoUnreadable,
                };
                return Err(Refusal::new(reason));
            }
            None => {}
        }
        Ok(())
    }

    fn frame(&self, still: Still) -> ClipFrame {
        let picture = (!still.jpeg.is_empty()).then(|| {
            if self.boxes.mirrored {
                mirrored(&still.jpeg)
            } else {
                Bytes::from(still.jpeg)
            }
        });
        ClipFrame {
            at_us: micros(still.t_s),
            size: (still.width, still.height),
            picture,
            objects: self.boxes.objects(still.objects, self.follow),
        }
    }

    fn window(&mut self, window: WindowEnd) {
        if self.follow {
            let ended = window.tracks.into_iter();
            let (boxes, vectors) = (self.boxes, self.vectors);
            self.ready
                .extend(ended.map(|track| ClipEvent::Track(boxes.track(track, vectors))));
        }
        self.decoded += window
            .counters
            .map_or(0, |counters| counters.frames_decoded);
        if window.done {
            let mut end = ending(&self.facts, &self.picked);
            end.decoded = self.decoded;
            // the decoder gave up before the last frame it was fed for: what is missing starts there
            let shown = micros(window.end_s);
            if shown < self.last_us {
                let after = self.facts.frames.iter().copied().filter(|&at| at > shown);
                end.cut_us = after.min();
                end.next = None;
            }
            self.ready.push_back(ClipEvent::End(end));
            self.over = true;
        }
    }
}

impl Stream for Told {
    type Item = Result<ClipEvent, Refusal>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(event) = this.ready.pop_front() {
                return Poll::Ready(Some(Ok(event)));
            }
            if this.over {
                return Poll::Ready(None);
            }
            let taken = match ready!(Pin::new(&mut this.events).poll_next(cx)) {
                Some(Ok(event)) => this.take(event),
                Some(Err(status)) => Err(refused(&status)),
                None => {
                    tracing::error!("a clip's run ended without its last window");
                    Err(Refusal::new(Reason::EngineFault))
                }
            };
            if let Err(refusal) = taken {
                this.over = true;
                return Poll::Ready(Some(Err(refusal)));
            }
        }
    }
}

/// A baseline JPEG that says it is stored with left and right swapped (EXIF orientation 2), so that
/// whoever decodes it swaps them back: the decoder of the video turns pictures by quarters alone.
fn mirrored(jpeg: &[u8]) -> Bytes {
    /// APP1 with one directory of one entry: tag 0x0112, a SHORT, one of them, 2.
    const EXIF: [u8; 36] = [
        0xFF, 0xE1, 0, 34, b'E', b'x', b'i', b'f', 0, 0, b'M', b'M', 0, 42, 0, 0, 0, 8, 0, 1, 0x01,
        0x12, 0, 3, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0,
    ];
    let (start, rest) = jpeg.split_at(jpeg.len().min(2));
    let mut out = BytesMut::with_capacity(jpeg.len() + EXIF.len());
    out.put_slice(start);
    out.put_slice(&EXIF);
    out.put_slice(rest);
    out.freeze()
}

#[cfg(test)]
mod tests;

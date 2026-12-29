//! `AnalyzeVideo`. The `start` is read before the response is returned, so a refusal of it is a
//! trailers-only response. The clip is checked chunk by chunk and by its SHA-256, and no event is
//! sent before the whole of it has arrived. The call has its own clock: the library's timer does
//! not cover a streamed body.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::analyze_video_request::Part;
use op_vision_proto::v1beta1::analyze_video_response::Event;
use op_vision_proto::v1beta1::video_start::Source;
use op_vision_proto::v1beta1::{
    AnalyzeVideoRequest, AnalyzeVideoResponse, ClipUpload, CutShort, DetectResult, FrameResult,
    Task, TaskOutcome, TaskState, TrackEnded, TrackedDetection, VideoDone, VideoStart,
};
use sha2::{Digest, Sha256};
use tokio::sync::OwnedSemaphorePermit;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Code, Request, Response, Status, Streaming};

use crate::errors::{Refusal, out_of_time, refuse};
use crate::models::{IMAGE, image_space};
use crate::sampling::{Media, Picked, pick};
use crate::source::{Seed, held, seed_of};
use crate::steer::Steer;
use crate::{State, analyze, answers, auth, bounds, clock, validate};

/// Events waiting for a slow reader before the fake stops producing.
const EVENT_QUEUE: usize = 4;

/// Why a stream ended before its last event.
enum Stop {
    /// The call is refused.
    Refused(Status),
    /// The caller stopped sending; the status is for a caller that still reads.
    Abandoned(Option<Status>),
}

impl Stop {
    fn refused(reason: Reason) -> Self {
        Self::Refused(refuse(reason))
    }
}

/// The clip the events are made from.
#[derive(Clone, Copy)]
struct Clip {
    seed: Seed,
    size: u64,
    steer: Steer,
}

impl Clip {
    fn media(&self) -> Media {
        Media::of(self.size, self.steer.cut)
    }
}

/// What `start` named.
enum Named {
    Held(Clip),
    Upload(ClipUpload),
}

type Parts = Streaming<AnalyzeVideoRequest>;

/// What the events are made with. The request stream is not part of it: it is not `Sync`, and the
/// future of the call holds this across its awaits.
struct Job {
    state: Arc<State>,
    start: VideoStart,
    events: mpsc::Sender<Result<AnalyzeVideoResponse, Status>>,
}

pub(crate) async fn analyze_video(
    state: &Arc<State>,
    request: Request<Streaming<AnalyzeVideoRequest>>,
) -> Result<Response<ReceiverStream<Result<AnalyzeVideoResponse, Status>>>, Status> {
    let client = auth::caller_of(&request)?;
    let slot = auth::take_slot(state, &client)?;
    let deadline = Instant::now() + clock::budget(request.metadata(), &state.limits);
    let mut parts = request.into_inner();
    let first = tokio::time::timeout_at(deadline, parts.message())
        .await
        .map_err(|_| out_of_time())??;
    let Some(Part::Start(start)) = first.and_then(|message| message.part) else {
        return Err(refuse(Reason::RequestMalformed));
    };
    bounds::check(&start, state)?;
    validate::video_start(&start, state)?;
    let named = match &start.source {
        Some(Source::Key(key)) => {
            let size = held(key, &client, state).map_err(refuse)?;
            Named::Held(Clip {
                seed: seed_of(format!("key:{}", key.key).as_bytes()),
                size: u64::try_from(size).unwrap_or(0),
                steer: Steer::default(),
            })
        }
        Some(Source::Upload(upload)) => Named::Upload(upload.clone()),
        None => return Err(refuse(Reason::RequestMalformed)),
    };
    let (events, receiver) = mpsc::channel(EVENT_QUEUE);
    let job = Job {
        state: Arc::clone(state),
        start,
        events,
    };
    tokio::spawn(run(job, named, parts, slot, deadline));
    Ok(Response::new(ReceiverStream::new(receiver)))
}

/// Runs one call to its end, its deadline or its caller's leaving, holding the caller's place in
/// flight until then.
async fn run(
    job: Job,
    named: Named,
    mut parts: Parts,
    slot: OwnedSemaphorePermit,
    deadline: Instant,
) {
    let clocked = !planted!(job.state, StreamDeadlineNotKept);
    let abandoned = tokio::select! {
        () = job.events.closed() => true,
        () = tokio::time::sleep_until(deadline), if clocked => {
            // A caller that left is no error here.
            let _ = job.events.send(Err(out_of_time())).await;
            false
        }
        end = job.answer(named, &mut parts) => {
            let (status, abandoned) = match end {
                Ok(()) => (None, false),
                Err(Stop::Refused(status)) => (Some(status), false),
                Err(Stop::Abandoned(status)) => (status, true),
            };
            if let Some(status) = status {
                let _ = job.events.send(Err(status)).await;
            }
            abandoned
        }
    };
    if abandoned && planted!(job.state, SlotKeptOnCancel) {
        slot.forget();
    }
}

async fn next_part(parts: &mut Parts) -> Result<Part, Stop> {
    match parts.message().await {
        Ok(Some(message)) => message
            .part
            .ok_or_else(|| Stop::refused(Reason::RequestMalformed)),
        Ok(None) => Err(Stop::Abandoned(Some(refuse(Reason::ClipSequence)))),
        Err(status) if status.code() == Code::OutOfRange => {
            Err(Stop::refused(Reason::MessageTooLarge))
        }
        Err(_) => Err(Stop::Abandoned(None)),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut text, byte| {
        // Writing to a String cannot fail.
        let _ = write!(text, "{byte:02x}");
        text
    })
}

fn wire(duration: Duration) -> Option<prost_types::Duration> {
    prost_types::Duration::try_from(duration).ok()
}

fn ok_outcome(task: Task) -> TaskOutcome {
    TaskOutcome {
        task: task.into(),
        state: TaskState::Ok.into(),
        reason: String::new(),
        retry_delay: None,
    }
}

impl Job {
    async fn answer(&self, named: Named, parts: &mut Parts) -> Result<(), Stop> {
        let clip = match named {
            Named::Held(clip) => clip,
            Named::Upload(upload) => self.receive(&upload, parts).await?,
        };
        tokio::time::sleep(clip.steer.hold).await;
        if let Some(reason) = clip.steer.fail {
            return Err(Stop::refused(reason));
        }
        if clip.steer.corrupt || clip.media().unreadable() {
            return Err(Stop::refused(Reason::VideoUnreadable));
        }
        self.report(clip).await
    }

    /// Reads the chunks and the `end`, and checks that they add up to what `start` announced.
    async fn receive(&self, upload: &ClipUpload, parts: &mut Parts) -> Result<Clip, Stop> {
        let mut hash = Sha256::new();
        let mut received = 0i64;
        let mut steer = Steer::default();
        loop {
            let chunk = match next_part(parts).await? {
                Part::Chunk(chunk) => chunk,
                Part::End(_) => break,
                Part::Start(_) => return Err(Stop::refused(Reason::ClipSequence)),
            };
            bounds::check(&chunk, &self.state).map_err(Stop::Refused)?;
            let length = i64::try_from(chunk.data.len()).unwrap_or(i64::MAX);
            if length == 0
                || chunk.offset_bytes != received
                || length > upload.size_bytes - received
            {
                return Err(Stop::refused(Reason::ClipSequence));
            }
            if received == 0 {
                steer = Steer::of(&chunk.data);
                if planted!(self.state, FrameBeforeChecksum) {
                    let frame = self.frame(seed_of(&chunk.data), None, wire(Duration::ZERO));
                    self.send(Event::Frame(frame)).await?;
                }
            }
            hash.update(&chunk.data);
            received += length;
        }
        if received != upload.size_bytes {
            return Err(Stop::refused(Reason::ClipSequence));
        }
        let digest: Seed = hash.finalize().into();
        if hex(&digest) != upload.sha256 {
            let mut refusal = Refusal::new(Reason::ClipChecksum);
            if planted!(self.state, ReasonOnWrongCode) {
                refusal.code = Code::FailedPrecondition;
            }
            return Err(Stop::Refused(refusal.status()));
        }
        Ok(Clip {
            seed: digest,
            size: u64::try_from(received).unwrap_or(0),
            steer,
        })
    }

    async fn send(&self, event: Event) -> Result<(), Stop> {
        let message = AnalyzeVideoResponse { event: Some(event) };
        self.events
            .send(Ok(message))
            .await
            .map_err(|_| Stop::Abandoned(None))
    }

    /// The frames the sampling picks, the tracks, then `done`.
    async fn report(&self, clip: Clip) -> Result<(), Stop> {
        let picked = self.picked(&clip);
        // The objects of the fake stand still: every frame has the same ones.
        let detections = self
            .start
            .detect
            .as_ref()
            .map(|spec| answers::detect(&clip.seed, Some(spec), &self.state));
        for time in &picked.frames {
            let frame = self.frame(clip.seed, detections.as_ref(), wire(*time));
            self.send(Event::Frame(frame)).await?;
        }
        let tracks = self.tracks(&clip, detections.as_ref(), &picked.frames);
        let any_appearance = tracks.iter().any(|track| track.appearance.is_some());
        for track in tracks {
            self.send(Event::Track(track)).await?;
        }
        let answered = i64::try_from(picked.frames.len()).unwrap_or(i64::MAX);
        let next = picked
            .next
            .filter(|_| !planted!(self.state, NextOffsetMissing));
        let done = VideoDone {
            frames_decoded_count: answered,
            frames_answered_count: answered,
            truncated: picked.next.is_some(),
            track_space: any_appearance.then(image_space),
            next_offset: next.and_then(wire),
            media_duration: wire(clip.media().duration()),
            cut_short: picked.first_missing.map(|time| CutShort {
                first_missing_offset: wire(time),
                reason: Reason::VideoUnreadable.as_str().to_owned(),
            }),
        };
        self.send(Event::Done(done)).await?;
        if planted!(self.state, FrameAfterDone) {
            let frame = self.frame(clip.seed, detections.as_ref(), wire(Duration::ZERO));
            self.send(Event::Frame(frame)).await?;
        }
        Ok(())
    }

    fn picked(&self, clip: &Clip) -> Picked {
        let sampling = self.start.sampling.unwrap_or_default();
        let ceiling = self.state.limits.max_video_frames;
        let most = match sampling.max_frames {
            0 => ceiling,
            asked => asked.min(ceiling),
        };
        let most = usize::try_from(most).unwrap_or(0);
        pick(clip.media(), &sampling, most, &self.state)
    }

    /// One track for each object, over all the frames.
    fn tracks(
        &self,
        clip: &Clip,
        detections: Option<&DetectResult>,
        frames: &[Duration],
    ) -> Vec<TrackEnded> {
        let (Some(first), Some(last), true) = (frames.first(), frames.last(), self.start.tracks)
        else {
            return Vec::new();
        };
        let rows = detections.into_iter().flat_map(|result| &result.detections);
        rows.enumerate()
            .map(|(i, row)| TrackEnded {
                track_number: i32::try_from(i + 1).unwrap_or(i32::MAX),
                class_name: row.class_name.clone(),
                start_offset: wire(*first),
                end_offset: wire(*last),
                best_offset: wire(*first),
                best_box: row.r#box,
                score: row.score,
                frame_count: i32::try_from(frames.len()).unwrap_or(i32::MAX),
                appearance: (!self.start.track_space.is_empty())
                    .then(|| answers::vector(&clip.seed, &format!("track-{i}"))),
            })
            .collect()
    }

    fn frame(
        &self,
        seed: Seed,
        detections: Option<&DetectResult>,
        time_offset: Option<prost_types::Duration>,
    ) -> FrameResult {
        let start = &self.start;
        let plates = start
            .plates
            .as_ref()
            .filter(|_| !planted!(self.state, ClipPlatesDropped));
        let asked = [
            (Task::Detect, start.detect.is_some()),
            (Task::Text, start.text.is_some()),
            (Task::Faces, start.faces.is_some()),
            (Task::EmbedImage, start.embed_frame.is_some()),
            (Task::Plates, plates.is_some()),
        ];
        let objects = detections
            .iter()
            .flat_map(|result| &result.detections)
            .enumerate()
            .map(|(i, row)| TrackedDetection {
                track_number: if start.tracks {
                    i32::try_from(i + 1).unwrap_or(i32::MAX)
                } else {
                    0
                },
                detection: Some(row.clone()),
            })
            .collect();
        FrameResult {
            plates: plates.map(|spec| analyze::plated(spec, detections, &seed, &self.state)),
            time_offset,
            image: Some(IMAGE),
            outcomes: asked
                .into_iter()
                .filter(|(_, set)| *set)
                .map(|(task, _)| ok_outcome(task))
                .collect(),
            objects,
            faces: start
                .faces
                .as_ref()
                .map(|spec| answers::faces(&seed, Some(spec), &self.state)),
            text: start
                .text
                .as_ref()
                .map(|spec| answers::text(&seed, spec.max_lines)),
            embed_frame: start
                .embed_frame
                .as_ref()
                .map(|_| answers::embed_image(&seed, &self.state)),
        }
    }
}

//! One call of `AnalyzeVideo`: the start is judged before the call is answered, so a refusal of it comes
//! alone; then the chunks, the clip, and its frames in the order they are shown, each once the photo path
//! has answered it.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, ready};
use std::time::{Duration, Instant};

use op_vision_proto::limits::SHA256_HEX_BYTES;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::analyze_video_request::Part;
use op_vision_proto::v1beta1::analyze_video_response::Event;
use op_vision_proto::v1beta1::video_start::Source;
use op_vision_proto::v1beta1::{
    self as pb, AnalyzeRequest, AnalyzeVideoRequest, AnalyzeVideoResponse, ClipUpload, CutShort,
    FrameResult, ImageInfo, Limits, Task, VideoDone, VideoStart,
};
use op_vision_server::clients::Caller;
use op_vision_server::refusal::Refusal;
use op_vision_server::{bounds, clock};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio_stream::{Stream, StreamExt};
use tonic::codegen::BoxStream;
use tonic::{Code, Request, Response, Status, Streaming};

use super::shares::Share;
use super::spool::{Clip, SpoolFault, Upload};
use super::tracks::{wanted, wire};
use super::{ClipAsk, ClipEnd, ClipEvent, ClipFile, ClipFrame, Desk, ObjectAsk};
use crate::admission::LIMIT_RETRY_AFTER;
use crate::front::vision::call::{self, awake};
use crate::front::vision::models::{self, Kind};
use crate::front::vision::spaces::Subject;
use crate::front::vision::tasks::{self, Asked, Miss, Slot};
use crate::front::vision::{Vision, answer, plates};
use crate::front::{State, door};
use crate::pipeline::{ImageInput, Pipeline, RequestState};
use crate::video::settings::OBJECT_THRESHOLD;

/// The events that wait for a caller that reads slowly.
const EVENT_QUEUE: usize = 4;
/// How long a caller may take over its next chunk, and over the events that wait for it. Nothing of a
/// call that stands still is worth the scratch room or the slot it holds.
const CHUNK_WAIT: Duration = Duration::from_secs(30);
const READ_WAIT: Duration = super::SERVING_IDLE;
/// The events in order between the clip and the caller, frames that are still in the photo path
/// included: as many photos as a call over a list of pictures runs at once.
const AHEAD: usize = 4;
/// How long a frame waits for a place in flight. The caller sent one clip and not its frames, so a full
/// engine makes the clip slower, not the frame a failure.
const PLACE_WAIT: Duration = Duration::from_secs(10);

type Parts = Streaming<AnalyzeVideoRequest>;

/// The log line of a call: the client, the method, how it ended, how long it took and how large the clip
/// was; nothing of what was asked or found.
struct Line {
    client: String,
    class: &'static str,
    arrived: Instant,
}

impl Line {
    fn say(&self, ended: &str, clip_bytes: u64) {
        tracing::info!(
            client = self.client,
            class = self.class,
            method = Task::AnalyzeVideo.as_str_name(),
            ended,
            ms = self.arrived.elapsed().as_millis() as u64,
            image_bytes = clip_bytes,
            "vision call"
        );
    }
}

/// The answer to `request`.
///
/// # Errors
///
/// The refusal of the start.
pub(in crate::front::vision) async fn analyze_video<P: Pipeline>(
    state: &Arc<State<P>>,
    vision: &Arc<Vision>,
    desk: Option<&Arc<Desk>>,
    request: Request<Parts>,
) -> Result<Response<BoxStream<AnalyzeVideoResponse>>, Status> {
    let arrived = Instant::now();
    let caller = door::caller(request.extensions())?.clone();
    let budget = clock::budget(request.metadata().as_ref(), &vision.limits);
    let line = Line {
        client: caller.name().to_owned(),
        class: caller.class().as_str(),
        arrived,
    };
    let mut parts = request.into_inner();
    let desk = open(state, vision, desk);
    let begun = match desk {
        Ok(desk) => tokio::select! {
            biased;
            () = desk.stopped() => Err(Refusal::new(Reason::EngineDraining)),
            begun = begin((state, vision), desk, caller.name(), &mut parts, budget) => begun,
        },
        Err(refusal) => Err(refusal),
    };
    let begun = begun.map_err(|refusal| {
        line.say(refusal.reason().as_str(), 0);
        refusal.status()
    })?;
    let (events, received) = mpsc::channel(EVENT_QUEUE);
    let ended = Arc::new(OnceLock::new());
    let answers = Answers {
        events: received,
        ended: Arc::clone(&ended),
        over: false,
    };
    let running = Running {
        state: Arc::clone(state),
        vision: Arc::clone(vision),
        caller,
        arrived,
        budget,
        events,
    };
    tokio::spawn(async move {
        let bytes = begun.job.upload.size();
        // boxed: with every kind of photo work inside it, it is a large future
        let word = Box::pin(running.finish(begun, parts, &ended)).await;
        line.say(word, bytes);
    });
    Ok(Response::new(Box::pin(answers)))
}

/// The desk, of an engine that takes clips now.
fn open<'a, P: Pipeline>(
    state: &State<P>,
    vision: &Vision,
    desk: Option<&'a Arc<Desk>>,
) -> Result<&'a Arc<Desk>, Refusal> {
    let disabled = || Refusal::new(Reason::TaskDisabled);
    if !vision.clips_on {
        return Err(disabled());
    }
    awake(state)?;
    // switched on, and what looks at the frames did not start: the engine's log says why
    desk.ok_or_else(disabled)
}

/// A call whose start is in order.
struct Begun {
    desk: Arc<Desk>,
    job: Job,
    place: Share,
}

/// The clip that arrives and what is asked of it.
struct Job {
    upload: Upload,
    sha256: String,
    asked: Asked,
    ask: Clipped,
}

/// What the start asks of the clip and not of its pictures.
struct Clipped {
    sampling: pb::Sampling,
    filter: Option<pb::BoxFilter>,
    follow: bool,
    /// The encoder of the appearance vectors, and the space they are in.
    looks: Option<(String, pb::VectorSpace)>,
}

fn malformed(field: &str) -> Refusal {
    Refusal::new(Reason::RequestMalformed).field(field)
}

async fn begin<P: Pipeline>(
    (state, vision): (&State<P>, &Vision),
    desk: &Arc<Desk>,
    client: &str,
    parts: &mut Parts,
    budget: Duration,
) -> Result<Begun, Refusal> {
    // first: a clip that could not wait for its turn is refused before its bytes are sent
    let place = desk.call(client)?;
    let first = in_time(budget.min(CHUNK_WAIT), "start", next(parts)).await?;
    let Some(Part::Start(start)) = first else {
        return Err(malformed("start"));
    };
    bounds::check(&start, &vision.limits)?;
    let upload = clip_of(&start)?.clone();
    let (asked, ask) = asked(state, vision, start).await?;
    let size = u64::try_from(upload.size_bytes).unwrap_or(0);
    let room = on_disk({
        let (desk, client) = (Arc::clone(desk), client.to_owned());
        move || desk.spool.begin(&client, size)
    });
    Ok(Begun {
        desk: Arc::clone(desk),
        job: Job {
            upload: room.await?,
            sha256: upload.sha256,
            asked,
            ask,
        },
        place,
    })
}

/// The clip `start` announces, by the rules its ceilings do not know.
fn clip_of(start: &VideoStart) -> Result<&ClipUpload, Refusal> {
    let upload = match &start.source {
        None => return Err(malformed("source")),
        // a clip under a mount is a card of its own
        Some(Source::Key(_)) => return Err(Refusal::new(Reason::TaskNotBuilt).field("key")),
        Some(Source::Upload(upload)) => upload,
    };
    if upload.size_bytes <= 0 {
        return Err(malformed("upload.size_bytes"));
    }
    let digit = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
    if upload.sha256.len() != SHA256_HEX_BYTES || !upload.sha256.bytes().all(digit) {
        return Err(malformed("upload.sha256"));
    }
    if start.tracks && start.detect.is_none() {
        return Err(malformed("tracks"));
    }
    if !start.track_space.is_empty() && !start.tracks {
        return Err(malformed("track_space"));
    }
    if let Some(filter) = start.detect.as_ref().and_then(|spec| spec.filter.as_ref()) {
        filtered(filter)?;
    }
    let plates = start.plates.as_ref();
    let broken = plates.and_then(|spec| plates::broken_field(spec, false, start.detect.is_some()));
    if let Some(field) = broken {
        return Err(malformed(&format!("plates.{field}")));
    }
    Ok(upload)
}

/// Refuses what the detector of a video cannot be asked for: its boxes are made and thinned out once, by
/// the engine's own settings, for the tracker that needs them too.
fn filtered(filter: &pb::BoxFilter) -> Result<(), Refusal> {
    let fixed = |field: &str| {
        let field = format!("detect.filter.{field}");
        Err(Refusal::new(Reason::TaskNotBuilt).field(&field))
    };
    if filter.iou.is_some() {
        return fixed("iou");
    }
    if filter.class_agnostic.is_some() {
        return fixed("class_agnostic");
    }
    // the boxes under the engine's own floor are not there to be given
    if filter
        .score_min
        .is_some_and(|least| least < OBJECT_THRESHOLD)
    {
        return fixed("score_min");
    }
    Ok(())
}

/// The tasks of `start` with their models found, as an `Analyze` that asks them of one picture has them.
async fn asked<P: Pipeline>(
    state: &State<P>,
    vision: &Vision,
    start: VideoStart,
) -> Result<(Asked, Clipped), Refusal> {
    if let Some(spec) = &start.embed_frame {
        // judged here for the name of its field
        tasks::space_of(vision, Subject::Frame, &spec.space, "embed_frame.space")?;
    }
    let looks = (!start.track_space.is_empty())
        .then(|| tasks::space_of(vision, Subject::Crop, &start.track_space, "track_space"))
        .transpose()?;
    let filter = start.detect.as_ref().and_then(|spec| spec.filter.clone());
    let request = AnalyzeRequest {
        detect: start.detect,
        faces: start.faces,
        text: start.text,
        plates: start.plates,
        embed_image: start.embed_frame,
        ..AnalyzeRequest::default()
    };
    let (named, mut wanted) = tasks::names(vision, &request, None)?;
    let encoder = looks.map(|space| (space.image_model.clone(), Kind::Plain));
    wanted.extend(encoder.clone());
    let found = models::find(vision.model_dir.as_ref(), state.repository.as_ref(), wanted).await;
    let asked = tasks::resolve(vision, request, None, (&named, &found))?;
    // refused by name: a track without the vector it was asked for has no place to say why
    let looks = looks.zip(encoder).map(|(space, encoder)| {
        let facts = found.get(&encoder).and_then(|facts| facts.as_ref().ok());
        let facts =
            facts.ok_or_else(|| Refusal::new(Reason::ModelNotInstalled).field("track_space"))?;
        Ok((encoder.0, space.message(facts.model.clone())))
    });
    let looks = looks.transpose()?;
    let ask = Clipped {
        sampling: start.sampling.unwrap_or_default(),
        filter,
        follow: start.tracks,
        looks,
    };
    Ok((asked, ask))
}

/// What the caller does next, unless it stands still for `most` in this `stage` of its call.
async fn in_time<T>(
    most: Duration,
    stage: &'static str,
    next: impl Future<Output = Result<T, Refusal>>,
) -> Result<T, Refusal> {
    let stalled = |_| Refusal::new(Reason::Deadline).fact("stage", stage);
    tokio::time::timeout(most, next).await.map_err(stalled)?
}

/// The next part of the call; `None` once the caller sends no more.
async fn next(parts: &mut Parts) -> Result<Option<Part>, Refusal> {
    match parts.message().await {
        Ok(Some(message)) => message.part.map(Some).ok_or_else(|| malformed("part")),
        Ok(None) => Ok(None),
        Err(status) if status.code() == Code::OutOfRange => {
            Err(Refusal::new(Reason::MessageTooLarge))
        }
        // the caller reset its call, and nobody reads this
        Err(_) => Err(Refusal::new(Reason::ClipSequence)),
    }
}

/// `work` on the disk, off the async workers.
async fn on_disk<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, SpoolFault> + Send + 'static,
) -> Result<T, Refusal> {
    match tokio::task::spawn_blocking(work).await {
        Ok(done) => done.map_err(|fault| fault.refusal()),
        Err(e) => {
            tracing::error!("a clip could not be kept while it arrived: {e}");
            Err(Refusal::new(Reason::EngineFault))
        }
    }
}

/// The chunks into the scratch file, up to the `end`.
async fn receive(
    parts: &mut Parts,
    mut upload: Upload,
    sha256: String,
    limits: &Limits,
) -> Result<Clip, Refusal> {
    let sequence = || Refusal::new(Reason::ClipSequence);
    loop {
        match in_time(CHUNK_WAIT, "upload", next(parts)).await? {
            Some(Part::Chunk(chunk)) => {
                bounds::check(&chunk, limits)?;
                upload = on_disk(move || {
                    upload.write(chunk.offset_bytes, &chunk.data)?;
                    Ok(upload)
                })
                .await?;
            }
            Some(Part::End(_)) => break,
            Some(Part::Start(_)) | None => return Err(sequence()),
        }
    }
    on_disk(move || upload.finish(&sha256)).await
}

/// A call whose start was taken, beside the task that answers it.
struct Running<P> {
    state: Arc<State<P>>,
    vision: Arc<Vision>,
    caller: Caller,
    arrived: Instant,
    budget: Duration,
    events: mpsc::Sender<AnalyzeVideoResponse>,
}

/// The photos of a call in the photo path, each with the number of its event.
type Photos = JoinSet<(u64, FrameResult)>;

impl<P: Pipeline> Running<P> {
    /// Runs the call to its end, its deadline, its caller's leaving or the engine's stop. The word of the
    /// log line. A refusal is in `ended` before the events are closed.
    async fn finish(
        self,
        begun: Begun,
        mut parts: Parts,
        ended: &OnceLock<Refusal>,
    ) -> &'static str {
        let Begun { desk, job, place } = begun;
        let mut photos = Photos::new();
        let turn = door::turn_of(&self.caller);
        let answered = {
            let work = |shared| self.answer(&desk, job, (&mut parts, &mut photos), shared);
            tokio::select! {
                biased;
                () = self.events.closed() => None,
                () = desk.stopped() => Some(Err(Refusal::new(Reason::EngineDraining))),
                done = call::timed(&self.state, self.arrived, self.budget, turn, work) => Some(done),
            }
        };
        // what the call still runs is over before its place is free: the engine waits for the places
        photos.shutdown().await;
        let word = match answered {
            None => "CANCELLED",
            Some(Ok(())) => "OK",
            Some(Err(refusal)) => {
                let word = refusal.reason().as_str();
                let _ = ended.set(refusal);
                word
            }
        };
        drop((parts, self));
        drop(place);
        word
    }

    async fn answer(
        &self,
        desk: &Desk,
        job: Job,
        (parts, photos): (&mut Parts, &mut Photos),
        shared: Arc<RequestState>,
    ) -> Result<(), Refusal> {
        let Job {
            upload,
            sha256,
            mut asked,
            ask,
        } = job;
        let clip = receive(parts, upload, sha256, &self.vision.limits).await?;
        self.load(&mut asked, &ask, &shared).await?;
        let detect = asked.detect.take();
        let objects = detect.as_ref().and_then(|slot| slot.as_ref().ok());
        let filter = ask.filter.as_ref();
        let objects = objects.map(|task| ObjectAsk {
            model: task.spec.model.clone(),
            classes: filter.map_or_else(Vec::new, |filter| filter.class_names.clone()),
            follow: ask.follow,
            encoder: ask.looks.as_ref().map(|(model, _)| model.clone()),
        });
        let clip_ask = ClipAsk {
            sampling: ask.sampling,
            most: most_of(&ask.sampling, &self.vision.limits),
            objects,
            turn: shared.turn(),
            client: self.caller.name().to_owned(),
        };
        let clip: ClipFile = Arc::new(clip);
        let mut events = desk.clips.run(clip, clip_ask).await?;
        let frames = Frames {
            detect: detect.map(|slot| slot.map(drop)),
            filter: ask.filter,
            // `None`: no photo is made of a frame that is only looked for objects
            photo: asks_a_photo(&asked).then_some(asked),
            space: ask.looks.map(|(_, space)| space),
        };
        self.tell(&mut events, photos, &frames, &shared).await
    }

    /// Loads the models of the call that nobody has, and misses the tasks of those that do not answer. The
    /// encoder of the tracks is no task of a frame: without it the call is refused.
    async fn load(
        &self,
        asked: &mut Asked,
        ask: &Clipped,
        shared: &RequestState,
    ) -> Result<(), Refusal> {
        let mut needed = asked.needed();
        needed.extend(ask.looks.as_ref().map(|(model, _)| model.clone()));
        let until = models::wait_until(tokio::time::Instant::from_std(shared.clock.deadline));
        let missed = models::ready(self.state.repository.as_ref(), needed, until).await;
        for (model, miss) in missed {
            if ask.looks.as_ref().is_some_and(|(name, _)| *name == model) {
                return Err(miss.refusal().field("track_space"));
            }
            asked.without(&model, miss);
        }
        Ok(())
    }

    /// The events of the clip to the caller, in their order, then `done`.
    async fn tell(
        &self,
        events: &mut super::ClipEvents,
        photos: &mut Photos,
        frames: &Frames,
        shared: &Arc<RequestState>,
    ) -> Result<(), Refusal> {
        // the events in order from number `first` on; `None` is a frame the photo path still has
        let mut line: VecDeque<Option<Event>> = VecDeque::with_capacity(AHEAD);
        let mut first = 0_u64;
        let mut answered = 0_i64;
        let mut any_vector = false;
        let mut end: Option<ClipEnd> = None;
        loop {
            while let Some(Some(event)) = line.pop_front_if(|event| event.is_some()) {
                first += 1;
                hand_over(&self.events, event).await?;
            }
            if line.is_empty()
                && let Some(end) = end.take()
            {
                let space = frames.space.clone().filter(|_| any_vector);
                let done = Event::Done(done(end, answered, space));
                return hand_over(&self.events, done).await;
            }
            tokio::select! {
                event = events.next(), if end.is_none() && line.len() < AHEAD => {
                    let fault = || Refusal::new(Reason::EngineFault);
                    match event.ok_or_else(fault)?? {
                        ClipEvent::Frame(frame) => {
                            answered += 1;
                            let number = first + line.len() as u64;
                            line.push_back(self.frame(frame, number, frames, photos, shared));
                        }
                        ClipEvent::Track(track) => {
                            let vector = track.appearance.as_ref();
                            any_vector |= vector.is_some_and(|v| !v.values.is_empty());
                            line.push_back(Some(Event::Track(track)));
                        }
                        ClipEvent::End(ended) => end = Some(ended),
                    }
                }
                Some(done) = photos.join_next() => {
                    let (number, frame) = done.map_err(|e| {
                        tracing::error!("a frame of a clip did not end: {e}");
                        Refusal::new(Reason::EngineFault)
                    })?;
                    let at = usize::try_from(number - first).unwrap_or(usize::MAX);
                    if let Some(place) = line.get_mut(at) {
                        *place = Some(Event::Frame(frame));
                    }
                }
            }
        }
    }

    /// The event of a frame, or `None` while the photo path answers it under `number`.
    fn frame(
        &self,
        frame: ClipFrame,
        number: u64,
        frames: &Frames,
        photos: &mut Photos,
        shared: &Arc<RequestState>,
    ) -> Option<Event> {
        let (picture, result) = frames.begun(frame);
        let Some(mut asked) = frames.photo.clone() else {
            return Some(Event::Frame(result));
        };
        asked.plates_in(&result.objects);
        let Some(picture) = picture else {
            let lost = Miss::Failed(Reason::EngineFault, None);
            let result = with_photo(result, failed(asked, lost, &self.vision));
            return Some(Event::Frame(result));
        };
        let (state, vision) = (Arc::clone(&self.state), Arc::clone(&self.vision));
        let shared = Arc::clone(shared);
        photos.spawn(async move {
            let answer = photo(&state, &vision, asked, picture, &shared).await;
            (number, with_photo(result, answer))
        });
        None
    }
}

/// Gives the caller its next `event`, unless it does not read those before it.
async fn hand_over(
    events: &mpsc::Sender<AnalyzeVideoResponse>,
    event: Event,
) -> Result<(), Refusal> {
    let message = AnalyzeVideoResponse { event: Some(event) };
    in_time(READ_WAIT, "reading", async {
        // a caller that left is seen by the closed events
        let _ = events.send(message).await;
        Ok(())
    })
    .await
}

/// The most frames `sampling` lets a call answer.
fn most_of(sampling: &pb::Sampling, limits: &Limits) -> usize {
    let ceiling = limits.max_video_frames;
    let most = match sampling.max_frames {
        0 => ceiling,
        asked => asked.min(ceiling),
    };
    usize::try_from(most).unwrap_or(0)
}

/// Whether a frame has to go through the photo path, or at least say of its tasks that they miss.
fn asks_a_photo(asked: &Asked) -> bool {
    asked.faces.is_some()
        || asked.text.is_some()
        || asked.plates.is_some()
        || asked.embed_image.is_some()
}

fn done(end: ClipEnd, answered: i64, track_space: Option<pb::VectorSpace>) -> VideoDone {
    VideoDone {
        frames_decoded_count: i64::try_from(end.decoded).unwrap_or(i64::MAX),
        frames_answered_count: answered,
        truncated: end.next.is_some(),
        track_space,
        next_offset: end.next.and_then(|next| next.try_into().ok()),
        media_duration: Some(wire(end.end_us)),
        cut_short: end.cut_us.map(|cut_us| CutShort {
            first_missing_offset: Some(wire(cut_us)),
            reason: Reason::VideoUnreadable.as_str().to_owned(),
        }),
    }
}

/// What every frame of a call is answered with.
struct Frames {
    /// The outcome of the detector.
    detect: Slot<()>,
    filter: Option<pb::BoxFilter>,
    /// The tasks of the photo path.
    photo: Option<Asked>,
    space: Option<pb::VectorSpace>,
}

impl Frames {
    /// The picture of a frame, and its result as far as the video service answers it.
    fn begun(&self, frame: ClipFrame) -> (Option<bytes::Bytes>, FrameResult) {
        let side = |pixels: u32| i32::try_from(pixels).unwrap_or(i32::MAX);
        let outcome = self
            .detect
            .map(|ran| tasks::outcome(Task::Detect, ran.err()));
        let result = FrameResult {
            time_offset: Some(wire(frame.at_us)),
            image: Some(ImageInfo {
                width_px: side(frame.size.0),
                height_px: side(frame.size.1),
            }),
            outcomes: outcome.into_iter().collect(),
            objects: wanted(frame.objects, self.filter.as_ref()),
            ..FrameResult::default()
        };
        (frame.picture, result)
    }
}

/// `result` with what the photo path says of the frame.
fn with_photo(mut result: FrameResult, photo: pb::AnalyzeResponse) -> FrameResult {
    result.outcomes.extend(photo.outcomes);
    FrameResult {
        faces: photo.faces,
        text: photo.text,
        plates: photo.plates,
        embed_frame: photo.embed_image,
        ..result
    }
}

/// The answer of a frame whose photo has none: `miss` for every task that would have run.
fn failed(mut asked: Asked, miss: Miss, vision: &Vision) -> pb::AnalyzeResponse {
    for model in asked.needed() {
        asked.without(&model, miss);
    }
    let floors = vision.templates.text_floors;
    // no task is left that could refuse the answer
    answer::respond(asked, None, String::new(), false, floors).unwrap_or_default()
}

/// The photo path over the `picture` of a frame. What it refuses is the outcome of the frame's tasks: the
/// other frames go on.
async fn photo<P: Pipeline>(
    state: &State<P>,
    vision: &Vision,
    asked: Asked,
    picture: bytes::Bytes,
    shared: &Arc<RequestState>,
) -> pb::AnalyzeResponse {
    let until = tokio::time::Instant::now() + PLACE_WAIT;
    let ran = loop {
        let image = ImageInput::Bytes(picture.clone());
        match call::run(state, &asked, image, shared).await {
            Err(full)
                if full.reason() == Reason::QueueFull && tokio::time::Instant::now() < until =>
            {
                tokio::time::sleep(LIMIT_RETRY_AFTER).await;
            }
            ran => break ran,
        }
    };
    let floors = vision.templates.text_floors;
    let answered = ran.and_then(|photo| {
        answer::respond(asked.clone(), photo.as_ref(), String::new(), false, floors)
    });
    answered.unwrap_or_else(|refusal| failed(asked, Miss::Failed(refusal.reason(), None), vision))
}

/// The events of a call. A call that ends without its `done` ends with a status, whatever ended it: a
/// stream that stops short must not look like a success.
struct Answers {
    events: mpsc::Receiver<AnalyzeVideoResponse>,
    ended: Arc<OnceLock<Refusal>>,
    over: bool,
}

impl Stream for Answers {
    type Item = Result<AnalyzeVideoResponse, Status>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.over {
            return Poll::Ready(None);
        }
        let next = if let Some(event) = ready!(this.events.poll_recv(cx)) {
            this.over = matches!(event.event, Some(Event::Done(_)));
            Ok(event)
        } else {
            this.over = true;
            let ended = this.ended.get().cloned();
            let refusal = ended.unwrap_or_else(|| Refusal::new(Reason::EngineFault));
            Err(refusal.status())
        };
        Poll::Ready(Some(next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn a_caller_that_stands_still_is_refused_and_one_that_is_slow_is_not() {
        let started = tokio::time::Instant::now();
        let nothing = std::future::pending::<Result<(), Refusal>>();
        let refused = in_time(CHUNK_WAIT, "upload", nothing).await;
        let refused = refused.expect_err("it never goes on");
        assert_eq!(refused.reason(), Reason::Deadline);
        assert_eq!(started.elapsed().as_secs(), 30);
        let slow = async {
            tokio::time::sleep(CHUNK_WAIT / 2).await;
            Ok(7)
        };
        assert_eq!(in_time(CHUNK_WAIT, "upload", slow).await.ok(), Some(7));
    }

    #[tokio::test(start_paused = true)]
    async fn a_caller_that_stops_reading_loses_its_call_and_one_that_reads_late_does_not() {
        let (events, mut received) = mpsc::channel(EVENT_QUEUE);
        let event = || Event::Done(VideoDone::default());
        for _ in 0..EVENT_QUEUE {
            hand_over(&events, event()).await.expect("room");
        }
        let started = tokio::time::Instant::now();
        let refused = hand_over(&events, event()).await.expect_err("nobody reads");
        assert_eq!(refused.reason(), Reason::Deadline);
        assert_eq!(started.elapsed().as_secs(), 60);
        let late = async {
            tokio::time::sleep(Duration::from_secs(50)).await;
            received.recv().await
        };
        let (given, read) = tokio::join!(hand_over(&events, event()), late);
        assert!(given.is_ok() && read.is_some());
    }

    #[tokio::test]
    async fn a_call_that_ends_without_its_last_event_ends_with_a_status() {
        use tokio_stream::StreamExt;
        let ended_with = async |refusal: Option<Refusal>, done: bool| {
            let (events, received) = mpsc::channel(1);
            let ended = Arc::new(OnceLock::new());
            if let Some(refusal) = refusal {
                ended.set(refusal).expect("the first");
            }
            if done {
                let event = Some(Event::Done(VideoDone::default()));
                let sent = events.send(AnalyzeVideoResponse { event }).await;
                sent.expect("room");
            }
            drop(events);
            let answers = Answers {
                events: received,
                ended,
                over: false,
            };
            let told: Vec<_> = answers.collect().await;
            told.into_iter()
                .map(|told| told.map(drop).map_err(|status| status.message().to_owned()))
                .collect::<Vec<_>>()
        };
        assert_eq!(ended_with(None, true).await, [Ok(())]);
        let fault = Err("ENGINE_FAULT".to_owned());
        assert_eq!(ended_with(None, false).await, [fault]);
        let draining = Refusal::new(Reason::EngineDraining);
        let told = ended_with(Some(draining), false).await;
        assert_eq!(told, [Err("ENGINE_DRAINING".to_owned())]);
    }
}

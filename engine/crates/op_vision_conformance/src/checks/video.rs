//! V1 to V5 and P1: the order of the events of a video call, the refusal of a clip that does not
//! add up, a call that ends when its caller or its deadline ends it, and the plates a clip asks for.

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use op_vision_proto::limits::MAX_CHUNK_BYTES;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::analyze_video_request::Part;
use op_vision_proto::v1beta1::analyze_video_response::Event;
use op_vision_proto::v1beta1::{
    AnalyzeVideoRequest, ClipUpload, DetectSpec, FrameResult, PlatesSpec, Task, TaskState,
    VideoChunk, VideoEnd, VideoStart, video_start,
};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::Request;

use super::timing::TRIES;
use super::{Found, Verdict, image_tasks, not_served};
use crate::context::{Context, VideoRun, describe, metadata_of, reason_of, refused};

/// Bytes that are no video; enough for two chunks.
const JUNK_BYTES: usize = 200_000;
/// A clip that a fake holds for longer than the deadline given.
const HELD: &[u8] = b"fake:hold_ms=3000";
const DEADLINE: Duration = Duration::from_millis(200);
const OPEN_WITHIN: Duration = Duration::from_secs(10);
/// How long a closed call may take to give its place back.
const RELEASED_WITHIN: Duration = Duration::from_secs(5);
const RETRY_EVERY: Duration = Duration::from_millis(100);

fn part(part: Part) -> AnalyzeVideoRequest {
    AnalyzeVideoRequest { part: Some(part) }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::new(), |mut text, byte| {
            // Writing to a String cannot fail.
            let _ = write!(text, "{byte:02x}");
            text
        })
}

/// The `start` of a clip sent as bytes, asking for detections.
fn uploading(size_bytes: i64, sha256: String) -> VideoStart {
    VideoStart {
        source: Some(video_start::Source::Upload(ClipUpload {
            size_bytes,
            sha256,
        })),
        detect: Some(DetectSpec::default()),
        ..VideoStart::default()
    }
}

fn start(size_bytes: i64, sha256: String) -> AnalyzeVideoRequest {
    part(Part::Start(uploading(size_bytes, sha256)))
}

fn chunk(offset: usize, data: &[u8]) -> AnalyzeVideoRequest {
    part(Part::Chunk(VideoChunk {
        offset_bytes: i64::try_from(offset).unwrap_or(i64::MAX),
        data: data.to_vec().into(),
    }))
}

fn end() -> AnalyzeVideoRequest {
    part(Part::End(VideoEnd {}))
}

fn length(clip: &[u8]) -> i64 {
    i64::try_from(clip.len()).unwrap_or(i64::MAX)
}

/// The `start` that announces this clip.
pub(super) fn uploading_clip(clip: &[u8]) -> VideoStart {
    uploading(length(clip), sha256_hex(clip))
}

/// `start`, the clip in chunks and `end`.
fn whole(clip: &[u8]) -> Vec<AnalyzeVideoRequest> {
    sent(clip, uploading_clip(clip))
}

/// The same under the `start` given, which must announce this clip.
pub(super) fn sent(clip: &[u8], ask: VideoStart) -> Vec<AnalyzeVideoRequest> {
    let mut parts = vec![part(Part::Start(ask))];
    for (i, data) in clip.chunks(MAX_CHUNK_BYTES).enumerate() {
        parts.push(chunk(i * MAX_CHUNK_BYTES, data));
    }
    parts.push(end());
    parts
}

/// A whole call over bytes that are no video.
pub(super) fn junk_parts() -> Vec<AnalyzeVideoRequest> {
    whole(&vec![0x11; JUNK_BYTES])
}

pub(crate) async fn junk_clip(context: &Context) -> VideoRun {
    context.video(&context.me(), junk_parts(), None).await
}

/// The events of the clip given; none without one.
pub(crate) async fn events_of_clip(context: &Context) -> Result<Vec<Event>, String> {
    let Some(clip) = context.inputs.clip.as_ref() else {
        return Ok(Vec::new());
    };
    if !context.served(Task::AnalyzeVideo) {
        return Ok(Vec::new());
    }
    events_of(context, whole(clip)).await
}

/// The events of a call that must succeed.
pub(crate) async fn events_of(
    context: &Context,
    parts: Vec<AnalyzeVideoRequest>,
) -> Result<Vec<Event>, String> {
    let run = context.video(&context.me(), parts, None).await;
    if run.hung {
        return Err("AnalyzeVideo does not end".to_owned());
    }
    match run.refusal {
        Some(status) => Err(format!("AnalyzeVideo of the clip: {}", describe(&status))),
        None => Ok(run.events),
    }
}

pub(super) async fn v1(context: &Context) -> Found {
    if context.inputs.clip.is_none() || !context.served(Task::AnalyzeVideo) {
        return Ok(not_served(
            "no --clip was given, or AnalyzeVideo is not served",
        ));
    }
    let events = events_of_clip(context).await?;
    let done = events
        .iter()
        .filter(|e| matches!(e, Event::Done(_)))
        .count();
    if done != 1 || !matches!(events.last(), Some(Event::Done(_))) {
        return Err(format!(
            "{done} `done` events, and the last event is not the only one"
        ));
    }
    let times: Vec<(i64, i32)> = events
        .iter()
        .filter_map(|event| match event {
            Event::Frame(frame) => {
                let time = frame.time_offset.unwrap_or_default();
                Some((time.seconds, time.nanos))
            }
            _ => None,
        })
        .collect();
    if times.is_empty() {
        return Err("no frame".to_owned());
    }
    if times.is_sorted() {
        Ok(Verdict::Passed)
    } else {
        Err("the frames are not in time order".to_owned())
    }
}

/// A call that must be refused for `reason` before any event.
async fn refused_clip(
    context: &Context,
    parts: Vec<AnalyzeVideoRequest>,
    reason: Reason,
    what: &str,
) -> Result<(), String> {
    let run = context.video(&context.me(), parts, None).await;
    if run.hung {
        return Err(format!("{what}: the call does not end"));
    }
    if !run.events.is_empty() {
        return Err(format!("{what}: an event before the refusal"));
    }
    refused(run.refusal.map_or(Ok(()), Err), reason, what).map(|_| ())
}

pub(super) async fn v2(context: &Context) -> Found {
    if !context.served(Task::AnalyzeVideo) {
        return Ok(not_served("AnalyzeVideo is not served"));
    }
    let clip = vec![0x11; JUNK_BYTES];
    let (size, sum) = (length(&clip), sha256_hex(&clip));
    let (first, second) = clip.split_at(JUNK_BYTES / 2);
    let large = vec![0x11; MAX_CHUNK_BYTES + 1];
    let cases = [
        (
            "a chunk above 1 MiB",
            vec![
                start(length(&large), sha256_hex(&large)),
                chunk(0, &large),
                end(),
            ],
            Reason::ClipSequence,
        ),
        (
            "a gap",
            vec![
                start(size, sum.clone()),
                chunk(0, first),
                chunk(first.len() + 1, second),
                end(),
            ],
            Reason::ClipSequence,
        ),
        (
            "a short clip",
            vec![start(size, sum), chunk(0, first), end()],
            Reason::ClipSequence,
        ),
        (
            "a wrong checksum",
            vec![start(size, "0".repeat(64)), chunk(0, &clip), end()],
            Reason::ClipChecksum,
        ),
    ];
    for (what, parts, reason) in cases {
        refused_clip(context, parts, reason, what).await?;
    }
    Ok(Verdict::Passed)
}

pub(super) async fn v3(context: &Context) -> Found {
    if !context.served(Task::AnalyzeVideo) {
        return Ok(not_served("AnalyzeVideo is not served"));
    }
    let most = context
        .capabilities
        .limits
        .as_ref()
        .map_or(0, |limits| limits.max_clip_bytes);
    // Only `start`: the refusal must not wait for a chunk.
    let parts = vec![start(most.saturating_add(1), "0".repeat(64))];
    refused_clip(
        context,
        parts,
        Reason::ClipTooLarge,
        "a clip above the limit",
    )
    .await?;
    Ok(Verdict::Passed)
}

/// Opens as many calls as the caller has places and leaves them.
async fn open_and_leave(context: &Context, places: usize) -> Result<(), String> {
    let metadata = metadata_of(&context.me()).map_err(|error| error.to_string())?;
    let mut open = Vec::with_capacity(places);
    for _ in 0..places {
        let (parts, receiver) = mpsc::channel(2);
        parts
            .send(start(10, "0".repeat(64)))
            .await
            .map_err(|error| error.to_string())?;
        let mut request = Request::new(ReceiverStream::new(receiver));
        *request.metadata_mut() = metadata.clone();
        let response = tokio::time::timeout(OPEN_WITHIN, context.client().analyze_video(request))
            .await
            .map_err(|_| "a video call does not open".to_owned())?
            .map_err(|status| format!("opening a video call: {}", describe(&status)))?;
        open.push((response, parts));
    }
    for (response, parts) in open {
        drop(response);
        drop(parts);
    }
    Ok(())
}

pub(super) async fn v4(context: &Context) -> Found {
    if !context.served(Task::AnalyzeVideo) {
        return Ok(not_served("AnalyzeVideo is not served"));
    }
    let task = image_tasks(context).next();
    let (Some(places), Some(task)) = (context.places(), task) else {
        return Ok(not_served(
            "no places to fill, or no method to call afterwards",
        ));
    };
    open_and_leave(context, places).await?;
    let began = Instant::now();
    loop {
        let call = context.sample(task, context.image()).ok_or("no sample")?;
        match context.send(call).await {
            Ok(_) => return Ok(Verdict::Passed),
            Err(status)
                if reason_of(&status) == Reason::ClientInFlightLimit.as_str()
                    && began.elapsed() < RELEASED_WITHIN =>
            {
                tokio::time::sleep(RETRY_EVERY).await;
            }
            Err(status) => {
                return Err(format!(
                    "a call after {places} left video calls: {}",
                    describe(&status)
                ));
            }
        }
    }
}

pub(super) async fn v5(context: &Context) -> Found {
    if !context.served(Task::AnalyzeVideo) {
        return Ok(not_served("AnalyzeVideo is not served"));
    }
    let mut other = String::new();
    for _ in 0..TRIES {
        let run = context
            .video(&context.me(), whole(HELD), Some(DEADLINE))
            .await;
        if run.hung {
            return Err("the deadline passed and the stream says nothing".to_owned());
        }
        let Some(status) = run.refusal else {
            return Err("the deadline passed and the stream ran to its end".to_owned());
        };
        let reason = reason_of(&status);
        if reason == Reason::VideoUnreadable.as_str() {
            return Ok(not_served("the engine cannot be held"));
        }
        if reason == Reason::Deadline.as_str() {
            return Ok(Verdict::Passed);
        }
        other = describe(&status);
    }
    Err(format!("the engine did not end it: {other}"))
}

/// One outcome of the plates task on the frame, with a result exactly when it is OK.
fn plates_answered(frame: &FrameResult) -> Result<(), String> {
    let outcomes: Vec<_> = frame
        .outcomes
        .iter()
        .filter(|outcome| outcome.task() == Task::Plates)
        .collect();
    let [outcome] = outcomes.as_slice() else {
        return Err(format!("a frame with {} PLATES outcomes", outcomes.len()));
    };
    if frame.plates.is_some() == (outcome.state() == TaskState::Ok) {
        Ok(())
    } else {
        Err(format!(
            "PLATES is {:?} and the frame's result says otherwise",
            outcome.state()
        ))
    }
}

pub(super) async fn p1(context: &Context) -> Found {
    let served = context.served(Task::AnalyzeVideo) && context.served(Task::Plates);
    let Some(clip) = context.inputs.clip.as_ref().filter(|_| served) else {
        return Ok(not_served(
            "no --clip was given, or AnalyzeVideo or Plates is not served",
        ));
    };
    let ask = VideoStart {
        plates: Some(PlatesSpec::default()),
        ..uploading_clip(clip)
    };
    let events = events_of(context, sent(clip, ask)).await?;
    let mut frames = 0usize;
    for event in &events {
        if let Event::Frame(frame) = event {
            plates_answered(frame)?;
            frames += 1;
        }
    }
    if frames > 0 {
        Ok(Verdict::Passed)
    } else {
        Err("no frame".to_owned())
    }
}

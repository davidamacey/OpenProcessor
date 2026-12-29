//! M1 to M3: which frames of a clip are answered. The frame times are read once on a grid of one
//! millisecond, which passes over no frame of a video below 1000 frames a second, and every other
//! sampling is held to them.

use std::time::Duration;

use op_vision_proto::v1beta1::analyze_video_response::Event;
use op_vision_proto::v1beta1::{DetectSpec, Sampling, Task, VideoDone, VideoStart};

use super::video::{events_of, sent, uploading_clip};
use super::{Found, Verdict, not_served};
use crate::context::Context;

const FINE: Duration = Duration::from_millis(1);
/// Enough frames for every check, few enough for a long clip.
const FRAMES: i32 = 64;
/// The frames of one part of a clip that is read in parts.
const PART_FRAMES: i32 = 2;
/// The parts read before the check has seen enough of a long clip.
const PARTS: usize = 4;

fn wire(time: Duration) -> Option<prost_types::Duration> {
    prost_types::Duration::try_from(time).ok()
}

fn time(value: Option<prost_types::Duration>, what: &str) -> Result<Duration, String> {
    let value = value.ok_or_else(|| format!("{what} is not set"))?;
    Duration::try_from(value).map_err(|error| format!("{what}: {error}"))
}

/// The clip, when there is one and the method is served.
fn clip(context: &Context) -> Option<&[u8]> {
    let clip = context.inputs.clip.as_deref()?;
    context.served(Task::AnalyzeVideo).then_some(clip)
}

fn no_clip() -> Verdict {
    not_served("no --clip was given, or AnalyzeVideo is not served")
}

fn too_short() -> Verdict {
    not_served("the clip has too few frames")
}

/// The times of the frames `sampling` picks, and the `done`.
async fn picked(
    context: &Context,
    clip: &[u8],
    sampling: Sampling,
) -> Result<(Vec<Duration>, VideoDone), String> {
    let ask = VideoStart {
        sampling: Some(sampling),
        detect: Some(DetectSpec::default()),
        ..uploading_clip(clip)
    };
    let mut times = Vec::new();
    let mut end = None;
    for event in events_of(context, sent(clip, ask)).await? {
        match event {
            Event::Frame(frame) => times.push(time(frame.time_offset, "time_offset")?),
            Event::Done(done) => end = Some(done),
            Event::Track(_) => {}
        }
    }
    Ok((times, end.ok_or("no `done`")?))
}

/// The times of the first frames of the clip, each of them once.
async fn frame_times(context: &Context, clip: &[u8]) -> Result<Vec<Duration>, String> {
    let fine = Sampling {
        every: wire(FINE),
        max_frames: FRAMES,
        ..Sampling::default()
    };
    let (times, _) = picked(context, clip, fine).await?;
    if times.is_sorted_by(|a, b| a < b) {
        Ok(times)
    } else {
        Err(format!("a frame is answered twice: {times:?}"))
    }
}

fn same(what: &str, found: &[Duration], expected: &[Duration]) -> Result<(), String> {
    if found == expected {
        Ok(())
    } else {
        Err(format!("{what}: the frames {found:?}, not {expected:?}"))
    }
}

/// The range is `start <= t < end`, the grid starts at `start`, and a sample time between two
/// frames picks the one shown then.
pub(super) async fn m1(context: &Context) -> Found {
    let Some(clip) = clip(context) else {
        return Ok(no_clip());
    };
    let times = frame_times(context, clip).await?;
    let [_, second, third, fourth, ..] = *times.as_slice() else {
        return Ok(too_short());
    };
    let between = (second + third) / 2;
    let range = |every, start| Sampling {
        every: wire(every),
        start_offset: wire(start),
        end_offset: wire(fourth),
        max_frames: FRAMES,
    };
    let (found, _) = picked(context, clip, range(FINE, between)).await?;
    same("a start between two frames", &found, &[second, third])?;
    let (found, _) = picked(context, clip, range(FINE, third)).await?;
    same("a start on a frame", &found, &[third])?;
    // A grid counted from zero would have its first sample time on the third frame.
    let (found, _) = picked(context, clip, range(third, between)).await?;
    if found.first() == Some(&second) {
        Ok(Verdict::Passed)
    } else {
        Err(format!(
            "the first sample time is not start_offset: the frames {found:?}"
        ))
    }
}

/// An `every` of zero answers every frame shown in the range.
pub(super) async fn m2(context: &Context) -> Found {
    let Some(clip) = clip(context) else {
        return Ok(no_clip());
    };
    let times = frame_times(context, clip).await?;
    let [_, second, third, ..] = *times.as_slice() else {
        return Ok(too_short());
    };
    let every_frame = |start| Sampling {
        every: wire(Duration::ZERO),
        start_offset: wire(start),
        max_frames: FRAMES,
        ..Sampling::default()
    };
    let (found, _) = picked(context, clip, every_frame(Duration::ZERO)).await?;
    same("every = 0", &found, &times)?;
    let between = (second + third) / 2;
    let (found, _) = picked(context, clip, every_frame(between)).await?;
    let shared = found.len().min(times.len() - 1);
    same("every = 0 from a start", &found[..shared], &times[1..])?;
    Ok(Verdict::Passed)
}

/// What `done` says of the frames before it.
fn done_agrees(done: &VideoDone, last: Option<&Duration>) -> Result<(), String> {
    if done.truncated != done.next_offset.is_some() {
        return Err(format!(
            "`truncated` is {} and `next_offset` is {:?}",
            done.truncated, done.next_offset
        ));
    }
    if done.truncated && done.cut_short.is_some() {
        return Err("`truncated` and `cut_short` are both set".to_owned());
    }
    let duration = time(done.media_duration, "media_duration")?;
    if last.is_some_and(|last| *last >= duration) {
        return Err(format!(
            "the frame at {last:?} is not before media_duration, {duration:?}"
        ));
    }
    Ok(())
}

/// A call that stops at `max_frames` says where to go on, and the calls joined lose and repeat no
/// frame.
pub(super) async fn m3(context: &Context) -> Found {
    let Some(clip) = clip(context) else {
        return Ok(no_clip());
    };
    let times = frame_times(context, clip).await?;
    if times.len() < 3 {
        return Ok(too_short());
    }
    let mut joined = Vec::new();
    let mut start = Some(Duration::ZERO);
    for _ in 0..PARTS {
        let Some(from) = start else { break };
        let part = Sampling {
            every: wire(FINE),
            start_offset: wire(from),
            max_frames: PART_FRAMES,
            ..Sampling::default()
        };
        let (found, done) = picked(context, clip, part).await?;
        done_agrees(&done, found.last())?;
        joined.extend(found);
        start = done
            .next_offset
            .map(|next| time(Some(next), "next_offset"))
            .transpose()?;
    }
    if start.is_none() {
        same("the parts joined", &joined, &times)?;
    } else {
        let shared = joined.len().min(times.len());
        same("the parts joined", &joined, &times[..shared])?;
    }
    Ok(Verdict::Passed)
}

//! The clips of an engine with no card: the file's own frame times and the engine's own choice of
//! frames, and in each a flat picture and one object that stands still. `fake:hold_ms=N`, the
//! conformance kit's word for a held call, holds the clip that begins with it.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use gpu_video::demux;
use gpu_video::facts::ClipFacts;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{self as pb, TrackEnded, TrackedDetection};
use op_vision_server::refusal::Refusal;

use crate::front::vision::clips::frames::{Picked, pick};
use crate::front::vision::clips::{
    ClipAsk, ClipEnd, ClipEvent, ClipEvents, ClipFile, ClipFrame, Clips, ObjectAsk,
};
use crate::front::vision::labels::Labels;
use crate::stub::steering::script;

/// Width and height of the pictures.
const SIZE: (u32, u32) = (96, 64);
const AREA: pb::Box = pb::Box {
    x1: 0.25,
    y1: 0.25,
    x2: 0.5,
    y2: 0.75,
};
const SCORE: f32 = 0.9;
/// The most bytes a clip that steers the stub has.
const MAX_WORDS: u64 = 256;

/// The stand-in for the video service.
#[derive(Debug, Default)]
pub struct StubClips {
    /// The model repository, for the class names of a detector.
    models: Option<PathBuf>,
}

impl StubClips {
    /// The stand-in of an engine over the repository at `models`.
    #[must_use]
    pub fn new(models: Option<PathBuf>) -> Self {
        Self { models }
    }

    /// The class of the object: the first one asked for, else the detector's first.
    fn class_of(&self, asked: &ObjectAsk) -> String {
        let own = || {
            let labels = Labels::of(self.models.as_deref()?, &asked.model).ok()?;
            labels.names().next().map(str::to_owned)
        };
        let named = asked.classes.first().cloned();
        named.or_else(own).unwrap_or_default()
    }
}

/// The hold the clip asks for and its facts.
fn read(clip: &Path) -> Result<(Option<Duration>, Option<ClipFacts>), Refusal> {
    let mut words = Vec::new();
    let opened = File::open(clip).and_then(|file| file.take(MAX_WORDS).read_to_end(&mut words));
    opened.map_err(|_| Refusal::new(Reason::EngineFault))?;
    let steered = script(&words).map_err(|_| Refusal::new(Reason::EngineFault))?;
    let facts = demux::open_clip(clip).and_then(|mut source| source.clip_facts());
    Ok((steered.hold, facts.ok()))
}

/// A flat picture whose shade is of its own time.
fn picture(at_us: i64) -> Option<Bytes> {
    let mut file = Vec::new();
    let mut encoder = png::Encoder::new(&mut file, SIZE.0, SIZE.1);
    encoder.set_color(png::ColorType::Rgb);
    let shade = u8::try_from(at_us / 1000 % 256).unwrap_or(0);
    let pixels = [shade, 120, 60].repeat((SIZE.0 * SIZE.1) as usize);
    let mut writer = encoder.write_header().ok()?;
    writer.write_image_data(&pixels).ok()?;
    writer.finish().ok()?;
    Some(Bytes::from(file))
}

fn events_of(facts: &ClipFacts, picked: Picked, object: Option<(String, bool)>) -> Vec<ClipEvent> {
    let frames = picked.frames.map_or_else(Vec::new, |frames| frames.picked);
    let detection = |class_name: &String| pb::Detection {
        r#box: Some(AREA),
        class_name: class_name.clone(),
        score: SCORE,
    };
    let mut events: Vec<ClipEvent> = frames
        .iter()
        .map(|&at_us| {
            let seen = object.iter().map(|(class, follow)| TrackedDetection {
                track_number: i32::from(*follow),
                detection: Some(detection(class)),
            });
            ClipEvent::Frame(ClipFrame {
                at_us,
                size: SIZE,
                picture: picture(at_us),
                objects: seen.collect(),
            })
        })
        .collect();
    let time = |at_us: i64| {
        let time = Duration::from_micros(at_us.unsigned_abs());
        prost_types::Duration::try_from(time).ok()
    };
    if let (Some((class_name, true)), Some(&first), Some(&last)) =
        (object, frames.first(), frames.last())
    {
        events.push(ClipEvent::Track(TrackEnded {
            track_number: 1,
            class_name,
            start_offset: time(first),
            end_offset: time(last),
            best_offset: time(first),
            best_box: Some(AREA),
            score: SCORE,
            frame_count: i32::try_from(frames.len()).unwrap_or(i32::MAX),
            appearance: None,
        }));
    }
    events.push(ClipEvent::End(ClipEnd {
        decoded: frames.len() as u64,
        next: picked.next,
        cut_us: picked.cut_us,
        end_us: facts.end_us,
    }));
    events
}

#[tonic::async_trait]
impl Clips for StubClips {
    async fn run(&self, clip: ClipFile, ask: ClipAsk) -> Result<ClipEvents, Refusal> {
        let opened = Arc::clone(&clip);
        let read = tokio::task::spawn_blocking(move || read((*opened).as_ref())).await;
        let (hold, facts) = read.map_err(|_| Refusal::new(Reason::EngineFault))??;
        if let Some(hold) = hold {
            tokio::time::sleep(hold).await;
        }
        // a clip that is held is still looked at: its file is there until now
        drop(clip);
        let facts = facts
            .filter(|facts| !facts.frames.is_empty() && facts.orientation.is_some())
            .ok_or_else(|| Refusal::new(Reason::VideoUnreadable))?;
        let object = ask.objects.as_ref();
        let follow = object.is_some_and(|object| object.follow);
        let picked = pick(&facts, &ask.sampling, ask.most, follow);
        let object = object.map(|object| (self.class_of(object), follow));
        let events = events_of(&facts, picked, object);
        Ok(Box::pin(tokio_stream::iter(events.into_iter().map(Ok))))
    }

    async fn finished(&self) {}
}

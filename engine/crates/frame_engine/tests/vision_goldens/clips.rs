//! The clips of the card's engine, with the picture of every frame kept: a test asks layer 1 for the same
//! decoded frame.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use frame_engine::engine::GpuPipeline;
use frame_engine::front::door::Door;
use frame_engine::front::door::metrics::DoorMetrics;
use frame_engine::front::vision::clips::{
    ClipAsk, ClipEvent, ClipEvents, ClipFile, ClipSpool, Clips, Desk, VideoClips,
};
use frame_engine::settings::Settings;
use frame_engine::video::wiring::for_clips;
use op_vision_proto::v1beta1 as pb;
use op_vision_proto::v1beta1::analyze_video_request::Part;
use op_vision_proto::v1beta1::analyze_video_response::Event;
use op_vision_server::refusal::Refusal;
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use tokio_stream::StreamExt;

use super::{Card, call, repository_root};

type Pictures = Arc<Mutex<BTreeMap<i64, Bytes>>>;

/// How an engine takes clips, and the pictures of the last one.
pub struct Taken {
    scratch: TempDir,
    tracker: PathBuf,
    pictures: Pictures,
}

impl Taken {
    pub fn new() -> Self {
        Self {
            scratch: tempfile::tempdir().expect("a folder"),
            tracker: Path::new(env!("CARGO_MANIFEST_DIR")).join("configs/tracker/default.toml"),
            pictures: Pictures::default(),
        }
    }

    pub(super) fn setting(&self, name: &str) -> Option<String> {
        let path = |path: &Path| Some(path.to_str().expect("a UTF-8 path").to_owned());
        match name {
            "OP_FRAME_ENGINE_CLIPS" => Some("true".to_owned()),
            "OP_FRAME_ENGINE_CLIP_DIR" => path(self.scratch.path()),
            // the image has the shipped profiles in a folder of its own
            "OP_VIDEO_TRACKER_PROFILE" => path(&self.tracker),
            _ => None,
        }
    }

    /// The desk as the engine's start makes it, with the pictures kept.
    pub(super) fn desk(&self, settings: &Settings, pipeline: &Arc<GpuPipeline>) -> Desk {
        let spool = ClipSpool::from_settings(&|name| self.setting(name));
        let spool = spool.expect("the settings").expect("the folder");
        let door = Door::open(None, &DoorMetrics::default()).expect("no file to read");
        let serving = VideoClips::serving(spool.root());
        let service = for_clips(settings, pipeline, serving, None, &door);
        let clips = Kept {
            clips: VideoClips::new(service.expect("the service of the clips")),
            pictures: Arc::clone(&self.pictures),
        };
        Desk::new(Arc::new(clips), spool)
    }

    /// Every frame of the clip at `path` as `card` answers it to `asked`, with its picture.
    pub async fn frames(
        &self,
        card: &Card,
        path: &Path,
        asked: pb::VideoStart,
    ) -> Vec<(pb::FrameResult, Bytes)> {
        let what = path.display();
        let clip = std::fs::read(path).unwrap_or_else(|e| panic!("{what}: {e}"));
        let clip = Bytes::from(clip);
        let sha256 = Sha256::digest(&clip);
        let start = pb::VideoStart {
            source: Some(pb::video_start::Source::Upload(pb::ClipUpload {
                size_bytes: i64::try_from(clip.len()).expect("a size"),
                sha256: sha256.iter().map(|b| format!("{b:02x}")).collect(),
            })),
            ..asked
        };
        let mut parts = vec![Part::Start(start)];
        for offset in (0..clip.len()).step_by(1 << 20) {
            parts.push(Part::Chunk(pb::VideoChunk {
                offset_bytes: i64::try_from(offset).expect("an offset"),
                data: clip.slice(offset..clip.len().min(offset + (1 << 20))),
            }));
        }
        parts.push(Part::End(pb::VideoEnd {}));
        let request = |part| pb::AnalyzeVideoRequest { part: Some(part) };
        let parts: Vec<_> = parts.into_iter().map(request).collect();
        self.pictures().clear();
        let mut vision = card.vision();
        let answer = vision.analyze_video(call(tokio_stream::iter(parts))).await;
        let answer = answer.unwrap_or_else(|e| panic!("{what}: {e}"));
        let mut answer = answer.into_inner();
        let (mut frames, mut done) = (Vec::new(), false);
        while let Some(event) = answer.next().await {
            match event.unwrap_or_else(|e| panic!("{what}: {e}")).event {
                Some(Event::Frame(frame)) => {
                    let at = frame.time_offset.expect("a time");
                    let at = at.seconds * 1_000_000 + i64::from(at.nanos) / 1000;
                    let picture = self.pictures().get(&at).cloned();
                    let picture = picture.unwrap_or_else(|| panic!("{what}: no frame at {at} us"));
                    frames.push((frame, picture));
                }
                Some(Event::Done(_)) => done = true,
                _ => {}
            }
        }
        assert!(done, "{what}: a clip ends with its end");
        frames
    }

    fn pictures(&self) -> std::sync::MutexGuard<'_, BTreeMap<i64, Bytes>> {
        self.pictures.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The clips of `OP_VIDEO_TEST_CLIPS` (a list of path and rotation), and the tracked card of printed lines
/// last, whose pictures are stored turned.
pub fn clips() -> Vec<PathBuf> {
    let list = gpu_parity::inputs::required_path("OP_VIDEO_TEST_CLIPS", "a TSV of clip paths");
    let list = std::fs::read_to_string(&list).unwrap_or_else(|e| panic!("{}: {e}", list.display()));
    let paths = list.lines().filter(|line| !line.trim().is_empty());
    let mut paths: Vec<PathBuf> = paths
        .map(|line| PathBuf::from(line.split('\t').next().expect("a path")))
        .collect();
    assert!(!paths.is_empty(), "OP_VIDEO_TEST_CLIPS names no clip");
    paths.push(repository_root().join("tests/fixtures/vision/text_card_turned.mp4"));
    paths
}

impl Card {
    /// [`Card::start`] of an engine that takes clips.
    pub async fn with_clips(models: &Path, preload: &[String], clips: &Taken) -> Self {
        Self::open(models, preload, Some(clips)).await
    }
}

/// The clips of the video service, each frame's picture kept by its time.
struct Kept {
    clips: VideoClips,
    pictures: Pictures,
}

#[tonic::async_trait]
impl Clips for Kept {
    async fn run(&self, clip: ClipFile, ask: ClipAsk) -> Result<ClipEvents, Refusal> {
        let events = self.clips.run(clip, ask).await?;
        let pictures = Arc::clone(&self.pictures);
        Ok(Box::pin(events.map(move |event| {
            if let Ok(ClipEvent::Frame(frame)) = &event
                && let Some(picture) = &frame.picture
            {
                let mut kept = pictures.lock().unwrap_or_else(PoisonError::into_inner);
                kept.insert(frame.at_us, picture.clone());
            }
            event
        })))
    }

    async fn finished(&self) {
        self.clips.finished().await;
    }
}

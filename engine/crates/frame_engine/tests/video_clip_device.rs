//! A clip of the task layer on a card: the same service, the same file and the same frames asked for as a
//! product video and as a clip give the same objects and tracks.
//!
//! Needs a card, a model repository and clips, so the test is `#[ignore]`d and a wave runs it:
//!
//! ```text
//! OP_VIDEO_TEST_MODELS=<repository> OP_VIDEO_TEST_CLIPS=<tsv of path and rotation> CUDA_VISIBLE_DEVICES=2 \
//!   cargo test -p frame_engine --features gpu-tests --test video_clip_device -- --ignored --nocapture
//! ```
//!
//! The list holds a clip with a turned header and one with uneven frame times beside a plain one. A
//! missing input fails the test (`gpu_parity::inputs`).
#![cfg(feature = "gpu-tests")]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use frame_engine::front::vision::clips::{
    ClipAsk, ClipEnd, ClipEvent, ClipFrame, Clips, ObjectAsk, VideoClips,
};
use frame_engine::repository::ModelRepository;
use frame_engine::video::proto::analyse_event::Event;
use frame_engine::video::proto::{AnalyseRequest, Still};
use frame_engine::video::service::VideoService;
use frame_engine::video::wiring::{Resources, build};
use gpu_frame::CallTurn;
use op_vision_proto::v1beta1::{Sampling, TrackEnded};
use tokio_stream::StreamExt;

mod video_rig;

use video_rig::{clips, default_tasks, models_dir, rig, settings, shipped_profiles};

/// Longer than a clip of the list takes.
const LIMIT: Duration = Duration::from_secs(300);
/// A still of every frame of a product video.
const EVERY_FRAME_S: f64 = 1e-6;
/// The boxes are divided by the size of the picture on both sides, and clamped on one.
const NEAR: f32 = 1e-3;

/// The frames, the ended tracks and the end of a clip.
async fn as_clip(
    clips: &VideoClips,
    path: &Path,
    ask: ClipAsk,
) -> (Vec<ClipFrame>, Vec<TrackEnded>, ClipEnd) {
    let mut events = clips
        .run(Arc::new(path.to_owned()), ask)
        .await
        .expect("the clip is taken");
    let (mut frames, mut tracks) = (Vec::new(), Vec::new());
    while let Some(event) = events.next().await {
        match event.expect("an event") {
            ClipEvent::Frame(frame) => frames.push(frame),
            ClipEvent::Track(track) => tracks.push(track),
            ClipEvent::End(end) => return (frames, tracks, end),
        }
    }
    panic!("the clip ended without its end");
}

/// The stills of the same file as a product video, by their microsecond, and its ended tracks.
async fn as_video(
    service: &VideoService,
    request: AnalyseRequest,
) -> (BTreeMap<i64, Still>, usize) {
    let mut events = service
        .run(request, None)
        .await
        .expect("the video is taken");
    let (mut stills, mut tracks) = (BTreeMap::new(), 0);
    while let Some(event) = events.next().await {
        match event.expect("an event").event {
            Some(Event::Still(still)) => {
                stills.insert((still.t_s * 1e6).round() as i64, still);
            }
            Some(Event::WindowEnd(window)) => tracks += window.tracks.len(),
            Some(Event::Refusal(refusal)) => panic!("refused: {refusal:?}"),
            None => {}
        }
    }
    (stills, tracks)
}

fn same(frame: &ClipFrame, still: &Still, path: &Path) {
    let what = format!("{} at {} us", path.display(), frame.at_us);
    assert_eq!(frame.size, (still.width, still.height), "{what}");
    assert_eq!(frame.objects.len(), still.objects.len(), "{what}");
    for (ours, theirs) in frame.objects.iter().zip(&still.objects) {
        let found = ours.detection.as_ref().expect("an object");
        assert_eq!(found.class_name, theirs.class_name, "{what}");
        assert_eq!(ours.track_number, theirs.track_no as i32, "{what}");
        let (a, b) = (found.r#box.expect("a box"), theirs.r#box.expect("a box"));
        let pairs = [(a.x1, b.x1), (a.y1, b.y1), (a.x2, b.x2), (a.y2, b.y2)];
        let near = pairs
            .iter()
            .all(|(a, b)| (a - b.clamp(0.0, 1.0)).abs() < NEAR);
        assert!(near, "{what}: {a:?} and {b:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs a card, OP_VIDEO_TEST_MODELS and OP_VIDEO_TEST_CLIPS"]
async fn a_clip_has_the_objects_and_tracks_of_the_same_file_as_a_product_video() {
    let models = models_dir();
    let rig = rig(&models);
    let list = clips();
    // every clip lies under the folder two levels above the first, as the other video tests have it
    let root = list[0].0.ancestors().nth(2);
    let root = root.expect("a folder two levels up");
    let mut video = settings(root);
    // a clip runs its detector on every frame it answers: here both do on every frame
    video.object_interval = 0;
    let repository = Arc::new(rig.native.repository.clone()) as Arc<dyn ModelRepository>;
    let tasks = default_tasks(&video);
    let loaded = repository.load(&video.object_model).await;
    loaded.expect("the detector loads");
    let resources = Resources {
        parts: rig.parts,
        repository,
        model_dir: models,
        profiles: shipped_profiles(),
        precision: "fp32",
        on_run_end: video_rig::metrics_sink(),
        door: video_rig::open_door(),
    };
    let serving = VideoClips::serving(root.display().to_string());
    let service = build(video, serving, resources).expect("the service of the clips");
    let clips = VideoClips::new(service.clone());
    for (path, rotation) in list {
        let request = AnalyseRequest {
            video_ref: "product".into(),
            path: path.to_string_lossy().into_owned(),
            rotation_deg: rotation,
            duration_s: 10.0,
            frame_rate: 30.0,
            sample_every_s: EVERY_FRAME_S,
            ..tasks.clone()
        };
        let ask = ClipAsk {
            sampling: Sampling {
                every: Some(prost_types::Duration::default()),
                ..Sampling::default()
            },
            most: 10_000,
            objects: Some(ObjectAsk {
                model: tasks.object_model.clone(),
                classes: Vec::new(),
                follow: true,
                encoder: None,
            }),
            turn: CallTurn::default(),
            client: "app".to_owned(),
        };
        let clip = tokio::time::timeout(LIMIT, as_clip(&clips, &path, ask)).await;
        let (frames, tracks, end) = clip.expect("in time");
        let product = tokio::time::timeout(LIMIT, as_video(&service, request)).await;
        let (stills, product_tracks) = product.expect("in time");
        println!(
            "{}: {} frames, {} tracks, {} stills of the product, {end:?}",
            path.display(),
            frames.len(),
            tracks.len(),
            stills.len()
        );
        assert!(!frames.is_empty(), "a clip gives frames");
        assert_eq!((end.cut_us, end.next), (None, None));
        assert!(frames.is_sorted_by_key(|frame| frame.at_us));
        // a clip makes a picture of every frame; the product may leave out one it finds nothing on
        let mut compared = 0;
        for frame in &frames {
            let picture = frame.picture.as_ref().expect("a picture");
            assert!(picture.starts_with(&[0xFF, 0xD8]), "a JPEG");
            if let Some(still) = stills.get(&frame.at_us) {
                same(frame, still, &path);
                compared += 1;
            }
        }
        assert!(compared > 0, "no frame was in both");
        assert_eq!(compared, stills.len(), "the product shows no other frame");
        assert_eq!(tracks.len(), product_tracks);
        assert_eq!(service.running(), 0, "the slot is free");
    }
    clips.finished().await;
}

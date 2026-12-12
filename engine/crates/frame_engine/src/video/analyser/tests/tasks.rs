//! A video runs only the tasks it chose: the models it calls, the frames it converts and the stills it
//! takes follow its task set, not the deployment's defaults.

use super::*;

/// A driver for a video that runs the object detector, the face detector, both or neither, over
/// `config` (whose object detector is dropped for a video that runs none), with its own `Log`.
fn driver_for(
    objects: bool,
    want_faces: bool,
    mut config: AnalyserConfig,
    sample_every_s: f64,
) -> (Driver, Arc<Mutex<Log>>) {
    if !objects {
        config.objects = None;
        config.labels.clear();
    }
    let log = Arc::new(Mutex::new(Log::default()));
    let stub = Stub {
        log: Arc::clone(&log),
        objects: vec![PERSON],
        face_score: 0.9,
        fail_load: false,
        fail_stills: Vec::new(),
        step: 0,
    };
    let request = AnalyseRequest {
        want_faces,
        sample_every_s,
        run_objects: objects,
        ..AnalyseRequest::default()
    };
    (
        Driver::new(stub, Arc::new(config), &request).expect("an analyser"),
        log,
    )
}

/// A frame `n` half seconds into the video.
fn frame_at_half_seconds(n: i64) -> DecodedFrame {
    DecodedFrame {
        pts_us: n * 500_000,
        ..frame()
    }
}

#[test]
fn each_video_calls_only_the_models_of_its_task_set_and_each_has_its_own_log() {
    // four videos, one driver each, as the service runs them side by side: the calls one makes
    // are never another's, and a video that chose a model alone is the only one that calls it
    let sets = [(false, false), (true, false), (true, true), (false, true)];
    let mut drivers: Vec<_> = sets
        .iter()
        .map(|&(objects, faces)| driver_for(objects, faces, (*config(0)).clone(), 0.0))
        .collect();
    for n in 0..3 {
        for (driver, _) in &mut drivers {
            driver.observe(&frame_at_half_seconds(n)).expect("observes");
        }
    }
    let models = |i: usize| drivers[i].1.lock().expect("log").models.clone();
    assert!(models(0).is_empty(), "no task: no model call");
    assert_eq!(models(1), ["yolo"; 3]);
    assert_eq!(
        models(2),
        ["yolo", "scrfd", "yolo", "scrfd", "yolo", "scrfd"]
    );
    assert_eq!(models(3), ["scrfd"; 3]);
}

#[test]
fn a_video_with_no_detector_converts_a_frame_only_for_a_due_still_and_runs_no_tracker() {
    // the shipped tracker is the correlation filter: with a detector every frame is converted
    // for it; with none there is nothing to track
    let shipped = (*visual_config(0)).clone();
    let (mut with, with_log) = driver_for(true, false, shipped.clone(), 1.0);
    let (mut without, without_log) = driver_for(false, false, shipped, 1.0);
    let mut stills = Vec::new();
    for n in 0..6 {
        let frame = frame_at_half_seconds(n);
        with.observe(&frame).expect("observes");
        stills.push(without.observe(&frame).expect("observes").still);
    }
    assert_eq!(
        with_log.lock().expect("log").loads,
        6,
        "a video with a detector converts every frame for its tracker"
    );
    let without_log = without_log.lock().expect("log");
    assert_eq!(
        without_log.loads, 3,
        "frames at 0, 1 and 2 s are due; the three between are not converted"
    );
    assert_eq!(without_log.encodes, 3);
    assert!(without_log.models.is_empty());
    assert_eq!(
        stills
            .iter()
            .map(|s| *s == StillOutcome::Encoded)
            .collect::<Vec<_>>(),
        [true, false, true, false, true, false],
        "a still at every mark, from the first shown frame at or after it"
    );
}

#[test]
fn a_video_with_no_detector_has_no_boxes_and_never_an_inferred_frame() {
    let (mut a, _) = driver_for(false, false, (*config(0)).clone(), 1.0);
    for n in 0..4 {
        let seen = a.observe(&frame_at_half_seconds(n)).expect("observes");
        assert!(!seen.obs.inferred);
        assert!(seen.obs.objects.is_empty());
    }
}

#[test]
fn the_face_class_follows_the_labels_of_the_video() {
    let face_class = |objects: bool| {
        let (mut a, _) = driver_for(objects, true, (*config(0)).clone(), 0.0);
        (0..4)
            .find_map(|n| {
                a.observe(&frame_at_half_seconds(n))
                    .expect("observes")
                    .obs
                    .objects
                    .iter()
                    .find(|b| b.source == Source::Faces && b.target_id.is_some())
                    .map(|b| b.class_id)
            })
            .expect("the face is tracked")
    };
    assert_eq!(face_class(true), 2, "one past the two object classes");
    assert_eq!(face_class(false), 0, "a video with no object classes");
}

//! Ported from the C++ engine's `core_window_test.cpp` and `core_track_test.cpp`: the same frames
//! (the `--record-meta` fixtures under `tests/fixtures/video/`), the same expectations.

use std::path::Path;

use serde::Deserialize;

use gpu_track::appearance::Feature;

use super::*;

const SHADOW_AGE: u32 = 30;
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/video");

#[derive(Deserialize)]
struct RecObject {
    id: Option<u64>,
    parent: Option<u64>,
    gie: i32,
    class: i32,
    ltwh: [f32; 4],
    conf: f32,
}

#[derive(Deserialize)]
struct Rec {
    t: f64,
    w: u32,
    h: u32,
    inferred: bool,
    still: String,
    objects: Vec<RecObject>,
    terminated: Vec<u64>,
}

impl Rec {
    fn frame(&self) -> FrameObs {
        FrameObs {
            t_s: self.t,
            size: FrameSize {
                width: self.w,
                height: self.h,
            },
            inferred: self.inferred,
            objects: self
                .objects
                .iter()
                .map(|o| ObjectObs {
                    target_id: o.id,
                    parent_target_id: o.parent,
                    source: if o.gie == 2 {
                        Source::Faces
                    } else {
                        Source::Objects
                    },
                    class_id: o.class,
                    left: o.ltwh[0],
                    top: o.ltwh[1],
                    width: o.ltwh[2],
                    height: o.ltwh[3],
                    confidence: o.conf,
                })
                .collect(),
            terminated: o_ids(&self.terminated),
            decode_errors: 0,
            ..FrameObs::default()
        }
    }
}

fn o_ids(ids: &[u64]) -> Vec<u64> {
    ids.to_vec()
}

fn fixture(name: &str) -> Vec<Rec> {
    let text = std::fs::read_to_string(Path::new(FIXTURES).join(name)).expect("the fixture exists");
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("a fixture line is a record"))
        .collect()
}

fn labels() -> Vec<String> {
    let mut labels = vec!["other".to_owned(); 80];
    labels[0] = "person".into();
    labels[2] = "car".into();
    labels[16] = "dog".into();
    labels
}

fn request(every_s: f64, max_stills: u32, want_faces: bool) -> AnalyseRequest {
    AnalyseRequest {
        video_ref: "clip".into(),
        sample_every_s: every_s,
        max_stills,
        want_faces,
        ..AnalyseRequest::default()
    }
}

/// A window builder and the still schedule the analysis side keeps for the same request.
struct Replay {
    b: WindowBuilder,
    schedule: StillSchedule,
}

impl Replay {
    fn new(b: WindowBuilder, req: &AnalyseRequest) -> Self {
        Self {
            b,
            schedule: StillSchedule::new(req.sample_every_s, req.max_stills),
        }
    }
}

impl std::ops::Deref for Replay {
    type Target = WindowBuilder;

    fn deref(&self) -> &WindowBuilder {
        &self.b
    }
}

impl std::ops::DerefMut for Replay {
    fn deref_mut(&mut self) -> &mut WindowBuilder {
        &mut self.b
    }
}

fn builder(req: &AnalyseRequest) -> Replay {
    Replay::new(
        WindowBuilder::new(req, labels(), SHADOW_AGE)
            .expect("the default expiry exceeds the shadow age"),
        req,
    )
}

/// Plays frames as the pipeline does: a still where the schedule has one due (a recorded
/// "skipped" stays skipped), the schedule told the outcome, then the end of the stream.
fn replay(frames: &[(FrameObs, bool)], r: &mut Replay) -> Vec<Event> {
    let mut events = Vec::new();
    for (frame, skipped) in frames {
        let outcome = match (r.schedule.due(frame.t_s, frame.inferred), skipped) {
            (true, true) => StillOutcome::Skipped,
            (true, false) => StillOutcome::Encoded,
            (false, _) => StillOutcome::None,
        };
        match outcome {
            StillOutcome::Encoded => r.schedule.taken(frame.t_s),
            StillOutcome::Skipped => r.schedule.skipped(frame.t_s),
            StillOutcome::None => {}
        }
        let jpeg = if outcome == StillOutcome::Encoded {
            b"jpeg".to_vec()
        } else {
            Vec::new()
        };
        events.extend(r.b.add_frame(frame, outcome, jpeg));
    }
    events.extend(r.b.finish());
    events
}

fn recorded(name: &str) -> Vec<(FrameObs, bool)> {
    fixture(name)
        .iter()
        .map(|r| (r.frame(), r.still == "skipped"))
        .collect()
}

fn plain(step_s: f64, end_s: f64) -> Vec<(FrameObs, bool)> {
    let mut out = Vec::new();
    let mut i = 0_u32;
    while f64::from(i) * step_s <= end_s + 1e-9 {
        out.push((
            FrameObs {
                t_s: f64::from(i) * step_s,
                size: FrameSize {
                    width: 1920,
                    height: 1080,
                },
                inferred: true,
                ..FrameObs::default()
            },
            false,
        ));
        i += 1;
    }
    out
}

fn windows(events: &[Event]) -> Vec<&WindowEnd> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::WindowEnd(w) => Some(w),
            Event::Still(_) => None,
        })
        .collect()
}

fn stills(events: &[Event]) -> Vec<&Still> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Still(s) => Some(s),
            Event::WindowEnd(_) => None,
        })
        .collect()
}

fn counters(w: &WindowEnd) -> &WindowCounters {
    w.counters.as_ref().expect("a window carries counters")
}

#[test]
fn a_window_closes_at_sixty_seconds_of_media() {
    let mut b = builder(&request(1.0, 0, true));
    let events = replay(&plain(1.0, 130.0), &mut b);
    let w = windows(&events);
    assert_eq!(w.len(), 3);
    assert_eq!(w[0].window_no, 1);
    assert!((w[0].start_s - 0.0).abs() < 1e-9 && (w[0].end_s - 59.0).abs() < 1e-9);
    assert_eq!(counters(w[0]).stills, 60);
    assert_eq!(counters(w[0]).frames_decoded, 60);
    assert!((w[1].start_s - 60.0).abs() < 1e-9);
    assert!(!w[1].done);
    assert!((w[2].end_s - 130.0).abs() < 1e-9);
    assert!(w[2].done);
}

#[test]
fn a_window_closes_at_sixty_four_stills() {
    let mut b = builder(&request(0.25, 0, true));
    let events = replay(&plain(0.25, 40.0), &mut b);
    let w = windows(&events);
    assert_eq!(w.len(), 3);
    assert_eq!(counters(w[0]).stills, WINDOW_MAX_STILLS);
    assert!((w[0].end_s - 15.75).abs() < 1e-9);
    assert!((w[1].start_s - 16.0).abs() < 1e-9);
    assert_eq!(counters(w[1]).stills, WINDOW_MAX_STILLS);
    assert!(w[2].done);
}

#[test]
fn a_still_never_follows_its_window_end() {
    let mut b = builder(&request(0.5, 0, true));
    let events = replay(&plain(0.1, 150.0), &mut b);
    let mut pending: Vec<f64> = Vec::new();
    let mut done = false;
    for e in &events {
        assert!(!done, "an event followed the last window");
        match e {
            Event::Still(s) => pending.push(s.t_s),
            Event::WindowEnd(w) => {
                for t in pending.drain(..) {
                    assert!(t >= w.start_s && t <= w.end_s, "{t} outside {w:?}");
                }
                done = w.done;
            }
        }
    }
    assert!(done && pending.is_empty());
}

#[test]
fn a_track_ended_in_window_two_is_listed_there_once() {
    let mut b = builder(&request(5.0, 0, true));
    let events = replay(&recorded("tracks_two_windows.jsonl"), &mut b);
    let w = windows(&events);
    assert_eq!(w.len(), 2);
    // Window 1: the person (first sight, track 1) ended by the tracker at 8 s.
    assert_eq!(w[0].tracks.len(), 1);
    let person = &w[0].tracks[0];
    assert_eq!((person.track_no, person.class_name.as_str()), (1, "person"));
    assert!((person.start_s - 0.0).abs() < 1e-9 && (person.end_s - 5.0).abs() < 1e-9);
    assert_eq!(person.n_frames, 6);
    // Window 2: the car ended at 66 s (listed once although the tracker listed it twice), then
    // the dog, live at the end of the stream, ended in the last window.
    assert_eq!(w[1].tracks.len(), 2);
    assert_eq!(
        (w[1].tracks[0].track_no, w[1].tracks[0].class_name.as_str()),
        (2, "car")
    );
    assert!((w[1].tracks[0].end_s - 65.0).abs() < 1e-9);
    assert_eq!(
        (w[1].tracks[1].track_no, w[1].tracks[1].class_name.as_str()),
        (3, "dog")
    );
    assert!(w[1].done);
}

#[test]
fn track_numbers_restart_at_one_per_request() {
    for run in 0..2 {
        let mut b = builder(&request(5.0, 0, true));
        let events = replay(&recorded("tracks_two_windows.jsonl"), &mut b);
        assert_eq!(windows(&events)[0].tracks[0].track_no, 1, "run {run}");
    }
}

#[test]
fn a_face_carries_its_persons_track() {
    let mut b = builder(&request(1.0, 0, true));
    let events = replay(&recorded("tracks_two_windows.jsonl"), &mut b);
    let all = stills(&events);
    assert!(all.len() > 2);
    let at2 = all[2];
    assert!((at2.t_s - 2.0).abs() < 1e-9);
    assert_eq!(at2.faces.len(), 1);
    assert_eq!(
        (at2.faces[0].class_name.as_str(), at2.faces[0].track_no),
        ("face", 1)
    );
    assert_eq!(at2.objects.len(), 1);
    assert_eq!(at2.objects[0].track_no, 1);
}

#[test]
fn classes_and_faces_follow_the_request() {
    let mut req = request(1.0, 0, false);
    req.classes.push("car".into());
    let mut b = builder(&req);
    let events = replay(&recorded("tracks_two_windows.jsonl"), &mut b);
    let all = stills(&events);
    assert_eq!(all.len(), 71);
    for s in all {
        assert!(s.faces.is_empty());
        for o in &s.objects {
            assert_eq!((o.class_name.as_str(), o.track_no), ("car", 1));
        }
    }
}

#[test]
fn boxes_of_a_rotated_clip_are_in_the_displayed_frame() {
    let mut b = builder(&request(1.0, 0, true));
    let events = replay(&recorded("rot90.jsonl"), &mut b);
    let all = stills(&events);
    assert_eq!(all.len(), 1);
    assert_eq!((all[0].width, all[0].height), (1080, 1920));
    assert_eq!(all[0].objects.len(), 1);
    let bx = all[0].objects[0].r#box.expect("a box");
    assert_eq!((bx.x1, bx.y1, bx.x2, bx.y2), (0.5, 0.5, 1.0, 1.0));
}

#[test]
fn a_still_is_on_an_inferred_frame() {
    let mut b = builder(&request(0.5, 0, true));
    let frames = recorded("interval.jsonl");
    let events = replay(&frames, &mut b);
    let all = stills(&events);
    assert_eq!(all.len(), 4);
    // Marks at 0, 0.5, 1.0, 1.5: 0.5 and 1.5 fall on frames without detections, so the still
    // waits for the next inferred frame.
    let times: Vec<f64> = all.iter().map(|s| s.t_s).collect();
    for (got, want) in times.iter().zip([0.0, 0.6, 1.0, 1.6]) {
        assert!((got - want).abs() < 1e-9, "{times:?}");
    }
    for s in all {
        let frame = frames
            .iter()
            .find(|(f, _)| (f.t_s - s.t_s).abs() < 1e-9)
            .expect("a frame at the still's time");
        assert!(frame.0.inferred, "{}", s.t_s);
    }
}

#[test]
fn a_video_with_no_detector_takes_a_still_from_the_first_shown_frame_at_or_after_each_mark() {
    // the default schedule takes only inferred frames; a video with no detector has none
    let with_detector = StillSchedule::new(1.0, 0);
    assert!(!with_detector.due(0.0, false));
    assert!(with_detector.due(0.0, true));
    let mut none = StillSchedule::at_any_frame(1.0, 2);
    let mut taken = Vec::new();
    for t in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0] {
        if none.due(t, false) {
            none.taken(t);
            taken.push(t);
        }
    }
    assert_eq!(taken, [0.0, 1.0], "a mark per second, at most max_stills");
    assert!(
        !StillSchedule::at_any_frame(0.0, 0).due(5.0, false),
        "no interval, no still"
    );
}

#[test]
fn max_stills_and_skipped_stills() {
    let mut b = builder(&request(1.0, 3, true));
    let mut frames = plain(1.0, 10.0);
    frames[1].1 = true;
    let events = replay(&frames, &mut b);
    let w = windows(&events);
    assert_eq!(w.len(), 1);
    assert_eq!(counters(w[0]).stills, 3);
    assert_eq!(counters(w[0]).stills_skipped, 1);
    assert_eq!(stills(&events).len(), 3);
}

#[test]
fn a_video_with_no_frame_has_no_last_window_and_a_refusal_ends_the_request() {
    let mut b = builder(&request(1.0, 0, true));
    assert!(b.finish().is_none());
    assert_eq!(b.frames_seen(), 0);
    b.refuse();
    assert!(b.closed());
    assert!(replay(&plain(1.0, 3.0), &mut b).is_empty());
}

#[test]
fn the_decoder_is_named_in_every_window() {
    let mut b = builder(&request(1.0, 0, true));
    b.set_decoder("nvdec");
    let events = replay(&plain(1.0, 70.0), &mut b);
    for w in windows(&events) {
        assert_eq!(counters(w).decoder, "nvdec");
    }
}

fn sighting(obs: &ObjectObs, target_id: u64, t_s: f64, detected: bool) -> Sighting<'_> {
    Sighting {
        target_id,
        class_name: "person",
        t_s,
        obs,
        detected,
        frame: FrameSize {
            width: 1920,
            height: 1080,
        },
    }
}

fn person(left: f32) -> ObjectObs {
    ObjectObs {
        target_id: Some(7),
        parent_target_id: None,
        source: Source::Objects,
        class_id: 0,
        left,
        top: 100.0,
        width: 200.0,
        height: 300.0,
        confidence: 0.9,
    }
}

#[test]
fn the_expiry_must_exceed_the_shadow_age() {
    assert!(TrackBook::new(30, 30).is_err());
    assert!(TrackBook::new(31, 30).is_ok());
    assert!(WindowBuilder::with_expiry(&request(1.0, 0, true), labels(), 30, 30).is_err());
}

#[test]
fn tracks_number_in_order_of_first_sight_and_end_once() {
    let mut book = TrackBook::new(31, 30).expect("expiry above shadow age");
    let o = person(100.0);
    assert_eq!(book.observe(&sighting(&o, 5000, 0.0, true), 1), 1);
    assert_eq!(book.observe(&sighting(&o, 42, 0.0, true), 1), 2);
    assert_eq!(book.observe(&sighting(&o, 5000, 0.1, true), 2), 1);
    assert!(book.end(42, None).is_some());
    assert!(book.end(42, None).is_none());
    assert!(book.end(999, None).is_none());
}

#[test]
fn the_safety_net_ends_a_track_after_the_expiry() {
    let mut book = TrackBook::new(31, 30).expect("expiry above shadow age");
    book.observe(&sighting(&person(100.0), 7, 0.0, true), 1);
    assert!(book.reap(32).is_empty());
    let ended = book.reap(33);
    assert_eq!(ended.len(), 1);
    assert_eq!(ended[0].track_no, 1);
    assert_eq!(book.live(), 0);
}

#[test]
fn the_best_box_is_a_detection_away_from_the_edges() {
    let mut book = TrackBook::new(31, 30).expect("expiry above shadow age");
    book.observe(&sighting(&person(0.0), 7, 0.0, true), 1); // touches the left edge
    book.observe(&sighting(&person(500.0), 7, 1.0, true), 2); // inside
    book.observe(&sighting(&person(700.0), 7, 2.0, false), 3); // a tracker box, not a detection
    let ended = book.end(7, None).expect("live");
    assert!((ended.best_t_s - 1.0).abs() < 1e-9);
    assert!((ended.best_box.expect("a best box").x1 - 500.0 / 1920.0).abs() < 1e-6);
    assert!((ended.score - 0.9).abs() < 1e-6);
    assert_eq!(ended.n_frames, 3);
}

fn rule(source: VectorSource, model: &str) -> VectorRule {
    VectorRule {
        source,
        model: model.to_owned(),
    }
}

/// `person` has its vector from the gallery of `pe_crop`, `car` from a crop of `pe_crop`; `dog` has none.
fn vector_book() -> TrackBook {
    let vectors = TrackVectors::new([
        ("person".to_owned(), rule(VectorSource::Gallery, "pe_crop")),
        ("car".to_owned(), rule(VectorSource::CropEncoder, "pe_crop")),
    ]);
    let mut book = TrackBook::new(31, 30).expect("expiry above shadow age");
    book.rules = vectors;
    book
}

fn sighting_of<'a>(
    class_name: &'a str,
    o: &'a ObjectObs,
    target_id: u64,
    t_s: f64,
) -> Sighting<'a> {
    Sighting {
        class_name,
        ..sighting(o, target_id, t_s, true)
    }
}

#[test]
fn an_ended_track_of_a_gallery_group_carries_the_trackers_summary_else_its_latest_feature_and_the_model()
 {
    let feature = |x: f32, y: f32| Feature::new(vec![x, y], 2).expect("a feature");
    let mut book = vector_book();
    let o = person(100.0);
    for target in [7, 8, 9] {
        book.observe(&sighting_of("person", &o, target, 0.0), 1);
    }
    book.observe_feature(7, &feature(1.0, 0.0));
    book.observe_feature(8, &feature(0.0, 1.0));
    book.observe_feature(8, &feature(1.0, 1.0));
    // the tracker's own summary wins over the latest feature; a target with none gives no vector
    let first = book.end(7, Some(feature(0.0, 1.0))).expect("live");
    let second = book.end(8, None).expect("live");
    let third = book.end(9, None).expect("live");
    assert_eq!(first.appearance, feature(0.0, 1.0).as_slice());
    assert_eq!(second.appearance, feature(1.0, 1.0).as_slice());
    assert_eq!(first.appearance_model, "pe_crop");
    assert_eq!(second.appearance_model, "pe_crop");
    assert!(third.appearance.is_empty() && third.appearance_model.is_empty());
}

#[test]
fn a_track_of_a_crop_encoder_group_carries_the_crop_vector_never_the_reid_feature() {
    let feature = |x: f32, y: f32, z: f32| Feature::new(vec![x, y, z], 3).expect("a feature");
    let mut book = vector_book();
    let o = person(100.0);
    book.observe(&sighting_of("car", &o, 7, 0.0), 1);
    book.observe_feature(7, &Feature::new(vec![1.0, 0.0], 2).expect("a feature"));
    book.observe_vector(7, &feature(1.0, 0.0, 0.0));
    book.observe_vector(7, &feature(0.0, 0.0, 1.0));
    let ended = book
        .end(7, Some(Feature::new(vec![0.0, 1.0], 2).expect("a feature")))
        .expect("live");
    assert_eq!(ended.appearance, [0.0, 0.0, 1.0], "the latest crop vector");
    assert_eq!(ended.appearance_model, "pe_crop");
}

#[test]
fn a_track_whose_class_has_no_rule_or_no_vector_leaves_both_fields_empty() {
    let mut book = vector_book();
    let o = person(100.0);
    book.observe(&sighting_of("dog", &o, 7, 0.0), 1);
    book.observe(&sighting_of("car", &o, 8, 0.0), 1);
    book.observe_feature(7, &Feature::new(vec![1.0, 0.0], 2).expect("a feature"));
    // a crop-encoder track that was never cropped has no vector, and then no model
    for target in [7, 8] {
        let ended = book.end(target, None).expect("live");
        assert!(ended.appearance.is_empty(), "{target}");
        assert!(ended.appearance_model.is_empty(), "{target}");
    }
}

#[test]
fn rotation_gives_the_displayed_frame() {
    let coded = FrameSize {
        width: 1920,
        height: 1080,
    };
    let shown = displayed_size(coded, 90);
    assert_eq!((shown.width, shown.height), (1080, 1920));
    assert_eq!(displayed_size(coded, 180), coded);
    assert_eq!(displayed_size(coded, 270).width, 1080);
    assert_eq!(displayed_size(coded, -90).width, 1080);
    assert_eq!(displayed_size(coded, 45), coded, "not a right angle: none");
    let b = normalise_box(-10.0, 960.0, 540.0, 2000.0, shown);
    assert_eq!((b.x1, b.y1, b.y2), (0.0, 0.5, 1.0));
    assert!((b.x2 - 530.0 / 1080.0).abs() < 1e-6);
}

const fn size(width: u32, height: u32) -> FrameSize {
    FrameSize { width, height }
}

// set V's gpmf-parser__hero5.mp4: an H.264 picture coded 864x480 with no SPS cropping, shown at the
// 854x480 of its MP4 sample entry.
#[test]
fn a_container_size_on_the_same_macroblock_grid_crops_the_decoded_frame() {
    let fit = fit_to_container(size(864, 480), size(854, 480), 0).expect("a fit");
    assert_eq!((fit.crop, fit.shown), (size(854, 480), size(854, 480)));
    let rows = fit_to_container(size(1920, 1088), size(1920, 1080), 0).expect("a fit");
    assert_eq!(rows.crop, size(1920, 1080));
}

#[test]
fn the_crop_is_in_decoded_pixels_and_the_shown_size_is_turned() {
    for rotation in [90, 270, -90] {
        let fit = fit_to_container(size(864, 480), size(854, 480), rotation).expect("a fit");
        assert_eq!((fit.crop, fit.shown), (size(854, 480), size(480, 854)));
    }
    let half = fit_to_container(size(864, 480), size(854, 480), 180).expect("a fit");
    assert_eq!(half.shown, size(854, 480));
}

#[test]
fn no_crop_when_the_container_adds_nothing_or_names_another_size() {
    assert!(fit_to_container(size(1920, 1080), size(1920, 1080), 0).is_none());
    assert!(fit_to_container(size(864, 480), size(0, 0), 0).is_none());
    assert!(fit_to_container(size(0, 0), size(854, 480), 0).is_none());
    // larger than the decoded frame: nothing to cut
    assert!(fit_to_container(size(848, 480), size(854, 480), 0).is_none());
    assert!(fit_to_container(size(864, 480), size(854, 482), 0).is_none());
    // off the decoded frame's 16-pixel grid: another size (a scaled track), not padding
    assert!(fit_to_container(size(1920, 1080), size(1280, 720), 0).is_none());
    assert!(fit_to_container(size(864, 480), size(846, 480), 0).is_none());
}

#[test]
fn the_displayed_frame_of_a_decoded_one_is_cut_then_turned() {
    // NVDEC's display rectangle of a 1920x1080 phone clip coded 1920x1088, rotated a quarter turn
    let g = frame_geometry((0, 0, 1920, 1080), size(1920, 1080), 90);
    assert_eq!((g.left, g.top, g.width, g.height), (0, 0, 1920, 1080));
    assert_eq!(g.shown, size(1080, 1920));
    // a codec crop that leaves 1920x1078 (set V's phone clips) and a container that agrees
    let g = frame_geometry((0, 0, 1920, 1078), size(1920, 1078), 0);
    assert_eq!(g.shown, size(1920, 1078));
    // the container fit on top of a display rectangle that kept the padding
    let g = frame_geometry((0, 0, 864, 480), size(854, 480), 270);
    assert_eq!((g.width, g.height, g.shown), (854, 480, size(480, 854)));
    // a display rectangle with an offset keeps it
    let g = frame_geometry((8, 4, 1928, 1084), size(0, 0), 0);
    assert_eq!((g.left, g.top, g.width, g.height), (8, 4, 1920, 1080));
}

/// `maxShadowTrackingAge` of the shipped tracker configuration.
const MAX_SHADOW_AGE: u32 = 51;

/// Frames 0 and `gap` carry target 7; the detectors run on every `step`-th frame.
fn track_numbers_over_a_gap(step: usize, gap: usize) -> Vec<u32> {
    track_numbers_over_a_gap_with(step, gap, MAX_SHADOW_AGE)
}

/// As [`track_numbers_over_a_gap`] over a tracker whose shadow age is `shadow` counted frames.
fn track_numbers_over_a_gap_with(step: usize, gap: usize, shadow: u32) -> Vec<u32> {
    let req = request(1.0e9, 0, false);
    let mut b = Replay::new(
        WindowBuilder::new(&req, labels(), shadow).expect("the expiry is set above the shadow age"),
        &req,
    );
    let frames: Vec<(FrameObs, bool)> = (0..=gap)
        .map(|i| {
            let objects = if i == 0 || i == gap {
                vec![person(100.0)]
            } else {
                Vec::new()
            };
            (
                FrameObs {
                    t_s: i as f64 / 30.0,
                    size: size(1920, 1080),
                    inferred: i % step == 0,
                    objects,
                    ..FrameObs::default()
                },
                false,
            )
        })
        .collect();
    let events = replay(&frames, &mut b);
    windows(&events)
        .iter()
        .flat_map(|w| w.tracks.iter().map(|t| t.track_no))
        .collect()
}

#[test]
fn a_target_unseen_for_the_whole_shadow_age_of_detector_frames_stays_one_track_at_any_interval() {
    // The tracker holds a target in shadow for 51 detector frames; at interval 2 that is 153 frames
    // and at interval 4 it is 255, and the safety net (150), counted in frames, ended it first and
    // split the object.
    for step in [1, 2, 3, 5] {
        let gap = step * usize::try_from(MAX_SHADOW_AGE).expect("fits");
        assert_eq!(
            track_numbers_over_a_gap(step, gap),
            vec![1],
            "interval {} (gap {gap} frames)",
            step - 1
        );
    }
}

#[test]
fn a_target_unseen_for_more_than_the_expiry_in_detector_frames_is_ended_and_comes_back_new() {
    let gap = usize::try_from(TRACK_EXPIRY_FRAMES).expect("fits") * 3 + 6;
    assert_eq!(track_numbers_over_a_gap(3, gap), vec![1, 2]);
}

#[test]
fn a_shadow_age_above_the_default_expiry_raises_the_expiry_and_keeps_one_track() {
    // Faces on every frame and objects at interval 2: an object target's 51 frames of shadow
    // tracking are counted in object-detector frames, 153 of the frames a detector ran on, more
    // than the default expiry of 150; the net must not refuse the tracker or split the object.
    let shadow = MAX_SHADOW_AGE * 3;
    assert!(shadow > TRACK_EXPIRY_FRAMES);
    assert_eq!(
        track_numbers_over_a_gap_with(1, usize::try_from(shadow).expect("fits"), shadow),
        vec![1]
    );
}

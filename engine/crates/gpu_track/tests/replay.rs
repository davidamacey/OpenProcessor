//! Replay tests in the pattern of `engine/video_engine/tests/core_replay.hpp`: recorded frames
//! (the `--record-meta` JSON line form, one line per frame) are played through the tracker with no
//! GPU, and the tracks it makes are compared with the ids the records carry.
//!
//! The same reader plays a `DeepStream` capture of the video gate (plan section 9.3): there the
//! record's ids are `DeepStream`'s targets and the comparison is the gate's; here the fixtures are
//! synthetic and their ids are ground truth.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::path::Path;

use gpu_track::BBox;
use gpu_track::appearance::Feature;
use gpu_track::classes::ClassTrackers;
use gpu_track::config::{RECOVERY_MAX_AGE, ReidType, TrackerConfig};
use gpu_track::dcf::{CpuBackend, Dcf, DcfParams};
use gpu_track::lifecycle::{ExpiryNet, TRACK_EXPIRY_FRAMES};
use gpu_track::profile::Profile;
use gpu_track::sort::{Detection, FrameResult, SortTracker, StepError};
use gpu_track::visual::{Localization, ResponseMap, Visual};
use serde::Deserialize;

const SHIPPED_CONFIG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../video_engine/configs/tracker_nvdcf_perf.yml"
);
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

#[derive(Deserialize)]
struct Object {
    id: Option<u64>,
    parent: Option<u64>,
    gie: i32,
    class: i32,
    ltwh: [f32; 4],
    conf: f32,
    /// The appearance vector of the objects of fixtures that carry one.
    feat: Option<[f32; 4]>,
}

#[derive(Deserialize)]
struct Record {
    inferred: bool,
    objects: Vec<Object>,
    terminated: Vec<u64>,
}

fn fixture(name: &str) -> Vec<Record> {
    let text =
        std::fs::read_to_string(Path::new(FIXTURES).join(name)).expect("the fixture is readable");
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("a fixture line is a record"))
        .collect()
}

/// The object detector's boxes of a frame (a secondary detector's faces and the tracker's own
/// boxes on skipped frames are not detections).
fn detector_objects(record: &Record) -> impl Iterator<Item = &Object> {
    record
        .objects
        .iter()
        .filter(|o| o.gie == 1 && o.parent.is_none() && o.conf >= 0.0)
}

/// The appearance feature of each detection of [`detections`], `None` where the fixture has none.
fn features(record: &Record) -> Vec<Option<Feature>> {
    detector_objects(record)
        .map(|o| o.feat.and_then(|f| Feature::new(f.to_vec(), 4).ok()))
        .collect()
}

fn detections(record: &Record) -> Vec<(Detection, Option<u64>)> {
    detector_objects(record)
        .map(|o| {
            let [l, t, w, h] = o.ltwh;
            (
                Detection {
                    bbox: BBox::new(l, t, w, h),
                    class_id: o.class,
                    confidence: o.conf,
                },
                o.id,
            )
        })
        .collect()
}

/// What a replay found: our id for each reference id and the frames the tracker ended targets in.
#[derive(Default, Debug, PartialEq)]
struct Outcome {
    /// reference id -> our ids in order of first appearance.
    ours_of: BTreeMap<u64, Vec<u64>>,
    /// our id -> reference ids it was linked to.
    refs_of: BTreeMap<u64, BTreeSet<u64>>,
    /// (frame, our id) of every termination.
    terminated: Vec<(usize, u64)>,
    /// Reports per frame: our ids.
    reported: Vec<Vec<u64>>,
}

impl Outcome {
    /// Changes of our id along a reference id's life, summed over reference ids.
    fn id_switches(&self) -> usize {
        self.ours_of.values().map(|v| v.len() - 1).sum()
    }

    /// Our ids that carry more than one reference id.
    fn merges(&self) -> usize {
        self.refs_of.values().filter(|r| r.len() > 1).count()
    }

    fn reference_of(&self, ours: u64) -> Option<u64> {
        self.refs_of
            .get(&ours)
            .and_then(|r| r.iter().next().copied())
    }
}

fn replay(records: &[Record], config: &TrackerConfig) -> Outcome {
    let mut tracker = SortTracker::new(config.clone());
    drive(records, |record, dets| {
        if record.inferred {
            let plain: Vec<Detection> = dets.iter().map(|(d, _)| *d).collect();
            tracker.step(&plain)
        } else {
            tracker.step_predict_only()
        }
    })
}

/// Plays the records through `step`, which returns the tracker's frame for one record and its
/// detections, and collects what the comparison needs.
fn drive(
    records: &[Record],
    mut step: impl FnMut(&Record, &[(Detection, Option<u64>)]) -> FrameResult,
) -> Outcome {
    let mut out = Outcome::default();
    for (frame, record) in records.iter().enumerate() {
        let dets = detections(record);
        let result = step(record, &dets);
        for r in &result.reports {
            let Some(reference) = r.detection.and_then(|i| dets[i].1) else {
                continue;
            };
            let list = out.ours_of.entry(reference).or_default();
            if !list.contains(&r.id) {
                list.push(r.id);
            }
            out.refs_of.entry(r.id).or_default().insert(reference);
        }
        out.terminated
            .extend(result.terminated.iter().map(|&id| (frame, id)));
        out.reported
            .push(result.reports.iter().map(|r| r.id).collect());
    }
    out
}

/// Where every reference object is on every frame: the record's boxes, with a gap of up to ten
/// frames inside an object's life filled by straight-line motion (the detector missed it; the
/// object was there).
fn ground_truth(records: &[Record]) -> Vec<Vec<(BBox, u64)>> {
    let mut seen: BTreeMap<u64, Vec<(usize, [f32; 4])>> = BTreeMap::new();
    for (frame, record) in records.iter().enumerate() {
        for o in record
            .objects
            .iter()
            .filter(|o| o.gie == 1 && o.parent.is_none())
        {
            if let Some(id) = o.id {
                seen.entry(id).or_default().push((frame, o.ltwh));
            }
        }
    }
    let mut frames = vec![Vec::new(); records.len()];
    for (id, track) in &seen {
        for pair in track.windows(2) {
            let ((f0, b0), (f1, b1)) = (pair[0], pair[1]);
            let end = if f1 - f0 <= 11 { f1 } else { f0 + 1 };
            for (f, on_frame) in frames.iter_mut().enumerate().take(end).skip(f0) {
                let t = (f - f0) as f32 / (f1 - f0) as f32;
                let at = |i: usize| b0[i] + (b1[i] - b0[i]) * t;
                on_frame.push((BBox::new(at(0), at(1), at(2), at(3)), *id));
            }
        }
        if let Some(&(f, b)) = track.last() {
            frames[f].push((BBox::new(b[0], b[1], b[2], b[3]), *id));
        }
    }
    frames
}

/// The same replay with the correlation-filter visual tracker, over frames drawn from the
/// ground truth (each object has its own texture; 1280 x 720).
fn replay_dcf(records: &[Record], config: &TrackerConfig) -> Outcome {
    const SIZE: (usize, usize) = (1280, 720);
    let background = common::background(SIZE.0, SIZE.1);
    let truth = ground_truth(records);
    let mut dcf = Dcf::new(CpuBackend::new(
        DcfParams::from_config(config).expect("the shipped config selects the correlation filter"),
    ));
    let mut tracker = SortTracker::new(config.clone());
    let mut frame_no = 0;
    drive(records, |record, dets| {
        let frame = common::render(&background, SIZE, &truth[frame_no]);
        frame_no += 1;
        let mut visual = dcf.frame(&frame);
        if record.inferred {
            let plain: Vec<Detection> = dets.iter().map(|(d, _)| *d).collect();
            tracker.step_with(&plain, &mut visual)
        } else {
            tracker.step_predict_only_with(&mut visual)
        }
        .expect("the host backend does not fail")
    })
}

fn shipped() -> TrackerConfig {
    TrackerConfig::from_file(Path::new(SHIPPED_CONFIG)).expect("the shipped tracker config reads")
}

#[test]
fn the_crossing_scene_keeps_every_identity_under_the_shipped_config() {
    let records = fixture("crossing.jsonl");
    let out = replay(&records, &shipped());
    assert_eq!(out.id_switches(), 0, "{:?}", out.ours_of);
    assert_eq!(out.merges(), 0);
    // People 1 and 2 and cars 3 and 4 are tracked; the one-frame false positive (99) never is.
    assert_eq!(
        out.ours_of.keys().copied().collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    // Probation (probationAge 2) hides a target for its first two frames.
    assert!(out.reported[0].is_empty() && out.reported[1].is_empty());
    assert_eq!(out.reported[2].len(), 3);
}

#[test]
fn the_crossing_scene_ends_targets_on_the_frames_the_record_expects() {
    let records = fixture("crossing.jsonl");
    let out = replay(&records, &shipped());
    let expected: Vec<(usize, u64)> = records
        .iter()
        .enumerate()
        .flat_map(|(f, r)| r.terminated.iter().map(move |&id| (f, id)))
        .collect();
    let got: Vec<(usize, u64)> = out
        .terminated
        .iter()
        .map(|&(f, ours)| (f, out.reference_of(ours).unwrap()))
        .collect();
    assert_eq!(got, expected);
}

#[test]
fn a_dropout_inside_the_shadow_age_does_not_split_a_person() {
    let records = fixture("crossing.jsonl");
    let out = replay(&records, &shipped());
    // Person 1 is missing on frames 20 to 23 and reported again after.
    let id = out.ours_of[&1][0];
    assert!(out.reported[19].contains(&id));
    assert!(!out.reported[21].contains(&id));
    assert!(out.reported[24].contains(&id));
}

#[test]
fn a_long_absence_makes_a_new_track() {
    let records = fixture("crossing.jsonl");
    let out = replay(&records, &shipped());
    assert_ne!(out.ours_of[&3][0], out.ours_of[&4][0]);
}

#[test]
fn frames_the_detector_skipped_keep_one_track() {
    // Detections on every other frame (nvinfer interval 1); the frames between carry only the
    // tracker's boxes, which are not detections.
    let records = fixture("interval.jsonl");
    let out = replay(&records, &shipped());
    assert_eq!(out.ours_of[&3], vec![1]);
    assert_eq!(out.id_switches(), 0);
    assert!(out.terminated.is_empty());
    // Reported from the third detected frame (frame 4) on, detected or not.
    assert!(out.reported[..4].iter().all(Vec::is_empty));
    assert!(out.reported[4..].iter().all(|r| r == &vec![1]));
}

#[test]
fn the_safety_net_never_ends_a_target_before_the_tracker_does() {
    // The video service's net (expiry 150) sees every reported target; the tracker's own
    // termination (shadow age 51) comes first, so the net finds nothing to reap.
    let config = shipped();
    config.check_expiry(TRACK_EXPIRY_FRAMES).unwrap();
    let records = fixture("crossing.jsonl");
    let mut net =
        ExpiryNet::new(TRACK_EXPIRY_FRAMES, config.targets.max_shadow_tracking_age).unwrap();
    let mut tracker = SortTracker::new(config);
    for (frame, record) in records.iter().enumerate() {
        let plain: Vec<Detection> = detections(record).iter().map(|(d, _)| *d).collect();
        let result = tracker.step(&plain);
        for r in &result.reports {
            net.observe(r.id, frame as u64);
        }
        for id in &result.terminated {
            assert!(
                net.end(*id),
                "target {id} ended by the tracker was not live in the net"
            );
        }
        assert!(net.reap(frame as u64).is_empty());
    }
    // Targets still live at the end are ended by end-of-stream, in order of first sight.
    assert_eq!(net.end_all().len(), 3);
}

#[test]
fn with_the_visual_tracker_the_crossing_scene_keeps_every_identity() {
    let records = fixture("crossing.jsonl");
    let out = replay_dcf(&records, &shipped());
    assert_eq!(out.id_switches(), 0, "{:?}", out.ours_of);
    assert_eq!(out.merges(), 0);
    assert_eq!(
        out.ours_of.keys().copied().collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
}

#[test]
fn with_the_visual_tracker_a_dropout_keeps_the_person_reported() {
    // Person 1 is missing on frames 20 to 23. The visual tracker still sees the person (the
    // frames are drawn from the ground truth), so the target stays active through the gap and is
    // the same one after it; without a visual tracker it goes inactive at once.
    let records = fixture("crossing.jsonl");
    let out = replay_dcf(&records, &shipped());
    let id = out.ours_of[&1][0];
    for (frame, reported) in out.reported.iter().enumerate().take(25).skip(19) {
        assert!(reported.contains(&id), "frame {frame}");
    }
    assert_eq!(out.ours_of[&1].len(), 1);
}

#[test]
fn with_the_visual_tracker_targets_end_on_the_frames_the_record_expects() {
    let records = fixture("crossing.jsonl");
    let out = replay_dcf(&records, &shipped());
    let expected: Vec<(usize, u64)> = records
        .iter()
        .enumerate()
        .flat_map(|(f, r)| r.terminated.iter().map(move |&id| (f, id)))
        .collect();
    let got: Vec<(usize, u64)> = out
        .terminated
        .iter()
        .map(|&(f, ours)| (f, out.reference_of(ours).unwrap()))
        .collect();
    assert_eq!(got, expected);
    assert_ne!(out.ours_of[&3][0], out.ours_of[&4][0]);
}

#[test]
fn with_the_visual_tracker_frames_the_detector_skipped_keep_one_track() {
    let records = fixture("interval.jsonl");
    let out = replay_dcf(&records, &shipped());
    assert_eq!(out.ours_of[&3], vec![1]);
    assert_eq!(out.id_switches(), 0);
    assert!(out.terminated.is_empty());
    assert!(out.reported[..4].iter().all(Vec::is_empty));
    assert!(out.reported[4..].iter().all(|r| r == &vec![1]));
}

// ------------------------------------------------------------------------------------ split cases

/// A visual tracker as the split cases show it: confident of every target at its predicted box,
/// with a response that falls under `minMatchingScore4VisualSimilarity` a third of a feature
/// pixel away. The face dumps cannot carry the correlation responses; this is the state they show
/// at each split: a target reported on its visual confidence while a detection a few pixels off,
/// overlapping it well, is refused by the first stage's visual floor.
#[derive(Default)]
struct Doubting {
    known: BTreeSet<u64>,
}

impl Visual for Doubting {
    type Error = Infallible;

    fn localize(
        &mut self,
        targets: &[(u64, BBox)],
    ) -> Result<Vec<Option<Localization>>, Infallible> {
        const N: usize = 16;
        const SIGMA: f32 = 0.3;
        Ok(targets
            .iter()
            .map(|(id, b)| {
                if !self.known.contains(id) {
                    return None;
                }
                let side = 3.0 * b.area().sqrt() / N as f32;
                let values = (0..N * N)
                    .map(|k| {
                        let wrap = |v: usize| {
                            if v > N / 2 {
                                v as f32 - N as f32
                            } else {
                                v as f32
                            }
                        };
                        let (x, y) = (wrap(k % N), wrap(k / N));
                        (-(x * x + y * y) / (2.0 * SIGMA * SIGMA)).exp()
                    })
                    .collect();
                Some(Localization {
                    shift: (0.0, 0.0),
                    confidence: 0.6,
                    response: ResponseMap::new(N, (side, side), values, 1.0),
                })
            })
            .collect())
    }

    fn learn(&mut self, targets: &[(u64, BBox)]) -> Result<(), Infallible> {
        self.known.extend(targets.iter().map(|(id, _)| *id));
        Ok(())
    }

    fn forget(&mut self, ids: &[u64]) {
        for id in ids {
            self.known.remove(id);
        }
    }
}

fn replay_doubting(records: &[Record], config: &TrackerConfig) -> Outcome {
    let mut tracker = SortTracker::new(config.clone());
    let mut visual = Doubting::default();
    drive(records, |record, dets| {
        let result = if record.inferred {
            let plain: Vec<Detection> = dets.iter().map(|(d, _)| *d).collect();
            tracker.step_with(&plain, &mut visual)
        } else {
            tracker.step_predict_only_with(&mut visual)
        };
        result.unwrap_or_else(|never| match never {})
    })
}

fn with(edit: impl FnOnce(&mut TrackerConfig)) -> TrackerConfig {
    let mut config = shipped();
    edit(&mut config);
    config
}

/// Duplicate cases: the visual floor refused the face's detection at a high overlap and a second
/// target started on the same face.
const DUPLICATE_CASES: [&str; 5] = [
    "split_duplicate_1.jsonl",
    "split_duplicate_2.jsonl",
    "split_duplicate_3.jsonl",
    "split_duplicate_4.jsonl",
    "split_duplicate_5.jsonl",
];

/// Rebirth cases: the face went unseen, its target's prediction ran off, and the face came back
/// where it was last seen as a new target, within the recovery's age bound.
const REBIRTH_CASES: [&str; 3] = [
    "split_rebirth_1.jsonl",
    "split_rebirth_2.jsonl",
    "split_rebirth_3.jsonl",
];

#[test]
fn a_face_the_visual_floor_refused_at_a_high_overlap_splits_without_recovery() {
    for case in DUPLICATE_CASES {
        let out = replay_doubting(&fixture(case), &shipped());
        assert!(out.ours_of[&1].len() > 1, "{case}: {:?}", out.ours_of[&1]);
    }
}

#[test]
fn recovery_by_overlap_keeps_each_duplicate_case_one_track() {
    let config = with(|c| c.targets.recovery.by_overlap = true);
    for case in DUPLICATE_CASES {
        let out = replay_doubting(&fixture(case), &config);
        assert_eq!(out.ours_of[&1].len(), 1, "{case}: {:?}", out.ours_of[&1]);
    }
}

#[test]
fn a_face_back_where_it_was_last_seen_is_a_new_track_without_recovery() {
    let config = with(|c| c.targets.recovery.by_overlap = true);
    for case in REBIRTH_CASES {
        let out = replay_doubting(&fixture(case), &config);
        assert!(out.ours_of[&1].len() > 1, "{case}: {:?}", out.ours_of[&1]);
    }
}

#[test]
fn recovery_where_last_seen_keeps_each_rebirth_case_one_track() {
    let config = with(|c| {
        c.targets.recovery.by_overlap = true;
        c.targets.recovery.where_last_seen = true;
    });
    for case in REBIRTH_CASES {
        let out = replay_doubting(&fixture(case), &config);
        assert_eq!(out.ours_of[&1].len(), 1, "{case}: {:?}", out.ours_of[&1]);
    }
}

#[test]
fn the_recovery_rules_leave_the_crossing_and_interval_scenes_unchanged() {
    let fixes = with(|c| {
        c.targets.recovery.by_overlap = true;
        c.targets.recovery.where_last_seen = true;
    });
    for name in ["crossing.jsonl", "interval.jsonl"] {
        let records = fixture(name);
        assert_eq!(
            replay(&records, &fixes),
            replay(&records, &shipped()),
            "{name}"
        );
        assert_eq!(
            replay_dcf(&records, &fixes),
            replay_dcf(&records, &shipped()),
            "{name}, visual tracker"
        );
    }
}

#[test]
fn recovery_leaves_a_target_missed_longer_than_its_bound_to_the_cascade() {
    // A face leaves at a cut; about 30 detector frames later another judged face is where it was
    // last seen. Recovered at any age, the two people are one track.
    let records = fixture("recovery_other_person.jsonl");
    let rules = |max_age| {
        with(|c| {
            c.targets.recovery.by_overlap = true;
            c.targets.recovery.where_last_seen = true;
            c.targets.recovery.max_age = max_age;
        })
    };
    let unbounded = replay_doubting(&records, &rules(u32::MAX));
    assert_eq!(unbounded.merges(), 1, "{:?}", unbounded.refs_of);
    let bounded = replay_doubting(&records, &rules(RECOVERY_MAX_AGE));
    assert_eq!(bounded.merges(), 0, "{:?}", bounded.refs_of);
}

/// The shipped configuration with the `NvDeepSORT` appearance term on, for the fixtures that carry
/// four-value features.
fn with_appearance() -> TrackerConfig {
    with(|c| {
        c.reid.reid_type = ReidType::NvDeepSort;
        c.reid.feature_size = 4;
        c.reid.history_size = 10;
        c.association.weight_reid_similarity = 0.3;
        c.association.min_reid_similarity = 0.5;
    })
}

fn replay_features(records: &[Record], config: &TrackerConfig) -> Outcome {
    let mut tracker = SortTracker::new(config.clone());
    drive(records, |record, dets| {
        if record.inferred {
            let plain: Vec<Detection> = dets.iter().map(|(d, _)| *d).collect();
            tracker
                .step_features(&plain, &features(record))
                .expect("the fixture's features fit the configuration")
        } else {
            tracker.step_predict_only()
        }
    })
}

#[test]
fn with_appearance_the_crossing_scene_keeps_every_identity() {
    let records = fixture("crossing.jsonl");
    let out = replay_features(&records, &with_appearance());
    assert_eq!(out.id_switches(), 0, "{:?}", out.ours_of);
    assert_eq!(out.merges(), 0);
    assert_eq!(
        out.ours_of.keys().copied().collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(out.reported[2].len(), 3);
    assert_ne!(out.ours_of[&3][0], out.ours_of[&4][0]);
}

#[test]
fn the_crossing_scene_without_features_gives_the_same_tracks_with_the_appearance_term_on() {
    // A tracker whose targets have galleries but whose detections carry no feature scores every pair as
    // the configuration without the term does (a guard: the term is only for pairs that have both sides).
    let records = fixture("crossing.jsonl");
    let plain = replay(&records, &shipped());
    let blind = replay(&records, &with_appearance());
    assert_eq!(plain, blind);
}

// ------------------------------------------------------------------------------------ class groups

/// Every shipped profile has one group for every class, so the class groups step exactly as one
/// tracker on that group's configuration does: the same frame, report for report, on every fixture.
#[test]
fn a_one_group_profile_replays_every_fixture_as_a_single_tracker_does() {
    let shipped_profiles =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../frame_engine/configs/tracker");
    let mut fixtures: Vec<_> = std::fs::read_dir(FIXTURES)
        .expect("the fixture folder is readable")
        .map(|entry| entry.expect("a fixture entry").path())
        .filter(|path| path.extension().is_some_and(|e| e == "jsonl"))
        .collect();
    fixtures.sort();
    assert!(fixtures.len() >= 10, "{fixtures:?}");
    for profile_name in ["default.toml", "previous.toml", "sort.toml"] {
        let profile = Profile::from_file(&shipped_profiles.join(profile_name))
            .expect("the shipped profile reads");
        let config = profile.default_group().tracker.clone();
        for path in &fixtures {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let records = fixture(&name);
            let classes = records
                .iter()
                .flat_map(detector_objects)
                .map(|o| o.class)
                .max()
                .map_or(1, |max| max as usize + 1);
            let labels: Vec<String> = (0..classes).map(|i| format!("class{i}")).collect();
            let mut groups =
                ClassTrackers::new(&profile, &labels, classes as i32).expect("the labels resolve");
            let mut single = SortTracker::new(config.clone());
            for (frame, record) in records.iter().enumerate() {
                let (grouped, alone) = if record.inferred {
                    let plain: Vec<Detection> =
                        detections(record).iter().map(|(d, _)| *d).collect();
                    (
                        groups
                            .step_classes(&plain, |_| true)
                            .expect("every class is a label"),
                        single.step(&plain),
                    )
                } else {
                    (groups.step_predict_only(), single.step_predict_only())
                };
                assert_eq!(grouped, alone, "{profile_name} {name} frame {frame}");
            }
        }
    }
}

// ---------------------------------------------------------------------------- re-association

/// The feature of an object of `recovery_other_person.jsonl` by its reference identity: face 1 and, when
/// `same` is set, face 101 look alike; every other object has a feature of its own.
fn identity_feature(id: Option<u64>, same: bool) -> Feature {
    let values = match id {
        Some(1) => [1.0, 0.0, 0.0, 0.0],
        Some(101) if same => [1.0, 0.0, 0.0, 0.0],
        Some(101) => [0.0, 1.0, 0.0, 0.0],
        _ => [0.0, 0.0, 1.0, 0.0],
    };
    Feature::new(values.to_vec(), 4).expect("a test feature is valid")
}

fn replay_doubting_reassoc(records: &[Record], config: &TrackerConfig, same: bool) -> Outcome {
    let mut tracker = SortTracker::new(config.clone());
    let mut visual = Doubting::default();
    drive(records, |record, dets| {
        let result = if record.inferred {
            let plain: Vec<Detection> = dets.iter().map(|(d, _)| *d).collect();
            let features: Vec<Option<Feature>> = dets
                .iter()
                .map(|(_, id)| Some(identity_feature(*id, same)))
                .collect();
            tracker.step_features_with(&plain, &features, |_| true, &mut visual)
        } else {
            tracker
                .step_predict_only_with(&mut visual)
                .map_err(StepError::Visual)
        };
        result.unwrap_or_else(|error| match error {
            StepError::Input(error) => panic!("the fixture's features are refused: {error}"),
            StepError::Visual(never) => match never {},
        })
    })
}

fn with_reassociation() -> TrackerConfig {
    with(|c| {
        c.reid.reid_type = ReidType::Reassociation;
        c.reid.feature_size = 4;
        c.reid.history_size = 10;
        c.trajectory.enable_reassoc = true;
    })
}

#[test]
fn reassociation_takes_a_different_person_back_only_when_they_look_alike() {
    // The face of id 1 leaves at a cut and, about 30 detector frames later, a different face is where it was.
    // By motion alone the second is the first's tracklet; the appearance floor is what keeps two people apart.
    let records = fixture("recovery_other_person.jsonl");
    let config = with_reassociation();
    let alike = replay_doubting_reassoc(&records, &config, true);
    assert_eq!(alike.merges(), 1, "{:?}", alike.refs_of);
    let apart = replay_doubting_reassoc(&records, &config, false);
    assert_eq!(apart.merges(), 0, "{:?}", apart.refs_of);
}

#[test]
fn the_switch_off_leaves_the_other_person_fixture_as_it_was() {
    let records = fixture("recovery_other_person.jsonl");
    let mut off = with_reassociation();
    off.trajectory.enable_reassoc = false;
    off.reid.reid_type = ReidType::NvDeepSort;
    let plain = replay_doubting(&records, &shipped());
    let with_features = replay_doubting_reassoc(&records, &off, true);
    assert_eq!(plain.refs_of.len(), with_features.refs_of.len());
    assert_eq!(plain.merges(), with_features.merges());
}

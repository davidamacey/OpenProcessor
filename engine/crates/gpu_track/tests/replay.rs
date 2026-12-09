//! Replay tests in the pattern of `engine/video_engine/tests/core_replay.hpp`: recorded frames
//! (the `--record-meta` JSON line form, one line per frame) are played through the tracker with no
//! GPU, and the tracks it makes are compared with the ids the records carry.
//!
//! The same reader plays a `DeepStream` capture of the video gate (plan section 9.3): there the
//! record's ids are `DeepStream`'s targets and the comparison is the gate's; here the fixtures are
//! synthetic and their ids are ground truth.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use gpu_track::BBox;
use gpu_track::config::TrackerConfig;
use gpu_track::lifecycle::{ExpiryNet, TRACK_EXPIRY_FRAMES};
use gpu_track::sort::{Detection, SortTracker};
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
fn detections(record: &Record) -> Vec<(Detection, Option<u64>)> {
    record
        .objects
        .iter()
        .filter(|o| o.gie == 1 && o.parent.is_none() && o.conf >= 0.0)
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
#[derive(Default)]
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
    let mut out = Outcome::default();
    for (frame, record) in records.iter().enumerate() {
        let dets = detections(record);
        let result = if record.inferred {
            let plain: Vec<Detection> = dets.iter().map(|(d, _)| *d).collect();
            tracker.step(&plain)
        } else {
            tracker.step_predict_only()
        };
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

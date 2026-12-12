//! Each tracker mode reports the ids the reference implementation reports, on three synthetic
//! sequences (`tests/fixtures/modes.json`, written by `tests/fixtures/modes_gen.py`, which holds the
//! references' commits and the regeneration command).
//!
//! Ids are compared exactly, frame by frame. Boxes are compared loosely, because the filters differ by
//! design and every difference is documented in `src/modes/botsort.rs` and `src/kalman.rs`:
//!
//! - the reference keeps the box centre as filter state and scales the noise of `x` and `w` by the
//!   width, where the port keeps the corner and scales every noise term by the height;
//! - the reference zeroes the size velocities of a target in shadow tracking before predicting;
//! - a reported box is the filter's, never the detection's, in both.
//!
//! The reference's overlap uses the `+1` pixel convention of `cython_bbox`; the port's has none. The
//! ids must agree regardless, which is what the exact id comparison checks.

use std::path::Path;
use std::sync::Arc;

use gpu_track::BBox;
use gpu_track::appearance::Feature;
use gpu_track::ids::IdSource;
use gpu_track::modes::FeatureTracker;
use gpu_track::modes::botsort::{BotSort, BotSortParams};
use gpu_track::modes::bytetrack::{ByteTrack, ByteTrackParams};
use gpu_track::sort::{Detection, FrameResult};
use serde::Deserialize;

#[derive(Deserialize)]
struct Det {
    ltwh: [f32; 4],
    score: f32,
    class: i32,
    feat: Vec<f32>,
}
#[derive(Deserialize)]
struct Sequence {
    name: String,
    frames: Vec<Vec<Det>>,
}
#[derive(Deserialize)]
struct Report {
    id: u64,
    ltwh: [f32; 4],
}
#[derive(Deserialize)]
struct Run {
    sequence: String,
    mode: String,
    frames: Vec<Vec<Report>>,
}
#[derive(Deserialize)]
struct Document {
    sequences: Vec<Sequence>,
    runs: Vec<Run>,
}

fn detections(frame: &[Det]) -> Vec<Detection> {
    frame
        .iter()
        .map(|d| Detection {
            bbox: BBox::new(d.ltwh[0], d.ltwh[1], d.ltwh[2], d.ltwh[3]),
            class_id: d.class,
            confidence: d.score,
        })
        .collect()
}

/// The largest difference, in pixels, between a coordinate of the port's box and the reference's. The
/// sequences carry one pixel of detection noise, so the filters' different noise models move a
/// reported box by a fraction of a pixel; two pixels is far below any box the ids could depend on.
const BOX_TOLERANCE: f32 = 2.0;

/// The reported `(id, ltwh)` pairs of a frame, in id order.
fn reported(result: &FrameResult) -> Vec<(u64, [f32; 4])> {
    let mut out: Vec<(u64, [f32; 4])> = result
        .reports
        .iter()
        .map(|r| (r.id, [r.bbox.left, r.bbox.top, r.bbox.width, r.bbox.height]))
        .collect();
    out.sort_by_key(|(id, _)| *id);
    out
}

#[test]
fn every_mode_reports_the_reference_ids() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/modes.json");
    let document: Document = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for run in &document.runs {
        let sequence = document
            .sequences
            .iter()
            .find(|s| s.name == run.sequence)
            .unwrap();
        let ids_source = Arc::new(IdSource::new());
        let mut got = Vec::new();
        match run.mode.as_str() {
            "bytetrack" => {
                let mut t = ByteTrack::new(ByteTrackParams::default(), ids_source).unwrap();
                for frame in &sequence.frames {
                    got.push(reported(&t.step(&detections(frame)).unwrap()));
                }
            }
            mode => {
                let reid = mode == "botsort_reid";
                let params = BotSortParams {
                    feature_dim: reid.then_some(8),
                    ..BotSortParams::default()
                };
                let mut t = BotSort::new(params, ids_source).unwrap();
                for frame in &sequence.frames {
                    let features: Vec<Option<Feature>> = frame
                        .iter()
                        .map(|d| reid.then(|| Feature::new(d.feat.clone(), 8).unwrap()))
                        .collect();
                    got.push(reported(&t.step(&detections(frame), &features).unwrap()));
                }
            }
        }
        assert_eq!(got.len(), run.frames.len(), "{} {}", run.sequence, run.mode);
        for (frame, (got, want)) in got.iter().zip(&run.frames).enumerate() {
            let mut want: Vec<(u64, [f32; 4])> = want.iter().map(|r| (r.id, r.ltwh)).collect();
            want.sort_by_key(|(id, _)| *id);
            let got_ids: Vec<u64> = got.iter().map(|(id, _)| *id).collect();
            let want_ids: Vec<u64> = want.iter().map(|(id, _)| *id).collect();
            assert_eq!(
                got_ids, want_ids,
                "{} {} frame {frame}",
                run.sequence, run.mode
            );
            for ((id, a), (_, b)) in got.iter().zip(&want) {
                let off = (0..4).map(|i| (a[i] - b[i]).abs()).fold(0.0_f32, f32::max);
                assert!(
                    off <= BOX_TOLERANCE,
                    "{} {} frame {frame} id {id}: box off by {off} px",
                    run.sequence,
                    run.mode
                );
            }
        }
    }
}

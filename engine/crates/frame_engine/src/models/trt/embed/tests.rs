//! The one-output networks' TensorRT side without a card: the tails built from a record, the lease,
//! the refusals of a record that is not the family's, and the run's choice of shape.

use gpu_nn::net::cuda::{DeviceSource, TrunkRead};

use super::*;
use crate::models::trt::engine_json::{
    BuildRecord, CardRecord, InputRecord, OutputRecord, ProfileRecord, TrtRecord,
};

const MAX_BATCH: usize = 4;
const SCRATCH: i64 = 4096;

/// The record a build of a one-output network would write: `role` rows of `c` channels, `rows`
/// rows at each of `hw`.
fn record(role: &str, hw: &[(usize, usize)], rows: &[usize], c: i64) -> EngineRecord {
    let name = format!("{role}_rows");
    let profiles = hw
        .iter()
        .zip(rows)
        .map(|(&(h, w), &r)| ProfileRecord {
            shape: (h as i64, w as i64),
            min: 1,
            opt: 2,
            max: MAX_BATCH as i64,
            device_memory_bytes: SCRATCH,
            outputs: vec![(name.clone(), vec![MAX_BATCH as i64, r as i64, c])],
        })
        .collect();
    let sha = "0".repeat(64);
    EngineRecord {
        model: "net".to_owned(),
        version: 1,
        family: "pe".to_owned(),
        source_sha256: sha.clone(),
        model_json_sha256: sha.clone(),
        safetensors_sha256: sha.clone(),
        trt: TrtRecord {
            version: "11.5.0.63".to_owned(),
            lib_version: 110_500,
            cuda: "cu13".to_owned(),
        },
        card: CardRecord {
            compute_capability: "8.6".to_owned(),
            name: "NVIDIA RTX A6000".to_owned(),
        },
        build: BuildRecord {
            precision: "fp32".to_owned(),
            tf32: true,
            recipe: 2,
        },
        inputs: vec![InputRecord {
            name: "images".to_owned(),
            dtype: "uint8".to_owned(),
            shape: vec![-1, 3, -1, -1],
        }],
        outputs: vec![OutputRecord {
            name,
            dtype: "float32".to_owned(),
            shape: vec![-1, -1, c],
            role: role.to_owned(),
            levels: vec![1],
        }],
        profiles,
        plan_sha256: sha,
        plan_bytes: 1,
        weights_bytes: 0,
        built_at: "2026-12-10T12:00:00Z".to_owned(),
        key: "0".repeat(16),
    }
}

#[test]
fn an_embedding_gets_an_l2_norm_tail_and_the_others_get_none() {
    let hw = [(224, 224)];
    let embedding = RowsTails::of(&record("embedding", &hw, &[1], 1024), &hw, Rows::Embedding)
        .expect("an embedding");
    assert_eq!(embedding.sizes, [(1, 1024)]);
    assert_eq!(embedding.channels(), 1024);
    let [tail] = &embedding.tails[..] else {
        panic!("one tail");
    };
    assert!(matches!(tail.steps[..], [Step::L2Norm(_)]));
    assert_eq!(
        tail.output,
        BufferId(1),
        "the normalised copy is the answer"
    );
    assert_eq!(embedding.roles, [vec![("embedding", BufferId(0))]]);

    let map = [(64, 96)];
    let plain = RowsTails::of(&record("map", &map, &[64 * 96], 1), &map, Rows::Map).expect("a map");
    assert!(plain.tails[0].steps.is_empty(), "no tail on the card");
    assert_eq!(
        plain.tails[0].output,
        BufferId(0),
        "the engine's rows are the answer"
    );
    assert_eq!(plain.sizes, [(64 * 96, 1)]);
}

#[test]
fn the_rows_of_each_shape_come_from_its_profile() {
    let hw = [(48, 72), (48, 160)];
    let tails = RowsTails::of(
        &record("probabilities", &hw, &[9, 20], 10),
        &hw,
        Rows::Probabilities,
    )
    .expect("two widths");
    assert_eq!(tails.sizes, [(9, 10), (20, 10)]);
    assert_eq!(tails.tails[1].buffers[0].rows, 20);
}

#[test]
fn a_record_that_is_not_this_networks_is_refused_naming_both() {
    let hw = [(224, 224)];
    let good = record("embedding", &hw, &[1], 8);
    let why = RowsTails::of(&good, &hw, Rows::Map).expect_err("another role");
    assert!(
        why.contains("\"embedding\"") && why.contains("\"map\""),
        "{why}"
    );

    let mut two = good.clone();
    two.outputs.push(two.outputs[0].clone());
    let why = RowsTails::of(&two, &hw, Rows::Embedding).expect_err("two outputs");
    assert!(why.contains("2 outputs"), "{why}");

    let why = RowsTails::of(&good, &[(336, 336)], Rows::Embedding).expect_err("no profile");
    assert!(why.contains("no profile at 336x336"), "{why}");

    let mut bad = good.clone();
    bad.profiles[0].outputs[0].1 = vec![MAX_BATCH as i64, 1];
    let why = RowsTails::of(&bad, &hw, Rows::Embedding).expect_err("not rows");
    assert!(why.contains("not [batch, rows, C]"), "{why}");

    let mut empty = good;
    empty.profiles[0].outputs[0].1[2] = 0;
    assert!(RowsTails::of(&empty, &hw, Rows::Embedding).is_err());
}

#[test]
fn shapes_whose_rows_differ_in_width_are_refused() {
    let hw = [(48, 72), (48, 160)];
    let mut r = record("probabilities", &hw, &[9, 20], 10);
    r.profiles[1].outputs[0].1[2] = 12;
    let why = RowsTails::of(&r, &hw, Rows::Probabilities).expect_err("two widths");
    assert!(why.contains("12 channels") && why.contains("10"), "{why}");
}

#[test]
fn the_lease_is_planned_from_the_record_alone() {
    let hw = [(224, 224)];
    let r = record("embedding", &hw, &[1], 1024);
    let tails = RowsTails::of(&r, &hw, Rows::Embedding).expect("tails");
    let lease = rows_lease(&r, &tails, MAX_BATCH).expect("a lease");
    // the input of the largest batch, the scratch, and both embedding buffers of every image
    let input = (MAX_BATCH * 3 * 224 * 224) as u64;
    assert!(lease > input + SCRATCH as u64, "{lease}");
    let two_buffers = 2 * (MAX_BATCH * 1024 * 4) as u64;
    assert!(lease >= input + SCRATCH as u64 + two_buffers, "{lease}");

    // a plain network has one buffer, so the same rows lease less
    let plain_record = record("slots", &hw, &[1], 1024);
    let plain = RowsTails::of(&plain_record, &hw, Rows::Slots).expect("plain");
    let smaller = rows_lease(&plain_record, &plain, MAX_BATCH).expect("a lease");
    assert!(smaller < lease, "{smaller} < {lease}");

    let mut short = r;
    short.profiles[0].max = 2;
    short.profiles[0].outputs[0].1[0] = 2;
    let why = rows_lease(&short, &tails, MAX_BATCH).expect_err("a profile ending at 2");
    assert!(why.contains("ends at a batch of 2"), "{why}");
}

/// A trunk run that answers `batch` rows of one value, and says which shape it ran.
struct Echo {
    seen: Vec<(usize, usize)>,
    flagged: Vec<usize>,
}

impl TrunkRun for Echo {
    fn run(
        &mut self,
        shape: usize,
        batch: usize,
        _parts: &[DeviceSource],
    ) -> Result<TrunkRead, Fault> {
        self.seen.push((shape, batch));
        Ok(TrunkRead {
            rows: vec![shape as f32; batch * 2],
            flagged: self.flagged.clone(),
        })
    }
}

#[test]
fn a_run_picks_the_session_of_the_inputs_shape_and_refuses_another() {
    let hw = [(48, 72), (48, 160)];
    let tails = RowsTails::of(
        &record("probabilities", &hw, &[9, 20], 10),
        &hw,
        Rows::Probabilities,
    )
    .expect("tails");
    let mut rows = TrtRows::new(
        Box::new(Echo {
            seen: Vec::new(),
            flagged: Vec::new(),
        }),
        &tails,
    );
    assert_eq!(rows.rows(&[3, 48, 160], 2, &[]).expect("rows"), [1.0; 4]);
    assert_eq!(rows.rows(&[3, 48, 72], 1, &[]).expect("rows"), [0.0; 2]);
    let why = rows
        .rows(&[3, 48, 100], 1, &[])
        .expect_err("an unbuilt width");
    assert!(format!("{why:?}").contains("(48, 100)"), "{why:?}");
    let why = rows.rows(&[1, 48, 72], 1, &[]).expect_err("not planes");
    assert!(format!("{why:?}").contains("[1, 48, 72]"), "{why:?}");
}

#[test]
fn an_engine_that_flags_an_image_is_never_answered_from() {
    let hw = [(224, 224)];
    let tails =
        RowsTails::of(&record("embedding", &hw, &[1], 8), &hw, Rows::Embedding).expect("tails");
    let mut rows = TrtRows::new(
        Box::new(Echo {
            seen: Vec::new(),
            flagged: vec![1],
        }),
        &tails,
    );
    let why = rows.rows(&[3, 224, 224], 2, &[]).expect_err("flagged");
    assert!(format!("{why:?}").contains("no FP16 guard"), "{why:?}");
}

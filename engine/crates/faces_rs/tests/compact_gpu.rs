//! The detector's compact read on a card (plan 06 K3, lane E3): the cells it gathers are exactly the
//! cells of the full read that hold an anchor at or above the floor, with the same bits, FP32 and
//! FP16, at the three shapes of the rect set; a crowd above the cap is read whole.
//!
//! Pending wave run: needs `--features kernels` and `CUDAKIT_REQUIRE_GPU=1` (card 0 of
//! `CUDA_VISIBLE_DEVICES`); without the switch every test returns at once.
//! `CUDAKIT_REQUIRE_GPU=1 CUDA_VISIBLE_DEVICES=2 cargo test -p faces_rs --features kernels --test compact_gpu`

mod common;

use std::collections::BTreeMap;

use common::{card, fixture};
use faces_rs::exec::{CompactRows, DeviceSession};
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, ScrfdSpec};
use faces_rs::weights::{self, Checkpoint};
use gpu_nn::net::cuda::{ImageRows, PrecisionError};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::ModelId;

const CELL: usize = 30;
const ANCHORS: usize = 2;
const BATCH: usize = 3;
const SHAPES: [(usize, usize); 3] = [(64, 64), (64, 96), (96, 64)];

fn input(hw: (usize, usize)) -> Vec<u8> {
    (0..BATCH * 3 * hw.0 * hw.1)
        .map(|i| u8::try_from((i * 29 + hw.0 + 5 * hw.1 + i / 613) % 251).expect("a byte"))
        .collect()
}

/// The cells of one image with an anchor at or above `floor`, by index.
fn expected(image: &[f32], floor: f32) -> BTreeMap<u32, &[f32]> {
    image
        .as_chunks::<CELL>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, cell)| cell[..ANCHORS].iter().any(|s| *s >= floor))
        .map(|(i, cell)| (u32::try_from(i).expect("a cell index"), &cell[..]))
        .collect()
}

/// The cell count of the busiest score column of one image, which decides the cap.
fn busiest(image: &[f32], floor: f32) -> usize {
    (0..ANCHORS)
        .map(|k| {
            image
                .as_chunks::<CELL>()
                .0
                .iter()
                .filter(|c| c[k] >= floor)
                .count()
        })
        .max()
        .unwrap_or(0)
}

/// How many cells of the batch have only the first anchor, only the second, or both at or above
/// `floor`: the three cases the two launches (one per score column) must merge.
fn column_split(full: &[f32], floor: f32) -> (usize, usize, usize) {
    let (mut first, mut second, mut both) = (0, 0, 0);
    for cell in full.as_chunks::<CELL>().0 {
        match (cell[0] >= floor, cell[1] >= floor) {
            (true, false) => first += 1,
            (false, true) => second += 1,
            (true, true) => both += 1,
            (false, false) => {}
        }
    }
    (first, second, both)
}

struct Setup {
    spec: ScrfdSpec,
    ckpt: Checkpoint,
}

fn setup() -> Setup {
    let dir = fixture("tiny_scrfd");
    let manifest = Manifest::read(&dir).expect("manifest");
    let spec = ScrfdSpec::from_manifest(&manifest).expect("spec");
    let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
    Setup { spec, ckpt }
}

/// A session at `precision` and `hw` with a compact read of `cap` cells above `floor`; `owner`
/// names its weights in the store.
fn session(
    card: &common::Card,
    s: &Setup,
    (hw, precision): ((usize, usize), Precision),
    (floor, cap): (f32, usize),
    owner: &str,
) -> DeviceSession {
    DeviceSession::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new(owner)),
        (scrfd::lower(&s.spec, hw).expect("lowers"), &s.ckpt),
        BATCH,
        (precision, &TuneTable::new()),
    )
    .expect("a device session")
    .with_compact_rows(CompactRows {
        anchors: s.spec.head.anchors,
        floor,
        cap,
    })
    .expect("a compact read")
}

/// The floor that keeps about a third of the cells: the 80th percentile of every score of the batch.
fn floor_of(full: &[f32]) -> f32 {
    let mut scores: Vec<f32> = full
        .as_chunks::<CELL>()
        .0
        .iter()
        .flat_map(|c| c[..ANCHORS].iter().copied())
        .collect();
    scores.sort_by(f32::total_cmp);
    scores[scores.len() * 8 / 10]
}

fn assert_kept(label: &str, got: &ImageRows, image: &[f32], floor: f32) {
    let ImageRows::Kept(kept) = got else {
        panic!("{label}: expected the kept rows, the image was read whole");
    };
    let want = expected(image, floor);
    let mut seen: BTreeMap<u32, &[f32]> = BTreeMap::new();
    for (id, cell) in kept.ids.iter().zip(kept.values.as_chunks::<CELL>().0) {
        if let Some(before) = seen.insert(*id, cell) {
            assert_eq!(
                before, cell,
                "{label}: cell {id} read twice with other bits"
            );
        }
    }
    assert_eq!(
        seen.keys().collect::<Vec<_>>(),
        want.keys().collect::<Vec<_>>(),
        "{label}: the cells"
    );
    for (id, cell) in &want {
        assert_eq!(
            seen[id].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            cell.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label}: cell {id}"
        );
    }
}

fn compact_equals_full(precision: Precision) {
    let card = card();
    let s = setup();
    let tag = format!("{precision:?}");
    for hw in SHAPES {
        let label = format!("{tag} {hw:?}");
        let input = input(hw);
        // the full read, then the same batch read compactly at a floor taken from it
        let mut full_session = DeviceSession::with_precision(
            &card.runtime,
            (
                &card.store,
                &ModelId::new(&format!("full_{tag}_{}_{}", hw.0, hw.1)),
            ),
            (scrfd::lower(&s.spec, hw).expect("lowers"), &s.ckpt),
            BATCH,
            (precision, &TuneTable::new()),
        )
        .expect("a device session");
        let full = full_session
            .run_at(precision, BATCH, &input)
            .expect("full read")
            .rows;
        let per = full.len() / BATCH;
        let floor = floor_of(&full);
        let (first, second, both) = column_split(&full, floor);
        assert!(
            first > 0 && second > 0 && both > 0,
            "{label}: cells above the floor at only the first anchor, only the second, both: {first}, {second}, {both}"
        );
        // room for the busiest image: no crowd here, and the read stays under the full read
        let cap = (0..BATCH)
            .map(|i| busiest(&full[i * per..(i + 1) * per], floor))
            .max()
            .unwrap_or(1)
            .max(1);
        let mut compact = session(
            &card,
            &s,
            (hw, precision),
            (floor, cap),
            &format!("compact_{tag}_{}_{}", hw.0, hw.1),
        );
        let out = compact
            .run_compact_at(precision, BATCH, &input)
            .expect("compact read");
        assert_eq!(out.images.len(), BATCH, "{label}");
        for (i, got) in out.images.iter().enumerate() {
            let image = &full[i * per..(i + 1) * per];
            assert!(
                !expected(image, floor).is_empty(),
                "{label}: image {i} keeps no cell"
            );
            assert_kept(&format!("{label} image {i}"), got, image, floor);
        }
        // an image alone reads the same cells as in the batch
        let alone = compact
            .run_compact_at(precision, 1, &input[..input.len() / BATCH])
            .expect("alone");
        assert_kept(
            &format!("{label} alone"),
            &alone.images[0],
            &full[..per],
            floor,
        );
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_compact_read_gathers_exactly_the_cells_above_the_floor_in_fp32_at_every_shape() {
    compact_equals_full(Precision::Fp32);
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_compact_read_gathers_exactly_the_cells_above_the_floor_in_fp16_at_every_shape() {
    compact_equals_full(Precision::Fp16);
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn an_image_with_more_cells_than_the_cap_is_read_whole_and_the_others_stay_compact() {
    let card = card();
    let s = setup();
    for (n, precision) in [Precision::Fp32, Precision::Fp16].into_iter().enumerate() {
        let hw = (64, 64);
        let input = input(hw);
        let mut full_session = DeviceSession::with_precision(
            &card.runtime,
            (&card.store, &ModelId::new(&format!("crowd_full_{n}"))),
            (scrfd::lower(&s.spec, hw).expect("lowers"), &s.ckpt),
            BATCH,
            (precision, &TuneTable::new()),
        )
        .expect("a device session");
        let full = full_session
            .run_at(precision, BATCH, &input)
            .expect("full read")
            .rows;
        let per = full.len() / BATCH;
        let floor = floor_of(&full);
        let mut counts: Vec<usize> = (0..BATCH)
            .map(|i| busiest(&full[i * per..(i + 1) * per], floor))
            .collect();
        counts.sort_unstable();
        let cap = counts[0].max(1);
        let mut crowded = session(
            &card,
            &s,
            (hw, precision),
            (floor, cap),
            &format!("crowd_{n}"),
        );
        let out = crowded
            .run_compact_at(precision, BATCH, &input)
            .expect("compact read");
        let (mut whole, mut kept) = (0, 0);
        for (i, got) in out.images.iter().enumerate() {
            let image = &full[i * per..(i + 1) * per];
            if busiest(image, floor) > cap {
                let ImageRows::Whole(rows) = got else {
                    panic!("{precision:?} image {i}: above the cap, expected the whole image");
                };
                assert_eq!(
                    rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    image.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{precision:?} image {i}: the whole image"
                );
                whole += 1;
            } else {
                assert_kept(&format!("{precision:?} image {i}"), got, image, floor);
                kept += 1;
            }
        }
        assert!(
            whole >= 1 && kept >= 1,
            "{precision:?}: the data gave {whole} whole and {kept} kept images"
        );
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn an_fp32_request_on_an_fp16_session_is_refused_and_no_image_reruns() {
    let card = card();
    let s = setup();
    let hw = (64, 64);
    let input = input(hw);
    let mut sess = session(
        &card,
        &s,
        (hw, Precision::Fp16),
        (0.5, 8),
        "refused_fp32_on_fp16",
    );
    // A model serves one precision (commit 3290a6881a): both reads refuse an FP32 request.
    for refused in [
        sess.run_compact_at(Precision::Fp32, BATCH, &input)
            .expect_err("the compact read is refused"),
        sess.run_at(Precision::Fp32, BATCH, &input)
            .expect_err("the full read is refused"),
    ] {
        assert!(
            matches!(
                &refused,
                faces_rs::exec::DeviceError::Session(PrecisionError::Batch(why)) if why.contains("serves fp16 only")
            ),
            "{refused:?}"
        );
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_session_without_a_compact_read_refuses_to_answer_one() {
    let card = card();
    let s = setup();
    let hw = (64, 64);
    let mut plain = DeviceSession::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("no_compact")),
        (scrfd::lower(&s.spec, hw).expect("lowers"), &s.ckpt),
        BATCH,
        (Precision::Fp32, &TuneTable::new()),
    )
    .expect("a device session");
    assert!(
        plain
            .run_compact_at(Precision::Fp32, BATCH, &input(hw))
            .is_err()
    );
}

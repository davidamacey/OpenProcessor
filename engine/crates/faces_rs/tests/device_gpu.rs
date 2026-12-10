//! `DeviceSession` on a real card against `HostSession`: the tiny detector's and recogniser's outputs
//! through the weight store, the arena and the kernels, and an image alone against the same image in a
//! batch (the batch-invariance bar).
//!
//! Pending wave run: needs `--features kernels` (the `conv`, `yolo` and `norm` areas built in the pinned
//! builder image, and cuBLASLt) and `CUDAKIT_REQUIRE_GPU=1`; without the switch every test returns at
//! once. `CUDAKIT_REQUIRE_GPU=1 cargo test -p faces_rs --features kernels --test device_gpu`

mod common;

use common::{Golden, card, fixture, relative};
use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::exec::{DeviceSession, HostSession};
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, ScrfdSpec};
use faces_rs::weights::{self, Checkpoint};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::ModelId;

fn images(folder: &str) -> Vec<u8> {
    let g = Golden::open(&fixture(folder));
    ["img0", "img1", "img2"]
        .iter()
        .flat_map(|i| g.u8(&format!("{i}/input")))
        .collect()
}

/// The device's output against the host's, to the summation orders of the convolutions and cuBLASLt.
fn assert_same(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}");
    assert!(
        relative(want, got) < 1e-4,
        "{label}: {}",
        relative(want, got)
    );
}

#[test]
fn the_detector_on_the_card_is_the_detector_on_the_host() {
    let Some(card) = card() else { return };
    let dir = fixture("tiny_scrfd");
    let manifest = Manifest::read(&dir).expect("manifest");
    let spec = ScrfdSpec::from_manifest(&manifest).expect("spec");
    let ckpt: Checkpoint = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
    let input = images("tiny_scrfd");
    let host = HostSession::new(scrfd::lower(&spec, (64, 64)).expect("lowers"), &ckpt)
        .expect("a host session");
    let want = host.run(3, &input).expect("host run");
    let mut device = DeviceSession::new(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_scrfd")),
        (scrfd::lower(&spec, (64, 64)).expect("lowers"), &ckpt),
        3,
    )
    .expect("a device session");
    let got = device.run(3, &input).expect("device run");
    assert_same("detector batch", &got, &want);
    let per = input.len() / 3;
    let rows = want.len() / 3;
    let alone = device.run(1, &input[..per]).expect("a single run");
    assert_eq!(alone, got[..rows], "an image alone is the same bits");
}

#[test]
fn the_recogniser_on_the_card_is_the_recogniser_on_the_host() {
    let Some(card) = card() else { return };
    let dir = fixture("tiny_arcface");
    let manifest = Manifest::read(&dir).expect("manifest");
    let spec = ArcfaceSpec::from_manifest(&manifest).expect("spec");
    let ckpt: Checkpoint = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
    let input = images("tiny_arcface");
    let host = HostSession::new(arcface::lower(&spec, (32, 32)).expect("lowers"), &ckpt)
        .expect("a host session");
    let want = host.run(3, &input).expect("host run");
    let mut device = DeviceSession::new(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_arcface")),
        (arcface::lower(&spec, (32, 32)).expect("lowers"), &ckpt),
        3,
    )
    .expect("a device session");
    let got = device.run(3, &input).expect("device run");
    assert_same("recogniser batch", &got, &want);
    let per = input.len() / 3;
    let alone = device.run(1, &input[..per]).expect("a single run");
    assert_eq!(alone, got[..12], "an image alone is the same bits");
}

/// An FP16 session of a tiny network on the card against the host's FP16 run of the same program
/// (the emulations of the kernels), and each image alone against the same image in a batch.
fn fp16_on_the_card(folder: &str, hw: (usize, usize), detector: bool) {
    let Some(card) = card() else { return };
    let dir = fixture(folder);
    let manifest = Manifest::read(&dir).expect("manifest");
    let (lowered, ckpt): (faces_rs::Lowered, Checkpoint) = if detector {
        let spec = ScrfdSpec::from_manifest(&manifest).expect("spec");
        let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
        (scrfd::lower(&spec, hw).expect("lowers"), ckpt)
    } else {
        let spec = ArcfaceSpec::from_manifest(&manifest).expect("spec");
        let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
        (arcface::lower(&spec, hw).expect("lowers"), ckpt)
    };
    let input = images(folder);
    let host = HostSession::new(lowered.clone(), &ckpt).expect("a host session");
    let want = host
        .run_at(Precision::Fp16, 3, &input)
        .expect("host fp16")
        .rows;
    let mut device = DeviceSession::with_precision(
        &card.runtime,
        (
            &card.store,
            &ModelId::new(if detector {
                "tiny_scrfd_fp16"
            } else {
                "tiny_arcface_fp16"
            }),
        ),
        (lowered, &ckpt),
        3,
        (Precision::Fp16, &TuneTable::new()),
    )
    .expect("an FP16 device session");
    // The session allocates what the engine leases: the largest FP16 plan, by the planner's own figure.
    let fp = gpu_nn::net::fp16::Fp16Program::new(device.program()).expect("an FP16 form");
    let largest = (1..=3)
        .map(|b| {
            faces_rs::plan::arena_fp16(&fp, b)
                .expect("a plan")
                .total_bytes
        })
        .max()
        .expect("a size");
    assert_eq!(device.arena_bytes() as u64, largest, "{folder}: lease");
    let run = device
        .run_at(Precision::Fp16, 3, &input)
        .expect("device run");
    assert!(!run.fell_back && run.precision == Precision::Fp16);
    let distance = relative(&want, &run.rows);
    eprintln!("{folder}: device FP16 against host FP16, relative {distance:e}");
    assert!(distance < 5e-3, "{folder}: {distance}");
    let per = input.len() / 3;
    let rows = want.len() / 3;
    for i in 0..3 {
        let alone = device
            .run_at(Precision::Fp16, 1, &input[i * per..(i + 1) * per])
            .expect("alone")
            .rows;
        assert_eq!(alone, run.rows[i * rows..(i + 1) * rows], "image {i}");
    }
    // An FP32 request on the FP16 session runs eagerly in FP32 and is the host's FP32 run.
    let fp32 = device
        .run_at(Precision::Fp32, 3, &input)
        .expect("fp32 eager");
    assert_eq!(fp32.precision, Precision::Fp32);
    let host32 = host.run(3, &input).expect("host");
    assert!(relative(&host32, &fp32.rows) < 1e-4);
}

#[test]
fn the_fp16_detector_on_the_card_is_the_host_fp16_run_and_batch_invariant() {
    fp16_on_the_card("tiny_scrfd", (64, 64), true);
}

#[test]
fn the_fp16_recogniser_on_the_card_is_the_host_fp16_run_and_batch_invariant() {
    fp16_on_the_card("tiny_arcface", (32, 32), false);
}

/// The detector at the three fixed shapes of the rect set in one arena: each shape's output is the
/// host session's at that shape, and an image alone is an image in a batch.
#[test]
fn a_detector_shape_set_in_one_arena_gives_each_shape_the_host_output_and_batch_invariant_bits() {
    let Some(card) = card() else { return };
    let dir = fixture("tiny_scrfd");
    let manifest = Manifest::read(&dir).expect("manifest");
    let spec = ScrfdSpec::from_manifest(&manifest).expect("spec");
    let ckpt: Checkpoint = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
    let shapes = [(64, 64), (64, 96), (96, 64)];
    let lowered: Vec<_> = shapes
        .iter()
        .map(|&hw| scrfd::lower(&spec, hw).expect("lowers"))
        .collect();
    let tuned = TuneTable::new();
    let arena = DeviceSession::shared_arena(
        &card.runtime,
        &lowered.iter().collect::<Vec<_>>(),
        (3, Precision::Fp32),
    )
    .expect("the set's arena");
    for hw in [2, 0, 1].map(|k| shapes[k]) {
        let batch = 3;
        let input: Vec<u8> = (0..batch * 3 * hw.0 * hw.1)
            .map(|i| u8::try_from((i * 29 + hw.0 + 5 * hw.1 + i / 613) % 251).expect("a byte"))
            .collect();
        let host = HostSession::new(scrfd::lower(&spec, hw).expect("lowers"), &ckpt)
            .expect("a host session");
        let want = host.run(batch, &input).expect("host run");
        let mut device = DeviceSession::in_arena(
            &card.runtime,
            (&card.store, &ModelId::new("tiny_scrfd_set")),
            (scrfd::lower(&spec, hw).expect("lowers"), &ckpt),
            batch,
            (Precision::Fp32, &tuned),
            &arena,
        )
        .expect("a shape's session");
        assert_eq!(device.arena_bytes(), arena.bytes(), "{hw:?}: the one arena");
        let got = device.run(batch, &input).expect("device run");
        assert_same(&format!("{hw:?} batch"), &got, &want);
        let (per, rows) = (input.len() / batch, want.len() / batch);
        let alone = device.run(1, &input[..per]).expect("a single run");
        assert_eq!(
            alone,
            got[..rows],
            "{hw:?}: an image alone is the same bits"
        );
    }
}

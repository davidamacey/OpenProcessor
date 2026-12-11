//! `DeviceSession` on a real card against `HostSession`: the tiny detector at two shapes and the
//! tiny recogniser at two widths through the weight store, the arena, the kernels and cuBLASLt, and
//! an image alone against the same image in a batch (the batch-invariance bar: the same bits).
//!
//! Pending wave run: needs `--features kernels` (the `conv`, `yolo`, `clip`, `norm`, `gelu` and
//! `attn` areas built in the pinned builder image) and `CUDAKIT_REQUIRE_GPU=1`; without the switch
//! every test returns at once.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p ppocr_rs --features kernels --test device_gpu`

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{Golden, error, tiny_det, tiny_rec};
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use ppocr_rs::buckets::Shape;
use ppocr_rs::exec::{DeviceSession, HostSession};
use ppocr_rs::graph::{lower_det, lower_rec};

struct Card {
    runtime: Arc<NnRuntime>,
    store: WeightStore<CudaDevice>,
}

/// The card and its weight store, or `None` (with a note) unless `CUDAKIT_REQUIRE_GPU=1`.
fn card() -> Option<Card> {
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return None;
    }
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let dev = Arc::new(CudaDevice::open(&selected).expect("the device"));
    let (_, total) = gpu_runtime::VramProbe::mem_info(dev.as_ref()).expect("memory");
    let gov = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: total / 2,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            dev.clone(),
        )
        .expect("a governor"),
    );
    let staging = Arc::new(PinnedPool::new(dev.clone(), 1 << 20, 2).expect("staging"));
    let store = WeightStore::new(dev, gov, staging, Arc::new(NoSink), Duration::from_secs(5));
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
    Some(Card { runtime, store })
}

#[test]
fn the_detector_on_the_card_matches_the_host_at_two_shapes_and_in_a_batch() {
    let Some(card) = card() else { return };
    let (_, spec, ckpt) = tiny_det();
    let golden = Golden::open("tiny_det");
    let owner = ModelId::new("tiny_det");
    let shapes = [(64, 96), (32, 32)];
    let mut session = DeviceSession::det(
        &card.runtime,
        (&card.store, &owner),
        (&spec, &ckpt, &shapes),
        2,
    )
    .expect("a session");
    for (case, hw) in [("a0", (64, 96)), ("b0", (32, 32))] {
        let (planes, _) = golden.input(case);
        let host =
            HostSession::new(lower_det(&spec, hw).expect("a bucket"), &ckpt).expect("a session");
        let want = host.run(1, &planes).expect("a run");
        let shape = Shape::det(hw.0, hw.1).expect("a bucket");
        let got = session.run(shape, 1, &planes).expect("a run");
        assert!(error(&got, &want) < 1e-4, "{case}: {}", error(&got, &want));
        let twice = [planes.as_slice(), planes.as_slice()].concat();
        let both = session.run(shape, 2, &twice).expect("a batch");
        let half = both.len() / 2;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&both[..half]),
            bits(&got),
            "{case}: an image alone and in a batch"
        );
        assert_eq!(
            bits(&both[half..]),
            bits(&got),
            "{case}: the second of a batch"
        );
    }
}

#[test]
fn the_recogniser_on_the_card_reads_what_the_host_reads_at_two_widths() {
    let Some(card) = card() else { return };
    let (_, spec, ckpt) = tiny_rec();
    let golden = Golden::open("tiny_rec");
    let owner = ModelId::new("tiny_rec");
    let widths = [72, 75];
    let mut session = DeviceSession::rec(
        &card.runtime,
        (&card.store, &owner),
        (&spec, &ckpt, &widths),
        2,
    )
    .expect("a session");
    for (case, w) in [("a0", 72), ("b0", 75)] {
        let (planes, _) = golden.input(case);
        let host =
            HostSession::new(lower_rec(&spec, w).expect("a bucket"), &ckpt).expect("a session");
        let want = host.run(1, &planes).expect("a run");
        let got = session
            .run(Shape::rec(w).expect("a bucket"), 1, &planes)
            .expect("a run");
        assert!(error(&got, &want) < 1e-4, "{case}: {}", error(&got, &want));
        let pad = spec.padded_classes();
        let (indices, _) = ppocr_rs::decode::best_classes(&got, (spec.classes, pad));
        let (want_indices, _) = ppocr_rs::decode::best_classes(&want, (spec.classes, pad));
        assert_eq!(indices, want_indices, "{case}");
    }
}

#[test]
fn a_shape_the_session_was_not_built_for_is_refused() {
    let Some(card) = card() else { return };
    let (_, spec, ckpt) = tiny_rec();
    let owner = ModelId::new("tiny_rec_refusal");
    let mut session = DeviceSession::rec(
        &card.runtime,
        (&card.store, &owner),
        (&spec, &ckpt, &[72]),
        1,
    )
    .expect("a session");
    let planes = vec![0u8; 3 * 48 * 80];
    assert!(
        session
            .run(Shape::rec(80).expect("a bucket"), 1, &planes)
            .is_err()
    );
    assert!(
        session
            .run(Shape::rec(72).expect("a bucket"), 2, &planes)
            .is_err()
    );
}

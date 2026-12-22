//! `DeviceSession` on a real card against `HostSession`: the tiny YOLO26 model's rows through the
//! weight store, the arena and the kernels, and an image alone against the same image in a batch
//! (the batch-invariance bar: the same bits).
//!
//! Pending wave run: needs `--features kernels` (the `conv`, `yolo` and `norm` areas built in the
//! pinned builder image) and `CUDAKIT_REQUIRE_GPU=1`; without the switch every test returns at
//! once. `CUDAKIT_REQUIRE_GPU=1 cargo test -p yolors --features kernels --test device_gpu`

mod common;
mod device_support;

use common::{
    assert_same_fp16_rows, assert_same_rows, bytes, golden, task_dir, task_model, tiny, tiny_dir,
};
use device_support::{Card, card, rows};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::{CudaDevice, ModelId};
use yolors::Answer;
use yolors::arch::lower;
use yolors::exec::{DeviceSession, HostSession, ModelFiles};
use yolors::weights;

fn session(card: &Card, max_batch: usize) -> DeviceSession {
    let (manifest, spec) = tiny();
    DeviceSession::new(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_detect")),
        ModelFiles {
            folder: &tiny_dir(),
            manifest: &manifest,
            spec: &spec,
        },
        ((64, 64), max_batch),
    )
    .expect("a device session")
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_device_rows_are_the_host_rows_on_the_tiny_model() {
    let card = card();
    let (manifest, spec) = tiny();
    let image = bytes(golden().get("small/input"));
    let lowered = lower(&spec, (64, 64)).expect("lowers");
    let plan = weights::load(&tiny_dir(), &manifest, &lowered.weights).expect("weights");
    let (host, _) = HostSession::new(&spec, (64, 64), plan).expect("a host session");
    let want = rows(&host.run(2, &image).expect("host run"));
    let mut device = session(&card, 2);
    let got = rows(&device.run(2, &image).expect("device run"));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_same_rows(&format!("image {i}"), g, w);
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn an_image_alone_or_in_a_batch_gives_the_same_bits_on_the_device() {
    let card = card();
    let image = bytes(golden().get("small/input"));
    let one = image.len() / 2;
    let mut device = session(&card, 2);
    let batch = rows(&device.run(2, &image).expect("a batch"));
    let first = rows(&device.run(1, &image[..one]).expect("one"));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&first[0]), bits(&batch[0]));
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_session_refuses_a_batch_it_was_not_built_for() {
    let card = card();
    let mut device = session(&card, 1);
    assert!(device.run(0, &[]).is_err());
    assert!(device.run(2, &vec![0; 2 * 3 * 64 * 64]).is_err());
    assert!(device.run(1, &[0; 5]).is_err());
}

/// The oriented-box and classification models on the card: the answers are the host session's (a
/// classifier's probabilities within the product's summation order, its ranking the same; an
/// oriented model's keep set and rows the same), and an image alone is an image in a batch.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_device_answers_are_the_host_answers_for_the_oriented_and_classification_models() {
    let card = card();
    for name in ["tiny_obb26", "tiny_obb11", "tiny_cls26", "tiny_cls11"] {
        let (manifest, spec) = task_model(name);
        let image = bytes(common::task_golden(name).get("small/input"));
        let lowered = lower(&spec, (64, 64)).expect("lowers");
        let plan = weights::load(&task_dir(name), &manifest, &lowered.weights).expect("weights");
        let (host, _) = HostSession::new(&spec, (64, 64), plan).expect("a host session");
        let want = host.run(2, &image).expect("host run");
        let mut device = DeviceSession::new(
            &card.runtime,
            (&card.store, &ModelId::new(name)),
            ModelFiles {
                folder: &task_dir(name),
                manifest: &manifest,
                spec: &spec,
            },
            ((64, 64), 2),
        )
        .expect("a device session");
        let got = device.run(2, &image).expect("device run");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            match (g, w) {
                (Answer::Classes(g), Answer::Classes(w)) => {
                    common::assert_close(&format!("{name} image {i}"), &g.probs, &w.probs, 1e-4);
                    let order = |c: &yolors::Classification| {
                        c.top_k(c.probs.len())
                            .iter()
                            .map(|(i, _)| *i)
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(order(g), order(w), "{name} image {i}: ranking");
                }
                (Answer::Oriented(g), Answer::Oriented(w)) => {
                    assert_eq!(
                        g.rows.len(),
                        w.rows.len(),
                        "{name} image {i}: keep set size"
                    );
                    for (a, b) in g.rows.iter().zip(&w.rows) {
                        assert_eq!(a.class, b.class, "{name} image {i}");
                        common::assert_close(
                            &format!("{name} image {i} box"),
                            &[a.rbox[0], a.rbox[1], a.rbox[2], a.rbox[3], a.angle, a.score],
                            &[b.rbox[0], b.rbox[1], b.rbox[2], b.rbox[3], b.angle, b.score],
                            1e-3,
                        );
                    }
                }
                _ => panic!("{name}: the device and the host answer different tasks"),
            }
        }
        let one = image.len() / 2;
        let alone = device.run(1, &image[..one]).expect("one image");
        assert_eq!(
            alone[0], got[0],
            "{name}: alone or in a batch, the same bits"
        );
    }
}

/// The segmentation and pose models on the card: the answers are the host session's (the keep set, the
/// coefficients and keypoints within the product's summation order, the masks but for the pixels a fused
/// multiply-add may flip), and an image alone is an image in a batch.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_device_answers_are_the_host_answers_for_the_segmentation_and_pose_models() {
    let card = card();
    for name in ["tiny_seg26", "tiny_pose26"] {
        let (manifest, spec) = task_model(name);
        let image = bytes(common::task_golden(name).get("small/input"));
        let lowered = lower(&spec, (64, 64)).expect("lowers");
        let plan = weights::load(&task_dir(name), &manifest, &lowered.weights).expect("weights");
        let (host, _) = HostSession::new(&spec, (64, 64), plan).expect("a host session");
        let want = host.run(2, &image).expect("host run");
        let mut device = DeviceSession::new(
            &card.runtime,
            (&card.store, &ModelId::new(name)),
            ModelFiles {
                folder: &task_dir(name),
                manifest: &manifest,
                spec: &spec,
            },
            ((64, 64), 2),
        )
        .expect("a device session");
        let got = device.run(2, &image).expect("device run");
        for (g, w) in got.iter().zip(&want) {
            match (g, w) {
                (Answer::Segmented(g), Answer::Segmented(w)) => {
                    assert_eq!(g.rows.len(), w.rows.len(), "{name}");
                    for (a, b) in g.rows.iter().zip(&w.rows) {
                        assert_eq!(a.detection.class, b.detection.class, "{name}");
                        let off = a.mask.iter().zip(&b.mask).filter(|(x, y)| x != y).count();
                        assert!(
                            off * 1000 <= a.mask.len(),
                            "{name}: {off} mask pixels differ"
                        );
                    }
                }
                (Answer::Posed(g), Answer::Posed(w)) => {
                    assert_eq!(g.rows.len(), w.rows.len(), "{name}");
                    for (a, b) in g.rows.iter().zip(&w.rows) {
                        for (x, y) in a.keypoints.iter().zip(&b.keypoints) {
                            assert!(
                                (x.x - y.x).abs() < 1e-2 && (x.y - y.y).abs() < 1e-2,
                                "{name}"
                            );
                        }
                    }
                }
                other => panic!("{name}: {other:?}"),
            }
        }
        let alone = device.run(1, &image[..image.len() / 2]).expect("one image");
        assert_eq!(alone[0], got[0], "{name}: alone or in a batch");
    }
}

/// The FP16 device session on the tiny model with every channel count a multiple of 8: the rows are
/// the host FP16 emulation's, an image alone is an image in a batch (the same bits), and a session
/// serves its own precision only: the FP16 one refuses FP32 and the FP32 one refuses FP16.
///
/// Pending wave run: needs `--features kernels` with the `convmma` area built, a card of compute
/// capability 8.0 or newer and `CUDAKIT_REQUIRE_GPU=1`. The overflow on a card is
/// `device_planted_overflow_gpu`.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_fp16_device_rows_are_the_host_fp16_rows_and_batch_invariant() {
    let card = card();
    let (manifest, spec) = common::tiny_w8();
    let dir = common::tiny_w8_dir();
    let lowered = lower(&spec, (64, 64)).expect("lowers");
    let plan = weights::load(&dir, &manifest, &lowered.weights).expect("weights");
    let (host, _) = HostSession::new(&spec, (64, 64), plan).expect("a host session");
    let image: Vec<u8> = (0..2 * 3 * 64 * 64).map(|i| (i * 7 % 251) as u8).collect();
    let want = host
        .run_at(Precision::Fp16, 2, &image)
        .expect("host FP16 run");
    let files = ModelFiles {
        folder: &dir,
        manifest: &manifest,
        spec: &spec,
    };
    let mut device = DeviceSession::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_w8")),
        files,
        ((64, 64), 2),
        (Precision::Fp16, &TuneTable::new()),
    )
    .expect("an FP16 device session");
    // The session allocates what the engine leases: the largest plan of its precision, by the
    // planner's own figure.
    let largest = |precision| {
        (1..=2)
            .map(|b| {
                yolors::plan::arena(device.program(), b, precision)
                    .expect("a plan")
                    .total_bytes
            })
            .max()
            .expect("a size")
    };
    assert_eq!(device.arena_bytes() as u64, largest(Precision::Fp16));
    let got = device.run_at(Precision::Fp16, 2, &image).expect("device");
    assert_eq!(got.precision, Precision::Fp16);
    for (i, (g, w)) in rows(&got.answers)
        .iter()
        .zip(rows(&want.answers))
        .enumerate()
    {
        assert_same_fp16_rows(&format!("image {i}"), g, &w);
    }
    let one = image.len() / 2;
    let alone = device
        .run_at(Precision::Fp16, 1, &image[..one])
        .expect("one image");
    assert_eq!(
        alone.answers[0], got.answers[0],
        "BI-1 through the FP16 graphs"
    );
    assert!(
        device.run_at(Precision::Fp32, 2, &image).is_err(),
        "one precision per loaded model"
    );
    let mut plain = DeviceSession::new(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_w8_fp32")),
        files,
        ((64, 64), 1),
    )
    .expect("an FP32 session");
    assert_eq!(plain.arena_bytes() as u64, {
        let p = plain.program();
        yolors::plan::arena(p, 1, Precision::Fp32)
            .expect("a plan")
            .total_bytes
    });
    assert!(plain.run_at(Precision::Fp16, 1, &image[..one]).is_err());
}

/// A class tower of 100 channels, which is no whole number of 16-byte rows, in FP16 on the card: the lowering pads it
/// with zero channels, so the rows are the host FP16 emulation's and an image alone is an image in a batch.
/// A shipped pose model's trunk of 85 channels takes the same path.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_hidden_width_off_a_multiple_of_8_runs_in_fp16_and_gives_the_host_rows() {
    let card = card();
    let model = common::wide_tower::WideTower::new(100);
    let (dir, manifest, spec) = (model.dir.path(), &model.manifest, &model.spec);
    let lowered = lower(spec, (64, 64)).expect("lowers");
    let plan = weights::load(dir, manifest, &lowered.weights).expect("weights");
    let (host, _) = HostSession::new(spec, (64, 64), plan).expect("a host session");
    let image = pattern((64, 64), 2);
    let want = host
        .run_at(Precision::Fp16, 2, &image)
        .expect("host FP16 run");
    let mut device = DeviceSession::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("wide_tower")),
        ModelFiles {
            folder: dir,
            manifest,
            spec,
        },
        ((64, 64), 2),
        (Precision::Fp16, &TuneTable::new()),
    )
    .expect("an FP16 device session");
    let got = device.run_at(Precision::Fp16, 2, &image).expect("device");
    let wanted = rows(&want.answers);
    for (i, (g, w)) in rows(&got.answers).iter().zip(&wanted).enumerate() {
        assert_same_fp16_rows(&format!("image {i}"), g, w);
    }
    let alone = device
        .run_at(Precision::Fp16, 1, &image[..image.len() / 2])
        .expect("one image");
    assert_eq!(alone.answers[0], got.answers[0], "alone or in a batch");
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn images_already_on_the_card_give_the_rows_of_the_uploaded_ones() {
    use cudakit::cudarc::driver::DevicePtr;
    use gpu_nn::net::cuda::DeviceSource;
    use gpu_runtime::DeviceSelection;

    let card = card();
    let image = bytes(golden().get("small/input"));
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let dev = CudaDevice::open(&selected).expect("the device");
    let on_card = dev.stream().clone_htod(&image).expect("an upload");
    // The ranges are handed over as raw addresses with no event, so the upload (and its
    // stream-ordered allocation) must be finished before the session's stream reads them.
    dev.stream().synchronize().expect("the upload is done");
    let (addr, _held) = on_card.device_ptr(dev.stream());
    let mut device = session(&card, 2);
    let want = rows(&device.run(2, &image).expect("uploaded"));
    // two calls of one image each, as two ranges of the card's memory
    let half = image.len() / 2;
    let parts = [
        DeviceSource::new(addr, half),
        DeviceSource::new(addr + half as u64, half),
    ];
    let got = device
        .run_from_device_at(Precision::Fp32, 2, &parts)
        .expect("from the card");
    for (i, (g, w)) in rows(&got.answers).iter().zip(&want).enumerate() {
        assert_same_rows(&format!("image {i}"), g, w);
    }
    // a range of another size is refused before a kernel runs
    let short = [DeviceSource::new(addr, half - 1)];
    assert!(
        device
            .run_from_device_at(Precision::Fp32, 1, &short)
            .is_err()
    );
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
#[expect(
    unsafe_code,
    reason = "the writer's CUevent handle is given to the runner as a ReadyEvent"
)]
fn a_range_handed_off_by_event_is_read_after_its_writer_and_reports_its_read() {
    use cudakit::cudarc::driver::DevicePtr;
    use gpu_nn::net::cuda::{Consumed, DeviceSource, ReadyEvent};
    use gpu_runtime::DeviceSelection;

    let card = card();
    let image = bytes(golden().get("small/input"));
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let dev = CudaDevice::open(&selected).expect("the device");
    // the writer is its own stream: it uploads the image and records an event; no host wait
    let writer = dev
        .stream()
        .context()
        .new_stream()
        .expect("a writer stream");
    let on_card = writer.clone_htod(&image).expect("an upload");
    let event = writer.record_event(None).expect("the writer's event");
    let (addr, _held) = on_card.device_ptr(&writer);
    let mut device = session(&card, 2);
    let want = rows(&device.run(2, &image).expect("uploaded"));
    let half = image.len() / 2;
    let (first, second) = (Consumed::new(), Consumed::new());
    // SAFETY: `event` lives until the end of the test, past both runs.
    let ready = unsafe { ReadyEvent::from_raw(event.cu_event() as usize) };
    let parts = [
        DeviceSource::new(addr, half)
            .after(ready)
            .reporting(first.clone()),
        DeviceSource::new(addr + half as u64, half)
            .after(ready)
            .reporting(second.clone()),
    ];
    let got = device
        .run_from_device_at(Precision::Fp32, 2, &parts)
        .expect("from the writer's slots");
    for (i, (g, w)) in rows(&got.answers).iter().zip(&want).enumerate() {
        assert_same_rows(&format!("image {i}"), g, w);
    }
    // the runner read both slots and says when: the output read already waited for its stream
    for read in [&first, &second] {
        let done = read.completion().expect("a read was queued");
        assert!(done.is_complete());
    }
}

/// Planar bytes of `batch` images of `hw`, from a fixed pattern that differs by shape and image.
fn pattern(hw: (usize, usize), batch: usize) -> Vec<u8> {
    (0..batch * 3 * hw.0 * hw.1)
        .map(|i| u8::try_from((i * 31 + hw.0 * 7 + hw.1 * 3 + i / 977) % 251).expect("a byte"))
        .collect()
}

/// One model at the three fixed shapes of the rect set (square, wide, tall) in one arena: each
/// shape's rows are the host session's at that shape, an image alone is an image in a batch, and the
/// shapes in any order do not change each other's bytes.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_shape_set_in_one_arena_gives_each_shape_the_host_rows_and_batch_invariant_bits() {
    let card = card();
    let (manifest, spec) = tiny();
    let shapes = [(64, 64), (64, 96), (96, 64)];
    let tuned = TuneTable::new();
    let arena = DeviceSession::shared_arena(&card.runtime, &spec, &shapes, (2, Precision::Fp32))
        .expect("the set's arena");
    let mut set: Vec<DeviceSession> = shapes
        .iter()
        .map(|&hw| {
            DeviceSession::in_arena(
                &card.runtime,
                (&card.store, &ModelId::new("tiny_detect_set")),
                ModelFiles {
                    folder: &tiny_dir(),
                    manifest: &manifest,
                    spec: &spec,
                },
                (hw, 2),
                (Precision::Fp32, &tuned),
                &arena,
            )
            .expect("a shape's session")
        })
        .collect();
    assert!(set.iter().all(|s| s.arena_bytes() == arena.bytes()));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for round in 0..2 {
        for k in [2, 0, 1] {
            let hw = shapes[k];
            let image = pattern(hw, 2);
            let lowered = lower(&spec, hw).expect("lowers");
            let plan = weights::load(&tiny_dir(), &manifest, &lowered.weights).expect("weights");
            let (host, _) = HostSession::new(&spec, hw, plan).expect("a host session");
            let want = rows(&host.run(2, &image).expect("host run"));
            let got = rows(&set[k].run(2, &image).expect("device run"));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_same_rows(&format!("{hw:?} image {i} round {round}"), g, w);
            }
            let one = image.len() / 2;
            let first = rows(&set[k].run(1, &image[..one]).expect("one"));
            assert_eq!(
                bits(&first[0]),
                bits(&got[0]),
                "{hw:?}: batch 1 against batch 2"
            );
        }
    }
}

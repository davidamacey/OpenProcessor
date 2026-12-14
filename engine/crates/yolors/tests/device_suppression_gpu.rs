//! One replayed graph with different suppression settings on a real card. Alone in its binary on
//! purpose: it reads the process-wide `graphs_captured` counter, which any other test loading a
//! session in the same process would move.
//!
//! Pending wave run: needs `--features kernels` and `CUDAKIT_REQUIRE_GPU=1`; without the switch the
//! test returns at once.

mod common;
mod device_support;

use common::{assert_same_rows, bytes, task_dir, task_model};
use device_support::{card, rows};
use gpu_nn::shape::{Suppress, SuppressParams};
use gpu_runtime::ModelId;
use yolors::arch::lower;
use yolors::exec::{DeviceSession, HostSession, ModelFiles};
use yolors::weights;

/// The YOLO11 detector (the axis-aligned NMS) with a different floor, overlap threshold, class rule and
/// row limit on each of two replays of one captured graph: each replay answers what the host session
/// answers for those settings, a replay given none is back on the model's own, and nothing is captured
/// again (the settings are a buffer the replay reads, not a launch argument).
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn two_replays_with_different_suppression_settings_give_the_two_host_answers() {
    let card = card();
    let name = "tiny_detect11";
    let (manifest, spec) = task_model(name);
    let image = bytes(common::task_golden(name).get("small/input"));
    let lowered = lower(&spec, (64, 64)).expect("lowers");
    let plan = weights::load(&task_dir(name), &manifest, &lowered.weights).expect("weights");
    let (host, _) = HostSession::new(&spec, (64, 64), plan).expect("a host session");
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
    let own = device.suppression_defaults().expect("the model's recipe");
    let captured = gpu_nn::net::cuda::graphs_captured();
    let loose = SuppressParams {
        rule: Suppress {
            iou: 0.95,
            agnostic: false,
            ..own.rule
        },
        ..own
    };
    let tight = SuppressParams {
        rule: Suppress {
            iou: 0.2,
            conf: 0.3,
            ..own.rule
        },
        max_det: 2,
    };
    for settings in [[loose, tight], [tight, loose], [own, own]] {
        device.set_suppression(settings.to_vec()).expect("settings");
        let got = rows(&device.run(2, &image).expect("device run"));
        let want = rows(&host.run_suppressed(2, &image, &settings).expect("host run"));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_same_rows(&format!("{settings:?} image {i}"), g, w);
        }
    }
    // Nothing given: the model's own, not what the replay before left in the buffer.
    let got = rows(&device.run(2, &image).expect("device run"));
    let want = rows(&host.run(2, &image).expect("host run"));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_same_rows(&format!("defaults image {i}"), g, w);
    }
    assert_eq!(
        gpu_nn::net::cuda::graphs_captured(),
        captured,
        "changing the settings captured no graph"
    );
}

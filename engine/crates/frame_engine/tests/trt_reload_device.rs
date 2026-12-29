//! A TensorRT model loads and unloads again and again while another thread captures CUDA graphs, as a
//! model on the engine's own kernels does when it loads. The unload of one model beside the load of
//! another failed the load with `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` (release round RR20):
//! `gpu_ctx_gate` keeps the two apart. It needs a card, `libnvinfer.so.11` and a repository whose
//! models have their engines built (`scripts/test/build_test_engines.sh`).
//!
//! ```text
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 \
//! OP_TRT_TEST_MODELS=<repository> OP_TRT_LIB_DIR=<folder of libnvinfer.so.11> \
//!   cargo test --release -p frame_engine --features gpu-tests --test trt_reload_device -- \
//!   --ignored --nocapture
//! ```
//!
//! The file also holds the second case of plan 34 card J3: a `gpu_frame` pinned block dropped while
//! another thread captures. It is here, and not beside the first case (`gpu_nn`'s
//! `trunk_captures.rs`), because `gpu_nn` may not depend on `gpu_frame`. It needs a card only:
//! run it by the name filter `a_pinned_buf`.
#![cfg(feature = "gpu-tests")]

mod device_rig;

use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use device_rig::{env_path, native_on_tensorrt};
use frame_engine::engine::native::{NativeConfig, default_ocr_shapes};
use frame_engine::repository::ModelRepository;
use gpu_frame::{Context, PinnedBuf};
use gpu_nn::kernels::{Options, open_runtime};
use gpu_runtime::gated;

const MODEL: &str = "yolov11_small_trt_end2end";
const RELOADS: usize = 5;
/// Captures that must have run beside the reloads for the test to count.
const MIN_CAPTURES: usize = 100;
/// How long the pinned blocks are dropped beside the captures.
const FREES_FOR: Duration = Duration::from_millis(1500);
/// Captures that must have run beside those drops for the case to count.
const MIN_CAPTURES_BESIDE_FREES: usize = 20;

/// Captures a graph of many memsets, again and again, until `stop`; returns how many it made.
fn capturing(stop: &AtomicBool) -> Result<usize, Box<dyn Error + Send + Sync>> {
    let runtime = open_runtime(0, Options::default())?;
    let stream = runtime.stream();
    let mut buffer = stream.alloc_zeros::<u8>(1 << 20)?;
    stream.synchronize()?;
    let mut made = 0;
    while !stop.load(Ordering::Relaxed) {
        // SAFETY: the buffer outlives the graph, which is dropped at the end of this round and never
        // launched; no other thread uses this runtime's stream.
        unsafe {
            gated::capture_nonempty::<Box<dyn Error + Send + Sync>>(runtime.gpu(), || {
                for _ in 0..300 {
                    stream.memset_zeros(&mut buffer)?;
                }
                Ok(())
            })
        }?;
        made += 1;
    }
    Ok(made)
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn a_tensorrt_model_reloads_beside_stream_captures_and_neither_fails() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let config = NativeConfig {
        pool_bytes: 64 << 20,
        reserve_bytes: 1 << 30,
        model_dir: env_path("OP_TRT_TEST_MODELS"),
        call_timeout: Duration::from_secs(30),
        ocr_shapes: default_ocr_shapes(),
        preload: Vec::new(),
        rect_shapes: false,
    };
    let (native, _dev) = native_on_tensorrt(&config, None).expect("the engine starts");
    let stop = AtomicBool::new(false);
    let (captures, reloads) = std::thread::scope(|s| {
        let captures = s.spawn(|| capturing(&stop));
        let reloads = (0..RELOADS).try_for_each(|_| {
            rt.block_on(native.repository.load(MODEL))
                .map_err(|e| format!("the load: {e}"))?;
            let failed = native.repository.unload_all();
            if failed.is_empty() {
                Ok(())
            } else {
                Err(format!("the unload: {failed:?}"))
            }
        });
        stop.store(true, Ordering::Relaxed);
        (captures.join().expect("the capturing thread"), reloads)
    });
    reloads.expect("every reload works beside the captures");
    let captures = captures.expect("every capture holds beside the reloads");
    assert!(captures >= MIN_CAPTURES, "only {captures} captures ran");
}

/// Dropping a [`PinnedBuf`] is a raw `cuMemFreeHost` that does not take the capture gate. Whether
/// the driver holds it against a capture on another thread is written in no document: this is the
/// answer for this kind of block, and what a gated free of card J3 would have to keep green. The
/// drop ignores the result of the free, so what is judged is the captures.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_pinned_buf_dropped_while_another_thread_captures_does_not_break_it() {
    gpu_parity::inputs::require_gpu_switch();
    let ctx = Context::new(0).expect("a context");
    let stop = AtomicBool::new(false);
    let (captures, frees) = std::thread::scope(|s| {
        let captures = s.spawn(|| capturing(&stop));
        let start = Instant::now();
        let mut frees = Ok(());
        // no panic in here: the capturing thread ends only once `stop` is set
        while frees.is_ok() && start.elapsed() < FREES_FOR {
            frees = PinnedBuf::new(&ctx, 1 << 20).map(drop);
        }
        stop.store(true, Ordering::Relaxed);
        (captures.join().expect("the capturing thread"), frees)
    });
    frees.expect("every pinned block is made beside the captures");
    let captures = captures.expect("every capture holds beside the drops");
    assert!(
        captures >= MIN_CAPTURES_BESIDE_FREES,
        "only {captures} captures ran"
    );
}

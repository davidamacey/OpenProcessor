//! Every model session of the engine runs on a stream of its own (plan 06, lane B2). Needs a card:
//! `CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test session_streams_device`.
#![cfg(feature = "gpu-tests")]

use std::sync::Arc;

use frame_engine::metrics::Metrics;
use frame_engine::models::device::CudaSessions;
use gpu_nn::kernels::{Options, open_runtime};
use gpu_nn::net::fp16::Precision;

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn each_session_gets_a_runtime_and_a_stream_of_its_own() {
    let metrics = Metrics::new();
    let first = Arc::new(open_runtime(0, Options::default()).expect("the first runtime"));
    let sessions = CudaSessions::new(first.clone(), Precision::Fp16, metrics.models.clone());
    let a = sessions.session_runtime().expect("a runtime");
    let b = sessions.session_runtime().expect("a runtime");
    let streams = [&first, &a, &b].map(|r| r.stream().cu_stream() as usize);
    assert!(
        streams[0] != streams[1] && streams[0] != streams[2] && streams[1] != streams[2],
        "three runtimes, three streams: {streams:?}"
    );
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_runtime_whose_session_is_gone_is_the_next_sessions() {
    let metrics = Metrics::new();
    let first = Arc::new(open_runtime(0, Options::default()).expect("the first runtime"));
    let sessions = CudaSessions::new(first, Precision::Fp16, metrics.models.clone());
    let kept = sessions.session_runtime().expect("a runtime");
    let gone = sessions.session_runtime().expect("a runtime");
    let gone_at = Arc::as_ptr(&gone);
    drop(gone);
    let next = sessions.session_runtime().expect("a runtime");
    assert_eq!(
        Arc::as_ptr(&next),
        gone_at,
        "the unloaded session's runtime is reused"
    );
    assert_ne!(
        Arc::as_ptr(&next),
        Arc::as_ptr(&kept),
        "a loaded session's is not"
    );
}

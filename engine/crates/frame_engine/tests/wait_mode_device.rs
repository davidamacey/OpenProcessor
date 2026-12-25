//! The wait modes of `OP_FRAME_ENGINE_WAIT` on a card: the driver takes each flag on the retained
//! primary context, and a stream wait ends under each. That a waiting thread sleeps under `block`
//! is a measurement (the process's CPU seconds), not judged here. Needs a card:
//! `CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test wait_mode_device`.
#![cfg(feature = "gpu-tests")]

use gpu_frame::{Context, Stream, WaitMode};

#[test]
#[ignore = "needs a card"]
fn the_driver_takes_every_wait_mode_and_streams_still_wait() {
    let ctx = Context::new(0).expect("a card");
    for mode in [WaitMode::Block, WaitMode::Spin, WaitMode::Auto] {
        assert_eq!(ctx.set_wait_mode(mode), Ok(()), "{mode}");
        let stream = Stream::new(&ctx).expect("stream");
        assert_eq!(stream.synchronize(), Ok(()), "{mode}");
    }
}

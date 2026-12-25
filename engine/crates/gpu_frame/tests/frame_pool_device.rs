//! The frame pool on a card (`scripts/test/gpu_device_tests.sh` runs these).

use std::sync::Arc;

use gpu_frame::{Context, DeviceCap, FramePool, Stream};

fn card() -> Arc<Context> {
    Context::new(0).expect("card 0")
}

/// The source of an ordered upload may be overwritten as soon as the call returns, although the
/// copy is queued behind other work of the stream, and a read queued on the same stream sees the
/// uploaded bytes.
#[test]
#[ignore = "needs a card"]
fn an_ordered_upload_keeps_its_bytes_when_its_source_is_reused_at_once() {
    let ctx = card();
    let stream = Stream::new(&ctx).expect("stream");
    let pool = FramePool::new(&ctx, DeviceCap::new(256 << 20)).expect("pool");
    let ahead = pool
        .alloc(128 << 20, &stream)
        .expect("work to queue behind");
    // a weight set's size, and one far past it
    for len in [4 << 10, 8 << 20] {
        stream.memset(&ahead, 0, ahead.len(), 1).expect("memset");
        let mut source = vec![7u8; len];
        let buf = pool.upload_ordered(&source, &stream).expect("upload");
        source.fill(0);
        let bytes = stream.read_to_host(&buf).expect("read");
        assert!(bytes.iter().all(|&b| b == 7), "{len} bytes");
    }
}

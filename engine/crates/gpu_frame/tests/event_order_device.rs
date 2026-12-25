//! [`Event::order`] on a card: the device-side wait of a stream another crate owns.
//! `scripts/test/gpu_device_tests.sh` runs it.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use cudakit::cudarc::driver::{CudaContext, result};
use gpu_frame::{Context, CudaError, Event, InputArena, Stream};

const SLOT: usize = 1 << 20;

fn card() -> Arc<Context> {
    Context::new(0).expect("card 0")
}

/// Blocks the stream it runs on until the sender of `arg` is gone, or 30 s, so that a failing test
/// cannot hang. It makes no CUDA call (CUDA Driver API, `cuLaunchHostFunc`).
unsafe extern "C" fn until_let_go(arg: *mut std::ffi::c_void) {
    // SAFETY: `arg` is the boxed receiver `hold` made for exactly this call.
    let held = unsafe { Box::from_raw(arg.cast::<Receiver<()>>()) };
    let _ = held.recv_timeout(Duration::from_secs(30));
}

/// Holds `stream` back on the device until the returned sender is dropped.
fn hold(stream: &Stream) -> Sender<()> {
    let (let_go, held) = channel();
    let arg = Box::into_raw(Box::new(held)).cast();
    // SAFETY: the stream is live, and the function takes `arg` back once.
    unsafe {
        result::stream::launch_host_function(stream.cuda_stream().cu_stream(), until_let_go, arg)
    }
    .expect("hold the stream");
    let_go
}

/// A cudarc stream another crate owns, ordered after an event, runs nothing queued on it later
/// until the event is over, and the host does not wait for that. The writer is held back; a third
/// stream, not ordered, finishes the same work meanwhile, so a missing wait shows as a marker that
/// completes too early.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_cudarc_stream_ordered_after_an_event_waits_for_it_on_the_card() {
    let ctx = card();
    let writer = Stream::new(&ctx).expect("stream");
    let free = Stream::new(&ctx).expect("stream");
    let owner = CudaContext::new(0).expect("the card's context, as another crate opens it");
    let reader = owner.new_stream().expect("another crate's stream");
    let arena = InputArena::new(&ctx, 3 * SLOT).expect("arena");
    let [source, copy, other] = [(); 3].map(|()| arena.slice_now(SLOT).expect("a slot"));
    writer.memset(&source, 0, SLOT, 0).expect("zero the source");
    writer.synchronize().expect("zeroed");

    let let_go = hold(&writer);
    writer.memset(&source, 0, SLOT, 9).expect("memset");
    let event = writer.record().expect("event");
    event.order(&ctx, &reader).expect("order the reader");
    let queue_copy = |to: &gpu_frame::InputSlot, stream| {
        use gpu_frame::DeviceRange;
        // SAFETY: both slots are live device memory of the context, `SLOT` bytes long, until the
        // streams are synchronized below.
        unsafe { result::memcpy_dtod_async(to.device_addr(), source.device_addr(), SLOT, stream) }
            .expect("queue the copy");
    };
    queue_copy(&copy, reader.cu_stream());
    let after_the_wait = Event::record_on(&ctx, &reader).expect("a marker behind the wait");
    // the wait took the event's state: the event may go before it is over
    assert!(!event.is_complete(), "the writer is held back");
    drop(event);
    for _ in 0..100 {
        queue_copy(&other, free.cuda_stream().cu_stream());
        free.synchronize().expect("the free stream runs");
    }
    assert!(!after_the_wait.is_complete(), "the reader waits");

    drop(let_go);
    after_the_wait.synchronize().expect("the reader runs on");
    let bytes = free.read_to_host(&copy).expect("read");
    assert!(bytes.iter().all(|&b| b == 9), "the reader read too early");
}

/// An event orders only a stream of its own context; the refusal is ours, before the driver is
/// asked.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn an_event_does_not_order_a_stream_of_another_context() {
    let ctx = card();
    let event = Stream::new(&ctx)
        .and_then(|stream| stream.record())
        .expect("event");
    let other = CudaContext::new_non_primary(0, 0).expect("a second context on the card");
    let foreign = other.new_stream().expect("a stream of the second context");
    let refused = event
        .order(&ctx, &foreign)
        .expect_err("a stream of another context");
    assert!(
        matches!(refused, CudaError::Invalid { .. }),
        "answered {refused:?}"
    );
}

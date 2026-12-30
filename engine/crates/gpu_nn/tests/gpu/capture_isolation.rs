//! A graph capture on one thread while other threads open runtimes, make streams and load kernels.
//!
//! The driver refuses `cuCtxSynchronize` while any stream of the context is being captured, whatever
//! the capture mode, and invalidates the capture. cudarc's first stream of a context object makes one,
//! and `cudakit::Runtime::open` makes a context object, so a model loading on one thread broke the
//! capture of another and was itself refused (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` and
//! `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`). A legacy-stream copy or memset, a pageable copy, a
//! synchronous allocation and a pinned allocation on another thread were measured and do not break a
//! capture of a non-blocking stream. Preparing cuBLAS or cuBLASLt (a handle and a workspace) did, and so did dropping a runtime that had. `gpu_ctx_gate` makes the two kinds of call take turns.
//!
//! Pending wave run: `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- capture_isolation`

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cudakit::{Error, Library};
use gpu_nn::kernels::vprep::Vprep;
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_runtime::gated;

use crate::device::open;

/// How long the other thread keeps doing its operation.
const RUN: Duration = Duration::from_millis(1500);
/// Captures the capturing thread must finish for the run to count.
const MIN_CAPTURES: usize = 20;
/// The longest a run goes on for them. A call that takes the driver's lock over and over slows a capture to half a
/// second (a pinned block made and freed in a loop), and slow is not broken.
const LONGEST: Duration = Duration::from_secs(120);

/// Captures a graph of many memsets, again and again, until `stop`, and counts them in `made`.
fn capturing(stop: &AtomicBool, made: &AtomicUsize) -> Result<(), Error> {
    let runtime = open_runtime(0, Options::default())?;
    let stream = runtime.stream();
    let mut buffer = stream.alloc_zeros::<u8>(1 << 20)?;
    stream.synchronize()?;
    while !stop.load(Ordering::Relaxed) {
        // SAFETY: the buffer outlives the graph, which is dropped at the end of this round after the
        // stream is synchronized; no other thread uses this runtime's stream.
        let graph = unsafe {
            gated::capture_nonempty::<Error>(runtime.gpu(), || {
                for _ in 0..300 {
                    stream.memset_zeros(&mut buffer)?;
                }
                Ok(())
            })
        }?;
        graph.launch()?;
        stream.synchronize()?;
        made.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

/// Runs `other` on this thread while another thread captures: for [`RUN`], and on until [`MIN_CAPTURES`] are made.
pub fn beside_a_capture(other: impl Fn() -> Result<(), Error>) -> Result<(), Error> {
    let (stop, made) = (AtomicBool::new(false), AtomicUsize::new(0));
    let done = std::thread::scope(|s| {
        let capture = s.spawn(|| capturing(&stop, &made));
        let start = Instant::now();
        let mut result = Ok(());
        let goes_on = |spent: Duration| {
            let short = made.load(Ordering::Relaxed) < MIN_CAPTURES;
            spent < RUN || (short && spent < LONGEST && !capture.is_finished())
        };
        while result.is_ok() && goes_on(start.elapsed()) {
            result = other();
        }
        stop.store(true, Ordering::Relaxed);
        (capture.join().expect("the capturing thread"), result)
    });
    let (captures, other) = done;
    other?;
    captures?;
    let made = made.load(Ordering::Relaxed);
    assert!(made >= MIN_CAPTURES, "only {made} captures ran");
    Ok(())
}

#[test]
fn a_runtime_opened_while_another_thread_captures_opens_and_the_capture_holds() -> Result<(), Error>
{
    open()?;
    beside_a_capture(|| open_runtime(0, Options::default()).map(drop))
}

#[test]
fn a_stream_and_kernels_made_while_another_thread_captures_do_not_break_it() -> Result<(), Error> {
    open()?;
    let opened = AtomicUsize::new(0);
    beside_a_capture(|| {
        let runtime: NnRuntime = open_runtime(0, Options::default())?;
        Vprep::load(&runtime)?;
        gated::new_stream(runtime.context())?;
        opened.fetch_add(1, Ordering::Relaxed);
        Ok(())
    })?;
    assert!(opened.load(Ordering::Relaxed) > 0);
    Ok(())
}

#[test]
fn a_library_prepared_while_another_thread_captures_does_not_break_it() -> Result<(), Error> {
    open()?;
    beside_a_capture(|| {
        let runtime: NnRuntime = open_runtime(0, Options::default())?;
        gated::prepare(runtime.gpu(), Library::CublasLt)?;
        gated::prepare(runtime.gpu(), Library::Cublas)?;
        // Destroying a cuBLAS handle waits for the context, as `close_runtime` says.
        gated::close_runtime(runtime);
        Ok(())
    })
}

//! What may happen around the capture a session of one batch makes on its second call: the capture
//! fails, other sessions run in the same buffers first, its input is still being written, and other
//! threads serve, load and free pinned memory beside it. The stand-in engine is `trunk.rs`'s.
//!
//! Pending wave run, as `trunk.rs`:
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- trunk_captures`

use std::ffi::c_void;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use cudakit::Error;
use cudakit::cudarc::driver::sys::CUstreamCaptureStatus;
use cudakit::cudarc::driver::{DevicePtr, result};
use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::cuda::{
    Consumed, ContextKey, DeviceSource, ReadMode, ReadyEvent, SharedSizes, TrunkBuffers,
    TrunkSession,
};
use gpu_runtime::NoSink;

use crate::capture_isolation::beside_a_capture;
use crate::device::open;
use crate::trunk::{
    C, Counts, Fault, MAX_BATCH, PER_IMAGE, ROWS, bytes, host_answer, map_a, map_b, on_card,
    session_counted,
};

/// Sessions made and captured while other threads work.
const CAPTURES: usize = 20;
/// The most models loaded beside them: each keeps its session to the end.
const MAX_LOADS: usize = 64;

fn at(batch: usize) -> ContextKey {
    ContextKey { shape: 0, batch }
}

/// A guarded session of every batch, or of the batch `only`, on `runtime`.
fn guarded(
    runtime: &Arc<NnRuntime>,
    (shared, only): (Option<&TrunkBuffers>, Option<usize>),
    counts: &Counts,
) -> TrunkSession {
    let how = (true, ReadMode::Pinned);
    session_counted(runtime, None, how, (shared, only), counts).expect("the session loads")
}

fn near(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-5 * (1.0 + w.abs()),
            "{what}: {g} against {w}"
        );
    }
}

/// The first maximum of each row of `rows`: its column and its value.
fn first_maxima(rows: &[f32]) -> (Vec<u32>, Vec<f32>) {
    rows.chunks(C)
        .map(|row| {
            row.iter()
                .enumerate()
                .fold((u32::MAX, f32::NEG_INFINITY), |(at, best), (i, v)| {
                    if *v > best {
                        (i as u32, *v)
                    } else {
                        (at, best)
                    }
                })
        })
        .unzip()
}

/// Runs `batch` images of input number `seed` on a guarded session, a NaN in the image `nan`, and
/// holds the answer to the host's: `nan` is flagged alone, and every other image has the host's rows
/// or, read by best class, their first maxima.
fn answers_as_the_host(
    session: &mut TrunkSession,
    (batch, seed): (usize, usize),
    nan: Option<usize>,
    best: bool,
) {
    let what = format!("batch {batch}, input {seed}, best-class read {best}");
    let mut a = map_a(seed);
    a.truncate(batch * PER_IMAGE);
    if let Some(image) = nan {
        a[image * PER_IMAGE + 9] = f32::NAN;
    }
    let want = host_answer(batch, &a, &map_b(None));
    let images = |per_image: usize| {
        (0..batch)
            .filter(move |image| Some(*image) != nan)
            .map(move |image| -> Range<usize> { image * per_image..(image + 1) * per_image })
    };
    let (_input, parts) = on_card(session, &a);
    let flagged = if best {
        let read = session
            .run_best_from_device(at(batch), &parts, C)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(read.index.len(), batch * ROWS, "{what}");
        for (rows, values) in images(ROWS).zip(images(PER_IMAGE)) {
            let (index, value) = first_maxima(&want[values]);
            assert_eq!(read.index[rows.clone()], index, "{what}");
            near(&read.value[rows], &value, &what);
        }
        read.flagged
    } else {
        let read = session
            .run_from_device(at(batch), &parts)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(read.rows.len(), want.len(), "{what}");
        for values in images(PER_IMAGE) {
            near(&read.rows[values.clone()], &want[values], &what);
        }
        read.flagged
    };
    assert_eq!(flagged, nan.into_iter().collect::<Vec<_>>(), "{what}");
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_capture_that_fails_leaves_the_stream_usable_and_the_next_call_captures() -> Result<(), Error> {
    for fault in [Fault::Refuses, Fault::Synchronizes, Fault::Panics] {
        let runtime = open()?;
        let counts = Counts::default();
        let mut session = guarded(&runtime, (None, Some(2)), &counts);
        answers_as_the_host(&mut session, (2, 0), None, false);
        assert_eq!(counts.enqueues(), 1, "{fault:?}");

        *counts.fault.lock().expect("lock") = Some(fault);
        let input = bytes(&map_a(1)[..2 * PER_IMAGE]);
        let second = catch_unwind(AssertUnwindSafe(|| session.run(at(2), &input)));
        assert!(
            !matches!(second, Ok(Ok(_))),
            "{fault:?}: the call that captures failed"
        );
        assert_eq!(counts.enqueues(), 2, "{fault:?}");
        assert_eq!(
            session.stream().capture_status()?,
            CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
            "{fault:?}: the stream is still capturing"
        );
        // the first stream of a context object synchronizes the whole context, which the driver
        // refuses while any stream captures
        open()?;

        // captured by the third call, replayed by the fourth
        for seed in [2, 3] {
            answers_as_the_host(&mut session, (2, seed), None, false);
            assert_eq!(counts.enqueues(), 3, "{fault:?}, input {seed}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn other_sessions_run_between_a_first_pass_and_its_capture() -> Result<(), Error> {
    let runtime = open()?;
    let owned = guarded(&runtime, (None, None), &Counts::default());
    // the rows and the guard's flags of the largest batch
    let sizes = SharedSizes::of(owned.layout(), MAX_BATCH * (PER_IMAGE + 1) * 4);
    drop(owned);
    for best in [false, true] {
        let shared = TrunkBuffers::new(&runtime, sizes, Arc::new(NoSink)).expect("the buffers");
        // two sessions of one batch, and one of every batch, captured at load
        let mut sessions = [Some(2), Some(MAX_BATCH), None].map(|only| {
            let counts = Counts::default();
            let session = guarded(&runtime, (Some(&shared), only), &counts);
            (session, only, counts)
        });
        // round 0 is the first pass of the one-batch sessions, round 1 captures, round 2 replays;
        // the others write the same input, arena and flags between two rounds of each
        for round in 0..3 {
            for (place, (session, only, _)) in sessions.iter_mut().enumerate() {
                let batch = only.unwrap_or(round + 1);
                let seed = 3 * round + place;
                let nan = (seed % 2 == 1).then_some(seed % batch);
                answers_as_the_host(session, (batch, seed), nan, best);
            }
        }
        for (_, only, counts) in &sessions {
            let want = if only.is_some() { 2 } else { 2 * MAX_BATCH };
            assert_eq!(counts.enqueues(), want, "the session of {only:?}");
        }
    }
    Ok(())
}

/// Holds the stream that queued it back for long enough that a call made next finds it busy.
unsafe extern "C" fn hold_back(_: *mut c_void) {
    std::thread::sleep(Duration::from_millis(100));
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_capture_waits_for_an_input_still_being_written() -> Result<(), Error> {
    // the writer has a context object and a stream of its own, as the frame engine has
    let (runtime, writer) = (open()?, open()?);
    let counts = Counts::default();
    let mut session = guarded(&runtime, (None, Some(2)), &counts);
    let stream = writer.stream();
    let bytes_of = |seed: usize| bytes(&map_a(seed)[..2 * PER_IMAGE]);
    let mut slot = stream.clone_htod(&bytes_of(9))?;
    let addr = {
        let (addr, _guard) = slot.device_ptr(stream);
        addr
    };
    // the first pass, the call that captures, the replay: each input written over the last one
    // while the call is already made, so a call that did not wait would answer the last input
    for (seed, enqueues) in [(0, 1), (1, 2), (2, 2)] {
        let input = stream.clone_htod(&bytes_of(seed))?;
        // SAFETY: the stream is alive, and the function reads no argument.
        unsafe {
            result::stream::launch_host_function(
                stream.cu_stream(),
                hold_back,
                std::ptr::null_mut(),
            )
        }?;
        stream.memcpy_dtod(&input, &mut slot)?;
        let written = stream.record_event(None)?;
        // SAFETY: `written` lives past the call that waits for it.
        let ready = unsafe { ReadyEvent::from_raw(written.cu_event() as usize) };
        let consumed = Consumed::new();
        let part = DeviceSource::new(addr, input.len())
            .after(ready)
            .reporting(Arc::clone(&consumed));
        let read = session
            .run_from_device(at(2), &[part])
            .unwrap_or_else(|e| panic!("input {seed}: {e}"));
        let want = host_answer(2, &map_a(seed), &map_b(None));
        near(&read.rows, &want, &format!("input {seed}"));
        assert!(read.flagged.is_empty(), "input {seed}");
        assert_eq!(counts.enqueues(), enqueues, "input {seed}");
        let done = consumed.completion().expect("the call read the slot");
        assert!(
            done.is_complete(),
            "the slot is free once the call returned"
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_one_batch_session_captures_while_another_model_serves_and_loads() -> Result<(), Error> {
    let (runtime, serving) = (open()?, open()?);
    let stop = AtomicBool::new(false);
    // Every session is handed back and dropped after the threads end: the product drops a model's
    // sessions inside the gate, which is not what this test looks at.
    let (captured, served, loaded) = std::thread::scope(|s| {
        let serve = s.spawn(|| {
            let mut session = guarded(&serving, (None, None), &Counts::default());
            let mut calls = 0;
            while calls == 0 || !stop.load(Ordering::Relaxed) {
                answers_as_the_host(&mut session, (calls % MAX_BATCH + 1, calls), None, true);
                calls += 1;
            }
            (session, calls)
        });
        let load = s.spawn(|| {
            let mut sessions = Vec::new();
            while sessions.is_empty()
                || (sessions.len() < MAX_LOADS && !stop.load(Ordering::Relaxed))
            {
                let runtime = open().expect("a runtime opens beside a capture");
                let mut session = guarded(&runtime, (None, Some(1)), &Counts::default());
                answers_as_the_host(&mut session, (1, sessions.len()), None, false);
                sessions.push(session);
            }
            sessions
        });
        let capture = s.spawn(|| {
            (0..CAPTURES)
                .map(|round| {
                    let counts = Counts::default();
                    let mut session = guarded(&runtime, (None, Some(2)), &counts);
                    for call in 0..3 {
                        answers_as_the_host(&mut session, (2, 3 * round + call), None, false);
                    }
                    assert_eq!(
                        counts.enqueues(),
                        2,
                        "session {round}: one pass, one capture"
                    );
                    session
                })
                .collect::<Vec<_>>()
        });
        // joined first, and `stop` set whatever its outcome, so the others always end
        let captured = capture.join();
        stop.store(true, Ordering::Relaxed);
        (captured, serve.join(), load.join())
    });
    let captured = captured.expect("the capturing thread");
    let (_session, calls) = served.expect("the serving thread");
    let loaded = loaded.expect("the loading thread");
    assert_eq!(captured.len(), CAPTURES);
    assert!(
        calls > 1,
        "only {calls} calls were served beside the captures"
    );
    assert!(
        loaded.len() > 1,
        "only {} models were loaded beside the captures",
        loaded.len()
    );
    Ok(())
}

/// `cuMemFreeHost` waits for the work of every stream of the context (`session_streams.rs`). Whether
/// the driver holds that wait against a capture on another thread, as it does `cuCtxSynchronize`, is
/// written in no document: this test is the answer.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_pinned_block_freed_while_another_thread_captures_does_not_break_it() -> Result<(), Error> {
    let runtime = open()?;
    beside_a_capture(|| {
        // SAFETY: the block is freed without being read.
        let block = unsafe { runtime.context().alloc_pinned_with_flags::<u8>(1 << 20, 0) }?;
        drop(block);
        // cudarc stores the error of a free instead of returning it
        runtime.context().check_err().map_err(Error::from)
    })
}

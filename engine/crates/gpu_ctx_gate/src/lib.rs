//! Keeps a CUDA stream capture and a whole-context synchronize apart.
//!
//! While any stream of a context is being captured, `cuCtxSynchronize` from any thread of the process
//! fails with `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` and invalidates the capture
//! (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`), whatever capture mode the capture used. The calls that
//! synchronize the context are not only the explicit ones: cudarc's `CudaContext::new_stream` does it
//! for the first stream of each context object (`cudakit::Gpu::open` makes one), and nvJPEG's free
//! callbacks of `gpu_frame` do it on every decode. TensorRT's calls that make or destroy a runtime, an
//! engine or an execution context (`gpu_trt`), and the end of a model's runner, which frees its
//! sessions, are held to the same rule: an unload beside a load invalidated the load's capture. So are
//! the creation and the destruction of an NVDEC decoder (`gpu_video`): a clip that began or ended
//! while a text model captured a shape it saw for the second time failed that text call. The gate
//! is the process's one rule that the two kinds of call take turns:
//!
//! * [`capture`] holds the gate for the whole capture; any number of captures hold it together.
//! * [`context_wide`] holds it for one such call; any number of those hold it together.
//! * A capture that is waiting goes before the context-wide calls that arrive after it, so a stream
//!   of short synchronizes cannot keep a model load out for ever.
//!
//! One gate serves every card of the process: a capture on one card holds back a synchronize on
//! another for the length of the capture (milliseconds), which keeps the rule free of ordinals.
//!
//! The crate has no CUDA type: the driver's rule is the whole reason for it, and the layering check
//! keeps it that way. Docs read: CUDA Programming Guide, "CUDA Graphs", "Stream Capture", "Prohibited
//! and Unhandled Operations" ("It is also invalid to query the execution status of or synchronize a
//! broader handle ... such as a device or context handle when any associated stream is in capture
//! mode",
//! <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html>); Rust `std::sync::Condvar`.
#![forbid(unsafe_code)]

use std::cell::Cell;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// Threads in each kind of section, and the captures waiting to start.
#[derive(Debug)]
struct State {
    captures: usize,
    context_wide: usize,
    captures_waiting: usize,
}

static STATE: Mutex<State> = Mutex::new(State {
    captures: 0,
    context_wide: 0,
    captures_waiting: 0,
});
static CHANGED: Condvar = Condvar::new();

thread_local! {
    /// Sections of each kind this thread is inside: a nested section passes straight through, so a
    /// thread never waits for itself.
    static HELD: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// The state, whole after a panic: every change under the lock is one counter step.
fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Releases a section when dropped, a panic of the caller's closure included.
struct Section(Kind);

#[derive(Clone, Copy)]
enum Kind {
    Capture,
    ContextWide,
}

impl Section {
    fn enter(kind: Kind) -> Self {
        let (captures, wide) = HELD.get();
        match kind {
            Kind::Capture => HELD.set((captures + 1, wide)),
            Kind::ContextWide => HELD.set((captures, wide + 1)),
        }
        Self(kind)
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        let (captures, wide) = HELD.get();
        let mut state = state();
        match self.0 {
            Kind::Capture => {
                HELD.set((captures - 1, wide));
                state.captures -= 1;
            }
            Kind::ContextWide => {
                HELD.set((captures, wide - 1));
                state.context_wide -= 1;
            }
        }
        drop(state);
        CHANGED.notify_all();
    }
}

/// Runs `run`, which captures a stream, with no context-wide call running in the process.
///
/// Call it around `begin_capture` to `end_capture` and nothing longer: a context-wide call waits for
/// it. A thread already inside a context-wide section runs `run` at once (the driver then answers the
/// capture itself).
pub fn capture<T>(run: impl FnOnce() -> T) -> T {
    let (_, wide) = HELD.get();
    if wide == 0 {
        let mut state = state();
        state.captures_waiting += 1;
        while state.context_wide > 0 {
            state = CHANGED.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        state.captures_waiting -= 1;
        state.captures += 1;
    } else {
        state().captures += 1;
    }
    let _section = Section::enter(Kind::Capture);
    run()
}

/// Runs `run`, a whole-context synchronize or a call that makes one, with no capture running in the
/// process.
///
/// A thread that is itself capturing runs `run` at once: waiting would hang it, and the driver's own
/// refusal of the synchronize is the answer the caller should see.
pub fn context_wide<T>(run: impl FnOnce() -> T) -> T {
    let (captures, wide) = HELD.get();
    let mut state = state();
    if captures == 0 && wide == 0 {
        while state.captures > 0 || state.captures_waiting > 0 {
            state = CHANGED.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }
    state.context_wide += 1;
    drop(state);
    let _section = Section::enter(Kind::ContextWide);
    run()
}

#[cfg(test)]
mod tests;

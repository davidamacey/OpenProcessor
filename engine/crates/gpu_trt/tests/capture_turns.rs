//! Making or destroying a TensorRT object waits for a stream capture on another thread to end
//! (`gpu_ctx_gate`): beside one it invalidates the capture, and the model being loaded fails.

mod common;

use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread;
use std::time::Duration;

use common::{MIB, Mode, PLAN, fake, runtime};
use gpu_trt::{Context, Engine};

/// How long a call may show that it does not wait; the fake's calls take microseconds.
const WATCHED: Duration = Duration::from_millis(100);
const BOUND: Duration = Duration::from_secs(10);

/// Runs `call` while another thread captures, checks that it ends only after the capture, and
/// returns what it made.
fn waits_for_a_capture<T: Send>(what: &str, call: impl FnOnce() -> T + Send) -> T {
    let (capturing, started) = channel();
    let (release, released) = channel::<()>();
    let (made, answer) = channel();
    thread::scope(|s| {
        s.spawn(move || {
            gpu_ctx_gate::capture(|| {
                capturing.send(()).expect("the test listens");
                // An error is the test having failed: the capture ends either way.
                let _ = released.recv_timeout(BOUND);
            });
        });
        started.recv_timeout(BOUND).expect("the capture starts");
        s.spawn(move || {
            let _ = made.send(call());
        });
        let early = answer.recv_timeout(WATCHED);
        release.send(()).expect("the capture is held");
        assert!(
            matches!(early, Err(RecvTimeoutError::Timeout)),
            "{what} ran beside a stream capture"
        );
        answer.recv_timeout(BOUND).expect("the call ends")
    })
}

#[test]
fn objects_are_made_and_destroyed_only_between_captures() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let rt = waits_for_a_capture("creating a runtime", || runtime(&fake, &memory, 64 * MIB).0);
    let engine = waits_for_a_capture("deserializing an engine", || {
        Engine::deserialize(&rt, PLAN).expect("the engine")
    });
    let context = waits_for_a_capture("creating a context", || {
        Context::new_user_managed(&engine).expect("the context")
    });
    waits_for_a_capture("destroying a context", || drop(context));
    waits_for_a_capture("destroying an engine", || drop(engine));
    waits_for_a_capture("destroying a runtime", || drop(rt));
}

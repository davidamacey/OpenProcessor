//! A call on a hostile file ends in bounded time or fails its test: the file is read on a thread of its
//! own, which a test that gave up on it leaves behind.

use std::sync::mpsc;
use std::time::Duration;

/// Far longer than any of the files takes, on a host with much else to do.
const LIMIT: Duration = Duration::from_secs(60);

/// What `work` gives.
pub fn within<T: Send + 'static>(what: &str, work: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, waits) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        // a test that gave up does not wait for it
        let _ = done.send(work());
    });
    match waits.recv_timeout(LIMIT) {
        Ok(given) => given,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{what}: no answer in {LIMIT:?}"),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let panicked = thread.join().expect_err("it gave nothing");
            panic!("{what}: {}", gpu_video::panic_message(panicked.as_ref()));
        }
    }
}

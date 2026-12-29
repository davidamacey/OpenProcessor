//! The bounded wait of a job for the load it needs.

use std::time::Duration;

use op_segment::Status;
use tokio::sync::oneshot::error::RecvError;
use tokio::sync::{oneshot, watch};

/// The answer of a job that was taken. A model that is not loaded yet is waited for at most `load_wait`;
/// `None` when it did not come in that time, and the job is then given up (its load goes on). A load that
/// is refused or fails answers the job, and a loaded model is waited for without this limit: the caller
/// bounds the whole.
pub(crate) async fn answered<T>(
    mut model: watch::Receiver<Status>,
    mut reply: oneshot::Receiver<T>,
    load_wait: Duration,
) -> Option<Result<T, RecvError>> {
    let loaded = tokio::time::timeout(
        load_wait,
        model.wait_for(|status| matches!(status, Status::Ready | Status::NotReady(_))),
    );
    tokio::select! {
        biased;
        answer = &mut reply => return Some(answer),
        came = loaded => if came.is_err() {
            return None;
        },
    }
    Some(reply.await)
}

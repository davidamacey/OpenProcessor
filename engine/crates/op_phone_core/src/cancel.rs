//! The cancel token every long call takes.
//!
//! UniFFI has no native cancellation, not even where the platform has one: "build your
//! cancellation in a separate, library specific channel, for example a `cancel()` method that sets
//! a flag" (<https://mozilla.github.io/uniffi-rs/latest/futures.html#cancelling-async-code>). A
//! token is a [`tokio_util::sync::CancellationToken`], so a wait inside a call ends at once
//! instead of at the next flag check.

use std::future::Future;

use tokio_util::sync::CancellationToken;

/// The caller cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("cancelled")]
pub struct Cancelled;

/// A handle the caller keeps to stop the calls that were given a clone of it.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(CancellationToken);

impl CancelToken {
    /// A token that is not cancelled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stop every call that holds this token (now and later).
    pub fn cancel(&self) {
        self.0.cancel();
    }

    /// Whether [`CancelToken::cancel`] was called.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }

    /// Run `work`, giving up when the token is cancelled.
    ///
    /// # Errors
    ///
    /// [`Cancelled`].
    pub async fn run<F: Future>(&self, work: F) -> Result<F::Output, Cancelled> {
        tokio::select! {
            biased;
            () = self.0.cancelled() => Err(Cancelled),
            out = work => Ok(out),
        }
    }
}

//! How the engine process waits before it starts again after a failed run, and what it says meanwhile.
//!
//! Docker's `restart: always` already restarts the container with a delay that doubles from 100 ms and
//! is capped at one minute, and resets after the container has run 10 seconds ("Start containers
//! automatically" and the `docker run` restart-policy section of the Docker documentation). That is too
//! fast for a failure that repeats at every start (a refused model, a missing engine, a lost card): the
//! process would load the card and fail again many times a minute, and nothing would say why. The
//! orchestrators' crash-loop back-off is the model here: Kubernetes' pod lifecycle page, "Container
//! restarts": "an exponential backoff delay (10s, 20s, 40s, ...), that is capped at 300 seconds (5
//! minutes). Once a container has executed for 10 minutes without any problems, the kubelet resets the
//! restart backoff timer".
//!
//! Docker gives no such cap or reset and does not keep the reason, so the process keeps them itself, in a
//! small record in the container's own writable layer (it survives Docker's restarts of the container and
//! is gone with the container, which is a new deployment): a failed run (a refused start, a lost CUDA
//! context) writes the failure count and its reason; the next start waits what is left of the delay for
//! that count, serving the refusal front ([`crate::refused`]) so the API's health says why; a run that
//! stays up [`HEALTHY_AFTER`] clears the record, so a later failure is the first again.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// The delay after the first failure; each further failure doubles it.
pub const FIRST_DELAY: Duration = Duration::from_secs(10);
/// The longest delay.
pub const CAP: Duration = Duration::from_secs(300);
/// How long a run must stay up and serving for its failures to be forgotten.
pub const HEALTHY_AFTER: Duration = Duration::from_secs(600);

/// Where the record is kept: the container's writable `/tmp`, which Docker keeps when it restarts the
/// container.
pub const RECORD_PATH: &str = "/tmp/op-frame-engine-restart.json";

/// The last failure and how many runs in a row failed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Failure {
    /// Failed runs in a row, from 1.
    pub count: u32,
    /// Why the last one failed.
    pub reason: String,
    /// When it failed, seconds since the Unix epoch.
    pub at_unix: u64,
}

/// The delay that follows the `count`th failure in a row: 10 s doubling, at most 5 minutes.
#[must_use]
pub fn delay_after(count: u32) -> Duration {
    let doublings = count.saturating_sub(1).min(16);
    FIRST_DELAY.saturating_mul(1 << doublings).min(CAP)
}

impl Failure {
    /// What is left of the delay at `now_unix`: Docker's own wait before the start counts toward it.
    #[must_use]
    pub fn remaining(&self, now_unix: u64) -> Duration {
        delay_after(self.count)
            .saturating_sub(Duration::from_secs(now_unix.saturating_sub(self.at_unix)))
    }
}

/// Seconds since the Unix epoch.
#[must_use]
pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The record file.
#[derive(Debug, Clone)]
pub struct Ledger {
    path: PathBuf,
}

impl Ledger {
    /// The record at `path`.
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// The last failure; none when there is no record or it cannot be read (a process that cannot
    /// read its record starts, as a first start does, and says so).
    #[must_use]
    pub fn last(&self) -> Option<Failure> {
        let text = match fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return None,
            Err(e) => {
                tracing::warn!("restart record {}: {e}", self.path.display());
                return None;
            }
        };
        match serde_json::from_str(&text) {
            Ok(failure) => Some(failure),
            Err(e) => {
                tracing::warn!("restart record {}: {e}", self.path.display());
                None
            }
        }
    }

    /// Notes one more failed run, with its `reason`, at `now_unix`; the file is replaced whole.
    pub fn record(&self, reason: &str, now_unix: u64) {
        let count = self.last().map_or(0, |f| f.count).saturating_add(1);
        let failure = Failure {
            count,
            reason: reason.to_owned(),
            at_unix: now_unix,
        };
        if let Err(e) = self.write(&failure) {
            tracing::warn!("restart record {}: {e}", self.path.display());
        }
    }

    fn write(&self, failure: &Failure) -> io::Result<()> {
        let text = serde_json::to_string(failure).map_err(io::Error::other)?;
        let tmp = self.path.with_extension("tmp");
        fs::write(&tmp, text)?;
        fs::rename(&tmp, &self.path)
    }

    /// Forgets the failures: the run was healthy, or ended cleanly.
    pub fn clear(&self) {
        match fs::remove_file(&self.path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => tracing::warn!("restart record {}: {e}", self.path.display()),
        }
    }

    /// The record's file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests;

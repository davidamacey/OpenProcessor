//! What a restarting engine answers while it waits for its back-off to pass ([`crate::restart`]).
//!
//! The process has not started its pipeline: it listens on the engine's port, answers `ServerLive`
//! (the process is up), says not ready on `ModelReady` (so the container's health check and the API's
//! readiness probe are false), and answers every photo and every repository call `UNAVAILABLE` or
//! `FAILED_PRECONDITION` with the reason the last run failed and the seconds left. The API's `/ready`
//! reads the repository index, so the reason shows there instead of a silent connection refusal. The
//! engine's door stands before it: the reason names models and files, which is a client's to read.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::Notify;

use crate::front::door::Door;
use crate::front::vision::Vision;
use crate::front::{Front, FrontConfig, Ports, ServeConfig, serve};
use crate::metrics::Metrics;
use crate::pipeline::{Photo, PhotoAnswer, Pipeline, PipelineError};
use crate::proto::{ModelConfig, ModelStatistics};
use crate::repository::{IndexEntry, ModelRepository, RepositoryError};
use crate::wire::contract::TensorModel;

/// The refusal: why the last run failed and when the wait ends.
pub struct Refused {
    reason: String,
    until: Instant,
    wake: Notify,
}

impl Refused {
    /// Refuses for `wait`, naming `reason`.
    #[must_use]
    pub fn new(reason: &str, wait: Duration) -> Self {
        Self {
            reason: reason.to_owned(),
            until: Instant::now() + wait,
            wake: Notify::new(),
        }
    }

    /// The sentence every refused call carries.
    #[must_use]
    pub fn message(&self) -> String {
        let left = self
            .until
            .saturating_duration_since(Instant::now())
            .as_secs();
        format!(
            "frame engine is waiting to restart after a failed run ({}); the next start is in {left} s",
            self.reason
        )
    }
}

impl Pipeline for Refused {
    fn ready(&self) -> bool {
        false
    }

    fn lost(&self) -> bool {
        false
    }

    fn wake(&self) -> &Notify {
        &self.wake
    }

    async fn check(&self) {}

    async fn process(&self, _photo: Photo) -> Result<PhotoAnswer, PipelineError> {
        Err(PipelineError::ModelServerUnavailable(self.message()))
    }
}

#[tonic::async_trait]
impl ModelRepository for Refused {
    async fn index(&self, _ready_only: bool) -> Result<Vec<IndexEntry>, RepositoryError> {
        Err(RepositoryError::FailedPrecondition(self.message()))
    }

    async fn load(&self, _name: &str) -> Result<(), RepositoryError> {
        Err(RepositoryError::FailedPrecondition(self.message()))
    }

    async fn unload(&self, _name: &str) -> Result<(), RepositoryError> {
        Err(RepositoryError::FailedPrecondition(self.message()))
    }

    async fn config(&self, _name: &str, _version: &str) -> Result<ModelConfig, RepositoryError> {
        Err(RepositoryError::FailedPrecondition(self.message()))
    }

    async fn statistics(&self, _name: &str) -> Result<Vec<ModelStatistics>, RepositoryError> {
        Err(RepositoryError::FailedPrecondition(self.message()))
    }

    async fn tensor_model(&self, _name: &str) -> Result<Option<Arc<TensorModel>>, RepositoryError> {
        Err(RepositoryError::FailedPrecondition(self.message()))
    }

    fn is_ready(&self, _name: &str) -> bool {
        false
    }
}

/// How the wait ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Held {
    /// The back-off passed.
    Elapsed,
    /// SIGTERM or SIGINT: the container is being stopped, so the engine does not start.
    Stopped,
}

/// Serves the refusal behind `door` on `ports` for `wait`, or until a stop signal.
///
/// # Errors
///
/// A signal handler cannot be installed, or the server fails.
pub async fn hold(
    ports: Ports,
    door: &Door,
    vision: Arc<Vision>,
    front: FrontConfig,
    serve_config: ServeConfig,
    reason: &str,
    wait: Duration,
) -> Result<Held, String> {
    let refused = Arc::new(Refused::new(reason, wait));
    let repository: Arc<dyn ModelRepository> = Arc::clone(&refused) as _;
    let (service, handle) = Front::with_repository(refused, Metrics::new(), front, repository);
    let service = service.with_vision(vision);
    let mut term = signal(SignalKind::terminate()).map_err(|e| e.to_string())?;
    let mut int = signal(SignalKind::interrupt()).map_err(|e| e.to_string())?;
    let stopped = AtomicBool::new(false);
    let shutdown = async {
        tokio::select! {
            () = tokio::time::sleep(wait) => {}
            _ = term.recv() => stopped.store(true, Ordering::SeqCst),
            _ = int.recv() => stopped.store(true, Ordering::SeqCst),
        }
    };
    serve(ports, door, service, handle, serve_config, shutdown)
        .await
        .map_err(|e| e.to_string())?;
    Ok(if stopped.load(Ordering::SeqCst) {
        Held::Stopped
    } else {
        Held::Elapsed
    })
}

#[cfg(test)]
mod tests;

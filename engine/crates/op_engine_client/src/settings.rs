//! The settings of the two clients, read from the environment through `op_config::Env`.

use std::time::Duration;

use op_config::{Env, EnvError};

use crate::error::ConfigError;
use crate::retry::DEADLINE;
use crate::sign_in::Credentials;

/// The engine's address when `OP_FRAME_ENGINE_URL` is not set (`DEFAULT_URL`).
pub const DEFAULT_ENGINE_URL: &str = "frame-engine:8001";
/// One photo's whole pipeline plus the engine's waits: the deadline of one call
/// (`TIMEOUT_SECONDS`).
pub const CALL_TIMEOUT: Duration = Duration::from_secs(120);
/// How often an HTTP/2 ping goes out on a connection, also while no call is in flight
/// (`ENGINE_KEEPALIVE_TIME_MS`).
pub const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
/// How long a ping may go unanswered before the connection is dropped
/// (`ENGINE_KEEPALIVE_TIMEOUT_MS`).
pub const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);
/// How long a dial may take.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// The trimmed value of `key`; a blank value is no value, as `env_str` reads it.
pub(crate) fn value(env: &Env, key: &str) -> Result<Option<String>, EnvError> {
    let text: String = env.get(key, String::new())?;
    let text = text.trim();
    Ok((!text.is_empty()).then(|| text.to_owned()))
}

/// How to reach the engine and how much to ask of it at once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineSettings {
    /// `host:port` or a URI.
    pub url: String,
    /// HTTP/2 connections to the engine, each its own TCP connection.
    pub channels: usize,
    /// Photos in the engine's hands at once from this process; the next waits for a permit.
    pub max_in_flight: usize,
    /// How long one call may take ([`CALL_TIMEOUT`]).
    pub call_timeout: Duration,
    /// How long a photo waits for the engine across retries ([`DEADLINE`]).
    pub deadline: Duration,
    /// Who this process is to the engine's door; `None` sends no sign-in entry.
    pub credentials: Option<Credentials>,
}

impl EngineSettings {
    /// `OP_FRAME_ENGINE_URL` (default [`DEFAULT_ENGINE_URL`]) with the pool sizes the process
    /// takes as its share of the deployment (the API divides the totals among its processes), and
    /// the sign-in of `OP_FRAME_ENGINE_CLIENT`, `OP_FRAME_ENGINE_CLIENT_SECRET_FILE` and
    /// `OP_FRAME_ENGINE_QUEUE_CLASS`.
    ///
    /// # Errors
    ///
    /// [`EnvError`] naming the key when a value is not Unicode, the queue class is not one of
    /// the four words, or a secret file that is set cannot be used.
    pub fn from_env(env: &Env, channels: usize, max_in_flight: usize) -> Result<Self, EnvError> {
        Ok(Self {
            url: value(env, "OP_FRAME_ENGINE_URL")?
                .unwrap_or_else(|| DEFAULT_ENGINE_URL.to_owned()),
            channels,
            max_in_flight,
            call_timeout: CALL_TIMEOUT,
            deadline: DEADLINE,
            credentials: Credentials::from_env(env)?,
        })
    }

    pub(crate) fn check(&self) -> Result<(), ConfigError> {
        if self.channels == 0 {
            return Err(ConfigError::Empty("channels"));
        }
        if self.max_in_flight == 0 {
            return Err(ConfigError::Empty("max_in_flight"));
        }
        Ok(())
    }
}

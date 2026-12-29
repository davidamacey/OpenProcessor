//! The service's settings, read once from the environment, and the refusal to start on retired ones.

use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use op_config::retired::{RetiredError, reject_retired_env};
use op_config::{Env, EnvError};
use op_segment::Precision;
use tracing::level_filters::LevelFilter;

/// The port the service listens on (all interfaces: the container's network is the boundary).
pub const LISTEN_PORT: &str = "SEGMENTER_LISTEN_PORT";
/// The port of the gRPC service for the engine. No sign-in stands before it: it is published nowhere.
pub const GRPC_PORT: &str = "SEGMENTER_GRPC_PORT";
/// The log level: `error`, `warn`, `info`, `debug`, `trace` or `off`.
pub const LOG_LEVEL: &str = "SEGMENTER_LOG_LEVEL";
/// The directory with `model.safetensors`, `vocab.json` and `merges.txt`.
pub const MODEL_DIR: &str = "SEGMENTER_MODEL_DIR";
/// `bf16`, `tf32` or `fp32`.
pub const PRECISION: &str = "SEGMENTER_PRECISION";

/// Why the service does not start.
#[derive(Debug, thiserror::Error)]
pub enum StartError {
    /// A retired variable is set, or the list of them is unreadable.
    #[error("{0}")]
    Retired(#[from] RetiredError),
    /// A setting is invalid.
    #[error("{0}")]
    Setting(#[from] EnvError),
}

/// What the service runs with.
#[derive(Debug, Clone)]
pub struct Settings {
    /// The address of the HTTP routes.
    pub listen: SocketAddr,
    /// The address of the gRPC service.
    pub grpc_listen: SocketAddr,
    /// The log level.
    pub log_level: LevelFilter,
    /// Where the weights are.
    pub model_dir: PathBuf,
    /// The numeric mode of the model.
    pub precision: Precision,
}

impl Settings {
    /// The port of a service that is not told one (the port the Python service used).
    pub const DEFAULT_PORT: u16 = 8000;
    /// The gRPC port of a service that is not told one.
    pub const DEFAULT_GRPC_PORT: u16 = 8001;
    /// The weights directory of a service that is not told one.
    pub const DEFAULT_MODEL_DIR: &'static str = "/models/sam3";

    /// Read the settings; defaults as the constants say.
    ///
    /// # Errors
    ///
    /// [`EnvError::Invalid`] for a value that does not parse.
    pub fn from_env(env: &Env) -> Result<Self, EnvError> {
        let all = |port: u16| SocketAddr::from((Ipv4Addr::UNSPECIFIED, port));
        Ok(Self {
            listen: all(env.get(LISTEN_PORT, Self::DEFAULT_PORT)?),
            grpc_listen: all(env.get(GRPC_PORT, Self::DEFAULT_GRPC_PORT)?),
            log_level: env.get(LOG_LEVEL, LevelFilter::INFO)?,
            model_dir: env.get(MODEL_DIR, PathBuf::from(Self::DEFAULT_MODEL_DIR))?,
            precision: env.get(PRECISION, Precision::Bf16)?,
        })
    }
}

/// Refuse retired settings, then read the settings.
///
/// # Errors
///
/// [`StartError::Retired`] when a retired variable is set (the Python segmenter's pool settings
/// among them), [`StartError::Setting`] for an invalid value.
pub fn start(env: &Env) -> Result<Settings, StartError> {
    reject_retired_env(env)?;
    Ok(Settings::from_env(env)?)
}

//! The service's settings, read once from the environment, and the refusal to start on retired ones.

use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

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
/// When the model is loaded: `start` or `on_demand`.
pub const LOAD: &str = "SEGMENTER_LOAD";
/// Seconds with no job after which a model loaded on demand is given back; 0 keeps it.
pub const IDLE_UNLOAD_S: &str = "SEGMENTER_IDLE_UNLOAD_S";
/// The card memory one load is booked with, in MiB.
pub const NEED_MIB: &str = "SEGMENTER_NEED_MIB";
/// CUDA's own: the cards this process sees, device 0 first.
const VISIBLE_DEVICES: &str = "CUDA_VISIBLE_DEVICES";

/// When the model is loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadMode {
    /// At the start of the service, and it stays.
    Start,
    /// When a job needs it; it is given back after [`IDLE_UNLOAD_S`] with none.
    OnDemand,
}

impl FromStr for LoadMode {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "start" => Ok(Self::Start),
            "on_demand" => Ok(Self::OnDemand),
            _ => Err("expected start or on_demand"),
        }
    }
}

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
    /// When the model is loaded.
    pub load: LoadMode,
    /// How long a model loaded on demand stays with no job; `None` for ever.
    pub idle_unload: Option<Duration>,
    /// The card memory one load is booked with, in bytes.
    pub need_bytes: u64,
    /// The value of `CUDA_VISIBLE_DEVICES`, where it is set.
    pub visible_devices: Option<String>,
}

impl Settings {
    /// The port of a service that is not told one (the port the Python service used).
    pub const DEFAULT_PORT: u16 = 8000;
    /// The gRPC port of a service that is not told one.
    pub const DEFAULT_GRPC_PORT: u16 = 8001;
    /// The weights directory of a service that is not told one.
    pub const DEFAULT_MODEL_DIR: &'static str = "/models/sam3";
    /// The card memory of a load where none is stated: the most the process took of an RTX A6000, with 32
    /// words or 32 clicked objects in one job (plan 39 section D3).
    pub const DEFAULT_NEED_MIB: u64 = 3096;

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
            load: env.get(LOAD, LoadMode::Start)?,
            idle_unload: match env.get(IDLE_UNLOAD_S, 0_u64)? {
                0 => None,
                seconds => Some(Duration::from_secs(seconds)),
            },
            need_bytes: env
                .get(NEED_MIB, Self::DEFAULT_NEED_MIB)?
                .saturating_mul(1 << 20),
            // an empty value is not an unset one: it shows CUDA no card
            visible_devices: env
                .is_set(VISIBLE_DEVICES)
                .then(|| env.get(VISIBLE_DEVICES, String::new()))
                .transpose()?,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn read(pairs: &[(&str, &str)]) -> Result<Settings, EnvError> {
        Settings::from_env(&Env::from_pairs(pairs.iter().copied()))
    }

    #[test]
    fn the_model_is_loaded_at_the_start_and_stays_unless_told_otherwise() {
        let settings = read(&[]).unwrap();
        assert_eq!(settings.load, LoadMode::Start);
        assert_eq!(settings.idle_unload, None);
        assert_eq!(settings.need_bytes, 3096 << 20);
        let set = [(LOAD, "on_demand"), (IDLE_UNLOAD_S, "300"), (NEED_MIB, "2")];
        let settings = read(&set).unwrap();
        assert_eq!(settings.load, LoadMode::OnDemand);
        assert_eq!(settings.idle_unload, Some(Duration::from_secs(300)));
        assert_eq!(settings.need_bytes, 2 << 20);
        let refused = read(&[(LOAD, "later")]).unwrap_err().to_string();
        assert!(refused.contains(LOAD), "{refused}");
    }
}

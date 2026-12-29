//! The settings of the door and of the port for callers outside the compose network. Only the serving
//! command reads them all, and `health` the clients file: `engines needed`, `self-check` and
//! `host-decode` talk to nobody, so they need no clients file.

use std::fs;
use std::io::ErrorKind;
use std::net::IpAddr;
use std::path::PathBuf;
use std::time::Duration;

use tonic::transport::{Identity, Server, ServerTlsConfig};

use crate::pyfmt::repr_str;
use crate::settings::{Env, SettingsError, refuse};

/// The clients file: who may call, as what, and how much at a time.
pub const CLIENTS_FILE: &str = "OP_FRAME_ENGINE_CLIENTS_FILE";
const PUBLISHED_PORT: &str = "OP_FRAME_ENGINE_PUBLISHED_PORT";
const PUBLISHED_ON: &str = "OP_FRAME_ENGINE_PUBLISHED_ON";
const TLS_CERT_FILE: &str = "OP_FRAME_ENGINE_TLS_CERT_FILE";
const TLS_KEY_FILE: &str = "OP_FRAME_ENGINE_TLS_KEY_FILE";
/// The longest a caller may take over its TLS handshake; the library sets no limit by itself
/// (<https://docs.rs/tonic/0.14.9/tonic/transport/server/struct.ServerTlsConfig.html#method.timeout>).
const HANDSHAKE: Duration = Duration::from_secs(10);

/// The published port.
#[derive(Debug, Clone)]
pub struct Published {
    /// The port inside the container.
    pub port: u16,
    /// The certificate it answers with; `None` only where the host publishes it on loopback.
    pub tls: Option<ServerTlsConfig>,
}

/// What the serving command reads beside [`crate::settings::Settings`].
#[derive(Debug, Clone)]
pub struct DoorSettings {
    /// `OP_FRAME_ENGINE_CLIENTS_FILE`; `None` keeps the engine on loopback.
    pub clients_file: Option<PathBuf>,
    /// The published port, when `OP_FRAME_ENGINE_PUBLISHED_PORT` is set.
    pub published: Option<Published>,
}

/// `OP_FRAME_ENGINE_CLIENTS_FILE` of the process's environment.
#[must_use]
pub fn clients_file() -> Option<PathBuf> {
    Env(&from_process).raw(CLIENTS_FILE).map(PathBuf::from)
}

fn from_process(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

impl DoorSettings {
    /// The settings of the process's environment. Installs the process's TLS provider when the
    /// published port has a certificate.
    ///
    /// # Errors
    ///
    /// The published port is set without a clients file, or beyond loopback without a certificate,
    /// or its certificate cannot be used.
    pub fn from_env() -> Result<Self, SettingsError> {
        Self::from_lookup(&from_process)
    }

    /// The settings read through `lookup`.
    ///
    /// # Errors
    ///
    /// As [`DoorSettings::from_env`].
    pub fn from_lookup(lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self, SettingsError> {
        let env = Env(lookup);
        let clients_file = env.raw(CLIENTS_FILE).map(PathBuf::from);
        let published = match env.int::<u16>(PUBLISHED_PORT, 0, 1, 65_535)? {
            0 => None,
            _ if clients_file.is_none() => {
                return refuse(format!(
                    "{PUBLISHED_PORT} needs {CLIENTS_FILE}: a published engine asks every caller who it is"
                ));
            }
            port => Some(Published {
                port,
                tls: read_tls(&env)?,
            }),
        };
        Ok(Self {
            clients_file,
            published,
        })
    }
}

/// Whether the host publishes the port on loopback. Unset is not: the engine cannot see what the
/// container runtime does with its port, so nothing said means the worst.
fn on_loopback(env: &Env<'_>) -> Result<bool, SettingsError> {
    let Some(on) = env.raw(PUBLISHED_ON) else {
        return Ok(false);
    };
    // compose writes an IPv6 address in brackets
    let bare = on.trim_start_matches('[').trim_end_matches(']');
    bare.parse::<IpAddr>()
        .map(|address| address.is_loopback())
        .or_else(|_| {
            refuse(format!(
                "{PUBLISHED_ON}={}: not an IP address",
                repr_str(&on)
            ))
        })
}

/// The certificate and key: both or neither. A path whose file is not there is as one that is not set,
/// because compose names both paths whether or not the files were ever made.
fn read_tls(env: &Env<'_>) -> Result<Option<ServerTlsConfig>, SettingsError> {
    let read = |key: &str| -> Result<Option<Vec<u8>>, SettingsError> {
        let Some(path) = env.raw(key) else {
            return Ok(None);
        };
        match fs::read(&path) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => refuse(format!("{key}={}: {e}", repr_str(&path))),
        }
    };
    match (read(TLS_CERT_FILE)?, read(TLS_KEY_FILE)?) {
        (Some(cert), Some(key)) => usable(Identity::from_pem(cert, key)).map(Some),
        (None, None) if on_loopback(env)? => Ok(None),
        (None, None) => refuse(format!(
            "the port of {PUBLISHED_PORT} is not published on loopback ({PUBLISHED_ON}), so it needs the \
             files of {TLS_CERT_FILE} and {TLS_KEY_FILE}: a secret must not cross a network in the clear"
        )),
        (cert, _) => refuse(format!(
            "{} is there and {} is not: a certificate needs its key",
            if cert.is_some() {
                TLS_CERT_FILE
            } else {
                TLS_KEY_FILE
            },
            if cert.is_some() {
                TLS_KEY_FILE
            } else {
                TLS_CERT_FILE
            },
        )),
    }
}

/// The TLS settings of `identity`, tried once so that a bad pair stops the start and not the first call.
fn usable(identity: Identity) -> Result<ServerTlsConfig, SettingsError> {
    op_config::install_tls_provider();
    let config = ServerTlsConfig::new().identity(identity).timeout(HANDSHAKE);
    match Server::builder().tls_config(config.clone()) {
        Ok(_) => Ok(config),
        Err(e) => {
            let why =
                std::error::Error::source(&e).map_or_else(|| e.to_string(), ToString::to_string);
            refuse(format!(
                "{TLS_CERT_FILE} and {TLS_KEY_FILE} are not a certificate and its key: {why}"
            ))
        }
    }
}

#[cfg(test)]
mod tests;

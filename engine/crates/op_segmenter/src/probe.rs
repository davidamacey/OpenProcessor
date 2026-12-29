//! `op-segmenter health`: the container's health check.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use op_config::Env;
use serde::Deserialize;

use crate::settings::{LISTEN_PORT, Settings};

/// Why the check fails.
#[derive(Debug, thiserror::Error)]
pub enum ProbeError {
    /// The port setting is invalid.
    #[error("{0}")]
    Setting(#[from] op_config::EnvError),
    /// The service did not answer.
    #[error("the segmenter did not answer on {addr}: {source}")]
    Unreachable {
        /// The address asked.
        addr: SocketAddr,
        /// What went wrong.
        source: std::io::Error,
    },
    /// The service answered something other than a ready health body.
    #[error("the segmenter is not ready: {0}")]
    NotReady(String),
}

#[derive(Deserialize)]
struct Body {
    loaded: bool,
    status: String,
    reason: Option<String>,
    #[serde(default)]
    on_demand: bool,
}

impl Body {
    /// Loaded, or a model loaded on demand that will be there when it is needed.
    fn healthy(&self) -> bool {
        self.loaded
            || (self.on_demand
                && matches!(
                    self.status.as_str(),
                    "idle" | "loading" | "waiting_for_memory"
                ))
    }
}

/// Ask the service on this machine for `GET /health`; succeeds only when it answers 200 with
/// `loaded: true`, or with an on-demand model that is idle, loading or waiting for memory. A service
/// that is up but has no model (loading at its start, or refused) is not healthy.
///
/// # Errors
///
/// [`ProbeError`] naming why the container is not healthy.
pub fn run(env: &Env, timeout: Duration) -> Result<(), ProbeError> {
    let port: u16 = env.get(LISTEN_PORT, Settings::DEFAULT_PORT)?;
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let unreachable = |source| ProbeError::Unreachable { addr, source };
    let mut stream = TcpStream::connect_timeout(&addr, timeout).map_err(unreachable)?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(unreachable)?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(unreachable)?;
    // HTTP/1.0 so the answer is not chunked and ends with the connection
    stream
        .write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")
        .map_err(unreachable)?;
    let mut answer = String::new();
    stream.read_to_string(&mut answer).map_err(unreachable)?;
    let (head, body) = answer
        .split_once("\r\n\r\n")
        .ok_or_else(|| ProbeError::NotReady("no HTTP answer".into()))?;
    if !head.starts_with("HTTP/1.1 200") && !head.starts_with("HTTP/1.0 200") {
        return Err(ProbeError::NotReady(
            head.lines().next().unwrap_or("").to_owned(),
        ));
    }
    let parsed: Body = serde_json::from_str(body)
        .map_err(|e| ProbeError::NotReady(format!("an unreadable health body: {e}")))?;
    if parsed.healthy() {
        Ok(())
    } else {
        Err(ProbeError::NotReady(parsed.reason.unwrap_or(parsed.status)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn healthy(body: &str) -> bool {
        serde_json::from_str::<Body>(body).is_ok_and(|body| body.healthy())
    }

    #[test]
    fn a_model_loaded_on_demand_is_healthy_while_it_is_not_loaded() {
        for status in ["idle", "loading", "waiting_for_memory"] {
            let body = format!(r#"{{"status":"{status}","loaded":false,"on_demand":true}}"#);
            assert!(healthy(&body), "{status}");
        }
        assert!(healthy(r#"{"status":"healthy","loaded":true}"#));
        // a model loaded at its start that is not there yet, and one that never will be
        assert!(!healthy(r#"{"status":"loading","loaded":false}"#));
        assert!(!healthy(
            r#"{"status":"not_ready","loaded":false,"on_demand":true}"#
        ));
    }
}

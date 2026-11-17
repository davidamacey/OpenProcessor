//! The upload route of the front: a photo goes from the client's request to the landing folder
//! and then to Python's ingest flow (`INTERFACE.md` section 4.2). This module is the seam lane B2
//! fills; [`mount`] returns the routes it serves.

use axum::Router;
use op_config::Env;

use crate::settings::SettingsError;
use crate::state::AppState;

/// The settings of the call to the Python API that follows an upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyCallSettings {}

impl PyCallSettings {
    /// Read the settings.
    ///
    /// # Errors
    ///
    /// [`SettingsError`] naming the variable that is refused.
    pub fn from_env(_env: &Env) -> Result<Self, SettingsError> {
        Ok(Self {})
    }
}

/// The client of the call to the Python API, shared by every request.
#[derive(Debug, Clone)]
pub struct PyCall {}

impl PyCall {
    /// The client for `settings`.
    #[must_use]
    pub fn new(_settings: &PyCallSettings) -> Self {
        Self {}
    }
}

/// The upload routes. None yet.
pub fn mount(_state: &AppState) -> Router<AppState> {
    Router::new()
}

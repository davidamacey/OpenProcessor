//! The fetch of object-store photos into the landing folder (`INTERFACE.md` section 3.4). The two
//! types are the seam lane B5 fills.

use op_config::Env;

use crate::settings::SettingsError;

/// The settings of the fetch (`OP_S3_*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LandSettings {}

impl LandSettings {
    /// Read the settings.
    ///
    /// # Errors
    ///
    /// [`SettingsError`] naming the variable that is refused.
    pub fn from_env(_env: &Env) -> Result<Self, SettingsError> {
        Ok(Self {})
    }
}

/// What the fetch shares between requests.
#[derive(Debug, Clone)]
pub struct LandState {}

impl LandState {
    /// The state for `settings`.
    #[must_use]
    pub fn new(_settings: &LandSettings) -> Self {
        Self {}
    }
}

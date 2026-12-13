//! The device records of the interface: this phone's platform, the switches it reports, the pass it is on and how
//! the server says it stands. Plain values, converted with `From` like the rest of `records`.

use std::collections::HashMap;

use op_phone_core::wire::{
    PassState as CorePassState, PhoneDevice, Platform, SettingValue as CoreSetting,
};

/// The platform of this device.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum DevicePlatform {
    /// An iPhone.
    Ios,
    /// An Android phone.
    Android,
}

impl From<DevicePlatform> for Platform {
    fn from(p: DevicePlatform) -> Self {
        match p {
            DevicePlatform::Ios => Self::Ios,
            DevicePlatform::Android => Self::Android,
        }
    }
}

/// One switch the app reports.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum SettingValue {
    /// On or off.
    Flag {
        /// The value.
        value: bool,
    },
    /// A number.
    Number {
        /// The value.
        value: i64,
    },
    /// A short word.
    Word {
        /// The value.
        value: String,
    },
}

impl From<SettingValue> for CoreSetting {
    fn from(s: SettingValue) -> Self {
        match s {
            SettingValue::Flag { value } => Self::Flag(value),
            SettingValue::Number { value } => Self::Number(value),
            SettingValue::Word { value } => Self::Word(value),
        }
    }
}

/// What the app knows about itself for the device report; the counts come from the store.
#[derive(Debug, Clone, uniffi::Record)]
pub struct DeviceInfo {
    /// The device's name.
    pub name: String,
    /// The platform.
    pub platform: DevicePlatform,
    /// The operating system's version.
    pub os_version: String,
    /// The app's version.
    pub app_version: String,
    /// When the last run finished (UTC).
    pub last_backup_at: Option<String>,
    /// The last error, at most 500 characters.
    pub last_error: Option<String>,
    /// The switches.
    pub settings: HashMap<String, SettingValue>,
    /// Uploads the shell's session carries now.
    #[uniffi(default = 0)]
    pub in_flight: u32,
    /// Files handed to the session in the round under way.
    #[uniffi(default = 0)]
    pub pass_total: u32,
    /// Where the pass stands; none is idle.
    #[uniffi(default = None)]
    pub pass_state: Option<PassState>,
    /// When the round under way started (UTC).
    #[uniffi(default = None)]
    pub pass_started_at: Option<String>,
}

/// Where a backup pass stands on the phone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum PassState {
    /// Nothing is being sent and nothing was deferred.
    Idle,
    /// A pass runs, or uploads are in flight.
    Running,
    /// Work waits and nothing is sending: the system deferred it.
    Deferred,
}

impl From<PassState> for CorePassState {
    fn from(state: PassState) -> Self {
        match state {
            PassState::Idle => Self::Idle,
            PassState::Running => Self::Running,
            PassState::Deferred => Self::Deferred,
        }
    }
}

/// How this device stands, as the server says it.
#[derive(Debug, Clone, uniffi::Record)]
pub struct DeviceStatus {
    /// The state word (`backed_up`, `waiting`, `failing`, `not_seen`).
    pub state: String,
    /// The served words of the state.
    pub state_label: String,
    /// Resources verified on the server.
    pub backed_up: u32,
    /// Resources still to upload.
    pub waiting: u32,
    /// Resources whose upload keeps failing.
    pub failed: u32,
}

impl From<PhoneDevice> for DeviceStatus {
    fn from(d: PhoneDevice) -> Self {
        Self {
            state: d.state,
            state_label: d.state_label,
            backed_up: d.backed_up,
            waiting: d.waiting,
            failed: d.failed,
        }
    }
}

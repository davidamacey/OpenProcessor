//! Every setting of the frame engine, read once from `OP_FRAME_ENGINE_*` (`env.template`): the
//! names, defaults, ranges and refusals of `frame_engine/settings.py`, which stays the reference.
//! A value that is set but malformed or out of range refuses the start, as there.
//!
//! What differs from the Python engine, each by plan 17:
//!
//! * `OP_FRAME_ENGINE_LANES` defaults to the physical cores available to the process
//!   (section 2.1; [`crate::cores`]), not 16, lowered at the start to the lanes whose nvJPEG
//!   buffers fit on the card ([`crate::lane_budget`]); a value that is set is used as it is.
//! * `OP_FRAME_ENGINE_SWITCH_INTERVAL_MS` means nothing here: a start with it set is refused
//!   (section 1.1), as with every retired setting (`contracts/json/retired_env.json`).
//! * The engine runs every model in process (v0.8.0): the model-server settings
//!   (`OP_FRAME_ENGINE_TRANSPORT`, the address, card id and channels, `OP_FRAME_ENGINE_INSTANCE`)
//!   are gone; the region's size is `OP_FRAME_ENGINE_INPUT_MIB` and a model call's bound
//!   `OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS`, same ranges and defaults as the names they replace.

use std::fmt;
use std::path::PathBuf;

use gpu_frame::WaitMode;
use op_config::formats;
use op_config::retired::{Retired, RetiredEnv, RetiredError};
use op_storage::durable::{STORAGE_URL_KEY, local_store_dir};

use crate::cores;
use crate::models::NativeSettings;
use crate::pyfmt::{format_g, repr_str};
use crate::video::settings::VideoSettings;

/// The directory a `landing/...` key is read under (reading a photo by key, plan 17 N2).
const LANDING_ROOT: &str = "OP_FRAME_ENGINE_LANDING_ROOT";
/// The directory a `source/...` key is read under.
const SOURCE_ROOT: &str = "OP_FRAME_ENGINE_SOURCE_ROOT";
const WAIT: &str = "OP_FRAME_ENGINE_WAIT";

/// The text of a refusal, naming the variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsError(String);

impl fmt::Display for SettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SettingsError {}

const MIB: u64 = 1 << 20;
/// The range of `OP_FRAME_ENGINE_HOST_DECODE_MIB`, MiB (up to 1 TiB).
const HOST_DECODE_MIB_RANGE: (i64, i64) = (256, 1_048_576);
/// The most the default host decode budget grows to, MiB, however much memory the host has.
pub const HOST_DECODE_DEFAULT_CEILING_MIB: u64 = 8192;

pub(crate) fn refuse<T>(text: String) -> Result<T, SettingsError> {
    Err(SettingsError(text))
}

/// The local directory of `OP_STORAGE_URL`, by the rule the front and the workers use.
fn read_store_root(env: &Env<'_>) -> Result<Option<PathBuf>, SettingsError> {
    let Some(url) = env.raw(STORAGE_URL_KEY) else {
        return Ok(None);
    };
    local_store_dir(&url)
        .map_err(|e| SettingsError(format!("{STORAGE_URL_KEY}={}: {e}", repr_str(&url))))
}

/// Every setting of one engine process, read from `OP_FRAME_ENGINE_*`.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Size of the input region whose slices carry every model input, MiB,
    /// `OP_FRAME_ENGINE_INPUT_MIB`.
    pub input_mib: u32,
    /// How long one model call may run, counted from the start of its own batch (the request's
    /// deadline alone bounds its wait in the queue) and never past what is left of the request,
    /// `OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS`.
    pub call_timeout_seconds: f64,
    /// Every request is answered by then (`DEADLINE_EXCEEDED` if the photo is still running).
    pub request_deadline_seconds: f64,
    /// Photos in work at once past admission, each holding a frame and input slices, `OP_FRAME_ENGINE_WORKERS`.
    pub workers: u32,
    /// Decode lanes, `OP_FRAME_ENGINE_LANES`; defaults to the physical cores available to the process.
    pub lanes: u32,
    /// Whether `OP_FRAME_ENGINE_LANES` was set; when not, `lanes` is only the cores and the start
    /// lowers it to what fits on the card ([`crate::lane_budget`]).
    pub lanes_set: bool,
    /// Finish-pool threads that copy and JPEG-encode crops, `OP_FRAME_ENGINE_ENCODE_THREADS`.
    pub encode_threads: u32,
    /// Requests admitted at once (running or queued); above it: overload.
    pub max_in_flight: u32,
    /// Device memory the frame pool may hold, MiB, `OP_FRAME_ENGINE_POOL_MIB`.
    pub pool_mib: u32,
    /// Decoded-frame bytes photos may reserve together, MiB, `OP_FRAME_ENGINE_BUDGET_MIB`; at most the pool.
    pub budget_mib: u32,
    /// How long a photo waits for the frame budget before an overload, seconds, `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`.
    pub budget_wait_seconds: f64,
    /// How long a photo waits for room in the input region before an overload, seconds, `OP_FRAME_ENGINE_SLAB_WAIT_SECONDS`.
    pub slab_wait_seconds: f64,
    /// Cached profile-to-sRGB colour tables on the card, `OP_FRAME_ENGINE_COLOUR_TABLES`.
    pub colour_tables: u32,
    /// Images below this many megapixels decode on the host, `OP_FRAME_ENGINE_MIN_MEGAPIXELS`.
    pub min_megapixels: f64,
    /// The largest frame the engine holds, megapixels, `OP_FRAME_ENGINE_MAX_MEGAPIXELS`: a photo
    /// larger than this is decoded once, reduced, to fit; only one past the ceiling of
    /// [`crate::scale`] is refused as `huge`.
    pub max_megapixels: f64,
    /// The decoder libraries the photo types of `OP_UPLOAD_ACCEPTED_EXTENSIONS` name (the
    /// `decoder` column of the table of accepted formats). The engine picks a decoder by content,
    /// so the content of any other decoder is refused: narrowing the upload extensions switches
    /// the decoders of the types left out off, whatever a file is named.
    pub decoders: Vec<String>,
    /// JPEG quality, 1 to 100, of the encoded crops, `OP_FRAME_ENGINE_JPEG_QUALITY`.
    pub jpeg_quality: u32,
    /// Long-side cap of the crop JPEGs in pixels (0: the crop's own size).
    pub crop_max_side: u32,
    /// Whether kernel stages wait for their stream so stage seconds are exact, `OP_FRAME_ENGINE_STAGE_SYNC`.
    pub stage_sync: bool,
    /// How a thread waits for the card, `OP_FRAME_ENGINE_WAIT`: `auto`, `block` or `spin`.
    pub wait: WaitMode,
    /// TCP port of the gRPC service, `OP_FRAME_ENGINE_PORT`.
    pub port: u16,
    /// TCP port of the metrics endpoint, `OP_FRAME_ENGINE_METRICS_PORT`.
    pub metrics_port: u16,
    /// Largest gRPC message in either direction, MiB, `OP_FRAME_ENGINE_MAX_MESSAGE_MIB`.
    pub max_message_mib: u32,
    /// Host memory the photo decodes may reserve together, MiB, `OP_FRAME_ENGINE_HOST_DECODE_MIB`;
    /// unset (`None`): derived from the memory the engine can use ([`Settings::host_decode_bytes`]).
    pub host_decode_mib: Option<u32>,
    /// Seconds in-flight photos get to finish on shutdown, `OP_FRAME_ENGINE_DRAIN_SECONDS`.
    pub drain_seconds: f64,
    /// Seconds between the engine's readiness checks, `OP_FRAME_ENGINE_HEALTH_SECONDS`.
    pub health_seconds: f64,
    /// `OP_FRAME_ENGINE_EXPECT_BUS_ID`: the PCI bus id of the card this engine must run on; the
    /// start is refused on any other (unset: no check).
    pub expect_bus_id: Option<String>,
    /// `OP_FRAME_ENGINE_LANDING_ROOT`: the directory a `landing/...` key is read under, mounted
    /// read-only (unset: the engine refuses landing keys).
    pub landing_root: Option<PathBuf>,
    /// `OP_FRAME_ENGINE_SOURCE_ROOT`: the directory a `source/...` key is read under, mounted
    /// read-only (unset: the engine refuses source keys).
    pub source_root: Option<PathBuf>,
    /// The directory of the local durable store, read from `OP_STORAGE_URL` (`file:///dir`): a
    /// `projects/<project>/originals/...` key is read under it (unset or an `s3://` URL: the engine
    /// refuses those keys).
    pub store_root: Option<PathBuf>,
    /// The in-process models: which, from where, and their card memory (v0.8.0 plan 6.3).
    pub native: NativeSettings,
    /// The video service: `OP_VIDEO_*`, read once here so the engine's start (which lowers the
    /// detectors at the video's input shapes) and the service read the same values.
    pub video: VideoSettings,
}

/// What an unset variable means, apart from `lanes` (derived from the cores).
impl Default for Settings {
    fn default() -> Self {
        Self::with_lanes(cores::physical_cores())
    }
}

impl Settings {
    fn with_lanes(lanes: usize) -> Self {
        Self {
            input_mib: 1024,
            call_timeout_seconds: 15.0,
            request_deadline_seconds: 60.0,
            workers: 16,
            lanes: u32::try_from(lanes).unwrap_or(256).clamp(1, 256),
            lanes_set: false,
            encode_threads: 8,
            max_in_flight: 128,
            pool_mib: 4096,
            budget_mib: 2048,
            budget_wait_seconds: 4.0,
            slab_wait_seconds: 4.0,
            colour_tables: 2,
            min_megapixels: 0.0,
            max_megapixels: 100.0,
            decoders: formats::decoders_of_setting(None).unwrap_or_default(),
            jpeg_quality: 90,
            crop_max_side: 0,
            stage_sync: false,
            wait: WaitMode::Auto,
            port: 8001,
            metrics_port: 8002,
            max_message_mib: 256,
            host_decode_mib: None,
            drain_seconds: 30.0,
            health_seconds: 2.0,
            expect_bus_id: None,
            landing_root: None,
            source_root: None,
            store_root: None,
            native: NativeSettings::default(),
            video: VideoSettings::default(),
        }
    }

    /// The settings of this process's environment.
    ///
    /// # Errors
    ///
    /// A variable is malformed or out of range, a retired or unbuilt option is set, or the settings contradict each other (budget above pool, model-call timeout above the request deadline).
    pub fn from_env() -> Result<Self, SettingsError> {
        Self::from_lookup(&|name| std::env::var(name).ok())
    }

    /// The settings read through `lookup` (a variable's text, or `None` when unset).
    ///
    /// # Errors
    ///
    /// A variable is malformed or out of range, a retired or unbuilt option is set, or the settings contradict each other (budget above pool, model-call timeout above the request deadline).
    pub fn from_lookup(lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self, SettingsError> {
        Self::read(lookup, cores::physical_cores())
    }

    fn read(
        lookup: &dyn Fn(&str) -> Option<String>,
        default_lanes: usize,
    ) -> Result<Self, SettingsError> {
        let env = Env(lookup);
        refuse_retired(&env)?;
        let d = Self::with_lanes(default_lanes);
        let expect_bus_id = Self::read_identity(&env)?;
        let (call_timeout_seconds, request_deadline_seconds) = Self::read_deadlines(&env, &d)?;
        let lanes_set = env.raw("OP_FRAME_ENGINE_LANES").is_some();
        let s = Self {
            lanes_set,
            input_mib: env.int("OP_FRAME_ENGINE_INPUT_MIB", d.input_mib, 16, 16_384)?,
            call_timeout_seconds,
            request_deadline_seconds,
            workers: env.int("OP_FRAME_ENGINE_WORKERS", d.workers, 1, 256)?,
            lanes: env.int("OP_FRAME_ENGINE_LANES", d.lanes, 1, 256)?,
            encode_threads: env.int("OP_FRAME_ENGINE_ENCODE_THREADS", d.encode_threads, 1, 256)?,
            max_in_flight: env.int("OP_FRAME_ENGINE_MAX_IN_FLIGHT", d.max_in_flight, 1, 100_000)?,
            pool_mib: env.int("OP_FRAME_ENGINE_POOL_MIB", d.pool_mib, 64, 262_144)?,
            budget_mib: env.int("OP_FRAME_ENGINE_BUDGET_MIB", d.budget_mib, 64, 262_144)?,
            budget_wait_seconds: env.float(
                "OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS",
                d.budget_wait_seconds,
                0.0,
                600.0,
            )?,
            slab_wait_seconds: env.float(
                "OP_FRAME_ENGINE_SLAB_WAIT_SECONDS",
                d.slab_wait_seconds,
                0.0,
                600.0,
            )?,
            colour_tables: env.int("OP_FRAME_ENGINE_COLOUR_TABLES", d.colour_tables, 1, 64)?,
            min_megapixels: env.float(
                "OP_FRAME_ENGINE_MIN_MEGAPIXELS",
                d.min_megapixels,
                0.0,
                10_000.0,
            )?,
            max_megapixels: env.float(
                "OP_FRAME_ENGINE_MAX_MEGAPIXELS",
                d.max_megapixels,
                0.0,
                10_000.0,
            )?,
            decoders: formats::decoders_of_setting(
                env.raw(formats::UPLOAD_ACCEPTED_EXTENSIONS_KEY).as_deref(),
            )
            .or_else(|why| {
                let key = formats::UPLOAD_ACCEPTED_EXTENSIONS_KEY;
                refuse(format!("{key}: {why}"))
            })?,
            jpeg_quality: env.int("OP_FRAME_ENGINE_JPEG_QUALITY", d.jpeg_quality, 1, 100)?,
            crop_max_side: env.int("OP_FRAME_ENGINE_CROP_MAX_SIDE", d.crop_max_side, 0, 65_535)?,
            stage_sync: env.boolean("OP_FRAME_ENGINE_STAGE_SYNC", d.stage_sync)?,
            wait: read_wait(&env)?,
            port: env.int("OP_FRAME_ENGINE_PORT", d.port, 1, 65_535)?,
            metrics_port: env.int("OP_FRAME_ENGINE_METRICS_PORT", d.metrics_port, 1, 65_535)?,
            max_message_mib: env.int(
                "OP_FRAME_ENGINE_MAX_MESSAGE_MIB",
                d.max_message_mib,
                1,
                2047,
            )?,
            host_decode_mib: read_host_decode_mib(&env)?,
            drain_seconds: env.float(
                "OP_FRAME_ENGINE_DRAIN_SECONDS",
                d.drain_seconds,
                0.0,
                3600.0,
            )?,
            health_seconds: env.float(
                "OP_FRAME_ENGINE_HEALTH_SECONDS",
                d.health_seconds,
                0.1,
                600.0,
            )?,
            expect_bus_id,
            landing_root: env.raw(LANDING_ROOT).map(PathBuf::from),
            source_root: env.raw(SOURCE_ROOT).map(PathBuf::from),
            store_root: read_store_root(&env)?,
            native: NativeSettings::read(&env)?,
            video: VideoSettings::read(lookup)?,
        };
        s.check_relations()?;
        Ok(s)
    }

    /// The model-call timeout and the request deadline, `OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS`
    /// and `OP_FRAME_ENGINE_REQUEST_DEADLINE_SECONDS`.
    fn read_deadlines(env: &Env<'_>, d: &Self) -> Result<(f64, f64), SettingsError> {
        Ok((
            env.float(
                "OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS",
                d.call_timeout_seconds,
                1.0,
                600.0,
            )?,
            env.float(
                "OP_FRAME_ENGINE_REQUEST_DEADLINE_SECONDS",
                d.request_deadline_seconds,
                1.0,
                600.0,
            )?,
        ))
    }

    /// The setting that names the card rather than size anything: the expected bus id.
    fn read_identity(env: &Env<'_>) -> Result<Option<String>, SettingsError> {
        let expect_bus_id = env.raw("OP_FRAME_ENGINE_EXPECT_BUS_ID");
        if let Some(text) = &expect_bus_id
            && parse_bus_id(text).is_none()
        {
            return refuse(format!(
                "OP_FRAME_ENGINE_EXPECT_BUS_ID={}: a PCI bus id such as 0000:65:00.0",
                repr_str(text)
            ));
        }
        Ok(expect_bus_id)
    }

    /// The smallest host decode budget that never refuses a photo that decodes without it: the
    /// need of the most expensive path for a photo of exactly `max_megapixels` whose file is
    /// `max_message_mib` ([`crate::host::need::floor_bytes`]).
    #[must_use]
    pub fn host_decode_floor_bytes(&self) -> u64 {
        crate::host::need::floor_bytes(
            crate::scale::cap_pixels(self.max_megapixels),
            u64::from(self.max_message_mib) * MIB,
        )
    }

    /// The host decode budget in bytes: `OP_FRAME_ENGINE_HOST_DECODE_MIB` when set, else the
    /// larger of the floor and the smaller of [`HOST_DECODE_DEFAULT_CEILING_MIB`] and a quarter of
    /// `usable` (the memory the engine can use, [`crate::memory::usable_bytes`]).
    #[must_use]
    pub fn host_decode_bytes(&self, usable: Option<u64>) -> u64 {
        if let Some(mib) = self.host_decode_mib {
            return u64::from(mib) * MIB;
        }
        let quarter = usable.map_or(0, |bytes| bytes / 4);
        self.host_decode_floor_bytes()
            .max(quarter.min(HOST_DECODE_DEFAULT_CEILING_MIB * MIB))
    }

    /// Settings that must agree with each other.
    fn check_relations(&self) -> Result<(), SettingsError> {
        let s = self;
        if let Some(mib) = s.host_decode_mib {
            let floor = s.host_decode_floor_bytes().div_ceil(MIB);
            if u64::from(mib) < floor {
                return refuse(format!(
                    "OP_FRAME_ENGINE_HOST_DECODE_MIB {mib} is below the floor of {floor} MiB: \
                     one photo of OP_FRAME_ENGINE_MAX_MEGAPIXELS {} MP with a file of \
                     OP_FRAME_ENGINE_MAX_MESSAGE_MIB {} MiB",
                    format_g(s.max_megapixels),
                    s.max_message_mib
                ));
            }
        }
        if s.budget_mib > s.pool_mib {
            return refuse(format!(
                "OP_FRAME_ENGINE_BUDGET_MIB {} exceeds OP_FRAME_ENGINE_POOL_MIB {}",
                s.budget_mib, s.pool_mib
            ));
        }
        if s.call_timeout_seconds > s.request_deadline_seconds {
            return refuse(format!(
                "OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS {} exceeds \
                 OP_FRAME_ENGINE_REQUEST_DEADLINE_SECONDS {}",
                format_g(s.call_timeout_seconds),
                format_g(s.request_deadline_seconds)
            ));
        }
        Ok(())
    }
}

/// Refuse a start with any variable of `contracts/json/retired_env.json` set, in the words of every
/// other process's refusal (`op_config::retired`). As every engine setting, an empty variable is an
/// unset one: compose passes `${NAME:-}`, and the upgrade (`migrate_retired_env`) removes the names
/// from `.env` or renames them.
fn refuse_retired(env: &Env<'_>) -> Result<(), SettingsError> {
    let list = RetiredEnv::embedded().map_err(|e| SettingsError(e.to_string()))?;
    let found: Vec<Retired> = list
        .entries()
        .iter()
        .filter(|r| env.raw(&r.name).is_some())
        .cloned()
        .collect();
    if found.is_empty() {
        return Ok(());
    }
    refuse(RetiredError::Set(found).to_string())
}

/// `OP_FRAME_ENGINE_HOST_DECODE_MIB`: `None` when unset (derived at start), else a value in range.
fn read_host_decode_mib(env: &Env<'_>) -> Result<Option<u32>, SettingsError> {
    const NAME: &str = "OP_FRAME_ENGINE_HOST_DECODE_MIB";
    if env.raw(NAME).is_none() {
        return Ok(None);
    }
    env.int(NAME, 0, HOST_DECODE_MIB_RANGE.0, HOST_DECODE_MIB_RANGE.1)
        .map(Some)
}

/// `OP_FRAME_ENGINE_WAIT`.
fn read_wait(env: &Env<'_>) -> Result<WaitMode, SettingsError> {
    let raw = env.raw(WAIT).unwrap_or_default();
    match raw.to_lowercase().as_str() {
        "" | "auto" => Ok(WaitMode::Auto),
        "block" => Ok(WaitMode::Block),
        "spin" => Ok(WaitMode::Spin),
        _ => refuse(format!(
            "{WAIT}={}: expected auto, block or spin",
            repr_str(&raw)
        )),
    }
}

/// A PCI bus id (`domain:bus:device.function`, hex, as CUDA's `0000:65:00.0` and nvidia-smi's
/// `00000000:65:00.0` write it) as numbers, so the two spellings of one card compare equal.
pub fn parse_bus_id(text: &str) -> Option<(u32, u8, u8, u8)> {
    let (domain, rest) = text.trim().split_once(':')?;
    let (bus, rest) = rest.split_once(':')?;
    let (device, function) = rest.split_once('.')?;
    Some((
        u32::from_str_radix(domain, 16).ok()?,
        u8::from_str_radix(bus, 16).ok()?,
        u8::from_str_radix(device, 16).ok()?,
        u8::from_str_radix(function, 16).ok()?,
    ))
}

pub(crate) struct Env<'a>(pub(crate) &'a dyn Fn(&str) -> Option<String>);

impl Env<'_> {
    /// The variable's text without surrounding whitespace; unset and empty are the same.
    pub(crate) fn raw(&self, name: &str) -> Option<String> {
        let value = (self.0)(name)?;
        let value = value.trim();
        (!value.is_empty()).then(|| value.to_owned())
    }

    pub(crate) fn int<T: TryFrom<i64>>(
        &self,
        name: &str,
        default: T,
        lo: i64,
        hi: i64,
    ) -> Result<T, SettingsError> {
        let Some(raw) = self.raw(name) else {
            return Ok(default);
        };
        let Some(value) = parse_py_int(&raw) else {
            return refuse(format!("{name}={}: not a number", repr_str(&raw)));
        };
        if value < i128::from(lo) || value > i128::from(hi) {
            return refuse(format!(
                "{name}={}: outside [{}, {}]",
                repr_str(&raw),
                format_g(lo as f64),
                format_g(hi as f64)
            ));
        }
        let value = i64::try_from(value).expect("a value within [lo, hi] fits i64");
        Ok(T::try_from(value).unwrap_or_else(|_| unreachable!("the range fits the field")))
    }

    fn float(&self, name: &str, default: f64, lo: f64, hi: f64) -> Result<f64, SettingsError> {
        let Some(raw) = self.raw(name) else {
            return Ok(default);
        };
        let Some(value) = parse_py_float(&raw) else {
            return refuse(format!("{name}={}: not a number", repr_str(&raw)));
        };
        // written as Python writes it: a NaN fails both comparisons and is refused
        if !(lo <= value && value <= hi) {
            return refuse(format!(
                "{name}={}: outside [{}, {}]",
                repr_str(&raw),
                format_g(lo),
                format_g(hi)
            ));
        }
        Ok(value)
    }

    pub(crate) fn boolean(&self, name: &str, default: bool) -> Result<bool, SettingsError> {
        let Some(raw) = self.raw(name) else {
            return Ok(default);
        };
        match raw.to_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => refuse(format!("{name}={}: not a boolean", repr_str(&raw))),
        }
    }
}

/// Python's rule for `_` in a number: only between two digits.
fn without_separators(text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        if *c == '_' {
            let before = i.checked_sub(1).and_then(|j| chars.get(j));
            let after = chars.get(i + 1);
            if !before.is_some_and(char::is_ascii_digit) || !after.is_some_and(char::is_ascii_digit)
            {
                return None;
            }
        }
    }
    Some(chars.into_iter().filter(|c| *c != '_').collect())
}

/// `int(text)` as Python reads a decimal integer: a sign, digits, single `_` between digits.
fn parse_py_int(text: &str) -> Option<i128> {
    let clean = without_separators(text)?;
    let digits = clean.strip_prefix(['+', '-']).unwrap_or(&clean);
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    // a value past i128 is far outside every range: report it as out of range, not as text
    Some(clean.parse::<i128>().unwrap_or_else(|_| {
        if clean.starts_with('-') {
            i128::MIN
        } else {
            i128::MAX
        }
    }))
}

/// `float(text)`: Rust's grammar (`inf`, `nan`, exponents) plus Python's `_` between digits.
fn parse_py_float(text: &str) -> Option<f64> {
    without_separators(text)?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn read(vars: &[(&str, &str)]) -> Result<Settings, SettingsError> {
        let map: HashMap<String, String> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        Settings::read(&|name| map.get(name).cloned(), 12)
    }

    fn refusal(vars: &[(&str, &str)]) -> String {
        read(vars).expect_err("the start is refused").to_string()
    }

    #[test]
    fn narrowing_the_upload_extensions_narrows_the_decoders_and_a_widening_is_refused() {
        let narrowed = read(&[("OP_UPLOAD_ACCEPTED_EXTENSIONS", " .JPG, .png ")]).expect("reads");
        assert_eq!(narrowed.decoders, ["jpeg", "png"]);
        assert!(
            read(&[])
                .expect("defaults")
                .decoders
                .contains(&"resvg".to_owned())
        );
        assert!(
            refusal(&[("OP_UPLOAD_ACCEPTED_EXTENSIONS", ".exe")])
                .contains("OP_UPLOAD_ACCEPTED_EXTENSIONS")
        );
    }

    #[test]
    fn unset_variables_give_the_python_defaults_and_the_cores_for_lanes() {
        let s = read(&[]).expect("defaults");
        let want = Settings {
            lanes: 12,
            ..Settings::with_lanes(12)
        };
        assert_eq!(s, want);
        assert_eq!((s.input_mib, s.workers), (1024, 16));
        assert_eq!(
            (s.pool_mib, s.budget_mib, s.max_in_flight, s.encode_threads),
            (4096, 2048, 128, 8)
        );
        assert_eq!((s.budget_wait_seconds, s.slab_wait_seconds), (4.0, 4.0));
        assert_eq!(
            (s.call_timeout_seconds, s.request_deadline_seconds),
            (15.0, 60.0)
        );
        assert_eq!(
            (s.port, s.metrics_port, s.max_message_mib),
            (8001, 8002, 256)
        );
        assert_eq!((s.drain_seconds, s.health_seconds), (30.0, 2.0));
        assert_eq!((s.jpeg_quality, s.colour_tables), (90, 2));
        assert_eq!(
            (s.min_megapixels, s.max_megapixels, s.stage_sync),
            (0.0, 100.0, false)
        );
        // four budget waits (one try and the API's three retries) fit the old 20 s wait
        assert!(4.0 * s.budget_wait_seconds <= 20.0);
    }

    #[test]
    fn the_video_settings_are_read_once_with_the_rest_and_a_bad_one_refuses_the_start() {
        use crate::video::settings::{DetectorShapes, FaceInput};
        let s = read(&[]).expect("defaults");
        assert_eq!(s.video, VideoSettings::default());
        assert!(!s.video.inputs.rect_shapes());
        let s = read(&[
            ("OP_VIDEO_DETECTOR_SHAPES", "rect"),
            ("OP_VIDEO_FACE_INPUT", "640x384"),
        ])
        .expect("the rect arm");
        assert_eq!(s.video.inputs.objects, DetectorShapes::Rect);
        assert_eq!(s.video.inputs.faces, FaceInput::Rect);
        assert!(
            refusal(&[("OP_VIDEO_DETECTOR_SHAPES", "wide")]).contains("OP_VIDEO_DETECTOR_SHAPES")
        );
    }

    #[test]
    fn the_lane_count_says_whether_it_was_set() {
        assert!(!read(&[]).expect("defaults").lanes_set);
        assert!(
            !read(&[("OP_FRAME_ENGINE_LANES", " ")])
                .expect("empty")
                .lanes_set
        );
        let s = read(&[("OP_FRAME_ENGINE_LANES", "7")]).expect("set");
        assert_eq!((s.lanes, s.lanes_set), (7, true));
    }

    #[test]
    fn values_are_read_with_python_number_syntax() {
        let s = read(&[
            ("OP_FRAME_ENGINE_WORKERS", " 8 "),
            ("OP_FRAME_ENGINE_LANES", "+3"),
            ("OP_FRAME_ENGINE_MAX_IN_FLIGHT", "1_000"),
            ("OP_FRAME_ENGINE_STAGE_SYNC", "YES"),
            ("OP_FRAME_ENGINE_COLOUR_TABLES", "5"),
            ("OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS", "1e1"),
            ("OP_FRAME_ENGINE_HEALTH_SECONDS", ""),
        ])
        .expect("values");
        assert_eq!((s.workers, s.lanes, s.max_in_flight), (8, 3, 1000));
        assert!(s.stage_sync);
        assert_eq!(s.colour_tables, 5);
        assert_eq!(s.budget_wait_seconds, 10.0);
        assert_eq!(s.health_seconds, 2.0, "an empty variable is an unset one");
    }

    #[test]
    fn the_wait_mode_is_the_drivers_unless_named_and_an_unknown_one_refuses_the_start() {
        let wait = |value: &str| read(&[(WAIT, value)]).map(|s| s.wait);
        assert_eq!(read(&[]).map(|s| s.wait), Ok(WaitMode::Auto));
        assert_eq!(wait("auto"), Ok(WaitMode::Auto));
        assert_eq!(wait(" Block "), Ok(WaitMode::Block));
        assert_eq!(wait("spin"), Ok(WaitMode::Spin));
        assert_eq!(
            refusal(&[(WAIT, "sleep")]),
            "OP_FRAME_ENGINE_WAIT='sleep': expected auto, block or spin"
        );
    }

    #[test]
    fn a_bad_value_refuses_the_start_and_names_the_variable() {
        let cases: [(&str, &str); 19] = [
            ("WORKERS", "0"),
            ("WORKERS", "many"),
            ("WORKERS", "1__0"),
            ("WORKERS", "_1"),
            ("WORKERS", "1.5"),
            ("LANES", "257"),
            ("INPUT_MIB", "8"),
            ("INPUT_MIB", "16385"),
            ("STAGE_SYNC", "maybe"),
            ("BUDGET_MIB", "8192"),
            ("CALL_TIMEOUT_SECONDS", "90"),
            ("REQUEST_DEADLINE_SECONDS", "0.5"),
            ("REQUEST_DEADLINE_SECONDS", "nan"),
            ("COLOUR_TABLES", "0"),
            ("COLOUR_TABLES", "65"),
            ("MAX_MESSAGE_MIB", "2048"),
            ("PORT", "65536"),
            ("HEALTH_SECONDS", "0.05"),
            ("MAX_MEGAPIXELS", "inf"),
        ];
        for (name, value) in cases {
            let full = format!("OP_FRAME_ENGINE_{name}");
            let text = refusal(&[(full.as_str(), value)]);
            assert!(text.contains(&full), "{name}={value}: {text}");
        }
    }

    #[test]
    fn an_unset_host_decode_budget_is_the_floor_or_a_quarter_of_the_memory_up_to_the_ceiling() {
        let s = read(&[]).expect("defaults");
        assert_eq!(s.host_decode_mib, None);
        let floor = s.host_decode_floor_bytes();
        // 100 MP at 30 B/px, a 256 MiB file and the slack
        assert_eq!(floor, (3 + 256) * MIB + 3_000_000_000);
        // a small host gets the floor; a big one a quarter of what it has, never past the ceiling
        assert_eq!(s.host_decode_bytes(None), floor);
        assert_eq!(s.host_decode_bytes(Some(8 << 30)), floor);
        assert_eq!(s.host_decode_bytes(Some(24 << 30)), 6 << 30);
        assert_eq!(
            s.host_decode_bytes(Some(512 << 30)),
            HOST_DECODE_DEFAULT_CEILING_MIB * MIB
        );
    }

    #[test]
    fn a_set_host_decode_budget_is_used_unless_it_is_below_the_floor_or_out_of_range() {
        let s = read(&[("OP_FRAME_ENGINE_HOST_DECODE_MIB", "16384")]).expect("above the floor");
        assert_eq!(s.host_decode_bytes(Some(1 << 30)), 16384 * MIB);
        let floor_mib = s.host_decode_floor_bytes().div_ceil(MIB);
        let at = floor_mib.to_string();
        assert!(read(&[("OP_FRAME_ENGINE_HOST_DECODE_MIB", at.as_str())]).is_ok());
        let below = (floor_mib - 1).to_string();
        let text = refusal(&[("OP_FRAME_ENGINE_HOST_DECODE_MIB", below.as_str())]);
        assert!(
            text.contains(&format!("is below the floor of {floor_mib} MiB")),
            "{text}"
        );
        // a smaller photo has a smaller floor, so the range's own low end is reachable
        let small = [
            ("OP_FRAME_ENGINE_MAX_MEGAPIXELS", "1"),
            ("OP_FRAME_ENGINE_MAX_MESSAGE_MIB", "1"),
        ];
        let mut lowest = small.to_vec();
        lowest.push(("OP_FRAME_ENGINE_HOST_DECODE_MIB", "256"));
        assert!(read(&lowest).is_ok());
        for bad in ["255", "1048577", "lots"] {
            let mut env = small.to_vec();
            env.push(("OP_FRAME_ENGINE_HOST_DECODE_MIB", bad));
            assert!(
                refusal(&env).contains("OP_FRAME_ENGINE_HOST_DECODE_MIB"),
                "{bad}"
            );
        }
    }

    #[test]
    fn every_range_of_the_python_settings_is_the_range_here() {
        // name, low, high: `frame_engine/settings.py` `from_env`
        let ranges: [(&str, i64, i64); 19] = [
            ("INPUT_MIB", 16, 16_384),
            ("CALL_TIMEOUT_SECONDS", 1, 60),
            ("REQUEST_DEADLINE_SECONDS", 1, 600),
            ("WORKERS", 1, 256),
            ("LANES", 1, 256),
            ("ENCODE_THREADS", 1, 256),
            ("MAX_IN_FLIGHT", 1, 100_000),
            ("POOL_MIB", 64, 262_144),
            ("BUDGET_MIB", 64, 4096),
            ("BUDGET_WAIT_SECONDS", 0, 600),
            ("SLAB_WAIT_SECONDS", 0, 600),
            ("COLOUR_TABLES", 1, 64),
            ("JPEG_QUALITY", 1, 100),
            ("CROP_MAX_SIDE", 0, 65_535),
            ("PORT", 1, 65_535),
            ("METRICS_PORT", 1, 65_535),
            ("MAX_MESSAGE_MIB", 1, 2047),
            ("DRAIN_SECONDS", 0, 3600),
            ("MAX_MEGAPIXELS", 0, 10_000),
        ];
        let companions = [
            ("OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS", "1"),
            ("OP_FRAME_ENGINE_BUDGET_MIB", "64"),
        ];
        for (name, lo, hi) in ranges {
            let full = format!("OP_FRAME_ENGINE_{name}");
            for ok in [lo, hi] {
                let value = ok.to_string();
                // a deadline below the call timeout and a pool below the budget are refused:
                // the companions come first so the setting under test wins
                assert!(
                    read(&[companions[0], companions[1], (full.as_str(), &value)]).is_ok(),
                    "{name}={value} is in range"
                );
            }
            for bad in [lo - 1, hi + 1] {
                let value = bad.to_string();
                assert!(
                    read(&[(full.as_str(), &value)]).is_err(),
                    "{name}={value} is out of range"
                );
            }
        }
        // the ranges whose ceiling is another setting's value are checked above at their own
        // ceiling (CALL_TIMEOUT_SECONDS 60 = the request deadline, BUDGET_MIB 4096 = the pool)
        assert!(read(&[("OP_FRAME_ENGINE_MIN_MEGAPIXELS", "10000")]).is_ok());
        assert!(read(&[("OP_FRAME_ENGINE_MIN_MEGAPIXELS", "10001")]).is_err());
        assert!(read(&[("OP_FRAME_ENGINE_HEALTH_SECONDS", "0.1")]).is_ok());
        assert!(read(&[("OP_FRAME_ENGINE_HEALTH_SECONDS", "600.1")]).is_err());
    }

    #[test]
    fn a_refusal_reads_as_the_python_engines_does() {
        assert_eq!(
            refusal(&[("OP_FRAME_ENGINE_WORKERS", "0")]),
            "OP_FRAME_ENGINE_WORKERS='0': outside [1, 256]"
        );
        assert_eq!(
            refusal(&[("OP_FRAME_ENGINE_WORKERS", "many")]),
            "OP_FRAME_ENGINE_WORKERS='many': not a number"
        );
        assert_eq!(
            refusal(&[("OP_FRAME_ENGINE_BUDGET_MIB", "8192")]),
            "OP_FRAME_ENGINE_BUDGET_MIB 8192 exceeds OP_FRAME_ENGINE_POOL_MIB 4096"
        );
        assert_eq!(
            refusal(&[("OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS", "90")]),
            "OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS 90 exceeds \
             OP_FRAME_ENGINE_REQUEST_DEADLINE_SECONDS 60"
        );
        assert_eq!(
            refusal(&[("OP_FRAME_ENGINE_STAGE_SYNC", "maybe")]),
            "OP_FRAME_ENGINE_STAGE_SYNC='maybe': not a boolean"
        );
    }

    #[test]
    fn the_expected_card_is_read_as_numbers_and_a_malformed_one_refuses_the_start() {
        assert_eq!(parse_bus_id("0000:65:00.0"), Some((0, 0x65, 0, 0)));
        assert_eq!(
            parse_bus_id("00000000:65:00.0"),
            parse_bus_id("0000:65:00.0")
        );
        assert_eq!(parse_bus_id("0000:B3:00.1"), Some((0, 0xb3, 0, 1)));
        assert_ne!(parse_bus_id("0000:17:00.0"), parse_bus_id("0000:65:00.0"));
        assert!(parse_bus_id("GPU-2").is_none());
        let s = read(&[("OP_FRAME_ENGINE_EXPECT_BUS_ID", "00000000:65:00.0")]).expect("read");
        assert_eq!(s.expect_bus_id.as_deref(), Some("00000000:65:00.0"));
        assert_eq!(read(&[]).expect("read").expect_bus_id, None);
        assert!(refusal(&[("OP_FRAME_ENGINE_EXPECT_BUS_ID", "card two")]).contains("PCI bus id"));
    }

    #[test]
    fn the_settings_the_native_engine_does_not_take_refuse_the_start() {
        let text = refusal(&[("OP_FRAME_ENGINE_SWITCH_INTERVAL_MS", "0.1")]);
        assert!(
            text.contains("OP_FRAME_ENGINE_SWITCH_INTERVAL_MS"),
            "{text}"
        );
        let text = refusal(&[("OP_FRAME_ENGINE_SWITCH_INTERVAL_MS", "0")]);
        assert!(
            text.contains("SWITCH_INTERVAL"),
            "even 0 is a setting that means nothing: {text}"
        );
        assert_eq!(
            read(&[("OP_FRAME_ENGINE_CROP_MAX_SIDE", "512")]).map(|s| s.crop_max_side),
            Ok(512)
        );
    }

    #[test]
    fn a_retired_setting_refuses_the_start_naming_what_replaced_it() {
        assert_eq!(
            refusal(&[("OP_FRAME_ENGINE_TRANSPORT", "cuda")]),
            "retired env var(s) set: OP_FRAME_ENGINE_TRANSPORT was removed: the frame engine runs \
             every model in its own process; the inputs never leave the card"
        );
        let text = refusal(&[
            ("OP_FRAME_ENGINE_REGION_MIB", "512"),
            ("OP_FRAME_ENGINE_NATIVE_FAMILIES", "pe"),
        ]);
        assert!(
            text.contains("OP_FRAME_ENGINE_REGION_MIB was renamed to OP_FRAME_ENGINE_INPUT_MIB"),
            "{text}"
        );
        assert!(
            text.contains("OP_FRAME_ENGINE_NATIVE_FAMILIES was removed"),
            "{text}"
        );
        // as every engine setting, an empty variable is an unset one (compose passes `${NAME:-}`)
        assert!(read(&[("OP_FRAME_ENGINE_TRITON_URL", " ")]).is_ok());
    }

    #[test]
    fn the_three_retired_tracker_variables_refuse_the_start_naming_the_profile() {
        for name in [
            "OP_VIDEO_TRACKER",
            "OP_VIDEO_TRACKER_FEATURE_LEVEL",
            "OP_VIDEO_FACE_TRACKING",
        ] {
            let text = refusal(&[(name, "sort")]);
            assert!(
                text.contains(&format!("{name} was removed"))
                    && text.contains("OP_VIDEO_TRACKER_PROFILE"),
                "{name}: {text}"
            );
        }
    }

    #[test]
    fn python_number_syntax_is_followed_exactly() {
        assert_eq!(parse_py_int("1_000"), Some(1000));
        assert_eq!(parse_py_int("-7"), Some(-7));
        assert_eq!(parse_py_int("1_"), None);
        assert_eq!(parse_py_int("1e3"), None);
        assert_eq!(parse_py_int("0x10"), None);
        assert_eq!(parse_py_float("1_0.5"), Some(10.5));
        assert_eq!(parse_py_float("1e-2"), Some(0.01));
        assert!(parse_py_float("nan").is_some_and(f64::is_nan));
        assert_eq!(parse_py_float("1._5"), None);
    }

    #[test]
    fn the_two_roots_of_a_read_by_key_are_unset_by_default_and_read_as_paths() {
        let none = read(&[]).expect("defaults");
        assert_eq!((none.landing_root, none.source_root), (None, None));
        let both = read(&[
            ("OP_FRAME_ENGINE_LANDING_ROOT", " /data/landing "),
            ("OP_FRAME_ENGINE_SOURCE_ROOT", "/data/source"),
        ])
        .expect("roots");
        assert_eq!(both.landing_root, Some(PathBuf::from("/data/landing")));
        assert_eq!(both.source_root, Some(PathBuf::from("/data/source")));
        let empty = read(&[("OP_FRAME_ENGINE_LANDING_ROOT", "  ")]).expect("empty is unset");
        assert_eq!(empty.landing_root, None);
    }

    #[test]
    fn the_store_root_is_the_directory_of_a_file_url_and_none_for_unset_or_a_bucket() {
        let dir = tempfile::tempdir().expect("a directory");
        let canonical = std::fs::canonicalize(dir.path()).expect("canonical");
        let url = format!("file://{}", dir.path().display());
        assert_eq!(read(&[]).map(|s| s.store_root), Ok(None));
        assert_eq!(
            read(&[("OP_STORAGE_URL", url.as_str())]).map(|s| s.store_root),
            Ok(Some(canonical))
        );
        assert_eq!(
            read(&[("OP_STORAGE_URL", "s3://bucket")]).map(|s| s.store_root),
            Ok(None)
        );
        let text = refusal(&[("OP_STORAGE_URL", "file://relative/dir")]);
        assert!(text.starts_with("OP_STORAGE_URL="), "{text}");
        assert!(
            refusal(&[("OP_STORAGE_URL", "file:///no/such/dir/anywhere")])
                .starts_with("OP_STORAGE_URL=")
        );
        assert!(refusal(&[("OP_STORAGE_URL", "ftp://x")]).starts_with("OP_STORAGE_URL="));
    }

    #[test]
    fn the_in_process_model_settings_are_read_with_the_rest_and_refuse_the_start() {
        let s = read(&[
            ("OP_FRAME_ENGINE_PRELOAD", "pe_crop_encoder"),
            ("OP_FRAME_ENGINE_MODEL_DIR", "/models"),
        ])
        .expect("reads");
        assert_eq!(s.native.preload, ["pe_crop_encoder"]);
        assert_eq!(
            read(&[]).expect("defaults").native,
            NativeSettings::default()
        );
        assert!(
            refusal(&[("OP_FRAME_ENGINE_PRELOAD", "pe_crop_encoder")])
                .contains("OP_FRAME_ENGINE_MODEL_DIR")
        );
        assert!(
            refusal(&[
                ("OP_FRAME_ENGINE_YOLO_PRECISION", "int8"),
                ("OP_FRAME_ENGINE_MODEL_DIR", "/models"),
            ])
            .contains("OP_FRAME_ENGINE_YOLO_PRECISION")
        );
    }
}

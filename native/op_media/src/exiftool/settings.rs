//! The pool's settings, read through [`op_config::Env`] like every other `OP_*` setting.

use std::path::PathBuf;
use std::time::Duration;

use op_config::{Env, EnvError};

/// The ExifTool program: a name looked up on `PATH` or a path.
pub const BIN_KEY: &str = "OP_EXIFTOOL_BIN";
/// How many long-lived ExifTool processes this server process keeps.
pub const POOL_SIZE_KEY: &str = "OP_EXIFTOOL_POOL_SIZE";
/// The longest one read may take once it has a process, in seconds.
pub const READ_TIMEOUT_KEY: &str = "OP_EXIFTOOL_READ_TIMEOUT_S";
/// The longest a read waits for a free process, in seconds.
pub const QUEUE_WAIT_KEY: &str = "OP_EXIFTOOL_QUEUE_WAIT_S";
/// How many reads may wait for a free process at once; one more is refused at once.
pub const MAX_WAITING_KEY: &str = "OP_EXIFTOOL_MAX_WAITING";

/// How many processes the second pool, the one of the `tracks` call, keeps.
pub const TRACKS_POOL_SIZE_KEY: &str = "OP_EXIFTOOL_TRACKS_POOL_SIZE";
/// The fixed part of one `tracks` read's bound, in seconds.
pub const TRACKS_TIMEOUT_BASE_KEY: &str = "OP_EXIFTOOL_TRACKS_TIMEOUT_BASE_S";
/// The part of one `tracks` read's bound that grows with the file, in seconds per gigabyte.
pub const TRACKS_TIMEOUT_PER_GB_KEY: &str = "OP_EXIFTOOL_TRACKS_TIMEOUT_PER_GB_S";

const MAX_POOL_SIZE: usize = 64;
const DEFAULT_TRACKS_POOL_SIZE: usize = 1;
const DEFAULT_TRACKS_BASE_S: f64 = 30.0;
const DEFAULT_TRACKS_PER_GB_S: f64 = 60.0;
const GIB: f64 = 1_073_741_824.0;
/// No `tracks` read is allowed longer than this, whatever the file size says.
const MAX_TRACKS_BOUND_S: f64 = 4.0 * 3600.0;
const MAX_WAITING: usize = 100_000;
const MAX_SECONDS: f64 = 3600.0;
const DEFAULT_READ_TIMEOUT_S: f64 = 10.0;
const DEFAULT_QUEUE_WAIT_S: f64 = 30.0;
const DEFAULT_WAITING_PER_PROCESS: usize = 4;

/// What the pool needs to start and to bound its work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExifToolSettings {
    /// The ExifTool program.
    pub binary: PathBuf,
    /// Processes kept, at least 1.
    pub pool_size: usize,
    /// One read's bound once it has a process; a process that exceeds it is killed.
    pub read_timeout: Duration,
    /// How long a read waits for a free process before it is refused.
    pub queue_wait: Duration,
    /// Reads allowed to wait at once; the next is refused without waiting (back pressure).
    pub max_waiting: usize,
}

impl ExifToolSettings {
    /// Read the settings from `env`. The pool defaults to half the cores, from 2 to 16 processes
    /// (each is a Perl interpreter of some tens of megabytes); the first run on the real corpus
    /// (plan 18, M5) tunes it.
    ///
    /// # Errors
    ///
    /// [`EnvError::Invalid`], naming the key, for a value that does not parse or is out of range
    /// (a pool of 0 or more than 64, a bound that is not above 0 seconds or is over an hour).
    pub fn from_env(env: &Env) -> Result<Self, EnvError> {
        let cores = std::thread::available_parallelism().map_or(2, usize::from);
        let pool_size = env.get(POOL_SIZE_KEY, (cores / 2).clamp(2, 16))?;
        if !(1..=MAX_POOL_SIZE).contains(&pool_size) {
            return Err(out_of_range(POOL_SIZE_KEY, pool_size, "must be 1 to 64"));
        }
        let max_waiting = env.get(MAX_WAITING_KEY, pool_size * DEFAULT_WAITING_PER_PROCESS)?;
        if max_waiting > MAX_WAITING {
            return Err(out_of_range(
                MAX_WAITING_KEY,
                max_waiting,
                "must be at most 100000",
            ));
        }
        Ok(Self {
            binary: PathBuf::from(env.get(BIN_KEY, String::from("exiftool"))?),
            pool_size,
            read_timeout: seconds(env, READ_TIMEOUT_KEY, DEFAULT_READ_TIMEOUT_S)?,
            queue_wait: seconds(env, QUEUE_WAIT_KEY, DEFAULT_QUEUE_WAIT_S)?,
            max_waiting,
        })
    }
}

/// The settings of the second pool, the one of the `tracks` call: its own processes, so a long
/// `-ee3` read never takes a capture process from ingest, and a bound per file that grows with
/// the file's size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TracksSettings {
    /// The pool: `OP_EXIFTOOL_TRACKS_POOL_SIZE` processes, the capture pool's queue rules.
    pub pool: ExifToolSettings,
    /// The fixed part of a read's bound.
    pub timeout_base: Duration,
    /// The part of a read's bound per gigabyte of file.
    pub timeout_per_gb: Duration,
}

impl TracksSettings {
    /// Read the settings from `env`.
    ///
    /// # Errors
    ///
    /// [`EnvError::Invalid`], naming the key, for a value that does not parse or is out of range
    /// (a pool of 0 or more than 64; a base that is not above 0 seconds or a per-gigabyte part
    /// that is negative or not finite, either over an hour); any error of
    /// [`ExifToolSettings::from_env`] too.
    pub fn from_env(env: &Env) -> Result<Self, EnvError> {
        let mut pool = ExifToolSettings::from_env(env)?;
        let size = env.get(TRACKS_POOL_SIZE_KEY, DEFAULT_TRACKS_POOL_SIZE)?;
        if !(1..=MAX_POOL_SIZE).contains(&size) {
            return Err(out_of_range(TRACKS_POOL_SIZE_KEY, size, "must be 1 to 64"));
        }
        pool.pool_size = size;
        pool.max_waiting = env.get(MAX_WAITING_KEY, size * DEFAULT_WAITING_PER_PROCESS)?;
        if pool.max_waiting > MAX_WAITING {
            return Err(out_of_range(
                MAX_WAITING_KEY,
                pool.max_waiting,
                "must be at most 100000",
            ));
        }
        let per_gb: f64 = env.get(TRACKS_TIMEOUT_PER_GB_KEY, DEFAULT_TRACKS_PER_GB_S)?;
        if !(0.0..=MAX_SECONDS).contains(&per_gb) {
            return Err(out_of_range(
                TRACKS_TIMEOUT_PER_GB_KEY,
                per_gb,
                "must be 0 to 3600 seconds",
            ));
        }
        Ok(Self {
            pool,
            timeout_base: seconds(env, TRACKS_TIMEOUT_BASE_KEY, DEFAULT_TRACKS_BASE_S)?,
            timeout_per_gb: Duration::from_secs_f64(per_gb),
        })
    }

    /// The bound of one read of a file of `size_bytes`: the base plus the per-gigabyte part times
    /// the size in gigabytes, at most four hours.
    #[must_use]
    pub fn bound(&self, size_bytes: u64) -> Duration {
        #[expect(
            clippy::cast_precision_loss,
            reason = "a file size is far below 2^53 bytes; the bound is approximate anyway"
        )]
        let gigabytes = size_bytes as f64 / GIB;
        let seconds =
            self.timeout_base.as_secs_f64() + self.timeout_per_gb.as_secs_f64() * gigabytes;
        Duration::from_secs_f64(seconds.min(MAX_TRACKS_BOUND_S))
    }
}

fn seconds(env: &Env, key: &str, default: f64) -> Result<Duration, EnvError> {
    let value: f64 = env.get(key, default)?;
    if value > 0.0 && value <= MAX_SECONDS {
        Ok(Duration::from_secs_f64(value))
    } else {
        Err(out_of_range(
            key,
            value,
            "must be above 0 and at most 3600 seconds",
        ))
    }
}

fn out_of_range(key: &str, value: impl ToString, reason: &str) -> EnvError {
    EnvError::Invalid {
        key: key.into(),
        value: value.to_string(),
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_the_ones_the_python_client_has_where_it_has_any() {
        let s = ExifToolSettings::from_env(&Env::default()).unwrap();
        assert_eq!(s.binary, PathBuf::from("exiftool"));
        assert_eq!(s.read_timeout, Duration::from_secs(10));
        assert!((2..=16).contains(&s.pool_size));
        assert_eq!(s.max_waiting, s.pool_size * 4);
    }

    #[test]
    fn every_key_overrides() {
        let env = Env::from_pairs([
            (BIN_KEY, "/opt/exiftool"),
            (POOL_SIZE_KEY, "3"),
            (READ_TIMEOUT_KEY, "2.5"),
            (QUEUE_WAIT_KEY, "7"),
            (MAX_WAITING_KEY, "0"),
        ]);
        let s = ExifToolSettings::from_env(&env).unwrap();
        assert_eq!(s.binary, PathBuf::from("/opt/exiftool"));
        assert_eq!(s.pool_size, 3);
        assert_eq!(s.read_timeout, Duration::from_millis(2500));
        assert_eq!(s.queue_wait, Duration::from_secs(7));
        assert_eq!(s.max_waiting, 0);
    }

    #[test]
    fn tracks_settings_default_to_one_process_and_a_bound_that_grows_with_the_file() {
        let s = TracksSettings::from_env(&Env::default()).unwrap();
        assert_eq!(s.pool.pool_size, 1);
        assert_eq!(s.bound(0), Duration::from_secs(30));
        assert_eq!(s.bound(2 * 1024 * 1024 * 1024), Duration::from_secs(150));
        assert_eq!(s.bound(u64::MAX), Duration::from_secs(4 * 3600));
        let env = Env::from_pairs([
            (TRACKS_POOL_SIZE_KEY, "2"),
            (TRACKS_TIMEOUT_BASE_KEY, "5"),
            (TRACKS_TIMEOUT_PER_GB_KEY, "10"),
        ]);
        let s = TracksSettings::from_env(&env).unwrap();
        assert_eq!((s.pool.pool_size, s.pool.max_waiting), (2, 8));
        assert_eq!(s.bound(1024 * 1024 * 1024), Duration::from_secs(15));
    }

    #[test]
    fn a_bad_tracks_value_is_refused_and_names_its_key() {
        for (key, value) in [
            (TRACKS_POOL_SIZE_KEY, "0"),
            (TRACKS_POOL_SIZE_KEY, "65"),
            (TRACKS_TIMEOUT_BASE_KEY, "0"),
            (TRACKS_TIMEOUT_PER_GB_KEY, "-1"),
            (TRACKS_TIMEOUT_PER_GB_KEY, "nan"),
            (TRACKS_TIMEOUT_PER_GB_KEY, "3601"),
        ] {
            let err = TracksSettings::from_env(&Env::from_pairs([(key, value)])).unwrap_err();
            assert!(err.to_string().contains(key), "{key}={value}: {err}");
        }
    }

    #[test]
    fn a_bad_value_is_refused_and_names_its_key() {
        for (key, value) in [
            (POOL_SIZE_KEY, "0"),
            (POOL_SIZE_KEY, "65"),
            (POOL_SIZE_KEY, "many"),
            (READ_TIMEOUT_KEY, "0"),
            (READ_TIMEOUT_KEY, "-1"),
            (READ_TIMEOUT_KEY, "nan"),
            (QUEUE_WAIT_KEY, "3601"),
            (MAX_WAITING_KEY, "100001"),
        ] {
            let err = ExifToolSettings::from_env(&Env::from_pairs([(key, value)])).unwrap_err();
            assert!(err.to_string().contains(key), "{key}={value}: {err}");
        }
    }
}

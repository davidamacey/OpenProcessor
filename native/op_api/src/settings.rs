//! The front's settings, read once at start from the environment snapshot ([`Env`]).
//!
//! Every value that bounds work has a default and a refusal for zero, so a typo cannot switch a
//! bound off. The keep-alive and the shutdown grace equal what uvicorn ran with in
//! `docker-compose.yml` (`--timeout-keep-alive=75`, `--timeout-graceful-shutdown=30`). The
//! concurrency limit does not: uvicorn's `--limit-concurrency=512` is per worker process and the
//! product ran many, so one limit of 512 for the whole front would shed load the product took.
//! The front's default is its connection bound; each Python worker keeps its own limit and its
//! 503 passes through the front.

use std::error::Error;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::time::Duration;

use http::Uri;
use http::uri::{Authority, Scheme};
use op_config::{Env, EnvError};
use op_ingest::settings::{SettingsError as UploadSettingsError, UploadSettings};
use op_media::exiftool::{ExifToolSettings, TracksSettings};
use op_storage::durable::{SETTINGS_KEYS, STORAGE_URL_KEY, local_store_dir};
use op_storage::error::StorageError;
use op_storage::local::{LANDING_ROOT_KEY, LocalRoots, RootsError, prepare_landing};

use crate::cors::AllowedOrigins;
use crate::forward::trusted::TrustedSpec;
use crate::middleware::maintenance::MaintenanceSettings;
use crate::photo_path::adopt_upload::AdoptSettings;
use crate::photo_path::land::LandSettings;
use crate::upload::PyCallSettings;

/// Where the Python API listens, as `http://host:port`. Required: a front without an upstream has
/// nothing to forward to, so it refuses to start rather than guess.
pub const PY_API_URL: &str = "OP_PY_API_URL";
/// The address the front binds (`host:port`).
pub const LISTEN: &str = "OP_API_LISTEN";
/// Requests in flight at once; one more is answered 503 at once. `/live` and the front's metrics
/// path are not counted.
pub const CONCURRENCY_LIMIT: &str = "OP_API_CONCURRENCY_LIMIT";
/// Open client connections; past it the front stops accepting until one closes.
pub const MAX_CONNECTIONS: &str = "OP_API_MAX_CONNECTIONS";
/// Seconds an idle client connection is kept, and the most a client may take to send request
/// headers.
pub const KEEP_ALIVE_S: &str = "OP_API_KEEP_ALIVE_S";
/// Seconds in-flight requests get to finish after the stop signal.
pub const SHUTDOWN_GRACE_S: &str = "OP_API_SHUTDOWN_GRACE_S";
/// Seconds to connect to the Python API before the request is answered 503.
pub const UPSTREAM_CONNECT_TIMEOUT_S: &str = "OP_API_UPSTREAM_CONNECT_TIMEOUT_S";

/// The peers whose `X-Forwarded-For` and `X-Forwarded-Proto` the front believes: address ranges
/// and service names, comma separated (`cropwright`, the product's own nginx, by default; empty
/// trusts nobody). Not the operator's `OP_TRUSTED_PROXIES`, which feeds nginx only.
pub const TRUSTED_FRONTS: &str = "OP_API_TRUSTED_FRONTS";
/// What [`TRUSTED_FRONTS`] is when it is not set.
pub const DEFAULT_TRUSTED_FRONTS: &str = "cropwright";

/// The address of the internal listener, the one the photo-path calls and the upload's call to
/// Python use (`INTERFACE.md` section 3). Required; never published.
pub const INTERNAL_LISTEN: &str = "OP_API_INTERNAL_LISTEN";
/// Items of internal photo-path calls worked on at once, in the whole process (file work runs on
/// the blocking pool). Default: the number of CPUs, at least 2.
pub const PHOTO_PATH_BLOCKING: &str = "OP_PHOTO_PATH_BLOCKING";

/// Why the settings are refused. Every variant names the key.
#[derive(Debug)]
pub enum SettingsError {
    /// A key is missing or does not parse as its type.
    Env(EnvError),
    /// A key parses but its value is not allowed.
    Invalid {
        /// The environment variable name.
        key: &'static str,
        /// What is wrong with the value.
        reason: String,
    },
    /// The landing or source folder is missing or is no directory.
    Roots(RootsError),
    /// The storage URL cannot be used, or the landing folder cannot be made.
    Storage(StorageError),
    /// An upload limit is refused.
    Upload(UploadSettingsError),
}

impl fmt::Display for SettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Env(e) => e.fmt(f),
            Self::Invalid { key, reason } => write!(f, "{key}: {reason}"),
            Self::Roots(e) => e.fmt(f),
            Self::Storage(e) => e.fmt(f),
            Self::Upload(e) => e.fmt(f),
        }
    }
}

impl Error for SettingsError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Env(e) => Some(e),
            Self::Roots(e) => Some(e),
            Self::Storage(e) => Some(e),
            Self::Upload(e) => Some(e),
            Self::Invalid { .. } => None,
        }
    }
}

impl From<RootsError> for SettingsError {
    fn from(e: RootsError) -> Self {
        Self::Roots(e)
    }
}

impl From<StorageError> for SettingsError {
    fn from(e: StorageError) -> Self {
        Self::Storage(e)
    }
}

impl From<UploadSettingsError> for SettingsError {
    fn from(e: UploadSettingsError) -> Self {
        Self::Upload(e)
    }
}

impl From<EnvError> for SettingsError {
    fn from(e: EnvError) -> Self {
        Self::Env(e)
    }
}

/// The Python API's address: the scheme and authority every forwarded request is sent to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Upstream {
    /// Always `http`: the Python API is reached inside the compose network.
    pub scheme: Scheme,
    /// Host and port.
    pub authority: Authority,
}

/// Everything the `api` role reads from the environment.
#[derive(Debug, Clone)]
pub struct ApiSettings {
    /// The Python API requests are forwarded to.
    pub upstream: Upstream,
    /// The peers whose forwarded address and scheme are believed.
    pub trusted_fronts: TrustedSpec,
    /// The origins CORS allows.
    pub origins: AllowedOrigins,
    /// The address the front binds.
    pub listen: SocketAddr,
    /// Requests in flight at once before the 503 (the probes are exempt).
    pub concurrency_limit: usize,
    /// Open client connections at most.
    pub max_connections: usize,
    /// Idle connection and request-header deadline.
    pub keep_alive: Duration,
    /// Time in-flight requests get to finish at shutdown.
    pub shutdown_grace: Duration,
    /// Time to connect to the Python API.
    pub upstream_connect_timeout: Duration,
    /// The address the internal listener binds.
    pub internal_listen: SocketAddr,
    /// The landing and source folders, canonical and existing.
    pub roots: LocalRoots,
    /// The storage settings (`OP_STORAGE_URL` and the S3 switches) as [`op_storage::durable::Durable`]
    /// reads them. Only those keys: the rest of the environment is not kept, so printing the
    /// settings shows no credential.
    pub storage_env: Env,
    /// The ExifTool pool.
    pub exiftool: ExifToolSettings,
    /// The second ExifTool pool, of the `tracks` call, and its bound.
    pub tracks: TracksSettings,
    /// The upload limits.
    pub upload: UploadSettings,
    /// Internal photo-path items worked on at once.
    pub photo_path_blocking: usize,
    /// The upload's call to the Python API.
    pub py_call: PyCallSettings,
    /// The fetch of object-store photos.
    pub land: LandSettings,
    /// The maintenance file and the rules for what a restore refuses.
    pub maintenance: MaintenanceSettings,
    /// The folder of finished phone uploads.
    pub adopt: AdoptSettings,
}

impl ApiSettings {
    /// The address the front binds when [`LISTEN`] is not set: every interface, port 8000 (the
    /// container's port that compose publishes as the API port).
    pub const DEFAULT_LISTEN: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8000);

    /// The default of both the connection bound and the concurrency limit: with the same number, a
    /// connection that is open can always be answered, and the Python workers' own limits are what
    /// shed.
    pub const DEFAULT_MAX_CONNECTIONS: u64 = 4096;

    /// Read the settings.
    ///
    /// # Errors
    ///
    /// [`SettingsError::Env`] when [`PY_API_URL`], [`INTERNAL_LISTEN`], `OP_STORAGE_URL` or
    /// `OP_LANDING_ROOT` is not set or a value does not parse;
    /// [`SettingsError::Invalid`] when the URL is not `http://host:port` without a path, or a
    /// bound is zero; [`SettingsError::Storage`] when the storage URL is refused or the landing
    /// folder cannot be made; [`SettingsError::Roots`] when a folder is missing.
    ///
    /// On a local store whose landing root is `<store directory>/landing`, a missing landing
    /// folder is created first (a fresh volume), so keeping an upload is a link from the start.
    pub fn from_env(env: &Env) -> Result<Self, SettingsError> {
        let upstream = parse_upstream(&env.require::<String>(PY_API_URL)?)?;
        let listen = env.get(LISTEN, Self::DEFAULT_LISTEN)?;
        let internal_listen = env.require(INTERNAL_LISTEN)?;
        let storage_env = storage_env(env)?;
        let landing: String = env.require(LANDING_ROOT_KEY)?;
        let storage_url: String = env.require(STORAGE_URL_KEY)?;
        if let Some(store_dir) = local_store_dir(&storage_url)? {
            prepare_landing(&store_dir, Path::new(&landing))?;
        }
        let trusted_list: String = env.get(TRUSTED_FRONTS, DEFAULT_TRUSTED_FRONTS.to_owned())?;
        let trusted_fronts =
            TrustedSpec::parse(&trusted_list).map_err(|e| SettingsError::Invalid {
                key: TRUSTED_FRONTS,
                reason: e.to_string(),
            })?;
        let origins = AllowedOrigins::from_env(env).map_err(|e| SettingsError::Invalid {
            key: e.key,
            reason: e.reason,
        })?;
        Ok(Self {
            upstream,
            trusted_fronts,
            origins,
            listen,
            concurrency_limit: count(env, CONCURRENCY_LIMIT, Self::DEFAULT_MAX_CONNECTIONS)?,
            max_connections: count(env, MAX_CONNECTIONS, Self::DEFAULT_MAX_CONNECTIONS)?,
            keep_alive: seconds(env, KEEP_ALIVE_S, 75)?,
            shutdown_grace: seconds(env, SHUTDOWN_GRACE_S, 30)?,
            upstream_connect_timeout: seconds(env, UPSTREAM_CONNECT_TIMEOUT_S, 5)?,
            internal_listen,
            roots: LocalRoots::from_env(env)?,
            storage_env,
            exiftool: ExifToolSettings::from_env(env)?,
            tracks: TracksSettings::from_env(env)?,
            upload: UploadSettings::from_env(env)?,
            photo_path_blocking: count(env, PHOTO_PATH_BLOCKING, default_blocking())?,
            py_call: PyCallSettings::from_env(env)?,
            land: LandSettings::from_env(env)?,
            maintenance: MaintenanceSettings::from_env(env)?,
            adopt: AdoptSettings::from_env(env)?,
        })
    }
}

fn default_blocking() -> u64 {
    std::thread::available_parallelism()
        .map_or(2, usize::from)
        .max(2) as u64
}

/// The storage settings (`SETTINGS_KEYS`), copied out of `env`; `Durable::from_settings` also
/// reads the process's `AWS_*` variables itself.
fn storage_env(env: &Env) -> Result<Env, EnvError> {
    let mut pairs = Vec::new();
    for &key in SETTINGS_KEYS {
        if env.is_set(key) {
            pairs.push((key, env.get(key, String::new())?));
        }
    }
    Ok(Env::from_pairs(pairs))
}

/// The number of `key`, `default` when it is not set; zero is refused, by name.
pub(crate) fn positive(env: &Env, key: &'static str, default: u64) -> Result<u64, SettingsError> {
    match env.get(key, default)? {
        0 => Err(SettingsError::Invalid {
            key,
            reason: "must be at least 1".into(),
        }),
        n => Ok(n),
    }
}

fn count(env: &Env, key: &'static str, default: u64) -> Result<usize, SettingsError> {
    usize::try_from(positive(env, key, default)?).map_err(|_| SettingsError::Invalid {
        key,
        reason: "too large".into(),
    })
}

/// The seconds of `key`, as [`positive`].
pub(crate) fn seconds(
    env: &Env,
    key: &'static str,
    default: u64,
) -> Result<Duration, SettingsError> {
    positive(env, key, default).map(Duration::from_secs)
}

fn parse_upstream(text: &str) -> Result<Upstream, SettingsError> {
    let invalid = |reason: &str| SettingsError::Invalid {
        key: PY_API_URL,
        reason: format!("{reason} (got {text:?})"),
    };
    let uri: Uri = text
        .parse()
        .map_err(|_| invalid("not a URL like http://host:port"))?;
    if uri.scheme() != Some(&Scheme::HTTP) {
        return Err(invalid("the scheme must be http"));
    }
    if !matches!(uri.path(), "" | "/") || uri.query().is_some() {
        return Err(invalid("must have no path or query"));
    }
    let authority = uri.authority().cloned().ok_or_else(|| invalid("no host"))?;
    if authority.port_u16().is_none() {
        return Err(invalid("no port"));
    }
    Ok(Upstream {
        scheme: Scheme::HTTP,
        authority,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;

    /// A temp base with a `store` folder (no `landing` in it yet) and a `sources` folder, and the
    /// required settings over them.
    struct Fixture {
        dir: TempDir,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            fs::create_dir(dir.path().join("store")).unwrap();
            fs::create_dir(dir.path().join("sources")).unwrap();
            Self { dir }
        }

        fn path(&self, name: &str) -> String {
            self.dir.path().join(name).display().to_string()
        }

        /// The required settings, `extra` winning, minus `skip`.
        fn env(&self, skip: &str, extra: &[(&str, &str)]) -> Env {
            let mut pairs = vec![
                (PY_API_URL, "http://api-py:4613".to_owned()),
                (INTERNAL_LISTEN, "0.0.0.0:8001".to_owned()),
                (STORAGE_URL_KEY, format!("file://{}", self.path("store"))),
                (LANDING_ROOT_KEY, self.path("store/landing")),
                ("OP_SOURCE_ROOT", self.path("sources")),
            ];
            pairs.extend(extra.iter().map(|(k, v)| (*k, (*v).to_owned())));
            Env::from_pairs(pairs.into_iter().filter(|(k, _)| *k != skip))
        }
    }

    fn settings(extra: &[(&str, &str)]) -> Result<ApiSettings, SettingsError> {
        let f = Fixture::new();
        ApiSettings::from_env(&f.env("", extra))
    }

    #[test]
    fn the_storage_env_carries_every_storage_key_and_an_s3_cache_builds_from_it() {
        use op_storage::derived::Derived;
        use op_storage::durable::Durable;

        let f = Fixture::new();
        fs::create_dir(f.path("store/landing")).unwrap();
        let cache = f.path("cache");
        let key_file = f.path("key");
        let extra = [
            (STORAGE_URL_KEY, "s3://bucket"),
            ("OP_STORAGE_CACHE_ROOT", cache.as_str()),
            ("OP_STORAGE_CACHE_MAX_BYTES", "4096"),
            ("OP_STORAGE_CACHE_MAX_AGE_S", "60"),
            ("OP_STORAGE_S3_REGION", "eu-west-1"),
            ("OP_STORAGE_S3_ACCESS_KEY_ID_FILE", key_file.as_str()),
            ("OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE", key_file.as_str()),
        ];
        let s = ApiSettings::from_env(&f.env("", &extra)).unwrap();
        for (key, value) in extra {
            assert_eq!(
                s.storage_env.get(key, String::new()).unwrap(),
                value,
                "{key}"
            );
        }
        let durable = Durable::from_settings(
            &Env::from_pairs([(STORAGE_URL_KEY, "s3://bucket")]),
            &s.roots,
        )
        .unwrap();
        Derived::from_settings(&s.storage_env, durable).unwrap();
    }

    #[test]
    fn the_defaults_are_what_the_product_ran_with() {
        let s = settings(&[]).unwrap();
        assert_eq!(s.upstream.authority.as_str(), "api-py:4613");
        assert_eq!(s.listen, ApiSettings::DEFAULT_LISTEN);
        assert_eq!(s.concurrency_limit, 4096);
        assert_eq!(s.keep_alive, Duration::from_secs(75));
        assert_eq!(s.shutdown_grace, Duration::from_secs(30));
        assert_eq!(s.internal_listen, "0.0.0.0:8001".parse().unwrap());
        assert!(s.photo_path_blocking >= 2);
    }

    #[test]
    fn a_missing_upstream_names_the_key() {
        let err = ApiSettings::from_env(&Env::from_pairs([("OP_X", "1")])).unwrap_err();
        assert!(err.to_string().contains(PY_API_URL), "{err}");
    }

    #[test]
    fn a_missing_required_setting_names_its_variable() {
        let f = Fixture::new();
        for key in [
            INTERNAL_LISTEN,
            LANDING_ROOT_KEY,
            STORAGE_URL_KEY,
            "OP_SOURCE_ROOT",
        ] {
            let err = ApiSettings::from_env(&f.env(key, &[])).unwrap_err();
            assert!(err.to_string().contains(key), "{key}: {err}");
        }
    }

    #[test]
    fn a_fresh_volume_gets_its_landing_folder_before_the_roots_are_read() {
        let f = Fixture::new();
        let landing = f.dir.path().join("store/landing");
        assert!(!landing.exists());
        let s = ApiSettings::from_env(&f.env("", &[])).unwrap();
        assert!(landing.is_dir());
        assert_eq!(s.roots.landing, fs::canonicalize(&landing).unwrap());
    }

    #[test]
    fn a_landing_folder_elsewhere_is_not_made() {
        let f = Fixture::new();
        let elsewhere = f.path("elsewhere");
        let env = f.env("", &[(LANDING_ROOT_KEY, &elsewhere)]);
        let err = ApiSettings::from_env(&env).unwrap_err();
        assert!(matches!(err, SettingsError::Roots(_)), "{err}");
        assert!(!Path::new(&elsewhere).exists());
    }

    #[test]
    fn a_storage_url_that_is_neither_form_names_its_variable() {
        let err = settings(&[(STORAGE_URL_KEY, "ftp://host/dir")]).unwrap_err();
        assert!(matches!(err, SettingsError::Storage(_)), "{err}");
        assert!(err.to_string().contains(STORAGE_URL_KEY), "{err}");
    }

    #[test]
    fn the_settings_keep_no_credential_of_the_environment() {
        let s = settings(&[("AWS_SECRET_ACCESS_KEY", "do-not-print")]).unwrap();
        assert!(!format!("{s:?}").contains("do-not-print"));
    }

    #[test]
    fn a_bad_upstream_is_refused_with_the_key_and_the_value() {
        for bad in [
            "api-py:4613",
            "https://api-py:4613",
            "http://api-py",
            "http://api-py:4613/v1",
            "",
        ] {
            let err = ApiSettings::from_env(&Env::from_pairs([(PY_API_URL, bad)])).unwrap_err();
            let text = err.to_string();
            assert!(
                text.contains(PY_API_URL) && text.contains(bad),
                "{bad}: {text}"
            );
        }
    }

    #[test]
    fn a_zero_bound_is_refused_not_taken_as_unlimited() {
        for key in [
            CONCURRENCY_LIMIT,
            MAX_CONNECTIONS,
            KEEP_ALIVE_S,
            SHUTDOWN_GRACE_S,
            UPSTREAM_CONNECT_TIMEOUT_S,
            PHOTO_PATH_BLOCKING,
        ] {
            let err = settings(&[(key, "0")]).unwrap_err();
            assert!(err.to_string().contains(key), "{key}: {err}");
        }
    }

    #[test]
    fn a_value_that_does_not_parse_names_the_key() {
        let err = settings(&[(LISTEN, "everywhere")]).unwrap_err();
        assert!(err.to_string().contains(LISTEN), "{err}");
        let err = settings(&[(CONCURRENCY_LIMIT, "many")]).unwrap_err();
        assert!(err.to_string().contains(CONCURRENCY_LIMIT), "{err}");
        let err = settings(&[(INTERNAL_LISTEN, "inside")]).unwrap_err();
        assert!(err.to_string().contains(INTERNAL_LISTEN), "{err}");
    }
}

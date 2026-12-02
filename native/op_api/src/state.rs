//! What every handler of the front shares.

use std::error::Error;
use std::fmt;
use std::sync::Arc;

use op_media::exiftool::{ExifToolError, ExifToolPool, TracksSettings};
use op_storage::derived::Derived;
use op_storage::durable::{Backend, Durable, STORAGE_URL_KEY};
use op_storage::error::StorageError;
use op_storage::local::{LANDING_ROOT_KEY, LocalRoots};
use tokio::sync::Semaphore;

use crate::forward::Forwarder;
use crate::forward::trusted::TrustedFronts;
use crate::metrics::Metrics;
use crate::photo_path::land::LandState;
use crate::settings::{ApiSettings, SettingsError};
use crate::upload::PyCall;

/// Why the front could not be built. Each message names the setting to change.
#[derive(Debug)]
pub enum BuildError {
    /// The CORS origin pattern does not compile (a test rules this out).
    Cors(regex::Error),
    /// The durable store cannot be opened.
    Storage(StorageError),
    /// A local store whose landing folder is not inside it: keeping an upload would copy it.
    LandingOutsideStore {
        /// The store's directory.
        store: String,
        /// The landing root.
        landing: String,
    },
    /// The ExifTool processes did not start.
    ExifTool(ExifToolError),
    /// The client of the Python API cannot be built.
    PyCall(SettingsError),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cors(e) => write!(f, "the CORS origin pattern does not compile: {e}"),
            Self::Storage(e) => e.fmt(f),
            Self::LandingOutsideStore { store, landing } => write!(
                f,
                "{LANDING_ROOT_KEY} is {landing}, not {store}/landing: {STORAGE_URL_KEY} names a \
                 local store, and keeping an upload must be a link inside it, never a copy; set \
                 {LANDING_ROOT_KEY} to {store}/landing"
            ),
            Self::ExifTool(e) => write!(f, "exiftool did not start: {e}"),
            Self::PyCall(e) => e.fmt(f),
        }
    }
}

impl Error for BuildError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Cors(e) => Some(e),
            Self::Storage(e) => Some(e),
            Self::ExifTool(e) => Some(e),
            Self::PyCall(e) => Some(e),
            Self::LandingOutsideStore { .. } => None,
        }
    }
}

/// The state of the router, cheap to clone (every field is a shared handle). It holds no data a
/// request could change: the truth is the database, the stores and the file system, so several
/// processes behind a load balancer need nothing from each other.
#[derive(Clone)]
pub struct AppState {
    /// The registry served on the front's metrics path.
    pub metrics: Arc<Metrics>,
    /// Sends the requests Rust does not own to the Python API.
    pub forwarder: Forwarder,
    /// The peers whose forwarded address and scheme are believed.
    pub trusted: TrustedFronts,
    /// The landing and source folders.
    pub roots: Arc<LocalRoots>,
    /// The ExifTool processes of this front process.
    pub exiftool: Arc<ExifToolPool>,
    /// The ExifTool processes of the `tracks` call: their own, so a long embedded-track read never
    /// takes a capture process.
    pub tracks_pool: Arc<ExifToolPool>,
    /// The bound of a `tracks` read.
    pub tracks: TracksSettings,
    /// One permit per item of an internal call that may be in work at once.
    pub blocking: Arc<Semaphore>,
    /// The number of permits of [`AppState::blocking`].
    pub blocking_limit: usize,
    /// The durable store of originals.
    pub durable: Durable,
    /// The derived files of the same store, with this host's cache: the front only erases them.
    pub derived: Arc<Derived>,
    /// The upload's call to the Python API.
    pub py_call: PyCall,
    /// The fetch of object-store photos.
    pub land: LandState,
}

impl AppState {
    /// The state of a front for `settings`: an empty registry, a forwarder to the upstream, the
    /// durable store and the started ExifTool pool.
    ///
    /// # Errors
    ///
    /// [`BuildError::Storage`] when the store cannot be opened, [`BuildError::LandingOutsideStore`]
    /// for a local store with the landing root elsewhere, [`BuildError::ExifTool`] when a process
    /// does not start (a missing ExifTool fails here, not at the first photo), [`BuildError::PyCall`]
    /// when the client of the Python API cannot be built.
    pub async fn new(settings: &ApiSettings) -> Result<Self, BuildError> {
        let durable = Durable::from_settings(&settings.storage_env, &settings.roots)
            .map_err(BuildError::Storage)?;
        if let Some(store) = durable.local_root()
            && durable.backend() != Backend::LocalWithLanding
        {
            return Err(BuildError::LandingOutsideStore {
                store: store.display().to_string(),
                landing: settings.roots.landing.display().to_string(),
            });
        }
        let derived = Derived::from_settings(&settings.storage_env, durable.clone())
            .map_err(BuildError::Storage)?;
        let exiftool = ExifToolPool::start(settings.exiftool.clone())
            .await
            .map_err(BuildError::ExifTool)?;
        let tracks_pool = ExifToolPool::start(settings.tracks.pool.clone())
            .await
            .map_err(BuildError::ExifTool)?;
        let metrics = Arc::new(Metrics::new());
        let trusted = TrustedFronts::start(&settings.trusted_fronts).await;
        let forwarder = Forwarder::new(
            settings.upstream.clone(),
            settings.upstream_connect_timeout,
            Arc::clone(&metrics),
            trusted.clone(),
        );
        Ok(Self {
            metrics,
            forwarder,
            trusted,
            roots: Arc::new(settings.roots.clone()),
            exiftool: Arc::new(exiftool),
            tracks_pool: Arc::new(tracks_pool),
            tracks: settings.tracks.clone(),
            blocking: Arc::new(Semaphore::new(settings.photo_path_blocking)),
            blocking_limit: settings.photo_path_blocking,
            durable,
            derived: Arc::new(derived),
            py_call: PyCall::new(&settings.py_call).map_err(BuildError::PyCall)?,
            land: LandState::new(&settings.land),
        })
    }
}

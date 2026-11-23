//! The upload route of the front: a photo goes from the client's request to the landing folder
//! and then to Python's ingest flow (`INTERFACE.md` section 4.2). The receiver is
//! [`op_ingest::upload`]; this module resolves the project, hashes each photo ([`sink`]) and makes
//! the two calls to the Python API ([`python`]). [`mount`] returns the route.

pub mod python;
pub mod sink;
pub mod wire;

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::middleware::{self, Next};
use axum::response::Response;
use futures_util::future::BoxFuture;
use op_config::Env;
use op_ingest::settings::UploadSettings;
use op_ingest::upload::{Refusal, UploadState, core_router, router};
use op_storage::landing::Landing;
use reqwest::Url;

use crate::middleware::request_id;
use crate::settings::{PY_API_URL, SettingsError, UPSTREAM_CONNECT_TIMEOUT_S, seconds};
use crate::state::AppState;
use python::ProjectLookup;
use sink::UploadSink;

/// The slug of the built-in library the core routes' photos go to.
const CORE_SLUG: &str = "core";

/// Seconds the call that tells Python about an upload may take, answer included.
pub const COMMIT_TIMEOUT_S: &str = "OP_UPLOAD_COMMIT_TIMEOUT_S";

const DEFAULT_COMMIT_TIMEOUT_S: u64 = 600;
const DEFAULT_CONNECT_TIMEOUT_S: u64 = 5;

/// The settings of the call to the Python API that follows an upload.
#[derive(Debug, Clone, PartialEq)]
pub struct PyCallSettings {
    /// Where the Python API listens (`OP_PY_API_URL`).
    pub base: Url,
    /// Time to connect to it (`OP_API_UPSTREAM_CONNECT_TIMEOUT_S`, shared with the forwarder).
    pub connect_timeout: Duration,
    /// Time for one call, answer included (`OP_UPLOAD_COMMIT_TIMEOUT_S`).
    pub commit_timeout: Duration,
}

impl PyCallSettings {
    /// Read the settings.
    ///
    /// # Errors
    ///
    /// [`SettingsError`] naming the variable that is missing, is not a URL, or is zero or not a
    /// number.
    pub fn from_env(env: &Env) -> Result<Self, SettingsError> {
        let text: String = env.require(PY_API_URL)?;
        let base = Url::parse(&text).map_err(|e| SettingsError::Invalid {
            key: PY_API_URL,
            reason: format!("not a URL ({e})"),
        })?;
        Ok(Self {
            base,
            connect_timeout: seconds(env, UPSTREAM_CONNECT_TIMEOUT_S, DEFAULT_CONNECT_TIMEOUT_S)?,
            commit_timeout: seconds(env, COMMIT_TIMEOUT_S, DEFAULT_COMMIT_TIMEOUT_S)?,
        })
    }
}

/// The client of the call to the Python API, shared by every request.
#[derive(Debug, Clone)]
pub struct PyCall {
    client: reqwest::Client,
    base: Url,
}

impl PyCall {
    /// The client for `settings`: both timeouts set, no proxy (the Python API is inside the
    /// compose network). The workspace builds reqwest with `rustls-no-provider`, whose client
    /// builder panics until a process default exists, so the provider is installed first, as
    /// `op_storage` and `op_db` do.
    ///
    /// # Errors
    ///
    /// [`SettingsError`] naming `OP_PY_API_URL` when the client cannot be built.
    pub fn new(settings: &PyCallSettings) -> Result<Self, SettingsError> {
        op_config::install_tls_provider();
        let client = reqwest::Client::builder()
            .connect_timeout(settings.connect_timeout)
            .timeout(settings.commit_timeout)
            .no_proxy()
            .build()
            .map_err(|e| SettingsError::Invalid {
                key: PY_API_URL,
                reason: format!("the client of the Python API cannot be built: {e}"),
            })?;
        Ok(Self {
            client,
            base: settings.base.clone(),
        })
    }

    /// `base` with `segments` as its path, each percent-encoded.
    fn url(&self, segments: &[&str]) -> Url {
        let mut url = self.base.clone();
        if let Ok(mut path) = url.path_segments_mut() {
            path.clear().extend(segments);
        }
        url
    }
}

/// The upload route and what to await when the front stops.
pub struct UploadMount {
    /// The route. Its project layer is the outermost layer, so an unknown project is answered
    /// before any byte of the body is read.
    pub router: Router<AppState>,
    /// Waits for the cleanups of requests that were dropped ([`UploadState::wait_for_cleanup`]);
    /// await it after both listeners have drained.
    pub on_stop: BoxFuture<'static, ()>,
}

/// The upload route with the receiver's limits `upload`.
pub fn mount(state: &AppState, upload: &UploadSettings) -> UploadMount {
    let sink = Arc::new(UploadSink::new(
        Landing::new(&state.roots),
        state.py_call.clone(),
        Arc::clone(&state.metrics),
    ));
    let upload = UploadState::new(upload.clone(), Landing::new(&state.roots), sink);
    let stopping = Arc::clone(&upload);
    let core =
        core_router(Arc::clone(&upload))
            .with_state(())
            .layer(middleware::from_fn_with_state(
                state.py_call.clone(),
                resolve_core_project,
            ));
    let router = router(upload)
        .with_state(())
        .layer(middleware::from_fn_with_state(
            state.py_call.clone(),
            resolve_project,
        ))
        .merge(core);
    UploadMount {
        router,
        on_stop: Box::pin(async move { stopping.wait_for_cleanup().await }),
    }
}

/// Resolve the project of a core route: always the built-in library [`CORE_SLUG`].
async fn resolve_core_project(
    State(py): State<PyCall>,
    mut request: Request,
    next: Next,
) -> Response {
    match py.project_key(CORE_SLUG).await {
        Ok(project) => {
            request.extensions_mut().insert(project);
            next.run(request).await
        }
        Err(lookup) => lookup_refusal(lookup, request_id::of(&request).unwrap_or("-")),
    }
}

/// Resolve `{project}` to the project key and insert it as the extension the receiver reads. One
/// lookup per request, no cache.
async fn resolve_project(
    State(py): State<PyCall>,
    Path(slug): Path<String>,
    mut request: Request,
    next: Next,
) -> Response {
    match py.project_key(&slug).await {
        Ok(project) => {
            request.extensions_mut().insert(project);
            next.run(request).await
        }
        Err(lookup) => lookup_refusal(lookup, request_id::of(&request).unwrap_or("-")),
    }
}

fn lookup_refusal(lookup: ProjectLookup, request_id: &str) -> Response {
    match lookup {
        ProjectLookup::Refused {
            status,
            body,
            content_type,
        } => Refusal::Relayed {
            status,
            body,
            content_type,
        }
        .into_response(request_id),
        ProjectLookup::Unavailable { detail, code } => {
            Refusal::Unavailable { detail, code }.into_response(request_id)
        }
        ProjectLookup::Failed(why) => {
            tracing::error!(error = %why, "the project of an upload could not be resolved");
            Refusal::Internal.into_response(request_id)
        }
    }
}

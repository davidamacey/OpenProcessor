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
use axum::response::{IntoResponse, Response};
use http::header::CONTENT_TYPE;
use op_config::Env;
use op_ingest::settings::UploadSettings;
use op_ingest::upload::{Refusal, UploadState, router};
use op_storage::landing::Landing;
use reqwest::Url;

use crate::middleware::request_id;
use crate::settings::{PY_API_URL, SettingsError, UPSTREAM_CONNECT_TIMEOUT_S};
use crate::state::AppState;
use python::ProjectLookup;
use sink::UploadSink;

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
    /// The limits of the receiver. The state of the front has no other place for them.
    pub upload: UploadSettings,
}

impl PyCallSettings {
    /// Read the settings.
    ///
    /// # Errors
    ///
    /// [`SettingsError`] naming the variable that is missing, is not a URL, or is zero or not a
    /// number; or the upload limit that is refused.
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
            upload: UploadSettings::from_env(env)?,
        })
    }
}

fn seconds(env: &Env, key: &'static str, default: u64) -> Result<Duration, SettingsError> {
    match env.get(key, default)? {
        0 => Err(SettingsError::Invalid {
            key,
            reason: "must be at least 1".into(),
        }),
        n => Ok(Duration::from_secs(n)),
    }
}

/// The client of the call to the Python API, shared by every request.
#[derive(Debug, Clone)]
pub struct PyCall {
    client: Result<reqwest::Client, String>,
    base: Url,
    upload: UploadSettings,
}

impl PyCall {
    /// The client for `settings`: both timeouts set, no proxy (the Python API is inside the
    /// compose network). The workspace builds reqwest with `rustls-no-provider`, whose client
    /// builder panics until a process default exists, so the provider is installed first, as
    /// `op_storage` and `op_db` do. A client that cannot be built is kept as the error every
    /// call answers with, because the state of the front is made without a failure path for it.
    #[must_use]
    pub fn new(settings: &PyCallSettings) -> Self {
        op_config::install_tls_provider();
        let client = reqwest::Client::builder()
            .connect_timeout(settings.connect_timeout)
            .timeout(settings.commit_timeout)
            .no_proxy()
            .build()
            .map_err(|e| format!("the client of the Python API cannot be built: {e}"));
        Self {
            client,
            base: settings.base.clone(),
            upload: settings.upload.clone(),
        }
    }

    fn client(&self) -> Result<&reqwest::Client, String> {
        self.client.as_ref().map_err(Clone::clone)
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

/// The upload route. The project layer is the outermost layer of the route, so an unknown project
/// is answered before any byte of the body is read.
pub fn mount(state: &AppState) -> Router<AppState> {
    let sink = Arc::new(UploadSink::new(
        Landing::new(&state.roots),
        state.py_call.clone(),
        Arc::clone(&state.metrics),
    ));
    let upload = UploadState::new(
        state.py_call.upload.clone(),
        Landing::new(&state.roots),
        sink,
    );
    router(upload)
        .with_state(())
        .layer(middleware::from_fn_with_state(
            state.py_call.clone(),
            resolve_project,
        ))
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
        ProjectLookup::NotFound { body, content_type } => {
            let mut response = (http::StatusCode::NOT_FOUND, body).into_response();
            if let Some(content_type) = content_type {
                response.headers_mut().insert(CONTENT_TYPE, content_type);
            }
            response
        }
        ProjectLookup::Unavailable { detail, code } => {
            Refusal::Unavailable { detail, code }.into_response(request_id)
        }
        ProjectLookup::Failed(why) => {
            tracing::error!(error = %why, "the project of an upload could not be resolved");
            Refusal::Internal.into_response(request_id)
        }
    }
}

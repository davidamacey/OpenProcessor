//! Maintenance mode in the front: while a restore runs, refuse changes (`read_only`) or everything
//! but the health routes (`offline`), from one file every process reads.
//!
//! The file, its levels, the allow lists and the words are defined once, in Python
//! (`src/domain/maintenance.py`), and rendered into `contracts/json/maintenance_file.json`, which is
//! embedded here: this module holds no allow list and no sentence of its own. The 503 has the body
//! `{"detail": <message>, "error": "maintenance", "maintenance": <state>}` and `Retry-After`.
//!
//! The file is looked at once a second at most, by one request at a time on the blocking pool: a
//! `stat`, and a read only when the modification time, inode or size changed. A missing file in a
//! present folder is `off`; a missing folder (a broken mount), a file that does not parse or
//! validate, and any read error are `offline` with the contract's own "unreadable" state: the front
//! fails closed. The layer sits inside the CORS layer, so the 503 carries the CORS headers a browser
//! needs to read it, and a CORS preflight (`OPTIONS` with `Origin` and `Access-Control-Request-Method`)
//! is passed on, because a browser that is refused it never shows the person why.
//!
//! Pages: <https://docs.rs/axum/0.8.9/axum/middleware/index.html> (`from_fn_with_state`),
//! <https://www.rfc-editor.org/rfc/rfc9110#name-503-service-unavailable> (503 and `Retry-After`),
//! <https://laravel.com/docs/13.x/configuration#maintenance-mode> (the published pattern).

use std::fmt;
use std::io::ErrorKind;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State as Shared};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use http::header::{ACCESS_CONTROL_REQUEST_METHOD, ORIGIN, RETRY_AFTER};
use http::{HeaderValue, Method, StatusCode};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use op_config::Env;

use crate::errors::FrontAnswer;
use crate::settings::SettingsError;

/// The environment variable that names the file.
pub const FILE_KEY: &str = "OP_MAINTENANCE_FILE";

/// The file's path in the front's container: the state volume's `maintenance` folder, mounted
/// read-only.
pub const DEFAULT_FILE: &str = "/run/op-maintenance/state.json";

/// What the contract file says (`contracts/json/maintenance_file.json`), embedded at build time.
const CONTRACT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../contracts/json/maintenance_file.json"
));

/// How much a mode refuses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    /// Nothing is refused.
    #[default]
    Off,
    /// Reads are served; changes are refused.
    ReadOnly,
    /// Everything but the allowed routes is refused.
    Offline,
}

/// The state a person reads: the `state` of the file, and the body of the 503.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    /// How much is refused.
    #[serde(default)]
    pub level: Level,
    /// A short code of why.
    #[serde(default)]
    pub reason: Option<String>,
    /// The restore run that holds the mode.
    #[serde(default)]
    pub run_id: Option<String>,
    /// The step of the restore now running.
    #[serde(default)]
    pub step: u32,
    /// How many steps the restore has.
    #[serde(default)]
    pub steps_total: u32,
    /// Served title.
    #[serde(default)]
    pub label: String,
    /// Served sentence for the person who has to wait.
    #[serde(default)]
    pub message: String,
    /// When the mode was entered.
    #[serde(default)]
    pub since: Option<String>,
}

/// The restore's journal. The front only checks that it is well formed (every field present and of
/// its type, no unknown key): a file Python would call unreadable is unreadable here too. Only `step`
/// is read; the other fields are named with a leading underscore because the parse checks them and
/// nothing else uses them.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Journal {
    #[serde(rename = "run_id")]
    _run_id: String,
    #[serde(rename = "target_id")]
    _target_id: String,
    #[serde(rename = "stamp")]
    _stamp: String,
    step: u8,
    #[serde(rename = "restore_db")]
    _restore_db: String,
    #[serde(rename = "before_db")]
    _before_db: String,
    #[serde(rename = "updated_at")]
    _updated_at: String,
    #[serde(default, rename = "error")]
    _error: Option<String>,
    /// Each job the drain paused: its id and its project's.
    #[serde(default, rename = "paused_jobs")]
    _paused_jobs: Vec<(String, Option<String>)>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileDocument {
    #[serde(default)]
    state: State,
    #[serde(default)]
    journal: Option<Journal>,
}

/// Read a file as Python's `MaintenanceFile` does: JSON objects only (serde would also take a list
/// for a struct), no unknown keys, a journal step no later than the last.
fn parse(bytes: &[u8], last_step: u8) -> Result<FileDocument, String> {
    let value: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let objects = value.is_object()
        && value.get("state").is_none_or(serde_json::Value::is_object)
        && value
            .get("journal")
            .is_none_or(|j| j.is_object() || j.is_null());
    if !objects {
        return Err("the file, its state and its journal must be JSON objects".into());
    }
    let document: FileDocument = serde_json::from_value(value).map_err(|e| e.to_string())?;
    if document
        .journal
        .as_ref()
        .is_some_and(|j| j.step > last_step)
    {
        return Err("the journal's step is past the last step".into());
    }
    Ok(document)
}

#[derive(Debug, Clone, Deserialize)]
struct Refusal {
    status: u16,
    error: String,
    retry_after_s: u32,
}

#[derive(Debug, Clone, Deserialize)]
struct ReadOnly {
    allowed_methods: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct Allowed {
    path: String,
    methods: Vec<String>,
    below: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct Offline {
    allowed: Vec<Allowed>,
}

/// The rules and the words, read from the contract file.
#[derive(Debug, Clone, Deserialize)]
pub struct Policy {
    refusal: Refusal,
    reread_s: f64,
    read_only: ReadOnly,
    offline: Offline,
    unreadable: State,
    journal_last_step: u8,
}

/// The contract file cannot be read as a [`Policy`]: a build defect a test rules out.
#[derive(Debug)]
pub struct PolicyError(String);

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "contracts/json/maintenance_file.json: {}", self.0)
    }
}

impl std::error::Error for PolicyError {}

impl Policy {
    /// The policy of the contract file this build embeds.
    ///
    /// # Errors
    ///
    /// [`PolicyError`] when the embedded file is not what this module reads.
    pub fn embedded() -> Result<Self, PolicyError> {
        Self::parse(CONTRACT)
    }

    fn parse(text: &str) -> Result<Self, PolicyError> {
        let policy: Self = serde_json::from_str(text).map_err(|e| PolicyError(e.to_string()))?;
        if StatusCode::from_u16(policy.refusal.status).is_err() {
            return Err(PolicyError("refusal.status is not an HTTP status".into()));
        }
        if !(policy.reread_s.is_finite() && policy.reread_s > 0.0) {
            return Err(PolicyError("reread_s must be above zero".into()));
        }
        Ok(policy)
    }

    /// Whether a request is refused at `level`.
    #[must_use]
    pub fn refuses(&self, level: Level, method: &Method, path: &str, preflight: bool) -> bool {
        if level == Level::Off || preflight {
            return false;
        }
        let name = method.as_str();
        if level == Level::ReadOnly {
            return !self.read_only.allowed_methods.iter().any(|m| m == name);
        }
        !self.offline.allowed.iter().any(|rule| {
            let on_path = path == rule.path
                || (rule.below
                    && path
                        .strip_prefix(rule.path.as_str())
                        .is_some_and(|rest| rest.starts_with('/')));
            on_path && rule.methods.iter().any(|m| m == name)
        })
    }

    fn reread(&self) -> Duration {
        Duration::from_secs_f64(self.reread_s)
    }
}

/// What a file says, once read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// The state requests are judged by.
    pub state: State,
    /// Whether the file could not be read (and `state` is the contract's "unreadable" state).
    pub unreadable: bool,
}

/// The file's identity: when any of these changes it is read again.
type Signature = (i64, i64, u64, u64);

#[derive(Debug, Clone)]
struct Seen {
    checked: Instant,
    signature: Option<Signature>,
    verdict: Arc<Verdict>,
}

type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

/// The front's view of the maintenance file.
pub struct Gate {
    path: PathBuf,
    policy: Policy,
    clock: Clock,
    seen: Mutex<Option<Seen>>,
}

impl fmt::Debug for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gate")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

/// The file's path and the rules, as [`crate::settings::ApiSettings`] holds them.
#[derive(Debug, Clone)]
pub struct MaintenanceSettings {
    /// Where the file is.
    pub file: PathBuf,
    /// The rules and the words.
    pub policy: Policy,
}

impl MaintenanceSettings {
    /// The file's path from `OP_MAINTENANCE_FILE` ([`DEFAULT_FILE`] when unset) and the embedded rules.
    ///
    /// # Errors
    ///
    /// [`SettingsError::Env`] when the variable is set to something that is not text,
    /// [`SettingsError::Invalid`] when the path is empty or the embedded contract is unusable.
    pub fn from_env(env: &Env) -> Result<Self, SettingsError> {
        let file: String = env.get(FILE_KEY, DEFAULT_FILE.to_owned())?;
        if file.trim().is_empty() {
            return Err(SettingsError::Invalid {
                key: FILE_KEY,
                reason: "must be the path of the maintenance file".into(),
            });
        }
        let policy = Policy::embedded().map_err(|e| SettingsError::Invalid {
            key: FILE_KEY,
            reason: e.to_string(),
        })?;
        Ok(Self {
            file: PathBuf::from(file),
            policy,
        })
    }
}

impl Gate {
    /// A gate on `file` with `policy`, judged by the system clock.
    #[must_use]
    pub fn new(settings: &MaintenanceSettings) -> Arc<Self> {
        Self::with_clock(settings, Arc::new(Instant::now))
    }

    /// A gate whose clock the caller moves, for tests.
    #[must_use]
    pub fn with_clock(settings: &MaintenanceSettings, clock: Clock) -> Arc<Self> {
        Arc::new(Self {
            path: settings.file.clone(),
            policy: settings.policy.clone(),
            clock,
            seen: Mutex::new(None),
        })
    }

    /// The state as it was last read, at most the contract's `reread_s` old.
    pub async fn verdict(&self) -> Arc<Verdict> {
        let mut seen = self.seen.lock().await;
        let now = (self.clock)();
        if let Some(last) = seen.as_ref()
            && now >= last.checked
            && now.duration_since(last.checked) < self.policy.reread()
        {
            return Arc::clone(&last.verdict);
        }
        let path = self.path.clone();
        let policy = self.policy.clone();
        let before = seen.clone();
        let looked = tokio::task::spawn_blocking(move || look(&path, &policy, before.as_ref()))
            .await
            .unwrap_or_else(|e| {
                tracing::error!(error = %e, "the maintenance file check did not finish");
                (None, Verdict::closed(&self.policy.unreadable))
            });
        let (signature, verdict) = looked;
        let verdict = Arc::new(verdict);
        if verdict.unreadable && seen.as_ref().is_none_or(|s| !s.verdict.unreadable) {
            tracing::error!(path = %self.path.display(), "the maintenance file cannot be read; refusing requests");
        }
        *seen = Some(Seen {
            checked: now,
            signature,
            verdict: Arc::clone(&verdict),
        });
        verdict
    }

    /// The 503 for a refused request.
    fn refusal(&self, state: &State) -> Response {
        let body = serde_json::json!({
            "detail": state.message,
            "error": self.policy.refusal.error,
            "maintenance": state,
        });
        let status = StatusCode::from_u16(self.policy.refusal.status)
            .unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
        let mut response = (status, axum::Json(body)).into_response();
        response.extensions_mut().insert(FrontAnswer);
        response.headers_mut().insert(
            RETRY_AFTER,
            HeaderValue::from(self.policy.refusal.retry_after_s),
        );
        response
    }
}

impl Verdict {
    fn closed(unreadable: &State) -> Self {
        Self {
            state: unreadable.clone(),
            unreadable: true,
        }
    }

    fn off() -> Self {
        Self {
            state: State::default(),
            unreadable: false,
        }
    }

    fn from_document(document: FileDocument) -> Self {
        Self {
            state: document.state,
            unreadable: false,
        }
    }
}

fn signature(meta: &std::fs::Metadata) -> Signature {
    (meta.mtime(), meta.mtime_nsec(), meta.ino(), meta.size())
}

/// One look at the file: `stat`, and a read when its signature is not the one last seen.
fn look(path: &Path, policy: &Policy, before: Option<&Seen>) -> (Option<Signature>, Verdict) {
    let closed = |why: &dyn fmt::Display| {
        tracing::debug!(path = %path.display(), %why, "maintenance file unreadable");
        (None, Verdict::closed(&policy.unreadable))
    };
    let meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return if path.parent().is_some_and(Path::is_dir) {
                (None, Verdict::off())
            } else {
                closed(&"its folder is missing")
            };
        }
        Err(e) => return closed(&e),
    };
    let sig = signature(&meta);
    if let Some(last) = before
        && last.signature == Some(sig)
    {
        return (Some(sig), (*last.verdict).clone());
    }
    match std::fs::read(path) {
        Ok(bytes) => match parse(&bytes, policy.journal_last_step) {
            Ok(document) => (Some(sig), Verdict::from_document(document)),
            Err(why) => closed(&why),
        },
        Err(e) => closed(&e),
    }
}

/// A CORS preflight, as [`crate::cors`] and Starlette define it.
fn is_preflight(request: &Request) -> bool {
    request.method() == Method::OPTIONS
        && request.headers().contains_key(ORIGIN)
        && request
            .headers()
            .contains_key(ACCESS_CONTROL_REQUEST_METHOD)
}

async fn gate(Shared(gate): Shared<Arc<Gate>>, request: Request<Body>, next: Next) -> Response {
    let verdict = gate.verdict().await;
    if gate.policy.refuses(
        verdict.state.level,
        request.method(),
        request.uri().path(),
        is_preflight(&request),
    ) {
        return gate.refusal(&verdict.state);
    }
    next.run(request).await
}

/// Put the gate around every route of `router` (the layer must be inside the CORS layer: apply it
/// before [`super::common`]).
pub fn apply(router: Router, gate_state: &Arc<Gate>) -> Router {
    router.layer(axum::middleware::from_fn_with_state(
        Arc::clone(gate_state),
        gate,
    ))
}

#[cfg(test)]
mod journal_tests {
    use super::parse;

    fn file(journal: &str) -> Vec<u8> {
        format!(r#"{{"journal": {journal}}}"#).into_bytes()
    }

    const FULL: &str = r#"{"run_id":"r","target_id":"t","stamp":"s","step":3,"restore_db":"a","before_db":"b","updated_at":"u"}"#;

    #[test]
    fn a_well_formed_journal_is_accepted() {
        assert!(parse(&file(FULL), 5).is_ok());
    }

    #[test]
    fn the_jobs_the_drain_paused_are_accepted() {
        let paused = FULL.replace('}', r#","paused_jobs":[["j","p"],["k",null]]}"#);
        assert!(parse(&file(&paused), 5).is_ok());
        let wrong = FULL.replace('}', r#","paused_jobs":["j"]}"#);
        assert!(parse(&file(&wrong), 5).is_err());
    }

    #[test]
    fn a_journal_step_past_the_last_is_refused() {
        assert!(parse(&file(FULL), 2).is_err());
    }

    #[test]
    fn a_journal_missing_a_field_or_with_a_wrong_type_or_extra_key_is_refused() {
        let missing = FULL.replace(r#""stamp":"s","#, "");
        let wrong = FULL.replace(r#""run_id":"r""#, r#""run_id":7"#);
        let extra = FULL.replace('}', r#","surprise":1}"#);
        for bad in [missing, wrong, extra] {
            assert!(parse(&file(&bad), 5).is_err(), "{bad}");
        }
    }
}

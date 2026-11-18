//! `POST /internal/photo-path/v1/forget_originals` (`INTERFACE.md` section 3.6): remove kept
//! originals from the durable store.
//!
//! Two forms, exactly one per call: `keys` (each the key of an original of `project_key`) or
//! `all` (every original of the project, for the project delete). The call only deletes; whether
//! a key may go is the caller's decision (`op_storage::erase`). Both forms are idempotent.

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use futures_util::{StreamExt, TryStreamExt, stream};
use http::StatusCode;
use op_local_file::check_original;
use op_storage::erase;
use op_storage::error::StorageError;
use op_storage::keys::{ProjectId, StorageKey};
use serde::{Deserialize, Serialize};

use crate::errors::{ApiError, Loc, ValidationIssue};
use crate::metrics::CallOutcome;
use crate::photo_path::items::MAX_ITEMS;
use crate::state::AppState;

const CALL: &str = "forget_originals";

/// The route of the call, merged into [`crate::photo_path::router`].
pub fn route() -> Router<AppState> {
    Router::new().route(
        "/internal/photo-path/v1/forget_originals",
        post(forget_originals),
    )
}

/// The body of the call. Both `keys` and `all` are optional here so that a body with both, or
/// with neither, is a 422 of its own and not a parse failure.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ForgetRequest {
    project_key: i64,
    keys: Option<Vec<String>>,
    all: Option<bool>,
}

/// The answer: how many objects went.
#[derive(Debug, Serialize)]
struct Deleted {
    deleted: u64,
}

/// What a valid request asks for.
enum Form {
    Keys(Vec<StorageKey>),
    All,
}

async fn forget_originals(
    State(state): State<AppState>,
    Json(request): Json<ForgetRequest>,
) -> Result<Json<Deleted>, ApiError> {
    let project = ProjectId(request.project_key);
    let form = match parse(&request) {
        Ok(form) => form,
        Err(error) => {
            state.metrics.photo_path_call(CALL, CallOutcome::Rejected);
            return Err(error);
        }
    };
    match remove(&state, project, form).await {
        Ok(deleted) => {
            state.metrics.photo_path_call(CALL, CallOutcome::Ok);
            Ok(Json(Deleted { deleted }))
        }
        Err(e) => {
            state
                .metrics
                .photo_path_call(CALL, CallOutcome::Unavailable);
            Err(ApiError::coded(
                StatusCode::SERVICE_UNAVAILABLE,
                "store_failed",
                format!("the store could not remove the originals, repeat the call: {e}"),
            )
            .with_retry_after(1))
        }
    }
}

fn issue(loc: Vec<Loc>, msg: String, kind: &str) -> ApiError {
    ApiError::validation(&[ValidationIssue {
        loc,
        msg,
        kind: kind.into(),
    }])
}

fn body_field(name: &str) -> Vec<Loc> {
    vec![Loc::Field("body".into()), Loc::Field(name.into())]
}

/// Check the form and every key; the first fault refuses the whole call.
fn parse(request: &ForgetRequest) -> Result<Form, ApiError> {
    match (&request.keys, request.all) {
        (Some(_), Some(_)) => Err(issue(
            body_field("all"),
            "send either keys or all, not both".into(),
            "value_error",
        )),
        (None, Some(true)) => Ok(Form::All),
        (None, _) => Err(issue(
            body_field("keys"),
            "send keys, or all: true".into(),
            "missing",
        )),
        (Some(keys), None) => parse_keys(request.project_key, keys).map(Form::Keys),
    }
}

fn parse_keys(project: i64, keys: &[String]) -> Result<Vec<StorageKey>, ApiError> {
    if keys.len() > MAX_ITEMS {
        return Err(issue(
            body_field("keys"),
            format!("at most {MAX_ITEMS} keys per call, got {}", keys.len()),
            "too_long",
        ));
    }
    keys.iter()
        .enumerate()
        .map(|(index, raw)| {
            let at = || {
                let mut loc = body_field("keys");
                loc.push(Loc::Index(index));
                loc
            };
            match check_original(raw) {
                Ok(owner) if owner == project => {
                    StorageKey::parse(raw).map_err(|e| issue(at(), e.to_string(), "value_error"))
                }
                Ok(owner) => Err(issue(
                    at(),
                    format!("{raw} belongs to project {owner}, not {project}"),
                    "value_error",
                )),
                Err(e) => Err(issue(at(), e.to_string(), "value_error")),
            }
        })
        .collect()
}

async fn remove(state: &AppState, project: ProjectId, form: Form) -> Result<u64, StorageError> {
    match form {
        Form::All => {
            erase::delete_prefix(&state.durable, &StorageKey::originals_prefix(project)).await
        }
        Form::Keys(keys) => {
            let count = keys.len() as u64;
            stream::iter(keys)
                .map(|key| async move { erase::delete(&state.durable, &key).await })
                .buffer_unordered(state.blocking_limit)
                .try_collect::<Vec<()>>()
                .await?;
            Ok(count)
        }
    }
}

//! `POST /internal/photo-path/v1/originals_present`: which kept originals of a project are still in
//! the durable store.
//!
//! The Python side records a photo row only while the original it kept exists; the store may be a
//! local folder or an object store, so the check goes through the store the front holds (one
//! `head` per key, [`object_store::ObjectStoreExt::head`]) instead of a file test on a path
//! Python may not have. The answer is one entry per key, in input order: `present` is `false`
//! for a key the store does not hold, an error entry for a key that is not an original of
//! `project_key` or a store that failed to answer.

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use object_store::ObjectStoreExt;
use op_local_file::check_original;
use op_storage::keys::{ProjectId, StorageKey};
use serde::{Deserialize, Serialize};

use crate::errors::ApiError;
use crate::photo_path::items::{Call, run_items};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults};
use crate::state::AppState;

/// The route of the call, merged into [`crate::photo_path::router`].
pub fn route() -> Router<AppState> {
    Router::new().route("/internal/photo-path/v1/originals_present", post(present))
}

/// The body of the call: the project and the original keys to look up.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PresentRequest {
    project_key: i64,
    keys: Vec<String>,
}

/// One looked-up key.
#[derive(Debug, Serialize)]
struct Presence {
    key: String,
    present: bool,
}

async fn present(
    State(state): State<AppState>,
    Json(request): Json<PresentRequest>,
) -> Result<Json<ItemResults>, ApiError> {
    let project = ProjectId(request.project_key);
    run_items(
        &state,
        Call::new("originals_present"),
        &request.keys,
        |key| look_up(&state, project, key),
    )
    .await
}

async fn look_up(
    state: &AppState,
    project: ProjectId,
    key: StorageKey,
) -> Result<Presence, ItemError> {
    match check_original(key.as_str()) {
        Ok(owner) if owner == project.0 => {}
        Ok(owner) => {
            return Err(ItemError::new(
                ErrorKind::NotAllowed,
                format!("{key} belongs to project {owner}, not {project}"),
            ));
        }
        Err(e) => return Err(e.into()),
    }
    match state.durable.store().head(key.as_path()).await {
        Ok(_) => Ok(Presence {
            key: key.to_string(),
            present: true,
        }),
        Err(object_store::Error::NotFound { .. }) => Ok(Presence {
            key: key.to_string(),
            present: false,
        }),
        Err(e) => Err(ItemError::new(
            ErrorKind::Failed,
            format!("head of {key}: {e}"),
        )),
    }
}

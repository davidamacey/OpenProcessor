//! `POST /internal/photo-path/v1/forget_derived` (`INTERFACE.md` section 3.5): erase derived
//! files from the durable store.
//!
//! Four forms, exactly one per call: `image_ids` (every crop and thumbnail of those photos),
//! `names` (named crop files), `paths` (files relative to the project's derived folder) or `all`
//! (the whole derived folder of the project, for the project delete). The call only deletes and
//! every form is idempotent. Prefix forms need `delete_prefix`; a file key needs `delete_file`,
//! because listing a file key as a folder finds nothing.

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use futures_util::{StreamExt, TryStreamExt, stream};
use http::StatusCode;
use op_storage::error::StorageError;
use op_storage::keys::{DerivedKind, ImageId, ProjectId, StorageKey};
use serde::{Deserialize, Serialize};

use crate::errors::{ApiError, Loc, ValidationIssue};
use crate::metrics::CallOutcome;
use crate::photo_path::items::MAX_ITEMS;
use crate::state::AppState;

const CALL: &str = "forget_derived";
/// The kinds of file a photo has: its folders are erased with the photo.
const PHOTO_KINDS: [DerivedKind; 2] = [DerivedKind::Crops, DerivedKind::Thumbs];

/// The route of the call, merged into [`crate::photo_path::router`].
pub fn route() -> Router<AppState> {
    Router::new().route(
        "/internal/photo-path/v1/forget_derived",
        post(forget_derived),
    )
}

/// The body of the call. Every form is optional here so that a body with two, or with none, is a
/// 422 of its own and not a parse failure.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ForgetRequest {
    project_key: i64,
    image_ids: Option<Vec<String>>,
    names: Option<Vec<NamedCrops>>,
    paths: Option<Vec<String>>,
    all: Option<bool>,
}

/// The crop files of one photo.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedCrops {
    image_id: String,
    names: Vec<String>,
}

/// The answer: how many objects went.
#[derive(Debug, Serialize)]
struct Deleted {
    deleted: u64,
}

/// What a valid request asks for.
enum Form {
    Photos(Vec<ImageId>),
    Files(Vec<StorageKey>),
    All,
}

async fn forget_derived(
    State(state): State<AppState>,
    Json(request): Json<ForgetRequest>,
) -> Result<Json<Deleted>, ApiError> {
    let project = ProjectId(request.project_key);
    let form = match parse(&request, project) {
        Ok(form) => form,
        Err(error) => {
            state.metrics.photo_path_call(CALL, CallOutcome::Rejected);
            return Err(error);
        }
    };
    let outcome = remove(&state, project, form).await;
    state.metrics.photo_path_call(
        CALL,
        if outcome.is_ok() {
            CallOutcome::Ok
        } else {
            CallOutcome::ItemErrors
        },
    );
    outcome
        .map(|deleted| Json(Deleted { deleted }))
        .map_err(|e| {
            ApiError::coded(
                StatusCode::SERVICE_UNAVAILABLE,
                "store_failed",
                format!("the store could not erase the derived files, repeat the call: {e}"),
            )
            .with_retry_after(1)
        })
}

/// A 422 for one field of the body.
fn refuse(field: &str, msg: String, kind: &str) -> ApiError {
    refuse_at(body_field(field), msg, kind)
}

fn refuse_at(loc: Vec<Loc>, msg: String, kind: &str) -> ApiError {
    ApiError::validation(&[ValidationIssue {
        loc,
        msg,
        kind: kind.to_owned(),
    }])
}

fn body_field(name: &str) -> Vec<Loc> {
    ["body", name]
        .iter()
        .map(|part| Loc::Field((*part).to_owned()))
        .collect()
}

fn at(name: &str, index: usize) -> Vec<Loc> {
    let mut loc = body_field(name);
    loc.push(Loc::Index(index));
    loc
}

/// Check the form and every item; the first fault refuses the whole call.
fn parse(request: &ForgetRequest, project: ProjectId) -> Result<Form, ApiError> {
    let given = [
        ("image_ids", request.image_ids.is_some()),
        ("names", request.names.is_some()),
        ("paths", request.paths.is_some()),
        ("all", request.all.is_some()),
    ];
    let present: Vec<&str> = given.iter().filter(|g| g.1).map(|g| g.0).collect();
    match (present.as_slice(), request) {
        ([], _) => Err(refuse(
            "image_ids",
            "send image_ids, names, paths or all: true".into(),
            "missing",
        )),
        ([_, second, ..], _) => Err(refuse(
            second,
            "send exactly one of image_ids, names, paths or all".into(),
            "value_error",
        )),
        (
            ["all"],
            ForgetRequest {
                all: Some(true), ..
            },
        ) => Ok(Form::All),
        (["all"], _) => Err(refuse("all", "all must be true".into(), "value_error")),
        (
            ["image_ids"],
            ForgetRequest {
                image_ids: Some(ids),
                ..
            },
        ) => parse_image_ids(ids).map(Form::Photos),
        (
            ["names"],
            ForgetRequest {
                names: Some(names), ..
            },
        ) => parse_names(project, names).map(Form::Files),
        (
            _,
            ForgetRequest {
                paths: Some(paths), ..
            },
        ) => parse_paths(project, paths).map(Form::Files),
        _ => Err(refuse(
            "image_ids",
            "send image_ids, names, paths or all: true".into(),
            "missing",
        )),
    }
}

fn too_many(name: &str, count: usize) -> ApiError {
    refuse(
        name,
        format!("at most {MAX_ITEMS} {name} per call, got {count}"),
        "too_long",
    )
}

fn parse_image_ids(ids: &[String]) -> Result<Vec<ImageId>, ApiError> {
    if ids.len() > MAX_ITEMS {
        return Err(too_many("image_ids", ids.len()));
    }
    ids.iter()
        .enumerate()
        .map(|(i, raw)| {
            ImageId::parse(raw)
                .map_err(|e| refuse_at(at("image_ids", i), e.to_string(), "value_error"))
        })
        .collect()
}

/// A crop file name: `<16 hex>_<1 to 8 hex>.jpg`.
fn is_crop_name(name: &str) -> bool {
    let hex = |s: &str| s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    name.strip_suffix(".jpg")
        .and_then(|stem| stem.split_once('_'))
        .is_some_and(|(box_id, n)| {
            box_id.len() == 16 && hex(box_id) && (1..=8).contains(&n.len()) && hex(n)
        })
}

fn parse_names(project: ProjectId, groups: &[NamedCrops]) -> Result<Vec<StorageKey>, ApiError> {
    let total: usize = groups.iter().map(|g| g.names.len()).sum();
    if total > MAX_ITEMS {
        return Err(too_many("names", total));
    }
    let mut keys = Vec::with_capacity(total);
    for (i, group) in groups.iter().enumerate() {
        let image = ImageId::parse(&group.image_id).map_err(|e| {
            let mut loc = at("names", i);
            loc.push(Loc::Field("image_id".into()));
            refuse_at(loc, e.to_string(), "value_error")
        })?;
        for name in &group.names {
            let bad = |msg: String| {
                let mut loc = at("names", i);
                loc.push(Loc::Field("names".into()));
                refuse_at(loc, msg, "value_error")
            };
            if !is_crop_name(name) {
                return Err(bad(format!(
                    "{name} is not a crop file name (<16 hex>_<1 to 8 hex>.jpg)"
                )));
            }
            keys.push(
                StorageKey::derived(project, DerivedKind::Crops, &image, name)
                    .map_err(|e| bad(e.to_string()))?,
            );
        }
    }
    Ok(keys)
}

fn parse_paths(project: ProjectId, paths: &[String]) -> Result<Vec<StorageKey>, ApiError> {
    if paths.len() > MAX_ITEMS {
        return Err(too_many("paths", paths.len()));
    }
    paths
        .iter()
        .enumerate()
        .map(|(i, raw)| {
            let bad = |msg: String| refuse_at(at("paths", i), msg, "value_error");
            let clean = !raw.starts_with('/')
                && !raw.contains('\\')
                && raw.split('/').all(|s| !s.is_empty() && s != "..");
            if !clean {
                return Err(bad(format!(
                    "{raw} must be a relative path with no empty segment, .. or backslash"
                )));
            }
            StorageKey::parse(&format!("projects/{project}/derived/{raw}"))
                .map_err(|e| bad(e.to_string()))
        })
        .collect()
}

async fn remove(state: &AppState, project: ProjectId, form: Form) -> Result<u64, StorageError> {
    let derived = &state.derived;
    match form {
        Form::All => {
            let prefix = StorageKey::parse(&format!("projects/{project}/derived"))
                .map_err(StorageError::Key)?;
            derived.delete_prefix(&prefix).await
        }
        Form::Photos(images) => {
            let prefixes: Vec<StorageKey> = images
                .iter()
                .flat_map(|image| {
                    PHOTO_KINDS
                        .iter()
                        .map(move |kind| StorageKey::derived_prefix(project, *kind, image))
                })
                .collect();
            let counts: Vec<u64> = stream::iter(prefixes)
                .map(|prefix| async move { derived.delete_prefix(&prefix).await })
                .buffer_unordered(state.blocking_limit)
                .try_collect()
                .await?;
            Ok(counts.iter().sum())
        }
        Form::Files(keys) => {
            let count = keys.len() as u64;
            stream::iter(keys)
                .map(|key| async move { derived.delete_file(&key).await })
                .buffer_unordered(state.blocking_limit)
                .try_collect::<Vec<()>>()
                .await?;
            Ok(count)
        }
    }
}

//! The core dialect of the receiver: `POST /ingest` and `POST /ingest/batch` (and their `/v1`
//! twins), the inference API's stored routes. The bytes take the same path as every upload; only
//! the form (the file field `image` of the single route, the client's ids, the `enable_*`
//! switches) and the answer (`IngestResponse`, `BatchIngestResponse`) differ. The switches travel
//! to Python as [`CoreOptions`]; the answer is built here from Python's per-photo results
//! ([`CoreBatch`]).

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::refusal::Refusal;
use super::wire::IngestImageResponse;

/// The curation form's field of per-file task sets: a JSON object from a file's send index to
/// what that file narrows ([`parse_stages_by_file`](super::form::parse_stages_by_file)). The core
/// dialects do not take it.
pub const STAGES_BY_FILE: &str = "stages_by_file";

/// The most images one `/ingest/batch` request takes.
pub const MAX_BATCH_IMAGES: usize = 64;

/// Which form a route takes and which answer it gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// `POST /curation/projects/{project}/ingest/upload`.
    Curation,
    /// `POST /ingest`: one file in the field `image`.
    CoreSingle,
    /// `POST /ingest/batch`: files in the field `images`.
    CoreBatch,
}

const SWITCHES: [&str; 6] = [
    "skip_duplicates",
    "detect_near_duplicates",
    "enable_ocr",
    "enable_detection",
    "enable_faces",
    "enable_clip",
];
const SINGLE_FIELDS: [&str; 9] = [
    "image_id",
    "image_path",
    "metadata",
    SWITCHES[0],
    SWITCHES[1],
    SWITCHES[2],
    SWITCHES[3],
    SWITCHES[4],
    SWITCHES[5],
];
const BATCH_FIELDS: [&str; 9] = [
    "image_ids",
    "image_paths",
    "defer_heavy_ops",
    SWITCHES[0],
    SWITCHES[1],
    SWITCHES[2],
    SWITCHES[3],
    SWITCHES[4],
    SWITCHES[5],
];

impl Dialect {
    /// The name of the file field.
    #[must_use]
    pub fn file_field(self) -> &'static str {
        match self {
            Self::CoreSingle => "image",
            Self::Curation | Self::CoreBatch => "images",
        }
    }

    /// The text fields of the form, in the order FastAPI validates them.
    #[must_use]
    pub fn text_fields(self) -> &'static [&'static str] {
        match self {
            Self::Curation => &["image_paths", "source", "run_id", "stages", STAGES_BY_FILE],
            Self::CoreSingle => &SINGLE_FIELDS,
            Self::CoreBatch => &BATCH_FIELDS,
        }
    }

    /// Whether the route is one of the core routes.
    #[must_use]
    pub fn is_core(self) -> bool {
        self != Self::Curation
    }
}

/// What the core form carries besides the photos, as `options` of the `uploaded` call
/// (`src/schemas/curation/internal_ingest.py`, `CoreOptions`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CoreOptions {
    /// One entry per image of the form: the client's id, or none.
    pub image_ids: Vec<Option<String>>,
    /// One entry per image of the form: the client's path, or none.
    pub image_paths: Vec<Option<String>>,
    /// The `metadata` field of the single route.
    pub metadata: Option<String>,
    /// `skip_duplicates`.
    pub skip_duplicates: bool,
    /// `detect_near_duplicates`; `None` when the form did not carry it (the library's own choice
    /// decides), so an explicit `true` can be told from an absent field.
    pub detect_near_duplicates: Option<bool>,
    /// `enable_ocr`; `None` when absent.
    pub enable_ocr: Option<bool>,
    /// `enable_detection`; `None` when absent.
    pub enable_detection: Option<bool>,
    /// `enable_faces`; `None` when absent.
    pub enable_faces: Option<bool>,
    /// `enable_clip`; `None` when absent.
    pub enable_clip: Option<bool>,
    /// `defer_heavy_ops` (batch route).
    pub defer_heavy_ops: bool,
}

/// The text fields of a core form seen so far; a repeated field replaces the earlier one.
#[derive(Debug, Default)]
pub(super) struct CoreForm {
    values: Map<String, Value>,
}

impl CoreForm {
    pub(super) fn set(&mut self, name: &str, text: String) {
        self.values.insert(name.to_string(), Value::String(text));
    }

    fn text(&self, name: &str) -> Option<&str> {
        self.values.get(name).and_then(Value::as_str)
    }

    /// A boolean field as FastAPI reads it; `None` when the form did not carry the field.
    fn stated_flag(&self, name: &str) -> Result<Option<bool>, Refusal> {
        let Some(text) = self.text(name) else {
            return Ok(None);
        };
        match text.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "t" | "true" | "y" | "yes" => Ok(Some(true)),
            "0" | "off" | "f" | "false" | "n" | "no" => Ok(Some(false)),
            _ => Err(Refusal::Validation(vec![json!({
                "type": "bool_parsing",
                "loc": ["body", name],
                "msg": "Input should be a valid boolean, unable to interpret input",
                "input": text,
            })])),
        }
    }

    /// A boolean field with its default for an absent one.
    fn flag(&self, name: &str, default: bool) -> Result<bool, Refusal> {
        Ok(self.stated_flag(name)?.unwrap_or(default))
    }

    /// A JSON array of strings or nulls, one entry per image (`_json_list` of the Python route).
    fn list(&self, name: &str, images: usize) -> Result<Vec<Option<String>>, Refusal> {
        let Some(raw) = self.text(name).filter(|t| !t.is_empty()) else {
            return Ok(vec![None; images]);
        };
        let parsed: Value = serde_json::from_str(raw)
            .map_err(|e| Refusal::Malformed(format!("Invalid {name} JSON: {e}")))?;
        let Value::Array(items) = parsed else {
            return Err(Refusal::Malformed(format!("{name} must be a JSON array")));
        };
        if items.len() != images {
            return Err(Refusal::Malformed(format!(
                "{name} length ({}) must match images length ({images})",
                items.len()
            )));
        }
        Ok(items
            .into_iter()
            .map(|item| match item {
                Value::String(s) if !s.is_empty() => Some(s),
                _ => None,
            })
            .collect())
    }

    /// The options of a form with `images` file parts.
    pub(super) fn options(&self, dialect: Dialect, images: usize) -> Result<CoreOptions, Refusal> {
        let single = dialect == Dialect::CoreSingle;
        let one = |name: &str| {
            vec![
                self.text(name)
                    .filter(|t| !t.is_empty())
                    .map(str::to_string),
            ]
        };
        let (image_ids, image_paths) = if single {
            (one("image_id"), one("image_path"))
        } else {
            (
                self.list("image_ids", images)?,
                self.list("image_paths", images)?,
            )
        };
        Ok(CoreOptions {
            image_ids,
            image_paths,
            metadata: self
                .text("metadata")
                .filter(|t| !t.is_empty())
                .map(str::to_string),
            skip_duplicates: self.flag("skip_duplicates", true)?,
            detect_near_duplicates: self.stated_flag("detect_near_duplicates")?,
            enable_ocr: self.stated_flag("enable_ocr")?,
            enable_detection: self.stated_flag("enable_detection")?,
            enable_faces: self.stated_flag("enable_faces")?,
            enable_clip: self.stated_flag("enable_clip")?,
            defer_heavy_ops: self.flag("defer_heavy_ops", false)?,
        })
    }

    /// The client's id of the image at `index`, when the form named one.
    pub(super) fn client_id(&self, dialect: Dialect, index: usize) -> Option<String> {
        if dialect == Dialect::CoreSingle {
            return self
                .text("image_id")
                .filter(|t| !t.is_empty() && index == 0)
                .map(str::to_string);
        }
        let parsed: Value = serde_json::from_str(self.text("image_ids")?).ok()?;
        match parsed.get(index)? {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            _ => None,
        }
    }
}

/// A candidate at or above the near-duplicate cut.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreCandidate {
    /// The stored photo's id.
    pub image_id: String,
    /// Cosine similarity.
    pub cosine: f64,
}

/// How Python says one photo ended (`CorePhoto`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorePhoto {
    /// `success`, `duplicate` or `failed`.
    pub status: String,
    /// The id the answer names the photo by.
    pub image_id: String,
    /// The duplicate probe hash.
    #[serde(default)]
    pub imohash: Option<String>,
    /// Why it failed.
    #[serde(default)]
    pub error: Option<String>,
    /// The stored photo a duplicate repeats.
    #[serde(default)]
    pub existing_image_id: Option<String>,
    /// The stored photo's client path, else its client id, else its content id.
    #[serde(default)]
    pub existing_image_path: Option<String>,
    /// Objects stored.
    #[serde(default)]
    pub num_detections: u64,
    /// Faces stored.
    #[serde(default)]
    pub num_faces: u64,
    /// Objects that are vehicles.
    #[serde(default)]
    pub vehicles: u64,
    /// Objects that are people.
    #[serde(default)]
    pub people: u64,
    /// Whether a frame vector was stored.
    #[serde(default)]
    pub frame_vector: bool,
    /// Whole-photo text lines; none when the text branch did not run.
    #[serde(default)]
    pub ocr_texts: Option<u64>,
    /// The first 200 characters of the text.
    #[serde(default)]
    pub ocr_text: String,
    /// Stored photos above the near-duplicate cut, closest first.
    #[serde(default)]
    pub candidates: Vec<CoreCandidate>,
    /// Non-fatal errors.
    #[serde(default)]
    pub errors: Vec<String>,
}

/// The core part of Python's answer to `uploaded`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreBatch {
    /// False when the deployment has face models off.
    pub faces_enabled: bool,
    /// One entry per photo handed over, in hand-over order.
    pub photos: Vec<CorePhoto>,
}

/// A finished core answer: its status and body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreAnswer {
    /// 201, or 200 for a duplicate single.
    pub status: StatusCode,
    /// The JSON body.
    pub body: Value,
}

fn rounded(ms: f64) -> f64 {
    (ms * 100.0).round() / 100.0
}

fn failed_entry(early: &IngestImageResponse) -> (String, String) {
    (
        early.source_identifier.clone().unwrap_or_default(),
        early.error.clone().unwrap_or_default(),
    )
}

/// The answer of `POST /ingest`.
///
/// # Errors
///
/// 400 `Empty image file` for an empty photo, as the Python route answered.
pub fn single_answer(
    early: &[IngestImageResponse],
    core: Option<&CoreBatch>,
    client_id: Option<&str>,
    ms: f64,
) -> Result<CoreAnswer, Refusal> {
    let faces_enabled = core.is_none_or(|c| c.faces_enabled);
    let base = |status: &str, image_id: &str| -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("status".into(), json!(status));
        m.insert("image_id".into(), json!(image_id));
        m.insert("num_detections".into(), json!(0));
        m.insert("num_faces".into(), json!(0));
        m.insert("embedding_norm".into(), json!(0.0));
        m.insert("total_time_ms".into(), json!(rounded(ms)));
        m.insert("faces_enabled".into(), json!(faces_enabled));
        m
    };
    let error_body = |image_id: &str, message: &str| {
        let mut m = base("error", image_id);
        for key in [
            "imohash",
            "indexed",
            "near_duplicate_candidates",
            "ocr",
            "existing_image_id",
            "existing_image_path",
            "message",
            "errors",
        ] {
            m.insert(key.into(), Value::Null);
        }
        m.insert("error".into(), json!(message));
        CoreAnswer {
            status: StatusCode::CREATED,
            body: Value::Object(m),
        }
    };
    if let Some(refused) = early.first() {
        if refused.error_kind.as_deref() == Some(super::form::ERROR_KIND_EMPTY) {
            return Err(Refusal::Malformed("Empty image file".into()));
        }
        let (id, message) = failed_entry(refused);
        return Ok(error_body(client_id.unwrap_or(&id), &message));
    }
    let Some(photo) = core.and_then(|c| c.photos.first()) else {
        return Err(Refusal::Internal);
    };
    match photo.status.as_str() {
        "duplicate" => {
            let mut m = base("duplicate", &photo.image_id);
            m.insert("imohash".into(), json!(photo.imohash));
            m.insert("existing_image_id".into(), json!(photo.existing_image_id));
            m.insert(
                "existing_image_path".into(),
                json!(photo.existing_image_path),
            );
            m.insert("message".into(), json!("Image already exists in index"));
            Ok(CoreAnswer {
                status: StatusCode::OK,
                body: Value::Object(m),
            })
        }
        "success" => Ok(CoreAnswer {
            status: StatusCode::CREATED,
            body: success_body(base("success", &photo.image_id), photo),
        }),
        _ => Ok(error_body(
            &photo.image_id,
            photo.error.as_deref().unwrap_or("Unknown error"),
        )),
    }
}

fn success_body(mut m: Map<String, Value>, photo: &CorePhoto) -> Value {
    m.insert("num_detections".into(), json!(photo.num_detections));
    m.insert("num_faces".into(), json!(photo.num_faces));
    m.insert(
        "embedding_norm".into(),
        json!(if photo.frame_vector { 1.0 } else { 0.0 }),
    );
    m.insert("imohash".into(), json!(photo.imohash));
    m.insert(
        "indexed".into(),
        json!({
            "global": photo.frame_vector,
            "vehicles": photo.vehicles,
            "people": photo.people,
            "faces": photo.num_faces,
        }),
    );
    m.insert(
        "near_duplicate_candidates".into(),
        if photo.candidates.is_empty() {
            Value::Null
        } else {
            candidates(&photo.candidates)
        },
    );
    m.insert(
        "ocr".into(),
        photo.ocr_texts.map_or(
            Value::Null,
            |n| json!({ "num_texts": n, "full_text": photo.ocr_text, "indexed": true }),
        ),
    );
    for key in [
        "existing_image_id",
        "existing_image_path",
        "message",
        "error",
    ] {
        m.insert(key.into(), Value::Null);
    }
    m.insert(
        "errors".into(),
        if photo.errors.is_empty() {
            Value::Null
        } else {
            json!(photo.errors)
        },
    );
    Value::Object(m)
}

fn candidates(list: &[CoreCandidate]) -> Value {
    Value::Array(
        list.iter()
            .map(|c| json!({ "image_id": c.image_id, "cosine": c.cosine }))
            .collect(),
    )
}

fn or_null(items: Vec<Value>) -> Value {
    if items.is_empty() {
        Value::Null
    } else {
        Value::Array(items)
    }
}

/// The answer of `POST /ingest/batch`.
///
/// # Errors
///
/// 400 `All images are empty` when every photo was empty, as the Python route answered.
pub fn batch_answer(
    early: &[IngestImageResponse],
    core: Option<&CoreBatch>,
    defer_heavy_ops: bool,
    ms: f64,
) -> Result<CoreAnswer, Refusal> {
    let refused: Vec<&IngestImageResponse> = early
        .iter()
        .filter(|e| e.error_kind.as_deref() != Some(super::form::ERROR_KIND_EMPTY))
        .collect();
    let photos = core.map_or(&[][..], |c| &c.photos[..]);
    let total = refused.len() + photos.len();
    if total == 0 {
        return Err(Refusal::Malformed("All images are empty".into()));
    }
    let mut errors: Vec<Value> = refused
        .iter()
        .map(|e| {
            let (image_id, error) = failed_entry(e);
            json!({ "image_id": image_id, "error": error })
        })
        .collect();
    let (mut duplicates, mut processed) = (Vec::new(), 0_u64);
    let (mut global, mut vehicles, mut people, mut faces, mut ocr) = (0_u64, 0, 0, 0, 0);
    let mut near = Vec::new();
    for photo in photos {
        match photo.status.as_str() {
            "duplicate" => duplicates.push(json!({
                "image_id": photo.image_id,
                "existing_image_id": photo.existing_image_id,
                "imohash": photo.imohash.clone().unwrap_or_default(),
            })),
            "success" => {
                processed += 1;
                global += u64::from(photo.frame_vector);
                vehicles += photo.vehicles;
                people += photo.people;
                faces += photo.num_faces;
                ocr += u64::from(photo.ocr_texts.is_some_and(|n| n > 0));
                if !photo.candidates.is_empty() {
                    near.push(json!({
                        "image_id": photo.image_id,
                        "candidates": candidates(&photo.candidates),
                    }));
                }
            }
            _ => errors.push(json!({
                "image_id": photo.image_id,
                "error": photo.error.as_deref().unwrap_or("Unknown error"),
            })),
        }
    }
    let status = if errors.is_empty() {
        "success"
    } else if processed > 0 {
        "partial"
    } else {
        "error"
    };
    let body = json!({
        "status": status,
        "total": total,
        "processed": processed,
        "duplicates": duplicates.len(),
        "errors_count": errors.len(),
        "indexed": {
            "global": global,
            "vehicles": vehicles,
            "people": people,
            "faces": faces,
            "ocr": ocr,
        },
        "near_duplicates": near.len(),
        "deferred_ops": if defer_heavy_ops { processed } else { 0 },
        "duplicate_details": or_null(duplicates),
        "error_details": or_null(errors),
        "near_duplicate_candidates": or_null(near),
        "total_time_ms": rounded(ms),
        "faces_enabled": core.is_none_or(|c| c.faces_enabled),
    });
    Ok(CoreAnswer {
        status: StatusCode::CREATED,
        body,
    })
}

//! Finding, checking and refusing a model's TensorRT engines (plan 09 section 4.4): a model's
//! `trt/<key>/` folders hold `engine.plan` and `engine.json`; [`verdict`] names the one engine that
//! may serve what is asked now, or the refusal of the folder that got furthest in [`CHECK_ORDER`].
//!
//! The rules and the words of every refusal are those of `export/trt/engine_key.py`, held together
//! by `tests/golden/trt_engine_cases.json` (replayed in `tests/trt_engine_dir.rs`). The frame engine
//! checks what it knows; the installer alone checks `onnx_sha256`, `build.autocast` and
//! `build.calibration_sha256` (section 4.4 step 6). No file lock guards any of this: the folder
//! name is the claim, and a folder starting with `.` is the build's scratch.

use std::fmt;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::engine_json::{EngineRecord, ReadError, SCHEMA_VERSION, ShapeRange, read_engine_json};

/// The engine's description beside its plan.
pub const ENGINE_JSON: &str = "engine.json";
/// The serialized engine.
pub const ENGINE_PLAN: &str = "engine.plan";
/// The folder of a model version that holds its engines.
pub const TRT_DIR: &str = "trt";
/// The build recipe this engine accepts (`RECIPE_VERSION` of `export/trt/engine_key.py`): an engine
/// of another recipe is stale.
pub const RECIPE_VERSION: i64 = 3;

/// The order the checks run in, and the field names of the refusals (`CHECK_ORDER` of
/// `engine_key.py`). A folder that fails several reports the earliest; of several folders, the one
/// that got furthest names the refusal.
pub const CHECK_ORDER: [&str; 23] = [
    "symlink",
    ENGINE_JSON,
    ENGINE_PLAN,
    "schema_version",
    "plan_sha256",
    "key",
    "model",
    "version",
    "model_json_sha256",
    "safetensors_sha256",
    "source_sha256",
    "onnx_sha256",
    "trt.version",
    "trt.lib_version",
    "trt.cuda",
    "card.compute_capability",
    "card.name",
    "build.precision",
    "build.tf32",
    "build.recipe",
    "build.autocast",
    "build.calibration_sha256",
    "profiles",
];

/// What is wrong with an engine folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// A file or the folder is absent.
    Missing,
    /// A symbolic link, an unreadable or malformed file, a plan that is not its recorded hash, or a
    /// folder name that is not the key of the file's inputs.
    Corrupt,
    /// Readable and whole, built from something else than what is asked for now.
    Stale,
}

impl Status {
    /// `missing`, `corrupt` or `stale`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::Corrupt => "corrupt",
            Self::Stale => "stale",
        }
    }
}

/// Why an engine may not run, naming both values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    /// The kind.
    pub status: Status,
    /// The check that failed (one of [`CHECK_ORDER`]).
    pub field: &'static str,
    /// What is asked for.
    pub expected: String,
    /// What the folder holds.
    pub found: String,
}

impl Refusal {
    fn new(status: Status, field: &'static str, expected: &str, found: &str) -> Self {
        Self {
            status,
            field,
            expected: expected.to_owned(),
            found: found.to_owned(),
        }
    }

    fn rank(&self) -> usize {
        CHECK_ORDER
            .iter()
            .position(|f| *f == self.field)
            .unwrap_or(0)
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {}: expected {}, found {}",
            self.status.name(),
            self.field,
            self.expected,
            self.found
        )
    }
}

impl std::error::Error for Refusal {}

/// What an engine is asked to serve now: the loaded model, the library, the card, the settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expected {
    /// The repository name.
    pub model: String,
    /// The repository version.
    pub version: i64,
    /// `source.sha256` of `model.json`.
    pub source_sha256: String,
    /// The digest of `model.json`.
    pub model_json_sha256: String,
    /// `file.sha256` of `model.json`.
    pub safetensors_sha256: String,
    /// The opened library's version, `11.5.0.63`.
    pub trt_version: String,
    /// The opened library's `getInferLibVersion()`.
    pub trt_lib_version: i64,
    /// The CUDA flavour of the runtime the image carries.
    pub trt_cuda: String,
    /// The card's compute capability, `8.6`.
    pub compute_capability: String,
    /// The card's NVML name.
    pub card_name: String,
    /// `fp16` or `fp32`.
    pub precision: String,
    /// Every range of input shapes the session serves: an engine must hold a profile of the same
    /// three shapes for each (a fixed shape is the range with the three equal).
    pub profiles: Vec<ShapeRange>,
    /// The largest batch the session serves.
    pub max_batch: usize,
    /// `true`: a product engine (TF32 allowed); the parity tier's strict FP32 engine never runs here.
    pub tf32: bool,
    /// The recipe this build accepts ([`RECIPE_VERSION`]).
    pub recipe: i64,
}

/// A current engine: its folder and what its `engine.json` says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CurrentEngine {
    /// `trt/<key>`.
    pub dir: PathBuf,
    /// The record.
    pub record: EngineRecord,
}

impl CurrentEngine {
    /// The plan file.
    #[must_use]
    pub fn plan_path(&self) -> PathBuf {
        self.dir.join(ENGINE_PLAN)
    }
}

fn is_link(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
}

/// An OS error as Python's `strerror` reads: without Rust's ` (os error N)`.
fn strerror(error: &std::io::Error) -> String {
    let text = error.to_string();
    match text.split_once(" (os error") {
        Some((head, _)) => head.to_owned(),
        None => text,
    }
}

fn read_record(folder: &Path) -> Result<EngineRecord, Refusal> {
    let schema = format!("schema {SCHEMA_VERSION}");
    let corrupt = |found: &str| Refusal::new(Status::Corrupt, ENGINE_JSON, &schema, found);
    let bytes = match fs::read(folder.join(ENGINE_JSON)) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(Refusal::new(
                Status::Missing,
                ENGINE_JSON,
                "a file",
                "absent",
            ));
        }
        Err(e) => {
            return Err(Refusal::new(
                Status::Corrupt,
                ENGINE_JSON,
                "a readable file",
                &strerror(&e),
            ));
        }
    };
    let text = String::from_utf8(bytes).map_err(|_| corrupt("not JSON"))?;
    read_engine_json(&text).map_err(|e| match e {
        ReadError::Corrupt(found) => corrupt(&found),
        ReadError::OtherSchema(v) => Refusal::new(
            Status::Stale,
            "schema_version",
            &SCHEMA_VERSION.to_string(),
            &v.to_string(),
        ),
    })
}

/// The SHA-256 (hex) and size of a file.
///
/// # Errors
///
/// The file could not be read.
pub fn sha256_file(path: &Path) -> std::io::Result<(String, u64)> {
    let mut file = fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut block = vec![0u8; 1 << 20];
    let mut bytes = 0u64;
    loop {
        let n = file.read(&mut block)?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        digest.update(&block[..n]);
    }
    Ok((
        digest
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
        bytes,
    ))
}

fn check_files(folder: &Path) -> Result<EngineRecord, Refusal> {
    for link in [
        folder.to_owned(),
        folder.join(ENGINE_JSON),
        folder.join(ENGINE_PLAN),
    ] {
        if is_link(&link) {
            let name = link
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            return Err(Refusal::new(
                Status::Corrupt,
                "symlink",
                "a regular file or folder",
                &format!("{name} is a symbolic link"),
            ));
        }
    }
    for name in [ENGINE_JSON, ENGINE_PLAN] {
        if !fs::metadata(folder.join(name)).is_ok_and(|m| m.is_file()) {
            return Err(Refusal::new(Status::Missing, name, "a file", "absent"));
        }
    }
    let record = read_record(folder)?;
    let (plan_sha, plan_bytes) = sha256_file(&folder.join(ENGINE_PLAN)).map_err(|e| {
        Refusal::new(
            Status::Corrupt,
            ENGINE_PLAN,
            "a readable file",
            &strerror(&e),
        )
    })?;
    if plan_sha != record.plan_sha256 || i64::try_from(plan_bytes).ok() != Some(record.plan_bytes) {
        return Err(Refusal::new(
            Status::Corrupt,
            "plan_sha256",
            &record.plan_sha256,
            &plan_sha,
        ));
    }
    let name = folder
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    if name != record.key {
        return Err(Refusal::new(Status::Corrupt, "key", &record.key, &name));
    }
    Ok(record)
}

fn profiles_text(record: &EngineRecord) -> String {
    record
        .profiles
        .iter()
        .map(|p| format!("{} batch {}..={}", p.shapes, p.min, p.max))
        .collect::<Vec<_>>()
        .join("; ")
}

fn stale_fields(record: &EngineRecord, expected: &Expected) -> Result<(), Refusal> {
    let r = record;
    let checks: [(&'static str, String, String); 13] = [
        ("model", expected.model.clone(), r.model.clone()),
        (
            "version",
            expected.version.to_string(),
            r.version.to_string(),
        ),
        (
            "model_json_sha256",
            expected.model_json_sha256.clone(),
            r.model_json_sha256.clone(),
        ),
        (
            "safetensors_sha256",
            expected.safetensors_sha256.clone(),
            r.safetensors_sha256.clone(),
        ),
        (
            "source_sha256",
            expected.source_sha256.clone(),
            r.source_sha256.clone(),
        ),
        (
            "trt.version",
            expected.trt_version.clone(),
            r.trt.version.clone(),
        ),
        (
            "trt.lib_version",
            expected.trt_lib_version.to_string(),
            r.trt.lib_version.to_string(),
        ),
        ("trt.cuda", expected.trt_cuda.clone(), r.trt.cuda.clone()),
        (
            "card.compute_capability",
            expected.compute_capability.clone(),
            r.card.compute_capability.clone(),
        ),
        ("card.name", expected.card_name.clone(), r.card.name.clone()),
        (
            "build.precision",
            expected.precision.clone(),
            r.build.precision.clone(),
        ),
        (
            "build.tf32",
            expected.tf32.to_string(),
            r.build.tf32.to_string(),
        ),
        (
            "build.recipe",
            expected.recipe.to_string(),
            r.build.recipe.to_string(),
        ),
    ];
    for (field, wanted, found) in checks {
        if wanted != found {
            return Err(Refusal::new(Status::Stale, field, &wanted, &found));
        }
    }
    Ok(())
}

/// Whether a profile of `record` has the same three shapes as `wanted`, a smallest batch of 1 and
/// `max_batch` as its largest (`covers` of `engine_key.py`). A range engine does not cover a fixed
/// shape inside its range, nor a fixed engine a range: the request names the profile it was built by.
#[must_use]
pub fn covers(record: &EngineRecord, wanted: &ShapeRange, max_batch: usize) -> bool {
    let Ok(max) = i64::try_from(max_batch) else {
        return false;
    };
    record
        .profiles
        .iter()
        .any(|p| p.shapes == *wanted && p.min <= 1 && p.max == max)
}

/// The record of `folder` when its engine may serve `expected`.
///
/// # Errors
///
/// The first refusal in [`CHECK_ORDER`].
pub fn check_engine(folder: &Path, expected: &Expected) -> Result<EngineRecord, Refusal> {
    let record = check_files(folder)?;
    stale_fields(&record, expected)?;
    for wanted in &expected.profiles {
        if !covers(&record, wanted, expected.max_batch) {
            return Err(Refusal::new(
                Status::Stale,
                "profiles",
                &format!("{wanted} batch 1..={}", expected.max_batch),
                &profiles_text(&record),
            ));
        }
    }
    Ok(record)
}

/// The folders of `trt_dir` that may hold an engine: not scratch (a name starting with `.`), by name.
fn key_folders(trt_dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(entries) = fs::read_dir(trt_dir) else {
        return Vec::new();
    };
    let mut folders: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
        .filter(|(name, path)| !name.starts_with('.') && (path.is_dir() || is_link(path)))
        .collect();
    folders.sort();
    folders
}

/// The engine to run under `trt_dir`: of the current ones the highest `built_at`, then the greatest
/// folder name.
///
/// # Errors
///
/// With none current, the refusal of the folder that got furthest in [`CHECK_ORDER`] (the greatest
/// folder name on a tie); `missing` when there is no folder.
pub fn verdict(trt_dir: &Path, expected: &Expected) -> Result<CurrentEngine, Refusal> {
    let mut best: Option<(usize, String, Refusal)> = None;
    let mut winner: Option<(String, String, CurrentEngine)> = None;
    for (name, folder) in key_folders(trt_dir) {
        match check_engine(&folder, expected) {
            Err(refusal) => {
                let rank = refusal.rank();
                if best
                    .as_ref()
                    .is_none_or(|(r, n, _)| (rank, &name) > (*r, n))
                {
                    best = Some((rank, name, refusal));
                }
            }
            Ok(record) => {
                let at = record.built_at.clone();
                if winner
                    .as_ref()
                    .is_none_or(|(a, n, _)| (&at, &name) > (a, n))
                {
                    winner = Some((
                        at,
                        name,
                        CurrentEngine {
                            dir: folder,
                            record,
                        },
                    ));
                }
            }
        }
    }
    if let Some((_, _, current)) = winner {
        return Ok(current);
    }
    Err(best.map_or_else(
        || Refusal::new(Status::Missing, ENGINE_JSON, "a folder", "none"),
        |(_, _, refusal)| refusal,
    ))
}

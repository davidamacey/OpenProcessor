//! Reads the examples the stub transport serves out of the generated contracts, so the stub
//! never holds a second copy of a wire answer: a model that loses its example, or a contract
//! that moves, stops the build here.
//!
//! The models are in `contracts/openapi/library_models.json`; the feed's lines are in
//! `contracts/json/phone_lines.json` (no route's response schema records a streamed union).

use std::path::Path;
use std::{env, fs};

use serde_json::{Map, Value};

const MODELS: &[&str] = &[
    "PhoneConfig",
    "PhoneDevice",
    "DevicePairingPreview",
    "CheckResult",
    "VerifyOutcome",
    "ImportBatchResult",
    "HintItem",
    "HintBatchAnswer",
    "TitleRequests",
    "TitleDraftItem",
    "TitleDraftAnswer",
    "PhotoDetail",
    "LibraryOpResponse",
];
const LINES: &[&str] = &[
    "PhotoV2Line",
    "AlbumLine",
    "AlbumMemberLine",
    "SharedAlbumSetLine",
    "SharedAlbumLine",
    "SharedAlbumMemberLine",
    "CompleteLine",
];

fn read(path: &Path) -> Value {
    println!("cargo:rerun-if-changed={}", path.display());
    let text =
        fs::read_to_string(path).unwrap_or_else(|e| panic!("{} is committed: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{} is JSON: {e}", path.display()))
}

fn example_of(defs: &Value, name: &str, file: &str) -> Value {
    defs.get(name)
        .and_then(|model| model.get("examples"))
        .and_then(|examples| examples.get(0))
        .cloned()
        .unwrap_or_else(|| panic!("{file} has no example for {name}"))
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let root = Path::new(&env::var("CARGO_MANIFEST_DIR").expect("cargo sets it")).join("../../..");
    let models = read(&root.join("contracts/openapi/library_models.json"));
    let lines = read(&root.join("contracts/json/phone_lines.json"));
    let mut out = Map::new();
    for name in MODELS {
        out.insert(
            (*name).into(),
            example_of(
                &models["components"]["schemas"],
                name,
                "library_models.json",
            ),
        );
    }
    for name in LINES {
        out.insert(
            (*name).into(),
            example_of(&lines["$defs"], name, "phone_lines.json"),
        );
    }
    let target = Path::new(&env::var("OUT_DIR").expect("cargo sets it")).join("stub_examples.json");
    fs::write(target, Value::Object(out).to_string()).expect("OUT_DIR is writable");
}

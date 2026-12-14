//! The contract test: every wire type is compared, field by field, with the component of the same
//! shape in the generated contract (`contracts/openapi/curation.json`), so a server change to a model
//! the phone reads fails here and not on a person's phone.
//!
//! The Rust side is the JSON Schema `schemars` derives from the same serde attributes the code
//! reads and writes with (<https://docs.rs/schemars/1.2.3/schemars/>; the derive exists in
//! `cfg(test)` only). The two schemas are compared structurally: property names, which are required,
//! each property's kind and enum values, array items, and the tags of the `SyncLine` union. A
//! property the contract requires but the phone does not know is a failure; a property the phone
//! requires but the contract leaves optional is a failure; a nullable field the phone reads as
//! optional while the contract requires it is allowed (the phone is the more lenient reader).
//! A word the contract limits to a closed list may be a free string in the phone when the phone
//! only stores and shows it (a badge, a sort, a state): a value a newer server adds then cannot
//! stop the feed. Where the phone does name a closed list, it must equal the contract's.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use schemars::JsonSchema;
use serde_json::{Map, Value};

use crate::wire::{
    AlbumMemberRow, AlbumRow, BackupCheckAnswer, BackupCheckRequest, DeviceConnectAnswer,
    DeviceConnectRequest, DevicePairingClaim, DevicePairingCode, DevicePairingPreview,
    DeviceReport, DeviceTokenRequest, ImportBatchRequest, ImportBatchResult, PhoneConfig,
    PhoneConnect, PhoneDevice, PhoneDevices, PhoneScreenWords, PhotoRow, SyncAckRequest, SyncLine,
    SyncResetRequest, SyncStreamRequest, VerifyAnswer, VerifyRequest,
};
use crate::wire_covers::{PhoneCover, PhoneCoverAnswer, PhoneCoverRequest};
use crate::wire_detail::{AnnotationsRequest, LibraryOpResponse, PhotoDetail, TrashRequest};
use crate::wire_hints::{
    HintBatch, HintBatchAnswer, HintItem, LabelsHintPayload, ScoreHintPayload, TextHintPayload,
    TitleDraftAnswer, TitleDraftBatch, TitleRequests,
};

/// Lines of the contract's feed that the phone does not read, each with why. The phone asks only
/// for the kinds it reads (`APP_KINDS`), so the server never sends it these; a line the phone
/// reads must not be listed (a test), and a line of the contract that is neither read nor listed
/// fails the comparison.
const LINES_NOT_READ: &[(&str, &str)] = &[];

/// Fields of the contract's models that the phone does not read (or, for a request, does not send),
/// each with why: `(model, field, why)`. A contract field the phone lacks is allowed only when it is
/// listed here; a listed field the phone does read, or that the contract no longer has, fails; a new
/// field of the contract that is not listed still fails, so a server change is caught.
const FIELDS_NOT_READ: &[(&str, &str, &str)] = &[
    (
        "PhoneConnect",
        "local_ca",
        "the web page shows how to trust the install's authority; the app reads only the code's address and library",
    ),
    (
        "PhotoDetail",
        "excluded_by",
        "the web viewer shows it; the info sheet does not",
    ),
    (
        "PhotoDetail",
        "faces",
        "the web viewer shows it; the info sheet does not",
    ),
    (
        "PhotoDetail",
        "file_url",
        "the phone reads pictures and originals through its own phone routes, never these web paths",
    ),
    (
        "PhotoDetail",
        "focus",
        "the web viewer's deep zoom jumps to these targets; the phone viewer fits the picture",
    ),
    (
        "PhotoDetail",
        "folder",
        "the web viewer shows it; the info sheet does not",
    ),
    (
        "PhotoDetail",
        "has_text_lines",
        "the web viewer shows it; the info sheet does not",
    ),
    (
        "PhotoDetail",
        "levels",
        "the web viewer's deep zoom reads the picture pyramid; the phone reads pictures through its own phone routes",
    ),
    (
        "PhotoDetail",
        "plate_text",
        "the plate reading's count and state are for the web viewer's info panel; the info sheet shows no plate text",
    ),
    (
        "PhotoDetail",
        "near_dup_group_id",
        "the web viewer shows it; the info sheet does not",
    ),
    (
        "PhotoDetail",
        "preview_url",
        "the phone reads pictures and originals through its own phone routes, never these web paths",
    ),
    (
        "PhotoDetail",
        "quality_facts",
        "the web viewer's info panel lists the measured sharpness and exposure facts; the info sheet does not",
    ),
    (
        "PhotoDetail",
        "signals",
        "the web viewer shows it; the info sheet does not",
    ),
    (
        "PhotoDetail",
        "source_state",
        "the web viewer shows it; the info sheet does not",
    ),
    (
        "PhotoDetail",
        "track_id",
        "the web viewer shows it; the info sheet does not",
    ),
    (
        "CaptureWire",
        "caption",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "exif_status",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "has_location",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "keywords_read",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "location",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "offset_source",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "orientation",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "parser",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "serial_suffix",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "software",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "time_precision",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "time_source",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "CaptureWire",
        "title",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "PlaceWire",
        "admin1",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "PlaceWire",
        "country",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "PlaceWire",
        "locality",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "PlaceWire",
        "point",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "PhotoFileWire",
        "path",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "PhotoAnnotations",
        "archived",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "PhotoAnnotations",
        "hidden",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "PhotoAnnotations",
        "locked",
        "the phone has no locked folder: a session that never unlocked it is answered no locked item, so every item it reads is unlocked",
    ),
    (
        "PhotoAnnotations",
        "pick",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "PhotoAnnotations",
        "trashed_at",
        "the info sheet shows no more of this model than the fields it reads",
    ),
    (
        "LibrarySelection",
        "buckets",
        "the phone sends no such field: it names photo ids, sets the favourite, trashes and restores",
    ),
    (
        "LibrarySelection",
        "filter",
        "the phone sends no such field: it names photo ids, sets the favourite, trashes and restores",
    ),
    (
        "AnnotationSet",
        "archived",
        "the phone sends no such field: it names photo ids, sets the favourite, trashes and restores",
    ),
    (
        "AnnotationSet",
        "hidden",
        "the phone sends no such field: it names photo ids, sets the favourite, trashes and restores",
    ),
    (
        "AnnotationSet",
        "pick",
        "the phone sends no such field: it names photo ids, sets the favourite, trashes and restores",
    ),
];

/// One side of the comparison: a schema document and the table its `$ref`s name.
struct Side {
    defs: Map<String, Value>,
}

impl Side {
    fn resolve<'a>(&'a self, schema: &'a Value) -> &'a Value {
        match schema.get("$ref").and_then(Value::as_str) {
            Some(target) => {
                let name = target.rsplit('/').next().unwrap_or(target);
                self.defs.get(name).map_or(schema, |def| self.resolve(def))
            }
            None => schema,
        }
    }
}

/// The schema without its `null` alternative and with `$ref` followed.
fn strip_null<'a>(side: &'a Side, schema: &'a Value) -> &'a Value {
    let schema = side.resolve(schema);
    for key in ["anyOf", "oneOf"] {
        if let Some(options) = schema.get(key).and_then(Value::as_array) {
            let live: Vec<&Value> = options
                .iter()
                .filter(|o| o.get("type").and_then(Value::as_str) != Some("null"))
                .collect();
            if let [only] = live.as_slice()
                && options.len() > 1
            {
                return strip_null(side, only);
            }
        }
    }
    schema
}

fn tag_of(variant: &Value) -> Option<String> {
    let kind = variant.pointer("/properties/type")?;
    kind.get("const")
        .or_else(|| kind.get("enum").and_then(|e| e.get(0)))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn enum_values(schema: &Value) -> Option<BTreeSet<String>> {
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        return Some(
            values
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect(),
        );
    }
    let options = schema.get("oneOf")?.as_array()?;
    options
        .iter()
        .map(|o| o.get("const").and_then(Value::as_str).map(str::to_owned))
        .collect()
}

fn kind_of(schema: &Value) -> String {
    if schema.get("properties").is_some() {
        return "object".into();
    }
    if enum_values(schema).is_some() {
        return "string".into();
    }
    match schema.get("type") {
        Some(Value::String(kind)) => kind.clone(),
        // `Option<T>` derives `{"type": ["string", "null"]}`: the kind is the non-null one.
        Some(Value::Array(kinds)) => kinds
            .iter()
            .filter_map(Value::as_str)
            .find(|kind| *kind != "null")
            .unwrap_or("any")
            .to_owned(),
        _ => "any".to_owned(),
    }
}

fn union_variants<'a>(side: &'a Side, schema: &'a Value) -> Option<BTreeMap<String, &'a Value>> {
    let options = schema.get("oneOf")?.as_array()?;
    let mut out = BTreeMap::new();
    for option in options {
        let option = side.resolve(option);
        out.insert(tag_of(option)?, option);
    }
    Some(out)
}

fn property_names(schema: &Value) -> BTreeSet<String> {
    schema
        .get("properties")
        .and_then(Value::as_object)
        .map_or_default(|p| p.keys().cloned().collect())
}

fn required_names(schema: &Value) -> BTreeSet<String> {
    schema
        .get("required")
        .and_then(Value::as_array)
        .map_or_default(|r| {
            r.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
}

/// The name of the contract component a schema points at, through a nullable wrapper.
fn component_name(schema: &Value) -> Option<String> {
    if let Some(target) = schema.get("$ref").and_then(Value::as_str) {
        return target.rsplit('/').next().map(str::to_owned);
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(options) = schema.get(key).and_then(Value::as_array) {
            let live: Vec<&Value> = options
                .iter()
                .filter(|o| o.get("type").and_then(Value::as_str) != Some("null"))
                .collect();
            if let [only] = live.as_slice() {
                return component_name(only);
            }
        }
    }
    None
}

fn listed_not_read(model: Option<&str>, field: &str) -> bool {
    FIELDS_NOT_READ
        .iter()
        .any(|(m, f, _)| Some(*m) == model && *f == field)
}

fn compare_object(
    rust: (&Side, &Value),
    contract: (&Side, &Value),
    at: &str,
    model: Option<&str>,
    out: &mut Vec<String>,
) {
    let (rs, ct) = (property_names(rust.1), property_names(contract.1));
    for name in ct.difference(&rs) {
        if !listed_not_read(model, name) {
            out.push(format!(
                "{at}: the contract has `{name}`, the phone does not"
            ));
        }
    }
    for name in rs.iter().filter(|name| listed_not_read(model, name)) {
        out.push(format!(
            "{at}: `{name}` is listed as not read, but the phone has it"
        ));
    }
    for name in rs.difference(&ct) {
        out.push(format!(
            "{at}: the phone has `{name}`, the contract does not"
        ));
    }
    let contract_required = required_names(contract.1);
    for name in required_names(rust.1).difference(&contract_required) {
        out.push(format!(
            "{at}: `{name}` is required by the phone, optional in the contract"
        ));
    }
    for name in rs.intersection(&ct) {
        let pick = |schema: &Value| schema["properties"][name.as_str()].clone();
        compare(
            (rust.0, &pick(rust.1)),
            (contract.0, &pick(contract.1)),
            &format!("{at}.{name}"),
            out,
        );
    }
}

fn compare(rust: (&Side, &Value), contract: (&Side, &Value), at: &str, out: &mut Vec<String>) {
    let model = component_name(contract.1);
    let (rschema, cschema) = (
        strip_null(rust.0, rust.1),
        strip_null(contract.0, contract.1),
    );
    if let (Some(rv), Some(cv)) = (
        union_variants(rust.0, rschema),
        union_variants(contract.0, cschema),
    ) {
        let keys: BTreeSet<&String> = rv.keys().chain(cv.keys()).collect();
        for tag in keys {
            match (rv.get(tag), cv.get(tag)) {
                (Some(r), Some(c)) => {
                    compare_object(
                        (rust.0, r),
                        (contract.0, c),
                        &format!("{at}[{tag}]"),
                        None,
                        out,
                    );
                }
                (None, _) if LINES_NOT_READ.iter().any(|(word, _)| word == tag) => {}
                (None, _) => out.push(format!(
                    "{at}: the contract has a `{tag}` line the phone lacks"
                )),
                (_, None) => out.push(format!(
                    "{at}: the phone has a `{tag}` line the contract lacks"
                )),
            }
        }
        return;
    }
    let (rk, ck) = (kind_of(rschema), kind_of(cschema));
    if rk != ck {
        out.push(format!(
            "{at}: the phone reads a {rk}, the contract says {ck}"
        ));
        return;
    }
    match rk.as_str() {
        "object" => compare_object(
            (rust.0, rschema),
            (contract.0, cschema),
            at,
            model.as_deref(),
            out,
        ),
        "array" => {
            if let (Some(ri), Some(ci)) = (rschema.get("items"), cschema.get("items")) {
                compare((rust.0, ri), (contract.0, ci), &format!("{at}[]"), out);
            }
        }
        _ => {
            let (re, ce) = (enum_values(rschema), enum_values(cschema));
            if re.is_some() && re != ce {
                out.push(format!(
                    "{at}: enum values differ: phone {re:?}, contract {ce:?}"
                ));
            }
        }
    }
}

fn rust_schema<T: JsonSchema>() -> (Side, Value) {
    let root = serde_json::to_value(schemars::schema_for!(T)).expect("a schema is JSON");
    let defs = root
        .get("$defs")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    (Side { defs }, root)
}

/// The phone's wire types and the contract component each is compared with.
fn pairs() -> Vec<(&'static str, (Side, Value))> {
    vec![
        ("SyncStreamRequest", rust_schema::<SyncStreamRequest>()),
        ("SyncAckRequest", rust_schema::<SyncAckRequest>()),
        ("SyncResetRequest", rust_schema::<SyncResetRequest>()),
        ("SyncLine", rust_schema::<SyncLine>()),
        ("PhotoRow", rust_schema::<PhotoRow>()),
        ("AlbumRow", rust_schema::<AlbumRow>()),
        ("AlbumMemberRow", rust_schema::<AlbumMemberRow>()),
        ("BackupCheckRequest", rust_schema::<BackupCheckRequest>()),
        ("BackupCheckAnswer", rust_schema::<BackupCheckAnswer>()),
        ("VerifyRequest", rust_schema::<VerifyRequest>()),
        ("VerifyAnswer", rust_schema::<VerifyAnswer>()),
        ("PhotoDetail", rust_schema::<PhotoDetail>()),
        ("AnnotationsRequest", rust_schema::<AnnotationsRequest>()),
        ("TrashRequest", rust_schema::<TrashRequest>()),
        ("LibraryOpResponse", rust_schema::<LibraryOpResponse>()),
        ("PhoneConfig", rust_schema::<PhoneConfig>()),
        ("PhoneConnect", rust_schema::<PhoneConnect>()),
        (
            "DeviceConnectRequest",
            rust_schema::<DeviceConnectRequest>(),
        ),
        ("DeviceConnectAnswer", rust_schema::<DeviceConnectAnswer>()),
        ("DeviceTokenRequest", rust_schema::<DeviceTokenRequest>()),
        ("DevicePairingCode", rust_schema::<DevicePairingCode>()),
        (
            "DevicePairingPreview",
            rust_schema::<DevicePairingPreview>(),
        ),
        ("DevicePairingClaim", rust_schema::<DevicePairingClaim>()),
        ("DeviceReport", rust_schema::<DeviceReport>()),
        ("PhoneDevice", rust_schema::<PhoneDevice>()),
        ("PhoneScreenWords", rust_schema::<PhoneScreenWords>()),
        ("PhoneDevices", rust_schema::<PhoneDevices>()),
        ("ImportBatchRequest", rust_schema::<ImportBatchRequest>()),
        ("ImportBatchResult", rust_schema::<ImportBatchResult>()),
        ("HintItem", rust_schema::<HintItem>()),
        ("HintBatch", rust_schema::<HintBatch>()),
        ("HintBatchAnswer", rust_schema::<HintBatchAnswer>()),
        ("PhoneCoverRequest", rust_schema::<PhoneCoverRequest>()),
        ("PhoneCover", rust_schema::<PhoneCover>()),
        ("PhoneCoverAnswer", rust_schema::<PhoneCoverAnswer>()),
        ("TextHintPayload", rust_schema::<TextHintPayload>()),
        ("LabelsHintPayload", rust_schema::<LabelsHintPayload>()),
        ("ScoreHintPayload", rust_schema::<ScoreHintPayload>()),
        ("TitleRequests", rust_schema::<TitleRequests>()),
        ("TitleDraftBatch", rust_schema::<TitleDraftBatch>()),
        ("TitleDraftAnswer", rust_schema::<TitleDraftAnswer>()),
    ]
}

/// Every difference between the phone's types and `components` (the `schemas` object of an
/// OpenAPI document).
fn differences(components: &Map<String, Value>) -> Vec<String> {
    let contract = Side {
        defs: components.clone(),
    };
    let mut out = Vec::new();
    for (name, (side, root)) in pairs() {
        match components.get(name) {
            Some(_) => {
                let by_name = serde_json::json!({"$ref": format!("#/components/schemas/{name}")});
                compare((&side, &root), (&contract, &by_name), name, &mut out);
            }
            None => out.push(format!("{name}: no such model in the contract")),
        }
    }
    out
}

fn read_json(relative: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(relative);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{} is committed: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{relative} is JSON: {e}"))
}

/// The phone models of the generated contract: the request and answer models are in
/// `contracts/openapi/library_models.json` (the library wire models), the feed's lines in
/// `contracts/json/phone_lines.json` (no route's response schema records a streamed union,
/// INTERFACE fact 9), whose `$defs` hold every line's row.
fn contract_components() -> Map<String, Value> {
    let models = read_json("contracts/openapi/library_models.json");
    let mut schemas = models["components"]["schemas"]
        .as_object()
        .cloned()
        .expect("components.schemas");
    let lines = read_json("contracts/json/phone_lines.json");
    if let Some(defs) = lines.get("$defs").and_then(Value::as_object) {
        schemas.extend(defs.clone());
    }
    schemas.insert("SyncLine".into(), lines);
    schemas
}

/// The phone's own schema, written as a contract: it must agree with itself.
fn self_contract() -> Map<String, Value> {
    let mut components = Map::new();
    for (name, (side, root)) in pairs() {
        components.extend(side.defs);
        components.insert(name.into(), root);
    }
    components
}

#[test]
fn the_phones_types_agree_with_the_contract_built_from_them() {
    assert_eq!(differences(&self_contract()), Vec::<String>::new());
}

#[test]
fn a_renamed_field_of_a_planted_contract_fails() {
    let mut planted = self_contract();
    let photo = planted
        .get_mut("PhotoRow")
        .and_then(Value::as_object_mut)
        .expect("PhotoRow");
    let props = photo
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .expect("properties");
    let moved = props.remove("favourite").expect("favourite");
    props.insert("favorite".into(), moved);
    let problems = differences(&planted);
    assert!(
        problems.iter().any(|p| p.contains("`favourite`")),
        "{problems:?}"
    );
    assert!(
        problems.iter().any(|p| p.contains("`favorite`")),
        "{problems:?}"
    );
}

#[test]
fn a_changed_enum_a_dropped_union_line_and_a_new_required_field_fail() {
    let mut planted = self_contract();
    let media = planted
        .get_mut("Media")
        .and_then(Value::as_object_mut)
        .expect("Media");
    media.insert(
        "enum".into(),
        serde_json::json!(["photo", "video", "motion"]),
    );
    media.remove("oneOf");
    let line = planted
        .get_mut("SyncLine")
        .and_then(Value::as_object_mut)
        .expect("SyncLine");
    line.get_mut("oneOf")
        .and_then(Value::as_array_mut)
        .expect("oneOf")
        .pop();
    let album = planted
        .get_mut("AlbumRow")
        .and_then(Value::as_object_mut)
        .expect("AlbumRow");
    album["properties"]["colour"] = serde_json::json!({"type": "string"});
    let problems = differences(&planted).join("\n");
    assert!(problems.contains("enum values differ"), "{problems}");
    assert!(problems.contains("line the contract lacks"), "{problems}");
    assert!(problems.contains("the contract has `colour`"), "{problems}");
}

#[test]
fn a_type_change_of_a_field_fails() {
    let mut planted = self_contract();
    let photo = planted
        .get_mut("PhotoRow")
        .and_then(Value::as_object_mut)
        .expect("PhotoRow");
    photo["properties"]["aspect"] = serde_json::json!({"type": "string"});
    let problems = differences(&planted).join("\n");
    assert!(problems.contains("PhotoRow.aspect"), "{problems}");
}

#[test]
fn every_wire_type_matches_the_generated_contract() {
    assert_eq!(differences(&contract_components()), Vec::<String>::new());
}

#[test]
fn a_free_string_may_stand_for_a_closed_list_but_a_wrong_closed_list_may_not() {
    let mut planted = self_contract();
    let album = planted
        .get_mut("AlbumRow")
        .and_then(Value::as_object_mut)
        .expect("AlbumRow");
    album["properties"]["sort"] =
        serde_json::json!({"type": "string", "enum": ["position", "taken_asc"]});
    assert_eq!(
        differences(&planted),
        Vec::<String>::new(),
        "the phone's free string is the more lenient reader"
    );
    let media = planted
        .get_mut("Media")
        .and_then(Value::as_object_mut)
        .expect("Media");
    media.insert("enum".into(), serde_json::json!(["photo", "video"]));
    media.remove("oneOf");
    let problems = differences(&planted).join("\n");
    assert!(problems.contains("enum values differ"), "{problems}");
}

#[test]
fn a_line_the_phone_reads_is_not_listed_as_unread() {
    let read: BTreeSet<String> =
        union_variants(&rust_schema::<SyncLine>().0, &rust_schema::<SyncLine>().1)
            .expect("a union")
            .into_keys()
            .collect();
    for (tag, _) in LINES_NOT_READ {
        assert!(!read.contains(*tag), "{tag} is read, so it is not unread");
    }
}

#[test]
fn a_line_of_the_contract_that_is_neither_read_nor_listed_fails() {
    let mut planted = contract_components();
    let line = planted
        .get_mut("SyncLine")
        .and_then(Value::as_object_mut)
        .expect("SyncLine");
    line.get_mut("oneOf")
        .and_then(Value::as_array_mut)
        .expect("oneOf")
        .push(serde_json::json!({
            "type": "object",
            "properties": {"type": {"const": "photo.v3"}},
        }));
    let problems = differences(&planted).join("\n");
    assert!(
        problems.contains("the contract has a `photo.v3` line the phone lacks"),
        "{problems}"
    );
}

/// Every model of the phone's types by name: each pair's root and the models it refers to.
fn phone_models() -> Map<String, Value> {
    let mut models = Map::new();
    for (name, (side, root)) in pairs() {
        models.extend(side.defs);
        models.insert(name.into(), root);
    }
    models
}

/// Problems of the not-read list against `phone` and `contract` models: a listed field the phone has,
/// a listed field the contract no longer has, a listed model the contract lacks.
fn listing_problems(phone: &Map<String, Value>, contract: &Map<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    for (model, field, _) in FIELDS_NOT_READ {
        let Some(component) = contract.get(*model) else {
            out.push(format!("{model}: listed, but not in the contract"));
            continue;
        };
        if !property_names(component).contains(*field) {
            out.push(format!(
                "{model}.{field}: listed, but the contract no longer has it"
            ));
        }
        if phone
            .get(*model)
            .is_some_and(|m| property_names(m).contains(*field))
        {
            out.push(format!(
                "{model}.{field}: listed as not read, but the phone has it"
            ));
        }
    }
    out
}

#[test]
fn the_not_read_list_names_no_field_the_phone_has_or_the_contract_lost() {
    assert_eq!(
        listing_problems(&phone_models(), &contract_components()),
        Vec::<String>::new()
    );
}

#[test]
fn a_listed_field_the_phone_reads_fails() {
    let mut phone = phone_models();
    phone["PhotoDetail"]["properties"]["folder"] = serde_json::json!({"type": "string"});
    let problems = listing_problems(&phone, &contract_components()).join("\n");
    assert!(
        problems.contains("PhotoDetail.folder: listed as not read"),
        "{problems}"
    );
}

#[test]
fn a_listed_field_the_contract_no_longer_has_fails() {
    let mut contract = contract_components();
    contract["PhotoDetail"]["properties"]
        .as_object_mut()
        .expect("properties")
        .remove("folder");
    let problems = listing_problems(&phone_models(), &contract).join("\n");
    assert!(
        problems.contains("PhotoDetail.folder: listed, but the contract no longer has it"),
        "{problems}"
    );
}

#[test]
fn a_new_required_field_of_the_contract_that_is_not_listed_still_fails() {
    let mut planted = contract_components();
    planted["PhotoDetail"]["properties"]["shiny"] = serde_json::json!({"type": "boolean"});
    planted["PhotoDetail"]["required"]
        .as_array_mut()
        .expect("required")
        .push("shiny".into());
    let problems = differences(&planted).join("\n");
    assert!(
        problems.contains("the contract has `shiny`, the phone does not"),
        "{problems}"
    );
}

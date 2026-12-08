//! The optional `document_id` of the render document: a re-export after an edit keeps its PDF `DocumentID`
//! while the `InstanceID` changes; without it the program derives the id from the document as before.

use std::path::PathBuf;

use lopdf::Object;
use op_print::document::RenderDocument;
use op_print::pdf::{Inputs, write_pdf};
use op_print::report::ErrorCode;
use serde_json::{Value, json};

const ID: &str = "0193a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b";

fn inputs() -> Inputs {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    Inputs {
        input_dir: root.join("tests/fixtures"),
        fonts_dir: root.join("assets/fonts"),
        profiles_dir: root.join("assets/profiles"),
    }
}

fn value(body: &str, document_id: Option<&str>) -> Value {
    let mut doc = json!({
        "version": 1, "standard": "pdf_x4", "output_intent": "fogra39", "title": "Summer in Lisbon",
        "created": "2026-12-04T10:15:00Z",
        "pages": [{"media_mm": [206.0, 206.0], "trim_mm": [3.0, 3.0, 203.0, 203.0],
                   "bleed_mm": [0.0, 0.0, 206.0, 206.0],
                   "items": [{"text": {"text": body, "box_mm": [20.0, 20.0, 180.0, 40.0], "font": "sans",
                                       "size_pt": 11.0, "min_size_pt": 8.0, "align": "left",
                                       "colour": "#1f2328"}}]}]
    });
    if let Some(id) = document_id {
        doc["document_id"] = json!(id);
    }
    doc
}

fn ids(value: &Value) -> (String, String) {
    let doc = RenderDocument::from_json(value.to_string().as_bytes()).expect("a valid document");
    let written = write_pdf(&doc, &inputs()).expect("a PDF");
    let pdf = lopdf::Document::load_mem(&written.bytes).expect("a readable PDF");
    let id = pdf
        .catalog()
        .and_then(|c| c.get(b"Metadata"))
        .and_then(Object::as_reference)
        .expect("a Metadata stream");
    let xmp = String::from_utf8(
        pdf.get_object(id)
            .and_then(Object::as_stream)
            .expect("a stream")
            .content
            .clone(),
    )
    .expect("UTF-8");
    let read = |tag: &str| {
        let open = format!("<{tag}>");
        let from = xmp.find(&open).expect("the tag is in the packet") + open.len();
        xmp[from..from + xmp[from..].find("</").expect("a closing tag")].to_owned()
    };
    (read("xmpMM:DocumentID"), read("xmpMM:InstanceID"))
}

#[test]
fn a_given_id_is_the_document_id() {
    let (document, _) = ids(&value("Alfama", Some(ID)));
    assert_eq!(document, format!("uuid:{ID}"));
}

#[test]
fn an_edit_keeps_the_document_id_and_changes_the_instance_id() {
    let (first_doc, first_instance) = ids(&value("Alfama", Some(ID)));
    let (second_doc, second_instance) = ids(&value("Alfama, June 14", Some(ID)));
    assert_eq!(first_doc, second_doc);
    assert_ne!(first_instance, second_instance);
}

#[test]
fn without_an_id_the_document_id_follows_the_content() {
    let (first, _) = ids(&value("Alfama", None));
    let (second, _) = ids(&value("Alfama, June 14", None));
    assert_ne!(first, second);
}

#[test]
fn an_id_that_is_not_a_uuid_is_a_bad_document() {
    for bad in [
        "",
        "not-a-uuid",
        "0193a1b2c3d47e5f8a9b0c1d2e3f4a5",
        "uuid:0193a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b",
    ] {
        let err = RenderDocument::from_json(value("Alfama", Some(bad)).to_string().as_bytes())
            .expect_err("a bad id is refused");
        assert_eq!(err.code(), ErrorCode::BadDocument, "{bad:?}");
    }
}

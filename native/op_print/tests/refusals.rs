//! Every refusal of the render document that needs no file: each limit, a traversal path, an absolute path,
//! an unknown font or standard, a colour that is not `#rrggbb` (a transparent one included). Each answers one
//! JSON error that names the item.

use op_print::document::{MAX_IMAGES, MAX_PAGES, MAX_TEXT_CHARS, RenderDocument};
use op_print::report::ErrorCode;
use serde_json::{Value, json};

fn text(body: &str) -> Value {
    json!({"text": {"text": body, "box_mm": [20.0, 160.0, 196.0, 175.0], "font": "sans", "size_pt": 11.0,
                    "min_size_pt": 8.0, "align": "centre", "colour": "#1f2328"}})
}

fn image(file: &str) -> Value {
    json!({"image": {"file": file, "box_mm": [0.0, 0.0, 216.0, 150.0]}})
}

fn page(items: Vec<Value>) -> Value {
    json!({"media_mm": [216.0, 222.0], "trim_mm": [3.0, 3.0, 213.0, 219.0], "bleed_mm": [0.0, 0.0, 216.0, 222.0],
           "items": items})
}

fn document(pages: Vec<Value>) -> Value {
    json!({"version": 1, "standard": "pdf_x4", "output_intent": "fogra39", "title": "Summer in Lisbon",
           "created": "2026-12-04T10:15:00Z", "pages": pages})
}

fn good() -> Value {
    document(vec![page(vec![
        json!({"shape": {"box_mm": [0.0, 0.0, 216.0, 222.0], "fill": "#ffffff", "stroke": null, "stroke_pt": 0.0}}),
        image("p001_s1.jpg"),
        text("Alfama, June 14"),
    ])])
}

fn refusal(value: &Value) -> op_print::report::PrintError {
    match RenderDocument::from_json(value.to_string().as_bytes()) {
        Ok(_) => panic!("the document was accepted: {value}"),
        Err(err) => err,
    }
}

fn first_item(value: &mut Value) -> &mut Value {
    &mut value["pages"][0]["items"][1]
}

#[test]
fn a_good_document_is_read() {
    let doc = RenderDocument::from_json(good().to_string().as_bytes()).expect("a good document");
    assert_eq!(doc.pages.len(), 1);
    assert_eq!(doc.pages[0].items.len(), 3);
}

#[test]
fn a_document_of_another_shape_is_bad_document() {
    let mut value = good();
    value["extra"] = json!(1);
    assert_eq!(refusal(&value).code(), ErrorCode::BadDocument);
    let mut value = good();
    value["pages"][0]["items"][2]["text"]["colour_extra"] = json!("#000000");
    assert_eq!(refusal(&value).code(), ErrorCode::BadDocument);
    assert_eq!(
        RenderDocument::from_json(b"not json")
            .expect_err("not json")
            .code(),
        ErrorCode::BadDocument
    );
}

#[test]
fn another_version_is_refused() {
    let mut value = good();
    value["version"] = json!(2);
    assert_eq!(refusal(&value).code(), ErrorCode::UnsupportedVersion);
}

#[test]
fn a_document_with_no_pages_or_too_many_is_refused() {
    assert_eq!(refusal(&document(vec![])).code(), ErrorCode::LimitPages);
    let pages = vec![page(vec![]); MAX_PAGES + 1];
    assert_eq!(refusal(&document(pages)).code(), ErrorCode::LimitPages);
    let pages = vec![page(vec![]); MAX_PAGES];
    RenderDocument::from_json(document(pages).to_string().as_bytes())
        .expect("the page limit itself is allowed");
}

#[test]
fn too_many_images_are_refused() {
    let per_page = 500;
    let pages: Vec<Value> = (0..=MAX_IMAGES / per_page)
        .map(|_| page(vec![image("a.jpg"); per_page]))
        .collect();
    assert_eq!(pages.len() * per_page, MAX_IMAGES + per_page);
    assert_eq!(refusal(&document(pages)).code(), ErrorCode::LimitImages);
    let pages: Vec<Value> = (0..MAX_IMAGES / per_page)
        .map(|_| page(vec![image("a.jpg"); per_page]))
        .collect();
    RenderDocument::from_json(document(pages).to_string().as_bytes())
        .expect("the image limit itself is allowed");
}

#[test]
fn a_text_over_the_limit_names_its_item() {
    let long = "x".repeat(MAX_TEXT_CHARS + 1);
    let err = refusal(&document(vec![page(vec![text("ok"), text(&long)])]));
    assert_eq!(
        (err.code(), err.page(), err.item()),
        (ErrorCode::LimitTextChars, Some(1), Some(1))
    );
    let exact = "é".repeat(MAX_TEXT_CHARS);
    RenderDocument::from_json(
        document(vec![page(vec![text(&exact)])])
            .to_string()
            .as_bytes(),
    )
    .expect("2,000 characters are allowed, counted as characters and not as bytes");
}

#[test]
fn a_path_that_leaves_the_input_folder_is_refused() {
    for file in [
        "../secret.jpg",
        "a/../../b.jpg",
        "/etc/passwd",
        "",
        "dir/..",
    ] {
        let mut value = good();
        value["pages"][0]["items"][1]["image"]["file"] = json!(file);
        let err = refusal(&value);
        assert_eq!(
            (err.code(), err.item(), err.file_name()),
            (ErrorCode::BadPath, Some(1), Some(file)),
            "{file}"
        );
    }
    let mut value = good();
    value["pages"][0]["items"][1]["image"]["file"] = json!("sub/p001.jpg");
    RenderDocument::from_json(value.to_string().as_bytes())
        .expect("a relative path inside the folder");
}

#[test]
fn an_unknown_font_standard_or_alignment_is_refused() {
    let mut value = good();
    value["pages"][0]["items"][2]["text"]["font"] = json!("comic");
    assert_eq!(refusal(&value).code(), ErrorCode::UnknownFont);

    let mut value = good();
    value["pages"][0]["items"][2]["text"]["align"] = json!("justify");
    assert_eq!(refusal(&value).code(), ErrorCode::BadAlign);

    for (standard, intent) in [
        ("pdf_a", json!(null)),
        ("pdf_x4", json!(null)),
        ("pdf_plain", json!("fogra39")),
        ("pdf_x4", json!("swop")),
    ] {
        let mut value = good();
        value["standard"] = json!(standard);
        value["output_intent"] = intent;
        assert_eq!(
            refusal(&value).code(),
            ErrorCode::UnknownStandard,
            "{standard}"
        );
    }
    let mut value = good();
    value["standard"] = json!("pdf_plain");
    value["output_intent"] = json!(null);
    RenderDocument::from_json(value.to_string().as_bytes())
        .expect("a plain document has no output intent");
}

#[test]
fn a_colour_that_is_not_rrggbb_is_refused() {
    for colour in [
        "#fff",
        "#11223344",
        "red",
        "transparent",
        "#gggggg",
        "1f2328",
        "#1f232",
        "#ÿÿÿÿ",
    ] {
        let mut value = good();
        value["pages"][0]["items"][0]["shape"]["fill"] = json!(colour);
        assert_eq!(
            refusal(&value).code(),
            ErrorCode::BadColour,
            "fill {colour}"
        );
        let mut value = good();
        value["pages"][0]["items"][2]["text"]["colour"] = json!(colour);
        assert_eq!(
            refusal(&value).code(),
            ErrorCode::BadColour,
            "text {colour}"
        );
    }
    let mut value = good();
    value["pages"][0]["items"][0]["shape"]["stroke"] = json!("#00000080");
    value["pages"][0]["items"][0]["shape"]["stroke_pt"] = json!(0.5);
    assert_eq!(refusal(&value).code(), ErrorCode::BadColour);
}

#[test]
fn boxes_and_sizes_must_make_sense() {
    let mut cases: Vec<(&str, Value)> = Vec::new();
    let mut v = good();
    v["pages"][0]["media_mm"] = json!([0.0, 222.0]);
    cases.push(("empty media", v));
    let mut v = good();
    v["pages"][0]["trim_mm"] = json!([3.0, 3.0, 300.0, 219.0]);
    cases.push(("trim outside bleed", v));
    let mut v = good();
    v["pages"][0]["bleed_mm"] = json!([-1.0, 0.0, 216.0, 222.0]);
    cases.push(("bleed outside media", v));
    let mut v = good();
    *first_item(&mut v) = json!({"image": {"file": "a.jpg", "box_mm": [10.0, 10.0, 10.0, 20.0]}});
    cases.push(("empty image box", v));
    let mut v = good();
    v["pages"][0]["items"][2]["text"]["size_pt"] = json!(0.0);
    cases.push(("zero size", v));
    let mut v = good();
    v["pages"][0]["items"][2]["text"]["min_size_pt"] = json!(20.0);
    cases.push(("min above size", v));
    let mut v = good();
    v["pages"][0]["items"][0]["shape"]["stroke"] = json!("#000000");
    cases.push(("stroke with no width", v));
    for (name, value) in cases {
        assert_eq!(refusal(&value).code(), ErrorCode::BadGeometry, "{name}");
    }
}

#[test]
fn the_title_and_the_creation_time_must_be_real() {
    let mut value = good();
    value["title"] = json!(" ");
    assert_eq!(refusal(&value).code(), ErrorCode::BadDocument);
    for created in [
        "2026-12-04 10:15:00",
        "2026-12-04T10:15:00+01:00",
        "2026-02-30T10:15:00Z",
        "2026-12-04T24:00:00Z",
        "1969-12-31T23:59:59Z",
    ] {
        let mut value = good();
        value["created"] = json!(created);
        assert_eq!(refusal(&value).code(), ErrorCode::BadTimestamp, "{created}");
    }
    let mut value = good();
    value["created"] = json!("2028-02-29T00:00:00Z");
    RenderDocument::from_json(value.to_string().as_bytes()).expect("29 February of a leap year");
}

#[test]
fn the_json_error_is_one_line_with_the_item() {
    let mut value = good();
    value["pages"][0]["items"][1]["image"]["file"] = json!("../x.jpg");
    let line = refusal(&value).to_json();
    assert!(!line.contains('\n'));
    let parsed: Value = serde_json::from_str(&line).expect("one JSON value");
    assert_eq!(parsed["error"]["code"], "bad_path");
    assert_eq!(parsed["error"]["page"], 1);
    assert_eq!(parsed["error"]["item"], 1);
    assert_eq!(parsed["error"]["file"], "../x.jpg");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty())
    );
}

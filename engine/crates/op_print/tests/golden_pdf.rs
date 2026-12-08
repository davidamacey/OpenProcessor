//! The PDFs the writer produces, read back with lopdf: each image stream is the crop file byte for byte, the three
//! boxes follow the document, the report lists what was placed, a PDF/X-4 file carries the identification and nothing
//! else of krilla's file changed, and every refusal that needs a file answers its JSON error and writes no output.
//! The eight rules of `INTERFACE.md` section 8 are applied to the program's own output by
//! `tests/native/test_op_print_golden.py`.

use std::fs;
use std::path::PathBuf;

use lopdf::Object;
use op_print::document::{MAX_IMAGE_BYTES, RenderDocument};
use op_print::pdf::{Inputs, write_file, write_pdf};
use op_print::report::{ErrorCode, PrintError};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const LANDSCAPE: &str = "crop_landscape.jpg"; // 600 x 400 pixels
const SQUARE: &str = "crop_square.jpg"; // 400 x 400
const PORTRAIT: &str = "crop_portrait.jpg"; // 340 x 425

fn inputs() -> Inputs {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    Inputs {
        input_dir: root.join("tests/fixtures"),
        fonts_dir: root.join("assets/fonts"),
        profiles_dir: root.join("assets/profiles"),
    }
}

fn shape(box_mm: [f64; 4], fill: &str) -> Value {
    json!({"shape": {"box_mm": box_mm, "fill": fill, "stroke": null, "stroke_pt": 0.0}})
}

fn image(file: &str, box_mm: [f64; 4]) -> Value {
    json!({"image": {"file": file, "box_mm": box_mm}})
}

fn text(body: &str, box_mm: [f64; 4], size_pt: f64, min_size_pt: f64) -> Value {
    json!({"text": {"text": body, "box_mm": box_mm, "font": "sans", "size_pt": size_pt,
                    "min_size_pt": min_size_pt, "align": "left", "colour": "#1f2328"}})
}

/// A 206 x 206 mm page with 3 mm of bleed.
fn page(items: Vec<Value>) -> Value {
    json!({"media_mm": [206.0, 206.0], "trim_mm": [3.0, 3.0, 203.0, 203.0], "bleed_mm": [0.0, 0.0, 206.0, 206.0],
           "items": items})
}

fn document(standard: &str, pages: Vec<Value>) -> RenderDocument {
    let intent = if standard == "pdf_x4" {
        json!("fogra39")
    } else {
        Value::Null
    };
    let value = json!({"version": 1, "standard": standard, "output_intent": intent, "title": "Summer in Lisbon",
                       "created": "2026-12-04T10:15:00Z", "pages": pages});
    RenderDocument::from_json(value.to_string().as_bytes()).expect("a valid test document")
}

/// Three pages: a full-bleed photo, four placements of three photos with a caption, and running text.
fn book(standard: &str) -> RenderDocument {
    document(
        standard,
        vec![
            page(vec![
                image(LANDSCAPE, [0.0, 0.0, 206.0, 137.333_333_333_3]),
                text("Full bleed", [20.0, 150.0, 186.0, 170.0], 20.0, 8.0),
            ]),
            page(vec![
                shape([0.0, 0.0, 206.0, 206.0], "#ffffff"),
                image(LANDSCAPE, [20.0, 20.0, 90.0, 66.666_666_666_7]),
                image(SQUARE, [110.0, 20.0, 180.0, 90.0]),
                image(PORTRAIT, [20.0, 100.0, 64.8, 156.0]),
                image(LANDSCAPE, [110.0, 100.0, 170.0, 140.0]),
                text("Alfama, June 14", [20.0, 170.0, 186.0, 185.0], 11.0, 8.0),
            ]),
            page(vec![text(
                &"Fern and Ola walked the Alfama hills. ".repeat(6),
                [25.0, 30.0, 181.0, 100.0],
                11.0,
                8.0,
            )]),
        ],
    )
}

fn lopdf_of(bytes: &[u8]) -> lopdf::Document {
    lopdf::Document::load_mem(bytes).expect("lopdf reads the file")
}

fn sha(bytes: &[u8]) -> Vec<u8> {
    Sha256::digest(bytes).to_vec()
}

fn name_of(object: &Object, key: &[u8]) -> Option<String> {
    let dict = object
        .as_dict()
        .ok()
        .or_else(|| object.as_stream().ok().map(|s| &s.dict))?;
    dict.get(key)
        .ok()
        .and_then(|v| v.as_name().ok())
        .map(|n| String::from_utf8_lossy(n).into_owned())
}

#[test]
fn every_image_stream_is_the_crop_file_byte_for_byte() {
    let written = write_pdf(&book("pdf_plain"), &inputs()).expect("a PDF");
    let pdf = lopdf_of(&written.bytes);

    let files: Vec<Vec<u8>> = [LANDSCAPE, SQUARE, PORTRAIT]
        .iter()
        .map(|name| sha(&fs::read(inputs().input_dir.join(name)).expect("fixture")))
        .collect();
    let mut found = Vec::new();
    for object in pdf.objects.values() {
        if name_of(object, b"Subtype").as_deref() == Some("Image") {
            let stream = object.as_stream().expect("an image is a stream");
            assert_eq!(
                stream.dict.get(b"Filter").and_then(Object::as_name).ok(),
                Some(&b"DCTDecode"[..])
            );
            found.push(sha(&stream.content));
        }
    }
    found.sort();
    let mut want = files;
    want.sort();
    assert_eq!(
        found, want,
        "one image stream per distinct crop, each equal to its file"
    );
}

fn box_of(page: &lopdf::Dictionary, key: &[u8]) -> [f64; 4] {
    let array = page
        .get(key)
        .and_then(Object::as_array)
        .unwrap_or_else(|_| panic!("the page has a {key:?}"));
    let value = |at: usize| f64::from(array[at].as_float().expect("a number"));
    [value(0), value(1), value(2), value(3)]
}

#[test]
fn the_three_boxes_follow_the_document_from_the_bottom_left() {
    let written = write_pdf(&book("pdf_plain"), &inputs()).expect("a PDF");
    let pdf = lopdf_of(&written.bytes);
    let tolerance_pt = 0.01 * 72.0 / 25.4;
    let pt = |mm: f64| mm * 72.0 / 25.4;
    assert_eq!(pdf.get_pages().len(), 3);
    for id in pdf.get_pages().values() {
        let page = pdf.get_dictionary(*id).expect("a page");
        // media 206 x 206 mm; trim [3, 3, 203, 203] and bleed [0, 0, 206, 206] from the top-left.
        let expected = [
            (&b"MediaBox"[..], [0.0, 0.0, 206.0, 206.0]),
            (&b"BleedBox"[..], [0.0, 0.0, 206.0, 206.0]),
            (&b"TrimBox"[..], [3.0, 3.0, 203.0, 203.0]),
        ];
        for (key, mm) in expected {
            let got = box_of(page, key);
            let want = [pt(mm[0]), pt(206.0 - mm[3]), pt(mm[2]), pt(206.0 - mm[1])];
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w).abs() < tolerance_pt,
                    "{key:?}: {got:?} against {want:?}"
                );
            }
        }
    }
}

#[test]
fn the_report_lists_each_image_with_its_size_and_resolution() {
    let written = write_pdf(&book("pdf_plain"), &inputs()).expect("a PDF");
    let report = &written.report;
    assert_eq!(
        (report.pages, report.bytes),
        (3, written.bytes.len() as u64)
    );
    assert_eq!(report.images.len(), 5);
    let first = &report.images[0];
    assert_eq!(
        (first.page, first.item, first.file.as_str()),
        (1, 0, LANDSCAPE)
    );
    assert_eq!((first.pixel_width, first.pixel_height), (600, 400));
    // 600 pixels over 206 mm
    assert!(
        (first.ppi - 600.0 / (206.0 / 25.4)).abs() < 0.01,
        "{}",
        first.ppi
    );
    let portrait = &report.images[3];
    assert_eq!(
        (portrait.file.as_str(), portrait.pixel_height),
        (PORTRAIT, 425)
    );
    // the long side of a portrait is its height: 425 pixels over 56 mm
    assert!(
        (portrait.ppi - 425.0 / (56.0 / 25.4)).abs() < 0.01,
        "{}",
        portrait.ppi
    );
}

#[test]
fn a_plain_document_has_no_output_intent_and_no_xmp() {
    let written = write_pdf(&book("pdf_plain"), &inputs()).expect("a PDF");
    assert!(written.bytes.starts_with(b"%PDF-1.6"));
    let pdf = lopdf_of(&written.bytes);
    let catalog = pdf.catalog().expect("a catalog");
    assert!(catalog.get(b"OutputIntents").is_err());
    assert!(catalog.get(b"Metadata").is_err());
    assert!(pdf.trailer.get(b"ID").is_ok());
}

#[test]
fn the_same_document_gives_the_same_bytes() {
    let first = write_pdf(&book("pdf_plain"), &inputs()).expect("a PDF");
    let second = write_pdf(&book("pdf_plain"), &inputs()).expect("a PDF");
    assert_eq!(first.bytes, second.bytes);
}

fn string_of(object: &Object) -> String {
    String::from_utf8_lossy(object.as_str().expect("a string")).into_owned()
}

fn xmp_of(pdf: &lopdf::Document) -> String {
    let catalog = pdf.catalog().expect("a catalog");
    let id = catalog
        .get(b"Metadata")
        .and_then(Object::as_reference)
        .expect("a Metadata stream");
    let stream = pdf
        .get_object(id)
        .and_then(Object::as_stream)
        .expect("a stream");
    String::from_utf8(stream.content.clone()).expect("the XMP packet is UTF-8")
}

fn xmp_value(xmp: &str, tag: &str) -> String {
    let open = format!("<{tag}>");
    let from = xmp
        .find(&open)
        .unwrap_or_else(|| panic!("{tag} is in the packet"))
        + open.len();
    let to = from + xmp[from..].find("</").expect("a closing tag");
    xmp[from..to].to_owned()
}

#[test]
fn a_pdf_x4_file_carries_one_output_intent_with_its_profile() {
    let written = write_pdf(&book("pdf_x4"), &inputs()).expect("a PDF");
    assert!(written.bytes.starts_with(b"%PDF-1.6"));
    let pdf = lopdf_of(&written.bytes);
    let intents = pdf
        .catalog()
        .and_then(|c| c.get(b"OutputIntents"))
        .and_then(Object::as_array)
        .expect("OutputIntents");
    assert_eq!(intents.len(), 1);
    let intent = pdf
        .dereference(&intents[0])
        .and_then(|(_, o)| o.as_dict())
        .expect("an intent");
    assert_eq!(
        intent.get(b"S").and_then(Object::as_name).ok(),
        Some(&b"GTS_PDFX"[..])
    );
    for (key, want) in [
        (&b"OutputConditionIdentifier"[..], "FOGRA39"),
        (b"RegistryName", "http://www.color.org"),
        (b"OutputCondition", "Coated FOGRA39 (ISO 12647-2:2004)"),
        (b"Info", "FOGRA39L Coated"),
    ] {
        assert_eq!(string_of(intent.get(key).expect("a key")), want);
    }
    let profile = intent
        .get(b"DestOutputProfile")
        .and_then(Object::as_reference)
        .expect("a profile reference");
    let stream = pdf
        .get_object(profile)
        .and_then(Object::as_stream)
        .expect("the profile stream");
    assert_eq!(stream.dict.get(b"N").and_then(Object::as_i64).ok(), Some(4));
    let file =
        fs::read(inputs().profiles_dir.join("FOGRA39L_coated.icc")).expect("the profile file");
    assert_eq!(stream.content, file, "the profile is embedded unchanged");
}

#[test]
fn the_info_dictionary_and_the_trailer_identify_the_file() {
    let written = write_pdf(&book("pdf_x4"), &inputs()).expect("a PDF");
    let pdf = lopdf_of(&written.bytes);
    let info = pdf
        .trailer
        .get(b"Info")
        .and_then(Object::as_reference)
        .expect("Info");
    let info = pdf.get_dictionary(info).expect("an Info dictionary");
    assert_eq!(
        string_of(info.get(b"GTS_PDFXVersion").expect("the version key")),
        "PDF/X-4"
    );
    assert_eq!(
        info.get(b"Trapped").and_then(Object::as_name).ok(),
        Some(&b"False"[..])
    );
    assert_eq!(
        info.get(b"Title").map(string_of).expect("a title"),
        "Summer in Lisbon"
    );
    assert!(pdf.trailer.get(b"ID").is_ok());
}

#[test]
fn the_xmp_packet_has_every_key_of_the_rule() {
    let written = write_pdf(&book("pdf_x4"), &inputs()).expect("a PDF");
    let xmp = xmp_of(&lopdf_of(&written.bytes));
    assert_eq!(xmp_value(&xmp, "pdfxid:GTS_PDFXVersion"), "PDF/X-4");
    assert_eq!(xmp_value(&xmp, "pdf:Trapped"), "False");
    assert_eq!(xmp_value(&xmp, "xmpMM:RenditionClass"), "default");
    assert_eq!(xmp_value(&xmp, "xmpMM:VersionID"), "1");
    for tag in ["xmp:CreateDate", "xmp:ModifyDate", "xmp:MetadataDate"] {
        assert_eq!(xmp_value(&xmp, tag), "2026-12-04T10:15:00Z", "{tag}");
    }
    assert!(xmp.contains("Summer in Lisbon"), "dc:title");
    assert!(xmp.contains("xmpMM:DocumentID") && xmp.contains("xmpMM:InstanceID"));
}

#[test]
fn the_document_id_follows_the_document_and_differs_from_the_instance_id() {
    let id = |doc: &RenderDocument| {
        let xmp = xmp_of(&lopdf_of(&write_pdf(doc, &inputs()).expect("a PDF").bytes));
        (
            xmp_value(&xmp, "xmpMM:DocumentID"),
            xmp_value(&xmp, "xmpMM:InstanceID"),
        )
    };
    let (document, instance) = id(&book("pdf_x4"));
    assert!(document.starts_with("uuid:") && instance.starts_with("uuid:"));
    assert_ne!(document, instance);
    assert_eq!(
        id(&book("pdf_x4")),
        (document.clone(), instance),
        "the same document gives the same ids"
    );
    let other = self::document(
        "pdf_x4",
        vec![page(vec![text(
            "Another book",
            [20.0, 20.0, 100.0, 40.0],
            12.0,
            8.0,
        )])],
    );
    assert_ne!(id(&other).0, document);
}

#[test]
fn the_identification_changes_nothing_else_of_the_file() {
    let plain = lopdf_of(
        &write_pdf(&book("pdf_plain"), &inputs())
            .expect("plain")
            .bytes,
    );
    let x4 = lopdf_of(&write_pdf(&book("pdf_x4"), &inputs()).expect("x4").bytes);
    let root = plain
        .trailer
        .get(b"Root")
        .and_then(Object::as_reference)
        .expect("Root");
    let info = plain
        .trailer
        .get(b"Info")
        .and_then(Object::as_reference)
        .expect("Info");
    let mut compared = 0;
    for (id, object) in &plain.objects {
        if *id == root || *id == info {
            continue;
        }
        assert_eq!(x4.objects.get(id), Some(object), "object {id:?} changed");
        compared += 1;
    }
    assert!(
        compared > 10,
        "page, content, font and image objects were compared"
    );
    assert_eq!(
        x4.objects.len(),
        plain.objects.len() + 3,
        "a packet, a profile and an intent were added"
    );
    assert_eq!(x4.get_pages().len(), plain.get_pages().len());
}

#[test]
fn a_pdf_x4_document_needs_a_cmyk_output_profile() {
    let folder = tempfile::tempdir().expect("a folder");
    let none = Inputs {
        profiles_dir: folder.path().to_path_buf(),
        ..inputs()
    };
    let err = write_pdf(&book("pdf_x4"), &none).expect_err("no profile");
    assert_eq!(
        (err.code(), err.file_name()),
        (ErrorCode::ProfileMissing, Some("FOGRA39L_coated.icc"))
    );

    fs::write(folder.path().join("FOGRA39L_coated.icc"), vec![0_u8; 400]).expect("write");
    let err = write_pdf(&book("pdf_x4"), &none).expect_err("not an ICC profile");
    assert_eq!(err.code(), ErrorCode::ProfileMissing);
    write_pdf(&book("pdf_plain"), &none).expect("a plain document needs no profile");
}

#[test]
fn the_report_names_texts_that_were_shrunk_cut_or_had_characters_left_out() {
    let long = "A caption that is much too long for a box of this size. ".repeat(12);
    let doc = document(
        "pdf_plain",
        vec![page(vec![
            text("Zoë 日本", [20.0, 20.0, 180.0, 40.0], 11.0, 8.0),
            text(&long, [20.0, 60.0, 120.0, 72.0], 14.0, 8.0),
            text("Fits", [20.0, 100.0, 120.0, 115.0], 11.0, 8.0),
        ])],
    );
    let report = write_pdf(&doc, &inputs()).expect("a PDF").report;

    assert_eq!(report.texts_unprintable.len(), 1);
    let unprintable = &report.texts_unprintable[0];
    assert_eq!(
        (
            unprintable.page,
            unprintable.item,
            unprintable.characters.as_str()
        ),
        (1, 0, "日本")
    );
    assert_eq!(report.texts_shrunk.len(), 1);
    let shrunk = &report.texts_shrunk[0];
    assert_eq!(
        (shrunk.page, shrunk.item, shrunk.from_pt, shrunk.to_pt),
        (1, 1, 14.0, 8.0)
    );
    assert_eq!(report.texts_cut.len(), 1);
    let cut = &report.texts_cut[0];
    assert_eq!((cut.page, cut.item, cut.size_pt), (1, 1, 8.0));
    assert!(0 < cut.kept_chars && cut.kept_chars < cut.total_chars);
}

mod refusals_with_files {
    use super::*;

    fn refused(doc: &RenderDocument, inputs: &Inputs) -> PrintError {
        write_pdf(doc, inputs).expect_err("the document must be refused")
    }

    fn one_image(box_mm: [f64; 4]) -> RenderDocument {
        document("pdf_plain", vec![page(vec![image(LANDSCAPE, box_mm)])])
    }

    #[test]
    fn an_image_one_percent_off_its_box_is_refused_and_half_a_percent_is_not() {
        // 600 x 400 is 1.5; a 100 x 66 mm box is 1.515, one percent off.
        let err = refused(&one_image([10.0, 10.0, 110.0, 76.0]), &inputs());
        assert_eq!(
            (err.code(), err.file_name(), err.page(), err.item()),
            (ErrorCode::ImageAspect, Some(LANDSCAPE), Some(1), Some(0))
        );
        // 100 x 66.8 mm is 1.497, 0.2 percent off.
        write_pdf(&one_image([10.0, 10.0, 110.0, 76.8]), &inputs()).expect("within the tolerance");
    }

    #[test]
    fn a_refused_document_leaves_no_output_file() {
        let folder = tempfile::tempdir().expect("a folder");
        let output = folder.path().join("book.pdf");
        let err = write_file(&one_image([10.0, 10.0, 110.0, 76.0]), &inputs(), &output)
            .expect_err("refused");
        assert_eq!(err.code(), ErrorCode::ImageAspect);
        assert!(!output.exists());
        assert_eq!(
            fs::read_dir(folder.path()).expect("listing").count(),
            0,
            "no partial file either"
        );
        write_file(&book("pdf_plain"), &inputs(), &output).expect("a good document is written");
        assert!(output.is_file());
    }

    #[test]
    fn a_missing_image_a_missing_font_and_a_missing_profile_are_named() {
        let doc = document(
            "pdf_plain",
            vec![page(vec![image("absent.jpg", [0.0, 0.0, 30.0, 20.0])])],
        );
        let err = refused(&doc, &inputs());
        assert_eq!(
            (err.code(), err.file_name()),
            (ErrorCode::ImageMissing, Some("absent.jpg"))
        );

        let folder = tempfile::tempdir().expect("a folder");
        let no_fonts = Inputs {
            fonts_dir: folder.path().to_path_buf(),
            ..inputs()
        };
        let err = refused(&book("pdf_plain"), &no_fonts);
        assert_eq!(
            (err.code(), err.file_name()),
            (ErrorCode::FontMissing, Some("NotoSans-Regular.ttf"))
        );
    }

    #[test]
    fn a_file_that_is_not_a_jpeg_is_refused() {
        let folder = tempfile::tempdir().expect("a folder");
        fs::write(folder.path().join("fake.jpg"), b"not a jpeg at all").expect("write");
        let doc = document(
            "pdf_plain",
            vec![page(vec![image("fake.jpg", [0.0, 0.0, 30.0, 20.0])])],
        );
        let err = refused(
            &doc,
            &Inputs {
                input_dir: folder.path().to_path_buf(),
                ..inputs()
            },
        );
        assert_eq!(
            (err.code(), err.file_name()),
            (ErrorCode::ImageInvalid, Some("fake.jpg"))
        );
    }

    #[test]
    fn a_link_that_leaves_the_input_folder_is_refused() {
        let folder = tempfile::tempdir().expect("a folder");
        let outside = tempfile::tempdir().expect("a folder");
        fs::copy(
            inputs().input_dir.join(LANDSCAPE),
            outside.path().join("outside.jpg"),
        )
        .expect("copy");
        std::os::unix::fs::symlink(
            outside.path().join("outside.jpg"),
            folder.path().join("link.jpg"),
        )
        .expect("link");
        let doc = document(
            "pdf_plain",
            vec![page(vec![image("link.jpg", [0.0, 0.0, 30.0, 20.0])])],
        );
        let err = refused(
            &doc,
            &Inputs {
                input_dir: folder.path().to_path_buf(),
                ..inputs()
            },
        );
        assert_eq!(
            (err.code(), err.file_name()),
            (ErrorCode::BadPath, Some("link.jpg"))
        );
    }

    #[test]
    fn more_image_bytes_than_the_limit_are_refused_before_any_file_is_read() {
        let folder = tempfile::tempdir().expect("a folder");
        let big = fs::File::create(folder.path().join("big.jpg")).expect("create");
        big.set_len(MAX_IMAGE_BYTES + 1).expect("a sparse file");
        let doc = document(
            "pdf_plain",
            vec![page(vec![image("big.jpg", [0.0, 0.0, 30.0, 20.0])])],
        );
        let err = refused(
            &doc,
            &Inputs {
                input_dir: folder.path().to_path_buf(),
                ..inputs()
            },
        );
        assert_eq!(err.code(), ErrorCode::LimitImageBytes);
    }
}

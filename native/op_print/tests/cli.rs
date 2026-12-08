//! The `op-print` binary itself: its two commands, the one JSON line each prints, the exit codes, and the
//! refusals of a command line and of a traversal path. The program runs with an empty environment.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn op_print(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_op-print"))
        .args(args)
        .env_clear()
        .output()
        .expect("the program starts")
}

fn one_json_line(output: &Output) -> Value {
    let text = String::from_utf8(output.stdout.clone()).expect("UTF-8 on stdout");
    assert_eq!(
        text.lines().count(),
        1,
        "exactly one line on stdout: {text:?}"
    );
    serde_json::from_str(&text).expect("the line is JSON")
}

fn error_code(output: &Output) -> String {
    one_json_line(output)["error"]["code"]
        .as_str()
        .expect("an error code")
        .to_owned()
}

fn s(path: &Path) -> &str {
    path.to_str().expect("a UTF-8 path")
}

fn document(file: &str) -> Value {
    json!({"version": 1, "standard": "pdf_plain", "output_intent": null, "title": "Summer in Lisbon",
           "created": "2026-12-04T10:15:00Z",
           "pages": [{"media_mm": [206.0, 206.0], "trim_mm": [0.0, 0.0, 206.0, 206.0],
                      "bleed_mm": [0.0, 0.0, 206.0, 206.0],
                      "items": [{"image": {"file": file, "box_mm": [0.0, 0.0, 206.0, 137.333_333_333_3]}}]}]})
}

struct Run {
    dir: tempfile::TempDir,
}

impl Run {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().expect("a temp dir"),
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn pdf(&self, document: &Value) -> Output {
        fs::write(self.path("doc.json"), document.to_string()).expect("the document");
        op_print(&[
            "pdf",
            "--document",
            s(&self.path("doc.json")),
            "--input",
            s(&root().join("tests/fixtures")),
            "--fonts",
            s(&root().join("assets/fonts")),
            "--profiles",
            s(&root().join("assets/profiles")),
            "--output",
            s(&self.path("out.pdf")),
        ])
    }

    fn tag(&self, names: &Value) -> Output {
        fs::write(
            self.path("list.json"),
            json!({"version": 1, "files": names}).to_string(),
        )
        .expect("the list");
        fs::create_dir_all(self.path("tagged")).expect("the output folder");
        op_print(&[
            "tag-jpeg",
            "--list",
            s(&self.path("list.json")),
            "--input",
            s(&root().join("tests/fixtures")),
            "--profiles",
            s(&root().join("assets/profiles")),
            "--output",
            s(&self.path("tagged")),
        ])
    }
}

#[test]
fn the_version_is_printed_and_the_exit_is_zero() {
    let out = op_print(&["--version"]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).starts_with("op-print "));
}

#[test]
fn pdf_writes_the_file_and_prints_one_report_line() {
    let run = Run::new();
    let out = run.pdf(&document("crop_landscape.jpg"));
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let report = one_json_line(&out);
    assert_eq!(report["pages"], 1);
    assert_eq!(report["images"][0]["file"], "crop_landscape.jpg");
    let pdf = fs::read(run.path("out.pdf")).expect("the PDF");
    assert!(pdf.starts_with(b"%PDF-"));
    assert_eq!(report["bytes"], pdf.len());
}

#[test]
fn tag_jpeg_writes_the_files_and_prints_one_report_line() {
    let run = Run::new();
    let out = run.tag(&json!(["crop_portrait.jpg", "crop_square.jpg"]));
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let report = one_json_line(&out);
    assert_eq!(report["files"][1]["file"], "crop_square.jpg");
    for name in ["crop_portrait.jpg", "crop_square.jpg"] {
        assert!(run.path("tagged").join(name).is_file());
    }
}

#[test]
fn a_missing_argument_is_one_json_error_and_exit_two() {
    let out = op_print(&["pdf", "--document", "x.json"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(error_code(&out), "bad_arguments");
    let out = op_print(&["tag-jpeg"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(error_code(&out), "bad_arguments");
}

#[test]
fn no_command_and_an_unknown_command_and_an_unknown_option_are_refused() {
    for args in [vec![], vec!["print"], vec!["pdf", "--colour", "red"]] {
        let out = op_print(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert_eq!(error_code(&out), "bad_arguments", "{args:?}");
    }
}

#[test]
fn a_traversal_path_is_bad_path_naming_the_item_and_no_file_is_written() {
    let run = Run::new();
    let out = run.pdf(&document("../crop_landscape.jpg"));
    assert_eq!(out.status.code(), Some(1));
    let error = one_json_line(&out)["error"].clone();
    assert_eq!(error["code"], "bad_path");
    assert_eq!(
        (error["page"].as_u64(), error["item"].as_u64()),
        (Some(1), Some(0))
    );
    assert!(!run.path("out.pdf").exists());
}

#[test]
fn a_traversal_name_in_the_tag_list_is_bad_path_and_nothing_is_written() {
    let run = Run::new();
    let out = run.tag(&json!(["../crop_square.jpg"]));
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(error_code(&out), "bad_path");
    assert_eq!(fs::read_dir(run.path("tagged")).expect("folder").count(), 0);
}

#[test]
fn a_file_that_cannot_be_read_is_a_json_error_not_a_crash() {
    let out = op_print(&[
        "pdf",
        "--document",
        "/nonexistent/doc.json",
        "--input",
        "/nonexistent",
        "--fonts",
        "/nonexistent",
        "--profiles",
        "/nonexistent",
        "--output",
        "/nonexistent/out.pdf",
    ]);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(error_code(&out), "bad_document");
}

#[test]
fn a_document_past_the_size_bound_is_refused_unread() {
    let run = Run::new();
    let big = fs::File::create(run.path("doc.json")).expect("a file");
    big.set_len((64 << 20) + 1).expect("a sparse file");
    let out = op_print(&[
        "pdf",
        "--document",
        s(&run.path("doc.json")),
        "--input",
        s(&root().join("tests/fixtures")),
        "--fonts",
        s(&root().join("assets/fonts")),
        "--profiles",
        s(&root().join("assets/profiles")),
        "--output",
        s(&run.path("out.pdf")),
    ]);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(error_code(&out), "bad_document");
}

fn ground(request: &Value) -> Output {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("ground.json");
    fs::write(&path, request.to_string()).expect("the request");
    op_print(&[
        "ground",
        "--request",
        s(&path),
        "--input",
        s(&root().join("tests/fixtures")),
    ])
}

fn region(file: &str, cols: u32, rows: u32) -> Value {
    json!({"file": file, "left": 0.1, "top": 0.5, "right": 0.9, "bottom": 1.0, "cols": cols, "rows": rows})
}

#[test]
fn ground_prints_one_grid_of_luminances_per_region_in_request_order() {
    let out = ground(&json!({"version": 1, "regions": [
        region("crop_landscape.jpg", 8, 3), region("crop_portrait.jpg", 2, 2)]}));
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let cells = one_json_line(&out)["cells"].clone();
    assert_eq!(
        [
            cells[0].as_array().map(Vec::len),
            cells[1].as_array().map(Vec::len)
        ],
        [Some(24), Some(4)]
    );
    for value in cells
        .as_array()
        .expect("regions")
        .iter()
        .flat_map(|r| r.as_array().expect("cells"))
    {
        let luminance = value.as_f64().expect("a number");
        assert!((0.0..=1.0).contains(&luminance), "{luminance}");
    }
}

#[test]
fn ground_refuses_what_it_cannot_measure_with_the_code_of_each() {
    let cases = [
        (json!({"version": 2, "regions": []}), "unsupported_version"),
        (
            json!({"version": 1, "regions": [], "extra": 1}),
            "bad_document",
        ),
        (
            json!({"version": 1, "regions": [region("../crop_square.jpg", 2, 2)]}),
            "bad_path",
        ),
        (
            json!({"version": 1, "regions": [region("nowhere.jpg", 2, 2)]}),
            "image_missing",
        ),
        (
            json!({"version": 1, "regions": [region("crop_square.jpg", 0, 2)]}),
            "bad_geometry",
        ),
        (
            json!({"version": 1, "regions": [region("crop_square.jpg", 2, 257)]}),
            "bad_geometry",
        ),
        (
            json!({"version": 1, "regions": [{"file": "crop_square.jpg", "left": 0.9, "top": 0.0,
            "right": 0.1, "bottom": 1.0, "cols": 2, "rows": 2}]}),
            "bad_geometry",
        ),
        (
            json!({"version": 1, "regions": [{"file": "crop_square.jpg", "left": 0.0, "top": 0.0,
            "right": 1.5, "bottom": 1.0, "cols": 2, "rows": 2}]}),
            "bad_geometry",
        ),
    ];
    for (request, code) in cases {
        let out = ground(&request);
        assert_eq!(out.status.code(), Some(1), "{request}");
        assert_eq!(error_code(&out), code, "{request}");
    }
}

#[test]
fn ground_refuses_a_file_that_is_not_a_jpeg() {
    let dir = tempfile::tempdir().expect("a temp dir");
    fs::write(dir.path().join("note.jpg"), b"not a picture").expect("the file");
    fs::write(
        dir.path().join("ground.json"),
        json!({"version": 1, "regions": [region("note.jpg", 2, 2)]}).to_string(),
    )
    .expect("the request");
    let out = op_print(&[
        "ground",
        "--request",
        s(&dir.path().join("ground.json")),
        "--input",
        s(dir.path()),
    ]);
    assert_eq!(error_code(&out), "image_invalid");
}

#[test]
fn ground_refuses_a_request_of_more_cells_than_its_answer_may_hold() {
    let regions: Vec<Value> = (0..40)
        .map(|_| region("crop_square.jpg", 256, 256))
        .collect();
    let out = ground(&json!({"version": 1, "regions": regions}));
    assert_eq!(error_code(&out), "limit_images");
}

//! `yolors bench`: the argument rules, the statistics and the row schema, all on the host. The
//! device rows themselves are the coordinator's window DW1.

use std::path::{Path, PathBuf};
use std::process::Command;

use gpu_nn::net::tune::{TableCard, TuneTable};
use yolors::exec::bench::{
    DEFAULT_BATCHES, Evidence, PSEUDO_RANDOM, Pin, PinError, Row, Stats, parse_batches, sample,
    summarize,
};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_yolors"))
}

#[test]
fn the_default_batches_are_the_plan_sizes() {
    assert_eq!(DEFAULT_BATCHES, [1, 8, 16, 32, 64]);
    assert_eq!(parse_batches("1,8, 16").unwrap(), [1, 8, 16]);
}

#[test]
fn a_bad_batch_list_is_refused_with_the_reason() {
    for bad in ["", "0", "1,,2", "a", "1,1", "-3"] {
        assert!(parse_batches(bad).is_err(), "{bad:?} must be refused");
    }
    let e = parse_batches("1,0").unwrap_err().to_string();
    assert!(e.contains("at least 1"), "{e}");
}

#[test]
fn median_and_percentiles_interpolate_between_ranks() {
    let s = summarize(&[5.0, 1.0, 3.0, 2.0, 4.0]).unwrap();
    assert_eq!(
        s,
        Stats {
            median: 3.0,
            p10: 1.4,
            p90: 4.6
        }
    );
    // even count: the middle two
    assert_eq!(summarize(&[1.0, 2.0]).unwrap().median, 1.5);
    assert!(summarize(&[]).is_err());
    assert!(summarize(&[1.0, f32::NAN]).is_err());
}

#[test]
fn sampling_discards_the_warm_up_and_stops_on_the_first_error() {
    let mut calls = 0;
    let got = sample(3, 4, || {
        calls += 1;
        Ok::<_, String>(calls as f32)
    })
    .unwrap();
    assert_eq!(calls, 7);
    assert_eq!(got, [4.0, 5.0, 6.0, 7.0]);
    let mut n = 0;
    let err = sample(1, 5, || {
        n += 1;
        if n == 3 {
            Err("boom".to_string())
        } else {
            Ok(1.0)
        }
    })
    .unwrap_err();
    assert_eq!(err, "boom");
    assert_eq!(n, 3);
}

#[test]
fn a_row_carries_every_evidence_field() {
    let evidence = Evidence {
        model: "tiny".into(),
        sha256: "ab".repeat(32),
        precision: "fp16".into(),
        device: "RTX A6000".into(),
        compute_capability: "8.6".into(),
        driver: "580.1".into(),
        cudakit: "0.3.0".into(),
        warmup: 10,
        samples: 50,
    };
    let stat = Stats {
        median: 8.0,
        p10: 7.0,
        p90: 9.0,
    };
    let row = Row::new(&evidence, 8, PSEUDO_RANDOM.to_owned(), stat, stat);
    let v = serde_json::to_value(&row).unwrap();
    for key in [
        "model",
        "sha256",
        "precision",
        "batch",
        "input",
        "device",
        "compute_capability",
        "driver",
        "cudakit",
        "warmup",
        "samples",
        "replay_median_ms",
        "replay_p10_ms",
        "replay_p90_ms",
        "replay_ms_per_image",
        "run_median_ms",
        "run_p10_ms",
        "run_p90_ms",
        "run_ms_per_image",
    ] {
        assert!(v.get(key).is_some(), "missing {key}");
    }
    assert!(v.get("fp16_reruns").is_none(), "no FP32 rerun to count");
    assert_eq!(v["replay_ms_per_image"], 1.0);
    assert_eq!(v["batch"], 8);
    assert_eq!(v["input"], "pseudo-random");
}

#[test]
fn the_cudakit_figure_is_the_pinned_one() {
    let manifest =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml")).unwrap();
    let pin = format!(
        "cudakit = {{ version = \"={}\"",
        yolors::exec::bench::CUDAKIT_VERSION
    );
    assert!(manifest.contains(&pin), "workspace pins another cudakit");
}

#[test]
fn the_command_documents_its_fields_and_refuses_bad_arguments() {
    let help = bin().args(["bench", "--help"]).output().unwrap();
    let text = String::from_utf8_lossy(&help.stdout);
    for word in [
        "--batches",
        "--precision",
        "--samples",
        "--warmup",
        "replay_median_ms",
        "fp16_non_finite",
        "--inputs",
        "pseudo-random",
    ] {
        assert!(text.contains(word), "help lacks {word}");
    }
    let bad = bin()
        .args(["bench", "x", "--batches", "0"])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2), "a usage error is clap's 2");
    let msg = String::from_utf8_lossy(&bad.stderr);
    assert!(msg.contains("at least 1"), "{msg}");
}

#[test]
fn a_good_batch_list_gets_past_the_parser_to_the_model() {
    let out = bin()
        .args([
            "bench",
            "/nonexistent-model",
            "--batches",
            "1,8",
            "--precision",
            "fp16",
        ])
        .output()
        .unwrap();
    let msg = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{msg}");
    assert!(msg.starts_with("yolors: "), "{msg}");
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// A pin file as `input_pin.py` writes it: magic, header length, header JSON, `f32` values.
fn write_pin(path: &Path, shape: [usize; 4], values: &[f32]) {
    let header = format!(r#"{{"dtype": "float32", "shape": {shape:?}}}"#);
    let mut blob = b"OPPIN1\0\0".to_vec();
    blob.extend((header.len() as u64).to_le_bytes());
    blob.extend(header.as_bytes());
    for v in values {
        blob.extend(v.to_le_bytes());
    }
    std::fs::write(path, blob).expect("a temporary file is written");
}

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("yolors-bench-inputs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a temporary file is written");
    dir.join(name)
}

#[test]
fn a_pin_the_python_producer_wrote_is_read_into_bytes() {
    let pin = Pin::read(&fixtures().join("pin/coco2_16.f32"), (16, 16)).unwrap();
    assert_eq!(pin.rows(), 3);
    let row = 3 * 16 * 16;
    // 3 rows from 2 photos: the third row is the first again
    let all = pin.batch(3);
    assert_eq!(all.len(), 3 * row);
    assert_eq!(all[..row], all[2 * row..]);
    assert_ne!(all[..row], all[row..2 * row]);
    // the margin of a letterboxed photo is the fill 114
    assert!(all[..row].contains(&114));
}

#[test]
fn a_batch_takes_the_first_rows_and_repeats_a_short_file() {
    let path = tmp("short.f32");
    let values: Vec<f32> = (0..2 * 3 * 2 * 2)
        .map(|i| f32::from(u8::try_from(i * 10).unwrap()) / 255.0)
        .collect();
    write_pin(&path, [2, 3, 2, 2], &values);
    let pin = Pin::read(&path, (2, 2)).unwrap();
    assert_eq!(pin.rows(), 2);
    let want = |rows: &[usize]| -> Vec<u8> {
        rows.iter()
            .flat_map(|r| (0..12).map(move |i| u8::try_from((r * 12 + i) * 10).unwrap()))
            .collect()
    };
    assert_eq!(pin.batch(1), want(&[0]));
    assert_eq!(pin.batch(2), want(&[0, 1]));
    assert_eq!(pin.batch(5), want(&[0, 1, 0, 1, 0]));
    assert_eq!(pin.label(2), "short.f32, 2 rows");
    assert_eq!(pin.label(5), "short.f32, 2 rows repeated to 5");
}

#[test]
fn a_pin_that_is_not_the_models_input_is_refused() {
    let path = tmp("wrong.f32");
    write_pin(&path, [1, 3, 2, 2], &[0.0; 12]);
    let err = Pin::read(&path, (4, 4)).unwrap_err();
    assert!(matches!(err, PinError::Shape { .. }), "{err}");
    assert!(err.to_string().contains("[rows, 3, 4, 4]"), "{err}");

    // a value that is no byte over 255, a short body, a foreign file, a missing file
    write_pin(&path, [1, 3, 1, 1], &[0.5, 0.0, 0.0]);
    let err = Pin::read(&path, (1, 1)).unwrap_err();
    assert!(err.to_string().contains("not a byte over 255"), "{err}");
    write_pin(&path, [1, 3, 1, 1], &[0.0, 0.0]);
    assert!(
        Pin::read(&path, (1, 1))
            .unwrap_err()
            .to_string()
            .contains("bytes of values")
    );
    std::fs::write(&path, b"not a pin at all, sorry").unwrap();
    assert!(
        Pin::read(&path, (1, 1))
            .unwrap_err()
            .to_string()
            .contains("OPPIN1")
    );
    let gone = tmp("gone.f32");
    assert!(matches!(
        Pin::read(&gone, (1, 1)).unwrap_err(),
        PinError::Read { .. }
    ));
}

fn bench_with(inputs: &Path) -> std::process::Output {
    bin()
        .arg("bench")
        .arg(fixtures().join("tiny_detect_v5"))
        .args([
            "--batches",
            "1",
            "--samples",
            "1",
            "--warmup",
            "0",
            "--inputs",
        ])
        .arg(inputs)
        .output()
        .expect("the binary starts")
}

#[test]
fn a_wrong_shape_or_a_missing_inputs_file_is_a_usage_error_before_any_card() {
    // the tiny model takes 3x64x64
    let wrong = tmp("cli_wrong.f32");
    write_pin(&wrong, [1, 3, 32, 32], &vec![0.0; 3 * 32 * 32]);
    let out = bench_with(&wrong);
    let msg = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{msg}");
    assert!(msg.contains("[rows, 3, 64, 64]"), "{msg}");

    let out = bench_with(&tmp("cli_missing.f32"));
    let msg = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{msg}");
    assert!(msg.contains("cli_missing.f32"), "{msg}");
}

#[test]
fn a_good_inputs_file_gets_past_the_pin_check_to_the_card() {
    let good = tmp("cli_good.f32");
    write_pin(&good, [2, 3, 64, 64], &vec![0.0; 2 * 3 * 64 * 64]);
    let out = bench_with(&good);
    let msg = String::from_utf8_lossy(&out.stderr);
    // 0 with a card and the kernels, 1 without: never the pin's 2
    assert_ne!(out.status.code(), Some(2), "{msg}");
    if out.status.success() {
        let row: serde_json::Value =
            serde_json::from_str(String::from_utf8_lossy(&out.stdout).lines().next().unwrap())
                .unwrap();
        assert_eq!(row["input"], "cli_good.f32, 2 rows");
    }
}

fn bench_tiles(tiles: &Path, precision: &str) -> std::process::Output {
    bin()
        .arg("bench")
        .arg(fixtures().join("tiny_detect_v5"))
        .args(["--batches", "1", "--samples", "1", "--warmup", "0"])
        .args(["--precision", precision, "--tiles"])
        .arg(tiles)
        .output()
        .expect("the binary starts")
}

#[test]
fn a_tiles_file_that_is_no_table_is_a_usage_error_before_any_card() {
    // the bare list of rows the format before this one wrote
    let bare = tmp("cli_bare.json");
    std::fs::write(&bare, "[]").expect("a temporary file is written");
    let out = bench_tiles(&bare, "fp16");
    let msg = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{msg}");
    assert!(msg.contains("format 2"), "{msg}");

    let out = bench_tiles(&tmp("cli_no_table.json"), "fp16");
    let msg = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{msg}");
    assert!(msg.contains("cli_no_table.json"), "{msg}");
}

#[test]
fn tiles_for_an_fp32_run_are_a_usage_error() {
    let table = tmp("cli_fp32.json");
    let text = TuneTable::for_card(TableCard {
        name: "A Card".to_owned(),
        compute_capability: "8.6".to_owned(),
    })
    .to_json()
    .expect("json");
    std::fs::write(&table, text).expect("a temporary file is written");
    let out = bench_tiles(&table, "fp32");
    let msg = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{msg}");
    assert!(msg.contains("--precision fp16"), "{msg}");
}

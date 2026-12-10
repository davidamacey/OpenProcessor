//! `yolors bench`: the argument rules, the statistics and the row schema, all on the host. The
//! device rows themselves are the coordinator's window DW1.

use std::process::Command;

use yolors::exec::bench::{
    DEFAULT_BATCHES, Evidence, Row, Stats, parse_batches, sample, summarize,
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
    let row = Row::new(&evidence, 8, stat, stat, 2);
    let v = serde_json::to_value(&row).unwrap();
    for key in [
        "model",
        "sha256",
        "precision",
        "batch",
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
        "fp16_reruns",
    ] {
        assert!(v.get(key).is_some(), "missing {key}");
    }
    assert_eq!(v["replay_ms_per_image"], 1.0);
    assert_eq!(v["fp16_reruns"], 2);
    assert_eq!(v["batch"], 8);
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
        "fp16_reruns",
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

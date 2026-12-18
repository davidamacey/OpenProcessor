//! The precision a one-output network is placed at (plan 09 section 5): the FP16 engine guarded
//! under `auto`, the named precision otherwise, and the OCR networks FP32 under `auto`.

use super::*;
use crate::models::trt::embed::RowsShapes;
use crate::models::trt::ocr;

/// The embedding model `det` with its FP16 and FP32 engines for the card of the fake host, as the
/// install builds them.
fn embedding_with_both_engines() -> (tempfile::TempDir, Folder) {
    let (root, at) = model(None);
    for precision in ["fp16", "fp32"] {
        write_rows_engine_at(&at, "NVIDIA RTX A6000", ("embedding", 1, 8), precision);
    }
    (root, at)
}

fn precision_of(p: &TrtRowsPlacement) -> &str {
    &p.engine.record.build.precision
}

#[test]
fn under_auto_an_encoder_runs_its_fp16_engine_guarded_and_opens_no_other_engine() {
    let f = fixture_card();
    let (s, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let (_both, at) = embedding_with_both_engines();
    let placement = load_embedding(&f, &s, &at).expect("loads on TensorRT");
    assert_eq!(placement.resolution.executor, Executor::TensorRt);
    let p = placement.trt.as_ref().expect("an engine");
    assert_eq!(precision_of(p), "fp16", "compute capability 8.6: FP16");
    assert_eq!(
        placement.lease(),
        Some(rows_lease(&p.engine.record, fixed_tails(p), MAX_BATCH, true).expect("a lease")),
        "the guard's flags are in the lease"
    );
    assert!(p.guard, "an FP16 engine runs with the guard");
    assert_eq!(
        *trt.opened.lock().expect("lock"),
        std::slice::from_ref(&p.engine.dir),
        "one precision per loaded model: the FP32 engine beside it is never opened"
    );
}

#[test]
fn a_named_fp32_runs_the_fp32_engine_with_no_guard() {
    let f = fixture_card();
    let (s, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::Auto),
        encoder_at(PrecisionChoice::Fp32),
    );
    let (_both, at) = embedding_with_both_engines();
    let placement = load_embedding(&f, &s, &at).expect("loads");
    let p = placement.trt.as_ref().expect("an engine");
    assert_eq!(precision_of(p), "fp32");
    assert!(!p.guard);
    assert_eq!(
        placement.lease(),
        Some(rows_lease(&p.engine.record, fixed_tails(p), MAX_BATCH, false).expect("a lease"))
    );
}

#[test]
fn under_auto_a_missing_or_stale_fp16_engine_serves_the_fp32_engine_and_under_fp16_it_refuses() {
    let f = fixture_card();
    // the FP32 engine only: the install built no FP16 one
    let (_only, only_fp32) = model(None);
    write_rows_engine(&only_fp32, "NVIDIA RTX A6000", ("embedding", 1, 8));
    let (auto, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let placement = load_embedding(&f, &auto, &only_fp32).expect("the FP32 engine serves");
    let p = placement.trt.as_ref().expect("an engine");
    assert_eq!((precision_of(p), p.guard), ("fp32", false));
    assert_eq!(
        gauge(&f.metrics),
        "op_frame_engine_model_executor{model=\"det\",executor=\"tensorrt\",reason=\"chosen\"} 1"
    );
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);
    // a stale FP16 engine (another card's) beside a current FP32 one: the same
    let (_stale, mixed) = model(None);
    write_rows_engine_at(
        &mixed,
        "NVIDIA GeForce RTX 3080 Ti",
        ("embedding", 1, 8),
        "fp16",
    );
    write_rows_engine(&mixed, "NVIDIA RTX A6000", ("embedding", 1, 8));
    let placement = load_embedding(&f, &auto, &mixed).expect("the FP32 engine serves");
    assert_eq!(
        precision_of(placement.trt.as_ref().expect("an engine")),
        "fp32"
    );
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);

    // a named fp16 never moves to the FP32 engine: under auto the rust executor, which has the
    // FP16 forms, serves it (its sessions apply the card rule); the placement refuses nothing
    let (named, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::Auto),
        encoder_at(PrecisionChoice::Fp16),
    );
    let placement = load_embedding(&f, &named, &only_fp32).expect("the rust executor serves");
    assert!(placement.trt.is_none(), "not the FP32 engine");
    assert_eq!(placement.resolution.executor, Executor::Rust);
    assert_eq!(placement.resolution.reason, Reason::EngineStale);
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);
    let (strict, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::TensorRt),
        encoder_at(PrecisionChoice::Fp16),
    );
    let why = load_embedding(&f, &strict, &only_fp32)
        .expect_err("no FP16 engine")
        .to_string();
    assert!(why.contains("expected fp16"), "{why}");
    assert_eq!(gauge(&f.metrics), "");
}

#[test]
fn with_no_engine_at_all_every_precision_setting_places_on_rust() {
    let f = fixture_card();
    let (_none, at) = model(None);
    let (auto, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let placement = load_embedding(&f, &auto, &at).expect("rust serves");
    assert_eq!(placement.resolution.reason, Reason::EngineMissing);
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);
    // the rust executor has the FP16 forms of the encoders: a named fp16 is not refused here,
    // whatever the cause of landing on it (the card rule is the rust sessions' own)
    for choices in [every(ExecutorChoice::Rust), every(ExecutorChoice::Auto)] {
        for choice in [
            PrecisionChoice::Fp16,
            PrecisionChoice::Fp32,
            PrecisionChoice::Auto,
        ] {
            let (named, _) = sessions_at(&f, Ok(host()), choices.clone(), encoder_at(choice));
            let placement = load_embedding(&f, &named, &at)
                .unwrap_or_else(|e| panic!("{choice:?} on rust: {e}"));
            assert!(placement.trt.is_none(), "{choice:?}");
            ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);
        }
    }
    // no TensorRT library: auto falls back
    let (no_library, _) = sessions(
        &f,
        Err("cannot load TensorRT".to_owned()),
        every(ExecutorChoice::Auto),
    );
    assert!(load_embedding(&f, &no_library, &at).is_ok());
}

#[test]
fn the_encoder_setting_does_not_choose_the_ocr_or_plate_precision() {
    let f = fixture_card();
    let (s, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::Auto),
        encoder_at(PrecisionChoice::Fp32),
    );
    let (_both, at) = model(None);
    for precision in ["fp16", "fp32"] {
        write_rows_engine_at(&at, "NVIDIA RTX A6000", ("slots", 1, 8), precision);
    }
    let placement = s
        .place_rows(
            Family::Plate,
            "det",
            &at,
            &serving(Rows::Slots),
            &f.governor,
        )
        .expect("places");
    let p = placement.trt.as_ref().expect("an engine");
    assert_eq!(precision_of(p), "fp16", "the OCR setting is still auto");
    assert!(p.guard);
    let (ocr, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::Auto),
        RowsPrecisions {
            ocr: PrecisionChoice::Fp32,
            ..RowsPrecisions::default()
        },
    );
    let placement = ocr
        .place_rows(
            Family::Plate,
            "det",
            &at,
            &serving(Rows::Slots),
            &f.governor,
        )
        .expect("places");
    assert_eq!(
        precision_of(placement.trt.as_ref().expect("an engine")),
        "fp32"
    );
}

#[test]
fn the_ocr_detector_and_recogniser_stay_fp32_under_auto_as_on_the_rust_executor() {
    let f = fixture_card();
    let (auto, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let place = |s: &ExecutorSessions<FakeDevice>, role: &str, kind: Rows| {
        let (_both, at) = model(None);
        for precision in ["fp16", "fp32"] {
            write_rows_engine_at(&at, "NVIDIA RTX A6000", (role, 1, 8), precision);
        }
        let placement = s
            .place_rows(Family::Ocr, "det", &at, &serving(kind), &f.governor)
            .expect("places");
        let p = placement.trt.as_ref().expect("an engine");
        (precision_of(p).to_owned(), p.guard)
    };
    assert_eq!(
        place(&auto, "probabilities", Rows::Probabilities),
        ("fp32".to_owned(), false),
        "its FP16 form misses the 99 % bar: auto serves the FP32 engine, with no guard"
    );
    assert_eq!(
        place(&auto, "map", Rows::Map),
        ("fp32".to_owned(), false),
        "its FP16 map misses the 0.95 mask IoU bar: auto serves the FP32 engine, with no guard"
    );
    let (named, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::Auto),
        RowsPrecisions {
            ocr: PrecisionChoice::Fp16,
            ..RowsPrecisions::default()
        },
    );
    for (role, kind) in [("probabilities", Rows::Probabilities), ("map", Rows::Map)] {
        assert_eq!(
            place(&named, role, kind),
            ("fp16".to_owned(), true),
            "a named fp16 runs the {role} network FP16 anyway"
        );
    }
}

/// The OCR detector `det` with a range engine as plan 29 builds it: the one profile of
/// [`ocr::range`], its map resolved at the range's largest shape.
fn detector_with_a_range_engine() -> (tempfile::TempDir, Folder, Serving) {
    let (dir, at) = model(None);
    let shapes = ocr::range(true);
    let rows = (shapes.max.0 * shapes.max.1) as i64;
    write_one_output_engine(
        &at,
        "NVIDIA RTX A6000",
        &Output {
            model: ("det", "ocr"),
            name: ("map_rows", "map"),
            declared_rows: -1,
            resolved: (rows, 1),
            levels: &[1],
            source: "map",
            shapes,
            precision: "fp32",
        },
    );
    let serving = Serving {
        kind: Rows::Map,
        profiles: vec![shapes],
        warm: vec![(736, 992)],
    };
    (dir, at, serving)
}

#[test]
fn under_auto_an_ocr_network_runs_its_range_engine_with_one_lease_for_every_shape() {
    let f = fixture_card();
    let (auto, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let (_dir, at, serving) = detector_with_a_range_engine();
    let placement = auto
        .place_rows(Family::Ocr, "det", &at, &serving, &f.governor)
        .expect("places");
    assert_eq!(placement.resolution.executor, Executor::TensorRt);
    let p = placement.trt.as_ref().expect("the range engine");
    assert_eq!((precision_of(p), p.guard), ("fp32", false));
    let RowsShapes::Range(plan) = &p.tails else {
        panic!("a range engine was placed on fixed tails");
    };
    assert_eq!(plan.range, ocr::range(true));
    assert_eq!(plan.warm, [(736, 992)]);
    assert_eq!(p.tails.channels(), 1);
    // the lease is the plan's, from the record alone: one arena at the range's largest shape
    assert_eq!(placement.lease(), Some(plan.lease(false).expect("a lease")));
    assert!(p.lease >= (1920 * 1920 * 4 + 3 * 1920 * 1920) as u64);
}

#[test]
fn an_ocr_engine_of_fixed_profiles_is_stale_under_auto_it_runs_on_rust_and_tensorrt_refuses_it() {
    let f = fixture_card();
    let (_dir, at) = model(None);
    // the engine of an older build: one fixed profile
    write_rows_engine_at(&at, "NVIDIA RTX A6000", ("map", 64 * 64, 1), "fp32");
    let serving = Serving {
        kind: Rows::Map,
        profiles: vec![ocr::range(true)],
        warm: vec![(736, 992)],
    };
    let (auto, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let placement = auto
        .place_rows(Family::Ocr, "det", &at, &serving, &f.governor)
        .expect("places");
    assert_eq!(
        (placement.resolution.executor, placement.resolution.reason),
        (Executor::Rust, Reason::EngineStale)
    );
    assert!(placement.trt.is_none());
    let (named, _) = sessions(
        &f,
        Ok(host()),
        ExecutorChoices {
            default: ExecutorChoice::Auto,
            families: vec![(Family::Ocr, ExecutorChoice::TensorRt)],
        },
    );
    let why = named
        .place_rows(Family::Ocr, "det", &at, &serving, &f.governor)
        .expect_err("refused")
        .to_string();
    assert!(
        why.contains("profiles") && why.contains("32x32..1920x1920 (opt 736x992)"),
        "{why}"
    );
}

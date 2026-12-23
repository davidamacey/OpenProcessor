//! The engines the install builds are the engines the engine asks for: every model of the repository
//! (`models/`, a folder per model) goes through both sides under `tensorrt` with no engine built. `engines
//! needed` ([`needed_for`], the one list the installer, the upgrade, `models engines` and the export worker
//! build from) and the load of the model must agree: a model it asks for no engine of loads on the `rust`
//! executor, and one it asks for is refused without it. A model on one side only stops the start of an
//! install whose executor is `tensorrt`.

use std::fs;
use std::path::{Path, PathBuf};

use gpu_runtime::{LoadContext, LoadError};

use super::family::FakeSessions;
use super::*;
use crate::models::config::NativeSettings;
use crate::models::executor::{ExecutorChoice, ExecutorChoices, ExecutorSessions, TrtPlacement};
use crate::models::families::{Folder, NativeFamilies};
use crate::models::rows::RowsRun;
use crate::models::trt::embed::TrtRowsPlacement;
use crate::models::trt::needed::{every_model, needed_for};
use crate::models::trt::{TrtHost, TrtSide};
use crate::models::yolo::DetectRun;
use crate::repository::config::parse;
use crate::repository::{Families, FamilyError, LoadRequest};

/// What stands for a model's weights here: the manifest of a small network of its architecture.
struct Stand {
    manifest: &'static str,
    /// The input side the config is given, for a network that takes no other size.
    side: Option<usize>,
}

const fn stand(manifest: &'static str) -> Stand {
    Stand {
        manifest,
        side: None,
    }
}

/// The manifest of the shipped pose network; [`manifest_of`] makes a box detector's of it, because the tiny
/// detectors are not of a shipped scale.
const POSE: &str = "frame_engine/tests/fixtures/yolo26_small_pose";

/// The stand of every model of the repository. A new `models/` folder fails the test until it has its row.
fn stand_of(model: &str) -> Stand {
    match model {
        "yolo26_small_pose"
        | "yolo26_small_trt"
        | "yolov11_small_trt_end2end"
        | "plate_detector" => stand(POSE),
        "scrfd_10g_bnkps" | "scrfd_10g_bnkps_uint8" => stand("faces_rs/tests/fixtures/tiny_scrfd"),
        "arcface_w600k_r50" | "arcface_w600k_r50_uint8" => {
            stand("faces_rs/tests/fixtures/tiny_arcface")
        }
        "facemesh_v2" => Stand {
            manifest: "faces_rs/tests/fixtures/tiny_facemesh",
            side: Some(16),
        },
        "blendshape_v2" => stand("faces_rs/tests/fixtures/tiny_blendshape"),
        "mobileclip2_s2_image_encoder" => stand("vit_rs/tests/fixtures/tiny_mci"),
        "mobileclip2_s2_text_encoder" => stand("vit_rs/tests/fixtures/tiny_mc_text"),
        "pe_text_encoder" | "pe_b16_text_encoder" => stand("vit_rs/tests/fixtures/tiny_pe_text"),
        "pe_image_encoder"
        | "pe_crop_encoder"
        | "pe_crop_encoder_112"
        | "pe_crop_encoder_168"
        | "pe_b16_crop_encoder"
        | "pe_s16_crop_encoder"
        | "pe_t16_crop_encoder" => Stand {
            manifest: "vit_rs/tests/fixtures/tiny_pe",
            side: Some(32),
        },
        "plate_reader" => stand("vit_rs/tests/fixtures/tiny_cct"),
        "paddleocr_det_trt_uint8" => stand("ppocr_rs/tests/fixtures/tiny_det"),
        "paddleocr_rec_trt_uint8" => stand("ppocr_rs/tests/fixtures/tiny_rec"),
        other => panic!("models/{other} has no row here: add the manifest that stands for it"),
    }
}

fn crates() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn manifest_of(model: &str) -> String {
    let path = crates().join(stand_of(model).manifest).join("model.json");
    let text = fs::read_to_string(&path).expect("the stand's manifest");
    if stand_of(model).manifest != POSE || model == "yolo26_small_pose" {
        return text;
    }
    let mut v: serde_json::Value = serde_json::from_str(&text).expect("JSON");
    v["task"] = "detect".into();
    let head = v["spec"]["layers"]
        .as_array_mut()
        .and_then(|l| l.last_mut());
    head.expect("a head")["type"] = "Detect".into();
    v.to_string()
}

/// A repository of every tracked model, each with one installed version and no engine.
fn repository() -> tempfile::TempDir {
    let tracked = crates().join("../../models");
    let repo = tempfile::tempdir().expect("a repository");
    for model in every_model(&tracked) {
        let dir = repo.path().join(&model);
        fs::create_dir_all(dir.join("1")).expect("a version");
        let mut config =
            fs::read_to_string(tracked.join(&model).join("config.pbtxt")).expect("a config");
        if let Some(side) = stand_of(&model).side {
            let from = config.find("dims: [").expect("the input's dims");
            let len = config[from..].find(']').expect("the end of the dims");
            config.replace_range(from..=from + len, &format!("dims: [ 3, {side}, {side} ]"));
        }
        fs::write(dir.join("config.pbtxt"), config).expect("the config");
        fs::write(dir.join("1/model.json"), manifest_of(&model)).expect("the manifest");
    }
    repo
}

/// A TensorRT side whose library opened on a card; no engine exists, so it opens none.
struct NoEngines(TrtHost);

fn never<T>() -> Result<T, LoadError> {
    Err(LoadError::Failed("no engine was built".to_owned()))
}

impl TrtSide<FakeDevice> for NoEngines {
    fn host(&self) -> Result<&TrtHost, String> {
        Ok(&self.0)
    }

    fn yolo(
        &self,
        _: &LoadContext<'_, FakeDevice>,
        _: &Folder,
        _: &TrtPlacement,
    ) -> Result<Box<dyn DetectRun>, LoadError> {
        never()
    }

    fn faces(
        &self,
        _: &LoadContext<'_, FakeDevice>,
        _: &Folder,
        _: &TrtPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        never()
    }

    fn rows(
        &self,
        _: &LoadContext<'_, FakeDevice>,
        _: &Folder,
        _: &TrtRowsPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        never()
    }
}

fn executor(default: ExecutorChoice) -> ExecutorChoices {
    ExecutorChoices {
        default,
        families: Vec::new(),
    }
}

/// The load of `model` of `repo`, as a preload does it, on a card of `capability` with no engine built.
fn load(
    repo: &Path,
    model: &str,
    choice: ExecutorChoice,
    capability: &str,
) -> Result<(), FamilyError> {
    let c = card_of(1 << 36);
    let host = TrtHost {
        version: "11.5.0.63".to_owned(),
        lib_version: 110_500,
        cuda: "cu13".to_owned(),
        compute_capability: capability.to_owned(),
        card_name: "a card".to_owned(),
    };
    let sessions = ExecutorSessions::new(
        FakeSessions::new(),
        Arc::new(NoEngines(host)),
        executor(choice),
        c.metrics.models.clone(),
    );
    let shapes = vec![
        ppocr_rs::buckets::Shape::det(64, 96).expect("a bucket"),
        ppocr_rs::buckets::Shape::rec(72).expect("a bucket"),
    ];
    let families = NativeFamilies::new(
        Arc::new(sessions),
        Arc::clone(&c.governor),
        shapes,
        c.metrics.models.clone(),
    );
    let dir = repo.join(model);
    let text = fs::read_to_string(dir.join("config.pbtxt")).expect("the config");
    let config = parse(&text).expect("a config the reader takes");
    let batcher = config.batcher().expect("the config's batcher");
    families.load(
        &c.registry,
        LoadRequest {
            name: model,
            version_dir: &dir.join("1"),
            config: &config,
            batcher,
        },
    )
}

#[test]
fn a_model_is_refused_for_want_of_an_engine_only_when_the_install_builds_it_one() {
    let repo = repository();
    let settings = NativeSettings {
        executor: executor(ExecutorChoice::TensorRt),
        ..NativeSettings::default()
    };
    let mut wrong = Vec::new();
    let mut on_rust = Vec::new();
    for model in every_model(repo.path()) {
        let built = !needed_for(repo.path(), &model, &settings)
            .expect("reads")
            .is_empty();
        if !built {
            on_rust.push(model.clone());
        }
        for capability in ["7.5", "8.6", "12.0"] {
            match load(repo.path(), &model, ExecutorChoice::TensorRt, capability) {
                Ok(()) if !built => {}
                Err(why) if built => {
                    let why = format!("{why:?}");
                    assert!(why.contains("its engine cannot run"), "{model}: {why}");
                }
                Ok(()) => wrong.push(format!("{model}: an engine is built that no load needs")),
                Err(why) => wrong.push(format!("{model}: no engine is built, yet {why:?}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(
        on_rust,
        [
            "blendshape_v2",
            "facemesh_v2",
            "mobileclip2_s2_text_encoder",
            "pe_b16_text_encoder",
            "pe_text_encoder",
            "yolo26_small_pose"
        ],
        "the models with no TensorRT form"
    );
}

#[test]
fn every_model_loads_under_auto_with_no_engine_built() {
    let repo = repository();
    for model in every_model(repo.path()) {
        load(repo.path(), &model, ExecutorChoice::Auto, "8.6")
            .unwrap_or_else(|why| panic!("{model}: {why:?}"));
    }
}

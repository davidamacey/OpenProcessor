//! The wired path of every family on the fake card (card P2.4): a model of each family loads
//! through [`NativeFamilies`] and the registry (the governor leases its session's arena, the
//! session opens through the weight store), and a call through [`InProcess`] answers the tensors
//! the tracked `config.pbtxt` of the model declares (names, datatypes, rank). The numbers come
//! from a session that answers by position, not from a card: the families' crates prove their
//! numbers against their references, and the device legs are the wave's.

use std::path::{Path, PathBuf};

use bytes::Bytes;
use gpu_frame::OutputTensor;
use gpu_nn::net::cuda::DeviceSource;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{Fault, LoadContext, LoadError, RegistryError, VramError};
use yolors::{Answer, Detection, Detections};

use super::*;
use crate::models::clip::TextRun;
use crate::models::families::{Family, Folder, NativeFamilies, Sessions};
use crate::models::rows::RowsRun;
use crate::models::rows_precision::RowsNet;
use crate::models::wired::Wiring;
use crate::models::wired::test_support::{best_of_run, rows_by, rows_of_run};
use crate::models::yolo::{DetectRun, YoloBuilder, YoloForward};
use crate::repository::config::parse;
use crate::repository::{Families, FamilyError, LoadRequest};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// The tracked config of `model`, with `edit` applied to its text.
fn config_of(model: &str, edit: &[(&str, &str)]) -> crate::repository::ServingConfig {
    let path = root().join("../../models").join(model).join("config.pbtxt");
    let mut text = std::fs::read_to_string(&path).expect("a tracked config");
    for (from, to) in edit {
        assert!(text.contains(from), "{model}: no {from:?} to edit");
        text = text.replace(from, to);
    }
    parse(&text).expect("a config the reader takes")
}

/// Sessions that answer by position (module docs), recording what was opened.
pub(crate) struct FakeSessions {
    pub(crate) opened: Mutex<Vec<String>>,
}

impl FakeSessions {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            opened: Mutex::new(Vec::new()),
        })
    }

    fn note(&self, what: &str) {
        self.opened.lock().expect("lock").push(what.to_owned());
    }
}

struct FakeDetect;

impl DetectRun for FakeDetect {
    fn suppression_defaults(
        &mut self,
        _hw: (usize, usize),
    ) -> Result<Option<gpu_nn::shape::SuppressParams>, Fault> {
        Ok(None)
    }

    fn detect(
        &mut self,
        _hw: (usize, usize),
        batch: usize,
        _parts: &[DeviceSource],
        _suppression: Option<&[gpu_nn::shape::SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        Ok((0..batch)
            .map(|i| {
                Answer::Detections(Detections {
                    rows: vec![Detection {
                        bbox: [1.0, 2.0, 3.0, 4.0],
                        score: 0.5 + i as f32 / 10.0,
                        class: 3,
                    }],
                })
            })
            .collect())
    }
}

/// A pose session: one person with all 17 key points of YOLO26's pose head for every image.
struct FakePose;

impl DetectRun for FakePose {
    fn suppression_defaults(
        &mut self,
        _hw: (usize, usize),
    ) -> Result<Option<gpu_nn::shape::SuppressParams>, Fault> {
        Ok(None)
    }

    fn detect(
        &mut self,
        _hw: (usize, usize),
        batch: usize,
        _parts: &[DeviceSource],
        _suppression: Option<&[gpu_nn::shape::SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        let person = yolors::PosedDetection {
            detection: Detection {
                bbox: [1.0, 2.0, 3.0, 4.0],
                score: 0.75,
                class: 0,
            },
            keypoints: (0..17)
                .map(|i| yolors::Keypoint {
                    x: i as f32,
                    y: 100.0 + i as f32,
                    visible: Some(0.5),
                })
                .collect(),
        };
        Ok(vec![
            Answer::Posed(yolors::Poses { rows: vec![person] });
            batch
        ])
    }
}

struct FakeText;

impl TextRun for FakeText {
    fn embed(&mut self, batch: usize, ids: &[i32]) -> Result<Vec<f32>, Fault> {
        // one value per row: its first id, so a call's row is the one it sent
        Ok(ids.chunks(ids.len() / batch).map(|r| r[0] as f32).collect())
    }
}

impl Sessions<FakeDevice> for FakeSessions {
    fn yolo_precision(&self) -> Precision {
        Precision::Fp32
    }

    fn faces_precision(&self) -> Precision {
        Precision::Fp32
    }

    fn rows_precision(&self, _net: RowsNet) -> Result<Precision, LoadError> {
        Ok(Precision::Fp32)
    }

    fn yolo(
        &self,
        _ctx: &LoadContext<'_, FakeDevice>,
        _at: &Folder,
        manifest: &yolors::manifest::Manifest,
        shapes: &[(usize, usize)],
    ) -> Result<Box<dyn DetectRun>, LoadError> {
        self.note(&format!("yolo {shapes:?}"));
        if manifest.task.as_deref() == Some("pose") {
            return Ok(Box::new(FakePose));
        }
        Ok(Box::new(FakeDetect))
    }

    fn pe(
        &self,
        _ctx: &LoadContext<'_, FakeDevice>,
        _at: &Folder,
        _manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.note("pe");
        Ok(Box::new(rows_of_run(6).0))
    }

    fn clip_image(
        &self,
        _ctx: &LoadContext<'_, FakeDevice>,
        _at: &Folder,
        _manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.note("clip_image");
        Ok(Box::new(rows_of_run(6).0))
    }

    fn clip_text(
        &self,
        _ctx: &LoadContext<'_, FakeDevice>,
        _at: &Folder,
        _manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn TextRun>, LoadError> {
        self.note("clip_text");
        Ok(Box::new(FakeText))
    }

    fn plate(
        &self,
        _ctx: &LoadContext<'_, FakeDevice>,
        _at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.note("plate");
        let spec = vit_rs::cct::CctSpec::from_manifest(manifest).expect("a reader");
        Ok(Box::new(rows_of_run(spec.slots * spec.classes).0))
    }

    fn faces(
        &self,
        _ctx: &LoadContext<'_, FakeDevice>,
        _at: &Folder,
        manifest: &faces_rs::manifest::Manifest,
        shapes: &[(usize, usize)],
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.note(&format!("faces {shapes:?}"));
        if manifest.architecture == "scrfd" {
            let spec = faces_rs::scrfd::ScrfdSpec::from_manifest(manifest).expect("a detector");
            let cells: usize = faces_rs::scrfd::cells_per_level((640, 640)).iter().sum();
            Ok(Box::new(rows_of_run(cells * 15 * spec.head.anchors).0))
        } else if manifest.architecture == "facemesh_v2" {
            Ok(Box::new(rows_of_run(faces_rs::facemesh::OUTPUT_CHANNELS).0))
        } else if manifest.architecture == "blendshape_v2" {
            Ok(Box::new(rows_of_run(56).0))
        } else {
            Ok(Box::new(rows_of_run(6).0))
        }
    }

    fn ocr(
        &self,
        _ctx: &LoadContext<'_, FakeDevice>,
        _at: &Folder,
        manifest: &ppocr_rs::manifest::Manifest,
        _shapes: &[ppocr_rs::buckets::Shape],
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.note("ocr");
        if manifest.architecture == "ppocr_det" {
            Ok(Box::new(
                rows_by(|t| {
                    let (h, w) = (t[1] as usize, t[2] as usize);
                    h / 4 * (w / 4) * 16
                })
                .0,
            ))
        } else {
            let spec = ppocr_rs::RecSpec::from_manifest(manifest).expect("a recogniser");
            let d = spec.padded_classes();
            Ok(Box::new(best_of_run(5 * d, d).0))
        }
    }
}

fn families(c: &Card, sessions: &Arc<FakeSessions>) -> NativeFamilies<FakeDevice> {
    let shapes = vec![
        ppocr_rs::buckets::Shape::det(64, 96).expect("a bucket"),
        ppocr_rs::buckets::Shape::rec(72).expect("a bucket"),
    ];
    NativeFamilies::new(
        Arc::clone(sessions) as Arc<dyn Sessions<FakeDevice>>,
        Arc::clone(&c.governor),
        shapes,
        c.metrics.models.clone(),
    )
}

fn tiny(relative: &str) -> PathBuf {
    root().join(relative)
}

/// One model of a family: its tracked config (edited to the fixture's size), the fixture folder
/// that holds its `model.json`, and the call to make.
struct Case {
    model: &'static str,
    edit: &'static [(&'static str, &'static str)],
    fixture: &'static str,
    /// The first input: name, datatype and shape, batch first.
    input: (&'static str, &'static str, &'static [i64]),
    outputs: &'static [&'static str],
}

const CASES: [Case; 11] = [
    Case {
        model: "pe_crop_encoder",
        edit: &[("3, 224, 224", "3, 32, 32")],
        fixture: "vit_rs/tests/fixtures/tiny_pe",
        input: ("images", "UINT8", &[2, 3, 32, 32]),
        outputs: &["image_embeddings"],
    },
    Case {
        model: "mobileclip2_s2_image_encoder",
        edit: &[],
        fixture: "vit_rs/tests/fixtures/tiny_mci",
        input: ("images", "UINT8", &[2, 3, 96, 96]),
        outputs: &["image_embeddings"],
    },
    Case {
        model: "mobileclip2_s2_text_encoder",
        edit: &[],
        fixture: "vit_rs/tests/fixtures/tiny_mc_text",
        input: ("text_tokens", "INT64", &[2, 16]),
        outputs: &["text_embeddings"],
    },
    Case {
        model: "pe_text_encoder",
        edit: &[],
        fixture: "vit_rs/tests/fixtures/tiny_pe_text",
        input: ("text_tokens", "INT64", &[2, 9]),
        outputs: &["text_embeddings"],
    },
    Case {
        model: "plate_reader",
        edit: &[],
        fixture: "vit_rs/tests/fixtures/tiny_cct",
        input: ("x", "UINT8", &[2, 3, 64, 128]),
        outputs: &["indices", "scores"],
    },
    Case {
        model: "scrfd_10g_bnkps_uint8",
        edit: &[],
        fixture: "faces_rs/tests/fixtures/tiny_scrfd",
        input: ("images", "UINT8", &[2, 3, 640, 640]),
        outputs: &[
            "score_8", "score_16", "score_32", "bbox_8", "bbox_16", "bbox_32", "kps_8", "kps_16",
            "kps_32",
        ],
    },
    Case {
        model: "arcface_w600k_r50_uint8",
        edit: &[],
        fixture: "faces_rs/tests/fixtures/tiny_arcface",
        input: ("images", "UINT8", &[2, 3, 32, 32]),
        outputs: &["output"],
    },
    Case {
        model: "facemesh_v2",
        edit: &[("3, 256, 256", "3, 16, 16")],
        fixture: "faces_rs/tests/fixtures/tiny_facemesh",
        input: ("images", "UINT8", &[2, 3, 16, 16]),
        outputs: &["landmarks", "presence"],
    },
    Case {
        model: "blendshape_v2",
        edit: &[],
        fixture: "faces_rs/tests/fixtures/tiny_blendshape",
        input: ("values", "UINT8", &[2, 4864]),
        outputs: &["expressions"],
    },
    Case {
        model: "paddleocr_det_trt_uint8",
        edit: &[],
        fixture: "ppocr_rs/tests/fixtures/tiny_det",
        input: ("x", "UINT8", &[1, 3, 64, 96]),
        outputs: &["fetch_name_0"],
    },
    Case {
        model: "paddleocr_rec_trt_uint8",
        edit: &[],
        fixture: "ppocr_rs/tests/fixtures/tiny_rec",
        input: ("x", "UINT8", &[2, 3, 48, 72]),
        outputs: &["indices", "scores"],
    },
];

/// The span of a call's input: its bytes at a made-up device address, and on the host for tokens.
fn span_of(case: &Case, addr: u64) -> InputSpan {
    let (name, datatype, shape) = case.input;
    let count: i64 = shape.iter().product();
    let size = if datatype == "INT64" { 8 } else { 1 };
    let len = usize::try_from(count).expect("a size") * size;
    let host = (datatype == "INT64").then(|| {
        // token ids: a low id per position, the highest (the end of text) last
        let row = usize::try_from(shape[1]).expect("a length");
        let ids: Vec<i64> = (0..shape[0] as usize)
            .flat_map(|r| (0..row).map(move |i| if i + 1 == row { 15 } else { (r + i) as i64 }))
            .collect();
        Bytes::from(
            ids.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    });
    InputSpan {
        name: name.into(),
        datatype: datatype.into(),
        shape: shape.to_vec(),
        addr,
        len,
        host,
    }
}

/// The tensors a call answered are what the model's tracked config declares: names, datatypes,
/// rank, rows and bytes that follow the shape.
fn declared(case: &Case, outputs: &[String], got: &[OutputTensor]) {
    // the contract the model server's answer has: what the tracked config declares
    let declared = config_of(case.model, case.edit);
    let proto = declared.proto();
    assert_eq!(got.len(), outputs.len(), "{}", case.model);
    for (tensor, name) in got.iter().zip(outputs) {
        let want = proto
            .output
            .iter()
            .find(|o| &o.name == name)
            .unwrap_or_else(|| panic!("{}: config has no output {name}", case.model));
        assert_eq!(&tensor.name, name);
        assert_eq!(
            tensor.datatype,
            kserve(want.data_type().as_str_name()),
            "{}/{name}",
            case.model
        );
        assert_eq!(
            tensor.shape.len(),
            1 + want.dims.len(),
            "{}/{name}: rank",
            case.model
        );
        assert_eq!(
            tensor.shape[0], case.input.2[0],
            "{}/{name}: rows",
            case.model
        );
        let bytes: i64 = tensor.shape.iter().product::<i64>()
            * if tensor.datatype == "FP32" || tensor.datatype == "INT32" {
                4
            } else {
                unreachable!()
            };
        assert_eq!(
            i64::try_from(tensor.data.len()).expect("a size"),
            bytes,
            "{}/{name}: bytes follow the shape",
            case.model
        );
    }
}

fn kserve(data_type: &str) -> &'static str {
    match data_type {
        "TYPE_FP32" => "FP32",
        "TYPE_INT32" => "INT32",
        other => panic!("a datatype the tracked configs do not use: {other}"),
    }
}

fn load_case(c: &Card, f: &NativeFamilies<FakeDevice>, case: &Case) -> Result<(), FamilyError> {
    let config = config_of(case.model, case.edit);
    let dir = tiny(case.fixture);
    let batcher = config.batcher().expect("the config's batcher");
    f.load(
        &c.registry,
        LoadRequest {
            name: case.model,
            version_dir: &dir,
            config: &config,
            batcher,
        },
    )
}

#[tokio::test]
async fn a_model_of_every_family_loads_and_answers_what_its_config_declares() {
    let c = card_of(4096 * MIB);
    let sessions = FakeSessions::new();
    let f = families(&c, &sessions);
    for (k, case) in CASES.iter().enumerate() {
        load_case(&c, &f, case).unwrap_or_else(|e| panic!("{}: {e:?}", case.model));
        let id = ModelId::new(case.model);
        assert_eq!(
            c.registry.state(&id),
            Some(gpu_sched::ResidencyState::Ready),
            "{}",
            case.model
        );
        let leased: u64 = c
            .governor
            .snapshot()
            .leases
            .iter()
            .filter(|l| l.model.as_str() == case.model)
            .map(|l| l.bytes)
            .sum();
        assert!(leased > 0, "{}: the session's arena is leased", case.model);

        let outputs: Vec<String> = case.outputs.iter().map(|o| (*o).to_owned()).collect();
        let got = c
            .process
            .call(
                case.model,
                CallBody::of(
                    vec![span_of(case, 0x10_000 * (k as u64 + 1))],
                    outputs.clone(),
                    None,
                ),
                deadline(),
                Queueing::default(),
            )
            .await
            .unwrap_or_else(|e| panic!("{}: {e}", case.model));
        declared(case, &outputs, &got);
        // the real path feeds the series of the model it ran, not only the stub's
        let text = c.metrics.render();
        let rows: i64 = case.input.2[0];
        for (series, want) in [
            ("inference_count_total", 1.0),
            ("exec_count_total", 1.0),
            ("batch_rows_count", 1.0),
            ("batch_rows_sum", rows as f64),
            ("queue_wait_seconds_count", 1.0),
        ] {
            let name = format!("op_frame_engine_model_{series}{{model=\"{}\"}}", case.model);
            assert_eq!(super::line_value(&text, &name), want, "{name}");
        }
        c.registry
            .unload(&id, Duration::from_secs(5))
            .unwrap_or_else(|e| panic!("{}: {e}", case.model));
        assert_eq!(
            c.governor
                .snapshot()
                .leases
                .iter()
                .filter(|l| l.model.as_str() == case.model)
                .count(),
            0,
            "{}: the lease is back",
            case.model
        );
    }
    let opened = sessions.opened.lock().expect("lock").clone();
    // the detector has its own test (a tiny fixture is not a shipped scale)
    for family in [
        Family::Pe,
        Family::Clip,
        Family::Plate,
        Family::Faces,
        Family::Ocr,
    ] {
        assert!(
            opened.iter().any(|o| o.starts_with(match family {
                Family::Yolo => "yolo",
                Family::Pe => "pe",
                Family::Clip => "clip",
                Family::Plate => "plate",
                Family::Faces => "faces",
                Family::Ocr => "ocr",
                Family::Reid => "reid",
            })),
            "{family:?} opened a session"
        );
    }
}

/// The real manifest of `yolo26s-pose.pt` (`kpt_shape` `[17, 3]`, one class), as the installer converts it.
const POSE: Case = Case {
    model: "yolo26_small_pose",
    edit: &[],
    fixture: "frame_engine/tests/fixtures/yolo26_small_pose",
    input: ("images", "UINT8", &[2, 3, 640, 640]),
    outputs: &["output0"],
};

#[tokio::test]
async fn a_pose_model_loads_through_the_family_and_answers_rows_of_six_values_and_three_per_key_point()
 {
    let c = card_of(4096 * MIB);
    let sessions = FakeSessions::new();
    let f = families(&c, &sessions);
    load_case(&c, &f, &POSE).expect("the pose model loads");
    let outputs = vec!["output0".to_owned()];
    let got = c
        .process
        .call(
            POSE.model,
            CallBody::of(vec![span_of(&POSE, 0x10_000)], outputs.clone(), None),
            deadline(),
            Queueing::default(),
        )
        .await
        .expect("answers");
    declared(&POSE, &outputs, &got);
    assert_eq!(got[0].shape, [2, 300, 6 + 3 * 17], "the config's own dims");
    let first: Vec<f32> = got[0].data[..(6 + 3 * 17) * 4]
        .chunks(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
        .collect();
    assert_eq!(first[..9], [1.0, 2.0, 3.0, 4.0, 0.75, 0.0, 0.0, 100.0, 0.5]);
    assert_eq!(first[54..], [16.0, 116.0, 0.5], "the last key point");
}

#[test]
fn the_face_detector_loads_at_the_rect_shape_set_only_when_asked_and_leases_the_largest() {
    let case = CASES
        .iter()
        .find(|c| c.model == "scrfd_10g_bnkps_uint8")
        .expect("the detector's case");
    let leased = |rect: bool| {
        let c = card_of(4096 * MIB);
        let sessions = FakeSessions::new();
        let f = families(&c, &sessions).with_rect_shapes(rect);
        let config = config_of(case.model, case.edit);
        f.load(
            &c.registry,
            LoadRequest {
                name: case.model,
                version_dir: &tiny(case.fixture),
                config: &config,
                batcher: config.batcher().expect("batcher"),
            },
        )
        .expect("loads");
        let opened = sessions.opened.lock().expect("lock").clone();
        let bytes: u64 = c
            .governor
            .snapshot()
            .leases
            .iter()
            .filter(|l| l.model.as_str() == case.model)
            .map(|l| l.bytes)
            .sum();
        (opened, bytes)
    };
    let (alone, alone_bytes) = leased(false);
    assert_eq!(alone, ["faces [(640, 640)]"]);
    let (set, set_bytes) = leased(true);
    assert_eq!(set, ["faces [(640, 640), (384, 640), (640, 384)]"]);
    assert_eq!(
        set_bytes, alone_bytes,
        "the rectangles are smaller than the square: one arena, the square's"
    );
}

#[test]
fn an_unknown_architecture_is_served_by_no_family() {
    let c = card_of(4096 * MIB);
    let sessions = FakeSessions::new();
    let f = families(&c, &sessions);
    // an architecture no family serves
    let dir = tempfile::tempdir().expect("a folder");
    std::fs::write(dir.path().join("model.json"), r#"{"architecture": "vgg"}"#).expect("written");
    let config = config_of(CASES[3].model, &[]);
    let refused = f.load(
        &c.registry,
        LoadRequest {
            name: "vgg",
            version_dir: dir.path(),
            config: &config,
            batcher: config.batcher().expect("batcher"),
        },
    );
    assert!(matches!(refused, Err(FamilyError::NotNative)));
    assert!(sessions.opened.lock().expect("lock").is_empty());
    assert_eq!(c.registry.state(&ModelId::new("vgg")), None);
}

#[test]
fn a_family_is_known_by_its_architecture() {
    assert_eq!(Family::of_architecture("yolo26"), Some(Family::Yolo));
    assert_eq!(Family::of_architecture("clip_text"), Some(Family::Clip));
    assert_eq!(Family::of_architecture("resnet"), None);
}

#[test]
fn a_model_that_does_not_fit_beside_what_is_loaded_is_refused_with_the_arithmetic() {
    // the PE session's arena is megabytes; the card's ledger has one
    let c = card_of(MIB);
    let sessions = FakeSessions::new();
    let f = families(&c, &sessions);
    let case = &CASES[0];
    let config = config_of(case.model, case.edit);
    // the real-size model: its arena is far beyond the ledger
    let dir = tempfile::tempdir().expect("a folder");
    let manifest = pe_json(true);
    std::fs::write(dir.path().join("model.json"), manifest).expect("written");
    let error = f
        .load(
            &c.registry,
            LoadRequest {
                name: case.model,
                version_dir: dir.path(),
                config: &config_of(case.model, &[("3, 224, 224", "3, 336, 336")]),
                batcher: config.batcher().expect("batcher"),
            },
        )
        .expect_err("over budget");
    let FamilyError::Registry(RegistryError::Load { source, .. }) = error else {
        panic!("a load refusal");
    };
    assert!(
        matches!(
            *source,
            LoadError::Vram(VramError::OverBudget { requested, leased, usable, .. })
                if requested > usable && usable == MIB && leased == 0
        ),
        "{source:?}"
    );
    assert!(
        sessions.opened.lock().expect("lock").is_empty(),
        "nothing was opened beyond the refusal"
    );
    assert_eq!(
        c.governor.snapshot().leased_bytes(),
        0,
        "nothing stays leased"
    );
}

/// A PE manifest as JSON: the real model's attributes, or a small tower of the same structure.
pub(super) fn pe_json(real: bool) -> String {
    let (width, layers, heads, patch, pretrain, pool_heads, buckets) = if real {
        (1024, 24, 16, 14, 336, 8, [336, 224])
    } else {
        (64, 2, 1, 14, 28, 2, [28, 14])
    };
    serde_json::json!({
        "name": "pe",
        "architecture": "pe",
        "scale": "core-l14-336",
        "input_shape": [3, pretrain, pretrain],
        "file": {"name": "model.safetensors", "sha256": "0".repeat(64)},
        "tensors": {},
        "verification": {"passed": true},
        "spec": {
            "family": "pe", "width": width, "layers": layers, "heads": heads, "mlp_ratio": 4.0,
            "patch_size": patch, "pretrain_image_size": pretrain, "output_dim": width,
            "pool_heads": pool_heads, "pool_mlp_ratio": 4.0, "ln_eps": 1e-5,
            "rope_theta": 10000.0, "use_cls_token": true, "use_abs_posemb": true,
            "use_rope2d": true, "pool_type": "attn", "ls_init_value": null,
            "buckets": buckets,
        },
    })
    .to_string()
}

#[tokio::test]
async fn a_call_with_input_bytes_that_do_not_match_its_shape_is_refused() {
    let c = card_of(4096 * MIB);
    let sessions = FakeSessions::new();
    let f = families(&c, &sessions);
    let case = &CASES[0];
    load_case(&c, &f, case).expect("loads");
    let mut span = span_of(case, 0x1000);
    span.len -= 1;
    let error = c
        .process
        .call(
            case.model,
            CallBody::of(vec![span], vec!["image_embeddings".into()], None),
            deadline(),
            Queueing::default(),
        )
        .await
        .expect_err("refused");
    assert!(
        matches!(&error, CallError::Model { message, .. } if message.contains("calls for")),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_detector_loads_through_the_registry_and_answers_the_servers_padded_rows() {
    use yolors::arch::{Task, Template};
    let c = card_of(4096 * MIB);
    let dir = tiny("yolors/tests/fixtures/tiny_detect11");
    let manifest = yolors::manifest::Manifest::read(&dir).expect("the fixture");
    let template = Template::builtin("yolo11", Task::Detect)
        .expect("the yolo11 template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    let spec = yolors::arch::Spec::from_manifest_with(&manifest, &template).expect("a spec");
    let wiring = Wiring {
        governor: Arc::clone(&c.governor),
        max_batch: 4,
        open: Arc::new(|_| {
            Ok(Box::new(YoloForward::new(FakeDetect)) as Box<dyn crate::models::wired::Forward>)
        }),
    };
    let builder = YoloBuilder::with_spec(&manifest, &spec, wiring).expect("a detector");
    let bytes = builder.session_bytes().expect("a plan");
    c.registry
        .load(&ModelId::new("det"), builder, batcher(8))
        .expect("loads");
    let held: u64 = c
        .governor
        .snapshot()
        .leases
        .iter()
        .filter(|l| l.model.as_str() == "det")
        .map(|l| l.bytes)
        .sum();
    assert_eq!(held, bytes, "the session's arena is leased");
    let span = InputSpan {
        name: "images".into(),
        datatype: "UINT8".into(),
        shape: vec![2, 3, 64, 64],
        addr: 0x4000,
        len: 2 * 3 * 64 * 64,
        host: None,
    };
    let got = c
        .process
        .call(
            "det",
            CallBody::of(vec![span], vec!["output0".into()], None),
            deadline(),
            Queueing::default(),
        )
        .await
        .expect("answers");
    assert_eq!(got[0].shape, [2, 300, 6]);
    let row = |image: usize| -> Vec<f32> {
        got[0].data[image * 300 * 6 * 4..image * 300 * 6 * 4 + 6 * 4]
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
            .collect()
    };
    assert_eq!(row(0), [1.0, 2.0, 3.0, 4.0, 0.5, 3.0]);
    assert_eq!(row(1)[4], 0.6, "the second image's own score");
}

#[test]
fn a_detector_manifest_outside_the_builtin_scales_is_refused_by_name() {
    // the tiny fixture's scale `t` is not a shipped scale: the family refuses it, fail closed
    let c = card_of(4096 * MIB);
    let sessions = FakeSessions::new();
    let f = families(&c, &sessions);
    let config = config_of("yolov11_small_trt_end2end", &[]);
    let dir = tiny("yolors/tests/fixtures/tiny_detect11");
    let error = f
        .load(
            &c.registry,
            LoadRequest {
                name: "yolov11_small_trt_end2end",
                version_dir: &dir,
                config: &config,
                batcher: config.batcher().expect("batcher"),
            },
        )
        .expect_err("refused");
    assert!(
        matches!(&error, FamilyError::Registry(RegistryError::Load { source, .. })
            if source.to_string().contains("no scale")),
        "{error:?}"
    );
    assert!(sessions.opened.lock().expect("lock").is_empty());
}

#[test]
fn a_promoted_model_whose_manifest_did_not_verify_is_refused_and_opens_no_session() {
    // a model the contract does not pin, written as a promote writes it: the family reads the
    // manifest first and a verdict that is not `passed` refuses the load, whatever the config says
    let case = &CASES[0];
    let manifest = std::fs::read_to_string(tiny(case.fixture).join("model.json")).expect("fixture");
    assert!(manifest.contains("\"passed\": true"));
    let dir = tempfile::tempdir().expect("a version folder");
    std::fs::write(
        dir.path().join("model.json"),
        manifest.replace("\"passed\": true", "\"passed\": false"),
    )
    .expect("manifest");
    let c = card_of(4096 * MIB);
    let sessions = FakeSessions::new();
    let f = families(&c, &sessions);
    let config = config_of(case.model, case.edit);
    let error = f
        .load(
            &c.registry,
            LoadRequest {
                name: "promoted_encoder",
                version_dir: dir.path(),
                config: &config,
                batcher: config.batcher().expect("batcher"),
            },
        )
        .expect_err("refused");
    assert!(
        matches!(&error, FamilyError::Registry(RegistryError::Load { source, .. })
            if source.to_string().contains("verification did not pass")),
        "{error:?}"
    );
    assert!(sessions.opened.lock().expect("lock").is_empty());
    assert!(
        c.registry
            .state(&ModelId::new("promoted_encoder"))
            .is_none(),
        "nothing is held for it"
    );
}

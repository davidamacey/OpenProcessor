//! A converted real SCRFD, ArcFace, FaceMesh V2 or Blendshape V2 folder on the card over a file of
//! inputs; the outputs are written for the parity gate to judge against the FP32 reference off the
//! card (ONNX Runtime for the detector and recogniser, LiteRT for the two landmark models). Not a
//! pass/fail test: it is `#[ignore]`d and fails ("not run: missing input ...") unless `OP_REAL_KIND` (`scrfd`, `arcface`, `facemesh` or `blendshape`),
//! `OP_REAL_MODEL_DIR`, `OP_REAL_INPUT`, `OP_REAL_HW` (`HxW`), `OP_REAL_OUT` and
//! `CUDAKIT_REQUIRE_GPU=1` are set; `OP_REAL_PRECISION` (`fp32`, the default, or `fp16`) picks the session.
//!
//! Inputs: planar `uint8` images, `n * 3 * h * w` bytes (`facemesh`: the 256 x 256 crop turned 180
//! degrees, as the expressions branch's warp writes it, `HxW` 256x256); for `blendshape`, `n * 146 * 2`
//! little-endian `f32` (the subset's points, `x, y` in frame pixels), made into the model's input by
//! `blendshape::points::input_values` as the engine does (`HxW` is ignored).
//!
//! Files written: `<out>.b8.f32` (batch of 8 per run: SCRFD per image and level `scores`, `boxes`,
//! `points`; ArcFace the embeddings; FaceMesh the 1434 landmark values and the presence logit of
//! each crop (`Mesh::split` of the program's row);
//! Blendshape the program's row, the 52 scores first) and `<out>.b1.f32` (every input alone, for
//! batch invariance). Plan 17 section 3.3, rows A-R3 and A-R4 (`docs/design/v080_rust/
//! 17_culling_and_photo_quality_plan.md`).

mod common;

use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::blendshape::{self, BlendshapeSpec, POINTS, points};
use faces_rs::exec::DeviceSession;
use faces_rs::facemesh::{self, FacemeshSpec, Mesh};
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, Heads, ScrfdSpec};
use faces_rs::weights::{self, Checkpoint};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::ModelId;

/// The blendshape model's input bytes of every face of `raw` (`n * 146` points), and the bytes of one.
fn blendshape_input(raw: &[u8]) -> (Vec<u8>, usize) {
    let floats: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(
        floats.len() % (POINTS * 2),
        0,
        "whole faces of {POINTS} points"
    );
    let bytes = floats
        .chunks(POINTS * 2)
        .flat_map(|face| {
            let pts: Vec<[f32; 2]> = face.chunks(2).map(|p| [p[0], p[1]]).collect();
            points::input_values(&pts).expect("finite points")
        })
        .flat_map(f32::to_le_bytes)
        .collect();
    (bytes, points::INPUT_VALUES * 4)
}

/// The lowered program of `kind`, its checkpoint and, for SCRFD, its spec (to split the heads).
fn lowered_and_ckpt(
    kind: &str,
    dir: &std::path::Path,
    manifest: &Manifest,
    hw: (usize, usize),
) -> (faces_rs::Lowered, Checkpoint, Option<ScrfdSpec>) {
    match kind {
        "scrfd" => {
            let spec = ScrfdSpec::from_manifest(manifest).expect("spec");
            let ckpt = weights::read(dir, manifest, &spec.tensors()).expect("weights");
            (scrfd::lower(&spec, hw).expect("lowers"), ckpt, Some(spec))
        }
        "arcface" => {
            let spec = ArcfaceSpec::from_manifest(manifest).expect("spec");
            let ckpt = weights::read(dir, manifest, &spec.tensors()).expect("weights");
            (arcface::lower(&spec, hw).expect("lowers"), ckpt, None)
        }
        "facemesh" => {
            let spec = FacemeshSpec::from_manifest(manifest).expect("spec");
            let ckpt = weights::read(dir, manifest, &spec.tensors()).expect("weights");
            (facemesh::lower(&spec).expect("lowers"), ckpt, None)
        }
        "blendshape" => {
            let spec = BlendshapeSpec::from_manifest(manifest).expect("spec");
            let ckpt = weights::read(dir, manifest, &spec.tensors()).expect("weights");
            spec.check_constants(&ckpt)
                .expect("the published constants");
            (blendshape::lower(&spec).expect("lowers"), ckpt, None)
        }
        other => panic!("OP_REAL_KIND={other}: scrfd, arcface, facemesh or blendshape"),
    }
}

fn write(path: String, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).expect("an output file");
    eprintln!("wrote {path} ({} values)", values.len());
}

#[test]
#[ignore = "writer: judged by scripts/native_parity/real_compare.py (tier native-parity-real)"]
fn a_real_face_model_on_the_card_writes_its_outputs() {
    let (kind, dir, input, hw, out) = (
        gpu_parity::inputs::required(
            "OP_REAL_KIND",
            "the kind of the model (scrfd, arcface, facemesh, blendshape, det, rec, image or text)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_MODEL_DIR",
            "a converted model folder (model.json and model.safetensors)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_INPUT",
            "a file of planar uint8 inputs for the model",
        ),
        gpu_parity::inputs::required("OP_REAL_HW", "the input size, HxW"),
        gpu_parity::inputs::required("OP_REAL_OUT", "the prefix of the output files to write"),
    );
    let (h, w) = hw.split_once('x').expect("HxW");
    let hw: (usize, usize) = (h.parse().expect("h"), w.parse().expect("w"));
    let dir = std::path::PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let raw = std::fs::read(input).expect("the input file");
    let (bytes, pixels) = if kind == "blendshape" {
        blendshape_input(&raw)
    } else {
        (raw, 3 * hw.0 * hw.1)
    };
    let n = bytes.len() / pixels;
    assert_eq!(bytes.len(), n * pixels, "whole inputs");

    let card = common::card();
    let (runtime, store) = (&card.runtime, &card.store);
    let batch = 8usize;
    let (lowered, ckpt, scrfd_spec) = lowered_and_ckpt(&kind, &dir, &manifest, hw);
    let precision = match gpu_parity::inputs::optional("OP_REAL_PRECISION").as_deref() {
        None | Some("fp32") => Precision::Fp32,
        Some("fp16") => Precision::Fp16,
        Some(other) => panic!("OP_REAL_PRECISION={other}: fp32 or fp16"),
    };
    let mut session = DeviceSession::with_precision(
        runtime,
        (store, &ModelId::new("real_face")),
        (lowered, &ckpt),
        batch,
        (precision, &TuneTable::new()),
    )
    .expect("a device session");
    let flatten = |rows: &[f32], b: usize| -> Vec<f32> {
        match &scrfd_spec {
            None if kind == "facemesh" => rows
                .chunks(facemesh::OUTPUT_CHANNELS)
                .flat_map(|row| {
                    let mesh = Mesh::split(row).expect("a landmarker row");
                    let mut out = mesh.landmarks.to_vec();
                    out.push(mesh.presence_logit);
                    out
                })
                .collect(),
            None => rows.to_vec(),
            Some(spec) => Heads::split(spec, hw, rows, b)
                .iter()
                .flat_map(|image| {
                    image.levels.iter().flat_map(|l| {
                        l.scores
                            .iter()
                            .chain(&l.boxes)
                            .chain(&l.points)
                            .copied()
                            .collect::<Vec<_>>()
                    })
                })
                .collect(),
        }
    };
    let mut all = Vec::new();
    for chunk in bytes.chunks(batch * pixels) {
        let b = chunk.len() / pixels;
        let out = session
            .run_at(precision, b, chunk)
            .expect("a batch, every value finite");
        all.extend(flatten(&out.rows, b));
    }
    write(format!("{out}.b8.f32"), &all);
    let mut alone = Vec::new();
    for image in bytes.chunks(pixels) {
        let out = session
            .run_at(precision, 1, image)
            .expect("one image, every value finite");
        alone.extend(flatten(&out.rows, 1));
    }
    write(format!("{out}.b1.f32"), &alone);
    eprintln!(
        "{kind} {}: {n} inputs, batch 8 and alone identical: {}",
        precision.name(),
        all == alone
    );
}

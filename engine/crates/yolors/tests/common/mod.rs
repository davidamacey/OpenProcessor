//! Helpers of the integration tests: the committed synthetic fixtures and tolerance checks.

#![allow(
    dead_code,
    reason = "each integration test uses a different subset of the helpers"
)]

pub mod wide_tower;

use std::path::{Path, PathBuf};

use gpu_runtime::Sha256Digest;
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use wide_tower::noise;
use yolors::arch::{Spec, Task, Template, WeightPlan, expected_tensors};
use yolors::manifest::Manifest;
use yolors::reference::{Tensor, Weights};

/// The folder of the committed fixtures.
pub fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// The tiny model's folder.
pub fn tiny_dir() -> PathBuf {
    fixtures().join("tiny_detect")
}

/// The tiny YOLO26 model: its manifest and its architecture, built from the manifest's spec and
/// checked against the template (scale `t` is the fixture's own, so the template gets it).
pub fn tiny() -> (Manifest, Spec) {
    let manifest = Manifest::read(&tiny_dir()).expect("the fixture's model.json");
    let template = Template::builtin("yolo26", Task::Detect)
        .expect("the yolo26 template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    let spec = Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec");
    (manifest, spec)
}

/// The one-class tiny YOLO26 model whose class tower keeps the width of a 20-class model (`make_fixtures.py
/// --wide-cls`): the weights' width is 20, the width `Detect.__init__` builds for one class is 8.
pub fn wide_cls_dir() -> PathBuf {
    fixtures().join("tiny_detect_wide_cls")
}

/// Its manifest and architecture.
pub fn wide_cls() -> (Manifest, Spec) {
    let manifest = Manifest::read(&wide_cls_dir()).expect("the fixture's model.json");
    let template = Template::builtin("yolo26", Task::Detect)
        .expect("the yolo26 template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    let spec = Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec");
    (manifest, spec)
}

/// The goldens `PyTorch` wrote for the one-class wide-tower model.
pub fn wide_cls_golden() -> Weights {
    Weights::read(&wide_cls_dir().join("golden.safetensors")).expect("golden.safetensors")
}

/// The tiny YOLO26 model with every channel count a multiple of 8 (width 0.25, depth 0.33, at most 256 channels: the
/// tensor-core convolution needs it), written by `make_fixtures.py` with `SCALE = [0.33, 0.25, 256]`;
/// only its manifest and weights are committed (no goldens: the FP16 tests compare against the
/// crate's own FP32 path).
pub fn tiny_w8_dir() -> PathBuf {
    fixtures().join("tiny_detect_w8")
}

/// Its manifest and architecture.
pub fn tiny_w8() -> (Manifest, Spec) {
    let manifest = Manifest::read(&tiny_w8_dir()).expect("the fixture's model.json");
    let template = Template::builtin("yolo26", Task::Detect)
        .expect("the yolo26 template")
        .with_scale("t", [0.33, 0.25, 256.0]);
    let spec = Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec");
    (manifest, spec)
}

/// The goldens `PyTorch` wrote for the tiny model.
pub fn golden() -> Weights {
    Weights::read(&tiny_dir().join("golden.safetensors")).expect("golden.safetensors")
}

/// The planar `uint8` bytes of an NCHW float image of 0 to 255.
pub fn bytes(image: &Tensor) -> Vec<u8> {
    image.data.iter().map(|v| *v as u8).collect()
}

/// Asserts `got` is within `1e-5 + rtol * |want|` of `want`, element by element.
pub fn assert_close(what: &str, got: &[f32], want: &[f32], rtol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| ((g - w).abs() - 1e-5 - rtol * w.abs(), *g, *w))
        .fold(
            (f32::NEG_INFINITY, 0.0, 0.0),
            |a, b| if b.0 > a.0 { b } else { a },
        );
    assert!(
        worst.0 <= 0.0,
        "{what}: {} against {} (excess {})",
        worst.1,
        worst.2,
        worst.0
    );
}

/// Asserts `got` is within `atol` of `want`, element by element (pixel coordinates, whose sums cancel to
/// values a relative bound would not hold to).
pub fn assert_within(what: &str, got: &[f32], want: &[f32], atol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| ((g - w).abs(), *g, *w))
        .fold((0.0, 0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a });
    assert!(
        worst.0 <= atol,
        "{what}: {} against {} (difference {})",
        worst.1,
        worst.2,
        worst.0
    );
}

/// Asserts the rows `[x1, y1, x2, y2, score, class]` of `got` and `want` are the same set, each row
/// matched by class and by coordinates within `1e-3 + 1e-4 * |value|`, and that `got` is ordered by
/// score. Two scores that `PyTorch`'s f32 and this crate's f64 sums leave equal or a rounding apart may
/// swap places, which is why the order is not compared.
pub fn assert_same_rows(what: &str, got: &[f32], want: &[f32]) {
    assert_rows_within(what, got, want, |value, _| 1e-3 + 1e-4 * value.abs());
}

/// The same set of rows for two FP16 runs (the device's and the host emulation's): a coordinate or
/// score may differ by one FP16 step of the quantity it was decoded from. The network input is
/// 64 pixels, so a coordinate's step is `64 * 2^-10`; a score's is `2^-10` (it lies in [0, 1]).
/// Measured on an RTX A6000: the largest difference of matched rows is 0.027 pixel and 4.9e-4 score.
pub fn assert_same_fp16_rows(what: &str, got: &[f32], want: &[f32]) {
    const STEP: f32 = 1.0 / 1024.0;
    assert_rows_within(what, got, want, |_, column| {
        if column == 4 { STEP } else { 64.0 * STEP }
    });
}

fn assert_rows_within(
    what: &str,
    got: &[f32],
    want: &[f32],
    tolerance: impl Fn(f32, usize) -> f32,
) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let rows = |v: &[f32]| v.chunks(6).map(<[f32]>::to_vec).collect::<Vec<_>>();
    let (got, want) = (rows(got), rows(want));
    assert!(
        got.windows(2).all(|w| w[0][4] >= w[1][4] - 1e-6),
        "{what}: scores are not in order"
    );
    let mut free: Vec<bool> = vec![true; got.len()];
    for w in &want {
        let at = got.iter().enumerate().position(|(i, g)| {
            free[i]
                && g[5].to_bits() == w[5].to_bits()
                && g.iter()
                    .zip(w)
                    .take(5)
                    .enumerate()
                    .all(|(column, (a, b))| (a - b).abs() <= tolerance(*b, column))
        });
        let i = at.unwrap_or_else(|| panic!("{what}: no row matches {w:?}"));
        free[i] = false;
    }
}

/// The folder of a committed tiny oriented-box or classification model (`make_task_fixtures.py`).
pub fn task_dir(name: &str) -> PathBuf {
    fixtures().join(name)
}

/// Such a model's manifest and architecture, built from its spec and checked against the template
/// of its family and task (scale `t` is the fixture's own, so the template gets it).
pub fn task_model(name: &str) -> (Manifest, Spec) {
    let manifest = Manifest::read(&task_dir(name)).expect("the fixture's model.json");
    let task = Task::parse(manifest.task.as_deref().unwrap_or("")).expect("a task");
    let template = Template::builtin(&manifest.architecture, task)
        .expect("a template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    let spec = Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec");
    (manifest, spec)
}

/// A task fixture's manifest, and its architecture at the width of `tiny_detect_w8` (`[depth, width,
/// max_channels]`), where every channel count is a multiple of 8 and FP16 has a tensor-core form. The committed
/// task fixtures are narrower.
pub fn widened_spec(name: &str) -> (Manifest, Spec) {
    let (fixture, tiny) = task_model(name);
    let template = Template::builtin(&fixture.architecture, tiny.task)
        .expect("a template")
        .with_scale("t", [0.33, 0.25, 256.0]);
    let layers = Spec::from_template(&template, &fixture)
        .expect("the architecture")
        .layers;
    // A template knows no weights and no input size: the strides and the suppression recipe stay the fixture's.
    let mut spec = Spec { layers, ..tiny };
    // The class towers are as wide as the head's first level (`Detect.__init__`, for these few classes).
    if spec.class_hidden.is_some() {
        let first = spec.layers.last().expect("a head").from[0];
        spec.class_hidden = Some(spec.layers[first].c_out);
    }
    (fixture, spec)
}

/// A fixture's architecture widened ([`widened_spec`]) with synthetic weights, as a model folder on disk
/// (deleted on drop).
pub struct Widened {
    pub dir: tempfile::TempDir,
    pub manifest: Manifest,
    pub spec: Spec,
}

/// The widened model of the task fixture `name`.
pub fn widened(name: &str) -> Widened {
    let (_, spec) = widened_spec(name);
    let dir = tempfile::tempdir().expect("a folder");
    let text = std::fs::read_to_string(task_dir(name).join("model.json")).expect("model.json");
    let mut json: serde_json::Value = serde_json::from_str(&text).expect("json");
    json["tensors"] = write_weights(&spec, &dir.path().join("model.safetensors")).into();
    let manifest = Manifest::parse(&json.to_string()).expect("a manifest");
    Widened {
        dir,
        manifest,
        spec,
    }
}

/// Writes every tensor `spec` reads, with fixed pseudo-random values, and returns the manifest's table of them.
fn write_weights(spec: &Spec, path: &Path) -> serde_json::Map<String, serde_json::Value> {
    let plan = expected_tensors(spec).expect("the tensors");
    let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = plan
        .iter()
        .flat_map(WeightPlan::parts)
        .enumerate()
        .map(|(at, part)| {
            let taps: usize = part.shape.iter().skip(1).product();
            // A one-to-many head keeps only the rows above a score floor: class biases near zero keep some.
            let scale = if part.shape.len() == 1 && part.name.contains(".cv3.") {
                0.5
            } else {
                1.5 / (taps as f32).sqrt()
            };
            let data = noise(part.shape.iter().product(), at as u32 * 7919 + 1)
                .flat_map(|v| (v * scale).to_le_bytes())
                .collect();
            (part.name, part.shape, data)
        })
        .collect();
    let views = tensors.iter().map(|(name, shape, data)| {
        let view = TensorView::new(Dtype::F32, shape.clone(), data).expect("a tensor view");
        (name.as_str(), view)
    });
    safetensors::serialize_to_file(views, None, path).expect("the weights file");
    tensors
        .iter()
        .map(|(name, shape, data)| {
            let entry = serde_json::json!({
                "shape": shape,
                "precision": "fp32",
                "sha256": Sha256Digest::of(data).to_string(),
            });
            (name.clone(), entry)
        })
        .collect()
}

/// The goldens `PyTorch` wrote for a tiny oriented-box or classification model.
pub fn task_golden(name: &str) -> Weights {
    Weights::read(&task_dir(name).join("golden.safetensors")).expect("golden.safetensors")
}

/// Rows `[x1, y1, x2, y2, score, class, extras..]` (or an oriented row) as the same set, each matched by class
/// and by values within `2e-3 + 2e-4 * |value|`. Two scores that `PyTorch`'s f32 and this crate's f64 sums
/// leave a rounding apart may swap places, which is why the order is not compared.
pub fn same_rows(what: &str, got: &[Vec<f32>], want: &[Vec<f32>]) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{what}: {} rows against {}", got.len(), want.len()));
    }
    let mut free = vec![true; got.len()];
    for w in want {
        let at = got.iter().enumerate().position(|(i, g)| {
            free[i]
                && (g[5] - w[5]).abs() < 0.5
                && g.iter()
                    .zip(w)
                    .all(|(a, b)| (a - b).abs() <= 2e-3 + 2e-4 * b.abs())
        });
        match at {
            Some(i) => free[i] = false,
            None => return Err(format!("{what}: no row matches {w:?}")),
        }
    }
    Ok(())
}

/// The rows of one image of a served `[n, k, width]` tensor that hold a detection (a score above zero).
pub fn served_rows(rows: &Tensor, image: usize) -> Vec<Vec<f32>> {
    let (k, width) = (rows.shape[1], rows.shape[2]);
    rows.data[image * k * width..(image + 1) * k * width]
        .chunks(width)
        .filter(|r| r[4] > 0.0)
        .map(<[f32]>::to_vec)
        .collect()
}

/// Rows kept per image by the detection heads.
pub const MAX_ROWS: usize = 300;

/// Writes one detection as the row `[x1, y1, x2, y2, score, class]` at `index` of `out`.
pub fn put_row(out: &mut [f32], index: usize, d: &yolors::Detection) {
    let at = index * 6;
    out[at..at + 6].copy_from_slice(&[
        d.bbox[0],
        d.bbox[1],
        d.bbox[2],
        d.bbox[3],
        d.score,
        d.class as f32,
    ]);
}

/// Writes `values` as little-endian `f32`s to `path`.
pub fn write_f32(path: &str, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).expect("an output file");
    eprintln!("wrote {path}");
}

//! Helpers of the integration tests: the committed synthetic fixtures
//! (`tests/fixtures/make_fixtures.py`), ONNX Runtime's goldens and the layout changes between the
//! reference's `[c][h][w]` and the program's `[pixel][c]`.

#![allow(
    dead_code,
    reason = "each integration test uses a different subset of the helpers"
)]

use std::path::PathBuf;

use ppocr_rs::manifest::Manifest;
use ppocr_rs::reference::ops::Chw;
use ppocr_rs::reference::{Stages, normalise};
use ppocr_rs::tensors::{det_tensors, rec_tensors};
use ppocr_rs::weights::{self, Checkpoint};
use ppocr_rs::{DetSpec, RecSpec};
use safetensors::SafeTensors;

/// The folder of a fixture.
pub fn dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// The tiny detector: manifest, spec and the verified checkpoint.
pub fn tiny_det() -> (Manifest, DetSpec, Checkpoint) {
    let manifest = Manifest::read(&dir("tiny_det")).expect("the fixture's model.json");
    let spec = DetSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = weights::read(&dir("tiny_det"), &manifest, &det_tensors(&spec))
        .expect("the fixture's weights");
    (manifest, spec, ckpt)
}

/// The tiny recogniser: manifest, spec and the verified checkpoint.
pub fn tiny_rec() -> (Manifest, RecSpec, Checkpoint) {
    let manifest = Manifest::read(&dir("tiny_rec")).expect("the fixture's model.json");
    let spec = RecSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = weights::read(&dir("tiny_rec"), &manifest, &rec_tensors(&spec))
        .expect("the fixture's weights");
    (manifest, spec, ckpt)
}

/// ONNX Runtime's tensors of a tiny network, by `case/stage`.
pub struct Golden(Vec<u8>);

impl Golden {
    /// Reads `golden.safetensors` of the fixture folder `name`.
    pub fn open(name: &str) -> Self {
        Self(std::fs::read(dir(name).join("golden.safetensors")).expect("golden.safetensors"))
    }

    /// A tensor as FP32 values and its shape.
    pub fn f32(&self, key: &str) -> (Vec<f32>, Vec<usize>) {
        let st = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        let t = st
            .tensor(key)
            .unwrap_or_else(|_| panic!("no golden `{key}`"));
        (weights::f32_le(t.data()), t.shape().to_vec())
    }

    /// The `uint8` planes of a case and their height and width.
    pub fn input(&self, case: &str) -> (Vec<u8>, (usize, usize)) {
        let st = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        let t = st
            .tensor(&format!("{case}/input"))
            .unwrap_or_else(|_| panic!("no input `{case}`"));
        (t.data().to_vec(), (t.shape()[1], t.shape()[2]))
    }

    /// The stages the golden holds for `case`, by name.
    pub fn stage_names(&self, case: &str) -> Vec<String> {
        let st = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        let prefix = format!("{case}/");
        st.names()
            .into_iter()
            .filter_map(|n| n.strip_prefix(&prefix))
            .filter(|n| *n != "input")
            .map(str::to_owned)
            .collect()
    }
}

/// The normalised image of `planes`, as the reference reads it.
pub fn image(planes: &[u8], hw: (usize, usize), input: &ppocr_rs::InputSpec) -> Chw {
    normalise(planes, hw, input)
}

/// Largest absolute difference over the larger of 1 and the scale of `want`: the converter's metric.
pub fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "sizes differ");
    let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let diff = got
        .iter()
        .zip(want)
        .fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
    if scale == 0.0 { diff } else { diff / scale }
}

/// `[pixel][c_buf]` rows with the channels `c_off..c_off + c` taken, as `[c][pixel]`.
pub fn rows_to_chw(rows: &[f32], c_buf: usize, (c_off, c): (usize, usize)) -> Vec<f32> {
    let pixels = rows.len() / c_buf;
    let mut out = vec![0.0; pixels * c];
    for p in 0..pixels {
        for ch in 0..c {
            out[ch * pixels + p] = rows[p * c_buf + c_off + ch];
        }
    }
    out
}

/// The stage `name` of a reference pass.
pub fn stage<'a>(stages: &'a Stages, name: &str) -> &'a [f32] {
    stages
        .get(name)
        .unwrap_or_else(|| panic!("no stage `{name}`"))
}

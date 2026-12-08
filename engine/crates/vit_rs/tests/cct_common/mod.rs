//! Helpers of the plate reader's integration tests: the committed synthetic fixtures
//! (`tests/fixtures/make_cct_fixtures.py`), ONNX Runtime's goldens and the NCHW-to-NHWC change the
//! source graph's stem outputs need.

#![allow(
    dead_code,
    reason = "each integration test uses a different subset of the helpers"
)]

use std::path::PathBuf;

use vit_rs::cct::{CctSpec, expected_tensors};
use vit_rs::manifest::Manifest;
use vit_rs::weights::{self, Checkpoint};

use crate::common::Golden;

/// The six synthetic plate crops of the fixtures.
pub const CROPS: [&str; 6] = ["plate0", "plate1", "plate2", "plate3", "plate4", "plate5"];

/// The folder of the tiny reader.
pub fn cct_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_cct")
}

/// The tiny reader: manifest, spec and the verified checkpoint.
pub fn tiny_cct() -> (Manifest, CctSpec, Checkpoint) {
    let manifest = Manifest::read(&cct_dir()).expect("the fixture's model.json");
    let spec = CctSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = weights::read(&cct_dir(), &manifest, &expected_tensors(&spec))
        .expect("the fixture's weights");
    (manifest, spec, ckpt)
}

/// ONNX Runtime's tensors of the tiny reader.
pub fn golden() -> Golden {
    Golden::from_dir(&cct_dir())
}

/// `[c][h][w]` as `[h * w][c]`.
pub fn nchw_to_rows(x: &[f32], (c, h, w): (usize, usize, usize)) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for ch in 0..c {
        for p in 0..h * w {
            out[p * c + ch] = x[ch * h * w + p];
        }
    }
    out
}

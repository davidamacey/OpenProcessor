//! Helpers of the integration tests: the committed synthetic fixtures and tolerance checks.

#![allow(
    dead_code,
    reason = "each integration test uses a different subset of the helpers"
)]

use std::path::{Path, PathBuf};

use safetensors::SafeTensors;
use vit_rs::arch::{PeSpec, expected_tensors};
use vit_rs::manifest::Manifest;
use vit_rs::weights::{self, Checkpoint, layout::f32_le};

/// The two buckets of the tiny model and its two golden images per bucket.
pub const BUCKETS: [usize; 2] = [32, 24];

/// The committed fixture folder `name` (`tests/fixtures/make_fixtures.py` and
/// `make_clip_fixtures.py` wrote them).
pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// The folder of the tiny PE model.
pub fn tiny_dir() -> PathBuf {
    fixture("tiny_pe")
}

/// The tiny model: manifest, spec and the verified checkpoint.
pub fn tiny() -> (Manifest, PeSpec, Checkpoint) {
    let manifest = Manifest::read(&tiny_dir()).expect("the fixture's model.json");
    let spec = PeSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = weights::read(&tiny_dir(), &manifest, &expected_tensors(&spec))
        .expect("the fixture's weights");
    (manifest, spec, ckpt)
}

/// `PyTorch`'s tensors of the tiny model.
pub struct Golden(Vec<u8>);

impl Golden {
    /// Reads `golden.safetensors` of the tiny PE model.
    pub fn read() -> Self {
        Self::open(&tiny_dir())
    }

    /// Reads `golden.safetensors` of the fixture folder `dir`.
    pub fn open(dir: &Path) -> Self {
        Self(std::fs::read(dir.join("golden.safetensors")).expect("golden.safetensors"))
    }

    /// The `i32` values of `name`.
    pub fn i32s(&self, name: &str) -> Vec<i32> {
        let store = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        store
            .tensor(name)
            .unwrap_or_else(|_| panic!("{name}"))
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()
    }

    /// The values of the `int64` tensor `name`.
    pub fn i64s(&self, name: &str) -> Vec<i64> {
        let store = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        store
            .tensor(name)
            .unwrap_or_else(|_| panic!("{name}"))
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect()
    }

    /// The FP32 values of `name`.
    pub fn f32s(&self, name: &str) -> Vec<f32> {
        let store = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        f32_le(
            store
                .tensor(name)
                .unwrap_or_else(|_| panic!("{name}"))
                .data(),
        )
    }

    /// The bytes of the `uint8` tensor `name`.
    pub fn u8s(&self, name: &str) -> Vec<u8> {
        let store = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        store
            .tensor(name)
            .unwrap_or_else(|_| panic!("{name}"))
            .data()
            .to_vec()
    }
}

/// Asserts the largest difference of `got` from `want` is at most `tol` of the largest `|want|`
/// (the converter's own measure of agreement, `weights/reference.py`).
pub fn assert_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst <= tol * scale,
        "{what}: worst difference {worst} is {} of the scale {scale} (limit {tol})",
        worst / scale
    );
}

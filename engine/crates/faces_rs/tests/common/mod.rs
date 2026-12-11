//! Helpers of the integration tests: the committed synthetic fixtures
//! (`tests/fixtures/make_fixtures.py`), ONNX Runtime's goldens, and the tolerances of plan section 9.3
//! (rung 3): detector scores 1e-4, box distances 1e-3 px, embedding cosine 0.99999.

#![allow(
    dead_code,
    reason = "each integration test uses a different subset of the helpers"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, NoSink, PinnedPool, VramBudget, WeightStore,
};
use safetensors::{Dtype, SafeTensors};

/// The score tolerance of the detector against the oracle (absolute).
pub const SCORE_ABS: f32 = 1e-4;
/// The box and keypoint tolerance in pixels: a distance in strides times the stride.
pub const BOX_PX: f32 = 1e-3;
/// The least cosine of an embedding with the oracle's.
pub const COSINE_MIN: f64 = 0.99999;
/// The relative error (to the largest value) allowed per stage of the FP32 forward.
pub const STAGE_RTOL: f32 = 1e-4;

/// The folder of a committed fixture.
pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// ONNX Runtime's tensors and the input images of a fixture.
pub struct Golden(BTreeMap<String, (Vec<usize>, Vec<u8>, Dtype)>);

impl Golden {
    pub fn open(folder: &Path) -> Self {
        let bytes = std::fs::read(folder.join("golden.safetensors")).expect("golden.safetensors");
        let tensors = SafeTensors::deserialize(&bytes).expect("a safetensors file");
        Self(
            tensors
                .names()
                .into_iter()
                .map(|n| {
                    let t = tensors.tensor(n).expect("a tensor");
                    (
                        n.to_string(),
                        (t.shape().to_vec(), t.data().to_vec(), t.dtype()),
                    )
                })
                .collect(),
        )
    }

    fn entry(&self, name: &str) -> &(Vec<usize>, Vec<u8>, Dtype) {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("golden `{name}`"))
    }

    pub fn f32(&self, name: &str) -> Vec<f32> {
        let (_, bytes, dtype) = self.entry(name);
        assert_eq!(*dtype, Dtype::F32, "{name}");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    pub fn u8(&self, name: &str) -> Vec<u8> {
        let (_, bytes, dtype) = self.entry(name);
        assert_eq!(*dtype, Dtype::U8, "{name}");
        bytes.clone()
    }
}

/// The largest absolute difference over the largest absolute value of `want`.
pub fn relative(want: &[f32], got: &[f32]) -> f32 {
    assert_eq!(want.len(), got.len());
    let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs())).max(1e-30);
    want.iter()
        .zip(got)
        .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()))
        / scale
}

/// The largest absolute difference.
pub fn worst(want: &[f32], got: &[f32]) -> f32 {
    assert_eq!(want.len(), got.len());
    want.iter()
        .zip(got)
        .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()))
}

/// The cosine of two vectors.
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

/// A copy of a fixture folder to damage, in a temporary directory.
pub fn copy_of(name: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a temporary directory");
    for file in ["model.json", "model.safetensors"] {
        std::fs::copy(fixture(name).join(file), dir.path().join(file)).expect("a fixture file");
    }
    dir
}

/// The kernel runtime of card 0 and a weight store on the same context.
pub struct Card {
    pub runtime: Arc<NnRuntime>,
    pub store: WeightStore<CudaDevice>,
}

/// The card and its weight store, or `None` (with a note) unless `CUDAKIT_REQUIRE_GPU=1`.
pub fn card() -> Option<Card> {
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return None;
    }
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    // One context for the kernels and the weight store: a graph capture pauses cudarc's event
    // tracking on the runtime's context only (`CudaDevice::open_on`).
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone()).expect("the device"),
    );
    let (_, total) = gpu_runtime::VramProbe::mem_info(dev.as_ref()).expect("memory");
    let gov = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: total / 2,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            dev.clone(),
        )
        .expect("a governor"),
    );
    let staging = Arc::new(PinnedPool::new(dev.clone(), 1 << 20, 2).expect("staging"));
    let store = WeightStore::new(dev, gov, staging, Arc::new(NoSink), Duration::from_secs(60));
    Some(Card { runtime, store })
}

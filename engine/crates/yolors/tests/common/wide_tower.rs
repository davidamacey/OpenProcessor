//! A tiny detector whose class tower has a hidden width of the caller's choice, as a model folder on disk.

use gpu_runtime::Sha256Digest;
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use yolors::arch::{Spec, Task, Template, expected_tensors};
use yolors::manifest::Manifest;
use yolors::reference::{Tensor, Weights};

use super::tiny_w8_dir;

/// The model: its folder (deleted on drop), manifest, architecture and tensors.
pub struct WideTower {
    pub dir: tempfile::TempDir,
    pub manifest: Manifest,
    pub spec: Spec,
    pub weights: Weights,
}

impl WideTower {
    /// `tiny_detect_w8`, whose other channel counts are multiples of 8, with a class tower of `width` channels, as
    /// `Detect.__init__` builds it for `width` classes (`c3 = max(ch[0], min(nc, 100))`). The tensors whose
    /// shape the tower changes are random ones; the others are the fixture's.
    pub fn new(width: usize) -> Self {
        let text = std::fs::read_to_string(tiny_w8_dir().join("model.json")).expect("model.json");
        let mut json: serde_json::Value = serde_json::from_str(&text).expect("json");
        widen(&mut json, width);
        let spec = spec_of(&json);
        let weights = tensors_of(&spec);
        let dir = tempfile::tempdir().expect("a folder");
        let plan = expected_tensors(&spec).expect("the tensors");
        let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = plan
            .iter()
            .map(|p| {
                let t = weights.get(&p.name);
                let le = t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
                (p.name.clone(), p.shape.clone(), le)
            })
            .collect();
        for (name, shape, data) in &bytes {
            json["tensors"][name]["shape"] = shape.clone().into();
            json["tensors"][name]["sha256"] = Sha256Digest::of(data).to_string().into();
        }
        let views = bytes.iter().map(|(name, shape, data)| {
            let view = TensorView::new(Dtype::F32, shape.clone(), data).expect("a tensor view");
            (name.as_str(), view)
        });
        safetensors::serialize_to_file(views, None, &dir.path().join("model.safetensors"))
            .expect("the weights file");
        let manifest = Manifest::parse(&json.to_string()).expect("a manifest");
        Self {
            dir,
            manifest,
            spec,
            weights,
        }
    }
}

/// Sets the hidden width of every level's class tower in the manifest's live graph.
fn widen(json: &mut serde_json::Value, width: usize) {
    let head = json["spec"]["layers"]
        .as_array_mut()
        .and_then(|layers| layers.last_mut())
        .expect("the head");
    for level in ["0", "1", "2"] {
        let tower = &mut head["children"]["one2one_cv3"]["children"][level]["children"];
        for block in ["0", "1"] {
            tower[block]["children"]["1"]["attrs"]["c2"] = width.into();
        }
        tower["2"]["attrs"]["c1"] = width.into();
    }
}

fn spec_of(json: &serde_json::Value) -> Spec {
    let manifest = Manifest::parse(&json.to_string()).expect("a manifest");
    let template = Template::builtin("yolo26", Task::Detect)
        .expect("the yolo26 template")
        .with_scale("t", [0.33, 0.25, 256.0]);
    Spec::from_manifest_with(&manifest, &template).expect("the architecture")
}

/// Numbers in `-1..1` from a fixed sequence.
pub fn noise(len: usize, seed: u32) -> impl Iterator<Item = f32> {
    let mut x = seed | 1;
    (0..len).map(move |_| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x >> 8) as f32 / 8_388_608.0 - 1.0
    })
}

/// The fixture's tensors, those whose shape the wider tower changed replaced by random ones.
fn tensors_of(spec: &Spec) -> Weights {
    let mut w = Weights::read(&tiny_w8_dir().join("model.safetensors")).expect("weights");
    let mut replaced = 0;
    for (at, plan) in expected_tensors(spec)
        .expect("the tensors")
        .iter()
        .enumerate()
    {
        if w.get(&plan.name).shape == plan.shape {
            continue;
        }
        replaced += 1;
        let taps: usize = plan.shape.iter().skip(1).product();
        let scale = 1.5 / (taps as f32).sqrt();
        let data = noise(plan.shape.iter().product(), at as u32 * 7919 + 1)
            .map(|v| v * scale)
            .collect();
        w.insert(&plan.name, Tensor::new(plan.shape.clone(), data));
    }
    assert!(replaced > 6, "the tower's tensors change shape: {replaced}");
    w
}

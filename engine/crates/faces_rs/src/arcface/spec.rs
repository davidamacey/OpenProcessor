//! The recogniser's graph attributes, read from the manifest's `spec` (written by
//! `export/weights/arcface.py` from the source graph) and the tensors they imply.

use serde::Deserialize;

use crate::SpecError;
use crate::manifest::Manifest;
use crate::normalize::Normalize;
use crate::weights::TensorPlan;

/// One stage of the backbone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageSpec {
    /// Blocks.
    pub blocks: usize,
    /// Output channels of every block.
    pub planes: usize,
    /// The stride of the first block (2: it has a strided 1 x 1 shortcut).
    pub stride: usize,
}

/// The attributes of the recogniser.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArcfaceSpec {
    /// `iresnet`.
    pub family: String,
    /// The input size, height and width (112 x 112).
    pub input_size: [usize; 2],
    /// Channels of the stem.
    pub stem: usize,
    /// The stages.
    pub stages: Vec<StageSpec>,
    /// Values of the embedding.
    pub embedding: usize,
    /// The last map's height and width.
    pub final_map: [usize; 2],
    /// The pixel normalisation.
    pub normalize: Normalize,
}

impl ArcfaceSpec {
    /// Reads and checks the spec of a manifest.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another family, [`SpecError::Spec`] for a malformed or
    /// inconsistent attribute and [`SpecError::NotBuilt`] for a form of the recogniser this crate does
    /// not build.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        let spec: Self = manifest.spec_of("iresnet")?;
        spec.check()?;
        if !manifest.class_names.is_empty() {
            return Err(SpecError::Spec(
                "the recogniser classifies nothing, it has no class names".into(),
            ));
        }
        Ok(spec)
    }

    fn check(&self) -> Result<(), SpecError> {
        let bad = |reason: String| Err(SpecError::Spec(reason));
        if self.family != "iresnet" {
            return Err(SpecError::UnknownArchitecture(self.family.clone()));
        }
        if self.stem == 0 || self.embedding == 0 || self.stages.is_empty() {
            return bad("an empty network".into());
        }
        if self.stages.iter().any(|s| s.blocks == 0 || s.planes == 0) {
            return bad("a stage with no blocks or no channels".into());
        }
        if self.stages.iter().any(|s| s.stride != 2) {
            return Err(SpecError::NotBuilt(
                "a stage whose first block has a stride other than 2".into(),
            ));
        }
        let scale = 1 << self.stages.len();
        let [h, w] = self.input_size;
        if h == 0 || h % scale != 0 || h != w || self.final_map != [h / scale, w / scale] {
            return bad(format!(
                "input {:?} and last map {:?} for {} stages of stride 2",
                self.input_size,
                self.final_map,
                self.stages.len()
            ));
        }
        self.normalize.check("stem")?;
        Ok(())
    }

    /// The checkpoint tensors the recogniser needs, with their shapes.
    #[must_use]
    pub fn tensors(&self) -> Vec<TensorPlan> {
        tensors(self)
    }
}

/// The checkpoint tensors a recogniser of `spec` needs, with their shapes.
#[must_use]
pub fn tensors(spec: &ArcfaceSpec) -> Vec<TensorPlan> {
    let mut out = Vec::new();
    let mut conv = |name: String, oc: usize, ic: usize, k: usize| {
        out.push(TensorPlan::new(format!("{name}.weight"), &[oc, ic, k, k]));
        out.push(TensorPlan::new(format!("{name}.bias"), &[oc]));
    };
    let mut c = spec.stem;
    conv("stem".to_owned(), c, 3, 3);
    let mut vectors: Vec<(String, usize)> = vec![("stem.prelu".to_owned(), c)];
    for (i, stage) in spec.stages.iter().enumerate() {
        for j in 0..stage.blocks {
            let name = format!("layer{}.{j}", i + 1);
            vectors.push((format!("{name}.bn.scale"), c));
            vectors.push((format!("{name}.bn.shift"), c));
            conv(format!("{name}.conv1"), stage.planes, c, 3);
            vectors.push((format!("{name}.prelu"), stage.planes));
            conv(format!("{name}.conv2"), stage.planes, stage.planes, 3);
            if j == 0 {
                conv(format!("{name}.shortcut"), stage.planes, c, 1);
            }
            c = stage.planes;
        }
    }
    let [fh, fw] = spec.final_map;
    out.push(TensorPlan::new("fc.weight", &[spec.embedding, c, fh, fw]));
    out.push(TensorPlan::new("fc.bias", &[spec.embedding]));
    out.extend(vectors.into_iter().map(|(n, c)| TensorPlan::new(n, &[c])));
    out
}

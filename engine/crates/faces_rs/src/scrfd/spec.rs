//! The detector's graph attributes, read from the manifest's `spec` (written by
//! `export/weights/scrfd.py` from the source graph) and the tensors they imply.
//!
//! Every attribute the converter records is read and checked: a value this crate does not build is a
//! [`SpecError`], never a silent default.

use serde::Deserialize;

use crate::SpecError;
use crate::manifest::Manifest;
use crate::normalize::Normalize;
use crate::weights::TensorPlan;

/// The strides of the three pyramid levels.
pub const STRIDES: [usize; 3] = [8, 16, 32];

/// One stage of the backbone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageSpec {
    /// Basic blocks.
    pub blocks: usize,
    /// Output channels of every block.
    pub planes: usize,
    /// The stride of the first block (a stride of 2 also has the pooled shortcut).
    pub stride: usize,
}

/// The neck.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeckSpec {
    /// Channels of every neck map.
    pub channels: usize,
    /// Channels of the three backbone maps the laterals read.
    pub r#in: Vec<usize>,
}

/// The head.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadSpec {
    /// Convolutions of the shared tower of each level.
    pub tower: usize,
    /// Channels of the tower.
    pub feat: usize,
    /// Anchors per cell.
    pub anchors: usize,
    /// Classes (faces).
    pub classes: usize,
    /// Keypoints per face.
    pub keypoints: usize,
    /// The learned box scale of each level, already folded into the box convolution.
    pub reg_scale_folded: Vec<f64>,
}

/// The attributes of the detector.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScrfdSpec {
    /// `scrfd`.
    pub family: String,
    /// The converted input size, height and width.
    pub input_size: [usize; 2],
    /// The pixel normalisation.
    pub normalize: Normalize,
    /// Output channels of the three stem convolutions.
    pub stem: Vec<usize>,
    /// The backbone stages.
    pub stages: Vec<StageSpec>,
    /// The neck.
    pub neck: NeckSpec,
    /// The head.
    pub head: HeadSpec,
    /// The pyramid strides.
    pub strides: Vec<usize>,
}

impl ScrfdSpec {
    /// Reads and checks the spec of a manifest.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another family, [`SpecError::Spec`] for a malformed or
    /// inconsistent attribute and [`SpecError::NotBuilt`] for a form of the detector this crate does
    /// not build.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        let spec: Self = manifest.spec_of("scrfd")?;
        spec.check(&manifest.class_names)?;
        Ok(spec)
    }

    fn check(&self, class_names: &[String]) -> Result<(), SpecError> {
        let bad = |reason: String| Err(SpecError::Spec(reason));
        if self.family != "scrfd" {
            return Err(SpecError::UnknownArchitecture(self.family.clone()));
        }
        if class_names != ["face"] {
            return bad(format!(
                "class names {class_names:?}, the detector has `face`"
            ));
        }
        if self.stem.len() != 3 || self.stem.contains(&0) {
            return Err(SpecError::NotBuilt(format!(
                "a stem of {} convolutions, three are built",
                self.stem.len()
            )));
        }
        let strides: Vec<usize> = self.stages.iter().map(|s| s.stride).collect();
        if self.stages.len() != 4 || strides != [1, 2, 2, 2] {
            return Err(SpecError::NotBuilt(format!(
                "stages of strides {strides:?}, four of [1, 2, 2, 2] are built"
            )));
        }
        if self.stages.iter().any(|s| s.blocks == 0 || s.planes == 0) {
            return bad("a stage with no blocks or no channels".into());
        }
        let planes: Vec<usize> = self.stages[1..].iter().map(|s| s.planes).collect();
        if self.neck.r#in != planes || self.neck.channels == 0 {
            return bad(format!(
                "the neck reads {:?} but the last stages have {planes:?}",
                self.neck.r#in
            ));
        }
        let head = &self.head;
        if head.tower == 0 || head.feat == 0 || head.anchors == 0 {
            return bad("an empty head".into());
        }
        if head.classes != 1 || head.keypoints != 5 {
            return Err(SpecError::NotBuilt(format!(
                "a head of {} classes and {} keypoints, one class and five keypoints are built",
                head.classes, head.keypoints
            )));
        }
        if head.reg_scale_folded.len() != 3 || self.strides != STRIDES {
            return bad(format!("strides {:?}, a scale per level", self.strides));
        }
        self.normalize.check("stem.0")?;
        Ok(())
    }

    /// The checkpoint tensors the detector needs, with their shapes.
    #[must_use]
    pub fn tensors(&self) -> Vec<TensorPlan> {
        tensors(self)
    }
}

/// The checkpoint tensors a detector of `spec` needs, with their shapes.
#[must_use]
pub fn tensors(spec: &ScrfdSpec) -> Vec<TensorPlan> {
    let mut out = Vec::new();
    let mut conv = |name: String, oc: usize, ic: usize, k: usize| {
        out.push(TensorPlan::new(format!("{name}.weight"), &[oc, ic, k, k]));
        out.push(TensorPlan::new(format!("{name}.bias"), &[oc]));
    };
    let mut ic = 3;
    for (i, oc) in spec.stem.iter().enumerate() {
        conv(format!("stem.{i}"), *oc, ic, 3);
        ic = *oc;
    }
    for (i, stage) in spec.stages.iter().enumerate() {
        for j in 0..stage.blocks {
            let name = format!("layer{}.{j}", i + 1);
            conv(format!("{name}.conv1"), stage.planes, ic, 3);
            conv(format!("{name}.conv2"), stage.planes, stage.planes, 3);
            if j == 0 && stage.stride == 2 {
                conv(format!("{name}.shortcut"), stage.planes, ic, 1);
            }
            ic = stage.planes;
        }
    }
    let c = spec.neck.channels;
    for (i, cin) in spec.neck.r#in.iter().enumerate() {
        conv(format!("neck.lateral.{i}"), c, *cin, 1);
    }
    for i in 0..3 {
        conv(format!("neck.fpn.{i}"), c, c, 3);
    }
    for i in 0..2 {
        conv(format!("neck.down.{i}"), c, c, 3);
        conv(format!("neck.pafpn.{i}"), c, c, 3);
    }
    let h = &spec.head;
    for level in 0..3 {
        let mut ic = c;
        for t in 0..h.tower {
            conv(format!("head.{level}.tower.{t}"), h.feat, ic, 3);
            ic = h.feat;
        }
        conv(format!("head.{level}.cls"), h.anchors, ic, 3);
        conv(format!("head.{level}.reg"), 4 * h.anchors, ic, 3);
        conv(format!("head.{level}.kps"), 10 * h.anchors, ic, 3);
    }
    out
}

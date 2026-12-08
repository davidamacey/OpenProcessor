//! The image tower's graph attributes, read from the manifest's `spec` (written by
//! `export/weights/mobileclip.py` from the live `FastViT`).
//!
//! Every attribute the converter records is read and checked: a value this crate does not build is
//! a [`SpecError`], never a silent default.

use serde::Deserialize;

use crate::SpecError;
use crate::arch::spec::attention_head;
use crate::manifest::Manifest;

/// The attributes of a MobileCLIP image tower (`mci2`: repmixer stages, a final attention stage).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MciSpec {
    /// `mci`.
    pub family: String,
    /// Blocks per stage.
    pub layers: Vec<usize>,
    /// Channels per stage.
    pub embed_dims: Vec<usize>,
    /// `repmixer` or `attention`, per stage.
    pub token_mixers: Vec<String>,
    /// The conv-FFN's hidden width over the stage width.
    pub mlp_ratio: f64,
    /// Channels per attention head.
    pub head_dim: usize,
    /// The `RepMixer`'s depthwise kernel.
    pub repmixer_kernel: usize,
    /// The conv-FFN's depthwise kernel.
    pub ffn_kernel: usize,
    /// The position encoding's depthwise kernel (0 when no stage has one).
    pub cpe_kernel: usize,
    /// Which stages start with a position encoding.
    pub cpe_stages: Vec<bool>,
    /// The downsampling depthwise kernel.
    pub down_kernel: usize,
    /// Its stride.
    pub down_stride: usize,
    /// Which stages are entered through a squeeze-excite downsampling (stage 0 never is).
    pub se_downsamples: Vec<bool>,
    /// The head's depthwise kernel.
    pub head_kernel: usize,
    /// The head's width over the last stage's.
    pub head_ratio: f64,
    /// The embedding width.
    pub output_dim: usize,
    /// The input is `uint8 / input_scale`.
    pub input_scale: f64,
    /// The batch norms' epsilon (folded; kept for the record).
    pub bn_eps: f64,
    /// The input sides this model is built for.
    pub buckets: Vec<usize>,
}

/// What a stage's token mixer is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// A depthwise convolution with the identity and the layer scale folded in.
    RepMixer,
    /// Multi-head self-attention over the map's pixels.
    Attention,
}

impl MciSpec {
    /// Reads and checks the spec of a manifest.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another family; [`SpecError::Spec`] for a malformed or
    /// inconsistent attribute; [`SpecError::NotBuilt`] for a form this crate does not build.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        let spec: Self = manifest.spec_of("mobileclip")?;
        spec.check()?;
        Ok(spec)
    }

    fn check(&self) -> Result<(), SpecError> {
        let bad = |reason: String| Err(SpecError::Spec(reason));
        if self.family != "mci" {
            return Err(SpecError::UnknownArchitecture(self.family.clone()));
        }
        let stages = self.layers.len();
        if stages < 2
            || [
                self.embed_dims.len(),
                self.token_mixers.len(),
                self.cpe_stages.len(),
                self.se_downsamples.len(),
            ]
            .iter()
            .any(|n| *n != stages)
        {
            return bad(format!(
                "{stages} stages, but {} widths, {} mixers, {} position flags, {} squeeze flags",
                self.embed_dims.len(),
                self.token_mixers.len(),
                self.cpe_stages.len(),
                self.se_downsamples.len()
            ));
        }
        if self.layers.contains(&0) || self.embed_dims.contains(&0) {
            return bad("a stage with no blocks or no channels".to_owned());
        }
        if self.se_downsamples[0] {
            return bad("stage 0 has no downsampling to squeeze".to_owned());
        }
        for mixer in &self.token_mixers {
            if !matches!(mixer.as_str(), "repmixer" | "attention") {
                return Err(SpecError::NotBuilt(format!("token mixer `{mixer}`")));
            }
        }
        if (self.input_scale - 255.0).abs() > f64::EPSILON {
            return Err(SpecError::NotBuilt(format!(
                "an input scale of {} (the first convolution divides by 255)",
                self.input_scale
            )));
        }
        for (what, k) in [
            ("repmixer kernel", self.repmixer_kernel),
            ("ffn kernel", self.ffn_kernel),
            ("down kernel", self.down_kernel),
            ("head kernel", self.head_kernel),
        ] {
            if k == 0 || k.is_multiple_of(2) {
                return bad(format!("{what} {k} is not odd"));
            }
        }
        if self.cpe_stages.iter().any(|c| *c)
            && (self.cpe_kernel == 0 || self.cpe_kernel.is_multiple_of(2))
        {
            return bad(format!(
                "position encoding kernel {} is not odd",
                self.cpe_kernel
            ));
        }
        if self.down_stride == 0 {
            return bad("down stride 0".to_owned());
        }
        for (i, mixer) in self.mixers().iter().enumerate() {
            let dim = self.embed_dims[i];
            if *mixer == Mixer::Attention
                && (!attention_head(self.head_dim) || !dim.is_multiple_of(self.head_dim))
            {
                return bad(format!(
                    "attention heads of {} channels over a width of {dim}",
                    self.head_dim
                ));
            }
            if self.hidden(i) == 0 || (dim as f64 * self.mlp_ratio).fract() != 0.0 {
                return bad(format!(
                    "mlp ratio {} over a width of {dim}",
                    self.mlp_ratio
                ));
            }
        }
        let last = self.embed_dims[stages - 1] as f64;
        if self.head_ratio < 1.0 || (last * self.head_ratio).fract() != 0.0 || self.output_dim == 0
        {
            return bad(format!(
                "head ratio {} over a width of {last}",
                self.head_ratio
            ));
        }
        if self.buckets.len() != 1 || self.buckets[0] == 0 {
            return bad(format!(
                "buckets {:?} (one square size is built)",
                self.buckets
            ));
        }
        Ok(())
    }

    /// The mixer of each stage.
    #[must_use]
    pub fn mixers(&self) -> Vec<Mixer> {
        self.token_mixers
            .iter()
            .map(|m| {
                if m == "attention" {
                    Mixer::Attention
                } else {
                    Mixer::RepMixer
                }
            })
            .collect()
    }

    /// The conv-FFN's hidden width in stage `i`.
    #[must_use]
    pub fn hidden(&self, i: usize) -> usize {
        (self.embed_dims[i] as f64 * self.mlp_ratio) as usize
    }

    /// The head's channels, the last stage's width times the ratio.
    #[must_use]
    pub fn head_width(&self) -> usize {
        (self.embed_dims[self.embed_dims.len() - 1] as f64 * self.head_ratio) as usize
    }

    /// The input side.
    #[must_use]
    pub fn size(&self) -> usize {
        self.buckets[0]
    }
}

/// The side of a map after a depthwise convolution of kernel `k` and `stride` with `k / 2` padding.
#[must_use]
pub(crate) fn out_side(side: usize, k: usize, stride: usize) -> usize {
    (side + 2 * (k / 2)).saturating_sub(k) / stride + 1
}

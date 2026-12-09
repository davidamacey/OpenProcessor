//! The text tower's graph attributes, read from the manifest's `spec` (written by
//! `export/weights/mobileclip.py` or `export/weights/pe_text.py`).

use serde::Deserialize;

use crate::SpecError;
use crate::arch::spec::attention_head;
use crate::manifest::Manifest;

/// The attributes of a CLIP-style text tower.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextSpec {
    /// `clip_text`.
    pub family: String,
    /// The token width.
    pub width: usize,
    /// Residual attention blocks.
    pub layers: usize,
    /// Attention heads.
    pub heads: usize,
    /// The MLP's hidden width over `width`.
    pub mlp_ratio: f64,
    /// Ids the embedding table holds.
    pub vocab_size: usize,
    /// The position table's rows: the longest input.
    pub context_length: usize,
    /// The embedding width after the final projection.
    pub output_dim: usize,
    /// The layer norms' epsilon.
    pub ln_eps: f64,
    /// A token attends only to itself and the tokens before it.
    pub causal: bool,
    /// Only an input of exactly `context_length` tokens is served (a shorter one would make the
    /// source resample its position table).
    pub fixed_length: bool,
    /// `argmax`: the row of the largest id (the end-of-text token) is pooled.
    pub pool_type: String,
}

impl TextSpec {
    /// Reads and checks the spec of a manifest.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another family; [`SpecError::Spec`] for a malformed
    /// or inconsistent attribute; [`SpecError::NotBuilt`] for a form this crate does not build.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        let spec: Self = manifest.spec_of("clip_text")?;
        spec.check()?;
        Ok(spec)
    }

    fn check(&self) -> Result<(), SpecError> {
        let bad = |reason: String| Err(SpecError::Spec(reason));
        if self.family != "clip_text" {
            return Err(SpecError::UnknownArchitecture(self.family.clone()));
        }
        if self.pool_type != "argmax" {
            return Err(SpecError::NotBuilt(format!(
                "pool type `{}` (only the end-of-text row is pooled)",
                self.pool_type
            )));
        }
        if self.width == 0 || self.heads == 0 || !self.width.is_multiple_of(self.heads) {
            return bad(format!(
                "width {} is not a whole number of {} heads",
                self.width, self.heads
            ));
        }
        let head_dim = self.head_dim();
        if !attention_head(head_dim) {
            return bad(format!("head width {head_dim} is not built"));
        }
        if self.layers == 0
            || self.output_dim == 0
            || self.vocab_size < 2
            || self.context_length == 0
        {
            return bad("layers, widths, vocabulary and context must be positive".to_owned());
        }
        if self.mlp_width() == 0 || (self.width as f64 * self.mlp_ratio).fract() != 0.0 {
            return bad(format!(
                "mlp ratio {} over a width of {}",
                self.mlp_ratio, self.width
            ));
        }
        Ok(())
    }

    /// Channels per attention head.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.width / self.heads
    }

    /// The hidden width of a block's MLP.
    #[must_use]
    pub fn mlp_width(&self) -> usize {
        (self.width as f64 * self.mlp_ratio) as usize
    }
}

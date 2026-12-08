//! The reader's graph attributes, read from the manifest's `spec` (written by
//! `export/weights/identity_text.py` from the source graph) and the class names.
//!
//! Every attribute the converter records is read and checked: a value this crate does not build
//! is a [`SpecError`], never a silent default. The stem is the form the converter reads (four 3 x 3
//! convolutions with `SiLU`, the max-blur pool after the first, a 2 x 2 patch convolution), so the
//! input must be a multiple of four and the token grid its quarter.

use gpu_nn::kernels::attn::MAX_HEAD_DIM;
use serde::Deserialize;

use crate::SpecError;
use crate::manifest::Manifest;

/// Convolutions of the stem, the form the converter reads.
pub const STEM_LAYERS: usize = 4;

/// The attributes of a plate reader (`cct-s-v2-global-model` of `fast-plate-ocr`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CctSpec {
    /// `cct`.
    pub family: String,
    /// Input planes, 3 (RGB).
    pub input_channels: usize,
    /// Input height in pixels.
    pub input_height: usize,
    /// Input width in pixels.
    pub input_width: usize,
    /// Output channels of each stem convolution; the last is the patch convolution's input.
    pub stem_channels: Vec<usize>,
    /// The patch side of the embedding convolution (stride = side).
    pub patch: usize,
    /// Token grid height.
    pub grid_height: usize,
    /// Token grid width.
    pub grid_width: usize,
    /// Tokens, `grid_height * grid_width`.
    pub tokens: usize,
    /// The token width.
    pub width: usize,
    /// Attention heads of the blocks.
    pub heads: usize,
    /// The MLP's hidden width over `width`.
    pub mlp_ratio: f64,
    /// Blocks over the patch tokens.
    pub layers: usize,
    /// Blocks over the reduced tokens.
    pub post_layers: usize,
    /// Attention heads of the token reducer.
    pub reducer_heads: usize,
    /// Character slots: the reducer's learned queries.
    pub slots: usize,
    /// Classes per slot: the alphabet's size.
    pub classes: usize,
    /// The character of an empty slot.
    pub pad_char: String,
}

impl CctSpec {
    /// Reads and checks the spec of a manifest.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another family, [`SpecError::Spec`] for a malformed or
    /// inconsistent attribute (or class names that are not the alphabet the head is), and
    /// [`SpecError::NotBuilt`] for a form of the reader this crate does not build.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        if manifest.architecture != "cct" {
            return Err(SpecError::UnknownArchitecture(
                manifest.architecture.clone(),
            ));
        }
        let spec: Self = serde_json::from_value(manifest.spec.clone())
            .map_err(|e| SpecError::Spec(e.to_string()))?;
        spec.check(&manifest.class_names)?;
        Ok(spec)
    }

    fn check(&self, class_names: &[String]) -> Result<(), SpecError> {
        let bad = |reason: String| Err(SpecError::Spec(reason));
        if self.family != "cct" {
            return Err(SpecError::UnknownArchitecture(self.family.clone()));
        }
        if self.input_channels != 3 {
            return Err(SpecError::NotBuilt(format!(
                "{} input channels (the reader takes RGB planes)",
                self.input_channels
            )));
        }
        if self.stem_channels.len() != STEM_LAYERS || self.stem_channels.contains(&0) {
            return bad(format!(
                "stem channels {:?}: the reader has {STEM_LAYERS} stem convolutions",
                self.stem_channels
            ));
        }
        if self.patch != 2 {
            return Err(SpecError::NotBuilt(format!(
                "a patch side of {}",
                self.patch
            )));
        }
        let quarter = |side: usize| (side > 0 && side.is_multiple_of(4)).then_some(side / 4);
        if quarter(self.input_height) != Some(self.grid_height)
            || quarter(self.input_width) != Some(self.grid_width)
            || self.tokens != self.grid_height * self.grid_width
        {
            return bad(format!(
                "a {}x{} input does not make a {}x{} grid of {} tokens (the blur pool and the patch \
                 convolution each halve it)",
                self.input_height, self.input_width, self.grid_height, self.grid_width, self.tokens
            ));
        }
        for (what, heads) in [
            ("blocks", self.heads),
            ("token reducer", self.reducer_heads),
        ] {
            if heads == 0 || !self.width.is_multiple_of(heads) || self.width / heads > MAX_HEAD_DIM
            {
                return bad(format!(
                    "{what}: {heads} heads over width {} (a head is 1 to {MAX_HEAD_DIM} channels)",
                    self.width
                ));
            }
        }
        if self.width == 0 || self.layers == 0 || self.post_layers == 0 || self.slots == 0 {
            return bad("width, layers, post layers and slots must be positive".to_owned());
        }
        if self.mlp_width() == 0 || (self.width as f64 * self.mlp_ratio).fract() != 0.0 {
            return bad(format!(
                "an MLP ratio of {} over width {}",
                self.mlp_ratio, self.width
            ));
        }
        self.check_classes(class_names)
    }

    fn check_classes(&self, class_names: &[String]) -> Result<(), SpecError> {
        let bad = |reason: String| Err(SpecError::Spec(reason));
        if class_names.len() != self.classes || self.classes < 2 {
            return bad(format!(
                "{} class names for a head of {} classes",
                class_names.len(),
                self.classes
            ));
        }
        if class_names.iter().any(|c| c.chars().count() != 1) {
            return bad("a class is one character".to_owned());
        }
        let mut seen = std::collections::BTreeSet::new();
        if !class_names.iter().all(|c| seen.insert(c.as_str())) {
            return bad("class names repeat".to_owned());
        }
        if !class_names.contains(&self.pad_char) || self.pad_char.chars().count() != 1 {
            return bad(format!(
                "the pad character {:?} is not one of the classes",
                self.pad_char
            ));
        }
        Ok(())
    }

    /// Channels per attention head of the blocks.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.width / self.heads
    }

    /// Channels per attention head of the token reducer.
    #[must_use]
    pub fn reducer_head_dim(&self) -> usize {
        self.width / self.reducer_heads
    }

    /// The hidden width of a block's MLP.
    #[must_use]
    pub fn mlp_width(&self) -> usize {
        (self.width as f64 * self.mlp_ratio) as usize
    }
}

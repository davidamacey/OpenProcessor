//! The family's graph attributes, read from the manifest's `spec` (written by
//! `export/weights/pe.py` from the live `VisionTransformer`), and the shape buckets.
//!
//! Every attribute the converter records is read and checked: a value this crate does not build
//! is a [`SpecError`], never a silent default (a model without a class token, with another
//! pooling head or with layer scale would run as something else).

use serde::Deserialize;

use gpu_nn::kernels::attn::MAX_HEAD_DIM;

use crate::SpecError;
use crate::manifest::Manifest;

/// The attributes of a PE vision transformer.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeSpec {
    /// `pe`.
    pub family: String,
    /// The token width.
    pub width: usize,
    /// Residual attention blocks.
    pub layers: usize,
    /// Attention heads.
    pub heads: usize,
    /// The MLP's hidden width over `width` (`int(width * ratio)` as `PyTorch`'s block computes it).
    pub mlp_ratio: f64,
    /// The patch side of the convolution.
    pub patch_size: usize,
    /// The input size the position embedding was trained at.
    pub pretrain_image_size: usize,
    /// The embedding width after the final projection.
    pub output_dim: usize,
    /// Heads of the attention-pooling head.
    pub pool_heads: usize,
    /// The pooling head's MLP ratio.
    pub pool_mlp_ratio: f64,
    /// The layer norms' epsilon.
    pub ln_eps: f64,
    /// The rotary embedding's base.
    pub rope_theta: f64,
    /// A class token leads the sequence.
    pub use_cls_token: bool,
    /// An absolute position embedding is added.
    pub use_abs_posemb: bool,
    /// The 2-D rotary embedding is applied to queries and keys.
    pub use_rope2d: bool,
    /// `attn`, `tok`, `avg` or `none`.
    pub pool_type: String,
    /// The layer-scale initial value; `null` when the blocks have none.
    pub ls_init_value: Option<f64>,
    /// The input sizes this model is built for: the shape buckets.
    pub buckets: Vec<usize>,
}

/// One shape bucket: a square input and its token grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bucket {
    /// The input side in pixels.
    pub size: usize,
    /// The patch grid side, `size / patch_size`.
    pub grid: usize,
    /// Tokens: the grid's patches and the class token.
    pub tokens: usize,
}

impl PeSpec {
    /// Reads and checks the spec of a manifest.
    ///
    /// # Errors
    ///
    /// [`SpecError::Spec`] for a malformed or inconsistent attribute; [`SpecError::NotBuilt`] for
    /// a form of the family this crate does not build.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        if manifest.architecture != "pe" {
            return Err(SpecError::UnknownArchitecture(
                manifest.architecture.clone(),
            ));
        }
        let spec: Self = serde_json::from_value(manifest.spec.clone())
            .map_err(|e| SpecError::Spec(e.to_string()))?;
        spec.check()?;
        Ok(spec)
    }

    fn check(&self) -> Result<(), SpecError> {
        let bad = |reason: String| Err(SpecError::Spec(reason));
        if self.family != "pe" {
            return Err(SpecError::UnknownArchitecture(self.family.clone()));
        }
        if !(self.use_cls_token && self.use_abs_posemb && self.use_rope2d) {
            return Err(SpecError::NotBuilt(
                "a PE model without a class token, a position embedding or the 2-D rotary \
                 embedding"
                    .to_owned(),
            ));
        }
        if self.pool_type != "attn" {
            return Err(SpecError::NotBuilt(format!(
                "pool type `{}` (only the attention-pooling head is built)",
                self.pool_type
            )));
        }
        if self.ls_init_value.is_some() {
            return Err(SpecError::NotBuilt("layer scale".to_owned()));
        }
        if self.width == 0 || self.heads == 0 || !self.width.is_multiple_of(self.heads) {
            return bad(format!(
                "width {} is not a whole number of {} heads",
                self.width, self.heads
            ));
        }
        let head_dim = self.head_dim();
        // The 2-D rotary embedding rotates `head_dim / 2` channels along each axis in pairs.
        if !head_dim.is_multiple_of(4) || !attention_head(head_dim) {
            return bad(format!("head width {head_dim} is not built"));
        }
        if self.pool_heads == 0
            || !self.width.is_multiple_of(self.pool_heads)
            || !attention_head(self.width / self.pool_heads)
        {
            return bad(format!(
                "pooling head: {} heads over width {}",
                self.pool_heads, self.width
            ));
        }
        if self.layers == 0 || self.patch_size == 0 || self.output_dim == 0 {
            return bad("layers, patch size and output width must be positive".to_owned());
        }
        if self.mlp_width() == 0 || self.pool_mlp_width() == 0 {
            return bad("an MLP with no hidden units".to_owned());
        }
        if self.buckets.is_empty() || self.buckets.iter().any(|b| self.grid(*b).is_none()) {
            return bad(format!(
                "buckets {:?} are not multiples of the patch size {}",
                self.buckets, self.patch_size
            ));
        }
        if self.grid(self.pretrain_image_size).is_none() {
            return bad(format!(
                "pretrain size {} is not a multiple of the patch size",
                self.pretrain_image_size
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

    /// The hidden width of the pooling head's MLP.
    #[must_use]
    pub fn pool_mlp_width(&self) -> usize {
        (self.width as f64 * self.pool_mlp_ratio) as usize
    }

    /// The patch grid side of a square input of `size`, or `None` when it is not a whole number
    /// of patches.
    #[must_use]
    pub fn grid(&self, size: usize) -> Option<usize> {
        (size > 0 && size.is_multiple_of(self.patch_size)).then(|| size / self.patch_size)
    }

    /// The bucket of a square input of `size`.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnsupportedBucket`] when the manifest does not list `size`.
    pub fn bucket(&self, size: usize) -> Result<Bucket, SpecError> {
        match self.grid(size) {
            Some(grid) if self.buckets.contains(&size) => Ok(Bucket {
                size,
                grid,
                tokens: grid * grid + 1,
            }),
            _ => Err(SpecError::UnsupportedBucket {
                size,
                buckets: self.buckets.clone(),
            }),
        }
    }
}

/// Whether the attention kernel takes a head of `width` channels (1 to its widest).
fn attention_head(width: usize) -> bool {
    width > 0 && width <= MAX_HEAD_DIM
}

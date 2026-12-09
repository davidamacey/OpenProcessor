//! The two networks' graph attributes, read from the manifest's `spec` (written by
//! `export/weights/ppocr.py` from the source graph), and the tensors each needs.
//!
//! Every attribute the converter records is read and checked: a value this crate does not build is
//! a [`SpecError`], never a silent default. Both networks share a body (a stem of four
//! convolutions, a 1 x 1 convolution and a stack of depthwise blocks); the detector adds a
//! feature-pyramid neck and a two-step transposed-convolution head, the recogniser a tail and a
//! transformer over the tokens.

use gpu_nn::kernels::attn::MAX_HEAD_DIM;
use serde::Deserialize;

use crate::SpecError;
use crate::manifest::Manifest;

/// The input height of the recogniser.
pub const REC_HEIGHT: usize = 48;
/// The feature levels of the detector (strides 4, 8, 16, 32).
pub const LEVELS: usize = 4;
/// Pixels of the detector's large depthwise kernels.
pub const LARGE_KERNEL: usize = 9;
/// The widths of the detector's neck branch stacks, as the exporter writes them.
pub const BRANCH_KERNELS: [usize; 3] = [7, 5, 3];
/// The cuBLASLt products need channel counts that make rows 16-byte aligned.
const ALIGN: usize = 4;

/// The normalisation of the input: `(x / 255 - mean) / std` per plane, in the planes' order.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputSpec {
    /// Per-plane mean.
    pub mean: [f32; 3],
    /// Per-plane standard deviation.
    pub std: [f32; 3],
}

/// One depthwise block: `dw 3 x 3 -> [squeeze-excite] -> pw1 -> GELU -> pw2 [+ the stream]`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockSpec {
    /// Channels in (and of the depthwise convolution).
    pub c_in: usize,
    /// The pointwise expansion.
    pub hidden: usize,
    /// Channels out.
    pub c_out: usize,
    /// The depthwise stride, down and across.
    pub stride: [usize; 2],
    /// The squeeze-excite width, 0 for none.
    pub se: usize,
    /// Whether the block adds its input (after the squeeze-excite) to its output.
    pub residual: bool,
}

/// The detector's neck widths.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeckSpec {
    /// Channels of the top-down pyramid.
    pub inner: usize,
    /// Channels of the output levels.
    pub width: usize,
    /// Channels inside the branch stacks.
    pub mid: usize,
    /// The large depthwise kernel.
    pub lk: usize,
    /// The branch stacks' kernels.
    pub ks: Vec<usize>,
}

/// Checks the body both networks share: widths, the chain of blocks, strides, residuals.
fn check_body(
    blocks: &[BlockSpec],
    (stem, pre): ([usize; 4], usize),
    strides: &[[usize; 2]],
) -> Result<(), SpecError> {
    let bad = |m: String| Err(SpecError::Spec(m));
    if stem.iter().chain([&pre]).any(|c| *c == 0) {
        return bad("a zero channel count in the stem".into());
    }
    if blocks.is_empty() {
        return bad("no blocks".into());
    }
    let mut previous = pre;
    for (i, b) in blocks.iter().enumerate() {
        if b.c_in != previous {
            return bad(format!(
                "block {i} reads {} channels, the one before gives {previous}",
                b.c_in
            ));
        }
        if !strides.contains(&b.stride) {
            return bad(format!("block {i} has stride {:?}", b.stride));
        }
        if b.residual != (b.c_in == b.c_out && b.stride == [1, 1]) {
            return bad(format!(
                "block {i}: a residual needs equal channels and stride 1"
            ));
        }
        if b.se > b.c_in {
            return bad(format!(
                "block {i}: squeeze-excite of {} over {} channels",
                b.se, b.c_in
            ));
        }
        if [b.c_in, b.hidden, b.c_out, b.se]
            .iter()
            .any(|c| !c.is_multiple_of(ALIGN))
        {
            return Err(SpecError::NotBuilt(format!(
                "block {i}: channel counts are not multiples of {ALIGN} (the 1 x 1 products run on cuBLASLt)"
            )));
        }
        previous = b.c_out;
    }
    Ok(())
}

/// The text detector (DB, `PP-OCRv6_medium_det`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetSpec {
    /// `det`.
    pub kind: String,
    /// Output channels of the four stem convolutions.
    pub stem: [usize; 4],
    /// Channels of the 1 x 1 convolution after the stem.
    pub pre: usize,
    /// The depthwise blocks.
    pub blocks: Vec<BlockSpec>,
    /// The blocks whose outputs are the four feature levels.
    pub taps: Vec<usize>,
    /// The neck.
    pub neck: NeckSpec,
    /// The input normalisation.
    pub input: InputSpec,
    /// 0: the detector's height is dynamic.
    pub input_height: usize,
}

impl DetSpec {
    /// The detector's spec of `manifest`, checked.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another model; [`SpecError::Spec`] and
    /// [`SpecError::NotBuilt`] for a spec this crate does not build.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        let spec: Self = manifest.spec_of("ppocr_det")?;
        spec.check()?;
        Ok(spec)
    }

    /// Checks the architecture is the one the lowering builds.
    ///
    /// # Errors
    ///
    /// [`SpecError`] naming the first attribute that is not.
    pub fn check(&self) -> Result<(), SpecError> {
        let bad = |m: String| Err(SpecError::Spec(m));
        if self.kind != "det" || self.input_height != 0 {
            return bad(format!(
                "kind `{}` with height {}",
                self.kind, self.input_height
            ));
        }
        check_body(&self.blocks, (self.stem, self.pre), &[[1, 1], [2, 2]])?;
        if self.taps.len() != LEVELS || !self.taps.windows(2).all(|w| w[0] < w[1]) {
            return bad(format!(
                "{} taps {:?}, not four increasing",
                self.taps.len(),
                self.taps
            ));
        }
        for (n, &i) in self.taps.iter().enumerate() {
            let next_down = self.blocks.get(i + 1).is_none_or(|b| b.stride != [1, 1]);
            if i >= self.blocks.len() || !next_down {
                return bad(format!(
                    "tap {n} (block {i}) is not the last of its resolution"
                ));
            }
        }
        let downs = self.blocks.iter().filter(|b| b.stride == [2, 2]).count();
        if downs != LEVELS - 1 {
            return bad(format!(
                "{downs} downsamplings, the pyramid has {}",
                LEVELS - 1
            ));
        }
        let n = &self.neck;
        if n.lk != LARGE_KERNEL || n.ks != BRANCH_KERNELS {
            return Err(SpecError::NotBuilt(format!(
                "neck kernels {} and {:?}, built: {LARGE_KERNEL} and {BRANCH_KERNELS:?}",
                n.lk, n.ks
            )));
        }
        if [n.inner, n.width, n.mid].contains(&0) || !n.width.is_multiple_of(ALIGN) {
            return bad("a zero or unaligned neck width".into());
        }
        Ok(())
    }
}

/// One transformer layer.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerSpec {
    /// The two layer norms' epsilons.
    pub eps: [f32; 2],
    /// The MLP's hidden width.
    pub hidden: usize,
}

/// The text recogniser (SVTR over CTC, `PP-OCRv6_medium_rec`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecSpec {
    /// `rec`.
    pub kind: String,
    /// Output channels of the four stem convolutions.
    pub stem: [usize; 4],
    /// Channels of the 1 x 1 convolution after the stem.
    pub pre: usize,
    /// The depthwise blocks.
    pub blocks: Vec<BlockSpec>,
    /// The transformer layers.
    pub layers: Vec<LayerSpec>,
    /// Attention heads.
    pub heads: usize,
    /// The final layer norm's epsilon.
    pub norm_eps: f32,
    /// Token width.
    pub width: usize,
    /// Classes: the CTC blank, the dictionary and the space.
    pub classes: usize,
    /// The input normalisation.
    pub input: InputSpec,
    /// 48.
    pub input_height: usize,
}

impl RecSpec {
    /// The recogniser's spec of `manifest`, checked.
    ///
    /// # Errors
    ///
    /// As [`DetSpec::from_manifest`].
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        let spec: Self = manifest.spec_of("ppocr_rec")?;
        spec.check()?;
        Ok(spec)
    }

    /// Checks the architecture is the one the lowering builds.
    ///
    /// # Errors
    ///
    /// [`SpecError`] naming the first attribute that is not.
    pub fn check(&self) -> Result<(), SpecError> {
        let bad = |m: String| Err(SpecError::Spec(m));
        if self.kind != "rec" || self.input_height != REC_HEIGHT {
            return bad(format!(
                "kind `{}` with height {}",
                self.kind, self.input_height
            ));
        }
        check_body(&self.blocks, (self.stem, self.pre), &[[1, 1], [2, 1]])?;
        // The height 48 halves in the stem and in the next convolution, then must reach 3 for the
        // 3 x 2 average pool to make it 1.
        let rows = (REC_HEIGHT / 4) >> self.blocks.iter().filter(|b| b.stride == [2, 1]).count();
        if rows != 3 {
            return bad(format!(
                "the blocks bring the height to {rows}, the pool wants 3"
            ));
        }
        let last = self.blocks.last().map_or(0, |b| b.c_out);
        if last == 0 || self.heads == 0 || self.width == 0 || !self.width.is_multiple_of(self.heads)
        {
            return bad(format!("{} heads over {} channels", self.heads, self.width));
        }
        if self.width / self.heads > MAX_HEAD_DIM || !self.width.is_multiple_of(ALIGN) {
            return Err(SpecError::NotBuilt(format!(
                "heads of {} channels over a width of {}",
                self.width / self.heads,
                self.width
            )));
        }
        if self.layers.is_empty() || self.classes == 0 {
            return bad("no layers or no classes".into());
        }
        if self
            .layers
            .iter()
            .any(|l| l.hidden == 0 || !l.hidden.is_multiple_of(ALIGN))
        {
            return bad("a layer with a zero or unaligned hidden width".into());
        }
        Ok(())
    }

    /// The classes padded to a multiple of four: the products need 16-byte rows.
    #[must_use]
    pub fn padded_classes(&self) -> usize {
        self.classes.next_multiple_of(ALIGN)
    }
}

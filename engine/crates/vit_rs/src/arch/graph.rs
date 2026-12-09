//! The lowering of a [`PeSpec`] at one [`Bucket`] to a `gpu_nn` [`Program`] (plan section 4.1,
//! card P3.1).
//!
//! One residual stream `x` of `tokens` rows lives through the whole pass. A pass is
//!
//! ```text
//! patch embedding   First (14x14 stride-14 convolution of the uint8 planes, input scaling folded
//!                   into the weights) into rows 1.., SetRows (class token + first position row)
//!                   into row 0, AddRows (the bucket's position embedding), LayerNorm (ln_pre)
//! block x layers    LayerNorm -> Linear (fused qkv, bias) -> Rope (query and key channels, in
//!                   place) -> Sdpa -> Linear (out_proj, residual = x, in place) ->
//!                   LayerNorm -> Linear (c_fc) -> Gelu -> Linear (c_proj, residual = x)
//! head              LayerNorm (ln_post) -> attention pooling (one probe query over the tokens:
//!                   SetRows, Linear into keys and values, Sdpa, Linear, LayerNorm, Linear, Gelu,
//!                   Linear with residual) -> Linear (proj, no bias) -> L2Norm
//! ```
//!
//! The shipped channel permutation of `export/pe_rope_layout.py` is applied by the weights (the
//! query and key rows of `in_proj`) and the rotary tables, so the rotary step is the half-split
//! kernel; the checkpoint itself stays as `PyTorch` has it. The input is the model's own contract,
//! planar `uint8` `[batch][3][size][size]`: `(x / 255 - 0.5) / 0.5` is folded into the patch
//! convolution (weights doubled, the bias `-sum(w)`), exact because the convolution has no
//! padding.

use gpu_nn::net::vit::{InPlace, L2Norm, LayerNorm, Linear, Rope, Rows, Sdpa};
use gpu_nn::net::{
    BufferDesc, BufferId, FirstConv, Program, ProgramInput, Step, View, WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;

use super::spec::{Bucket, PeSpec};
use crate::SpecError;

/// Where a weight of the program comes from: a tensor of the checkpoint, verbatim or re-laid, or
/// a table made at load from tensors and the bucket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightSource {
    /// A checkpoint tensor as it is.
    Plain(String),
    /// `conv1.weight` as `[oc][ky][kx][3]`, doubled (the `uint8` input scaling folded in).
    PatchWeight,
    /// The patch convolution's bias: minus the sum of each filter's taps.
    PatchBias,
    /// The class embedding plus the first row of the position embedding, `[1][width]`.
    ClsRow,
    /// The position embedding of the patches resampled to the bucket's grid, `[grid^2][width]`.
    PatchPositions,
    /// The half-split rotary cosines of the bucket, `[tokens][head_dim]`.
    RopeCos,
    /// The half-split rotary sines of the bucket.
    RopeSin,
    /// `in_proj_weight` of the named attention with the query and key rows permuted per head.
    QkvWeight(String),
    /// `in_proj_bias` of the named attention, permuted the same way.
    QkvBias(String),
    /// The pooling head's query, `probe * Wq^T + bq`, `[1][width]`: it does not depend on the image.
    PoolQuery,
    /// The key and value rows of the pooling head's `in_proj_weight`, `[2 * width][width]`.
    PoolKvWeight,
    /// The key and value entries of its bias.
    PoolKvBias,
    /// `proj` transposed to `[output_dim][width]`.
    ProjWeight,
    /// Zeros: the bias of the final projection, which has none.
    Zeros,
}

/// One weight of the program: its source and its element count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightPlan {
    /// Where it comes from.
    pub source: WeightSource,
    /// Elements, which the program declares for validation.
    pub len: usize,
}

/// Where a lowering stops, for the tests that compare an intermediate stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// After `ln_pre`: the embedded tokens, `[tokens][width]`.
    Embedded,
    /// After this many blocks: the residual stream, `[tokens][width]`.
    Blocks(usize),
    /// After `ln_post`: `[tokens][width]`.
    Normed,
    /// After the pooling head, before the projection: `[1][width]`.
    Pooled,
    /// The embedding, `[1][output_dim]`, L2-normalised.
    Embedding,
}

/// The result of a lowering.
#[derive(Debug, Clone, PartialEq)]
pub struct Lowered {
    /// The launches.
    pub program: Program,
    /// The weights the program reads, in [`WeightId`] order.
    pub weights: Vec<WeightPlan>,
    /// The bucket lowered.
    pub bucket: Bucket,
}

struct Builder {
    buffers: Vec<BufferDesc>,
    descs: Vec<WeightDesc>,
    weights: Vec<WeightPlan>,
    steps: Vec<Step>,
}

impl Builder {
    fn buffer(&mut self, rows: usize, c: usize) -> View {
        self.buffers.push(BufferDesc { rows, c });
        View {
            buf: BufferId(u32::try_from(self.buffers.len() - 1).unwrap_or(u32::MAX)),
            c_off: 0,
            c,
            row_off: 0,
        }
    }

    fn weight(&mut self, source: WeightSource, len: usize) -> WeightId {
        self.weights.push(WeightPlan { source, len });
        self.descs.push(WeightDesc { len });
        WeightId(u32::try_from(self.weights.len() - 1).unwrap_or(u32::MAX))
    }

    fn plain(&mut self, name: &str, len: usize) -> WeightId {
        self.weight(WeightSource::Plain(name.to_owned()), len)
    }

    /// The gain and bias of the layer norm `prefix`.
    fn norm_params(&mut self, prefix: &str, width: usize) -> (WeightId, WeightId) {
        (
            self.plain(&format!("{prefix}.weight"), width),
            self.plain(&format!("{prefix}.bias"), width),
        )
    }

    fn push(&mut self, step: Step) {
        self.steps.push(step);
    }
}

fn channels(view: View, c_off: usize, c: usize) -> View {
    View {
        c_off: view.c_off + c_off,
        c,
        ..view
    }
}

/// Lowers `spec` at `size` (one of its buckets) and stops where asked.
///
/// # Errors
///
/// [`SpecError::UnsupportedBucket`] when the manifest does not list `size`; [`SpecError::Spec`]
/// for a `Stop::Blocks` beyond the model's layers.
pub fn lower(spec: &PeSpec, size: usize, stop: Stop) -> Result<Lowered, SpecError> {
    let bucket = spec.bucket(size)?;
    if matches!(stop, Stop::Blocks(n) if n > spec.layers) {
        return Err(SpecError::Spec(format!(
            "a stop after more than the {} blocks of the model",
            spec.layers
        )));
    }
    let mut b = Builder {
        buffers: Vec::new(),
        descs: Vec::new(),
        weights: Vec::new(),
        steps: Vec::new(),
    };
    let x = embed(&mut b, spec, bucket);
    let output = match stop {
        Stop::Embedded => x,
        Stop::Blocks(n) => {
            blocks(&mut b, spec, bucket, x, n);
            x
        }
        Stop::Normed | Stop::Pooled | Stop::Embedding => {
            blocks(&mut b, spec, bucket, x, spec.layers);
            let normed = post_norm(&mut b, spec, bucket, x);
            if matches!(stop, Stop::Normed) {
                normed
            } else {
                let pooled = pool(&mut b, spec, bucket, normed);
                if matches!(stop, Stop::Pooled) {
                    pooled
                } else {
                    project(&mut b, spec, pooled)
                }
            }
        }
    };
    Ok(Lowered {
        program: Program {
            buffers: b.buffers,
            weights: b.descs,
            steps: b.steps,
            input: ProgramInput::Planes { hw: (size, size) },
            output: output.buf,
        },
        weights: b.weights,
        bucket,
    })
}

/// The patch embedding up to `ln_pre`; returns the residual stream.
fn embed(b: &mut Builder, spec: &PeSpec, bucket: Bucket) -> View {
    let (w, p, g) = (spec.width, spec.patch_size, bucket.grid);
    let x = b.buffer(bucket.tokens, w);
    let weight = b.weight(WeightSource::PatchWeight, w * p * p * 3);
    let bias = b.weight(WeightSource::PatchBias, w);
    b.push(Step::First(FirstConv {
        dst: View { row_off: 1, ..x },
        weight,
        bias,
        wc: 3,
        k: p,
        stride: p,
        pad: 0,
        act: Activation::None,
        in_hw: (bucket.size, bucket.size),
    }));
    let cls = b.weight(WeightSource::ClsRow, w);
    b.push(Step::SetRows(Rows {
        x,
        rows: 1,
        table: cls,
    }));
    let positions = b.weight(WeightSource::PatchPositions, g * g * w);
    b.push(Step::AddRows(Rows {
        x: View { row_off: 1, ..x },
        rows: g * g,
        table: positions,
    }));
    let (gain, bias) = b.norm_params("ln_pre", w);
    b.push(Step::LayerNorm(LayerNorm {
        src: x,
        dst: x,
        weight: gain,
        bias,
        rows: bucket.tokens,
        eps: spec.ln_eps as f32,
    }));
    x
}

/// The first `n` residual attention blocks over the stream `x`.
fn blocks(b: &mut Builder, spec: &PeSpec, bucket: Bucket, x: View, n: usize) {
    let (w, t, hd) = (spec.width, bucket.tokens, spec.head_dim());
    let mlp = spec.mlp_width();
    let normed = b.buffer(t, w);
    let qkv = b.buffer(t, 3 * w);
    let ctx = b.buffer(t, w);
    let hidden = b.buffer(t, mlp);
    let cos = b.weight(WeightSource::RopeCos, t * hd);
    let sin = b.weight(WeightSource::RopeSin, t * hd);
    for i in 0..n {
        let block = format!("transformer.resblocks.{i}");
        let attn = format!("{block}.attn");
        let eps = spec.ln_eps as f32;
        let (gain, bias) = b.norm_params(&format!("{block}.ln_1"), w);
        b.push(Step::LayerNorm(LayerNorm {
            src: x,
            dst: normed,
            weight: gain,
            bias,
            rows: t,
            eps,
        }));
        let weight = b.weight(
            WeightSource::QkvWeight(format!("{attn}.in_proj_weight")),
            3 * w * w,
        );
        let bias = b.weight(WeightSource::QkvBias(format!("{attn}.in_proj_bias")), 3 * w);
        b.push(Step::Linear(Linear {
            src: normed,
            dst: qkv,
            residual: None,
            weight,
            bias,
            rows: t,
        }));
        b.push(Step::Rope(Rope {
            x: channels(qkv, 0, 2 * w),
            rows: t,
            heads: 2 * spec.heads,
            head_dim: hd,
            cos,
            sin,
        }));
        b.push(Step::Sdpa(Sdpa {
            q: channels(qkv, 0, w),
            k: channels(qkv, w, w),
            v: channels(qkv, 2 * w, w),
            out: ctx,
            lq: t,
            lk: t,
            heads: spec.heads,
            head_dim: hd,
            scale: (hd as f32).powf(-0.5),
            causal: false,
        }));
        let weight = b.plain(&format!("{attn}.out_proj.weight"), w * w);
        let bias = b.plain(&format!("{attn}.out_proj.bias"), w);
        b.push(Step::Linear(Linear {
            src: ctx,
            dst: x,
            residual: Some(x),
            weight,
            bias,
            rows: t,
        }));
        let (gain, bias) = b.norm_params(&format!("{block}.ln_2"), w);
        b.push(Step::LayerNorm(LayerNorm {
            src: x,
            dst: normed,
            weight: gain,
            bias,
            rows: t,
            eps,
        }));
        mlp_block(b, &format!("{block}.mlp"), (normed, hidden, x), (w, mlp, t));
    }
}

/// `dst = src + c_proj(gelu(c_fc(norm)))`: the MLP of a block or of the pooling head, the sum
/// fused into the second product (`dst` is also the residual).
fn mlp_block(
    b: &mut Builder,
    prefix: &str,
    (input, hidden, stream): (View, View, View),
    (w, mlp, rows): (usize, usize, usize),
) {
    let weight = b.plain(&format!("{prefix}.c_fc.weight"), mlp * w);
    let bias = b.plain(&format!("{prefix}.c_fc.bias"), mlp);
    b.push(Step::Linear(Linear {
        src: input,
        dst: hidden,
        residual: None,
        weight,
        bias,
        rows,
    }));
    b.push(Step::Gelu(InPlace { x: hidden, rows }));
    let weight = b.plain(&format!("{prefix}.c_proj.weight"), w * mlp);
    let bias = b.plain(&format!("{prefix}.c_proj.bias"), w);
    b.push(Step::Linear(Linear {
        src: hidden,
        dst: stream,
        residual: Some(stream),
        weight,
        bias,
        rows,
    }));
}

/// `ln_post` into a buffer of its own.
fn post_norm(b: &mut Builder, spec: &PeSpec, bucket: Bucket, x: View) -> View {
    let normed = b.buffer(bucket.tokens, spec.width);
    let (gain, bias) = b.norm_params("ln_post", spec.width);
    b.push(Step::LayerNorm(LayerNorm {
        src: x,
        dst: normed,
        weight: gain,
        bias,
        rows: bucket.tokens,
        eps: spec.ln_eps as f32,
    }));
    normed
}

/// The attention-pooling head over the normed tokens; returns its `[1][width]` result.
fn pool(b: &mut Builder, spec: &PeSpec, bucket: Bucket, tokens: View) -> View {
    let (w, t, heads) = (spec.width, bucket.tokens, spec.pool_heads);
    let query = b.buffer(1, w);
    let kv = b.buffer(t, 2 * w);
    let context = b.buffer(1, w);
    let stream = b.buffer(1, w);
    let normed = b.buffer(1, w);
    let hidden = b.buffer(1, spec.pool_mlp_width());
    let table = b.weight(WeightSource::PoolQuery, w);
    b.push(Step::SetRows(Rows {
        x: query,
        rows: 1,
        table,
    }));
    let weight = b.weight(WeightSource::PoolKvWeight, 2 * w * w);
    let bias = b.weight(WeightSource::PoolKvBias, 2 * w);
    b.push(Step::Linear(Linear {
        src: tokens,
        dst: kv,
        residual: None,
        weight,
        bias,
        rows: t,
    }));
    b.push(Step::Sdpa(Sdpa {
        q: query,
        k: channels(kv, 0, w),
        v: channels(kv, w, w),
        out: context,
        lq: 1,
        lk: t,
        heads,
        head_dim: w / heads,
        scale: ((w / heads) as f32).powf(-0.5),
        causal: false,
    }));
    let weight = b.plain("attn_pool.attn.out_proj.weight", w * w);
    let bias = b.plain("attn_pool.attn.out_proj.bias", w);
    b.push(Step::Linear(Linear {
        src: context,
        dst: stream,
        residual: None,
        weight,
        bias,
        rows: 1,
    }));
    let (gain, bias) = b.norm_params("attn_pool.layernorm", w);
    b.push(Step::LayerNorm(LayerNorm {
        src: stream,
        dst: normed,
        weight: gain,
        bias,
        rows: 1,
        eps: spec.ln_eps as f32,
    }));
    mlp_block(
        b,
        "attn_pool.mlp",
        (normed, hidden, stream),
        (w, spec.pool_mlp_width(), 1),
    );
    stream
}

/// The projection to the embedding width and the L2 normalisation.
fn project(b: &mut Builder, spec: &PeSpec, pooled: View) -> View {
    let (w, out) = (spec.width, spec.output_dim);
    let projected = b.buffer(1, out);
    let embedding = b.buffer(1, out);
    let weight = b.weight(WeightSource::ProjWeight, out * w);
    let bias = b.weight(WeightSource::Zeros, out);
    b.push(Step::Linear(Linear {
        src: pooled,
        dst: projected,
        residual: None,
        weight,
        bias,
        rows: 1,
    }));
    b.push(Step::L2Norm(L2Norm {
        src: projected,
        dst: embedding,
        rows: 1,
        eps: 1e-12,
    }));
    embedding
}

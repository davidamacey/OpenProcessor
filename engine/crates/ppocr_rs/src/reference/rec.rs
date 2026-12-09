//! The recogniser's forward: body, the tail that turns the pooled map into one token per column,
//! the transformer layers and the class head.

use super::ops::{Chw, layer_norm, linear, mean_pool, softmax, swish};
use super::{Geometry, Stages, body, dense, layer_conv, put};
use crate::spec::RecSpec;
use crate::weights::{Checkpoint, LoadError};

fn put_rows(stages: &mut Stages, name: &str, rows: &[f32]) {
    stages.insert(name.to_owned(), rows.to_vec());
}

/// `[c][1][t]` as `[t][c]`.
fn tokens_of(x: &Chw) -> Vec<f32> {
    (0..x.w)
        .flat_map(|t| (0..x.c).map(move |c| (c, t)))
        .map(|(c, t)| x.data[c * x.w + t])
        .collect()
}

/// The recogniser's stages for one normalised image `x` `[3][48][w]`; `stages["probabilities"]`
/// is `[tokens][classes]`.
///
/// # Errors
///
/// [`LoadError::Tensor`] for a tensor the architecture needs that the checkpoint lacks.
pub fn rec_forward(spec: &RecSpec, ckpt: &Checkpoint, x: &Chw) -> Result<Stages, LoadError> {
    let mut stages = Stages::new();
    let outs = body(ckpt, (spec.stem, spec.pre, &spec.blocks), x, &mut stages)?;
    let last = &outs[outs.len() - 1];
    let w = spec.width;
    let pooled = mean_pool(last, (3, 2));
    let s0 = swish(&layer_conv(ckpt, "tail.a", &pooled, dense(w, 1, 1), true)?);
    let s1 = swish(&layer_conv(ckpt, "tail.b", &pooled, dense(w, 1, 1), true)?);
    let dw = Geometry {
        oc: w,
        kernel: (1, 7),
        stride: (1, 1),
        pads: [0, 3, 0, 3],
        depthwise: true,
    };
    let s2 = swish(&layer_conv(ckpt, "tail.dw", &s1, dw, true)?);
    let feat = s1.plus(&s2);
    put(&mut stages, "tail_a", &s0);
    put(&mut stages, "tail_b", &s1);
    put(&mut stages, "tail_dw", &s2);
    put(&mut stages, "tail", &feat);
    let steps = feat.w;
    let mut tokens = tokens_of(&feat);
    put_rows(&mut stages, "tokens", &tokens);
    for i in 0..spec.layers.len() {
        tokens = transformer_layer(ckpt, (spec, i), &tokens, steps)?;
        put_rows(&mut stages, &format!("layer{i}"), &tokens);
    }
    let vec = |name: &str| ckpt.get(name);
    let normed = layer_norm(
        &tokens,
        w,
        (vec("norm.weight")?, vec("norm.bias")?),
        spec.norm_eps,
    );
    let skip = tokens_of(&s0);
    let features: Vec<f32> = normed.iter().zip(&skip).map(|(a, b)| a + b).collect();
    put_rows(&mut stages, "features", &features);
    let logits = linear(
        &features,
        (vec("head.weight")?, vec("head.bias")?),
        (w, spec.classes),
    );
    put_rows(
        &mut stages,
        "probabilities",
        &softmax(&logits, spec.classes),
    );
    put_rows(&mut stages, "logits", &logits);
    Ok(stages)
}

/// One pre-norm layer over `tokens` `[steps][width]`: attention, then a `SiLU` MLP, each added to the
/// stream.
fn transformer_layer(
    ckpt: &Checkpoint,
    (spec, i): (&RecSpec, usize),
    tokens: &[f32],
    steps: usize,
) -> Result<Vec<f32>, LoadError> {
    let (w, layer) = (spec.width, &spec.layers[i]);
    let name = format!("layers.{i}");
    let vec = |what: &str| ckpt.get(&format!("{name}.{what}"));
    let ln = layer_norm(
        tokens,
        w,
        (vec("ln1.weight")?, vec("ln1.bias")?),
        layer.eps[0],
    );
    let qkv = linear(&ln, (vec("qkv.weight")?, vec("qkv.bias")?), (w, 3 * w));
    let ctx = attention(&qkv, steps, (spec.heads, w));
    let proj = linear(&ctx, (vec("proj.weight")?, vec("proj.bias")?), (w, w));
    let tokens: Vec<f32> = tokens.iter().zip(&proj).map(|(a, b)| a + b).collect();
    let ln = layer_norm(
        &tokens,
        w,
        (vec("ln2.weight")?, vec("ln2.bias")?),
        layer.eps[1],
    );
    let hid: Vec<f32> = linear(
        &ln,
        (vec("fc1.weight")?, vec("fc1.bias")?),
        (w, layer.hidden),
    )
    .iter()
    .map(|v| v / (1.0 + (-v).exp()))
    .collect();
    let y = linear(
        &hid,
        (vec("fc2.weight")?, vec("fc2.bias")?),
        (layer.hidden, w),
    );
    Ok(tokens.iter().zip(&y).map(|(a, b)| a + b).collect())
}

/// Multi-head attention over `steps` tokens of the fused `[steps][3 * width]` projection: `q`, `k`
/// and `v` are the three blocks of `heads` heads each; returns the context `[steps][width]`.
fn attention(qkv: &[f32], steps: usize, (heads, width): (usize, usize)) -> Vec<f32> {
    let dh = width / heads;
    let scale = (dh as f32).powf(-0.5);
    let at =
        |t: usize, part: usize, h: usize, d: usize| qkv[t * 3 * width + part * width + h * dh + d];
    let mut ctx = vec![0.0f32; steps * width];
    for h in 0..heads {
        for i in 0..steps {
            let scores: Vec<f32> = (0..steps)
                .map(|j| {
                    (0..dh).fold(0.0f32, |acc, d| {
                        acc + at(i, 0, h, d) * scale * at(j, 1, h, d)
                    })
                })
                .collect();
            let probs = softmax(&scores, steps);
            for d in 0..dh {
                ctx[i * width + h * dh + d] =
                    (0..steps).fold(0.0f32, |acc, j| acc + probs[j] * at(j, 2, h, d));
            }
        }
    }
    ctx
}

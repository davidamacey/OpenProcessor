//! The tensors the reader needs, by the converter's names (`export/weights/identity_text_numpy.py`
//! `expected_shapes` is the same table): the names and shapes a manifest and a weight file are held to.

use super::spec::CctSpec;
use crate::arch::TensorPlan;
use crate::arch::tensors::t;

/// The names of the blocks over the patch tokens, then over the reduced tokens.
#[must_use]
pub fn block_names(spec: &CctSpec) -> Vec<String> {
    (0..spec.layers)
        .map(|i| format!("blocks.{i}"))
        .chain((0..spec.post_layers).map(|i| format!("post.{i}")))
        .collect()
}

fn dyt(prefix: &str, w: usize) -> [TensorPlan; 3] {
    [
        t(format!("{prefix}.alpha"), &[1]),
        t(format!("{prefix}.weight"), &[w]),
        t(format!("{prefix}.bias"), &[w]),
    ]
}

fn dense(prefix: &str, out: usize, inp: usize) -> [TensorPlan; 2] {
    [
        t(format!("{prefix}.weight"), &[out, inp]),
        t(format!("{prefix}.bias"), &[out]),
    ]
}

/// Every tensor of the reader.
#[must_use]
pub fn expected_tensors(spec: &CctSpec) -> Vec<TensorPlan> {
    let (w, hidden) = (spec.width, spec.mlp_width());
    let mut out = Vec::new();
    let channels: Vec<usize> = std::iter::once(spec.input_channels)
        .chain(spec.stem_channels.iter().copied())
        .collect();
    for (i, pair) in channels.windows(2).enumerate() {
        out.push(t(format!("stem.{i}.weight"), &[pair[1], pair[0], 3, 3]));
        out.push(t(format!("stem.{i}.bias"), &[pair[1]]));
    }
    let last = spec.stem_channels.last().copied().unwrap_or(0);
    out.push(t(
        "stem.blur.weight",
        &[spec.stem_channels.first().copied().unwrap_or(0), 1, 3, 3],
    ));
    out.push(t("embed.weight", &[w, last, spec.patch, spec.patch]));
    out.push(t("embed.bias", &[w]));
    out.push(t("pos_embed", &[spec.tokens, w]));
    for prefix in block_names(spec) {
        out.extend(dyt(&format!("{prefix}.norm1"), w));
        out.extend(dense(&format!("{prefix}.attn.qkv"), 3 * w, w));
        out.extend(dense(&format!("{prefix}.attn.out"), w, w));
        out.extend(dyt(&format!("{prefix}.norm2"), w));
        out.extend(dense(&format!("{prefix}.mlp.fc1"), hidden, w));
        out.extend(dense(&format!("{prefix}.mlp.fc2"), w, hidden));
    }
    out.push(t("reducer.query", &[spec.slots, w]));
    out.extend(dense("reducer.attn.q", w, w));
    out.extend(dense("reducer.attn.kv", 2 * w, w));
    out.extend(dense("reducer.attn.out", w, w));
    out.extend(dyt("reducer.norm", w));
    out.extend(dense("head", spec.classes, w));
    out
}

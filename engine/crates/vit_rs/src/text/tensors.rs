//! The tensors a converted text tower holds, by the canonical (PE) names of
//! `export/weights/clip_text.py`.

use super::spec::TextSpec;
use crate::arch::TensorPlan;
use crate::arch::tensors::{block_tensors, norm, t};

/// Every tensor of the tower.
#[must_use]
pub fn expected_tensors(spec: &TextSpec) -> Vec<TensorPlan> {
    let w = spec.width;
    let mut out = vec![
        t("token_embedding.weight", &[spec.vocab_size, w]),
        t("positional_embedding", &[spec.context_length, w]),
    ];
    for i in 0..spec.layers {
        out.extend(block_tensors(
            &format!("transformer.resblocks.{i}"),
            w,
            spec.mlp_width(),
        ));
    }
    out.extend(norm("ln_final", w));
    out.push(t("text_projection", &[w, spec.output_dim]));
    out
}

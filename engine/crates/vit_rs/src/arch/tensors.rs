//! The tensors the architecture needs, by the checkpoint's own names (`visual.` stripped by the
//! converter): the names and shapes a manifest and a weight file are held to.

use gpu_runtime::manifest::check_tensor_table;

use super::PeSpec;
use crate::SpecError;
use crate::manifest::Manifest;

/// One tensor of the checkpoint: its name and shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPlan {
    /// The name in the weight file.
    pub name: String,
    /// The shape in the checkpoint.
    pub shape: Vec<usize>,
}

pub(crate) fn t(name: impl Into<String>, shape: &[usize]) -> TensorPlan {
    TensorPlan {
        name: name.into(),
        shape: shape.to_vec(),
    }
}

/// A multi-head attention's fused projection and output projection under `prefix`.
fn projections(prefix: &str, w: usize) -> [TensorPlan; 4] {
    [
        t(format!("{prefix}.in_proj_weight"), &[3 * w, w]),
        t(format!("{prefix}.in_proj_bias"), &[3 * w]),
        t(format!("{prefix}.out_proj.weight"), &[w, w]),
        t(format!("{prefix}.out_proj.bias"), &[w]),
    ]
}

/// A two-layer MLP under `prefix` between `w` and `hidden` channels.
fn mlp(prefix: &str, w: usize, hidden: usize) -> [TensorPlan; 4] {
    [
        t(format!("{prefix}.c_fc.weight"), &[hidden, w]),
        t(format!("{prefix}.c_fc.bias"), &[hidden]),
        t(format!("{prefix}.c_proj.weight"), &[w, hidden]),
        t(format!("{prefix}.c_proj.bias"), &[w]),
    ]
}

pub(crate) fn norm(prefix: &str, w: usize) -> [TensorPlan; 2] {
    [
        t(format!("{prefix}.weight"), &[w]),
        t(format!("{prefix}.bias"), &[w]),
    ]
}

/// One pre-norm residual block under `prefix`: two layer norms, the fused attention projections and
/// the MLP of hidden width `hidden` (the checkpoint's `resblocks.N`, shared by both towers).
pub(crate) fn block_tensors(prefix: &str, w: usize, hidden: usize) -> Vec<TensorPlan> {
    let mut out = Vec::new();
    out.extend(norm(&format!("{prefix}.ln_1"), w));
    out.extend(projections(&format!("{prefix}.attn"), w));
    out.extend(norm(&format!("{prefix}.ln_2"), w));
    out.extend(mlp(&format!("{prefix}.mlp"), w, hidden));
    out
}

/// Every tensor of the vision tower, in the order of the checkpoint's modules.
#[must_use]
pub fn expected_tensors(spec: &PeSpec) -> Vec<TensorPlan> {
    let w = spec.width;
    let pretrain_tokens = spec.grid(spec.pretrain_image_size).map_or(1, |g| g * g + 1);
    let mut out = vec![
        t("conv1.weight", &[w, 3, spec.patch_size, spec.patch_size]),
        t("class_embedding", &[w]),
        t("positional_embedding", &[pretrain_tokens, w]),
    ];
    out.extend(norm("ln_pre", w));
    for i in 0..spec.layers {
        out.extend(block_tensors(
            &format!("transformer.resblocks.{i}"),
            w,
            spec.mlp_width(),
        ));
    }
    out.extend(norm("ln_post", w));
    out.push(t("attn_pool.probe", &[1, 1, w]));
    out.extend(projections("attn_pool.attn", w));
    out.extend(norm("attn_pool.layernorm", w));
    out.extend(mlp("attn_pool.mlp", w, spec.pool_mlp_width()));
    out.push(t("proj", &[w, spec.output_dim]));
    out
}

/// Checks that the manifest's tensor table is exactly the tensors the architecture needs, with
/// the shapes it needs, all FP32.
///
/// # Errors
///
/// [`SpecError::Tensors`] naming the first difference: a missing tensor, an extra one, a shape.
pub fn check_manifest(manifest: &Manifest, plan: &[TensorPlan]) -> Result<(), SpecError> {
    check_tensor_table(
        &manifest.tensors,
        plan.iter().map(|p| (p.name.as_str(), p.shape.as_slice())),
    )
    .map_err(|e| SpecError::Tensors(e.to_string()))
}

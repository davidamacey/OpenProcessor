//! The tensors the converted image tower holds, by the converter's names (`export/weights/mci_forward.py`
//! `expected_shapes`): the names and shapes a manifest and a weight file are held to.

use super::spec::{MciSpec, Mixer};
use crate::SpecError;
use crate::arch::TensorPlan;
use crate::arch::tensors::t;
use crate::manifest::Manifest;

/// A squeeze-excite block of `c` channels squeezed to `rd` under `prefix`.
fn squeeze_excite(prefix: &str, c: usize, rd: usize) -> [TensorPlan; 4] {
    [
        t(format!("{prefix}.reduce.weight"), &[rd, c]),
        t(format!("{prefix}.reduce.bias"), &[rd]),
        t(format!("{prefix}.expand.weight"), &[c, rd]),
        t(format!("{prefix}.expand.bias"), &[c]),
    ]
}

/// The squeeze width of the block `prefix`, from the manifest's own shape of its reduce weight.
pub(super) fn squeeze_width(manifest: &Manifest, prefix: &str) -> Result<usize, SpecError> {
    let name = format!("{prefix}.reduce.weight");
    manifest
        .tensors
        .get(&name)
        .and_then(|e| e.shape.first().copied())
        .filter(|rd| *rd > 0)
        .ok_or_else(|| SpecError::Tensors(format!("tensor `{name}` is not in the manifest")))
}

/// Every tensor of the image tower, in the order of the network.
///
/// # Errors
///
/// [`SpecError::Tensors`] when a squeeze-excite block's reduce weight is missing from the manifest
/// (its width is the one number the spec does not carry).
pub fn expected_tensors(spec: &MciSpec, manifest: &Manifest) -> Result<Vec<TensorPlan>, SpecError> {
    let dims = &spec.embed_dims;
    let c0 = dims[0];
    let mut out = vec![
        t("stem.0.weight", &[c0, 3, 3, 3]),
        t("stem.0.bias", &[c0]),
        t("stem.1.weight", &[c0, 1, 3, 3]),
        t("stem.1.bias", &[c0]),
        t("stem.2.weight", &[c0, c0]),
        t("stem.2.bias", &[c0]),
    ];
    for (i, mixer) in spec.mixers().into_iter().enumerate() {
        let c = dims[i];
        let hidden = spec.hidden(i);
        if spec.cpe_stages[i] {
            let k = spec.cpe_kernel;
            out.push(t(format!("cpe{i}.weight"), &[c, 1, k, k]));
            out.push(t(format!("cpe{i}.bias"), &[c]));
        }
        for j in 0..spec.layers[i] {
            let p = format!("stages.{i}.{j}");
            match mixer {
                Mixer::RepMixer => {
                    let k = spec.repmixer_kernel;
                    out.push(t(format!("{p}.mixer.weight"), &[c, 1, k, k]));
                    out.push(t(format!("{p}.mixer.bias"), &[c]));
                }
                Mixer::Attention => {
                    out.push(t(format!("{p}.qkv.weight"), &[3 * c, c]));
                    out.push(t(format!("{p}.qkv.bias"), &[3 * c]));
                    out.push(t(format!("{p}.proj.weight"), &[c, c]));
                    out.push(t(format!("{p}.proj.bias"), &[c]));
                }
            }
            let k = spec.ffn_kernel;
            out.push(t(format!("{p}.dw.weight"), &[c, 1, k, k]));
            out.push(t(format!("{p}.dw.bias"), &[c]));
            out.push(t(format!("{p}.fc1.weight"), &[hidden, c]));
            out.push(t(format!("{p}.fc1.bias"), &[hidden]));
            out.push(t(format!("{p}.fc2.weight"), &[c, hidden]));
            out.push(t(format!("{p}.fc2.bias"), &[c]));
        }
        if i + 1 < dims.len() {
            let (n, k) = (dims[i + 1], spec.down_kernel);
            let p = format!("downs.{i}");
            out.push(t(format!("{p}.dw.weight"), &[n, 1, k, k]));
            out.push(t(format!("{p}.dw.bias"), &[n]));
            if spec.se_downsamples[i + 1] {
                let prefix = format!("{p}.se");
                out.extend(squeeze_excite(
                    &prefix,
                    n,
                    squeeze_width(manifest, &prefix)?,
                ));
            }
            out.push(t(format!("{p}.pw.weight"), &[n, n]));
            out.push(t(format!("{p}.pw.bias"), &[n]));
        }
    }
    let (wide, k) = (spec.head_width(), spec.head_kernel);
    out.push(t("head.dw.weight", &[wide, 1, k, k]));
    out.push(t("head.dw.bias", &[wide]));
    out.extend(squeeze_excite(
        "head.se",
        wide,
        squeeze_width(manifest, "head.se")?,
    ));
    out.push(t("head.proj", &[wide, spec.output_dim]));
    Ok(out)
}

//! The recogniser's FP32 forward as `PyTorch` states it, from the checkpoint the converter wrote: the
//! oracle of the lowering. Every stage it passes through is kept.

use super::spec::ArcfaceSpec;
use crate::SpecError;
use crate::reference::{Map, add, affine, centred, conv, fc, prelu};
use crate::scrfd::reference::ForwardError;
use crate::weights::Checkpoint;

/// What a forward pass produced.
#[derive(Debug, Clone, PartialEq)]
pub struct Forward {
    /// The map after the stem.
    pub stem: Map,
    /// The output of every block, `layer<stage>.<block>`, in order.
    pub blocks: Vec<(String, Map)>,
    /// The raw embedding.
    pub embedding: Vec<f32>,
}

/// The forward pass over one aligned face of planar `uint8` pixels `[3][h][w]`.
///
/// # Errors
///
/// [`SpecError::InputSize`] for another size than the spec's, [`ForwardError::Load`] for a tensor the
/// checkpoint lacks.
pub fn forward(
    spec: &ArcfaceSpec,
    ckpt: &Checkpoint,
    image: &[u8],
) -> Result<Forward, ForwardError> {
    let [h, w] = spec.input_size;
    if image.len() != 3 * h * w {
        return Err(SpecError::InputSize {
            height: image.len() / 3 / w.max(1),
            width: w,
            multiple: h,
        }
        .into());
    }
    let get = |name: &str| ckpt.get(name);
    let conv_of = |x: &Map, name: &str, oc: usize, g: (usize, usize, usize)| {
        Ok::<_, ForwardError>(conv(
            x,
            (
                get(&format!("{name}.weight"))?,
                get(&format!("{name}.bias"))?,
            ),
            oc,
            g,
        ))
    };
    let mut x = prelu(
        conv_of(&centred(image, h, w), "stem", spec.stem, (3, 1, 1))?,
        get("stem.prelu")?,
    );
    let stem = x.clone();
    let mut blocks = Vec::new();
    for (i, stage) in spec.stages.iter().enumerate() {
        for j in 0..stage.blocks {
            let name = format!("layer{}.{j}", i + 1);
            let down = j == 0;
            let normed = affine(
                x.clone(),
                get(&format!("{name}.bn.scale"))?,
                get(&format!("{name}.bn.shift"))?,
            );
            let a = prelu(
                conv_of(&normed, &format!("{name}.conv1"), stage.planes, (3, 1, 1))?,
                get(&format!("{name}.prelu"))?,
            );
            let b = conv_of(
                &a,
                &format!("{name}.conv2"),
                stage.planes,
                (3, if down { 2 } else { 1 }, 1),
            )?;
            let short = if down {
                conv_of(&x, &format!("{name}.shortcut"), stage.planes, (1, 2, 0))?
            } else {
                x.clone()
            };
            x = add(b, &short);
            blocks.push((name, x.clone()));
        }
    }
    let embedding = fc(&x, (get("fc.weight")?, get("fc.bias")?), spec.embedding);
    Ok(Forward {
        stem,
        blocks,
        embedding,
    })
}

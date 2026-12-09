//! The classification head (`Classify`, Ultralytics 8.4.220 `nn/modules/head.py`, kernel K13):
//! a 1x1 `Conv` to 1280 channels (the conv steps), the mean over the map (`AdaptiveAvgPool2d(1)`,
//! `Dropout(p=0.0)` is the identity at inference), a `Linear` to the classes (cuBLASLt) and the
//! `softmax(1)` that inference and export mode apply. The answer is the probability of each class.
//!
//! cuBLASLt wants 16-byte aligned image strides, so the logits have `n` rounded up to a multiple of
//! four channels: the extra weights are zero and the extra biases minus infinity
//! ([`crate::arch::WeightLayout::Linear`]), which the softmax turns into probability zero, and the
//! answer is the first `n` of them ([`crate::Classification`]).

use gpu_nn::shape::Activation;

use crate::SpecError;
use crate::arch::blocks::conv::conv_new;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{CLASSIFY_HIDDEN, Layer, Spec};

/// The channels of the logits and the probabilities for `nc` classes.
#[must_use]
pub const fn padded_classes(nc: usize) -> usize {
    nc.next_multiple_of(4)
}

/// The head's lowering over the last feature map.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a head that reads more than one map.
pub fn lower(
    mut lw: Lowering,
    spec: &Spec,
    values: &[Map],
    (index, layer): (usize, &Layer),
) -> Result<Lowered, SpecError> {
    let [from] = layer.from[..] else {
        return Err(SpecError::NotBuilt(format!(
            "a classification head over {} maps",
            layer.from.len()
        )));
    };
    let nc = spec.class_names.len();
    let name = format!("model.{index}");
    let hidden = conv_new(
        &mut lw,
        &format!("{name}.conv"),
        values[from],
        CLASSIFY_HIDDEN,
        (1, 1),
        Activation::Silu,
    );
    let pooled = lw.new_map((1, 1), CLASSIFY_HIDDEN);
    lw.global_pool(hidden, pooled);
    let logits = lw.new_map((1, 1), padded_classes(nc));
    lw.linear(&format!("{name}.linear"), nc, (pooled, logits));
    let probs = lw.new_map((1, 1), padded_classes(nc));
    lw.softmax(logits, probs);
    Ok(lw.finish(probs.view.buf))
}

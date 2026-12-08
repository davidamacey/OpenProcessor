//! `PSABlock`: attention and a two-convolution feed-forward network, each added to its input.

use gpu_nn::shape::Activation;

use super::attention;
use super::conv::{conv_new, conv_to};
use crate::SpecError;
use crate::arch::graph::{Lowering, Map};

/// A `PSABlock` of `x` into `out` with `heads` attention heads (`out` may be `x`'s own channels:
/// every read of `x` happens before the last convolution writes).
///
/// # Errors
///
/// As [`attention::lower`].
pub fn lower(
    lw: &mut Lowering,
    name: &str,
    x: Map,
    out: Map,
    heads: usize,
) -> Result<(), SpecError> {
    let c = x.view.c;
    let t1 = lw.new_map(x.hw, c);
    attention::lower(lw, &format!("{name}.attn"), x, t1, (heads, Some(x)))?;
    let hidden = conv_new(
        lw,
        &format!("{name}.ffn.0"),
        t1,
        2 * c,
        (1, 1),
        Activation::Silu,
    );
    conv_to(
        lw,
        &format!("{name}.ffn.1"),
        hidden,
        out,
        (1, 1),
        Activation::None,
        Some(t1),
    );
    Ok(())
}

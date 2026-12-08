//! `Bottleneck`: two convolutions, with the input added when `shortcut` holds and the channel
//! counts match.

use gpu_nn::shape::Activation;

use super::conv::{conv_new, conv_to};
use crate::arch::graph::{Lowering, Map};

/// A bottleneck of `x` into `out`: `cv1` (kernel `k.0`) to `hidden` channels, `cv2` (kernel
/// `k.1`) to `out`'s channels, plus `x` when `shortcut` and the channels match. The residual is
/// fused into `cv2`.
pub fn lower(
    lw: &mut Lowering,
    name: &str,
    x: Map,
    out: Map,
    (hidden, k, shortcut): (usize, (usize, usize), bool),
) {
    let mid = conv_new(
        lw,
        &format!("{name}.cv1"),
        x,
        hidden,
        (k.0, 1),
        Activation::Silu,
    );
    let residual = (shortcut && x.view.c == out.view.c).then_some(x);
    conv_to(
        lw,
        &format!("{name}.cv2"),
        mid,
        out,
        (k.1, 1),
        Activation::Silu,
        residual,
    );
}

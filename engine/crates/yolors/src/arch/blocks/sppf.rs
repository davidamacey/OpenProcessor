//! `SPPF`: a 1x1 convolution without activation (the YOLO26 form, `shortcut` set), three chained
//! 5x5 max pools, and a 1x1 convolution over the four maps, plus the input when `shortcut` and
//! the channels match. The four maps are one buffer: `cv1` and each pool write consecutive channel
//! ranges, `cv2` reads it whole.

use gpu_nn::shape::Activation;

use super::conv::conv_to;
use crate::SpecError;
use crate::arch::graph::{Lowering, Map};

/// An SPPF of `x` into `out`; `(k, n, shortcut)` are the pool side, the pool count and the shortcut.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for a pool side other than 5.
pub fn lower(
    lw: &mut Lowering,
    name: &str,
    x: Map,
    out: Map,
    (k, n, shortcut): (usize, usize, bool),
) -> Result<(), SpecError> {
    if k != 5 {
        return Err(SpecError::NotBuilt(format!("{name}: SPPF pool side {k}")));
    }
    let c = x.view.c / 2;
    let cat = lw.new_map(x.hw, (n + 1) * c);
    conv_to(
        lw,
        &format!("{name}.cv1"),
        x,
        cat.slice(0, c),
        (1, 1),
        Activation::None,
        None,
    );
    for i in 0..n {
        lw.maxpool5(cat.slice(i * c, c), cat.slice((i + 1) * c, c));
    }
    let residual = (shortcut && x.view.c == out.view.c).then_some(x);
    conv_to(
        lw,
        &format!("{name}.cv2"),
        cat,
        out,
        (1, 1),
        Activation::Silu,
        residual,
    );
    Ok(())
}

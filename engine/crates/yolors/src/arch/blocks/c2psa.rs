//! `C2PSA`: a 1x1 convolution to two halves, `n` position-sensitive blocks applied to the second
//! half, and a 1x1 convolution over both. The blocks work in place on the second half's channels
//! of the first convolution's output, which the second convolution reads whole.

use gpu_nn::shape::Activation;

use super::conv::conv_to;
use super::psa_block;
use crate::SpecError;
use crate::arch::graph::{Lowering, Map};

/// A `C2PSA` of `x` into `out`; `c = x.c / 2` hidden channels, `max(c / 64, 1)` heads.
///
/// # Errors
///
/// As [`psa_block::lower`].
pub fn lower(lw: &mut Lowering, name: &str, x: Map, out: Map, n: usize) -> Result<(), SpecError> {
    let c = x.view.c / 2;
    let halves = lw.new_map(x.hw, 2 * c);
    conv_to(
        lw,
        &format!("{name}.cv1"),
        x,
        halves,
        (1, 1),
        Activation::Silu,
        None,
    );
    let b = halves.slice(c, c);
    for i in 0..n {
        psa_block::lower(lw, &format!("{name}.m.{i}"), b, b, (c / 64).max(1))?;
    }
    conv_to(
        lw,
        &format!("{name}.cv2"),
        halves,
        out,
        (1, 1),
        Activation::Silu,
        None,
    );
    Ok(())
}

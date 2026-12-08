//! `C2f`: a 1x1 convolution to `2c` channels, `n` inner blocks each reading the previous block's
//! output (the second half of the first convolution for the first), and a 1x1 convolution over the
//! concatenation of everything. The concatenation is one buffer: `cv1` writes its first `2c`
//! channels, block `i` writes channels `(2 + i) * c ..`, and `cv2` reads the buffer whole.

use gpu_nn::shape::Activation;

use super::conv::conv_to;
use crate::SpecError;
use crate::arch::graph::{Lowering, Map};

/// The C2f structure of `x` into `out`; `inner(lw, name, input, output)` lowers inner block `i`.
///
/// # Errors
///
/// The inner block's refusal.
pub fn lower(
    lw: &mut Lowering,
    name: &str,
    (x, out): (Map, Map),
    (c, n): (usize, usize),
    mut inner: impl FnMut(&mut Lowering, &str, Map, Map) -> Result<(), SpecError>,
) -> Result<(), SpecError> {
    let cat = lw.new_map(x.hw, (2 + n) * c);
    conv_to(
        lw,
        &format!("{name}.cv1"),
        x,
        cat.slice(0, 2 * c),
        (1, 1),
        Activation::Silu,
        None,
    );
    let mut last = cat.slice(c, c);
    for i in 0..n {
        let dst = cat.slice((2 + i) * c, c);
        inner(lw, &format!("{name}.m.{i}"), last, dst)?;
        last = dst;
    }
    conv_to(
        lw,
        &format!("{name}.cv2"),
        cat,
        out,
        (1, 1),
        Activation::Silu,
        None,
    );
    Ok(())
}

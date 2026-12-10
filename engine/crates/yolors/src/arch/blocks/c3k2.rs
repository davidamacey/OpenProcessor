//! `C3k2`: the C2f structure ([`super::c2f`]) with `hidden` channels (`int(c_out * e)`) whose
//! inner blocks are, by the module's live attributes (`C3k2.__init__` of Ultralytics 8.4.220):
//! `attn`: a bottleneck then a `PSABlock` (heads `max(c / 64, 1)`); else `c3k`: a [`super::c3k`]
//! with two bottlenecks; else a plain bottleneck with hidden ratio 0.5. `shortcut` is true.

use super::{bottleneck, c2f, c3k, psa_block};
use crate::SpecError;
use crate::arch::graph::{Lowering, Map};

/// The attributes of one `C3k2`.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    /// Inner blocks.
    pub n: usize,
    /// `C3k` inner blocks.
    pub c3k: bool,
    /// Hidden channels.
    pub hidden: usize,
    /// Bottleneck plus attention inner blocks.
    pub attn: bool,
}

/// A `C3k2` of `x` into `out`.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for an attention block whose map is too large for the kernel.
pub fn lower(
    lw: &mut Lowering,
    name: &str,
    x: Map,
    out: Map,
    shape: &Shape,
) -> Result<(), SpecError> {
    let c = shape.hidden;
    c2f::lower(lw, name, (x, out), (c, shape.n), |lw, nm, input, dst| {
        if shape.attn {
            let mid = lw.new_map(input.hw, c);
            bottleneck::lower(lw, &format!("{nm}.0"), input, mid, (c / 2, (3, 3), true));
            psa_block::lower(lw, &format!("{nm}.1"), mid, dst, (c / 64).max(1))
        } else if shape.c3k {
            let shape = c3k::Shape {
                hidden: dst.view.c / 2,
                n: 2,
                shortcut: true,
                kernels: (3, 3),
            };
            c3k::lower(lw, nm, input, dst, &shape);
            Ok(())
        } else {
            bottleneck::lower(lw, nm, input, dst, (c / 2, (3, 3), true));
            Ok(())
        }
    })
}

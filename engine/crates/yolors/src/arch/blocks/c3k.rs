//! `C3k`: the CSP bottleneck with three convolutions of the YOLO11 and YOLO26 `C3k2`: `cv1`
//! feeds a chain of bottlenecks, `cv2` is the bypass, and `cv3` reads their concatenation
//! (`[chain, bypass]`), which is one buffer both write into.

use gpu_nn::shape::Activation;

use super::bottleneck;
use super::conv::{conv_new, conv_to};
use crate::arch::graph::{Lowering, Map};

/// A `C3k` of `x` into `out`: `n` bottlenecks of kernel 3 with hidden ratio 1 on `c = out.c / 2`
/// channels, residual when `shortcut`.
pub fn lower(lw: &mut Lowering, name: &str, x: Map, out: Map, (n, shortcut): (usize, bool)) {
    let c = out.view.c / 2;
    let cat = lw.new_map(x.hw, 2 * c);
    let mut cur = conv_new(lw, &format!("{name}.cv1"), x, c, (1, 1), Activation::Silu);
    for i in 0..n {
        let dst = if i + 1 == n {
            cat.slice(0, c)
        } else {
            lw.new_map(x.hw, c)
        };
        bottleneck::lower(
            lw,
            &format!("{name}.m.{i}"),
            cur,
            dst,
            (c, (3, 3), shortcut),
        );
        cur = dst;
    }
    conv_to(
        lw,
        &format!("{name}.cv2"),
        x,
        cat.slice(c, c),
        (1, 1),
        Activation::Silu,
        None,
    );
    conv_to(
        lw,
        &format!("{name}.cv3"),
        cat,
        out,
        (1, 1),
        Activation::Silu,
        None,
    );
}

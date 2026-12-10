//! `C2` (Ultralytics 8.4.220 `nn/modules/block.py`, the neck of `yolov8-p6.yaml`): `a, b = cv1(x).chunk(2)`, then
//! `cv2(cat(m(a), b))` with `m` a row of `n` bottlenecks of two 3x3 convolutions. The first convolution writes both
//! halves into the buffer `cv2` reads whole; the last bottleneck writes its answer over the first half, where `a`
//! was (a fused residual reads and writes the same element, and an earlier bottleneck's answer is a map of its own),
//! so the concatenation costs no copy.

use gpu_nn::shape::Activation;

use super::bottleneck;
use super::conv::conv_to;
use crate::arch::graph::{Lowering, Map};

/// A `C2` of `x` into `out`: `n` bottlenecks of `hidden` channels, which add their input when `shortcut`.
pub fn lower(
    lw: &mut Lowering,
    name: &str,
    (x, out): (Map, Map),
    (hidden, n, shortcut): (usize, usize, bool),
) {
    let c = hidden;
    let cat = lw.new_map(x.hw, 2 * c);
    conv_to(
        lw,
        &format!("{name}.cv1"),
        x,
        cat,
        (1, 1),
        Activation::Silu,
        None,
    );
    let mut cur = cat.slice(0, c);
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
        cat,
        out,
        (1, 1),
        Activation::Silu,
        None,
    );
}

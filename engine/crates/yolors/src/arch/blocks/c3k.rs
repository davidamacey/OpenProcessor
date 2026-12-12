//! The CSP bottleneck with three convolutions: `C3k` of the YOLO11 and YOLO26 `C3k2` (bottlenecks of two 3x3
//! convolutions) and `C3` of `YOLOv5` (a 1x1 and a 3x3 convolution). `cv1` feeds a chain of bottlenecks, `cv2` is
//! the bypass, and `cv3` reads their concatenation (`[chain, bypass]`), which is one buffer both write into;
//! `cv1` and `cv2` read the same input, so they are one launch.

use gpu_nn::shape::Activation;

use super::bottleneck;
use super::conv::{conv_siblings, conv_to};
use crate::arch::graph::{Lowering, Map};

/// The attributes of one CSP bottleneck block.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    /// Hidden channels `c`: what `cv1` and `cv2` write and every bottleneck keeps.
    pub hidden: usize,
    /// Inner bottlenecks.
    pub n: usize,
    /// The bottlenecks add their input.
    pub shortcut: bool,
    /// The kernels of a bottleneck's two convolutions.
    pub kernels: (usize, usize),
}

/// A CSP block of `x` into `out`: `shape.n` bottlenecks with hidden ratio 1 on `shape.hidden` channels.
pub fn lower(lw: &mut Lowering, name: &str, x: Map, out: Map, shape: &Shape) {
    let (c, n, shortcut) = (shape.hidden, shape.n, shape.shortcut);
    let cat = lw.new_map(x.hw, 2 * c);
    // `cv1` and the bypass `cv2` read `x` alike, so they are one launch writing both halves of `cat`;
    // the last bottleneck then writes its answer over `cv1`'s half, once nothing reads it.
    let [mut cur, _] = conv_siblings(
        lw,
        [&format!("{name}.cv1"), &format!("{name}.cv2")],
        (x, cat),
        (c, c),
        (1, 1),
        Activation::Silu,
    );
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
            (c, shape.kernels, shortcut),
        );
        cur = dst;
    }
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

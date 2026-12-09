//! The face-family steps on the host: each runs the kernel's emulation or the linear layer's
//! reference over the views it names.

use super::Memory;
use crate::net::faces::{MapLinear, Prelu};
use crate::reference::conv::prelu;
use crate::reference::linear::{LinearOperands, linear};
use crate::shape::{Layout, MapShape};

pub(super) fn prelu_step(mem: &mut Memory<'_>, weights: &[Vec<f32>], p: &Prelu) {
    let shape = MapShape {
        batch: mem.batch,
        h: p.hw.0,
        w: p.hw.1,
        c: p.x.c,
    };
    let (x, base) = mem.read(p.x);
    let out = prelu(
        &shape,
        (&x[base..], mem.layout(p.x.buf)),
        &weights[p.slope.0 as usize],
    );
    mem.write(p.x, p.hw.0 * p.hw.1, &out);
}

pub(super) fn map_linear(mem: &mut Memory<'_>, weights: &[Vec<f32>], l: &MapLinear) {
    let k = l.hw.0 * l.hw.1 * l.src.c;
    let (src, base) = mem.read(l.src);
    // One row of `k` values per image, `img` apart: the flattened map as a one-token matrix.
    let flat = Layout {
        pix: k,
        img: mem.layout(l.src.buf).img,
    };
    let op = LinearOperands {
        src: &src[base..],
        src_layout: flat,
        weight: &weights[l.weight.0 as usize],
        bias: &weights[l.bias.0 as usize],
        residual: None,
    };
    let out = linear((mem.batch, 1), (k, l.dst.c), &op);
    mem.write(l.dst, 1, &out);
}

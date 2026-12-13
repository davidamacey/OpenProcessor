//! The vision-transformer steps on the host: each runs the kernel's emulation
//! ([`crate::reference`]) over the views it names, as the convolution steps do.

use super::{Memory, View};
use crate::reference::attn::{SdpaViews, add_rows, rope, sdpa_emulate, set_rows};
use crate::reference::emulate;
use crate::reference::linear::{LinearOperands, linear};
use crate::shape::{Layout, RopeShape, RowsShape, SdpaShape};

use super::super::Step;
use super::super::vit::{InPlace, L2Norm, LayerNorm, Linear, Rope, Rows, Sdpa, Transpose};

/// Runs a vision-transformer step; any other step is not this module's.
pub(super) fn run(mem: &mut Memory<'_>, weights: &[Vec<f32>], step: &Step) {
    match step {
        Step::Linear(l) => product(mem, weights, l),
        Step::LayerNorm(n) => layer_norm(mem, weights, n),
        Step::Gelu(g) => gelu(mem, g),
        Step::Rope(r) => rotary(mem, weights, r),
        Step::Sdpa(a) => attention(mem, a),
        Step::AddRows(r) => table(mem, weights, r, true),
        Step::SetRows(r) => table(mem, weights, r, false),
        Step::L2Norm(n) => l2_norm(mem, n),
        Step::Transpose(t) => transpose(mem, t),
        _ => {}
    }
}

/// The dense `[batch][rows][view.c]` values of a view.
fn dense(mem: &Memory<'_>, view: View, rows: usize) -> Vec<f32> {
    let (data, base) = mem.read(view);
    let layout = mem.layout(view.buf);
    let mut out = Vec::with_capacity(mem.batch * rows * view.c);
    for n in 0..mem.batch {
        for t in 0..rows {
            let at = base + layout.at(n, t, 0);
            out.extend_from_slice(&data[at..at + view.c]);
        }
    }
    out
}

fn product(mem: &mut Memory<'_>, weights: &[Vec<f32>], l: &Linear) {
    let (src, base) = mem.read(l.src);
    let residual = l.residual.map(|r| (mem.read(r), mem.layout(r.buf)));
    let op = LinearOperands {
        src: &src[base..],
        src_layout: mem.layout(l.src.buf),
        weight: &weights[l.weight.0 as usize],
        bias: &weights[l.bias.0 as usize],
        residual: residual
            .as_ref()
            .map(|((data, at), layout)| (&data[*at..], *layout)),
    };
    let out = linear((mem.batch, l.rows), (l.src.c, l.dst.c), &op);
    mem.write(l.dst, l.rows, &out);
}

fn layer_norm(mem: &mut Memory<'_>, weights: &[Vec<f32>], n: &LayerNorm) {
    let x = dense(mem, n.src, n.rows);
    let out = emulate::layernorm(
        &x,
        &weights[n.weight.0 as usize],
        &weights[n.bias.0 as usize],
        n.eps,
    );
    mem.write(n.dst, n.rows, &out);
}

fn gelu(mem: &mut Memory<'_>, g: &InPlace) {
    let out = emulate::gelu_erf(&dense(mem, g.x, g.rows));
    mem.write(g.x, g.rows, &out);
}

fn transpose(mem: &mut Memory<'_>, t: &Transpose) {
    let x = dense(mem, t.src, t.rows);
    let c = t.src.c;
    let mut out = Vec::with_capacity(x.len());
    for image in x.chunks_exact(t.rows * c) {
        for channel in 0..c {
            out.extend((0..t.rows).map(|token| image[token * c + channel]));
        }
    }
    mem.write(t.dst, c, &out);
}

fn rotary(mem: &mut Memory<'_>, weights: &[Vec<f32>], r: &Rope) {
    let shape = RopeShape {
        batch: mem.batch,
        tokens: r.rows,
        heads: r.heads,
        head_dim: r.head_dim,
    };
    let (x, base) = mem.read(r.x);
    let out = rope(
        &shape,
        &x[base..],
        mem.layout(r.x.buf),
        &weights[r.cos.0 as usize],
        &weights[r.sin.0 as usize],
    );
    mem.write(r.x, r.rows, &out);
}

fn attention(mem: &mut Memory<'_>, a: &Sdpa) {
    let shape = SdpaShape {
        batch: mem.batch,
        lq: a.lq,
        lk: a.lk,
        heads: a.heads,
        head_dim: a.head_dim,
        scale: a.scale,
        causal: a.causal,
    };
    let layout = |v: View| -> Layout { mem.layout(v.buf) };
    let (q, k, v) = (mem.read(a.q), mem.read(a.k), mem.read(a.v));
    let views = SdpaViews {
        q: (&q.0[q.1..], layout(a.q)),
        k: (&k.0[k.1..], layout(a.k)),
        v: (&v.0[v.1..], layout(a.v)),
    };
    let out = sdpa_emulate(&shape, &views);
    mem.write(a.out, a.lq, &out);
}

fn table(mem: &mut Memory<'_>, weights: &[Vec<f32>], r: &Rows, add: bool) {
    let shape = RowsShape {
        batch: mem.batch,
        rows: r.rows,
        c: r.x.c,
    };
    let rows = &weights[r.table.0 as usize];
    let out = if add {
        let (x, base) = mem.read(r.x);
        add_rows(&shape, &x[base..], mem.layout(r.x.buf), rows)
    } else {
        set_rows(&shape, rows)
    };
    mem.write(r.x, r.rows, &out);
}

fn l2_norm(mem: &mut Memory<'_>, n: &L2Norm) {
    let out = emulate::l2norm(&dense(mem, n.src, n.rows), n.src.c, n.eps);
    mem.write(n.dst, n.rows, &out);
}

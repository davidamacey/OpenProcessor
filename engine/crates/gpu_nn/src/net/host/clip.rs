//! The CLIP-family steps on the host: each runs the kernel's emulation
//! ([`crate::reference::clip`]) over the views it names, as the vision-transformer steps do.

use super::Memory;
use crate::net::clip::{ChannelScale, Gather, PoolEot};
use crate::reference::clip::{eot_rows, gather as gather_rows, scale_channels};
use crate::shape::{EotShape, GatherShape, MapShape};

fn map(m: &Memory<'_>, hw: (usize, usize), c: usize) -> MapShape {
    MapShape {
        batch: m.batch,
        h: hw.0,
        w: hw.1,
        c,
    }
}

pub(super) fn scale(mem: &mut Memory<'_>, s: &ChannelScale) {
    let (x, x_base) = mem.read(s.x);
    let (gate, gate_base) = mem.read(s.gate);
    let out = scale_channels(
        &map(mem, s.hw, s.x.c),
        (&x[x_base..], mem.layout(s.x.buf)),
        (&gate[gate_base..], mem.layout(s.gate.buf)),
    );
    mem.write(s.x, s.hw.0 * s.hw.1, &out);
}

pub(super) fn gather(mem: &mut Memory<'_>, weights: &[Vec<f32>], g: &Gather) {
    let table = &weights[g.table.0 as usize];
    let shape = GatherShape {
        batch: mem.batch,
        tokens: g.tokens,
        width: g.dst.c,
        vocab: table.len() / g.dst.c,
    };
    let out = gather_rows(&shape, mem.ids, table);
    mem.write(g.dst, g.tokens, &out);
}

pub(super) fn eot(mem: &mut Memory<'_>, p: &PoolEot) {
    let shape = EotShape {
        batch: mem.batch,
        tokens: p.tokens,
        c: p.src.c,
    };
    let (src, base) = mem.read(p.src);
    let out = eot_rows(&shape, mem.ids, &src[base..], mem.layout(p.src.buf));
    mem.write(p.dst, 1, &out);
}

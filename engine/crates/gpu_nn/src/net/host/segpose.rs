//! The segmentation and pose steps on the host: each runs the kernel's emulation
//! ([`crate::reference::segpose`]) over the views it names, as the other heads' steps do.

use super::{Memory, bits, floats, word_index};
use crate::net::segpose::{ConvT2, Keypoints, Masks, RowsExtra};
use crate::reference::segpose::{
    convt2 as convolve, keypoints as decode, mask_logits, masks as assemble, rows_extra as gather,
};
use crate::reference::yolo::Ranked;
use crate::shape::MapShape;

pub(super) fn convt2(mem: &mut Memory<'_>, weights: &[Vec<f32>], t: &ConvT2) {
    let shape = MapShape {
        batch: mem.batch,
        h: t.in_hw.0,
        w: t.in_hw.1,
        c: t.src.c,
    };
    let (src, base) = mem.read(t.src);
    let out = convolve(
        &shape,
        &src[base..],
        mem.layout(t.src.buf),
        (&weights[t.weight.0 as usize], &weights[t.bias.0 as usize]),
        (t.dst.c, t.wc),
    );
    mem.write(t.dst, 4 * t.in_hw.0 * t.in_hw.1, &out);
}

/// The `(id, score)` of each rank of every image of a selection buffer (`(id, bits)` words).
fn ranked(mem: &Memory<'_>, id: crate::net::BufferId, k: usize) -> Vec<Ranked> {
    mem.read_words(id)
        .chunks(2 * k)
        .map(|image| {
            image
                .chunks(2)
                .map(|w| (w[0], f32::from_bits(w[1])))
                .collect()
        })
        .collect()
}

pub(super) fn rows_extra(mem: &mut Memory<'_>, r: &RowsExtra) {
    let (rows6, extra) = (floats(mem, r.rows6), floats(mem, r.extra));
    let (first, second) = (ranked(mem, r.sel1, r.k), ranked(mem, r.sel2, r.k));
    let out = gather(
        (&rows6, &extra),
        (r.anchors, r.nc, r.k, r.e),
        (&first, &second),
    );
    mem.write(r.out, r.k, &out);
}

pub(super) fn keypoints(mem: &mut Memory<'_>, k: &Keypoints) {
    let raw = floats(mem, k.raw);
    let out = decode(
        &raw,
        (mem.batch, k.anchors, k.nk),
        (k.dims, k.form),
        &k.levels,
    );
    mem.write_words(k.out, &bits(&out));
}

pub(super) fn masks(mem: &mut Memory<'_>, m: &Masks) {
    let rows = floats(mem, m.rows.buf);
    let stride = mem.program.buffers[m.rows.buf.0 as usize].c;
    let texels = m.proto_hw.0 * m.proto_hw.1;
    let (protos, base) = mem.read(m.protos);
    let logits = mask_logits(
        (&protos[base..], mem.layout(m.protos.buf)),
        (&rows, stride),
        (mem.batch, m.k, texels, m.nm),
    );
    mem.write_words(m.logits, &bits(&logits));
    let words = assemble(
        &logits,
        (&rows, stride),
        (mem.batch, m.k),
        (m.proto_hw, m.out_hw),
    );
    let per = Masks::words(m.out_hw);
    for n in 0..mem.batch {
        for rank in 0..m.k {
            for w in 0..per {
                let at = word_index(mem.program, mem.arena, m.out, (n, rank, w));
                mem.words[at] = words[(n * m.k + rank) * per + w];
            }
        }
    }
}

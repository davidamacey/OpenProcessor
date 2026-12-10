//! The axis-aligned NMS steps on the host: each runs the kernel's emulation
//! ([`crate::reference::nms`]) over the views it names, as the other heads' steps do.

use super::{Memory, bits, floats, pairs};
use crate::net::nms::{BoxDecode, Nms};
use crate::reference::nms::{boxes, rows, select};
use crate::reference::select::topk;
use crate::shape::SuppressParams;

pub(super) fn box_decode(mem: &mut Memory<'_>, d: &BoxDecode) {
    let dist = floats(mem, d.dist);
    let out = boxes(&dist, (mem.batch, d.anchors), &d.levels);
    mem.write_words(d.out, &bits(&out));
}

/// Arg-max over the classes, the greedy suppression and the rows of the kept anchors.
pub(super) fn nms(mem: &mut Memory<'_>, n: &Nms) {
    let b = &n.buffers;
    let (cls, anchor_boxes) = (floats(mem, n.cls), floats(mem, n.boxes));
    let best_of: Vec<(u32, f32)> = topk(&cls, n.nc, 1);
    let best: Vec<f32> = best_of.iter().map(|(_, v)| *v).collect();
    let class: Vec<u32> = best_of.iter().map(|(i, _)| *i).collect();
    let own = SuppressParams {
        rule: n.rule,
        max_det: u32::try_from(n.k).unwrap_or(u32::MAX),
    };
    let params = if mem.suppression.is_empty() {
        vec![own; mem.batch]
    } else {
        mem.suppression.to_vec()
    };
    let sel = select(
        (&anchor_boxes, &best, &class),
        (mem.batch, n.anchors, n.k),
        &params,
        n.scaling,
    );
    let extra = n.extra.map_or_else(Vec::new, |id| floats(mem, id));
    let out = rows((&anchor_boxes, &class, &extra), (n.anchors, n.e), &sel);
    mem.write_words(b.best, &bits(&best));
    mem.write_words(b.best_index, &class);
    mem.write_words(b.sel, &pairs(&sel));
    mem.write(n.out, n.k, &out);
}

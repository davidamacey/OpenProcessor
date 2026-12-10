//! The anchor decode of the original `YOLOv5` head on the host: the kernel's emulation over the buffers it names.

use super::{Memory, bits, floats};
use crate::net::anchor::AnchorDecode;
use crate::reference::anchor::decode;

pub(super) fn anchor_decode(mem: &mut Memory<'_>, weights: &[Vec<f32>], d: &AnchorDecode) {
    let raw = floats(mem, d.raw);
    let (boxes, scores) = decode(
        &raw,
        &weights[d.anchors.0 as usize],
        (mem.batch, d.pixels, d.na, d.nc),
        &d.levels,
    );
    mem.write_words(d.boxes, &bits(&boxes));
    mem.write_words(d.scores, &bits(&scores));
}

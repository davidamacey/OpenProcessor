//! Hidden maps padded to whole 16-byte rows, so every width a checkpoint has can run on the tensor cores.
//!
//! The FP16 convolution copies its input with `cp.async.cg` in 16-byte pieces, and "source and destination
//! addresses must be aligned to the copy size" (PTX ISA, "Data Movement and Conversion Instructions: cp.async",
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/>): a map it reads needs a pixel stride that is a multiple of
//! 8 FP16 channels. The backbone's widths are (`make_divisible(.., 8)`), but a head computes its own: a pose trunk has
//! `keypoints * (dims + 2)` channels (85 for the 17 of COCO), a class tower `min(classes, 100)`.
//!
//! [`pad_hidden_maps`] widens such a map to the next multiple of 8. The convolution that writes it gets output
//! channels of zero weight and zero bias after the checkpoint's own, and the one that reads it already has
//! zero weights there (`WeightLayout::Dense`, `wc`), so the added products are exact zeros and the answer is the
//! unpadded program's. The padding is written, never left as whatever the arena held: a stale infinity times a zero
//! weight would be a NaN.

use gpu_nn::net::{BufferId, Conv, ConvKind, Program, Step, View, WeightId};

use super::graph::Lowered;

/// The multiple of channels a tensor-core input's stride needs: 16 bytes of FP16.
const ROW: usize = 8;

/// Pads every map a dense convolution reads whose channel count is not a multiple of [`ROW`], where only
/// convolutions touch it. A map something else touches keeps its width, and the FP16 lowering refuses it.
pub(super) fn pad_hidden_maps(lowered: &mut Lowered) {
    let mut seen = vec![false; lowered.program.buffers.len()];
    for index in 0..lowered.program.steps.len() {
        let Step::Conv(Conv {
            kind: ConvKind::Dense,
            src,
            ..
        }) = lowered.program.steps[index]
        else {
            continue;
        };
        if channels(&lowered.program, src.buf).is_multiple_of(ROW) || seen[src.buf.0 as usize] {
            continue;
        }
        let group = linked(&lowered.program, src.buf);
        for id in &group {
            seen[id.0 as usize] = true;
        }
        if group.iter().all(|id| paddable(&lowered.program, *id)) {
            widen(lowered, &group);
        }
    }
}

fn channels(program: &Program, id: BufferId) -> usize {
    program.buffers[id.0 as usize].c
}

/// `start` and the maps that must have its width: a depthwise convolution writes as many channels as it reads.
fn linked(program: &Program, start: BufferId) -> Vec<BufferId> {
    let mut group = vec![start];
    let mut next = 0;
    while let Some(&id) = group.get(next) {
        for step in &program.steps {
            if let Step::Conv(c) = step
                && c.kind == ConvKind::Depthwise
                && (c.src.buf == id || c.dst.buf == id)
            {
                for other in [c.src.buf, c.dst.buf] {
                    if !group.contains(&other) {
                        group.push(other);
                    }
                }
            }
        }
        next += 1;
    }
    group
}

/// Whether zero channels can follow the last channel of `id`: a convolution writes that channel (a map the caller
/// feeds has nothing to write zeros), only convolutions without a residual touch the map, and each of its views is
/// whole 16-byte rows once those that reach the last channel are widened.
fn paddable(program: &Program, id: BufferId) -> bool {
    let c = channels(program, id);
    let reaches_end = |v: &View| v.c_off + v.c == channels(program, v.buf);
    let widened = |v: &View| {
        if reaches_end(v) {
            channels(program, v.buf).next_multiple_of(ROW) - v.c_off
        } else {
            v.c
        }
    };
    let mut written = false;
    for step in program.steps.iter().filter(|s| s.buffers().contains(&id)) {
        let Step::Conv(conv) = step else {
            return false;
        };
        let whole = [&conv.src, &conv.dst]
            .into_iter()
            .filter(|v| v.buf == id)
            .all(|v| v.c_off.is_multiple_of(ROW) && widened(v).is_multiple_of(ROW));
        let same_width = conv.kind == ConvKind::Dense || widened(&conv.src) == widened(&conv.dst);
        if conv.residual.is_some() || !whole || !same_width {
            return false;
        }
        written |= conv.dst.buf == id && conv.dst.c_off + conv.dst.c == c;
    }
    written && id != program.output
}

/// Widens the maps of `group` and the views that reach their last channel, and gives the convolutions that write
/// them zero weights and biases for the added channels.
fn widen(lowered: &mut Lowered, group: &[BufferId]) {
    let Lowered { program, weights } = lowered;
    let before: Vec<usize> = group.iter().map(|id| channels(program, *id)).collect();
    let added = |v: &mut View| {
        let at = group.iter().position(|id| *id == v.buf)?;
        if v.c_off + v.c != before[at] {
            return None;
        }
        let extra = before[at].next_multiple_of(ROW) - before[at];
        v.c += extra;
        Some(extra)
    };
    let mut zeros = |id: WeightId, count: usize| {
        program.weights[id.0 as usize].len += count;
        weights[id.0 as usize].zero_tail += count;
    };
    for step in &mut program.steps {
        let Step::Conv(c) = step else { continue };
        added(&mut c.src);
        if let Some(extra) = added(&mut c.dst) {
            // a depthwise filter already has its channels rounded up to `wc`
            if c.kind == ConvKind::Dense {
                zeros(c.weight, extra * c.k * c.k * c.wc);
            }
            zeros(c.bias, extra);
        }
    }
    for (id, c) in group.iter().zip(&before) {
        program.buffers[id.0 as usize].c = c.next_multiple_of(ROW);
    }
}

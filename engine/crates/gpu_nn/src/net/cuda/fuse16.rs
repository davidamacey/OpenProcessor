//! Step sequences the FP16 lowering launches as one op (plan 12, lane K2). A fusion changes the
//! launch, never a byte: the fused kernel keeps the FP16 rounding of every intermediate value the
//! sequence stores, so its output equals the sequence's, which the host FP16 runner still computes
//! step by step and which a byte test on a card compares it with. The [`Program`](crate::net::Program)
//! stays the FP32 reference's too, so a fusion lives here and not in the programs the families build.
//!
//! A recogniser reads the steps from `index` and answers with what the group is and how many steps it
//! takes, or `None` when any condition that would make the kernel differ from the sequence fails.

use crate::net::fp16::Fp16Program;
use crate::net::program::conv_out;
use crate::net::{Conv, ConvKind, Step, WeightId};
use crate::shape::Activation;

/// A group of steps launched as one op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Fused {
    /// A dense convolution without activation or residual, and the `PReLU` over its output: the
    /// convolution's launch with the slopes of the given weight in its epilogue.
    ConvPrelu(WeightId),
    /// The squeeze-excite gate: a global average pool and the two 1 x 1 convolutions after it, `ReLU`
    /// then hard sigmoid, whose one-pixel results nothing else reads.
    SeGate,
    /// Two pointwise depthwise convolutions in a row, the second reading and overwriting the first's
    /// output (the dynamic tanh of the reader's norms), one channel per channel in both.
    DwPair,
}

impl Fused {
    /// The steps the group takes.
    pub(super) const fn steps(self) -> usize {
        match self {
            Self::ConvPrelu(_) | Self::DwPair => 2,
            Self::SeGate => 3,
        }
    }
}

/// The group that starts at step `index` of `fp`, if one does. A cast between two steps of a group
/// would be a write the fused launch skips, so a group never spans one.
pub(super) fn find(fp: &Fp16Program, index: usize) -> Option<Fused> {
    let group = conv_prelu(&fp.program.steps, index)
        .or_else(|| se_gate(fp, index))
        .or_else(|| dw_pair(&fp.program.steps, index))?;
    (index + 1..index + group.steps())
        .all(|inside| fp.casts_at(inside).next().is_none())
        .then_some(group)
}

fn conv_prelu(steps: &[Step], index: usize) -> Option<Fused> {
    let (Step::Conv(c), Step::Prelu(p)) = (steps.get(index)?, steps.get(index + 1)?) else {
        return None;
    };
    let out = conv_out(c.in_hw, c.k, c.stride, c.pad, index).ok()?;
    (c.kind == ConvKind::Dense
        && c.act == Activation::None
        && c.residual.is_none()
        && p.x == c.dst
        && p.hw == out)
        .then_some(Fused::ConvPrelu(p.slope))
}

/// A 1 x 1 dense convolution of a one-pixel map with the given activation and no residual.
fn one_by_one(c: &Conv, act: Activation) -> bool {
    c.kind == ConvKind::Dense
        && (c.k, c.stride, c.pad) == (1, 1, 0)
        && c.in_hw == (1, 1)
        && c.act == act
        && c.residual.is_none()
}

fn se_gate(fp: &Fp16Program, index: usize) -> Option<Fused> {
    let steps = &fp.program.steps;
    let (Step::GlobalPool(pool), Step::Conv(squeeze), Step::Conv(excite)) = (
        steps.get(index)?,
        steps.get(index + 1)?,
        steps.get(index + 2)?,
    ) else {
        return None;
    };
    let (c, se) = (pool.src.c, squeeze.dst.c);
    // The kernel's tensor-core products take whole 16-byte rows, as the convolutions it replaces do.
    let rows = [c, se, squeeze.wc, excite.wc].iter().all(|n| n % 8 == 0);
    let chain = fp.fp16_steps[index]
        && one_by_one(squeeze, Activation::Relu)
        && one_by_one(excite, Activation::HardSigmoid)
        && pool.in_hw.0 * pool.in_hw.1 > 0
        && pool.dst.c == c
        && squeeze.src == pool.dst
        && excite.src == squeeze.dst
        && excite.dst.c == c
        && squeeze.wc >= c
        && excite.wc >= se
        && rows;
    // The pooled vector and the hidden one live in shared memory: no other step may read them.
    let private = [pool.dst.buf, squeeze.dst.buf].iter().all(|buf| {
        *buf != fp.program.output
            && steps
                .iter()
                .enumerate()
                .filter(|(at, _)| !(index..index + 3).contains(at))
                .all(|(_, step)| !step.buffers().contains(buf))
    });
    (chain && private).then_some(Fused::SeGate)
}

/// A depthwise convolution of one tap per pixel and one channel per channel, with no residual.
fn pointwise_dw(c: &Conv) -> bool {
    c.kind == ConvKind::Depthwise
        && (c.k, c.stride, c.pad) == (1, 1, 0)
        && c.residual.is_none()
        && c.src.c == c.dst.c
        && c.wc == c.dst.c
}

fn dw_pair(steps: &[Step], index: usize) -> Option<Fused> {
    let (Step::Conv(first), Step::Conv(second)) = (steps.get(index)?, steps.get(index + 1)?) else {
        return None;
    };
    // The first one's output is the second one's input and is overwritten by its output, so nothing
    // can read the first one's result: the two write one view.
    let one_view = [second.src, second.dst]
        .iter()
        .all(|view| *view == first.dst);
    (pointwise_dw(first) && pointwise_dw(second) && first.in_hw == second.in_hw && one_view)
        .then_some(Fused::DwPair)
}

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
use crate::net::{ConvKind, Step, WeightId};
use crate::shape::Activation;

/// A group of steps launched as one op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Fused {
    /// A dense convolution without activation or residual, and the `PReLU` over its output: the
    /// convolution's launch with the slopes of the given weight in its epilogue.
    ConvPrelu(WeightId),
}

impl Fused {
    /// The steps the group takes.
    pub(super) const fn steps(self) -> usize {
        match self {
            Self::ConvPrelu(_) => 2,
        }
    }
}

/// The group that starts at step `index` of `fp`, if one does. A cast between two steps of a group
/// would be a write the fused launch skips, so a group never spans one.
pub(super) fn find(fp: &Fp16Program, index: usize) -> Option<Fused> {
    let group = conv_prelu(&fp.program.steps, index)?;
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

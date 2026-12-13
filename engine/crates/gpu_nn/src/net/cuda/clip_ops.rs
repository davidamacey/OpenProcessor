//! The ops of the CLIP family's own steps and their lowering: a program's [`ChannelScale`],
//! [`Gather`] and [`PoolEot`] steps as the launches the device runner makes (see [`super::lower`]
//! for the spans and operands they share with the other ops).

use super::lower::{Operand, Places, Pools, Roles, operand};
use crate::net::ProgramInput;
use crate::net::WeightId;
use crate::net::clip::{ChannelScale, Gather, PoolEot};
use crate::shape::{EotShape, GatherShape, MapShape};

/// A map times a per-channel gate, in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScaleOp {
    /// The map.
    pub shape: MapShape,
    /// The map, in place (`f32` write pool).
    pub x: Operand,
    /// The one-row gate (`f32` read pool).
    pub gate: Operand,
}

/// The embedding of every token id of the program's input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatherOp {
    /// Rows of ids, tokens, width and vocabulary.
    pub shape: GatherShape,
    /// The table `[vocab][width]`.
    pub table: WeightId,
    /// The tokens written.
    pub dst: Operand,
}

/// The token row at the end-of-text id of each image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EotOp {
    /// Images, tokens and channels.
    pub shape: EotShape,
    /// The tokens.
    pub src: Operand,
    /// The one-row result.
    pub dst: Operand,
}

fn map_shape(at: &Places<'_>, hw: (usize, usize), c: usize) -> MapShape {
    MapShape {
        batch: at.batch,
        h: hw.0,
        w: hw.1,
        c,
    }
}

pub(super) fn scale(at: &Places<'_>, roles: Roles<'_>, c: &ChannelScale) -> ScaleOp {
    ScaleOp {
        shape: map_shape(at, c.hw, c.x.c),
        x: operand(at, roles.write, c.x),
        gate: operand(at, roles.read, c.gate),
    }
}

pub(super) fn gather(at: &Places<'_>, pools: &mut Pools, g: &Gather) -> GatherOp {
    let vocab = match at.program.input {
        ProgramInput::Tokens { vocab, .. } => vocab,
        // `Program::validate` refused a `Gather` in any program not fed token ids before lowering.
        ProgramInput::Planes { .. } | ProgramInput::Maps(_) | ProgramInput::Values { .. } => 0,
    };
    GatherOp {
        shape: GatherShape {
            batch: at.batch,
            tokens: g.tokens,
            width: g.dst.c,
            vocab,
        },
        table: g.table,
        dst: operand(at, &mut pools.f32_write, g.dst),
    }
}

pub(super) fn eot(at: &Places<'_>, pools: &mut Pools, p: &PoolEot) -> EotOp {
    EotOp {
        shape: EotShape {
            batch: at.batch,
            tokens: p.tokens,
            c: p.src.c,
        },
        src: operand(at, &mut pools.f32_read, p.src),
        dst: operand(at, &mut pools.f32_write, p.dst),
    }
}

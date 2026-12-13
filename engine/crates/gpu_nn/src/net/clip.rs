//! The steps of the CLIP family (card P4.4): the per-channel gate product of a squeeze-excite
//! block, the embedding gather from the program's token ids and the pooling of the row at the
//! end-of-text token.
//!
//! A squeeze-excite block is a [`GlobalPool`](super::heads::GlobalPool) into a one-row buffer, two
//! 1x1 [`Conv`](super::Conv) steps on it (`ReLU`, then sigmoid) and `ChannelScale` of the map by the
//! result. The text towers' input is
//! the program's token ids ([`ProgramInput::Tokens`](super::ProgramInput)); `Gather` and `PoolEot`
//! read them, so the ids are not a buffer of the memory plan.

use super::{Program, ProgramError, ProgramInput, View, WeightId};

/// `x *= gate` per image and channel, in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelScale {
    /// The map, `hw.0 * hw.1` pixels.
    pub x: View,
    /// The gate, one pixel of the same channels, in another buffer.
    pub gate: View,
    /// Map height and width.
    pub hw: (usize, usize),
}

/// The embedding of every token id: row `ids[t]` of a `[vocab][width]` table into token `t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gather {
    /// The tokens, `tokens` pixels of the table's width.
    pub dst: View,
    /// The table `[vocab][dst.c]`; `vocab` is the program input's.
    pub table: WeightId,
    /// Tokens per image.
    pub tokens: usize,
}

/// The token row at the first position of the largest id of the image's ids, written as one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolEot {
    /// The tokens.
    pub src: View,
    /// The result, one pixel of the same channels.
    pub dst: View,
    /// Tokens per image.
    pub tokens: usize,
}

impl Program {
    /// The token input's `(len, vocab)`, or a refusal for a program with another input.
    fn token_input(&self, step: usize) -> Result<(usize, usize), ProgramError> {
        match self.input {
            ProgramInput::Tokens { len, vocab } => Ok((len, vocab)),
            ProgramInput::Planes { .. } | ProgramInput::Maps(_) | ProgramInput::Values { .. } => {
                Err(ProgramError::Geometry {
                    step,
                    reason: "a token step in a program whose input is not token ids",
                })
            }
        }
    }

    pub(super) fn check_scale(&self, step: usize, s: &ChannelScale) -> Result<(), ProgramError> {
        let bad = |reason| ProgramError::Geometry { step, reason };
        self.check_view(step, s.x, s.hw.0 * s.hw.1)?;
        self.check_view(step, s.gate, 1)?;
        if s.hw.0 == 0 || s.hw.1 == 0 || s.x.c != s.gate.c {
            return Err(bad("a gate of an empty map, or of other channels"));
        }
        if s.x.buf == s.gate.buf {
            return Err(bad("a gate lives in a buffer other than the map it scales"));
        }
        Ok(())
    }

    pub(super) fn check_gather(&self, step: usize, g: &Gather) -> Result<(), ProgramError> {
        let (len, vocab) = self.token_input(step)?;
        if g.tokens == 0 || g.tokens != len {
            return Err(ProgramError::Geometry {
                step,
                reason: "a gather of other tokens than the program's ids",
            });
        }
        self.check_view(step, g.dst, g.tokens)?;
        self.check_weight(step, g.table, vocab * g.dst.c)
    }

    pub(super) fn check_eot(&self, step: usize, p: &PoolEot) -> Result<(), ProgramError> {
        let (len, _) = self.token_input(step)?;
        let bad = |reason| ProgramError::Geometry { step, reason };
        if p.tokens == 0 || p.tokens != len {
            return Err(bad("a pooling of other tokens than the program's ids"));
        }
        self.check_view(step, p.src, p.tokens)?;
        self.check_view(step, p.dst, 1)?;
        if p.src.c != p.dst.c {
            return Err(bad("a pooling keeps its channels"));
        }
        if p.src.buf == p.dst.buf {
            return Err(bad(
                "a pooling writes a buffer other than the tokens it reads",
            ));
        }
        Ok(())
    }
}

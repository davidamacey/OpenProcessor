//! The step of a program fed values: `f32` numbers the caller computed, which are not pixels or ids.
//!
//! A program's input is `uint8` planes, token ids or maps a trunk wrote. A network whose input is a
//! small vector built on the host (the blendshape model's 146 points) is fed [`ProgramInput::Values`]:
//! `[batch][rows][c]` `f32` values, passed as the little-endian bytes of the session's input like the
//! other kinds, and [`LoadValues`] copies them into a buffer of the program before step 0. The step
//! is an FP32 island step: a tensor-core step that reads the buffer gets it through the FP16 form's
//! cast, as it gets any island result.

use super::{Program, ProgramError, ProgramInput, View};

/// The program's input values copied into `dst`, a whole buffer of `rows` rows of `c` channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadValues {
    /// The buffer the values fill: the program's [`ProgramInput::Values`] `rows` by `c`.
    pub dst: View,
}

impl Program {
    /// Checks a load of the program's input values.
    pub(super) fn check_load_values(
        &self,
        step: usize,
        l: &LoadValues,
    ) -> Result<(), ProgramError> {
        let bad = |reason| ProgramError::Geometry { step, reason };
        let ProgramInput::Values { rows, c } = self.input else {
            return Err(bad("a values load in a program that is not fed values"));
        };
        self.check_view(step, l.dst, rows)?;
        let b = self.buffer(step, l.dst.buf)?;
        if l.dst.c_off != 0 || l.dst.row_off != 0 || l.dst.c != c || b.c != c || b.rows != rows {
            return Err(bad(
                "the values fill one whole buffer of the program input's rows and channels",
            ));
        }
        Ok(())
    }
}

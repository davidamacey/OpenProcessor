//! The device op of [`LoadValues`]: the program's input values, uploaded as bytes with the rest of
//! the session's input, copied into their buffer of the arena on the runner's stream (a device to
//! device copy, which a captured graph records like any other node).

use cudakit::cudarc::driver::CudaSlice;

use super::lower::{Operand, Places, Spans, operand};
use super::run::{CudaRunError, Runner};
use super::views::{Table, f32_values};
use crate::net::LoadValues;

/// The input values of a batch copied into the buffer `dst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadOp {
    /// The whole buffer, in the `f32` write pool.
    pub dst: Operand,
    /// Values of the batch: `batch * rows * c`.
    pub values: usize,
}

pub(super) fn load(at: &Places<'_>, pool: &mut Spans, l: &LoadValues) -> LoadOp {
    let dst = operand(at, pool, l.dst);
    LoadOp {
        values: at.batch * dst.layout.img,
        dst,
    }
}

pub(super) fn load_values(
    runner: &Runner,
    table: &mut Table,
    l: &LoadOp,
    input: &CudaSlice<u8>,
) -> Result<(), CudaRunError> {
    let src = f32_values(input, l.values).ok_or_else(|| {
        CudaRunError::Operands("the input buffer holds fewer values than the program loads".into())
    })?;
    let mut dst = table.f32_write[l.dst.slot].view_mut();
    runner.stream().memcpy_dtod(&src, &mut dst)?;
    Ok(())
}

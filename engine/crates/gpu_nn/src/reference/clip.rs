//! Host side of the `clip` area: the per-channel gate product, the embedding
//! gather and the end-of-text pooling (`engine/kernels/op-nn-kernels/src/clip/`).
//!
//! One body per kernel, generic over [`Real`]: `f64` is the oracle, `f32` the kernel as written
//! Inputs are the
//! device's views (slices starting at the view's first channel and row, read through a
//! [`Layout`]); outputs are dense.

use super::real::Real;
use crate::shape::{EotShape, GatherShape, Layout, MapShape};

/// A map times a per-image, per-channel vector (`clip_scale_f32`): dense `[batch][h * w][c]`.
/// `gate` is read through `gate_layout` at pixel 0 of each image.
///
/// # Panics
///
/// When a view is shorter than the shape reads.
pub fn scale_channels<R: Real>(
    shape: &MapShape,
    x: (&[R], Layout),
    gate: (&[R], Layout),
) -> Vec<R> {
    let MapShape { batch, h, w, c } = *shape;
    let mut out = Vec::with_capacity(batch * h * w * c);
    for n in 0..batch {
        for p in 0..h * w {
            for ch in 0..c {
                out.push(x.0[x.1.at(n, p, ch)] * gate.0[gate.1.at(n, 0, ch)]);
            }
        }
    }
    out
}

/// The rows of `table` (`[vocab][width]`) named by `ids` (`clip_gather_f32`): dense
/// `[batch][tokens][width]`. An id outside `0..vocab` gives a zero row, as the kernel's guard.
///
/// # Panics
///
/// When `ids` or `table` is shorter than the shape reads.
pub fn gather<R: Real>(shape: &GatherShape, ids: &[i32], table: &[R]) -> Vec<R> {
    let GatherShape {
        batch,
        tokens,
        width,
        vocab,
    } = *shape;
    let mut out = Vec::with_capacity(batch * tokens * width);
    for id in &ids[..batch * tokens] {
        match usize::try_from(*id).ok().filter(|row| *row < vocab) {
            Some(row) => out.extend_from_slice(&table[row * width..(row + 1) * width]),
            None => out.extend(std::iter::repeat_n(R::ZERO, width)),
        }
    }
    out
}

/// The first position of the largest id of a row: the end-of-text token, whose id is the
/// vocabulary's largest.
///
/// # Panics
///
/// When `ids` is empty.
#[must_use]
pub fn eot_position(ids: &[i32]) -> usize {
    ids.iter()
        .enumerate()
        .fold(
            (0, ids[0]),
            |best, (at, id)| if *id > best.1 { (at, *id) } else { best },
        )
        .0
}

/// The token row at each image's end-of-text position (`clip_eot_f32`): dense `[batch][c]`.
///
/// # Panics
///
/// When `ids` or `x` is shorter than the shape reads.
pub fn eot_rows<R: Real>(shape: &EotShape, ids: &[i32], x: &[R], layout: Layout) -> Vec<R> {
    let EotShape { batch, tokens, c } = *shape;
    let mut out = Vec::with_capacity(batch * c);
    for n in 0..batch {
        let at = eot_position(&ids[n * tokens..(n + 1) * tokens]);
        out.extend((0..c).map(|ch| x[layout.at(n, at, ch)]));
    }
    out
}

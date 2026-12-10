//! What a session loads, decided from the plans of its arenas alone (no card): the precision its
//! graphs are captured in, the sizes it captures, the arena it allocates and how many images an
//! FP32 rerun takes at once.
//!
//! A session captures only its own precision. On a card with tensor cores that is FP16, and the
//! FP32 graphs it used to hold beside them (plus the eager warm-up pass each one needed) are gone:
//! an image whose FP16 pass overflowed is rerun in FP32 eagerly, in chunks that fit the arena the
//! FP16 plan already needs. The arena is the largest plan of that precision, or the FP32 plan of one
//! image when that is larger, so the rerun always has room for at least one image.

use crate::net::Program;
use crate::net::cuda::dual::PrecisionError;
use crate::net::fp16::{Fp16Program, Precision};
use crate::net::host::Arena;
use crate::net::session;

/// What a session loads for a program and a largest batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionShape {
    /// The precision the session's graphs are captured in.
    pub precision: Precision,
    /// The bytes of the session's one arena.
    pub arena_bytes: u64,
    /// The batch sizes captured: `1..=captured`.
    pub captured: usize,
    /// The most images one FP32 rerun takes (0 for an FP32 session, which never reruns).
    pub rerun_max: usize,
}

impl SessionShape {
    /// The shape from the arena bytes of each batch size `1..=max` at FP32 (`fp32[b - 1]`) and, for
    /// a session with the tensor-core path, at FP16.
    ///
    /// # Panics
    ///
    /// Never; empty lists give an empty shape that [`PrecisionSessions::load`](super::PrecisionSessions::load)
    /// refuses before this is called.
    #[must_use]
    pub fn new(fp32: &[u64], fp16: Option<&[u64]>) -> Self {
        Self::in_arena(fp32, fp16, Self::own_arena_bytes(fp32, fp16))
    }

    /// The arena this plan needs on its own: the largest plan of the precision it captures, or the
    /// FP32 plan of one image when that is larger (the rerun needs room for one image).
    #[must_use]
    pub fn own_arena_bytes(fp32: &[u64], fp16: Option<&[u64]>) -> u64 {
        match fp16 {
            None => fp32.iter().copied().max().unwrap_or(0),
            Some(fp16) => fp16
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
                .max(fp32.first().copied().unwrap_or(0)),
        }
    }

    /// The shape of a session that lives in an arena of `arena_bytes`, which may be larger than its
    /// own plan needs (an arena shared with the sessions of the other input shapes of the same
    /// model): the FP32 rerun takes as many images at once as fit that arena.
    #[must_use]
    pub fn in_arena(fp32: &[u64], fp16: Option<&[u64]>, arena_bytes: u64) -> Self {
        match fp16 {
            None => Self {
                precision: Precision::Fp32,
                arena_bytes,
                captured: fp32.len(),
                rerun_max: 0,
            },
            Some(fp16) => Self {
                precision: Precision::Fp16,
                arena_bytes,
                captured: fp16.len(),
                rerun_max: fp32.iter().take_while(|b| **b <= arena_bytes).count(),
            },
        }
    }
}

/// The arenas of every batch size `1..=max_batch` of `program`, at FP32 and, when `fp` is given,
/// at FP16 (`[b - 1]` is the plan of `b` images).
pub(super) fn plans(
    program: &Program,
    fp: Option<&Fp16Program>,
    max_batch: usize,
) -> Result<(Vec<Arena>, Option<Vec<Arena>>), PrecisionError> {
    let fp32 = (1..=max_batch)
        .map(|b| Ok(session::arena(program, b)?))
        .collect::<Result<Vec<_>, PrecisionError>>()?;
    let fp16 = fp
        .map(|fp| {
            (1..=max_batch)
                .map(|b| Ok(session::arena_fp16(fp, b)?))
                .collect::<Result<Vec<_>, PrecisionError>>()
        })
        .transpose()?;
    Ok((fp32, fp16))
}

/// The bytes of the one arena that holds the sessions of every one of `programs` (one model at
/// several input shapes) for batches of up to `max_batch`: the largest of their own arenas, which
/// is what the governor's lease must equal.
///
/// # Errors
///
/// As [`session_arena_bytes`]; [`PrecisionError::Batch`] for no program.
pub fn shared_arena_bytes(
    programs: &[&Program],
    fp16: bool,
    max_batch: usize,
) -> Result<u64, PrecisionError> {
    if programs.is_empty() {
        return Err(PrecisionError::Batch("a shape set of no shape".into()));
    }
    let mut most = 0;
    for program in programs {
        most = most.max(session_arena_bytes(program, fp16, max_batch)?);
    }
    Ok(most)
}

/// The total bytes of each arena of `arenas`.
pub(super) fn totals(arenas: &[Arena]) -> Vec<u64> {
    arenas.iter().map(|a| a.total_bytes).collect()
}

/// Refuses sizes of one image that differ between plans: what one batch of any plan takes in and
/// gives out per image, as `(batch, input bytes, output values)` of each plan. The FP32 rerun
/// splices its rows into the FP16 batch's by image, so the two precisions must agree.
///
/// # Errors
///
/// [`PrecisionError::Batch`] naming the first plan that disagrees with the first one.
pub(super) fn check_image_sizes(
    plans: impl IntoIterator<Item = (usize, usize, usize)>,
) -> Result<(), PrecisionError> {
    let mut first = None;
    for (batch, input, output) in plans {
        let per = (input / batch.max(1), output / batch.max(1));
        let whole = input % batch.max(1) == 0 && output % batch.max(1) == 0;
        match first {
            None if whole => first = Some(per),
            Some(want) if whole && want == per => {}
            _ => {
                return Err(PrecisionError::Batch(format!(
                    "a plan of {batch} images takes {input} input bytes and gives {output} output values, which is not the per-image {first:?} of the others"
                )));
            }
        }
    }
    Ok(())
}

/// The bytes of the arena a session of `program` allocates for batches of up to `max_batch`: what
/// the governor's lease must equal.
///
/// # Errors
///
/// [`PrecisionError::Plan`] when a size overflows; [`PrecisionError::Fp16`] for a program with no
/// FP16 form when `fp16`.
pub fn session_arena_bytes(
    program: &Program,
    fp16: bool,
    max_batch: usize,
) -> Result<u64, PrecisionError> {
    let fp = fp16.then(|| Fp16Program::new(program)).transpose()?;
    let (fp32, fp16) = plans(program, fp.as_ref(), max_batch)?;
    Ok(SessionShape::new(&totals(&fp32), fp16.as_deref().map(totals).as_deref()).arena_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_fp32_session_captures_every_size_in_fp32_and_never_reruns() {
        let shape = SessionShape::new(&[10, 20, 30, 40], None);
        assert_eq!(
            shape,
            SessionShape {
                precision: Precision::Fp32,
                arena_bytes: 40,
                captured: 4,
                rerun_max: 0,
            }
        );
    }

    #[test]
    fn an_fp16_session_captures_fp16_only_and_plans_its_arena_for_fp16() {
        // FP16 plans half the FP32 ones: the arena is the FP16 largest, not the FP32 one.
        let shape = SessionShape::new(&[10, 20, 30, 40], Some(&[6, 12, 18, 24]));
        assert_eq!(shape.precision, Precision::Fp16);
        assert_eq!(shape.captured, 4);
        assert_eq!(shape.arena_bytes, 24);
        // The FP32 sizes that fit that arena: 10 and 20, not 30 or 40.
        assert_eq!(shape.rerun_max, 2);
    }

    #[test]
    fn plans_of_one_image_size_agree_and_a_different_size_is_refused() {
        // (batch, input bytes, output values): 3 and 12 bytes per image, 5 and 20 values
        assert!(check_image_sizes([(1, 3, 5), (4, 12, 20), (2, 6, 10)]).is_ok());
        for odd in [(2, 7, 10), (2, 6, 11), (2, 5, 10), (3, 9, 16)] {
            let why = check_image_sizes([(1, 3, 5), odd]).expect_err("refused");
            assert!(why.to_string().contains("per-image"), "{odd:?}: {why}");
        }
    }

    #[test]
    fn a_session_in_a_larger_arena_reruns_as_many_images_as_that_arena_holds() {
        // On its own the small shape reruns two images at once (the FP32 plans 10 and 20 fit 24);
        // in the arena of a shape that needs 48, all four sizes fit.
        let (fp32, fp16) = ([10, 20, 30, 40], [6, 12, 18, 24]);
        let alone = SessionShape::new(&fp32, Some(&fp16));
        assert_eq!((alone.arena_bytes, alone.rerun_max), (24, 2));
        let shared = SessionShape::in_arena(&fp32, Some(&fp16), 48);
        assert_eq!((shared.arena_bytes, shared.rerun_max), (48, 4));
        assert_eq!(shared.captured, alone.captured);
        // an FP32 session never reruns, whatever its arena
        let wide = SessionShape::in_arena(&fp32, None, 48);
        assert_eq!((wide.arena_bytes, wide.rerun_max), (48, 0));
        assert_eq!(SessionShape::own_arena_bytes(&fp32, Some(&fp16)), 24);
    }

    #[test]
    fn the_arena_always_holds_one_fp32_image_for_the_rerun() {
        // An FP16 plan smaller than the FP32 plan of one image (a program that is nearly all
        // island): the arena grows to the FP32 image.
        let shape = SessionShape::new(&[50, 100], Some(&[8, 16]));
        assert_eq!(shape.arena_bytes, 50);
        assert_eq!(shape.rerun_max, 1);
    }
}

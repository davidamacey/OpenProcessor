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
        let Some(fp16) = fp16 else {
            return Self {
                precision: Precision::Fp32,
                arena_bytes: fp32.iter().copied().max().unwrap_or(0),
                captured: fp32.len(),
                rerun_max: 0,
            };
        };
        let arena_bytes = fp16
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(fp32.first().copied().unwrap_or(0));
        Self {
            precision: Precision::Fp16,
            arena_bytes,
            captured: fp16.len(),
            rerun_max: fp32.iter().take_while(|b| **b <= arena_bytes).count(),
        }
    }
}

/// The arena bytes of every batch size `1..=max_batch` of `program`, at FP32 and, when `fp16`, at
/// FP16.
pub(super) fn plans(
    program: &Program,
    fp: Option<&Fp16Program>,
    max_batch: usize,
) -> Result<(Vec<u64>, Option<Vec<u64>>), PrecisionError> {
    let fp32 = (1..=max_batch)
        .map(|b| Ok(session::arena(program, b)?.total_bytes))
        .collect::<Result<Vec<_>, PrecisionError>>()?;
    let fp16 = fp
        .map(|fp| {
            (1..=max_batch)
                .map(|b| Ok(session::arena_fp16(fp, b)?.total_bytes))
                .collect::<Result<Vec<_>, PrecisionError>>()
        })
        .transpose()?;
    Ok((fp32, fp16))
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
    Ok(SessionShape::new(&fp32, fp16.as_deref()).arena_bytes)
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
    fn the_arena_always_holds_one_fp32_image_for_the_rerun() {
        // An FP16 plan smaller than the FP32 plan of one image (a program that is nearly all
        // island): the arena grows to the FP32 image.
        let shape = SessionShape::new(&[50, 100], Some(&[8, 16]));
        assert_eq!(shape.arena_bytes, 50);
        assert_eq!(shape.rerun_max, 1);
    }
}

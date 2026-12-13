//! What a session loads, decided from the plans of its arenas alone (no card): the precision its
//! graphs are captured in, the sizes it captures and the arena it allocates.
//!
//! A session captures only its own precision and plans its arena for that precision only: an FP16
//! session's arena is the largest FP16 plan, with no room kept for an FP32 pass of any image.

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
}

/// The arenas of every batch size `1..=max_batch` of `program` at the session's precision: FP16
/// when `fp` is given, else FP32 (`[b - 1]` is the plan of `b` images).
pub(super) fn arenas(
    program: &Program,
    fp: Option<&Fp16Program>,
    max_batch: usize,
) -> Result<Vec<Arena>, PrecisionError> {
    (1..=max_batch)
        .map(|b| {
            Ok(match fp {
                Some(fp) => session::arena_fp16(fp, b)?,
                None => session::arena(program, b)?,
            })
        })
        .collect()
}

/// The arena a session of `arenas` needs on its own: the largest of them.
pub(super) fn largest(arenas: &[Arena]) -> u64 {
    arenas.iter().map(|a| a.total_bytes).max().unwrap_or(0)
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

/// Refuses sizes of one image that differ between plans: what one batch of any plan takes in and
/// gives out per image, as `(batch, input bytes, output values)` of each plan. The callers split a
/// batch's rows by image, so every batch size must agree on what one image is.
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
    Ok(largest(&arenas(program, fp.as_ref(), max_batch)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_of_one_image_size_agree_and_a_different_size_is_refused() {
        // (batch, input bytes, output values): 3 and 12 bytes per image, 5 and 20 values
        assert!(check_image_sizes([(1, 3, 5), (4, 12, 20), (2, 6, 10)]).is_ok());
        for odd in [(2, 7, 10), (2, 6, 11), (2, 5, 10), (3, 9, 16)] {
            let why = check_image_sizes([(1, 3, 5), odd]).expect_err("refused");
            assert!(why.to_string().contains("per-image"), "{odd:?}: {why}");
        }
    }
}

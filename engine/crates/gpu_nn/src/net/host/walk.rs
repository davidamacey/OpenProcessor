//! A program run on the host as the card runs it: step by step, with the casts between its FP16
//! and FP32 buffers, for the tests that walk a lowered FP16 program
//! ([`crate::net::fp16::Fp16Program`]). [`super::run_fp16`] runs a program before that rewrite and
//! never meets a twin or a cast.

use half::f16;

use super::{Arena, HostError, Input, Memory, check_operands, dispatch, fp16, word_index};
use crate::net::fp16::{Cast, Format};
use crate::net::{BufferId, Program};

/// A quiet NaN that no arithmetic here produces: an arena word nothing has written.
const UNWRITTEN: u32 = 0x7fc0_dead;

/// Runs `program` and returns its output buffer, then each buffer of `watch`. The casts at `i` are
/// applied before step `i`, and a step `halves` marks runs in its FP16 emulation where it has one:
/// `(&fp.program, &fp.casts, &fp.fp16_steps)` is a lowered FP16 program as the card runs it,
/// `(program, &[], &[])` the FP32 reference. Every buffer has storage of its own, so that no memory
/// plan can hide a missing cast behind an older value.
///
/// # Errors
///
/// As [`super::run_fp16`]; [`HostError::Operands`] also for a cast that reads a word nothing has
/// written, naming the step and the buffer.
pub fn run_walked(
    (program, casts, halves): (&Program, &[Cast], &[bool]),
    weights: &[Vec<f32>],
    (batch, input): (usize, &[u8]),
    watch: &[BufferId],
) -> Result<Vec<Vec<f32>>, HostError> {
    program.validate()?;
    let mut total_bytes = 0;
    let offsets = (0u32..)
        .zip(&program.buffers)
        .map(|(id, _)| {
            let at = total_bytes;
            total_bytes += program.buffer_bytes(BufferId(id), batch);
            at
        })
        .collect();
    let arena = Arena {
        offsets,
        total_bytes,
    };
    check_operands(program, weights, &arena, batch, Input::Planes(input))?;
    let words = usize::try_from(total_bytes / 4).unwrap_or(usize::MAX);
    let mut mem = Memory {
        words: vec![UNWRITTEN; words],
        arena: &arena,
        program,
        batch,
        ids: &[],
        suppression: &[],
        overflow: false,
    };
    for (index, step) in program.steps.iter().enumerate() {
        cast_before(&mut mem, casts, index)?;
        let emulated = halves.get(index) == Some(&true) && fp16::is_fp16_step(step);
        dispatch(&mut mem, weights, (index, step), input, emulated)?;
    }
    cast_before(&mut mem, casts, program.steps.len())?;
    if mem.overflow {
        return Err(HostError::Fp16Overflow);
    }
    Ok(std::iter::once(program.output)
        .chain(watch.iter().copied())
        .map(|id| {
            mem.read_words(id)
                .iter()
                .map(|w| f32::from_bits(*w))
                .collect()
        })
        .collect())
}

/// Applies the casts that run just before step `at`, one value at a time.
fn cast_before(mem: &mut Memory<'_>, casts: &[Cast], at: usize) -> Result<(), HostError> {
    for cast in casts.iter().filter(|c| c.at == at) {
        for n in 0..mem.batch {
            for p in 0..cast.pixels {
                for c in 0..cast.src.c {
                    let from = word_index(mem.program, mem.arena, cast.src, (n, p, c));
                    let to = word_index(mem.program, mem.arena, cast.dst, (n, p, c));
                    let read = mem.words.get(from).copied().filter(|w| *w != UNWRITTEN);
                    let (Some(bits), Some(slot)) = (read, mem.words.get_mut(to)) else {
                        return Err(HostError::Operands(format!(
                            "the cast before step {at} reads buffer {} before it is written",
                            cast.src.buf.0
                        )));
                    };
                    let value = f32::from_bits(bits);
                    let value = match cast.to {
                        Format::F16 => f16::from_f32(value).to_f32(),
                        Format::F32 => value,
                    };
                    mem.overflow |= !value.is_finite();
                    *slot = value.to_bits();
                }
            }
        }
    }
    Ok(())
}

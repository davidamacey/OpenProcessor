//! A model on a card at both precisions: the captured FP32 graphs of every batch size and, when the
//! caller asks for FP16, a second set lowered from the FP16 form of the program, sharing one arena and
//! the FP32 weights (card P2.3, shared by every family that runs on the tensor cores).
//!
//! The weights are the family's tensors laid out for the kernels, uploaded through the card's
//! [`WeightStore`] (a tensor two models share is resident once; the store keys a tensor by the digest of
//! the bytes it holds). The activations live in one arena allocation sized for the largest plan of
//! either precision; each batch size has its own plan and launches ([`Bound`]) and is captured as a CUDA
//! graph when the session loads ([`CapturedSession`]). A request at FP16 replays the FP16 graph of its
//! batch; a pass whose casts flagged a value FP16 cannot hold ends in [`CudaRunError::Fp16Overflow`] and
//! the batch is rerun in the FP32 graph ([`Outcome::fell_back`]), as the host runner does: a typed
//! result, never an answer computed from infinities. The kernel areas are checked before anything is
//! allocated, and a binary without them refuses ([`CudaRunError::AreaNotBuilt`]) instead of falling
//! back to the host path.

use std::sync::Arc;

use gpu_runtime::{CudaDevice, ModelId, PlanError, ResidentTensor, WeightError, WeightStore};

use super::{
    Bound, CapturedSession, CudaRunError, DeviceSource, Runner, TileChoice, launches_fp16,
};
use crate::kernels::NnRuntime;
use crate::net::fp16::{Fp16Error, Fp16Program, Precision};
use crate::net::half::{HalfError, Stored, for_program};
use crate::net::host::Arena;
use crate::net::session;
use crate::net::{Program, RowForm, Step};

/// Why a session could not be built or a run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PrecisionError {
    /// The weight store refused a tensor (budget, hash, card).
    #[error(transparent)]
    Store(#[from] WeightError),
    /// The memory plan overflowed.
    #[error(transparent)]
    Plan(#[from] PlanError),
    /// The program has no FP16 form.
    #[error(transparent)]
    Fp16(#[from] Fp16Error),
    /// A weight cannot be held in FP16 (named).
    #[error(transparent)]
    Half(#[from] HalfError),
    /// The device runner refused or failed.
    #[error(transparent)]
    Cuda(#[from] CudaRunError),
    /// The batch is empty, larger than the session was built for, or FP16 was asked of a session not
    /// built for it.
    #[error("{0}")]
    Batch(String),
}

/// What the run of a batch at a requested precision came to.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// The output buffer, `[batch][rows][c]`.
    pub rows: Vec<f32>,
    /// The precision the rows were computed in.
    pub precision: Precision,
    /// Whether an FP16 run overflowed and the batch was rerun in FP32 (then `precision` is FP32).
    pub fell_back: bool,
}

/// What an FP16 attempt came to.
pub enum Attempt<R> {
    /// It produced a result.
    Done(R),
    /// An activation overflowed FP16: nothing is returned from it.
    Overflow,
}

/// The control flow of a run at a requested precision, shared by the host and the device sessions: an
/// FP32 request runs FP32; an FP16 request tries FP16 and, when an activation overflowed, reruns the
/// same batch in FP32 and says so (`true`), so no answer is ever computed from infinities.
///
/// # Errors
///
/// Whatever `fp16` or `fp32` returns; an error is never a fallback.
pub fn at_precision<R, E>(
    requested: Precision,
    fp16: impl FnOnce() -> Result<Attempt<R>, E>,
    fp32: impl FnOnce() -> Result<R, E>,
) -> Result<(R, Precision, bool), E> {
    if requested == Precision::Fp16 {
        if let Attempt::Done(result) = fp16()? {
            return Ok((result, Precision::Fp16, false));
        }
        return Ok((fp32()?, Precision::Fp32, true));
    }
    Ok((fp32()?, Precision::Fp32, false))
}

/// What a session is built from: the program, the family's weights laid out for it and the sizes.
#[derive(Debug)]
pub struct Model<'a> {
    /// The FP32 program (its FP16 form is made here).
    pub program: &'a Program,
    /// The store label of each weight, in the program's order (the tensor's name).
    pub labels: Vec<&'a str>,
    /// The values of each weight, in the program's order.
    pub weights: Vec<Vec<f32>>,
}

/// A model resident on a card at FP32 and, when asked, FP16.
pub struct PrecisionSessions {
    fp32: CapturedSession,
    fp16: Option<CapturedSession>,
    arena_bytes: usize,
}

impl std::fmt::Debug for PrecisionSessions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrecisionSessions")
            .field("max_batch", &self.fp32.max_batch())
            .field("arena_bytes", &self.arena_bytes)
            .field("fp16", &self.fp16.is_some())
            .finish_non_exhaustive()
    }
}

type Resident = Vec<Arc<ResidentTensor<CudaDevice>>>;

impl PrecisionSessions {
    /// Loads `model` on `runtime`'s card for batches of up to `max_batch` images. With `fp16` the
    /// dense convolutions also run on the tensor cores with the tiles of `tiles` and their weights are
    /// uploaded as FP16.
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Cuda`] naming an area that is not built (or the card below compute
    /// capability 8.0 when `fp16`), before anything is allocated; [`PrecisionError::Fp16`] for a
    /// program with no FP16 form; [`PrecisionError::Half`] naming a weight FP16 cannot hold;
    /// [`PrecisionError::Store`] for a refused tensor; [`PrecisionError::Batch`] for
    /// `max_batch == 0`; [`PrecisionError::Cuda`] for a failed eager pass or capture of any size.
    pub fn load(
        runtime: &Arc<NnRuntime>,
        (store, owner): (&WeightStore<CudaDevice>, &ModelId),
        model: Model<'_>,
        (max_batch, fp16, tiles): (usize, bool, &dyn TileChoice),
    ) -> Result<Self, PrecisionError> {
        if max_batch == 0 {
            return Err(PrecisionError::Batch(
                "a session serves at least one image".into(),
            ));
        }
        let Model {
            program,
            labels,
            weights,
        } = model;
        let fp = fp16.then(|| Fp16Program::new(program)).transpose()?;
        let plans32 = (1..=max_batch)
            .map(|b| session::arena(program, b))
            .collect::<Result<Vec<_>, _>>()?;
        let plans16 = fp
            .as_ref()
            .map(|fp| {
                (1..=max_batch)
                    .map(|b| session::arena_fp16(fp, b))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        let arena_bytes = plans32
            .iter()
            .chain(plans16.iter().flatten())
            .map(|p| p.total_bytes)
            .max()
            .unwrap_or(0);
        let runner = runner_for(runtime, program)?;
        let arena = runner.alloc_arena(arena_bytes)?;
        let wide = upload_f32(store, owner, &labels, &weights)?;
        let fp16 = match (&fp, &plans16) {
            (Some(fp), Some(plans)) => {
                let runner = runner_for(runtime, program)?.with_convmma()?;
                let resident = upload_fp16((store, owner), (fp, &labels), (weights, &wide))?;
                let bounds = plans
                    .iter()
                    .enumerate()
                    .map(|(i, p)| bound16(&runner, (fp, p, i + 1), &arena, tiles))
                    .collect::<Result<Vec<_>, _>>()?;
                Some(capture(runner, bounds, program, (max_batch, resident))?)
            }
            _ => None,
        };
        let bounds = plans32
            .iter()
            .enumerate()
            .map(|(i, p)| Bound::new(&runner, program, p, i + 1, &arena))
            .collect::<Result<Vec<_>, _>>()?;
        let fp32 = capture(runner, bounds, program, (max_batch, wide))?;
        Ok(Self {
            fp32,
            fp16,
            arena_bytes: arena.bytes(),
        })
    }

    /// The largest batch the session was built for.
    #[must_use]
    pub fn max_batch(&self) -> usize {
        self.fp32.max_batch()
    }

    /// The bytes of the session's one arena allocation.
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        self.arena_bytes
    }

    /// Whether the session holds the FP16 graphs.
    #[must_use]
    pub fn has_fp16(&self) -> bool {
        self.fp16.is_some()
    }

    fn check(&self, precision: Precision, batch: usize) -> Result<(), PrecisionError> {
        if batch == 0 || batch > self.max_batch() {
            return Err(PrecisionError::Batch(format!(
                "a batch of {batch} on a session built for 1 to {}",
                self.max_batch()
            )));
        }
        if precision == Precision::Fp16 && self.fp16.is_none() {
            return Err(PrecisionError::Batch(
                "the session was not built for FP16".into(),
            ));
        }
        Ok(())
    }

    /// Runs `batch` images of planar `uint8` input at `precision`; an FP16 pass that overflowed is
    /// rerun in FP32 and says so.
    ///
    /// # Errors
    ///
    /// [`PrecisionError::Batch`] for an empty or too large batch or FP16 asked of a session not
    /// built for it; [`PrecisionError::Cuda`] for an input of the wrong size or a failed copy, replay
    /// or read.
    pub fn run_at(
        &mut self,
        precision: Precision,
        batch: usize,
        input: &[u8],
    ) -> Result<Outcome, PrecisionError> {
        self.check(precision, batch)?;
        let (fp16, fp32) = (&mut self.fp16, &mut self.fp32);
        let (rows, precision, fell_back) = at_precision(
            precision,
            || match fp16.as_mut().map(|s| s.run(batch, input)) {
                Some(Ok(rows)) => Ok(Attempt::Done(rows)),
                Some(Err(CudaRunError::Fp16Overflow)) | None => Ok(Attempt::Overflow),
                Some(Err(other)) => Err(PrecisionError::from(other)),
            },
            || Ok(fp32.run(batch, input)?),
        )?;
        Ok(Outcome {
            rows,
            precision,
            fell_back,
        })
    }

    /// [`Self::run_at`] with the `batch` images read from `parts` (planar `uint8`) on the card
    /// instead of from host memory.
    ///
    /// # Errors
    ///
    /// As [`Self::run_at`]; parts of another total size are [`PrecisionError::Cuda`].
    pub fn run_from_device_at(
        &mut self,
        precision: Precision,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Outcome, PrecisionError> {
        self.check(precision, batch)?;
        let (fp16, fp32) = (&mut self.fp16, &mut self.fp32);
        let (rows, precision, fell_back) = at_precision(
            precision,
            || match fp16.as_mut().map(|s| s.run_from_device(batch, parts)) {
                Some(Ok(rows)) => Ok(Attempt::Done(rows)),
                Some(Err(CudaRunError::Fp16Overflow)) | None => Ok(Attempt::Overflow),
                Some(Err(other)) => Err(PrecisionError::from(other)),
            },
            || Ok(fp32.run_from_device(batch, parts)?),
        )?;
        Ok(Outcome {
            rows,
            precision,
            fell_back,
        })
    }
}

fn bound16(
    runner: &Runner,
    (fp, plan, batch): (&Fp16Program, &Arena, usize),
    arena: &super::DeviceArena,
    tiles: &dyn TileChoice,
) -> Result<Bound, PrecisionError> {
    let launch = launches_fp16(fp, plan, batch, tiles).map_err(CudaRunError::from)?;
    Ok(Bound::from_plan(runner, launch, arena)?)
}

/// The FP32 weights, resident through the store (a tensor two models share is resident once).
fn upload_f32(
    store: &WeightStore<CudaDevice>,
    owner: &ModelId,
    labels: &[&str],
    host: &[Vec<f32>],
) -> Result<Resident, PrecisionError> {
    labels
        .iter()
        .zip(host)
        .map(|(label, values)| Ok(store.load_f32(owner, label, values)?))
        .collect()
}

/// The weights of the FP16 program: the FP16 ones converted and uploaded as FP16, the others the FP32
/// tensors already resident. A weight FP16 cannot hold is refused by name.
fn upload_fp16(
    (store, owner): (&WeightStore<CudaDevice>, &ModelId),
    (fp, labels): (&Fp16Program, &[&str]),
    (host, wide): (Vec<Vec<f32>>, &Resident),
) -> Result<Resident, PrecisionError> {
    let stored = for_program(fp, labels, host)?;
    labels
        .iter()
        .zip(stored)
        .zip(wide)
        .map(|((label, stored), kept)| match stored {
            Stored::F16(bits) => Ok(store.load_f16(owner, label, &bits)?),
            Stored::F32(_) => Ok(Arc::clone(kept)),
        })
        .collect()
}

/// Runs every size of `bounds` once, captures its graph and keeps the weights alive with it.
fn capture(
    runner: Runner,
    bounds: Vec<Bound>,
    program: &Program,
    (max_batch, resident): (usize, Resident),
) -> Result<CapturedSession, PrecisionError> {
    let input = runner.alloc_input(max_batch * program.input.bytes(1))?;
    let buffers: Vec<_> = resident.iter().map(|t| t.buffer()).collect();
    Ok(CapturedSession::capture(
        runner,
        bounds,
        input,
        (&buffers, Box::new(resident.clone())),
    )?)
}

/// A runner with the launchers the program's steps need: cuBLASLt for a linear layer, the `obb` area
/// for the oriented-box steps; the others stay unloaded, so a detector needs neither built.
fn runner_for(runtime: &Arc<NnRuntime>, program: &Program) -> Result<Runner, CudaRunError> {
    let linear = program
        .steps
        .iter()
        .any(|s| matches!(s, Step::Linear(_) | Step::MapLinear(_)));
    let oriented = program.steps.iter().any(|s| {
        matches!(s, Step::ObbDecode(_) | Step::ObbNms(_))
            || matches!(s, Step::Decode(d) if d.form == RowForm::Oriented)
    });
    let anchored = program
        .steps
        .iter()
        .any(|s| matches!(s, Step::AnchorDecode(_)));
    let mut runner = Runner::load(runtime)?;
    if anchored {
        runner = runner.with_anchor()?;
    }
    if linear {
        runner = runner.with_linear()?;
    }
    if oriented {
        runner = runner.with_obb()?;
    }
    Ok(runner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[derive(Debug, PartialEq)]
    struct Boom;

    #[test]
    fn an_fp16_pass_that_overflowed_is_rerun_in_fp32_and_says_so() {
        let reruns = Cell::new(0);
        let got = at_precision(
            Precision::Fp16,
            || Ok::<_, Boom>(Attempt::<u32>::Overflow),
            || {
                reruns.set(reruns.get() + 1);
                Ok(7)
            },
        );
        assert_eq!(got, Ok((7, Precision::Fp32, true)));
        assert_eq!(reruns.get(), 1);
    }

    #[test]
    fn an_fp16_pass_that_finished_is_not_rerun() {
        let got = at_precision(
            Precision::Fp16,
            || Ok::<_, Boom>(Attempt::Done(3)),
            || Err(Boom),
        );
        assert_eq!(got, Ok((3, Precision::Fp16, false)));
    }

    #[test]
    fn an_fp32_request_never_tries_fp16_and_an_error_is_not_a_fallback() {
        let got = at_precision(Precision::Fp32, || Err::<Attempt<u32>, _>(Boom), || Ok(5));
        assert_eq!(got, Ok((5, Precision::Fp32, false)));
        let failed = at_precision(Precision::Fp16, || Err::<Attempt<u32>, _>(Boom), || Ok(5));
        assert_eq!(failed, Err(Boom));
    }
}

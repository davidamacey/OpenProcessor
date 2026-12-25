//! CUDA graphs of the device runner: one graph per batch size, captured once when a session
//! loads and replayed by every run (card P2.3).
//!
//! A graph removes the per-launch cost of a model of many small kernels (CUDA C++ Programming
//! Guide, "CUDA Graphs"). Stream capture records the launches of one eager pass; the replays
//! reuse the kernel arguments of that pass, so everything a pass touches (arena, input, weights)
//! must stay at its captured address for as long as the graph exists. [`CapturedSession`] owns all
//! of it, declares the graphs first (fields drop in order) and waits for the stream in `Drop`.
//!
//! cudakit's [`Gpu::capture_nonempty`](cudakit::Gpu::capture_nonempty), reached through
//! [`gpu_runtime::gated::capture_nonempty`] so no synchronize of the context overlaps it, is the one call that can
//! be made wrong: it is `unsafe` for exactly the buffer contract above, which this module keeps by
//! ownership. cuBLASLt plans cannot be prepared during a capture (`Error::Capturing`), so a size
//! whose plan has a linear step runs once eagerly first and fills the plan cache. A size of a
//! program with none runs eagerly only when it launches a kernel no earlier size did ([`EagerRule`]).
//!
//! Docs read: cudakit 0.3.0 `Gpu::capture` (safety contract), `Graph::launch`; CUDA C++
//! Programming Guide 13.5, "CUDA Graphs", stream capture, and "Lazy Loading". Pattern of sam3rs `src/cuda/gpu.rs` and of
//! `gpu_runtime::graphs::CapturedGraph`, which needs `&mut Gpu` and so cannot take a shared
//! runtime.

mod device_input;
mod eager;
mod launch;
mod timing;

use std::any::Any;
use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cudakit::Graph;
use cudakit::cudarc::driver::{CudaSlice, CudaStream};
use gpu_runtime::gated;

use super::run::{
    Bound, CompactRead, CudaRunError, DeviceInput, Read, Readback, RowsRead, RowsReadSpec, Runner,
};
use super::views::{Alias, alias_buffers};

pub use eager::EagerRule;
use launch::Blocks;
pub use launch::Launched;

/// One value per batch size of a run of sizes (`1..=max`, or one size alone), made in size order
/// exactly once.
#[derive(Debug)]
pub struct PerBatch<G> {
    first: usize,
    items: Vec<G>,
}

/// A batch size the session was not built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a batch of {batch} on a session built for {min} to {max}")]
pub struct BatchOutOfRange {
    /// The batch asked for.
    pub batch: usize,
    /// The smallest the session holds.
    pub min: usize,
    /// The largest the session holds.
    pub max: usize,
}

impl<G> PerBatch<G> {
    /// Calls `make(1)`, `make(2)`, ... `make(max)` once each.
    ///
    /// # Errors
    ///
    /// The first error of `make`.
    pub fn capture<E>(max: usize, make: impl FnMut(usize) -> Result<G, E>) -> Result<Self, E> {
        Self::capture_sizes(1..=max, make)
    }

    /// Calls `make` once for each size of `sizes`, in order: `1..=max`, or `b..=b` for a session
    /// of the one size `b`.
    ///
    /// # Errors
    ///
    /// The first error of `make`.
    pub fn capture_sizes<E>(
        sizes: RangeInclusive<usize>,
        mut make: impl FnMut(usize) -> Result<G, E>,
    ) -> Result<Self, E> {
        let first = *sizes.start();
        let items = sizes.map(&mut make).collect::<Result<Vec<_>, E>>()?;
        Ok(Self { first, items })
    }

    /// The sizes held, smallest first.
    #[must_use]
    pub fn sizes(&self) -> RangeInclusive<usize> {
        self.first..=self.max()
    }

    /// The largest batch held.
    #[must_use]
    pub fn max(&self) -> usize {
        self.first + self.items.len() - 1
    }

    fn out_of_range(&self, batch: usize) -> BatchOutOfRange {
        BatchOutOfRange {
            batch,
            min: self.first,
            max: self.max(),
        }
    }

    /// The value of `batch`.
    ///
    /// # Errors
    ///
    /// [`BatchOutOfRange`] for a size the run does not hold.
    pub fn get(&self, batch: usize) -> Result<&G, BatchOutOfRange> {
        batch
            .checked_sub(self.first)
            .and_then(|i| self.items.get(i))
            .ok_or_else(|| self.out_of_range(batch))
    }

    /// The value of `batch`, mutably.
    ///
    /// # Errors
    ///
    /// As [`Self::get`].
    pub fn get_mut(&mut self, batch: usize) -> Result<&mut G, BatchOutOfRange> {
        let missing = self.out_of_range(batch);
        batch
            .checked_sub(self.first)
            .and_then(|i| self.items.get_mut(i))
            .ok_or(missing)
    }
}

/// Graphs captured by the [`CapturedSession`]s of this process, ever. They capture only while they
/// load, so this stays put while they serve: a test that reads it before and after traffic sees any
/// capture made during traffic. A [`TrunkSession`](super::TrunkSession)'s captures, some of them made
/// while it serves, are not counted here.
static GRAPHS_CAPTURED: AtomicU64 = AtomicU64::new(0);

/// How many graphs [`CapturedSession::capture`] has made in this process so far; a
/// [`TrunkSession`](super::TrunkSession)'s are not counted.
#[must_use]
pub fn graphs_captured() -> u64 {
    GRAPHS_CAPTURED.load(Ordering::Relaxed)
}

/// What loading a [`CapturedSession`] did: how many eager passes it ran and how many graphs it
/// captured. It captures every graph then and none later, so a traffic run changes neither figure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadCounts {
    /// Eager passes run before a capture: one per batch size whose plan needs one ([`EagerRule`]).
    pub eager_passes: usize,
    /// Graphs captured (one per batch size).
    pub graphs: usize,
}

/// How a session copies a pass's answer back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReadMode {
    /// Through the session's pinned block, sized for the largest answer the session can give, with
    /// the FP16 overflow words in the same copy (every FP16 session, and the FP32 ones whose
    /// answers are small).
    #[default]
    Pinned,
    /// By a pageable copy of the whole answer, as the eager FP32 runner reads, and no overflow
    /// words: for an FP32 session whose answer is large (the OCR recogniser's probabilities, 18,712
    /// classes per time step) and which a host mostly reads through [`Bound::read_best`], so a
    /// pinned block of that size per shape would be held for nothing.
    Pageable,
}

/// A session whose forward pass of every batch size is a captured graph.
pub struct CapturedSession {
    // Field order is drop order: the graphs go before the buffers they replay on, the runner
    // (and with it the device) last.
    graphs: PerBatch<(Graph, Bound)>,
    input: DeviceInput,
    blocks: Blocks,
    rows: Option<RowsRead>,
    // The session's own aliases of the weight buffers, before the owners that keep them alive.
    _aliases: Vec<Alias<u8>>,
    _weights: Box<dyn Any + Send>,
    runner: Runner,
    counts: LoadCounts,
    read: ReadMode,
}

impl std::fmt::Debug for CapturedSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CapturedSession")
            .field("max_batch", &self.graphs.max())
            .finish_non_exhaustive()
    }
}

impl CapturedSession {
    /// Captures the pass of every size of `bounds` (index `batch - 1`), running a size once eagerly
    /// first when [`EagerRule::needs_eager`] says so.
    ///
    /// `readback` is the session's first pinned block, large enough for the largest read of `bounds`
    /// when `read` is [`ReadMode::Pinned`]; a [`ReadMode::Pageable`] session never reads through it.
    /// A second block of the same size is taken when a batch is launched while the first is held
    /// ([`Self::launch_from_device`]).
    ///
    /// `keep` holds whatever owns `weights` (the weight store's tensors), kept alive for the
    /// graphs' life. The session replays on aliases of `weights` made on the runner's stream, so a
    /// capture on a context of its own never waits for an event of the store's context.
    ///
    /// # Errors
    ///
    /// [`CudaRunError`] from the eager pass or the capture (including an empty capture).
    #[expect(
        unsafe_code,
        reason = "stream capture is cudakit's unsafe call; the buffer contract is kept by ownership"
    )]
    pub fn capture(
        runner: Runner,
        bounds: Vec<Bound>,
        mut input: DeviceInput,
        weights: (&[&CudaSlice<u8>], Box<dyn Any + Send>),
        (readback, read): (Readback, ReadMode),
    ) -> Result<Self, CudaRunError> {
        let (buffers, keep) = weights;
        let aliases = alias_buffers(runner.stream(), buffers);
        // The stream is idle before the first capture, whatever the store's uploads were.
        runner.stream().synchronize()?;
        let views: Vec<&CudaSlice<u8>> = aliases.iter().map(Alias::slice).collect();
        if let Some(need) = bounds
            .iter()
            .map(Bound::read_bytes)
            .max()
            .filter(|n| read == ReadMode::Pinned && *n > readback.bytes())
        {
            return Err(CudaRunError::Operands(format!(
                "a pinned block of {} bytes for reads of {need}",
                readback.bytes()
            )));
        }
        let mut bounds = bounds.into_iter();
        let mut rule = EagerRule::default();
        let mut counts = LoadCounts {
            eager_passes: 0,
            graphs: 0,
        };
        let graphs = PerBatch::capture(bounds.len(), |_| {
            let mut bound = bounds
                .next()
                .ok_or_else(|| CudaRunError::Operands("fewer bound sizes than batches".into()))?;
            // The input length of this size, as a real upload sets it.
            runner.upload_input(&vec![0u8; bound.plan().input_bytes], &mut input)?;
            if rule.needs_eager(bound.plan()) {
                bound.run(&runner, &input, &views)?;
                runner.stream().synchronize()?;
                counts.eager_passes += 1;
            }
            // SAFETY: cudakit's contract is (1) buffers stay allocated at their captured
            // addresses for every replay, (2) no other thread uses the stream during the capture,
            // (3) a queued replay finishes before the buffers go. (1): the arena is shared by the
            // `Bound` stored beside the graph, the input, the aliases and the weights' owner are
            // fields of the session, none is ever replaced. (2): the session is built on one
            // thread, the runner's stream is its own (one runtime per session). (3): `Drop`
            // synchronizes the stream, and the graphs drop before the buffers (field order).
            let graph = unsafe {
                gated::capture_nonempty::<CudaRunError>(runner.runtime().gpu(), || {
                    bound.run(&runner, &input, &views)
                })
            }?;
            counts.graphs += 1;
            GRAPHS_CAPTURED.fetch_add(1, Ordering::Relaxed);
            Ok::<_, CudaRunError>((graph, bound))
        })?;
        drop(views);
        let blocks = Blocks::new(readback, runner.stream())?;
        Ok(Self {
            graphs,
            input,
            blocks,
            rows: None,
            _aliases: aliases,
            _weights: keep,
            runner,
            counts,
            read,
        })
    }

    /// The largest batch the session was captured for.
    #[must_use]
    pub fn max_batch(&self) -> usize {
        self.graphs.max()
    }

    /// What loading did (see [`LoadCounts`]).
    #[must_use]
    pub fn load_counts(&self) -> LoadCounts {
        self.counts
    }

    /// Uploads `input` (`batch` images of the program's input), replays the graph of `batch` and
    /// returns the output rows and the images whose FP16 pass overflowed.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a batch the session was not built for or an input of the
    /// wrong size; the driver's error for a failed copy, replay or read.
    pub fn run(&mut self, batch: usize, input: &[u8]) -> Result<Read, CudaRunError> {
        let expected = self.input_bytes(batch)?;
        if input.len() != expected {
            return Err(CudaRunError::Operands(format!(
                "{} input bytes for a batch of {batch}, {expected} expected",
                input.len(),
            )));
        }
        self.runner.upload_input(input, &mut self.input)?;
        self.replay(batch)
    }

    /// Makes the compact read of `spec` available ([`Self::run_compact`]): its device buffers are
    /// sized for the session's largest batch, and its reads go through the session's pinned block.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a spec [`RowsRead::new`] refuses or a pinned block smaller
    /// than a compact read; the driver's error for a failed allocation.
    pub fn with_rows_read(&mut self, spec: RowsReadSpec) -> Result<(), CudaRunError> {
        if self.read == ReadMode::Pageable {
            return Err(CudaRunError::Operands(
                "a compact read needs the pinned block a pageable session does not hold".into(),
            ));
        }
        let rows = RowsRead::new(&self.runner, spec, self.graphs.max())?;
        let need = self
            .graphs
            .items
            .iter()
            .map(|(_, bound)| bound.compact_bytes(&rows))
            .max()
            .unwrap_or(0);
        if need > self.blocks.bytes() {
            return Err(CudaRunError::Operands(format!(
                "a pinned block of {} bytes for compact reads of {need}",
                self.blocks.bytes()
            )));
        }
        self.rows = Some(rows);
        Ok(())
    }

    /// Whether [`Self::with_rows_read`] was called.
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_rows_read(&self) -> bool {
        self.rows.is_some()
    }

    /// [`Self::run`] reading the rows the compact read gathers instead of every row.
    ///
    /// # Errors
    ///
    /// As [`Self::run`]; [`CudaRunError::Operands`] when [`Self::with_rows_read`] was not called.
    pub fn run_compact(&mut self, batch: usize, input: &[u8]) -> Result<CompactRead, CudaRunError> {
        let expected = self.input_bytes(batch)?;
        if input.len() != expected {
            return Err(CudaRunError::Operands(format!(
                "{} input bytes for a batch of {batch}, {expected} expected",
                input.len(),
            )));
        }
        self.runner.upload_input(input, &mut self.input)?;
        self.replay_compact(batch)
    }

    /// Replays the graph of `batch` on the input already in the session and reads the compact
    /// answer.
    fn replay_compact(&mut self, batch: usize) -> Result<CompactRead, CudaRunError> {
        let rows = self.rows.as_mut().ok_or_else(|| {
            CudaRunError::Operands("a compact read asked of a session built without one".into())
        })?;
        let (graph, bound) = self
            .graphs
            .get(batch)
            .map_err(|e| CudaRunError::Operands(e.to_string()))?;
        graph.launch()?;
        bound.read_compact(&self.runner, self.blocks.idle(self.runner.stream())?, rows)
    }

    /// The bytes of the input of `batch` images.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a batch the session was not built for.
    pub fn input_bytes(&self, batch: usize) -> Result<usize, CudaRunError> {
        Ok(self.entry(batch)?.1.plan().input_bytes)
    }

    /// The output values of `batch` images (`[batch][rows][c]`).
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a batch the session was not built for.
    pub fn output_len(&self, batch: usize) -> Result<usize, CudaRunError> {
        Ok(self.entry(batch)?.1.plan().output.len)
    }

    fn entry(&self, batch: usize) -> Result<&(Graph, Bound), CudaRunError> {
        self.graphs
            .get(batch)
            .map_err(|e| CudaRunError::Operands(e.to_string()))
    }

    /// Replays the graph of `batch` on the input already in the session and reads the answer.
    fn replay(&mut self, batch: usize) -> Result<Read, CudaRunError> {
        let (graph, bound) = self
            .graphs
            .get(batch)
            .map_err(|e| CudaRunError::Operands(e.to_string()))?;
        graph.launch()?;
        match self.read {
            ReadMode::Pinned => bound.read(&self.runner, self.blocks.idle(self.runner.stream())?),
            ReadMode::Pageable => Ok(Read {
                rows: bound.read_output(&self.runner)?,
                flagged: Vec::new(),
            }),
        }
    }

    /// Replays the graph of `batch` on the input already in the session ([`Self::stage`] or
    /// [`Self::stage_from_device`]) and returns what `read` copies back from the pass: the read of
    /// a caller that wants less than the rows (each row's best class, [`Bound::read_best`]).
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a batch the session was not built for; the driver's error for
    /// a failed replay, and whatever `read` returns.
    pub fn replay_with<T>(
        &self,
        batch: usize,
        read: impl FnOnce(&Bound, &Runner) -> Result<T, CudaRunError>,
    ) -> Result<T, CudaRunError> {
        let (graph, bound) = self.entry(batch)?;
        graph.launch()?;
        read(bound, &self.runner)
    }

    /// Uploads `input` as the session's input without running it.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] when it does not fit; the driver's error for a failed copy.
    pub fn stage(&mut self, input: &[u8]) -> Result<(), CudaRunError> {
        self.runner.upload_input(input, &mut self.input)
    }

    /// The runner the session launches on.
    #[must_use]
    pub fn runner(&self) -> &Runner {
        &self.runner
    }

    /// The stream every replay is queued on.
    #[must_use]
    pub fn stream(&self) -> &Arc<CudaStream> {
        self.runner.stream()
    }
}

impl Drop for CapturedSession {
    fn drop(&mut self) {
        // A queued replay would write buffers freed next. A failure here leaves nothing to do.
        let _ = self.runner.stream().synchronize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, thiserror::Error)]
    #[error("boom")]
    struct Boom;

    #[test]
    fn every_size_is_captured_once_in_order_and_replays_capture_nothing() {
        let mut captured = Vec::new();
        let per = PerBatch::capture(4, |b| {
            captured.push(b);
            Ok::<_, Boom>(b * 10)
        })
        .unwrap();
        assert_eq!(captured, [1, 2, 3, 4]);
        // A hundred replays look the graph up; none captures.
        for _ in 0..100 {
            for b in 1..=4 {
                assert_eq!(*per.get(b).unwrap(), b * 10);
            }
        }
        assert_eq!(captured.len(), 4);
        assert_eq!(per.max(), 4);
    }

    #[test]
    fn a_size_outside_the_range_is_refused_not_captured_late() {
        let per = PerBatch::capture(2, Ok::<usize, Boom>).unwrap();
        let out = |batch| {
            Err(BatchOutOfRange {
                batch,
                min: 1,
                max: 2,
            })
        };
        assert_eq!(per.get(0), out(0));
        assert_eq!(per.get(3), out(3));
    }

    #[test]
    fn a_run_of_one_size_holds_that_size_alone() {
        let mut captured = Vec::new();
        let per = PerBatch::capture_sizes(6..=6, |b| {
            captured.push(b);
            Ok::<_, Boom>(b * 10)
        })
        .unwrap();
        assert_eq!(captured, [6]);
        assert_eq!(*per.get(6).unwrap(), 60);
        assert_eq!(per.sizes(), 6..=6);
        for batch in [1, 5, 7] {
            let refused = per.get(batch).unwrap_err();
            assert_eq!(
                refused,
                BatchOutOfRange {
                    batch,
                    min: 6,
                    max: 6
                }
            );
            assert_eq!(
                refused.to_string(),
                format!("a batch of {batch} on a session built for 6 to 6")
            );
        }
    }

    #[test]
    fn a_failed_capture_stops_the_load() {
        let mut calls = 0;
        let result = PerBatch::capture(5, |b| {
            calls += 1;
            if b == 3 { Err(Boom) } else { Ok(b) }
        });
        assert_eq!(result.unwrap_err(), Boom);
        assert_eq!(calls, 3);
    }
}

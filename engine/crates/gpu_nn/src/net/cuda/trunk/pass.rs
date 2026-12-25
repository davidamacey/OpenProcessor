//! One pass of a trunk session's context, and when its graph is captured.
//!
//! A pass is `[trunk enqueue] + [non-finite guard] + [tail launches]`. `TensorRT` 11.5 ("Inference
//! with CUDA Graphs") asks for one enqueue outside a capture after a context's shape is set, before
//! the enqueue that is captured. A context captured at load ([`Deferred::capture_now`]) runs that
//! pass over whatever its input holds and throws its answer away. A context made for one call
//! ([`Deferred::run`]) makes the call's own pass that first enqueue: a shape asked once costs one
//! pass and no graph, and the graph is captured when the shape is asked again.

use cudakit::Graph;
use cudakit::cudarc::driver::CudaSlice;
use gpu_runtime::gated;

use super::session::{TrunkSessionError, raw_stream};
use super::{ContextKey, Trunk};
use crate::net::cuda::run::{Bound, CudaRunError, DeviceArena, DeviceInput, Runner};
use crate::net::cuda::views::Alias;

/// What a context can do with its pass on the card.
pub(super) trait ContextPass {
    /// A captured pass.
    type Graph;
    /// Why the card refused.
    type Error;

    /// Queues the pass itself.
    fn eager(&mut self) -> Result<(), Self::Error>;

    /// Captures the pass; nothing of it runs.
    fn capture(&mut self) -> Result<Self::Graph, Self::Error>;

    /// Queues a captured pass.
    fn replay(&mut self, graph: &Self::Graph) -> Result<(), Self::Error>;
}

/// The graph of a context, captured once the context has run a pass outside a capture.
pub(super) struct Deferred<G> {
    ran: bool,
    graph: Option<G>,
}

impl<G> Default for Deferred<G> {
    fn default() -> Self {
        Self {
            ran: false,
            graph: None,
        }
    }
}

impl<G> Deferred<G> {
    /// Runs the pass once for nothing and captures it: the context replays from its first use on.
    pub(super) fn capture_now<P: ContextPass<Graph = G>>(
        &mut self,
        pass: &mut P,
    ) -> Result<(), P::Error> {
        pass.eager()?;
        self.ran = true;
        self.graph = Some(pass.capture()?);
        Ok(())
    }

    /// Queues the pass of one use: the pass itself on the first, a replay on every later one, its
    /// graph captured by the second. A use that failed counts for nothing: the next one does what it
    /// should have done.
    pub(super) fn run<P: ContextPass<Graph = G>>(&mut self, pass: &mut P) -> Result<(), P::Error> {
        if let Some(graph) = &self.graph {
            return pass.replay(graph);
        }
        if !self.ran {
            pass.eager()?;
            self.ran = true;
            return Ok(());
        }
        let graph = self.graph.insert(pass.capture()?);
        pass.replay(graph)
    }
}

/// The per-image non-finite flags and the launch that sets them.
pub(super) struct Guard {
    pub(super) flags: CudaSlice<u32>,
}

/// Everything one pass of a context queues on the session's stream.
pub(super) struct Pass<'a> {
    pub(super) runner: &'a Runner,
    pub(super) arena: &'a DeviceArena,
    /// The tail's own input: a tail of maps reads none.
    pub(super) empty: &'a DeviceInput,
    pub(super) weights: &'a [Alias<u8>],
    pub(super) key: ContextKey,
    /// Each trunk output's place in the arena and its floats per image.
    pub(super) outputs: &'a [(u64, usize)],
    pub(super) trunk: &'a mut dyn Trunk,
    pub(super) bound: &'a mut Bound,
    pub(super) guard: Option<&'a mut Guard>,
}

impl Pass<'_> {
    /// Queues the pass on the session's stream: zero the flags, the engine's trunk, the guard
    /// over every output, the tail.
    fn queue(&mut self, capturing: bool) -> Result<(), TrunkSessionError> {
        let stream = self.runner.stream();
        if let Some(g) = self.guard.as_deref_mut() {
            stream
                .memset_zeros(&mut g.flags)
                .map_err(CudaRunError::from)?;
        }
        let raw = raw_stream(stream)?;
        if let Err(error) = self.trunk.enqueue(self.key, raw) {
            // The slot-release rule: nothing queued on the stream may outlive the failed call. Not
            // inside a capture, where nothing runs and a synchronise would only break it.
            if !capturing {
                let _ = stream.synchronize();
            }
            return Err(error.into());
        }
        if let Some(g) = self.guard.as_deref_mut() {
            let batch = self.key.batch;
            let mut flags = g.flags.slice_mut(..batch);
            for &(at, per_image) in self.outputs {
                let view = self.arena.f32_view(at, batch * per_image).ok_or_else(|| {
                    TrunkSessionError::Operands(format!(
                        "{} floats at byte {at} are outside the arena of {} bytes",
                        batch * per_image,
                        self.arena.bytes()
                    ))
                })?;
                self.runner
                    .norm()
                    .finite_flags(stream, &view, per_image, &mut flags)
                    .map_err(CudaRunError::from)?;
            }
        }
        let weights: Vec<&CudaSlice<u8>> = self.weights.iter().map(Alias::slice).collect();
        self.bound.run(self.runner, self.empty, &weights)?;
        Ok(())
    }
}

impl ContextPass for Pass<'_> {
    type Graph = Graph;
    type Error = TrunkSessionError;

    /// The pass the engine's documentation asks for before a capture; it also loads the kernels.
    fn eager(&mut self) -> Result<(), TrunkSessionError> {
        self.queue(false)
    }

    #[expect(
        unsafe_code,
        reason = "stream capture is cudakit's unsafe call; the buffer contract is kept by ownership"
    )]
    fn capture(&mut self) -> Result<Graph, TrunkSessionError> {
        let runner = self.runner;
        // The stream is idle before a capture: a copy of the call's input may be queued on it.
        runner.stream().synchronize().map_err(CudaRunError::from)?;
        // SAFETY: the contract is `Gpu::capture`'s (cudakit 0.3.0). What it asks, and who keeps it:
        // (1) Everything a node of the graph names stays allocated and in place while the graph can
        // be launched. That is the arena, the input buffers, the guard's flags, the weights, the
        // tail's cast flags (`bound`), the trunk's contexts and engine, and the runner's suppression
        // words and kernel modules. The session owns them all or holds their owner, replaces none of
        // them after `load_in`, and declares them after its graphs. The read-back block and the
        // best-class buffers may be replaced: they are read after the pass and are not in the graph.
        // (2) The stream is idle (synchronised above) and no other thread queues on it. It is the
        // runtime's own stream, a runtime serves the sessions of one engine, and those run one after
        // another on that model's thread.
        // (3) A replay records no cudarc events. The buffers the pass writes are used on this stream
        // alone, which orders their next use after the replay; the weights are only read.
        // (4) The trunk leaves a context as it was captured: it is bound in `load_in` only, and a
        // trunk gives it up to be bound again only when it is dropped, after the graphs.
        // (5) The engine queues on this stream alone. `Trunk` asks that of the implementation (no
        // auxiliary streams); nothing here checks it.
        // (6) `TrunkSession::drop` synchronises the stream before any field goes, so no replay is
        // queued when the graphs drop, nor when the buffers after them do.
        // A capture that fails or panics is ended by `gated::capture_nonempty`, and no graph is kept.
        unsafe {
            gated::capture_nonempty::<TrunkSessionError>(runner.runtime().gpu(), || {
                self.queue(true)
            })
        }
    }

    fn replay(&mut self, graph: &Graph) -> Result<(), TrunkSessionError> {
        Ok(graph.launch()?)
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;

    /// How a capture ends that breaks after its enqueue.
    #[derive(Debug, Clone, Copy)]
    enum Break {
        Error,
        Panic,
    }

    /// A card that counts what one context asks of it. Its graph is the number of enqueues made
    /// before the capture's own; `refuse` fails the next request, `breaks` the next capture once its
    /// enqueue is made.
    #[derive(Default)]
    struct Card {
        enqueues: usize,
        captures: usize,
        replays: usize,
        refuse: bool,
        breaks: Option<Break>,
    }

    impl Card {
        fn asked(&mut self) -> Result<(), &'static str> {
            if std::mem::take(&mut self.refuse) {
                return Err("refused");
            }
            Ok(())
        }

        fn counts(&self) -> (usize, usize, usize) {
            (self.enqueues, self.captures, self.replays)
        }
    }

    impl ContextPass for Card {
        type Graph = usize;
        type Error = &'static str;

        fn eager(&mut self) -> Result<(), &'static str> {
            self.asked()?;
            self.enqueues += 1;
            Ok(())
        }

        fn capture(&mut self) -> Result<usize, &'static str> {
            self.asked()?;
            let before = self.enqueues;
            self.enqueues += 1;
            match self.breaks.take() {
                Some(Break::Error) => return Err("broken"),
                Some(Break::Panic) => panic!("broken"),
                None => {}
            }
            self.captures += 1;
            Ok(before)
        }

        fn replay(&mut self, graph: &usize) -> Result<(), &'static str> {
            assert!(*graph > 0, "captured with no enqueue outside a capture");
            self.asked()?;
            self.replays += 1;
            Ok(())
        }
    }

    #[test]
    fn a_shape_asked_once_is_one_pass_and_its_second_use_captures_it() {
        let (mut card, mut graph) = (Card::default(), Deferred::default());
        // (enqueues, captures, replays) after each use
        for want in [(1, 0, 0), (2, 1, 1), (2, 1, 2), (2, 1, 3)] {
            graph.run(&mut card).expect("a use");
            assert_eq!(card.counts(), want);
        }
    }

    #[test]
    fn a_context_captured_at_load_only_replays() {
        let (mut card, mut graph) = (Card::default(), Deferred::default());
        graph.capture_now(&mut card).expect("captured");
        assert_eq!(card.counts(), (2, 1, 0));
        graph.run(&mut card).expect("a use");
        assert_eq!(card.counts(), (2, 1, 1));
    }

    #[test]
    fn a_failed_use_leaves_the_next_one_its_step() {
        let (mut card, mut graph) = (Card::default(), Deferred::default());
        card.refuse = true;
        assert!(graph.run(&mut card).is_err(), "the first pass failed");
        graph.run(&mut card).expect("the first pass again");
        assert_eq!(card.counts(), (1, 0, 0));
        card.refuse = true;
        assert!(graph.run(&mut card).is_err(), "the capture failed");
        assert_eq!(card.counts(), (1, 0, 0));
        graph.run(&mut card).expect("the capture again");
        assert_eq!(card.counts(), (2, 1, 1));
    }

    #[test]
    fn a_capture_broken_after_its_enqueue_keeps_no_graph_and_the_next_use_captures() {
        for breaks in [Break::Error, Break::Panic] {
            let (mut card, mut graph) = (Card::default(), Deferred::default());
            graph.run(&mut card).expect("the first pass");
            card.breaks = Some(breaks);
            let broken = catch_unwind(AssertUnwindSafe(|| graph.run(&mut card)));
            assert!(!matches!(broken, Ok(Ok(()))), "{breaks:?}: the use failed");
            assert_eq!(card.counts(), (2, 0, 0), "{breaks:?}: nothing was replayed");
            // captured again, with no second pass outside a capture, then only replayed
            for want in [(3, 1, 1), (3, 1, 2)] {
                graph.run(&mut card).expect("a use after the broken one");
                assert_eq!(card.counts(), want, "{breaks:?}");
            }
        }
    }
}

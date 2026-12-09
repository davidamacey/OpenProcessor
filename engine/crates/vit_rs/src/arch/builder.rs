//! The accumulator of a lowering: buffers, weights and steps, in launch order. Shared by the
//! families of this crate; `S` is a family's own description of where a weight comes from.

use gpu_nn::net::{BufferDesc, BufferId, Program, ProgramInput, Step, View, WeightDesc, WeightId};

/// One weight of the program: its source and its element count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightPlan<S> {
    /// Where it comes from.
    pub source: S,
    /// Elements, which the program declares for validation.
    pub len: usize,
}

/// Buffers, weights and steps of a program under construction.
#[derive(Debug)]
pub struct Builder<S> {
    buffers: Vec<BufferDesc>,
    descs: Vec<WeightDesc>,
    weights: Vec<WeightPlan<S>>,
    steps: Vec<Step>,
}

impl<S> Builder<S> {
    /// An empty program.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffers: Vec::new(),
            descs: Vec::new(),
            weights: Vec::new(),
            steps: Vec::new(),
        }
    }

    /// A buffer of `rows` tokens of `c` channels, as a whole view.
    pub fn buffer(&mut self, rows: usize, c: usize) -> View {
        self.buffers.push(BufferDesc { rows, c });
        View {
            buf: BufferId(u32::try_from(self.buffers.len() - 1).unwrap_or(u32::MAX)),
            c_off: 0,
            c,
            row_off: 0,
        }
    }

    /// A weight of `len` elements from `source`.
    pub fn weight(&mut self, source: S, len: usize) -> WeightId {
        self.weights.push(WeightPlan { source, len });
        self.descs.push(WeightDesc { len });
        WeightId(u32::try_from(self.weights.len() - 1).unwrap_or(u32::MAX))
    }

    /// Queues a step.
    pub fn push(&mut self, step: Step) {
        self.steps.push(step);
    }

    /// The steps queued so far.
    #[must_use]
    pub fn steps_len(&self) -> usize {
        self.steps.len()
    }

    /// Drops every step after the first `len`: a program that stops at an earlier stage.
    pub fn truncate_steps(&mut self, len: usize) {
        self.steps.truncate(len);
    }

    /// The program fed `input` that answers `output`, and its weights.
    #[must_use]
    pub fn finish(self, input: ProgramInput, output: BufferId) -> (Program, Vec<WeightPlan<S>>) {
        (
            Program {
                buffers: self.buffers,
                weights: self.descs,
                steps: self.steps,
                input,
                output,
            },
            self.weights,
        )
    }
}

impl<S> Default for Builder<S> {
    fn default() -> Self {
        Self::new()
    }
}

/// The channels `c_off..c_off + c` of `view` (added to the view's own offset).
#[must_use]
pub fn channels(view: View, c_off: usize, c: usize) -> View {
    View {
        c_off: view.c_off + c_off,
        c,
        ..view
    }
}

//! The tail of a lowered YOLO program: everything after the network trunk (plan 09 section 3.2).
//!
//! A `TensorRT` engine runs the trunk (the convolutions and attention) and writes the head's maps;
//! these steps run on `gpu_nn`'s own kernels, the same ones the `rust` executor runs, so decode,
//! top-k and suppression are bit-identical in both executors given the same maps. The cut is the
//! first step of a head: a decode, a suppression, a distribution-focal decode, a pool or softmax of
//! a classification head, or one of the extras (keypoints, mask rows) that read them. Every step
//! from there on must itself be a head step or the classifier's linear layer; a convolution after
//! the cut is refused, so no network compute is ever run twice or skipped.
//!
//! The tail keeps the buffer and weight ids of the program it was cut from (nothing is
//! renumbered): the buffers both halves touch are the maps the trunk fills
//! ([`ProgramInput::Maps`]); the buffers no tail step touches (the trunk's activations) and the
//! weights no tail step reads are declared empty, so the tail's plan and operands hold only what it
//! runs.

use gpu_nn::net::{
    BufferDesc, BufferId, Maps, Program, ProgramError, ProgramInput, Step, TooManyMaps, WeightDesc,
    WeightId,
};

/// What [`lower_tail`] cannot cut.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TailError {
    /// The program has no head step: nothing to cut at.
    #[error("the program has no head step to cut at")]
    NoTail,
    /// A step after the cut is network compute.
    #[error("step {step} ({kind}) is network compute after the head began at step {cut}")]
    NetworkAfterCut {
        /// The step's index.
        step: usize,
        /// Its kind.
        kind: &'static str,
        /// The first head step.
        cut: usize,
    },
    /// The head reads no buffer the trunk writes.
    #[error("the head reads no buffer the trunk writes")]
    NoMaps,
    /// The head reads more trunk buffers than a program can be fed.
    #[error(transparent)]
    TooManyMaps(#[from] TooManyMaps),
    /// The tail is not a valid program.
    #[error(transparent)]
    Program(#[from] ProgramError),
}

/// A program cut into its trunk and its tail.
#[derive(Debug, Clone, PartialEq)]
pub struct Tail {
    /// The index of the first tail step: the trunk is `steps[..cut]` of the full program.
    pub cut: usize,
    /// The buffers the trunk fills and the tail reads, in ascending id order: the order of the
    /// engine's outputs.
    pub maps: Vec<BufferId>,
    /// The tail program, fed [`ProgramInput::Maps`].
    pub program: Program,
    used: Vec<WeightId>,
}

impl Tail {
    /// The weights of the tail from the full program's list: the ones a tail step reads, the others
    /// empty (the tail's [`Program::weights`] declare them so).
    #[must_use]
    pub fn weights(&self, full: &[Vec<f32>]) -> Vec<Vec<f32>> {
        full.iter()
            .enumerate()
            .map(|(i, w)| {
                if self.used.iter().any(|u| u.0 as usize == i) {
                    w.clone()
                } else {
                    Vec::new()
                }
            })
            .collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    /// Starts the tail and may follow it.
    Head,
    /// Only after the tail began: the classifier's linear layer.
    AfterHead,
    /// Network compute: the trunk's.
    Network,
}

/// The role and name of every kind of step. Exhaustive, so a new kind is decided here.
///
/// `L2Norm` is classed as network compute here because no YOLO program has one. The embedders'
/// tails differ (plan 09 section 3.2): their final `L2Norm` is a tail step, and the families that
/// cut them (`vit_rs`, `faces_rs`) must class it so in their own cut, not reuse this table.
fn role(step: &Step) -> (Role, &'static str) {
    use Role::{AfterHead, Head, Network};
    match step {
        Step::Dfl(_) => (Head, "dfl"),
        Step::BoxDecode(_) => (Head, "box decode"),
        Step::AnchorDecode(_) => (Head, "anchor decode"),
        Step::Decode(_) => (Head, "decode"),
        Step::Nms(_) => (Head, "nms"),
        Step::ObbDecode(_) => (Head, "oriented decode"),
        Step::ObbNms(_) => (Head, "oriented nms"),
        Step::GlobalPool(_) => (Head, "global pool"),
        Step::Softmax(_) => (Head, "softmax"),
        Step::RowsExtra(_) => (Head, "rows extra"),
        Step::Keypoints(_) => (Head, "keypoints"),
        Step::Masks(_) => (Head, "masks"),
        Step::Linear(_) => (AfterHead, "linear"),
        Step::First(_) => (Network, "first conv"),
        Step::Conv(_) => (Network, "conv"),
        Step::MaxPool5(_) => (Network, "max pool"),
        Step::MaxBlur(_) => (Network, "max blur"),
        Step::Window(_) => (Network, "window"),
        Step::Upsample2(_) => (Network, "upsample"),
        Step::Attn(_) => (Network, "attention"),
        Step::ConvT2(_) => (Network, "transposed conv"),
        Step::LayerNorm(_) => (Network, "layer norm"),
        Step::Gelu(_) => (Network, "gelu"),
        Step::Rope(_) => (Network, "rope"),
        Step::Sdpa(_) => (Network, "sdpa"),
        Step::AddRows(_) => (Network, "add rows"),
        Step::SetRows(_) => (Network, "set rows"),
        Step::L2Norm(_) => (Network, "l2 norm"),
        Step::Transpose(_) => (Network, "transpose"),
        Step::ChannelScale(_) => (Network, "channel scale"),
        Step::Gather(_) => (Network, "gather"),
        Step::PoolEot(_) => (Network, "pool eot"),
        Step::Prelu(_) => (Network, "prelu"),
        Step::MapLinear(_) => (Network, "map linear"),
        Step::LoadValues(_) => (Network, "load values"),
    }
}

/// The weights a tail step reads: the closed set of steps [`role`] lets into a tail.
fn weights_of(step: &Step) -> Vec<WeightId> {
    match step {
        Step::Linear(l) => vec![l.weight, l.bias],
        Step::AnchorDecode(a) => vec![a.anchors],
        _ => Vec::new(),
    }
}

/// Cuts `full` at its first head step.
///
/// # Errors
///
/// [`TailError::NoTail`] for a program with no head step; [`TailError::NetworkAfterCut`] for network
/// compute after the first head step; [`TailError::NoMaps`] and [`TailError::TooManyMaps`] for a
/// head that reads no trunk buffer or more than a program can be fed; [`TailError::Program`] for
/// a tail that does not validate.
pub fn lower_tail(full: &Program) -> Result<Tail, TailError> {
    let cut = full
        .steps
        .iter()
        .position(|s| role(s).0 == Role::Head)
        .ok_or(TailError::NoTail)?;
    for (step, s) in full.steps.iter().enumerate().skip(cut) {
        let (r, kind) = role(s);
        if r == Role::Network {
            return Err(TailError::NetworkAfterCut { step, kind, cut });
        }
    }
    let touched = |steps: &[Step]| -> Vec<BufferId> {
        let mut ids: Vec<BufferId> = steps.iter().flat_map(Step::buffers).collect();
        ids.sort();
        ids.dedup();
        ids
    };
    let trunk = touched(&full.steps[..cut]);
    let maps: Vec<BufferId> = touched(&full.steps[cut..])
        .into_iter()
        .filter(|id| trunk.contains(id))
        .collect();
    if maps.is_empty() {
        return Err(TailError::NoMaps);
    }
    let in_tail = touched(&full.steps[cut..]);
    let buffers = full
        .buffers
        .iter()
        .enumerate()
        .map(|(i, b)| {
            if in_tail.iter().any(|id| id.0 as usize == i) {
                *b
            } else {
                BufferDesc { rows: 0, c: 0 }
            }
        })
        .collect();
    let input = ProgramInput::Maps(Maps::new(&maps)?);
    let mut used: Vec<WeightId> = full.steps[cut..].iter().flat_map(weights_of).collect();
    used.sort();
    used.dedup();
    let weights = full
        .weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            if used.iter().any(|u| u.0 as usize == i) {
                *w
            } else {
                WeightDesc { len: 0 }
            }
        })
        .collect();
    let program = Program {
        buffers,
        weights,
        steps: full.steps[cut..].to_vec(),
        input,
        output: full.output,
    };
    program.validate()?;
    Ok(Tail {
        cut,
        maps,
        program,
        used,
    })
}

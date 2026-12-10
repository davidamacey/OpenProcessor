//! The arena layout of a trunk session and the binding of its contexts: pure arithmetic, so every
//! rule runs in the CPU tests with a fake [`Trunk`](super::Trunk).
//!
//! One context per `(shape, batch)`: each has its own memory plan of the tail program (the maps
//! live from step 0, [`Program::lifetimes`]), the trunk's outputs at the offsets of the maps (every
//! one a multiple of [`ALIGNMENT`], the 256 bytes `setTensorAddress` asks for, `TensorRT` 11.5
//! `IExecutionContext::setTensorAddress`) and the engine's scratch after the plan. The session's
//! one arena is the largest of them.

use gpu_runtime::PlanError;
use gpu_runtime::planner::ALIGNMENT;

use super::{Bindings, ContextKey, Trunk, TrunkError};
use crate::net::host::Arena;
use crate::net::session::arena;
use crate::net::{BufferId, Program, ProgramError, ProgramInput};

/// What a shape of the session needs besides its tail program.
#[derive(Debug, Clone, Copy)]
pub struct ShapeSpec<'a> {
    /// The tail, fed [`ProgramInput::Maps`]: one map per output of the trunk, in that order.
    pub tail: &'a Program,
    /// Bytes of the trunk's input per image (`3 * h * w` of planar `uint8`).
    pub input_bytes: usize,
}

/// Why a layout was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LayoutError {
    /// The session serves no image at a time, or no shape.
    #[error("a trunk session serves at least one shape and one image")]
    Empty,
    /// The trunk and the tails disagree on how many shapes there are.
    #[error("the trunk has {trunk} input shapes, {tails} tail programs were given")]
    Shapes {
        /// Shapes of the trunk.
        trunk: usize,
        /// Tails given.
        tails: usize,
    },
    /// A tail is not fed maps.
    #[error("shape {shape}: the tail is not fed maps")]
    NotMaps {
        /// The shape.
        shape: usize,
    },
    /// A tail's maps are not the trunk's outputs one for one.
    #[error("shape {shape}: the tail reads {maps} maps, the trunk has {outputs} outputs")]
    MapCount {
        /// The shape.
        shape: usize,
        /// Maps of the tail.
        maps: usize,
        /// Outputs of the trunk.
        outputs: usize,
    },
    /// An output is not the size of the map it fills.
    #[error(
        "shape {shape}: output {output} is {engine} bytes per image, its map {map} holds {buffer}"
    )]
    OutputSize {
        /// The shape.
        shape: usize,
        /// The output's position.
        output: usize,
        /// The map it fills.
        map: u32,
        /// Bytes per image the engine writes.
        engine: u64,
        /// Bytes per image the map holds.
        buffer: u64,
    },
    /// The trunk's profile for a shape stops short of the batches the session serves.
    #[error(
        "shape {shape}: the engine's profile ends at a batch of {have}, the session serves {wanted}"
    )]
    Profile {
        /// The shape.
        shape: usize,
        /// Largest batch the session serves.
        wanted: usize,
        /// Largest batch of the profile.
        have: usize,
    },
    /// A context the session was not built for.
    #[error(
        "shape {shape} at a batch of {batch}: the session serves {shapes} shapes and batches 1 to {max_batch}"
    )]
    OutOfRange {
        /// The shape asked for.
        shape: usize,
        /// The batch asked for.
        batch: usize,
        /// Shapes served.
        shapes: usize,
        /// Largest batch.
        max_batch: usize,
    },
    /// The arena size does not fit a `u64`.
    #[error("the arena size overflows")]
    Overflow,
    /// A tail program is not runnable.
    #[error(transparent)]
    Program(#[from] ProgramError),
    /// The memory plan overflowed.
    #[error(transparent)]
    Plan(#[from] PlanError),
}

/// The layout of one context in the session's arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextLayout {
    /// The context.
    pub key: ContextKey,
    /// The tail's memory plan for this batch.
    pub plan: Arena,
    /// Byte offset in the arena of each of the trunk's outputs, in output order.
    pub outputs: Vec<u64>,
    /// Byte offset of the engine's scratch.
    pub scratch: u64,
    /// Bytes this context needs.
    pub bytes: u64,
}

/// The layout of a whole session: every `(shape, batch)` context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrunkLayout {
    contexts: Vec<ContextLayout>,
    shapes: usize,
    max_batch: usize,
    arena_bytes: u64,
    input_bytes: usize,
}

fn round_up(bytes: u64) -> Result<u64, LayoutError> {
    bytes
        .checked_add(ALIGNMENT - 1)
        .map(|b| b / ALIGNMENT * ALIGNMENT)
        .ok_or(LayoutError::Overflow)
}

impl TrunkLayout {
    /// Lays out `shapes` for batches `1..=max_batch` of `trunk`.
    ///
    /// # Errors
    ///
    /// [`LayoutError`] for no shape or batch, a tail that is not fed the trunk's outputs
    /// (count or size), a profile shorter than `max_batch`, or a plan that overflows.
    pub fn plan(
        shapes: &[ShapeSpec<'_>],
        trunk: &dyn Trunk,
        max_batch: usize,
    ) -> Result<Self, LayoutError> {
        if shapes.is_empty() || max_batch == 0 {
            return Err(LayoutError::Empty);
        }
        let profiles = trunk.shapes();
        if profiles.len() != shapes.len() {
            return Err(LayoutError::Shapes {
                trunk: profiles.len(),
                tails: shapes.len(),
            });
        }
        let scratch = trunk.scratch_bytes();
        let mut contexts = Vec::with_capacity(shapes.len() * max_batch);
        for (shape, (spec, profile)) in shapes.iter().zip(profiles).enumerate() {
            spec.tail.validate()?;
            let ProgramInput::Maps(maps) = spec.tail.input else {
                return Err(LayoutError::NotMaps { shape });
            };
            let maps: Vec<BufferId> = maps.ids().collect();
            if maps.len() != profile.outputs.len() {
                return Err(LayoutError::MapCount {
                    shape,
                    maps: maps.len(),
                    outputs: profile.outputs.len(),
                });
            }
            for (output, (map, out)) in maps.iter().zip(&profile.outputs).enumerate() {
                let buffer = spec.tail.buffer_bytes(*map, 1);
                if out.bytes_per_image != buffer {
                    return Err(LayoutError::OutputSize {
                        shape,
                        output,
                        map: map.0,
                        engine: out.bytes_per_image,
                        buffer,
                    });
                }
            }
            if profile.max_batch < max_batch {
                return Err(LayoutError::Profile {
                    shape,
                    wanted: max_batch,
                    have: profile.max_batch,
                });
            }
            for batch in 1..=max_batch {
                let plan = arena(spec.tail, batch)?;
                let outputs = maps.iter().map(|m| plan.offsets[m.0 as usize]).collect();
                let scratch_at = round_up(plan.total_bytes)?;
                let bytes = scratch_at
                    .checked_add(scratch)
                    .ok_or(LayoutError::Overflow)?;
                contexts.push(ContextLayout {
                    key: ContextKey { shape, batch },
                    plan,
                    outputs,
                    scratch: scratch_at,
                    bytes,
                });
            }
        }
        let arena_bytes = contexts.iter().map(|c| c.bytes).max().unwrap_or(0);
        let input_bytes = shapes
            .iter()
            .map(|s| s.input_bytes * max_batch)
            .max()
            .unwrap_or(0);
        Ok(Self {
            contexts,
            shapes: shapes.len(),
            max_batch,
            arena_bytes,
            input_bytes,
        })
    }

    /// Every context, shape by shape, batch 1 first.
    #[must_use]
    pub fn contexts(&self) -> &[ContextLayout] {
        &self.contexts
    }

    /// The context of `key`.
    ///
    /// # Errors
    ///
    /// [`LayoutError::OutOfRange`] for a shape or batch the session was not built for.
    pub fn context(&self, key: ContextKey) -> Result<&ContextLayout, LayoutError> {
        let ContextKey { shape, batch } = key;
        if shape >= self.shapes || batch == 0 || batch > self.max_batch {
            return Err(LayoutError::OutOfRange {
                shape,
                batch,
                shapes: self.shapes,
                max_batch: self.max_batch,
            });
        }
        Ok(&self.contexts[shape * self.max_batch + batch - 1])
    }

    /// Bytes of the session's arena: the largest context.
    #[must_use]
    pub fn arena_bytes(&self) -> u64 {
        self.arena_bytes
    }

    /// Bytes of the session's input buffer: the largest shape at the largest batch.
    #[must_use]
    pub fn input_bytes(&self) -> usize {
        self.input_bytes
    }

    /// The largest batch.
    #[must_use]
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// The number of shapes.
    #[must_use]
    pub fn shapes(&self) -> usize {
        self.shapes
    }
}

/// Binds every context of `layout` on `trunk`, once each in layout order, with the addresses of
/// the session's arena and input: the engine's input at `input`, each output at the arena base
/// plus its offset, the scratch after the plan. This is the one place the addresses are computed.
///
/// # Errors
///
/// The first [`TrunkError`] a bind returns.
pub fn bind_contexts(
    layout: &TrunkLayout,
    trunk: &mut dyn Trunk,
    (arena_addr, input_addr): (u64, u64),
) -> Result<(), TrunkError> {
    for context in layout.contexts() {
        let bindings = Bindings {
            input: input_addr,
            outputs: context.outputs.iter().map(|o| arena_addr + o).collect(),
            scratch: arena_addr + context.scratch,
        };
        trunk.bind(context.key, &bindings)?;
    }
    Ok(())
}

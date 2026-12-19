//! The arena layout of a trunk session and the binding of its contexts: pure arithmetic, so every
//! rule runs in the CPU tests with a fake [`Trunk`](super::Trunk).
//!
//! One context per `(shape, batch)`: each has its own memory plan of the tail program (the maps
//! live from step 0, [`Program::lifetimes`]), the trunk's outputs at the offsets of the maps (every
//! one a multiple of [`ALIGNMENT`], the 256 bytes `setTensorAddress` asks for, `TensorRT` 11.5
//! `IExecutionContext::setTensorAddress`) and the engine's scratch after the plan, at a multiple of
//! [`CONTEXT_MEMORY_ALIGNMENT`]: `setDeviceMemoryV2` asks for the "CUDA memory alignment property
//! (using `cudaGetDeviceProperties()`)", 512 bytes, which a plan's end rounded to 256 is not. The
//! session's one arena is the largest of them and starts at a multiple of 512 (`cuMemAlloc`'s, which
//! [`bind_contexts`] checks), so every offset keeps its alignment as an address.

use std::ops::RangeInclusive;

use gpu_runtime::PlanError;
use gpu_runtime::planner::{ALIGNMENT, CONTEXT_MEMORY_ALIGNMENT};

use super::{Bindings, ContextKey, ShapeProfile, Trunk, TrunkError};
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
    /// An output fills a buffer the tail does not read as a map.
    #[error(
        "shape {shape}: output {output} (`{name}`) fills buffer {map}, the tail reads maps {maps:?}"
    )]
    OutputMap {
        /// The shape.
        shape: usize,
        /// The output's position.
        output: usize,
        /// The engine's name for the tensor.
        name: String,
        /// The buffer it says it fills.
        map: u32,
        /// The buffers the tail reads as maps.
        maps: Vec<u32>,
    },
    /// Two outputs fill the same map.
    #[error("shape {shape}: outputs {first} and {second} both fill buffer {map}")]
    OutputTwice {
        /// The shape.
        shape: usize,
        /// The first output.
        first: usize,
        /// The second.
        second: usize,
        /// The buffer.
        map: u32,
    },
    /// The engine's input is not the size the session feeds it.
    #[error(
        "shape {shape}: the engine's input is {engine} bytes per image, the session feeds {spec}"
    )]
    InputSize {
        /// The shape.
        shape: usize,
        /// Bytes per image the engine reads.
        engine: usize,
        /// Bytes per image the session's spec says.
        spec: usize,
    },
    /// The engine's profile starts above one image.
    #[error("shape {shape}: the engine's profile starts at a batch of {min}, the session serves 1")]
    MinBatch {
        /// The shape.
        shape: usize,
        /// The smallest batch of the profile.
        min: usize,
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
    /// A size does not fit a `u64`.
    #[error("{what}: {first} + {second} bytes overflows")]
    Overflow {
        /// Which size.
        what: &'static str,
        /// The first term.
        first: u64,
        /// The second.
        second: u64,
    },
    /// A buffer shared between sessions is smaller than this session needs.
    #[error("the shared {what} holds {have} bytes, this session needs {need}")]
    SharedTooSmall {
        /// Which buffer: the arena, the input or the read-back block.
        what: &'static str,
        /// Bytes the session needs.
        need: u64,
        /// Bytes the shared buffer holds.
        have: u64,
    },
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
    /// Byte offset in the arena of each of the trunk's outputs, in the engine's output order (each
    /// at the offset of the map it declares it fills).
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

/// The bytes of the three buffers sessions of one engine can share (arena, input, pinned
/// read-back block), what one session needs of them or what shared ones hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedSizes {
    /// Bytes of the arena.
    pub arena: u64,
    /// Bytes of the input buffer.
    pub input: usize,
    /// Bytes of the read-back block.
    pub read: usize,
}

impl SharedSizes {
    /// What a session of `layout` needs, with a read-back of `read` bytes (the tail's output and
    /// the guard's flags at the session's largest batch).
    #[must_use]
    pub fn of(layout: &TrunkLayout, read: usize) -> Self {
        Self {
            arena: layout.arena_bytes,
            input: layout.input_bytes,
            read,
        }
    }

    /// Whether buffers of these sizes hold what `need` asks of them.
    ///
    /// # Errors
    ///
    /// [`LayoutError::SharedTooSmall`] naming the first buffer that is too small.
    pub fn check_holds(self, need: Self) -> Result<(), LayoutError> {
        let parts = [
            ("arena", need.arena, self.arena),
            ("input", need.input as u64, self.input as u64),
            ("read-back block", need.read as u64, self.read as u64),
        ];
        for (what, need, have) in parts {
            if need > have {
                return Err(LayoutError::SharedTooSmall { what, need, have });
            }
        }
        Ok(())
    }
}

/// `bytes` rounded up to the alignment of the engine's scratch.
fn round_up(bytes: u64) -> Result<u64, LayoutError> {
    bytes
        .checked_add(CONTEXT_MEMORY_ALIGNMENT - 1)
        .map(|b| b / CONTEXT_MEMORY_ALIGNMENT * CONTEXT_MEMORY_ALIGNMENT)
        .ok_or(LayoutError::Overflow {
            what: "a plan rounded to the scratch alignment",
            first: bytes,
            second: CONTEXT_MEMORY_ALIGNMENT - 1,
        })
}

/// Everything about shape `shape` that must hold before it is laid out: the tail is fed maps, each
/// output fills one of them (by the map it declares) at the size the map holds, the engine's input is
/// the size the session feeds, and the profile covers batches 1 to `max_batch`.
fn check_shape(
    shape: usize,
    (spec, profile): (&ShapeSpec<'_>, &ShapeProfile),
    max_batch: usize,
) -> Result<(), LayoutError> {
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
    // Each output is bound by the map it declares, never by its position: two maps of one
    // size would otherwise swap without a trace.
    for (output, out) in profile.outputs.iter().enumerate() {
        if !maps.contains(&out.map) {
            return Err(LayoutError::OutputMap {
                shape,
                output,
                name: out.name.clone(),
                map: out.map.0,
                maps: maps.iter().map(|m| m.0).collect(),
            });
        }
        if let Some(first) = profile.outputs[..output]
            .iter()
            .position(|o| o.map == out.map)
        {
            return Err(LayoutError::OutputTwice {
                shape,
                first,
                second: output,
                map: out.map.0,
            });
        }
        let buffer = spec.tail.buffer_bytes(out.map, 1);
        if out.bytes_per_image != buffer {
            return Err(LayoutError::OutputSize {
                shape,
                output,
                map: out.map.0,
                engine: out.bytes_per_image,
                buffer,
            });
        }
    }
    if profile.input_bytes_per_image != spec.input_bytes {
        return Err(LayoutError::InputSize {
            shape,
            engine: profile.input_bytes_per_image,
            spec: spec.input_bytes,
        });
    }
    if profile.min_batch > 1 {
        return Err(LayoutError::MinBatch {
            shape,
            min: profile.min_batch,
        });
    }
    if profile.max_batch < max_batch {
        return Err(LayoutError::Profile {
            shape,
            wanted: max_batch,
            have: profile.max_batch,
        });
    }
    Ok(())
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
            check_shape(shape, (spec, profile), max_batch)?;
            for batch in 1..=max_batch {
                let plan = arena(spec.tail, batch)?;
                let outputs = profile
                    .outputs
                    .iter()
                    .map(|o| plan.offsets[o.map.0 as usize])
                    .collect();
                let scratch_at = round_up(plan.total_bytes)?;
                let bytes = scratch_at
                    .checked_add(scratch)
                    .ok_or(LayoutError::Overflow {
                        what: "a plan and the engine's scratch",
                        first: scratch_at,
                        second: scratch,
                    })?;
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

    /// The device memory a session allocates, for the lease the caller takes before loading: the
    /// arena, the input buffer, the one-byte empty input of the tail, and with `guard` one `u32`
    /// flag per image of the largest batch. Nothing for the attention's zeros: a tail has no
    /// attention step.
    #[must_use]
    pub fn device_bytes(&self, guard: bool) -> u64 {
        let flags = if guard { 4 * self.max_batch as u64 } else { 0 };
        self.arena_bytes + self.input_bytes as u64 + 1 + flags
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
/// plus its offset, the scratch after the plan, and the raw `stream` the session runs on (an
/// engine's profile switch is queued on it). This is the one place the addresses are computed.
///
/// # Errors
///
/// [`TrunkError::Bind`] for an arena that is not at a multiple of 512
/// ([`CONTEXT_MEMORY_ALIGNMENT`]: its scratch offsets are multiples of it), an input that is not at a
/// multiple of 256, or a sum that overflows, naming the address; the first [`TrunkError`] a bind
/// returns.
pub fn bind_contexts(
    layout: &TrunkLayout,
    trunk: &mut dyn Trunk,
    addresses: (u64, u64),
    stream: u64,
) -> Result<(), TrunkError> {
    bind_batches(layout, trunk, addresses, stream, 1..=layout.max_batch())
}

/// [`bind_contexts`] for the contexts of the batch sizes `batches` alone: a session that serves
/// one size binds the engine's context of that size and no other.
///
/// # Errors
///
/// As [`bind_contexts`].
pub fn bind_batches(
    layout: &TrunkLayout,
    trunk: &mut dyn Trunk,
    (arena_addr, input_addr): (u64, u64),
    stream: u64,
    batches: RangeInclusive<usize>,
) -> Result<(), TrunkError> {
    let mut contexts = layout
        .contexts()
        .iter()
        .filter(|c| batches.contains(&c.key.batch))
        .peekable();
    let Some(first) = contexts.peek() else {
        return Ok(());
    };
    for (what, address, alignment) in [
        ("arena", arena_addr, CONTEXT_MEMORY_ALIGNMENT),
        ("input", input_addr, ALIGNMENT),
    ] {
        if address % alignment != 0 {
            return Err(TrunkError::Bind {
                key: first.key,
                reason: format!("the {what} is at {address:#x}, not a multiple of {alignment}"),
            });
        }
    }
    for context in contexts {
        let at = |offset: u64| {
            arena_addr
                .checked_add(offset)
                .ok_or_else(|| TrunkError::Bind {
                    key: context.key,
                    reason: format!("the arena at {arena_addr:#x} plus {offset} overflows"),
                })
        };
        let bindings = Bindings {
            input: input_addr,
            outputs: context
                .outputs
                .iter()
                .map(|o| at(*o))
                .collect::<Result<_, _>>()?,
            scratch: at(context.scratch)?,
        };
        trunk.bind(context.key, &bindings, stream)?;
    }
    Ok(())
}

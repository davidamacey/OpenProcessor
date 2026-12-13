//! The runner: kernels loaded once, the arena and input buffers, and [`Bound`], a program lowered
//! for one batch size with its slices made, which launches one forward pass per call.

mod best_read;
mod device_input;
mod handoff;
mod readback;
mod rows_read;

pub use best_read::BestRead;
pub use device_input::{DeviceSource, expect_total};
pub use handoff::{Completion, Consumed, ReadyEvent};
pub(super) use readback::{KeptLayout, ReadLayout};
pub use readback::{Read, Readback};
pub use rows_read::{CompactRead, ImageRows, KeptRows, RowsRead, RowsReadSpec};

use std::sync::{Arc, Mutex};

use cudakit::cudarc::driver::{CudaSlice, CudaStream, CudaView, DevicePtr, DriverError};
use cudakit::{Error, KernelArea};

use super::clip::{self, ClipKernels};
use super::lower::{LaunchPlan, LowerError, Op, launches};
use super::run_heads::{
    anchor_decode, avg_pool, box_decode, decode, distribution, nms, obb_decode, obb_nms, softmax,
};
use super::run_ops::{attention, convolve, first_layer, max_blur, no_ids, pool, prelu, window};
use super::run16::{self, Fp16Kernels};
use super::segpose;
use super::seq16::{self, Ocr16Kernels};
use super::transformer::{self, Transformer};
use super::values_ops::load_values;
use super::views::{Table, f16_weights, f32_weights, i32_ids};
use crate::kernels::NnKernels;
use crate::kernels::NnRuntime;
use crate::kernels::anchor::Anchor;
use crate::kernels::conv::Conv;
use crate::kernels::linear::{Linear, Math};
use crate::kernels::norm::Norm;
use crate::kernels::obb::Obb;
use crate::kernels::vit16::Vit16;
use crate::kernels::yolo::{Yolo, YoloNms, YoloTask};
use crate::net::Program;
use crate::net::fp16::Format;
use crate::net::host::Arena;
use crate::shape::SuppressParams;

/// Why the device runner refused or failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CudaRunError {
    /// The program cannot be lowered onto the plan.
    #[error(transparent)]
    Lower(#[from] LowerError),
    /// A kernel area is not built into this binary: there is no silent fallback to another path.
    #[error(
        "the `{area}` kernel area is not built into this binary (build it with `cargo xtask kernels build` and enable the `{feature}` feature)"
    )]
    AreaNotBuilt {
        /// The area.
        area: &'static str,
        /// The feature of `gpu_nn` that embeds the built areas.
        feature: &'static str,
    },
    /// A launcher refused a shape or a view, or the driver failed.
    #[error(transparent)]
    Kernel(#[from] Error),
    /// The driver failed outside a launcher.
    #[error(transparent)]
    Driver(#[from] DriverError),
    /// A span of the plan is outside the arena or unaligned for its type.
    #[error(
        "a span of {len} elements of {element_bytes} bytes at byte {byte} is outside the {arena_bytes} byte arena or unaligned"
    )]
    OutsideArena {
        /// First byte.
        byte: u64,
        /// Elements.
        len: usize,
        /// Bytes per element.
        element_bytes: usize,
        /// The arena's size.
        arena_bytes: u64,
    },
    /// The weights, input or arena do not fit the program.
    #[error("{0}")]
    Operands(String),
    /// The program has transformer steps and the runner was not given their launchers.
    #[error("the program has transformer steps; load the runner with `Runner::with_transformer`")]
    TransformerNotLoaded,
    /// The program has linear layers and the runner was not given cuBLASLt.
    #[error("the program has linear layers; load the runner with `Runner::with_linear`")]
    LinearNotLoaded,
    /// The program has oriented-box steps and the runner was not given the `obb` area.
    #[error("the program has oriented-box steps; load the runner with `Runner::with_obb`")]
    ObbNotLoaded,
    /// The program has the anchor decode and the runner was not given the `anchor` area.
    #[error("the program has the anchor decode; load the runner with `Runner::with_anchor`")]
    AnchorNotLoaded,
    /// The program has CLIP-family steps and the runner was not given their launchers.
    #[error("the program has CLIP-family steps; load the runner with `Runner::with_clip`")]
    ClipNotLoaded,
    /// The program has FP16 steps and the runner was not given the `convmma` area.
    #[error("the program has FP16 steps; load the runner with `Runner::with_convmma`")]
    ConvmmaNotLoaded,
    /// The program has FP16 pooling or gate steps and the runner was not given the `ocr16` area.
    #[error("the program has FP16 pooling steps; load the runner with `Runner::with_ocr16`")]
    Ocr16NotLoaded,
    /// The program has FP16 attention on tensor cores and the runner was not given the `vit16` area.
    #[error("the program has tensor-core attention; load the runner with `Runner::with_vit16`")]
    Vit16NotLoaded,
}

/// The areas the runner launches from, in the order it loads them.
const AREAS: [NnKernels; 3] = [NnKernels::Conv, NnKernels::Yolo, NnKernels::Norm];

/// Fails naming the first of `areas` this binary embeds no PTX for.
pub(super) fn check_areas(areas: &[NnKernels]) -> Result<(), CudaRunError> {
    match areas
        .iter()
        .find(|area| area.variants().iter().next().is_none())
    {
        Some(area) => Err(CudaRunError::AreaNotBuilt {
            area: area.name(),
            feature: "kernels",
        }),
        None => Ok(()),
    }
}

/// The kernels of a device, loaded once, and the stream every launch runs on.
#[derive(Debug)]
pub struct Runner {
    runtime: Arc<NnRuntime>,
    pub(super) stream: Arc<CudaStream>,
    pub(super) conv: Conv,
    pub(super) yolo: Yolo,
    yolo_task: YoloTask,
    pub(super) yolo_nms: YoloNms,
    pub(super) norm: Norm,
    transformer: Option<Transformer>,
    linear: Option<Linear>,
    obb: Option<Obb>,
    anchor: Option<Anchor>,
    clip: Option<ClipKernels>,
    convmma: Option<Fp16Kernels>,
    ocr16: Option<Ocr16Kernels>,
    vit16: Option<Vit16>,
    /// The words the axis-aligned suppression reads per image ([`SuppressParams::words`]), at a
    /// fixed address every captured graph points at; written before a replay by
    /// [`Self::set_suppression`].
    pub(super) suppression: Mutex<CudaSlice<f32>>,
}

impl Runner {
    /// Refuses with [`CudaRunError::AreaNotBuilt`] when this binary embeds no PTX for one of the
    /// areas the runner launches from, without a device: the same answer on every machine, and
    /// before anything is allocated.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] naming the first area with no embedded variant.
    pub fn check_built() -> Result<(), CudaRunError> {
        check_areas(&AREAS)
    }

    /// [`Self::check_built`] for the areas [`Self::with_transformer`] adds (`gelu`, `attn` and `elementwise`).
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] naming the first area with no embedded variant.
    pub fn check_transformer_built() -> Result<(), CudaRunError> {
        check_areas(&transformer::AREAS)
    }

    /// Loads the `conv`, `yolo` and `norm` areas on `runtime`; the runner launches on its stream.
    /// The runner keeps the runtime: the cuBLASLt products of [`Self::with_transformer`] are
    /// launched through its device handle.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] (see [`Self::check_built`]); cudakit's error when an area is
    /// not built for this device.
    pub fn load(runtime: &Arc<NnRuntime>) -> Result<Self, CudaRunError> {
        Self::check_built()?;
        Ok(Self {
            runtime: Arc::clone(runtime),
            stream: Arc::clone(runtime.stream()),
            conv: Conv::load(runtime)?,
            yolo: Yolo::load(runtime)?,
            yolo_task: YoloTask::load(runtime)?,
            yolo_nms: YoloNms::load(runtime)?,
            norm: Norm::load(runtime)?,
            transformer: None,
            linear: None,
            obb: None,
            anchor: None,
            clip: None,
            convmma: None,
            ocr16: None,
            vit16: None,
            suppression: Mutex::new(
                runtime
                    .stream()
                    .alloc_zeros::<f32>(SuppressParams::MAX_IMAGES * SuppressParams::WORDS)?,
            ),
        })
    }

    /// [`Self::check_built`] for the area [`Self::with_convmma`] adds.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the `convmma` area embeds no variant.
    pub fn check_convmma_built() -> Result<(), CudaRunError> {
        check_areas(&[NnKernels::Convmma])
    }

    /// Adds the `convmma` area (the FP16 tensor-core convolution, attention, layers and casts), so a
    /// program lowered by [`super::lower16::launches_fp16`] can be bound.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the binary embeds no PTX for it; cudakit's error when it
    /// is not built for this device or the card is below compute capability 8.0.
    pub fn with_convmma(mut self) -> Result<Self, CudaRunError> {
        Self::check_convmma_built()?;
        self.convmma = Some(Fp16Kernels::load(&self.runtime)?);
        Ok(self)
    }

    pub(super) fn convmma(&self) -> Result<&Fp16Kernels, CudaRunError> {
        self.convmma.as_ref().ok_or(CudaRunError::ConvmmaNotLoaded)
    }

    /// [`Self::check_built`] for the area [`Self::with_ocr16`] adds.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the `ocr16` area embeds no variant.
    pub fn check_ocr16_built() -> Result<(), CudaRunError> {
        check_areas(&seq16::AREAS)
    }

    /// Adds the `ocr16` area (the FP16 pooling window, global average pool and gate product), so
    /// an FP16 program with those steps can be bound.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the binary embeds no PTX for it; cudakit's error when
    /// it is not built for this device.
    pub fn with_ocr16(mut self) -> Result<Self, CudaRunError> {
        self.ocr16 = Some(Ocr16Kernels::load(&self.runtime)?);
        Ok(self)
    }

    pub(super) fn ocr16(&self) -> Result<&Ocr16Kernels, CudaRunError> {
        self.ocr16.as_ref().ok_or(CudaRunError::Ocr16NotLoaded)
    }

    /// [`Self::check_built`] for the area [`Self::with_vit16`] adds.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the `vit16` area embeds no variant.
    pub fn check_vit16_built() -> Result<(), CudaRunError> {
        check_areas(&[NnKernels::Vit16])
    }

    /// Adds the `vit16` area (the attention of FP16 heads of 64 and 32 channels on tensor cores), so
    /// an FP16 program with that attention can be bound.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the binary embeds no PTX for it; cudakit's error when
    /// it is not built for this device or the card is below compute capability 8.0.
    pub fn with_vit16(mut self) -> Result<Self, CudaRunError> {
        Self::check_vit16_built()?;
        self.vit16 = Some(Vit16::load(&self.runtime)?);
        Ok(self)
    }

    pub(super) fn vit16(&self) -> Result<&Vit16, CudaRunError> {
        self.vit16.as_ref().ok_or(CudaRunError::Vit16NotLoaded)
    }

    /// [`Self::check_built`] for the area [`Self::with_obb`] adds.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the `obb` area embeds no variant.
    pub fn check_obb_built() -> Result<(), CudaRunError> {
        check_areas(&[NnKernels::Obb])
    }

    /// Adds the `obb` area (the oriented-box decode, suppression and rows), so a program with
    /// those steps can be bound.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the binary embeds no PTX for it; cudakit's error when it
    /// is not built for this device.
    pub fn with_obb(mut self) -> Result<Self, CudaRunError> {
        Self::check_obb_built()?;
        self.obb = Some(Obb::load(&self.runtime)?);
        Ok(self)
    }

    /// [`Self::check_built`] for the area [`Self::with_anchor`] adds.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the `anchor` area embeds no variant.
    pub fn check_anchor_built() -> Result<(), CudaRunError> {
        check_areas(&[NnKernels::Anchor])
    }

    /// Adds the `anchor` area (the anchor decode of the original `YOLOv5` head), so a program with that step
    /// can be bound.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the binary embeds no PTX for it; cudakit's error when it
    /// is not built for this device.
    pub fn with_anchor(mut self) -> Result<Self, CudaRunError> {
        Self::check_anchor_built()?;
        self.anchor = Some(Anchor::load(&self.runtime)?);
        Ok(self)
    }

    /// Prepares the cuBLASLt products of the `Linear` steps (the classification head's layer), which
    /// need no kernel area. cuBLASLt is prepared here, not during a launch.
    ///
    /// # Errors
    ///
    /// cudakit's error when cuBLASLt cannot be prepared.
    pub fn with_linear(self) -> Result<Self, CudaRunError> {
        self.with_linear_at(Math::Fp32)
    }

    /// [`Self::with_linear`] with the products multiplied at `math`: `Math::Fp32` is the exact
    /// reference, `Math::Tf32` runs them on the TF32 tensor cores of compute capability 8.0 and
    /// newer. A runner already holding products at another precision is given new ones.
    ///
    /// # Errors
    ///
    /// cudakit's error when cuBLASLt cannot be prepared.
    pub fn with_linear_at(mut self, math: Math) -> Result<Self, CudaRunError> {
        if self.linear.as_ref().is_none_or(|l| l.math() != math) {
            self.linear = Some(Linear::load(self.runtime.gpu(), math)?);
        }
        Ok(self)
    }

    /// Adds the launchers of the vision-transformer steps (the `gelu`, `attn` and `elementwise` areas and the
    /// cuBLASLt linear layers), so a program with those steps can be bound. cuBLASLt is prepared
    /// here, not during a launch.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] naming the first of the two areas the binary does not embed;
    /// cudakit's error when cuBLASLt cannot be prepared or an area is not built for this device.
    pub fn with_transformer(self) -> Result<Self, CudaRunError> {
        self.with_transformer_at(Math::Fp32)
    }

    /// [`Self::with_transformer`] with the linear layers multiplied at `math`
    /// ([`Self::with_linear_at`]); the other transformer steps are FP32 whatever `math` is.
    ///
    /// # Errors
    ///
    /// As [`Self::with_transformer`].
    pub fn with_transformer_at(mut self, math: Math) -> Result<Self, CudaRunError> {
        self.transformer = Some(Transformer::load(&self.runtime)?);
        self.with_linear_at(math)
    }

    /// [`Self::check_built`] for the area [`Self::with_clip`] adds (`clip`).
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the binary embeds no PTX for it.
    pub fn check_clip_built() -> Result<(), CudaRunError> {
        check_areas(&clip::AREAS)
    }

    /// Adds the launchers of the CLIP family's steps (the `clip` area: pixel mean, gate product,
    /// embedding gather and end-of-text pooling), so a program with those steps can be bound.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::AreaNotBuilt`] when the binary embeds no PTX for the area; cudakit's error
    /// when it is not built for this device.
    pub fn with_clip(mut self) -> Result<Self, CudaRunError> {
        self.clip = Some(ClipKernels::load(&self.runtime)?);
        Ok(self)
    }

    /// The linear layers' plan cache: the engine inserts persisted algorithms into it
    /// (cudakit's `MatmulCache::insert`) before the first run.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::LinearNotLoaded`] before [`Self::with_linear`] or [`Self::with_transformer`].
    pub fn linear_plans(&self) -> Result<&cudakit::MatmulCache, CudaRunError> {
        Ok(self.linear()?.plans())
    }

    pub(super) fn linear(&self) -> Result<&Linear, CudaRunError> {
        self.linear.as_ref().ok_or(CudaRunError::LinearNotLoaded)
    }

    pub(super) fn yolo_task(&self) -> &YoloTask {
        &self.yolo_task
    }

    pub(super) fn anchor(&self) -> Result<&Anchor, CudaRunError> {
        self.anchor.as_ref().ok_or(CudaRunError::AnchorNotLoaded)
    }

    pub(super) fn obb(&self) -> Result<&Obb, CudaRunError> {
        self.obb.as_ref().ok_or(CudaRunError::ObbNotLoaded)
    }

    pub(super) fn transformer(&self) -> Result<&Transformer, CudaRunError> {
        self.transformer
            .as_ref()
            .ok_or(CudaRunError::TransformerNotLoaded)
    }

    pub(super) fn clip(&self) -> Result<&ClipKernels, CudaRunError> {
        self.clip.as_ref().ok_or(CudaRunError::ClipNotLoaded)
    }

    pub(super) fn runtime(&self) -> &NnRuntime {
        &self.runtime
    }

    pub(super) fn norm(&self) -> &Norm {
        &self.norm
    }

    /// The stream every launch and copy of this runner is queued on.
    #[must_use]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The arena of a session: `bytes` of zeroed device memory, allocated once.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Driver`] when the allocation fails.
    pub fn alloc_arena(&self, bytes: u64) -> Result<DeviceArena, CudaRunError> {
        let len = usize::try_from(bytes)
            .map_err(|_| CudaRunError::Operands(format!("an arena of {bytes} bytes")))?;
        Ok(DeviceArena {
            buffer: Arc::new(self.stream.alloc_zeros::<u8>(len)?),
        })
    }

    /// A device buffer for up to `bytes` of `uint8` input.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Driver`] when the allocation fails.
    pub fn alloc_input(&self, bytes: usize) -> Result<DeviceInput, CudaRunError> {
        Ok(DeviceInput {
            buffer: self.stream.alloc_zeros::<u8>(bytes)?,
            len: 0,
        })
    }

    /// Copies `bytes` (planar `uint8`, `[batch][3][h][w]`, or token ids as little-endian `i32`
    /// words, see [`Bound::upload_ids`]) to the front of `input`.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] when they do not fit; [`CudaRunError::Driver`] on a failed copy.
    pub fn upload_input(&self, bytes: &[u8], input: &mut DeviceInput) -> Result<(), CudaRunError> {
        let capacity = input.buffer.len();
        let mut front = input.buffer.try_slice_mut(0..bytes.len()).ok_or_else(|| {
            CudaRunError::Operands(format!(
                "{} input bytes for a buffer of {capacity}",
                bytes.len()
            ))
        })?;
        self.stream.memcpy_htod(bytes, &mut front)?;
        input.len = bytes.len();
        Ok(())
    }
}

/// The one allocation a session's activations live in. Clones share it.
#[derive(Debug, Clone)]
pub struct DeviceArena {
    buffer: Arc<CudaSlice<u8>>,
}

impl DeviceArena {
    /// Bytes allocated.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.buffer.len()
    }

    /// The device address of the arena's first byte, for an engine that writes into it
    /// (the trunk session's `TensorRT` outputs). It is valid for as long as any clone of the arena
    /// lives: the allocation is never resized or moved. The address is for reading and writing
    /// from the arena's own stream; no Rust reference to the bytes is made from it.
    pub(super) fn base_address(&self, stream: &CudaStream) -> u64 {
        let (address, _guard) = self.buffer.device_ptr(stream);
        address
    }

    /// `len` `f32` values from byte `at` of the arena, or `None` when they do not fit inside it.
    #[expect(
        unsafe_code,
        reason = "a typed view of arena bytes the caller's plan places on an f32 boundary"
    )]
    pub(super) fn f32_view(&self, at: u64, len: usize) -> Option<CudaView<'_, f32>> {
        let first = usize::try_from(at).ok()?;
        let end = first.checked_add(len.checked_mul(4)?)?;
        if first % 4 != 0 {
            return None;
        }
        let bytes = self.buffer.try_slice(first..end)?;
        // SAFETY: `bytes` is `len * 4` bytes inside the arena at a multiple of four from an
        // allocation aligned to at least 256; every bit pattern is a valid `f32`
        // (`transmute` returns `None` if the view is shorter than `len` floats).
        unsafe { bytes.transmute::<f32>(len) }
    }
}

/// A device buffer holding one batch of `uint8` input.
#[derive(Debug)]
pub struct DeviceInput {
    buffer: CudaSlice<u8>,
    len: usize,
}

impl DeviceInput {
    /// The device address of the buffer's first byte (the input of a `TensorRT` context), valid for
    /// as long as the input lives.
    pub(super) fn base_address(&self, stream: &CudaStream) -> u64 {
        let (address, _guard) = self.buffer.device_ptr(stream);
        address
    }
}

/// A program lowered for one batch size on one arena, with a device slice per span, ready to run.
///
/// Built once per batch size when a session loads; [`Self::run`] then only launches.
pub struct Bound {
    plan: LaunchPlan,
    // Declared before `arena`: the aliases give their pointers back before the memory can go.
    table: Table,
    arena: DeviceArena,
    /// One overflow word per image, set by the casts; zeroed at the start of every pass.
    flag: Option<CudaSlice<u32>>,
    /// Zeros the two-product attention reads as its bias.
    zeros: Option<CudaSlice<f32>>,
}

impl std::fmt::Debug for Bound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bound")
            .field("batch", &self.plan.batch)
            .field("ops", &self.plan.ops.len())
            .finish_non_exhaustive()
    }
}

impl Bound {
    /// Lowers `program` for `batch` images on `plan` and makes its slices in `arena`.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Lower`] for an invalid program or a plan that does not place its buffers;
    /// [`CudaRunError::Operands`] when the arena is smaller than the plan;
    /// [`CudaRunError::OutsideArena`] if a span is outside the allocation.
    pub fn new(
        runner: &Runner,
        program: &Program,
        plan: &Arena,
        batch: usize,
        arena: &DeviceArena,
    ) -> Result<Self, CudaRunError> {
        Self::from_plan(runner, launches(program, plan, batch)?, arena)
    }

    /// Makes the slices of an already lowered `plan` (the FP16 lowering's, see
    /// [`super::launches_fp16`]) in `arena`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], less the lowering's.
    pub fn from_plan(
        runner: &Runner,
        plan: LaunchPlan,
        arena: &DeviceArena,
    ) -> Result<Self, CudaRunError> {
        if plan.ops.iter().any(Op::needs_transformer) {
            runner.transformer()?;
        }
        if plan.ops.iter().any(Op::needs_linear) {
            runner.linear()?;
        }
        if plan.ops.iter().any(Op::needs_obb) {
            runner.obb()?;
        }
        if plan.ops.iter().any(Op::needs_anchor) {
            runner.anchor()?;
        }
        if plan.ops.iter().any(Op::needs_clip) {
            runner.clip()?;
        }
        if plan.ops.iter().any(Op::needs_convmma) {
            runner.convmma()?;
        }
        if plan.ops.iter().any(Op::needs_ocr16) {
            runner.ocr16()?;
        }
        if plan.ops.iter().any(Op::needs_vit16) {
            runner.vit16()?;
        }
        if plan.batch > SuppressParams::MAX_IMAGES
            && plan.ops.iter().any(|op| matches!(op, Op::Nms(_)))
        {
            return Err(CudaRunError::Operands(format!(
                "a suppression over {} images, the runner's buffer holds {}",
                plan.batch,
                SuppressParams::MAX_IMAGES
            )));
        }
        if plan.arena_bytes > arena.buffer.num_bytes() as u64 {
            return Err(CudaRunError::Operands(format!(
                "the plan needs {} arena bytes, the arena has {}",
                plan.arena_bytes,
                arena.buffer.num_bytes()
            )));
        }
        let table = Table::new(&runner.stream, &arena.buffer, &plan.pools)?;
        let flag = plan
            .flags
            .then(|| runner.stream.alloc_zeros::<u32>(plan.batch))
            .transpose()?;
        let zeros = (plan.zeros > 0)
            .then(|| runner.stream.alloc_zeros::<f32>(plan.zeros))
            .transpose()?;
        Ok(Self {
            plan,
            table,
            arena: arena.clone(),
            flag,
            zeros,
        })
    }

    /// The lowered launches.
    #[must_use]
    pub fn plan(&self) -> &LaunchPlan {
        &self.plan
    }

    /// Uploads `ids` (`[batch][len]`) as the token input of a program fed token ids, after
    /// checking their count and that every id is inside the vocabulary: the kernels index the
    /// embedding table with them, so a bad id is refused here, before anything is queued.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a program fed planar pixels, a wrong count or an id outside
    /// the vocabulary (named, with its position); [`CudaRunError::Driver`] on a failed copy.
    pub fn upload_ids(
        &self,
        runner: &Runner,
        ids: &[i32],
        input: &mut DeviceInput,
    ) -> Result<(), CudaRunError> {
        let Some(vocab) = self.plan.vocab else {
            return Err(CudaRunError::Operands(
                "token ids given to a program fed planar pixels".to_owned(),
            ));
        };
        if ids.len() * 4 != self.plan.input_bytes {
            return Err(CudaRunError::Operands(format!(
                "{} token ids, {} expected",
                ids.len(),
                self.plan.input_bytes / 4
            )));
        }
        if let Some((at, id)) = ids
            .iter()
            .enumerate()
            .find(|(_, id)| usize::try_from(**id).map_or(true, |row| row >= vocab))
        {
            return Err(CudaRunError::Operands(format!(
                "token id {id} at position {at} is outside the vocabulary of {vocab}"
            )));
        }
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        runner.upload_input(&bytes, input)
    }

    /// Queues one forward pass: `input` (already uploaded: `batch * 3 * h * w` bytes of planes, or
    /// the ids of [`Self::upload_ids`]) and the
    /// weights, raw `f32` tensors in [`crate::net::WeightId`] order, as the weight store holds them.
    /// Returns when everything is queued; [`Self::read_output`] waits for it.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for an input or weights of the wrong size or count; a launcher's
    /// error otherwise.
    pub fn run(
        &mut self,
        runner: &Runner,
        input: &DeviceInput,
        weights: &[&CudaSlice<u8>],
    ) -> Result<(), CudaRunError> {
        let plan = &self.plan;
        if input.len != plan.input_bytes {
            return Err(CudaRunError::Operands(format!(
                "{} input bytes uploaded, {} expected",
                input.len, plan.input_bytes
            )));
        }
        let (views, halves) = weight_views(weights, plan)?;
        let ids = match plan.vocab {
            Some(_) => Some(i32_ids(&input.buffer, input.len / 4).ok_or_else(|| {
                CudaRunError::Operands("the input buffer holds fewer ids than uploaded".into())
            })?),
            None => None,
        };
        let device_input = input;
        let input = input.buffer.slice(0..input.len);
        let table = &mut self.table;
        if let Some(flag) = self.flag.as_mut() {
            runner.stream.memset_zeros(flag)?;
        }
        let fp16 = run16::Pass {
            runner,
            wide: &views,
            halves: &halves,
            input: &input,
            zeros: self.zeros.as_ref(),
        };
        for op in &plan.ops {
            match op {
                Op::First(f) => first_layer(runner, table, f, (&input, &views))?,
                Op::Conv(c) => convolve(runner, table, c, &views)?,
                Op::Pool(p) => pool(runner, table, p)?,
                Op::MaxBlur(m) => max_blur(runner, table, m, &views)?,
                Op::Window(w) => window(runner, table, w)?,
                Op::Prelu(p) => prelu(runner, table, p, &views)?,
                Op::Attn(a) => attention(runner, table, a)?,
                Op::Decode(d) => decode(runner, table, d)?,
                Op::Linear(l) => transformer::linear(runner, table, l, &views)?,
                Op::LayerNorm(n) => transformer::layer_norm(runner, table, n, &views)?,
                Op::Gelu(g) => transformer::gelu(runner, table, *g)?,
                Op::Rope(r) => transformer::rope(runner, table, r, &views)?,
                Op::Sdpa(a) => transformer::sdpa(runner, table, a)?,
                Op::Rows(r) => transformer::rows(runner, table, r, &views)?,
                Op::L2Norm(n) => transformer::l2_norm(runner, table, n)?,
                Op::Transpose(t) => transformer::transpose(runner, table, t)?,
                Op::Load(l) => load_values(runner, table, l, &device_input.buffer)?,
                Op::AvgPool(p) => avg_pool(runner, table, p)?,
                Op::Softmax(x) => softmax(runner, table, x)?,
                Op::Dfl(d) => distribution(runner, table, d)?,
                Op::ObbDecode(d) => obb_decode(runner, table, d)?,
                Op::ObbNms(n) => obb_nms(runner, table, n)?,
                Op::BoxDecode(d) => box_decode(runner, table, d)?,
                Op::Anchor(a) => anchor_decode(runner, table, a, &views)?,
                Op::Nms(n) => nms(runner, table, n)?,
                Op::ConvT2(t) => segpose::run_convt2(runner, table, t, &views)?,
                Op::RowsExtra(r) => segpose::run_rows_extra(runner, table, r)?,
                Op::Keypoints(k) => segpose::run_keypoints(runner, table, k)?,
                Op::Masks(m) => segpose::run_masks(runner, table, m)?,
                Op::Scale(c) => clip::scale(runner, table, c)?,
                Op::Gather(g) => {
                    let ids = ids.as_ref().ok_or_else(no_ids)?;
                    clip::gather(runner, table, g, (ids, &views))?;
                }
                Op::Eot(e) => clip::eot(runner, table, e, ids.as_ref().ok_or_else(no_ids)?)?,
                Op::First16(f) => fp16.first(table, f)?,
                Op::ConvMma(c) => fp16.conv(table, c)?,
                Op::Dw16(c) => fp16.depthwise(table, c)?,
                Op::Pool16(p) => fp16.pool(table, p)?,
                Op::MaxBlur16(m) => fp16.max_blur(table, m)?,
                Op::Prelu16(p) => fp16.prelu(table, p)?,
                Op::AttnFlash(a) => fp16.attn_flash(table, a)?,
                Op::AttnGemm(a) => fp16.attn_gemm(table, a)?,
                Op::Cast(c) => fp16.cast(table, c, self.flag.as_mut())?,
                Op::Window16(w) => fp16.window(table, w)?,
                Op::GlobalPool16(p) => fp16.global_pool(table, p)?,
                Op::SeGate16(g) => fp16.se_gate(table, g)?,
                Op::DwPair16(p) => fp16.dw_pair(table, p)?,
                Op::Scale16(s) => fp16.gate(table, s)?,
                Op::Gelu16(g) => fp16.gelu(table, *g)?,
                Op::LayerNorm16(n) => fp16.layer_norm(table, n)?,
                Op::Rope16(r) => fp16.rope(table, r)?,
                Op::Sdpa16(a) => fp16.sdpa(table, a, false)?,
                Op::SdpaFlash16(a) => fp16.sdpa(table, a, true)?,
                Op::Rows16(r) => fp16.rows(table, r)?,
                Op::Transpose16(t) => fp16.transpose(table, t)?,
                Op::Linear16(l) => fp16.linear(table, l, false)?,
                Op::LinearGelu16(l) => fp16.linear(table, l, true)?,
            }
        }
        Ok(())
    }

    /// The bytes [`Self::read`] copies to the host: one overflow word per image when the plan has
    /// casts, then the output.
    #[must_use]
    pub fn read_bytes(&self) -> usize {
        self.flag.as_ref().map_or(0, |f| f.len() * 4) + self.plan.output.len * 4
    }

    /// Waits for the queued pass and returns the output buffer, `batch * rows * c` values, and the
    /// images whose FP16 casts flagged a value FP16 cannot hold (their rows are not an answer; none
    /// for a pass with no casts). Both are copied through `readback`'s pinned block, one wait.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Driver`] when the copy or the pass failed; [`CudaRunError::Operands`] when
    /// `readback` is smaller than [`Self::read_bytes`].
    pub fn read(&self, runner: &Runner, readback: &mut Readback) -> Result<Read, CudaRunError> {
        let region = self.output_region()?;
        readback.download(&runner.stream, self.flag.as_ref(), &region)
    }

    /// [`Self::read`] without the wait: the copies of the overflow words and the output are queued
    /// into `readback` behind the pass, and the block is read by [`Readback::take_read`] once a
    /// wait behind them is over.
    ///
    /// # Errors
    ///
    /// As [`Self::read`], less the wait's.
    pub(super) fn queue_read(
        &self,
        runner: &Runner,
        readback: &mut Readback,
    ) -> Result<ReadLayout, CudaRunError> {
        let region = self.output_region()?;
        readback.queue_download(&runner.stream, self.flag.as_ref(), &region)
    }

    /// Waits for the queued pass and returns the output buffer, `batch * rows * c` values.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Driver`] when the copy or the pass failed.
    pub fn read_output(&self, runner: &Runner) -> Result<Vec<f32>, CudaRunError> {
        let region = self.output_region()?;
        let bytes = runner.stream.clone_dtoh(&region)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// [`Self::read`] with the overflow words of a buffer the caller owns (the trunk session's
    /// non-finite flags, zeroed and set on this stream) in the same pinned download: one wait, the
    /// rows and the flagged images together.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a plan that has casts and so flags of its own, or a
    /// `readback` smaller than the flags and the output together; [`CudaRunError::Driver`] when the
    /// copy or the pass failed.
    pub(super) fn read_flagged(
        &self,
        runner: &Runner,
        readback: &mut Readback,
        flags: &CudaSlice<u32>,
    ) -> Result<Read, CudaRunError> {
        if self.flag.is_some() {
            return Err(CudaRunError::Operands(
                "a plan with casts has flags of its own".to_owned(),
            ));
        }
        let region = self.output_region()?;
        readback.download(&runner.stream, Some(flags), &region)
    }

    fn output_region(&self) -> Result<CudaView<'_, u8>, CudaRunError> {
        let out = self.plan.output;
        let first = usize::try_from(out.byte).map_err(|_| {
            CudaRunError::Operands("the output is outside the address space".into())
        })?;
        Ok(self.arena.buffer.slice(first..first + out.len * 4))
    }
}

/// The views of every weight: FP32 ones in the first list, FP16 ones in the second. A weight of the
/// other format has an empty view in each list, so a launcher that reads one in the wrong format
/// fails its length check instead of reading another format's bytes.
type WeightViews<'a> = (
    Vec<cudakit::cudarc::driver::CudaView<'a, f32>>,
    Vec<cudakit::cudarc::driver::CudaView<'a, u16>>,
);

fn weight_views<'a>(
    weights: &[&'a CudaSlice<u8>],
    plan: &LaunchPlan,
) -> Result<WeightViews<'a>, CudaRunError> {
    if weights.len() != plan.weight_bytes.len() {
        return Err(CudaRunError::Operands(format!(
            "{} weights for a program of {}",
            weights.len(),
            plan.weight_bytes.len()
        )));
    }
    let mut wide = Vec::with_capacity(weights.len());
    let mut halves = Vec::with_capacity(weights.len());
    for (i, ((w, bytes), format)) in weights
        .iter()
        .zip(&plan.weight_bytes)
        .zip(&plan.weight_formats)
        .enumerate()
    {
        if w.num_bytes() != *bytes {
            return Err(CudaRunError::Operands(format!(
                "weight {i} has {} bytes, the program declares {bytes}",
                w.num_bytes()
            )));
        }
        let not_data = || CudaRunError::Operands(format!("weight {i} is not {format:?} data"));
        let (n32, n16) = match format {
            Format::F32 => (bytes / 4, 0),
            Format::F16 => (0, bytes / 2),
        };
        wide.push(f32_weights(w, n32).ok_or_else(not_data)?);
        halves.push(f16_weights(w, n16).ok_or_else(not_data)?);
    }
    Ok((wide, halves))
}

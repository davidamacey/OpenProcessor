//! The lowering of a [`Program`] to launches on the arena of a memory plan: no CUDA, so every line
//! of it runs in the CPU tests.
//!
//! A [`Span`] is a run of arena memory: its first byte and its length in elements of the type a
//! launcher reads it as (`f32`, or the `u32` and `u64` words of the decode's selections). A view of
//! a buffer starts at its first channel of its first row, so its span starts `row_off * pix + c_off`
//! elements into the buffer and runs to the buffer's end for the batch; the launcher is also given
//! the buffer's strides ([`Layout`]) and checks the elements the step touches against that length.
//! Two views of one concatenation are two spans that overlap in address, which is the point of
//! spans being plain numbers here.
//!
//! The decode is five launches in the order the host runner computes them (argmax of the class
//! probabilities of every anchor, the first top-k, the gather of the candidates' scores, the second
//! top-k, the rows), four for a head of one class, which needs no argmax; [`DecodeOp`] names the
//! span of each input and output, and the two top-k scratch spans are cut from the decode's
//! scratch buffer, `batch * k` `u64` keys each.

use super::anchor::{AnchorOp, anchor_decode};
use super::clip_ops::{EotOp, GatherOp, ScaleOp, eot, gather, scale};
use super::face_ops::{PreluOp, map_linear, prelu};
use super::fused_ops::{DwPairOp, SeGateOp};
use super::heads::{
    AvgPoolOp, DflOp, ObbDecodeOp, ObbNmsOp, SoftmaxOp, avg_pool, dfl, obb_decode, obb_nms, softmax,
};
use super::lower_vit::{gelu, l2_norm, layer_norm, linear, rope, rows, sdpa, transpose};
use super::lower16::{CastOp, ConvMmaOp, ConvT2MmaOp};
use super::nms::{BoxDecodeOp, NmsOp, box_decode, nms};
use super::segpose::{
    ConvT2Op, KeypointsOp, MasksOp, RowsExtraOp, convt2, keypoints, masks, rows_extra,
};
use super::values_ops::{LoadOp, load};
use crate::kernels::norm::TopkSizes;
use crate::kernels::yolo::Decode as DecodeDims;
use crate::net::fp16::Format;
use crate::net::host::Arena;
use crate::net::{
    Attn, BufferId, Conv, ConvKind, Decode, FirstConv, MaxBlur, Pool, Program, ProgramError,
    ProgramInput, RowForm, Step, View, WeightId, Window,
};
use crate::shape::{
    Activation, AttnShape, ConvShape, Layout, Levels, LinearShape, MapShape, RopeShape, RowsShape,
    SdpaShape, WindowMode, WindowShape,
};

/// A run of arena memory, in elements of the type a launcher reads it as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    /// Bytes from the start of the arena.
    pub byte: u64,
    /// Elements.
    pub len: usize,
}

/// The distinct spans of one role and element type; an [`Op`] names one by its index.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Spans(Vec<Span>);

impl Spans {
    /// The index of `span`, added when it is new.
    pub(super) fn slot(&mut self, span: Span) -> usize {
        self.0.iter().position(|s| *s == span).unwrap_or_else(|| {
            self.0.push(span);
            self.0.len() - 1
        })
    }

    /// The spans, by index.
    #[must_use]
    pub fn as_slice(&self) -> &[Span] {
        &self.0
    }
}

/// Every span of a launch plan by role (read or written) and element type.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Pools {
    /// `f32` spans a launch reads.
    pub f32_read: Spans,
    /// `f32` spans a launch writes.
    pub f32_write: Spans,
    /// `u32` spans a launch reads (the selections' `(index, bits)` pairs).
    pub u32_read: Spans,
    /// `u32` spans a launch writes.
    pub u32_write: Spans,
    /// `u64` spans a launch writes (the top-k scratch keys).
    pub u64_write: Spans,
    /// FP16 spans (as `u16` bits) a launch reads (the FP16 path).
    pub u16_read: Spans,
    /// FP16 spans a launch writes.
    pub u16_write: Spans,
}

/// The read and write pools one op's operands are drawn from: the `f32` pair or the FP16 pair.
pub(super) struct Roles<'a> {
    /// The pool of spans the op reads.
    pub(super) read: &'a mut Spans,
    /// The pool of spans the op writes.
    pub(super) write: &'a mut Spans,
}

impl<'a> Roles<'a> {
    /// The `f32` pools.
    pub(super) fn f32(pools: &'a mut Pools) -> Self {
        Self {
            read: &mut pools.f32_read,
            write: &mut pools.f32_write,
        }
    }

    /// The FP16 pools.
    pub(super) fn f16(pools: &'a mut Pools) -> Self {
        Self {
            read: &mut pools.u16_read,
            write: &mut pools.u16_write,
        }
    }
}

/// A view as a launcher takes it: the span's index in a pool and the buffer's strides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Operand {
    /// Index into the pool of the operand's role and element type (`f32`, or FP16 for the ops of
    /// the FP16 path).
    pub slot: usize,
    /// Strides of the buffer the view belongs to.
    pub layout: Layout,
}

/// The first layer from the `uint8` input planes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FirstOp {
    /// The geometry.
    pub shape: ConvShape,
    /// Weights `[oc][ky][kx][wc]`.
    pub weight: WeightId,
    /// The bias.
    pub bias: WeightId,
    /// The weights' channel stride.
    pub wc: usize,
    /// The activation.
    pub act: Activation,
    /// Pixels read as `(v - 127.5) / 255`.
    pub centred: bool,
    /// The output view.
    pub dst: Operand,
}

/// A dense or depthwise convolution with the epilogue `act(sum + bias) + residual`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvOp {
    /// Depthwise (`conv_dw_f32`) instead of dense (`conv_nhwc_f32`).
    pub depthwise: bool,
    /// The geometry.
    pub shape: ConvShape,
    /// The input view.
    pub src: Operand,
    /// The residual view, of the output's size.
    pub residual: Option<Operand>,
    /// The weights.
    pub weight: WeightId,
    /// The bias.
    pub bias: WeightId,
    /// The weights' channel stride.
    pub wc: usize,
    /// The activation.
    pub act: Activation,
    /// The output view.
    pub dst: Operand,
}

/// The 5x5 max pool or the upsample by 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolOp {
    /// Upsample by 2 (`yolo_upsample2_f32`) instead of the pool (`yolo_maxpool5_f32`).
    pub upsample: bool,
    /// The input map.
    pub shape: MapShape,
    /// The input view.
    pub src: Operand,
    /// The output view.
    pub dst: Operand,
}

/// The max-blur pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxBlurOp {
    /// The input map.
    pub shape: MapShape,
    /// The input view.
    pub src: Operand,
    /// The blur weights `[9][c]`.
    pub weight: WeightId,
    /// The output view.
    pub dst: Operand,
}

/// A pooling window: a maximum, a mean or a strided pick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowOp {
    /// The largest value or the mean.
    pub mode: WindowMode,
    /// The input map, window, stride and end padding.
    pub shape: WindowShape,
    /// The input view.
    pub src: Operand,
    /// The output view.
    pub dst: Operand,
}

/// Attention over the tokens of a map.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnOp {
    /// The geometry.
    pub shape: AttnShape,
    /// The fused `qkv` view.
    pub qkv: Operand,
    /// The context output.
    pub ctx: Operand,
    /// The value output, head-major.
    pub v: Operand,
}

/// A linear layer over the tokens of a view: one cuBLASLt product, run over the whole batch when
/// the images' rows follow each other and per image otherwise ([`crate::kernels::linear`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearOp {
    /// Images, tokens, inputs and outputs.
    pub shape: LinearShape,
    /// The input view.
    pub src: Operand,
    /// The output view; with `accumulate` it also holds the residual.
    pub dst: Operand,
    /// Add the product to what the output holds (the residual is the output itself).
    pub accumulate: bool,
    /// The weight `[n][k]`.
    pub weight: WeightId,
    /// The bias, `n` values.
    pub bias: WeightId,
}

/// Layer norm of every token of two whole buffers (or one, in place).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerNormOp {
    /// The input, index into the `f32` read pool.
    pub src: usize,
    /// The output, index into the `f32` write pool.
    pub dst: usize,
    /// The gain; its length is the channels of a token.
    pub weight: WeightId,
    /// The bias.
    pub bias: WeightId,
    /// Added to the variance.
    pub eps: f32,
}

/// L2 normalisation of every token of two whole buffers (or one, in place).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L2NormOp {
    /// Channels of a token.
    pub d: usize,
    /// The input, index into the `f32` read pool.
    pub src: usize,
    /// The output, index into the `f32` write pool.
    pub dst: usize,
    /// The floor of the norm.
    pub eps: f32,
}

/// The exact-erf GELU in place over a whole buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeluOp {
    /// The buffer, index into the `f32` write pool.
    pub x: usize,
}

/// The token and channel axes of a whole buffer swapped (`nhwc_to_nchw` over a map of one row of
/// `tokens` pixels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransposeOp {
    /// The tokens, index into the read pool of the format.
    pub src: usize,
    /// The transpose, index into the write pool of the format.
    pub dst: usize,
    /// Tokens per image of `src`.
    pub tokens: usize,
    /// Channels of `src`.
    pub c: usize,
}

/// The half-split rotary embedding in place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeOp {
    /// The geometry.
    pub shape: RopeShape,
    /// The rotated channels.
    pub x: Operand,
    /// The cosine table.
    pub cos: WeightId,
    /// The sine table.
    pub sin: WeightId,
}

/// Attention of the queries over the keys, per head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdpaOp {
    /// The geometry.
    pub shape: SdpaShape,
    /// The queries.
    pub q: Operand,
    /// The keys.
    pub k: Operand,
    /// The values (the keys' layout).
    pub v: Operand,
    /// The context.
    pub out: Operand,
}

/// A table added to, or written into, the first tokens of every image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowsOp {
    /// Add instead of write.
    pub add: bool,
    /// The geometry.
    pub shape: RowsShape,
    /// The tokens, in place.
    pub x: Operand,
    /// The table `[rows][c]`.
    pub table: WeightId,
}

/// A span a launch writes and a later launch reads: its index in the write and the read pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rw {
    /// Index in the role's write pool.
    pub write: usize,
    /// Index in the role's read pool.
    pub read: usize,
}

/// The end-to-end decode: argmax, top-k, gather, top-k, rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeOp {
    /// Images, anchors, classes and rows kept.
    pub dims: DecodeDims,
    /// The three levels.
    pub levels: Levels,
    /// The class probabilities `[batch][anchors][nc]` (`f32` read pool).
    pub cls: usize,
    /// The box distances `[batch][anchors][4]` (`f32` read pool).
    pub boxes: usize,
    /// The best probability per anchor (`f32` pools).
    pub best: Rw,
    /// The argmax index per anchor, written only (`u32` write pool).
    pub best_index: usize,
    /// The first top-k's keys (`u64` write pool).
    pub partial_first: usize,
    /// The first selection (`u32` pools).
    pub sel1: Rw,
    /// The candidates' scores (`f32` pools).
    pub cand: Rw,
    /// The second top-k's keys (`u64` write pool).
    pub partial_second: usize,
    /// The second selection (`u32` pools).
    pub sel2: Rw,
    /// The rows, written (`f32` write pool).
    pub rows: usize,
    /// Axis-aligned rows from side distances or oriented rows from decoded boxes.
    pub form: RowForm,
}

impl DecodeOp {
    /// Whether the first top-k reads the class probabilities themselves and no argmax is launched: with
    /// one class each anchor's best probability is its only one, and nothing in the decode reads the
    /// argmax's index ([`Self::best`] and [`Self::best_index`] are then not written). The argmax would
    /// turn a NaN probability into `-inf`, which the top-k can select, and a top-k never selects a NaN:
    /// the rows are the same bytes all the same, because a probability is a sigmoid's output and never
    /// `-inf`, and either form's rank of a NaN anchor ends as a zero row.
    pub(super) const fn one_class(&self) -> bool {
        self.dims.nc == 1
    }
}

/// One step of a program as the launches it makes.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Op {
    /// `conv_first_u8_f32`.
    First(FirstOp),
    /// `conv_nhwc_f32` or `conv_dw_f32`.
    Conv(ConvOp),
    /// `yolo_maxpool5_f32` or `yolo_upsample2_f32`.
    Pool(PoolOp),
    /// `conv_maxblur_f32`.
    MaxBlur(MaxBlurOp),
    /// `conv_window_f32`.
    Window(WindowOp),
    /// `yolo_attn_f32`.
    Attn(AttnOp),
    /// Argmax, two top-k, gather and rows.
    Decode(DecodeOp),
    /// One cuBLASLt product per image.
    Linear(LinearOp),
    /// `norm_layernorm_f32`.
    LayerNorm(LayerNormOp),
    /// `gelu_erf_f32`.
    Gelu(GeluOp),
    /// `attn_rope_f32`.
    Rope(RopeOp),
    /// `attn_sdpa_f32`.
    Sdpa(SdpaOp),
    /// `attn_addrows_f32` or `attn_setrows_f32`.
    Rows(RowsOp),
    /// `norm_l2_f32`.
    L2Norm(L2NormOp),
    /// `elementwise_nhwc_to_nchw_f32`.
    Transpose(TransposeOp),
    /// The program's input values copied into a buffer.
    Load(LoadOp),
    /// `yolo_avgpool_f32`.
    AvgPool(AvgPoolOp),
    /// `norm_softmax_f32`.
    Softmax(SoftmaxOp),
    /// `yolo_dfl_f32`.
    Dfl(DflOp),
    /// `obb_decode_f32`.
    ObbDecode(ObbDecodeOp),
    /// Argmax, `obb_suppress_f32`, top-k and `obb_rows_nms_f32`.
    ObbNms(ObbNmsOp),
    /// `conv_prelu_f32`.
    Prelu(PreluOp),
    /// `yolo_boxes_f32`.
    BoxDecode(BoxDecodeOp),
    /// `anchor_decode_f32`.
    Anchor(AnchorOp),
    /// Argmax, `yolo_nms_f32` and `yolo_rows_nms_f32`.
    Nms(NmsOp),
    /// `yolo_convt2_f32`.
    ConvT2(ConvT2Op),
    /// `yolo_rows_extra_f32`.
    RowsExtra(RowsExtraOp),
    /// `yolo_kpts_f32`.
    Keypoints(KeypointsOp),
    /// `yolo_mask_logits_f32` and `yolo_masks_f32`.
    Masks(MasksOp),
    /// `clip_scale_f32`.
    Scale(ScaleOp),
    /// `clip_gather_f32`.
    Gather(GatherOp),
    /// `clip_eot_f32`.
    Eot(EotOp),
    /// `convmma_first_u8_f16`.
    First16(FirstOp),
    /// The tensor-core convolution, one entry per block tile.
    ConvMma(ConvMmaOp),
    /// The transposed convolution on the tensor cores: two launches of the convolution's entry.
    ConvT2Mma(ConvT2MmaOp),
    /// `convmma_dw_f16`.
    Dw16(ConvOp),
    /// `convmma_maxpool5_f16` or `convmma_upsample2_f16`.
    Pool16(PoolOp),
    /// `convmma_maxblur_f16`.
    MaxBlur16(MaxBlurOp),
    /// `convmma_prelu_f16`.
    Prelu16(PreluOp),
    /// `convmma_attn_f16`, the fused attention.
    AttnFlash(AttnOp),
    /// `convmma_cast_f16_f32` or `convmma_cast_f32_f16`.
    Cast(CastOp),
    /// `ocr16_window_f16`.
    Window16(WindowOp),
    /// `ocr16_gpool_f16`.
    GlobalPool16(AvgPoolOp),
    /// `convmma_se_gate_f16`: a squeeze-excite gate, the pool and the two convolutions after it.
    SeGate16(SeGateOp),
    /// `convmma_dwpair_f16`: two pointwise depthwise convolutions in a row.
    DwPair16(DwPairOp),
    /// `ocr16_scale_f16`.
    Scale16(ScaleOp),
    /// `gelu_erf_f16`.
    Gelu16(GeluOp),
    /// `norm_layernorm_f16`.
    LayerNorm16(LayerNormOp),
    /// `attn_rope_f16`.
    Rope16(RopeOp),
    /// `attn_sdpa_f16`.
    Sdpa16(SdpaOp),
    /// `vit16_attn_h64_f16` or `vit16_attn_h32_f16`: the same attention on tensor cores.
    SdpaFlash16(SdpaOp),
    /// `attn_addrows_f16` or `attn_setrows_f16`.
    Rows16(RowsOp),
    /// `elementwise_nhwc_to_nchw_f16`.
    Transpose16(TransposeOp),
    /// One cuBLASLt product per image with FP16 operands and FP32 accumulation.
    Linear16(LinearOp),
    /// [`Op::Linear16`] with the bias and then GELU in the product's epilogue (the tanh
    /// approximation, `CUBLASLT_EPILOGUE_GELU_BIAS`): a linear layer and the GELU of its output.
    LinearGelu16(LinearOp),
}

/// Why a program cannot be lowered onto an arena.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LowerError {
    /// The program is not valid.
    #[error(transparent)]
    Program(#[from] ProgramError),
    /// A batch has at least one image.
    #[error("a batch has at least one image")]
    EmptyBatch,
    /// The plan does not place the program's buffers in the arena.
    #[error("{0}")]
    Plan(String),
    /// A step the device launchers cannot take as the program names it; the host runner does.
    #[error("step {step}: {reason}")]
    Unsupported {
        /// The step index.
        step: usize,
        /// What the launcher needs.
        reason: &'static str,
    },
}

/// A program lowered for one batch size on one memory plan.
#[derive(Debug, Clone, PartialEq)]
pub struct LaunchPlan {
    /// The images per run.
    pub batch: usize,
    /// One op per step, in launch order.
    pub ops: Vec<Op>,
    /// The distinct spans the ops name.
    pub pools: Pools,
    /// The bytes each weight must have (`WeightId` order).
    pub weight_bytes: Vec<usize>,
    /// The format each weight is read in: FP16 for the tensor-core convolutions' weights.
    pub weight_formats: Vec<Format>,
    /// Whether an op sets the pass's overflow word (the casts): the pass zeroes it first.
    pub flags: bool,
    /// The bytes of the input: `batch * 3 * h * w` of `uint8` planes, or `batch * len` four-byte
    /// token ids.
    pub input_bytes: usize,
    /// The vocabulary a token input's ids are below (`None` for planar input).
    pub vocab: Option<usize>,
    /// The buffer holding the answer, as bytes in the arena.
    pub output: Span,
    /// The arena bytes the plan needs: the end of its highest buffer.
    pub arena_bytes: u64,
}

/// Lowers `program` for `batch` images on `plan`.
///
/// # Errors
///
/// [`LowerError::Program`] for an invalid program, [`LowerError::EmptyBatch`] for batch 0 and
/// [`LowerError::Plan`] when a buffer is unaligned or outside the plan's arena or the decode's
/// scratch buffer cannot hold its top-k keys.
pub fn launches(program: &Program, plan: &Arena, batch: usize) -> Result<LaunchPlan, LowerError> {
    program.validate()?;
    if batch == 0 {
        return Err(LowerError::EmptyBatch);
    }
    let at = Places::new(program, plan, batch)?;
    let mut pools = Pools::default();
    let ops = program
        .steps
        .iter()
        .enumerate()
        .map(|(index, step)| lower_step(&at, &mut pools, (index, step)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(LaunchPlan {
        batch,
        ops,
        pools,
        weight_bytes: program.weights.iter().map(|w| w.len * 4).collect(),
        weight_formats: vec![Format::F32; program.weights.len()],
        flags: false,
        input_bytes: program.input.bytes(batch),
        vocab: match program.input {
            ProgramInput::Tokens { vocab, .. } => Some(vocab),
            ProgramInput::Planes { .. } | ProgramInput::Maps(_) | ProgramInput::Values { .. } => {
                None
            }
        },
        output: at.whole(program.output),
        arena_bytes: at.arena_bytes,
    })
}

/// Where each buffer is in the arena for one batch size.
pub(super) struct Places<'a> {
    pub(super) program: &'a Program,
    /// The format of every buffer on the FP16 path; `None` means FP32 everywhere.
    formats: Option<&'a [Format]>,
    plan: &'a Arena,
    pub(super) batch: usize,
    pub(super) arena_bytes: u64,
}

impl<'a> Places<'a> {
    fn new(program: &'a Program, plan: &'a Arena, batch: usize) -> Result<Self, LowerError> {
        Self::with_formats(program, None, plan, batch)
    }

    /// Places for the FP16 path: buffer `i` holds `formats[i]` elements.
    pub(super) fn with_formats(
        program: &'a Program,
        formats: Option<&'a [Format]>,
        plan: &'a Arena,
        batch: usize,
    ) -> Result<Self, LowerError> {
        let bad = |message: String| Err(LowerError::Plan(message));
        if plan.offsets.len() != program.buffers.len() {
            return bad(format!(
                "{} offsets for {} buffers",
                plan.offsets.len(),
                program.buffers.len()
            ));
        }
        let mut end = 0u64;
        for (i, offset) in plan.offsets.iter().enumerate() {
            let id = BufferId(u32::try_from(i).unwrap_or(u32::MAX));
            let bytes = program.buffer_bytes(id, batch) / 4
                * formats.map_or(4, |f| f.get(i).map_or(4, |f| f.bytes()));
            let stop = offset.checked_add(bytes);
            if offset % 8 != 0 || stop.is_none_or(|s| s > plan.total_bytes) {
                return bad(format!(
                    "buffer {i} at byte {offset} of {bytes} is unaligned or does not fit the {} byte arena",
                    plan.total_bytes
                ));
            }
            end = end.max(stop.unwrap_or(u64::MAX));
        }
        Ok(Self {
            program,
            formats,
            plan,
            batch,
            arena_bytes: end,
        })
    }

    pub(super) fn desc(&self, id: BufferId) -> crate::net::BufferDesc {
        self.program.buffers[id.0 as usize]
    }

    /// The strides of buffer `id`.
    pub(super) fn layout(&self, id: BufferId) -> Layout {
        let b = self.desc(id);
        Layout {
            pix: b.c,
            img: b.rows * b.c,
        }
    }

    /// The whole buffer for the batch.
    pub(super) fn whole(&self, id: BufferId) -> Span {
        let b = self.desc(id);
        Span {
            byte: self.plan.offsets[id.0 as usize],
            len: self.batch * b.rows * b.c,
        }
    }

    /// Bytes per element of buffer `id`.
    pub(super) fn element_bytes(&self, id: BufferId) -> u64 {
        self.formats
            .and_then(|f| f.get(id.0 as usize))
            .map_or(4, |f| f.bytes())
    }

    /// `view`: from its first element to the end of its buffer.
    pub(super) fn view(&self, view: View) -> Span {
        let whole = self.whole(view.buf);
        let skip = view.row_off * self.desc(view.buf).c + view.c_off;
        Span {
            byte: whole.byte + self.element_bytes(view.buf) * skip as u64,
            len: whole.len - skip,
        }
    }
}

pub(super) fn operand(at: &Places<'_>, pool: &mut Spans, view: View) -> Operand {
    Operand {
        slot: pool.slot(at.view(view)),
        layout: at.layout(view.buf),
    }
}

pub(super) fn window_op(at: &Places<'_>, roles: Roles<'_>, w: &Window) -> WindowOp {
    WindowOp {
        mode: w.mode,
        shape: w.shape(at.batch),
        src: operand(at, roles.read, w.src),
        dst: operand(at, roles.write, w.dst),
    }
}

pub(super) fn max_blur_op(at: &Places<'_>, roles: Roles<'_>, m: &MaxBlur) -> MaxBlurOp {
    MaxBlurOp {
        shape: MapShape {
            batch: at.batch,
            h: m.in_hw.0,
            w: m.in_hw.1,
            c: m.src.c,
        },
        src: operand(at, roles.read, m.src),
        weight: m.weight,
        dst: operand(at, roles.write, m.dst),
    }
}

pub(super) fn lower_step(
    at: &Places<'_>,
    pools: &mut Pools,
    (index, step): (usize, &Step),
) -> Result<Op, LowerError> {
    Ok(match step {
        Step::First(f) => Op::First(first(at, Roles::f32(pools), f)),
        Step::Conv(c) => Op::Conv(conv_op(at, Roles::f32(pools), c)),
        Step::MaxPool5(p) => Op::Pool(pool_op(at, Roles::f32(pools), p, false)),
        Step::Upsample2(p) => Op::Pool(pool_op(at, Roles::f32(pools), p, true)),
        Step::MaxBlur(m) => Op::MaxBlur(max_blur_op(at, Roles::f32(pools), m)),
        Step::Window(w) => Op::Window(window_op(at, Roles::f32(pools), w)),
        Step::Attn(a) => Op::Attn(attn(at, Roles::f32(pools), a)),
        Step::Decode(d) => Op::Decode(decode(at, pools, d)?),
        Step::Linear(l) => Op::Linear(linear(at, Roles::f32(pools), index, l)?),
        Step::LayerNorm(n) => Op::LayerNorm(layer_norm(at, Roles::f32(pools), index, n)?),
        Step::Gelu(g) => Op::Gelu(gelu(at, Roles::f32(pools), index, g)?),
        Step::Rope(r) => Op::Rope(rope(at, Roles::f32(pools), r)),
        Step::Sdpa(a) => Op::Sdpa(sdpa(at, Roles::f32(pools), a)),
        Step::AddRows(r) => Op::Rows(rows(at, Roles::f32(pools), r, true)),
        Step::SetRows(r) => Op::Rows(rows(at, Roles::f32(pools), r, false)),
        Step::L2Norm(n) => Op::L2Norm(l2_norm(at, pools, index, n)?),
        Step::Transpose(t) => Op::Transpose(transpose(at, Roles::f32(pools), index, t)?),
        Step::GlobalPool(p) => Op::AvgPool(avg_pool(at, Roles::f32(pools), p)),
        Step::Softmax(x) => Op::Softmax(softmax(at, pools, index, x)?),
        Step::Dfl(d) => Op::Dfl(dfl(at, pools, d)),
        Step::ObbDecode(d) => Op::ObbDecode(obb_decode(at, pools, d)),
        Step::ObbNms(n) => Op::ObbNms(obb_nms(at, pools, n)?),
        Step::Prelu(p) => Op::Prelu(prelu(at, &mut pools.f32_write, p)),
        Step::MapLinear(l) => Op::Linear(map_linear(at, pools, index, l)?),
        Step::LoadValues(l) => Op::Load(load(at, &mut pools.f32_write, l)),
        Step::BoxDecode(d) => Op::BoxDecode(box_decode(at, pools, d)),
        Step::AnchorDecode(d) => Op::Anchor(anchor_decode(at, pools, d)),
        Step::Nms(n) => Op::Nms(nms(at, pools, n)),
        Step::ConvT2(t) => Op::ConvT2(convt2(at, pools, t)),
        Step::RowsExtra(r) => Op::RowsExtra(rows_extra(at, pools, r)),
        Step::Keypoints(k) => Op::Keypoints(keypoints(at, pools, k)),
        Step::Masks(m) => Op::Masks(masks(at, pools, m)),
        Step::ChannelScale(c) => Op::Scale(scale(at, Roles::f32(pools), c)),
        Step::Gather(g) => Op::Gather(gather(at, pools, g)),
        Step::PoolEot(p) => Op::Eot(eot(at, pools, p)),
    })
}

/// The bytes a product's operand addresses must be a multiple of: cudakit's `MATMUL_ALIGNMENT`.
pub(super) const MATMUL_ALIGNMENT: u64 = 16;

pub(super) fn refuse(step: usize, reason: &'static str) -> LowerError {
    LowerError::Unsupported { step, reason }
}

/// Fails unless `view` is its whole buffer over `rows` tokens: the norm and GELU launchers take
/// contiguous rows and know nothing of strides.
pub(super) fn whole_buffer(
    at: &Places<'_>,
    step: usize,
    view: View,
    rows: usize,
) -> Result<(), LowerError> {
    let b = at.desc(view.buf);
    if view.c_off == 0 && view.c == b.c && view.row_off == 0 && rows == b.rows {
        Ok(())
    } else {
        Err(refuse(
            step,
            "a norm, GELU or transpose launcher takes a whole buffer, not a channel or row range",
        ))
    }
}

pub(super) fn first(at: &Places<'_>, roles: Roles<'_>, f: &FirstConv) -> FirstOp {
    FirstOp {
        shape: ConvShape {
            batch: at.batch,
            h: f.in_hw.0,
            w: f.in_hw.1,
            c_in: 3,
            c_out: f.dst.c,
            k: f.k,
            stride: f.stride,
            pad: f.pad,
        },
        weight: f.weight,
        bias: f.bias,
        wc: f.wc,
        act: f.act,
        centred: f.centred,
        dst: operand(at, &mut *roles.write, f.dst),
    }
}

pub(super) fn conv_op(at: &Places<'_>, roles: Roles<'_>, c: &Conv) -> ConvOp {
    ConvOp {
        depthwise: c.kind == ConvKind::Depthwise,
        shape: ConvShape {
            batch: at.batch,
            h: c.in_hw.0,
            w: c.in_hw.1,
            c_in: c.src.c,
            c_out: c.dst.c,
            k: c.k,
            stride: c.stride,
            pad: c.pad,
        },
        src: operand(at, &mut *roles.read, c.src),
        residual: c.residual.map(|r| operand(at, &mut *roles.read, r)),
        weight: c.weight,
        bias: c.bias,
        wc: c.wc,
        act: c.act,
        dst: operand(at, &mut *roles.write, c.dst),
    }
}

pub(super) fn pool_op(at: &Places<'_>, roles: Roles<'_>, p: &Pool, upsample: bool) -> PoolOp {
    PoolOp {
        upsample,
        shape: MapShape {
            batch: at.batch,
            h: p.in_hw.0,
            w: p.in_hw.1,
            c: p.src.c,
        },
        src: operand(at, &mut *roles.read, p.src),
        dst: operand(at, &mut *roles.write, p.dst),
    }
}

pub(super) fn attn(at: &Places<'_>, roles: Roles<'_>, a: &Attn) -> AttnOp {
    AttnOp {
        shape: AttnShape {
            batch: at.batch,
            tokens: a.hw.0 * a.hw.1,
            heads: a.heads,
            key_dim: a.key_dim,
            head_dim: a.head_dim,
            scale: a.scale,
        },
        qkv: operand(at, &mut *roles.read, a.qkv),
        ctx: operand(at, &mut *roles.write, a.ctx),
        v: operand(at, &mut *roles.write, a.v_out),
    }
}

fn decode(at: &Places<'_>, pools: &mut Pools, d: &Decode) -> Result<DecodeOp, LowerError> {
    let b = &d.buffers;
    let dims = DecodeDims {
        batch: at.batch,
        anchors: d.anchors,
        nc: d.nc,
        k: d.k,
    };
    let sizes = |n| TopkSizes::new(at.batch, n, d.k);
    let (first_keys, second_keys) = (
        sizes(d.anchors).map_err(|e| LowerError::Plan(e.to_string()))?,
        sizes(d.k * d.nc).map_err(|e| LowerError::Plan(e.to_string()))?,
    );
    let scratch = at.whole(b.scratch);
    let keys = [first_keys.partial, second_keys.partial];
    if (keys[0] + keys[1]) as u64 * 8 > scratch.len as u64 * 4 {
        return Err(LowerError::Plan(format!(
            "the decode's scratch buffer holds {} bytes, its top-k keys need {}",
            scratch.len * 4,
            (keys[0] + keys[1]) * 8
        )));
    }
    let partial = [
        Span {
            byte: scratch.byte,
            len: keys[0],
        },
        Span {
            byte: scratch.byte + 8 * keys[0] as u64,
            len: keys[1],
        },
    ];
    let whole_f32 = |pool: &mut Spans, id| pool.slot(at.whole(id));
    let rw_f32 = |pools: &mut Pools, id| Rw {
        write: whole_f32(&mut pools.f32_write, id),
        read: whole_f32(&mut pools.f32_read, id),
    };
    let rw_u32 = |pools: &mut Pools, id| Rw {
        write: pools.u32_write.slot(at.whole(id)),
        read: pools.u32_read.slot(at.whole(id)),
    };
    Ok(DecodeOp {
        dims,
        levels: d.levels,
        cls: whole_f32(&mut pools.f32_read, d.cls),
        boxes: whole_f32(&mut pools.f32_read, d.boxes),
        best: rw_f32(pools, b.best),
        best_index: pools.u32_write.slot(at.whole(b.best_index)),
        partial_first: pools.u64_write.slot(partial[0]),
        sel1: rw_u32(pools, b.sel1),
        cand: rw_f32(pools, b.cand),
        partial_second: pools.u64_write.slot(partial[1]),
        sel2: rw_u32(pools, b.sel2),
        rows: whole_f32(&mut pools.f32_write, b.rows),
        form: d.form,
    })
}

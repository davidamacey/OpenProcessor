//! A [`Program`] in FP16 on a card: which buffers hold FP16 and which FP32, the casts between them,
//! the scratch the attention needs, and the weights' formats (card P2.3, the device lowering).
//!
//! The host FP16 runner keeps every activation as an FP32 word that holds an FP16 value, so the same
//! views and arena offsets serve both precisions. The device holds FP16 as two bytes, so a buffer has
//! a [`Format`], and a kernel reads and writes one format only. [`Fp16Program::new`] decides them:
//!
//! - **FP16 steps** are the first layer, the convolutions (dense on the tensor cores, depthwise), the
//!   max pool, the max-blur pool, the `PReLU`, the upsample and the attention, and the steps of the
//!   sequence and squeeze-excite families: the pooling window, the gate product, GELU, layer norm,
//!   rotary embedding, scaled dot-product attention and the row tables, always, and the linear layer
//!   (cuBLASLt with FP16 operands and FP32 accumulation) and the global average pool when
//!   everything that reads their result is an FP16 step ([`island_steps`]). Everything else is the
//!   FP32 island of the heads (decode, DFL, softmax, NMS, masks, ...), and so is a linear layer or
//!   pool a head reads (the class head, whose bias holds minus `1e30`, and the softmax after it):
//!   the same launchers as the FP32 path.
//! - A buffer that only FP16 steps touch is FP16; one that only island steps touch (and the
//!   program's output) is FP32. A buffer both touch is split: the island keeps the buffer, the FP16
//!   steps get a **twin** of the same shape in FP16, and a [`Cast`] copies the region the FP16 steps
//!   wrote from the twin into the buffer just before its first island step. The FP32 buffer is the
//!   "f32 island scratch" the card asks for; it takes arena space only while the island lives.
//! - The attention takes the form its shape allows ([`attention_form`], as the host runner): the fused
//!   kernel, the two-product form (three FP16 scratch buffers and a zero bias), or the FP32 kernel on
//!   FP32 scratch between two casts.
//! - A cast to FP32 flags a value that is not finite and a cast to FP16 one that does not fit, in the
//!   one overflow word of the pass; the caller reruns such a batch in FP32.
//!
//! The rewritten program is an ordinary [`Program`] (its steps name the twins and scratch), so its
//! lifetimes, validation and the island's lowering are the existing ones; the casts and the scratch
//! touches are added by [`Fp16Program::lifetimes`].

use super::program::conv_out;
use super::{
    Attn, BufferDesc, BufferId, Conv, ConvKind, Pool, Program, ProgramError, Step, View, WeightId,
};
use crate::shape::AttnShape;

/// The precision of the activations a forward pass keeps in the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Precision {
    /// FP32 everywhere: the reference.
    Fp32,
    /// FP16 activations for the steps that have FP16 kernels (the tensor-core convolution, the
    /// pools, the upsample and the attention); the heads stay FP32 behind casts.
    Fp16,
}

impl Precision {
    /// The name the command line and the plan use.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
        }
    }
}

/// The element format of a buffer or weight on the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    /// FP16 bits, two bytes.
    F16,
    /// FP32, four bytes.
    F32,
}

impl Format {
    /// Bytes per element.
    #[must_use]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// A copy between two views of equal channels in different formats, run just before step `at`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cast {
    /// The index of the step it precedes; the program's step count for a cast after the last step.
    pub at: usize,
    /// The format written.
    pub to: Format,
    /// The view read.
    pub src: View,
    /// The view written.
    pub dst: View,
    /// Pixels per image (rows from each view's first row).
    pub pixels: usize,
}

/// How an FP16 attention step is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnForm {
    /// The fused kernel (arm B): key dimension 32, value dimension 64.
    Flash,
    /// Two tensor-core products and a softmax (arm A): tokens and key dimension multiples of 8.
    Gemm,
    /// The FP32 kernel between two casts.
    Island,
}

/// The form of the attention of `shape`: the rule of the host FP16 runner and the device's.
#[must_use]
pub fn attention_form(shape: &AttnShape) -> AttnForm {
    if shape.key_dim == 32 && shape.head_dim == 64 {
        AttnForm::Flash
    } else if shape.tokens.is_multiple_of(8) && shape.key_dim.is_multiple_of(8) {
        AttnForm::Gemm
    } else {
        AttnForm::Island
    }
}

/// The scratch of one two-product attention step: the scores and the probabilities (`heads * tokens^2`
/// FP16 values per image) and the transposed values (`heads * head_dim * tokens`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnScratch {
    /// The step.
    pub step: usize,
    /// The scores.
    pub scores: BufferId,
    /// The probabilities.
    pub probs: BufferId,
    /// The transposed values.
    pub vt: BufferId,
}

/// Why a program has no FP16 form.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Fp16Error {
    /// The program is not valid.
    #[error(transparent)]
    Program(#[from] ProgramError),
    /// A dense convolution reads a channel count or weight stride that is not a multiple of 8: the
    /// tensor-core kernel copies 16-byte rows.
    #[error(
        "step {step}: a tensor-core convolution reads a multiple of 8 channels, not {c_in} (weight stride {wc})"
    )]
    ConvInput {
        /// The step.
        step: usize,
        /// Input channels.
        c_in: usize,
        /// The weights' channel stride.
        wc: usize,
    },
    /// An FP16 step reads a buffer that an island step wrote first, or no FP16 step wrote the
    /// buffer an island step reads: there is no cast in that direction.
    #[error("buffer {buffer}: FP16 steps and island steps touch it in an order with no cast")]
    Interleaved {
        /// The buffer.
        buffer: u32,
    },
    /// A linear layer on the tensor cores reads and writes whole 16-byte rows: a multiple of 8
    /// channels.
    #[error(
        "step {step}: an FP16 product reads {k} channels and writes {n}, both must be multiples of 8"
    )]
    ProductWidth {
        /// The step.
        step: usize,
        /// Channels read.
        k: usize,
        /// Channels written.
        n: usize,
    },
    /// A weight is read by a dense convolution and by a step that wants FP32.
    #[error("weight {weight} is read in two formats")]
    WeightFormat {
        /// The weight.
        weight: u32,
    },
}

/// A program rewritten for FP16 on a card.
#[derive(Debug, Clone, PartialEq)]
pub struct Fp16Program {
    /// The rewritten program: buffers extended with the twins and scratch, the FP16 steps naming
    /// twins, the attention that runs in FP32 naming its FP32 scratch.
    pub program: Program,
    /// The format of every buffer of [`Self::program`].
    pub formats: Vec<Format>,
    /// The format of every weight: FP16 for the dense and first-layer convolutions, else FP32.
    pub weight_formats: Vec<Format>,
    /// The casts, in the order they run (by [`Cast::at`], then as listed).
    pub casts: Vec<Cast>,
    /// The scratch of the two-product attention steps.
    pub scratch: Vec<AttnScratch>,
    /// The zero-bias length the two-product attention needs (0 when there is none).
    pub zeros: usize,
    /// For each step of [`Self::program`], whether it is an FP16 step (its operands are FP16
    /// buffers) rather than an island step with FP32 buffers.
    pub fp16_steps: Vec<bool>,
    /// Whether a linear layer followed by a GELU of its output may lower to one cuBLASLt product
    /// with the GELU epilogue ([`Self::with_gelu_epilogue`]).
    pub gelu_epilogue: bool,
}

/// One use of a buffer by an FP16 operand: its view and, for a write, the pixels written.
struct Operand<'a> {
    view: &'a mut View,
    written: Option<usize>,
}

fn pixels_of(hw: (usize, usize), k: usize, stride: usize, pad: usize) -> usize {
    conv_out(hw, k, stride, pad, 0).map_or(0, |(h, w)| h * w)
}

/// The FP16 operands of `step` (empty for an island step).
fn operands(step: &mut Step) -> Vec<Operand<'_>> {
    match step {
        Step::First(f) => {
            let px = pixels_of(f.in_hw, f.k, f.stride, f.pad);
            vec![Operand {
                view: &mut f.dst,
                written: Some(px),
            }]
        }
        Step::Conv(c) => {
            let px = pixels_of(c.in_hw, c.k, c.stride, c.pad);
            let mut v = vec![
                Operand {
                    view: &mut c.src,
                    written: None,
                },
                Operand {
                    view: &mut c.dst,
                    written: Some(px),
                },
            ];
            v.extend(c.residual.as_mut().map(|r| Operand {
                view: r,
                written: None,
            }));
            v
        }
        Step::MaxPool5(p) => pool_operands(p, 1),
        Step::Upsample2(p) => pool_operands(p, 4),
        Step::MaxBlur(m) => {
            let px =
                ((m.in_hw.0.saturating_sub(2)) / 2 + 1) * ((m.in_hw.1.saturating_sub(2)) / 2 + 1);
            vec![
                Operand {
                    view: &mut m.src,
                    written: None,
                },
                Operand {
                    view: &mut m.dst,
                    written: Some(px),
                },
            ]
        }
        Step::Prelu(p) => vec![Operand {
            view: &mut p.x,
            written: Some(p.hw.0 * p.hw.1),
        }],
        Step::Attn(a) => attn_operands(a),
        other => sequence_operands(other),
    }
}

/// The FP16 operands of the steps of the sequence and squeeze-excite families (empty for any other).
fn sequence_operands(step: &mut Step) -> Vec<Operand<'_>> {
    match step {
        Step::Window(w) => {
            let px = w.shape(1).out_size().map_or(0, |(h, w)| h * w);
            vec![
                Operand {
                    view: &mut w.src,
                    written: None,
                },
                Operand {
                    view: &mut w.dst,
                    written: Some(px),
                },
            ]
        }
        Step::GlobalPool(p) => vec![
            Operand {
                view: &mut p.src,
                written: None,
            },
            Operand {
                view: &mut p.dst,
                written: Some(1),
            },
        ],
        Step::ChannelScale(c) => {
            let px = c.hw.0 * c.hw.1;
            vec![
                Operand {
                    view: &mut c.x,
                    written: Some(px),
                },
                Operand {
                    view: &mut c.gate,
                    written: None,
                },
            ]
        }
        Step::Gelu(g) => vec![Operand {
            view: &mut g.x,
            written: Some(g.rows),
        }],
        Step::LayerNorm(n) => vec![
            Operand {
                view: &mut n.src,
                written: None,
            },
            Operand {
                view: &mut n.dst,
                written: Some(n.rows),
            },
        ],
        Step::Rope(r) => vec![Operand {
            view: &mut r.x,
            written: Some(r.rows),
        }],
        Step::Sdpa(a) => vec![
            Operand {
                view: &mut a.q,
                written: None,
            },
            Operand {
                view: &mut a.k,
                written: None,
            },
            Operand {
                view: &mut a.v,
                written: None,
            },
            Operand {
                view: &mut a.out,
                written: Some(a.lq),
            },
        ],
        Step::AddRows(r) | Step::SetRows(r) => vec![Operand {
            view: &mut r.x,
            written: Some(r.rows),
        }],
        other => product_operands(other),
    }
}

/// The FP16 operands of the products and the transpose over tokens (empty for any other step).
fn product_operands(step: &mut Step) -> Vec<Operand<'_>> {
    match step {
        Step::Transpose(t) => {
            let tokens = t.src.c;
            vec![
                Operand {
                    view: &mut t.src,
                    written: None,
                },
                Operand {
                    view: &mut t.dst,
                    written: Some(tokens),
                },
            ]
        }
        Step::Linear(l) => {
            let mut v = vec![
                Operand {
                    view: &mut l.src,
                    written: None,
                },
                Operand {
                    view: &mut l.dst,
                    written: Some(l.rows),
                },
            ];
            // The residual is the product's own output: it follows `dst` to its twin.
            v.extend(l.residual.as_mut().map(|r| Operand {
                view: r,
                written: None,
            }));
            v
        }
        _ => Vec::new(),
    }
}

fn pool_operands(p: &mut Pool, out_scale: usize) -> Vec<Operand<'_>> {
    let px = out_scale * p.in_hw.0 * p.in_hw.1;
    vec![
        Operand {
            view: &mut p.src,
            written: None,
        },
        Operand {
            view: &mut p.dst,
            written: Some(px),
        },
    ]
}

fn attn_operands(a: &mut Attn) -> Vec<Operand<'_>> {
    let px = a.hw.0 * a.hw.1;
    vec![
        Operand {
            view: &mut a.qkv,
            written: None,
        },
        Operand {
            view: &mut a.ctx,
            written: Some(px),
        },
        Operand {
            view: &mut a.v_out,
            written: Some(px),
        },
    ]
}

fn attn_shape(a: &Attn) -> AttnShape {
    AttnShape {
        batch: 1,
        tokens: a.hw.0 * a.hw.1,
        heads: a.heads,
        key_dim: a.key_dim,
        head_dim: a.head_dim,
        scale: a.scale,
    }
}

/// Whether a step is an FP16 step: `island` says that an attention in the island form, or a linear
/// layer or pool a head reads, is not (once rewritten).
fn is_fp16(step: &Step, island: bool) -> bool {
    match step {
        Step::First(_)
        | Step::Conv(_)
        | Step::MaxPool5(_)
        | Step::Upsample2(_)
        | Step::MaxBlur(_)
        | Step::Prelu(_)
        | Step::Window(_)
        | Step::ChannelScale(_)
        | Step::Gelu(_)
        | Step::LayerNorm(_)
        | Step::Rope(_)
        | Step::Sdpa(_)
        | Step::AddRows(_)
        | Step::SetRows(_)
        | Step::Transpose(_) => true,
        Step::Attn(_) | Step::Linear(_) | Step::GlobalPool(_) => !island,
        _ => false,
    }
}

/// The steps with no FP16 form at all: every other step either is one or follows the readers of its
/// result.
fn has_fp16_form(step: &Step) -> bool {
    is_fp16(step, false)
}

/// For each step whether it is an island step because of what reads its result: a linear layer or a
/// global pool is computed in FP16 only when every step that reads its output is an FP16 step, and
/// a program's output is FP32 (an FP16 step between a producer and an island reader, such as the GELU
/// between a block's two products, makes the producer's result its own input and keeps it FP16). A class head (a linear layer into a softmax, or into the program's
/// output) therefore keeps its FP32 weights, its FP32 bias (a pad logit of minus `1e30` is no FP16
/// value) and its FP32 product, and so does the pool and the linear layer ahead of it in a
/// classification tail; the layers of the trunk before them are FP16.
#[must_use]
pub fn island_steps(program: &Program) -> Vec<bool> {
    let mut wants_f32 = vec![false; program.buffers.len()];
    wants_f32[program.output.0 as usize] = true;
    let mut island = vec![false; program.steps.len()];
    for (index, step) in program.steps.iter().enumerate().rev() {
        let (src, dst) = match step {
            Step::Linear(l) => (Some(l.src.buf), l.dst.buf),
            Step::GlobalPool(p) => (Some(p.src.buf), p.dst.buf),
            other => {
                if has_fp16_form(other) {
                    // The step makes its result in FP16 (a cast takes it to FP32 for a reader that
                    // wants FP32), so what wrote the buffer before it is read by an FP16 step.
                    let mut fp16 = *other;
                    for op in operands(&mut fp16)
                        .into_iter()
                        .filter(|op| op.written.is_some())
                    {
                        wants_f32[op.view.buf.0 as usize] = false;
                    }
                } else {
                    for id in other.buffers() {
                        wants_f32[id.0 as usize] = true;
                    }
                }
                continue;
            }
        };
        if wants_f32[dst.0 as usize] {
            island[index] = true;
            // The FP32 reading of `src` reaches back to the step that wrote it only when that is
            // all `src` is for (the pool ahead of a class head): a buffer other FP16 steps also
            // read and write (a residual stream a head projects out of) is read through a cast
            // of its twin, which keeps its FP16 steps, instead of turning the steps that update it
            // into islands that an FP16 layer norm between them could not follow.
            if let Some(src) = src.filter(|s| steps_touching(program, *s) <= 2) {
                wants_f32[src.0 as usize] = true;
            }
        }
    }
    island
}

/// How many steps read or write `buffer`.
fn steps_touching(program: &Program, buffer: BufferId) -> usize {
    program
        .steps
        .iter()
        .filter(|s| s.buffers().contains(&buffer))
        .count()
}

/// The region of a buffer the FP16 steps wrote: channels `c0..c1`, rows `r0..r1`.
#[derive(Debug, Clone, Copy)]
struct Written {
    c: (usize, usize),
    r: (usize, usize),
}

impl Written {
    fn of(view: &View, pixels: usize) -> Self {
        Self {
            c: (view.c_off, view.c_off + view.c),
            r: (view.row_off, view.row_off + pixels),
        }
    }

    fn join(self, other: Self) -> Self {
        Self {
            c: (self.c.0.min(other.c.0), self.c.1.max(other.c.1)),
            r: (self.r.0.min(other.r.0), self.r.1.max(other.r.1)),
        }
    }

    fn view(self, buf: BufferId) -> View {
        View {
            buf,
            c_off: self.c.0,
            c: self.c.1 - self.c.0,
            row_off: self.r.0,
        }
    }
}

/// What the steps do to one buffer.
#[derive(Debug, Default, Clone)]
struct Touches {
    /// The first and last FP16 use, by step index (casts count at their `at`).
    fp16: Option<(usize, usize)>,
    /// The first and last island use.
    island: Option<(usize, usize)>,
    /// What FP16 steps wrote.
    written: Option<Written>,
    /// The program's input values fill the buffer ([`Step::LoadValues`]): the one island result an FP16
    /// step may read, through a cast to FP16.
    loaded: bool,
}

impl Touches {
    fn fp16_at(&mut self, at: usize) {
        self.fp16 = Some(self.fp16.map_or((at, at), |(a, b)| (a.min(at), b.max(at))));
    }

    fn island_at(&mut self, at: usize) {
        self.island = Some(
            self.island
                .map_or((at, at), |(a, b)| (a.min(at), b.max(at))),
        );
    }

    fn wrote(&mut self, w: Written) {
        self.written = Some(self.written.map_or(w, |old| old.join(w)));
    }
}

impl Fp16Program {
    /// The FP16 form of `program`.
    ///
    /// # Errors
    ///
    /// [`Fp16Error`] for an invalid program, a step with no FP16 form (the pooling window), a dense
    /// convolution that reads a channel count that is not a multiple of 8, buffers touched in an
    /// order the casts cannot serve, or a weight wanted in two formats.
    pub fn new(program: &Program) -> Result<Self, Fp16Error> {
        program.validate()?;
        let mut out = Self {
            program: program.clone(),
            formats: vec![Format::F32; program.buffers.len()],
            weight_formats: vec![Format::F32; program.weights.len()],
            casts: Vec::new(),
            scratch: Vec::new(),
            zeros: 0,
            fp16_steps: Vec::new(),
            gelu_epilogue: false,
        };
        let island = out.prepare(program)?;
        out.assign_weights(&island)?;
        out.split_buffers(&island)?;
        out.fp16_steps = program
            .steps
            .iter()
            .zip(&island)
            .map(|(step, island)| is_fp16(step, *island))
            .collect();
        out.casts.sort_by_key(|c| c.at);
        Ok(out)
    }

    /// Lets the lowering run a linear layer and the GELU that follows it as one cuBLASLt product
    /// with `CUBLASLT_EPILOGUE_GELU_BIAS` (cuBLAS 13.5, `cublasLtEpilogue_t`).
    ///
    /// That GELU is the tanh approximation, while the program's [`Step::Gelu`] is the exact erf
    /// form, so the fused forward is not bit-compatible with the unfused one: a model opts in only
    /// where its own FP16 bars hold with it (plan 12, card F6).
    #[must_use]
    pub fn with_gelu_epilogue(mut self, on: bool) -> Self {
        self.gelu_epilogue = on;
        self
    }

    /// Checks every step, adds the attention's scratch and returns the island steps: the
    /// attentions that run in FP32 and the linear layers and pools a head reads
    /// ([`island_steps`]).
    fn prepare(&mut self, program: &Program) -> Result<Vec<bool>, Fp16Error> {
        let mut island = island_steps(program);
        for (index, step) in program.steps.iter().enumerate() {
            match step {
                Step::Conv(c) if c.kind == ConvKind::Dense => check_dense(index, c)?,
                Step::Linear(l) if !island[index] => check_product(index, l)?,
                Step::Attn(a) => match attention_form(&attn_shape(a)) {
                    AttnForm::Flash => {}
                    AttnForm::Gemm => self.add_gemm_scratch(index, a),
                    AttnForm::Island => {
                        island[index] = true;
                        self.add_island_attn(index, a);
                    }
                },
                _ => {}
            }
        }
        Ok(island)
    }

    fn add_buffer(&mut self, desc: BufferDesc, format: Format) -> BufferId {
        self.program.buffers.push(desc);
        self.formats.push(format);
        BufferId(u32::try_from(self.program.buffers.len() - 1).unwrap_or(u32::MAX))
    }

    fn add_gemm_scratch(&mut self, step: usize, a: &Attn) {
        let n = a.hw.0 * a.hw.1;
        let scores = BufferDesc {
            rows: a.heads * n,
            c: n,
        };
        let vt = BufferDesc {
            rows: a.heads * a.head_dim,
            c: n,
        };
        let scratch = AttnScratch {
            step,
            scores: self.add_buffer(scores, Format::F16),
            probs: self.add_buffer(scores, Format::F16),
            vt: self.add_buffer(vt, Format::F16),
        };
        self.scratch.push(scratch);
        self.zeros = self.zeros.max(n.max(a.head_dim));
    }

    /// Runs the FP32 attention kernel on whole FP32 buffers between a cast in and two casts out.
    fn add_island_attn(&mut self, step: usize, a: &Attn) {
        let tokens = a.hw.0 * a.hw.1;
        let whole = |fp: &mut Self, c: usize| {
            let id = fp.add_buffer(BufferDesc { rows: tokens, c }, Format::F32);
            View {
                buf: id,
                c_off: 0,
                c,
                row_off: 0,
            }
        };
        let (qkv, ctx, v_out) = (
            whole(self, a.qkv.c),
            whole(self, a.ctx.c),
            whole(self, a.v_out.c),
        );
        if let Step::Attn(rewritten) = &mut self.program.steps[step] {
            *rewritten = Attn {
                qkv,
                ctx,
                v_out,
                ..*a
            };
        }
        let cast = |at, to, src, dst| Cast {
            at,
            to,
            src,
            dst,
            pixels: tokens,
        };
        self.casts.push(cast(step, Format::F32, a.qkv, qkv));
        self.casts.push(cast(step + 1, Format::F16, ctx, a.ctx));
        self.casts.push(cast(step + 1, Format::F16, v_out, a.v_out));
    }

    /// The weights the tensor cores read (dense and first-layer convolutions, the FP16 linear
    /// layers' weight and bias) and the FP16 layer norms' gain and bias and row tables (their
    /// kernels read FP16) are FP16; the rotary tables and every other bias stay FP32.
    fn assign_weights(&mut self, island: &[bool]) -> Result<(), Fp16Error> {
        let mut want_f16 = |weight: WeightId| self.weight_formats[weight.0 as usize] = Format::F16;
        for (index, step) in self.program.steps.iter().enumerate() {
            match step {
                Step::First(f) => want_f16(f.weight),
                Step::Conv(c) if c.kind == ConvKind::Dense => want_f16(c.weight),
                Step::Linear(l) if !island[index] => {
                    want_f16(l.weight);
                    want_f16(l.bias);
                }
                Step::LayerNorm(n) => {
                    want_f16(n.weight);
                    want_f16(n.bias);
                }
                Step::AddRows(r) | Step::SetRows(r) => want_f16(r.table),
                _ => {}
            }
        }
        // A dense weight that another step also reads as its FP32 bias or filter would be read in
        // two formats; programs give every tensor one reader, so a clash is a malformed program.
        for step in &self.program.steps {
            let f32_ids: Vec<WeightId> = match step {
                Step::First(f) => vec![f.bias],
                Step::Conv(c) if c.kind == ConvKind::Dense => vec![c.bias],
                Step::Conv(c) => vec![c.weight, c.bias],
                _ => Vec::new(),
            };
            if let Some(id) = f32_ids
                .iter()
                .find(|id| self.weight_formats[id.0 as usize] == Format::F16)
            {
                return Err(Fp16Error::WeightFormat { weight: id.0 });
            }
        }
        Ok(())
    }

    /// Gives every buffer its format, twins the ones both kinds of step touch and adds the casts.
    fn split_buffers(&mut self, island: &[bool]) -> Result<(), Fp16Error> {
        let touches = self.touches(island);
        let mut twins: Vec<Option<BufferId>> = vec![None; touches.len()];
        for (index, t) in touches.iter().enumerate() {
            let id = BufferId(u32::try_from(index).unwrap_or(u32::MAX));
            match (t.fp16, t.island) {
                (Some(_), None) => self.formats[index] = Format::F16,
                (Some((first16, _)), Some((_, last_island)))
                    if t.loaded && last_island < first16 =>
                {
                    // the program's input values filled the buffer before any FP16 step reads it: the
                    // FP16 steps read a twin, and a cast to FP16 precedes the first of them
                    if t.written.is_some() {
                        return Err(Fp16Error::Interleaved { buffer: id.0 });
                    }
                    let desc = self.program.buffers[index];
                    let twin = self.add_buffer(desc, Format::F16);
                    twins[index] = Some(twin);
                    let whole = |buf| View {
                        buf,
                        c_off: 0,
                        c: desc.c,
                        row_off: 0,
                    };
                    self.casts.push(Cast {
                        at: first16,
                        to: Format::F16,
                        src: whole(id),
                        dst: whole(twin),
                        pixels: desc.rows,
                    });
                }
                (Some((_, last)), Some((first, _))) => {
                    let Some(written) = t.written.filter(|_| last <= first) else {
                        return Err(Fp16Error::Interleaved { buffer: id.0 });
                    };
                    let twin = self.add_buffer(self.program.buffers[index], Format::F16);
                    twins[index] = Some(twin);
                    self.casts.push(Cast {
                        at: first,
                        to: Format::F32,
                        src: written.view(twin),
                        dst: written.view(id),
                        pixels: written.r.1 - written.r.0,
                    });
                }
                _ => {}
            }
        }
        self.redirect(island, &twins);
        Ok(())
    }

    /// Where FP16 steps, casts and island steps touch every buffer.
    fn touches(&mut self, island: &[bool]) -> Vec<Touches> {
        let n_steps = self.program.steps.len();
        let mut touches = vec![Touches::default(); self.program.buffers.len()];
        for (index, step) in self.program.steps.iter_mut().enumerate() {
            if is_fp16(step, island[index]) {
                for op in operands(step) {
                    let t = &mut touches[op.view.buf.0 as usize];
                    t.fp16_at(index);
                    if let Some(px) = op.written {
                        t.wrote(Written::of(op.view, px));
                    }
                }
            } else {
                for id in step.buffers() {
                    touches[id.0 as usize].island_at(index);
                }
                if let Step::LoadValues(l) = step {
                    touches[l.dst.buf.0 as usize].loaded = true;
                }
            }
        }
        for cast in &self.casts {
            let (fp16_side, island_side, written) = match cast.to {
                Format::F32 => (cast.src, cast.dst, None),
                Format::F16 => (cast.dst, cast.src, Some(cast.pixels)),
            };
            let t = &mut touches[fp16_side.buf.0 as usize];
            t.fp16_at(cast.at);
            if let Some(px) = written {
                t.wrote(Written::of(&fp16_side, px));
            }
            touches[island_side.buf.0 as usize].island_at(cast.at);
        }
        touches[self.program.output.0 as usize].island_at(n_steps);
        touches
    }

    /// Points every FP16 operand at its buffer's twin, where it has one.
    fn redirect(&mut self, island: &[bool], twins: &[Option<BufferId>]) {
        let twin_of = |buf: BufferId| twins.get(buf.0 as usize).copied().flatten();
        for (index, step) in self.program.steps.iter_mut().enumerate() {
            if is_fp16(step, island[index]) {
                for op in operands(step) {
                    if let Some(twin) = twin_of(op.view.buf) {
                        op.view.buf = twin;
                    }
                }
            }
        }
        // The FP16 side of an attention cast, and nothing else of a cast, names a twinned buffer;
        // the casts the twin split made already name their twin.
        for cast in &mut self.casts {
            let side = if cast.to == Format::F32 {
                &mut cast.src
            } else {
                &mut cast.dst
            };
            if let Some(twin) = twin_of(side.buf) {
                side.buf = twin;
            }
        }
    }

    /// The bytes of buffer `id` for `batch` images.
    #[must_use]
    pub fn buffer_bytes(&self, id: BufferId, batch: usize) -> u64 {
        self.program.buffers.get(id.0 as usize).map_or(0, |b| {
            (batch * b.rows * b.c) as u64 * self.formats[id.0 as usize].bytes()
        })
    }

    /// For each buffer the first and last step that touch it, the casts and the attention scratch
    /// included (`None` for a buffer nothing touches): what a memory plan packs by.
    #[must_use]
    pub fn lifetimes(&self) -> Vec<Option<(u32, u32)>> {
        let mut spans = self.program.lifetimes();
        let last = self.program.steps.len().saturating_sub(1);
        let mut touch = |id: BufferId, at: usize| {
            let at = u32::try_from(at.min(last)).unwrap_or(u32::MAX);
            if let Some(slot) = spans.get_mut(id.0 as usize) {
                *slot = Some(slot.map_or((at, at), |(a, b)| (a.min(at), b.max(at))));
            }
        };
        for cast in &self.casts {
            touch(cast.src.buf, cast.at);
            touch(cast.dst.buf, cast.at);
        }
        for s in &self.scratch {
            for id in [s.scores, s.probs, s.vt] {
                touch(id, s.step);
            }
        }
        spans
    }

    /// For each buffer its size in bytes for `batch` images and the first and last step that touch
    /// it: what a memory plan packs. A buffer no step touches is `(0, 0, 0)`.
    #[must_use]
    pub fn buffer_lives(&self, batch: usize) -> Vec<(u64, u32, u32)> {
        self.lifetimes()
            .iter()
            .enumerate()
            .map(|(i, span)| match span {
                Some((first, last)) => (
                    self.buffer_bytes(BufferId(u32::try_from(i).unwrap_or(u32::MAX)), batch),
                    *first,
                    *last,
                ),
                None => (0, 0, 0),
            })
            .collect()
    }

    /// Whether the program has an FP16 pooling window, global pool or gate product, which run on
    /// the `ocr16` area.
    #[must_use]
    pub fn needs_ocr16(&self) -> bool {
        self.program
            .steps
            .iter()
            .zip(&self.fp16_steps)
            .any(|(step, fp16)| {
                *fp16
                    && matches!(
                        step,
                        Step::Window(_) | Step::GlobalPool(_) | Step::ChannelScale(_)
                    )
            })
    }

    /// Whether the program has FP16 attention of a head the tensor-core kernels of the `vit16` area
    /// are built for (the lowering picks them where the views allow it).
    #[must_use]
    pub fn needs_vit16(&self) -> bool {
        self.program
            .steps
            .iter()
            .any(|step| matches!(step, Step::Sdpa(a) if crate::kernels::vit16::fits(a.head_dim, a.causal)))
    }

    /// The casts that run just before step `at` (`at` equal to the step count: after the last step).
    pub fn casts_at(&self, at: usize) -> impl Iterator<Item = &Cast> {
        self.casts.iter().filter(move |c| c.at == at)
    }

    /// The scratch of the two-product attention at `step`.
    #[must_use]
    pub fn scratch_of(&self, step: usize) -> Option<&AttnScratch> {
        self.scratch.iter().find(|s| s.step == step)
    }
}

/// A linear layer on the tensor cores reads and writes whole 16-byte rows.
fn check_product(step: usize, l: &super::vit::Linear) -> Result<(), Fp16Error> {
    if l.src.c.is_multiple_of(8) && l.dst.c.is_multiple_of(8) {
        Ok(())
    } else {
        Err(Fp16Error::ProductWidth {
            step,
            k: l.src.c,
            n: l.dst.c,
        })
    }
}

/// A dense convolution's input channels and weight stride are whole 16-byte rows.
fn check_dense(step: usize, c: &Conv) -> Result<(), Fp16Error> {
    if c.src.c.is_multiple_of(8) && c.wc.is_multiple_of(8) {
        Ok(())
    } else {
        Err(Fp16Error::ConvInput {
            step,
            c_in: c.src.c,
            wc: c.wc,
        })
    }
}

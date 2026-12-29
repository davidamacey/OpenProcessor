//! The types of a [`Program`] and its validation.

use super::anchor::AnchorDecode;
use super::heads::{Dfl, GlobalPool, ObbDecode, ObbNms, Softmax};
use super::nms::{BoxDecode, Nms};
use super::segpose::{ConvT2, Keypoints, Masks, RowsExtra};
use crate::shape::{Activation, Levels, SuppressParams, WindowMode, WindowShape};

/// A buffer of a program: an index into [`Program::buffers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferId(pub u32);

/// A weight tensor of a program: an index into [`Program::weights`], and into the weight list a
/// runner is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WeightId(pub u32);

/// What a buffer holds per image: `rows` pixels of `c` FP32 channels (four-byte words: the
/// decode's index buffers hold `u32` words in the same space).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDesc {
    /// Pixel rows per image.
    pub rows: usize,
    /// Channels, the pixel stride.
    pub c: usize,
}

/// A channel range and row range of one buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct View {
    /// The buffer.
    pub buf: BufferId,
    /// First channel.
    pub c_off: usize,
    /// Channels in the view.
    pub c: usize,
    /// First pixel row.
    pub row_off: usize,
}

/// A weight tensor's size, for validation: elements of the host list entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightDesc {
    /// Elements the tensor must have.
    pub len: usize,
}

/// Which convolution kernel a [`Conv`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvKind {
    /// `conv_nhwc_f32`: weights `[oc][ky][kx][wc]`.
    Dense,
    /// `conv_dw_f32`: weights `[ky * k + kx][wc]` over the output channels, one filter per output
    /// channel; with `dst.c = m * src.c` output channel `o` reads input channel `o / m`.
    Depthwise,
}

/// A convolution of a view into a view, with the epilogue `act(sum + bias) + residual`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv {
    /// Dense or depthwise.
    pub kind: ConvKind,
    /// The input, `in_hw` pixels of `src.c` channels.
    pub src: View,
    /// The output, `out_hw` pixels of `dst.c` channels.
    pub dst: View,
    /// A view of the output's size added after the activation.
    pub residual: Option<View>,
    /// The weights, `[oc][ky][kx][wc]` or `[ky * k + kx][wc]`.
    pub weight: WeightId,
    /// The bias, `dst.c` values.
    pub bias: WeightId,
    /// The weights' input-channel stride.
    pub wc: usize,
    /// Kernel side.
    pub k: usize,
    /// Stride.
    pub stride: usize,
    /// Padding.
    pub pad: usize,
    /// The activation.
    pub act: Activation,
    /// Input height and width.
    pub in_hw: (usize, usize),
}

/// The first convolution, reading the `uint8` input planes (`conv_first_u8_f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FirstConv {
    /// The output.
    pub dst: View,
    /// The weights `[oc][ky][kx][wc]` over 3 channels.
    pub weight: WeightId,
    /// The bias.
    pub bias: WeightId,
    /// The weights' channel stride.
    pub wc: usize,
    /// Kernel side.
    pub k: usize,
    /// Stride.
    pub stride: usize,
    /// Padding.
    pub pad: usize,
    /// The activation.
    pub act: Activation,
    /// Read the pixels as `(v - 127.5) / 255` instead of `v / 255` (a network normalised with a
    /// mean of 127.5: the scale is folded into the weights, and the zero padding then means
    /// mid-grey as it does after the normalisation).
    pub centred: bool,
    /// Input height and width.
    pub in_hw: (usize, usize),
}

/// A max pool 5x5 or an upsample by 2 of a view into a view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pool {
    /// The input, `in_hw` pixels.
    pub src: View,
    /// The output: the same size for the pool, twice for the upsample.
    pub dst: View,
    /// Input height and width.
    pub in_hw: (usize, usize),
}

/// The max-blur pool of an anti-aliased stem (`conv_maxblur_f32`): a 2 x 2 max pool at stride 1
/// and a depthwise 3 x 3 convolution at stride 2, no bias, both padded by one at the end. The
/// output is `(h - 2) / 2 + 1` by `(w - 2) / 2 + 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxBlur {
    /// The input, `in_hw` pixels.
    pub src: View,
    /// The output, the same channels.
    pub dst: View,
    /// The blur weights `[ky * 3 + kx][c]`.
    pub weight: WeightId,
    /// Input height and width.
    pub in_hw: (usize, usize),
}

/// A pooling window moved over a view into a view (`conv_window_f32`): the largest value or the
/// mean of each window (the positions past the end excluded). A 1 x 1 window is a strided pick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// The largest value or the mean.
    pub mode: WindowMode,
    /// The input, `in_hw` pixels.
    pub src: View,
    /// The output, the same channels.
    pub dst: View,
    /// Input height and width.
    pub in_hw: (usize, usize),
    /// Window height and width.
    pub window: (usize, usize),
    /// Stride down and across.
    pub stride: (usize, usize),
    /// Positions the last windows may reach past the end, down and across, each below the window.
    pub pad_end: (usize, usize),
}

impl Window {
    /// The geometry for `batch` images.
    #[must_use]
    pub fn shape(&self, batch: usize) -> WindowShape {
        WindowShape {
            batch,
            h: self.in_hw.0,
            w: self.in_hw.1,
            c: self.src.c,
            window: self.window,
            stride: self.stride,
            pad_end: self.pad_end,
        }
    }
}

/// Attention over the tokens of a map (`yolo_attn_f32`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Attn {
    /// The fused `qkv` output, `heads * (2 * key_dim + head_dim)` channels.
    pub qkv: View,
    /// The context, `heads * head_dim` channels.
    pub ctx: View,
    /// The value channels in head-major order, `heads * head_dim` channels.
    pub v_out: View,
    /// Map height and width.
    pub hw: (usize, usize),
    /// Heads.
    pub heads: usize,
    /// Query and key channels per head.
    pub key_dim: usize,
    /// Value channels per head.
    pub head_dim: usize,
    /// The query scale.
    pub scale: f32,
}

/// The buffers of the end-to-end decode besides its two inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeBuffers {
    /// Per-anchor best class probability, `[anchors][1]`.
    pub best: BufferId,
    /// Per-anchor index of that class, `[anchors][1]` `u32` words (the device's argmax writes it, and
    /// for one class the decode launches none; the host runner needs no storage for it).
    pub best_index: BufferId,
    /// First selection, `(id, bits)` words, `[2k][1]` per image.
    pub sel1: BufferId,
    /// Candidate probabilities `[k * nc][1]`.
    pub cand: BufferId,
    /// Second selection, `[2k][1]`.
    pub sel2: BufferId,
    /// The rows `[k][6]`.
    pub rows: BufferId,
    /// Scratch of the two selections (device runner): `u64` keys as word pairs.
    pub scratch: BufferId,
}

/// What the end-to-end decode writes per selected (anchor, class).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowForm {
    /// `[x1, y1, x2, y2, score, class]` from side distances `boxes` `[anchors][4]` (the detection head).
    Boxes,
    /// `[x, y, w, h, score, class, angle]` from decoded oriented boxes `boxes` `[anchors][5]` (the
    /// `OBB26` head, `obb_rows_topk_f32`).
    Oriented,
}

/// The end-to-end decode of the detection head: class probabilities `cls` `[anchors][nc]` and
/// distances `boxes` `[anchors][4]` to rows `[x1, y1, x2, y2, score, class]`, or, for the oriented
/// form, decoded boxes `[anchors][5]` to rows of seven.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decode {
    /// The class probabilities, anchors level by level.
    pub cls: BufferId,
    /// The box distances.
    pub boxes: BufferId,
    /// Classes.
    pub nc: usize,
    /// Anchors per image.
    pub anchors: usize,
    /// Rows kept, `min(300, anchors)`.
    pub k: usize,
    /// The three levels.
    pub levels: Levels,
    /// The decode's own buffers (`rows` has six or seven channels by [`Self::form`]).
    pub buffers: DecodeBuffers,
    /// Axis-aligned or oriented rows.
    pub form: RowForm,
}

/// One launch of a forward pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Step {
    /// The first layer from the input planes.
    First(FirstConv),
    /// A dense or depthwise convolution.
    Conv(Conv),
    /// The 5x5 max pool.
    MaxPool5(Pool),
    /// The max-blur pool.
    MaxBlur(MaxBlur),
    /// A pooling window: a maximum, a mean or a strided pick.
    Window(Window),
    /// The upsample by 2.
    Upsample2(Pool),
    /// Attention.
    Attn(Attn),
    /// The end-to-end decode.
    Decode(Decode),
    /// A linear layer (`cuBLASLt` with a bias epilogue).
    Linear(super::vit::Linear),
    /// Layer norm of every token.
    LayerNorm(super::vit::LayerNorm),
    /// The exact-erf GELU in place.
    Gelu(super::vit::InPlace),
    /// The half-split rotary embedding in place.
    Rope(super::vit::Rope),
    /// Attention with an online softmax.
    Sdpa(super::vit::Sdpa),
    /// A row table added to the first tokens of every image in place.
    AddRows(super::vit::Rows),
    /// A row table written into the first tokens of every image.
    SetRows(super::vit::Rows),
    /// L2 normalisation of every token.
    L2Norm(super::vit::L2Norm),
    /// The token and channel axes swapped.
    Transpose(super::vit::Transpose),
    /// The mean of a map's pixels per channel.
    GlobalPool(GlobalPool),
    /// Softmax over the channels of every token.
    Softmax(Softmax),
    /// The distribution-focal decode of the box channels.
    Dfl(Dfl),
    /// The oriented-box decode of every anchor.
    ObbDecode(ObbDecode),
    /// Rotated Fast-NMS and its rows.
    ObbNms(ObbNms),
    /// The box decode of every anchor of an axis-aligned head.
    BoxDecode(BoxDecode),
    /// The boxes and class scores of the anchor-based head of the original `YOLOv5`.
    AnchorDecode(AnchorDecode),
    /// Greedy NMS and its rows.
    Nms(Nms),
    /// The prototype head's 2x transposed convolution.
    ConvT2(ConvT2),
    /// The end-to-end rows with the extras of their anchors.
    RowsExtra(RowsExtra),
    /// The keypoint decode of every anchor.
    Keypoints(Keypoints),
    /// Instance masks of the answer's rows.
    Masks(Masks),
    /// A map times a per-channel gate, in place.
    ChannelScale(super::clip::ChannelScale),
    /// The embedding of every token id.
    Gather(super::clip::Gather),
    /// The row at the end-of-text token.
    PoolEot(super::clip::PoolEot),
    /// The per-channel `PReLU` in place.
    Prelu(super::faces::Prelu),
    /// A product over a whole feature map.
    MapLinear(super::faces::MapLinear),
    /// The program's input values copied into a buffer.
    LoadValues(super::values::LoadValues),
}

/// Why a program is not runnable.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ProgramError {
    /// A view reaches outside its buffer.
    #[error("step {step}: a view of buffer {buffer} reaches past its {what}")]
    ViewOutside {
        /// The step index.
        step: usize,
        /// The buffer index.
        buffer: u32,
        /// `channels` or `rows`.
        what: &'static str,
    },
    /// A step names a buffer or weight the program does not have.
    #[error("step {step}: unknown {what} {index}")]
    Unknown {
        /// The step index.
        step: usize,
        /// `buffer` or `weight`.
        what: &'static str,
        /// The index.
        index: u32,
    },
    /// A weight has the wrong number of elements for its step.
    #[error("step {step}: weight {index} must have {want} elements, the program declares {have}")]
    WeightLength {
        /// The step index.
        step: usize,
        /// The weight index.
        index: u32,
        /// Elements the step reads.
        want: usize,
        /// Elements declared.
        have: usize,
    },
    /// A step's geometry is degenerate or its views disagree.
    #[error("step {step}: {reason}")]
    Geometry {
        /// The step index.
        step: usize,
        /// What is wrong.
        reason: &'static str,
    },
}

/// What a program is fed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgramInput {
    /// Planar `uint8` `[batch][3][h][w]`, read by [`FirstConv`].
    Planes {
        /// Height and width.
        hw: (usize, usize),
    },
    /// Token ids, `i32` `[batch][len]`, each in `0..vocab`, read by `Gather` and `PoolEot`.
    Tokens {
        /// Ids per row.
        len: usize,
        /// The vocabulary: ids are below it.
        vocab: usize,
    },
    /// The output maps of a network trunk run elsewhere, already in the arena before step 0: the
    /// program is the tail that reads them (see [`Maps`]). It has no [`FirstConv`] and no token
    /// step.
    Maps(Maps),
    /// `f32` values `[batch][rows][c]` the caller computed, passed as little-endian bytes and copied
    /// into a buffer by the [`Step::LoadValues`](super::LoadValues) at the head of the program.
    Values {
        /// Rows per image.
        rows: usize,
        /// Channels per row.
        c: usize,
    },
}

impl ProgramInput {
    /// The bytes of one batch's input: `batch * 3 * h * w` planes, `batch * len` four-byte ids or
    /// `batch * rows * c` four-byte values; none for maps, which the trunk writes into the arena
    /// itself.
    #[must_use]
    pub fn bytes(&self, batch: usize) -> usize {
        match *self {
            Self::Planes { hw } => batch * 3 * hw.0 * hw.1,
            Self::Tokens { len, .. } => batch * len * 4,
            Self::Maps(_) => 0,
            Self::Values { rows, c } => batch * rows * c * 4,
        }
    }
}

/// The most buffers a program fed by a trunk can name ([`Maps`]): the detection heads read two
/// (class and box maps), the segmentation head four, the oriented-box head three.
pub const MAX_MAPS: usize = 8;

/// The buffers of a program that something other than a step fills before step 0: the output
/// maps of a network trunk that runs in another engine (`TensorRT`), laid out as the program's own
/// buffers (NHWC `f32`, `[batch][rows][c]` per [`BufferDesc`]). The ids are those of the program
/// the tail was cut from, so a family lowers its tail without renumbering anything.
///
/// A fixed array keeps [`ProgramInput`] `Copy`. Build one with [`Maps::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Maps {
    ids: [u32; MAX_MAPS],
    len: usize,
}

/// More maps than [`MAX_MAPS`] were named.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{given} maps named, a program is fed at most {MAX_MAPS}")]
pub struct TooManyMaps {
    /// How many were named.
    pub given: usize,
}

impl Maps {
    /// The maps `ids`, in the order the trunk's outputs are listed.
    ///
    /// # Errors
    ///
    /// [`TooManyMaps`] past [`MAX_MAPS`].
    pub fn new(ids: &[BufferId]) -> Result<Self, TooManyMaps> {
        if ids.len() > MAX_MAPS {
            return Err(TooManyMaps { given: ids.len() });
        }
        let mut raw = [0u32; MAX_MAPS];
        for (slot, id) in raw.iter_mut().zip(ids) {
            *slot = id.0;
        }
        Ok(Self {
            ids: raw,
            len: ids.len(),
        })
    }

    /// The buffers, in order.
    pub fn ids(&self) -> impl ExactSizeIterator<Item = BufferId> + '_ {
        self.ids[..self.len].iter().map(|id| BufferId(*id))
    }
}

/// A forward pass: buffers, weights and steps in launch order.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    /// The buffers, indexed by [`BufferId`].
    pub buffers: Vec<BufferDesc>,
    /// The weights' sizes, indexed by [`WeightId`].
    pub weights: Vec<WeightDesc>,
    /// The steps in launch order.
    pub steps: Vec<Step>,
    /// What the program is fed.
    pub input: ProgramInput,
    /// The buffer holding the answer.
    pub output: BufferId,
}

impl Program {
    /// Checks every step against the buffers and weights.
    ///
    /// # Errors
    ///
    /// The first [`ProgramError`] found.
    pub fn validate(&self) -> Result<(), ProgramError> {
        if let ProgramInput::Maps(maps) = self.input {
            self.check_maps(maps)?;
        }
        for (index, step) in self.steps.iter().enumerate() {
            self.check_step(index, step)?;
        }
        Ok(())
    }

    /// Every map is a buffer of the program, named once.
    fn check_maps(&self, maps: Maps) -> Result<(), ProgramError> {
        let mut seen = Vec::with_capacity(maps.ids().len());
        for id in maps.ids() {
            self.buffer(0, id)?;
            if seen.contains(&id) {
                return Err(ProgramError::Geometry {
                    step: 0,
                    reason: "a map is named twice",
                });
            }
            seen.push(id);
        }
        Ok(())
    }

    pub(super) fn buffer(&self, step: usize, id: BufferId) -> Result<&BufferDesc, ProgramError> {
        self.buffers
            .get(id.0 as usize)
            .ok_or(ProgramError::Unknown {
                step,
                what: "buffer",
                index: id.0,
            })
    }

    /// Fails unless `view` holds `pixels` rows of `view.c` channels inside its buffer.
    pub(super) fn check_view(
        &self,
        step: usize,
        view: View,
        pixels: usize,
    ) -> Result<(), ProgramError> {
        let b = self.buffer(step, view.buf)?;
        let outside = |what| ProgramError::ViewOutside {
            step,
            buffer: view.buf.0,
            what,
        };
        if view.c == 0 || view.c_off + view.c > b.c {
            return Err(outside("channels"));
        }
        if view.row_off + pixels > b.rows {
            return Err(outside("rows"));
        }
        Ok(())
    }

    pub(super) fn check_weight(
        &self,
        step: usize,
        id: WeightId,
        want: usize,
    ) -> Result<(), ProgramError> {
        let have = self
            .weights
            .get(id.0 as usize)
            .ok_or(ProgramError::Unknown {
                step,
                what: "weight",
                index: id.0,
            })?
            .len;
        if have != want {
            return Err(ProgramError::WeightLength {
                step,
                index: id.0,
                want,
                have,
            });
        }
        Ok(())
    }

    fn check_step(&self, step: usize, s: &Step) -> Result<(), ProgramError> {
        match s {
            Step::First(f) => self.check_first(step, f),
            Step::Conv(c) => self.check_conv(step, c),
            Step::MaxPool5(p) | Step::Upsample2(p) => {
                let up = matches!(s, Step::Upsample2(_));
                self.check_pool(step, p, up)
            }
            Step::MaxBlur(m) => self.check_max_blur(step, m),
            Step::Window(w) => self.check_window(step, w),
            Step::Attn(a) => self.check_attn(step, a),
            Step::Decode(d) => self.check_decode(step, d),
            Step::GlobalPool(p) => self.check_global_pool(step, p),
            Step::Softmax(x) => self.check_softmax(step, x),
            Step::Dfl(d) => self.check_dfl(step, d),
            Step::ObbDecode(d) => self.check_obb_decode(step, d),
            Step::ObbNms(n) => self.check_obb_nms(step, n),
            Step::Linear(_)
            | Step::LayerNorm(_)
            | Step::Gelu(_)
            | Step::Rope(_)
            | Step::Sdpa(_)
            | Step::AddRows(_)
            | Step::SetRows(_)
            | Step::L2Norm(_)
            | Step::Transpose(_) => self.check_vit(step, s),
            Step::BoxDecode(d) => self.check_box_decode(step, d),
            Step::AnchorDecode(d) => self.check_anchor_decode(step, d),
            Step::Nms(n) => self.check_nms(step, n),
            Step::ConvT2(t) => self.check_convt2(step, t),
            Step::RowsExtra(r) => self.check_rows_extra(step, r),
            Step::Keypoints(k) => self.check_keypoints(step, k),
            Step::Masks(m) => self.check_masks(step, m),
            Step::ChannelScale(c) => self.check_scale(step, c),
            Step::Gather(g) => self.check_gather(step, g),
            Step::PoolEot(p) => self.check_eot(step, p),
            Step::Prelu(p) => self.check_prelu(step, p),
            Step::MapLinear(l) => self.check_map_linear(step, l),
            Step::LoadValues(l) => self.check_load_values(step, l),
        }
    }

    fn check_first(&self, step: usize, f: &FirstConv) -> Result<(), ProgramError> {
        if !matches!(self.input, ProgramInput::Planes { .. }) {
            return Err(ProgramError::Geometry {
                step,
                reason: "the first layer reads planar input, the program is fed token ids or maps",
            });
        }
        let (oh, ow) = conv_out(f.in_hw, f.k, f.stride, f.pad, step)?;
        self.check_view(step, f.dst, oh * ow)?;
        self.check_weight(step, f.weight, f.dst.c * f.k * f.k * f.wc)?;
        self.check_weight(step, f.bias, f.dst.c)?;
        if f.wc < 3 {
            return Err(ProgramError::Geometry {
                step,
                reason: "the first layer reads 3 planes",
            });
        }
        if f.act == Activation::ReluAfterResidual {
            return Err(ProgramError::Geometry {
                step,
                reason: "the first layer has no residual",
            });
        }
        Ok(())
    }

    fn check_conv(&self, step: usize, c: &Conv) -> Result<(), ProgramError> {
        let (oh, ow) = conv_out(c.in_hw, c.k, c.stride, c.pad, step)?;
        self.check_view(step, c.src, c.in_hw.0 * c.in_hw.1)?;
        self.check_view(step, c.dst, oh * ow)?;
        if let Some(r) = c.residual {
            self.check_view(step, r, oh * ow)?;
            if r.c != c.dst.c {
                return Err(ProgramError::Geometry {
                    step,
                    reason: "the residual has other channels",
                });
            }
        }
        let weights = match c.kind {
            ConvKind::Dense => c.dst.c * c.k * c.k * c.wc,
            ConvKind::Depthwise => {
                if !c.dst.c.is_multiple_of(c.src.c) {
                    return Err(ProgramError::Geometry {
                        step,
                        reason: "a depthwise convolution's output channels are a multiple of its input channels",
                    });
                }
                c.k * c.k * c.wc
            }
        };
        let weight_channels = match c.kind {
            ConvKind::Dense => c.src.c,
            ConvKind::Depthwise => c.dst.c,
        };
        if c.wc < weight_channels {
            return Err(ProgramError::Geometry {
                step,
                reason: "the weight stride is below the channels the filters cover",
            });
        }
        if c.act == Activation::ReluAfterResidual && c.residual.is_none() {
            return Err(ProgramError::Geometry {
                step,
                reason: "a ReLU after the residual needs a residual",
            });
        }
        self.check_weight(step, c.weight, weights)?;
        self.check_weight(step, c.bias, c.dst.c)
    }

    fn check_pool(&self, step: usize, p: &Pool, up: bool) -> Result<(), ProgramError> {
        let (h, w) = p.in_hw;
        let out = if up { 4 * h * w } else { h * w };
        self.check_view(step, p.src, h * w)?;
        self.check_view(step, p.dst, out)?;
        if p.src.c != p.dst.c {
            return Err(ProgramError::Geometry {
                step,
                reason: "a pool keeps its channels",
            });
        }
        Ok(())
    }

    fn check_max_blur(&self, step: usize, m: &MaxBlur) -> Result<(), ProgramError> {
        let (h, w) = m.in_hw;
        if h < 2 || w < 2 {
            return Err(ProgramError::Geometry {
                step,
                reason: "the max-blur pool needs a map of at least 2 by 2",
            });
        }
        self.check_view(step, m.src, h * w)?;
        self.check_view(step, m.dst, ((h - 2) / 2 + 1) * ((w - 2) / 2 + 1))?;
        if m.src.c != m.dst.c {
            return Err(ProgramError::Geometry {
                step,
                reason: "a pool keeps its channels",
            });
        }
        self.check_weight(step, m.weight, 9 * m.src.c)
    }

    fn check_window(&self, step: usize, w: &Window) -> Result<(), ProgramError> {
        let (oh, ow) = w.shape(1).out_size().map_err(|_| ProgramError::Geometry {
            step,
            reason: "a degenerate pooling window",
        })?;
        self.check_view(step, w.src, w.in_hw.0 * w.in_hw.1)?;
        self.check_view(step, w.dst, oh * ow)?;
        if w.src.c != w.dst.c {
            return Err(ProgramError::Geometry {
                step,
                reason: "a pool keeps its channels",
            });
        }
        Ok(())
    }

    fn check_attn(&self, step: usize, a: &Attn) -> Result<(), ProgramError> {
        let tokens = a.hw.0 * a.hw.1;
        let out_c = a.heads * a.head_dim;
        self.check_view(step, a.qkv, tokens)?;
        self.check_view(step, a.ctx, tokens)?;
        self.check_view(step, a.v_out, tokens)?;
        if a.qkv.c != a.heads * (2 * a.key_dim + a.head_dim)
            || a.ctx.c != out_c
            || a.v_out.c != out_c
        {
            return Err(ProgramError::Geometry {
                step,
                reason: "attention channel counts disagree with the heads",
            });
        }
        Ok(())
    }

    fn check_decode(&self, step: usize, d: &Decode) -> Result<(), ProgramError> {
        let cls = self.buffer(step, d.cls)?;
        let boxes = self.buffer(step, d.boxes)?;
        let (box_c, row_c) = match d.form {
            RowForm::Boxes => (4, 6),
            RowForm::Oriented => (5, 7),
        };
        if cls.rows != d.anchors || cls.c != d.nc || boxes.rows != d.anchors || boxes.c != box_c {
            return Err(ProgramError::Geometry {
                step,
                reason: "the decode's inputs disagree with its sizes",
            });
        }
        let last = d.levels.offsets[2];
        if d.k == 0 || d.k > d.anchors || last >= d.anchors {
            return Err(ProgramError::Geometry {
                step,
                reason: "the decode's rows or levels do not fit its anchors",
            });
        }
        let b = &d.buffers;
        for (id, rows, c) in [
            (b.best, d.anchors, 1),
            (b.best_index, d.anchors, 1),
            (b.sel1, 2 * d.k, 1),
            (b.cand, d.k * d.nc, 1),
            (b.sel2, 2 * d.k, 1),
            (b.rows, d.k, row_c),
        ] {
            let have = self.buffer(step, id)?;
            if have.rows != rows || have.c != c {
                return Err(ProgramError::Geometry {
                    step,
                    reason: "a decode buffer has the wrong size",
                });
            }
        }
        self.buffer(step, b.scratch)?;
        Ok(())
    }
}

/// The output size of a convolution of `in_hw`, or a geometry error.
pub(super) fn conv_out(
    in_hw: (usize, usize),
    k: usize,
    stride: usize,
    pad: usize,
    step: usize,
) -> Result<(usize, usize), ProgramError> {
    let bad = ProgramError::Geometry {
        step,
        reason: "a degenerate convolution geometry",
    };
    if k == 0 || stride == 0 || in_hw.0 == 0 || in_hw.1 == 0 {
        return Err(bad);
    }
    let along = |size: usize| (size + 2 * pad).checked_sub(k).map(|v| v / stride + 1);
    match (along(in_hw.0), along(in_hw.1)) {
        (Some(h), Some(w)) => Ok((h, w)),
        _ => Err(bad),
    }
}

impl Program {
    /// The size in bytes of buffer `id` for `batch` images.
    #[must_use]
    pub fn buffer_bytes(&self, id: BufferId, batch: usize) -> u64 {
        self.buffers
            .get(id.0 as usize)
            .map_or(0, |b| (batch * b.rows * b.c * 4) as u64)
    }

    /// The suppression settings the program was built with (the model's own floor, overlap threshold,
    /// class rule and all the rows it keeps), from its axis-aligned NMS step; `None` when it has
    /// none (an end-to-end head keeps its top rows with no suppression, a classifier none at all).
    #[must_use]
    pub fn suppression(&self) -> Option<SuppressParams> {
        self.steps.iter().find_map(|step| match step {
            Step::Nms(n) => Some(SuppressParams {
                rule: n.rule,
                max_det: u32::try_from(n.k).unwrap_or(u32::MAX),
            }),
            _ => None,
        })
    }

    /// For each buffer its size in bytes for `batch` images and the first and last step that
    /// touch it ([`Self::lifetimes`]): what a memory plan packs. A buffer no step touches is
    /// `(0, 0, 0)`.
    #[must_use]
    pub fn buffer_lives(&self, batch: usize) -> Vec<(u64, u32, u32)> {
        self.lifetimes()
            .iter()
            .enumerate()
            .map(|(i, span)| match span {
                Some((first, last)) => {
                    (self.buffer_bytes(BufferId(i as u32), batch), *first, *last)
                }
                None => (0, 0, 0),
            })
            .collect()
    }

    /// For each buffer the first and last step that touch it (`None` for a buffer no step
    /// touches), the lifetimes a memory plan packs by. The output buffer lives to the end.
    #[must_use]
    pub fn lifetimes(&self) -> Vec<Option<(u32, u32)>> {
        let mut spans: Vec<Option<(u32, u32)>> = vec![None; self.buffers.len()];
        let mut touch = |id: BufferId, step: usize| {
            let at = u32::try_from(step).unwrap_or(u32::MAX);
            if let Some(slot) = spans.get_mut(id.0 as usize) {
                *slot = Some(slot.map_or((at, at), |(first, last)| (first.min(at), last.max(at))));
            }
        };
        // The trunk wrote the maps before step 0: nothing may be planned over them until their
        // last read, however late the first step that reads them runs.
        if let ProgramInput::Maps(maps) = self.input {
            for id in maps.ids() {
                touch(id, 0);
            }
        }
        for (index, step) in self.steps.iter().enumerate() {
            for id in step.buffers() {
                touch(id, index);
            }
        }
        let end = self.steps.len().saturating_sub(1);
        touch(self.output, end);
        spans
    }
}

impl Step {
    /// Every buffer the step reads or writes.
    #[must_use]
    pub fn buffers(&self) -> Vec<BufferId> {
        match self {
            Self::First(f) => vec![f.dst.buf],
            Self::Conv(c) => [Some(c.src.buf), Some(c.dst.buf), c.residual.map(|r| r.buf)]
                .into_iter()
                .flatten()
                .collect(),
            Self::MaxPool5(p) | Self::Upsample2(p) => vec![p.src.buf, p.dst.buf],
            Self::MaxBlur(m) => vec![m.src.buf, m.dst.buf],
            Self::Window(w) => vec![w.src.buf, w.dst.buf],
            Self::Attn(a) => vec![a.qkv.buf, a.ctx.buf, a.v_out.buf],
            Self::Decode(d) => {
                let b = &d.buffers;
                vec![
                    d.cls,
                    d.boxes,
                    b.best,
                    b.best_index,
                    b.sel1,
                    b.cand,
                    b.sel2,
                    b.rows,
                    b.scratch,
                ]
            }
            Self::Linear(l) => [Some(l.src.buf), Some(l.dst.buf), l.residual.map(|r| r.buf)]
                .into_iter()
                .flatten()
                .collect(),
            Self::LayerNorm(n) => vec![n.src.buf, n.dst.buf],
            Self::L2Norm(n) => vec![n.src.buf, n.dst.buf],
            Self::Gelu(g) => vec![g.x.buf],
            Self::Transpose(t) => vec![t.src.buf, t.dst.buf],
            Self::Rope(r) => vec![r.x.buf],
            Self::Sdpa(a) => vec![a.q.buf, a.k.buf, a.v.buf, a.out.buf],
            Self::GlobalPool(p) => vec![p.src.buf, p.dst.buf],
            Self::Softmax(x) => vec![x.src.buf, x.dst.buf],
            Self::Dfl(d) => vec![d.src.buf, d.dst.buf],
            Self::ObbDecode(d) => vec![d.dist, d.angle, d.out],
            Self::ObbNms(n) => {
                let b = &n.buffers;
                vec![
                    n.cls,
                    n.boxes,
                    b.best,
                    b.best_index,
                    b.masked,
                    b.sel,
                    b.scratch,
                    b.rows,
                ]
            }
            Self::BoxDecode(d) => vec![d.dist, d.out],
            Self::AnchorDecode(d) => vec![d.raw, d.boxes, d.scores],
            Self::Nms(n) => {
                let b = &n.buffers;
                let mut ids = vec![
                    n.cls,
                    n.boxes,
                    b.best,
                    b.best_index,
                    b.work,
                    b.sel,
                    n.out.buf,
                ];
                ids.extend(n.extra);
                ids
            }
            Self::ConvT2(t) => vec![t.src.buf, t.dst.buf],
            Self::RowsExtra(r) => vec![r.rows6, r.sel1, r.sel2, r.extra, r.out.buf],
            Self::Keypoints(k) => vec![k.raw, k.out],
            Self::Masks(m) => vec![m.protos.buf, m.rows.buf, m.logits, m.out.buf],
            Self::AddRows(r) | Self::SetRows(r) => vec![r.x.buf],
            Self::ChannelScale(c) => vec![c.x.buf, c.gate.buf],
            Self::Gather(g) => vec![g.dst.buf],
            Self::PoolEot(p) => vec![p.src.buf, p.dst.buf],
            Self::Prelu(p) => vec![p.x.buf],
            Self::MapLinear(l) => vec![l.src.buf, l.dst.buf],
            Self::LoadValues(l) => vec![l.dst.buf],
        }
    }
}

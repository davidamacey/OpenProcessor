//! The host runner: executes a [`Program`] step by step with the kernels' emulations
//! ([`crate::reference`]) on an arena of 32-bit words laid out by a memory plan.
//!
//! It is what the GPU runs, on the CPU: the same views, the same arena offsets and the same
//! order of steps, so a lowering bug (a wrong channel offset, a buffer planned over a live one)
//! shows up on any machine. Each step copies its inputs out of the arena, computes densely and
//! scatters the result into the destination view.

use crate::reference::conv::{
    ConvOperands, Residual, conv, conv_first_u8, dwconv, max_blur, window,
};
use crate::reference::emulate;
use crate::reference::obb::{self, rows_nms, rows_topk};
use crate::reference::select::topk;
use crate::reference::yolo::{
    Ranked, attn_emulate, avgpool, decode_rows, dfl, gather_scores, maxpool5, upsample2,
};
use crate::shape::{AttnShape, ConvShape, Layout, MapShape, SuppressParams};

mod anchor;
mod clip;
mod faces;
mod fp16;
mod nms;
mod segpose;
mod vit;

use super::heads::{Dfl, GlobalPool, ObbDecode, ObbNms, Softmax};
use super::{
    Attn, BufferId, Conv, ConvKind, Decode, FirstConv, MaxBlur, Pool, Program, ProgramError,
    ProgramInput, RowForm, Step, View, Window,
};

/// Why a host run did not start or finish.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum HostError {
    /// The program is not valid.
    #[error(transparent)]
    Program(#[from] ProgramError),
    /// The weights, offsets or input do not fit the program.
    #[error("{0}")]
    Operands(String),
    /// An FP16 step produced a value that is not finite (a sum past 65504): the batch has no
    /// answer. A typed result, never a silently wrong answer.
    #[error("fp16_non_finite: an FP16 activation of the batch is not finite")]
    Fp16Overflow,
}

/// A buffer's byte offset in the arena for each [`BufferId`], and the arena's size: the result
/// of the memory plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arena {
    /// Byte offset of each buffer, indexed by [`BufferId`].
    pub offsets: Vec<u64>,
    /// Bytes of the arena.
    pub total_bytes: u64,
}

/// The arena word holding channel `c` of pixel `p` of image `n` of `view`: where the host runner
/// reads and writes it, and what the device runner's byte spans are held to.
#[must_use]
pub fn word_index(
    program: &Program,
    arena: &Arena,
    view: View,
    (n, p, c): (usize, usize, usize),
) -> usize {
    let b = program.buffers[view.buf.0 as usize];
    let layout = Layout {
        pix: b.c,
        img: b.rows * b.c,
    };
    usize::try_from(arena.offsets[view.buf.0 as usize] / 4).unwrap_or(usize::MAX)
        + layout.at(n, view.row_off + p, view.c_off + c)
}

/// The arena of a run: words, so a `u32` index and an `f32` value share one buffer bit for bit.
struct Memory<'a> {
    words: Vec<u32>,
    arena: &'a Arena,
    program: &'a Program,
    batch: usize,
    /// The token ids of a token program, `[batch][len]`; empty for planar input.
    ids: &'a [i32],
    /// The suppression of each image when a call gave its own ([`run_suppressed`]); empty for the
    /// program's own settings on every image.
    suppression: &'a [SuppressParams],
    /// Whether an FP16 step produced a value that is not finite (FP16 runs only).
    overflow: bool,
}

impl Memory<'_> {
    fn start(&self, id: BufferId) -> usize {
        usize::try_from(self.arena.offsets[id.0 as usize] / 4).unwrap_or(usize::MAX)
    }

    fn len(&self, id: BufferId) -> usize {
        let b = self.program.buffers[id.0 as usize];
        self.batch * b.rows * b.c
    }

    fn layout(&self, id: BufferId) -> Layout {
        let b = self.program.buffers[id.0 as usize];
        Layout {
            pix: b.c,
            img: b.rows * b.c,
        }
    }

    /// The whole buffer as values, and the offset of `view`'s first element inside it.
    fn read(&self, view: View) -> (Vec<f32>, usize) {
        let start = self.start(view.buf);
        let values = self.words[start..start + self.len(view.buf)]
            .iter()
            .map(|w| f32::from_bits(*w))
            .collect();
        let pix = self.program.buffers[view.buf.0 as usize].c;
        (values, view.row_off * pix + view.c_off)
    }

    /// Writes the dense `[batch][pixels][view.c]` values into the view.
    fn write(&mut self, view: View, pixels: usize, values: &[f32]) {
        for n in 0..self.batch {
            for p in 0..pixels {
                for c in 0..view.c {
                    let at = word_index(self.program, self.arena, view, (n, p, c));
                    self.words[at] = values[(n * pixels + p) * view.c + c].to_bits();
                }
            }
        }
    }

    fn write_words(&mut self, id: BufferId, words: &[u32]) {
        let start = self.start(id);
        self.words[start..start + words.len()].copy_from_slice(words);
    }

    fn read_words(&self, id: BufferId) -> &[u32] {
        let start = self.start(id);
        &self.words[start..start + self.len(id)]
    }
}

/// A buffer filled before the first step, for a program whose input is not the `uint8` planes
/// (a block under test, the head's decode on stored heads).
#[derive(Debug, Clone, Copy)]
pub struct Feed<'a> {
    /// The buffer; it must be first touched by step 0, so nothing planned before overwrites it.
    pub buffer: BufferId,
    /// `batch * rows * c` values.
    pub data: &'a [f32],
}

/// What a run is fed: the planar `uint8` input or the token ids.
#[derive(Debug, Clone, Copy)]
enum Input<'a> {
    Planes(&'a [u8]),
    Tokens(&'a [i32]),
}

/// Runs `program` for `batch` images of planar `uint8` input (`[batch][3][h][w]`) and returns the
/// output buffer (`[batch][rows][c]`).
///
/// `weights` is the host weight list, indexed by [`super::WeightId`], in the layouts the kernels
/// read (`[oc][ky][kx][wc]`, `[ky * k + kx][wc]`, biases).
///
/// # Errors
///
/// [`HostError::Program`] for an invalid program; [`HostError::Operands`] when the weights, the
/// arena offsets (a buffer outside the arena or unaligned) or the input do not fit it, or the
/// program is fed token ids.
pub fn run(
    program: &Program,
    weights: &[Vec<f32>],
    arena: &Arena,
    batch: usize,
    input: &[u8],
) -> Result<Vec<f32>, HostError> {
    run_with(program, weights, arena, batch, input, &[])
}

/// [`run`] in FP16: the steps that have FP16 kernels run their emulations (module `fp16`), the heads
/// stay the FP32 island. The weights are the FP32 host list; dense convolution weights are rounded to
/// FP16 as the device holds them. The arena is the FP32 plan (values are FP16-valued words).
///
/// # Errors
///
/// As [`run`]; [`HostError::Operands`] also for a convolution input that is not a multiple of 8
/// channels or a step with no FP16 form (the max-blur pool); [`HostError::Fp16Overflow`] when an FP16
/// step's result is not finite.
pub fn run_fp16(
    program: &Program,
    weights: &[Vec<f32>],
    arena: &Arena,
    batch: usize,
    input: &[u8],
) -> Result<Vec<f32>, HostError> {
    execute(
        program,
        weights,
        arena,
        batch,
        (Input::Planes(input), Mode::Fp16),
        (&[], &[]),
    )
}

/// [`run`] with `feeds` written into their buffers first.
///
/// # Errors
///
/// As [`run`]; also [`HostError::Operands`] for a feed of the wrong length or one that is not
/// live from step 0.
pub fn run_with(
    program: &Program,
    weights: &[Vec<f32>],
    arena: &Arena,
    batch: usize,
    input: &[u8],
    feeds: &[Feed<'_>],
) -> Result<Vec<f32>, HostError> {
    execute(
        program,
        weights,
        arena,
        batch,
        (Input::Planes(input), Mode::Fp32),
        (feeds, &[]),
    )
}

/// [`run_with`] with the suppression settings of each image given, `suppression[i]` for image `i`, in
/// place of the program's own: what the device does by writing the same words to its parameter buffer
/// before a replay ([`super::cuda::Runner::set_suppression`]).
///
/// # Errors
///
/// As [`run_with`]; also [`HostError::Operands`] for a program with no axis-aligned suppression, a
/// number of rows other than `batch`, or a row [`SuppressParams::check`] refuses.
pub fn run_suppressed(
    program: &Program,
    weights: &[Vec<f32>],
    arena: &Arena,
    batch: usize,
    input: &[u8],
    (feeds, suppression): (&[Feed<'_>], &[SuppressParams]),
) -> Result<Vec<f32>, HostError> {
    execute(
        program,
        weights,
        arena,
        batch,
        (Input::Planes(input), Mode::Fp32),
        (feeds, suppression),
    )
}

/// Runs a program fed token ids (`[batch][len]`, each in `0..vocab`) and returns the output buffer.
///
/// # Errors
///
/// As [`run`]; [`HostError::Operands`] for ids of the wrong count or an id outside the
/// vocabulary (named, with its position).
pub fn run_tokens(
    program: &Program,
    weights: &[Vec<f32>],
    arena: &Arena,
    batch: usize,
    ids: &[i32],
) -> Result<Vec<f32>, HostError> {
    execute(
        program,
        weights,
        arena,
        batch,
        (Input::Tokens(ids), Mode::Fp32),
        (&[], &[]),
    )
}

/// The precision of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Fp32,
    Fp16,
}

fn execute(
    program: &Program,
    weights: &[Vec<f32>],
    arena: &Arena,
    batch: usize,
    (input, mode): (Input<'_>, Mode),
    (feeds, suppression): (&[Feed<'_>], &[SuppressParams]),
) -> Result<Vec<f32>, HostError> {
    program.validate()?;
    check_operands(program, weights, arena, batch, input)?;
    check_feeds(program, batch, feeds)?;
    check_suppression(program, batch, suppression)?;
    let words = usize::try_from(arena.total_bytes / 4).unwrap_or(usize::MAX);
    let (planes, ids): (&[u8], &[i32]) = match input {
        Input::Planes(bytes) => (bytes, &[]),
        Input::Tokens(ids) => (&[], ids),
    };
    let mut mem = Memory {
        words: vec![0; words],
        arena,
        program,
        batch,
        ids,
        suppression,
        overflow: false,
    };
    for feed in feeds {
        let bits: Vec<u32> = feed.data.iter().map(|v| v.to_bits()).collect();
        mem.write_words(feed.buffer, &bits);
    }
    for step in &program.steps {
        if mode == Mode::Fp16 && fp16::is_fp16_step(step) {
            match step {
                Step::First(f) => fp16::first(&mut mem, weights, f, planes),
                Step::Conv(c) => fp16::convolve(&mut mem, weights, c)?,
                Step::MaxPool5(p) => fp16::pool(&mut mem, p, false),
                Step::Upsample2(p) => fp16::pool(&mut mem, p, true),
                Step::Attn(a) => fp16::attention(&mut mem, a),
                Step::MaxBlur(m) => fp16::max_blur(&mut mem, weights, m),
                Step::Prelu(p) => fp16::prelu(&mut mem, weights, p),
                _ => {}
            }
            continue;
        }
        match step {
            Step::First(f) => first(&mut mem, weights, f, planes),
            Step::Conv(c) => convolve(&mut mem, weights, c),
            Step::MaxPool5(p) => pool(&mut mem, p, false),
            Step::MaxBlur(m) => max_blur_step(&mut mem, weights, m),
            Step::Window(w) => window_step(&mut mem, w),
            Step::Upsample2(p) => pool(&mut mem, p, true),
            Step::Attn(a) => attention(&mut mem, a),
            Step::Decode(d) => decode(&mut mem, d),
            Step::GlobalPool(p) => global_pool(&mut mem, p),
            Step::Softmax(x) => softmax(&mut mem, x),
            Step::Dfl(d) => distribution(&mut mem, d),
            Step::ObbDecode(d) => obb_decode(&mut mem, d),
            Step::ObbNms(n) => obb_nms(&mut mem, n),
            other @ (Step::Linear(_)
            | Step::LayerNorm(_)
            | Step::Gelu(_)
            | Step::Rope(_)
            | Step::Sdpa(_)
            | Step::AddRows(_)
            | Step::SetRows(_)
            | Step::L2Norm(_)
            | Step::Transpose(_)) => vit::run(&mut mem, weights, other),
            Step::BoxDecode(d) => nms::box_decode(&mut mem, d),
            Step::AnchorDecode(d) => anchor::anchor_decode(&mut mem, weights, d),
            Step::Nms(n) => nms::nms(&mut mem, n),
            Step::ConvT2(t) => segpose::convt2(&mut mem, weights, t),
            Step::RowsExtra(r) => segpose::rows_extra(&mut mem, r),
            Step::Keypoints(k) => segpose::keypoints(&mut mem, k),
            Step::Masks(m) => segpose::masks(&mut mem, m),
            Step::ChannelScale(c) => clip::scale(&mut mem, c),
            Step::Gather(g) => clip::gather(&mut mem, weights, g),
            Step::PoolEot(p) => clip::eot(&mut mem, p),
            Step::Prelu(p) => faces::prelu_step(&mut mem, weights, p),
            Step::MapLinear(l) => faces::map_linear(&mut mem, weights, l),
            Step::LoadValues(l) => load_values(&mut mem, l.dst, planes),
        }
    }
    if mem.overflow {
        return Err(HostError::Fp16Overflow);
    }
    let out = program.output;
    Ok(mem
        .read_words(out)
        .iter()
        .map(|w| f32::from_bits(*w))
        .collect())
}

/// The program's input values, little-endian `f32` bytes, written into the buffer `dst` whole.
fn load_values(mem: &mut Memory<'_>, dst: View, input: &[u8]) {
    let bits: Vec<u32> = input
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    mem.write_words(dst.buf, &bits);
}

fn check_suppression(
    program: &Program,
    batch: usize,
    rows: &[SuppressParams],
) -> Result<(), HostError> {
    if rows.is_empty() {
        return Ok(());
    }
    if program.suppression().is_none() {
        return Err(HostError::Operands(
            "suppression settings given to a program that has no suppression".to_owned(),
        ));
    }
    if rows.len() != batch {
        return Err(HostError::Operands(format!(
            "suppression settings for {} images on a batch of {batch}",
            rows.len()
        )));
    }
    for (image, row) in rows.iter().enumerate() {
        row.check()
            .map_err(|why| HostError::Operands(format!("suppression of image {image}: {why}")))?;
    }
    Ok(())
}

fn check_feeds(program: &Program, batch: usize, feeds: &[Feed<'_>]) -> Result<(), HostError> {
    let lives = program.lifetimes();
    for feed in feeds {
        let want = program.buffer_bytes(feed.buffer, batch) as usize / 4;
        let live_from_start = matches!(lives.get(feed.buffer.0 as usize), Some(Some((0, _))));
        if feed.data.len() != want || !live_from_start {
            return Err(HostError::Operands(format!(
                "feed of buffer {} has {} values ({want} wanted) or is not live from step 0",
                feed.buffer.0,
                feed.data.len()
            )));
        }
    }
    if let ProgramInput::Maps(maps) = program.input {
        // A map nobody fed would run as zeros and look like an answer.
        if let Some(missing) = maps
            .ids()
            .find(|id| !feeds.iter().any(|feed| feed.buffer == *id))
        {
            return Err(HostError::Operands(format!(
                "map {} of a program fed maps has no feed ({} feeds given)",
                missing.0,
                feeds.len()
            )));
        }
    }
    Ok(())
}

fn check_operands(
    program: &Program,
    weights: &[Vec<f32>],
    arena: &Arena,
    batch: usize,
    input: Input<'_>,
) -> Result<(), HostError> {
    let bad = |message: String| Err(HostError::Operands(message));
    if weights.len() != program.weights.len() {
        return bad(format!(
            "{} weights for a program of {}",
            weights.len(),
            program.weights.len()
        ));
    }
    for (i, (w, d)) in weights.iter().zip(&program.weights).enumerate() {
        if w.len() != d.len {
            return bad(format!(
                "weight {i} has {} elements, the program declares {}",
                w.len(),
                d.len
            ));
        }
    }
    match (program.input, input) {
        (ProgramInput::Planes { .. } | ProgramInput::Values { .. }, Input::Planes(bytes)) => {
            if bytes.len() != program.input.bytes(batch) {
                return bad(format!(
                    "input has {} bytes, {} expected",
                    bytes.len(),
                    program.input.bytes(batch)
                ));
            }
        }
        (ProgramInput::Tokens { len, vocab }, Input::Tokens(ids)) => {
            if ids.len() != batch * len {
                return bad(format!("{} token ids, {} expected", ids.len(), batch * len));
            }
            if let Some((at, id)) = ids
                .iter()
                .enumerate()
                .find(|(_, id)| usize::try_from(**id).map_or(true, |row| row >= vocab))
            {
                return bad(format!(
                    "token id {id} at position {at} is outside the vocabulary of {vocab}"
                ));
            }
        }
        (ProgramInput::Maps(_), Input::Planes(bytes)) => {
            if !bytes.is_empty() {
                return bad(format!(
                    "{} input bytes given to a program fed maps, which has none",
                    bytes.len()
                ));
            }
        }
        (
            ProgramInput::Planes { .. } | ProgramInput::Maps(_) | ProgramInput::Values { .. },
            Input::Tokens(_),
        ) => {
            return bad(
                "token ids given to a program fed planar pixels, values or maps".to_owned(),
            );
        }
        (ProgramInput::Tokens { .. }, Input::Planes(_)) => {
            return bad("planar pixels given to a program fed token ids".to_owned());
        }
    }
    if arena.offsets.len() != program.buffers.len() {
        return bad("one arena offset per buffer is required".to_owned());
    }
    for (i, offset) in arena.offsets.iter().enumerate() {
        let bytes = program.buffer_bytes(BufferId(i as u32), batch);
        if offset % 4 != 0 || offset + bytes > arena.total_bytes {
            return bad(format!(
                "buffer {i} at byte {offset} of {bytes} does not fit the arena"
            ));
        }
    }
    Ok(())
}

fn first(mem: &mut Memory<'_>, weights: &[Vec<f32>], f: &FirstConv, input: &[u8]) {
    let shape = ConvShape {
        batch: mem.batch,
        h: f.in_hw.0,
        w: f.in_hw.1,
        c_in: 3,
        c_out: f.dst.c,
        k: f.k,
        stride: f.stride,
        pad: f.pad,
    };
    let out = conv_first_u8(
        &shape,
        input,
        &weights[f.weight.0 as usize],
        f.wc,
        &weights[f.bias.0 as usize],
        f.act,
        f.centred,
    );
    let (oh, ow) = shape.out_size().unwrap_or((0, 0));
    mem.write(f.dst, oh * ow, &out);
}

fn convolve(mem: &mut Memory<'_>, weights: &[Vec<f32>], c: &Conv) {
    let shape = ConvShape {
        batch: mem.batch,
        h: c.in_hw.0,
        w: c.in_hw.1,
        c_in: c.src.c,
        c_out: c.dst.c,
        k: c.k,
        stride: c.stride,
        pad: c.pad,
    };
    let (src, src_base) = mem.read(c.src);
    let residual = c.residual.map(|r| (mem.read(r), mem.layout(r.buf)));
    let operands = ConvOperands {
        src: &src[src_base..],
        src_layout: mem.layout(c.src.buf),
        weight: &weights[c.weight.0 as usize],
        wc: c.wc,
        bias: &weights[c.bias.0 as usize],
        act: c.act,
        residual: residual.as_ref().map(|((data, base), layout)| Residual {
            data: &data[*base..],
            layout: *layout,
        }),
    };
    let out = match c.kind {
        ConvKind::Dense => conv(&shape, &operands),
        ConvKind::Depthwise => dwconv(&shape, &operands),
    };
    let (oh, ow) = shape.out_size().unwrap_or((0, 0));
    mem.write(c.dst, oh * ow, &out);
}

fn max_blur_step(mem: &mut Memory<'_>, weights: &[Vec<f32>], m: &MaxBlur) {
    let shape = MapShape {
        batch: mem.batch,
        h: m.in_hw.0,
        w: m.in_hw.1,
        c: m.src.c,
    };
    let (src, base) = mem.read(m.src);
    let out = max_blur(
        &shape,
        &src[base..],
        mem.layout(m.src.buf),
        &weights[m.weight.0 as usize],
    );
    let (oh, ow) = shape.max_blur_size().unwrap_or((0, 0));
    mem.write(m.dst, oh * ow, &out);
}

fn window_step(mem: &mut Memory<'_>, w: &Window) {
    let shape = w.shape(mem.batch);
    let (src, base) = mem.read(w.src);
    let out = window(&shape, w.mode, &src[base..], mem.layout(w.src.buf));
    let (oh, ow) = shape.out_size().unwrap_or((0, 0));
    mem.write(w.dst, oh * ow, &out);
}

fn pool(mem: &mut Memory<'_>, p: &Pool, up: bool) {
    let shape = MapShape {
        batch: mem.batch,
        h: p.in_hw.0,
        w: p.in_hw.1,
        c: p.src.c,
    };
    let (src, base) = mem.read(p.src);
    let layout = mem.layout(p.src.buf);
    let (out, pixels) = if up {
        (
            upsample2(&shape, &src[base..], layout),
            4 * shape.h * shape.w,
        )
    } else {
        (maxpool5(&shape, &src[base..], layout), shape.h * shape.w)
    };
    mem.write(p.dst, pixels, &out);
}

fn attention(mem: &mut Memory<'_>, a: &Attn) {
    let shape = AttnShape {
        batch: mem.batch,
        tokens: a.hw.0 * a.hw.1,
        heads: a.heads,
        key_dim: a.key_dim,
        head_dim: a.head_dim,
        scale: a.scale,
    };
    let (qkv, base) = mem.read(a.qkv);
    let out = attn_emulate(&shape, &qkv[base..], mem.layout(a.qkv.buf));
    mem.write(a.ctx, shape.tokens, &out.ctx);
    mem.write(a.v_out, shape.tokens, &out.v);
}

/// The two selections and the rows of the end-to-end decode, image by image.
fn decode(mem: &mut Memory<'_>, d: &Decode) {
    let b = &d.buffers;
    let cls = mem
        .read_words(d.cls)
        .iter()
        .map(|w| f32::from_bits(*w))
        .collect::<Vec<_>>();
    let boxes = mem
        .read_words(d.boxes)
        .iter()
        .map(|w| f32::from_bits(*w))
        .collect::<Vec<_>>();
    let mut best = Vec::with_capacity(mem.batch * d.anchors);
    let (mut first, mut second): (Vec<Ranked>, Vec<Ranked>) = (Vec::new(), Vec::new());
    for image in cls.chunks(d.anchors * d.nc) {
        let row_best: Vec<f32> = topk(image, d.nc, 1).iter().map(|(_, v)| *v).collect();
        first.push(topk(&row_best, d.anchors, d.k));
        best.extend(row_best);
    }
    let ids: Vec<Vec<u32>> = first
        .iter()
        .map(|r| r.iter().map(|(i, _)| *i).collect())
        .collect();
    let cand = gather_scores(&cls, d.anchors, d.nc, &ids);
    for image in cand.chunks(d.k * d.nc) {
        second.push(topk(image, d.k * d.nc, d.k));
    }
    let rows = match d.form {
        RowForm::Boxes => decode_rows(&boxes, d.anchors, d.nc, &d.levels, (&first, &second)),
        RowForm::Oriented => rows_topk(&boxes, (d.anchors, d.nc), (&first, &second)),
    };
    mem.write_words(
        b.best,
        &best.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
    mem.write_words(b.sel1, &pairs(&first));
    mem.write_words(
        b.cand,
        &cand.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
    mem.write_words(b.sel2, &pairs(&second));
    mem.write_words(
        b.rows,
        &rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
}

/// `(id, score bits)` words of each image's ranking, the device selection's output layout.
fn pairs(rankings: &[Ranked]) -> Vec<u32> {
    rankings
        .iter()
        .flatten()
        .flat_map(|(id, score)| [*id, score.to_bits()])
        .collect()
}

/// The values of a whole buffer.
fn floats(mem: &Memory<'_>, id: BufferId) -> Vec<f32> {
    mem.read_words(id)
        .iter()
        .map(|w| f32::from_bits(*w))
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn global_pool(mem: &mut Memory<'_>, p: &GlobalPool) {
    let shape = MapShape {
        batch: mem.batch,
        h: p.in_hw.0,
        w: p.in_hw.1,
        c: p.src.c,
    };
    let (src, base) = mem.read(p.src);
    let out = avgpool(&shape, &src[base..], mem.layout(p.src.buf));
    mem.write(p.dst, 1, &out);
}

fn softmax(mem: &mut Memory<'_>, s: &Softmax) {
    let (src, base) = mem.read(s.src);
    let layout = mem.layout(s.src.buf);
    let mut x = Vec::with_capacity(mem.batch * s.rows * s.src.c);
    for n in 0..mem.batch {
        for t in 0..s.rows {
            let at = base + layout.at(n, t, 0);
            x.extend_from_slice(&src[at..at + s.src.c]);
        }
    }
    let out = emulate::softmax(&x, s.src.c);
    mem.write(s.dst, s.rows, &out);
}

fn distribution(mem: &mut Memory<'_>, d: &Dfl) {
    let shape = MapShape {
        batch: mem.batch,
        h: d.pixels,
        w: 1,
        c: d.src.c,
    };
    let (src, base) = mem.read(d.src);
    let out = dfl(&shape, &src[base..], mem.layout(d.src.buf), d.reg_max);
    mem.write(d.dst, d.pixels, &out);
}

fn obb_decode(mem: &mut Memory<'_>, d: &ObbDecode) {
    let (dist, angle) = (floats(mem, d.dist), floats(mem, d.angle));
    let out = obb::decode((&dist, &angle), (mem.batch, d.anchors), &d.levels, d.form);
    mem.write_words(d.out, &bits(&out));
}

/// Arg-max, rotated suppression, the top-k over the survivors and their rows, image by image.
fn obb_nms(mem: &mut Memory<'_>, n: &ObbNms) {
    let b = &n.buffers;
    let (cls, boxes) = (floats(mem, n.cls), floats(mem, n.boxes));
    let best_of: Vec<(u32, f32)> = topk(&cls, n.nc, 1);
    let best: Vec<f32> = best_of.iter().map(|(_, v)| *v).collect();
    let class: Vec<u32> = best_of.iter().map(|(i, _)| *i).collect();
    let masked = obb::suppress((&boxes, &best, &class), (mem.batch, n.anchors), &n.rule);
    let sel: Vec<Ranked> = masked
        .chunks(n.anchors)
        .map(|image| topk(image, n.anchors, n.k))
        .collect();
    let rows = rows_nms((&boxes, &class), n.anchors, &sel);
    mem.write_words(b.best, &bits(&best));
    mem.write_words(b.best_index, &class);
    mem.write_words(b.masked, &bits(&masked));
    mem.write_words(b.sel, &pairs(&sel));
    mem.write_words(b.rows, &bits(&rows));
}

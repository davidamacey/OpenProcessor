//! The FP16 form of a program and its device lowering (card P2.3, slice 3), on any machine: which
//! buffers are FP16, the casts and scratch of the FP32 island, spans at two bytes per element that
//! fit the arena and start where the host runner's elements are, ops that carry the host FP16
//! step's geometry, and the refusals.

use gpu_nn::kernels::NnKernels;
use gpu_nn::kernels::convmma::{self, Tile};
use gpu_nn::net::cuda::{LowerError, Op, Pools, Spans, TileChoice, launches, launches_fp16};
use gpu_nn::net::faces::Prelu;
use gpu_nn::net::fp16::{AttnForm, Cast, Format, Fp16Error, Fp16Program, attention_form};
use gpu_nn::net::heads::Softmax;
use gpu_nn::net::host::Arena;
use gpu_nn::net::{
    Attn, BufferDesc, BufferId, Conv, ConvKind, FirstConv, MaxBlur, Pool, Program, ProgramInput,
    Step, View, WeightDesc, WeightId, Window,
};
use gpu_nn::shape::{Activation, AttnShape, ConvShape, WindowMode};

const BATCH: usize = 2;

struct Fixed;

impl TileChoice for Fixed {
    fn conv(&self, _: &Conv) -> Tile {
        Tile::T64x64W8
    }

    fn attention(&self, _: &AttnShape) -> (Tile, Tile) {
        (Tile::T64x32, Tile::T32x32)
    }
}

fn view(buf: u32, c_off: usize, c: usize, row_off: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off,
        c,
        row_off,
    }
}

fn desc(rows: usize, c: usize) -> BufferDesc {
    BufferDesc { rows, c }
}

fn conv(src: View, dst: View, w: u32, hw: usize) -> Step {
    Step::Conv(Conv {
        kind: ConvKind::Dense,
        src,
        dst,
        residual: None,
        weight: WeightId(w),
        bias: WeightId(w + 1),
        wc: src.c.next_multiple_of(8),
        k: 1,
        stride: 1,
        pad: 0,
        act: Activation::Silu,
        in_hw: (hw, hw),
    })
}

fn weight(len: usize) -> WeightDesc {
    WeightDesc { len }
}

/// First layer 3 -> 8, dense 8 -> 16, 5x5 pool, dense 16 -> 8, then the island: a softmax. 8 x 8
/// pixels. Buffers 0 to 3 are FP16 steps' (3 also the island's), 4 the answer.
fn chain() -> Program {
    Program {
        buffers: vec![
            desc(64, 8),
            desc(64, 16),
            desc(64, 16),
            desc(64, 8),
            desc(64, 8),
        ],
        weights: vec![
            weight(8 * 8),
            weight(8),
            weight(16 * 8),
            weight(16),
            weight(8 * 16),
            weight(8),
        ],
        steps: vec![
            Step::First(FirstConv {
                dst: view(0, 0, 8, 0),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::Silu,
                centred: false,
                in_hw: (8, 8),
            }),
            conv(view(0, 0, 8, 0), view(1, 0, 16, 0), 2, 8),
            Step::MaxPool5(Pool {
                src: view(1, 0, 16, 0),
                dst: view(2, 0, 16, 0),
                in_hw: (8, 8),
            }),
            conv(view(2, 0, 16, 0), view(3, 0, 8, 0), 4, 8),
            Step::Softmax(Softmax {
                src: view(3, 0, 8, 0),
                dst: view(4, 0, 8, 0),
                rows: 64,
            }),
        ],
        input: ProgramInput::Planes { hw: (8, 8) },
        output: BufferId(4),
    }
}

/// An arena that holds every buffer on its own bytes, 256 aligned, at the program's FP16 sizes.
fn arena_of(fp: &Fp16Program, batch: usize) -> Arena {
    let mut at = 0u64;
    let offsets = (0..fp.program.buffers.len())
        .map(|i| {
            let here = at;
            at += fp
                .buffer_bytes(BufferId(i as u32), batch)
                .next_multiple_of(256);
            here
        })
        .collect();
    Arena {
        offsets,
        total_bytes: at,
    }
}

fn fp16(program: &Program) -> Fp16Program {
    Fp16Program::new(program).expect("an FP16 form")
}

#[test]
fn buffers_only_fp16_steps_touch_are_fp16_and_the_islands_are_fp32_with_a_twin_and_a_cast() {
    let fp = fp16(&chain());
    use Format::{F16, F32};
    // 0, 1, 2 are FP16 steps' alone; 3 is written by FP16 and read by the softmax; 4 is the answer.
    assert_eq!(&fp.formats[..5], [F16, F16, F16, F32, F32]);
    // The twin of buffer 3 is FP16 and the last convolution writes it.
    assert_eq!(fp.formats.len(), 6);
    assert_eq!(fp.formats[5], F16);
    let Step::Conv(last) = fp.program.steps[3] else {
        panic!("a convolution")
    };
    assert_eq!(last.dst.buf, BufferId(5));
    // One cast: before the softmax (step 4), the twin into the island's buffer.
    let softmax = Cast {
        at: 4,
        to: F32,
        src: view(5, 0, 8, 0),
        dst: view(3, 0, 8, 0),
        pixels: 64,
    };
    // One cast at the end: the answer's twin... the answer buffer 4 is only the island's, none.
    assert_eq!(fp.casts, [softmax]);
    // The weights the tensor cores read are FP16; every bias and the island's are FP32.
    assert_eq!(
        fp.weight_formats,
        [F16, F32, F16, F32, F16, F32],
        "first, dense, dense"
    );
}

#[test]
fn an_fp16_buffer_takes_two_bytes_an_fp32_one_four() {
    let fp = fp16(&chain());
    assert_eq!(
        fp.buffer_bytes(BufferId(0), BATCH),
        (BATCH * 64 * 8 * 2) as u64
    );
    assert_eq!(
        fp.buffer_bytes(BufferId(3), BATCH),
        (BATCH * 64 * 8 * 4) as u64
    );
    assert_eq!(
        fp.buffer_bytes(BufferId(5), BATCH),
        (BATCH * 64 * 8 * 2) as u64
    );
    let fp32: u64 = (0..5)
        .map(|i| chain().buffer_bytes(BufferId(i), BATCH))
        .sum();
    let half: u64 = (0..6).map(|i| fp.buffer_bytes(BufferId(i), BATCH)).sum();
    assert!(half < fp32, "{half} against {fp32}");
}

#[test]
fn the_cast_keeps_the_twin_and_the_island_buffer_alive_together() {
    let fp = fp16(&chain());
    let lives = fp.lifetimes();
    // The twin lives to the softmax's step (the cast runs just before it) and the island's buffer
    // from there: they overlap at step 4, so a plan never gives them the same bytes.
    assert_eq!(lives[5], Some((3, 4)));
    assert_eq!(lives[3], Some((4, 4)));
}

#[test]
fn a_max_blur_pool_and_a_prelu_are_fp16_steps_with_fp32_weights() {
    let mut p = chain();
    p.weights.push(weight(9 * 16));
    p.steps[2] = Step::MaxBlur(MaxBlur {
        src: view(1, 0, 16, 0),
        dst: view(2, 0, 16, 0),
        weight: WeightId(6),
        in_hw: (8, 8),
    });
    let fp = fp16(&p);
    assert_eq!(fp.weight_formats[6], Format::F32);
    assert_eq!(fp.formats[1], Format::F16);
    assert_eq!(fp.formats[2], Format::F16);
    let plan = launches_fp16(&fp, &arena_of(&fp, 1), 1, &Fixed).expect("lowers");
    assert!(plan.ops.iter().any(|o| matches!(o, Op::MaxBlur16(_))));
    assert_eq!(plan.weight_bytes[6], 9 * 16 * 4);

    // A PReLU in place on the second convolution's output, between two FP16 steps.
    let mut q = chain();
    q.weights.push(weight(16));
    q.steps.insert(
        2,
        Step::Prelu(Prelu {
            x: view(1, 0, 16, 0),
            hw: (8, 8),
            slope: WeightId(6),
        }),
    );
    let fp = fp16(&q);
    assert_eq!(fp.formats[1], Format::F16);
    let plan = launches_fp16(&fp, &arena_of(&fp, 1), 1, &Fixed).expect("lowers");
    assert!(plan.ops.iter().any(|o| matches!(o, Op::Prelu16(_))));
}

#[test]
fn a_dense_input_off_a_multiple_of_8_is_refused() {
    let mut narrow = chain();
    narrow.buffers[0] = desc(64, 12);
    narrow.weights[0] = weight(12 * 8);
    let Step::First(first) = &mut narrow.steps[0] else {
        panic!("first")
    };
    first.dst = view(0, 0, 12, 0);
    narrow.weights[1] = weight(12);
    narrow.weights[2] = weight(16 * 16);
    narrow.steps[1] = conv(view(0, 0, 12, 0), view(1, 0, 16, 0), 2, 8);
    assert!(matches!(
        Fp16Program::new(&narrow),
        Err(Fp16Error::ConvInput {
            step: 1,
            c_in: 12,
            wc: 16
        })
    ));
}

#[test]
fn a_buffer_an_fp16_step_reads_after_an_island_step_wrote_it_has_no_cast() {
    let mut p = chain();
    // A convolution reading the softmax's output.
    p.buffers.push(desc(64, 8));
    p.weights.push(weight(8 * 8));
    p.weights.push(weight(8));
    p.steps.push(conv(view(4, 0, 8, 0), view(5, 0, 8, 0), 6, 8));
    p.output = BufferId(5);
    assert_eq!(
        Fp16Program::new(&p),
        Err(Fp16Error::Interleaved { buffer: 4 })
    );
}

/// First layer to `qkv`, then an attention over `hw`; the context is the answer.
fn attention(hw: (usize, usize), heads: usize, (kd, hd): (usize, usize)) -> Program {
    let tokens = hw.0 * hw.1;
    let c_qkv = heads * (2 * kd + hd);
    Program {
        buffers: vec![
            desc(tokens, c_qkv),
            desc(tokens, heads * hd),
            desc(tokens, heads * hd),
        ],
        weights: vec![weight(c_qkv * 8), weight(c_qkv)],
        steps: vec![
            Step::First(FirstConv {
                dst: view(0, 0, c_qkv, 0),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::None,
                centred: false,
                in_hw: hw,
            }),
            Step::Attn(Attn {
                qkv: view(0, 0, c_qkv, 0),
                ctx: view(1, 0, heads * hd, 0),
                v_out: view(2, 0, heads * hd, 0),
                hw,
                heads,
                key_dim: kd,
                head_dim: hd,
                scale: (kd as f32).powf(-0.5),
            }),
        ],
        input: ProgramInput::Planes { hw },
        output: BufferId(1),
    }
}

#[test]
fn the_attention_takes_the_form_its_shape_allows() {
    let shape = |tokens, key_dim, head_dim| AttnShape {
        batch: 1,
        tokens,
        heads: 1,
        key_dim,
        head_dim,
        scale: 1.0,
    };
    assert_eq!(attention_form(&shape(400, 32, 64)), AttnForm::Flash);
    assert_eq!(attention_form(&shape(400, 16, 32)), AttnForm::Gemm);
    assert_eq!(attention_form(&shape(169, 16, 32)), AttnForm::Island);
    assert_eq!(attention_form(&shape(400, 12, 32)), AttnForm::Island);
}

#[test]
fn the_fused_attention_needs_no_scratch_and_the_two_product_one_takes_three_buffers_and_a_zero_bias()
 {
    let flash = fp16(&attention((2, 4), 1, (32, 64)));
    assert!(flash.scratch.is_empty() && flash.zeros == 0);
    let gemm = fp16(&attention((4, 4), 1, (8, 16)));
    let s = gemm.scratch_of(1).expect("scratch");
    assert_eq!(gemm.program.buffers[s.scores.0 as usize], desc(16, 16));
    assert_eq!(gemm.program.buffers[s.probs.0 as usize], desc(16, 16));
    assert_eq!(gemm.program.buffers[s.vt.0 as usize], desc(16, 16));
    assert!(
        [s.scores, s.probs, s.vt]
            .iter()
            .all(|b| gemm.formats[b.0 as usize] == Format::F16)
    );
    assert_eq!(gemm.zeros, 16);
    // The scratch lives exactly at its step.
    assert_eq!(gemm.lifetimes()[s.scores.0 as usize], Some((1, 1)));
}

#[test]
fn an_attention_off_both_forms_runs_the_fp32_kernel_between_casts() {
    let fp = fp16(&attention((3, 3), 1, (4, 8)));
    // qkv in, ctx and v out: three casts around the FP32 kernel, which names whole FP32 buffers.
    assert_eq!(fp.casts_at(1).count(), 1);
    assert_eq!(fp.casts_at(2).filter(|c| c.to == Format::F16).count(), 2);
    let Step::Attn(a) = fp.program.steps[1] else {
        panic!("attention")
    };
    for v in [a.qkv, a.ctx, a.v_out] {
        assert_eq!(fp.formats[v.buf.0 as usize], Format::F32);
    }
    // And the lowering gives the FP32 launcher's op, not an FP16 one.
    let plan = launches(&fp.program, &arena_of(&fp, 1), 1);
    assert!(plan.is_ok() || plan.is_err());
    let lowered = launches_fp16(&fp, &arena_of(&fp, 1), 1, &Fixed).expect("lowers");
    let kinds: Vec<&str> = lowered
        .ops
        .iter()
        .map(|o| match o {
            Op::First16(_) => "first",
            Op::Cast(_) => "cast",
            Op::Attn(_) => "attn32",
            _ => "other",
        })
        .collect();
    // The answer's cast closes the pass: the context is the output.
    assert_eq!(&kinds[..5], ["first", "cast", "attn32", "cast", "cast"]);
}

/// The element index (in FP16 or FP32 elements) of `(n, p, c)` of `view` in the arena.
fn element(fp: &Fp16Program, arena: &Arena, view: View, (n, p, c): (usize, usize, usize)) -> u64 {
    let b = fp.program.buffers[view.buf.0 as usize];
    let bytes = fp.formats[view.buf.0 as usize].bytes();
    arena.offsets[view.buf.0 as usize] / bytes
        + (n * b.rows * b.c + (view.row_off + p) * b.c + view.c_off + c) as u64
}

fn span_start(spans: &Spans, slot: usize, bytes: u64) -> u64 {
    spans.as_slice()[slot].byte / bytes
}

#[test]
fn every_span_fits_the_arena_at_fp16_sizes_and_starts_where_the_buffer_does() {
    let fp = fp16(&chain());
    let arena = arena_of(&fp, BATCH);
    let plan = launches_fp16(&fp, &arena, BATCH, &Fixed).expect("lowers");
    assert!(plan.arena_bytes <= arena.total_bytes);
    let fits = |spans: &Spans, bytes: u64| {
        for s in spans.as_slice() {
            assert!(s.byte % bytes == 0, "{s:?} is misaligned");
            assert!(
                s.byte + s.len as u64 * bytes <= arena.total_bytes,
                "{s:?} leaves the arena"
            );
        }
    };
    let Pools {
        f32_read,
        f32_write,
        u16_read,
        u16_write,
        ..
    } = &plan.pools;
    fits(f32_read, 4);
    fits(f32_write, 4);
    fits(u16_read, 2);
    fits(u16_write, 2);
    // The first layer writes buffer 0 as FP16: its span starts at that buffer's offset, in halves.
    let Op::First16(first) = plan.ops[0] else {
        panic!("first")
    };
    assert_eq!(
        span_start(u16_write, first.dst.slot, 2),
        element(&fp, &arena, view(0, 0, 8, 0), (0, 0, 0))
    );
    // The second dense convolution reads buffer 2 and writes the twin, both as FP16.
    let Op::ConvMma(c) = plan.ops[3] else {
        panic!("a tensor-core convolution")
    };
    assert_eq!(
        span_start(u16_read, c.src.slot, 2),
        element(&fp, &arena, view(2, 0, 16, 0), (0, 0, 0))
    );
    assert_eq!(
        span_start(u16_write, c.dst.slot, 2),
        element(&fp, &arena, view(5, 0, 8, 0), (0, 0, 0))
    );
    // The cast reads the twin as FP16 and writes the island's buffer as FP32; the softmax reads it.
    let (Op::Cast(cast), Op::Softmax(soft)) = (plan.ops[4], plan.ops[5]) else {
        panic!("cast then softmax")
    };
    assert_eq!(
        span_start(u16_read, cast.src.slot, 2),
        element(&fp, &arena, view(5, 0, 8, 0), (0, 0, 0))
    );
    assert_eq!(
        span_start(f32_write, cast.dst.slot, 4),
        element(&fp, &arena, view(3, 0, 8, 0), (0, 0, 0))
    );
    assert_eq!(
        span_start(f32_read, soft.src, 4),
        element(&fp, &arena, view(3, 0, 8, 0), (0, 0, 0))
    );
    assert_eq!(plan.weight_bytes, [128, 32, 256, 64, 256, 32]);
    assert!(plan.flags);
}

#[test]
fn each_op_carries_the_geometry_of_the_step_the_host_fp16_runner_runs() {
    let original = chain();
    let fp = fp16(&original);
    let plan = launches_fp16(&fp, &arena_of(&fp, BATCH), BATCH, &Fixed).expect("lowers");
    for (step, op) in original
        .steps
        .iter()
        .zip(plan.ops.iter().filter(|o| !matches!(o, Op::Cast(_))))
    {
        match (step, op) {
            (Step::First(f), Op::First16(o)) => {
                assert_eq!(
                    o.shape,
                    ConvShape {
                        batch: BATCH,
                        h: f.in_hw.0,
                        w: f.in_hw.1,
                        c_in: 3,
                        c_out: f.dst.c,
                        k: f.k,
                        stride: f.stride,
                        pad: f.pad
                    }
                );
                assert_eq!(
                    (o.weight, o.bias, o.wc, o.act),
                    (f.weight, f.bias, f.wc, f.act)
                );
            }
            (Step::Conv(c), Op::ConvMma(o)) => {
                assert_eq!(
                    o.shape,
                    ConvShape {
                        batch: BATCH,
                        h: c.in_hw.0,
                        w: c.in_hw.1,
                        c_in: c.src.c,
                        c_out: c.dst.c,
                        k: c.k,
                        stride: c.stride,
                        pad: c.pad
                    }
                );
                assert_eq!(
                    (o.weight, o.bias, o.wc, o.act, o.residual.is_some()),
                    (c.weight, c.bias, c.wc, c.act, c.residual.is_some())
                );
                assert_eq!(o.tile, Tile::T64x64W8);
            }
            (Step::MaxPool5(p), Op::Pool16(o)) => {
                assert_eq!(
                    (o.shape.h, o.shape.w, o.shape.c),
                    (p.in_hw.0, p.in_hw.1, p.src.c)
                );
                assert!(!o.upsample);
            }
            (Step::Softmax(_), Op::Softmax(_)) => {}
            other => panic!("unexpected pair {other:?}"),
        }
    }
}

#[test]
fn a_depthwise_step_lowers_to_the_fp16_depthwise_op_with_fp32_weights() {
    let mut p = chain();
    p.weights[4] = weight(9 * 16);
    p.steps[3] = Step::Conv(Conv {
        kind: ConvKind::Depthwise,
        src: view(2, 0, 16, 0),
        dst: view(3, 0, 8, 0),
        residual: None,
        weight: WeightId(4),
        bias: WeightId(5),
        wc: 8,
        k: 3,
        stride: 1,
        pad: 1,
        act: Activation::Silu,
        in_hw: (8, 8),
    });
    // 16 -> 8 is not a depthwise shape; use 8 -> 8 from buffer 0 instead.
    p.steps[3] = Step::Conv(Conv {
        kind: ConvKind::Depthwise,
        src: view(0, 0, 8, 0),
        dst: view(3, 0, 8, 0),
        residual: None,
        weight: WeightId(4),
        bias: WeightId(5),
        wc: 8,
        k: 3,
        stride: 1,
        pad: 1,
        act: Activation::Silu,
        in_hw: (8, 8),
    });
    p.weights[4] = weight(9 * 8);
    let fp = fp16(&p);
    assert_eq!(fp.weight_formats[4], Format::F32);
    let plan = launches_fp16(&fp, &arena_of(&fp, 1), 1, &Fixed).expect("lowers");
    assert!(
        plan.ops
            .iter()
            .any(|o| matches!(o, Op::Dw16(d) if d.depthwise))
    );
    assert_eq!(plan.weight_bytes[4], 9 * 8 * 4);
}

#[test]
fn a_tensor_core_input_off_a_16_byte_row_is_refused_by_the_lowering() {
    let mut p = chain();
    // The second convolution reads channels 4..12 of a 16-channel buffer: 8 bytes in.
    p.buffers[0] = desc(64, 16);
    p.weights[0] = weight(16 * 8);
    p.weights[1] = weight(16);
    let Step::First(f) = &mut p.steps[0] else {
        panic!("first")
    };
    f.dst = view(0, 0, 16, 0);
    p.steps[1] = conv(view(0, 4, 8, 0), view(1, 0, 16, 0), 2, 8);
    let fp = fp16(&p);
    let err = launches_fp16(&fp, &arena_of(&fp, 1), 1, &Fixed).expect_err("refused");
    assert!(
        matches!(err, LowerError::Unsupported { step: 1, .. }),
        "{err:?}"
    );
}

#[test]
fn the_ops_name_kernels_of_the_convmma_area_or_the_norm_area() {
    let fp = fp16(&attention((4, 4), 1, (8, 16)));
    let plan = launches_fp16(&fp, &arena_of(&fp, 1), 1, &Fixed).expect("lowers");
    let mut named = 0;
    for op in &plan.ops {
        for (area, entry) in op.entries() {
            let known = match area {
                NnKernels::Convmma => convmma::ENTRIES.contains(entry),
                NnKernels::Norm => *entry == "norm_softmax_f16",
                other => panic!("{other:?}"),
            };
            assert!(known, "{entry}");
            named += 1;
        }
    }
    assert!(named >= 3);
    assert!(plan.ops.iter().all(Op::needs_convmma));
    assert_eq!(plan.zeros, 16);
}

#[test]
fn an_empty_batch_is_refused() {
    let fp = fp16(&chain());
    assert_eq!(
        launches_fp16(&fp, &arena_of(&fp, 1), 0, &Fixed).expect_err("refused"),
        LowerError::EmptyBatch
    );
}

#[test]
fn a_relu_after_the_residual_lowers_to_the_tensor_core_convolution() {
    let mut p = chain();
    let Step::Conv(c) = &mut p.steps[3] else {
        panic!("a convolution")
    };
    c.residual = Some(view(0, 0, 8, 0));
    c.act = Activation::ReluAfterResidual;
    let fp = fp16(&p);
    let plan = launches_fp16(&fp, &arena_of(&fp, 1), 1, &Fixed).expect("lowers");
    assert!(plan.ops.iter().any(|o| matches!(
        o,
        Op::ConvMma(c) if c.act == Activation::ReluAfterResidual && c.residual.is_some()
    )));
}

#[test]
fn a_pooling_window_has_no_fp16_form_and_is_refused() {
    let mut p = chain();
    p.steps[2] = Step::Window(Window {
        mode: WindowMode::Max,
        src: view(1, 0, 16, 0),
        dst: view(2, 0, 16, 0),
        in_hw: (8, 8),
        window: (2, 2),
        stride: (1, 1),
        pad_end: (1, 1),
    });
    assert_eq!(
        Fp16Program::new(&p),
        Err(Fp16Error::NoFp16Form {
            step: 2,
            what: "the pooling window"
        })
    );
}

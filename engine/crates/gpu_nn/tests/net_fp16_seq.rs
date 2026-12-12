//! The FP16 forms of the steps the sequence and squeeze-excite families add (lane `v8-ocr-fp16`),
//! on any machine: which steps and buffers are FP16, which steps stay in the FP32 island behind a
//! cast (a class head and the pool and product ahead of a softmax), the weights' formats, and the
//! ops of the lowering with the area each needs.

use gpu_nn::kernels::NnKernels;
use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{Op, TileChoice, launches_fp16};
use gpu_nn::net::fp16::{Format, Fp16Error, Fp16Program, island_steps};
use gpu_nn::net::heads::{GlobalPool, Softmax};
use gpu_nn::net::host::Arena;
use gpu_nn::net::vit::{InPlace, LayerNorm};
use gpu_nn::net::{BufferId, Conv, FirstConv, Program, ProgramInput, Step, WeightId};
use gpu_nn::shape::{Activation, AttnShape};

mod seq_programs;
use seq_programs::{attention, block, conv, desc, linear, weight, whole};

struct Fixed;

impl TileChoice for Fixed {
    fn conv(&self, _: &Conv, _: usize) -> Tile {
        Tile::T64x64W8
    }

    fn attention(&self, _: &AttnShape) -> (Tile, Tile) {
        (Tile::T64x32, Tile::T32x32)
    }
}

fn fp16(program: &Program) -> Fp16Program {
    Fp16Program::new(program).expect("an FP16 form")
}

/// An arena with every buffer on its own bytes, 256 aligned, at the program's FP16 sizes.
fn arena_of(fp: &Fp16Program, batch: usize) -> Arena {
    let mut at = 0u64;
    let offsets = (0..fp.program.buffers.len())
        .map(|i| {
            let here = at;
            at += fp
                .buffer_bytes(BufferId(u32::try_from(i).expect("few")), batch)
                .next_multiple_of(256);
            here
        })
        .collect();
    Arena {
        offsets,
        total_bytes: at,
    }
}

#[test]
fn the_steps_of_a_block_are_fp16_and_a_class_head_stays_in_the_fp32_island_behind_one_cast() {
    let p = block();
    assert_eq!(
        island_steps(&p),
        [
            false, false, false, false, false, false, false, false, false, true, false
        ],
        "only the class head, which a softmax reads"
    );
    let fp = fp16(&p);
    // The first layer to the GELU touch FP16 only. The layer norm's output is read by the island
    // head too: it keeps its FP32 buffer and the layer norm writes a twin of it in FP16.
    for (buf, format) in fp.formats.iter().take(6).enumerate() {
        assert_eq!(*format, Format::F16, "buffer {buf}");
    }
    assert_eq!(fp.formats[6], Format::F32);
    assert_eq!(fp.formats[7], Format::F32);
    assert_eq!(fp.formats[8], Format::F32);
    // The one cast: the twin of the layer norm's output, whole, to FP32 just before the class head.
    assert_eq!(fp.casts.len(), 1);
    assert_eq!(fp.casts[0].to, Format::F32);
    assert_eq!(fp.casts[0].at, 9);
    assert_eq!(fp.casts[0].dst, whole(6, 32));
    assert_eq!(fp.formats[fp.casts[0].src.buf.0 as usize], Format::F16);
    assert!(fp.needs_ocr16());
}

#[test]
fn the_weights_of_a_block_are_fp16_where_a_kernel_reads_fp16_and_the_head_keeps_fp32() {
    let fp = fp16(&block());
    assert!(fp.needs_ocr16());
    // Weights: the tensor cores' and the FP16 linear layer's, the layer norm's gain and bias are
    // FP16; the head keeps FP32 (its pad logit of minus 1e30 is no FP16 value) and so does every
    // convolution bias.
    let formats = &fp.weight_formats;
    assert_eq!(formats[0], Format::F16);
    assert_eq!(formats[1], Format::F32);
    assert_eq!(formats[2], Format::F16);
    assert_eq!(formats[3], Format::F32);
    assert_eq!(formats[6], Format::F16);
    assert_eq!(
        formats[7],
        Format::F16,
        "the product's bias is the output's type"
    );
    assert_eq!(formats[8], Format::F16);
    assert_eq!(formats[9], Format::F16);
    assert_eq!(formats[10], Format::F32);
    assert_eq!(formats[11], Format::F32);
}

#[test]
fn the_pool_and_product_of_a_classification_tail_stay_fp32_as_before() {
    // A dense layer, the global pool, a linear layer and a softmax: the tail of a classifier.
    let p = Program {
        buffers: vec![
            desc(64, 16),
            desc(64, 16),
            desc(1, 16),
            desc(1, 8),
            desc(1, 8),
        ],
        weights: vec![
            weight(16 * 8),
            weight(16),
            weight(16 * 16),
            weight(16),
            weight(8 * 16),
            weight(8),
        ],
        steps: vec![
            Step::First(FirstConv {
                dst: whole(0, 16),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::None,
                centred: false,
                in_hw: (8, 8),
            }),
            conv(whole(0, 16), whole(1, 16), 2, (8, 8), Activation::Silu),
            Step::GlobalPool(GlobalPool {
                src: whole(1, 16),
                dst: whole(2, 16),
                in_hw: (8, 8),
            }),
            linear(whole(2, 16), whole(3, 8), 4, 1),
            Step::Softmax(Softmax {
                src: whole(3, 8),
                dst: whole(4, 8),
                rows: 1,
            }),
        ],
        input: ProgramInput::Planes { hw: (8, 8) },
        output: BufferId(4),
    };
    assert_eq!(island_steps(&p), [false, false, true, true, false]);
    let fp = fp16(&p);
    assert!(
        !fp.needs_ocr16(),
        "the pool is an island step, no ocr16 area"
    );
    assert_eq!(fp.weight_formats[4], Format::F32);
    assert_eq!(fp.weight_formats[5], Format::F32);
    assert_eq!(fp.fp16_steps, [true, true, false, false, false]);
}

#[test]
fn a_product_that_does_not_read_or_write_whole_rows_is_refused() {
    let mut p = block();
    // The first linear layer writes 28 channels (and the GELU, the layer norm and the head follow
    // at 28): not whole 16-byte rows.
    p.buffers[5] = desc(64, 28);
    p.buffers[6] = desc(64, 28);
    p.weights[6] = weight(28 * 16);
    p.weights[7] = weight(28);
    p.weights[8] = weight(28);
    p.weights[9] = weight(28);
    p.weights[10] = weight(12 * 28);
    p.steps[6] = linear(whole(2, 16), whole(5, 28), 6, 64);
    p.steps[7] = Step::Gelu(InPlace {
        x: whole(5, 28),
        rows: 64,
    });
    p.steps[8] = Step::LayerNorm(LayerNorm {
        src: whole(5, 28),
        dst: whole(6, 28),
        weight: WeightId(8),
        bias: WeightId(9),
        rows: 64,
        eps: 1e-5,
    });
    p.steps[9] = linear(whole(6, 28), whole(7, 12), 10, 64);
    assert_eq!(
        Fp16Program::new(&p),
        Err(Fp16Error::ProductWidth {
            step: 6,
            k: 16,
            n: 28
        })
    );
}

/// The kernels (`(area, entry)`) each op of `ops` launches, in order, for the ops `pick` selects.
fn entries_of(ops: &[Op], pick: fn(&Op) -> bool) -> Vec<(NnKernels, &'static str)> {
    ops.iter()
        .filter(|op| pick(op))
        .flat_map(|op| op.entries().iter().copied())
        .collect()
}

#[test]
fn a_block_lowers_each_fp16_step_to_its_op_and_keeps_the_head_fp32() {
    let fp = fp16(&block());
    let plan = launches_fp16(&fp, &arena_of(&fp, 2), 2, &Fixed).expect("lowers");
    let named = |f: fn(&Op) -> bool| plan.ops.iter().filter(|o| f(o)).count();
    assert_eq!(named(|o| matches!(o, Op::Window16(_))), 1);
    assert_eq!(named(|o| matches!(o, Op::GlobalPool16(_))), 1);
    assert_eq!(named(|o| matches!(o, Op::Scale16(_))), 1);
    assert_eq!(named(|o| matches!(o, Op::Gelu16(_))), 1);
    assert_eq!(named(|o| matches!(o, Op::LayerNorm16(_))), 1);
    assert_eq!(named(|o| matches!(o, Op::Linear16(_))), 1);
    assert_eq!(named(|o| matches!(o, Op::Linear(_))), 1, "the head is FP32");
    assert_eq!(named(|o| matches!(o, Op::Softmax(_))), 1);
    // The layer norm's gain and bias and the FP16 product's weight are two-byte weights.
    assert_eq!(plan.weight_formats[8], Format::F16);
    assert_eq!(plan.weight_bytes[6], 32 * 16 * 2);
    assert_eq!(plan.weight_bytes[10], 12 * 32 * 4);
}

fn lowered(fp: &Fp16Program) -> Vec<Op> {
    launches_fp16(fp, &arena_of(fp, 2), 2, &Fixed)
        .expect("lowers")
        .ops
}

#[test]
fn a_product_and_the_gelu_of_its_output_lower_to_one_gelu_epilogue_product_only_when_asked() {
    let plain = lowered(&fp16(&block()));
    let fused = lowered(&fp16(&block()).with_gelu_epilogue(true));
    let count = |ops: &[Op], f: fn(&Op) -> bool| ops.iter().filter(|o| f(o)).count();
    assert_eq!(count(&plain, |o| matches!(o, Op::LinearGelu16(_))), 0);
    assert_eq!(count(&plain, |o| matches!(o, Op::Gelu16(_))), 1);
    assert_eq!(count(&fused, |o| matches!(o, Op::LinearGelu16(_))), 1);
    assert_eq!(count(&fused, |o| matches!(o, Op::Gelu16(_))), 0);
    assert_eq!(count(&fused, |o| matches!(o, Op::Linear16(_))), 0);
    assert_eq!(fused.len() + 1, plain.len(), "one launch fewer");
    let op = fused
        .iter()
        .find(|o| matches!(o, Op::LinearGelu16(_)))
        .expect("fused");
    assert!(op.needs_linear() && op.entries().is_empty());
}

#[test]
fn a_product_with_a_residual_is_never_fused_with_a_gelu() {
    let mut p = block();
    let Step::Linear(l) = &mut p.steps[6] else {
        panic!("step 6 is the product");
    };
    l.residual = Some(l.dst);
    let ops = lowered(&fp16(&p).with_gelu_epilogue(true));
    assert!(!ops.iter().any(|o| matches!(o, Op::LinearGelu16(_))));
    assert!(ops.iter().any(|o| matches!(o, Op::Gelu16(_))));
}

#[test]
fn the_window_pool_and_gate_run_from_the_ocr16_area_and_the_product_from_cublaslt() {
    let fp = fp16(&block());
    let plan = launches_fp16(&fp, &arena_of(&fp, 2), 2, &Fixed).expect("lowers");
    assert_eq!(
        entries_of(&plan.ops, Op::needs_ocr16),
        [
            (NnKernels::Ocr16, "ocr16_window_f16"),
            (NnKernels::Ocr16, "ocr16_gpool_f16"),
            (NnKernels::Ocr16, "ocr16_scale_f16"),
        ]
    );
    assert_eq!(
        entries_of(&plan.ops, |o| matches!(o, Op::Gelu16(_))),
        [(NnKernels::Gelu, "gelu_erf_f16")]
    );
    assert_eq!(
        entries_of(&plan.ops, |o| matches!(o, Op::LayerNorm16(_))),
        [(NnKernels::Norm, "norm_layernorm_f16")]
    );
    let product: Vec<&Op> = plan
        .ops
        .iter()
        .filter(|o| matches!(o, Op::Linear16(_)))
        .collect();
    assert!(
        product
            .iter()
            .all(|o| o.entries().is_empty() && o.needs_linear())
    );
    assert_eq!(plan.ops.iter().filter(|o| o.needs_transformer()).count(), 1);
}

#[test]
fn rotary_embedding_row_tables_and_attention_have_fp16_forms_with_fp32_rotary_tables() {
    let p = attention();
    // The class head is the program's answer, so it stays an FP32 island behind one cast.
    assert_eq!(
        island_steps(&p),
        [false, false, false, false, false, false, false, true]
    );
    let fp = fp16(&p);
    assert_eq!(fp.formats[0], Format::F16);
    assert_eq!(fp.formats[1], Format::F16);
    // The layer norm's output feeds the island head: an FP32 buffer with an FP16 twin.
    assert_eq!(fp.formats[3], Format::F32);
    assert_eq!(fp.casts.len(), 1);
    assert_eq!(fp.weight_formats[2], Format::F32, "the rotary tables");
    assert_eq!(fp.weight_formats[3], Format::F32);
    assert_eq!(fp.weight_formats[4], Format::F16, "the row table");
}

#[test]
fn the_attention_program_lowers_to_the_f16_entries_of_the_attn_area() {
    let fp = fp16(&attention());
    let plan = launches_fp16(&fp, &arena_of(&fp, 1), 1, &Fixed).expect("lowers");
    assert!(plan.ops.iter().any(|o| matches!(o, Op::Rows16(r) if r.add)));
    assert_eq!(
        entries_of(&plan.ops, |o| matches!(
            o,
            Op::Rope16(_) | Op::Sdpa16(_) | Op::Rows16(_)
        )),
        [
            (NnKernels::Attn, "attn_addrows_f16"),
            (NnKernels::Attn, "attn_rope_f16"),
            (NnKernels::Attn, "attn_sdpa_f16"),
        ]
    );
    assert_eq!(plan.ops.iter().filter(|o| o.needs_transformer()).count(), 4);
    assert!(plan.ops.iter().any(|o| matches!(o, Op::Linear16(_))));
    assert!(!plan.ops.iter().any(Op::needs_ocr16));
}

/// The head of a vision transformer: a residual stream a layer norm and a residual product update,
/// then a projection and an L2 normalisation (the program's output).
fn projected_stream() -> Program {
    use gpu_nn::net::vit::{L2Norm, Linear, Rows};
    Program {
        buffers: vec![desc(1, 16), desc(1, 16), desc(1, 8), desc(1, 8)],
        weights: vec![
            weight(16),
            weight(16),
            weight(16),
            weight(16 * 16),
            weight(16),
            weight(8 * 16),
            weight(8),
        ],
        steps: vec![
            Step::SetRows(Rows {
                x: whole(0, 16),
                rows: 1,
                table: WeightId(0),
            }),
            Step::LayerNorm(LayerNorm {
                src: whole(0, 16),
                dst: whole(1, 16),
                weight: WeightId(1),
                bias: WeightId(2),
                rows: 1,
                eps: 1e-5,
            }),
            Step::Linear(Linear {
                src: whole(1, 16),
                dst: whole(0, 16),
                residual: Some(whole(0, 16)),
                weight: WeightId(3),
                bias: WeightId(4),
                rows: 1,
            }),
            linear(whole(0, 16), whole(2, 8), 5, 1),
            Step::L2Norm(L2Norm {
                src: whole(2, 8),
                dst: whole(3, 8),
                rows: 1,
                eps: 1e-12,
            }),
        ],
        input: ProgramInput::Planes { hw: (1, 1) },
        output: BufferId(3),
    }
}

#[test]
fn a_projection_out_of_a_residual_stream_reads_a_cast_of_it_and_the_stream_stays_fp16() {
    let p = projected_stream();
    assert_eq!(
        island_steps(&p),
        [false, false, false, true, false],
        "only the projection that the normalisation reads"
    );
    let fp = fp16(&p);
    assert_eq!(fp.formats[1], Format::F16);
    // The stream is touched by the FP16 steps and the island projection: its twin is cast whole to
    // FP32 just before the projection.
    assert_eq!(fp.casts.len(), 1);
    assert_eq!((fp.casts[0].to, fp.casts[0].at), (Format::F32, 3));
    assert_eq!(fp.casts[0].dst, whole(0, 16));
    // The residual product updates the twin: its residual follows its output there.
    let Step::Linear(update) = &fp.program.steps[2] else {
        panic!("the residual product");
    };
    assert_eq!(update.residual, Some(update.dst));
    assert_ne!(update.dst.buf, BufferId(0), "the twin");
    assert_eq!(fp.weight_formats[3], Format::F16, "the residual product");
    assert_eq!(fp.weight_formats[5], Format::F32, "the island projection");
}

#[test]
fn a_gelu_between_two_products_keeps_the_first_in_fp16_when_the_second_is_the_answer() {
    // A program cut at the end of a block: product, GELU in place, product (the answer). The second
    // product is the island (the program's output is FP32); the first is read by the GELU, an FP16
    // step, so it stays FP16 and a cast takes the GELU's result to the island.
    let p = Program {
        buffers: vec![desc(64, 16), desc(64, 32), desc(64, 16)],
        weights: vec![
            weight(16 * 8),
            weight(16),
            weight(32 * 16),
            weight(32),
            weight(16 * 32),
            weight(16),
        ],
        steps: vec![
            Step::First(FirstConv {
                dst: whole(0, 16),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::None,
                centred: false,
                in_hw: (8, 8),
            }),
            linear(whole(0, 16), whole(1, 32), 2, 64),
            Step::Gelu(InPlace {
                x: whole(1, 32),
                rows: 64,
            }),
            linear(whole(1, 32), whole(2, 16), 4, 64),
        ],
        input: ProgramInput::Planes { hw: (8, 8) },
        output: BufferId(2),
    };
    assert_eq!(island_steps(&p), [false, false, false, true]);
    let fp = fp16(&p);
    assert_eq!(fp.fp16_steps, [true, true, true, false]);
    assert_eq!(fp.casts.len(), 1);
    assert_eq!(fp.weight_formats[2], Format::F16);
    assert_eq!(
        fp.weight_formats[4],
        Format::F32,
        "the product the answer reads"
    );
}

/// Self-attention of `heads` heads of `head_dim` over 8 tokens of a fused `qkv` buffer, the program's
/// answer.
fn self_attention(heads: usize, head_dim: usize, causal: bool) -> Program {
    use gpu_nn::net::vit::Sdpa;
    let c = heads * head_dim;
    let part = |at: usize| seq_programs::view(0, at * c, c);
    Program {
        buffers: vec![desc(8, 3 * c), desc(8, c)],
        weights: vec![],
        steps: vec![Step::Sdpa(Sdpa {
            q: part(0),
            k: part(1),
            v: part(2),
            out: whole(1, c),
            lq: 8,
            lk: 8,
            heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            causal,
        })],
        input: ProgramInput::Planes { hw: (1, 1) },
        output: BufferId(1),
    }
}

#[test]
fn attention_of_heads_of_64_and_32_lowers_to_the_tensor_core_kernels_and_the_rest_to_the_scalar_one()
 {
    let entry = |heads, head_dim, causal| {
        let p = self_attention(heads, head_dim, causal);
        let fp = fp16(&p);
        let plan = launches_fp16(&fp, &arena_of(&fp, 2), 2, &Fixed).expect("lowers");
        let ops: Vec<_> = plan
            .ops
            .iter()
            .filter(|o| matches!(o, Op::Sdpa16(_) | Op::SdpaFlash16(_)))
            .collect();
        assert_eq!(ops.len(), 1);
        assert_eq!(
            fp.needs_vit16(),
            ops[0].needs_vit16(),
            "the program says what its op needs"
        );
        ops[0].entries().to_vec()
    };
    assert_eq!(
        entry(2, 64, false),
        [(NnKernels::Vit16, "vit16_attn_h64_f16")]
    );
    assert_eq!(
        entry(4, 32, false),
        [(NnKernels::Vit16, "vit16_attn_h32_f16")]
    );
    // A head the kernels are not built for, and a causal mask, stay on the scalar kernel.
    assert_eq!(entry(2, 128, false), [(NnKernels::Attn, "attn_sdpa_f16")]);
    assert_eq!(entry(2, 56, false), [(NnKernels::Attn, "attn_sdpa_f16")]);
    assert_eq!(entry(2, 64, true), [(NnKernels::Attn, "attn_sdpa_f16")]);
}

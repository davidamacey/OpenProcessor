//! The lowering of the device runner, on any machine: the byte span and strides of every view
//! equal the host runner's element offsets, every op names kernels the launcher tables list, the
//! decode's scratch is cut into the two top-k key buffers, a plan that does not fit the arena is
//! refused, and a binary without the kernel areas refuses to load a runner.

#[path = "net_programs/mod.rs"]
mod net_programs;

use gpu_nn::kernels::norm::{ARGMAX_NARROW_MAX, TopkSizes};
use gpu_nn::kernels::{NnKernels, attn, conv, gelu, norm, yolo};
use gpu_nn::net::cuda::{LowerError, Op, Operand, Span, Spans, launches};
use gpu_nn::net::host::{Arena, word_index};
use gpu_nn::net::{Program, Step, View};
use gpu_nn::shape::Layout;
use net_programs::{BATCH, concat, decode, faces, maxblur, transformer};

/// `(view, operand, span)` of every view of `step` in the order `launches` names them.
fn views_of(program: &Program, step: &Step, op: &Op) -> Vec<(View, Operand, bool)> {
    match (step, op) {
        (Step::First(f), Op::First(o)) => vec![(f.dst, o.dst, true)],
        (Step::Conv(c), Op::Conv(o)) => {
            let mut v = vec![(c.src, o.src, false), (c.dst, o.dst, true)];
            if let (Some(r), Some(ro)) = (c.residual, o.residual) {
                v.push((r, ro, false));
            }
            v
        }
        (Step::MaxPool5(p) | Step::Upsample2(p), Op::Pool(o)) => {
            vec![(p.src, o.src, false), (p.dst, o.dst, true)]
        }
        (Step::Prelu(p), Op::Prelu(o)) => vec![(p.x, o.x, true)],
        // The classifier reads its map as one row of the whole image: its source strides are the
        // row's, checked on their own (`net_faces`).
        (Step::MapLinear(l), Op::Linear(o)) => vec![(l.dst, o.dst, true)],
        _ => dense_and_vit_views(program, step, op),
    }
}

/// The views of the vision-transformer steps; the norm and GELU launchers name a whole buffer, so
/// their operand is that buffer's own strides.
fn dense_and_vit_views(program: &Program, step: &Step, op: &Op) -> Vec<(View, Operand, bool)> {
    let whole = |view: View, slot: usize| {
        let b = program.buffers[view.buf.0 as usize];
        let layout = Layout {
            pix: b.c,
            img: b.rows * b.c,
        };
        Operand { slot, layout }
    };
    match (step, op) {
        (Step::Linear(l), Op::Linear(o)) => vec![(l.src, o.src, false), (l.dst, o.dst, true)],
        (Step::LayerNorm(n), Op::LayerNorm(o)) => vec![
            (n.src, whole(n.src, o.src), false),
            (n.dst, whole(n.dst, o.dst), true),
        ],
        (Step::Gelu(g), Op::Gelu(o)) => vec![(g.x, whole(g.x, o.x), true)],
        (Step::Rope(r), Op::Rope(o)) => vec![(r.x, o.x, true)],
        (Step::Sdpa(a), Op::Sdpa(o)) => vec![
            (a.q, o.q, false),
            (a.k, o.k, false),
            (a.v, o.v, false),
            (a.out, o.out, true),
        ],
        (Step::AddRows(r) | Step::SetRows(r), Op::Rows(o)) => vec![(r.x, o.x, true)],
        (Step::L2Norm(n), Op::L2Norm(o)) => vec![
            (n.src, whole(n.src, o.src), false),
            (n.dst, whole(n.dst, o.dst), true),
        ],
        _ => Vec::new(),
    }
}

fn span(spans: &Spans, slot: usize) -> Span {
    spans.as_slice()[slot]
}

/// Every view of every step of `program` starts at the arena word the host runner uses, in every
/// image and pixel; returns the elements compared.
fn assert_views_match_host(program: &Program, arena: &Arena) -> usize {
    let plan = launches(program, arena, BATCH).expect("the program lowers");
    assert_eq!(plan.ops.len(), program.steps.len());
    let mut checked = 0;
    for (step, op) in program.steps.iter().zip(&plan.ops) {
        for (view, operand, written) in views_of(program, step, op) {
            let pool = if written {
                &plan.pools.f32_write
            } else {
                &plan.pools.f32_read
            };
            let at = span(pool, operand.slot);
            let buffer = program.buffers[view.buf.0 as usize];
            for n in 0..BATCH {
                for p in 0..buffer.rows - view.row_off {
                    for c in 0..view.c {
                        let device = (at.byte / 4) as usize + operand.layout.at(n, p, c);
                        let host = word_index(program, arena, view, (n, p, c));
                        assert_eq!(device, host, "{view:?} image {n} pixel {p} channel {c}");
                        checked += 1;
                    }
                }
            }
        }
    }
    checked
}

#[test]
fn every_view_starts_where_the_host_runner_reads_and_writes_it() {
    let (program, _, arena) = concat();
    assert!(assert_views_match_host(&program, &arena) > 1000);
}

#[test]
fn every_view_of_every_transformer_step_starts_where_the_host_runner_puts_it() {
    let (program, _, arena) = transformer();
    let plan = launches(&program, &arena, BATCH).expect("lowers");
    assert_eq!(plan.ops.len(), program.steps.len());
    assert!(assert_views_match_host(&program, &arena) > 2000);
}

#[test]
fn views_of_a_concatenation_overlap_in_address_and_stay_in_their_buffer() {
    let (program, _, arena) = concat();
    let plan = launches(&program, &arena, BATCH).expect("the program lowers");
    let (Op::First(first), Op::Conv(second), Op::Conv(third)) =
        (plan.ops[0], plan.ops[1], plan.ops[4])
    else {
        panic!("unexpected ops");
    };
    // Channels 0..4 and 4..8 of buffer 0: the second view starts 4 floats into the first's run.
    let a = span(&plan.pools.f32_write, first.dst.slot);
    let b = span(&plan.pools.f32_write, second.dst.slot);
    assert_eq!(b.byte, a.byte + 16);
    assert_eq!(a.len, b.len + 4);
    // The whole-concatenation read starts at the buffer; the offset view of buffer 3 skips 16 rows.
    let all = span(&plan.pools.f32_read, third.src.slot);
    assert_eq!((all.byte, all.len), (0, BATCH * 16 * 8));
    let late = span(&plan.pools.f32_write, third.dst.slot);
    assert_eq!(late.byte, 8192 + 4 * 16 * 4);
    assert_eq!(late.len, BATCH * 32 * 4 - 16 * 4);
    for s in plan
        .pools
        .f32_read
        .as_slice()
        .iter()
        .chain(plan.pools.f32_write.as_slice())
    {
        assert!(s.byte + 4 * s.len as u64 <= plan.arena_bytes);
    }
    assert_eq!(plan.arena_bytes, 8192 + 1024);
}

fn abi_lists(area: NnKernels, entry: &str) -> bool {
    let tables: &[&[(&str, &str)]] = match area {
        NnKernels::Conv => &[conv::ABI],
        NnKernels::Yolo => &[yolo::ABI],
        NnKernels::Norm => &[norm::ABI, norm::ABI_F32_ONLY],
        NnKernels::Gelu => &[gelu::ABI],
        NnKernels::Attn => &[attn::ABI],
        _ => &[],
    };
    tables
        .iter()
        .flat_map(|t| t.iter())
        .any(|(base, _)| entry == *base || entry.strip_suffix("_f32").is_some_and(|b| b == *base))
}

#[test]
fn every_op_launches_kernels_the_launcher_tables_list() {
    let (conv_program, _, arena) = concat();
    let (decode_program, decode_arena) = decode(3, 84, 84, 1 << 12);
    let (vit_program, _, vit_arena) = transformer();
    let (blur_program, _, blur_arena) = maxblur();
    let (faces_program, _, faces_arena) = faces();
    let mut seen = std::collections::BTreeSet::new();
    for (program, arena) in [
        (&conv_program, &arena),
        (&decode_program, &decode_arena),
        (&vit_program, &vit_arena),
        (&blur_program, &blur_arena),
        (&faces_program, &faces_arena),
    ] {
        for op in launches(program, arena, BATCH).expect("lowers").ops {
            for (area, entry) in op.entries() {
                assert!(
                    area.host_entry_points().contains(entry),
                    "{entry} is not an entry of {area:?}"
                );
                assert!(abi_lists(*area, entry), "{entry} has no ABI row");
                seen.insert(*entry);
            }
        }
    }
    for entry in [
        "conv_first_u8_f32",
        "conv_nhwc_f32",
        "conv_maxblur_f32",
        "conv_prelu_f32",
        "yolo_maxpool5_f32",
        "yolo_upsample2_f32",
        "norm_argmax_small_f32",
        "norm_topk_select",
        "yolo_gather_scores_f32",
        "yolo_decode_rows_f32",
        "norm_layernorm_f32",
        "norm_l2_f32",
        "gelu_erf_f32",
        "attn_rope_f32",
        "attn_sdpa_f32",
        "attn_addrows_f32",
        "attn_setrows_f32",
    ] {
        assert!(seen.contains(entry), "{entry} is never launched");
    }
}

#[test]
fn the_decode_launches_the_arg_max_its_class_count_calls_for() {
    let launched = |nc: usize| -> Vec<&'static str> {
        let (anchors, k) = (84, 84);
        let (program, arena) = decode(nc, anchors, k, 2 * TopkSizes::words_per_image(k));
        let plan = launches(&program, &arena, BATCH).expect("the decode lowers");
        plan.ops[0].entries().iter().map(|(_, e)| *e).collect()
    };
    let tail = [
        "norm_topk_select",
        "yolo_gather_scores_f32",
        "norm_topk_select",
        "yolo_decode_rows_f32",
    ];
    let with = |first: &'static str| [&[first][..], &tail[..]].concat();
    assert_eq!(launched(1), tail);
    assert_eq!(launched(2), with("norm_argmax_small_f32"));
    assert_eq!(launched(ARGMAX_NARROW_MAX), with("norm_argmax_small_f32"));
    assert_eq!(launched(ARGMAX_NARROW_MAX + 1), with("norm_argmax_f32"));
}

#[test]
fn a_wide_decode_needs_only_the_keys_the_kernel_stages() {
    // Past one old 2048-score chunk: the one-block radix top-k stages `k` keys per row whatever `n`.
    let (anchors, k, nc) = (8400, 300, 3);
    let scratch = 2 * TopkSizes::words_per_image(k);
    assert_eq!(scratch, 4 * k);
    let (program, arena) = decode(nc, anchors, k, scratch);
    let plan = launches(&program, &arena, BATCH).expect("the decode lowers");
    let Op::Decode(d) = plan.ops[0] else {
        panic!("a decode");
    };
    assert_eq!(span(&plan.pools.u64_write, d.partial_first).len, BATCH * k);
    assert_eq!(span(&plan.pools.u64_write, d.partial_second).len, BATCH * k);
    let (program, arena) = decode(nc, anchors, k, scratch - 1);
    assert!(
        matches!(launches(&program, &arena, BATCH), Err(LowerError::Plan(m)) if m.contains("scratch"))
    );
}

#[test]
fn the_decode_cuts_its_scratch_into_the_two_top_k_key_buffers() {
    let (anchors, k, nc) = (84, 84, 3);
    let chunks = TopkSizes::new(BATCH, anchors, k).expect("sizes");
    let second = TopkSizes::new(BATCH, k * nc, k).expect("sizes");
    // Words per image of both key buffers: two words per `u64` key.
    let scratch = (chunks.partial + second.partial) * 2 / BATCH;
    let (program, arena) = decode(nc, anchors, k, scratch);
    let plan = launches(&program, &arena, BATCH).expect("the decode lowers");
    let Op::Decode(d) = plan.ops[0] else {
        panic!("a decode");
    };
    let first_keys = span(&plan.pools.u64_write, d.partial_first);
    let second_keys = span(&plan.pools.u64_write, d.partial_second);
    assert_eq!(first_keys.len, chunks.partial);
    assert_eq!(second_keys.len, second.partial);
    assert_eq!(
        second_keys.byte,
        first_keys.byte + 8 * first_keys.len as u64
    );
    assert_eq!(first_keys.byte, arena.offsets[7]);
    // The selections are written by a top-k and read by the next launch: one span, two pools.
    assert_eq!(
        span(&plan.pools.u32_write, d.sel1.write),
        span(&plan.pools.u32_read, d.sel1.read)
    );
    assert_eq!(span(&plan.pools.u32_write, d.sel1.write).len, 2 * BATCH * k);
    assert_eq!(span(&plan.pools.f32_read, d.cls).len, BATCH * anchors * nc);
    assert_eq!(
        span(&plan.pools.u32_write, d.best_index).len,
        BATCH * anchors
    );
    // One word fewer per image than the keys need.
    let (program, arena) = decode(nc, anchors, k, scratch - 1);
    assert!(
        matches!(launches(&program, &arena, BATCH), Err(LowerError::Plan(m)) if m.contains("scratch"))
    );
}

#[test]
fn a_plan_that_does_not_place_the_buffers_in_the_arena_is_refused() {
    let (program, _, arena) = concat();
    assert_eq!(launches(&program, &arena, 0), Err(LowerError::EmptyBatch));
    let mut short = arena.clone();
    short.total_bytes -= 4;
    assert!(
        matches!(launches(&program, &short, BATCH), Err(LowerError::Plan(m)) if m.contains("buffer 3"))
    );
    let mut unaligned = arena.clone();
    unaligned.offsets[1] += 4;
    assert!(matches!(
        launches(&program, &unaligned, BATCH),
        Err(LowerError::Plan(_))
    ));
    let mut missing = arena.clone();
    missing.offsets.pop();
    assert!(
        matches!(launches(&program, &missing, BATCH), Err(LowerError::Plan(m)) if m.contains("offsets"))
    );
    let mut broken: Program = program;
    broken.weights.pop();
    assert!(matches!(
        launches(&broken, &arena, BATCH),
        Err(LowerError::Program(_))
    ));
}

#[cfg(not(feature = "kernels-sm75"))]
#[test]
fn a_binary_without_the_kernel_areas_refuses_to_load_a_runner() {
    use gpu_nn::net::cuda::{CudaRunError, Runner};
    let error = Runner::check_built().expect_err("no area is embedded in this build");
    assert!(
        matches!(
            &error,
            CudaRunError::AreaNotBuilt {
                area: "conv",
                feature: "kernels"
            }
        ),
        "{error:?}"
    );
    assert!(error.to_string().contains("not built into this binary"));
}

#[cfg(not(feature = "kernels-sm75"))]
#[test]
fn a_binary_without_the_transformer_areas_refuses_to_add_them() {
    use gpu_nn::net::cuda::{CudaRunError, Runner};
    let error = Runner::check_transformer_built().expect_err("no area is embedded in this build");
    assert!(
        matches!(
            &error,
            CudaRunError::AreaNotBuilt {
                area: "gelu",
                feature: "kernels"
            }
        ),
        "{error:?}"
    );
}

/// The ops of the transformer program, by the step that made them.
fn vit_ops() -> (Program, Arena, Vec<Op>) {
    let (program, _, arena) = transformer();
    let ops = launches(&program, &arena, BATCH).expect("lowers").ops;
    (program, arena, ops)
}

#[test]
fn a_product_is_one_launch_per_image_with_the_views_strides() {
    let (_, _, ops) = vit_ops();
    // The fused qkv product: 4 tokens of 32 channels to 96, a batch of two images.
    let Op::Linear(qkv) = ops[4] else {
        panic!("a product");
    };
    assert_eq!(
        (qkv.shape.batch, qkv.shape.rows, qkv.shape.k, qkv.shape.n),
        (BATCH, 4, 32, 96)
    );
    assert_eq!((qkv.src.layout.pix, qkv.dst.layout.pix), (32, 96));
    assert!(!qkv.accumulate);
    // The output product reads its destination as its residual: beta = 1 over the stream.
    let (Op::Linear(out), Op::Linear(proj)) = (ops[7], ops[10]) else {
        panic!("products");
    };
    assert!(out.accumulate && proj.accumulate);
    // The product over the first token only is one row per image of the stream's buffer.
    let Op::Linear(first) = ops[11] else {
        panic!("a product");
    };
    assert_eq!(first.shape.rows, 1);
    assert_eq!(
        first.src.layout.img,
        4 * 32,
        "the images are a whole stream apart"
    );
    // The products need cuBLASLt (`with_linear`), the rest of the vision-transformer steps the
    // `gelu` and `attn` areas (`with_transformer`).
    assert!(ops.iter().filter(|o| o.needs_transformer()).count() >= 5);
    assert!(ops.iter().filter(|o| o.needs_linear()).count() >= 5);
    assert!(!ops[2].needs_transformer(), "layer norm is the norm area's");
}

#[test]
fn a_norm_or_gelu_that_is_not_a_whole_buffer_is_refused() {
    let (mut program, arena, _) = vit_ops();
    // Normalise only the first three tokens of the stream: the launcher walks whole rows of one
    // contiguous buffer, so a row range is a different, refused, step.
    let Step::LayerNorm(n) = &mut program.steps[2] else {
        panic!("a norm");
    };
    n.rows = 3;
    assert!(matches!(
        launches(&program, &arena, BATCH),
        Err(LowerError::Unsupported { step: 2, .. })
    ));
    let (mut program, arena, _) = vit_ops();
    let Step::Gelu(g) = &mut program.steps[9] else {
        panic!("a gelu");
    };
    g.x.c_off = 0;
    g.x.c = 32;
    assert!(matches!(
        launches(&program, &arena, BATCH),
        Err(LowerError::Unsupported { step: 9, .. })
    ));
}

#[test]
fn a_product_whose_residual_is_not_its_output_or_whose_operand_is_unaligned_is_refused() {
    let (mut program, arena, _) = vit_ops();
    let Step::Linear(l) = &mut program.steps[7] else {
        panic!("a product");
    };
    l.residual = l.src.into();
    assert!(matches!(
        launches(&program, &arena, BATCH),
        Err(LowerError::Unsupported { step: 7, .. })
    ));
    // A buffer 8 bytes off the 16-byte boundary cuBLASLt wants.
    let (program, mut arena, _) = vit_ops();
    arena.offsets[1] += 8;
    arena.total_bytes += 8;
    assert!(matches!(
        launches(&program, &arena, BATCH),
        Err(LowerError::Unsupported { step: 4, .. })
    ));
}

#[test]
fn the_row_tables_and_the_rotary_embedding_are_written_in_place() {
    let (_, _, ops) = vit_ops();
    let (Op::Rows(set), Op::Rows(add), Op::Rope(rope)) = (ops[0], ops[1], ops[5]) else {
        panic!("tables and rope");
    };
    assert!(!set.add && add.add);
    assert_eq!((set.shape.rows, add.shape.rows, add.shape.c), (1, 3, 32));
    assert_eq!(
        (rope.shape.heads, rope.shape.head_dim, rope.shape.tokens),
        (2, 32, 4)
    );
    // The keys and values are views of one buffer, the queries another channel range of it.
    let Op::Sdpa(a) = ops[6] else {
        panic!("attention");
    };
    assert_eq!(a.k.layout, a.v.layout);
    assert_eq!((a.q.layout.pix, a.out.layout.pix), (96, 32));
    assert_eq!((a.shape.batch, a.shape.lq, a.shape.lk), (BATCH, 4, 4));
}

#[test]
fn every_view_of_the_face_steps_starts_where_the_host_runner_puts_it() {
    let (program, _, arena) = faces();
    assert!(assert_views_match_host(&program, &arena) > 500);
}

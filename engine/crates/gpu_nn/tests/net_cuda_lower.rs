//! The lowering of the device runner, on any machine: the byte span and strides of every view
//! equal the host runner's element offsets, every op names kernels the launcher tables list, the
//! decode's scratch is cut into the two top-k key buffers, a plan that does not fit the arena is
//! refused, and a binary without the kernel areas refuses to load a runner.

#[path = "net_programs/mod.rs"]
mod net_programs;

use gpu_nn::kernels::norm::TopkSizes;
use gpu_nn::kernels::{NnKernels, conv, norm, yolo};
use gpu_nn::net::cuda::{LowerError, Op, Operand, Span, Spans, launches};
use gpu_nn::net::host::word_index;
use gpu_nn::net::{Program, Step, View};
use net_programs::{BATCH, concat, decode};

/// `(view, operand, span)` of every view of `step` in the order `launches` names them.
fn views_of(step: &Step, op: &Op) -> Vec<(View, Operand, bool)> {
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
        _ => Vec::new(),
    }
}

fn span(spans: &Spans, slot: usize) -> Span {
    spans.as_slice()[slot]
}

#[test]
fn every_view_starts_where_the_host_runner_reads_and_writes_it() {
    let (program, _, arena) = concat();
    let plan = launches(&program, &arena, BATCH).expect("the program lowers");
    assert_eq!(plan.ops.len(), program.steps.len());
    let mut checked = 0;
    for (step, op) in program.steps.iter().zip(&plan.ops) {
        for (view, operand, written) in views_of(step, op) {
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
                        let host = word_index(&program, &arena, view, (n, p, c));
                        assert_eq!(device, host, "{view:?} image {n} pixel {p} channel {c}");
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 1000);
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
    let mut seen = std::collections::BTreeSet::new();
    for (program, arena) in [(&conv_program, &arena), (&decode_program, &decode_arena)] {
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
        "yolo_maxpool5_f32",
        "yolo_upsample2_f32",
        "norm_argmax_f32",
        "norm_topk_chunks",
        "norm_topk_merge",
        "yolo_gather_scores_f32",
        "yolo_decode_rows_f32",
    ] {
        assert!(seen.contains(entry), "{entry} is never launched");
    }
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

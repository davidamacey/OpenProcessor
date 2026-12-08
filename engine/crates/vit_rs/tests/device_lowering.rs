//! The device runner's lowering of the real tiny PE program at both buckets, on any machine: every
//! view of every step starts at the arena element the host runner uses for it, at batch 1 and 2,
//! every span lies inside the arena the plan allocates, and every step lowers (the products are
//! 16-byte aligned, the norms and the GELU take whole buffers).

mod common;

use common::{BUCKETS, tiny};
use gpu_nn::net::cuda::{Op, Spans, launches};
use gpu_nn::net::host::word_index;
use gpu_nn::net::{Step, View};
use gpu_nn::shape::Layout;
use vit_rs::arch::{Stop, lower};
use vit_rs::plan;

/// `(view, slot, layout, written)` of every view of `step`, in the pool of its role.
fn operands(
    program: &gpu_nn::net::Program,
    step: &Step,
    op: &Op,
) -> Vec<(View, usize, Layout, bool)> {
    let whole = |view: View| {
        let b = program.buffers[view.buf.0 as usize];
        Layout {
            pix: b.c,
            img: b.rows * b.c,
        }
    };
    match (step, op) {
        (Step::First(f), Op::First(o)) => vec![(f.dst, o.dst.slot, o.dst.layout, true)],
        (Step::Linear(l), Op::Linear(o)) => vec![
            (l.src, o.src.slot, o.src.layout, false),
            (l.dst, o.dst.slot, o.dst.layout, true),
        ],
        (Step::LayerNorm(n), Op::LayerNorm(o)) => {
            vec![
                (n.src, o.src, whole(n.src), false),
                (n.dst, o.dst, whole(n.dst), true),
            ]
        }
        (Step::Gelu(g), Op::Gelu(o)) => vec![(g.x, o.x, whole(g.x), true)],
        (Step::Rope(r), Op::Rope(o)) => vec![(r.x, o.x.slot, o.x.layout, true)],
        (Step::Sdpa(a), Op::Sdpa(o)) => vec![
            (a.q, o.q.slot, o.q.layout, false),
            (a.k, o.k.slot, o.k.layout, false),
            (a.v, o.v.slot, o.v.layout, false),
            (a.out, o.out.slot, o.out.layout, true),
        ],
        (Step::AddRows(r) | Step::SetRows(r), Op::Rows(o)) => {
            vec![(r.x, o.x.slot, o.x.layout, true)]
        }
        (Step::L2Norm(n), Op::L2Norm(o)) => {
            vec![
                (n.src, o.src, whole(n.src), false),
                (n.dst, o.dst, whole(n.dst), true),
            ]
        }
        _ => Vec::new(),
    }
}

fn inside(spans: &Spans, bytes: u64) {
    for s in spans.as_slice() {
        assert!(s.byte + 4 * s.len as u64 <= bytes, "{s:?} outside {bytes}");
    }
}

#[test]
fn every_view_of_the_tiny_pe_model_starts_where_the_host_runner_puts_it() {
    let (_, spec, _) = tiny();
    let mut views = 0;
    for size in BUCKETS {
        let program = lower(&spec, size, Stop::Embedding)
            .expect("the model lowers")
            .program;
        for batch in [1, 2] {
            let arena = plan::arena(&program, batch).expect("a plan");
            let launch = launches(&program, &arena, batch).expect("the program lowers to launches");
            assert_eq!(launch.ops.len(), program.steps.len());
            assert!(launch.arena_bytes <= arena.total_bytes);
            inside(&launch.pools.f32_read, arena.total_bytes);
            inside(&launch.pools.f32_write, arena.total_bytes);
            for (step, op) in program.steps.iter().zip(&launch.ops) {
                assert!(
                    !operands(&program, step, op).is_empty(),
                    "no operands compared for {step:?}"
                );
                for (view, slot, layout, written) in operands(&program, step, op) {
                    let pool = if written {
                        &launch.pools.f32_write
                    } else {
                        &launch.pools.f32_read
                    };
                    let at = pool.as_slice()[slot];
                    let rows = program.buffers[view.buf.0 as usize].rows - view.row_off;
                    for n in 0..batch {
                        // The first and last pixel and every channel of the view: the corners are
                        // where a wrong channel or row offset shows.
                        for p in [0, rows - 1] {
                            for c in 0..view.c {
                                assert_eq!(
                                    (at.byte / 4) as usize + layout.at(n, p, c),
                                    word_index(&program, &arena, view, (n, p, c)),
                                    "{size} px {view:?} image {n} pixel {p} channel {c}"
                                );
                                views += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(views > 20_000, "{views} view elements compared");
}

#[test]
fn every_kind_of_vision_transformer_step_is_launched_by_the_tiny_program() {
    let (_, spec, _) = tiny();
    let program = lower(&spec, BUCKETS[0], Stop::Embedding)
        .expect("lowers")
        .program;
    let arena = plan::arena(&program, 1).expect("a plan");
    let ops = launches(&program, &arena, 1).expect("lowers").ops;
    let has = |f: fn(&Op) -> bool| ops.iter().any(f);
    assert!(has(|o| matches!(o, Op::First(_))));
    assert!(
        has(|o| matches!(o, Op::Linear(l) if l.accumulate)),
        "a product with a residual"
    );
    assert!(has(|o| matches!(o, Op::Linear(l) if !l.accumulate)));
    assert!(has(|o| matches!(o, Op::LayerNorm(_))));
    assert!(has(|o| matches!(o, Op::Gelu(_))));
    assert!(has(|o| matches!(o, Op::Rope(_))));
    assert!(has(|o| matches!(o, Op::Sdpa(_))));
    assert!(has(|o| matches!(o, Op::Rows(r) if r.add)));
    assert!(has(|o| matches!(o, Op::Rows(r) if !r.add)));
    assert!(has(|o| matches!(o, Op::L2Norm(_))));
}

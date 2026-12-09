//! The device runner's lowering of the real tiny OCR programs, on any machine: every view of every
//! step starts at the arena element the host runner uses for it (batch 1 and 2), every span lies
//! inside the arena the plan allocates, every step lowers (the products are 16-byte aligned, the
//! norms, the GELU and the softmax take whole buffers), and the ops name kernels the launcher
//! tables list.

mod common;

use common::{tiny_det, tiny_rec};
use gpu_nn::kernels::{NnKernels, attn, clip, conv, gelu, norm, yolo};
use gpu_nn::net::cuda::{Op, launches};
use gpu_nn::net::host::word_index;
use gpu_nn::net::{Program, Step, View};
use gpu_nn::shape::Layout;
use ppocr_rs::graph::{lower_det, lower_rec};
use ppocr_rs::plan;

/// `(view, slot, layout, written)` of every view of `step` in the pool of its role.
fn lowered_views(program: &Program, step: &Step, op: &Op) -> Vec<(View, usize, Layout, bool)> {
    let whole = |view: View| {
        let b = program.buffers[view.buf.0 as usize];
        Layout {
            pix: b.c,
            img: b.rows * b.c,
        }
    };
    match (step, op) {
        (Step::First(f), Op::First(o)) => vec![(f.dst, o.dst.slot, o.dst.layout, true)],
        (Step::Conv(c), Op::Conv(o)) => {
            let mut v = vec![
                (c.src, o.src.slot, o.src.layout, false),
                (c.dst, o.dst.slot, o.dst.layout, true),
            ];
            if let (Some(r), Some(ro)) = (c.residual, o.residual) {
                v.push((r, ro.slot, ro.layout, false));
            }
            v
        }
        (Step::Upsample2(p), Op::Pool(o)) => vec![
            (p.src, o.src.slot, o.src.layout, false),
            (p.dst, o.dst.slot, o.dst.layout, true),
        ],
        (Step::Window(w), Op::Window(o)) => vec![
            (w.src, o.src.slot, o.src.layout, false),
            (w.dst, o.dst.slot, o.dst.layout, true),
        ],
        (Step::GlobalPool(p), Op::AvgPool(o)) => vec![
            (p.src, o.src.slot, o.src.layout, false),
            (p.dst, o.dst.slot, o.dst.layout, true),
        ],
        (Step::ChannelScale(s), Op::Scale(o)) => vec![
            (s.x, o.x.slot, o.x.layout, true),
            (s.gate, o.gate.slot, o.gate.layout, false),
        ],
        (Step::Linear(l), Op::Linear(o)) => vec![
            (l.src, o.src.slot, o.src.layout, false),
            (l.dst, o.dst.slot, o.dst.layout, true),
        ],
        (Step::LayerNorm(n), Op::LayerNorm(o)) => vec![
            (n.src, o.src, whole(n.src), false),
            (n.dst, o.dst, whole(n.dst), true),
        ],
        (Step::Gelu(g), Op::Gelu(o)) => vec![(g.x, o.x, whole(g.x), true)],
        (Step::Softmax(s), Op::Softmax(o)) => vec![
            (s.src, o.src, whole(s.src), false),
            (s.dst, o.dst, whole(s.dst), true),
        ],
        (Step::Sdpa(a), Op::Sdpa(o)) => vec![
            (a.q, o.q.slot, o.q.layout, false),
            (a.k, o.k.slot, o.k.layout, false),
            (a.v, o.v.slot, o.v.layout, false),
            (a.out, o.out.slot, o.out.layout, true),
        ],
        _ => Vec::new(),
    }
}

/// Lowers `program` for `batch` images and checks every view of every step starts at the arena
/// element the host runner uses (first and last pixel, every channel) and every step has views to
/// compare; returns the elements compared.
fn assert_lowering_matches_host(program: &Program, batch: usize) -> usize {
    let arena = plan::arena(program, batch).expect("a plan");
    let launch = launches(program, &arena, batch).expect("the program lowers to launches");
    assert_eq!(launch.ops.len(), program.steps.len());
    assert!(launch.arena_bytes <= arena.total_bytes);
    let mut compared = 0;
    for (step, op) in program.steps.iter().zip(&launch.ops) {
        let views = lowered_views(program, step, op);
        assert!(!views.is_empty(), "no operands compared for {step:?}");
        for (view, slot, layout, written) in views {
            let pool = if written {
                &launch.pools.f32_write
            } else {
                &launch.pools.f32_read
            };
            let at = pool.as_slice()[slot];
            let rows = program.buffers[view.buf.0 as usize].rows - view.row_off;
            for n in 0..batch {
                for p in [0, rows - 1] {
                    for c in 0..view.c {
                        assert_eq!(
                            (at.byte / 4) as usize + layout.at(n, p, c),
                            word_index(program, &arena, view, (n, p, c)),
                            "{view:?} image {n} pixel {p} channel {c}"
                        );
                        compared += 1;
                    }
                }
            }
        }
    }
    compared
}

fn programs() -> Vec<(&'static str, Program)> {
    let (_, det, _) = tiny_det();
    let (_, rec, _) = tiny_rec();
    vec![
        (
            "det 64x96",
            lower_det(&det, (64, 96)).expect("lowers").program,
        ),
        (
            "det 32x32",
            lower_det(&det, (32, 32)).expect("lowers").program,
        ),
        ("rec 72", lower_rec(&rec, 72).expect("lowers").program),
        ("rec 75", lower_rec(&rec, 75).expect("lowers").program),
    ]
}

fn listed(area: NnKernels, entry: &str) -> bool {
    let table: &[&str] = match area {
        NnKernels::Conv => conv::ENTRIES,
        NnKernels::Yolo => yolo::ENTRIES,
        NnKernels::Norm => norm::ENTRIES,
        NnKernels::Gelu => gelu::ENTRIES,
        NnKernels::Attn => attn::ENTRIES,
        NnKernels::Clip => clip::ENTRIES,
        other => panic!("{other:?} is not an area of these networks"),
    };
    table.contains(&entry)
}

#[test]
fn every_view_of_every_program_starts_where_the_host_runner_puts_it() {
    for (name, program) in programs() {
        let mut views = 0;
        for batch in [1, 2] {
            views += assert_lowering_matches_host(&program, batch);
        }
        assert!(views > 1_000, "{name}: {views} view elements compared");
    }
}

#[test]
fn every_op_names_kernels_the_launcher_tables_list_and_the_spans_fit_the_arena() {
    for (name, program) in programs() {
        for batch in [1, 2] {
            let arena = plan::arena(&program, batch).expect("a plan");
            let launch = launches(&program, &arena, batch).expect("lowers");
            for span in launch
                .pools
                .f32_read
                .as_slice()
                .iter()
                .chain(launch.pools.f32_write.as_slice())
            {
                assert!(
                    span.byte + 4 * span.len as u64 <= arena.total_bytes,
                    "{name}"
                );
            }
            for op in &launch.ops {
                for (area, entry) in op.entries() {
                    assert!(
                        listed(*area, entry),
                        "{name}: {entry} is in no launcher table"
                    );
                }
            }
        }
    }
}

#[test]
fn the_programs_need_the_window_the_clip_and_the_transformer_areas() {
    for (name, program) in programs() {
        let arena = plan::arena(&program, 1).expect("a plan");
        let launch = launches(&program, &arena, 1).expect("lowers");
        let entries: Vec<&str> = launch
            .ops
            .iter()
            .flat_map(|o| o.entries().iter().map(|(_, e)| *e))
            .collect();
        assert!(entries.contains(&"conv_window_f32"), "{name}");
        assert!(entries.contains(&"clip_scale_f32"), "{name}");
        assert!(launch.ops.iter().any(Op::needs_transformer), "{name}");
        assert!(launch.ops.iter().any(Op::needs_clip), "{name}");
    }
}

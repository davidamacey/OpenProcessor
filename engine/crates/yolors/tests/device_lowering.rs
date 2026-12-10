//! The device runner's lowering of the real tiny YOLO26 program, on any machine: every view of
//! every step starts at the arena element the host runner uses for it, at batch 1 and 2, and every
//! span lies inside the arena the plan allocates.

mod common;

use common::tiny;
use gpu_nn::net::cuda::{Op, Spans, launches};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::host::word_index;
use gpu_nn::net::{Step, View};
use yolors::arch::lower;
use yolors::plan;

fn operands(step: &Step, op: &Op) -> Vec<(View, usize, gpu_nn::shape::Layout, bool)> {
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
        (Step::MaxPool5(p) | Step::Upsample2(p), Op::Pool(o)) => vec![
            (p.src, o.src.slot, o.src.layout, false),
            (p.dst, o.dst.slot, o.dst.layout, true),
        ],
        (Step::Attn(a), Op::Attn(o)) => vec![
            (a.qkv, o.qkv.slot, o.qkv.layout, false),
            (a.ctx, o.ctx.slot, o.ctx.layout, true),
            (a.v_out, o.v.slot, o.v.layout, true),
        ],
        _ => Vec::new(),
    }
}

fn inside(spans: &Spans, bytes: u64) {
    for s in spans.as_slice() {
        assert!(s.byte + 4 * s.len as u64 <= bytes, "{s:?} outside {bytes}");
    }
}

#[test]
fn every_view_of_the_tiny_model_starts_where_the_host_runner_puts_it() {
    let (_, spec) = tiny();
    let lowered = lower(&spec, (64, 64)).expect("the model lowers");
    let program = &lowered.program;
    let mut views = 0;
    for batch in [1, 2] {
        let arena = plan::arena(program, batch, Precision::Fp32).expect("a plan");
        let launch = launches(program, &arena, batch).expect("the program lowers to launches");
        assert_eq!(launch.ops.len(), program.steps.len());
        assert!(launch.arena_bytes <= arena.total_bytes);
        for s in [
            &launch.pools.f32_read,
            &launch.pools.f32_write,
            &launch.pools.u32_read,
            &launch.pools.u32_write,
            &launch.pools.u64_write,
        ] {
            inside(s, arena.total_bytes);
        }
        for (step, op) in program.steps.iter().zip(&launch.ops) {
            for (view, slot, layout, written) in operands(step, op) {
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
                                word_index(program, &arena, view, (n, p, c)),
                                "{view:?} image {n} pixel {p} channel {c}"
                            );
                            views += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(views > 5000, "{views} view elements compared");
}

#[test]
fn the_decode_scratch_holds_only_the_two_top_k_selections_at_a_real_input_size() {
    let (_, spec) = tiny();
    let lowered = lower(&spec, (640, 640)).expect("the model lowers");
    let program = &lowered.program;
    let decodes: Vec<_> = program
        .steps
        .iter()
        .filter_map(|s| {
            if let Step::Decode(d) = s {
                Some(d)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(decodes.len(), 1);
    let d = decodes[0];
    let scratch = &program.buffers[d.buffers.scratch.0 as usize];
    assert_eq!(scratch.rows * scratch.c, 4 * d.k);
}

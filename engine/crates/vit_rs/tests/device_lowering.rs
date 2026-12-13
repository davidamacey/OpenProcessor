//! The device runner's lowering of the real tiny PE program at both buckets, on any machine: every
//! view of every step starts at the arena element the host runner uses for it, at batch 1 and 2,
//! every span lies inside the arena the plan allocates, and every step lowers (the products are
//! 16-byte aligned, the norms and the GELU take whole buffers).

mod common;

use common::{BUCKETS, assert_lowering_matches_host, tiny};
use gpu_nn::net::cuda::{Op, launches};
use vit_rs::arch::{Stop, lower};
use vit_rs::plan;

#[test]
fn every_view_of_the_tiny_pe_model_starts_where_the_host_runner_puts_it() {
    let (_, spec, _) = tiny();
    let mut views = 0;
    for size in BUCKETS {
        let program = lower(&spec, (size, size), Stop::Embedding)
            .expect("the model lowers")
            .program;
        for batch in [1, 2] {
            views += assert_lowering_matches_host(&program, batch);
        }
    }
    assert!(views > 2_000, "{views} view elements compared");
}

#[test]
fn every_kind_of_vision_transformer_step_is_launched_by_the_tiny_program() {
    let (_, spec, _) = tiny();
    let program = lower(&spec, (BUCKETS[0], BUCKETS[0]), Stop::Embedding)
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

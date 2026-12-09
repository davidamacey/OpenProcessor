//! The device runner's lowering of the real tiny CLIP-family programs, on any machine: every view
//! of every step starts at the arena element the host runner uses for it (batch 1 and 2), every
//! span lies inside the arena the plan allocates, every step lowers (the products are 16-byte
//! aligned, the norms and the GELU take whole buffers), the ops name kernels the launcher tables
//! list, and a token tower records its id bytes and vocabulary.

mod common;

use common::{assert_lowering_matches_host, image_tower, text_tower};
use gpu_nn::kernels::{NnKernels, attn, clip, conv, gelu, norm, yolo};
use gpu_nn::net::cuda::{Op, launches};
use gpu_nn::net::host::Arena;
use gpu_nn::net::{Program, Step};
use vit_rs::clip::Lowered;
use vit_rs::mobileclip::{self, Stop as ImageStop};
use vit_rs::plan;
use vit_rs::text::{self, Stop as TextStop};

fn image() -> Lowered {
    let (manifest, spec, _) = image_tower();
    mobileclip::lower(&spec, &manifest, &ImageStop::Embedding).expect("lowers")
}

fn tower(folder: &str) -> Lowered {
    let (_, spec, _) = text_tower(folder);
    text::lower(&spec, 16, TextStop::Embedding).expect("lowers")
}

fn listed(area: NnKernels, entry: &str) -> bool {
    let table: &[&str] = match area {
        NnKernels::Conv => conv::ENTRIES,
        NnKernels::Yolo => yolo::ENTRIES,
        NnKernels::Norm => norm::ENTRIES,
        NnKernels::Gelu => gelu::ENTRIES,
        NnKernels::Attn => attn::ENTRIES,
        NnKernels::Clip => clip::ENTRIES,
        other => panic!("{other:?} is not an area of these towers"),
    };
    table.contains(&entry)
}

#[test]
fn every_view_of_the_three_towers_starts_where_the_host_runner_puts_it() {
    for (name, lowered) in [
        ("image", image()),
        ("pe text", tower("tiny_pe_text")),
        ("mobileclip text", tower("tiny_mc_text")),
    ] {
        let mut views = 0;
        for batch in [1, 2] {
            views += assert_lowering_matches_host(&lowered.program, batch);
        }
        assert!(views > 2_000, "{name}: {views} view elements compared");
    }
}

fn plan_of(program: &Program, batch: usize) -> Arena {
    plan::arena(program, batch).expect("a plan")
}

#[test]
fn every_op_names_kernels_the_launcher_tables_list_and_the_spans_fit_the_arena() {
    for lowered in [image(), tower("tiny_pe_text"), tower("tiny_mc_text")] {
        let program = &lowered.program;
        for batch in [1, 2] {
            let arena = plan_of(program, batch);
            let launch = launches(program, &arena, batch).expect("lowers");
            assert_eq!(launch.ops.len(), program.steps.len());
            assert!(launch.arena_bytes <= arena.total_bytes);
            for span in launch
                .pools
                .f32_read
                .as_slice()
                .iter()
                .chain(launch.pools.f32_write.as_slice())
            {
                assert!(span.byte + 4 * span.len as u64 <= arena.total_bytes);
            }
            for op in &launch.ops {
                for (area, entry) in op.entries() {
                    assert!(listed(*area, entry), "{entry} is in no launcher table");
                }
            }
        }
    }
}

#[test]
fn the_image_tower_uses_every_new_step_and_the_text_towers_theirs() {
    let kinds = |lowered: &Lowered| -> Vec<&'static str> {
        let mut out: Vec<&'static str> = lowered
            .program
            .steps
            .iter()
            .map(|s| match s {
                Step::First(_) => "first",
                Step::Conv(c)
                    if c.kind == gpu_nn::net::ConvKind::Depthwise && c.dst.c > c.src.c =>
                {
                    "depthwise multiplier"
                }
                Step::Conv(_) => "conv",
                Step::GlobalPool(_) => "pool",
                Step::ChannelScale(_) => "scale",
                Step::Gather(_) => "gather",
                Step::PoolEot(_) => "eot",
                Step::Sdpa(a) if a.causal => "causal sdpa",
                Step::Sdpa(_) => "sdpa",
                _ => "other",
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    };
    let tower_kinds = kinds(&image());
    for want in [
        "first",
        "depthwise multiplier",
        "conv",
        "pool",
        "scale",
        "sdpa",
    ] {
        assert!(tower_kinds.contains(&want), "the image tower lacks {want}");
    }
    let pe = kinds(&tower("tiny_pe_text"));
    for want in ["gather", "eot", "causal sdpa"] {
        assert!(pe.contains(&want), "the PE text tower lacks {want}");
    }
    let mc = kinds(&tower("tiny_mc_text"));
    assert!(mc.contains(&"sdpa") && !mc.contains(&"causal sdpa"));
    // The activations of the squeeze-excite convolutions.
    let acts: Vec<_> = image()
        .program
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::Conv(c) if c.k == 1 => Some(c.act),
            _ => None,
        })
        .collect();
    assert!(acts.contains(&gpu_nn::shape::Activation::Relu));
    assert!(acts.contains(&gpu_nn::shape::Activation::Sigmoid));
}

#[test]
fn a_text_tower_records_its_id_bytes_and_vocabulary_and_needs_the_clip_area() {
    let lowered = tower("tiny_pe_text");
    let arena = plan_of(&lowered.program, 3);
    let launch = launches(&lowered.program, &arena, 3).expect("lowers");
    assert_eq!((launch.input_bytes, launch.vocab), (3 * 16 * 4, Some(200)));
    assert!(launch.ops.iter().any(Op::needs_clip));
    assert!(launch.ops.iter().any(Op::needs_transformer));
    let lowered = image();
    let arena = plan_of(&lowered.program, 1);
    let launch = launches(&lowered.program, &arena, 1).expect("lowers");
    assert_eq!((launch.input_bytes, launch.vocab), (3 * 96 * 96, None));
    assert!(launch.ops.iter().any(Op::needs_clip));
}

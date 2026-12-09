//! The CLIP-family steps of a program (card P4.4): a squeeze-excite block from the pixel mean, two
//! 1x1 convolutions (`ReLU`, sigmoid) and the gate product; a depthwise convolution with a channel
//! multiplier; the token input with the embedding gather, a causal attention and the end-of-text
//! pooling. Validation refuses what would index outside a buffer or mix the two inputs, the host
//! runner has hand values and refuses ids it cannot gather, and the device lowering of every new
//! step starts each view where the host runner puts it.

#[path = "clip_programs/mod.rs"]
mod clip_programs;

use clip_programs::{arena_of, program, squeeze_excite, token_program, view};
use gpu_nn::kernels::{NnKernels, clip};
use gpu_nn::net::cuda::{Op, launches};
use gpu_nn::net::host::{HostError, run, run_tokens, word_index};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, FirstConv, Program, ProgramError, ProgramInput, Step,
    View, WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;

/// Runs a program whose first buffer is fed by hand: the program has no input planes, so the first
/// buffer is written by a feed. `run_with` is the entry for that.
fn run_fed(program: &Program, weights: &[Vec<f32>], batch: usize, feed: &[f32]) -> Vec<f32> {
    use gpu_nn::net::host::{Feed, run_with};
    let arena = arena_of(program, batch);
    run_with(
        program,
        weights,
        &arena,
        batch,
        &[],
        &[Feed {
            buffer: BufferId(0),
            data: feed,
        }],
    )
    .expect("a run")
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn a_squeeze_excite_block_scales_each_image_by_its_own_gate() {
    let (program, weights) = squeeze_excite();
    // Image 0: channels over the 4 pixels: c0 = 1, 3, 1, 3 (mean 2); c1 = 0 (mean 0); c2 = 4
    // (mean 4). Image 1 is 3 times larger in c0 and has a negative c1 / c2.
    let image0: Vec<f32> = [
        [1.0, 0.0, 4.0],
        [3.0, 0.0, 4.0],
        [1.0, 0.0, 4.0],
        [3.0, 0.0, 4.0],
    ]
    .concat();
    let image1: Vec<f32> = [
        [3.0, -2.0, -2.0],
        [9.0, -2.0, -2.0],
        [3.0, -2.0, -2.0],
        [9.0, -2.0, -2.0],
    ]
    .concat();
    let feed = [image0.clone(), image1.clone()].concat();
    let got = run_fed(&program, &weights, 2, &feed);
    for (n, image) in [image0, image1].iter().enumerate() {
        let mean = |c: usize| (0..4).map(|p| f64::from(image[p * 3 + c])).sum::<f64>() / 4.0;
        let hidden = [(mean(0) - 1.0).max(0.0), (mean(1) + mean(2)).max(0.0)];
        let gate = [
            sigmoid(hidden[0]),
            sigmoid(hidden[1]),
            sigmoid(hidden[0] + hidden[1]),
        ];
        for p in 0..4 {
            for c in 0..3 {
                let want = f64::from(image[p * 3 + c]) * gate[c];
                let have = f64::from(got[(n * 4 + p) * 3 + c]);
                assert!(
                    (have - want).abs() < 1e-6,
                    "image {n} pixel {p} channel {c}"
                );
            }
        }
    }
    // Image 1's hidden[1] is negative before the ReLU: its gate for c1 is sigmoid(0) = 0.5.
    assert!((f64::from(got[4 * 3 + 1]) - (-2.0 * 0.5)).abs() < 1e-6);
}

#[test]
fn a_gate_in_the_map_s_own_buffer_or_of_other_channels_is_refused() {
    let (mut program, _) = squeeze_excite();
    let Step::ChannelScale(scale) = &mut program.steps[3] else {
        panic!("the last step scales")
    };
    scale.gate = view(0, 3);
    assert!(matches!(
        program.validate(),
        Err(ProgramError::Geometry { step: 3, .. })
    ));
    let (mut program, _) = squeeze_excite();
    let Step::ChannelScale(scale) = &mut program.steps[3] else {
        panic!("the last step scales")
    };
    scale.gate = view(2, 2);
    assert!(matches!(
        program.validate(),
        Err(ProgramError::Geometry { step: 3, .. })
    ));
}

#[test]
fn a_depthwise_convolution_with_a_multiplier_reads_each_input_channel_for_its_outputs() {
    // One 1x2 map of 2 channels into 4: output o reads input o / 2; weights [tap][4].
    let conv = Conv {
        kind: ConvKind::Depthwise,
        src: view(0, 2),
        dst: view(1, 4),
        residual: None,
        weight: WeightId(0),
        bias: WeightId(1),
        wc: 4,
        k: 1,
        stride: 1,
        pad: 0,
        act: Activation::None,
        in_hw: (1, 2),
    };
    let program = program(
        ProgramInput::Planes { hw: (0, 0) },
        &[(2, 2), (2, 4)],
        &[4, 4],
        vec![Step::Conv(conv)],
        1,
    );
    program.validate().expect("a valid multiplier");
    let weights = vec![vec![1.0, 2.0, 3.0, 4.0], vec![0.0, 0.0, 10.0, 0.0]];
    let got = run_fed(&program, &weights, 1, &[1.0, 10.0, 2.0, 20.0]);
    // pixel 0 = [1, 10]: [1*1, 1*2, 10*3 + 10, 10*4]; pixel 1 = [2, 20].
    assert_eq!(got, [1.0, 2.0, 40.0, 40.0, 2.0, 4.0, 70.0, 80.0]);
    // Three outputs over two inputs is not a multiplier.
    let mut bad = program;
    bad.buffers[1] = BufferDesc { rows: 2, c: 3 };
    bad.weights = vec![WeightDesc { len: 3 }, WeightDesc { len: 3 }];
    let Step::Conv(c) = &mut bad.steps[0] else {
        panic!("a convolution")
    };
    c.dst = view(1, 3);
    c.wc = 3;
    assert!(matches!(
        bad.validate(),
        Err(ProgramError::Geometry { step: 0, .. })
    ));
}

#[test]
fn the_token_program_gathers_attends_and_pools_the_end_of_text_row() {
    let (program, weights) = token_program(true);
    let arena = arena_of(&program, 2);
    // Row 0 has the largest id (5) at position 2, row 1 at position 3.
    let ids = [1, 2, 5, 0, 3, 3, 4, 5];
    let got = run_tokens(&program, &weights, &arena, 2, &ids).expect("a run");
    assert_eq!(got.len(), 2 * 32);
    // Causal: the pooled row of row 0 (position 2) attends to tokens 0..=2 only, so changing the
    // id at position 3 changes nothing; changing the id at position 1 does.
    let later = [1, 2, 5, 4, 3, 3, 4, 5];
    let earlier = [1, 3, 5, 0, 3, 3, 4, 5];
    let same = run_tokens(&program, &weights, &arena, 2, &later).expect("a run");
    let other = run_tokens(&program, &weights, &arena, 2, &earlier).expect("a run");
    assert_eq!(same[..32], got[..32]);
    assert_ne!(other[..32], got[..32]);
    // Without the mask the later token is seen.
    let (open, open_weights) = token_program(false);
    let open_arena = arena_of(&open, 2);
    let a = run_tokens(&open, &open_weights, &open_arena, 2, &ids).expect("a run");
    let b = run_tokens(&open, &open_weights, &open_arena, 2, &later).expect("a run");
    assert_ne!(a[..32], b[..32]);
    // An image alone gives the bits of the same image in a batch.
    let alone_arena = arena_of(&program, 1);
    let alone = run_tokens(&program, &weights, &alone_arena, 1, &ids[4..]).expect("a run");
    assert_eq!(
        alone.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        got[32..].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn a_token_program_refuses_ids_it_cannot_gather_and_the_wrong_kind_of_input() {
    let (program, weights) = token_program(true);
    let arena = arena_of(&program, 1);
    for (ids, what) in [
        (vec![0, 1, 6, 2], "token id 6 at position 2"),
        (vec![0, -1, 3, 2], "token id -1 at position 1"),
        (vec![0, 1, 2], "3 token ids, 4 expected"),
    ] {
        let Err(HostError::Operands(message)) = run_tokens(&program, &weights, &arena, 1, &ids)
        else {
            panic!("{what} must be refused")
        };
        assert!(message.contains(what), "{message}");
    }
    assert!(matches!(
        run(&program, &weights, &arena, 1, &[0; 12]),
        Err(HostError::Operands(m)) if m.contains("token ids")
    ));
    let (planes, planes_weights) = squeeze_excite();
    let planes_arena = arena_of(&planes, 1);
    assert!(matches!(
        run_tokens(&planes, &planes_weights, &planes_arena, 1, &[0]),
        Err(HostError::Operands(m)) if m.contains("planar")
    ));
}

#[test]
fn the_token_steps_are_refused_where_they_do_not_belong() {
    // A gather in a program fed pixels.
    let (mut program, _) = token_program(true);
    program.input = ProgramInput::Planes { hw: (4, 4) };
    assert!(matches!(
        program.validate(),
        Err(ProgramError::Geometry { step: 0, .. })
    ));
    // The first layer in a program fed ids.
    let first = Step::First(FirstConv {
        dst: view(0, 32),
        weight: WeightId(0),
        bias: WeightId(1),
        wc: 3,
        k: 1,
        stride: 1,
        pad: 0,
        act: Activation::None,
        centred: false,
        in_hw: (2, 2),
    });
    let (mut program, _) = token_program(true);
    program.steps.insert(0, first);
    assert!(matches!(
        program.validate(),
        Err(ProgramError::Geometry { step: 0, .. })
    ));
    // A gather of other tokens than the input's, a table of the wrong vocabulary, a pooling too.
    let (mut program, _) = token_program(true);
    let Step::Gather(g) = &mut program.steps[0] else {
        panic!("a gather")
    };
    g.tokens = 3;
    assert!(program.validate().is_err());
    let (mut program, _) = token_program(true);
    program.input = ProgramInput::Tokens { len: 4, vocab: 7 };
    assert!(matches!(
        program.validate(),
        Err(ProgramError::WeightLength { step: 0, .. })
    ));
    let (mut program, _) = token_program(true);
    let Step::PoolEot(p) = &mut program.steps[3] else {
        panic!("a pooling")
    };
    p.dst = view(1, 32);
    assert!(program.validate().is_err());
    // A causal attention needs as many queries as keys.
    let (mut program, _) = token_program(true);
    let Step::Sdpa(a) = &mut program.steps[2] else {
        panic!("an attention")
    };
    a.lq = 3;
    assert!(matches!(
        program.validate(),
        Err(ProgramError::Geometry { step: 2, .. })
    ));
}

/// `(view, slot, layout, written)` of the views of the new steps in the device lowering.
fn operands(step: &Step, op: &Op) -> Vec<(View, usize, gpu_nn::shape::Layout, bool)> {
    match (step, op) {
        (Step::ChannelScale(s), Op::Scale(o)) => vec![
            (s.x, o.x.slot, o.x.layout, true),
            (s.gate, o.gate.slot, o.gate.layout, false),
        ],
        (Step::Gather(g), Op::Gather(o)) => vec![(g.dst, o.dst.slot, o.dst.layout, true)],
        (Step::PoolEot(p), Op::Eot(o)) => vec![
            (p.src, o.src.slot, o.src.layout, false),
            (p.dst, o.dst.slot, o.dst.layout, true),
        ],
        (Step::GlobalPool(p), Op::AvgPool(o)) => vec![
            (p.src, o.src.slot, o.src.layout, false),
            (p.dst, o.dst.slot, o.dst.layout, true),
        ],
        _ => Vec::new(),
    }
}

fn assert_lowering_matches_host(program: &Program, batch: usize) -> usize {
    let arena = arena_of(program, batch);
    let plan = launches(program, &arena, batch).expect("the program lowers");
    assert_eq!(plan.ops.len(), program.steps.len());
    let mut compared = 0;
    for (step, op) in program.steps.iter().zip(&plan.ops) {
        for (view, slot, layout, written) in operands(step, op) {
            let pool = if written {
                &plan.pools.f32_write
            } else {
                &plan.pools.f32_read
            };
            let at = pool.as_slice()[slot];
            let rows = program.buffers[view.buf.0 as usize].rows - view.row_off;
            for n in 0..batch {
                for p in 0..rows {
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

#[test]
fn the_device_lowering_of_the_new_steps_starts_every_view_where_the_host_runner_does() {
    let (se, _) = squeeze_excite();
    assert!(assert_lowering_matches_host(&se, 2) > 40);
    let (tokens, _) = token_program(true);
    assert!(assert_lowering_matches_host(&tokens, 2) > 400);
}

#[test]
fn a_token_program_lowers_with_its_id_bytes_and_vocabulary_and_names_the_clip_kernels() {
    let (program, _) = token_program(true);
    let arena = arena_of(&program, 3);
    let plan = launches(&program, &arena, 3).expect("lowers");
    assert_eq!((plan.input_bytes, plan.vocab), (3 * 4 * 4, Some(6)));
    let entries: Vec<&str> = plan
        .ops
        .iter()
        .flat_map(|op| op.entries().iter().map(|(_, name)| *name))
        .collect();
    assert_eq!(
        entries,
        [
            "clip_gather_f32",
            "attn_addrows_f32",
            "attn_sdpa_f32",
            "clip_eot_f32"
        ]
    );
    for op in &plan.ops {
        for (area, name) in op.entries() {
            if *area == NnKernels::Clip {
                assert!(clip::ENTRIES.contains(name), "{name}");
            }
        }
    }
    assert!(plan.ops.iter().any(Op::needs_clip));
    assert!(plan.ops.iter().any(Op::needs_transformer));
    // A planar program records no vocabulary.
    let (se, _) = squeeze_excite();
    let se_plan = launches(&se, &arena_of(&se, 1), 1).expect("lowers");
    assert_eq!(se_plan.vocab, None);
    assert!(se_plan.ops.iter().any(Op::needs_clip));
}

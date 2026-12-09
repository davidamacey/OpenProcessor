//! The program types and the host runner: validation refuses a program that would index outside
//! its buffers or weights, a run follows the arena offsets of the plan, and a buffer planned over
//! a live one changes the answer (so a lowering or planning mistake shows on any machine).

use gpu_nn::net::host::{Arena, Feed, HostError, run_with};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, Pool, Program, ProgramError, ProgramInput, Step, View,
    WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;

fn view(buf: u32, c_off: usize, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off,
        c,
        row_off: 0,
    }
}

/// A 1x1 convolution `a -> b` (weight 2, bias 1), a max pool `b -> c`, and a residual 1x1
/// convolution `c -> d` adding `b`: four buffers of 4x4 pixels, one channel.
fn chain() -> (Program, Vec<Vec<f32>>) {
    let buffer = BufferDesc { rows: 16, c: 1 };
    let conv = |src: u32, dst: u32, residual: Option<u32>, weight: u32| {
        Step::Conv(Conv {
            kind: ConvKind::Dense,
            src: view(src, 0, 1),
            dst: view(dst, 0, 1),
            residual: residual.map(|r| view(r, 0, 1)),
            weight: WeightId(weight),
            bias: WeightId(weight + 1),
            wc: 8,
            k: 1,
            stride: 1,
            pad: 0,
            act: Activation::None,
            in_hw: (4, 4),
        })
    };
    let program = Program {
        buffers: vec![buffer; 4],
        weights: vec![
            WeightDesc { len: 8 },
            WeightDesc { len: 1 },
            WeightDesc { len: 8 },
            WeightDesc { len: 1 },
        ],
        steps: vec![
            conv(0, 1, None, 0),
            Step::MaxPool5(Pool {
                src: view(1, 0, 1),
                dst: view(2, 0, 1),
                in_hw: (4, 4),
            }),
            conv(2, 3, Some(1), 2),
        ],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(3),
    };
    let weights = vec![
        vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![1.0],
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0],
    ];
    (program, weights)
}

fn offsets(per_buffer: [u64; 4], total: u64) -> Arena {
    Arena {
        offsets: per_buffer.to_vec(),
        total_bytes: total,
    }
}

#[test]
fn the_host_runner_follows_the_steps_and_the_arena() {
    let (program, weights) = chain();
    let x: Vec<f32> = (0..16).map(|v| v as f32).collect();
    // Four buffers of 64 bytes, each apart: b = 2x + 1, c = max over 5x5, d = c + b.
    let arena = offsets([0, 64, 128, 192], 256);
    let got = run_with(
        &program,
        &weights,
        &arena,
        1,
        &[],
        &[Feed {
            buffer: BufferId(0),
            data: &x,
        }],
    )
    .expect("a run");
    let b: Vec<f32> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    let pooled: Vec<f32> = (0..16)
        .map(|i: usize| {
            let (y, xx) = (i / 4usize, i % 4usize);
            (0..16)
                .filter(|j: &usize| (j / 4).abs_diff(y) <= 2 && (j % 4).abs_diff(xx) <= 2)
                .map(|j| b[j])
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect();
    let want: Vec<f32> = pooled.iter().zip(&b).map(|(p, q)| p + q).collect();
    assert_eq!(got, want);
}

#[test]
fn a_buffer_planned_over_a_live_one_changes_the_answer() {
    let (program, weights) = chain();
    let x: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let apart = offsets([0, 64, 128, 192], 256);
    // `b` (buffer 1) is read again by the last step, so `c` (buffer 2) may not share its bytes.
    let overlapping = offsets([0, 64, 64, 192], 256);
    let feeds = [Feed {
        buffer: BufferId(0),
        data: &x,
    }];
    let right = run_with(&program, &weights, &apart, 1, &[], &feeds).expect("a run");
    let wrong = run_with(&program, &weights, &overlapping, 1, &[], &feeds).expect("a run");
    assert_ne!(right, wrong);
}

#[test]
fn lifetimes_run_from_the_first_to_the_last_step_that_touches_a_buffer() {
    let (program, _) = chain();
    assert_eq!(
        program.lifetimes(),
        vec![Some((0, 0)), Some((0, 2)), Some((1, 2)), Some((2, 2))]
    );
}

#[test]
fn validation_refuses_a_view_past_its_buffer_and_a_weight_of_the_wrong_size() {
    let (mut program, _) = chain();
    assert_eq!(program.validate(), Ok(()));
    if let Step::Conv(c) = &mut program.steps[0] {
        c.dst = View { c_off: 1, ..c.dst };
    }
    assert_eq!(
        program.validate(),
        Err(ProgramError::ViewOutside {
            step: 0,
            buffer: 1,
            what: "channels"
        })
    );
    let (mut program, _) = chain();
    program.weights[1] = WeightDesc { len: 2 };
    assert!(matches!(
        program.validate(),
        Err(ProgramError::WeightLength {
            step: 0,
            index: 1,
            want: 1,
            have: 2
        })
    ));
    let (mut program, _) = chain();
    if let Step::Conv(c) = &mut program.steps[2] {
        c.src = view(9, 0, 1);
    }
    assert_eq!(
        program.validate(),
        Err(ProgramError::Unknown {
            step: 2,
            what: "buffer",
            index: 9
        })
    );
}

#[test]
fn a_run_refuses_weights_or_offsets_that_do_not_fit() {
    let (program, mut weights) = chain();
    let x = vec![0.0f32; 16];
    let feeds = [Feed {
        buffer: BufferId(0),
        data: &x,
    }];
    let tight = offsets([0, 64, 128, 192], 200);
    assert!(matches!(
        run_with(&program, &weights, &tight, 1, &[], &feeds),
        Err(HostError::Operands(_))
    ));
    weights[0].pop();
    let fits = offsets([0, 64, 128, 192], 256);
    assert!(matches!(
        run_with(&program, &weights, &fits, 1, &[], &feeds),
        Err(HostError::Operands(_))
    ));
    // A feed into a buffer that is first written by a step (not live from step 0) is refused.
    let (program, weights) = chain();
    let late = [Feed {
        buffer: BufferId(2),
        data: &x,
    }];
    assert!(matches!(
        run_with(&program, &weights, &fits, 1, &[], &late),
        Err(HostError::Operands(_))
    ));
}

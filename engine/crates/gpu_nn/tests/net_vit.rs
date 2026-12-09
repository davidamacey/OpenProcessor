//! The vision-transformer steps of a program: validation refuses a step that would index outside
//! its buffers or weights, the linear layer's host reference has hand values, and the host runner
//! applies a product with the destination as its own residual (the in-place form a block uses).

use gpu_nn::net::host::{Arena, Feed, run_with};
use gpu_nn::net::vit::{InPlace, Linear, Rope, Rows, Sdpa};
use gpu_nn::net::{
    BufferDesc, BufferId, Program, ProgramError, ProgramInput, Step, View, WeightDesc, WeightId,
};
use gpu_nn::reference::linear::{LinearOperands, linear};
use gpu_nn::shape::Layout;

fn view(buf: u32, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c,
        row_off: 0,
    }
}

fn program(buffers: &[(usize, usize)], weights: &[usize], steps: Vec<Step>) -> Program {
    Program {
        buffers: buffers
            .iter()
            .map(|&(rows, c)| BufferDesc { rows, c })
            .collect(),
        weights: weights.iter().map(|&len| WeightDesc { len }).collect(),
        steps,
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(0),
    }
}

fn error(p: &Program) -> ProgramError {
    p.validate().expect_err("a refused program")
}

#[test]
fn linear_has_hand_values_and_adds_the_residual_before_the_bias() {
    // Two tokens of three inputs through two outputs: w = [[1, 0, -1], [0.5, 0.5, 0.5]].
    let x = [1.0f32, 2.0, 3.0, -1.0, 0.0, 4.0];
    let w = [1.0f32, 0.0, -1.0, 0.5, 0.5, 0.5];
    let residual = [10.0f32, 20.0, 30.0, 40.0];
    let op = LinearOperands {
        src: &x,
        src_layout: Layout::dense(2, 1, 3),
        weight: &w,
        bias: &[0.25, -0.25],
        residual: Some((&residual, Layout::dense(2, 1, 2))),
    };
    // token 0: [1 - 3, 3] = [-2, 3]; token 1: [-1 - 4, 1.5] = [-5, 1.5]; plus residual, plus bias.
    assert_eq!(linear((1, 2), (3, 2), &op), [8.25f32, 22.75, 25.25, 41.25]);
}

#[test]
fn a_product_whose_destination_is_its_residual_runs_in_place() {
    // y = x * w^T + b + y, over two tokens of two channels, the buffer fed first.
    let step = Step::Linear(Linear {
        src: view(1, 2),
        dst: view(0, 2),
        residual: Some(view(0, 2)),
        weight: WeightId(0),
        bias: WeightId(1),
        rows: 2,
    });
    let p = program(&[(2, 2), (2, 2)], &[4, 2], vec![step]);
    p.validate().expect("a valid program");
    let arena = Arena {
        offsets: vec![0, 16],
        total_bytes: 32,
    };
    let weights = vec![vec![1.0, 0.0, 0.0, 2.0], vec![0.5, 0.5]];
    let (y, x) = ([1.0f32, 1.0, 2.0, 2.0], [3.0f32, 4.0, 5.0, 6.0]);
    let feeds = [
        Feed {
            buffer: BufferId(0),
            data: &y,
        },
        Feed {
            buffer: BufferId(1),
            data: &x,
        },
    ];
    let out = run_with(&p, &weights, &arena, 1, &[], &feeds).expect("a run");
    assert_eq!(out, [4.5f32, 9.5, 7.5, 14.5]);
}

#[test]
fn steps_that_do_not_fit_their_buffers_or_weights_are_refused() {
    let linear_step = |weight| {
        Step::Linear(Linear {
            src: view(1, 2),
            dst: view(0, 2),
            residual: None,
            weight: WeightId(weight),
            bias: WeightId(1),
            rows: 2,
        })
    };
    let wrong = program(&[(2, 2), (2, 2)], &[3, 2], vec![linear_step(0)]);
    assert!(matches!(
        error(&wrong),
        ProgramError::WeightLength {
            want: 4,
            have: 3,
            ..
        }
    ));
    let tall = program(&[(2, 2), (1, 2)], &[4, 2], vec![linear_step(0)]);
    assert!(matches!(
        error(&tall),
        ProgramError::ViewOutside { what: "rows", .. }
    ));

    let rows = |table| {
        Step::AddRows(Rows {
            x: view(0, 4),
            rows: 3,
            table: WeightId(table),
        })
    };
    assert!(matches!(
        error(&program(&[(3, 4)], &[11], vec![rows(0)])),
        ProgramError::WeightLength { want: 12, .. }
    ));
    let rope = Step::Rope(Rope {
        x: view(0, 8),
        rows: 2,
        heads: 2,
        head_dim: 5,
        cos: WeightId(0),
        sin: WeightId(0),
    });
    assert!(matches!(
        error(&program(&[(2, 8)], &[10], vec![rope])),
        ProgramError::Geometry { .. }
    ));
    let gelu = Step::Gelu(InPlace {
        x: view(3, 4),
        rows: 1,
    });
    assert!(matches!(
        error(&program(&[(1, 4)], &[], vec![gelu])),
        ProgramError::Unknown { what: "buffer", .. }
    ));
}

#[test]
fn attention_refuses_a_head_the_kernel_does_not_take_and_keys_apart_from_values() {
    let attention = |head_dim: usize, v_buf: u32| {
        Step::Sdpa(Sdpa {
            q: view(0, 2 * head_dim),
            k: view(1, 2 * head_dim),
            v: view(v_buf, 2 * head_dim),
            out: view(0, 2 * head_dim),
            lq: 1,
            lk: 1,
            heads: 2,
            head_dim,
            scale: 1.0,
            causal: false,
        })
    };
    let buffers = |c| [(1, c), (1, c), (1, c)];
    for head_dim in [129, 160] {
        let p = program(&buffers(2 * head_dim), &[], vec![attention(head_dim, 1)]);
        assert!(
            matches!(error(&p), ProgramError::Geometry { .. }),
            "{head_dim}"
        );
    }
    let p = program(&buffers(128), &[], vec![attention(64, 2)]);
    assert!(matches!(error(&p), ProgramError::Geometry { .. }));
    // The lane layout covers any width up to 128 (the plate reader's heads are 56 and 28 wide).
    for head_dim in [28, 48, 56, 64, 128] {
        program(&buffers(2 * head_dim), &[], vec![attention(head_dim, 1)])
            .validate()
            .unwrap_or_else(|e| panic!("a head of {head_dim}: {e}"));
    }
}

//! The window pool and the hard-sigmoid epilogue (card P4.3): the reference against values worked
//! out by hand, the host runner through offset views against the reference, the typed refusals of
//! validation, and the device lowering (the views at the host runner's words, the kernel named).

use gpu_nn::net::cuda::{Op, launches};
use gpu_nn::net::host::{Arena, Feed, run_with, word_index};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, Program, ProgramError, ProgramInput, Step, View,
    WeightDesc, WeightId, Window,
};
use gpu_nn::reference::conv::{activate, window};
use gpu_nn::shape::{Activation, Layout, WindowMode, WindowShape};

fn view(buf: u32, c_off: usize, c: usize, row_off: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off,
        c,
        row_off,
    }
}

fn shape(
    h: usize,
    w: usize,
    window: (usize, usize),
    stride: (usize, usize),
    pad_end: (usize, usize),
) -> WindowShape {
    WindowShape {
        batch: 1,
        h,
        w,
        c: 1,
        window,
        stride,
        pad_end,
    }
}

fn dense(h: usize, w: usize) -> Layout {
    Layout::dense(h, w, 1)
}

#[test]
fn a_two_by_two_max_pool_with_end_padding_keeps_the_size_and_skips_the_pad() {
    // The stem of both OCR networks: ONNX `MaxPool` 2 x 2, stride 1, `SAME_UPPER`.
    let src: Vec<f32> = (1..=9).map(|v| v as f32).collect();
    let s = shape(3, 3, (2, 2), (1, 1), (1, 1));
    assert_eq!(s.out_size(), Ok((3, 3)));
    let got = window(&s, WindowMode::Max, &src, dense(3, 3));
    // The last row and column see one or two real positions only.
    assert_eq!(got, vec![5.0, 6.0, 6.0, 8.0, 9.0, 9.0, 8.0, 9.0, 9.0]);
}

#[test]
fn a_negative_map_is_not_padded_with_zeros() {
    let src = vec![-5.0f32, -4.0, -3.0, -2.0];
    let s = shape(2, 2, (2, 2), (1, 1), (1, 1));
    let got = window(&s, WindowMode::Max, &src, dense(2, 2));
    assert_eq!(got, vec![-2.0, -2.0, -2.0, -2.0]);
}

#[test]
fn a_nan_in_a_window_is_the_windows_maximum() {
    let src = vec![1.0f32, f32::NAN, 3.0, 4.0];
    let s = shape(2, 2, (2, 2), (1, 1), (0, 0));
    assert!(window(&s, WindowMode::Max, &src, dense(2, 2))[0].is_nan());
}

#[test]
fn a_three_by_two_mean_at_stride_three_by_two_is_the_average_pool_of_the_recogniser() {
    // `AveragePool` kernel [3, 2], strides [3, 2]: 3 rows collapse to one, 5 columns give 2.
    let src: Vec<f32> = (0..15).map(|v| v as f32).collect();
    let s = shape(3, 5, (3, 2), (3, 2), (0, 0));
    assert_eq!(s.out_size(), Ok((1, 2)));
    let got = window(&s, WindowMode::Mean, &src, dense(3, 5));
    // Columns 0 and 1: values 0, 1, 5, 6, 10, 11; columns 2 and 3: 2, 3, 7, 8, 12, 13.
    assert_eq!(got, vec![33.0 / 6.0, 45.0 / 6.0]);
}

#[test]
fn a_mean_at_the_end_divides_by_the_positions_inside() {
    let src = vec![2.0f32, 4.0, 6.0];
    let s = shape(1, 3, (1, 2), (1, 2), (0, 1));
    assert_eq!(s.out_size(), Ok((1, 2)));
    assert_eq!(
        window(&s, WindowMode::Mean, &src, dense(1, 3)),
        vec![3.0, 6.0]
    );
}

#[test]
fn a_one_by_one_window_at_stride_two_by_one_is_the_row_pick_of_the_recogniser() {
    // A depthwise 3 x 3 convolution at stride (2, 1) is the stride-1 one, then every second row.
    let src: Vec<f32> = (0..15).map(|v| v as f32).collect();
    let s = shape(5, 3, (1, 1), (2, 1), (0, 0));
    assert_eq!(s.out_size(), Ok((3, 3)));
    let got = window(&s, WindowMode::Max, &src, dense(5, 3));
    assert_eq!(got, vec![0.0, 1.0, 2.0, 6.0, 7.0, 8.0, 12.0, 13.0, 14.0]);
}

#[test]
fn a_window_that_would_be_empty_or_does_not_fit_is_refused() {
    assert!(
        shape(4, 4, (2, 2), (1, 1), (2, 0)).out_size().is_err(),
        "the pad covers a window"
    );
    assert!(
        shape(1, 4, (2, 2), (1, 1), (0, 0)).out_size().is_err(),
        "a window taller than the map"
    );
    assert!(
        shape(4, 4, (2, 2), (0, 1), (0, 0)).out_size().is_err(),
        "a zero stride"
    );
    assert!(
        shape(4, 4, (0, 2), (1, 1), (0, 0)).out_size().is_err(),
        "a zero window"
    );
}

#[test]
fn the_hard_sigmoid_epilogue_is_the_exporters_clamp() {
    let f = |x: f32| activate(x, Activation::HardSigmoid);
    assert_eq!(f(0.0), 0.5);
    assert_eq!(f(-100.0), 0.0);
    assert_eq!(f(100.0), 1.0);
    // The slope is the FP32 value of 0.166_666_7 (what the exporter wrote), not 1 / 6.
    assert_eq!(f(1.5), 1.5f32 * 0.166_666_7 + 0.5);
    assert_ne!(f(1.5), 1.5f32 / 6.0 + 0.5);
    // The clamps meet the line at +-3, up to the slope's rounding.
    assert!((f(2.9999) - 1.0).abs() < 1e-3);
    assert!(f(-2.9999) >= 0.0);
    assert_eq!(Activation::HardSigmoid.code(), 4);
}

/// A 5 x 6 map in channels 1..4 of a 5-channel buffer, pooled into channels 2..5 of a 6-channel
/// buffer from its row 1.
fn program(win: Window, out_rows: usize) -> Program {
    Program {
        buffers: vec![
            BufferDesc { rows: 30, c: 5 },
            BufferDesc {
                rows: out_rows + 1,
                c: 6,
            },
        ],
        weights: Vec::new(),
        steps: vec![Step::Window(win)],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(1),
    }
}

fn pool(
    mode: WindowMode,
    window: (usize, usize),
    stride: (usize, usize),
    pad_end: (usize, usize),
) -> Window {
    Window {
        mode,
        src: view(0, 1, 3, 0),
        dst: view(1, 2, 3, 1),
        in_hw: (5, 6),
        window,
        stride,
        pad_end,
    }
}

fn data(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 31 + 7) % 23) as f32 - 11.0) / 5.0)
        .collect()
}

#[test]
fn the_host_runner_gives_the_reference_through_offset_views() {
    let cases = [
        (WindowMode::Max, (2, 2), (1, 1), (1, 1)),
        (WindowMode::Mean, (2, 3), (2, 3), (0, 0)),
        (WindowMode::Max, (1, 1), (2, 1), (0, 0)),
        (WindowMode::Mean, (3, 2), (1, 2), (1, 1)),
    ];
    for (mode, window_hw, stride, pad_end) in cases {
        let batch = 2;
        let win = pool(mode, window_hw, stride, pad_end);
        let s = win.shape(batch);
        let (oh, ow) = s.out_size().expect("a valid window");
        let p = program(win, oh * ow);
        p.validate().expect("a valid program");
        let src = data(batch * 30 * 5);
        let arena = Arena {
            offsets: vec![0, (batch * 30 * 5 * 4).next_multiple_of(8) as u64],
            total_bytes: 1 << 16,
        };
        let out = run_with(
            &p,
            &[],
            &arena,
            batch,
            &[],
            &[Feed {
                buffer: BufferId(0),
                data: &src,
            }],
        )
        .expect("a run");
        // The view starts at channel 1 of a 5-channel buffer.
        let want = window(&s, mode, &src[1..], Layout { pix: 5, img: 150 });
        let rows = oh * ow + 1;
        for n in 0..batch {
            for pixel in 0..oh * ow {
                for c in 0..3 {
                    let got = out[(n * rows + 1 + pixel) * 6 + 2 + c];
                    let expect = want[(n * oh * ow + pixel) * 3 + c];
                    assert_eq!(got.to_bits(), expect.to_bits(), "{mode:?} {n} {pixel} {c}");
                }
            }
        }
        // The channels and the row the step does not own are untouched.
        assert_eq!(out[0].to_bits(), 0);
        assert_eq!(out[1].to_bits(), 0);
    }
}

#[test]
fn a_window_that_would_index_outside_its_buffers_is_refused() {
    let ok = pool(WindowMode::Max, (2, 2), (1, 1), (1, 1));
    program(ok, 30).validate().expect("a valid program");
    let geometry = |p: &Program| match p.validate() {
        Err(ProgramError::Geometry { .. }) => true,
        other => panic!("expected a geometry error, got {other:?}"),
    };
    assert!(
        geometry(&program(pool(WindowMode::Max, (2, 2), (1, 1), (2, 1)), 30)),
        "an empty window"
    );
    let mut wide = ok;
    wide.dst.c = 2;
    assert!(geometry(&program(wide, 30)), "a pool keeps its channels");
    let mut low = ok;
    low.dst.row_off = 3;
    assert!(matches!(
        program(low, 30).validate(),
        Err(ProgramError::ViewOutside { what: "rows", .. })
    ));
}

#[test]
fn the_device_lowering_puts_every_window_view_at_the_host_runners_word() {
    let batch = 2;
    let win = pool(WindowMode::Mean, (2, 3), (2, 3), (0, 0));
    let (oh, ow) = win.shape(batch).out_size().expect("valid");
    let p = program(win, oh * ow);
    let arena = Arena {
        offsets: vec![0, 2048],
        total_bytes: 1 << 14,
    };
    let plan = launches(&p, &arena, batch).expect("lowers");
    assert_eq!(plan.ops.len(), 1);
    let Op::Window(op) = plan.ops[0] else {
        panic!("a window step lowers to a window op");
    };
    assert_eq!(op.shape, win.shape(batch));
    assert_eq!(op.mode, WindowMode::Mean);
    let entries: Vec<_> = plan.ops[0].entries().iter().map(|(_, e)| *e).collect();
    assert_eq!(entries, ["conv_window_f32"]);
    for (v, operand, written) in [(win.src, op.src, false), (win.dst, op.dst, true)] {
        let pool = if written {
            &plan.pools.f32_write
        } else {
            &plan.pools.f32_read
        };
        let at = pool.as_slice()[operand.slot];
        let rows = if written { oh * ow } else { 30 };
        for n in 0..batch {
            for px in 0..rows {
                for c in 0..v.c {
                    let device = (at.byte / 4) as usize + operand.layout.at(n, px, c);
                    assert_eq!(device, word_index(&p, &arena, v, (n, px, c)));
                }
            }
        }
    }
}

#[test]
fn a_one_by_one_convolution_with_the_hard_sigmoid_epilogue_runs_on_the_host() {
    let conv = Conv {
        kind: ConvKind::Dense,
        src: view(0, 0, 2, 0),
        dst: view(1, 0, 2, 0),
        residual: None,
        weight: WeightId(0),
        bias: WeightId(1),
        wc: 2,
        k: 1,
        stride: 1,
        pad: 0,
        act: Activation::HardSigmoid,
        in_hw: (1, 3),
    };
    let p = Program {
        buffers: vec![BufferDesc { rows: 3, c: 2 }, BufferDesc { rows: 3, c: 2 }],
        weights: vec![WeightDesc { len: 4 }, WeightDesc { len: 2 }],
        steps: vec![Step::Conv(conv)],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(1),
    };
    let arena = Arena {
        offsets: vec![0, 64],
        total_bytes: 128,
    };
    let src = [0.0f32, 6.0, -12.0, 3.0, 12.0, -3.0];
    let weights = vec![vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]];
    let out = run_with(
        &p,
        &weights,
        &arena,
        1,
        &[],
        &[Feed {
            buffer: BufferId(0),
            data: &src,
        }],
    )
    .expect("a run");
    let want: Vec<f32> = src
        .iter()
        .map(|v| activate(*v, Activation::HardSigmoid))
        .collect();
    assert_eq!(out, want);
    assert_eq!(out, vec![0.5, 1.0, 0.0, 1.0, 1.0, 0.0]);
}

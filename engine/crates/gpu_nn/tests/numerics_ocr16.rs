//! Rung 2 of the parity ladder on the host for the `ocr16` area (the FP16 pooling window, global
//! average pool and gate product): each kernel's arithmetic as written (the FP32 references of
//! `gpu_nn::reference` over the exact FP16 values, rounded once to FP16) against the f64 oracle
//! rounded once, judged by the kernel's row of `engine/kernels/tolerances.toml`, and then with a
//! defect the kernel could plausibly carry, which must miss its limit by at least
//! [`PLANTED_MARGIN`]. `OP_NUMERICS_MEASURE=1` prints every figure and judges nothing.

#[expect(
    dead_code,
    reason = "the helpers of the shared module serve the other numerics tests"
)]
mod common;

use common::{cmp16, halves, measuring, passes, round16, tolerance, values, wide};
use gpu_nn::reference::clip::scale_channels;
use gpu_nn::reference::conv::window;
use gpu_nn::reference::yolo::avgpool;
use gpu_nn::shape::{Layout, MapShape, WindowMode, WindowShape};
use gpu_parity::{Agreement, PLANTED_MARGIN};
use half::f16;

fn caught(kernel: &str, defect: &str, agreement: &Agreement) {
    if measuring() {
        eprintln!("{kernel}, planted {defect}: {agreement:?}");
        return;
    }
    let ratio = tolerance(kernel)
        .check_planted(agreement, defect, PLANTED_MARGIN)
        .unwrap_or_else(|error| panic!("{kernel}: {error}; {agreement:?}"));
    eprintln!("{kernel}, planted {defect}: {ratio:.1} times the limit");
}

fn narrow(v: &[f16]) -> Vec<f32> {
    v.iter().map(|x| f32::from(*x)).collect()
}

fn rounded(v: Vec<f32>) -> Vec<f16> {
    v.into_iter().map(f16::from_f32).collect()
}

/// The stem's max pool, the recogniser's mean pool and the strided pick of its blocks.
fn windows() -> [(WindowShape, WindowMode, &'static str); 3] {
    let base = WindowShape {
        batch: 2,
        h: 12,
        w: 17,
        c: 24,
        window: (2, 2),
        stride: (1, 1),
        pad_end: (1, 1),
    };
    [
        (base, WindowMode::Max, "2 x 2 maximum padded at the end"),
        (
            WindowShape {
                h: 3,
                w: 40,
                window: (3, 2),
                stride: (3, 2),
                pad_end: (0, 0),
                ..base
            },
            WindowMode::Mean,
            "3 x 2 mean",
        ),
        (
            WindowShape {
                window: (1, 1),
                stride: (2, 1),
                pad_end: (0, 0),
                ..base
            },
            WindowMode::Max,
            "a pick at stride (2, 1)",
        ),
    ]
}

#[test]
fn the_window_matches_the_oracle_and_a_wrong_mean_is_caught() {
    for (shape, mode, case) in windows() {
        let layout = Layout::dense(shape.h, shape.w, shape.c);
        let x = halves(&values(
            shape.batch * shape.h * shape.w * shape.c,
            301,
            -9.0,
            9.0,
        ));
        let want = round16(window(&shape, mode, &wide(&x), layout).into_iter());
        let got = rounded(window(&shape, mode, &narrow(&x), layout));
        let kernel = "ocr16_window_f16";
        passes(kernel, case, &cmp16(&got, &want));
        if mode == WindowMode::Mean {
            let sums = window(&shape, WindowMode::Mean, &narrow(&x), layout);
            let scaled: Vec<f32> = sums.iter().map(|v| v * 0.5).collect();
            caught(kernel, "mean halved", &cmp16(&rounded(scaled), &want));
        }
    }
}

#[test]
fn the_pool_matches_the_oracle_and_a_pool_over_the_wrong_count_is_caught() {
    let shape = MapShape {
        batch: 2,
        h: 20,
        w: 20,
        c: 40,
    };
    let layout = Layout::dense(20, 20, 40);
    let x = halves(&values(2 * 400 * 40, 311, -3.0, 3.0));
    let want = round16(avgpool(&shape, &wide(&x), layout).into_iter());
    let got = rounded(avgpool(&shape, &narrow(&x), layout));
    passes("ocr16_gpool_f16", "2 x 20 x 20 x 40", &cmp16(&got, &want));
    let by_399: Vec<f32> = avgpool(&shape, &narrow(&x), layout)
        .into_iter()
        .map(|v| v * 400.0 / 399.0)
        .collect();
    caught(
        "ocr16_gpool_f16",
        "one pixel short",
        &cmp16(&rounded(by_399), &want),
    );
}

#[test]
fn the_gate_product_is_exact_and_a_gate_on_the_wrong_axis_is_caught() {
    let shape = MapShape {
        batch: 2,
        h: 7,
        w: 9,
        c: 40,
    };
    let layout = Layout::dense(7, 9, 40);
    let gate_layout = Layout::dense(1, 1, 40);
    let x = halves(&values(2 * 63 * 40, 321, -3.0, 3.0));
    let gate = halves(&values(80, 322, 0.0, 1.0));
    let want = round16(
        scale_channels(&shape, (&wide(&x), layout), (&wide(&gate), gate_layout)).into_iter(),
    );
    let got = rounded(scale_channels(
        &shape,
        (&narrow(&x), layout),
        (&narrow(&gate), gate_layout),
    ));
    passes("ocr16_scale_f16", "2 x 7 x 9 x 40", &cmp16(&got, &want));
    let complement: Vec<f16> = x
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let (n, ch) = (i / (63 * 40), i % 40);
            f16::from_f32(f32::from(*v) * (1.0 - f32::from(gate[n * 40 + ch])))
        })
        .collect();
    caught(
        "ocr16_scale_f16",
        "gate complemented",
        &cmp16(&complement, &want),
    );
}

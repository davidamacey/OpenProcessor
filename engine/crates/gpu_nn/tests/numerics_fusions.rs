//! Rung 2 on the host for the fused launches of plan 12 K2 whose kernels have an emulation of their own:
//! each emulation is the composition of the emulations of the launches it replaces, so what is judged here
//! is the maths (against a plain f64 computation); the bytes against the launches themselves are the
//! device legs' (`tests/gpu/fusions.rs`).

#[expect(
    dead_code,
    reason = "the FP32 helpers of the shared module serve the other numerics tests"
)]
mod common;

use common::{halves, values};
use gpu_nn::reference::convmma;
use gpu_nn::shape::{Activation, Layout, MapShape};

/// Plan 12 K2 (c): the emulation of the fused squeeze-excite gate against a plain f64 computation of the
/// same maths (mean, 1 x 1 convolution and `ReLU`, 1 x 1 convolution and the hard sigmoid with the
/// exporter's slope), within the FP16 roundings of its two stored intermediates. The bytes against the
/// three launches it replaces are the device row's.
#[test]
fn the_fused_gate_emulation_is_the_squeeze_excite_maths() {
    let (batch, h, w, c, se) = (2, 3, 5, 16, 8);
    let shape = MapShape { batch, h, w, c };
    let src = halves(&values(batch * h * w * c, 61, -2.0, 2.0));
    let w1 = halves(&values(se * c, 62, -0.5, 0.5));
    let b1 = values(se, 63, -0.5, 0.5);
    let w2 = halves(&values(c * se, 64, -1.0, 1.0));
    let b2 = values(c, 65, -0.5, 0.5);
    let got = convmma::se_gate(
        &shape,
        (&src, Layout::dense(h, w, c)),
        (
            convmma::GateWeights {
                weight: &w1,
                wc: c,
                bias: &b1,
            },
            se,
        ),
        convmma::GateWeights {
            weight: &w2,
            wc: se,
            bias: &b2,
        },
    );
    assert_eq!(got.len(), batch * c);
    let mut spread = 0.0f64;
    for n in 0..batch {
        let pooled: Vec<f64> = (0..c)
            .map(|ch| {
                (0..h * w)
                    .map(|p| f64::from(src[(n * h * w + p) * c + ch].to_f32()))
                    .sum::<f64>()
                    / (h * w) as f64
            })
            .collect();
        let hidden: Vec<f64> = (0..se)
            .map(|o| {
                let sum: f64 = (0..c)
                    .map(|i| pooled[i] * f64::from(w1[o * c + i].to_f32()))
                    .sum();
                (sum + f64::from(b1[o])).max(0.0)
            })
            .collect();
        for ch in 0..c {
            let sum: f64 = (0..se)
                .map(|i| hidden[i] * f64::from(w2[ch * se + i].to_f32()))
                .sum();
            let pre = sum + f64::from(b2[ch]);
            let want = (pre * f64::from(0.166_666_7_f32) + 0.5).clamp(0.0, 1.0);
            spread = spread.max((f64::from(got[n * c + ch].to_f32()) - want).abs());
        }
    }
    assert!(spread < 4e-3, "the gate is {spread} off the maths");
    assert!(
        got.iter().any(|g| g.to_f32() > 0.0 && g.to_f32() < 1.0),
        "a gate inside the sigmoid's slope tests it"
    );
}

/// Plan 12 K2 (b): the emulation of the pointwise pair with the dynamic tanh's weights is
/// `gamma * tanh(alpha * x) + beta` (`tanh(z) = 2 sigmoid(2 z) - 1`, so the pair is `sigmoid(2 alpha x)`
/// then `2 gamma * s + (beta - gamma)`), within the two FP16 roundings of the stored sigmoid and result.
#[test]
fn the_pair_emulation_with_the_norms_weights_is_the_dynamic_tanh() {
    let (batch, rows, c) = (2, 37, 16);
    let shape = MapShape {
        batch,
        h: rows,
        w: 1,
        c,
    };
    let src_f32 = values(batch * rows * c, 71, -3.0, 3.0);
    let src = halves(&src_f32);
    let alpha = values(c, 72, 0.2, 1.5);
    let gamma = values(c, 73, -1.5, 1.5);
    let beta = values(c, 74, -0.5, 0.5);
    let scale: Vec<f32> = alpha.iter().map(|a| 2.0 * a).collect();
    let gain: Vec<f32> = gamma.iter().map(|g| 2.0 * g).collect();
    let shift: Vec<f32> = beta.iter().zip(&gamma).map(|(b, g)| b - g).collect();
    let zeros = vec![0.0f32; c];
    let got = convmma::dw_pair(
        &shape,
        (&src, Layout::dense(rows, 1, c)),
        (&scale, &zeros, Activation::Sigmoid),
        (&gain, &shift, Activation::None),
    );
    let mut spread = 0.0f64;
    for (i, g) in got.iter().enumerate() {
        let (x, ch) = (f64::from(src[i].to_f32()), i % c);
        let want = f64::from(gamma[ch]) * (f64::from(alpha[ch]) * x).tanh() + f64::from(beta[ch]);
        spread = spread.max((f64::from(g.to_f32()) - want).abs());
    }
    assert!(
        spread < 1.5e-2,
        "the pair is {spread} off gamma tanh(alpha x) + beta"
    );
    assert!(
        got.iter().any(|g| g.to_f32().abs() > 0.5),
        "values on the tanh's slope"
    );
}

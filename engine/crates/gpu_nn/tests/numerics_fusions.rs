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
use gpu_nn::shape::{Layout, MapShape};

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

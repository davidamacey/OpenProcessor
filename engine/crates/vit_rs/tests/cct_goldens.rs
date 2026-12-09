//! The reader and its tables against ONNX Runtime on the source graph's own shape: every stage of
//! the FP32 reference on every synthetic crop, the single layers the lowering needed new care for
//! (the max-blur pool at even and odd sizes, dynamic tanh, a convolution with `SiLU`), and the
//! decoded classes and text.

mod cct_common;
mod common;

use cct_common::{CROPS, golden, nchw_to_rows, tiny_cct};
use common::assert_close;
use gpu_nn::reference::conv::max_blur as gpu_max_blur;
use gpu_nn::shape::{Layout, MapShape};
use vit_rs::cct::read;
use vit_rs::cct::reference::{ConvGeometry, conv, dyt, forward, max_blur, silu};

/// The converter's own bar, `export/weights/reference.py`.
const RTOL: f32 = 1e-4;

fn softmax(logits: &[f32], classes: usize) -> Vec<f32> {
    logits
        .chunks(classes)
        .flat_map(|row| {
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<f32> = row.iter().map(|v| (v - top).exp()).collect();
            let total: f32 = exp.iter().sum();
            exp.into_iter().map(move |e| e / total)
        })
        .collect()
}

#[test]
fn every_stage_of_the_reference_matches_onnx_runtime_on_every_crop() {
    let (_, spec, ckpt) = tiny_cct();
    let g = golden();
    let (h, w) = (spec.input_height / 2, spec.input_width / 2);
    for name in CROPS {
        let image = g.u8s(&format!("{name}/image"));
        let stages = forward(&spec, &ckpt, &image).expect("a reference pass");
        let channels = *spec.stem_channels.last().expect("a stem");
        assert_close(
            &format!("{name} stem"),
            &stages.stem,
            &nchw_to_rows(&g.f32s(&format!("{name}/stem")), (channels, h, w)),
            RTOL,
        );
        assert_close(
            &format!("{name} embedded"),
            &stages.embedded,
            &g.f32s(&format!("{name}/embedded")),
            RTOL,
        );
        for (i, block) in stages.blocks.iter().enumerate() {
            assert_close(
                &format!("{name} block {i}"),
                block,
                &g.f32s(&format!("{name}/block.{i}")),
                RTOL,
            );
        }
        assert_close(
            &format!("{name} reduced"),
            &stages.reduced,
            &g.f32s(&format!("{name}/reduced")),
            RTOL,
        );
        for (i, block) in stages.post.iter().enumerate() {
            assert_close(
                &format!("{name} post {i}"),
                block,
                &g.f32s(&format!("{name}/post.{i}")),
                RTOL,
            );
        }
        assert_close(
            &format!("{name} probabilities"),
            &softmax(&stages.logits, spec.classes),
            &g.f32s(&format!("{name}/plate")),
            RTOL,
        );
    }
}

#[test]
fn the_decoded_classes_and_text_are_the_source_graphs_on_every_crop() {
    let (manifest, spec, ckpt) = tiny_cct();
    let g = golden();
    for name in CROPS {
        let stages = forward(&spec, &ckpt, &g.u8s(&format!("{name}/image"))).expect("a pass");
        let got = read(&stages.logits, spec.classes).expect("a read");
        let want: Vec<i32> = g.i32s(&format!("{name}/indices"));
        assert_eq!(got.indices, want, "{name}");
        let source_text = vit_rs::cct::Read {
            indices: want,
            scores: vec![],
        }
        .text(&manifest.class_names, &spec.pad_char)
        .expect("the source's text");
        assert_eq!(
            got.text(&manifest.class_names, &spec.pad_char)
                .expect("text"),
            source_text,
            "{name}"
        );
        let probabilities = g.f32s(&format!("{name}/plate"));
        for (slot, score) in got.scores.iter().enumerate() {
            let top = probabilities[slot * spec.classes..(slot + 1) * spec.classes]
                .iter()
                .copied()
                .fold(0.0f32, f32::max);
            assert!(
                (score - top).abs() < 1e-5,
                "{name} slot {slot}: {score} against {top}"
            );
        }
    }
}

#[test]
fn a_convolution_with_silu_is_onnx_runtimes() {
    let g = golden();
    let x = g.f32s("op/conv_in"); // [2, 5, 9, 11] NCHW
    let (n, c, h, w) = (2, 5, 9, 11);
    let geometry = ConvGeometry {
        hw: (h, w),
        channels: (c, 6),
        k: 3,
        stride: 1,
        pad: 1,
    };
    let (weight, bias) = (g.f32s("op/conv_w"), g.f32s("op/conv_b"));
    let want = g.f32s("op/conv_silu_out");
    for image in 0..n {
        let rows = nchw_to_rows(&x[image * c * h * w..(image + 1) * c * h * w], (c, h, w));
        let got = silu(&conv(&rows, &geometry, (&weight, &bias)));
        let one = &want[image * 6 * h * w..(image + 1) * 6 * h * w];
        assert_close("conv + silu", &got, &nchw_to_rows(one, (6, h, w)), 1e-5);
    }
}

#[test]
fn the_max_blur_pool_is_onnx_runtimes_at_even_and_odd_sizes() {
    let g = golden();
    let weight = g.f32s("op/blur_w"); // [5, 1, 3, 3]
    let cases = [
        ("op/conv_in", "op/blur_out", (2, 9, 11)),
        ("op/blur_in_8x12", "op/blur_out_8x12", (1, 8, 12)),
        ("op/blur_in_7x5", "op/blur_out_7x5", (1, 7, 5)),
    ];
    let c = 5;
    // `[c][1][3][3]` (the checkpoint's) and `[9][c]` (the kernel's) are the same weights.
    let kernel: Vec<f32> = (0..9)
        .flat_map(|tap| (0..c).map(move |ch| (ch, tap)))
        .map(|(ch, tap)| weight[ch * 9 + tap])
        .collect();
    for (input, output, (n, h, w)) in cases {
        let x = g.f32s(input);
        let want = g.f32s(output);
        let (oh, ow) = ((h - 2) / 2 + 1, (w - 2) / 2 + 1);
        for image in 0..n {
            let rows = nchw_to_rows(&x[image * c * h * w..(image + 1) * c * h * w], (c, h, w));
            let expect = nchw_to_rows(
                &want[image * c * oh * ow..(image + 1) * c * oh * ow],
                (c, oh, ow),
            );
            assert_close(
                &format!("reference {h}x{w}"),
                &max_blur(&rows, (h, w, c), &weight),
                &expect,
                1e-6,
            );
            // The kernel's own emulation, on the kernel's weight layout.
            let shape = MapShape { batch: 1, h, w, c };
            let emulated = gpu_max_blur(&shape, &rows, Layout::dense(h, w, c), &kernel);
            assert_close(&format!("emulation {h}x{w}"), &emulated, &expect, 1e-6);
        }
    }
}

#[test]
fn dynamic_tanh_is_onnx_runtimes() {
    let g = golden();
    let x = g.f32s("op/dyt_in");
    let alpha = g.f32s("op/dyt_alpha")[0];
    let got = dyt(&x, alpha, (&g.f32s("op/dyt_gamma"), &g.f32s("op/dyt_beta")));
    assert_close("dyt", &got, &g.f32s("op/dyt_out"), 1e-6);
}

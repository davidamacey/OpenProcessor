//! The first layer's device order, written as a host function, against the golden bytes of the
//! kernel as it was before plan 06 K1: the committed fixtures are what `first_u8_fused` (a table of
//! correctly rounded pixel values, one fused multiply-add per tap in the order kernel row, kernel
//! column, channel, a tap outside the image adding nothing) computes, so the new kernel, which does
//! exactly that, can be held to them. The cases with `SiLU` are left out: the host's `exp` is not
//! the device's. A planted wrong order, a product with zero for an outside tap, or a plain multiply
//! and add must each differ from the golden bytes (the guards at the end).

#[expect(
    dead_code,
    reason = "the shared module serves the other numerics tests too"
)]
#[path = "common/mod.rs"]
mod common;
#[path = "common/first_cases.rs"]
mod first_cases;

use gpu_nn::reference::conv::first_u8_fused;
use gpu_nn::shape::Activation;
use half::f16;

use first_cases::{WC, cases, golden, inputs, layout_of};

/// What the host function gives for every case in the fixtures' layout: the dense result placed into
/// the destination view, zeros between the channels of a wide view. `compute` replaces the function
/// under test so the guards can plant a defect. Cases whose activation the host cannot reproduce
/// bit for bit are skipped and reported as `None` slots.
fn host_bytes(
    compute: impl Fn(&first_cases::Case, &[u8], &[f32], &[f32]) -> Vec<f32>,
    width: usize,
) -> Vec<Option<Vec<u8>>> {
    cases()
        .iter()
        .enumerate()
        .map(|(n, c)| {
            if matches!(c.act, Activation::Silu | Activation::Sigmoid) {
                return None;
            }
            let (layout, oh, ow) = layout_of(c);
            let (bytes, mut weight, bias) = inputs(n, c);
            if width == 2 {
                for w in &mut weight {
                    *w = f16::from_f32(*w).to_f32();
                }
            }
            let dense = compute(c, &bytes, &weight, &bias);
            let mut out = vec![0u8; c.shape.batch * oh * ow * layout.pix * width];
            for (i, v) in dense.iter().enumerate() {
                let (o, pixel) = (i % c.shape.c_out, i / c.shape.c_out);
                let (img, p) = (pixel / (oh * ow), pixel % (oh * ow));
                let at = (layout.at(img, p, o)) * width;
                if width == 4 {
                    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
                } else {
                    out[at..at + 2].copy_from_slice(&f16::from_f32(*v).to_bits().to_le_bytes());
                }
            }
            Some(out)
        })
        .collect()
}

fn fused(c: &first_cases::Case, bytes: &[u8], weight: &[f32], bias: &[f32]) -> Vec<f32> {
    first_u8_fused(&c.shape, bytes, (weight, WC), bias, (c.act, c.centred))
}

/// Whether two result buffers agree element by element: equal bits, or both NaN (the sign and
/// payload of a NaN come from the operation that made it and differ between host and device).
fn same(got: &[u8], want: &[u8], width: usize) -> bool {
    got.len() == want.len()
        && got.chunks(width).zip(want.chunks(width)).all(|(a, b)| {
            a == b
                || if width == 4 {
                    f32::from_le_bytes([a[0], a[1], a[2], a[3]]).is_nan()
                        && f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_nan()
                } else {
                    f16::from_le_bytes([a[0], a[1]]).is_nan()
                        && f16::from_le_bytes([b[0], b[1]]).is_nan()
                }
        })
}

/// The cases the host can judge, as `(case name, host bytes, golden bytes)` for one fixture file.
fn judged(
    file: &str,
    width: usize,
    compute: impl Fn(&first_cases::Case, &[u8], &[f32], &[f32]) -> Vec<f32>,
) -> Vec<(&'static str, Vec<u8>, Vec<u8>)> {
    let want = golden(file);
    let mut start = 0;
    let mut out = Vec::new();
    for (case, host) in cases().iter().zip(host_bytes(compute, width)) {
        let (layout, oh, ow) = layout_of(case);
        let len = case.shape.batch * oh * ow * layout.pix * width;
        if let Some(host) = host {
            out.push((case.name, host, want[start..start + len].to_vec()));
        }
        start += len;
    }
    assert_eq!(start, want.len(), "{file}: the cases add up to the fixture");
    out
}

#[test]
fn the_golden_bytes_are_the_fused_table_order_in_fp32() {
    let judged = judged("f32.bin", 4, fused);
    assert!(judged.len() >= 10, "most cases are judged");
    for (name, got, want) in judged {
        assert!(same(&got, &want, 4), "case {name}");
    }
}

#[test]
fn the_golden_bytes_are_the_fused_table_order_in_fp16() {
    for (name, got, want) in judged("f16.bin", 2, fused) {
        assert!(same(&got, &want, 2), "case {name}");
    }
}

fn differs(compute: impl Fn(&first_cases::Case, &[u8], &[f32], &[f32]) -> Vec<f32>) -> bool {
    judged("f32.bin", 4, compute)
        .into_iter()
        .any(|(_, got, want)| !same(&got, &want, 4))
}

#[test]
fn a_plain_multiply_and_add_is_not_the_device_order() {
    // The reference the numerics tests use rounds each product before the add.
    assert!(differs(|c, bytes, weight, bias| {
        gpu_nn::reference::conv::conv_first_u8::<f32>(
            &c.shape, bytes, weight, WC, bias, c.act, c.centred,
        )
    }));
}

#[test]
fn a_reversed_channel_order_is_caught() {
    assert!(differs(|c, bytes, weight, bias| {
        // The same sum with the channels in the order 2, 1, 0 (weights and planes swapped).
        let swapped: Vec<f32> = weight
            .chunks(WC)
            .flat_map(|w| [w[2], w[1], w[0], w[3], w[4], w[5], w[6], w[7]])
            .collect();
        let plane = c.shape.h * c.shape.w;
        let mut reordered = bytes.to_vec();
        for n in 0..c.shape.batch {
            let image = &mut reordered[n * 3 * plane..(n + 1) * 3 * plane];
            let (first, rest) = image.split_at_mut(plane);
            first.swap_with_slice(&mut rest[plane..2 * plane]);
        }
        first_u8_fused(
            &c.shape,
            &reordered,
            (&swapped, WC),
            bias,
            (c.act, c.centred),
        )
    }));
}

#[test]
fn a_product_with_zero_for_a_tap_outside_the_image_is_caught() {
    // A pad tap that multiplies by zero instead of being skipped turns the planted NaN weight into
    // a NaN at every border pixel.
    assert!(differs(|c, bytes, weight, bias| {
        let mut shape = c.shape;
        shape.pad = 0;
        let (h, w) = (shape.h + 2 * c.shape.pad, shape.w + 2 * c.shape.pad);
        let plane = c.shape.h * c.shape.w;
        let mut padded = vec![0u8; shape.batch * 3 * h * w];
        for n in 0..shape.batch {
            for ch in 0..3 {
                for y in 0..c.shape.h {
                    let from = n * 3 * plane + ch * plane + y * c.shape.w;
                    let to = ((n * 3 + ch) * h + y + c.shape.pad) * w + c.shape.pad;
                    padded[to..to + c.shape.w].copy_from_slice(&bytes[from..from + c.shape.w]);
                }
            }
        }
        shape.h = h;
        shape.w = w;
        // Zero bytes stand for the padding only in the plain mode; the centred table maps 0 to -0.5.
        // A host-padded centred image would also differ, which still proves the guard.
        first_u8_fused(&shape, &padded, (weight, WC), bias, (c.act, c.centred))
    }));
}

#[test]
fn the_hand_value_of_the_tap_order_holds_on_the_host_function() {
    // 2^24 first and twenty-six ones after it: each one rounds back (the tie goes to even).
    let shape = gpu_nn::shape::ConvShape {
        batch: 1,
        h: 5,
        w: 5,
        c_in: 3,
        c_out: 1,
        k: 3,
        stride: 1,
        pad: 1,
    };
    let bytes = vec![255u8; 3 * 25];
    let mut weight = vec![1.0f32; 9 * WC];
    weight[0] = 16_777_216.0;
    let got = first_u8_fused(
        &shape,
        &bytes,
        (&weight, WC),
        &[0.0],
        (Activation::None, false),
    );
    assert_eq!(got[12], 16_777_216.0);
    // The same products with the ones first reach 2^24 + 26: the order is what the test pins.
    let mut ones_first = 0.0f32;
    for _ in 0..26 {
        ones_first = 1.0f32.mul_add(1.0, ones_first);
    }
    assert_eq!(16_777_216.0f32.mul_add(1.0, ones_first), 16_777_242.0);
}

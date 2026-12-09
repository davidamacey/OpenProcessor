//! The steps the face family adds (card P4.2): the per-channel `PReLU`, the classifier over a whole
//! map, the `ReLU` after the residual of a `ResNet` block and the centred first layer. The host runner
//! follows the views and the arena offsets and gives the reference's values; validation refuses
//! what a kernel would index outside of; the device lowering names the kernels and the shapes.

use gpu_nn::net::cuda::{Op, launches};
use gpu_nn::net::faces::{MapLinear, Prelu};
use gpu_nn::net::host::{Arena, Feed, run, run_with};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, FirstConv, Program, ProgramError, ProgramInput, Step,
    View, WeightDesc, WeightId,
};
use gpu_nn::reference::conv::prelu;
use gpu_nn::shape::{Activation, Layout, MapShape};

fn view(buf: u32, c_off: usize, c: usize, row_off: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off,
        c,
        row_off,
    }
}

fn data(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 31 + seed * 17) % 23) as f32 - 11.0) / 5.0)
        .collect()
}

fn arena(offsets: &[u64]) -> Arena {
    Arena {
        offsets: offsets.to_vec(),
        total_bytes: 1 << 16,
    }
}

fn geometry(p: &Program) {
    assert!(
        matches!(p.validate(), Err(ProgramError::Geometry { .. })),
        "expected a geometry error, got {:?}",
        p.validate()
    );
}

// ---------------------------------------------------------------------------------- PReLU

/// A 3 x 4 map in channels 1..4 of a 5-channel buffer, `PReLU` in place.
fn prelu_program(slope_len: usize, hw: (usize, usize)) -> Program {
    Program {
        buffers: vec![BufferDesc { rows: 12, c: 5 }],
        weights: vec![WeightDesc { len: slope_len }],
        steps: vec![Step::Prelu(Prelu {
            x: view(0, 1, 3, 0),
            hw,
            slope: WeightId(0),
        })],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(0),
    }
}

#[test]
fn prelu_scales_only_the_negative_values_of_its_channels_through_an_offset_view() {
    let batch = 2;
    let x = data(batch * 12 * 5, 3);
    let slope = vec![0.25f32, -2.0, 0.5];
    let out = run_with(
        &prelu_program(3, (3, 4)),
        std::slice::from_ref(&slope),
        &arena(&[0]),
        batch,
        &[],
        &[Feed {
            buffer: BufferId(0),
            data: &x,
        }],
    )
    .expect("a run");
    let shape = MapShape {
        batch,
        h: 3,
        w: 4,
        c: 3,
    };
    let want = prelu(&shape, (&x[1..], Layout { pix: 5, img: 60 }), &slope);
    let mut negatives = 0;
    for n in 0..batch {
        for pixel in 0..12 {
            for c in 0..5 {
                let at = (n * 12 + pixel) * 5 + c;
                let expect = if (1..4).contains(&c) {
                    let v = x[at];
                    negatives += usize::from(v < 0.0);
                    want[(n * 12 + pixel) * 3 + c - 1]
                } else {
                    x[at]
                };
                assert_eq!(out[at].to_bits(), expect.to_bits(), "{n} {pixel} {c}");
            }
        }
    }
    assert!(negatives > 10, "the data has negative values to scale");
    // A hand value: -4.0 * 0.25 in channel 1, and a positive value is kept.
    let one = run_with(
        &prelu_program(3, (3, 4)),
        std::slice::from_ref(&slope),
        &arena(&[0]),
        1,
        &[],
        &[Feed {
            buffer: BufferId(0),
            data: &(0..60)
                .map(|i| if i % 5 == 1 { -4.0 } else { 3.0 })
                .collect::<Vec<f32>>(),
        }],
    )
    .expect("a run");
    assert_eq!((one[1], one[2], one[3]), (-1.0, 3.0, 3.0));
}

#[test]
fn a_prelu_that_would_read_outside_its_map_or_slopes_is_refused() {
    prelu_program(3, (3, 4)).validate().expect("valid");
    assert!(matches!(
        prelu_program(2, (3, 4)).validate(),
        Err(ProgramError::WeightLength {
            want: 3,
            have: 2,
            ..
        })
    ));
    geometry(&prelu_program(3, (0, 4)));
    assert!(matches!(
        prelu_program(3, (4, 4)).validate(),
        Err(ProgramError::ViewOutside { what: "rows", .. })
    ));
}

// ------------------------------------------------------------------------------ MapLinear

/// A 2 x 3 map of 4 channels (a 7-row buffer, from row 1) into 4 outputs.
fn classifier(weight_len: usize, src: View) -> Program {
    Program {
        buffers: vec![BufferDesc { rows: 7, c: 4 }, BufferDesc { rows: 1, c: 4 }],
        weights: vec![WeightDesc { len: weight_len }, WeightDesc { len: 4 }],
        steps: vec![Step::MapLinear(MapLinear {
            src,
            dst: view(1, 0, 4, 0),
            hw: (2, 3),
            weight: WeightId(0),
            bias: WeightId(1),
        })],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(1),
    }
}

#[test]
fn a_map_classifier_is_the_dot_product_over_the_flattened_map_in_nhwc_order() {
    let batch = 2;
    let (k, n) = (2 * 3 * 4, 4);
    let x = data(batch * 7 * 4, 9);
    let weight = data(n * k, 11);
    let bias = vec![0.5f32, -1.0, 2.0, 0.0];
    let out = run_with(
        &classifier(n * k, view(0, 0, 4, 1)),
        &[weight.clone(), bias.clone()],
        &arena(&[0, 1024]),
        batch,
        &[],
        &[Feed {
            buffer: BufferId(0),
            data: &x,
        }],
    )
    .expect("a run");
    assert_eq!(out.len(), batch * n);
    for image in 0..batch {
        for o in 0..n {
            // The map is the 6 rows from row 1 of the image's 7 rows, channels last.
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += x[image * 7 * 4 + 4 + i] * weight[o * k + i];
            }
            let want = acc + bias[o];
            assert!(
                (out[image * n + o] - want).abs() <= 1e-5 * want.abs().max(1.0),
                "{image} {o}: {} against {want}",
                out[image * n + o]
            );
        }
    }
}

#[test]
fn a_map_classifier_refuses_a_partial_map_and_a_wrong_weight() {
    classifier(96, view(0, 0, 4, 1)).validate().expect("valid");
    assert!(matches!(
        classifier(95, view(0, 0, 4, 1)).validate(),
        Err(ProgramError::WeightLength {
            want: 96,
            have: 95,
            ..
        })
    ));
    geometry(&classifier(72, view(0, 1, 3, 1)));
    assert!(matches!(
        classifier(96, view(0, 0, 4, 2)).validate(),
        Err(ProgramError::ViewOutside { what: "rows", .. })
    ));
}

#[test]
fn a_map_classifier_lowers_to_one_row_product_per_image_over_the_whole_map() {
    let p = classifier(96, view(0, 0, 4, 1));
    let plan = launches(&p, &arena(&[0, 1024]), 2).expect("lowers");
    let Op::Linear(l) = plan.ops[0] else {
        panic!("a linear op, got {:?}", plan.ops[0]);
    };
    assert_eq!((l.shape.rows, l.shape.k, l.shape.n), (1, 24, 4));
    assert_eq!((l.src.layout.pix, l.src.layout.img), (24, 28));
    assert!(!l.accumulate);
    // The first output offset would be unaligned for cuBLASLt (4 bytes): refused, not launched.
    assert!(launches(&p, &arena(&[0, 1028]), 2).is_err());
}

// ------------------------------------------------------------------------ ReluAfterResidual

/// A 1 x 1 convolution of a 2 x 2 map of 2 channels into 2 channels, with a residual.
fn block(act: Activation, residual: bool) -> Program {
    Program {
        buffers: vec![
            BufferDesc { rows: 4, c: 2 },
            BufferDesc { rows: 4, c: 2 },
            BufferDesc { rows: 4, c: 2 },
        ],
        weights: vec![WeightDesc { len: 4 }, WeightDesc { len: 2 }],
        steps: vec![Step::Conv(Conv {
            kind: ConvKind::Dense,
            src: view(0, 0, 2, 0),
            dst: view(2, 0, 2, 0),
            residual: residual.then(|| view(1, 0, 2, 0)),
            weight: WeightId(0),
            bias: WeightId(1),
            wc: 2,
            k: 1,
            stride: 1,
            pad: 0,
            act,
            in_hw: (2, 2),
        })],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(2),
    }
}

#[test]
fn the_relu_after_the_residual_clamps_the_sum_and_the_plain_relu_does_not() {
    let weight = vec![1.0f32, 0.0, 0.0, 1.0];
    let bias = vec![-1.0f32, 0.5];
    let x = vec![3.0f32, 2.0, -3.0, 1.0, 0.5, -0.5, 2.0, 4.0];
    let residual = vec![-4.0f32, -0.25, 1.0, 1.0, 0.0, 0.0, -9.0, 0.5];
    let feed = |act| {
        run_with(
            &block(act, true),
            &[weight.clone(), bias.clone()],
            &arena(&[0, 64, 128]),
            1,
            &[],
            &[
                Feed {
                    buffer: BufferId(0),
                    data: &x,
                },
                Feed {
                    buffer: BufferId(1),
                    data: &residual,
                },
            ],
        )
        .expect("a run")
    };
    // x + bias = [2, 2.5, -4, 1.5, -0.5, 0, 1, 4.5]
    assert_eq!(
        feed(Activation::ReluAfterResidual),
        vec![0.0, 2.25, 0.0, 2.5, 0.0, 0.0, 0.0, 5.0]
    );
    // The plain ReLU clamps the sum first, then adds the residual (a negative value survives).
    assert_eq!(
        feed(Activation::Relu),
        vec![-2.0, 2.25, 1.0, 2.5, 0.0, 0.0, -8.0, 5.0]
    );
}

#[test]
fn a_relu_after_the_residual_without_a_residual_is_refused() {
    block(Activation::ReluAfterResidual, true)
        .validate()
        .expect("valid");
    geometry(&block(Activation::ReluAfterResidual, false));
    block(Activation::Relu, false).validate().expect("valid");
}

// ----------------------------------------------------------------------------- centred input

fn first_program(centred: bool, pad: usize) -> Program {
    Program {
        buffers: vec![BufferDesc { rows: 25, c: 2 }],
        weights: vec![WeightDesc { len: 2 * 9 * 3 }, WeightDesc { len: 2 }],
        steps: vec![Step::First(FirstConv {
            dst: view(0, 0, 2, 0),
            weight: WeightId(0),
            bias: WeightId(1),
            wc: 3,
            k: 3,
            stride: 1,
            pad,
            act: Activation::None,
            centred,
            in_hw: (5, 5),
        })],
        input: ProgramInput::Planes { hw: (5, 5) },
        output: BufferId(0),
    }
}

#[test]
fn a_centred_first_layer_reads_pixels_as_v_minus_127_5_over_255_with_zero_padding() {
    let bytes: Vec<u8> = (0..75).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let weight = data(2 * 9 * 3, 4);
    let bias = vec![0.25f32, -0.5];
    let weights = [weight.clone(), bias.clone()];
    let got = run(&first_program(true, 1), &weights, &arena(&[0]), 1, &bytes).expect("a run");
    let plain = run(&first_program(false, 1), &weights, &arena(&[0]), 1, &bytes).expect("a run");
    // The definition: convolve the normalised planes (v - 127.5) / 255 with zeros outside.
    let at = |c: usize, y: i32, x: i32| -> f64 {
        if (0..5).contains(&y) && (0..5).contains(&x) {
            (f64::from(bytes[c * 25 + y as usize * 5 + x as usize]) - 127.5) / 255.0
        } else {
            0.0
        }
    };
    let mut border_differs = false;
    for y in 0..5 {
        for x in 0..5 {
            for o in 0..2 {
                let mut acc = f64::from(bias[o]);
                for ky in 0..3 {
                    for kx in 0..3 {
                        for c in 0..3 {
                            acc += at(c, y + ky - 1, x + kx - 1)
                                * f64::from(weight[(o * 9 + (ky * 3 + kx) as usize) * 3 + c]);
                        }
                    }
                }
                let value = f64::from(got[(y as usize * 5 + x as usize) * 2 + o]);
                assert!(
                    (value - acc).abs() < 2e-6,
                    "{y} {x} {o}: {value} against {acc}"
                );
                let plain_value = f64::from(plain[(y as usize * 5 + x as usize) * 2 + o]);
                border_differs |= (plain_value - value).abs() > 1e-3;
            }
        }
    }
    assert!(border_differs, "centring changes the result");
}

#[test]
fn a_centred_first_layer_with_no_padding_equals_the_scaled_plain_layer_plus_a_bias_shift() {
    // Without padding, (v - 127.5) / 255 = v / 255 - 0.5: the centred layer is the plain layer with
    // the bias lowered by half the sum of the weights of each output.
    let bytes: Vec<u8> = (0..75).map(|i| ((i * 53 + 5) % 256) as u8).collect();
    let weight = data(2 * 9 * 3, 6);
    let bias = vec![0.0f32, 1.0];
    let centred = run(
        &first_program(true, 0),
        &[weight.clone(), bias.clone()],
        &arena(&[0]),
        1,
        &bytes,
    )
    .expect("a run");
    let shifted: Vec<f32> = (0..2)
        .map(|o| bias[o] - 0.5 * weight[o * 27..(o + 1) * 27].iter().sum::<f32>())
        .collect();
    let plain = run(
        &first_program(false, 0),
        &[weight, shifted],
        &arena(&[0]),
        1,
        &bytes,
    )
    .expect("a run");
    for y in 0..3 {
        for x in 0..3 {
            for o in 0..2 {
                let at = (y * 5 + x) * 2 + o;
                assert!((centred[at] - plain[at]).abs() < 5e-6, "{y} {x} {o}");
            }
        }
    }
}

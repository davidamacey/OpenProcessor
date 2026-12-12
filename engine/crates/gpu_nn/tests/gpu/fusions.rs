//! Plan 12 K2 on a real device (compute capability 8.0 and newer): a fused launch writes the bytes
//! of the sequence of launches it replaces. The unfused side is the kernels' own separate launches on
//! the same operands, so the test compares two device programs, not a device against a model of one;
//! the host emulations of the fused forms are proved equal to the sequences in `numerics_convmma`.
//!
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- --nocapture fusions::`

use std::sync::Arc;

use cudakit::{
    Error,
    cudarc::driver::{CudaSlice, CudaStream},
};
use gpu_nn::kernels::convmma::{ConvArgs, ConvMma, GateConv, Geometry, Operand, SeGateArgs, Tile};
use gpu_nn::kernels::convmma_layers::{DwArgs, DwPairArgs, Layers, Pointwise};
use gpu_nn::kernels::ocr16::Ocr16;
use gpu_nn::reference::convmma::{GateWeights, dw_pair, se_gate};
use gpu_nn::shape::{Activation, ConvShape, Layout, MapShape};
use half::f16;

use crate::common::{halves, values};
use crate::convmma::bits;
use crate::convmma_tiles::tiled16;
use crate::device::open;

/// A layer or a launch at a batch is skipped past this many input or output elements, so the largest
/// run at the batches that fit a shared 12 GB card.
const MOST_ELEMENTS: usize = 80_000_000;

/// `(name, h, c_in, c_out)`: the first convolution of an ArcFace R50 block (3 x 3, stride 1, no
/// activation; the `PReLU` follows), one per stage and the widest of the 14 x 14 and 7 x 7 maps.
const PRELU_CONVS: &[(&str, usize, usize, usize)] = &[
    ("arcface layer1", 112, 64, 64),
    ("arcface layer2 first", 56, 64, 128),
    ("arcface layer3 first", 28, 128, 256),
    ("arcface layer3", 14, 256, 256),
    ("arcface layer4 first", 14, 256, 512),
    ("arcface layer4", 7, 512, 512),
];

/// Plan 12 K2 (a): the convolution with the slopes in its epilogue equals the convolution followed by
/// the separate `PReLU` launch, on every tile and at batch 1, 8 and 32.
#[test]
fn the_prelu_epilogue_is_the_conv_and_the_prelu_launch_on_every_tile() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let Ok(conv) = ConvMma::load(&runtime) else {
        eprintln!("skipping: the convmma kernels need compute capability 8.0");
        return Ok(());
    };
    let layers = Layers::load(&runtime)?;
    let stream = runtime.stream();
    let mut compared = 0;
    for (i, &(name, h, c_in, c_out)) in PRELU_CONVS.iter().enumerate() {
        for batch in [1, 8, 32] {
            let shape = ConvShape {
                batch,
                h,
                w: h,
                c_in,
                c_out,
                k: 3,
                stride: 1,
                pad: 1,
            };
            let (in_len, out_len) = (batch * h * h * c_in, batch * h * h * c_out);
            if in_len.max(out_len) > MOST_ELEMENTS {
                continue;
            }
            let seed = 300 + i as u32;
            let src = stream.clone_htod(&bits(&tiled16(in_len, seed, 2.0)))?;
            let weight = stream.clone_htod(&bits(&tiled16(c_out * 9 * c_in, seed + 1, 0.3)))?;
            let bias = stream.clone_htod(&values(c_out, seed + 2, -1.0, 1.0))?;
            let slope = stream.clone_htod(&values(c_out, seed + 3, 0.0, 0.5))?;
            let out_layout = Layout::dense(h, h, c_out);
            let map = MapShape {
                batch,
                h,
                w: h,
                c: c_out,
            };
            let (src_view, weight_view) = (src.as_view(), weight.as_view());
            let (bias_view, slope_view) = (bias.as_view(), slope.as_view());
            for tile in Tile::ALL {
                let args = |with_slope| ConvArgs {
                    geometry: Geometry {
                        shape,
                        wc: c_in,
                        w_stride: 9 * c_in,
                        src_z: 0,
                        w_z: 0,
                        dst_z: 0,
                        groups: 1,
                    },
                    src: Operand {
                        data: &src_view,
                        layout: Layout::dense(h, h, c_in),
                    },
                    weight: &weight_view,
                    bias: &bias_view,
                    act: Activation::None,
                    alpha: 1.0,
                    residual: None,
                    slope: with_slope,
                };
                let mut pair = stream.alloc_zeros::<u16>(out_len)?;
                conv.conv(
                    stream,
                    tile,
                    &args(None),
                    (&mut pair.as_view_mut(), out_layout),
                )?;
                layers.prelu(
                    stream,
                    &map,
                    (&mut pair.as_view_mut(), out_layout),
                    &slope_view,
                )?;
                let mut fused = stream.alloc_zeros::<u16>(out_len)?;
                conv.conv(
                    stream,
                    tile,
                    &args(Some(&slope_view)),
                    (&mut fused.as_view_mut(), out_layout),
                )?;
                let (pair, fused) = (stream.clone_dtoh(&pair)?, stream.clone_dtoh(&fused)?);
                assert!(
                    pair == fused,
                    "{} [{name}, batch {batch}]: the fused epilogue is not the pair's bytes",
                    tile.entry()
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 100, "{compared} comparisons");
    eprintln!("{compared} fused PReLU outputs byte-identical to the two launches");
    Ok(())
}

/// `(name, h, c, se, wc1 - c, wc2 - se)`: the squeeze-excite blocks of the PP-OCRv6 detector on its pyramid
/// (160 to 20 pixels a side), the hidden width a quarter of the channels, and two blocks whose weight rows are
/// wider than their input channels (the padding weights are nonzero: the kernel must not read them).
const GATES: &[(&str, usize, usize, usize, usize, usize)] = &[
    ("ocr det 160", 160, 24, 8, 0, 0),
    ("ocr det 80", 80, 64, 16, 0, 0),
    ("ocr det 40", 40, 120, 32, 0, 0),
    ("ocr det 40 wide", 40, 128, 32, 0, 0),
    ("ocr det 20", 20, 256, 64, 0, 0),
    ("ocr det 20 padded rows", 20, 64, 16, 8, 8),
    ("ocr det 7 padded rows", 7, 120, 32, 8, 0),
];

/// Plan 12 K2 (c): the gate in one launch equals the pool launch and the two tensor-core convolutions of the
/// unfused program on every tile at batch 1, 8 and 32, and stays within one FP16 step of the host emulation.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one device case per shape and batch: the operands, the fused launch and the unfused one on every tile"
)]
fn the_squeeze_excite_gate_is_the_pool_and_the_two_convolutions_bit_for_bit() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let Ok(conv) = ConvMma::load(&runtime) else {
        eprintln!("skipping: the convmma kernels need compute capability 8.0");
        return Ok(());
    };
    let ocr = Ocr16::load(&runtime)?;
    let stream = runtime.stream();
    let mut compared = 0;
    for (i, &(name, h, c, se, pad1, pad2)) in GATES.iter().enumerate() {
        let (wc1, wc2) = (c + pad1, se + pad2);
        for batch in [1, 8, 32] {
            let map = batch * h * h * c;
            if map > MOST_ELEMENTS {
                continue;
            }
            let seed = 500 + i as u32;
            let src_host = tiled16(map, seed, 2.0);
            let w1_host = halves(&values(se * wc1, seed + 1, -0.4, 0.4));
            let w2_host = halves(&values(c * wc2, seed + 3, -0.8, 0.8));
            let (b1_host, b2_host) = (
                values(se, seed + 2, -0.5, 0.5),
                values(c, seed + 4, -0.5, 0.5),
            );
            let src = stream.clone_htod(&bits(&src_host))?;
            let (w1, w2) = (
                stream.clone_htod(&bits(&w1_host))?,
                stream.clone_htod(&bits(&w2_host))?,
            );
            let (b1, b2) = (stream.clone_htod(&b1_host)?, stream.clone_htod(&b2_host)?);
            let (src_view, w1_view, w2_view) = (src.as_view(), w1.as_view(), w2.as_view());
            let (b1_view, b2_view) = (b1.as_view(), b2.as_view());
            let shape = MapShape { batch, h, w: h, c };
            let operand = Operand {
                data: &src_view,
                layout: Layout::dense(h, h, c),
            };
            let mut fused = stream.alloc_zeros::<u16>(batch * c)?;
            conv_gate(
                &conv,
                stream,
                &mut fused,
                &SeGateArgs {
                    shape,
                    src: operand,
                    squeeze: GateConv {
                        weight: &w1_view,
                        wc: wc1,
                        bias: &b1_view,
                    },
                    se,
                    excite: GateConv {
                        weight: &w2_view,
                        wc: wc2,
                        bias: &b2_view,
                    },
                },
            )?;
            let fused = stream.clone_dtoh(&fused)?;
            let emulated = se_gate(
                &shape,
                (&src_host, Layout::dense(h, h, c)),
                (
                    GateWeights {
                        weight: &w1_host,
                        wc: wc1,
                        bias: &b1_host,
                    },
                    se,
                ),
                GateWeights {
                    weight: &w2_host,
                    wc: wc2,
                    bias: &b2_host,
                },
            );
            within_a_step(&format!("{name}, batch {batch}"), &fused, &bits(&emulated));
            let mut pooled = stream.alloc_zeros::<u16>(batch * c)?;
            ocr.gpool(
                stream,
                &shape,
                operand,
                (&mut pooled.as_view_mut(), Layout::dense(1, 1, c)),
            )?;
            for tile in Tile::ALL {
                let mut hidden = stream.alloc_zeros::<u16>(batch * se)?;
                let pooled_view = pooled.as_view();
                conv.conv(
                    stream,
                    tile,
                    &one_by_one(
                        batch,
                        (c, se),
                        (&pooled_view, &w1_view, &b1_view),
                        wc1,
                        Activation::Relu,
                    ),
                    (&mut hidden.as_view_mut(), Layout::dense(1, 1, se)),
                )?;
                let mut gate = stream.alloc_zeros::<u16>(batch * c)?;
                let hidden_view = hidden.as_view();
                conv.conv(
                    stream,
                    tile,
                    &one_by_one(
                        batch,
                        (se, c),
                        (&hidden_view, &w2_view, &b2_view),
                        wc2,
                        Activation::HardSigmoid,
                    ),
                    (&mut gate.as_view_mut(), Layout::dense(1, 1, c)),
                )?;
                assert!(
                    stream.clone_dtoh(&gate)? == fused,
                    "{} [{name}, batch {batch}]: the fused gate is not the three launches' bytes",
                    tile.entry()
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 100, "{compared} comparisons");
    eprintln!(
        "{compared} fused gates byte-identical to the three launches, within a step of the emulation"
    );
    Ok(())
}

/// The emulation sums an `mma`'s 16 products exactly (the instruction's own order is not documented), so a
/// gate may sit one FP16 step away where the hardware's sum differs in the last FP32 bit; a gate is never
/// negative, so the bit patterns order like the values.
fn within_a_step(what: &str, got: &[u16], want: &[u16]) {
    let wrong = got.iter().zip(want).filter(|(g, w)| g != w).count();
    let far = got
        .iter()
        .zip(want)
        .filter(|(g, w)| g.abs_diff(**w) > 1)
        .count();
    assert_eq!(
        far, 0,
        "[{what}]: a gate more than one FP16 step from the emulation"
    );
    assert!(
        wrong * 200 <= got.len(),
        "[{what}]: {wrong} gates differ from the emulation"
    );
}

fn conv_gate(
    conv: &ConvMma,
    stream: &std::sync::Arc<cudakit::cudarc::driver::CudaStream>,
    out: &mut cudakit::cudarc::driver::CudaSlice<u16>,
    args: &SeGateArgs<'_>,
) -> Result<(), Error> {
    let c = args.shape.c;
    conv.se_gate(
        stream,
        args,
        (&mut out.as_view_mut(), Layout::dense(1, 1, c)),
    )
}

/// A 1 x 1 convolution over `batch` one-pixel images with the given activation.
fn one_by_one<'a>(
    batch: usize,
    (c_in, c_out): (usize, usize),
    (src, weight, bias): (
        &'a cudakit::cudarc::driver::CudaView<'a, u16>,
        &'a cudakit::cudarc::driver::CudaView<'a, u16>,
        &'a cudakit::cudarc::driver::CudaView<'a, f32>,
    ),
    wc: usize,
    act: Activation,
) -> ConvArgs<'a> {
    ConvArgs {
        geometry: Geometry {
            shape: ConvShape {
                batch,
                h: 1,
                w: 1,
                c_in,
                c_out,
                k: 1,
                stride: 1,
                pad: 0,
            },
            wc,
            w_stride: wc,
            src_z: 0,
            w_z: 0,
            dst_z: 0,
            groups: 1,
        },
        src: Operand {
            data: src,
            layout: Layout::dense(1, 1, c_in),
        },
        weight,
        bias,
        act,
        alpha: 1.0,
        residual: None,
        slope: None,
    }
}

/// `(name, rows, c)`: the norms of the plate reader (512 tokens of width 112 and the reducer's 10 slots)
/// and wider and narrower maps.
const PAIRS: &[(&str, usize, usize)] = &[
    ("reader tokens", 512, 112),
    ("reader slots", 10, 112),
    ("wide", 300, 336),
    ("narrow", 77, 8),
];

/// One case of the pair test: `name` of the map, its `rows` and `c`, the two activations and the batch.
struct PairCase<'a> {
    name: &'a str,
    rows: usize,
    c: usize,
    seed: u32,
    acts: (Activation, Activation),
    batch: usize,
}

/// The host values of a pair case: the input and the two layers' weights and biases.
struct PairHost {
    src: Vec<f16>,
    first: (Vec<f32>, Vec<f32>),
    second: (Vec<f32>, Vec<f32>),
}

impl PairHost {
    fn new(case: &PairCase<'_>) -> Self {
        let (c, seed) = (case.c, case.seed);
        Self {
            src: tiled16(case.batch * case.rows * c, seed, 3.0),
            first: (
                values(c, seed + 1, -1.5, 1.5),
                values(c, seed + 2, -0.5, 0.5),
            ),
            second: (
                values(c, seed + 3, -1.5, 1.5),
                values(c, seed + 4, -0.5, 0.5),
            ),
        }
    }
}

/// [`PairHost`] on the card.
struct PairDevice {
    src: CudaSlice<u16>,
    first: (CudaSlice<f32>, CudaSlice<f32>),
    second: (CudaSlice<f32>, CudaSlice<f32>),
}

impl PairDevice {
    fn upload(stream: &Arc<CudaStream>, host: &PairHost) -> Result<Self, Error> {
        Ok(Self {
            src: stream.clone_htod(&bits(&host.src))?,
            first: (
                stream.clone_htod(&host.first.0)?,
                stream.clone_htod(&host.first.1)?,
            ),
            second: (
                stream.clone_htod(&host.second.0)?,
                stream.clone_htod(&host.second.1)?,
            ),
        })
    }
}

/// The two launches the pair replaces: the first layer into a buffer of its own, the second reading it.
fn two_launches(
    (layers, stream): (&Layers, &Arc<CudaStream>),
    case: &PairCase<'_>,
    dev: &PairDevice,
) -> Result<Vec<u16>, Error> {
    let PairCase {
        rows,
        c,
        acts,
        batch,
        ..
    } = *case;
    let layout = Layout::dense(rows, 1, c);
    let shape = ConvShape {
        batch,
        h: rows,
        w: 1,
        c_in: c,
        c_out: c,
        k: 1,
        stride: 1,
        pad: 0,
    };
    let (src_view, w1_view, b1_view) = (
        dev.src.as_view(),
        dev.first.0.as_view(),
        dev.first.1.as_view(),
    );
    let (w2_view, b2_view) = (dev.second.0.as_view(), dev.second.1.as_view());
    let mut mid = stream.alloc_zeros::<u16>(batch * rows * c)?;
    layers.depthwise(
        stream,
        &DwArgs {
            shape,
            src: Operand {
                data: &src_view,
                layout,
            },
            weight: &w1_view,
            wc: c,
            bias: &b1_view,
            act: acts.0,
            residual: None,
        },
        (&mut mid.as_view_mut(), layout),
    )?;
    let mut two = stream.alloc_zeros::<u16>(batch * rows * c)?;
    let mid_view = mid.as_view();
    layers.depthwise(
        stream,
        &DwArgs {
            shape,
            src: Operand {
                data: &mid_view,
                layout,
            },
            weight: &w2_view,
            wc: c,
            bias: &b2_view,
            act: acts.1,
            residual: None,
        },
        (&mut two.as_view_mut(), layout),
    )?;
    Ok(stream.clone_dtoh(&two)?)
}

/// The pair in one launch.
fn one_launch(
    (layers, stream): (&Layers, &Arc<CudaStream>),
    case: &PairCase<'_>,
    dev: &PairDevice,
) -> Result<Vec<u16>, Error> {
    let PairCase {
        rows,
        c,
        acts,
        batch,
        ..
    } = *case;
    let layout = Layout::dense(rows, 1, c);
    let (src_view, w1_view, b1_view) = (
        dev.src.as_view(),
        dev.first.0.as_view(),
        dev.first.1.as_view(),
    );
    let (w2_view, b2_view) = (dev.second.0.as_view(), dev.second.1.as_view());
    let mut one = stream.alloc_zeros::<u16>(batch * rows * c)?;
    layers.dw_pair(
        stream,
        &DwPairArgs {
            shape: MapShape {
                batch,
                h: rows,
                w: 1,
                c,
            },
            src: Operand {
                data: &src_view,
                layout,
            },
            first: Pointwise {
                weight: &w1_view,
                bias: &b1_view,
                act: acts.0,
            },
            second: Pointwise {
                weight: &w2_view,
                bias: &b2_view,
                act: acts.1,
            },
        },
        (&mut one.as_view_mut(), layout),
    )?;
    Ok(stream.clone_dtoh(&one)?)
}

/// The pair's one launch against the two launches it replaces (byte for byte) and the host emulation
/// (within one FP16 step per 200 elements).
fn compare_pair(launch: (&Layers, &Arc<CudaStream>), case: &PairCase<'_>) -> Result<(), Error> {
    let PairCase {
        name,
        rows,
        c,
        acts,
        batch,
        ..
    } = *case;
    let host = PairHost::new(case);
    let dev = PairDevice::upload(launch.1, &host)?;
    let two = two_launches(launch, case, &dev)?;
    let one = one_launch(launch, case, &dev)?;
    assert!(
        one == two,
        "[{name}, batch {batch}, {acts:?}]: the pair is not the two launches' bytes"
    );
    // The host's exponential is not the device's libdevice one, so a value may sit a step away.
    let emulated = dw_pair(
        &MapShape {
            batch,
            h: rows,
            w: 1,
            c,
        },
        (&host.src, Layout::dense(rows, 1, c)),
        (&host.first.0, &host.first.1, acts.0),
        (&host.second.0, &host.second.1, acts.1),
    );
    let wrong = one
        .iter()
        .zip(bits(&emulated))
        .filter(|(got, want)| **got != *want)
        .count();
    assert!(
        wrong * 200 <= one.len(),
        "[{name}, batch {batch}, {acts:?}]: {wrong} of {} differ from the emulation",
        one.len()
    );
    Ok(())
}

/// Plan 12 K2 (b): the pair of pointwise depthwise convolutions in one launch equals the two launches of
/// `convmma_dw_f16` (the second reading the first's FP16 result) at batch 1, 8 and 32, for the dynamic
/// tanh's activations and others, and stays within one FP16 step of the host emulation.
#[test]
fn the_pointwise_depthwise_pair_is_the_two_launches_bit_for_bit() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let layers = Layers::load(&runtime)?;
    let stream = runtime.stream();
    let mut compared = 0;
    for (i, &(name, rows, c)) in PAIRS.iter().enumerate() {
        for (acts, batch) in [
            (Activation::Sigmoid, Activation::None),
            (Activation::None, Activation::Silu),
            (Activation::Relu, Activation::HardSigmoid),
        ]
        .into_iter()
        .flat_map(|acts| [1, 8, 32].map(|batch| (acts, batch)))
        {
            compare_pair(
                (&layers, stream),
                &PairCase {
                    name,
                    rows,
                    c,
                    seed: 700 + i as u32,
                    acts,
                    batch,
                },
            )?;
            compared += 1;
        }
    }
    assert!(compared >= 36, "{compared} comparisons");
    eprintln!("{compared} fused pairs byte-identical to the two launches");
    Ok(())
}

//! The `elementwise` area against the oracle and the emulation.

use std::sync::Arc;

use cudakit::Error;
use cudakit::cudarc::driver::CudaStream;
use gpu_nn::kernels::elementwise::{ChannelLayout, Elementwise, FeatureMap};
use gpu_nn::reference::elementwise::{
    channel_of, im2col, nchw_to_nhwc, nhwc_to_nchw, prelu, relu, silu,
};
use gpu_nn::reference::emulate;
use gpu_nn::shape::Im2colShape;

use crate::common::{passes, values};
use crate::device::{Host, hosts, in_place, open, widened};

const ODD: usize = 20_003;
const PLANE: usize = 63;
const CHANNELS: usize = 5;

fn kernel<T: Host>(base: &str) -> String {
    format!("{base}_{}", T::SUFFIX)
}

/// An in-place unary kernel against its oracle and emulation.
fn unary<T: Host>(
    stream: &Arc<CudaStream>,
    name: &str,
    low: f32,
    high: f32,
    run: impl FnOnce(&mut cudakit::cudarc::driver::CudaViewMut<'_, T>) -> Result<(), Error>,
    oracle: fn(f64) -> f64,
    emulation: fn(&[T::H]) -> Vec<T::H>,
) -> Result<(), Error> {
    let input = hosts::<T>(&values(ODD, 5, low, high));
    let got = in_place::<T>(stream, &input, run)?;
    let want = T::round(widened::<T>(&input).into_iter().map(oracle));
    let name = kernel::<T>(name);
    passes(&name, "device against the oracle", &T::compare(&got, &want));
    eprintln!(
        "{name} device against emulation: {:?}",
        T::compare(&got, &emulation(&input))
    );
    Ok(())
}

type Rt = cudakit::Runtime<gpu_nn::kernels::NnKernels>;

fn activations<T: Host>(runtime: &Rt, k: &Elementwise) -> Result<(), Error> {
    let stream = runtime.stream();
    unary::<T>(
        stream,
        "elementwise_relu",
        -4.0,
        4.0,
        |x| k.relu(stream, x),
        relu,
        emulate::relu,
    )?;
    unary::<T>(
        stream,
        "elementwise_silu",
        -12.0,
        12.0,
        |x| k.silu(stream, x),
        silu,
        emulate::silu,
    )
}

/// `PReLU` and bias on NCHW, 2 images of 5 channels and planes of 63, and the residual add.
fn epilogues<T: Host>(runtime: &Rt, k: &Elementwise) -> Result<(), Error> {
    let stream = runtime.stream();
    let len = 2 * CHANNELS * PLANE;
    let x = hosts::<T>(&values(len, 11, -3.0, 3.0));
    let param = hosts::<T>(&values(CHANNELS, 12, 0.05, 0.6));
    let wide_param = widened::<T>(&param);
    let layout = ChannelLayout {
        plane: PLANE,
        channels: CHANNELS,
    };
    let device_param = stream.clone_htod(&T::up(&param))?;
    let got = in_place::<T>(stream, &x, |v| {
        k.prelu(stream, v, &device_param.as_view(), layout)
    })?;
    let want = T::round(
        widened::<T>(&x)
            .iter()
            .enumerate()
            .map(|(i, v)| prelu(*v, wide_param[channel_of(i, PLANE, CHANNELS)])),
    );
    passes(
        &kernel::<T>("elementwise_prelu"),
        "NCHW 2 x 5 x 63",
        &T::compare(&got, &want),
    );
    let got = in_place::<T>(stream, &x, |v| {
        k.bias(stream, v, &device_param.as_view(), layout)
    })?;
    let want = T::round(
        widened::<T>(&x)
            .iter()
            .enumerate()
            .map(|(i, v)| v + wide_param[channel_of(i, PLANE, CHANNELS)]),
    );
    passes(
        &kernel::<T>("elementwise_bias"),
        "NCHW 2 x 5 x 63",
        &T::compare(&got, &want),
    );

    let (a, b) = (
        hosts::<T>(&values(ODD, 15, -8.0, 8.0)),
        hosts::<T>(&values(ODD, 16, -8.0, 8.0)),
    );
    let device_b = stream.clone_htod(&T::up(&b))?;
    let got = in_place::<T>(stream, &a, |v| k.residual(stream, v, &device_b.as_view()))?;
    let want = T::round(
        widened::<T>(&a)
            .iter()
            .zip(widened::<T>(&b))
            .map(|(p, q)| p + q),
    );
    passes(
        &kernel::<T>("elementwise_residual"),
        "20,003 values",
        &T::compare(&got, &want),
    );
    Ok(())
}

/// Layout of two images of 3 channels, 5 x 7, and im2col with padding, stride and dilation.
fn layout_and_im2col<T: Host>(runtime: &Rt, k: &Elementwise) -> Result<(), Error> {
    let stream = runtime.stream();
    let map = FeatureMap { c: 3, h: 5, w: 7 };
    let nchw = hosts::<T>(&values(2 * 3 * 5 * 7, 21, -1.0, 1.0));
    let device_nchw = stream.clone_htod(&T::up(&nchw))?;
    let mut device_nhwc = stream.alloc_zeros::<T>(nchw.len())?;
    k.nchw_to_nhwc(
        stream,
        &device_nchw.as_view(),
        &mut device_nhwc.as_view_mut(),
        map,
    )?;
    let nhwc = T::down(&stream.clone_dtoh(&device_nhwc)?);
    passes(
        &kernel::<T>("elementwise_nchw_to_nhwc"),
        "2 x 3 x 5 x 7",
        &T::compare(&nhwc, &nchw_to_nhwc(&nchw, 3, 5, 7)),
    );
    let mut device_back = stream.alloc_zeros::<T>(nchw.len())?;
    k.nhwc_to_nchw(
        stream,
        &device_nhwc.as_view(),
        &mut device_back.as_view_mut(),
        map,
    )?;
    let back = T::down(&stream.clone_dtoh(&device_back)?);
    passes(
        &kernel::<T>("elementwise_nhwc_to_nchw"),
        "2 x 3 x 5 x 7",
        &T::compare(&back, &nhwc_to_nchw(&nhwc, 3, 5, 7)),
    );

    for (batch, h, w, c, kernel_hw, stride, pad, dilation) in [
        (2, 9, 7, 4, (3, 3), (2, 2), (1, 1), (1, 1)),
        (1, 10, 10, 3, (3, 3), (1, 1), (2, 2), (2, 2)),
        (1, 7, 9, 1, (2, 4), (3, 2), (0, 1), (1, 3)),
    ] {
        let shape = Im2colShape {
            batch,
            h,
            w,
            c,
            kernel: kernel_hw,
            stride,
            pad,
            dilation,
        };
        let image = hosts::<T>(&values(shape.input_len().unwrap_or(0), 31, -1.0, 1.0));
        let device_image = stream.clone_htod(&T::up(&image))?;
        let mut device_columns = stream.alloc_zeros::<T>(shape.output_len().unwrap_or(0))?;
        k.im2col(
            stream,
            &device_image.as_view(),
            &mut device_columns.as_view_mut(),
            &shape,
        )?;
        let columns = T::down(&stream.clone_dtoh(&device_columns)?);
        let want = im2col(&image, &shape, T::host(0.0));
        passes(
            &kernel::<T>("elementwise_im2col"),
            &format!("{shape:?}"),
            &T::compare(&columns, &want),
        );
    }
    Ok(())
}

fn both<T: Host>(runtime: &Rt) -> Result<(), Error> {
    let k = Elementwise::load(runtime)?;
    activations::<T>(runtime, &k)?;
    epilogues::<T>(runtime, &k)?;
    layout_and_im2col::<T>(runtime, &k)
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_elementwise_kernels_agree_with_the_oracle_in_both_precisions() -> Result<(), Error> {
    let runtime = open()?;
    both::<u16>(&runtime)?;
    both::<f32>(&runtime)
}

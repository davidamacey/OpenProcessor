//! The time of the dense convolution kernel (`conv_nhwc_f32`) alone on the layer shapes of the
//! YOLO26 s segmentation network at 640 x 640 and of the PP-OCRv6 detector at 640 x 640, a batch of 8
//! (the shapes are the dense convolutions of the lowered programs, with how many times each occurs):
//! the median of 50 samples after a warm-up, each sample the CUDA events around 4 launches (one launch for a kernel over a millisecond), one
//! line per shape and the sum over the network (shape time times its count).
//!
//! A measurement, not a check: a plain `main` (`harness = false`,
//! <https://doc.rust-lang.org/cargo/reference/cargo-targets.html#the-harness-field>) that prints times and
//! asserts nothing; it needs `CUDAKIT_REQUIRE_GPU=1`, as every device program. Run a before and an after build
//! of the kernel back to back, several times, on a card nothing else uses:
//! `CUDAKIT_REQUIRE_GPU=1 cargo bench -p gpu_nn --features kernels --bench conv_speed`

use std::sync::Arc;

use cudakit::cudarc::driver::sys::CUevent_flags;
use cudakit::{Error, Options};
use gpu_nn::kernels::conv::{Conv, ConvArgs, Operand};
use gpu_nn::kernels::{NnRuntime, open_runtime};
use gpu_nn::shape::{Activation, ConvShape, Layout};

#[expect(
    dead_code,
    reason = "the bench draws values with `values`; the numerics tests use the rest of the helpers"
)]
#[path = "../tests/common/mod.rs"]
mod common;

use common::values;

/// A device runtime for the kernels; a failure unless `CUDAKIT_REQUIRE_GPU=1`.
fn open() -> Result<Arc<NnRuntime>, Error> {
    gpu_parity::inputs::require_gpu_switch();
    Ok(Arc::new(open_runtime(0, Options::default())?))
}

const BATCH: usize = 8;
const WARM_UP: usize = 5;
const SAMPLES: usize = 50;
/// A sample times this many launches when one launch takes under `LONG_US`, else one: short kernels
/// are timed in a batch so the gap between two launches does not count, long ones need no batch.
const LAUNCHES_PER_SAMPLE: usize = 4;
const LONG_US: f64 = 1000.0;

/// `(h, w, c_in, c_out, k, stride, pad, count)`: one dense convolution of a network and how many times
/// it occurs.
type Layer = (usize, usize, usize, usize, usize, usize, usize, usize);

/// The dense convolutions of the YOLO26 s segmentation network at 640 x 640.
const YOLO26S: &[Layer] = &[
    (160, 160, 128, 128, 3, 1, 1, 1),
    (160, 160, 128, 128, 3, 2, 1, 1),
    (160, 160, 128, 32, 1, 1, 0, 1),
    (160, 160, 16, 32, 3, 1, 1, 1),
    (160, 160, 32, 16, 3, 1, 1, 1),
    (160, 160, 64, 64, 1, 1, 0, 1),
    (160, 160, 96, 128, 1, 1, 0, 1),
    (20, 20, 1024, 512, 1, 1, 0, 1),
    (20, 20, 128, 128, 1, 1, 0, 1),
    (20, 20, 128, 128, 3, 1, 1, 4),
    (20, 20, 128, 256, 3, 1, 1, 1),
    (20, 20, 128, 80, 1, 1, 0, 1),
    (20, 20, 256, 128, 1, 1, 0, 2),
    (20, 20, 256, 128, 3, 1, 1, 1),
    (20, 20, 256, 256, 1, 1, 0, 3),
    (20, 20, 256, 512, 1, 1, 0, 4),
    (20, 20, 32, 32, 1, 1, 0, 1),
    (20, 20, 32, 32, 3, 1, 1, 2),
    (20, 20, 32, 4, 1, 1, 0, 1),
    (20, 20, 512, 128, 1, 1, 0, 1),
    (20, 20, 512, 256, 1, 1, 0, 3),
    (20, 20, 512, 32, 3, 1, 1, 2),
    (20, 20, 512, 512, 1, 1, 0, 3),
    (20, 20, 768, 512, 1, 1, 0, 3),
    (320, 320, 32, 64, 3, 2, 1, 1),
    (40, 40, 128, 128, 1, 1, 0, 4),
    (40, 40, 128, 64, 1, 1, 0, 6),
    (40, 40, 128, 80, 1, 1, 0, 1),
    (40, 40, 256, 128, 1, 1, 0, 1),
    (40, 40, 256, 256, 1, 1, 0, 1),
    (40, 40, 256, 256, 3, 2, 1, 1),
    (40, 40, 256, 32, 3, 1, 1, 2),
    (40, 40, 256, 512, 3, 2, 1, 1),
    (40, 40, 32, 32, 1, 1, 0, 1),
    (40, 40, 32, 32, 3, 1, 1, 2),
    (40, 40, 32, 4, 1, 1, 0, 1),
    (40, 40, 384, 256, 1, 1, 0, 4),
    (40, 40, 64, 64, 3, 1, 1, 12),
    (40, 40, 768, 256, 1, 1, 0, 1),
    (80, 80, 128, 128, 1, 1, 0, 3),
    (80, 80, 128, 128, 3, 1, 1, 2),
    (80, 80, 128, 128, 3, 2, 1, 1),
    (80, 80, 128, 32, 3, 1, 1, 2),
    (80, 80, 128, 80, 1, 1, 0, 1),
    (80, 80, 192, 128, 1, 1, 0, 1),
    (80, 80, 192, 256, 1, 1, 0, 1),
    (80, 80, 256, 128, 1, 1, 0, 1),
    (80, 80, 256, 256, 3, 2, 1, 1),
    (80, 80, 32, 32, 1, 1, 0, 1),
    (80, 80, 32, 32, 3, 1, 1, 6),
    (80, 80, 32, 4, 1, 1, 0, 1),
    (80, 80, 32, 64, 3, 1, 1, 1),
    (80, 80, 512, 128, 1, 1, 0, 2),
    (80, 80, 64, 32, 1, 1, 0, 2),
    (80, 80, 64, 32, 3, 1, 1, 1),
    (80, 80, 64, 64, 1, 1, 0, 1),
];

/// The same for the PP-OCRv6 detector at 640 x 640.
const PPOCR_DET: &[Layer] = &[
    (1, 1, 128, 32, 1, 1, 0, 1),
    (1, 1, 128, 512, 1, 1, 0, 2),
    (1, 1, 224, 896, 1, 1, 0, 1),
    (1, 1, 256, 64, 1, 1, 0, 1),
    (1, 1, 32, 128, 1, 1, 0, 1),
    (1, 1, 512, 128, 1, 1, 0, 2),
    (1, 1, 64, 256, 1, 1, 0, 1),
    (1, 1, 896, 224, 1, 1, 0, 1),
    (160, 160, 128, 256, 1, 1, 0, 1),
    (160, 160, 256, 64, 1, 1, 0, 1),
    (160, 160, 256, 64, 3, 1, 1, 1),
    (160, 160, 32, 32, 3, 1, 1, 1),
    (160, 160, 32, 32, 5, 1, 2, 1),
    (160, 160, 32, 32, 7, 1, 3, 1),
    (160, 160, 32, 64, 1, 1, 0, 1),
    (160, 160, 64, 128, 1, 1, 0, 1),
    (160, 160, 64, 256, 1, 1, 0, 1),
    (160, 160, 64, 32, 1, 1, 0, 1),
    (160, 160, 64, 4, 1, 1, 0, 4),
    (160, 160, 64, 64, 1, 1, 0, 1),
    (160, 160, 64, 64, 3, 2, 1, 1),
    (20, 20, 256, 64, 1, 1, 0, 1),
    (20, 20, 32, 32, 3, 1, 1, 1),
    (20, 20, 32, 32, 5, 1, 2, 1),
    (20, 20, 32, 32, 7, 1, 3, 1),
    (20, 20, 32, 64, 1, 1, 0, 1),
    (20, 20, 64, 32, 1, 1, 0, 1),
    (20, 20, 64, 64, 1, 1, 0, 1),
    (20, 20, 896, 256, 1, 1, 0, 1),
    (320, 320, 128, 64, 3, 2, 1, 1),
    (320, 320, 32, 64, 3, 1, 1, 1),
    (320, 320, 64, 32, 3, 1, 1, 1),
    (40, 40, 256, 64, 1, 1, 0, 1),
    (40, 40, 32, 32, 3, 1, 1, 1),
    (40, 40, 32, 32, 5, 1, 2, 1),
    (40, 40, 32, 32, 7, 1, 3, 1),
    (40, 40, 32, 64, 1, 1, 0, 1),
    (40, 40, 512, 256, 1, 1, 0, 1),
    (40, 40, 64, 32, 1, 1, 0, 1),
    (40, 40, 64, 64, 1, 1, 0, 1),
    (40, 40, 64, 64, 3, 2, 1, 1),
    (640, 640, 3, 64, 3, 2, 1, 1),
    (80, 80, 256, 256, 1, 1, 0, 1),
    (80, 80, 256, 64, 1, 1, 0, 1),
    (80, 80, 32, 32, 3, 1, 1, 1),
    (80, 80, 32, 32, 5, 1, 2, 1),
    (80, 80, 32, 32, 7, 1, 3, 1),
    (80, 80, 32, 64, 1, 1, 0, 1),
    (80, 80, 64, 32, 1, 1, 0, 1),
    (80, 80, 64, 64, 1, 1, 0, 1),
    (80, 80, 64, 64, 3, 2, 1, 1),
];

/// `len` values in `[-bound, bound]` made by repeating a short random run (the kernel's time does not
/// depend on the values, and drawing 100 million of them one by one is slow in a test build).
fn tiled(len: usize, seed: u32, bound: f32) -> Vec<f32> {
    let run = values(1 << 16, seed, -bound, bound);
    run.iter().copied().cycle().take(len).collect()
}

fn median_us(
    runtime: &gpu_nn::kernels::NnRuntime,
    kernel: &Conv,
    (h, w, c_in, c_out, k, stride, pad): (usize, usize, usize, usize, usize, usize, usize),
) -> Result<f64, Error> {
    let stream = runtime.stream();
    let shape = ConvShape {
        batch: BATCH,
        h,
        w,
        c_in,
        c_out,
        k,
        stride,
        pad,
    };
    let wc = c_in.next_multiple_of(8);
    let (oh, ow) = shape.out_size().expect("a valid shape");
    let (src_layout, out_layout) = (Layout::dense(h, w, c_in), Layout::dense(oh, ow, c_out));
    let src = stream.clone_htod(&tiled(BATCH * h * w * c_in, 1, 1.0))?;
    let weight = stream.clone_htod(&tiled(c_out * k * k * wc, 2, 0.1))?;
    let bias = stream.clone_htod(&values(c_out, 3, -0.1, 0.1))?;
    let mut out = stream.alloc_zeros::<f32>(BATCH * oh * ow * c_out)?;
    let mut launch = || {
        kernel.conv(
            stream,
            &ConvArgs {
                shape,
                src: Operand {
                    data: &src.as_view(),
                    layout: src_layout,
                },
                weight: &weight.as_view(),
                wc,
                bias: &bias.as_view(),
                act: Activation::Silu,
                residual: None,
            },
            &mut out.as_view_mut(),
            out_layout,
        )
    };
    for _ in 0..WARM_UP {
        launch()?;
    }
    stream.synchronize()?;
    let timed = |launches: usize, launch: &mut dyn FnMut() -> Result<(), Error>| {
        let start = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        for _ in 0..launches {
            launch()?;
        }
        let end = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        Ok::<f64, Error>(f64::from(start.elapsed_ms(&end)?) * 1000.0 / launches as f64)
    };
    let per_sample = if timed(1, &mut launch)? > LONG_US {
        1
    } else {
        LAUNCHES_PER_SAMPLE
    };
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        samples.push(timed(per_sample, &mut launch)?);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[SAMPLES / 2])
}

fn main() -> Result<(), Error> {
    let runtime = open()?;
    let kernel = Conv::load(&runtime)?;
    for (name, layers) in [("yolo26s_seg", YOLO26S), ("ppocr_det", PPOCR_DET)] {
        let mut total = 0.0;
        for &(h, w, c_in, c_out, k, stride, pad, count) in layers {
            let us = median_us(&runtime, &kernel, (h, w, c_in, c_out, k, stride, pad))?;
            println!("CONVTIME {name} {h}x{w} {c_in}->{c_out} k{k} s{stride} x{count}: {us:.1} us");
            total += us * count as f64;
        }
        println!("CONVTOTAL {name}: {total:.1} us");
    }
    Ok(())
}

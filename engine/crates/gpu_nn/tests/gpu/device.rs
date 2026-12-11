//! Opening the device and moving tensors of either precision.

use std::sync::{Arc, Mutex, PoisonError};

use cudakit::cudarc::driver::{CudaStream, ValidAsZeroBits};
use cudakit::{Error, Options};
use gpu_nn::kernels::launch::Element;
use gpu_nn::kernels::{NnRuntime, open_runtime};
use gpu_nn::reference::storage::Storage;
use gpu_parity::Agreement;
use half::f16;

use crate::common::{cmp16, cmp32, round16, round32};
use crate::scaled::cmp16_scaled;

/// Runtimes of the tests that ran, kept to the end of the process: the engine keeps its runtimes for
/// its life too, because dropping one that prepared cuBLAS handles waits for the context and
/// invalidates a capture running on any other thread (`gpu_ctx_gate`). Tests run in parallel, and
/// several of them capture.
static KEPT: Mutex<Vec<Arc<NnRuntime>>> = Mutex::new(Vec::new());

/// A device runtime of its own (its stream is the test's), or `None` (with a note) unless
/// `CUDAKIT_REQUIRE_GPU=1`. It is never dropped.
pub fn open() -> Result<Option<Arc<NnRuntime>>, Error> {
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|value| value != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return Ok(None);
    }
    let runtime = Arc::new(open_runtime(0, Options::default())?);
    KEPT.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Arc::clone(&runtime));
    Ok(Some(runtime))
}

/// A device element type and the host type that stands for it.
pub trait Host: Element + ValidAsZeroBits + Default {
    /// The host value: `f16` for FP16 bits, `f32`.
    type H: Storage + std::fmt::Debug;
    /// The kernels' entry-point suffix.
    const SUFFIX: &'static str;
    /// Host values as the device's elements.
    fn up(host: &[Self::H]) -> Vec<Self>;
    /// The device's elements as host values.
    fn down(device: &[Self]) -> Vec<Self::H>;
    /// A host value of an `f32`, rounded once.
    fn host(value: f32) -> Self::H;
    /// The oracle's values rounded once to the host type.
    fn round(oracle: impl Iterator<Item = f64>) -> Vec<Self::H>;
    /// The agreement of two host tensors.
    fn compare(got: &[Self::H], want: &[Self::H]) -> Agreement;
    /// The agreement judged with the per-element error scale (FP32 has no scaled figure).
    fn compare_scaled(got: &[Self::H], want: &[Self::H], scale: &[f64]) -> Agreement;
}

impl Host for u16 {
    type H = f16;
    const SUFFIX: &'static str = "f16";

    fn up(host: &[f16]) -> Vec<Self> {
        host.iter().map(|v| v.to_bits()).collect()
    }

    fn down(device: &[Self]) -> Vec<f16> {
        device.iter().map(|v| f16::from_bits(*v)).collect()
    }

    fn host(value: f32) -> f16 {
        f16::from_f32(value)
    }

    fn round(oracle: impl Iterator<Item = f64>) -> Vec<f16> {
        round16(oracle)
    }

    fn compare(got: &[f16], want: &[f16]) -> Agreement {
        cmp16(got, want)
    }

    fn compare_scaled(got: &[f16], want: &[f16], scale: &[f64]) -> Agreement {
        cmp16_scaled(got, want, scale)
    }
}

impl Host for f32 {
    type H = Self;
    const SUFFIX: &'static str = "f32";

    fn up(host: &[Self]) -> Vec<Self> {
        host.to_vec()
    }

    fn down(device: &[Self]) -> Vec<Self> {
        device.to_vec()
    }

    fn host(value: f32) -> Self {
        value
    }

    fn round(oracle: impl Iterator<Item = f64>) -> Vec<Self> {
        round32(oracle)
    }

    fn compare(got: &[Self], want: &[Self]) -> Agreement {
        cmp32(got, want)
    }

    fn compare_scaled(got: &[Self], want: &[Self], _scale: &[f64]) -> Agreement {
        cmp32(got, want)
    }
}

/// The values of `input` as this device type's host values.
pub fn hosts<T: Host>(input: &[f32]) -> Vec<T::H> {
    input.iter().map(|v| T::host(*v)).collect()
}

/// The host values as `f64`.
pub fn widened<T: Host>(values: &[T::H]) -> Vec<f64> {
    values.iter().map(|v| f64::from(v.load())).collect()
}

/// Uploads `values`, runs `run` over the device copy and returns what it holds afterwards.
pub fn in_place<T: Host>(
    stream: &Arc<CudaStream>,
    values: &[T::H],
    run: impl FnOnce(&mut cudakit::cudarc::driver::CudaViewMut<'_, T>) -> Result<(), Error>,
) -> Result<Vec<T::H>, Error> {
    let mut device = stream.clone_htod(&T::up(values))?;
    run(&mut device.as_view_mut())?;
    Ok(T::down(&stream.clone_dtoh(&device)?))
}

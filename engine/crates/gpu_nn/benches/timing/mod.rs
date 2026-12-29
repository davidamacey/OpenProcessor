//! What the device benches share: opening the card and the median time of a launch.

use std::sync::Arc;

use cudakit::cudarc::driver::CudaStream;
use cudakit::cudarc::driver::sys::CUevent_flags;
use cudakit::{Error, Options};
use gpu_nn::kernels::{NnRuntime, open_runtime};

const WARM_UP: usize = 10;
const SAMPLES: usize = 50;
const LAUNCHES_PER_SAMPLE: usize = 8;

/// A device runtime for the kernels; a failure unless `CUDAKIT_REQUIRE_GPU=1`.
pub fn open() -> Result<Arc<NnRuntime>, Error> {
    gpu_parity::inputs::require_gpu_switch();
    Ok(Arc::new(open_runtime(0, Options::default())?))
}

/// The median of 50 samples after a warm-up, in microseconds per launch; a sample is the CUDA events
/// around 8 launches.
///
/// # Errors
///
/// The launch's or the driver's.
pub fn median_us(
    stream: &Arc<CudaStream>,
    launch: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<f64, Error> {
    for _ in 0..WARM_UP {
        launch()?;
    }
    stream.synchronize()?;
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        for _ in 0..LAUNCHES_PER_SAMPLE {
            launch()?;
        }
        let end = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        samples.push(f64::from(start.elapsed_ms(&end)?) * 1000.0 / LAUNCHES_PER_SAMPLE as f64);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[SAMPLES / 2])
}

//! [`CapturedSession::time_replay`]: the device time of one graph replay, for `yolors bench`.
//!
//! Two CUDA events recorded on the session's stream around `graph.launch()` only, with the input
//! already on the card (staged by [`CapturedSession::stage`] or a device copy), so the figure is
//! the same quantity as a `TensorRT` arm timed with a CUDA graph and a device input. The upload, the
//! overflow flag and the read-back are not in it; [`CapturedSession::run`] timed on the host
//! clock is the figure that holds them.
//!
//! Docs read: CUDA C++ Programming Guide, "Events" (timing, `cudaEventElapsedTime`: the events
//! must be created with timing enabled, and the end event completed before the read); cudarc
//! (cudakit 0.3.0, cudakit-cudarc 0.19.10) `CudaContext::new_event`, `CudaEvent::record` and
//! `elapsed_ms`, which synchronizes both events.

use cudakit::cudarc::driver::sys::CUevent_flags;
use cudakit::identity::{DriverIdentity, DriverRelease};

use super::{CapturedSession, CudaRunError};

impl CapturedSession {
    /// Replays the graph of `batch` on the input already in the session and returns the device
    /// milliseconds the replay took, between an event recorded just before the launch and one just
    /// after it. Nothing is read back.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a batch the session was not built for; the driver's error for
    /// a failed event, replay or wait.
    pub fn time_replay(&mut self, batch: usize) -> Result<f32, CudaRunError> {
        let (graph, _) = self.entry(batch)?;
        let context = self.runner.runtime().gpu().context();
        let flags = Some(CUevent_flags::CU_EVENT_DEFAULT);
        let (start, end) = (context.new_event(flags)?, context.new_event(flags)?);
        let stream = self.runner.stream();
        start.record(stream)?;
        graph.launch()?;
        end.record(stream)?;
        Ok(start.elapsed_ms(&end)?)
    }
}

impl CapturedSession {
    /// The driver release the timings were taken on, for a bench row: the NVML, sysfs or procfs
    /// version text, else `cuda-api-<level>` from `cuDriverGetVersion`, else `unknown (<why>)`
    /// (cudakit 0.3.0 `identity::DriverIdentity`). Needs a live CUDA context.
    #[must_use]
    pub fn driver_release() -> String {
        match DriverIdentity::read() {
            Ok(DriverIdentity::Release(
                DriverRelease::Nvml(v) | DriverRelease::Sysfs(v) | DriverRelease::Procfs(v),
            )) => v,
            Ok(DriverIdentity::ApiOnly(v)) => format!("cuda-api-{v}"),
            Err(e) => format!("unknown ({e})"),
        }
    }
}

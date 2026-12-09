//! [`CapturedSession::run_from_device`]: the replay of [`CapturedSession::run`] with its input
//! read from device memory another stage wrote (card P2.4), copied device to device on the
//! session's stream before the graph of the batch is launched.

use super::{CapturedSession, CudaRunError};
use crate::net::cuda::{DeviceSource, expect_total};

impl CapturedSession {
    /// Copies `parts` (together `batch` images of the program's input) into the session's input,
    /// replays the graph of `batch` and returns the output rows.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a batch the session was not built for or parts of the wrong
    /// total size; [`CudaRunError::Fp16Overflow`] when an FP16 pass flagged a value FP16 cannot
    /// hold (nothing is returned: the caller reruns the batch in FP32); the driver's error for a
    /// failed copy, replay or read.
    pub fn run_from_device(
        &mut self,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, CudaRunError> {
        let (graph, bound) = self
            .graphs
            .get(batch)
            .map_err(|e| CudaRunError::Operands(e.to_string()))?;
        expect_total(parts, bound.plan().input_bytes)?;
        self.runner.copy_input_from_device(parts, &mut self.input)?;
        graph.launch()?;
        if bound.overflowed(&self.runner)? {
            return Err(CudaRunError::Fp16Overflow);
        }
        bound.read_output(&self.runner)
    }
}

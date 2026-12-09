//! The unit of work of an in-process model: one model call, as the registry's batcher queues it.
//!
//! A call reads its inputs where the writer left them: the region slice `prep.cu` filled is the
//! model's input slot (plan section 6.1, "no gather copy"), so a job carries the slice's device
//! range, not its bytes. That range is valid only while the caller holds the slice, which is why
//! [`crate::models::InProcess`] never lets a call's future end while its job could still read it.

use std::fmt;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use gpu_frame::{DeviceRange, OutputTensor};
use gpu_runtime::{Job, JobError};
use tokio::sync::oneshot;

/// One input tensor of a call: where it is on the card and what it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputSpan {
    /// The input's name in the model's configuration.
    pub name: String,
    /// The KServe datatype (`UINT8`, `FP32`, ...).
    pub datatype: String,
    /// The shape, batch first.
    pub shape: Vec<i64>,
    /// The device address of the first byte.
    pub addr: u64,
    /// The bytes the slice holds.
    pub len: usize,
    /// The same bytes on the host, when the caller has them (a request tensor such as token ids):
    /// a model that reads its input on the host (a text tower) takes them from here instead of
    /// copying the slice back.
    pub host: Option<Bytes>,
}

impl InputSpan {
    /// The input `name` of `datatype` and `shape` that lives in `range`.
    pub fn of(name: &str, datatype: &str, shape: &[i64], range: &dyn DeviceRange) -> Self {
        Self {
            name: name.to_owned(),
            datatype: datatype.to_owned(),
            shape: shape.to_vec(),
            addr: range.device_addr(),
            len: range.byte_len(),
            host: None,
        }
    }

    /// This input with its bytes on the host as well.
    #[must_use]
    pub fn with_host(mut self, host: Option<Bytes>) -> Self {
        self.host = host;
        self
    }

    /// Bytes the shape and datatype call for; `None` for a datatype the engine does not carry or
    /// a shape that overflows.
    pub fn expected_bytes(&self) -> Option<usize> {
        let size = datatype_size(&self.datatype)?;
        self.shape.iter().try_fold(size, |acc, &d| {
            usize::try_from(d).ok().and_then(|d| acc.checked_mul(d))
        })
    }
}

/// Bytes per element of a KServe datatype the engine's models take or give.
pub fn datatype_size(datatype: &str) -> Option<usize> {
    match datatype {
        "BOOL" | "INT8" | "UINT8" => Some(1),
        "INT16" | "UINT16" | "FP16" | "BF16" => Some(2),
        "INT32" | "UINT32" | "FP32" => Some(4),
        "INT64" | "UINT64" | "FP64" => Some(8),
        _ => None,
    }
}

/// The compatibility key of a batch (plan section 6.2, "dynamic dims"): calls batch only when
/// their first input has the same datatype and the same dimensions after the batch dimension.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShapeKey {
    /// The first input's datatype; empty for a call with no input.
    pub datatype: String,
    /// The first input's shape without the batch dimension.
    pub trailing: Vec<i64>,
}

impl ShapeKey {
    /// The key of a call with these inputs.
    pub fn of(inputs: &[InputSpan]) -> Self {
        inputs.first().map_or_else(
            || Self {
                datatype: String::new(),
                trailing: Vec::new(),
            },
            |first| Self {
                datatype: first.datatype.clone(),
                trailing: first.shape.iter().skip(1).copied().collect(),
            },
        )
    }
}

/// Rows of a call: the batch dimension of its first input, one for a call with no input.
pub fn rows(inputs: &[InputSpan]) -> i64 {
    inputs
        .first()
        .and_then(|i| i.shape.first().copied())
        .unwrap_or(1)
}

/// Whether the device is done with the input a writer was filling, so a model may read it
/// (plan section 6.1, "device-to-device hand-off by event"). The writer records an event on its
/// stream; the model waits for it on its own stream rather than the host waiting for the writer.
pub trait Ready: Send + Sync {
    /// Block (the model's runner thread, never an async worker) until the writer's work is done.
    ///
    /// # Errors
    ///
    /// The wait failed: a sticky device error.
    fn wait(&self) -> Result<(), String>;
}

/// A [`Ready`] over a device backend's event: the host-side wait the backend offers. A CUDA
/// family waits on its own stream instead (`cuStreamWaitEvent`) and does not call [`Ready::wait`].
pub struct DeviceEvent<D: gpu_runtime::DeviceBackend> {
    device: Arc<D>,
    event: D::Event,
}

impl<D: gpu_runtime::DeviceBackend> DeviceEvent<D> {
    /// `event`, recorded by a writer on `device`.
    pub fn new(device: Arc<D>, event: D::Event) -> Self {
        Self { device, event }
    }
}

impl<D: gpu_runtime::DeviceBackend> Ready for DeviceEvent<D> {
    fn wait(&self) -> Result<(), String> {
        self.device
            .synchronize(&self.event)
            .map_err(|e| e.to_string())
    }
}

/// Whether a job is over: finished, or dropped without an answer. The call's future waits on it
/// before it lets the caller free the input.
#[derive(Debug, Default)]
pub struct Flight {
    over: Mutex<bool>,
    changed: Condvar,
}

impl Flight {
    /// Whether the job is over.
    pub fn is_over(&self) -> bool {
        *self.over.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait for the job to be over, at most `bound`; whether it is.
    pub fn wait_over(&self, bound: Duration) -> bool {
        let guard = self.over.lock().unwrap_or_else(PoisonError::into_inner);
        let (guard, _) = self
            .changed
            .wait_timeout_while(guard, bound, |over| !*over)
            .unwrap_or_else(PoisonError::into_inner);
        *guard
    }

    fn end(&self) {
        *self.over.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.changed.notify_all();
    }
}

/// Ends its flight when dropped, however the job ends.
struct Settle(Arc<Flight>);

impl Drop for Settle {
    fn drop(&mut self) {
        self.0.end();
    }
}

/// What a model answers one call with.
pub type Outputs = Vec<OutputTensor>;

/// One model call in the registry's queue.
pub struct InferJob {
    /// Identifies the job among its model's queued ones, for cancelling it.
    pub id: u64,
    /// The input tensors, in the model's input order.
    pub inputs: Vec<InputSpan>,
    /// The outputs to give, in this order.
    pub outputs: Vec<String>,
    /// The writer of the inputs, when it is still working: the model waits for it before reading.
    pub ready: Option<Arc<dyn Ready>>,
    reply: oneshot::Sender<Result<Outputs, JobError>>,
    _settle: Settle,
}

impl fmt::Debug for InferJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InferJob")
            .field("id", &self.id)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .finish_non_exhaustive()
    }
}

impl InferJob {
    /// A job and what its caller keeps: the answer's receiver and the flight to wait on.
    pub fn new(
        id: u64,
        inputs: Vec<InputSpan>,
        outputs: Vec<String>,
        ready: Option<Arc<dyn Ready>>,
    ) -> (
        Self,
        oneshot::Receiver<Result<Outputs, JobError>>,
        Arc<Flight>,
    ) {
        let (reply, answer) = oneshot::channel();
        let flight = Arc::new(Flight::default());
        let job = Self {
            id,
            inputs,
            outputs,
            ready,
            reply,
            _settle: Settle(Arc::clone(&flight)),
        };
        (job, answer, flight)
    }

    /// Wait until the inputs' writer is done; a job with no writer pending is ready at once.
    ///
    /// # Errors
    ///
    /// The writer's wait failed.
    pub fn wait_ready(&self) -> Result<(), String> {
        self.ready.as_ref().map_or(Ok(()), |ready| ready.wait())
    }
}

impl Job for InferJob {
    type Output = Outputs;

    fn finish(self, result: Result<Outputs, JobError>) {
        // the caller may have given up: nobody to tell
        let _ = self.reply.send(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Range(u64, usize);

    impl DeviceRange for Range {
        fn device_addr(&self) -> u64 {
            self.0
        }
        fn byte_len(&self) -> usize {
            self.1
        }
    }

    fn span(shape: &[i64], datatype: &str, bytes: usize) -> InputSpan {
        InputSpan::of("images", datatype, shape, &Range(0x1000, bytes))
    }

    #[test]
    fn an_input_is_the_slice_it_was_written_in_not_a_copy() {
        let s = span(&[2, 3, 4, 4], "UINT8", 96);
        assert_eq!((s.addr, s.len), (0x1000, 96));
        assert_eq!(s.expected_bytes(), Some(96));
        assert_eq!(span(&[2, 3], "FP32", 24).expected_bytes(), Some(24));
        assert_eq!(
            span(&[2, -3], "FP32", 0).expected_bytes(),
            None,
            "a negative dim"
        );
        assert_eq!(
            span(&[2], "STRING", 0).expected_bytes(),
            None,
            "a datatype not carried"
        );
        assert_eq!(
            span(&[i64::MAX, 8], "FP64", 0).expected_bytes(),
            None,
            "an overflow is not a size"
        );
    }

    #[test]
    fn calls_batch_only_among_equal_trailing_shapes() {
        let a = ShapeKey::of(&[span(&[1, 3, 640, 640], "UINT8", 0)]);
        let b = ShapeKey::of(&[span(&[5, 3, 640, 640], "UINT8", 0)]);
        let c = ShapeKey::of(&[span(&[1, 3, 320, 320], "UINT8", 0)]);
        let d = ShapeKey::of(&[span(&[1, 3, 640, 640], "FP16", 0)]);
        assert_eq!(a, b, "the batch dimension is not part of the key");
        assert_ne!(a, c);
        assert_ne!(a, d);
        assert_eq!(rows(&[span(&[5, 3, 640, 640], "UINT8", 0)]), 5);
        assert_eq!(rows(&[]), 1);
    }

    #[test]
    fn a_flight_is_over_when_the_job_finishes_or_is_dropped() {
        let (job, mut answer, flight) = InferJob::new(1, vec![], vec![], None);
        assert!(!flight.is_over());
        assert!(!flight.wait_over(Duration::from_millis(5)), "bounded wait");
        job.finish(Ok(vec![]));
        assert!(flight.is_over());
        assert!(answer.try_recv().expect("answered").is_ok());
        let (job, _answer, flight) = InferJob::new(2, vec![], vec![], None);
        drop(job);
        assert!(
            flight.wait_over(Duration::from_millis(5)),
            "dropped is over too"
        );
    }

    #[test]
    fn a_job_with_no_writer_pending_is_ready() {
        struct Failing;
        impl Ready for Failing {
            fn wait(&self) -> Result<(), String> {
                Err("sticky".into())
            }
        }
        let (job, _a, _f) = InferJob::new(1, vec![], vec![], None);
        assert_eq!(job.wait_ready(), Ok(()));
        let (job, _a, _f) = InferJob::new(2, vec![], vec![], Some(Arc::new(Failing)));
        assert_eq!(job.wait_ready(), Err("sticky".into()));
    }
}

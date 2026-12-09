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
use gpu_frame::{DeviceRange, Gate, OutputTensor};
use gpu_nn::net::cuda::{Completion, Consumed, ReadyEvent};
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

/// What the stage that wrote a call's input slot hands the model that reads it (plan section 6.1,
/// "device-to-device hand-off by event"): the event it recorded on its stream after the writes, for
/// the model's stream to wait on, and the place the model leaves the event of its read in. Nothing
/// here waits on the host: the model orders its stream after the writer's, and the writer gates the
/// slot's reuse on the model's read ([`Self::slot_gate`]).
pub struct Handoff {
    event: ReadyEvent,
    consumed: Arc<Consumed>,
    // keeps what the raw handle names alive for as long as the model call can use it
    keep: Arc<dyn EventHandle>,
}

/// A device event whose raw handle another stage's stream can wait on.
pub trait EventHandle: Send + Sync + 'static {
    /// The `CUevent` handle, valid while this value lives.
    fn raw_handle(&self) -> usize;

    /// Block the calling thread until the event completes: for a consumer that cannot wait on the
    /// device (the model server in another process). Never call it on an async worker.
    ///
    /// # Errors
    ///
    /// The wait failed: a sticky device error.
    fn wait_host(&self) -> Result<(), String>;
}

impl Handoff {
    /// The hand-off of `event`, which this value keeps alive: the handle a model's stream waits on
    /// therefore outlives the model call that carries it.
    #[expect(
        unsafe_code,
        reason = "ReadyEvent::from_raw takes a raw CUevent; the Arc this value holds keeps it live"
    )]
    pub fn of<E: EventHandle>(event: Arc<E>) -> Arc<Self> {
        // SAFETY: `event` is a live event of the engine's context and is held by the hand-off
        // for as long as a model call can use the handle.
        let ready = unsafe { ReadyEvent::from_raw(event.raw_handle()) };
        Arc::new(Self {
            event: ready,
            consumed: Consumed::new(),
            keep: event,
        })
    }

    /// Block until the writer's work is done, for a model that runs in another process. The
    /// in-process models never call it: their streams wait on the device.
    ///
    /// # Errors
    ///
    /// The wait failed.
    pub fn wait_host(&self) -> Result<(), String> {
        self.keep.wait_host()
    }

    /// The writer's event.
    pub fn event(&self) -> ReadyEvent {
        self.event
    }

    /// Where the model leaves the event of its read.
    pub fn consumed(&self) -> &Arc<Consumed> {
        &self.consumed
    }

    /// The gate to release the slot behind, once the call ended: the model's read of it, when it
    /// queued one. `None` when it never did (the call failed first), so nothing reads the slot.
    pub fn slot_gate(&self) -> Option<Arc<dyn Gate>> {
        self.consumed
            .completion()
            .map(|read| Arc::new(ReadGate(read)) as Arc<dyn Gate>)
    }
}

/// A model's read of a slot as the gate of the slot.
struct ReadGate(Arc<dyn Completion>);

impl Gate for ReadGate {
    fn is_complete(&self) -> bool {
        self.0.is_complete()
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
    /// The writer's hand-off, when the writer's kernels may still be running: the model's stream
    /// waits for its event on the device before it reads.
    pub ready: Option<Arc<Handoff>>,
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
        ready: Option<Arc<Handoff>>,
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

    struct Fake(usize);

    impl EventHandle for Fake {
        fn raw_handle(&self) -> usize {
            self.0
        }

        fn wait_host(&self) -> Result<(), String> {
            Ok(())
        }
    }

    struct Done(std::sync::atomic::AtomicBool);

    impl Completion for Done {
        fn is_complete(&self) -> bool {
            self.0.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[test]
    fn a_slot_is_gated_on_the_models_read_only_once_the_model_queued_one() {
        let handoff = Handoff::of(Arc::new(Fake(0x40)));
        assert_eq!(handoff.event().raw(), 0x40);
        assert!(
            handoff.slot_gate().is_none(),
            "nothing read the slot: it is free to go"
        );
        let read = Arc::new(Done(std::sync::atomic::AtomicBool::new(false)));
        handoff.consumed().queued(read.clone());
        let gate = handoff.slot_gate().expect("a read is queued");
        assert!(!gate.is_complete(), "the read has not finished");
        read.0.store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(gate.is_complete());
    }
}

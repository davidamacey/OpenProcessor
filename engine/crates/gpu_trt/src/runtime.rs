//! The TensorRT runtime of one model, and the logger, error recorder and allocator it calls back.
//!
//! "How TensorRT Works" (TensorRT 11.5 documentation), Error Handling and Logging: the logger "must
//! span any use of that interface" and be thread safe; `ILogger` (`NvInferRuntime.h`, 11.5): the logger
//! of a runtime "is used for all objects created through that interface" and "must be valid until all
//! objects created are released", and TensorRT keeps the first logger it is given, so one logger serves
//! the process (the library's); the error recorder of an object "is also passed
//! to any objects it creates" (the runtime's reaches every engine and context made from it). The
//! [`CallbackState`] is boxed in the runtime and dropped only after `IRuntime` is destroyed, which is
//! after its last engine (each engine holds the runtime).
//!
//! **Failing closed.** A call fails when TensorRT answers failure *or* when the error recorder
//! received an error on the calling thread during the call ("a TensorRT API can return correct
//! results, but still register errors with the Error Recorder", `IErrorRecorder::getNbErrors`).
//! Errors are kept per thread, so two threads calling into one runtime's objects never take each
//! other's errors; errors from TensorRT's worker threads are logged, never attributed.

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, ThreadId};

use crate::TrtApi;
use crate::allocator::Allocator;
use crate::errors::{ErrorCode, Recorded, RecordedError, TrtError};
use crate::ffi::{Callbacks, RawRuntime, Shim};

/// `ILogger::Severity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// `kINTERNAL_ERROR`.
    InternalError,
    /// `kERROR`.
    Error,
    /// `kWARNING`.
    Warning,
    /// `kINFO`.
    Info,
    /// `kVERBOSE`, and any value TensorRT 11.5 does not define.
    Verbose,
}

impl Severity {
    /// The severity of TensorRT's integer value.
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::InternalError,
            1 => Self::Error,
            2 => Self::Warning,
            3 => Self::Info,
            _ => Self::Verbose,
        }
    }
}

type Sink = dyn Fn(Severity, &str) + Send + Sync;

/// Where TensorRT's messages go (`ILogger`); called from any thread.
#[derive(Clone)]
pub struct Logger {
    sink: Arc<Sink>,
}

impl fmt::Debug for Logger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Logger").finish_non_exhaustive()
    }
}

impl Logger {
    /// Messages to `sink`.
    pub fn new(sink: impl Fn(Severity, &str) + Send + Sync + 'static) -> Self {
        Self {
            sink: Arc::new(sink),
        }
    }

    /// Messages to `tracing`: errors as errors, warnings as warnings, TensorRT's (chatty) info as
    /// debug and verbose as trace. A message names no model: TensorRT sends one logger's messages
    /// for every runtime of the process.
    pub fn tracing() -> Self {
        Self::new(|severity, message| match severity {
            Severity::InternalError | Severity::Error => tracing::error!("TensorRT: {message}"),
            Severity::Warning => tracing::warn!("TensorRT: {message}"),
            Severity::Info => tracing::debug!("TensorRT: {message}"),
            Severity::Verbose => tracing::trace!("TensorRT: {message}"),
        })
    }

    pub(crate) fn log(&self, severity: Severity, message: &str) {
        (self.sink)(severity, message);
    }
}

/// The most errors kept across threads; older ones are dropped first.
const ERROR_CAPACITY: usize = 64;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // Each update is one push, retain or drain, so a panic elsewhere leaves no half-written state.
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What TensorRT calls back: the logger, the error record and the allocator. Shared with C++ by
/// pointer (`ffi::Callbacks`), so it is boxed and never moves.
pub struct CallbackState {
    logger: Logger,
    allocator: Allocator,
    errors: Mutex<Vec<(ThreadId, RecordedError)>>,
}

impl CallbackState {
    /// `IErrorRecorder::reportError`: kept for the calling thread, logged, and never fatal by itself
    /// (TensorRT decides; the call then fails here).
    pub(crate) fn report(&self, code: i32, description: &str) -> bool {
        let error = RecordedError {
            code: ErrorCode::from_raw(code),
            description: description.to_owned(),
        };
        let message = format!("{}: recorded {error}", self.allocator.model());
        {
            let mut errors = lock(&self.errors);
            if errors.len() == ERROR_CAPACITY {
                errors.remove(0);
            }
            errors.push((thread::current().id(), error));
        }
        // Kept before it is logged: a panicking logger cannot lose the error.
        self.logger.log(Severity::Error, &message);
        false
    }

    pub(crate) fn allocate(&self, size: u64, alignment: u64, _flags: u32) -> u64 {
        self.allocator.allocate(size, alignment)
    }

    pub(crate) fn deallocate(&self, address: u64) -> bool {
        self.allocator.deallocate(address)
    }

    pub(crate) fn allocation_panicked(&self) {
        self.allocator.note_panic();
    }

    /// Clears what an earlier call on this thread left, before a call.
    fn begin(&self) {
        let me = thread::current().id();
        lock(&self.errors).retain(|(id, _)| *id != me);
        self.allocator.clear_refusal();
    }

    /// The errors recorded on this thread since [`Self::begin`].
    fn take(&self) -> Vec<RecordedError> {
        let me = thread::current().id();
        let mut errors = lock(&self.errors);
        let (mine, rest): (Vec<_>, Vec<_>) = errors.drain(..).partition(|(id, _)| *id == me);
        *errors = rest;
        mine.into_iter().map(|(_, e)| e).collect()
    }
}

/// The runtime and what must outlive it. `Drop` destroys `IRuntime` before the fields drop, so the
/// callback state outlives it.
pub(crate) struct RuntimeInner {
    pub(crate) shim: Arc<dyn Shim>,
    pub(crate) raw: RawRuntime,
    state: Box<CallbackState>,
}

impl RuntimeInner {
    /// The load's workspace arena is allocated (see [`crate::Engine::workspace_allocated`]).
    pub(crate) fn workspace_allocated(&self) {
        self.state.allocator.workspace_allocated();
    }

    /// Runs one TensorRT call: `None` from `f`, or an error recorded on this thread meanwhile, fails it
    /// with what was recorded (a refused allocation first).
    pub(crate) fn call<T>(
        &self,
        call: &'static str,
        f: impl FnOnce() -> Option<T>,
    ) -> Result<T, TrtError> {
        self.state.begin();
        let answer = f();
        let errors = self.state.take();
        if let Some(source) = self.state.allocator.take_refusal() {
            return Err(TrtError::Allocation { call, source });
        }
        match answer {
            Some(value) if errors.is_empty() => Ok(value),
            _ => Err(TrtError::Call {
                call,
                errors: Recorded(errors),
            }),
        }
    }
}

impl Drop for RuntimeInner {
    fn drop(&mut self) {
        gpu_ctx_gate::context_wide(|| self.shim.runtime_destroy(&self.raw));
    }
}

/// A TensorRT runtime (`IRuntime`) for one model, with its logger, error recorder and weights
/// allocator. Engines deserialized from it keep it alive.
#[derive(Clone)]
pub struct Runtime {
    pub(crate) inner: Arc<RuntimeInner>,
}

impl fmt::Debug for Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runtime")
            .field("model", self.inner.state.allocator.model())
            .finish_non_exhaustive()
    }
}

impl Runtime {
    /// A runtime of `api` (`createInferRuntime_INTERNAL`) whose every device allocation goes through
    /// `allocator` (`IRuntime::setGpuAllocator`), whose errors are recorded per call
    /// (`IRuntime::setErrorRecorder`) and whose messages go to the one logger of `api`: TensorRT
    /// keeps the first logger it is given and warns of every other, so a runtime has none of its own.
    ///
    /// # Errors
    ///
    /// [`TrtError::Call`] when TensorRT creates no runtime.
    pub fn new(api: &impl TrtApi, allocator: Allocator) -> Result<Self, TrtError> {
        let shim = api.shim();
        let state = Box::new(CallbackState {
            logger: shim.logger(),
            allocator,
            errors: Mutex::default(),
        });
        state.begin();
        let raw = gpu_ctx_gate::context_wide(|| shim.runtime_create(&Callbacks::new(&state)));
        let errors = state.take();
        let Some(raw) = raw else {
            let mut errors = errors;
            errors.push(RecordedError {
                code: ErrorCode::Unspecified,
                description: "createInferRuntime_INTERNAL returned no runtime".to_owned(),
            });
            return Err(TrtError::Call {
                call: "createInferRuntime_INTERNAL",
                errors: Recorded(errors),
            });
        };
        // Owned before the errors are checked: a runtime made while an error was recorded is destroyed.
        let inner = RuntimeInner { shim, raw, state };
        if !errors.is_empty() {
            drop(inner);
            return Err(TrtError::Call {
                call: "createInferRuntime_INTERNAL",
                errors: Recorded(errors),
            });
        }
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// The weights allocator (what TensorRT holds now).
    pub fn allocator(&self) -> &Allocator {
        &self.inner.state.allocator
    }
}

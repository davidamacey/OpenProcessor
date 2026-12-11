//! What can go wrong, typed: the library refused at open, a TensorRT call that failed with what its
//! error recorder received, a refused lease, and a call this crate refuses before it reaches TensorRT.

use std::fmt;
use std::path::PathBuf;

use gpu_runtime::{GpuError, LoadError, VramError};

use crate::library::TrtVersion;

/// TensorRT's `nvinfer1::ErrorCode` (TensorRT 11.5 C++ API, `NvInferRuntimeBase.h`), as an
/// `IErrorRecorder` receives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    /// `kSUCCESS`.
    Success,
    /// `kUNSPECIFIED_ERROR`.
    Unspecified,
    /// `kINTERNAL_ERROR`.
    Internal,
    /// `kINVALID_ARGUMENT`.
    InvalidArgument,
    /// `kINVALID_CONFIG`.
    InvalidConfig,
    /// `kFAILED_ALLOCATION`.
    FailedAllocation,
    /// `kFAILED_INITIALIZATION`.
    FailedInitialization,
    /// `kFAILED_EXECUTION`.
    FailedExecution,
    /// `kFAILED_COMPUTATION`.
    FailedComputation,
    /// `kINVALID_STATE`.
    InvalidState,
    /// `kUNSUPPORTED_STATE`.
    UnsupportedState,
    /// A value TensorRT 11.5 does not define; kept so the report is never lost.
    Other(i32),
}

impl ErrorCode {
    /// The code of TensorRT's integer value.
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::Success,
            1 => Self::Unspecified,
            2 => Self::Internal,
            3 => Self::InvalidArgument,
            4 => Self::InvalidConfig,
            5 => Self::FailedAllocation,
            6 => Self::FailedInitialization,
            7 => Self::FailedExecution,
            8 => Self::FailedComputation,
            9 => Self::InvalidState,
            10 => Self::UnsupportedState,
            other => Self::Other(other),
        }
    }

    /// TensorRT's integer value.
    #[must_use]
    pub const fn raw(self) -> i32 {
        match self {
            Self::Success => 0,
            Self::Unspecified => 1,
            Self::Internal => 2,
            Self::InvalidArgument => 3,
            Self::InvalidConfig => 4,
            Self::FailedAllocation => 5,
            Self::FailedInitialization => 6,
            Self::FailedExecution => 7,
            Self::FailedComputation => 8,
            Self::InvalidState => 9,
            Self::UnsupportedState => 10,
            Self::Other(raw) => raw,
        }
    }
}

/// One error TensorRT reported through the error recorder during a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedError {
    /// The code.
    pub code: ErrorCode,
    /// TensorRT's text (`"<EnumAsStr> - <Description>"`), or what this crate observed.
    pub description: String,
}

impl fmt::Display for RecordedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} ({}): {}",
            self.code,
            self.code.raw(),
            self.description
        )
    }
}

/// The errors of a failed call, joined for a message.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Recorded(pub Vec<RecordedError>);

impl fmt::Display for Recorded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("no error was recorded");
        }
        for (i, e) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str("; ")?;
            }
            write!(f, "{e}")?;
        }
        Ok(())
    }
}

/// Why the weights allocator refused an allocation TensorRT asked for.
#[derive(Debug, thiserror::Error)]
pub enum AllocError {
    /// The governor refused the lease.
    #[error(transparent)]
    Vram(#[from] VramError),
    /// The device memory behind the lease could not be allocated.
    #[error("device allocation of {bytes} bytes failed: {source}")]
    Device {
        /// Bytes asked for.
        bytes: u64,
        /// What the device said.
        source: GpuError,
    },
    /// TensorRT asked for an alignment that is not zero or a power of two up to
    /// [`crate::MAX_ALIGNMENT`].
    #[error(
        "alignment {alignment} is not zero or a power of two up to {}",
        crate::MAX_ALIGNMENT
    )]
    Alignment {
        /// The alignment asked for.
        alignment: u64,
    },
    /// The device memory came back at address 0.
    #[error("device memory came back at a null address")]
    Null,
    /// The device memory callback panicked; the panic was caught at the FFI boundary.
    #[error("the device memory callback panicked")]
    Panicked,
}

/// Every failure of this crate.
#[derive(Debug, thiserror::Error)]
pub enum TrtError {
    /// `libnvinfer.so.11` could not be loaded from the directory.
    #[error("cannot load TensorRT from {}: {reason}", path.display())]
    LibraryMissing {
        /// The file tried.
        path: PathBuf,
        /// The loader's message.
        reason: String,
    },
    /// The library lacks an entry point this crate needs.
    #[error("{} has no symbol `{symbol}`: {reason}", path.display())]
    MissingSymbol {
        /// The library.
        path: PathBuf,
        /// The entry point.
        symbol: &'static str,
        /// The loader's message.
        reason: String,
    },
    /// The library's major or minor version is not the vendored headers'.
    #[error(
        "{} is TensorRT {library}, but the shim is built against TensorRT {vendored}; \
         only {vendored_major}.{vendored_minor} is accepted",
        path.display(),
        vendored_major = vendored.major,
        vendored_minor = vendored.minor
    )]
    VersionMismatch {
        /// The library.
        path: PathBuf,
        /// What the library reports.
        library: TrtVersion,
        /// What the vendored `NvInferVersion.h` says.
        vendored: TrtVersion,
    },
    /// A TensorRT call failed, or succeeded while its error recorder received an error.
    #[error("TensorRT {call} failed: {errors}")]
    Call {
        /// The TensorRT call.
        call: &'static str,
        /// What the error recorder received during the call.
        errors: Recorded,
    },
    /// An allocation TensorRT asked for during the call was refused.
    #[error("TensorRT {call} failed: {source}")]
    Allocation {
        /// The TensorRT call.
        call: &'static str,
        /// Why the allocator refused.
        source: AllocError,
    },
    /// A call this crate refuses before it reaches TensorRT.
    #[error("{call} refused: {reason}")]
    Refused {
        /// The call refused.
        call: &'static str,
        /// Why.
        reason: String,
    },
}

impl TrtError {
    pub(crate) fn refused(call: &'static str, reason: impl Into<String>) -> Self {
        Self::Refused {
            call,
            reason: reason.into(),
        }
    }
}

/// A refused lease is the governor's out-of-budget refusal ([`LoadError::Vram`]); everything else
/// fails the load with the error's text.
impl From<TrtError> for LoadError {
    fn from(error: TrtError) -> Self {
        match error {
            TrtError::Allocation {
                source: AllocError::Vram(vram),
                ..
            } => Self::Vram(vram),
            other => Self::Failed(other.to_string()),
        }
    }
}

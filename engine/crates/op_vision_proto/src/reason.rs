//! The words of `google.rpc.ErrorInfo.reason`, the status code each sits on and whether a retry
//! can help
//! (AIP-193; `docs/design/v080_rust/37_shared_service_phase0_cards.md`, section C). The proto lists the same
//! words for a caller that has only that file; a test holds the two lists together. One
//! `(domain, reason)` pair means one thing for ever. A new reason is an addition, so a client
//! treats an unknown one by its status code alone.

use std::fmt;
use std::str::FromStr;

use tonic::Code;

/// `ErrorInfo.domain` of every refusal the engine makes.
pub const ERROR_DOMAIN: &str = "vision.openprocessor";

/// A word that is not of the list it was parsed as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownWord(pub String);

impl fmt::Display for UnknownWord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown word `{}`", self.0)
    }
}

impl std::error::Error for UnknownWord {}

/// Why the engine refused a call, an item of a batch or a task of an `Analyze`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reason {
    /// No secret, a wrong one or an unknown client.
    CredentialsRefused,
    /// A queue class above the client's.
    QueueClassNotAllowed,
    /// A file key whose mount is not the client's.
    MountNotAllowed,
    /// A repository call by a client that is not an operator.
    OperatorOnly,
    /// A field breaks a rule of the request.
    RequestMalformed,
    /// A queue class word that does not exist.
    QueueClassUnknown,
    /// A class name the model does not have.
    ClassNameUnknown,
    /// The bytes are no image the decoder can read.
    ImageCorrupt,
    /// An image format the engine does not decode.
    ImageFormatUnsupported,
    /// An image above the limit.
    ImageTooLarge,
    /// A clip above the limit.
    ClipTooLarge,
    /// Chunks out of order, too large, or not adding up.
    ClipSequence,
    /// The clip's SHA-256 is not the one announced.
    ClipChecksum,
    /// The file is no video the engine can open, or it stops decoding.
    VideoUnreadable,
    /// A video codec the engine does not decode.
    VideoCodec,
    /// A model name the engine does not know.
    ModelUnknown,
    /// A vector space the engine does not know.
    SpaceUnknown,
    /// A file key with no file.
    SourceMissing,
    /// The task's model is switched off.
    TaskDisabled,
    /// The task's model is not installed.
    ModelNotInstalled,
    /// The file is not the one the key claims.
    SourceChanged,
    /// The file cannot be read where it lies.
    SourceUnreadable,
    /// The engine's queue is full.
    QueueFull,
    /// The client is at its own limit of calls in flight.
    ClientInFlightLimit,
    /// The card has no memory for the work now.
    MemoryBudget,
    /// A message above the limit.
    MessageTooLarge,
    /// The engine is starting.
    EngineNotReady,
    /// The engine is stopping.
    EngineDraining,
    /// The engine is recovering from a device fault.
    EngineRestarting,
    /// An on-demand model is still loading.
    ModelLoading,
    /// The call ran out of time, by the engine's own clock.
    Deadline,
    /// The method is in the contract and this engine has not built it.
    TaskNotBuilt,
    /// A model call failed.
    ModelError,
    /// A defect of the engine.
    EngineFault,
    /// Only inside an answer: the task this one feeds from failed.
    DependencyFailed,
    /// A box in a prompt, for a model that takes none.
    PromptNotSupported,
}

impl Reason {
    /// Every reason.
    pub const ALL: [Self; 36] = [
        Self::CredentialsRefused,
        Self::QueueClassNotAllowed,
        Self::MountNotAllowed,
        Self::OperatorOnly,
        Self::RequestMalformed,
        Self::QueueClassUnknown,
        Self::ClassNameUnknown,
        Self::ImageCorrupt,
        Self::ImageFormatUnsupported,
        Self::ImageTooLarge,
        Self::ClipTooLarge,
        Self::ClipSequence,
        Self::ClipChecksum,
        Self::VideoUnreadable,
        Self::VideoCodec,
        Self::ModelUnknown,
        Self::SpaceUnknown,
        Self::SourceMissing,
        Self::TaskDisabled,
        Self::ModelNotInstalled,
        Self::SourceChanged,
        Self::SourceUnreadable,
        Self::QueueFull,
        Self::ClientInFlightLimit,
        Self::MemoryBudget,
        Self::MessageTooLarge,
        Self::EngineNotReady,
        Self::EngineDraining,
        Self::EngineRestarting,
        Self::ModelLoading,
        Self::Deadline,
        Self::TaskNotBuilt,
        Self::ModelError,
        Self::EngineFault,
        Self::DependencyFailed,
        Self::PromptNotSupported,
    ];

    /// The word on the wire.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CredentialsRefused => "CREDENTIALS_REFUSED",
            Self::QueueClassNotAllowed => "QUEUE_CLASS_NOT_ALLOWED",
            Self::MountNotAllowed => "MOUNT_NOT_ALLOWED",
            Self::OperatorOnly => "OPERATOR_ONLY",
            Self::RequestMalformed => "REQUEST_MALFORMED",
            Self::QueueClassUnknown => "QUEUE_CLASS_UNKNOWN",
            Self::ClassNameUnknown => "CLASS_NAME_UNKNOWN",
            Self::ImageCorrupt => "IMAGE_CORRUPT",
            Self::ImageFormatUnsupported => "IMAGE_FORMAT_UNSUPPORTED",
            Self::ImageTooLarge => "IMAGE_TOO_LARGE",
            Self::ClipTooLarge => "CLIP_TOO_LARGE",
            Self::ClipSequence => "CLIP_SEQUENCE",
            Self::ClipChecksum => "CLIP_CHECKSUM",
            Self::VideoUnreadable => "VIDEO_UNREADABLE",
            Self::VideoCodec => "VIDEO_CODEC",
            Self::ModelUnknown => "MODEL_UNKNOWN",
            Self::SpaceUnknown => "SPACE_UNKNOWN",
            Self::SourceMissing => "SOURCE_MISSING",
            Self::TaskDisabled => "TASK_DISABLED",
            Self::ModelNotInstalled => "MODEL_NOT_INSTALLED",
            Self::SourceChanged => "SOURCE_CHANGED",
            Self::SourceUnreadable => "SOURCE_UNREADABLE",
            Self::QueueFull => "QUEUE_FULL",
            Self::ClientInFlightLimit => "CLIENT_IN_FLIGHT_LIMIT",
            Self::MemoryBudget => "MEMORY_BUDGET",
            Self::MessageTooLarge => "MESSAGE_TOO_LARGE",
            Self::EngineNotReady => "ENGINE_NOT_READY",
            Self::EngineDraining => "ENGINE_DRAINING",
            Self::EngineRestarting => "ENGINE_RESTARTING",
            Self::ModelLoading => "MODEL_LOADING",
            Self::Deadline => "DEADLINE",
            Self::TaskNotBuilt => "TASK_NOT_BUILT",
            Self::ModelError => "MODEL_ERROR",
            Self::EngineFault => "ENGINE_FAULT",
            Self::DependencyFailed => "DEPENDENCY_FAILED",
            Self::PromptNotSupported => "PROMPT_NOT_SUPPORTED",
        }
    }

    /// The one status code this reason travels on.
    pub const fn code(self) -> Code {
        match self {
            Self::CredentialsRefused => Code::Unauthenticated,
            Self::QueueClassNotAllowed | Self::MountNotAllowed | Self::OperatorOnly => {
                Code::PermissionDenied
            }
            Self::RequestMalformed
            | Self::QueueClassUnknown
            | Self::ClassNameUnknown
            | Self::ImageCorrupt
            | Self::ImageFormatUnsupported
            | Self::ImageTooLarge
            | Self::ClipTooLarge
            | Self::ClipSequence
            | Self::ClipChecksum
            | Self::VideoUnreadable
            | Self::VideoCodec => Code::InvalidArgument,
            Self::ModelUnknown | Self::SpaceUnknown | Self::SourceMissing => Code::NotFound,
            Self::TaskDisabled
            | Self::ModelNotInstalled
            | Self::SourceChanged
            | Self::SourceUnreadable
            | Self::DependencyFailed
            | Self::PromptNotSupported => Code::FailedPrecondition,
            Self::QueueFull
            | Self::ClientInFlightLimit
            | Self::MemoryBudget
            | Self::MessageTooLarge => Code::ResourceExhausted,
            Self::EngineNotReady
            | Self::EngineDraining
            | Self::EngineRestarting
            | Self::ModelLoading => Code::Unavailable,
            Self::Deadline => Code::DeadlineExceeded,
            Self::TaskNotBuilt => Code::Unimplemented,
            Self::ModelError | Self::EngineFault => Code::Internal,
        }
    }

    /// Whether the refusal carries a `google.rpc.RetryInfo`: it passes by itself.
    pub const fn retryable(self) -> bool {
        matches!(
            self,
            Self::QueueFull
                | Self::ClientInFlightLimit
                | Self::MemoryBudget
                | Self::EngineNotReady
                | Self::EngineDraining
                | Self::EngineRestarting
                | Self::ModelLoading
        )
    }
}

impl FromStr for Reason {
    type Err = UnknownWord;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|reason| reason.as_str() == word)
            .ok_or_else(|| UnknownWord(word.to_owned()))
    }
}

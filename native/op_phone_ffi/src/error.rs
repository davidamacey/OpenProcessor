//! The one error the shells see, in the words they can act on.

use op_phone_core::backup::BackupError;
use op_phone_core::cache::CacheError;
use op_phone_core::client::ClientError;
use op_phone_core::client::library::LibraryError;
use op_phone_core::engine::SyncError;
use op_phone_core::hints::HintError;
use op_phone_core::store::StoreError;

/// Why a call failed. A shell shows `Refused`'s sentence as the server served it, offers a retry
/// for `Offline` and `Server`, and does nothing for `Cancelled`.
#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum PhoneError {
    /// The server cannot be reached or went silent.
    #[error("the server cannot be reached: {message}")]
    Offline {
        /// What failed.
        message: String,
    },
    /// The server refused: its status, its error code and its served sentence.
    #[error("refused ({status}, {code}): {message}")]
    Refused {
        /// The HTTP status.
        status: u16,
        /// The served error code.
        code: String,
        /// The served sentence.
        message: String,
    },
    /// The server failed.
    #[error("the server failed ({status})")]
    Server {
        /// The HTTP status.
        status: u16,
    },
    /// The caller cancelled.
    #[error("cancelled")]
    Cancelled,
    /// The photo is not, or no longer, in the phone's copy of the library; the core asked the
    /// server nothing.
    #[error("the photo {image_id} is not in this phone's library")]
    Gone {
        /// The photo asked for.
        image_id: String,
    },
    /// Anything local: the store, a file, an answer that is not the contract's.
    #[error("{message}")]
    Failed {
        /// What failed.
        message: String,
    },
}

impl From<ClientError> for PhoneError {
    fn from(error: ClientError) -> Self {
        match error {
            ClientError::Offline(message) => Self::Offline { message },
            ClientError::Refused {
                status,
                code,
                message,
            } => Self::Refused {
                status,
                code,
                message,
            },
            ClientError::Server { status } => Self::Server { status },
            ClientError::Cancelled => Self::Cancelled,
            ClientError::Protocol(message) => Self::Failed { message },
        }
    }
}

impl From<LibraryError> for PhoneError {
    fn from(error: LibraryError) -> Self {
        match error {
            LibraryError::Gone { image_id } => Self::Gone { image_id },
            LibraryError::Client(error) => error.into(),
            LibraryError::Store(error) => error.into(),
            LibraryError::Cache(error) => error.into(),
        }
    }
}

impl From<SyncError> for PhoneError {
    fn from(error: SyncError) -> Self {
        match error {
            SyncError::Client(error) => error.into(),
            other => Self::Failed {
                message: other.to_string(),
            },
        }
    }
}

impl From<BackupError> for PhoneError {
    fn from(error: BackupError) -> Self {
        match error {
            BackupError::Client(error) => error.into(),
            other => Self::Failed {
                message: other.to_string(),
            },
        }
    }
}

impl From<StoreError> for PhoneError {
    fn from(error: StoreError) -> Self {
        Self::Failed {
            message: error.to_string(),
        }
    }
}

impl From<CacheError> for PhoneError {
    fn from(error: CacheError) -> Self {
        Self::Failed {
            message: error.to_string(),
        }
    }
}

impl From<HintError> for PhoneError {
    fn from(error: HintError) -> Self {
        match error {
            HintError::Client(error) => error.into(),
            other => Self::Failed {
                message: other.to_string(),
            },
        }
    }
}

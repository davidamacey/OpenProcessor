//! The crate's errors and the closed set of refusals the video service answers with.

#![forbid(unsafe_code)]

use std::path::PathBuf;

/// Why a video is refused; the engine maps each to a code of `op.video_engine.v1.RefusalCode`
/// (`docs/research/video_engine.md`, "Codecs and refusals").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// The file cannot be read as a video: no moov, damaged container, not a video.
    Unreadable,
    /// The container shows no usable video stream. A request that carries a video's duration and
    /// frame rate (registration read a video track from this file) is cured by the prepared copy,
    /// so the service answers `video_codec`; without them the file is unreadable (final).
    NoStream,
    /// The file is a video this decoder does not take (a codec NVDEC lacks, a container this crate
    /// does not demux); a prepared copy cures it.
    Codec,
    /// The container is fine and the bitstream is not.
    Corrupt,
}

/// What can go wrong while reading, decoding or loading.
#[derive(Debug, thiserror::Error)]
pub enum VideoError {
    /// The file could not be opened or read.
    #[error("cannot read {path}: {source}")]
    Io {
        /// The file.
        path: PathBuf,
        /// The operating system's error.
        source: std::io::Error,
    },
    /// The container is damaged or is not an MP4 or MOV file.
    #[error("unreadable container: {0}")]
    Container(String),
    /// The file holds no video track the engine can use.
    #[error("no video track: {0}")]
    NoVideo(String),
    /// A video codec NVDEC does not decode, or a container this crate does not demux.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// A sample table points outside the file or is not consistent with itself.
    #[error("corrupt sample table: {0}")]
    SampleTable(String),
    /// The decoder rejected the bitstream.
    #[error("corrupt bitstream: {0}")]
    Bitstream(String),
    /// `libnvcuvid` could not be opened.
    #[error("libnvcuvid is not available: {0}")]
    LibraryMissing(String),
    /// `libnvcuvid` lacks an entry point the crate calls.
    #[error("libnvcuvid lacks {0}")]
    SymbolMissing(&'static str),
    /// A `cuvid*` call or a CUDA call failed.
    #[error("{call} failed with CUDA status {code}")]
    Driver {
        /// The entry point.
        call: &'static str,
        /// The `CUresult` it returned.
        code: i32,
    },
    /// The CUDA context could not be bound to the thread.
    #[error("CUDA context: {0}")]
    Context(String),
    /// The frame sink gave up (the engine's own error, kept as text).
    #[error("frame sink failed: {0}")]
    Sink(String),
}

/// The message a caught panic carried, for the error it becomes.
#[must_use]
pub fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic with no message".to_owned())
}

impl VideoError {
    /// The refusal this error is, or `None` for a fault of the engine or the card (those are not
    /// the video's fault and never become a refusal).
    #[must_use]
    pub fn refusal(&self) -> Option<Refusal> {
        match self {
            Self::Io { .. } | Self::Container(_) | Self::SampleTable(_) => {
                Some(Refusal::Unreadable)
            }
            Self::NoVideo(_) => Some(Refusal::NoStream),
            Self::Unsupported(_) => Some(Refusal::Codec),
            Self::Bitstream(_) => Some(Refusal::Corrupt),
            Self::LibraryMissing(_)
            | Self::SymbolMissing(_)
            | Self::Driver { .. }
            | Self::Context(_)
            | Self::Sink(_) => None,
        }
    }
}

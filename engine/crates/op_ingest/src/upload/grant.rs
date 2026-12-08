//! What the layer in front of the receiver learned about the caller before a byte of the body was
//! read, handed to the receiver as a request extension.
//!
//! The receiver knows nothing about accounts: the front's project layer asks Python whether the
//! caller may upload to the project, and puts the answer here. A request without the extension is
//! an upload with no limit and nothing to forward (the receiver's own tests).

use axum::http::HeaderMap;

/// The caller's grant for one request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UploadGrant {
    /// Bytes the caller may still upload; `None` is no limit.
    pub bytes_left: Option<u64>,
    /// The fields the sink sends on with its own calls to Python, so Python authenticates that call
    /// as it did the first one: the caller's credential and origin.
    pub forward: HeaderMap,
}

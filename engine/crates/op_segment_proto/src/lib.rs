//! The contract between the engine and the segmenter, `op.segment.v1`.
//!
//! The one hand-written source is `proto/op/segment/v1/segment.proto` of this crate; every message,
//! client and server type of [`v1`] is generated from it. It is internal: both ends ship together, so
//! it changes with them, and it is no part of the published client.
#![forbid(unsafe_code)]

/// The largest request: a square of 3 MB and the prompts beside it. The server refuses a larger one.
pub const MAX_REQUEST_BYTES: usize = 8 << 20;
/// The largest reply: what the limits on candidates, outline points and runs add up to stays below it.
/// tonic's client takes 4 MiB unless it is told (`max_decoding_message_size`).
pub const MAX_REPLY_BYTES: usize = 16 << 20;

/// Generated messages, client and server of `op.segment.v1`.
pub mod v1 {
    #![expect(
        clippy::allow_attributes,
        clippy::allow_attributes_without_reason,
        clippy::all,
        clippy::pedantic,
        clippy::nursery,
        missing_docs,
        reason = "generated code"
    )]
    tonic::include_proto!("op.segment.v1");
}

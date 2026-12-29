//! The contract of the shared image and video engine, `op.vision.v1beta1`.
//!
//! The one hand-written source is `proto/op/vision/v1beta1/vision.proto` of this crate; every
//! message, client and server type of [`v1beta1`] is generated from it. The package is beta: it is
//! the name that ships, and it becomes `op.vision.v1` at its freeze
//! (`docs/design/v080_rust/38_shared_service_in_080_cards.md`).
//!
//! | Module | Concern |
//! |---|---|
//! | [`v1beta1`] | the generated messages, client and server |
//! | [`limits`] | the hard ceilings of the contract |
//! | [`reason`] | the refusal reasons, their status codes and retry hints |
//! | [`metadata`] | the metadata keys a caller sends and its queue class |
#![forbid(unsafe_code)]

pub mod limits;
pub mod metadata;
pub mod reason;

/// Generated messages, client and server of `op.vision.v1beta1`.
///
/// It holds a message named `Box`: import names one by one, never with a glob, or the standard
/// `Box` is shadowed.
pub mod v1beta1 {
    #![expect(
        clippy::allow_attributes,
        clippy::allow_attributes_without_reason,
        clippy::all,
        clippy::pedantic,
        clippy::nursery,
        missing_docs,
        reason = "generated code"
    )]
    tonic::include_proto!("op.vision.v1beta1");
}

//! The server half of the shared engine service: the rules that the door in front of the engine
//! and the service adapter behind it both need
//! (`docs/design/v080_rust/38_shared_service_in_080_cards.md`).
//!
//! | Module | Concern |
//! |---|---|
//! | [`refusal`] | the one place a refusal becomes a status or an item's status |
//! | [`clock`] | how long the engine works on a call |
//! | [`bounds`] | the ceilings of every request |
//! | [`clients`] | who may sign in, as what, and how many calls at a time |
//!
//! The fake engine (`op_vision_fake`) keeps its own copy of these rules on purpose: it holds the
//! planted defects that prove the conformance kit, and a judge's test partner must not share the
//! engine's code.
#![forbid(unsafe_code)]

pub mod bounds;
pub mod clients;
pub mod clock;
pub mod refusal;

/// The messages of the contract: the crate's code names the contract's version here only
/// (`bounds_tests.rs` names it once more, for the descriptor).
use op_vision_proto::v1beta1 as pb;

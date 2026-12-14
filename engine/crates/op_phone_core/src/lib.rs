//! The phone app's core, testable on Linux: what the iPhone and Android apps share.
//!
//! The same content key the server computes ([`content_key`]), the wire types of the sync feed and
//! the backup calls ([`wire`]), the SQLite store of what the feed sent ([`store`]), the decoder that
//! turns feed lines into store writes and acks ([`feed`]), the planner that decides what to upload
//! next ([`planner`]), the HTTP client with its retry and timeout rules ([`client`]), the sync
//! engine ([`engine`]), the readings the phone sends ([`hints`]) and its title drafts ([`titles`], the
//! wire types in [`wire_hints`]), what the grids draw over their thumbnails ([`wire_covers`]), the answer of an upload ([`upload_answer`]), the picture cache ([`cache`]), the change signal ([`changes`]), the ThumbHash decoder ([`placeholder`]) and the stub transport that answers
//! with the contract's examples ([`stub`]). The foreign-function layer is the crate `op_phone_ffi`.
#![forbid(unsafe_code)]

pub mod ack;
pub mod backup;
pub mod backup_hints;
pub mod cache;
pub mod cancel;
pub mod changes;
pub mod client;
pub mod content_key;
pub mod engine;
pub mod feed;
pub mod hints;
pub mod import_batches;
pub mod placeholder;
pub mod planner;
pub mod space;
pub mod store;
pub mod stub;
pub mod titles;
pub mod upload_answer;
pub mod wire;
pub mod wire_covers;
pub mod wire_detail;
pub mod wire_hints;
pub mod wire_shared;

#[cfg(test)]
mod wire_contract;

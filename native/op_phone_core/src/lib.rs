//! The phone app's core, testable on Linux: what the iPhone and Android apps share.
//!
//! The same content key the server computes ([`content_key`]), the wire types of the sync feed and
//! the backup calls ([`wire`]), the SQLite store of what the feed sent ([`store`]), the decoder that
//! turns feed lines into store writes and acks ([`feed`]), the planner that decides what to upload
//! next ([`planner`]), the HTTP client with its retry and timeout rules ([`client`]), the sync
//! engine ([`engine`]), the picture cache ([`cache`]) and the stub transport that answers with the
//! contract's examples ([`stub`]). The foreign-function layer is the crate `op_phone_ffi`.
#![forbid(unsafe_code)]

pub mod ack;
pub mod backup;
pub mod cache;
pub mod cancel;
pub mod client;
pub mod content_key;
pub mod engine;
pub mod feed;
pub mod planner;
pub mod store;
pub mod stub;
pub mod wire;

#[cfg(test)]
mod wire_contract;

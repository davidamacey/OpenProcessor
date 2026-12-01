//! The phone app's core, part one: pure logic and storage, testable on Linux.
//!
//! The same content key the server computes ([`content_key`]), the wire types of the sync feed and
//! the backup calls ([`wire`]), the SQLite store of what the feed sent ([`store`]), the decoder that
//! turns feed lines into store writes and acks and the planner that decides what to upload next.
//! There is no network and no foreign-function interface here.
#![forbid(unsafe_code)]

pub mod ack;
pub mod content_key;
pub mod feed;
pub mod planner;
pub mod store;
pub mod wire;

#[cfg(test)]
mod wire_contract;

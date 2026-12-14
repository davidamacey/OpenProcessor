//! The phone core against local servers: the client's retry and refusal rules, the sync engine
//! over a cut stream and a reset, the backup loop, the tus fallback and the stub transport.
//! Every server lives in the test that uses it, bound to `127.0.0.1:0` and stopped with the test.

#![expect(
    clippy::unwrap_used,
    reason = "the test servers and helpers panic on a broken fixture; clippy.toml allows unwrap only inside #[test] functions"
)]

mod backup;
mod client;
mod common;
mod covers;
mod directory;
mod download;
mod engine;
mod hints;
mod library;
mod pin;
mod space;
mod stub;
mod tus;
mod upload_answer;

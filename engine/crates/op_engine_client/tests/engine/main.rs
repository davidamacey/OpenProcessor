//! The engine client against the Python client's own output and the contract file.

#![expect(
    clippy::unwrap_used,
    reason = "the helpers of the suites are test code, outside #[test] functions"
)]

mod answers;
mod by_key;
mod contract_answer;
mod contract_client;
#[cfg(feature = "stack-tests")]
mod native_engine;
mod obb;
mod plans;
mod retries;
mod sign_in;
mod stub_engine;
mod support;

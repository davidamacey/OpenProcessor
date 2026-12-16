//! The storage layer: key layout, landing zone, local read paths, streaming SHA-256, the durable
//! object store (a local directory or S3 through one `object_store` interface), derived files with
//! a local cache, delete and erase primitives, the reconcile listing and the client for the
//! person's own source buckets.
#![forbid(unsafe_code)]

pub mod cache;
pub mod derived;
pub mod durable;
pub mod erase;
pub mod error;
pub mod hash;
pub mod incoming;
pub mod keys;
pub mod landing;
pub mod local;
pub mod originals;
#[cfg(any(test, feature = "test-support"))]
pub mod reconcile;
pub mod source_objects;

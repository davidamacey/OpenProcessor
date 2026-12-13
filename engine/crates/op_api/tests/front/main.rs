//! The front end to end over real sockets: a stub Python API, a running front, a client.
//!
//! One test crate, so the helpers in `support` are compiled once and every one is used.

// `cfg(test)` is always set for a test target; the attribute is what lets clippy's
// `allow-unwrap-in-tests` cover the helpers as well as the `#[test]` functions.
#[cfg(test)]
mod abort;
#[cfg(test)]
mod core_ingest;
#[cfg(test)]
mod cors;
#[cfg(test)]
mod cors_cases;
#[cfg(test)]
mod edges;
#[cfg(test)]
mod fake_python;
#[cfg(test)]
mod forwarding;
#[cfg(test)]
mod framing;
#[cfg(test)]
mod items;
#[cfg(test)]
mod land;
#[cfg(test)]
mod land_incoming;
#[cfg(test)]
mod land_store;
#[cfg(test)]
mod lifecycle;
#[cfg(test)]
mod photo_adopt_upload;
#[cfg(test)]
mod photo_bucket;
#[cfg(test)]
mod photo_capture;
#[cfg(test)]
mod photo_export_copy;
#[cfg(test)]
mod photo_fingerprint;
#[cfg(test)]
mod photo_forget_derived;
#[cfg(test)]
mod photo_forget_originals;
#[cfg(test)]
mod photo_keep;
#[cfg(test)]
mod photo_originals_present;
#[cfg(test)]
mod photo_raw_preview;
#[cfg(test)]
mod photo_sidecar;
#[cfg(test)]
mod photo_tracks;
#[cfg(test)]
mod serving;
#[cfg(test)]
mod shape;
#[cfg(test)]
mod sidecar_bucket;
#[cfg(test)]
mod store_file;
#[cfg(test)]
mod streaming;
#[cfg(test)]
mod support;
#[cfg(test)]
mod upload;
#[cfg(test)]
mod upload_auth;
#[cfg(test)]
mod upload_refusal;
#[cfg(test)]
mod upload_sink;

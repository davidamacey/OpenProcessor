//! Generates the client, the server and the messages of `op.vision.v1beta1` with protox, so the
//! build needs no `protoc` (<https://docs.rs/protox/0.10.0/protox/fn.compile.html>,
//! <https://docs.rs/tonic-prost-build/0.14.9/tonic_prost_build/struct.Builder.html>). protox adds
//! its own resolver for the well-known `google/protobuf` files.
//!
//! No `connect` function is generated (`build_transport(false)`): it would need tonic's channel
//! feature, and a consumer that only serves the contract must not carry an HTTP client.

const PROTO_DIR: &str = "proto";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed={PROTO_DIR}");
    let set = protox::compile(["op/vision/v1beta1/vision.proto"], [PROTO_DIR])?;
    // An image or a clip chunk is up to megabytes: slices, not copies.
    tonic_prost_build::configure()
        .build_client(true)
        .build_server(true)
        .build_transport(false)
        .bytes(".op.vision.v1beta1.ImageSource.content")
        .bytes(".op.vision.v1beta1.VideoChunk.data")
        .compile_fds(set)?;
    Ok(())
}

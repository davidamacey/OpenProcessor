//! Generates the client, the server and the messages of `op.segment.v1` with protox, so the build
//! needs no `protoc` (<https://docs.rs/protox/0.10.0/protox/fn.compile.html>,
//! <https://docs.rs/tonic-prost-build/0.14.9/tonic_prost_build/struct.Builder.html>).
//!
//! No `connect` function is generated (`build_transport(false)`): it would need tonic's channel
//! feature, and the segmenter only serves the contract.

const PROTO_DIR: &str = "proto";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed={PROTO_DIR}");
    let set = protox::compile(["op/segment/v1/segment.proto"], [PROTO_DIR])?;
    tonic_prost_build::configure()
        .build_client(true)
        .build_server(true)
        .build_transport(false)
        .compile_fds(set)?;
    Ok(())
}

//! Generates the KServe v2 server from the model server's protos (`../gpu_frame/proto`, upstream
//! tag r26.11, one copy for both crates) with protox, a protobuf compiler written in Rust, so the
//! build needs no `protoc` (<https://docs.rs/protox/0.10.0/protox/fn.compile.html>,
//! <https://docs.rs/tonic-prost-build/0.14.9/tonic_prost_build/struct.Builder.html>).
//!
//! The service keeps the five calls the engine answers (protocol version 1) and the five of the model
//! repository (`ModelConfig`, `ModelStatistics`, `RepositoryIndex`, `RepositoryModelLoad`,
//! `RepositoryModelUnload`; plan 6.4). Every other call of
//! the model server's service is left out of the generated router, so a client that sends one
//! gets gRPC `UNIMPLEMENTED` from the router, as it does from the Python engine's front. The
//! client of the same five calls is what `op-frame-engine health` asks the running engine with.

const ANSWERED: [&str; 10] = [
    "ServerLive",
    "ServerReady",
    "ModelReady",
    "ModelMetadata",
    "ModelInfer",
    "ModelConfig",
    "ModelStatistics",
    "RepositoryIndex",
    "RepositoryModelLoad",
    "RepositoryModelUnload",
];

use prost::Message;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=../gpu_frame/proto");
    let mut files = protox::compile(["grpc_service.proto"], ["../gpu_frame/proto"])?;
    // The descriptors of every message, services included, for the `config.pbtxt` reader
    // (`src/repository/config.rs`): prost-reflect parses the text format against them at run time.
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR")?);
    std::fs::write(out.join("inference.fds"), files.encode_to_vec())?;
    for file in &mut files.file {
        for service in &mut file.service {
            service
                .method
                .retain(|m| m.name.as_deref().is_some_and(|n| ANSWERED.contains(&n)));
        }
    }
    tonic_prost_build::configure()
        .build_client(true)
        .build_transport(false)
        .build_server(true)
        // Inputs arrive as reference-counted slices of the request buffer, and outputs leave as
        // slices of the engine's buffers, not copies.
        .bytes(".inference.ModelInferRequest.raw_input_contents")
        .bytes(".inference.ModelInferResponse.raw_output_contents")
        .compile_fds(files)?;
    video_service()
}

/// The video engine's contract (`op.video_engine.v1`, `video/`): the proto the Python client holds
/// a copy of, served here by tonic. Its folder is the one the C++ engine builds from until phase 7's
/// switch removes that engine.
fn video_service() -> Result<(), Box<dyn std::error::Error>> {
    const PROTO_DIR: &str = "../../video_engine/proto";
    println!("cargo:rerun-if-changed={PROTO_DIR}");
    let files = protox::compile(["video_engine_v1.proto"], [PROTO_DIR])?;
    tonic_prost_build::configure()
        .build_client(true)
        .build_transport(false)
        .build_server(true)
        .compile_fds(files)?;
    Ok(())
}

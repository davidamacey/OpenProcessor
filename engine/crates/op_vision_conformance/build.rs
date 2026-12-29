//! Two things from the protos of the repository, both with protox, so the build needs no `protoc`
//! (<https://docs.rs/protox/0.10.0/protox/fn.compile.html>,
//! <https://docs.rs/tonic-prost-build/0.14.9/tonic_prost_build/struct.Builder.html>):
//!
//! - the descriptor set of the contract, so that answers can be walked and compared by their
//!   fields;
//! - a client of the tensor layer (layer 1) with only the three calls check L1 makes.

const CONTRACT_DIR: &str = "../op_vision_proto/proto";
const TENSOR_DIR: &str = "../gpu_frame/proto";
const USED: [&str; 3] = ["ServerLive", "ModelInfer", "RepositoryModelLoad"];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed={CONTRACT_DIR}");
    println!("cargo:rerun-if-changed={TENSOR_DIR}");
    let contract = protox::compile(["op/vision/v1beta1/vision.proto"], [CONTRACT_DIR])?;
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR")?);
    std::fs::write(
        out.join("vision_descriptor.bin"),
        prost::Message::encode_to_vec(&contract),
    )?;
    let mut tensor = protox::compile(["grpc_service.proto"], [TENSOR_DIR])?;
    let method_lists = tensor
        .file
        .iter_mut()
        .flat_map(|file| file.service.iter_mut())
        .map(|service| &mut service.method);
    for methods in method_lists {
        methods.retain(|m| m.name.as_deref().is_some_and(|name| USED.contains(&name)));
    }
    tonic_prost_build::configure()
        .build_client(true)
        .build_server(false)
        .build_transport(false)
        .compile_fds(tensor)?;
    Ok(())
}

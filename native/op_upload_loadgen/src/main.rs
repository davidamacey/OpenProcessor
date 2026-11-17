//! `op-upload-loadgen`: see the library's documentation.
#![forbid(unsafe_code)]

use std::process::ExitCode;

use clap::Parser;
use op_upload_loadgen::commands::{Args, run};

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    let args = Args::parse();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(e) => {
            eprintln!("op-upload-loadgen: cannot start the runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run(args, argv)) {
        Ok(code) => code,
        Err(message) => {
            eprintln!("op-upload-loadgen: {message}");
            ExitCode::FAILURE
        }
    }
}

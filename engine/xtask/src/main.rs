//! `cargo xtask <task>`: repository chores for the engine workspace.
//!
//! Each task is a module; this entry point only parses the command line and dispatches. The one
//! task so far is the kernel toolchain, [`kernels`].
//!
//! Source: `engine/xtask/src/main.rs` of the sibling transcription project (`release/v0.8.0`,
//! commit `748d2d78e`), reduced to the kernels task.

// Unsafe code is allowed in one module only: the NVRTC wrappers (`kernels/frame/nvrtc.rs`).
#![deny(unsafe_code)]

mod kernels;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: cargo xtask <task>\n\ntasks:";

/// The engine workspace root: the parent of this crate's manifest directory.
fn workspace_root() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .map_or_else(|| manifest.clone(), PathBuf::from)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["-h" | "--help"] => {
            println!("{USAGE}\n{}", kernels::USAGE);
            ExitCode::SUCCESS
        }
        ["kernels", rest @ ..] => match kernels::parse(rest) {
            Ok(command) => match kernels::run(&command, &workspace_root()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("xtask kernels: {error}");
                    ExitCode::FAILURE
                }
            },
            Err(message) => {
                eprintln!("{message}\n{USAGE}\n{}", kernels::USAGE);
                ExitCode::from(2)
            }
        },
        other => {
            eprintln!("unknown arguments {other:?}\n{USAGE}\n{}", kernels::USAGE);
            ExitCode::from(2)
        }
    }
}

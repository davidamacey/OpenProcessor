//! The built binary is wired to the library's command line.

use std::process::Command;

#[test]
fn the_binary_prints_the_library_s_help() {
    let output = Command::new(env!("CARGO_BIN_EXE_op-upload-loadgen"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.status);
    let text = String::from_utf8_lossy(&output.stdout);
    for flag in [
        "--base-url",
        "--project",
        "--list",
        "--in-flight",
        "--stamps-out",
    ] {
        assert!(text.contains(flag), "{flag} is not in the help: {text}");
    }
}

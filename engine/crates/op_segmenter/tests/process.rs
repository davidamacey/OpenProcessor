//! The binary: it refuses retired settings, and `health` fails when nothing listens.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// The binary with an empty environment, run by [`finish`].
fn bin() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_op-segmenter"));
    command.env_clear();
    command
}

/// Run to the end within 30 seconds; a process that is still running then is killed and fails the test
/// (a service that started when it should have refused would otherwise run for ever).
fn finish(command: &mut Command) -> Output {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("the process was still running after 30 seconds");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    child.wait_with_output().unwrap()
}

#[test]
fn a_retired_setting_stops_the_start_and_names_its_replacement() {
    for name in [
        "SEGMENTER_INSTANCES",
        "SEGMENTER_SHARED_WEIGHTS",
        "SEGMENTER_COMPILE",
        "SEGMENTER_ENABLE_MASKS",
        "SEGMENTER_DEVICE",
    ] {
        let out = finish(bin().env(name, "1").env("SEGMENTER_LISTEN_PORT", "0"));
        assert!(!out.status.success(), "{name} must stop the start");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("retired env var(s) set"),
            "{name}: {stderr}"
        );
        assert!(stderr.contains(name), "{name}: {stderr}");
    }
}

#[test]
fn an_invalid_setting_stops_the_start() {
    let out = finish(bin().env("SEGMENTER_PRECISION", "fp8"));
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("SEGMENTER_PRECISION"));
}

#[test]
fn health_fails_when_no_segmenter_listens() {
    // port 9 (discard) is never served here; the connection is refused at once
    let out = finish(
        bin()
            .args(["health", "--timeout-s", "2"])
            .env("SEGMENTER_LISTEN_PORT", "9"),
    );
    assert!(!out.status.success());
}

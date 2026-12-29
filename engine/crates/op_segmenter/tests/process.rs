//! The binary: it refuses retired settings, `health` fails when nothing listens, and it serves both ports
//! until it is told to stop.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use std::io::{BufRead, BufReader};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use op_segment_proto::v1::segmenter_client::SegmenterClient;
use op_segment_proto::v1::{Residency, StateRequest};
use tonic::transport::Endpoint;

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

/// Kills the process when a failed assertion leaves the test.
struct Running(std::process::Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Without weights the service stays up and says so on both ports, and one SIGTERM ends both.
#[tokio::test]
async fn both_ports_are_served_until_the_process_is_told_to_stop() {
    let weights = std::env::temp_dir().join("op-segmenter-test-no-weights");
    let mut child = bin()
        .env("SEGMENTER_LISTEN_PORT", "0")
        .env("SEGMENTER_GRPC_PORT", "0")
        .env("SEGMENTER_MODEL_DIR", &weights)
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdin(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let mut child = Running(child);
    // read to the end, so that the process never waits for a full pipe
    let (line_tx, line_rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in lines.map_while(Result::ok) {
            let _ = line_tx.send(line);
        }
    });
    let listening: serde_json::Value = loop {
        let line = line_rx.recv_timeout(Duration::from_secs(30)).unwrap();
        if line.contains("the segmenter is listening") {
            break serde_json::from_str(&line).unwrap();
        }
    };
    let port = |name: &str| -> u16 {
        let addr = listening[name].as_str().unwrap();
        addr.rsplit_once(':').unwrap().1.parse().unwrap()
    };
    let endpoint = Endpoint::from_shared(format!("http://127.0.0.1:{}", port("grpc"))).unwrap();
    let mut client = SegmenterClient::new(endpoint.connect().await.unwrap());
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let state = client.state(StateRequest {}).await.unwrap().into_inner();
        if state.residency() == Residency::Failed {
            assert!(
                state.reason.contains("op-segmenter-test-no-weights"),
                "{state:?}"
            );
            break;
        }
        assert!(Instant::now() < deadline, "{state:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let http = tokio::net::TcpStream::connect(("127.0.0.1", port("listen"))).await;
    assert!(http.is_ok(), "{http:?}");
    drop(http);

    let pid = child.0.id().to_string();
    let told = Command::new("kill").args(["-TERM", &pid]).status().unwrap();
    assert!(told.success());
    let deadline = Instant::now() + Duration::from_secs(20);
    let ended = loop {
        if let Some(ended) = child.0.try_wait().unwrap() {
            break ended;
        }
        assert!(Instant::now() < deadline, "still running after SIGTERM");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert!(ended.success(), "{ended:?}");
}

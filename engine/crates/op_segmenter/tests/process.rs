//! The binary: it refuses retired settings, `health` fails when nothing listens, it serves both ports
//! until it is told to stop, and a panic of its model ends the process with a failure.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use std::io::{BufRead, BufReader};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use op_segment::{Engine, Job, JobResult, MaskJob, MasksResult, SegmentModel, Segmenter, Status};
use op_segment_proto::v1::prompt::Kind;
use op_segment_proto::v1::segmenter_client::SegmenterClient;
use op_segment_proto::v1::{MasksRequest, Point, Priority, Prompt, Residency, Shape, StateRequest};
use op_segmenter::serve::{RunError, SHUTDOWN_GRACE, log_panics_by_place, serve_model};
use tokio::net::TcpListener;
use tonic::Code;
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
        let state = client
            .state(StateRequest::default())
            .await
            .unwrap()
            .into_inner();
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

/// A service told to load on demand, on a machine whose card it cannot read, says so from its start: a
/// load it cannot guard is never tried.
#[tokio::test]
async fn on_demand_without_a_card_to_read_is_failed_and_says_why() {
    let mut child = bin()
        .env("SEGMENTER_LISTEN_PORT", "0")
        .env("SEGMENTER_GRPC_PORT", "0")
        .env("SEGMENTER_LOAD", "on_demand")
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdin(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let _child = Running(child);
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
    let address = listening["grpc"].as_str().unwrap();
    let port = address.rsplit_once(':').unwrap().1;
    let endpoint = Endpoint::from_shared(format!("http://127.0.0.1:{port}")).unwrap();
    let mut client = SegmenterClient::new(endpoint.connect().await.unwrap());
    let state = client.state(StateRequest::default()).await.unwrap();
    let state = state.into_inner();
    assert_eq!(state.residency(), Residency::Failed);
    assert!(state.on_demand);
    assert_eq!(
        state.reason,
        "SAM 3 cannot be loaded on demand: CUDA_VISIBLE_DEVICES shows no card"
    );
}

/// Set, a run of the test below is the segmenter itself: the service of the binary over a model that panics.
const PANICKING: &str = "SEGMENTER_TEST_PANICKING";
/// How it ends when the call was answered and the service then ended for the panic.
const ENDED_FOR_THE_PANIC: i32 = 3;
/// What the panic's message holds, as a model's error text can.
const SECRET: &str = "zebracorn";

struct Panics;

impl Engine for Panics {
    fn run(&mut self, _: Job) -> JobResult {
        panic!("{SECRET}");
    }

    fn masks(&mut self, _: MaskJob) -> MasksResult {
        panic!("{SECRET}");
    }
}

/// Serves as `main` does, asks itself for one mask, and exits with what became of it.
fn panicking_segmenter() -> ! {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();
    log_panics_by_place();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let code = runtime.block_on(async {
        let http = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let grpc = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = grpc.local_addr().unwrap();
        let model = SegmentModel::start("cuda:0", 4, || Ok(Panics)).unwrap();
        while model.status() != Status::Ready {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let asked = async {
            let endpoint = Endpoint::from_shared(format!("http://{address}")).unwrap();
            let mut client = SegmenterClient::new(endpoint.connect().await.unwrap());
            let request = MasksRequest {
                square: vec![0; 1008 * 1008 * 3],
                display_width_px: 8,
                display_height_px: 6,
                prompts: vec![Prompt {
                    kind: Some(Kind::Shape(Shape {
                        include: vec![Point { x: 0.5, y: 0.5 }],
                        exclude: vec![],
                    })),
                }],
                want_runs: true,
                want_outlines: false,
                priority: Priority::First.into(),
            };
            client.masks(request).await.map_err(|status| status.code())
        };
        let never = std::future::pending();
        let served = serve_model(model, http, grpc, never, SHUTDOWN_GRACE);
        match tokio::join!(served, asked) {
            (Err(RunError::Panicked), Err(Code::Internal)) => ENDED_FOR_THE_PANIC,
            other => {
                eprintln!("{other:?}");
                1
            }
        }
    });
    std::process::exit(code);
}

#[test]
fn a_panic_answers_the_call_and_ends_the_process_with_a_failure() {
    if std::env::var_os(PANICKING).is_some() {
        panicking_segmenter();
    }
    let out = finish(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "a_panic_answers_the_call_and_ends_the_process_with_a_failure",
                "--exact",
                "--nocapture",
            ])
            .env_clear()
            .env(PANICKING, "1"),
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(ENDED_FOR_THE_PANIC), "{stderr}");
    assert!(stderr.contains("a thread panicked"), "{stderr}");
    assert!(!stderr.contains(SECRET), "{stderr}");
}

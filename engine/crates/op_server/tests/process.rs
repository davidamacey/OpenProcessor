//! The `op-server` binary run as a process: what it refuses at start and what `health` reports.
//!
//! The refusal of a retired variable has one test per variable of the generated contract
//! (`contracts/json/retired_env.json`), so a variable added to the Python table is tested the
//! moment the contract is regenerated. A custom harness (libtest-mimic) lists them as tests.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::Duration;

use libtest_mimic::{Arguments, Failed, Trial};
use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_op-server");
const CONTRACT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../contracts/json/retired_env.json"
);

fn run(args: &[&str], env: &[(&str, &str)]) -> Output {
    Command::new(BIN)
        .args(args)
        .env_clear()
        .envs(env.iter().copied())
        .output()
        .expect("op-server starts")
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn refuses_a_retired_variable(name: &str, was: &str) -> Result<(), Failed> {
    let output = run(&["api"], &[(name, "x")]);
    let text = stderr(&output);
    if output.status.success() {
        return Err(format!("{name}: the api role started").into());
    }
    if !text.contains(name) || !text.contains(was) {
        return Err(format!("{name}: the refusal does not name it and say {was:?}: {text}").into());
    }
    Ok(())
}

fn refuses_without_an_upstream() -> Result<(), Failed> {
    let output = run(&["api"], &[]);
    let text = stderr(&output);
    if output.status.success() || !text.contains("OP_PY_API_URL") {
        return Err(format!("expected a refusal naming OP_PY_API_URL, got {text}").into());
    }
    Ok(())
}

fn refuses_a_bad_value() -> Result<(), Failed> {
    let output = run(
        &["api"],
        &[
            ("OP_PY_API_URL", "http://api-py:4613"),
            ("OP_API_LISTEN", "everywhere"),
        ],
    );
    let text = stderr(&output);
    if output.status.success() || !text.contains("OP_API_LISTEN") {
        return Err(format!("expected a refusal naming OP_API_LISTEN, got {text}").into());
    }
    Ok(())
}

/// A free loopback address (bound and dropped, so another process could take it: a test that
/// loses that race fails and is run again).
fn free_addr() -> Result<SocketAddr, Failed> {
    let probe = TcpListener::bind("127.0.0.1:0")?;
    Ok(probe.local_addr()?)
}

/// The settings the front requires besides its upstream and listener: a store with its landing
/// folder inside, a sources folder, an internal listener and ExifTool (found on this process's
/// `PATH`, because the role runs with a cleared one).
fn front_settings(internal: SocketAddr) -> Result<Vec<(&'static str, String)>, Failed> {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("process-front");
    let (store, sources) = (base.join("store"), base.join("sources"));
    std::fs::create_dir_all(&store)?;
    std::fs::create_dir_all(&sources)?;
    let store = std::fs::canonicalize(store)?;
    let exiftool = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .map(|dir| dir.join("exiftool"))
        .find(|candidate| candidate.is_file())
        .ok_or("exiftool is not on PATH")?;
    Ok(vec![
        ("OP_API_INTERNAL_LISTEN", internal.to_string()),
        ("OP_STORAGE_URL", format!("file://{}", store.display())),
        (
            "OP_LANDING_ROOT",
            store.join("landing").display().to_string(),
        ),
        (
            "OP_SOURCE_ROOT",
            std::fs::canonicalize(sources)?.display().to_string(),
        ),
        ("OP_EXIFTOOL_BIN", exiftool.display().to_string()),
        ("OP_EXIFTOOL_POOL_SIZE", "1".to_owned()),
    ])
}

fn refuses_without_an_internal_listener() -> Result<(), Failed> {
    let mut settings = front_settings(free_addr()?)?;
    settings.retain(|(key, _)| *key != "OP_API_INTERNAL_LISTEN");
    settings.push(("OP_PY_API_URL", "http://127.0.0.1:9".to_owned()));
    let pairs: Vec<(&str, &str)> = settings.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let output = run(&["api"], &pairs);
    let text = stderr(&output);
    if output.status.success() || !text.contains("OP_API_INTERNAL_LISTEN") {
        return Err(format!("expected a refusal naming OP_API_INTERNAL_LISTEN, got {text}").into());
    }
    Ok(())
}

/// The first line the `api` role logs when it refuses to start without an upstream, parsed as JSON.
fn first_log_line(extra: &[(&str, &str)]) -> Result<Value, Failed> {
    let output = run(&["api"], extra);
    let text = stderr(&output);
    let line = text.lines().next().ok_or("the role logged nothing")?;
    serde_json::from_str(line).map_err(|e| format!("not JSON ({e}): {line}").into())
}

/// `OP_LOG_SOURCE` names the member of the combined container on every line, whatever it holds.
fn log_lines_name_their_member() -> Result<(), Failed> {
    for name in ["front", "a\"b\\c"] {
        let line = first_log_line(&[("OP_LOG_SOURCE", name)])?;
        if line["log_source"] != name
            || !line["message"]
                .as_str()
                .unwrap_or("")
                .contains("OP_PY_API_URL")
        {
            return Err(format!("{name:?}: wrong line {line}").into());
        }
    }
    Ok(())
}

/// Without a member name the line is the stock one: no field.
fn log_lines_without_a_member_have_no_field() -> Result<(), Failed> {
    for settings in [vec![], vec![("OP_LOG_SOURCE", "  ")]] {
        let line = first_log_line(&settings)?;
        if line.get("log_source").is_some() || line["level"] != "ERROR" {
            return Err(format!("unexpected line {line}").into());
        }
    }
    Ok(())
}

/// A one-answer HTTP server on a free loopback port; returns its address.
fn answers_once(status_line: &'static str) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buffer = [0_u8; 1024];
            let _ = stream.read(&mut buffer);
            let _ = write!(
                stream,
                "HTTP/1.1 {status_line}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            );
        }
    });
    addr
}

fn health(addr: SocketAddr, path: &str) -> Output {
    let listen = format!("0.0.0.0:{}", addr.port());
    run(
        &["health", "--path", path, "--timeout-s", "5"],
        &[("OP_API_LISTEN", &listen)],
    )
}

fn health_succeeds_on_a_success() -> Result<(), Failed> {
    let output = health(answers_once("200 OK"), "/live");
    if output.status.success() {
        Ok(())
    } else {
        Err(stderr(&output).into())
    }
}

/// `health` is a probe, not a serving role: a retired variable in its environment is not its
/// concern (the front it asks refused to start with it, or it would not be running).
fn health_does_not_refuse_a_retired_variable(name: &str) -> Result<(), Failed> {
    let addr = answers_once("200 OK");
    let listen = format!("0.0.0.0:{}", addr.port());
    let output = run(
        &["health", "--timeout-s", "5"],
        &[("OP_API_LISTEN", &listen), (name, "x")],
    );
    if output.status.success() {
        Ok(())
    } else {
        Err(stderr(&output).into())
    }
}

fn health_fails_on_a_503_and_says_so() -> Result<(), Failed> {
    let output = health(answers_once("503 Service Unavailable"), "/health");
    let text = stderr(&output);
    if output.status.success() || !text.contains("503") {
        return Err(format!("expected a failure naming 503, got {text}").into());
    }
    Ok(())
}

fn health_fails_when_nothing_listens() -> Result<(), Failed> {
    let closed = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = closed.local_addr().expect("addr");
    drop(closed);
    if health(addr, "/live").status.success() {
        return Err("health succeeded with nothing listening".to_owned().into());
    }
    Ok(())
}

/// A child that is killed when the test ends early, so a failed assertion leaves no server.
struct KillOnDrop(std::process::Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Run the `api` role on a free port, ask it for `/live`, stop it with SIGTERM and read what it
/// logged. The wait for the start is a read of its log, which is written when it is ready.
fn serves_logs_with_the_request_id_and_stops_on_sigterm() -> Result<(), Failed> {
    let addr = free_addr()?;
    let internal = free_addr()?;
    let mut child = KillOnDrop(
        Command::new(BIN)
            .arg("api")
            .env_clear()
            .env("OP_PY_API_URL", "http://127.0.0.1:9")
            .env("OP_API_LISTEN", addr.to_string())
            .env("OP_LOG_SOURCE", "front")
            .envs(front_settings(internal)?)
            .stderr(Stdio::piped())
            .spawn()?,
    );
    let stderr = child.0.stderr.take().ok_or("no stderr pipe")?;
    let mut lines = BufReader::new(stderr).lines();
    let started = lines.next().ok_or("the role logged nothing")??;
    if !started.contains("the front is serving") {
        return Err(format!("expected the ready line first, got {started}").into());
    }
    if !started.starts_with("{\"log_source\":\"front\",") {
        return Err(format!("the line does not name its member first: {started}").into());
    }
    let mut connection = TcpStream::connect(addr)?;
    connection.set_read_timeout(Some(Duration::from_secs(10)))?;
    connection.write_all(b"GET /live HTTP/1.1\r\nhost: t\r\nx-request-id: from-the-client\r\nconnection: close\r\n\r\n")?;
    let mut answer = String::new();
    connection.read_to_string(&mut answer)?;
    let mut inner = TcpStream::connect(internal)?;
    inner.set_read_timeout(Some(Duration::from_secs(10)))?;
    inner.write_all(
        b"GET /internal/photo-path/v1/x HTTP/1.1\r\nhost: t\r\nconnection: close\r\n\r\n",
    )?;
    let mut inner_answer = String::new();
    inner.read_to_string(&mut inner_answer)?;
    let terminated = Command::new("kill")
        .args(["-TERM", &child.0.id().to_string()])
        .status()?;
    let status = child.0.wait()?;
    let rest: Vec<String> = lines.map_while(Result::ok).collect();
    if !terminated.success() || !status.success() {
        return Err(format!("SIGTERM did not end the role cleanly: {status}").into());
    }
    if !answer.starts_with("HTTP/1.1 200") || !answer.contains("x-request-id: from-the-client") {
        return Err(format!("unexpected answer: {answer}").into());
    }
    if !inner_answer.starts_with("HTTP/1.1 404") {
        return Err(format!("the internal listener did not answer 404: {inner_answer}").into());
    }
    let log = rest.join("\n");
    if !log.contains("\"request_id\":\"from-the-client\"") || !log.contains("stopped") {
        return Err(format!("the request id or the stop is not in the log: {log}").into());
    }
    Ok(())
}

fn main() {
    let arguments = Arguments::from_args();
    let contract: Value = serde_json::from_str(
        &std::fs::read_to_string(CONTRACT).expect("the contract is committed"),
    )
    .expect("the contract is JSON");
    let mut trials: Vec<Trial> = contract["retired"]
        .as_array()
        .expect("a list")
        .iter()
        .map(|entry| {
            let name = entry["name"].as_str().expect("a name").to_owned();
            let was = entry["was"].as_str().expect("words").to_owned();
            Trial::test(format!("retired_variable_{name}_is_refused"), move || {
                refuses_a_retired_variable(&name, &was)
            })
        })
        .collect();
    trials.push(Trial::test(
        "a_missing_upstream_is_refused_by_name",
        refuses_without_an_upstream,
    ));
    trials.push(Trial::test(
        "a_missing_internal_listener_is_refused_by_name",
        refuses_without_an_internal_listener,
    ));
    trials.push(Trial::test(
        "log_lines_name_their_member",
        log_lines_name_their_member,
    ));
    trials.push(Trial::test(
        "log_lines_without_a_member_have_no_field",
        log_lines_without_a_member_have_no_field,
    ));
    trials.push(Trial::test(
        "a_bad_setting_is_refused_by_name",
        refuses_a_bad_value,
    ));
    trials.push(Trial::test(
        "the_role_serves_logs_the_request_id_and_stops_on_sigterm",
        serves_logs_with_the_request_id_and_stops_on_sigterm,
    ));
    trials.push(Trial::test(
        "health_succeeds_on_a_2xx",
        health_succeeds_on_a_success,
    ));
    let any_retired = contract["retired"][0]["name"]
        .as_str()
        .expect("a name")
        .to_owned();
    trials.push(Trial::test(
        "health_is_a_probe_and_does_not_refuse_a_retired_variable",
        move || health_does_not_refuse_a_retired_variable(&any_retired),
    ));
    trials.push(Trial::test(
        "health_fails_on_a_503",
        health_fails_on_a_503_and_says_so,
    ));
    trials.push(Trial::test(
        "health_fails_with_nothing_listening",
        health_fails_when_nothing_listens,
    ));
    libtest_mimic::run(&arguments, trials).exit();
}

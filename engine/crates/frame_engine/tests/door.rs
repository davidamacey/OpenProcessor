//! The door of the engine's ports on real connections: who is let in, what is refused before a body
//! is read, when a client's slot comes back, and the clients file read again while the engine runs.

mod door_host;

use std::path::Path;
use std::process;
use std::time::Duration;

use bytes::Bytes;
use door_host::{
    APP, Files, Host, LIMIT, PATIENT, PRODUCT, Process, Wire, broken, channel, config, endless,
    expect_code, framed, hang_up, lets_in, quick, signed, within,
};
use frame_engine::front::door::Door;
use frame_engine::front::door::metrics::DoorMetrics;
use frame_engine::front::door::reload::Hangup;
use frame_engine::front::{Keepalive, Ports};
use frame_engine::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use frame_engine::proto::{RepositoryIndexRequest, ServerLiveRequest};
use frame_engine::{health, refused};
use http_body_util::{BodyExt, StreamBody};
use hyper::body::Frame;
use hyper_util::rt::{TokioExecutor, TokioIo};
use prost::Message;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::Channel;
use tonic::{Code, Request, Status};

const KSERVE: &str = include_str!("../../gpu_frame/proto/grpc_service.proto");
const VISION: &str = include_str!("../../op_vision_proto/proto/op/vision/v1beta1/vision.proto");
const VIDEO: &str = include_str!("../../../video_engine/proto/video_engine_v1.proto");
/// What the names of the model server's calls hold that this engine leaves out.
const LEFT_OUT: [&str; 5] = [
    "ServerMetadata",
    "ModelStreamInfer",
    "SharedMemory",
    "TraceSetting",
    "LogSettings",
];

/// Every path of the three services, the calls the engine leaves out with them.
fn every_path() -> Vec<String> {
    let of = |proto: &str, service: &str| -> Vec<String> {
        proto
            .lines()
            .filter_map(|line| line.trim().strip_prefix("rpc ")?.split('(').next())
            .map(|name| format!("/{service}/{}", name.trim()))
            .collect()
    };
    [
        of(KSERVE, "inference.GRPCInferenceService"),
        of(VISION, "op.vision.v1beta1.VisionService"),
        of(VIDEO, "op.video_engine.v1.VideoEngine"),
    ]
    .concat()
}

/// One call of `path` with an empty message, which every message of the contracts may be.
async fn ask(channel: &Channel, path: &str, request: Request<()>) -> Code {
    let mut client = tonic::client::Grpc::new(channel.clone());
    client.ready().await.expect("connected");
    let path = path.parse().expect("a path");
    match client
        .unary::<(), (), _>(request, path, tonic_prost::ProstCodec::default())
        .await
    {
        Ok(_) => Code::Ok,
        Err(status) => status.code(),
    }
}

fn with_class(mut request: Request<()>, class: &'static str) -> Request<()> {
    request
        .metadata_mut()
        .insert("op-queue-class", class.parse().expect("ascii"));
    request
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_call_but_the_one_for_life_needs_a_name_and_its_own_secret() {
    let host = Host::start(PATIENT).await;
    let channel = host.channel(host.addr).await;
    let paths = every_path();
    assert_eq!(paths.len(), 20 + 16 + 4, "{paths:?}");
    for path in &paths {
        let name = path.rsplit('/').next().expect("a name");
        let left_out = LEFT_OUT.iter().any(|part| name.contains(part));
        let want = match name {
            "ServerLive" => Code::Ok,
            _ if left_out => Code::Unimplemented,
            _ => Code::Unauthenticated,
        };
        for (who, request) in [
            ("nobody", Request::new(())),
            ("a wrong secret", signed("app", PRODUCT, ())),
            ("another's name", signed("product", APP, ())),
            ("a stranger", signed("stranger", APP, ())),
        ] {
            assert_eq!(ask(&channel, path, request).await, want, "{path}: {who}");
        }
    }
    assert_eq!((host.held("app"), host.held("product")), (0, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_is_no_operator_reaches_the_shared_service_and_nothing_of_the_products() {
    let host = Host::start(PATIENT).await;
    let channel = host.channel(host.addr).await;
    let app = || signed("app", APP, ());
    for path in [
        "/inference.GRPCInferenceService/ModelInfer",
        "/inference.GRPCInferenceService/RepositoryModelLoad",
        "/inference.GRPCInferenceService/RepositoryModelUnload",
        "/op.video_engine.v1.VideoEngine/Analyse",
        "/op.video_engine.v1.VideoEngine/Cancel",
        "/op.video_engine.v1.VideoEngine/LoadModel",
    ] {
        assert_eq!(
            ask(&channel, path, app()).await,
            Code::PermissionDenied,
            "{path}"
        );
    }
    // the door lets the call through to the task layer, which finds no picture in it or has not built
    // its task, and the client's slot comes back
    for (method, code) in [
        ("Detect", Code::InvalidArgument),
        ("Text", Code::InvalidArgument),
        ("Segment", Code::Unimplemented),
    ] {
        let path = format!("/op.vision.v1beta1.VisionService/{method}");
        for call in 0..10 {
            let got = ask(&channel, &path, app()).await;
            assert_eq!(got, code, "{method} {call}");
        }
    }
    host.expect_held("app", 0).await;
    let ready = "/inference.GRPCInferenceService/ModelReady";
    assert_eq!(ask(&channel, ready, app()).await, Code::Ok);
    // its highest class is bulk
    for (class, code) in [
        ("live", Code::PermissionDenied),
        ("interactive", Code::PermissionDenied),
        ("bulk", Code::Ok),
        ("backfill", Code::Ok),
        ("Bulk", Code::InvalidArgument),
    ] {
        assert_eq!(
            ask(&channel, ready, with_class(app(), class)).await,
            code,
            "{class}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_with_one_slot_is_never_busy_when_it_calls_in_a_row() {
    let host = Host::start(PATIENT).await;
    let mut client = GrpcInferenceServiceClient::new(host.channel(host.addr).await);
    for call in 0..1000 {
        let outcome = if call % 2 == 0 {
            client.model_infer(quick()).await.map(drop)
        } else {
            match client.model_infer(broken()).await {
                Err(status) if status.code() == Code::InvalidArgument => Ok(()),
                other => Err(Status::internal(format!("{other:?}"))),
            }
        };
        assert!(outcome.is_ok(), "call {call}: {outcome:?}");
    }
    host.expect_held("product", 0).await;
    let text = host.metrics.render();
    let calls = |outcome: &str| {
        let series = format!(
            "op_frame_engine_client_calls_total{{client=\"product\",method=\"ModelInfer\",outcome=\"{outcome}\"}} "
        );
        text.lines()
            .find_map(|line| line.strip_prefix(&series).map(str::to_owned))
    };
    assert_eq!(calls("accepted").as_deref(), Some("1000"));
    assert_eq!(calls("busy"), None);
}

/// Starts a call that never ends by itself, on `channel`, and waits until it holds its slot.
async fn hold(host: &Host, channel: Channel) -> tokio::task::JoinHandle<Result<(), Status>> {
    let call = tokio::spawn(async move {
        let mut client = GrpcInferenceServiceClient::new(channel);
        client.model_infer(endless()).await.map(drop)
    });
    host.expect_held("product", 1).await;
    call
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_slot_comes_back_on_a_cancel_a_deadline_and_a_cut_connection() {
    let host = Host::start(PATIENT).await;
    let channel = host.channel(host.addr).await;
    for _ in 0..50 {
        let call = hold(&host, channel.clone()).await;
        let busy = GrpcInferenceServiceClient::new(channel.clone())
            .model_infer(quick())
            .await
            .expect_err("one call at a time");
        assert_eq!(busy.code(), Code::ResourceExhausted, "{busy}");
        call.abort();
        host.expect_held("product", 0).await;
    }
    let mut late = endless();
    late.set_timeout(Duration::from_millis(100));
    let status = GrpcInferenceServiceClient::new(channel)
        .model_infer(late)
        .await
        .expect_err("too late");
    assert!(
        matches!(status.code(), Code::Cancelled | Code::DeadlineExceeded),
        "{status}"
    );
    host.expect_held("product", 0).await;
    let wire = Wire::to(host.addr).await;
    let call = hold(&host, host.channel(wire.addr).await).await;
    wire.cut();
    host.expect_held("product", 0).await;
    call.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_caller_that_fell_silent_is_given_up_after_the_keepalive() {
    let quickly = Keepalive {
        interval: Duration::from_millis(300),
        timeout: Duration::from_millis(300),
    };
    let host = Host::start(quickly).await;
    // a caller that lives keeps its call however long nothing is said
    let lives = hold(&host, host.channel(host.addr).await).await;
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert!(!lives.is_finished() && host.held("product") == 1);
    lives.abort();
    host.expect_held("product", 0).await;
    let wire = Wire::to(host.addr).await;
    let call = hold(&host, host.channel(wire.addr).await).await;
    wire.silence();
    host.expect_held("product", 0).await;
    call.abort();
}

type Part = Result<Frame<Bytes>, std::io::Error>;
type Body = mpsc::Sender<Part>;

/// An HTTP/2 connection whose requests keep their body open.
struct Open {
    send: hyper::client::conn::http2::SendRequest<StreamBody<ReceiverStream<Part>>>,
    authority: String,
}

impl Open {
    async fn connect(host: &Host) -> Self {
        let socket = TcpStream::connect(host.addr).await.expect("connect");
        let (send, connection) =
            hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(socket))
                .await
                .expect("handshake");
        tokio::spawn(connection);
        Self {
            send,
            authority: host.addr.to_string(),
        }
    }

    /// Sends the head of a call and `first` of its body; the answer's `grpc-status` in the head.
    async fn call(&mut self, method: &str, secret: Option<&str>, first: Bytes) -> (String, Body) {
        let (body, frames) = mpsc::channel(4);
        body.send(Ok(Frame::data(first))).await.expect("open");
        let mut request = http::Request::post(format!(
            "http://{}/inference.GRPCInferenceService/{method}",
            self.authority
        ))
        .header("content-type", "application/grpc")
        .header("te", "trailers");
        if let Some(secret) = secret {
            request = request
                .header("op-client", "product")
                .header("authorization", format!("Bearer {secret}"));
        }
        let request = request
            .body(StreamBody::new(ReceiverStream::new(frames)))
            .expect("request");
        let answer = tokio::time::timeout(LIMIT, self.send.send_request(request))
            .await
            .expect("no answer while the body is open")
            .expect("an answer");
        let status = answer.headers()["grpc-status"].to_str().expect("ascii");
        (status.to_owned(), body)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refusal_comes_before_the_body_and_an_uncounted_call_cannot_send_much() {
    let host = Host::start(PATIENT).await;
    let mut open = Open::connect(&host).await;
    let start = Bytes::from_static(&[0]);
    for secret in [None, Some(APP)] {
        let (status, _body) = open.call("ModelInfer", secret, start.clone()).await;
        assert_eq!(status, "16");
    }
    let held = hold(&host, host.channel(host.addr).await).await;
    let (status, _body) = open.call("ModelInfer", Some(PRODUCT), start).await;
    assert_eq!(status, "8", "the slot is taken before the body");
    // the call for life takes no secret and no slot: a message of 1 MiB stops at 64 KiB, unanswered
    // bodies of the full message size would be memory anyone can take
    for (method, secret) in [("ServerLive", None), ("RepositoryIndex", Some(PRODUCT))] {
        let much = framed(&vec![0; 1024 * 1024]).slice(..128 * 1024);
        let (status, _body) = open.call(method, secret, much).await;
        assert_eq!(status, "8", "{method}");
    }
    held.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_published_port_speaks_tls_and_has_the_same_door() {
    let host = Host::start(PATIENT).await;
    let secure = host.secure().await;
    assert!(lets_in(&secure, "app", APP).await.expect("signed in"));
    let refused = lets_in(&secure, "app", PRODUCT).await.expect_err("wrong");
    assert_eq!(refused.code(), Code::Unauthenticated);
    // one table of slots behind both ports
    let held = hold(&host, host.channel(host.addr).await).await;
    let busy = GrpcInferenceServiceClient::new(secure)
        .model_infer(quick())
        .await
        .expect_err("the other port has the slot");
    assert_eq!(busy.code(), Code::ResourceExhausted);
    held.abort();
    let clear = Channel::from_shared(format!("http://{}", host.published)).expect("address");
    let clear = match clear.connect().await {
        Ok(channel) => lets_in(&channel, "app", APP).await.is_ok(),
        Err(_) => false,
    };
    assert!(!clear, "the published port answers without TLS");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_name_a_caller_sent_becomes_a_label() {
    let host = Host::start(PATIENT).await;
    let channel = host.channel(host.addr).await;
    for name in ["mallory", "app"] {
        let refused = lets_in(&channel, name, PRODUCT).await;
        assert!(refused.is_err());
    }
    ask(&channel, "/mallory.Service/Mallory", signed("app", APP, ())).await;
    let ready = "/inference.GRPCInferenceService/ModelReady";
    ask(&channel, ready, with_class(signed("app", APP, ()), "live")).await;
    let text = host.metrics.render();
    assert!(!text.to_lowercase().contains("mallory"), "{text}");
    for series in [
        "client=\"unknown\",method=\"ModelReady\",outcome=\"refused\"} 2",
        "client=\"unknown\",method=\"unknown\",outcome=\"refused\"} 1",
        "client=\"app\",method=\"ModelReady\",outcome=\"refused\"} 1",
    ] {
        assert!(text.contains(series), "{series}\n{text}");
    }
    for secret in [APP, PRODUCT] {
        assert!(!format!("{:?}", host.door).contains(secret));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_health_check_signs_in_and_a_broken_file_does_not_end_a_good_engine() {
    let host = Host::start(PATIENT).await;
    let (port, wait) = (host.addr.port(), Duration::from_secs(5));
    let clients = host.files.clients();
    let check = |file: Option<std::path::PathBuf>| async move {
        health::check(port, wait, file.as_deref()).await
    };
    assert_eq!(check(Some(clients.clone())).await, Ok(true));
    let unsigned = check(None).await.expect_err("nobody signed in");
    assert!(unsigned.contains("ModelReady"), "{unsigned}");
    host.files.write("clients.toml", "[[client]]\nname = ");
    assert_eq!(check(Some(clients.clone())).await, Ok(true), "it lives");
    let gone = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let nobody = gone.local_addr().expect("address").port();
    drop(gone);
    let dead = health::check(nobody, wait, Some(&clients)).await;
    assert!(dead.expect_err("no engine").contains("no engine"));
}

/// The engine that waits out a failed start: its door, its clients read again by a signal, and by a
/// signal that came before the door was there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_held_front_has_the_door_and_survives_a_hang_up() {
    const NEW: &str = "a-new-secret-of-thirty-two-bytes-or-more";
    let hangup = Hangup::catch().expect("a handler");
    let files = Files::new();
    let door = Door::open(Some(files.clients()), &DoorMetrics::default()).expect("clients");
    // the signal comes while nothing listens for it yet; no look at the file but the signal's
    files.write("app.secret", NEW);
    hang_up(process::id());
    let hour = Duration::from_secs(3600);
    hangup.watch(door.clone(), hour);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("address");
    let (front, serve) = config(PATIENT);
    let held = tokio::spawn(async move {
        refused::hold(
            Ports::inner(listener),
            &door,
            door_host::vision(),
            front,
            serve,
            "it broke",
            hour,
        )
        .await
    });
    let channel = channel(addr).await;
    expect_code(&channel, "app", NEW, Code::Ok).await;
    assert_eq!(
        lets_in(&channel, "app", APP).await.map_err(|s| s.code()),
        Err(Code::Unauthenticated)
    );
    let mut client = GrpcInferenceServiceClient::new(channel.clone());
    let live = client.server_live(ServerLiveRequest {}).await;
    assert!(live.expect("no secret").into_inner().live);
    let unsigned = client
        .repository_index(RepositoryIndexRequest::default())
        .await
        .expect_err("nobody");
    assert_eq!(unsigned.code(), Code::Unauthenticated);
    assert!(!unsigned.message().contains("it broke"), "{unsigned}");
    let told = client
        .repository_index(signed("app", NEW, RepositoryIndexRequest::default()))
        .await
        .expect_err("held");
    assert!(told.message().contains("it broke"), "{told}");
    files.drop_app();
    hang_up(process::id());
    expect_code(&channel, "app", NEW, Code::Unauthenticated).await;
    assert!(!held.is_finished());
    held.abort();
}

/// In a process of its own: a SIGHUP another test sends to this one would do the work of the look.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_secret_that_was_swapped_is_seen_without_a_signal_and_calls_in_flight_still_count() {
    const NEW: &str = "a-new-secret-of-thirty-two-bytes-or-more";
    let files = Files::new();
    let clients = files.clients();
    let mut engine = Process::start(
        &files.path(""),
        &[("OP_FRAME_ENGINE_CLIENTS_FILE", &clients)],
    );
    let addr = engine.addr;
    assert!(engine.listens(addr).await, "{}", engine.log());
    let channel = channel(addr).await;
    let mut client = GrpcInferenceServiceClient::new(channel.clone());
    let mut holding = client.clone();
    // asked again while the probe below has the one slot
    let held = tokio::spawn(async move {
        while let Err(status) = holding.model_infer(endless()).await {
            assert_eq!(status.code(), Code::ResourceExhausted, "{status}");
        }
    });
    let end = std::time::Instant::now() + LIMIT;
    while client.model_infer(quick()).await.is_ok() {
        assert!(std::time::Instant::now() < end, "the held call has no slot");
    }
    files.write("app.secret", NEW);
    expect_code(&channel, "app", NEW, Code::Ok).await;
    let old = lets_in(&channel, "app", APP).await;
    assert_eq!(old.map_err(|s| s.code()), Err(Code::Unauthenticated));
    let busy = client.model_infer(quick()).await.expect_err("still held");
    assert_eq!(busy.code(), Code::ResourceExhausted, "{busy}");
    assert!(!held.is_finished());
    held.abort();
}

/// The engine's own process while it loads its models: many, with long configs, stand for a load of
/// minutes. SIGHUP there must not end it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hang_up_during_the_model_loads_does_not_end_the_engine() {
    const CONFIG: &str = "platform: \"op_native\"\nmax_batch_size: 4\n\
        input [ { name: \"images\" data_type: TYPE_UINT8 dims: [ 3, 8, 8 ] } ]\n\
        output [ { name: \"output0\" data_type: TYPE_FP32 dims: [ 5 ] } ]\n\
        dynamic_batching { preferred_batch_size: [ 2 ] max_queue_delay_microseconds: 100 }\n\
        instance_group [ { count: 1 kind: KIND_GPU } ]\n";
    let files = Files::new();
    let models = files.path("models");
    let names: Vec<String> = (0..200).map(|n| format!("held_{n}")).collect();
    for name in &names {
        std::fs::create_dir_all(models.join(name).join("1")).expect("a version");
        let config = format!("name: \"{name}\"\n{CONFIG}{}", "# nothing\n".repeat(4000));
        std::fs::write(models.join(name).join("config.pbtxt"), config).expect("the config");
    }
    let mut engine = Process::start(
        &files.path(""),
        &[
            ("OP_FRAME_ENGINE_CLIENTS_FILE", &files.clients()),
            ("OP_FRAME_ENGINE_MODEL_DIR", &models),
            ("OP_FRAME_ENGINE_PRELOAD", Path::new(&names.join(","))),
        ],
    );
    let opened = within(LIMIT, || engine.log().contains("every call signs in")).await;
    assert!(opened, "{}", engine.log());
    engine.hang_up();
    assert!(
        TcpStream::connect(engine.addr).await.is_err(),
        "the loads were over before the signal: this proves nothing"
    );
    let addr = engine.addr;
    assert!(engine.listens(addr).await, "{}", engine.log());
    let channel = channel(addr).await;
    expect_code(&channel, "app", APP, Code::Ok).await;
    // a broken file keeps the clients and says why, without its text
    files.write(
        "clients.toml",
        &format!("[[client]]\nname = \"app\"\nsecret_file = {PRODUCT}\n"),
    );
    engine.hang_up();
    let said = within(LIMIT, || {
        engine.log().contains("the clients stay as they were")
    })
    .await;
    assert!(said && engine.lives(), "{}", engine.log());
    expect_code(&channel, "app", APP, Code::Ok).await;
    let log = engine.log();
    assert!(!log.contains(PRODUCT) && !log.contains(APP), "{log}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_engine_without_a_clients_file_is_on_loopback_alone_and_says_so_once() {
    let files = Files::new();
    let folder = files.path("");
    let mut alone = Process::start(&folder, &[]);
    let addr = alone.addr;
    assert!(alone.listens(addr).await, "{}", alone.log());
    // all of 127.0.0.0/8 is this host: a socket on every address answers here, one on 127.0.0.1 does not
    let mut other = addr;
    other.set_ip([127, 0, 0, 2].into());
    assert!(TcpStream::connect(other).await.is_err());
    let channel = channel(addr).await;
    let ready = "/inference.GRPCInferenceService/ModelReady";
    assert_eq!(ask(&channel, ready, Request::new(())).await, Code::Ok);
    let answer = GrpcInferenceServiceClient::new(channel)
        .model_infer(quick().into_inner())
        .await;
    assert!(answer.is_ok(), "{answer:?}");
    alone.hang_up();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(alone.lives());
    assert_eq!(alone.log().matches("no clients file").count(), 1);
    drop(alone);
    let clients = files.clients();
    let mut shared = Process::start(&folder, &[("OP_FRAME_ENGINE_CLIENTS_FILE", &clients)]);
    other.set_port(shared.addr.port());
    assert!(shared.listens(other).await, "{}", shared.log());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_engine_published_in_the_clear_or_with_a_bad_clients_file_does_not_start() {
    let files = Files::new();
    let clients = files.clients();
    let open = files.path("open.toml");
    std::fs::copy(&clients, &open).expect("copied");
    std::fs::set_permissions(&open, std::os::unix::fs::PermissionsExt::from_mode(0o644))
        .expect("the mode");
    let (port, on) = (Path::new("8003"), Path::new("0.0.0.0"));
    for (env, says) in [
        (
            vec![
                ("OP_FRAME_ENGINE_CLIENTS_FILE", clients.as_path()),
                ("OP_FRAME_ENGINE_PUBLISHED_PORT", port),
                ("OP_FRAME_ENGINE_PUBLISHED_ON", on),
            ],
            "not published on loopback",
        ),
        (
            vec![("OP_FRAME_ENGINE_CLIENTS_FILE", open.as_path())],
            "others can read or write it",
        ),
    ] {
        let mut engine = Process::start(&files.path(""), &env);
        assert!(within(LIMIT, || !engine.lives()).await, "it runs: {says}");
        assert!(engine.log().contains(says), "{}", engine.log());
        let ended = engine.child.wait().expect("ended");
        assert_eq!(ended.code(), Some(1));
    }
}

/// The trailers of an answer are what frees the slot, so an answer of a served call has them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answered_call_still_ends_in_trailers_through_the_door() {
    let host = Host::start(PATIENT).await;
    let mut open = Open::connect(&host).await;
    let (body, frames) = mpsc::channel(4);
    let message = framed(&quick().into_inner().encode_to_vec());
    body.send(Ok(Frame::data(message))).await.expect("open");
    drop(body);
    let request = http::Request::post(format!(
        "http://{}/inference.GRPCInferenceService/ModelInfer",
        host.addr
    ))
    .header("content-type", "application/grpc")
    .header("te", "trailers")
    .header("op-client", "product")
    .header("authorization", format!("Bearer {PRODUCT}"))
    .body(StreamBody::new(ReceiverStream::new(frames)))
    .expect("request");
    let answer = open.send.send_request(request).await.expect("an answer");
    assert!(!answer.headers().contains_key("grpc-status"));
    let whole = answer.into_body().collect().await.expect("the body");
    assert_eq!(whole.trailers().expect("trailers")["grpc-status"], "0");
    assert!(!whole.to_bytes().is_empty());
    host.expect_held("product", 0).await;
}

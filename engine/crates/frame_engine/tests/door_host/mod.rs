//! An engine over the stub behind the door, its clients file, and the ways a caller goes away.

use std::fs;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use bytes::{BufMut, Bytes, BytesMut};
use frame_engine::front::door::Door;
use frame_engine::front::vision::Vision;
use frame_engine::front::{
    Front, FrontConfig, FrontHandle, Keepalive, Ports, PublishedListener, ServeConfig,
};
use frame_engine::metrics::Metrics;
use frame_engine::pipeline::Pipeline;
use frame_engine::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use frame_engine::proto::model_infer_request::InferInputTensor;
use frame_engine::proto::{ModelInferRequest, ModelReadyRequest};
use frame_engine::settings::Settings;
use frame_engine::stub::StubPipeline;
use frame_engine::wire::bytes_tensor::pack;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Identity, ServerTlsConfig};
use tonic::{Code, Request, Status};

const FRAME: &str = r#"{"version": 1, "branches": ["detect"], "detector": {"model": "d", "input_size": 640, "letterbox_fill": 114}}"#;
/// The secrets of the clients; each names its client, so a log line that holds one is found.
pub const PRODUCT: &str = "product-secret-of-thirty-two-bytes-or-more";
pub const APP: &str = "app-secret-that-is-thirty-two-bytes-or-more";
/// The longest any wait of these tests lasts: on a host at four times its cores the engine's process took
/// over 20 s to listen.
pub const LIMIT: Duration = Duration::from_secs(90);

/// A clients file: `product`, an operator with one call in flight, and `app`, a bulk client with two.
pub struct Files {
    folder: TempDir,
    /// The mounts of `app`, as TOML writes a list.
    mounts: &'static str,
    /// The calls `app` may have in flight.
    places: u32,
}

impl Files {
    pub fn new() -> Self {
        Self::mounting("[]")
    }

    /// The files of an `app` that reads under `mounts`.
    pub fn mounting(mounts: &'static str) -> Self {
        let folder = tempfile::tempdir().expect("a folder");
        let files = Self {
            folder,
            mounts,
            places: 2,
        };
        files.write("product.secret", PRODUCT);
        files.write("app.secret", APP);
        files.allowing(2)
    }

    fn table(&self) -> String {
        format!(
            "[[client]]\nname = \"product\"\nsecret_file = \"{}\"\nmax_class = \"live\"\n\
             max_in_flight = 1\nmounts = [\"landing\"]\noperator = true\n\n\
             [[client]]\nname = \"app\"\nsecret_file = \"{}\"\nmax_class = \"bulk\"\n\
             max_in_flight = {}\nmounts = {}\noperator = false\n",
            self.path("product.secret").display(),
            self.path("app.secret").display(),
            self.places,
            self.mounts
        )
    }

    /// The files of an `app` that may have `places` calls in flight.
    pub fn allowing(mut self, places: u32) -> Self {
        self.places = places;
        self.write("clients.toml", &self.table());
        self
    }

    pub fn clients(&self) -> PathBuf {
        self.path("clients.toml")
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.folder.path().join(name)
    }

    /// Puts `text` in the file `name` in one step, as an orchestrator swaps a mounted secret.
    pub fn write(&self, name: &str, text: &str) {
        let new = self.path("new");
        fs::write(&new, text).expect("written");
        fs::set_permissions(&new, fs::Permissions::from_mode(0o440)).expect("the mode");
        fs::rename(&new, self.path(name)).expect("in place");
    }

    /// Leaves `product` alone in the file.
    pub fn drop_app(&self) {
        let table = self.table();
        let product = table.split("\n\n").next().expect("two clients");
        self.write("clients.toml", product);
    }
}

pub fn config(keepalive: Keepalive) -> (FrontConfig, ServeConfig) {
    let front = FrontConfig {
        max_in_flight: 16,
        request_deadline_seconds: 60.0,
    };
    let serve = ServeConfig {
        max_message_mib: 8,
        drain: Duration::from_millis(200),
        keepalive,
    };
    (front, serve)
}

/// A keepalive no test waits for.
pub const PATIENT: Keepalive = Keepalive {
    interval: Duration::from_secs(600),
    timeout: Duration::from_secs(600),
};

/// The engine under test, on two ports; the published one has a certificate.
pub struct Host {
    pub files: Files,
    pub addr: SocketAddr,
    pub published: SocketAddr,
    pub metrics: Arc<Metrics>,
    pub door: Door,
    certificate: String,
}

/// The task layer of an engine with no model, under the product's defaults.
pub fn vision() -> Arc<Vision> {
    let settings = Settings::from_lookup(&|_| None).expect("the defaults");
    Arc::new(Vision::from_settings(&settings, &|_| None).expect("the defaults"))
}

impl Host {
    pub async fn start(keepalive: Keepalive) -> Self {
        Self::over(Files::new(), keepalive, |metrics, config| {
            let stub = Arc::new(StubPipeline::new(None));
            let (front, handle) = Front::new(stub, metrics, config);
            (front.with_vision(vision()), handle)
        })
        .await
    }

    /// The front `build` makes, behind the door of `files`.
    pub async fn over<P: Pipeline>(
        files: Files,
        keepalive: Keepalive,
        build: impl FnOnce(Arc<Metrics>, FrontConfig) -> (Front<P>, FrontHandle<P>),
    ) -> Self {
        let metrics = Metrics::new();
        let door = Door::open(Some(files.clients()), &metrics.door).expect("the clients");
        let bind = || TcpListener::bind("127.0.0.1:0");
        let (inner, outer) = (bind().await.expect("bind"), bind().await.expect("bind"));
        let addr = inner.local_addr().expect("address");
        let published = outer.local_addr().expect("address");
        op_config::install_tls_provider();
        let made = rcgen::generate_simple_self_signed(vec!["localhost".to_owned()])
            .expect("a certificate");
        let certificate = made.cert.pem();
        let identity = Identity::from_pem(&certificate, made.signing_key.serialize_pem());
        let ports = Ports {
            inner,
            published: Some(PublishedListener {
                listener: outer,
                tls: Some(ServerTlsConfig::new().identity(identity)),
            }),
        };
        let (front, serve) = config(keepalive);
        let (service, handle) = build(Arc::clone(&metrics), front);
        let served = door.clone();
        tokio::spawn(async move {
            let never = std::future::pending();
            frame_engine::front::serve(ports, &served, service, handle, serve, never)
                .await
                .expect("serves");
        });
        Self {
            files,
            addr,
            published,
            metrics,
            door,
            certificate,
        }
    }

    pub async fn channel(&self, addr: SocketAddr) -> Channel {
        channel(addr).await
    }

    /// A TLS connection to the published port.
    pub async fn secure(&self) -> Channel {
        let tls = ClientTlsConfig::new()
            .ca_certificate(Certificate::from_pem(&self.certificate))
            .domain_name("localhost");
        Channel::from_shared(format!("https://{}", self.published))
            .expect("address")
            .tls_config(tls)
            .expect("tls")
            .connect()
            .await
            .expect("connect")
    }

    /// The calls of `client` in flight, as a scrape reads them.
    pub fn held(&self, client: &str) -> u32 {
        let series = format!("op_frame_engine_client_in_flight{{client=\"{client}\"}} ");
        self.metrics
            .render()
            .lines()
            .find_map(|line| line.strip_prefix(&series)?.parse().ok())
            .unwrap_or_else(|| panic!("no series {series}"))
    }

    /// Waits, bounded, until `client` holds `count` calls.
    pub async fn expect_held(&self, client: &str, count: u32) {
        assert!(
            within(LIMIT, || self.held(client) == count).await,
            "{client} holds {} calls, not {count}",
            self.held(client)
        );
    }
}

/// Whether `is` holds before `limit` is over.
pub async fn within(limit: Duration, mut is: impl FnMut() -> bool) -> bool {
    let end = tokio::time::Instant::now() + limit;
    while !is() {
        if tokio::time::Instant::now() > end {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    true
}

pub async fn channel(addr: SocketAddr) -> Channel {
    Channel::from_shared(format!("http://{addr}"))
        .expect("address")
        .connect()
        .await
        .expect("connect")
}

/// `message` signed as `name` with `secret`.
pub fn signed<T>(name: &str, secret: &str, message: T) -> Request<T> {
    let mut request = Request::new(message);
    let metadata = request.metadata_mut();
    let ascii = |text: String| text.parse().expect("ascii");
    metadata.insert("authorization", ascii(format!("Bearer {secret}")));
    metadata.insert("op-client", ascii(name.to_owned()));
    request
}

/// Whether the engine on `channel` lets `name` with `secret` in, asked with a call that costs nothing.
pub async fn lets_in(channel: &Channel, name: &str, secret: &str) -> Result<bool, Status> {
    GrpcInferenceServiceClient::new(channel.clone())
        .model_ready(signed(
            name,
            secret,
            ModelReadyRequest {
                name: "frame_engine".to_owned(),
                version: String::new(),
            },
        ))
        .await
        .map(|answer| answer.into_inner().ready)
}

/// Waits, bounded, until the engine answers `name` with `secret` as `code` says.
pub async fn expect_code(channel: &Channel, name: &str, secret: &str, code: Code) {
    let end = tokio::time::Instant::now() + LIMIT;
    loop {
        let got = match lets_in(channel, name, secret).await {
            Ok(_) => Code::Ok,
            Err(status) => status.code(),
        };
        if got == code {
            return;
        }
        assert!(
            tokio::time::Instant::now() < end,
            "{name}: {got:?}, not {code:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A photo for the stub: `script` steers it (`stub:hold_ms=...`), `plan` may be broken.
fn photo(script: &str, plan: &str) -> ModelInferRequest {
    let mut request = ModelInferRequest {
        model_name: "frame_engine".to_owned(),
        ..Default::default()
    };
    for (name, value) in [("image", script.as_bytes()), ("plan", plan.as_bytes())] {
        request.inputs.push(InferInputTensor {
            name: name.to_owned(),
            datatype: "BYTES".to_owned(),
            shape: vec![1],
            ..Default::default()
        });
        request.raw_input_contents.push(pack(&[value]));
    }
    request
}

/// A photo that is answered at once.
pub fn quick() -> Request<ModelInferRequest> {
    signed("product", PRODUCT, photo("x", FRAME))
}

/// A photo that is refused for its bounds.
pub fn broken() -> Request<ModelInferRequest> {
    signed("product", PRODUCT, photo("x", "{"))
}

/// A photo the stub holds far longer than any test waits.
pub fn endless() -> Request<ModelInferRequest> {
    signed("product", PRODUCT, photo("stub:hold_ms=600000", FRAME))
}

/// `message` as the one frame of a gRPC body.
pub fn framed(message: &[u8]) -> Bytes {
    let mut out = BytesMut::with_capacity(5 + message.len());
    out.put_u8(0);
    out.put_u32(u32::try_from(message.len()).expect("small"));
    out.put_slice(message);
    out.freeze()
}

/// A port for a process that binds it later, below the range the kernel takes for port 0 and for outgoing
/// connections (32768 and up). From that range another test's listener got the port while a slow engine
/// started, and this test then talked to it. The process number keeps two tests apart.
fn free_port() -> SocketAddr {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let first = std::process::id().wrapping_mul(8);
    std::iter::repeat_with(|| first.wrapping_add(NEXT.fetch_add(1, Ordering::Relaxed)))
        .take(12_000)
        .map(|n| SocketAddr::from(([127, 0, 0, 1], (20_000 + n % 12_000) as u16)))
        .find(|addr| std::net::TcpListener::bind(addr).is_ok())
        .expect("a free port")
}

/// The engine's binary, ended with the test.
pub struct Process {
    pub child: std::process::Child,
    pub addr: SocketAddr,
    log: PathBuf,
}

impl Process {
    /// Starts the stub engine with `env` on a free port, its log in `folder`.
    pub fn start(folder: &Path, env: &[(&str, &Path)]) -> Self {
        let (addr, metrics) = (free_port(), free_port());
        let log = folder.join("engine.log");
        let child = std::process::Command::new(env!("CARGO_BIN_EXE_op-frame-engine"))
            .args(["--pipeline", "stub"])
            .env_clear()
            .env("OP_FRAME_ENGINE_PORT", addr.port().to_string())
            .env("OP_FRAME_ENGINE_METRICS_PORT", metrics.port().to_string())
            .envs(env.iter().copied())
            .stderr(fs::File::create(&log).expect("the log"))
            .spawn()
            .expect("starts");
        Self { child, addr, log }
    }

    pub fn log(&self) -> String {
        fs::read_to_string(&self.log).expect("the log")
    }

    /// Whether the process still runs.
    pub fn lives(&mut self) -> bool {
        self.child.try_wait().expect("its state").is_none()
    }

    /// SIGHUP to this process.
    pub fn hang_up(&self) {
        hang_up(self.child.id());
    }

    /// Waits, bounded, until `addr` accepts a connection.
    pub async fn listens(&mut self, addr: SocketAddr) -> bool {
        let end = tokio::time::Instant::now() + LIMIT;
        while tokio::time::Instant::now() < end && self.lives() {
            if TcpStream::connect(addr).await.is_ok() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        false
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Sends SIGHUP to `process`.
pub fn hang_up(process: u32) {
    let sent = std::process::Command::new("kill")
        .args(["-HUP", &process.to_string()])
        .status()
        .expect("kill runs");
    assert!(sent.success());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Link {
    Open,
    Silent,
    Cut,
}

/// A TCP forwarder between caller and engine that can be cut, or fall silent with its sockets open.
pub struct Wire {
    pub addr: SocketAddr,
    link: watch::Sender<Link>,
}

impl Wire {
    pub async fn to(server: SocketAddr) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("address");
        let (link, watched) = watch::channel(Link::Open);
        tokio::spawn(async move {
            // one connection only: a caller that reconnects finds nobody
            let (near, _) = listener.accept().await.expect("accept");
            let far = TcpStream::connect(server).await.expect("upstream");
            let (near_read, near_write) = near.into_split();
            let (far_read, far_write) = far.into_split();
            tokio::spawn(forward(near_read, far_write, watched.clone()));
            tokio::spawn(forward(far_read, near_write, watched));
        });
        Self { addr, link }
    }

    /// Closes both sockets, as a caller that died.
    pub fn cut(&self) {
        self.link.send_replace(Link::Cut);
    }

    /// Stops forwarding and keeps the sockets, as a cable pulled out.
    pub fn silence(&self) {
        self.link.send_replace(Link::Silent);
    }
}

async fn forward(
    mut from: tokio::net::tcp::OwnedReadHalf,
    mut to: tokio::net::tcp::OwnedWriteHalf,
    mut link: watch::Receiver<Link>,
) {
    let mut buffer = vec![0; 64 * 1024];
    loop {
        tokio::select! {
            read = from.read(&mut buffer) => match read {
                Ok(0) | Err(_) => return,
                Ok(n) => if to.write_all(&buffer[..n]).await.is_err() { return },
            },
            changed = link.changed() => {
                if changed.is_err() {
                    return;
                }
                let now = *link.borrow();
                match now {
                    Link::Open => {}
                    Link::Cut => return,
                    Link::Silent => std::future::pending().await,
                }
            }
        }
    }
}

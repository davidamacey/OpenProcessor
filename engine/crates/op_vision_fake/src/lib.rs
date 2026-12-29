//! A fake engine of `op.vision.v1beta1`: the whole contract with no card and no model.
//!
//! Every answer is a pure function of the image's bytes (or the text) and of the spec, so a test
//! gets the same answer to the same request. It never opens an image and it shares no code with the
//! real engine's wire layer, so it cannot inherit one of its defects.
//!
//! `SegmentPrompt` answers a real mask as run lengths: for points an ellipse around the first point on
//! the object, less a disc at every point that is not; for a box or for words an ellipse inside the box.
//! Whether a prompt may hold a box is `FakeConfig::limits.max_prompt_boxes`.
//!
//! An image or a clip that starts with `fake:` steers it, with words separated by spaces, commas or
//! newlines (a NUL ends them):
//!
//! | word | effect |
//! |---|---|
//! | `fail=REASON` | the call is refused with that reason of the contract |
//! | `hold_ms=N` | the work takes N ms, so that a deadline can be tested |
//! | `corrupt` | the image is one the engine cannot read |
//! | `cut_ms=N` | the clip has no frame that decodes from N ms on |
//!
//! | Module | Concern |
//! |---|---|
//! | `auth` | the caller from the metadata, its class and its calls in flight |
//! | `service` | the gRPC service: one generic path for the unary calls |
//! | `video`, `sampling` | the `AnalyzeVideo` stream; what a clip shows and which frames are answered |
//! | `bounds`, `validate` | what a request may hold and name |
//! | `answers`, `analyze`, `replies`, `capabilities`, `models` | the deterministic answers |
//! | `masks` | the answers of `SegmentPrompt`: candidates, their masks and outlines |
//! | `errors`, `oversize`, `clock` | refusals, the message limit, the deadline |
#![forbid(unsafe_code)]

/// Whether the planted defect is on. Without the `test-support` feature it never is.
#[cfg(feature = "test-support")]
macro_rules! planted {
    ($state:expr, $defect:ident) => {
        ($state.defect == Some($crate::Defect::$defect))
    };
}
/// Whether the planted defect is on. Without the `test-support` feature it never is.
#[cfg(not(feature = "test-support"))]
macro_rules! planted {
    ($state:expr, $defect:ident) => {{
        let _ = &$state;
        false
    }};
}

mod analyze;
mod answers;
mod auth;
mod bounds;
mod capabilities;
mod clock;
#[cfg(feature = "test-support")]
mod defect;
mod errors;
mod masks;
mod models;
mod oversize;
mod replies;
mod sampling;
mod service;
mod source;
mod steer;
mod validate;
mod video;

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use op_vision_proto::limits::{MAX_CHUNK_BYTES, MAX_PROMPT_POINTS, MAX_RESULTS_PER_IMAGE};
use op_vision_proto::metadata::QueueClass;
use op_vision_proto::v1beta1::Limits;
use op_vision_proto::v1beta1::vision_service_server::VisionServiceServer;
use tokio::net::TcpListener;
use tonic::service::interceptor::InterceptedService;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;
use tower::util::MapResponseLayer;

#[cfg(feature = "test-support")]
pub use defect::Defect;

/// The mount the binary gives every client.
pub const DEMO_MOUNT: &str = "photos";
/// The one file the binary pretends to hold under [`DEMO_MOUNT`].
pub const DEMO_KEY: &str = "photos/sample.jpg";
/// The size of [`DEMO_KEY`].
pub const DEMO_KEY_BYTES: i64 = 1024;

const DEMO_MAX_IN_FLIGHT: u32 = 8;

/// One caller the fake knows.
#[derive(Clone)]
pub struct ClientConfig {
    /// The value of the `op-client` metadata.
    pub name: String,
    /// The secret it sends as `authorization: Bearer`.
    pub secret: String,
    /// The most urgent queue class it may ask for.
    pub max_class: QueueClass,
    /// Its calls in flight at one time.
    pub max_in_flight: u32,
    /// The mounts it may begin a key with, each whole. Empty: bytes only.
    pub mounts: Vec<String>,
    /// Whether it may make the repository calls of the tensor layer.
    pub operator: bool,
}

impl ClientConfig {
    /// A client of the class `bulk` with [`DEMO_MOUNT`] and eight calls in flight.
    pub fn new(name: impl Into<String>, secret: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            secret: secret.into(),
            max_class: QueueClass::Bulk,
            max_in_flight: DEMO_MAX_IN_FLIGHT,
            mounts: vec![DEMO_MOUNT.to_owned()],
            operator: false,
        }
    }
}

/// A file the fake pretends to hold.
#[derive(Debug, Clone)]
pub struct HeldKey {
    /// The key, with its mount as the first part.
    pub key: String,
    /// Its size.
    pub size_bytes: i64,
}

/// What a fake is started with.
#[derive(Clone)]
pub struct FakeConfig {
    /// The callers. With none, every call is refused.
    pub clients: Vec<ClientConfig>,
    /// The live limits, as the capabilities answer them. `max_message_bytes` is also the limit of
    /// the server's messages.
    pub limits: Limits,
    /// The files that "exist".
    pub keys: Vec<HeldKey>,
    /// A planted defect.
    #[cfg(feature = "test-support")]
    pub defect: Option<Defect>,
}

impl FakeConfig {
    /// The default limits and the demo file.
    pub fn new(clients: Vec<ClientConfig>) -> Self {
        Self {
            clients,
            limits: default_limits(),
            keys: vec![HeldKey {
                key: DEMO_KEY.to_owned(),
                size_bytes: DEMO_KEY_BYTES,
            }],
            #[cfg(feature = "test-support")]
            defect: None,
        }
    }
}

fn default_limits() -> Limits {
    let seconds = |seconds| Some(prost_types::Duration { seconds, nanos: 0 });
    let names = |names: &[&str]| names.iter().copied().map(str::to_owned).collect();
    Limits {
        max_message_bytes: 16 * 1024 * 1024,
        max_image_bytes: 15 * 1024 * 1024,
        max_image_pixels: 100_000_000,
        max_clip_bytes: 200_000_000,
        max_chunk_bytes: MAX_CHUNK_BYTES as i32,
        max_video_frames: 10_000,
        max_text_images: 16,
        max_texts: 64,
        max_score_images: 16,
        default_deadline: seconds(30),
        max_deadline: seconds(300),
        image_formats: names(&["jpeg", "png"]),
        video_containers: names(&["mp4", "mov", "webm", "matroska"]),
        video_codecs: names(&["h264", "hevc", "vp9", "av1"]),
        max_detections: MAX_RESULTS_PER_IMAGE as i32,
        max_prompt_points: MAX_PROMPT_POINTS as i32,
        // As the engine's first model: words and points, no box.
        max_prompt_boxes: 0,
    }
}

/// What the running fake reads.
pub(crate) struct State {
    pub(crate) limits: Limits,
    pub(crate) keys: Vec<HeldKey>,
    /// Calls answered so far; only a planted defect mixes it into an answer.
    pub(crate) calls: AtomicU64,
    #[cfg(feature = "test-support")]
    pub(crate) defect: Option<Defect>,
}

/// Serves the fake on `listener` until `shutdown` completes. It is the only way to get a running
/// fake, so the message limit, the sign-in check and the oversize mapping cannot be left out.
///
/// # Errors
///
/// The gRPC server fails while serving.
pub async fn serve(
    config: FakeConfig,
    listener: TcpListener,
    shutdown: impl Future<Output = ()>,
) -> Result<(), tonic::transport::Error> {
    let limit = usize::try_from(config.limits.max_message_bytes).unwrap_or(usize::MAX);
    let longest = clock::longest(&config.limits);
    let keep_out_of_range = planted!(config, DecodeLimitOutOfRange);
    let state = Arc::new(State {
        limits: config.limits,
        keys: config.keys,
        calls: AtomicU64::new(0),
        #[cfg(feature = "test-support")]
        defect: config.defect,
    });
    let auth = auth::Auth::new(config.clients, Arc::clone(&state));
    let server = VisionServiceServer::new(service::Fake { state })
        .max_decoding_message_size(limit)
        .max_encoding_message_size(limit);
    let refusal = oversize::headers();
    Server::builder()
        .timeout(longest)
        .layer(MapResponseLayer::new(
            move |response: http::Response<tonic::body::Body>| {
                if keep_out_of_range {
                    response
                } else {
                    oversize::remap(response, &refusal)
                }
            },
        ))
        .add_service(InterceptedService::new(server, auth))
        .serve_with_incoming_shutdown(
            // tonic sets it only on a socket it bound itself; without it each answer waits 40 ms
            TcpIncoming::from(listener).with_nodelay(Some(true)),
            shutdown,
        )
        .await
}

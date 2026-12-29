//! Protocol version 1 as a client: one unary `ModelInfer` per photo to the model `frame_engine`,
//! the inputs `image` and `plan` (and `derived` for a run with `--derived-dir`; BYTES, one element each, in `raw_input_contents`, an element
//! being a 4-byte little-endian length and its bytes), no `outputs` filter (as the API sends,
//! so the answer is the whole answer), and the answer read for `status`, `decode_route` and
//! `branch_status` (`contracts/json/frame_engine_v1.json`; `src/clients/frame_engine.py`).
//!
//! The channels carry the API's settings (`ENGINE_CHANNEL_OPTIONS`): HTTP/2 keepalive every 30 s
//! with a 10 s timeout, also idle; 1 MiB stream and 2 MiB connection receive windows; no adaptive
//! window; 512 MiB messages both ways
//! (<https://docs.rs/tonic/0.14.9/tonic/transport/channel/struct.Endpoint.html>). No retry: a
//! refusal is a result, not something to hide behind a second try. To an engine with a door every
//! call carries the sign-in of `op_engine_client::sign_in`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use op_engine_client::codec::{pack_bytes, unpack_bytes};
use op_engine_client::{Credentials, SignIn};
use serde_json::Value;
use tonic::service::interceptor::InterceptedService;
use tonic::transport::{Channel, Endpoint};

use crate::answers::Digests;
use crate::exchange::{Exchange, Outcome, Reply};
use crate::list::sha256_hex;
use crate::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use crate::proto::model_infer_request::InferInputTensor;
use crate::proto::{ModelInferRequest, ModelInferResponse, ModelReadyRequest, ServerReadyRequest};

/// A gRPC client of one HTTP/2 connection to the engine or the model server; cloning it shares the connection.
pub type Client = GrpcInferenceServiceClient<InterceptedService<Channel, SignIn>>;

/// The model name and version of protocol version 1.
pub const MODEL: &str = "frame_engine";
const MIB: usize = 1 << 20;
/// `ENGINE_CHANNEL_OPTIONS`' message limit, both ways.
const MAX_MESSAGE_BYTES: usize = 512 * MIB;

/// `host:port` as an `<http://`> URI; a URI with a scheme is kept.
pub fn endpoint_uri(url: &str) -> String {
    if url.contains("://") {
        url.to_string()
    } else {
        format!("http://{url}")
    }
}

/// Open `channels` connections to `url`, each its own HTTP/2 connection, signing every call in as
/// `credentials`; `None` sends no sign-in entry.
///
/// # Errors
///
/// Returns `Err` when `channels` is 0, the URL is not a valid URI, or a connection is not made within `timeout`.
pub async fn connect(
    url: &str,
    channels: usize,
    timeout: Duration,
    credentials: Option<&Credentials>,
) -> Result<Vec<Client>, String> {
    if channels == 0 {
        return Err("at least one channel is needed".into());
    }
    let endpoint = Endpoint::from_shared(endpoint_uri(url))
        .map_err(|e| format!("{url}: {e}"))?
        .tcp_nodelay(true)
        .http2_keep_alive_interval(Duration::from_secs(30))
        .keep_alive_timeout(Duration::from_secs(10))
        .keep_alive_while_idle(true)
        .initial_stream_window_size(u32::try_from(MIB).ok())
        .initial_connection_window_size(u32::try_from(2 * MIB).ok())
        .http2_adaptive_window(false)
        .connect_timeout(timeout);
    let sign_in = SignIn::from(credentials.cloned());
    let mut clients = Vec::with_capacity(channels);
    for _ in 0..channels {
        let channel = endpoint
            .connect()
            .await
            .map_err(|e| format!("cannot connect to {url}: {e}"))?;
        clients.push(
            GrpcInferenceServiceClient::with_interceptor(channel, sign_in.clone())
                .max_decoding_message_size(MAX_MESSAGE_BYTES)
                .max_encoding_message_size(MAX_MESSAGE_BYTES),
        );
    }
    Ok(clients)
}

fn bytes_input(name: &str) -> InferInputTensor {
    InferInputTensor {
        name: name.to_string(),
        datatype: "BYTES".to_string(),
        shape: vec![1],
        parameters: HashMap::default(),
        contents: None,
    }
}

/// The request for one photo: `image` (or `source`, the native engine's read by key) then
/// `plan`, both already packed.
///
/// `derived`, when given, is the third input: the files the engine writes to its store.
pub fn infer_request(
    id: usize,
    input: &str,
    photo: &Bytes,
    plan: &Bytes,
    derived: Option<&Bytes>,
) -> ModelInferRequest {
    let mut request = ModelInferRequest {
        model_name: MODEL.to_string(),
        id: id.to_string(),
        inputs: vec![bytes_input(input), bytes_input("plan")],
        raw_input_contents: vec![photo.clone(), plan.clone()],
        ..Default::default()
    };
    if let Some(derived) = derived {
        request.inputs.push(bytes_input("derived"));
        request.raw_input_contents.push(derived.clone());
    }
    request
}

fn first_element(response: &ModelInferResponse, name: &str) -> Option<String> {
    let at = response.outputs.iter().position(|o| o.name == name)?;
    let raw = response.raw_output_contents.get(at)?;
    let items = unpack_bytes(raw)?;
    String::from_utf8(items.first()?.to_vec()).ok()
}

/// How the engine's answer to photo `id` ended: `status` `ok` and no branch in error is a
/// success; everything else is a failure under a key a reader can group by. When several
/// branches are in error the key names the first by name (`serde_json`'s plain object map is
/// sorted), so the same answer always lands under the same key.
pub fn outcome_of(response: &ModelInferResponse, id: usize) -> Outcome {
    let failed = |key: String| Outcome::Failed { key };
    if response.id != id.to_string() {
        return failed(format!("protocol:id_echo:{}", response.id));
    }
    if response.raw_output_contents.len() != response.outputs.len() {
        return failed("protocol:raw_contents".into());
    }
    let Some(status) = first_element(response, "status") else {
        return failed("protocol:no_status".into());
    };
    if status != "ok" {
        return failed(format!("status:{status}"));
    }
    let route = first_element(response, "decode_route").unwrap_or_default();
    if let Some(branches) = first_element(response, "branch_status") {
        match serde_json::from_str::<Value>(&branches) {
            Ok(Value::Object(map)) => {
                for (branch, state) in &map {
                    if state.get("status").and_then(Value::as_str) == Some("error") {
                        let reason = state.get("reason").and_then(Value::as_str).unwrap_or("?");
                        return failed(format!("branch:{branch}:{reason}"));
                    }
                }
            }
            _ => return failed("protocol:branch_status".into()),
        }
    } else {
        return failed("protocol:no_branch_status".into());
    }
    let bytes = response
        .raw_output_contents
        .iter()
        .map(|c| c.len() as u64)
        .sum();
    Outcome::Ok { route, bytes }
}

/// The reply for a response to photo `id`: its outcome, and the response itself as an answer to
/// digest when it is this photo's and whole, whether or not it succeeded.
fn reply_of(response: ModelInferResponse, id: usize) -> Reply<ModelInferResponse> {
    let outcome = outcome_of(&response, id);
    let whole = response.id == id.to_string()
        && response.raw_output_contents.len() == response.outputs.len();
    Reply {
        outcome,
        answer: whole.then_some(response),
    }
}

/// `ResourceExhausted` as `RESOURCE_EXHAUSTED`: the names the plan's status table uses.
fn code_name(code: tonic::Code) -> String {
    let mut out = String::new();
    for (i, c) in format!("{code:?}").chars().enumerate() {
        if c.is_uppercase() && i > 0 {
            out.push('_');
        }
        out.push(c.to_ascii_uppercase());
    }
    out
}

/// The failure key of a gRPC status.
pub fn grpc_key(status: &tonic::Status) -> String {
    format!("grpc:{}", code_name(status.code()))
}

/// The engine as an [`Exchange`]: photo `index` of the list, over the channels round robin.
pub struct EngineClient {
    clients: Vec<Client>,
    next: AtomicUsize,
    /// Each photo packed once, so a request clones a reference, never the photo: its bytes, or
    /// for a run by key the `source` document that names its file.
    images: Vec<Bytes>,
    /// The input the elements travel in: `image`, or `source` for a run by key.
    input: &'static str,
    plan: Bytes,
    /// The `derived` document of each photo, packed; empty when the run writes no derived files.
    derived: Vec<Bytes>,
    timeout: Duration,
}

impl EngineClient {
    /// An engine client that spreads photos over `clients` round robin, packing every photo and the `plan` text once; each exchange is bounded by `timeout`.
    pub fn new(clients: Vec<Client>, photos: &[Bytes], plan: &str, timeout: Duration) -> Self {
        Self {
            clients,
            next: AtomicUsize::new(0),
            images: photos.iter().map(|p| pack_bytes(p)).collect(),
            input: "image",
            plan: pack_bytes(plan.as_bytes()),
            derived: Vec::new(),
            timeout,
        }
    }

    /// The same client asking the engine to read each photo itself: `documents` are the
    /// `source` documents of the list's photos, in the list's order.
    pub fn by_key(
        clients: Vec<Client>,
        documents: &[String],
        plan: &str,
        timeout: Duration,
    ) -> Self {
        Self {
            clients,
            next: AtomicUsize::new(0),
            images: documents.iter().map(|d| pack_bytes(d.as_bytes())).collect(),
            input: "source",
            plan: pack_bytes(plan.as_bytes()),
            derived: Vec::new(),
            timeout,
        }
    }

    /// The same client, sending the `derived` input with every photo: the crops of its objects and
    /// its `grid_360` thumbnail written under `dir` (relative to the engine's store), the photo's
    /// image id being the first 32 hex characters of the SHA-256 of its bytes. `photos` are the
    /// list's photos in the list's order.
    #[must_use]
    pub fn with_derived(mut self, dir: &str, photos: &[Bytes]) -> Self {
        self.derived = photos
            .iter()
            .map(|photo| {
                let document = serde_json::json!({
                    "crops": true,
                    "cuts": [],
                    "dir": dir,
                    "image_id": &sha256_hex(photo)[..32],
                    "renditions": ["grid_360"],
                });
                pack_bytes(document.to_string().as_bytes())
            })
            .collect();
        self
    }

    fn channel(&self) -> Client {
        self.clients[self.next.fetch_add(1, Ordering::Relaxed) % self.clients.len()].clone()
    }
}

impl Exchange for EngineClient {
    type Answer = ModelInferResponse;

    fn digests(answer: &ModelInferResponse) -> Digests {
        Digests::of(answer)
    }

    async fn exchange(&self, index: usize) -> Reply<ModelInferResponse> {
        let mut request = tonic::Request::new(infer_request(
            index,
            self.input,
            &self.images[index],
            &self.plan,
            self.derived.get(index),
        ));
        request.set_timeout(self.timeout);
        let mut client = self.channel();
        let key = match tokio::time::timeout(self.timeout, client.model_infer(request)).await {
            Ok(Ok(response)) => return reply_of(response.into_inner(), index),
            Ok(Err(status)) => grpc_key(&status),
            Err(_) => "client:timeout".into(),
        };
        Reply {
            outcome: Outcome::Failed { key },
            answer: None,
        }
    }
}

/// Whether the server answers `ServerReady` and `ModelReady` for `model` (`frame_engine` for an
/// engine; a model's own name for the model server): the gate before any row.
///
/// # Errors
///
/// Returns `Err` when the `ServerReady` or `ModelReady` call fails (the server is unreachable or answers an error status); a server that answers not ready is `Ok(false)`.
pub async fn is_ready(client: &mut Client, model: &str, timeout: Duration) -> Result<bool, String> {
    let mut server = tonic::Request::new(ServerReadyRequest {});
    server.set_timeout(timeout);
    let server = client
        .server_ready(server)
        .await
        .map_err(|e| format!("ServerReady: {e}"))?
        .into_inner()
        .ready;
    let mut model = tonic::Request::new(ModelReadyRequest {
        name: model.to_string(),
        version: String::new(),
    });
    model.set_timeout(timeout);
    let model = client
        .model_ready(model)
        .await
        .map_err(|e| format!("ModelReady: {e}"))?
        .into_inner()
        .ready;
    Ok(server && model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::model_infer_response::InferOutputTensor;

    fn answer(branch_status: &str) -> ModelInferResponse {
        let outputs = [
            ("status", "ok"),
            ("decode_route", "device"),
            ("branch_status", branch_status),
        ];
        ModelInferResponse {
            id: "7".into(),
            outputs: outputs
                .iter()
                .map(|(name, _)| InferOutputTensor {
                    name: (*name).into(),
                    ..Default::default()
                })
                .collect(),
            raw_output_contents: outputs
                .iter()
                .map(|(_, text)| pack_bytes(text.as_bytes()))
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn an_answer_with_no_branch_in_error_is_a_success() {
        let response = answer(r#"{"detect": {"status": "ok"}}"#);
        assert!(matches!(
            outcome_of(&response, 7),
            Outcome::Ok { ref route, .. } if route == "device"
        ));
    }

    #[test]
    fn an_output_without_its_contents_is_a_failure_and_no_answer() {
        let mut response = answer(r#"{"detect": {"status": "ok"}}"#);
        response.outputs.push(InferOutputTensor {
            name: "det_classes".into(),
            ..Default::default()
        });
        let reply = reply_of(response, 7);
        assert!(matches!(
            reply.outcome,
            Outcome::Failed { ref key } if key == "protocol:raw_contents"
        ));
        assert!(reply.answer.is_none());
    }

    #[test]
    fn several_branches_in_error_are_named_by_the_first_by_name() {
        let response = answer(
            r#"{"vectors": {"status": "error", "reason": "late"},
                "faces": {"status": "error", "reason": "early"}}"#,
        );
        assert!(matches!(
            outcome_of(&response, 7),
            Outcome::Failed { ref key } if key == "branch:faces:early"
        ));
    }
}

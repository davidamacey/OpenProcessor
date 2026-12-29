//! The calls of the kit. Every call has a deadline, and every refusal seen is kept for check E1.

use std::sync::Mutex;
use std::time::Duration;

use op_vision_proto::metadata::{AUTHORIZATION_KEY, BEARER_PREFIX, CLIENT_KEY, QUEUE_CLASS_KEY};
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::analyze_video_response::Event;
use op_vision_proto::v1beta1::{
    AnalyzeVideoRequest, CapabilitiesRequest, CapabilitiesResponse, Task, TaskCapability,
};
use prost_reflect::DescriptorPool;
use tonic::metadata::MetadataMap;
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Endpoint};
use tonic::{Request, Status};
use tonic_types::StatusExt;

use crate::target::{Inputs, SetupError, Target};
use crate::wire::{Answer, Call, Client, sample};

/// The longest a unary call may take before the kit gives it up.
const UNARY_DEADLINE: Duration = Duration::from_secs(60);
/// The longest a video call may take, its events included.
const VIDEO_PATIENCE: Duration = Duration::from_secs(60);
/// The most calls the kit opens at once to fill a caller's places.
const MOST_PLACES: usize = 256;
const DESCRIPTORS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vision_descriptor.bin"));

/// Who a call says it is.
#[derive(Clone)]
pub(crate) struct Identity {
    pub(crate) client: String,
    pub(crate) secret: Option<String>,
    pub(crate) class: Option<String>,
}

/// A refusal some check saw.
pub(crate) struct Refused {
    pub(crate) method: &'static str,
    pub(crate) status: Status,
}

/// What a video call gave.
pub(crate) struct VideoRun {
    pub(crate) events: Vec<Event>,
    /// The status that ended it early.
    pub(crate) refusal: Option<Status>,
    /// The kit gave up waiting.
    pub(crate) hung: bool,
}

pub(crate) struct Context {
    pub(crate) channel: Channel,
    pub(crate) target: Target,
    pub(crate) inputs: Inputs,
    pub(crate) layer_1: bool,
    pub(crate) capabilities: CapabilitiesResponse,
    pub(crate) pool: DescriptorPool,
    refusals: Mutex<Vec<Refused>>,
}

/// The reason word of a refusal; empty without an `ErrorInfo`.
pub(crate) fn reason_of(status: &Status) -> String {
    status
        .get_details_error_info()
        .map_or_default(|info| info.reason)
}

/// A status as a failure says it.
pub(crate) fn describe(status: &Status) -> String {
    let reason = reason_of(status);
    format!("{:?} {reason} {}", status.code(), status.message())
}

/// Holds that a call was refused with `reason`.
pub(crate) fn refused<T>(
    result: Result<T, Status>,
    reason: Reason,
    what: &str,
) -> Result<Status, String> {
    match result {
        Ok(_) => Err(format!("{what}: answered, expected {}", reason.as_str())),
        Err(status) if reason_of(&status) == reason.as_str() => Ok(status),
        Err(status) => Err(format!(
            "{what}: expected {}, got {}",
            reason.as_str(),
            describe(&status)
        )),
    }
}

pub(crate) fn metadata_of(who: &Identity) -> Result<MetadataMap, SetupError> {
    let mut metadata = MetadataMap::new();
    let parse = |value: &str| value.parse().map_err(|_| SetupError::Metadata);
    metadata.insert(CLIENT_KEY, parse(&who.client)?);
    if let Some(secret) = &who.secret {
        metadata.insert(
            AUTHORIZATION_KEY,
            parse(&format!("{BEARER_PREFIX}{secret}"))?,
        );
    }
    if let Some(class) = &who.class {
        metadata.insert(QUEUE_CLASS_KEY, parse(class)?);
    }
    Ok(metadata)
}

impl Context {
    pub(crate) async fn connect(
        target: Target,
        inputs: Inputs,
        layer_1: bool,
    ) -> Result<Self, SetupError> {
        if inputs.images.is_empty() {
            return Err(SetupError::NoImage);
        }
        let address = |source| SetupError::Address {
            address: target.address.clone(),
            source,
        };
        let mut endpoint = Endpoint::from_shared(target.address.clone()).map_err(address)?;
        if let Some(pem) = &target.ca_certificate {
            let tls = ClientTlsConfig::new().ca_certificate(Certificate::from_pem(pem));
            endpoint = endpoint.tls_config(tls).map_err(address)?;
        }
        let channel = endpoint.connect().await.map_err(address)?;
        let mut context = Self {
            channel,
            target,
            inputs,
            layer_1,
            capabilities: CapabilitiesResponse::default(),
            // The set was written by this crate's build from the contract's own proto.
            pool: DescriptorPool::decode(DESCRIPTORS).map_err(|_| SetupError::Descriptors)?,
            refusals: Mutex::new(Vec::new()),
        };
        metadata_of(&context.me())?;
        context.capabilities = context
            .capabilities_as(&context.me())
            .await
            .map_err(|status| SetupError::Capabilities(Box::new(status)))?;
        Ok(context)
    }

    pub(crate) async fn capabilities_as(
        &self,
        who: &Identity,
    ) -> Result<CapabilitiesResponse, Status> {
        let mut request = Request::new(CapabilitiesRequest {});
        *request.metadata_mut() =
            metadata_of(who).map_err(|error| Status::invalid_argument(error.to_string()))?;
        request.set_timeout(UNARY_DEADLINE);
        match self.client().capabilities(request).await {
            Ok(response) => Ok(response.into_inner()),
            Err(status) => {
                self.keep("Capabilities", &status);
                Err(status)
            }
        }
    }

    /// The kit's own identity.
    pub(crate) fn me(&self) -> Identity {
        Identity {
            client: self.target.client.clone(),
            secret: Some(self.target.secret.clone()),
            class: self.target.class.map(|class| class.as_str().to_owned()),
        }
    }

    /// A client that accepts answers up to the engine's own message limit.
    pub(crate) fn client(&self) -> Client {
        let limit = self
            .capabilities
            .limits
            .as_ref()
            .and_then(|limits| usize::try_from(limits.max_message_bytes).ok())
            .filter(|limit| *limit > 0);
        let client = Client::new(self.channel.clone());
        match limit {
            Some(limit) => client.max_decoding_message_size(limit),
            None => client,
        }
    }

    pub(crate) fn keep(&self, method: &'static str, status: &Status) {
        if let Ok(mut refusals) = self.refusals.lock() {
            refusals.push(Refused {
                method,
                status: status.clone(),
            });
        }
    }

    /// Runs `look` over every refusal seen so far.
    pub(crate) fn refusals<T>(&self, look: impl FnOnce(&[Refused]) -> T) -> T {
        match self.refusals.lock() {
            Ok(refusals) => look(&refusals),
            Err(poisoned) => look(&poisoned.into_inner()),
        }
    }

    pub(crate) async fn send_as(
        &self,
        who: &Identity,
        call: Call,
        deadline: Duration,
    ) -> Result<Answer, Status> {
        let metadata =
            metadata_of(who).map_err(|error| Status::invalid_argument(error.to_string()))?;
        let method = call.name();
        let answer = call.send(&mut self.client(), metadata, deadline).await;
        if let Err(status) = &answer {
            self.keep(method, status);
        }
        answer
    }

    pub(crate) async fn send(&self, call: Call) -> Result<Answer, Status> {
        self.send_as(&self.me(), call, UNARY_DEADLINE).await
    }

    /// Sends `call` and says what failed when it is refused.
    pub(crate) async fn answer(&self, call: Call) -> Result<Answer, String> {
        let method = call.name();
        self.send(call)
            .await
            .map_err(|status| format!("{method}: {}", describe(&status)))
    }

    /// One video call with its events. `deadline` is what the call tells the engine; the kit's own
    /// patience ends it in any case.
    pub(crate) async fn video(
        &self,
        who: &Identity,
        parts: Vec<AnalyzeVideoRequest>,
        deadline: Option<Duration>,
    ) -> VideoRun {
        let mut run = VideoRun {
            events: Vec::new(),
            refusal: None,
            hung: false,
        };
        let metadata = match metadata_of(who) {
            Ok(metadata) => metadata,
            Err(error) => {
                run.refusal = Some(Status::invalid_argument(error.to_string()));
                return run;
            }
        };
        let mut request = Request::new(tokio_stream::iter(parts));
        *request.metadata_mut() = metadata;
        if let Some(deadline) = deadline {
            request.set_timeout(deadline);
        }
        let read = async {
            let mut stream = self.client().analyze_video(request).await?.into_inner();
            while let Some(message) = stream.message().await? {
                run.events.extend(message.event);
            }
            Ok::<(), Status>(())
        };
        let ended = tokio::time::timeout(VIDEO_PATIENCE, read).await;
        match ended {
            Ok(Ok(())) => {}
            Ok(Err(status)) => {
                self.keep("AnalyzeVideo", &status);
                run.refusal = Some(status);
            }
            Err(_) => run.hung = true,
        }
        run
    }

    /// What the engine says about `task`.
    pub(crate) fn capability(&self, task: Task) -> Option<&TaskCapability> {
        self.capabilities
            .tasks
            .iter()
            .find(|capability| capability.task() == task)
    }

    pub(crate) fn served(&self, task: Task) -> bool {
        self.capability(task)
            .is_some_and(|capability| capability.served)
    }

    /// A valid request of `task` over `image`, an `Analyze` of the served tasks.
    pub(crate) fn sample(&self, task: Task, image: &[u8]) -> Option<Call> {
        sample(task, image, |asked| self.served(asked))
    }

    /// The caller's calls in flight, when it is a number the kit can fill.
    pub(crate) fn places(&self) -> Option<usize> {
        let caller = self.capabilities.caller.as_ref()?;
        usize::try_from(caller.max_in_flight)
            .ok()
            .filter(|places| (1..=MOST_PLACES).contains(places))
    }

    pub(crate) fn image(&self) -> &[u8] {
        self.inputs.images.first().map_or(&[], Vec::as_slice)
    }
}

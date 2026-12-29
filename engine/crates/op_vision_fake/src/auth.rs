//! Who is calling: the three metadata keys, checked in one interceptor before any handler. The
//! secret is compared by its SHA-256 digest, so both sides of the compare have one length, and it is
//! never logged.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;

use op_vision_proto::metadata::{
    AUTHORIZATION_KEY, BEARER_PREFIX, CLIENT_KEY, QUEUE_CLASS_KEY, QueueClass,
};
use op_vision_proto::reason::Reason;
use sha2::{Digest, Sha256};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tonic::metadata::MetadataMap;
use tonic::service::Interceptor;
use tonic::{Request, Status};

use crate::errors::{Refusal, refuse};
use crate::{ClientConfig, State};

/// One client as the running fake holds it.
pub(crate) struct Client {
    pub(crate) name: String,
    digest: [u8; 32],
    pub(crate) max_class: QueueClass,
    pub(crate) max_in_flight: u32,
    pub(crate) mounts: Vec<String>,
    pub(crate) operator: bool,
    slots: Arc<Semaphore>,
}

/// The caller of a request, in its extensions.
#[derive(Clone)]
struct Signed(Arc<Client>);

/// The interceptor of every call.
#[derive(Clone)]
pub(crate) struct Auth {
    clients: Arc<HashMap<String, Arc<Client>>>,
    state: Arc<State>,
}

impl Auth {
    pub(crate) fn new(clients: Vec<ClientConfig>, state: Arc<State>) -> Self {
        let clients = clients
            .into_iter()
            .map(|config| {
                let client = Client {
                    digest: Sha256::digest(config.secret.as_bytes()).into(),
                    name: config.name.clone(),
                    max_class: config.max_class,
                    max_in_flight: config.max_in_flight,
                    mounts: config.mounts,
                    operator: config.operator,
                    slots: Arc::new(Semaphore::new(config.max_in_flight as usize)),
                };
                (config.name, Arc::new(client))
            })
            .collect();
        Self {
            clients: Arc::new(clients),
            state,
        }
    }

    fn identify(&self, metadata: &MetadataMap) -> Option<Arc<Client>> {
        let client = self.clients.get(metadata.get(CLIENT_KEY)?.to_str().ok()?)?;
        let Some(value) = metadata.get(AUTHORIZATION_KEY) else {
            return planted!(self.state, NoSecretAccepted).then(|| Arc::clone(client));
        };
        let secret = value.to_str().ok()?.strip_prefix(BEARER_PREFIX)?;
        let sent: [u8; 32] = Sha256::digest(secret.as_bytes()).into();
        (sent == client.digest).then(|| Arc::clone(client))
    }

    fn check_class(&self, client: &Client, metadata: &MetadataMap) -> Result<(), Reason> {
        let class = match metadata.get(QUEUE_CLASS_KEY) {
            None => QueueClass::Bulk,
            Some(value) => value
                .to_str()
                .ok()
                .and_then(|word| QueueClass::from_str(word).ok())
                .ok_or(Reason::QueueClassUnknown)?,
        };
        if class.outranks(client.max_class) && !planted!(self.state, ClassRankIgnored) {
            return Err(Reason::QueueClassNotAllowed);
        }
        Ok(())
    }
}

impl Interceptor for Auth {
    fn call(&mut self, mut request: Request<()>) -> Result<Request<()>, Status> {
        let client = self
            .identify(request.metadata())
            .ok_or_else(|| refuse(Reason::CredentialsRefused))?;
        self.check_class(&client, request.metadata())
            .map_err(refuse)?;
        request.extensions_mut().insert(Signed(client));
        Ok(request)
    }
}

/// The caller the interceptor put on the request. A request without one is refused.
pub(crate) fn caller_of<T>(request: &Request<T>) -> Result<Arc<Client>, Status> {
    request
        .extensions()
        .get::<Signed>()
        .map(|signed| Arc::clone(&signed.0))
        .ok_or_else(|| refuse(Reason::EngineFault))
}

/// One of the caller's places in flight, held until it is dropped.
pub(crate) fn take_slot(state: &State, client: &Client) -> Result<OwnedSemaphorePermit, Status> {
    Arc::clone(&client.slots).try_acquire_owned().map_err(|_| {
        let mut refusal = Refusal::new(Reason::ClientInFlightLimit);
        if planted!(state, NoRetryHint) {
            refusal.hint = None;
        }
        refusal.status()
    })
}

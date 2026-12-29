//! The door in front of every gRPC port of the engine
//! (`docs/design/v080_rust/38_shared_service_in_080_cards.md`, card `svc-door`): who calls, how
//! urgently, whether the method is theirs and whether they have a call left, all from the head of
//! the call and before its body is read.
//!
//! | Module | Concern |
//! |---|---|
//! | `methods` | the closed table of methods and what each asks for |
//! | `slot` | the client's place in flight, held until the answer's status is handed on |
//! | `settings` | the settings of the door and of the published port |
//! | `reload` | the clients file read again without a restart |
//! | `metrics` | the calls by client |
//!
//! The door is two tower layers around the whole router of a port, not a tonic interceptor: an
//! interceptor cannot answer for a method that is not served, nor see the answer's end
//! (<https://docs.rs/tonic/0.14.9/tonic/service/trait.Interceptor.html>: "If you need more powerful
//! middleware, tower is the recommended approach"). [`Door`] is one [`Layer`] that puts both around a
//! service, so a port cannot have one without the other. Every service added to the port stands
//! behind it.
//!
//! A handler takes who calls from `caller`, never from the metadata: without the door in front there
//! is no caller, and the call is refused.

mod methods;
pub mod metrics;
pub mod reload;
pub mod settings;
mod slot;

use std::future::{Ready, ready};
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError, RwLock};

use gpu_frame::{CallTurn, TurnClass};
use http_body_util::{BodyExt, LengthLimitError, Limited};
use op_vision_proto::metadata::QueueClass;
use op_vision_proto::reason::Reason;
use op_vision_server::clients::{Caller, Clients, ClientsError};
use op_vision_server::refusal::Refusal;
use tonic::body::Body;
use tonic::codegen::http::{Extensions, HeaderMap, Request, Response};
use tonic::{Code, Status};
use tower::Layer;
use tower_http::auth::{
    AsyncAuthorizeRequest, AsyncRequireAuthorization, AsyncRequireAuthorizationLayer,
};

use self::methods::Rule;
use self::metrics::{DoorMetrics, Outcome};
use self::slot::{Held, HoldSlot, HoldSlotLayer};

/// The largest body of a call that takes no slot and is not an operator's: it names a model at most.
/// Without this bound a caller with no secret, or one with a secret and no slot left, could make the
/// engine hold a message of `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` on every stream.
const SMALL_BODY_BYTES: usize = 64 * 1024;

/// The clients now; replaced as a whole when the file is read again.
type Table = Arc<RwLock<Arc<Clients>>>;

/// The clients of `table` at this moment. The lock is held for the copy of one pointer.
fn now(table: &Table) -> Arc<Clients> {
    Arc::clone(&table.read().unwrap_or_else(PoisonError::into_inner))
}

/// What the door lets a call in with.
struct Admitted {
    /// `None` for the one method that asks for nothing.
    caller: Option<Caller>,
    held: Option<Held>,
    /// Its body is held to [`SMALL_BODY_BYTES`].
    small: bool,
}

/// The door of one engine process: every port of it, and the front of a held start, share this one.
#[derive(Clone)]
pub struct Door {
    table: Table,
    /// The clients file; `None` is an engine on loopback that asks nobody for a secret.
    file: Option<Arc<Path>>,
    metrics: DoorMetrics,
}

impl std::fmt::Debug for Door {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Door")
            .field("clients", &now(&self.table))
            .finish_non_exhaustive()
    }
}

impl Door {
    /// The door for the clients of `clients_file`. With no file nobody is asked for a secret and the
    /// engine listens on loopback only ([`Door::address`]), which is said once here.
    ///
    /// # Errors
    ///
    /// The file is set and is not exactly right: the engine must not start.
    pub fn open(
        clients_file: Option<PathBuf>,
        metrics: &DoorMetrics,
    ) -> Result<Self, ClientsError> {
        let clients = if let Some(file) = &clients_file {
            let clients = Clients::from_file(file)?;
            tracing::info!(
                "every call signs in as a client of {}: {}",
                file.display(),
                names(&clients)
            );
            clients
        } else {
            tracing::warn!(
                "no clients file ({} is not set): listening on 127.0.0.1 only, and no call is asked \
                 for a secret",
                settings::CLIENTS_FILE
            );
            Clients::local()
        };
        let mut door = Self::of(clients, metrics);
        door.file = clients_file.map(Arc::from);
        Ok(door)
    }

    /// The door for `clients`, which no file changes; [`Door::open`] is the engine's.
    pub(crate) fn of(clients: Clients, metrics: &DoorMetrics) -> Self {
        let table: Table = Arc::new(RwLock::new(Arc::new(clients)));
        metrics.watch(&table);
        Self {
            table,
            file: None,
            metrics: metrics.clone(),
        }
    }

    /// Where the ports behind this door may listen: every address of the container when its callers
    /// sign in, else loopback alone.
    #[must_use]
    pub fn address(&self) -> Ipv4Addr {
        if self.file.is_some() {
            Ipv4Addr::UNSPECIFIED
        } else {
            Ipv4Addr::LOCALHOST
        }
    }

    /// Reads the clients file again and says whether it changed anything. Calls in flight go on and
    /// still count against their client. On an error the clients stay as they were.
    fn read_again(&self) -> Result<bool, ClientsError> {
        let Some(file) = &self.file else {
            return Ok(false);
        };
        let before = now(&self.table);
        let after = before.reloaded(file)?;
        if before.same(&after) {
            return Ok(false);
        }
        *self.table.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(after);
        Ok(true)
    }

    /// The order of the card: the table of methods, the secret, the class, the operator rule, the
    /// slot.
    fn admit(&self, path: &str, headers: &HeaderMap) -> Result<Admitted, Status> {
        let Some((method, rule)) = methods::find(path) else {
            self.metrics.count(None, "unknown", Outcome::Refused);
            return Err(Status::new(Code::Unimplemented, "no such method"));
        };
        if rule == Rule::Open {
            return Ok(Admitted {
                caller: None,
                held: None,
                small: true,
            });
        }
        let clients = now(&self.table);
        let refuse = |client: Option<&str>, reason: Reason, outcome: Outcome| {
            self.metrics.count(client, method, outcome);
            Refusal::new(reason).status()
        };
        let caller = clients.admit(headers).map_err(|reason| {
            refuse(
                clients.refused_name(headers, reason),
                reason,
                Outcome::Refused,
            )
        })?;
        let name = Some(caller.name());
        if rule.operators_only() && !caller.operator() {
            return Err(refuse(name, Reason::OperatorOnly, Outcome::Refused));
        }
        let held = rule
            .counted()
            .then(|| caller.take_slot())
            .transpose()
            .map_err(|reason| refuse(name, reason, Outcome::Busy))?
            .map(Held::new);
        self.metrics.count(name, method, Outcome::Accepted);
        Ok(Admitted {
            caller: Some(caller),
            held,
            small: rule == Rule::Client,
        })
    }
}

/// The names of `clients`, for the log.
fn names(clients: &Clients) -> String {
    let names: Vec<&str> = clients.in_flight().map(|(name, _)| name).collect();
    names.join(", ")
}

/// `body` cut off at [`SMALL_BODY_BYTES`], with a refusal of this service instead of the library's.
fn small(body: Body) -> Body {
    Body::new(Limited::new(body, SMALL_BODY_BYTES).map_err(|e| {
        if e.is::<LengthLimitError>() {
            Refusal::new(Reason::MessageTooLarge).status()
        } else {
            Status::from_error(e)
        }
    }))
}

impl AsyncAuthorizeRequest<Body> for Door {
    type RequestBody = Body;
    type ResponseBody = Body;
    type Future = Ready<Result<Request<Body>, Response<Body>>>;

    fn authorize(&mut self, mut request: Request<Body>) -> Self::Future {
        ready(match self.admit(request.uri().path(), request.headers()) {
            Err(status) => Err(status.into_http()),
            Ok(admitted) => {
                let extensions = request.extensions_mut();
                if let Some(caller) = admitted.caller {
                    extensions.insert(caller);
                }
                if let Some(held) = admitted.held {
                    extensions.insert(held);
                }
                Ok(if admitted.small {
                    request.map(small)
                } else {
                    request
                })
            }
        })
    }
}

/// Both layers at once: the door, and inside it the holder of the slot.
impl<S> Layer<S> for Door {
    type Service = AsyncRequireAuthorization<HoldSlot<S>, Self>;

    fn layer(&self, inner: S) -> Self::Service {
        AsyncRequireAuthorizationLayer::new(self.clone()).layer(HoldSlotLayer.layer(inner))
    }
}

/// Who the door let in with this call.
///
/// # Errors
///
/// `INTERNAL`: no door stands before this service, so nobody was asked who they are.
pub(crate) fn caller(extensions: &Extensions) -> Result<&Caller, Status> {
    extensions
        .get::<Caller>()
        .ok_or_else(|| Status::internal("frame engine: no door stands before this service"))
}

/// A request as the door of an engine on loopback hands it on, for the tests that call a handler
/// without a server.
///
/// # Panics
///
/// Never: the local table admits every call.
#[cfg(any(test, feature = "test-support"))]
pub fn let_in<T>(message: T) -> tonic::Request<T> {
    let caller = Clients::local()
        .admit(&HeaderMap::new())
        .expect("the local caller");
    let mut request = tonic::Request::new(message);
    request.extensions_mut().insert(caller);
    request
}

/// How the calls of `caller` are queued: its fair share and its class, which the door has held to
/// the highest the client may ask for.
pub(crate) fn turn_of(caller: &Caller) -> CallTurn {
    CallTurn {
        owner: Some(caller.fairness()),
        class: match caller.class() {
            QueueClass::Live => TurnClass::Live,
            QueueClass::Interactive => TurnClass::Interactive,
            QueueClass::Bulk => TurnClass::Bulk,
            QueueClass::Backfill => TurnClass::Backfill,
        },
        delay: None,
    }
}

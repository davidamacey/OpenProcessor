//! Who this process is to the engine: its name, its secret and the queue class of its calls.
//!
//! The engine's door reads three call entries, `authorization: Bearer <secret>`, `op-client` and
//! `op-queue-class` (`docs/design/v080_rust/38_shared_service_in_080_cards.md`, `svc-door`); the
//! Python side is `src/config/engine_client.py`. A `tonic` interceptor adds them to every call of a
//! client, adding metadata being what an interceptor is for
//! (<https://docs.rs/tonic/0.14.9/tonic/service/trait.Interceptor.html>). With no secret file
//! nothing is added: a developer's engine on loopback.
//!
//! The secret comes from a file, never from a variable or an argument, and is read again when the
//! file changes. An orchestrator mounts it as a link and rotates it by pointing the link at another
//! file, so the version is taken through the link. It reaches no `Debug` output and no error text.

use std::fmt;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};

use op_config::{Env, EnvError};
use tonic::metadata::{Ascii, MetadataValue};
use tonic::service::Interceptor;
use tonic::{Request, Status};

use crate::error::ConfigError;
use crate::settings::value;

const CLIENT_KEY: &str = "OP_FRAME_ENGINE_CLIENT";
const SECRET_FILE_KEY: &str = "OP_FRAME_ENGINE_CLIENT_SECRET_FILE";
const QUEUE_CLASS_KEY: &str = "OP_FRAME_ENGINE_QUEUE_CLASS";
/// The client's name when `OP_FRAME_ENGINE_CLIENT` is not set.
pub const DEFAULT_CLIENT: &str = "openprocessor";

const NOT_ONE_LINE: &str = "it is not one line of ASCII";

/// How urgent a call is, as the engine's queue orders it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum QueueClass {
    /// A live feed.
    Live,
    /// A person waits for the answer.
    Interactive,
    /// A photo on its way in; the class of a process that names none.
    #[default]
    Bulk,
    /// A re-run over stored photos.
    Backfill,
}

impl QueueClass {
    const ALL: [Self; 4] = [Self::Live, Self::Interactive, Self::Bulk, Self::Backfill];

    const fn word(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Interactive => "interactive",
            Self::Bulk => "bulk",
            Self::Backfill => "backfill",
        }
    }
}

impl FromStr for QueueClass {
    type Err = &'static str;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|class| text.eq_ignore_ascii_case(class.word()))
            .ok_or("must be one of live, interactive, bulk, backfill")
    }
}

/// What can travel in a call entry as one line: printable ASCII, the space included.
fn printable(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| matches!(byte, b' '..=b'~'))
}

fn unusable(path: &Path, reason: impl fmt::Display) -> ConfigError {
    ConfigError::Secret {
        path: path.to_owned(),
        reason: reason.to_string(),
    }
}

/// Which content a file holds: modification time, size and inode, of the file the path leads to.
type Stamp = (i64, i64, u64, u64);

fn stamp(path: &Path) -> Result<Stamp, ConfigError> {
    let file = fs::metadata(path).map_err(|e| unusable(path, e.kind()))?;
    Ok((file.mtime(), file.mtime_nsec(), file.size(), file.ino()))
}

/// The `authorization` value of the secret in `path`.
fn bearer_of(path: &Path) -> Result<MetadataValue<Ascii>, ConfigError> {
    let text = fs::read_to_string(path).map_err(|e| unusable(path, e.kind()))?;
    let secret = text.trim();
    if secret.is_empty() {
        return Err(unusable(path, "it is empty"));
    }
    if !printable(secret) {
        return Err(unusable(path, NOT_ONE_LINE));
    }
    let mut bearer = MetadataValue::try_from(format!("Bearer {secret}"))
        .map_err(|_| unusable(path, NOT_ONE_LINE))?;
    // no `Debug` of a request shows it, and HTTP/2 does not index it
    bearer.set_sensitive(true);
    Ok(bearer)
}

/// The secret file, with the version of it that was read last.
struct SecretFile {
    path: PathBuf,
    read: Mutex<(Stamp, MetadataValue<Ascii>)>,
}

impl SecretFile {
    fn open(path: &Path) -> Result<Self, ConfigError> {
        let version = stamp(path)?;
        Ok(Self {
            path: path.to_owned(),
            read: Mutex::new((version, bearer_of(path)?)),
        })
    }

    /// The `authorization` value of the file as it is now. Each call costs one `stat`; the file is
    /// read only when it changed.
    fn bearer(&self) -> Result<MetadataValue<Ascii>, ConfigError> {
        let mut read = self.read.lock().unwrap_or_else(PoisonError::into_inner);
        // the version is taken before the content: a change between the two is read at the next call
        let now = stamp(&self.path)?;
        if read.0 != now {
            *read = (now, bearer_of(&self.path)?);
        }
        Ok(read.1.clone())
    }
}

/// One client of the engine's door. Its `Debug` shows the name only.
#[derive(Clone)]
pub struct Credentials {
    client: MetadataValue<Ascii>,
    secret: Arc<SecretFile>,
    class: QueueClass,
}

impl Credentials {
    /// The client `client`, whose secret is in `secret_file`, calling in `class`. The file is read
    /// now, so a process with a secret it cannot use does not start.
    ///
    /// # Errors
    ///
    /// [`ConfigError::ClientName`] for a name a call cannot carry, [`ConfigError::Secret`] for a
    /// file that cannot be read or does not hold one line of ASCII.
    pub fn new(client: &str, secret_file: &Path, class: QueueClass) -> Result<Self, ConfigError> {
        let named = printable(client)
            .then(|| MetadataValue::try_from(client).ok())
            .flatten()
            .ok_or_else(|| ConfigError::ClientName(client.to_owned()))?;
        Ok(Self {
            client: named,
            secret: Arc::new(SecretFile::open(secret_file)?),
            class,
        })
    }

    /// `OP_FRAME_ENGINE_CLIENT` (default [`DEFAULT_CLIENT`]), `OP_FRAME_ENGINE_CLIENT_SECRET_FILE`
    /// and `OP_FRAME_ENGINE_QUEUE_CLASS` (default `bulk`), blank being unset; `None` with no
    /// secret file.
    pub(crate) fn from_env(env: &Env) -> Result<Option<Self>, EnvError> {
        let invalid = |key: &str, value: String, reason: String| EnvError::Invalid {
            key: key.to_owned(),
            value,
            reason,
        };
        let class = match value(env, QUEUE_CLASS_KEY)? {
            Some(word) => word.parse().map_err(|reason: &str| {
                invalid(QUEUE_CLASS_KEY, word.clone(), reason.to_owned())
            })?,
            None => QueueClass::default(),
        };
        let Some(file) = value(env, SECRET_FILE_KEY)? else {
            return Ok(None);
        };
        let client = value(env, CLIENT_KEY)?.unwrap_or_else(|| DEFAULT_CLIENT.to_owned());
        Self::new(&client, Path::new(&file), class)
            .map(Some)
            .map_err(|error| match error {
                ConfigError::ClientName(name) => invalid(CLIENT_KEY, name, NOT_ONE_LINE.to_owned()),
                other => invalid(SECRET_FILE_KEY, file, other.to_string()),
            })
    }
}

impl fmt::Debug for Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Credentials")
            .field("client", &self.client)
            .finish_non_exhaustive()
    }
}

/// The same client, secret file and class.
impl PartialEq for Credentials {
    fn eq(&self, other: &Self) -> bool {
        self.client == other.client
            && self.secret.path == other.secret.path
            && self.class == other.class
    }
}

impl Eq for Credentials {}

/// The interceptor of a client's calls: the three entries of its [`Credentials`], or nothing.
#[derive(Debug, Clone, Default)]
pub struct SignIn(Option<Credentials>);

impl From<Option<Credentials>> for SignIn {
    fn from(credentials: Option<Credentials>) -> Self {
        Self(credentials)
    }
}

impl Interceptor for SignIn {
    /// A call whose secret cannot be read is not sent: `UNAUTHENTICATED`, naming the file.
    fn call(&mut self, mut request: Request<()>) -> Result<Request<()>, Status> {
        if let Some(Credentials {
            client,
            secret,
            class,
        }) = &self.0
        {
            let bearer = secret
                .bearer()
                .map_err(|e| Status::unauthenticated(e.to_string()))?;
            let entries = request.metadata_mut();
            entries.insert("authorization", bearer);
            entries.insert("op-client", client.clone());
            entries.insert("op-queue-class", MetadataValue::from_static(class.word()));
        }
        Ok(request)
    }
}

//! Who may sign in (`docs/design/v080_rust/38_shared_service_in_080_cards.md`, card
//! `svc-server-half`): at most 16 named clients, each with the secret of a file, the most urgent
//! queue class it may ask for, the mounts it may name and its calls in flight.
//!
//! No error and no `Debug` output of this module holds a secret, and no error quotes the clients
//! file: a secret typed into the wrong field would otherwise reach the log.

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read};
use std::num::NonZeroU32;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use http::{HeaderMap, HeaderValue};
use op_vision_proto::limits::MAX_NAME_BYTES;
use op_vision_proto::metadata::{
    AUTHORIZATION_KEY, BEARER_PREFIX, CLIENT_KEY, QUEUE_CLASS_KEY, QueueClass,
};
use op_vision_proto::reason::Reason;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

/// The most clients one engine knows.
const MAX_CLIENTS: usize = 16;
/// The longest name of a client (`Caller.name` of the contract).
const MAX_CLIENT_NAME_BYTES: usize = 64;
/// The shortest secret.
const MIN_SECRET_BYTES: usize = 32;
/// The most mounts of a client (`Caller.mounts` of the contract).
const MAX_MOUNTS: usize = 64;
/// The largest clients file that is read.
const MAX_CLIENTS_FILE_BYTES: u64 = 65_536;
/// The largest secret file that is read.
const MAX_SECRET_FILE_BYTES: u64 = 4096;
/// The name of the one caller of an engine with no clients file ([`Clients::local`]).
const LOCAL_CLIENT: &str = "local";
/// The permission bits that let every user read or write a file.
const OTHERS_READ_WRITE: u32 = 0o006;

/// Why a file of this module was not read.
#[derive(Debug, thiserror::Error)]
pub enum ReadFault {
    /// The operating system refused.
    #[error("{0}")]
    Io(#[from] io::Error),
    /// A folder, a pipe or a device.
    #[error("it is not a regular file")]
    NotAFile,
    /// Every user of the host may read or change it.
    #[error("others can read or write it (chmod o-rw)")]
    OpenToOthers,
    /// Larger than such a file can be.
    #[error("it is too large")]
    TooLarge,
    /// Not UTF-8.
    #[error("it is not text")]
    NotText,
}

/// Why a set of clients was refused. The engine does not start with one.
#[derive(Debug, thiserror::Error)]
pub enum ClientsError {
    /// The clients file cannot be read.
    #[error("the clients file {path}: {fault}", path = .path.display())]
    File {
        /// The clients file.
        path: PathBuf,
        /// Why.
        fault: ReadFault,
    },
    /// The clients file is not TOML of this form. Its text is not quoted.
    #[error(
        "the clients file {path}, line {line}: not [[client]] tables of name, secret_file, \
         max_class, max_in_flight (above 0), mounts, operator and nothing else",
        path = .path.display()
    )]
    Syntax {
        /// The clients file.
        path: PathBuf,
        /// The line at fault, from 1.
        line: usize,
    },
    /// No client at all.
    #[error("no client")]
    NoClient,
    /// More than 16 clients.
    #[error("{count} clients, and at most {MAX_CLIENTS} are taken")]
    TooMany {
        /// How many there are.
        count: usize,
    },
    /// A name that is not 1 to 64 of `a-z`, `0-9` and `-`.
    #[error("client number {number}: its name is not 1 to 64 of a-z, 0-9 and -")]
    BadName {
        /// Its place in the list, from 1.
        number: usize,
    },
    /// Two clients with one name.
    #[error("two clients are named `{name}`")]
    DuplicateName {
        /// The name.
        name: String,
    },
    /// A `max_class` that is no queue class.
    #[error("client `{client}`: max_class is not live, interactive, bulk or backfill")]
    BadClass {
        /// The client.
        client: String,
    },
    /// A `secret_file` that is not an absolute path.
    #[error("client `{client}`: secret_file is not an absolute path")]
    RelativeSecretFile {
        /// The client.
        client: String,
    },
    /// The secret file cannot be read.
    #[error("client `{client}`, its secret_file: {fault}")]
    SecretFile {
        /// The client.
        client: String,
        /// Why.
        fault: ReadFault,
    },
    /// An empty secret.
    #[error("client `{client}`: its secret is empty")]
    EmptySecret {
        /// The client.
        client: String,
    },
    /// A secret under 32 bytes.
    #[error("client `{client}`: its secret is under {MIN_SECRET_BYTES} bytes")]
    ShortSecret {
        /// The client.
        client: String,
    },
    /// A secret that gRPC metadata cannot carry.
    #[error("client `{client}`: its secret is not one line of printable ASCII")]
    UnsendableSecret {
        /// The client.
        client: String,
    },
    /// Two clients with one secret.
    #[error("clients `{first}` and `{second}` have one secret")]
    DuplicateSecret {
        /// One of them.
        first: String,
        /// The other.
        second: String,
    },
    /// More than 64 mounts, or one that is not a relative path of plain parts.
    #[error(
        "client `{client}`: a mount is not a relative path without `.`, `..` or an empty part, \
         or there are over {MAX_MOUNTS}"
    )]
    BadMount {
        /// The client.
        client: String,
    },
}

/// One client as it is given.
pub struct ClientSpec {
    /// The value of the `op-client` metadata.
    pub name: String,
    /// What it sends as `authorization: Bearer`.
    pub secret: String,
    /// The most urgent queue class it may ask for.
    pub max_class: QueueClass,
    /// Its calls in flight at one time.
    pub max_in_flight: NonZeroU32,
    /// The mounts it may begin a key with: folders the engine was given, or folders inside them.
    /// Empty: bytes only.
    pub mounts: Vec<String>,
    /// Whether it may call what is kept for operators.
    pub operator: bool,
}

impl fmt::Debug for ClientSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientSpec")
            .field("name", &self.name)
            .field("max_class", &self.max_class)
            .field("max_in_flight", &self.max_in_flight)
            .field("mounts", &self.mounts)
            .field("operator", &self.operator)
            .finish_non_exhaustive()
    }
}

/// One client as the engine holds it. No `Debug`: it holds the secret.
struct Client {
    name: String,
    secret: String,
    digest: [u8; 32],
    fairness: [u8; 16],
    max_class: QueueClass,
    max_in_flight: NonZeroU32,
    mounts: Vec<String>,
    operator: bool,
    /// Shared with the same name's client of the table before and after a reload.
    in_flight: Arc<AtomicU32>,
}

impl Client {
    fn new(spec: ClientSpec) -> Self {
        let mut fairness = [0; 16];
        fairness.copy_from_slice(&Sha256::digest(spec.name.as_bytes())[..16]);
        Self {
            digest: Sha256::digest(spec.secret.as_bytes()).into(),
            fairness,
            name: spec.name,
            secret: spec.secret,
            max_class: spec.max_class,
            max_in_flight: spec.max_in_flight,
            mounts: spec.mounts,
            operator: spec.operator,
            in_flight: Arc::default(),
        }
    }

    /// Whether `other` is this client with the same rights. The calls in flight do not count.
    fn same(&self, other: &Self) -> bool {
        self.name == other.name
            && self.digest == other.digest
            && self.max_class == other.max_class
            && self.max_in_flight == other.max_in_flight
            && self.mounts == other.mounts
            && self.operator == other.operator
    }
}

/// The clients of an engine: at least one, at most 16, sorted by name.
pub struct Clients {
    clients: Vec<Arc<Client>>,
    /// Whether a caller has to sign in. False for [`Clients::local`] alone.
    signed: bool,
}

impl fmt::Debug for Clients {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.clients.iter().map(|c| c.name.as_str()).collect();
        f.debug_struct("Clients")
            .field("names", &names)
            .finish_non_exhaustive()
    }
}

impl Clients {
    /// Reads the clients file (`[[client]]` tables, every field required) and the secret of each.
    /// A symlink is followed, as a Kubernetes secret volume needs. Neither the file nor a secret
    /// file may be readable or writable by others.
    ///
    /// # Errors
    ///
    /// Anything that is not exactly right: see [`ClientsError`].
    pub fn from_file(path: &Path) -> Result<Self, ClientsError> {
        Ok(Self::hold(checked(read_specs(path)?)?))
    }

    /// The clients of `specs`, under the rules of the file.
    ///
    /// # Errors
    ///
    /// See [`ClientsError`].
    pub fn of(specs: Vec<ClientSpec>) -> Result<Self, ClientsError> {
        Ok(Self::hold(checked(specs)?))
    }

    /// The table after a reload. A client whose name stays keeps its slot counter, so its calls in
    /// flight still count against it. This table is not changed.
    ///
    /// # Errors
    ///
    /// As [`Clients::from_file`]; the caller then keeps this table.
    pub fn reloaded(&self, path: &Path) -> Result<Self, ClientsError> {
        let mut clients = checked(read_specs(path)?)?;
        for client in &mut clients {
            if let Some(before) = self.clients.iter().find(|c| c.name == client.name) {
                client.in_flight = Arc::clone(&before.in_flight);
            }
        }
        Ok(Self::hold(clients))
    }

    /// The table of an engine with no clients file: every caller is the one operator `local`, whatever
    /// it sends, and its queue class is read from the call as any other's. **For an engine that listens
    /// on loopback only** (a developer's, a test's): nobody is asked for a secret.
    pub fn local() -> Self {
        let local = Client::new(ClientSpec {
            name: LOCAL_CLIENT.to_owned(),
            secret: String::new(),
            max_class: QueueClass::Live,
            max_in_flight: NonZeroU32::MAX,
            mounts: ["landing", "projects", "source"].map(str::to_owned).into(),
            operator: true,
        });
        Self {
            clients: vec![Arc::new(local)],
            signed: false,
        }
    }

    fn hold(clients: Vec<Client>) -> Self {
        Self {
            clients: clients.into_iter().map(Arc::new).collect(),
            signed: true,
        }
    }

    /// Whether `other` holds the same clients with the same secrets and rights: a file that was read
    /// again and says nothing new.
    pub fn same(&self, other: &Self) -> bool {
        self.signed == other.signed
            && self.clients.len() == other.clients.len()
            && self
                .clients
                .iter()
                .zip(&other.clients)
                .all(|(a, b)| a.same(b))
    }

    /// Every client's name and its calls in flight now, sorted by name.
    pub fn in_flight(&self) -> impl Iterator<Item = (&str, u32)> {
        self.clients.iter().map(|client| {
            let held = client.in_flight.load(Ordering::Acquire);
            (client.name.as_str(), held)
        })
    }

    /// The table's own name for whoever [`Clients::admit`] refused with `reason`: the client that
    /// signed in and asked for a class it may not have. `None` when nobody signed in, so a name that
    /// was only claimed never leaves the metadata.
    pub fn refused_name(&self, headers: &HeaderMap, reason: Reason) -> Option<&str> {
        if reason == Reason::CredentialsRefused {
            return None;
        }
        let claimed = headers.get(CLIENT_KEY).map(HeaderValue::as_bytes);
        self.clients
            .iter()
            .map(|client| client.name.as_str())
            .find(|name| !self.signed || claimed == Some(name.as_bytes()))
    }

    /// Who the metadata of a call says it is, and in which queue class. Every secret is compared,
    /// in constant time, whatever the name says.
    ///
    /// # Errors
    ///
    /// [`Reason::CredentialsRefused`] without a known name and its secret, then
    /// [`Reason::QueueClassUnknown`] or [`Reason::QueueClassNotAllowed`]. An absent class is
    /// `bulk`.
    pub fn admit(&self, headers: &HeaderMap) -> Result<Caller, Reason> {
        let client = if self.signed {
            self.signed_in(headers)
        } else {
            self.clients.first()
        }
        .ok_or(Reason::CredentialsRefused)?;
        let class = match headers.get(QUEUE_CLASS_KEY) {
            None => QueueClass::Bulk,
            Some(value) => value
                .to_str()
                .ok()
                .and_then(|word| word.parse().ok())
                .ok_or(Reason::QueueClassUnknown)?,
        };
        if class.outranks(client.max_class) {
            return Err(Reason::QueueClassNotAllowed);
        }
        Ok(Caller {
            client: Arc::clone(client),
            class,
        })
    }

    /// The client whose name and secret the call sent.
    fn signed_in(&self, headers: &HeaderMap) -> Option<&Arc<Client>> {
        let name = headers.get(CLIENT_KEY).map(HeaderValue::as_bytes);
        let secret = headers
            .get(AUTHORIZATION_KEY)
            .and_then(|value| value.as_bytes().strip_prefix(BEARER_PREFIX.as_bytes()));
        // No client has an empty secret, so a call that sends none matches nothing.
        let sent = Sha256::digest(secret.unwrap_or_default());
        let mut found = None;
        for client in &self.clients {
            let holds_it = bool::from(client.digest[..].ct_eq(&sent[..]));
            if holds_it && name == Some(client.name.as_bytes()) {
                found = Some(client);
            }
        }
        found
    }

    /// The name and secret the engine's own health check signs in with: an operator's, else the first
    /// client's, because an engine that serves other apps alone may have no operator. `None` for
    /// [`Clients::local`], which asks for none.
    pub fn health_secret(&self) -> Option<(&str, &str)> {
        self.clients
            .iter()
            .find(|client| client.operator)
            .or_else(|| self.clients.first())
            .filter(|_| self.signed)
            .map(|client| (client.name.as_str(), client.secret.as_str()))
    }
}

/// A signed-in client and the queue class of its call.
#[derive(Clone)]
pub struct Caller {
    client: Arc<Client>,
    class: QueueClass,
}

impl fmt::Debug for Caller {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Caller")
            .field("name", &self.client.name)
            .field("class", &self.class)
            .finish_non_exhaustive()
    }
}

impl Caller {
    /// The client's name.
    pub fn name(&self) -> &str {
        &self.client.name
    }

    /// The queue class of this call.
    pub fn class(&self) -> QueueClass {
        self.class
    }

    /// The most urgent queue class the client may ask for.
    pub fn max_class(&self) -> QueueClass {
        self.client.max_class
    }

    /// The client's own limit of calls in flight.
    pub fn max_in_flight(&self) -> NonZeroU32 {
        self.client.max_in_flight
    }

    /// The mounts the client may begin a key with.
    pub fn mounts(&self) -> &[String] {
        &self.client.mounts
    }

    /// Whether the client may call what is kept for operators.
    pub fn operator(&self) -> bool {
        self.client.operator
    }

    /// What the scheduler shares a class out by: the first 16 bytes of SHA-256 of the name.
    pub fn fairness(&self) -> [u8; 16] {
        self.client.fairness
    }

    /// Whether `key` lies under one of the client's mounts, by whole path parts. A key that is not
    /// a relative path of plain parts is under none.
    pub fn may_read(&self, key: &str) -> bool {
        is_plain_path(key)
            && self.client.mounts.iter().any(|mount| {
                key.strip_prefix(mount.as_str())
                    .is_some_and(|below| below.starts_with('/'))
            })
    }

    /// One of the client's calls in flight, held until it is dropped. Never waits.
    ///
    /// # Errors
    ///
    /// [`Reason::ClientInFlightLimit`] when the client is at its limit.
    pub fn take_slot(&self) -> Result<Slot, Reason> {
        let most = self.client.max_in_flight.get();
        self.client
            .in_flight
            .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                (held < most).then_some(held + 1)
            })
            .map(|_| Slot(Arc::clone(&self.client.in_flight)))
            .map_err(|_| Reason::ClientInFlightLimit)
    }
}

/// One call in flight of a client; dropping it frees the place.
#[derive(Debug)]
pub struct Slot(Arc<AtomicU32>);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A relative path with no `.`, `..` or empty part, no backslash and no control character: what
/// `op_local_file::validate_key` asks of a key, without its list of roots.
fn is_plain_path(path: &str) -> bool {
    !path.contains('\\')
        && !path.chars().any(char::is_control)
        && path.split('/').all(|part| !matches!(part, "" | "." | ".."))
}

fn is_client_name(name: &str) -> bool {
    (1..=MAX_CLIENT_NAME_BYTES).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn check_secret(client: &str, secret: &str) -> Result<(), ClientsError> {
    let client = || client.to_owned();
    if secret.is_empty() {
        Err(ClientsError::EmptySecret { client: client() })
    } else if !secret.bytes().all(|b| (b' '..=b'~').contains(&b)) {
        Err(ClientsError::UnsendableSecret { client: client() })
    } else if secret.len() < MIN_SECRET_BYTES {
        Err(ClientsError::ShortSecret { client: client() })
    } else {
        Ok(())
    }
}

fn check_count(count: usize) -> Result<(), ClientsError> {
    match count {
        0 => Err(ClientsError::NoClient),
        1..=MAX_CLIENTS => Ok(()),
        _ => Err(ClientsError::TooMany { count }),
    }
}

/// The rules every set of clients obeys, and the clients sorted by name.
fn checked(specs: Vec<ClientSpec>) -> Result<Vec<Client>, ClientsError> {
    check_count(specs.len())?;
    for (at, spec) in specs.iter().enumerate() {
        if !is_client_name(&spec.name) {
            return Err(ClientsError::BadName { number: at + 1 });
        }
        check_secret(&spec.name, &spec.secret)?;
        let mount_ok = |m: &String| m.len() <= MAX_NAME_BYTES && is_plain_path(m);
        if spec.mounts.len() > MAX_MOUNTS || !spec.mounts.iter().all(mount_ok) {
            return Err(ClientsError::BadMount {
                client: spec.name.clone(),
            });
        }
    }
    let mut clients: Vec<Client> = specs.into_iter().map(Client::new).collect();
    clients.sort_by(|a, b| a.name.cmp(&b.name));
    for (at, client) in clients.iter().enumerate() {
        for other in &clients[at + 1..] {
            if client.name == other.name {
                return Err(ClientsError::DuplicateName {
                    name: client.name.clone(),
                });
            }
            if client.digest == other.digest {
                return Err(ClientsError::DuplicateSecret {
                    first: client.name.clone(),
                    second: other.name.clone(),
                });
            }
        }
    }
    Ok(clients)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClientsFile {
    /// Absent is an empty list, which is refused as no client.
    #[serde(default)]
    client: Vec<Entry>,
}

/// One `[[client]]` table. No field has a default.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    name: String,
    secret_file: PathBuf,
    max_class: String,
    max_in_flight: NonZeroU32,
    mounts: Vec<String>,
    operator: bool,
}

/// The text of a regular file of at most `most` bytes that others can neither read nor write.
fn read_private(path: &Path, most: u64) -> Result<String, ReadFault> {
    // Opening a pipe would wait for a writer, so the kind is asked first. Both calls follow
    // symlinks.
    if !fs::metadata(path)?.is_file() {
        return Err(ReadFault::NotAFile);
    }
    let file = File::open(path)?;
    if file.metadata()?.permissions().mode() & OTHERS_READ_WRITE != 0 {
        return Err(ReadFault::OpenToOthers);
    }
    let mut bytes = Vec::new();
    file.take(most + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > most {
        return Err(ReadFault::TooLarge);
    }
    String::from_utf8(bytes).map_err(|_| ReadFault::NotText)
}

/// The secret of an entry's file, without the whitespace around it, as the callers read it.
fn read_secret(client: &str, path: &Path) -> Result<String, ClientsError> {
    if !path.is_absolute() {
        return Err(ClientsError::RelativeSecretFile {
            client: client.to_owned(),
        });
    }
    read_private(path, MAX_SECRET_FILE_BYTES)
        .map(|text| text.trim().to_owned())
        .map_err(|fault| ClientsError::SecretFile {
            client: client.to_owned(),
            fault,
        })
}

fn read_specs(path: &Path) -> Result<Vec<ClientSpec>, ClientsError> {
    let text = read_private(path, MAX_CLIENTS_FILE_BYTES).map_err(|fault| ClientsError::File {
        path: path.to_owned(),
        fault,
    })?;
    let file: ClientsFile = toml::from_str(&text).map_err(|error| {
        // Only the place: the library's message quotes the file.
        let at = error.span().map_or(0, |span| span.start);
        let above = text.as_bytes().iter().take(at).filter(|&&b| b == b'\n');
        ClientsError::Syntax {
            path: path.to_owned(),
            line: above.count() + 1,
        }
    })?;
    check_count(file.client.len())?;
    file.client
        .into_iter()
        .enumerate()
        .map(|(at, entry)| {
            // Checked first, so that the errors below can name the client.
            if !is_client_name(&entry.name) {
                return Err(ClientsError::BadName { number: at + 1 });
            }
            let max_class = entry
                .max_class
                .parse()
                .map_err(|_| ClientsError::BadClass {
                    client: entry.name.clone(),
                })?;
            Ok(ClientSpec {
                secret: read_secret(&entry.name, &entry.secret_file)?,
                name: entry.name,
                max_class,
                max_in_flight: entry.max_in_flight,
                mounts: entry.mounts,
                operator: entry.operator,
            })
        })
        .collect()
}

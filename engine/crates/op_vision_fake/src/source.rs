//! What the fake sees of an input: the hash it answers from, and what it was told. A file key is
//! checked against the caller's mounts first, so the answer to a key outside them is the same
//! whether the file exists or not.

use std::sync::atomic::Ordering;
use std::time::Duration;

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{FileKey, ImageSource, image_source};
use sha2::{Digest, Sha256};
use tonic::Status;

use crate::State;
use crate::auth::Client;
use crate::errors::{refuse, refuse_field};
use crate::steer::Steer;
use crate::validate::Images;

/// The hash an answer is made from.
pub(crate) type Seed = [u8; 32];

/// One image of a request.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) seed: Seed,
    pub(crate) steer: Steer,
}

pub(crate) fn seed_of(bytes: &[u8]) -> Seed {
    Sha256::digest(bytes).into()
}

/// Whether the key begins with one of the caller's mounts, by whole parts.
fn in_a_mount(key: &str, client: &Client, state: &State) -> bool {
    client.mounts.iter().any(|mount| {
        key.strip_prefix(mount.as_str())
            .is_some_and(|below| below.starts_with('/') || planted!(state, MountPrefixAccepted))
    })
}

/// The size of the held file `key` names.
pub(crate) fn held(key: &FileKey, client: &Client, state: &State) -> Result<i64, Reason> {
    if key.key.starts_with('/') || key.key.split('/').any(|part| part == "..") {
        return Err(Reason::RequestMalformed);
    }
    if !in_a_mount(&key.key, client, state) {
        return Err(Reason::MountNotAllowed);
    }
    let file = state
        .keys
        .iter()
        .find(|file| file.key == key.key)
        .ok_or(Reason::SourceMissing)?;
    if file.size_bytes != key.size_bytes && !planted!(state, SizeClaimIgnored) {
        return Err(Reason::SourceChanged);
    }
    Ok(file.size_bytes)
}

pub(crate) fn resolve(
    source: &ImageSource,
    client: &Client,
    state: &State,
) -> Result<Input, Reason> {
    match &source.source {
        None => Err(Reason::RequestMalformed),
        Some(image_source::Source::Content(bytes)) if bytes.is_empty() => Err(Reason::ImageCorrupt),
        Some(image_source::Source::Content(bytes)) => Ok(Input {
            seed: seed_of(bytes),
            steer: Steer::of(bytes),
        }),
        Some(image_source::Source::Key(key)) => {
            held(key, client, state)?;
            Ok(Input {
                seed: seed_of(format!("key:{}", key.key).as_bytes()),
                steer: Steer::default(),
            })
        }
    }
}

/// One image of a call: what to answer from, or why it has no result.
pub(crate) type Item = Result<Input, Reason>;

/// One call as the answers see it.
pub(crate) struct Call<'a> {
    pub(crate) state: &'a State,
    pub(crate) client: &'a Client,
    /// Zero, unless a planted defect makes every call answer differently.
    salt: u64,
}

fn refusal(reason: Reason, field: &str) -> Status {
    if reason == Reason::RequestMalformed {
        refuse_field(reason, field)
    } else {
        refuse(reason)
    }
}

impl<'a> Call<'a> {
    pub(crate) fn new(state: &'a State, client: &'a Client) -> Self {
        let salt = if planted!(state, AnswerChanges) {
            state.calls.fetch_add(1, Ordering::Relaxed) + 1
        } else {
            0
        };
        Self {
            state,
            client,
            salt,
        }
    }

    fn mix(&self, seed: Seed) -> Seed {
        if self.salt == 0 {
            return seed;
        }
        let mut hash = Sha256::new();
        hash.update(seed);
        hash.update(self.salt.to_le_bytes());
        hash.finalize().into()
    }

    /// The seed of a text.
    pub(crate) fn seed_of(&self, bytes: &[u8]) -> Seed {
        self.mix(seed_of(bytes))
    }

    /// The caller's reference, echoed.
    pub(crate) fn echo(&self, client_ref: &str) -> String {
        if planted!(self.state, ReferenceNotEchoed) {
            String::new()
        } else {
            client_ref.to_owned()
        }
    }

    fn item(&self, source: &ImageSource) -> (Item, Duration) {
        let input = match resolve(source, self.client, self.state) {
            Ok(input) => input,
            Err(reason) => return (Err(reason), Duration::ZERO),
        };
        let hold = input.steer.hold;
        let item = match input.steer.fail {
            Some(reason) => Err(reason),
            None if input.steer.corrupt && !planted!(self.state, CorruptAccepted) => {
                Err(Reason::ImageCorrupt)
            }
            None => Ok(Input {
                seed: self.mix(input.seed),
                ..input
            }),
        };
        (item, hold)
    }

    /// The images of a call and how long its work takes. A call on one image is refused when that
    /// image fails; a batch carries the failure in its item.
    pub(crate) fn admit(&self, images: Images<'_>) -> Result<(Vec<Item>, Duration), Status> {
        match images {
            Images::None => Ok((Vec::new(), Duration::ZERO)),
            Images::One(source) => {
                let source =
                    source.ok_or_else(|| refuse_field(Reason::RequestMalformed, "image"))?;
                match self.item(source) {
                    (Ok(input), hold) => Ok((vec![Ok(input)], hold)),
                    (Err(reason), _) => Err(refusal(reason, "image")),
                }
            }
            Images::Many(sources) => {
                let mut items = Vec::with_capacity(sources.len());
                let mut longest = Duration::ZERO;
                for source in sources {
                    let (item, hold) = self.item(source);
                    longest = longest.max(hold);
                    items.push(item);
                }
                Ok((items, longest))
            }
        }
    }
}

/// The image of a call on one image, after [`Call::admit`].
pub(crate) fn only(items: &[Item]) -> Result<Input, Status> {
    items
        .first()
        .and_then(|item| item.ok())
        .ok_or_else(|| refuse(Reason::EngineFault))
}

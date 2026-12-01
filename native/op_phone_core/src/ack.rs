//! The text of an ack, `"<kind>:<xid>:<key1>:<key2>"`, and its order.
//!
//! The server writes one per feed line (`INTERFACE.md` section 5): the kind with its version and
//! the position `(sync_xid, key1, key2)` the line sits at. The server's pattern is
//! `^[a-z_]+\.v[0-9]+:[0-9]+:[0-9]+:[0-9]+$` (lane W16); a checkpoint only ever moves forward, so
//! two acks of one kind are compared by position.

use std::fmt;

/// Why an ack text is refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("not an ack: {0:?}")]
pub struct AckError(pub String);

/// A position in one kind of the feed.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ack {
    /// The kind, such as `photo.v1`.
    pub kind: String,
    /// The transaction id of the mark.
    pub xid: u64,
    /// The first key of the mark.
    pub key1: u64,
    /// The second key of the mark.
    pub key2: u64,
}

impl Ack {
    /// Read the text the server wrote.
    ///
    /// # Errors
    ///
    /// [`AckError`] when it is not four `:`-separated parts, the first a `[a-z_]+.v[0-9]+` kind and
    /// the rest unsigned numbers.
    pub fn parse(text: &str) -> Result<Self, AckError> {
        let refuse = || AckError(text.to_owned());
        let mut parts = text.split(':');
        let (Some(kind), Some(xid), Some(key1), Some(key2), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Err(refuse());
        };
        if !is_kind(kind) {
            return Err(refuse());
        }
        let number = |digits: &str| {
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(refuse());
            }
            digits.parse::<u64>().map_err(|_| refuse())
        };
        Ok(Self {
            kind: kind.to_owned(),
            xid: number(xid)?,
            key1: number(key1)?,
            key2: number(key2)?,
        })
    }
}

fn is_kind(kind: &str) -> bool {
    let Some((name, version)) = kind.rsplit_once(".v") else {
        return false;
    };
    !name.is_empty()
        && name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
        && !version.is_empty()
        && version.bytes().all(|b| b.is_ascii_digit())
}

impl fmt::Display for Ack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}:{}:{}", self.kind, self.xid, self.key1, self.key2)
    }
}

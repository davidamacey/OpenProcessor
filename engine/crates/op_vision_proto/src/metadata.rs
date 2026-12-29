//! What a caller sends as gRPC metadata on every call of both layers (the liveness call of the
//! tensor layer excepted).

use std::str::FromStr;

use crate::reason::UnknownWord;

/// The key of the client's secret, as `Bearer SECRET`.
pub const AUTHORIZATION_KEY: &str = "authorization";
/// What stands before the secret in [`AUTHORIZATION_KEY`].
pub const BEARER_PREFIX: &str = "Bearer ";
/// The key of the client's name.
pub const CLIENT_KEY: &str = "op-client";
/// The key of the queue class. Absent means [`QueueClass::Bulk`].
pub const QUEUE_CLASS_KEY: &str = "op-queue-class";

/// How urgent a call is, highest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueClass {
    /// Someone watches the result arrive.
    Live,
    /// A person waits for the answer.
    Interactive,
    /// Large work that may wait.
    Bulk,
    /// Work that runs when the card has nothing else.
    Backfill,
}

impl QueueClass {
    /// Every class, highest first.
    pub const ALL: [Self; 4] = [Self::Live, Self::Interactive, Self::Bulk, Self::Backfill];

    /// The word on the wire.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Interactive => "interactive",
            Self::Bulk => "bulk",
            Self::Backfill => "backfill",
        }
    }

    /// Whether this class is more urgent than `other`.
    pub const fn outranks(self, other: Self) -> bool {
        (self as u8) < (other as u8)
    }
}

impl FromStr for QueueClass {
    type Err = UnknownWord;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|class| class.as_str() == word)
            .ok_or_else(|| UnknownWord(word.to_owned()))
    }
}

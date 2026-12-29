//! The one place a status is made: the reason's code, `google.rpc.ErrorInfo` always,
//! `google.rpc.RetryInfo` when the refusal passes by itself and `google.rpc.BadRequest` when a
//! field is named (<https://docs.rs/tonic-types/0.14.9/tonic_types/trait.StatusExt.html>). The
//! message of the status is the reason's word, or a sentence the engine words from what it serves:
//! it carries nothing of the request.

use std::collections::HashMap;
use std::time::Duration;

use op_vision_proto::reason::{ERROR_DOMAIN, Reason};
use tonic::Status;
use tonic_types::{ErrorDetails, StatusExt};

use crate::pb::{ItemState, ItemStatus};

/// The hint of a refusal that passes by itself, where the caller has no better one.
const RETRY_AFTER: Duration = Duration::from_millis(250);

/// The hint `reason` travels with: none unless it passes by itself.
fn hint(reason: Reason, asked: Option<Duration>) -> Option<Duration> {
    reason.retryable().then(|| asked.unwrap_or(RETRY_AFTER))
}

/// A refusal before it is a status.
#[derive(Debug, Clone)]
pub struct Refusal {
    reason: Reason,
    field: Option<String>,
    metadata: HashMap<String, String>,
    retry_after: Option<Duration>,
    said: Option<String>,
}

impl Refusal {
    /// The refusal the contract's table gives `reason`.
    pub fn new(reason: Reason) -> Self {
        Self {
            reason,
            field: None,
            metadata: HashMap::new(),
            retry_after: hint(reason, None),
            said: None,
        }
    }

    /// Why the call is refused.
    pub fn reason(&self) -> Reason {
        self.reason
    }

    /// Names the request field at fault, as a dotted path.
    #[must_use]
    pub fn field(mut self, path: &str) -> Self {
        self.field = Some(path.to_owned());
        self
    }

    /// Adds a fact to `ErrorInfo.metadata` (`model`, `limit`, `stage`). It travels to the caller:
    /// never a secret, a file name or anything read from a picture.
    #[must_use]
    pub fn fact(mut self, key: &'static str, value: impl Into<String>) -> Self {
        self.metadata.insert(key.to_owned(), value.into());
        self
    }

    /// Replaces the retry hint. A reason that does not pass by itself keeps none.
    #[must_use]
    pub fn retry_after(mut self, wait: Duration) -> Self {
        self.retry_after = hint(self.reason, Some(wait));
        self
    }

    /// The message of the status in place of the reason's word, where the word alone does not say
    /// what to do next (the models that are served). It travels to the caller: the engine's own words
    /// and the names it serves, never anything of the request.
    #[must_use]
    pub fn saying(mut self, message: impl Into<String>) -> Self {
        self.said = Some(message.into());
        self
    }

    /// The refusal as the status of one item of a batch, with its retry hint.
    pub fn item(&self) -> ItemStatus {
        item_status(Some(self.reason), self.retry_after)
    }

    /// The status of the refusal.
    pub fn status(self) -> Status {
        let word = self.reason.as_str();
        let mut details = ErrorDetails::with_error_info(word, ERROR_DOMAIN, self.metadata);
        if let Some(delay) = self.retry_after {
            details.set_retry_info(Some(delay));
        }
        if let Some(field) = self.field {
            details.add_bad_request_violation(field, word);
        }
        let message = self.said.unwrap_or_else(|| word.to_owned());
        Status::with_error_details(self.reason.code(), message, details)
    }
}

/// How one item of a batch, or one task of an `Analyze`, ended: done, or failed for `reason`,
/// with `retry` as the hint where the reason passes by itself.
pub fn item_status(reason: Option<Reason>, retry: Option<Duration>) -> ItemStatus {
    let Some(reason) = reason else {
        return ItemStatus {
            state: ItemState::Ok.into(),
            reason: String::new(),
            retry_delay: None,
        };
    };
    ItemStatus {
        state: ItemState::Failed.into(),
        reason: reason.as_str().to_owned(),
        retry_delay: hint(reason, retry).and_then(|delay| delay.try_into().ok()),
    }
}

#[cfg(test)]
mod tests {
    use tonic::Code;

    use super::*;

    const HINT: Duration = Duration::from_secs(3);

    #[test]
    fn a_refusal_carries_its_code_reason_domain_field_and_facts() {
        let status = Refusal::new(Reason::ImageTooLarge)
            .field("image.content")
            .fact("limit", "64")
            .status();
        assert_eq!(status.code(), Code::InvalidArgument);
        assert_eq!(status.message(), "IMAGE_TOO_LARGE");
        let info = status.get_details_error_info().unwrap();
        assert_eq!(info.reason, "IMAGE_TOO_LARGE");
        assert_eq!(info.domain, ERROR_DOMAIN);
        assert_eq!(info.metadata.get("limit").map(String::as_str), Some("64"));
        let bad = status.get_details_bad_request().unwrap();
        assert_eq!(bad.field_violations[0].field, "image.content");
        assert!(status.get_details_retry_info().is_none());
    }

    #[test]
    fn a_refusal_that_says_more_keeps_its_word_as_the_reason() {
        let status = Refusal::new(Reason::ModelUnknown)
            .field("model")
            .saying("the models served are: one")
            .status();
        assert_eq!(status.message(), "the models served are: one");
        let info = status.get_details_error_info().unwrap();
        assert_eq!(info.reason, "MODEL_UNKNOWN");
        let bad = status.get_details_bad_request().unwrap();
        assert_eq!(bad.field_violations[0].description, "MODEL_UNKNOWN");
    }

    #[test]
    fn only_a_refusal_that_passes_by_itself_has_a_retry_hint() {
        for reason in Reason::ALL {
            let status = Refusal::new(reason).status();
            let delay = status.get_details_retry_info().and_then(|r| r.retry_delay);
            assert_eq!(
                delay,
                reason.retryable().then_some(RETRY_AFTER),
                "{reason:?}"
            );
            let status = Refusal::new(reason).retry_after(HINT).status();
            let delay = status.get_details_retry_info().and_then(|r| r.retry_delay);
            assert_eq!(delay, reason.retryable().then_some(HINT), "{reason:?}");
        }
    }

    #[test]
    fn an_items_status_says_how_it_ended() {
        let done = item_status(None, Some(HINT));
        assert_eq!(done.state(), ItemState::Ok);
        assert_eq!(done.reason, "");
        assert!(done.retry_delay.is_none());

        let full = item_status(Some(Reason::MemoryBudget), Some(HINT));
        assert_eq!(full.state(), ItemState::Failed);
        assert_eq!(full.reason, "MEMORY_BUDGET");
        assert_eq!(full.retry_delay.map(|d| d.seconds), Some(3));
        let unhinted = item_status(Some(Reason::MemoryBudget), None);
        assert_eq!(unhinted.retry_delay.map(|d| d.nanos), Some(250_000_000));

        let broken = item_status(Some(Reason::ImageCorrupt), Some(HINT));
        assert!(broken.retry_delay.is_none());
    }
}

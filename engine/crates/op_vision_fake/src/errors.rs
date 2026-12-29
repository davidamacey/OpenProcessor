//! The one place a status is made: a code, `google.rpc.ErrorInfo` always,
//! `google.rpc.RetryInfo` when a retry can help and `google.rpc.BadRequest` when a field is named
//! (<https://docs.rs/tonic-types/0.14.9/tonic_types/trait.StatusExt.html>).

use std::collections::HashMap;
use std::time::Duration;

use op_vision_proto::reason::{ERROR_DOMAIN, Reason};
use op_vision_proto::v1beta1::{ItemState, ItemStatus};
use tonic::{Code, Status};
use tonic_types::{ErrorDetails, StatusExt};

/// The hint of a refusal that passes by itself.
const RETRY_AFTER: Duration = Duration::from_millis(250);

/// A refusal before it is a status. The fields are what a planted defect changes.
pub(crate) struct Refusal<'a> {
    pub(crate) reason: Reason,
    pub(crate) code: Code,
    pub(crate) hint: Option<Duration>,
    /// The request field at fault.
    pub(crate) field: Option<&'a str>,
    /// Where the call was when it was given up.
    pub(crate) stage: Option<&'a str>,
    /// What a person reads; without it the reason's word.
    pub(crate) message: Option<String>,
}

impl Refusal<'_> {
    /// The refusal the contract's table gives `reason`.
    pub(crate) fn new(reason: Reason) -> Self {
        Self {
            reason,
            code: reason.code(),
            hint: reason.retryable().then_some(RETRY_AFTER),
            field: None,
            stage: None,
            message: None,
        }
    }

    pub(crate) fn status(self) -> Status {
        let mut metadata = HashMap::new();
        if let Some(stage) = self.stage {
            metadata.insert("stage".to_owned(), stage.to_owned());
        }
        let word = self.reason.as_str();
        let mut details = ErrorDetails::with_error_info(word, ERROR_DOMAIN, metadata);
        if let Some(delay) = self.hint {
            details.set_retry_info(Some(delay));
        }
        if let Some(field) = self.field {
            details.add_bad_request_violation(field, word);
        }
        let message = self.message.unwrap_or_else(|| word.to_owned());
        Status::with_error_details(self.code, message, details)
    }
}

/// The refusal of `reason`, as the contract's table gives it.
pub(crate) fn refuse(reason: Reason) -> Status {
    Refusal::new(reason).status()
}

/// The refusal that names the field at fault.
pub(crate) fn refuse_field(reason: Reason, field: &str) -> Status {
    let mut refusal = Refusal::new(reason);
    refusal.field = Some(field);
    refusal.status()
}

/// The refusal that names the field at fault and tells a person what would have been taken. The message
/// holds names of the engine's own and nothing of the request.
pub(crate) fn refuse_saying(reason: Reason, field: &str, message: String) -> Status {
    let mut refusal = Refusal::new(reason);
    refusal.field = Some(field);
    refusal.message = Some(message);
    refusal.status()
}

/// The engine's own answer to a call that ran out of time.
pub(crate) fn out_of_time() -> Status {
    let mut refusal = Refusal::new(Reason::Deadline);
    refusal.stage = Some("model");
    refusal.status()
}

/// How one item of a batch ended: done, or failed for `reason`.
pub(crate) fn item_status(reason: Option<Reason>) -> ItemStatus {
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
        retry_delay: Refusal::new(reason)
            .hint
            .and_then(|delay| delay.try_into().ok()),
    }
}

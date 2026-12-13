//! The answer to a finished upload: one parser for the core's own tus upload and for the shell's
//! background session, which hands over the raw status, headers and body.
//!
//! A `2xx` is accepted (`OP-Image-Id`, `OP-Result`, tusd's hook sets them on the final response); a
//! `4xx` is a refusal with the served code and sentence (`{"detail": {"error", "message"}}`, the
//! body the `pre-create` hook answers, read by the client's own `refusal`), whose sentence falls back
//! to the one the server served in its configuration; anything else is the server's trouble and is tried again later, after
//! the `Retry-After` it sent when it sent one (`INTERFACE.md` section 7). Header names match without regard to case (RFC 9110 section 5.1) and
//! at most [`MAX_BODY_BYTES`] of the body are read.

use std::collections::BTreeMap;

use crate::client::{ClientError, Response, delay_seconds, refusal};

/// The most bytes of an answer's body that are read.
pub const MAX_BODY_BYTES: usize = 64 * 1024;

/// The code of a refusal that carried none.
pub const UNCODED_REFUSAL: &str = "refused";

/// The code of a server's answer that was neither a success nor a refusal and said nothing more.
pub const SERVER_TROUBLE: &str = "server";

/// The code of the 503 that asks the phone to slow down: the server is still processing earlier
/// photos.
pub const PROCESSING_BACKLOG: &str = "processing_backlog";

/// The code the server refuses a member with while it does not know the member's original.
pub const ORIGINAL_UNKNOWN: &str = "upload_original_unknown";

/// The raw answer of a finished upload.
#[derive(Debug, Clone, Copy)]
pub struct RawAnswer<'a> {
    /// The HTTP status.
    pub status: u16,
    /// The response headers, names in any case.
    pub headers: &'a [(String, String)],
    /// The response body.
    pub body: &'a [u8],
}

/// What an answer means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// The server took the file.
    Accepted {
        /// `OP-Image-Id`, when the answer carried it (the caller falls back to the id the core
        /// computed).
        image_id: Option<String>,
        /// `OP-Result`: `accepted`, `duplicate` or `member`; empty when absent.
        result: String,
    },
    /// The server refused the file.
    Refused {
        /// The served error code.
        code: String,
        /// The served sentence, `None` when neither the answer nor the configuration has one.
        sentence: Option<String>,
    },
    /// The server failed or answered something else: try again later.
    Retry {
        /// The served error code of the answer's body (`storage_unavailable`,
        /// `processing_backlog`), `server` when it had none.
        code: String,
        /// The served sentence, when the body had one.
        sentence: Option<String>,
        /// The `Retry-After` of the answer, in seconds (RFC 9110 section 10.2.3).
        retry_after: Option<u64>,
    },
}

/// The value of header `name`, without regard to case.
#[must_use]
pub fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(have, _)| have.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.trim())
}

/// Read what `answer` means; `refusals` is the served `PhoneConfig.refusals` (code to sentence).
#[must_use]
pub fn parse(answer: &RawAnswer<'_>, refusals: &BTreeMap<String, String>) -> Verdict {
    match answer.status {
        200..=299 => Verdict::Accepted {
            image_id: header(answer.headers, "op-image-id")
                .filter(|id| !id.is_empty())
                .map(str::to_owned),
            result: header(answer.headers, "op-result")
                .unwrap_or_default()
                .to_owned(),
        },
        400..=499 => {
            let response = Response {
                status: answer.status,
                body: answer.body[..answer.body.len().min(MAX_BODY_BYTES)].to_vec(),
                retry_after: None,
            };
            let (code, message) = match refusal(&response) {
                ClientError::Refused { code, message, .. } => (code, message),
                _ => (String::new(), String::new()),
            };
            let (code, sentence) = refusal_words(&code, &message, refusals);
            Verdict::Refused { code, sentence }
        }
        _ => {
            let response = Response {
                status: answer.status,
                body: answer.body[..answer.body.len().min(MAX_BODY_BYTES)].to_vec(),
                retry_after: None,
            };
            let (code, sentence) = match refusal(&response) {
                ClientError::Refused { code, message, .. } if !code.is_empty() => {
                    (code, (!message.is_empty()).then_some(message))
                }
                _ => (SERVER_TROUBLE.to_owned(), None),
            };
            Verdict::Retry {
                code,
                sentence,
                retry_after: header(answer.headers, "retry-after").and_then(delay_seconds),
            }
        }
    }
}

/// The code and sentence of a refusal: an empty code is [`UNCODED_REFUSAL`], and an empty sentence is
/// the one the server served for the code, if it served one.
#[must_use]
pub fn refusal_words(
    code: &str,
    message: &str,
    refusals: &BTreeMap<String, String>,
) -> (String, Option<String>) {
    let code = if code.is_empty() {
        UNCODED_REFUSAL.to_owned()
    } else {
        code.to_owned()
    };
    let sentence = (!message.is_empty())
        .then(|| message.to_owned())
        .or_else(|| refusals.get(&code).cloned());
    (code, sentence)
}

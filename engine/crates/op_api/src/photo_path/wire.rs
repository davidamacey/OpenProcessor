//! The wire shapes every photo-path call shares: an item's error and the list of answers
//! (`INTERFACE.md` section 3).

use op_local_file::KeyError;
use serde::Serialize;
use serde_json::Value;

use crate::errors::{ApiError, Loc, ValidationIssue};

/// Why one item of a call failed. The call itself is still answered 200.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The key is not a valid key, or not the form the call takes.
    BadKey,
    /// No file or object has this key.
    NotFound,
    /// The file exists and cannot be read.
    NotReadable,
    /// The file is over a size limit.
    TooLarge,
    /// The call is not allowed on this key (another project's, or outside the store).
    NotAllowed,
    /// The store holds something else under the key (another size).
    Conflict,
    /// `raw_preview`: ExifTool does not find a camera RAW in the file's content.
    NotARaw,
    /// `raw_preview`: the RAW carries no JPEG picture.
    NoEmbeddedJpeg,
    /// `raw_preview`: the RAW lists a JPEG, but what ExifTool extracts is not a JPEG of the stated size.
    NotAJpeg,
    /// `quarantine_files`: the mount or the folder cannot be written (a read-only file system or a
    /// refused permission).
    ReadOnly,
    /// `quarantine_files`: the rename would cross a mount (`EXDEV`); a move is never a copy and a delete.
    CrossDevice,
    /// `adopt_upload`: the file's SHA-256 is not the one the phone declared.
    DigestMismatch,
    /// Any other failure; the detail is the cause's text, never a credential.
    Failed,
}

/// `{"kind": "<code>", "detail": "<text>"}`: the `error` of an item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ItemError {
    /// What kind of failure.
    pub kind: ErrorKind,
    /// A sentence for a person reading a log.
    pub detail: String,
}

impl ItemError {
    /// An error of `kind` with `detail`.
    #[must_use]
    pub fn new(kind: ErrorKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }
}

impl From<KeyError> for ItemError {
    /// A key the rule refuses is `bad_key`; one that resolves outside its root is `not_allowed`;
    /// a file that is not there is `not_found`, any other read failure `not_readable`.
    fn from(e: KeyError) -> Self {
        let kind = match &e {
            KeyError::Invalid { .. }
            | KeyError::UnknownRoot { .. }
            | KeyError::NotLocal { .. }
            | KeyError::NotAnOriginal { .. }
            | KeyError::NotAStoredSource { .. } => ErrorKind::BadKey,
            KeyError::OutsideRoot { .. } => ErrorKind::NotAllowed,
            KeyError::Unresolvable { source, .. } => match source.kind() {
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory => {
                    ErrorKind::NotFound
                }
                _ => ErrorKind::NotReadable,
            },
        };
        Self::new(kind, e.to_string())
    }
}

/// The 422 of a call whose body breaks a rule at one field: `loc` is `["body", field]`, or
/// `["body", field, index]` for entry `index` of a list field. FastAPI's shape, which the clients
/// of the calls already read.
#[must_use]
pub fn body_field_refusal(
    field: &str,
    index: Option<usize>,
    msg: impl Into<String>,
    kind: &str,
) -> ApiError {
    let mut loc = vec![Loc::Field("body".into()), Loc::Field(field.into())];
    loc.extend(index.map(Loc::Index));
    ApiError::validation(&[ValidationIssue {
        loc,
        msg: msg.into(),
        kind: kind.into(),
    }])
}

/// The body of a call's 200 answer: one entry per input item, in input order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ItemResults {
    /// An entry is the call's own result object, or `{"<key field>": "<key>", "error": {...}}`.
    pub results: Vec<Value>,
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    #[test]
    fn an_item_error_is_kind_and_detail_with_the_snake_case_code() {
        let e = ItemError::new(ErrorKind::NotReadable, "no");
        assert_eq!(
            serde_json::to_value(&e).unwrap(),
            serde_json::json!({"kind": "not_readable", "detail": "no"})
        );
        for (kind, code) in [
            (ErrorKind::BadKey, "bad_key"),
            (ErrorKind::NotFound, "not_found"),
            (ErrorKind::TooLarge, "too_large"),
            (ErrorKind::NotAllowed, "not_allowed"),
            (ErrorKind::Conflict, "conflict"),
            (ErrorKind::NotARaw, "not_a_raw"),
            (ErrorKind::NoEmbeddedJpeg, "no_embedded_jpeg"),
            (ErrorKind::NotAJpeg, "not_a_jpeg"),
            (ErrorKind::ReadOnly, "read_only"),
            (ErrorKind::CrossDevice, "cross_device"),
            (ErrorKind::DigestMismatch, "digest_mismatch"),
            (ErrorKind::Failed, "failed"),
        ] {
            assert_eq!(serde_json::to_value(kind).unwrap(), code);
        }
    }

    #[test]
    fn a_key_error_maps_to_the_kind_a_caller_acts_on() {
        let key = || "k".to_owned();
        let kind_of = |e: KeyError| ItemError::from(e).kind;
        assert_eq!(
            kind_of(KeyError::NotAnOriginal { key: key() }),
            ErrorKind::BadKey
        );
        assert_eq!(
            kind_of(KeyError::NotAStoredSource { key: key() }),
            ErrorKind::BadKey
        );
        assert_eq!(
            kind_of(KeyError::OutsideRoot { key: key() }),
            ErrorKind::NotAllowed
        );
        let unresolvable = |kind| KeyError::Unresolvable {
            key: key(),
            source: io::Error::from(kind),
        };
        assert_eq!(
            kind_of(unresolvable(io::ErrorKind::NotFound)),
            ErrorKind::NotFound
        );
        assert_eq!(
            kind_of(unresolvable(io::ErrorKind::PermissionDenied)),
            ErrorKind::NotReadable
        );
    }
}

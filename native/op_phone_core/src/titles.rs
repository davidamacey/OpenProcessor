//! Title drafts: the memories that want one from this phone and the drafts the phone wrote
//! (`INTERFACE.md` sections 7 and 10).
//!
//! The server sends words (never a picture, never a face); the shell's on-device model writes one
//! line per memory; the core checks the line and sends it back with the facts revision it was
//! written for. A draft is a suggestion: it becomes the memory's title only when the person uses
//! it on the server, so nothing here sets a title.

use crate::client::{ApiClient, CancelToken, ClientError};
use crate::hints::HintError;
use crate::wire_hints::{
    MAX_TITLE_DRAFT_CHARS, MAX_TITLE_REQUESTS, TitleDraftAnswer, TitleDraftItem, TitleRequest,
};

/// Pages read before a server that keeps naming a next page is given up on (50 memories each).
const MAX_PAGES: usize = 10;

/// Refuse a draft the server would refuse: empty, above 80 characters or more than one line.
///
/// # Errors
///
/// [`HintError::Invalid`] naming the problem.
pub fn check_draft(draft: &str) -> Result<(), HintError> {
    let trimmed = draft.trim();
    if trimmed.is_empty() {
        return Err(HintError::Invalid("a draft has words".into()));
    }
    if trimmed.chars().count() > MAX_TITLE_DRAFT_CHARS {
        return Err(HintError::Invalid(
            "a draft is at most 80 characters".into(),
        ));
    }
    if trimmed.contains(['\r', '\n']) {
        return Err(HintError::Invalid("a draft is one line".into()));
    }
    Ok(())
}

/// The title calls of one device.
#[derive(Debug, Clone)]
pub struct Titles {
    client: ApiClient,
}

impl Titles {
    /// The calls over the client.
    #[must_use]
    pub fn new(client: ApiClient) -> Self {
        Self { client }
    }

    /// The memories that want a draft from this phone, every page up to 500.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn requests(&self, cancel: &CancelToken) -> Result<Vec<TitleRequest>, ClientError> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let page = self
                .client
                .title_requests(cursor.as_deref(), cancel)
                .await?;
            out.extend(page.items);
            cursor = page.next_cursor;
            if cursor.is_none() {
                break;
            }
        }
        Ok(out)
    }

    /// Send drafts, 50 at a time. The answers are summed: what the server kept, and each draft it
    /// refused with its served sentence.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; a server with drafts off answers `title_drafts_off`, a
    /// [`ClientError::Refused`] with its own words.
    pub async fn send_drafts(
        &self,
        drafts: &[TitleDraftItem],
        cancel: &CancelToken,
    ) -> Result<TitleDraftAnswer, ClientError> {
        let mut total = TitleDraftAnswer {
            stored: 0,
            refused: Vec::new(),
        };
        for chunk in drafts.chunks(MAX_TITLE_REQUESTS) {
            let answer = self.client.send_title_drafts(chunk, cancel).await?;
            total.stored += answer.stored;
            total.refused.extend(answer.refused);
        }
        Ok(total)
    }
}

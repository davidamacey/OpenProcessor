//! The title-draft calls (`INTERFACE.md` section 10).

use super::{ApiClient, CancelToken, ClientError, Route};
use crate::wire_hints::{TitleDraftAnswer, TitleDraftBatch, TitleDraftItem, TitleRequests};

impl ApiClient {
    /// `GET .../phone/title_requests?device_id=&cursor=`: one page of the memories that want a
    /// draft from this device.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn title_requests(
        &self,
        cursor: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<TitleRequests, ClientError> {
        let none: Option<&()> = None;
        let route = Route::TitleRequests {
            device_id: self.device_id(),
            cursor,
        };
        self.call(route, none, cancel).await
    }

    /// `POST .../phone/title_drafts`: at most 50 drafts. A draft of an older facts revision comes
    /// back in `refused`, not as an error; a server with drafts off answers a refusal.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn send_title_drafts(
        &self,
        items: &[TitleDraftItem],
        cancel: &CancelToken,
    ) -> Result<TitleDraftAnswer, ClientError> {
        let request = TitleDraftBatch {
            device_id: self.device_id().to_owned(),
            items: items.to_vec(),
        };
        self.call(Route::TitleDrafts, Some(&request), cancel).await
    }
}

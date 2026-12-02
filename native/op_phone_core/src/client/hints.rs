//! The hint call (`INTERFACE.md` section 10): one batch of the phone's readings.

use super::{ApiClient, CancelToken, ClientError, Route};
use crate::wire_hints::{HintBatch, HintBatchAnswer, HintItem};

impl ApiClient {
    /// `POST .../phone/hints`: at most 200 readings. The server keeps one reading per photo, kind
    /// and device model, so a repeat after a lost answer changes nothing.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn send_hints(
        &self,
        items: &[HintItem],
        cancel: &CancelToken,
    ) -> Result<HintBatchAnswer, ClientError> {
        let request = HintBatch {
            device_id: self.device_id().to_owned(),
            items: items.to_vec(),
        };
        self.call(Route::Hints, Some(&request), cancel).await
    }
}

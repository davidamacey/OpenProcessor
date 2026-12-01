//! The feed's calls: open the stream, post the acks, drop the checkpoints
//! (`INTERFACE.md` section 5).

use super::{ApiClient, ByteStream, CancelToken, ClientError, Route};
use crate::ack::Ack;
use crate::wire::{SyncAckRequest, SyncResetRequest, SyncStreamRequest};

impl ApiClient {
    /// Open `POST .../phone/sync/stream` for `kinds`; the answer is JSON lines.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; a 422 `sync_type_unknown` is a [`ClientError::Refused`].
    pub async fn open_feed(
        &self,
        kinds: &[String],
        reset: bool,
        cancel: &CancelToken,
    ) -> Result<ByteStream, ClientError> {
        let request = SyncStreamRequest {
            device_id: self.device_id().to_owned(),
            kinds: kinds.to_vec(),
            reset,
        };
        self.open_stream(&request, cancel).await
    }

    /// Post the checkpoints the store now holds (`POST .../phone/sync/ack`, 204); a smaller ack is
    /// ignored by the server, so a repeat changes nothing.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn post_acks(&self, acks: &[Ack], cancel: &CancelToken) -> Result<(), ClientError> {
        if acks.is_empty() {
            return Ok(());
        }
        let request = SyncAckRequest {
            device_id: self.device_id().to_owned(),
            acks: acks.iter().map(ToString::to_string).collect(),
        };
        self.call_empty(Route::SyncAck, Some(&request), cancel)
            .await
    }

    /// Drop the server's checkpoints of `kinds` (`DELETE .../phone/sync/ack`, 204): the app's own
    /// reset.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn drop_checkpoints(
        &self,
        kinds: &[String],
        cancel: &CancelToken,
    ) -> Result<(), ClientError> {
        let request = SyncResetRequest {
            device_id: self.device_id().to_owned(),
            kinds: kinds.to_vec(),
        };
        self.call_empty(Route::SyncReset, Some(&request), cancel)
            .await
    }
}

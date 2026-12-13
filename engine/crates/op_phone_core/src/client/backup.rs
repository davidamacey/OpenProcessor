//! The backup calls: check, verify and the `phone` import batch (`INTERFACE.md` section 8).

use super::{ApiClient, CancelToken, ClientError, Route};
use crate::wire::{
    BackupCheckAnswer, BackupCheckRequest, CheckItem, CheckResult, ImportBatchRequest,
    ImportBatchResult, VerifyAnswer, VerifyItem, VerifyRequest,
};

impl ApiClient {
    /// Ask which of `items` the library holds, in calls of at most `limit` items (the served
    /// `check_max_items`). The answers are plans, never proofs.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn check(
        &self,
        items: &[CheckItem],
        limit: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<CheckResult>, ClientError> {
        let mut out = Vec::with_capacity(items.len());
        for chunk in items.chunks(limit.max(1)) {
            let request = BackupCheckRequest {
                device_id: self.device_id().to_owned(),
                items: chunk.to_vec(),
            };
            let answer: BackupCheckAnswer = self
                .call(Route::BackupCheck, Some(&request), cancel)
                .await?;
            out.extend(answer.items);
        }
        Ok(out)
    }

    /// Prove the stored copies of `items`, in calls of at most `limit` items (the served
    /// `verify_max_items`). The answer joins the calls': every outcome, and the longest wait any
    /// call asked for before verifying again.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn verify(
        &self,
        items: &[VerifyItem],
        limit: usize,
        cancel: &CancelToken,
    ) -> Result<VerifyAnswer, ClientError> {
        let mut out = VerifyAnswer {
            items: Vec::with_capacity(items.len()),
            recheck_after_s: None,
        };
        for chunk in items.chunks(limit.max(1)) {
            let request = VerifyRequest {
                device_id: self.device_id().to_owned(),
                items: chunk.to_vec(),
            };
            let answer: VerifyAnswer = self
                .call(Route::BackupVerify, Some(&request), cancel)
                .await?;
            out.items.extend(answer.items);
            out.recheck_after_s = out.recheck_after_s.max(answer.recheck_after_s);
        }
        Ok(out)
    }

    /// Describe photos now on the server (`POST .../imports/phone/batch`); the server keeps every
    /// field the person changed. At most [`MAX_IMPORT_ITEMS`](crate::wire::MAX_IMPORT_ITEMS) per
    /// call.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn import_batch(
        &self,
        request: &ImportBatchRequest,
        cancel: &CancelToken,
    ) -> Result<ImportBatchResult, ClientError> {
        self.call(Route::ImportBatch, Some(request), cancel).await
    }
}

//! What the backup record offers the shell's on-device reader and viewer: the photos not read yet, the
//! mark that one was read, and the phone's own copy of a photo of the library.

use super::backup::{Backup, BackupError};
use crate::store::browse::Page;
use crate::store::hint_assets::{self, UploadedAsset};
use crate::store::own_copy;

impl Backup {
    /// The backed-up photos still on the phone that no reading has covered, oldest first, a page at a
    /// time (`after` is the `next` of the page before).
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`], or [`crate::store::StoreError::Invalid`] inside it for a cursor this
    /// read did not give.
    pub fn uploaded_assets(
        &self,
        after: Option<&str>,
        limit: u32,
    ) -> Result<Page<UploadedAsset>, BackupError> {
        Ok(hint_assets::uploaded_assets(
            self.store().conn(),
            after,
            limit,
        )?)
    }

    /// Record that the reader read these assets, so the list does not return them again; returns how
    /// many were marked. A changed file clears its mark: it is a new photo to the server.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn mark_hinted(&self, local_refs: &[String], now_ms: i64) -> Result<u64, BackupError> {
        Ok(self
            .store()
            .write(|tx| hint_assets::mark_hinted(tx, local_refs, now_ms))?)
    }

    /// The asset of the phone that is this photo of the library, `None` when the phone does not hold
    /// it (never had it, deleted it, or the server does not hold it yet).
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn local_ref_for_image(&self, image_id: &str) -> Result<Option<String>, BackupError> {
        Ok(own_copy::local_ref_for_image(
            self.store().conn(),
            image_id,
        )?)
    }
}

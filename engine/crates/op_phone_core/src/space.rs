//! Freeing up space and the two delete syncs (`INTERFACE.md` sections 6 and 8, owner answers 5 and 6).
//!
//! The core decides what may be offered; the shell asks the person and deletes on the phone (the
//! system asks again). Three rules hold here and nowhere else is a verdict made:
//!
//! * An asset is offered for deletion from the phone only when the server proved, in this call,
//!   that it holds every resource of the asset byte for byte (`kept`). A resource the server
//!   answers `different` or `missing` is queued for upload again; a `not_stored` one keeps its
//!   state and the asset is not offered; so is one the server still `processing`: it holds the
//!   bytes safely but has not finished with them, which proves nothing yet; so is an asset the phone
//!   lists otherwise than when it was hashed: the server's copy is of the photo before that edit.
//! * What the phone deleted is trashed on the server only for assets the store marked as deleted
//!   from the phone, and only when the server changed exactly the photos named.
//! * Nothing here deletes from the phone and nothing on the server is erased: the server's trash
//!   keeps a photo and `restore_on_server` brings it back.

use std::collections::{BTreeMap, BTreeSet};

use crate::backup::{Backup, BackupError};
use crate::client::CancelToken;
use crate::planner::{apply_verify, item_ref};
use crate::store::StoreError;
use crate::store::assets::{self, AssetRow, AssetState, LocalAsset};
use crate::store::browse::Page;
use crate::store::space::{self, HeldAsset};
use crate::wire::{PhoneConfig, VerifyItem, VerifyResult};

/// The most assets one [`Backup::verify_for_deletion`] call takes: one batch of the free-up list.
pub const FREE_UP_BATCH: usize = 500;

/// What proving a batch of assets found.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeletionVerdict {
    /// The assets whose every resource the server holds byte for byte, in the order asked.
    pub offered: Vec<HeldAsset>,
    /// The assets asked about that are not offered (a resource differs, is missing, was declined or
    /// is still processing on the server, was never hashed or was edited since, or the asset left the
    /// phone meanwhile).
    pub refused: u32,
    /// The resources the server answered `different` or `missing`: queued for upload again.
    pub requeued: u32,
}

/// What a trash on the server did.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Trashed {
    /// The photos moved to the server's trash, to pass to [`Backup::restore_on_server`] to undo it.
    pub image_ids: Vec<String>,
}

fn invalid_batch(count: usize) -> BackupError {
    BackupError::Store(StoreError::Invalid {
        what: "batch of assets (at most FREE_UP_BATCH)",
        value: count.to_string(),
    })
}

impl Backup {
    /// The assets the server holds byte for byte that are older than `created_before_ms`, oldest
    /// first: the candidates of freeing up space. Every one is proved again by
    /// [`Self::verify_for_deletion`] before it is offered.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn free_up_candidates(
        &self,
        created_before_ms: i64,
        after: Option<&str>,
        limit: u32,
    ) -> Result<Page<HeldAsset>, BackupError> {
        Ok(space::free_up_candidates(
            self.store().conn(),
            created_before_ms,
            after,
            limit,
        )?)
    }

    /// Prove the stored copies of these assets, up to [`FREE_UP_BATCH`], right now: every resource
    /// is verified in calls of the served size and the verdicts are applied (`different` and
    /// `missing` queue the upload again). `current` is every resource of these assets as the phone's
    /// library lists them now. Only an asset all of whose resources came back `kept` and that is listed
    /// as it was hashed is offered; an edit the backup has not read yet keeps its asset out.
    ///
    /// # Errors
    ///
    /// [`BackupError`]; a batch over [`FREE_UP_BATCH`] is [`StoreError::Invalid`].
    pub async fn verify_for_deletion(
        &self,
        config: &PhoneConfig,
        local_refs: &[String],
        current: &[LocalAsset],
        cancel: &CancelToken,
    ) -> Result<DeletionVerdict, BackupError> {
        if local_refs.len() > FREE_UP_BATCH {
            return Err(invalid_batch(local_refs.len()));
        }
        let items: Vec<VerifyItem> = assets::of_refs(self.store().conn(), local_refs)?
            .into_iter()
            .filter_map(|row| {
                Some(VerifyItem {
                    item_ref: item_ref(&row.key),
                    image_id: row.image_id?,
                    sha256: row.sha256?,
                })
            })
            .collect();
        let answer = self
            .client
            .verify(&items, config.verify_max_items as usize, cancel)
            .await?;
        apply_verify(&mut self.store(), &items, &answer.items)?;
        let mut kept: BTreeSet<&str> = BTreeSet::new();
        let mut requeued = 0;
        for outcome in &answer.items {
            match outcome.result {
                VerifyResult::Kept => {
                    kept.insert(outcome.item_ref.as_str());
                }
                VerifyResult::Different | VerifyResult::Missing => requeued += 1,
                VerifyResult::NotStored | VerifyResult::Processing => {}
            }
        }
        let proved: BTreeMap<&str, &str> = items
            .iter()
            .filter(|item| kept.contains(item.item_ref.as_str()))
            .map(|item| (item.item_ref.as_str(), item.sha256.as_str()))
            .collect();
        let offered = self.still_proved(local_refs, current, &proved)?;
        Ok(DeletionVerdict {
            refused: u32::try_from(local_refs.len() - offered.len()).unwrap_or(u32::MAX),
            requeued,
            offered,
        })
    }

    /// The assets that may go, in the order asked. The rows are read again after the server answered: an
    /// asset is offered when each of its rows holds the bytes `proved` (item reference to SHA-256) and
    /// each resource the phone lists for it is one of these rows, unchanged.
    fn still_proved(
        &self,
        local_refs: &[String],
        current: &[LocalAsset],
        proved: &BTreeMap<&str, &str>,
    ) -> Result<Vec<HeldAsset>, BackupError> {
        let mut rows: BTreeMap<String, Vec<AssetRow>> = BTreeMap::new();
        let found = assets::of_refs(self.store().conn(), local_refs)?;
        for row in found {
            rows.entry(row.key.local_ref.clone()).or_default().push(row);
        }
        let mut listed: BTreeMap<&str, Vec<&LocalAsset>> = BTreeMap::new();
        for resource in current {
            listed
                .entry(resource.key.local_ref.as_str())
                .or_default()
                .push(resource);
        }
        let mut offered = Vec::new();
        for local_ref in local_refs {
            // Taken out of both maps, so a reference named twice is offered once.
            let (Some(rows), Some(listed)) =
                (rows.remove(local_ref), listed.remove(local_ref.as_str()))
            else {
                continue;
            };
            let held = rows.iter().all(|row| {
                row.state == AssetState::Verified
                    && row.sha256.is_some()
                    && row.sha256.as_deref() == proved.get(item_ref(&row.key).as_str()).copied()
            });
            let same = listed.iter().all(|resource| {
                rows.iter()
                    .any(|row| row.key == resource.key && assets::unchanged(row, resource))
            });
            if held && same {
                offered.push(HeldAsset {
                    local_ref: local_ref.clone(),
                    size_bytes: rows.iter().filter_map(|row| row.size).sum(),
                    created_ms: rows[0].created_ms,
                });
            }
        }
        Ok(offered)
    }

    /// The assets the server has erased or trashed that are still on the phone, oldest first: the
    /// list the person is asked about before they are deleted here.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn deleted_on_server(
        &self,
        after: Option<&str>,
        limit: u32,
    ) -> Result<Page<HeldAsset>, BackupError> {
        Ok(space::deleted_on_server(self.store().conn(), after, limit)?)
    }

    /// The person keeps these server-deleted assets on the phone and wants them backed up again:
    /// their resources are checked and uploaded like any other. Returns how many resources.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn back_up_again(&self, local_refs: &[String]) -> Result<u64, BackupError> {
        Ok(self
            .store()
            .write(|tx| assets::requeue_server_deleted(tx, local_refs))?)
    }

    /// Move the originals of these assets, which the phone deleted, to the server's trash. The
    /// server must change exactly the photos named; then the assets are forgotten (nothing is left
    /// to care for) and the image ids are returned for an undo. Assets the phone did not delete are
    /// not touched.
    ///
    /// # Errors
    ///
    /// [`BackupError::ServerCount`] when the server changed another number of photos (nothing is
    /// forgotten, so the list is offered again); [`BackupError::Client`].
    pub async fn trash_deleted(
        &self,
        local_refs: &[String],
        cancel: &CancelToken,
    ) -> Result<Trashed, BackupError> {
        let found = space::deleted_originals(self.store().conn(), local_refs)?;
        let image_ids: Vec<String> = found
            .iter()
            .map(|(_, image_id)| image_id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if image_ids.is_empty() {
            return Ok(Trashed::default());
        }
        let changed = self.client.trash(&image_ids, cancel).await?;
        if changed as usize != image_ids.len() {
            return Err(BackupError::ServerCount {
                asked: image_ids.len(),
                changed,
            });
        }
        let done: BTreeSet<String> = found.into_iter().map(|(local_ref, _)| local_ref).collect();
        self.forget(&done.into_iter().collect::<Vec<_>>())?;
        Ok(Trashed { image_ids })
    }

    /// Undo [`Self::trash_deleted`]: move these photos out of the server's trash. Returns how many.
    ///
    /// # Errors
    ///
    /// [`BackupError::ServerCount`] when the server restored another number of photos;
    /// [`BackupError::Client`].
    pub async fn restore_on_server(
        &self,
        image_ids: &[String],
        cancel: &CancelToken,
    ) -> Result<u32, BackupError> {
        let changed = self.client.restore(image_ids, cancel).await?;
        if changed as usize != image_ids.len() {
            return Err(BackupError::ServerCount {
                asked: image_ids.len(),
                changed,
            });
        }
        Ok(changed)
    }
}

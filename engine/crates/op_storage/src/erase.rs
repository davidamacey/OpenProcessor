//! Delete and erase primitives (plan 18 section 4.5): by key and by prefix, both idempotent.
//!
//! These only delete. Whether an object may be deleted (no catalogue row still names it, under
//! the `(project, imohash)` advisory lock) is the erasure job's decision (R5e). Source roots are
//! read in place and never written or erased, and the landing zone is not in the store.
//!
//! A bucket store that was moved from a local folder ([`Durable::with_former`]) is erased in both
//! places, the folder first: a failure there fails the call, which is then repeated, so no erased
//! photo stays in the folder unnoticed. The answers count the store's own objects.

use futures_util::{StreamExt, TryStreamExt};
use object_store::{ObjectStore, ObjectStoreExt};

use crate::durable::Durable;
use crate::error::StorageError;
use crate::keys::{Root, StorageKey};

fn check_deletable(key: &StorageKey) -> Result<(), StorageError> {
    match key.root() {
        Root::Source => Err(StorageError::Refused {
            key: key.to_string(),
            reason: "a source root is read in place and never erased",
        }),
        Root::Landing => Err(StorageError::Refused {
            key: key.to_string(),
            reason: "the landing zone is not in the object store",
        }),
        _ => Ok(()),
    }
}

/// Delete one object. An object that is already gone is not an error, so erasing twice is a no-op.
///
/// # Errors
///
/// [`StorageError::Refused`] for a source or landing key, [`StorageError::Store`] when the store
/// fails.
pub async fn delete(durable: &Durable, key: &StorageKey) -> Result<(), StorageError> {
    check_deletable(key)?;
    if let Some(former) = durable.former_store() {
        delete_in(former.as_ref(), key).await?;
    }
    delete_in(durable.store().as_ref(), key).await
}

async fn delete_in(store: &dyn ObjectStore, key: &StorageKey) -> Result<(), StorageError> {
    match store.delete(key.as_path()).await {
        Ok(()) | Err(object_store::Error::NotFound { .. }) => Ok(()),
        Err(e) => Err(StorageError::store("delete", key, e)),
    }
}

/// Delete every object under `prefix` (whole path segments: `a/b` covers `a/b/c` and not `a/bc`)
/// through `delete_stream`, which batches where the store allows. Returns how many objects were
/// deleted. A prefix with nothing under it, or one that is deleted twice, is not an error.
///
/// # Errors
///
/// [`StorageError::Refused`] for a source or landing prefix, [`StorageError::Store`] when
/// listing or deleting fails.
pub async fn delete_prefix(durable: &Durable, prefix: &StorageKey) -> Result<u64, StorageError> {
    delete_former_prefix(durable, prefix).await?;
    delete_prefix_in(durable.store().as_ref(), prefix).await
}

/// [`delete_prefix`] in the folder the store moved from only; nothing for a store that did not
/// move. For files whose copy in the store another caller removes.
///
/// # Errors
///
/// As [`delete_prefix`].
pub async fn delete_former_prefix(
    durable: &Durable,
    prefix: &StorageKey,
) -> Result<(), StorageError> {
    check_deletable(prefix)?;
    if let Some(former) = durable.former_store() {
        delete_prefix_in(former.as_ref(), prefix).await?;
    }
    Ok(())
}

async fn delete_prefix_in(
    store: &dyn ObjectStore,
    prefix: &StorageKey,
) -> Result<u64, StorageError> {
    let locations = store
        .list(Some(prefix.as_path()))
        .map_ok(|meta| meta.location)
        .boxed();
    let mut deleted = 0_u64;
    let mut results = store.delete_stream(locations);
    while let Some(result) = results.next().await {
        match result {
            Ok(_) => deleted += 1,
            Err(object_store::Error::NotFound { .. }) => {}
            Err(e) => return Err(StorageError::store("delete prefix", prefix, e)),
        }
    }
    Ok(deleted)
}

/// Delete the objects directly under `prefix` whose file name `wanted` accepts, and return their
/// keys (for a caller that keeps a copy of them). The store lists by whole path segments, so a
/// name that only starts alike (`<box id>_`) is chosen here. Idempotent.
///
/// # Errors
///
/// [`StorageError::Refused`] for a source or landing prefix, [`StorageError::Store`] when
/// listing or deleting fails, [`StorageError::Key`] when a listed path is not a key.
pub async fn delete_where(
    durable: &Durable,
    prefix: &StorageKey,
    wanted: impl Fn(&str) -> bool,
) -> Result<Vec<StorageKey>, StorageError> {
    check_deletable(prefix)?;
    if let Some(former) = durable.former_store() {
        delete_where_in(former.as_ref(), prefix, &wanted).await?;
    }
    delete_where_in(durable.store().as_ref(), prefix, &wanted).await
}

async fn delete_where_in(
    store: &dyn ObjectStore,
    prefix: &StorageKey,
    wanted: &impl Fn(&str) -> bool,
) -> Result<Vec<StorageKey>, StorageError> {
    let listed: Vec<_> = store
        .list(Some(prefix.as_path()))
        .try_collect()
        .await
        .map_err(|e| StorageError::store("list", prefix, e))?;
    let mut deleted = Vec::new();
    for meta in listed {
        if meta.location.filename().is_some_and(wanted) {
            let key = StorageKey::parse(meta.location.as_ref()).map_err(StorageError::Key)?;
            delete_in(store, &key).await?;
            deleted.push(key);
        }
    }
    Ok(deleted)
}

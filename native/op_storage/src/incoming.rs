//! A direct-upload object: a browser puts a photo straight into the bucket under
//! `incoming/<slug>/<upload id>/<index><ext>`, and the front's `land` step fetches it here into a
//! landing file (it hashes the file; the key carries no hash). This is the only reader of
//! `incoming/` in Rust.

use object_store::ObjectStore;
use object_store::path::Path as StorePath;

use crate::durable::Durable;
use crate::error::StorageError;
use crate::landing::Landing;
use crate::originals::{TempOriginal, download_to_landing, head_size};

const SLUG_MAX: usize = 64;
const UPLOAD_ID_LEN: usize = 32;
const EXTENSION_MAX: usize = 5;

/// Copy the object `key` into a landing file. `key` must be
/// `incoming/<slug>/<upload id>/<index><ext>`: a slug of 1 to 64 lowercase letters, digits, `-`
/// and `_`, an upload id of 32 lowercase hexadecimal digits, an index of digits, and an extension
/// that is empty or a dot and 1 to 5 lowercase letters or digits.
///
/// `head` first: an object over `max_bytes` is refused before any byte is downloaded. The bytes
/// are not hashed against anything; the caller hashes the file.
///
/// # Errors
///
/// [`StorageError::Refused`] for a key of another form or an object over `max_bytes`,
/// [`StorageError::NotFound`] when there is no such object, [`StorageError::Io`] when the landing
/// file cannot be written, [`StorageError::Store`] when the store fails.
pub async fn fetch(
    durable: &Durable,
    key: &str,
    max_bytes: u64,
    landing: &Landing,
) -> Result<TempOriginal, StorageError> {
    if !is_incoming_key(key) {
        return Err(StorageError::Refused {
            key: key.to_owned(),
            reason: "not a direct upload's key (incoming/<slug>/<upload id>/<index><ext>)",
        });
    }
    let location = StorePath::parse(key).map_err(|e| StorageError::Refused {
        key: format!("{key}: {e}"),
        reason: "not a path the store can hold",
    })?;
    let store: &dyn ObjectStore = durable.store().as_ref();
    if head_size(store, &location).await? > max_bytes {
        return Err(StorageError::Refused {
            key: key.to_owned(),
            reason: "larger than the size allowed for an upload",
        });
    }
    let part = download_to_landing(store, &location, landing).await?;
    Ok(TempOriginal::new(&part))
}

fn is_incoming_key(key: &str) -> bool {
    let mut parts = key.split('/');
    let (Some("incoming"), Some(slug), Some(upload), Some(file), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return false;
    };
    is_slug(slug) && is_upload_id(upload) && is_index_and_extension(file)
}

fn is_slug(s: &str) -> bool {
    (1..=SLUG_MAX).contains(&s.len())
        && s.bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_'))
}

fn is_upload_id(s: &str) -> bool {
    s.len() == UPLOAD_ID_LEN && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_index_and_extension(s: &str) -> bool {
    let digits = s.bytes().take_while(u8::is_ascii_digit).count();
    let extension = &s[digits..];
    digits > 0
        && (extension.is_empty()
            || extension.strip_prefix('.').is_some_and(|ext| {
                (1..=EXTENSION_MAX).contains(&ext.len())
                    && ext.bytes().all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9'))
            }))
}

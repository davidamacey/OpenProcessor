//! The phone's own copy of a photo of the library: which asset of the phone is the photo the server
//! holds under an image id.

use rusqlite::{Connection, OptionalExtension};

use super::StoreError;

/// The phone's copy of a photo the server holds (`?1` the image id): the newest asset that still
/// exists on the phone and whose resource of that id is an original.
pub const LOCAL_REF_OF_IMAGE_SQL: &str = "SELECT local_ref FROM local_assets
     WHERE image_id = ?1 AND resource_kind IN ('photo', 'alternate_photo')
       AND local_deleted_ms IS NULL AND state IN ('present', 'uploaded', 'verified')
     ORDER BY created_ms DESC, local_ref LIMIT 1";

/// The asset on the phone that is this photo of the library, if the phone still has it. The viewer
/// shows the person's own copy of an HDR photo before it fetches the stored original.
///
/// # Errors
///
/// A SQLite error.
pub fn local_ref_for_image(
    conn: &Connection,
    image_id: &str,
) -> Result<Option<String>, StoreError> {
    Ok(conn
        .query_row(LOCAL_REF_OF_IMAGE_SQL, [image_id], |row| row.get(0))
        .optional()?)
}

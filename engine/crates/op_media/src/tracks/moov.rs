//! The walk to the `moov` box of an ISO base media or QuickTime file, shared by the readers of its boxes
//! (`entry.rs`, `start.rs`).
//!
//! The crate is `mp4-atom` 0.17.1 (<https://docs.rs/mp4-atom/0.17.1/mp4_atom/>): read a [`Header`] first and read or
//! skip the payload by `kind`, so a large `mdat` is never loaded. The top-level atoms and the children of `moov` are
//! walked by their headers and skipped by seeking.

use std::io::SeekFrom;
use std::path::Path;

use mp4_atom::{AsyncReadFrom, FourCC, Header};
use tokio::fs::File;
use tokio::io::{AsyncSeekExt, BufReader};

/// The largest `trak` decoded: its sample tables are decoded with it, so a track of a very long clip is passed
/// over.
pub(super) const MAX_TRAK_BYTES: usize = 24 * 1024 * 1024;
/// The most children of `moov` looked at: a file of more is not one this reads.
pub(super) const MAX_CHILDREN: usize = 1_000;
/// The most top-level atoms looked at before `moov` is found.
const MAX_TOP_LEVEL: usize = 10_000;

const MOOV: FourCC = FourCC::new(b"moov");
pub(super) const TRAK: FourCC = FourCC::new(b"trak");
pub(super) const VIDEO: FourCC = FourCC::new(b"vide");
pub(super) const SOUND: FourCC = FourCC::new(b"soun");

/// The reason the boxes could not be read.
pub type BoxError = mp4_atom::Error;

/// Where the next box starts after the one whose header was just read at the reader's position.
pub(super) async fn skip_body(file: &mut BufReader<File>, header: &Header) -> std::io::Result<()> {
    let Some(size) = header.size else {
        return Ok(());
    };
    file.seek(SeekFrom::Current(i64::try_from(size).unwrap_or(i64::MAX)))
        .await
        .map(|_| ())
}

/// The reader of the file at `path`, positioned inside its `moov` just after the header, with that header;
/// `None` when the file has no `moov`.
///
/// # Errors
///
/// [`BoxError`] for a file that cannot be read or a box that ends the file short.
pub(super) async fn moov_of(path: &Path) -> Result<Option<(BufReader<File>, Header)>, BoxError> {
    let mut file = BufReader::new(File::open(path).await?);
    for _ in 0..MAX_TOP_LEVEL {
        let Some(header) = <Option<Header> as AsyncReadFrom>::read_from(&mut file).await? else {
            return Ok(None);
        };
        if header.kind == MOOV {
            return Ok(Some((file, header)));
        }
        if header.size.is_none() {
            return Ok(None);
        }
        skip_body(&mut file, &header).await?;
    }
    Ok(None)
}

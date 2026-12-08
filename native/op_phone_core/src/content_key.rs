//! The content key of an exported file: the same `image_id` the server derives, and the SHA-256
//! the upload is checked against.
//!
//! The server's rule is `image_id = sha256(imohash_hex)[:32]` (`src/services/near_duplicates/
//! content_key.py`, `content_image_id`); the imohash is `op_local_file::imohash`, the one
//! golden-tested port of py-imohash 1.1.0, so the phone has no second copy of either.

use std::fmt::Write;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use op_local_file::imohash;
use sha2::{Digest, Sha256};

/// The length of an image id in hex characters (`content_key.py`: `[:32]`).
const IMAGE_ID_LEN: usize = 32;
/// Bytes read per call while hashing.
const READ_CHUNK: usize = 64 * 1024;

/// What the core knows of one exported file after reading it once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileHashes {
    /// The file's length in bytes.
    pub size: u64,
    /// Lowercase hex SHA-256 of the whole file (`OP-Sha256`).
    pub sha256: String,
    /// Lowercase hex imohash of the file.
    pub imohash: String,
    /// `sha256(imohash)[:32]`, the id the server gives a new photo.
    pub image_id: String,
}

/// The image id of an imohash written as lowercase hex.
#[must_use]
pub fn image_id_of(imohash_hex: &str) -> String {
    let digest = Sha256::digest(imohash_hex.as_bytes());
    let mut id = hex(&digest);
    id.truncate(IMAGE_ID_LEN);
    id
}

/// Hash the file the shell exported: the SHA-256 in one streaming read and the imohash from the
/// sampled ranges.
///
/// # Errors
///
/// Any I/O error, and `InvalidData` when the file's length changed while it was read.
pub fn hash_file(path: &Path) -> io::Result<FileHashes> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    let imohash = imohash::hash_reader(&mut file)?.to_hex();
    file.seek(SeekFrom::Start(0))?;
    let mut sha = Sha256::new();
    let mut buffer = vec![0_u8; READ_CHUNK];
    let mut read_total = 0_u64;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        sha.update(&buffer[..n]);
        read_total += n as u64;
    }
    if read_total != size {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the file changed length while it was read",
        ));
    }
    Ok(FileHashes {
        size,
        sha256: hex(&sha.finalize()),
        image_id: image_id_of(&imohash),
        imohash,
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

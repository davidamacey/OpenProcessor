//! The tune file: the cuBLASLt algorithm chosen for each product, kept per card and library
//! version.
//!
//! cuBLASLt documents its algorithm structure as plain data that may be stored and reused with
//! the same library version (cudakit's `MatmulAlgo`, <https://docs.rs/cudakit/0.3.0>). Persisting
//! the choice makes the summation order, and so the output bits, the same in every process: a
//! timing run that picked an algorithm near the margin could pick another next time. The file is
//! only trusted for the library version and the card model it was written for; anything else is
//! stale and is ignored (the products are tuned again and the file is rewritten).

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use cudakit::{Matmul, MatmulAlgo};
use serde::{Deserialize, Serialize};

/// The format version of the file; a file of another version is stale.
const FORMAT: u32 = 1;

/// What an algorithm is valid for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneKey {
    /// `cublasLtGetVersion` of the library that chose the algorithms.
    pub cublaslt_version: usize,
    /// The driver-reported card name.
    pub device_name: String,
    /// The card's compute capability, major then minor.
    pub compute_capability: (u32, u32),
}

/// One product and its chosen algorithm.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneEntry {
    /// The product.
    pub matmul: Matmul,
    /// The algorithm cuBLASLt runs it with.
    pub algo: MatmulAlgo,
}

#[derive(Serialize, Deserialize)]
struct TuneFile {
    format: u32,
    key: TuneKey,
    entries: Vec<TuneEntry>,
}

/// What reading a tune file found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuneLoad {
    /// There is no file yet.
    Absent,
    /// The file is for another library version, card or format; its entries are not used.
    Stale(String),
    /// The entries written for this key.
    Entries(Vec<TuneEntry>),
}

/// Why a tune file could not be read or written.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TuneError {
    /// The file or its directory could not be read or written.
    #[error("{}: {source}", path.display())]
    Io {
        /// The path.
        path: PathBuf,
        /// The operating system's answer.
        source: std::io::Error,
    },
    /// The file is not valid JSON of the tune file's shape.
    #[error("{}: not a tune file: {message}", path.display())]
    Parse {
        /// The path.
        path: PathBuf,
        /// The parser's message.
        message: String,
    },
}

/// Read `path` for `key`.
///
/// # Errors
///
/// [`TuneError::Io`] for anything but a missing file; [`TuneError::Parse`] for a damaged file
/// (a damaged file is an error, not stale: something wrote it wrongly).
pub fn read(path: &Path, key: &TuneKey) -> Result<TuneLoad, TuneError> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(TuneLoad::Absent),
        Err(source) => {
            return Err(TuneError::Io {
                path: path.to_owned(),
                source,
            });
        }
    };
    let file: TuneFile = serde_json::from_str(&text).map_err(|e| TuneError::Parse {
        path: path.to_owned(),
        message: e.to_string(),
    })?;
    if file.format != FORMAT {
        return Ok(TuneLoad::Stale(format!(
            "format {} (this build reads {FORMAT})",
            file.format
        )));
    }
    if file.key != *key {
        return Ok(TuneLoad::Stale(format!(
            "written for {:?}, this card and library are {key:?}",
            file.key
        )));
    }
    Ok(TuneLoad::Entries(file.entries))
}

/// Write `entries` for `key` to `path`, replacing the file in one rename so a reader never sees a
/// half-written one. Entries are sorted, so the same choices give the same bytes.
///
/// # Errors
///
/// [`TuneError::Io`] when the temporary file or the rename fails.
pub fn write(path: &Path, key: &TuneKey, entries: &[TuneEntry]) -> Result<(), TuneError> {
    let mut entries = entries.to_vec();
    entries.sort_by_cached_key(|e| format!("{:?}", e.matmul));
    let file = TuneFile {
        format: FORMAT,
        key: key.clone(),
        entries,
    };
    let io = |source| TuneError::Io {
        path: path.to_owned(),
        source,
    };
    let text = serde_json::to_string_pretty(&file).map_err(|e| TuneError::Parse {
        path: path.to_owned(),
        message: e.to_string(),
    })?;
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(&tmp, text).map_err(io)?;
    fs::rename(&tmp, path).map_err(|e| {
        // The rename failed; do not leave the temporary file behind.
        let _ = fs::remove_file(&tmp);
        io(e)
    })
}

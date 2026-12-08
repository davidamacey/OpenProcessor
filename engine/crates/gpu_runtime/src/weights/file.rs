//! A safetensors file mapped read-only, and the digests its manifest declares.
//!
//! The file format is Hugging Face's safetensors (<https://docs.rs/safetensors/0.8.0>): an 8-byte
//! header length, a JSON header naming each tensor's dtype, shape and byte range, then the raw
//! bytes. The parser validates every range against the file, so a tensor view is a slice of the
//! mapping and nothing is copied until it is staged to the card.

use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use memmap2::Mmap;
use safetensors::SafeTensors;
use sha2::{Digest, Sha256};

use super::WeightError;

/// A SHA-256 digest, the content address of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Sha256Digest([u8; 32]);

impl Sha256Digest {
    /// The digest of `bytes`.
    #[must_use]
    pub fn of(bytes: &[u8]) -> Self {
        Self(Sha256::digest(bytes).into())
    }
}

impl fmt::Display for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl FromStr for Sha256Digest {
    type Err = WeightError;

    /// Lower- or upper-case hex, exactly 64 digits.
    fn from_str(s: &str) -> Result<Self, WeightError> {
        let bad = || WeightError::BadDigest(s.to_owned());
        if s.len() != 64 || !s.is_ascii() {
            return Err(bad());
        }
        let mut out = [0u8; 32];
        for (byte, pair) in out.iter_mut().zip(s.as_bytes().chunks(2)) {
            let text = std::str::from_utf8(pair).map_err(|_| bad())?;
            *byte = u8::from_str_radix(text, 16).map_err(|_| bad())?;
        }
        Ok(Self(out))
    }
}

/// A mapped safetensors file.
#[derive(Debug)]
pub struct WeightFile {
    path: PathBuf,
    map: Mmap,
}

impl WeightFile {
    /// Map `path` read-only and check that it parses as safetensors.
    ///
    /// The repository writes a model file once and replaces it by rename, never in place; a file
    /// truncated while mapped would fault a reader, which is the usual memory-map caveat
    /// (<https://docs.rs/memmap2/0.9.12/memmap2/struct.Mmap.html#safety>).
    ///
    /// # Errors
    ///
    /// [`WeightError::Io`] when the file cannot be opened or mapped; [`WeightError::Format`] when
    /// it is not a valid safetensors file.
    #[expect(
        unsafe_code,
        reason = "mapping a file is the one unsafe call the weight store needs"
    )]
    pub fn open(path: &Path) -> Result<Self, WeightError> {
        let io = |source| WeightError::Io {
            path: path.to_owned(),
            source,
        };
        let file = File::open(path).map_err(io)?;
        // SAFETY: the file is opened read-only and the model repository never rewrites a model
        // file in place (it is replaced by rename), so the mapping does not change under us.
        let map = unsafe { Mmap::map(&file) }.map_err(io)?;
        let this = Self {
            path: path.to_owned(),
            map,
        };
        this.tensors()?;
        Ok(this)
    }

    /// The file's tensors, borrowed from the mapping.
    ///
    /// # Errors
    ///
    /// [`WeightError::Format`] when the header or a byte range is invalid.
    pub fn tensors(&self) -> Result<SafeTensors<'_>, WeightError> {
        SafeTensors::deserialize(&self.map).map_err(|e| WeightError::Format {
            path: self.path.clone(),
            message: e.to_string(),
        })
    }

    /// The path the file was opened from.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

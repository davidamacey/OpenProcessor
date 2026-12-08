//! Reader for numpy `.npy` files, the format of the frozen golden tensors the Python oracles write.
//!
//! Format: the numpy Enhancement Proposal 1 and the "NPY format" page of the numpy reference
//! (numpy.org/doc/stable/reference/generated/numpy.lib.format.html), versions 1.0, 2.0 and 3.0:
//! the magic `\x93NUMPY`, a version, a little-endian header length (two bytes in 1.0, four in 2.0
//! and 3.0), a Python dict literal with `descr`, `fortran_order` and `shape`, then the raw
//! elements. Only what the goldens use is read: little-endian or single-byte `f2`, `f4`, `f8`, `u1`,
//! `i4` and `i8`, in C order. Anything else is an error, never a guess.

use std::path::{Path, PathBuf};

use half::f16;

const MAGIC: &[u8; 6] = b"\x93NUMPY";
/// The largest header read; real ones are about 120 bytes
const MAX_HEADER_BYTES: usize = 64 * 1024;
/// The largest file read: a golden tensor is far smaller, and the bound keeps a hostile file
/// from asking for memory
pub const MAX_NPY_BYTES: u64 = 1 << 30;

/// What can go wrong reading a `.npy` file
#[derive(Debug, thiserror::Error)]
pub enum NpyError {
    /// The bytes do not start with the numpy magic
    #[error("not a .npy file: the magic string is missing")]
    BadMagic,
    /// A format version other than 1.0, 2.0 or 3.0
    #[error("unsupported .npy format version {major}.{minor}")]
    UnsupportedVersion {
        /// Major version byte
        major: u8,
        /// Minor version byte
        minor: u8,
    },
    /// The file ends inside the header or before the data it declares
    #[error("the file is truncated")]
    Truncated,
    /// The header declares more bytes than a header may have
    #[error("the header is {0} bytes, more than {MAX_HEADER_BYTES}")]
    HeaderTooLong(usize),
    /// The header is not the dict literal numpy writes
    #[error("bad header: {0}")]
    BadHeader(String),
    /// A dtype outside the supported list, or a big-endian one
    #[error("unsupported dtype {0:?}")]
    UnsupportedDtype(String),
    /// Fortran-ordered data; the goldens are written in C order
    #[error("fortran_order data is not supported")]
    FortranOrder,
    /// The declared shape needs more bytes than the file may hold
    #[error("the declared shape needs more than {MAX_NPY_BYTES} bytes")]
    TooLarge,
    /// The data section is not the size the shape and dtype need
    #[error("the data is {actual} bytes, the header needs {expected}")]
    SizeMismatch {
        /// Bytes the shape and dtype need
        expected: usize,
        /// Bytes the file holds after the header
        actual: usize,
    },
    /// An accessor asked for another element type than the file holds
    #[error("the array holds {actual}, not {wanted}")]
    WrongDtype {
        /// The type asked for
        wanted: &'static str,
        /// The type the file holds
        actual: &'static str,
    },
    /// A file could not be read
    #[error("{path}: {source}")]
    Io {
        /// The file involved
        path: PathBuf,
        /// The operating system's error
        source: std::io::Error,
    },
}

/// The elements of an array, by dtype
#[derive(Debug, Clone, PartialEq)]
pub enum NpyData {
    /// `<f2`
    F16(Vec<f16>),
    /// `<f4`
    F32(Vec<f32>),
    /// `<f8`
    F64(Vec<f64>),
    /// `|u1`
    U8(Vec<u8>),
    /// `<i4`
    I32(Vec<i32>),
    /// `<i8`
    I64(Vec<i64>),
}

/// One array of a `.npy` file: its shape and its elements in C order
#[derive(Debug, Clone, PartialEq)]
pub struct NpyArray {
    shape: Vec<usize>,
    data: NpyData,
}

/// A supported element type
#[derive(Clone, Copy)]
enum Dtype {
    F16,
    F32,
    F64,
    U8,
    I32,
    I64,
}

impl Dtype {
    fn from_descr(descr: &str) -> Result<Self, NpyError> {
        match descr {
            "<f2" => Ok(Self::F16),
            "<f4" => Ok(Self::F32),
            "<f8" => Ok(Self::F64),
            "|u1" | "<u1" => Ok(Self::U8),
            "<i4" => Ok(Self::I32),
            "<i8" => Ok(Self::I64),
            other => Err(NpyError::UnsupportedDtype(other.to_owned())),
        }
    }

    fn width(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::F16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
        }
    }

    fn read(self, bytes: &[u8]) -> NpyData {
        fn each<T, const N: usize>(bytes: &[u8], from: fn([u8; N]) -> T) -> Vec<T> {
            // `parse` checked that the data is a whole number of elements.
            bytes.as_chunks::<N>().0.iter().map(|c| from(*c)).collect()
        }
        match self {
            Self::F16 => NpyData::F16(each(bytes, f16::from_le_bytes)),
            Self::F32 => NpyData::F32(each(bytes, f32::from_le_bytes)),
            Self::F64 => NpyData::F64(each(bytes, f64::from_le_bytes)),
            Self::U8 => NpyData::U8(bytes.to_vec()),
            Self::I32 => NpyData::I32(each(bytes, i32::from_le_bytes)),
            Self::I64 => NpyData::I64(each(bytes, i64::from_le_bytes)),
        }
    }
}

/// The three keys of the header dict
struct Header {
    dtype: Dtype,
    shape: Vec<usize>,
}

impl NpyArray {
    /// Parses a whole `.npy` file held in memory
    ///
    /// # Errors
    ///
    /// On a bad magic, version, header or dtype, Fortran order, truncation, or data that is not
    /// exactly the size the header declares (a trailing byte is an error too)
    pub fn parse(bytes: &[u8]) -> Result<Self, NpyError> {
        let (header_text, data) = split(bytes)?;
        let header = parse_header(header_text)?;
        let count = header
            .shape
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d))
            .ok_or(NpyError::TooLarge)?;
        let expected = count
            .checked_mul(header.dtype.width())
            .filter(|n| u64::try_from(*n).is_ok_and(|n| n <= MAX_NPY_BYTES))
            .ok_or(NpyError::TooLarge)?;
        if data.len() != expected {
            return Err(NpyError::SizeMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            shape: header.shape,
            data: header.dtype.read(data),
        })
    }

    /// Reads and parses the file at `path`, refusing one larger than [`MAX_NPY_BYTES`]
    ///
    /// # Errors
    ///
    /// When the file cannot be read, is too large, or as [`NpyArray::parse`]
    pub fn load(path: &Path) -> Result<Self, NpyError> {
        let io = |source| NpyError::Io {
            path: path.to_owned(),
            source,
        };
        let size = std::fs::metadata(path).map_err(io)?.len();
        if size > MAX_NPY_BYTES {
            return Err(NpyError::TooLarge);
        }
        Self::parse(&std::fs::read(path).map_err(io)?)
    }

    /// The shape; empty for a scalar
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The elements, in C order
    pub fn data(&self) -> &NpyData {
        &self.data
    }

    /// The number of elements
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Whether the array has no elements (a zero in the shape)
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

macro_rules! accessor {
    ($name:ident, $variant:ident, $ty:ty, $label:literal) => {
        impl NpyArray {
            #[doc = concat!("The elements as `", $label, "`")]
            ///
            /// # Errors
            ///
            /// [`NpyError::WrongDtype`] when the file holds another element type
            pub fn $name(&self) -> Result<&[$ty], NpyError> {
                match &self.data {
                    NpyData::$variant(values) => Ok(values),
                    other => Err(NpyError::WrongDtype {
                        wanted: $label,
                        actual: other.label(),
                    }),
                }
            }
        }
    };
}

accessor!(f16s, F16, f16, "f16");
accessor!(f32s, F32, f32, "f32");
accessor!(f64s, F64, f64, "f64");
accessor!(u8s, U8, u8, "u8");
accessor!(i32s, I32, i32, "i32");
accessor!(i64s, I64, i64, "i64");

impl NpyData {
    fn label(&self) -> &'static str {
        match self {
            Self::F16(_) => "f16",
            Self::F32(_) => "f32",
            Self::F64(_) => "f64",
            Self::U8(_) => "u8",
            Self::I32(_) => "i32",
            Self::I64(_) => "i64",
        }
    }
}

/// Splits the file into its header text and its data section
fn split(bytes: &[u8]) -> Result<(&str, &[u8]), NpyError> {
    let rest = bytes.strip_prefix(MAGIC).ok_or(NpyError::BadMagic)?;
    let [major, minor, rest @ ..] = rest else {
        return Err(NpyError::Truncated);
    };
    let (len, rest) = match major {
        1 => {
            let (len, rest) = rest.split_first_chunk::<2>().ok_or(NpyError::Truncated)?;
            (usize::from(u16::from_le_bytes(*len)), rest)
        }
        2 | 3 => {
            let (len, rest) = rest.split_first_chunk::<4>().ok_or(NpyError::Truncated)?;
            let len = usize::try_from(u32::from_le_bytes(*len)).unwrap_or(usize::MAX);
            (len, rest)
        }
        _ => {
            return Err(NpyError::UnsupportedVersion {
                major: *major,
                minor: *minor,
            });
        }
    };
    if *minor != 0 {
        return Err(NpyError::UnsupportedVersion {
            major: *major,
            minor: *minor,
        });
    }
    if len > MAX_HEADER_BYTES {
        return Err(NpyError::HeaderTooLong(len));
    }
    let (header, data) = rest.split_at_checked(len).ok_or(NpyError::Truncated)?;
    // Versions 1.0 and 2.0 write Latin-1, 3.0 UTF-8; every key and value read here is ASCII, and a
    // header with other bytes is refused rather than decoded.
    let text = std::str::from_utf8(header)
        .map_err(|_| NpyError::BadHeader("the header is not ASCII text".to_owned()))?;
    Ok((text, data))
}

/// Reads the dict literal `{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }`
fn parse_header(text: &str) -> Result<Header, NpyError> {
    let bad = |what: &str| NpyError::BadHeader(what.to_owned());
    let mut rest = text
        .trim()
        .strip_prefix('{')
        .and_then(|t| t.strip_suffix('}'))
        .ok_or_else(|| bad("not a dict literal"))?
        .trim();
    let (mut descr, mut fortran, mut shape) = (None, None, None);
    while !rest.is_empty() {
        let (key, after) = take_quoted(rest).ok_or_else(|| bad("a key is not a quoted string"))?;
        let after = after
            .trim_start()
            .strip_prefix(':')
            .ok_or_else(|| bad("a key has no colon"))?
            .trim_start();
        let after = match key {
            "descr" if descr.is_none() => {
                let (value, after) =
                    take_quoted(after).ok_or_else(|| bad("descr is not a string"))?;
                descr = Some(value);
                after
            }
            "fortran_order" if fortran.is_none() => {
                let (value, after) = take_bool(after).ok_or_else(|| bad("fortran_order"))?;
                fortran = Some(value);
                after
            }
            "shape" if shape.is_none() => {
                let (value, after) = take_shape(after).ok_or_else(|| bad("shape"))?;
                shape = Some(value);
                after
            }
            other => return Err(bad(&format!("unknown or repeated key {other:?}"))),
        };
        rest = after.trim_start();
        rest = rest.strip_prefix(',').unwrap_or(rest).trim_start();
    }
    let (Some(descr), Some(fortran), Some(shape)) = (descr, fortran, shape) else {
        return Err(bad("descr, fortran_order and shape are all required"));
    };
    if fortran {
        return Err(NpyError::FortranOrder);
    }
    Ok(Header {
        dtype: Dtype::from_descr(descr)?,
        shape,
    })
}

/// `'text'` or `"text"` at the start of `s`, and what follows it
fn take_quoted(s: &str) -> Option<(&str, &str)> {
    let quote = s.chars().next().filter(|c| matches!(c, '\'' | '"'))?;
    let inner = &s[1..];
    let end = inner.find(quote)?;
    Some((&inner[..end], &inner[end + 1..]))
}

fn take_bool(s: &str) -> Option<(bool, &str)> {
    if let Some(rest) = s.strip_prefix("True") {
        Some((true, rest))
    } else {
        s.strip_prefix("False").map(|rest| (false, rest))
    }
}

/// A tuple of non-negative integers: `()`, `(3,)` or `(3, 4)`
fn take_shape(s: &str) -> Option<(Vec<usize>, &str)> {
    let inner = s.strip_prefix('(')?;
    let end = inner.find(')')?;
    let dims = inner[..end]
        .split(',')
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map(|d| d.parse::<usize>().ok())
        .collect::<Option<Vec<_>>>()?;
    Some((dims, &inner[end + 1..]))
}

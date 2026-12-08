//! The one error type of comparisons and tolerance files.

use std::path::PathBuf;

/// What can go wrong comparing, loading tolerances or judging a planted defect
#[derive(Debug, thiserror::Error)]
pub enum ParityError {
    /// Two sequences that must be as long as each other are not
    #[error("length mismatch: {actual} values against {expected} expected")]
    LengthMismatch {
        /// Length of the sequence under test
        actual: usize,
        /// Length of the oracle's sequence
        expected: usize,
    },
    /// A kernel names a class that the file does not define
    #[error("tolerance class {0:?} is not defined")]
    UnknownClass(String),
    /// A kernel has no row in the tolerance file; there is no default that passes
    #[error("kernel {0:?} has no tolerance row")]
    UnknownKernel(String),
    /// A kernel override is looser than its class and says nothing about why
    #[error("kernel {0:?} loosens its class without a reason")]
    LooseWithoutReason(String),
    /// A limit that is negative, NaN or infinite
    #[error("{owner:?}: limit {field} is {value}, not a finite number of at least zero")]
    BadLimit {
        /// The class or kernel that sets the limit
        owner: String,
        /// The limit's key
        field: &'static str,
        /// What the file says
        value: f64,
    },
    /// A measured figure that is negative or not a number, so no limit can be derived from it
    #[error("figure {0} is not a number of at least zero")]
    BadFigure(f64),
    /// A planted defect that the limits did not catch by the required margin
    #[error("planted defect `{what}` reaches {ratio:.2} of the limit, below the {margin} required")]
    DefectNotCaught {
        /// The defect, in words
        what: String,
        /// The largest measured-to-limit ratio it reached
        ratio: f64,
        /// The ratio it had to reach
        margin: f64,
    },
    /// The tolerance file is not valid TOML for its schema
    #[error("tolerance file: {0}")]
    Toml(#[from] toml::de::Error),
    /// A file could not be read
    #[error("{path}: {source}")]
    Io {
        /// The file involved
        path: PathBuf,
        /// The operating system's error
        source: std::io::Error,
    },
}

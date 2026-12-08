//! The two arithmetic types a host reference runs in: `f64` for the oracle, `f32` for the
//! emulation of a kernel as written. One generic body serves both, so the oracle and the
//! emulation can differ only by precision, never by the order of the loops.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A floating-point type of the host references.
pub trait Real:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Zero.
    const ZERO: Self;
    /// One.
    const ONE: Self;
    /// Negative infinity.
    const NEG_INFINITY: Self;
    /// An FP32 value in this type (exact).
    fn from_f32(value: f32) -> Self;
    /// `e^self`.
    #[must_use]
    fn exp(self) -> Self;
    /// Whether the value is NaN.
    fn is_nan(self) -> bool;
}

macro_rules! real {
    ($t:ty) => {
        impl Real for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const NEG_INFINITY: Self = <$t>::NEG_INFINITY;

            fn from_f32(value: f32) -> Self {
                Self::from(value)
            }

            fn exp(self) -> Self {
                <$t>::exp(self)
            }

            fn is_nan(self) -> bool {
                <$t>::is_nan(self)
            }
        }
    };
}

real!(f32);
real!(f64);

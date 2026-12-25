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
    /// Pi.
    const PI: Self;
    /// An FP32 value in this type (exact).
    fn from_f32(value: f32) -> Self;
    /// `self * a + b` rounded once, a fused multiply-add.
    #[must_use]
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// `e^self`.
    #[must_use]
    fn exp(self) -> Self;
    /// `ln(self)`.
    #[must_use]
    fn ln(self) -> Self;
    /// `sin(self)`, radians.
    #[must_use]
    fn sin(self) -> Self;
    /// `cos(self)`, radians.
    #[must_use]
    fn cos(self) -> Self;
    /// The square root.
    #[must_use]
    fn sqrt(self) -> Self;
    /// The largest integer not above the value.
    #[must_use]
    fn floor(self) -> Self;
    /// The value as `f64`.
    fn to_f64(self) -> f64;
    /// Whether the value is NaN.
    fn is_nan(self) -> bool;
}

macro_rules! real {
    ($t:ty) => {
        impl Real for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const NEG_INFINITY: Self = <$t>::NEG_INFINITY;
            const PI: Self = std::f64::consts::PI as $t;

            fn from_f32(value: f32) -> Self {
                Self::from(value)
            }

            fn mul_add(self, a: Self, b: Self) -> Self {
                <$t>::mul_add(self, a, b)
            }

            fn exp(self) -> Self {
                <$t>::exp(self)
            }

            fn ln(self) -> Self {
                <$t>::ln(self)
            }

            fn sin(self) -> Self {
                <$t>::sin(self)
            }

            fn cos(self) -> Self {
                <$t>::cos(self)
            }

            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }

            fn floor(self) -> Self {
                <$t>::floor(self)
            }

            fn to_f64(self) -> f64 {
                f64::from(self)
            }

            fn is_nan(self) -> bool {
                <$t>::is_nan(self)
            }
        }
    };
}

real!(f32);
real!(f64);

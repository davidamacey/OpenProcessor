//! The two storage precisions of a kernel, as the device's `Act` trait.

use half::f16;

/// An element a kernel loads and stores: FP16 or FP32, arithmetic in FP32.
pub trait Storage: Copy {
    /// The FP32 value (exact).
    fn load(self) -> f32;
    /// `value` as stored: rounded to the nearest FP16 (ties to even), or kept.
    fn store(value: f32) -> Self;
}

impl Storage for f32 {
    fn load(self) -> f32 {
        self
    }

    fn store(value: f32) -> Self {
        value
    }
}

impl Storage for f16 {
    fn load(self) -> f32 {
        self.to_f32()
    }

    fn store(value: f32) -> Self {
        Self::from_f32(value)
    }
}

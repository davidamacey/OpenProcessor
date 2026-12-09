/// An axis-aligned box in pixels: top-left corner, width and height (the form `--record-meta`
/// and the tracker documentation use).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    /// Left edge.
    pub left: f32,
    /// Top edge.
    pub top: f32,
    /// Width; zero or negative means an empty box.
    pub width: f32,
    /// Height; zero or negative means an empty box.
    pub height: f32,
}

impl BBox {
    /// A box from its left, top, width and height.
    #[must_use]
    pub const fn new(left: f32, top: f32, width: f32, height: f32) -> Self {
        Self {
            left,
            top,
            width,
            height,
        }
    }

    /// The centre.
    #[must_use]
    pub fn center(&self) -> (f32, f32) {
        (self.left + self.width / 2.0, self.top + self.height / 2.0)
    }

    /// The area, zero for an empty box.
    #[must_use]
    pub fn area(&self) -> f32 {
        self.width.max(0.0) * self.height.max(0.0)
    }
}

//! The answer of the detection head: rows `[x1, y1, x2, y2, score, class]`, boxes in network
//! input pixels, best score first.

/// One detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    /// Left, top, right and bottom in input pixels.
    pub bbox: [f32; 4],
    /// The class probability.
    pub score: f32,
    /// The class index in the head's order (identity is the class name, never this index).
    pub class: u32,
}

/// The detections of one image.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Detections {
    /// Best first.
    pub rows: Vec<Detection>,
}

impl Detections {
    /// One image's detections from `[k][6]` values.
    #[must_use]
    pub fn from_rows(values: &[f32]) -> Self {
        Self {
            rows: values
                .as_chunks::<6>()
                .0
                .iter()
                .map(|r| Detection {
                    bbox: [r[0], r[1], r[2], r[3]],
                    score: r[4],
                    class: r[5] as u32,
                })
                .collect(),
        }
    }

    /// The detections of every image of a `[batch][k][6]` buffer.
    #[must_use]
    pub fn split(values: &[f32], batch: usize) -> Vec<Self> {
        values
            .chunks(values.len() / batch.max(1))
            .map(Self::from_rows)
            .collect()
    }
}

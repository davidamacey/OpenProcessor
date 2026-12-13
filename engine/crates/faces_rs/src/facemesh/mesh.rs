//! The program's answer: one row of landmark values and the presence logit, each head's part of it on
//! 16 bytes.

/// Values of the 478 points, `x, y, z` each, in pixels of the 256 x 256 crop.
pub const LANDMARK_VALUES: usize = 478 * 3;

/// FP32 values in 16 bytes: a product's operands, row stride and image stride sit on 16 bytes
/// (cudakit 0.3.0 `MATMUL_ALIGNMENT`, set as cuBLASLt's `CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_*_BYTES`),
/// and each head of the landmarker is one such product into the output row.
const VALUES_PER_16_BYTES: usize = 4;

/// The channel of the face-presence logit: the first 16-byte channel after the landmarks (the
/// channels between are zeros, the landmark head's zero rows).
pub const PRESENCE_CHANNEL: usize = LANDMARK_VALUES.next_multiple_of(VALUES_PER_16_BYTES);

/// Channels of the output row: the landmarks, zeros up to [`PRESENCE_CHANNEL`], the presence logit,
/// zeros up to a row of whole 16 bytes.
pub const OUTPUT_CHANNELS: usize = (PRESENCE_CHANNEL + 1).next_multiple_of(VALUES_PER_16_BYTES);

/// One image's answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh<'a> {
    /// `[478][3]` values in crop pixels.
    pub landmarks: &'a [f32],
    /// The face-presence logit; MediaPipe applies a sigmoid to it (`presence.apply`).
    pub presence_logit: f32,
}

impl<'a> Mesh<'a> {
    /// The answer of one row of [`OUTPUT_CHANNELS`] values.
    ///
    /// # Errors
    ///
    /// A message when the row has another length.
    pub fn split(row: &'a [f32]) -> Result<Self, String> {
        if row.len() != OUTPUT_CHANNELS {
            return Err(format!(
                "a landmarker row has {} values, {OUTPUT_CHANNELS} expected",
                row.len()
            ));
        }
        Ok(Self {
            landmarks: &row[..LANDMARK_VALUES],
            presence_logit: row[PRESENCE_CHANNEL],
        })
    }

    /// The probability that a face is present: the logit through a sigmoid.
    #[must_use]
    pub fn presence(&self) -> f32 {
        (1.0 / (1.0 + (-f64::from(self.presence_logit)).exp())) as f32
    }
}

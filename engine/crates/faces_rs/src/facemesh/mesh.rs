//! The program's answer: one row of landmark values and the presence logit.

/// Values of the 478 points, `x, y, z` each, in pixels of the 256 x 256 crop.
pub const LANDMARK_VALUES: usize = 478 * 3;

/// Channels of the output row: the landmarks, then the face-presence logit.
pub const OUTPUT_CHANNELS: usize = LANDMARK_VALUES + 1;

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
        match row.split_last_chunk::<1>() {
            Some((landmarks, [logit])) if landmarks.len() == LANDMARK_VALUES => Ok(Self {
                landmarks,
                presence_logit: *logit,
            }),
            _ => Err(format!(
                "a landmarker row has {} values, {OUTPUT_CHANNELS} expected",
                row.len()
            )),
        }
    }

    /// The probability that a face is present: the logit through a sigmoid.
    #[must_use]
    pub fn presence(&self) -> f32 {
        (1.0 / (1.0 + (-f64::from(self.presence_logit)).exp())) as f32
    }
}

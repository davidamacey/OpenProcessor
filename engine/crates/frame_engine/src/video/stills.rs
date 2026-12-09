//! The still of a frame: the encoder's settings and the rule for a still that cannot be used.
//!
//! A still is the displayed frame at its own size (the codec's crop cut, the container's size
//! fitted, the rotation applied), encoded as a JPEG on the card (nvJPEG, through the engine's
//! analyser) at quality [`STILL_QUALITY`], the top of libjpeg's recommended range: above it the
//! file grows sharply for a gain SSIM measures but the eye rarely sees. The photo engine
//! re-encodes the poster renditions from it. A still that fails to encode, or whose JPEG is larger
//! than [`MAX_STILL_BYTES`], is skipped and counted (`stills_skipped`), never sent.

use super::sampling::StillOutcome;

/// JPEG quality of a still.
pub const STILL_QUALITY: u8 = 95;
/// A still above this size is skipped.
pub const MAX_STILL_BYTES: usize = 8 * 1024 * 1024;

/// What the still step made of one due frame, and the bytes to send.
#[must_use]
pub fn settle<E>(encoded: Result<Vec<u8>, E>) -> (StillOutcome, Vec<u8>) {
    match encoded {
        Ok(jpeg) if !jpeg.is_empty() && jpeg.len() <= MAX_STILL_BYTES => {
            (StillOutcome::Encoded, jpeg)
        }
        Ok(_) | Err(_) => (StillOutcome::Skipped, Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_jpeg_within_the_cap_is_sent() {
        let (outcome, jpeg) = settle::<()>(Ok(vec![0xFF, 0xD8, 1, 2]));
        assert_eq!(outcome, StillOutcome::Encoded);
        assert_eq!(jpeg, [0xFF, 0xD8, 1, 2]);
    }

    #[test]
    fn a_jpeg_at_the_cap_is_sent_and_one_byte_more_is_skipped() {
        assert_eq!(
            settle::<()>(Ok(vec![0; MAX_STILL_BYTES])).0,
            StillOutcome::Encoded
        );
        let (outcome, jpeg) = settle::<()>(Ok(vec![0; MAX_STILL_BYTES + 1]));
        assert_eq!(outcome, StillOutcome::Skipped);
        assert!(jpeg.is_empty(), "a skipped still carries no bytes");
    }

    #[test]
    fn an_empty_jpeg_or_a_failed_encode_is_skipped() {
        assert_eq!(settle::<()>(Ok(Vec::new())).0, StillOutcome::Skipped);
        assert_eq!(
            settle::<&str>(Err("nvJPEG failed")).0,
            StillOutcome::Skipped
        );
    }
}

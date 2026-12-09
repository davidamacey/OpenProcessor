//! The bitstream forms NVDEC's parser takes from the samples of an MP4 or MOV file.
//!
//! H.264 and HEVC samples in a file carry each NAL unit behind a length of 1 to 4 bytes (ISO/IEC
//! 14496-15), with the parameter sets in the sample entry (`avcC`, `hvcC`). The parser reads Annex B:
//! each NAL unit behind the start code `00 00 00 01`, parameter sets in the stream. VP9 frames and
//! AV1 temporal units (low-overhead OBU form) go in as they are; AV1's sequence header comes from
//! `av1C` ahead of a key frame.

#![forbid(unsafe_code)]

use crate::error::VideoError;

/// The start code ahead of every NAL unit in the Annex B form.
pub const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// Appends `sample`, whose NAL units sit behind `length_size`-byte big-endian lengths, as Annex B.
///
/// # Errors
///
/// [`VideoError::Bitstream`] when `length_size` is not 1 to 4 or a length runs past the sample.
pub fn length_prefixed_to_annexb(
    sample: &[u8],
    length_size: u8,
    out: &mut Vec<u8>,
) -> Result<(), VideoError> {
    let width = usize::from(length_size);
    if !(1..=4).contains(&width) {
        return Err(VideoError::Bitstream(format!(
            "NAL length size {length_size} is not 1 to 4"
        )));
    }
    out.reserve(sample.len() + sample.len() / 16);
    let mut rest = sample;
    while !rest.is_empty() {
        let Some((prefix, body)) = rest.split_at_checked(width) else {
            return Err(VideoError::Bitstream(
                "a NAL length field is cut short".into(),
            ));
        };
        let length = prefix
            .iter()
            .fold(0_usize, |n, b| (n << 8) | usize::from(*b));
        let Some((nal, after)) = body.split_at_checked(length) else {
            return Err(VideoError::Bitstream(format!(
                "a NAL unit of {length} bytes runs past the {} left in the sample",
                body.len()
            )));
        };
        out.extend_from_slice(&START_CODE);
        out.extend_from_slice(nal);
        rest = after;
    }
    Ok(())
}

/// Appends each parameter set behind a start code.
pub fn push_parameter_sets<'a>(sets: impl IntoIterator<Item = &'a [u8]>, out: &mut Vec<u8>) {
    for set in sets {
        out.extend_from_slice(&START_CODE);
        out.extend_from_slice(set);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_two_nal_sample_becomes_two_start_codes() {
        let sample = [0, 0, 0, 3, 0x65, 1, 2, 0, 0, 0, 2, 0x06, 9];
        let mut out = Vec::new();
        length_prefixed_to_annexb(&sample, 4, &mut out).unwrap();
        assert_eq!(out, [0, 0, 0, 1, 0x65, 1, 2, 0, 0, 0, 1, 0x06, 9]);
    }

    #[test]
    fn one_byte_lengths_are_read() {
        let sample = [2, 0x41, 7, 1, 0x06];
        let mut out = Vec::new();
        length_prefixed_to_annexb(&sample, 1, &mut out).unwrap();
        assert_eq!(out, [0, 0, 0, 1, 0x41, 7, 0, 0, 0, 1, 0x06]);
    }

    #[test]
    fn a_length_past_the_sample_is_a_corrupt_bitstream() {
        let sample = [0, 0, 0, 9, 0x65, 1];
        let err = length_prefixed_to_annexb(&sample, 4, &mut Vec::new()).unwrap_err();
        assert!(matches!(err, VideoError::Bitstream(_)), "{err}");
    }

    #[test]
    fn a_truncated_length_field_is_a_corrupt_bitstream() {
        let err = length_prefixed_to_annexb(&[0, 0], 4, &mut Vec::new()).unwrap_err();
        assert!(matches!(err, VideoError::Bitstream(_)), "{err}");
    }

    #[test]
    fn a_length_size_outside_one_to_four_is_refused() {
        for size in [0, 5] {
            let err = length_prefixed_to_annexb(&[0, 0, 0, 0], size, &mut Vec::new()).unwrap_err();
            assert!(matches!(err, VideoError::Bitstream(_)), "{err}");
        }
    }

    #[test]
    fn an_empty_sample_gives_nothing() {
        let mut out = Vec::new();
        length_prefixed_to_annexb(&[], 4, &mut out).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn parameter_sets_go_behind_start_codes_in_order() {
        let mut out = Vec::new();
        push_parameter_sets([&[0x67, 1][..], &[0x68, 2][..]], &mut out);
        assert_eq!(out, [0, 0, 0, 1, 0x67, 1, 0, 0, 0, 1, 0x68, 2]);
    }
}

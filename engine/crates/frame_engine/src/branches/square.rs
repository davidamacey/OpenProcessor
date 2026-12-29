//! The square: the whole displayed picture as `1008 x 1008` rows of RGB on the host, for a model that
//! runs in another process (SAM 3, the segmenter).
//!
//! It is no branch of the protocol and no `frame_recipe` word: the recipes of `embed` cut the centre
//! out, and a mask needs the sides of the picture too. Here the whole upright frame is stretched to the
//! square, width and height each by its own scale, with the antialiased filter, as SAM 3's own
//! preparation does it. That preparation then meets a picture of its own size: its resample changes no
//! value, and only the step from 0..255 to -1..1 is left.
//!
//! The kernels write planes; the caller wants rows of RGB, so the planes are read back and laid out on
//! the host ([`interleave`]). The display size goes with the pixels: a point or a mask is in shares of
//! the picture, and the square alone does not say of which.

use std::collections::BTreeMap;
use std::fmt;

use bytes::Bytes;

use crate::kernels::{Filter, Resample};
use crate::wire::EnginePlan;
use crate::wire::contract::contract;
use crate::wire::plan::Crops;

/// The width and the height of the square: the input of SAM 3.
pub const SIDE: u32 = 1008;
/// The bytes of one square, on the card and on the host.
pub const BYTES: usize = 3 * SIDE as usize * SIDE as usize;
/// What a photo holds of the host's memory while its square is made: the planes as they were read back
/// and the rows made of them.
pub const HOST_BYTES: u64 = 2 * BYTES as u64;

/// One picture, whole and upright, as `SIDE x SIDE` rows of RGB.
#[derive(Clone, PartialEq, Eq)]
pub struct Square {
    /// `SIDE * SIDE * 3` bytes. They stay counted against the host decode budget until the last clone
    /// is dropped.
    pub rgb: Bytes,
    /// The size of the displayed picture, `(width, height)`: the photo's own, also where the frame was
    /// decoded smaller.
    pub display: (u32, u32),
}

/// Says how much there is, never the pixels.
impl fmt::Debug for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Square")
            .field("bytes", &self.rgb.len())
            .field("display", &self.display)
            .finish()
    }
}

/// The resample that writes the square's planes from an upright frame of `w x h`: all of the frame to
/// all of the square.
pub fn resample((w, h): (u32, u32)) -> Resample {
    let side = i64::from(SIDE);
    Resample {
        roi: [0, 0, i64::from(w), i64::from(h)],
        size: [side, side],
        window: [0, 0, side, side],
        dst_offset: 0,
        plane: side * side,
        row_stride: side,
        filter: Filter::Antialias,
    }
}

/// Three planes, one after another, as rows of RGB.
pub fn interleave(planes: &[u8]) -> Vec<u8> {
    let pixels = planes.len() / 3;
    let (red, rest) = planes.split_at(pixels);
    let (green, blue) = rest.split_at(pixels);
    let mut rows = Vec::with_capacity(3 * pixels);
    for ((r, g), b) in red.iter().zip(green).zip(blue) {
        rows.extend_from_slice(&[*r, *g, *b]);
    }
    rows
}

/// The plan of a photo that is asked for its square and nothing else: no text of a plan can say it. A
/// photo with a side above `longest` pixels is refused as `huge` from its header, and nothing of it is
/// decoded.
pub fn alone(longest: u32) -> EnginePlan {
    EnginePlan {
        version: u32::try_from(contract().model.protocol_version).unwrap_or(1),
        branches: Vec::new(),
        crops: Crops::None,
        detector: None,
        embed: None,
        crop_embed: None,
        embed_classes: None,
        if_detected: BTreeMap::new(),
        faces: None,
        expressions: None,
        ocr: None,
        derivatives: Vec::new(),
        more_detectors: Vec::new(),
        region_detector: None,
        pose: None,
        obb: None,
        crop_classify: None,
        plates: None,
        square: Some(longest),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::parse_plan;
    use crate::wire::plan::fault;

    #[test]
    fn three_planes_become_rows_of_rgb() {
        // two rows of two pixels: red 1 to 4, green 11 to 14, blue 21 to 24
        let planes = [1, 2, 3, 4, 11, 12, 13, 14, 21, 22, 23, 24];
        assert_eq!(
            interleave(&planes),
            [1, 11, 21, 2, 12, 22, 3, 13, 23, 4, 14, 24]
        );
    }

    #[test]
    fn the_whole_frame_fills_the_whole_square_and_a_square_frame_is_copied() {
        let wide = resample((3000, 1000));
        assert_eq!(wide.roi, [0, 0, 3000, 1000]);
        assert_eq!((wide.size, wide.window), ([1008; 2], [0, 0, 1008, 1008]));
        assert_eq!((wide.first_byte(), wide.extent()), (0, Some(BYTES)));
        assert_eq!(BYTES, 3_048_192);
        // a frame of the square's own size: each output reads its own pixel alone, at full weight
        let weights = resample((SIDE, SIDE)).x_key().weights().expect("weights");
        for (at, (first, taps)) in crate::branches::derivatives::taps(&weights)
            .into_iter()
            .enumerate()
        {
            let read: Vec<usize> = (first..)
                .zip(&taps)
                .filter(|(_, w)| **w != 0.0)
                .map(|(x, _)| x)
                .collect();
            assert_eq!(read, [at]);
            assert_eq!(taps[at - first], 1.0);
        }
    }

    #[test]
    fn the_square_shows_its_size_and_not_its_pixels_when_it_is_printed() {
        let square = Square {
            rgb: Bytes::from(vec![203; 9]),
            display: (640, 480),
        };
        let text = format!("{square:?}");
        assert_eq!(text, "Square { bytes: 9, display: (640, 480) }");
    }

    #[test]
    fn a_plan_that_names_the_square_is_refused_as_any_unknown_word() {
        let refused = |text: &str| {
            let refused = parse_plan(text.as_bytes(), false, false).expect_err("refused");
            refused.fault
        };
        assert_eq!(
            refused(r#"{"version": 1, "branches": ["square"]}"#),
            fault::UNKNOWN_BRANCH
        );
        assert_eq!(
            refused(r#"{"version": 1, "branches": ["signals"], "square": true}"#),
            fault::UNKNOWN_FIELD
        );
        // the same plan without the word is taken, and asks for no square
        let plan = parse_plan(br#"{"version": 1, "branches": ["signals"]}"#, false, false);
        assert_eq!(plan.expect("a plan").square, None);
    }

    #[test]
    fn the_plan_of_the_square_alone_runs_no_branch_and_is_counted_as_square() {
        let plan = alone(1);
        assert_eq!(plan.reported(), [] as [&str; 0]);
        assert_eq!(plan.expected_outputs(), [] as [&str; 0]);
        assert_eq!(plan.counted(), ["square"]);
        let shown = serde_json::to_value(&plan).expect("a plan");
        assert_eq!(shown.get("square"), None, "no word of the protocol");
    }
}

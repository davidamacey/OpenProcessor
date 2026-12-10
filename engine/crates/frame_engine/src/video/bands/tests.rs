use super::*;
use crate::branches::{detect, faces};
use crate::wire::plan::FaceSpec;

const FILL: u8 = 114;

/// The input as the card leaves it: `bands` filled (the whole input when `None`) over bytes that
/// were anything before, then every resample's window written into its three planes.
fn host_input(input: &InputSpec, resamples: &[Resample], bands: Option<&[Band]>) -> Vec<u8> {
    let mut bytes = match bands {
        None => vec![FILL; input.bytes()],
        Some(bands) => {
            let mut bytes = vec![0xEE; input.bytes()];
            for b in bands {
                for row in 0..b.height {
                    let at = b.offset + row * b.pitch;
                    bytes[at..at + b.width].fill(FILL);
                }
            }
            bytes
        }
    };
    for r in resamples {
        let [_, _, w, h] = r.window.map(|d| usize::try_from(d).expect("a window"));
        let (plane, stride) = (
            usize::try_from(r.plane).expect("planes forward"),
            usize::try_from(r.row_stride).expect("rows forward"),
        );
        for p in 0..RESAMPLE_PLANES {
            for y in 0..h {
                let at = r.dst_offset + p * plane + y * stride;
                bytes[at..at + w].fill(7 + p as u8);
            }
        }
    }
    bytes
}

/// The bands of `input` give what the whole fill gives.
fn bands_equal_the_whole_fill(input: &InputSpec, resamples: &[Resample]) -> Vec<Band> {
    let bands = pad_bands(input, resamples);
    assert_eq!(
        host_input(input, resamples, Some(&bands)),
        host_input(input, resamples, None),
        "{:?} with {} resamples",
        input.shape,
        resamples.len()
    );
    bands
}

fn object_bands(w: u32, h: u32) -> Vec<Band> {
    let c = detect::canvas(640, u32::from(FILL), w, h).expect("a canvas");
    bands_equal_the_whole_fill(&c.input, std::slice::from_ref(&c.resample))
}

#[test]
fn a_landscape_frame_fills_one_band_above_and_below_it_in_every_plane() {
    let bands = object_bands(1920, 1080);
    assert!(bands.iter().all(|b| b.width == b.pitch), "{bands:?}");
    // the bottom of a plane and the top of the next are one run of rows
    assert_eq!(bands.len(), 1 + 2 + 1, "{bands:?}");
    let filled: usize = bands.iter().map(|b| b.width * b.height).sum();
    assert!(filled < 640 * 640 * 3 / 2, "{filled}");
}

#[test]
fn a_portrait_frame_fills_its_left_and_right_bands_in_two_dimensions() {
    let bands = object_bands(1080, 1920);
    assert!(bands.iter().any(|b| b.width < b.pitch), "{bands:?}");
    // each side's band runs through the three planes as one rectangle
    assert_eq!(bands.len(), 2, "{bands:?}");
    assert!(bands.iter().all(|b| b.height == 3 * 640), "{bands:?}");
}

#[test]
fn a_frame_that_fills_the_input_needs_no_fill_and_odd_sizes_match_too() {
    assert!(object_bands(640, 640).is_empty());
    for (w, h) in [(1000, 333), (333, 1000), (641, 639), (7, 5000)] {
        object_bands(w, h);
    }
}

#[test]
fn the_face_detectors_passes_match_the_whole_fill() {
    let spec = FaceSpec {
        detector: "scrfd".into(),
        input_size: 640,
        recogniser: String::new(),
        batch: 1,
        score_min: 0.5,
        nms: 0.4,
        max_faces: 300,
        coarse: 0,
        tile_side: 0,
        overlap: 0,
        regions: Vec::new(),
    };
    for (w, h) in [(1920, 1080), (1080, 1920), (640, 640)] {
        for call in faces::detector_calls(&spec, w, h).expect("face calls") {
            bands_equal_the_whole_fill(&call.input, &call.resamples);
        }
    }
}

#[test]
fn a_resample_outside_the_inputs_layout_falls_back_to_the_whole_fill() {
    let c = detect::canvas(640, u32::from(FILL), 1920, 1080).expect("a canvas");
    let mut reversed = c.resample;
    reversed.plane = -reversed.plane;
    assert_eq!(
        pad_bands(&c.input, &[reversed]),
        [Band {
            offset: 0,
            pitch: 640,
            width: 640,
            height: 3 * 640
        }]
    );
}

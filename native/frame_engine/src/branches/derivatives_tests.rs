//! The renditions' geometry, interleave and output against the Python engine.

use std::fmt::Write;

use serde_json::Value;

use super::*;
use crate::wire::contract::contract;

const PINNED_RAMP_HASH: &str = "dd080a359a8087877087878888788788808008f888";
const RENDITIONS: &str = include_str!("../../tests/golden/renditions.json");

fn spec(side: u32, quality: u32) -> RenditionSpec {
    RenditionSpec {
        name: format!("r{side}"),
        side,
        quality,
        format: "jpeg".into(),
    }
}

#[test]
fn the_interleave_equals_numpys_copy_of_the_transposed_view() {
    let g: Value = serde_json::from_str(RENDITIONS).expect("JSON");
    let rows = g["interleave"].as_array().expect("rows");
    assert!(rows.len() >= 5);
    for r in rows {
        let bytes = |v: &Value| -> Vec<u8> {
            v.as_array()
                .expect("bytes")
                .iter()
                .map(|b| u8::try_from(b.as_u64().expect("a byte")).expect("a byte"))
                .collect()
        };
        let (planar, interleaved) = (bytes(&r[2]), bytes(&r[3]));
        let pixels = (r[0].as_u64().expect("w") * r[1].as_u64().expect("h")) as usize;
        assert_eq!(planar.len(), 3 * pixels);
        assert_eq!(interleave_host(&planar), interleaved, "{}x{}", r[0], r[1]);
    }
}

#[test]
fn every_pixel_has_a_thread() {
    let l = interleave_launch(129).expect("a launch");
    assert_eq!((l.grid, l.block), ((2, 1, 1), (128, 1, 1)));
    assert_eq!(interleave_launch(128).expect("a launch").grid, (1, 1, 1));
    assert!(interleave_launch(0).is_err());
}

#[test]
fn a_rendition_is_a_whole_frame_lanczos_resample_or_the_frame_itself() {
    let r = plan(
        4000,
        3000,
        &[spec(256, 80), spec(8000, 90)],
        Chroma::default(),
    )
    .expect("a plan");
    assert_eq!(r[0].size, (256, 192));
    assert_eq!(r[0].quality, 80);
    assert_eq!(
        r[0].resample,
        Some(Resample {
            roi: [0, 0, 4000, 3000],
            size: [256, 192],
            window: [0, 0, 256, 192],
            dst_offset: 0,
            plane: 256 * 192,
            row_stride: 256,
            filter: Filter::Lanczos,
        })
    );
    assert_eq!((r[1].size, &r[1].resample), ((4000, 3000), &None));
    assert_eq!(sides(&[spec(256, 80), spec(1024, 85)]), [256, 1024]);
}

#[test]
fn the_output_is_the_contracts_rendition_tensor() {
    assert_eq!(DERIVATIVE_JPEGS, contract().derivatives.output);
    let (name, t) = output(vec![Bytes::from_static(b"a"), Bytes::from_static(b"b")]);
    assert_eq!(name, DERIVATIVE_JPEGS);
    assert_eq!(
        t,
        Tensor::Bytes(vec![Bytes::from_static(b"a"), Bytes::from_static(b"b")])
    );
}

fn ramp(w: u32, h: u32) -> Pixels {
    let rgb = (0..h)
        .flat_map(|y| (0..w).flat_map(move |x| [(x * 255 / w) as u8, (y * 255 / h) as u8, 96]))
        .collect();
    Pixels { size: (w, h), rgb }
}

#[test]
fn the_placeholder_is_the_reference_encoders_hash_of_the_opaque_picture() {
    let pixels = ramp(100, 75);
    let rgba: Vec<u8> = pixels
        .rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    let hash = thumbhash(&pixels).expect("a hash");
    assert_eq!(hash, ::thumbhash::rgba_to_thumb_hash(100, 75, &rgba));
    assert!(hash.len() <= 25, "{} bytes", hash.len());
    // pinned: the reference encoder's bytes for this picture
    let mut hex = String::new();
    for b in &hash {
        write!(hex, "{b:02x}").unwrap();
    }
    assert_eq!(hex, PINNED_RAMP_HASH);
}

#[test]
fn the_placeholder_decodes_to_the_pictures_average_colour_and_aspect() {
    let hash = thumbhash(&ramp(100, 75)).expect("a hash");
    let (r, g, b, a) = ::thumbhash::thumb_hash_to_average_rgba(&hash).expect("decoded");
    assert!((r - 0.5).abs() < 0.05 && (g - 0.5).abs() < 0.05, "{r} {g}");
    assert!(
        (b - 96.0 / 255.0).abs() < 0.05 && (a - 1.0).abs() < 1e-6,
        "{b} {a}"
    );
    let ratio = ::thumbhash::thumb_hash_to_approximate_aspect_ratio(&hash).expect("ratio");
    assert!((ratio - 100.0 / 75.0).abs() < 0.1, "{ratio}");
}

#[test]
fn a_picture_the_encoder_refuses_gives_no_hash() {
    assert!(
        thumbhash(&Pixels {
            size: (0, 5),
            rgb: Vec::new()
        })
        .is_none()
    );
    assert!(
        thumbhash(&Pixels {
            size: (101, 1),
            rgb: vec![0; 303]
        })
        .is_none()
    );
    assert!(
        thumbhash(&Pixels {
            size: (2, 2),
            rgb: vec![0; 11]
        })
        .is_none()
    );
}

#[test]
fn the_placeholders_picture_fits_100_by_100_and_is_never_enlarged() {
    let big = plan_placeholder(4000, 3000)
        .expect("a plan")
        .expect("a picture");
    assert_eq!(big.size, (100, 75));
    assert_eq!(big.resample.as_ref().map(|r| r.size), Some([100, 75]));
    let tall = plan_placeholder(3000, 4000)
        .expect("a plan")
        .expect("a picture");
    assert_eq!(tall.size, (75, 100));
    let small = plan_placeholder(80, 60)
        .expect("a plan")
        .expect("a picture");
    assert_eq!((small.size, small.resample), ((80, 60), None));
    assert_eq!(plan_placeholder(0, 60), Ok(None));
}

#[test]
fn the_placeholder_output_is_one_bytes_element_the_contract_declares() {
    let declared = contract()
        .tensor(THUMBHASH)
        .expect("declared in the contract");
    assert_eq!(
        (declared.datatype.as_str(), declared.shape.as_slice()),
        ("BYTES", [-1].as_slice())
    );
    let (name, t) = thumbhash_output(vec![1, 2, 3]);
    assert_eq!(name, THUMBHASH);
    assert_eq!(t, Tensor::Bytes(vec![Bytes::from_static(&[1, 2, 3])]));
}

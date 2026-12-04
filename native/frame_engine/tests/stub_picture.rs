//! The decoding stub (`--stub-decode`): a picture is answered from its pixels. A JPEG and a PNG give
//! their real size and one box, a picture gives the same vector every time and a picture of
//! another colour another one, bytes that are no picture are `corrupt`, `stub:` text still
//! steers, and without the flag a plain photo is answered as it always was.

use std::io::Cursor;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use frame_engine::admission::RequestClock;
use frame_engine::branches::crops;
use frame_engine::host;
use frame_engine::pipeline::{
    ImageInput, Photo, PhotoAnswer, Pipeline, PipelineError, RequestState, Tensor,
};
use frame_engine::stub::StubPipeline;
use frame_engine::wire::parse_plan;
use image::{ImageEncoder, codecs::png::PngEncoder};

const PLAN: &str = r#"{"version": 1, "branches": ["detect", "embed_frame", "embed_crops"], "crops": "inline", "detector": {"model": "d", "input_size": 640, "letterbox_fill": 114}, "embed": {"model": "pe", "size": 336}, "crop_embed": {"model": "c", "size": 224, "batch": 32}}"#;
const BOXES_PLAN: &str = r#"{"version": 1, "branches": ["embed_crops"], "crops": "inline", "crop_embed": {"model": "c", "size": 224, "batch": 32}}"#;
const REGION_PLAN: &str = r#"{"version": 1, "branches": ["region"], "crops": "none", "region_detector": {"model": "region_det", "input_size": 640, "letterbox_fill": 114, "confidence_floor": 0.4, "output": "fused"}}"#;
const SIZE: (usize, usize) = (160, 120);

/// A colour block on a grey ground, packed RGB.
fn rgb(colour: [u8; 3]) -> Vec<u8> {
    let (w, h) = SIZE;
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let inside = x >= w / 5 && x < 4 * w / 5 && y >= h / 5 && y < 4 * h / 5;
            out.extend(if inside { colour } else { [128, 128, 128] });
        }
    }
    out
}

fn jpeg(colour: [u8; 3]) -> Vec<u8> {
    let mut encoder = crops::encoder(90).expect("encoder");
    crops::encode(&mut encoder, &rgb(colour), SIZE.0, SIZE.1).expect("jpeg")
}

fn png(colour: [u8; 3]) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    PngEncoder::new(&mut out)
        .write_image(
            &rgb(colour),
            SIZE.0 as u32,
            SIZE.1 as u32,
            image::ExtendedColorType::Rgb8,
        )
        .expect("png");
    out.into_inner()
}

fn photo(image: &[u8], plan: &str, boxes: Option<Vec<[f64; 4]>>) -> Photo {
    let clock = RequestClock::start(Instant::now(), 30.0);
    Photo {
        image: ImageInput::Bytes(Bytes::copy_from_slice(image)),
        plan: parse_plan(plan.as_bytes(), boxes.is_some(), false).expect("plan"),
        boxes,
        derived: None,
        request: Arc::new(RequestState::new(clock)),
    }
}

async fn answer(stub: &StubPipeline, image: &[u8], plan: &str) -> PhotoAnswer {
    stub.process(photo(image, plan, None))
        .await
        .expect("answer")
}

fn output<'a>(answer: &'a PhotoAnswer, name: &str) -> &'a Tensor {
    &answer
        .outputs
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("{name} is answered"))
        .1
}

fn floats<'a>(answer: &'a PhotoAnswer, name: &str) -> &'a [f32] {
    match output(answer, name) {
        Tensor::Fp32 { data, .. } => data,
        other => panic!("{name}: {other:?}"),
    }
}

fn decoding() -> StubPipeline {
    StubPipeline::new(None).with_decode()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[tokio::test]
async fn a_jpeg_and_a_png_give_their_real_size_and_one_box() {
    let stub = decoding();
    for bytes in [jpeg([200, 30, 30]), png([200, 30, 30])] {
        let a = answer(&stub, &bytes, PLAN).await;
        assert_eq!(a.status, "ok");
        let Tensor::Int32 { data, .. } = output(&a, "size") else {
            panic!("size")
        };
        assert_eq!(data, &[160, 120]);
        let Tensor::Fp32 { shape, data } = output(&a, "det_boxes") else {
            panic!("det_boxes")
        };
        assert_eq!(shape, &[1, 4]);
        assert_eq!(data, &[128.0, 128.0, 512.0, 512.0], "0.2 to 0.8 of 640");
        assert_eq!(floats(&a, "det_scores"), &[0.9]);
        let Tensor::Fp32 { shape, .. } = output(&a, "crop_embeddings") else {
            panic!("crop_embeddings")
        };
        assert_eq!(shape, &[1, 1024]);
    }
}

/// `frame` is the orientation the decode applied, read from the picture's own tag.
#[tokio::test]
async fn the_decoding_stub_answers_the_orientation_it_applied() {
    let stub = decoding();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/host");
    let frame_of = |a: &PhotoAnswer| match output(a, "frame") {
        Tensor::Int32 { shape, data } => {
            assert_eq!(shape, &[1]);
            data[0]
        }
        _ => panic!("frame is INT32"),
    };
    for (file, frame) in [
        ("jpeg_exif_orientation_1.jpg", 1),
        ("jpeg_exif_orientation_3.jpg", 3),
        ("jpeg_exif_orientation_6.jpg", 6),
        ("jpeg_exif_orientation_8.jpg", 8),
        ("jpeg_exif_orientation_9.jpg", 1),
        ("png_exif_orientation_6.png", 6),
    ] {
        let bytes = std::fs::read(format!("{dir}/{file}")).expect("fixture");
        let a = answer(&stub, &bytes, PLAN).await;
        assert_eq!(a.status, "ok", "{file}");
        assert_eq!(frame_of(&a), frame, "{file}");
    }
    let plain = answer(&stub, &jpeg([200, 30, 30]), PLAN).await;
    assert_eq!(frame_of(&plain), 1, "no tag: stored order");
}

#[tokio::test]
async fn the_same_picture_gives_the_same_vectors_and_colours_give_different_ones() {
    let stub = decoding();
    let red = answer(&stub, &jpeg([200, 30, 30]), PLAN).await;
    let again = answer(&stub, &jpeg([200, 30, 30]), PLAN).await;
    let blue = answer(&stub, &jpeg([30, 30, 200]), PLAN).await;
    for name in ["whole_embedding", "crop_embeddings"] {
        assert_eq!(floats(&red, name), floats(&again, name), "{name}");
        let norm = cosine(floats(&red, name), floats(&red, name));
        assert!((norm - 1.0).abs() < 1e-4, "unit length: {norm}");
        let c = cosine(floats(&red, name), floats(&blue, name));
        assert!(c < 0.5, "{name}: red against blue {c}");
    }
}

#[tokio::test]
async fn crop_files_are_real_jpegs_of_the_box() {
    let a = answer(&decoding(), &jpeg([200, 30, 30]), PLAN).await;
    let Tensor::Bytes(files) = output(&a, "crop_jpegs") else {
        panic!("crop_jpegs")
    };
    assert_eq!(files.len(), 1);
    let crop = host::decode(&files[0], frame_engine::scale::Scale::ONE).expect("the crop decodes");
    // 640 canvas over 160x120: scale 4, pad 80 above; the box 128..512 is x 32..128, y 12..108
    assert_eq!((crop.width, crop.height), (96, 96));
}

#[tokio::test]
async fn request_boxes_are_the_crops() {
    let stub = decoding();
    let boxes = vec![[0.0, 0.0, 0.5, 0.5], [0.25, 0.25, 1.0, 1.0]];
    let a = stub
        .process(photo(&jpeg([200, 30, 30]), BOXES_PLAN, Some(boxes)))
        .await
        .expect("answer");
    let Tensor::Fp32 { shape, .. } = output(&a, "crop_embeddings") else {
        panic!("crop_embeddings")
    };
    assert_eq!(shape, &[2, 1024]);
    let Tensor::Bytes(files) = output(&a, "crop_jpegs") else {
        panic!("crop_jpegs")
    };
    assert_eq!(files.len(), 2);
}

#[tokio::test]
async fn bytes_that_are_no_picture_are_corrupt() {
    let a = answer(&decoding(), b"not a picture", PLAN).await;
    assert_eq!(a.status, "corrupt");
    assert!(a.outputs.is_empty());
}

#[tokio::test]
async fn stub_text_still_steers_when_decoding() {
    let stub = decoding();
    let refused = answer(&stub, b"stub:status=corrupt", PLAN).await;
    assert_eq!(refused.status, "corrupt");
    let failed = stub.process(photo(b"stub:fail=internal", PLAN, None)).await;
    assert!(
        matches!(failed, Err(PipelineError::Engine(_))),
        "{failed:?}"
    );
    let plain = answer(&stub, b"stub:", PLAN).await;
    let Tensor::Int32 { data, .. } = output(&plain, "size") else {
        panic!("size")
    };
    assert_eq!(data, &[96, 64], "the fixed answer, not a decode");
}

#[tokio::test]
async fn without_the_flag_a_plain_photo_is_answered_as_before() {
    let a = answer(&StubPipeline::new(None), &jpeg([200, 30, 30]), PLAN).await;
    assert_eq!(a.status, "ok");
    let Tensor::Int32 { data, .. } = output(&a, "size") else {
        panic!("size")
    };
    assert_eq!(data, &[96, 64]);
    let Tensor::Fp32 { shape, .. } = output(&a, "det_boxes") else {
        panic!("det_boxes")
    };
    assert_eq!(shape, &[2, 4]);
    let again = answer(&StubPipeline::new(None), &jpeg([30, 30, 200]), PLAN).await;
    assert_eq!(
        floats(&a, "whole_embedding"),
        floats(&again, "whole_embedding"),
        "every photo has the same vector"
    );
}

/// The region branch answers one row per given box, as the real engine's `region_counts` does:
/// a plan with no crop output used to be answered with no rows at all, so the worker's region
/// step read every item as a miss.
#[tokio::test]
async fn the_region_branch_answers_one_row_per_given_box() {
    let boxes = vec![[0.1, 0.1, 0.9, 0.9], [0.2, 0.2, 0.6, 0.6]];
    let a = decoding()
        .process(photo(&jpeg([200, 30, 30]), REGION_PLAN, Some(boxes)))
        .await
        .expect("answer");
    let Tensor::Int32 { data, .. } = output(&a, "region_counts") else {
        panic!("region_counts")
    };
    assert_eq!(data, &[1, 1]);
    let Tensor::Fp64 { shape, .. } = output(&a, "region_boxes") else {
        panic!("region_boxes")
    };
    assert_eq!(shape, &[2, 4]);
}

#[tokio::test]
async fn the_stub_answers_a_real_quad_per_text_line() {
    const OCR_PLAN: &str = r#"{"version": 1, "branches": ["ocr"], "crops": "none", "ocr": {"detector": "tdet", "recogniser": "trec", "batch": 2, "max_lines": 8, "det_side": 64, "det_limit": "max"}}"#;
    let a = answer(&decoding(), &jpeg([200, 30, 30]), OCR_PLAN).await;
    let Tensor::Fp32 { shape, data } = output(&a, "ocr_quads") else {
        panic!("ocr_quads")
    };
    assert_eq!(shape, &[2, 8]);
    for quad in data.chunks(8) {
        let xs: Vec<f32> = quad.iter().step_by(2).copied().collect();
        let ys: Vec<f32> = quad.iter().skip(1).step_by(2).copied().collect();
        assert!(xs[1] > xs[0] && ys[2] > ys[1], "not degenerate: {quad:?}");
        assert!(xs.iter().all(|x| (0.0..=160.0).contains(x)), "{quad:?}");
        assert!(ys.iter().all(|y| (0.0..=120.0).contains(y)), "{quad:?}");
    }
}

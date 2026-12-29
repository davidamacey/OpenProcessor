//! Clicks on a public picture with the real model, on a card: the picture is encoded once, a further
//! click on it is answered from that embedding, and the mask is of the thing clicked. Run by the device
//! tier (`scripts/test/gpu_device_tests.sh`).

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a failed call"
)]

use std::path::Path;
use std::time::{Duration, Instant};

use image::imageops::{FilterType, flip_horizontal, resize};
use op_segment::{
    FoundMask, Kept, MaskJob, MaskPrompt, Precision, SQUARE_SIDE, Shape, SquareModel, run_masks,
};
use sam3rs::{Embedding, Sam3};

/// The mask of one object on `picture`, and how long it took.
fn clicked(
    model: &Sam3,
    kept: &mut Kept<Embedding>,
    picture: &image::RgbImage,
    shape: Shape,
) -> (FoundMask, Duration) {
    let side = SQUARE_SIDE as u32;
    let job = MaskJob {
        square: resize(picture, side, side, FilterType::Triangle).into_raw(),
        display: picture.dimensions(),
        prompts: vec![MaskPrompt::Shape(shape)],
        want_runs: true,
        want_outline: true,
    };
    let started = Instant::now();
    let mut answers = run_masks(model, kept, job).unwrap();
    let took = started.elapsed();
    (answers.remove(0).unwrap().remove(0), took)
}

/// Whether the pixel at `point` is in the mask (runs are down each column, background first).
fn covers(mask: &FoundMask, (width, height): (u32, u32), [x, y]: [f32; 2]) -> bool {
    let at = (x * width as f32) as u64 * u64::from(height) + (y * height as f32) as u64;
    let mut end = 0_u64;
    let run = mask.runs.as_ref().unwrap().iter().position(|&run| {
        end += u64::from(run);
        end > at
    });
    run.unwrap() % 2 == 1
}

#[test]
#[ignore = "needs a card and OP_SEGMENT_TEST_MODEL_DIR, the SAM 3 model folder"]
fn a_second_click_on_a_real_picture_is_answered_from_the_embedding_kept() {
    gpu_parity::inputs::require_gpu_switch();
    let dir = gpu_parity::inputs::required_path(
        "OP_SEGMENT_TEST_MODEL_DIR",
        "the SAM 3 model folder (model.safetensors, vocab.json, merges.txt)",
    );
    // a street with a bus: the click is on its white side
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../export/weights/public_photos/000000206487.jpg");
    let picture = image::open(path).unwrap().to_rgb8();
    let display = picture.dimensions();
    let click = [0.29, 0.47];
    let shape = |include, exclude| Shape { include, exclude };
    let model = Sam3::load(&dir, 0, Precision::Bf16).unwrap();
    let mut kept = Kept::default();
    // another picture first, so that no call measured below waits for a kernel to be loaded
    let mirrored = flip_horizontal(&picture);
    clicked(
        &model,
        &mut kept,
        &mirrored,
        shape(vec![[0.71, 0.47]], vec![]),
    );

    let (first_mask, first) = clicked(&model, &mut kept, &picture, shape(vec![click], vec![]));
    // an object of one click never uses the embedding kept, so the second click makes it and the third finds it
    let two = || shape(vec![click, [0.31, 0.47]], vec![]);
    let (_, second) = clicked(&model, &mut kept, &picture, two());
    let (mask, third) = clicked(&model, &mut kept, &picture, two());
    println!(
        "one click {first:?}, a second {second:?}, and the same from the embedding kept {third:?}"
    );
    // the stub tests count the encodes; the time of a click is mostly the host's work on the mask
    assert!(
        third < second,
        "the embedding kept answered in {third:?}, a new one in {second:?}"
    );
    for mask in [&first_mask, &mask] {
        assert!(covers(mask, display, click), "the click is outside");
    }
    let [x0, y0, x1, y1] = mask.bbox_norm;
    let area = (x1 - x0) * (y1 - y0);
    assert!((0.01..0.9).contains(&area), "{:?}", mask.bbox_norm);
    assert!(mask.outline.is_some());
    assert!(mask.score > 0.0);

    // the call that fills no hole works on a video of one frame
    let square = {
        let side = SQUARE_SIDE as u32;
        let pixels = resize(&picture, side, side, FilterType::Triangle).into_raw();
        op_segment::RgbImage::new(SQUARE_SIDE, SQUARE_SIDE, pixels).unwrap()
    };
    let at = |v: f32| v * SQUARE_SIDE as f32;
    let point = op_segment::PointPrompt::new(at(click[0]), at(click[1]), true).unwrap();
    let both = vec![vec![point]; 2];
    let [tracked, again] = &model.click_unfilled(&square, &both).unwrap()[..] else {
        panic!("not one mask per object");
    };
    assert!(tracked.present);
    assert_eq!(
        tracked.mask, again.mask,
        "one object changed the other's mask"
    );
    let pixel = at(click[1]) as usize * SQUARE_SIDE + at(click[0]) as usize;
    assert_ne!(tracked.mask[pixel], 0, "the click is outside");
}

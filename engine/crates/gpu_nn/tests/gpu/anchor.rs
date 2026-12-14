//! The `anchor` area on a real device: the anchor decode of the original `YOLOv5` head against the f64 oracle
//! under the kernel's row of `engine/kernels/tolerances.toml`, and against the host emulation (printed).
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu anchor -- --nocapture`

use cudakit::Error;
use gpu_nn::kernels::anchor::{Anchor, AnchorDims};
use gpu_nn::reference::anchor::decode;

use crate::anchor_case::{ANCHORS, BATCH, LEVELS, NA, NC, PIXELS};
use crate::common::{cmp32, passes, values, wide32};
use crate::device::open;

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_decode_on_the_device_equals_the_oracle_and_the_emulation() -> Result<(), Error> {
    let rt = open()?;
    let kernel = Anchor::load(&rt)?;
    let stream = rt.stream();
    for seed in [3, 17, 91] {
        let raw = values(BATCH * PIXELS * NA * (NC + 5), seed, 0.0, 1.0);
        let (draw, danchors) = (stream.clone_htod(&raw)?, stream.clone_htod(&ANCHORS)?);
        let mut boxes = stream.alloc_zeros::<f32>(BATCH * PIXELS * NA * 4)?;
        let mut scores = stream.alloc_zeros::<f32>(BATCH * PIXELS * NA * NC)?;
        kernel.decode(
            stream,
            (&draw.as_view(), &danchors.as_view()),
            AnchorDims {
                batch: BATCH,
                pixels: PIXELS,
                na: NA,
                nc: NC,
                levels: LEVELS,
            },
            (&mut boxes.as_view_mut(), &mut scores.as_view_mut()),
        )?;
        let (got_boxes, got_scores) = (stream.clone_dtoh(&boxes)?, stream.clone_dtoh(&scores)?);
        let (emu_boxes, emu_scores) = decode(&raw, &ANCHORS, (BATCH, PIXELS, NA, NC), &LEVELS);
        let (want_boxes, want_scores) = decode(
            &wide32(&raw),
            &wide32(&ANCHORS),
            (BATCH, PIXELS, NA, NC),
            &LEVELS,
        );
        let narrow = |v: &[f64]| v.iter().map(|x| *x as f32).collect::<Vec<f32>>();
        let case = format!("seed {seed}");
        eprintln!(
            "{case}: device against emulation, boxes {:?}, scores {:?}",
            cmp32(&got_boxes, &emu_boxes),
            cmp32(&got_scores, &emu_scores)
        );
        passes(
            "anchor_decode_f32",
            &format!("{case} boxes"),
            &cmp32(&got_boxes, &narrow(&want_boxes)),
        );
        passes(
            "anchor_decode_f32",
            &format!("{case} scores"),
            &cmp32(&got_scores, &narrow(&want_scores)),
        );
    }
    Ok(())
}

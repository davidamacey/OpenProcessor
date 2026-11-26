//! One photo alone in a region the size of its window (the one-worker profiles): it never waits on
//! its own slices, and an ask it cannot fit even alone answers `over_budget` at once.

use super::*;

/// The fake's 3 x 224 x 224 crop square (`ingest_with`).
const SQUARE: usize = 3 * 224 * 224;
/// Round 1 of `INGEST`: the detector's canvas, then the frame square, staged in this order.
const ROUND1: [usize; 2] = [3 * 640 * 640, 3 * 336 * 336];

fn rows(n: usize) -> Vec<[f32; 6]> {
    ROWS.iter().copied().cycle().take(n).collect()
}

/// A bed whose region is its window, one worker, and a slab wait long enough to tell a wait from
/// an answer given at once.
fn alone(region: usize) -> Bed {
    let mut b = bed_with(region, region, 512 * MIB as u64, 1);
    b.flow.settings.slab_wait = Duration::from_secs(2);
    b
}

#[tokio::test]
async fn a_chunk_with_no_hole_beside_the_photos_own_uncollected_call_collects_it_first() {
    // After the detector's answer the frame square's call is the photo's only open call and sits
    // between the freed canvas and the region's tail: nine crops (1.35 MB) are within the window
    // by bytes but no hole holds them. Waiting on the region would wait for the photo itself.
    let region = 2_560_000;
    let chunk = 9 * SQUARE;
    assert!(ROUND1[1] + chunk <= region, "within the window by bytes");
    assert!(chunk > ROUND1[0] && chunk > region - ROUND1[0] - ROUND1[1]);
    let b = alone(region);
    b.fake.set(|s| s.detections = rows(9));
    let started = Instant::now();
    let answer = b
        .flow
        .process(photo(&ingest_with(32, "")))
        .await
        .expect("answered, not an overload");
    assert_eq!(answer.status, "ok");
    assert_eq!(
        shape(output(&answer, "crop_embeddings").expect("crops")),
        [9, 8]
    );
    assert!(started.elapsed() < Duration::from_secs(1), "no slab wait");
    assert_eq!(
        b.fake.slab.usage().waits,
        0,
        "the photo never waited on the region"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn a_chunk_that_finds_no_hole_beside_the_staged_ones_is_sent_in_a_launch_of_its_own() {
    // Chunks of four crops: the first two fill the canvas's hole, the third is within the window
    // by bytes but fits neither the 24 KB left there nor the tail behind the frame square.
    let chunk = 4 * SQUARE;
    let region = 2_150_400;
    let held = ROUND1[1] + 3 * chunk;
    assert!(held <= region, "within the window by bytes");
    assert!(chunk > region - ROUND1[0] - ROUND1[1]);
    let b = alone(region);
    b.fake.set(|s| s.detections = rows(12));
    let started = Instant::now();
    let answer = b
        .flow
        .process(photo(&ingest_with(4, "")))
        .await
        .expect("answered, not an overload");
    assert_eq!(answer.status, "ok");
    assert_eq!(
        shape(output(&answer, "crop_embeddings").expect("crops")),
        [12, 8]
    );
    assert!(started.elapsed() < Duration::from_secs(1), "no slab wait");
    assert_eq!(b.fake.slab.usage().waits, 0);
    let launches: Vec<usize> = b
        .fake
        .events()
        .iter()
        .filter_map(|e| match e {
            Event::Launch { writes, .. } => Some(*writes),
            _ => None,
        })
        .collect();
    assert_eq!(
        launches,
        [2, 1],
        "the third chunk waits for the first two to be sent"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn round_one_larger_than_the_region_with_the_photo_alone_is_over_budget_at_once() {
    // Each input fits the region, both together (the decode writes them in one job) do not: no
    // one else holds anything, so no wait can help.
    let region = 1_536_000;
    assert!(ROUND1.iter().all(|&n| n <= region) && ROUND1.iter().sum::<usize>() > region);
    let b = alone(region);
    let started = Instant::now();
    let answer = b
        .flow
        .process(photo(INGEST))
        .await
        .expect("a permanent status, not a retryable overload");
    assert_eq!(
        (answer.status.as_str(), answer.decode_route.as_str()),
        ("over_budget", "none")
    );
    assert!(started.elapsed() < Duration::from_secs(1), "no slab wait");
    assert!(
        !b.flow
            .metrics
            .render()
            .contains("op_frame_engine_overloads_total{cause=\"slab\"}"),
        "no slab overload counted"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn the_same_ask_beside_another_holder_waits_and_is_an_overload() {
    // Someone else's 256 bytes may be given back: the photo is not alone, so it waits its bound.
    let region = 1_536_000;
    let mut b = alone(region);
    b.flow.settings.slab_wait = Duration::from_millis(100);
    let other = b
        .fake
        .slab
        .take(256, Duration::ZERO)
        .await
        .expect("a block");
    let started = Instant::now();
    let failed = b.flow.process(photo(INGEST)).await.expect_err("overload");
    assert!(
        matches!(&failed, PipelineError::Overload(o) if o.cause == "slab"),
        "{failed:?}"
    );
    assert!(
        started.elapsed() >= Duration::from_millis(100),
        "waited its bound"
    );
    b.fake.slab.give(other, 256);
    assert_released(&b).await;
}

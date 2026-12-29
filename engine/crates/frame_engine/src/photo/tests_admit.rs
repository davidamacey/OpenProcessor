//! What a photo holds of the frame budget after its decode, and how long one waits for it, on the
//! host fake.

use super::text::{RENDITIONS, text_plan};
use super::*;
use crate::admission::RUN_MARGIN;

/// The decoded frame of [`photo`]: 1000 x 750, three bytes a pixel.
pub(super) const FRAME_BYTES: u64 = 1000 * 750 * 3;

/// Bytes as the budget holds them: whole KiB, rounded up.
pub(super) fn held(bytes: u64) -> u64 {
    bytes.div_ceil(1024) * 1024
}

/// Waits (bounded) until a photo's first model call went out, so its decode is over.
async fn first_call(b: &Bed) {
    for _ in 0..400 {
        if !b.fake.calls().is_empty() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("no model call went out");
}

/// The budget bytes and worker slots a photo of `plan` holds while its first model calls run.
async fn held_in_calls(b: &Bed, plan: &str) -> (u64, u64) {
    b.fake
        .set(|s| s.call_hold = Some(Duration::from_millis(500)));
    let read = async {
        first_call(b).await;
        (b.flow.budget.bytes_in_use(), b.flow.budget.workers_in_use())
    };
    let (answer, holds) = tokio::join!(b.flow.process(photo(plan)), read);
    assert_eq!(answer.expect("answer").status, "ok");
    holds
}

#[tokio::test]
async fn after_its_decode_a_photo_holds_its_frame_and_the_scratch_its_later_crops_need() {
    // the detector's 640 columns were written on the lane; the reserve held their scratch too
    let b = bed();
    assert_eq!(held_in_calls(&b, FRAME).await, (held(FRAME_BYTES), 1));
    assert_released(&b).await;
    // the crop squares are cut in round 2: 750 rows x 224 columns x 12 bytes stay charged
    let b = bed();
    assert_eq!(
        held_in_calls(&b, INGEST).await,
        (held(FRAME_BYTES + 750 * 224 * 12), 1)
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn the_next_photo_is_admitted_while_the_first_still_waits_for_its_models() {
    // each reserves 8.01 MB (the frame and 750 x 640 x 12) of 11.5 MB: two fit only when the first
    // has given its scratch back, long before its calls end and past the 200 ms budget wait
    let b = bed_with(64 * MIB, 4 * MIB, 11 * MIB as u64, 4);
    b.fake
        .set(|s| s.call_hold = Some(Duration::from_millis(600)));
    let second = async {
        first_call(&b).await;
        b.flow.process(photo(FRAME)).await
    };
    let (one, two) = tokio::join!(b.flow.process(photo(FRAME)), second);
    assert_eq!(one.expect("first").status, "ok");
    assert_eq!(two.expect("second, not an overload").status, "ok");
    assert_released(&b).await;
}

#[tokio::test]
async fn a_photo_that_holds_the_whole_budget_keeps_it_to_its_end() {
    // the reserve (8.01 MB) is above the 4 MiB budget and the bare frame (2.25 MB) below it
    let whole = 4 * MIB as u64;
    let b = bed_with(64 * MIB, 4 * MIB, whole, 4);
    assert_eq!(held_in_calls(&b, FRAME).await, (whole, 1));
    assert_released(&b).await;
    // so it ran alone, and a refusal after its decode is still the permanent one
    let b = bed_with(64 * MIB, 4 * MIB, whole, 4);
    b.fake
        .set(|s| s.launch_fault = Some(GpuFault::OutOfMemory("cap".into())));
    let answer = b.flow.process(photo(FRAME)).await.expect("answer");
    assert_eq!(answer.status, "over_budget");
    assert_released(&b).await;
}

/// The widths `photo` still writes after the decode of its 4000 x 3000 frame.
fn later(photo: &Photo) -> Vec<u32> {
    Runs::of(&photo.plan, photo.derived.as_ref()).widths_after_decode(photo, (4000, 3000))
}

#[test]
fn the_widths_after_the_decode_are_those_the_lane_did_not_write() {
    assert_eq!(later(&photo(FRAME)), [] as [u32; 0], "round 1 alone");
    assert_eq!(later(&photo(INGEST)), [224], "the crop squares");
    let signals = FRAME.replace(r#""embed_frame"]"#, r#""embed_frame", "signals"]"#);
    assert_eq!(later(&photo(&signals)), [1024], "the signals picture");
    // the text detector's input is round 1's, the renditions are not
    assert_eq!(later(&photo(&text_plan(10, RENDITIONS))), [256, 4000]);
    // a branch that waits for the detector's classes writes its input from the held frame
    let always = r#"{"version": 1, "branches": ["detect", "faces", "face_embed"], "crops": "none", "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114}, "faces": {"detector": "scrfd", "input_size": 320, "recogniser": "arcface", "batch": 32, "score_min": 0.5, "nms": 0.4, "max_faces": 50}}"#;
    assert_eq!(later(&photo(always)), [] as [u32; 0]);
    let conditional = always.replace(
        r#""max_faces": 50}}"#,
        r#""max_faces": 50}, "if_detected": {"faces": [0]}}"#,
    );
    assert_eq!(later(&photo(&conditional)), [320], "late faces");
}

#[test]
fn a_line_reader_plan_is_charged_the_readers_input_not_the_detectors() {
    // round 1 writes one input, the reader's 32 columns; the 64 of the detector are never written
    let text = text_plan(10, "").replace(
        r#""det_limit": "max"}"#,
        r#""det_limit": "max", "line_reader": {"model": "treader", "height": 16, "width": 32, "alphabet": "_AB", "pad_char": "_"}}"#,
    );
    let plan = photo(&text).plan;
    assert_eq!(Runs::of(&plan, None).widths(&plan, (4000, 3000)), [32]);
}

#[test]
fn a_photo_with_derived_still_writes_its_thumbnails_and_its_placeholder() {
    let request = super::derived::derived_json(
        7,
        r#""crops": false, "cuts": [], "renditions": ["grid_360"]"#,
    );
    let photo = super::derived::photo_with(FRAME, &request);
    assert_eq!(later(&photo), [360, 100]);
}

/// A request of the product's 60 s with `left` of them left.
fn due_in(left: Duration) -> RequestClock {
    let gone = Duration::from_secs(60).saturating_sub(left);
    let arrived = Instant::now().checked_sub(gone).expect("a past instant");
    RequestClock::start(arrived, 60.0)
}

/// A photo whose request has `left` seconds left.
fn photo_due_in(left: f64) -> Photo {
    let clock = due_in(Duration::from_secs_f64(left));
    Photo {
        request: Arc::new(RequestState::new(clock)),
        ..photo(FRAME)
    }
}

/// The overload text of `late` while another photo holds the only worker slot.
async fn refused_behind_another(late: impl FnOnce() -> Photo) -> String {
    let b = bed_with(64 * MIB, 4 * MIB, 512 * MIB as u64, 1);
    let gate = Arc::new(AtomicBool::new(false));
    b.fake.set(|s| s.decode_gate = Some(Arc::clone(&gate)));
    let second = async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        let answer = b.flow.process(late()).await;
        gate.store(true, Ordering::SeqCst);
        answer
    };
    let (one, two) = tokio::join!(b.flow.process(photo(FRAME)), second);
    assert_eq!(one.expect("first").status, "ok");
    assert_released(&b).await;
    match two {
        Err(PipelineError::Overload(o)) if o.cause == "budget" => o.detail,
        other => panic!("not a budget overload: {other:?}"),
    }
}

#[tokio::test]
async fn the_overload_text_says_the_wait_the_photo_was_given() {
    let whole = Box::pin(refused_behind_another(|| photo_due_in(30.0))).await;
    assert!(whole.ends_with("bytes not free within 0.2 s"), "{whole}");
    // the request spares at most 50 ms: the wait ends there, not after the setting's 200 ms
    let cut = Box::pin(refused_behind_another(|| {
        photo_due_in(RUN_MARGIN.as_secs_f64() + 0.05)
    }))
    .await;
    assert!(
        cut.ends_with(
            " s (cut by the request's deadline; OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS is 0.2 s)"
        ),
        "{cut}"
    );
    assert!(!cut.contains("within 0.2 s"), "{cut}");
}

#[tokio::test]
async fn a_photo_too_late_to_wait_is_still_served_when_the_budget_is_free() {
    let b = bed();
    let answer = b.flow.process(photo_due_in(2.0)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert_released(&b).await;
}

#[tokio::test]
async fn the_host_budgets_overload_text_says_the_wait_too() {
    let host = HostDecodeBudget::new(1024, 4.0, Gauge::default());
    let wait = |left: Duration| {
        due_in(RUN_MARGIN + left).admission_wait(Duration::from_secs(4), Instant::now())
    };
    let _held = host
        .admit(1024, wait(Duration::from_secs(20)), TurnClass::Bulk)
        .await
        .expect("free");
    let Err(HostRefusal::Overload(o)) = host.admit(1, wait(Duration::ZERO), TurnClass::Bulk).await
    else {
        panic!("the budget is taken");
    };
    assert_eq!(
        o.detail,
        "1 bytes of host decode memory not free within 0 s (cut by the request's deadline; \
         OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS is 4 s)"
    );
}

//! The branch `signals` through the photo flow on the host fake: the sums are asked of the device
//! once, for the picture at the long edge R5 measures, answered by name and shape, and a signal
//! that cannot be made fails its branch only. The pixels and the kernels are owed to the GPU hold
//! (`tests/gpu/test_gpu_signals.py`).

use super::*;
use crate::wire::branch_status::IMAGE_FAILED;

const SIGNALS: &str = r#"{"version": 1, "branches": ["signals"], "crops": "none"}"#;
const DETECT_AND_SIGNALS: &str = r#"{"version": 1, "branches": ["detect", "signals"], "crops": "none", "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114}}"#;

fn int64(t: Option<&Tensor>) -> (Vec<i64>, Vec<i64>) {
    match t {
        Some(Tensor::Int64 { shape, data }) => (shape.clone(), data.clone()),
        other => panic!("not an INT64 tensor: {other:?}"),
    }
}

fn pictures(b: &Bed) -> Vec<((u32, u32), bool)> {
    b.fake.pictures.lock().expect("pictures").clone()
}

#[tokio::test]
async fn a_frame_within_the_long_edge_is_measured_as_it_is_and_answered_as_one_row_of_five() {
    let b = bed();
    let answer = b.flow.process(photo(SIGNALS)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches.get("signals"), Some(&BranchState::Ok));
    let (shape, sums) = int64(output(&answer, "quality_sums"));
    assert_eq!(shape, [1, 5]);
    assert_eq!(sums, [750_000, 7, 49, 1, 2]);
    assert_eq!(pictures(&b), [((1000, 750), false)]);
}

#[tokio::test]
async fn the_colour_counts_follow_the_sums_as_a_whole_row_and_a_centre_row_of_twelve() {
    let b = bed();
    let answer = b.flow.process(photo(SIGNALS)).await.expect("answer");
    let (shape, counts) = int64(output(&answer, "colour_counts"));
    assert_eq!(shape, [2, 12]);
    assert_eq!(counts[..12].iter().sum::<i64>(), 750_000);
    // the centre box of a 1000 x 750 picture: x 200..800, y 150..600
    assert_eq!(counts[12..].iter().sum::<i64>(), 600 * 450);
    let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        &names[names.len() - 3..],
        ["quality_sums", "colour_counts", "sharpness_grid"]
    );
}

#[tokio::test]
async fn the_sharpness_grid_covers_the_measured_picture_in_32_columns() {
    let b = bed();
    let answer = b.flow.process(photo(SIGNALS)).await.expect("answer");
    let (shape, cells) = int64(output(&answer, "sharpness_grid"));
    assert_eq!(shape, [24, 32, 3]);
    let pixels: i64 = cells.chunks(3).map(|c| c[0]).sum();
    assert_eq!(pixels, 750_000);
    let b = bed();
    let answer = b
        .flow
        .process(photo_of(jpeg(4000, 3000, 1), SIGNALS))
        .await
        .expect("answer");
    let (shape, cells) = int64(output(&answer, "sharpness_grid"));
    assert_eq!(shape, [24, 32, 3]);
    assert_eq!(&cells[..3], [32 * 32, 7, 49]);
}

#[tokio::test]
async fn a_failed_signals_branch_answers_no_colours_either() {
    let b = bed();
    b.fake
        .set(|s| s.signals_fault = Some(GpuFault::Failed("exposure kernel".into())));
    let answer = b.flow.process(photo(SIGNALS)).await.expect("answer");
    assert!(output(&answer, "colour_counts").is_none());
    assert!(output(&answer, "sharpness_grid").is_none());
}

#[tokio::test]
async fn a_larger_frame_is_measured_resampled_to_1024() {
    let b = bed();
    let answer = b
        .flow
        .process(photo_of(jpeg(4000, 3000, 1), SIGNALS))
        .await
        .expect("answer");
    assert_eq!(answer.branches.get("signals"), Some(&BranchState::Ok));
    assert_eq!(pictures(&b), [((1024, 768), true)]);
    let (_, sums) = int64(output(&answer, "quality_sums"));
    assert_eq!(sums[0], 1024 * 768);
}

#[tokio::test]
async fn the_sums_ride_beside_the_detector_without_changing_its_answer() {
    let b = bed();
    let answer = b
        .flow
        .process(photo(DETECT_AND_SIGNALS))
        .await
        .expect("answer");
    assert_eq!(answer.branches.get("detect"), Some(&BranchState::Ok));
    assert_eq!(answer.branches.get("signals"), Some(&BranchState::Ok));
    assert!(output(&answer, "det_boxes").is_some());
    assert!(output(&answer, "quality_sums").is_some());
    let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
    let (detect, quality) = (
        names.iter().position(|n| *n == "det_boxes"),
        names.iter().position(|n| *n == "quality_sums"),
    );
    assert!(detect < quality, "the plan's order: {names:?}");
}

fn stage_seconds(b: &Bed, stage: &str) -> f64 {
    let series = format!("op_frame_engine_stage_seconds_total{{stage=\"{stage}\"}} ");
    b.flow
        .metrics
        .render()
        .lines()
        .find_map(|line| line.strip_prefix(series.as_str()))
        .expect("the stage was recorded")
        .parse()
        .expect("a number")
}

#[tokio::test]
async fn the_sums_are_asked_before_the_detector_answers_and_its_wait_is_not_their_time() {
    let b = bed();
    b.fake
        .set(|s| s.call_hold = Some(Duration::from_millis(500)));
    let (answer, asked_meanwhile) =
        tokio::join!(b.flow.process(photo(DETECT_AND_SIGNALS)), async {
            tokio::time::sleep(Duration::from_millis(250)).await;
            pictures(&b)
        });
    assert_eq!(asked_meanwhile, [((1000, 750), false)]);
    let answer = answer.expect("answer");
    assert!(output(&answer, "quality_sums").is_some());
    assert!(output(&answer, "det_boxes").is_some());
    let signals = stage_seconds(&b, "signals");
    assert!(signals < 0.25, "the detector's wait was charged: {signals}");
    assert_released(&b).await;
}

#[tokio::test]
async fn a_plan_without_signals_asks_for_no_picture_and_answers_no_sums() {
    let b = bed();
    let answer = b.flow.process(photo(INGEST)).await.expect("answer");
    assert!(output(&answer, "quality_sums").is_none());
    assert!(!answer.branches.contains_key("signals"));
    assert_eq!(pictures(&b), []);
}

#[tokio::test]
async fn a_signal_that_cannot_be_made_fails_its_branch_and_nothing_else() {
    let b = bed();
    b.fake
        .set(|s| s.signals_fault = Some(GpuFault::Failed("exposure kernel".into())));
    let answer = b
        .flow
        .process(photo(DETECT_AND_SIGNALS))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches.get("detect"), Some(&BranchState::Ok));
    assert_eq!(
        answer.branches.get("signals"),
        Some(&BranchState::Error(IMAGE_FAILED))
    );
    assert!(output(&answer, "det_boxes").is_some());
    assert!(output(&answer, "quality_sums").is_none());
}

#[tokio::test]
async fn memory_and_a_lost_context_fail_the_photo_as_in_every_other_job() {
    let b = bed();
    b.fake
        .set(|s| s.signals_fault = Some(GpuFault::OutOfMemory("cap".into())));
    let answer = b.flow.process(photo(SIGNALS)).await.expect("answer");
    assert_eq!(answer.status, "gpu_memory");
    let b = bed();
    b.fake
        .set(|s| s.signals_fault = Some(GpuFault::ContextLost("700".into())));
    assert!(matches!(
        b.flow.process(photo(SIGNALS)).await,
        Err(PipelineError::ContextLost(_))
    ));
}

#[test]
fn the_pictures_width_joins_the_scratch_only_when_a_resample_makes_it() {
    let plan = parse_plan(SIGNALS.as_bytes(), false, false).expect("plan");
    let runs = Runs::of(&plan, None);
    assert_eq!(runs.widths(&plan, (4000, 3000)), [1024]);
    assert_eq!(runs.widths(&plan, (1024, 750)), Vec::<u32>::new());
    let other = parse_plan(FRAME.as_bytes(), false, false).expect("plan");
    assert_eq!(
        Runs::of(&other, None).widths(&other, (4000, 3000)),
        [640, 336],
        "a plan without signals reserves the same scratch as before"
    );
}

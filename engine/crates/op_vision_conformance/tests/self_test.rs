//! The whole kit against a healthy fake: nothing fails, and only the tensor layer, which the fake
//! does not have, is left unserved.

mod common;

#[tokio::test(flavor = "multi_thread")]
async fn the_kit_passes_on_the_fake() {
    let report = common::kit(common::config()).await;
    assert!(report.failed().is_empty(), "\n{}", report.table());
    assert_eq!(report.not_served(), ["L1"], "\n{}", report.table());
    assert_eq!(report.results.len(), 42);
}

/// The other half of the box limit: a box is answered and MK4 and MK5 look at its mask.
#[tokio::test(flavor = "multi_thread")]
async fn the_kit_passes_on_the_fake_that_takes_boxes() {
    let mut config = common::config();
    config.limits.max_prompt_boxes = 1;
    let report = common::kit(config).await;
    assert!(report.failed().is_empty(), "\n{}", report.table());
    assert_eq!(report.not_served(), ["L1"], "\n{}", report.table());
}

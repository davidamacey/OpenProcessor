//! The whole kit against a healthy fake: nothing fails, and only the tensor layer, which the fake
//! does not have, is left unserved.

mod common;

#[tokio::test(flavor = "multi_thread")]
async fn the_kit_passes_on_the_fake() {
    let report = common::kit(common::config()).await;
    assert!(report.failed().is_empty(), "\n{}", report.table());
    assert_eq!(report.not_served(), ["L1"], "\n{}", report.table());
    assert_eq!(report.results.len(), 35);
}

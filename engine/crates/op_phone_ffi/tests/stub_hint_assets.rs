//! The reader's list and the own-copy lookup through the interface a shell calls.

#![expect(
    clippy::unwrap_used,
    reason = "the helper panics on a broken fixture; clippy.toml allows unwrap only inside #[test] functions"
)]

use std::sync::Arc;

use op_phone_ffi::{Core, ListSummary, LocalResource, ResourceKind, StubScenario};
use tempfile::TempDir;

fn open(dir: &TempDir) -> Arc<Core> {
    Core::open_stub(
        dir.path().join("data").to_string_lossy().into_owned(),
        dir.path().join("caches").to_string_lossy().into_owned(),
        "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f".into(),
        StubScenario::Full,
    )
    .unwrap()
}

#[test]
fn a_new_asset_is_not_listed_before_it_is_on_the_server_and_the_lookup_finds_none() {
    let dir = TempDir::new().unwrap();
    let backup = open(&dir).backup();
    let summary: ListSummary = backup
        .list(vec![LocalResource {
            local_ref: "asset-1".into(),
            kind: ResourceKind::Photo,
            modified_ms: 1,
            size: Some(10),
            created_ms: 100,
            original_name: None,
        }])
        .unwrap();
    assert_eq!(summary.added, 1);
    assert!(backup.uploaded_assets(None, 50).unwrap().items.is_empty());
    assert_eq!(backup.local_ref_for_image("nope".into()).unwrap(), None);
    assert_eq!(
        backup
            .mark_hinted(vec!["asset-1".into(), "other".into()], 5)
            .unwrap(),
        1
    );
}

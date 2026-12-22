//! The library's answers to what the store holds now: each helper names the file that was sent as the row
//! stands, so a test that is not about a file edited meanwhile gives only the answer.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use op_phone_core::planner;
use op_phone_core::store::assets::{self, AssetKey, AssetRow};
use op_phone_core::store::{Store, StoreError};
use op_phone_core::wire::{CheckItem, CheckResult, VerifyItem, VerifyOutcome};

fn row_of(store: &Store, item_ref: &str) -> AssetRow {
    let key = planner::parse_item_ref(item_ref).unwrap();
    assets::get(store.conn(), &key).unwrap().unwrap()
}

pub fn apply_check(store: &mut Store, results: &[CheckResult]) -> Result<(), StoreError> {
    let sent: Vec<CheckItem> = results
        .iter()
        .map(|result| CheckItem {
            item_ref: result.item_ref.clone(),
            image_id: row_of(store, &result.item_ref).image_id.unwrap(),
        })
        .collect();
    planner::apply_check(store, &sent, results)
}

pub fn apply_verify(store: &mut Store, results: &[VerifyOutcome]) -> Result<(), StoreError> {
    let sent: Vec<VerifyItem> = results
        .iter()
        .map(|result| {
            let row = row_of(store, &result.item_ref);
            VerifyItem {
                item_ref: result.item_ref.clone(),
                image_id: row.image_id.unwrap(),
                sha256: row.sha256.unwrap(),
            }
        })
        .collect();
    planner::apply_verify(store, &sent, results)
}

pub fn record_uploaded(
    store: &mut Store,
    key: &AssetKey,
    server_image_id: &str,
) -> Result<bool, StoreError> {
    let sha256 = assets::get(store.conn(), key)
        .unwrap()
        .unwrap()
        .sha256
        .unwrap();
    planner::record_uploaded(store, key, &sha256, server_image_id)
}

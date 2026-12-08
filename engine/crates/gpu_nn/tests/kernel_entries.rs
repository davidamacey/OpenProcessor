//! The host's entry points against the manifest and the tolerance file: a kernel the host looks up
//! is one the manifest lists and the tolerance file has a row for.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a malformed manifest must fail the test"
)]

use gpu_nn::kernels::NnKernels;
use toml_edit::{DocumentMut, Item};

fn entry_points_of(area: &str) -> Vec<String> {
    let manifest: DocumentMut = include_str!("../../../kernels/manifest.toml")
        .parse()
        .unwrap();
    let table = manifest["area"]
        .as_array_of_tables()
        .unwrap()
        .iter()
        .find(|table| table.get("name").and_then(Item::as_str) == Some(area))
        .unwrap();
    table["entry_points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn every_host_entry_point_is_listed_in_the_manifest_and_has_a_tolerance_row() {
    let tolerances: DocumentMut = include_str!("../../../kernels/tolerances.toml")
        .parse()
        .unwrap();
    for (area, name) in [(NnKernels::Copy, "ncopy")] {
        let listed = entry_points_of(name);
        for entry in area.host_entry_points() {
            assert!(
                listed.iter().any(|l| l == entry),
                "{entry} is not in the manifest"
            );
            assert!(
                tolerances["kernels"].get(entry).is_some(),
                "{entry} has no tolerance row"
            );
        }
    }
}

//! The host's entry points against the manifest and the tolerance file: for every area the entries
//! the host looks up are exactly the manifest's, and each has a tolerance row.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a malformed manifest must fail the test"
)]

use std::collections::BTreeSet;

use cudakit::KernelArea;
use gpu_nn::kernels::NnKernels;
use toml_edit::{DocumentMut, Item};

fn entry_points_of(area: &str) -> BTreeSet<String> {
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
fn every_area_the_manifest_lists_has_a_host_enum_variant_and_the_reverse() {
    let manifest: DocumentMut = include_str!("../../../kernels/manifest.toml")
        .parse()
        .unwrap();
    let listed: BTreeSet<String> = manifest["area"]
        .as_array_of_tables()
        .unwrap()
        .iter()
        .map(|table| table["name"].as_str().unwrap().to_owned())
        .collect();
    let known: BTreeSet<String> = NnKernels::ALL
        .iter()
        .map(|area| area.name().to_owned())
        .collect();
    assert_eq!(listed, known);
}

#[test]
fn the_host_looks_up_exactly_the_entry_points_of_the_manifest_and_each_has_a_tolerance_row() {
    let tolerances: DocumentMut = include_str!("../../../kernels/tolerances.toml")
        .parse()
        .unwrap();
    for area in NnKernels::ALL {
        let host: BTreeSet<String> = area
            .host_entry_points()
            .iter()
            .map(|entry| (*entry).to_owned())
            .collect();
        assert_eq!(
            host,
            entry_points_of(area.name()),
            "{}: the launcher and the manifest list different kernels",
            area.name()
        );
        for entry in &host {
            assert!(
                tolerances["kernels"].get(entry).is_some(),
                "{entry} has no tolerance row"
            );
        }
    }
}

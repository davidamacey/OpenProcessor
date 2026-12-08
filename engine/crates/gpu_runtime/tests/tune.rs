//! The cuBLASLt tune file: written once per card and library version, never trusted for another.

use cudakit::{Math, Matmul, MatmulAlgo, Operands};
use gpu_runtime::tune::{self, TuneEntry, TuneError, TuneKey, TuneLoad};

fn key(version: usize) -> TuneKey {
    TuneKey {
        cublaslt_version: version,
        device_name: "Test Card".to_owned(),
        compute_capability: (8, 6),
    }
}

fn entry(m: usize, id: u64) -> TuneEntry {
    TuneEntry {
        matmul: Matmul::linear(m, 64, 128, Operands::F32(Math::Fp32)),
        algo: MatmulAlgo([id, 2, 3, 4, 5, 6, 7, 8]),
    }
}

#[test]
fn what_was_written_is_read_back_for_the_same_card_and_version() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tune.json");
    assert_eq!(tune::read(&path, &key(130_010)).unwrap(), TuneLoad::Absent);
    tune::write(&path, &key(130_010), &[entry(8, 1), entry(1, 2)]).unwrap();
    let TuneLoad::Entries(read) = tune::read(&path, &key(130_010)).unwrap() else {
        panic!("the file was written for this key");
    };
    assert_eq!(read.len(), 2);
    assert!(read.contains(&entry(8, 1)) && read.contains(&entry(1, 2)));
}

#[test]
fn another_library_version_or_card_is_stale_and_not_trusted() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tune.json");
    tune::write(&path, &key(130_010), &[entry(8, 1)]).unwrap();
    assert!(matches!(
        tune::read(&path, &key(130_020)).unwrap(),
        TuneLoad::Stale(_)
    ));
    let mut other = key(130_010);
    other.compute_capability = (12, 0);
    assert!(matches!(
        tune::read(&path, &other).unwrap(),
        TuneLoad::Stale(_)
    ));
    other = key(130_010);
    other.device_name = "Another Card".to_owned();
    assert!(matches!(
        tune::read(&path, &other).unwrap(),
        TuneLoad::Stale(_)
    ));
}

#[test]
fn the_same_choices_give_the_same_bytes_whatever_their_order() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a.json"), dir.path().join("b.json"));
    tune::write(&a, &key(1), &[entry(8, 1), entry(1, 2), entry(4, 3)]).unwrap();
    tune::write(&b, &key(1), &[entry(4, 3), entry(8, 1), entry(1, 2)]).unwrap();
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
}

#[test]
fn a_damaged_file_is_an_error_not_a_silent_retune() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tune.json");
    std::fs::write(&path, "{ not json").unwrap();
    assert!(matches!(
        tune::read(&path, &key(1)),
        Err(TuneError::Parse { .. })
    ));
}

#[test]
fn a_write_replaces_the_file_whole_and_leaves_no_temporary_behind() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tune.json");
    tune::write(&path, &key(1), &[entry(8, 1)]).unwrap();
    tune::write(&path, &key(1), &[entry(8, 9)]).unwrap();
    let TuneLoad::Entries(read) = tune::read(&path, &key(1)).unwrap() else {
        panic!("written for this key");
    };
    assert_eq!(read, vec![entry(8, 9)]);
    let files: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
    assert_eq!(files.len(), 1, "only the tune file remains");
    assert!(matches!(
        tune::write(&dir.path().join("missing").join("t.json"), &key(1), &[]),
        Err(TuneError::Io { .. })
    ));
}

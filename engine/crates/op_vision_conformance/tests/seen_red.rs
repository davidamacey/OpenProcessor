//! Every check is seen red: the fake with one planted defect fails exactly the checks that defect
//! must break.

mod common;

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use op_vision_conformance::Report;
use op_vision_fake::Defect;

/// The runs of the kit at once. A run mostly waits out the calls it holds, so they share the cores;
/// more of them would let a busy host pass the deadlines the timing checks measure.
const AT_ONCE: usize = 4;

/// Each defect and the checks that must fail.
const EXPECTED: [(Defect, &[&str]); 44] = [
    (Defect::BoxAboveOne, &["G1"]),
    (Defect::FacePointOutOfRange, &["G2"]),
    (Defect::OrientedBoundsWrong, &["G2"]),
    (Defect::UnknownClassName, &["N1"]),
    (Defect::ShortVector, &["S1", "S2"]),
    (Defect::NoRetryHint, &["E1", "Q1"]),
    (Defect::ReasonOnWrongCode, &["E1"]),
    (Defect::ReferenceNotEchoed, &["R1"]),
    (Defect::NoSecretAccepted, &["I1"]),
    (Defect::ClassRankIgnored, &["I2"]),
    (Defect::UnknownModelAccepted, &["E2", "MK6"]),
    (Defect::CorruptAccepted, &["E3"]),
    (Defect::BoundNotEnforced, &["B1"]),
    (Defect::NegativeTimeAccepted, &["B1"]),
    // The unmapped status carries no `ErrorInfo` and its code is not one a library answers with.
    (Defect::DecodeLimitOutOfRange, &["E1", "E4"]),
    (Defect::DeadlineNotKept, &["D1"]),
    (Defect::AnalyzeDiffers, &["A2"]),
    (Defect::OutcomeMissing, &["A1"]),
    (Defect::ConditionIgnored, &["A3"]),
    (Defect::AnswerChanges, &["A2", "R2", "S2"]),
    (Defect::EmptyForUnserved, &["C2"]),
    (Defect::RegionMissing, &["X1"]),
    (Defect::BatchOrderReversed, &["T1"]),
    (Defect::SizeClaimIgnored, &["K1"]),
    (Defect::MountPrefixAccepted, &["K2"]),
    (Defect::LargeChunkAccepted, &["V2"]),
    // The frame that is sent out of turn is also a frame answered twice.
    (Defect::FrameBeforeChecksum, &["M1", "M2", "M3", "V2"]),
    (Defect::FrameAfterDone, &["M1", "M2", "M3", "V1"]),
    (Defect::ClipCapIgnored, &["V3"]),
    (Defect::SlotKeptOnCancel, &["V4"]),
    (Defect::StreamDeadlineNotKept, &["V5"]),
    (Defect::ClipPlatesDropped, &["P1"]),
    (Defect::PlateInVehicleCoordinates, &["P2"]),
    (Defect::EndOffsetIgnored, &["M1"]),
    (Defect::GridFromZero, &["M1"]),
    (Defect::EveryZeroIsDefault, &["M2"]),
    (Defect::NextOffsetMissing, &["M3"]),
    (Defect::MaskInRowOrder, &["MK4"]),
    (Defect::MaskFirstRunSet, &["MK4"]),
    (Defect::MaskOfCodedSize, &["MK1"]),
    (Defect::ExcludeIgnored, &["MK2"]),
    (Defect::PromptKindsMixed, &["MK3"]),
    (Defect::BoxAnsweredAtZero, &["MK5"]),
    (Defect::ModelNamesNotListed, &["MK6"]),
];

/// The checks the fake cannot be made to fail, and why.
const NEVER_RED: [(&str, &str); 2] = [
    (
        "C1",
        "a defect of the capabilities would hide what every other check reads",
    ),
    ("L1", "the fake has no tensor layer"),
];

/// The count of the checks does not see a defect that no row plants.
#[test]
fn every_defect_has_a_row() {
    let without: Vec<Defect> = Defect::ALL
        .iter()
        .copied()
        .filter(|defect| !EXPECTED.iter().any(|(row, _)| row == defect))
        .collect();
    assert!(without.is_empty(), "no row in EXPECTED: {without:?}");
}

/// The kit against the fake with `defect`, on a runtime of its own so that the fake of one run ends
/// with it. The checks are not `Send`, so a run stays on its thread.
#[expect(
    clippy::unwrap_used,
    reason = "a helper outside #[test] functions is test code too"
)]
fn planted(defect: Defect) -> Report {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let mut config = common::config();
    config.defect = Some(defect);
    runtime.block_on(common::kit(config))
}

#[test]
fn each_defect_breaks_its_checks_and_no_other() {
    let next = AtomicUsize::new(0);
    let wrong = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..AT_ONCE {
            scope.spawn(|| {
                while let Some(&(defect, checks)) =
                    EXPECTED.get(next.fetch_add(1, Ordering::Relaxed))
                {
                    let report = planted(defect);
                    let failed: BTreeSet<&str> = report.failed().into_iter().collect();
                    if failed != checks.iter().copied().collect() {
                        wrong.lock().unwrap().push(format!(
                            "{defect:?}: expected {checks:?}\n{}",
                            report.table()
                        ));
                    }
                }
            });
        }
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[tokio::test(flavor = "multi_thread")]
async fn every_check_has_a_defect_or_a_reason_not_to() {
    let report = common::kit(common::config()).await;
    let covered: BTreeSet<&str> = EXPECTED
        .iter()
        .flat_map(|(_, checks)| checks.iter().copied())
        .chain(NEVER_RED.iter().map(|(id, _)| *id))
        .collect();
    let every: BTreeSet<&str> = report.results.iter().map(|result| result.id).collect();
    assert_eq!(covered, every);
}

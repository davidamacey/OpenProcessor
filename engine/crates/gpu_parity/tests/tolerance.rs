//! The tolerance file: its rules (a kernel without a row fails, loosening needs a reason), the check
//! against an agreement, the worst-ratio measure and the margin helpers.

use gpu_parity::{
    Agreement, PLANTED_MARGIN, ParityError, Scale, Tolerance, ToleranceFile, compare_f16,
    limit_from_figures,
};
use half::f16;

const CLASSES: &str = r"
[classes.exact]
max_ulp = 0

[classes.accumulation_order]
max_scaled_excess = 1e-4
max_rel_l2 = 1e-4
max_differing_fraction = 0.04

[classes.probability]
max_abs = 1e-4
";

fn parse(kernels: &str) -> Result<ToleranceFile, ParityError> {
    ToleranceFile::parse(&format!("{CLASSES}\n{kernels}"))
}

fn agreement() -> Agreement {
    Agreement {
        n: 100,
        max_ulp: Some(2),
        max_scaled_excess: Some(2e-4),
        differing: 1,
        rel_l2: 5e-5,
        max_abs: 3e-5,
    }
}

#[test]
fn a_kernel_with_no_row_has_no_tolerance() {
    let file = parse("[kernels.known]\nclass = \"exact\"\n").unwrap();
    assert!(file.tolerance_for("known").is_ok());
    assert!(matches!(
        file.tolerance_for("unlisted"),
        Err(ParityError::UnknownKernel(name)) if name == "unlisted"
    ));
}

#[test]
fn a_kernel_inherits_its_class_and_may_tighten_it() {
    let file = parse(
        "[kernels.a]\nclass = \"accumulation_order\"\n\
         [kernels.b]\nclass = \"accumulation_order\"\nmax_rel_l2 = 5e-5\n",
    )
    .unwrap();
    assert_eq!(
        file.tolerance_for("a").unwrap(),
        *file.class("accumulation_order").unwrap()
    );
    let b = file.tolerance_for("b").unwrap();
    assert_eq!(b.max_rel_l2, Some(5e-5));
    assert_eq!(b.max_scaled_excess, Some(1e-4));
}

#[test]
fn loosening_a_class_without_a_reason_is_refused() {
    let err = parse("[kernels.loose]\nclass = \"probability\"\nmax_abs = 1e-3\n").unwrap_err();
    assert!(matches!(err, ParityError::LooseWithoutReason(name) if name == "loose"));
    // A blank reason is no reason.
    let err = parse("[kernels.loose]\nclass = \"probability\"\nmax_abs = 1e-3\nreason = \"  \"\n")
        .unwrap_err();
    assert!(matches!(err, ParityError::LooseWithoutReason(_)));
}

#[test]
fn loosening_with_a_reason_takes_effect() {
    let file = parse(
        "[kernels.loose]\nclass = \"probability\"\nmax_abs = 1e-3\nreason = \"softmax over 512 keys\"\n",
    )
    .unwrap();
    assert_eq!(file.tolerance_for("loose").unwrap().max_abs, Some(1e-3));
}

#[test]
fn a_ulp_limit_looser_than_the_class_needs_a_reason_too() {
    let err = parse("[kernels.k]\nclass = \"exact\"\nmax_ulp = 1\n").unwrap_err();
    assert!(matches!(err, ParityError::LooseWithoutReason(_)));
}

#[test]
fn bad_files_are_refused() {
    assert!(matches!(
        parse("[kernels.k]\nclass = \"nope\"\n"),
        Err(ParityError::UnknownClass(c)) if c == "nope"
    ));
    assert!(matches!(
        parse("[kernels.k]\nclass = \"exact\"\nmax_rell2 = 1.0\n"),
        Err(ParityError::Toml(_))
    ));
    assert!(matches!(
        ToleranceFile::parse("[kernels.k]\nclass = \"exact\"\n"),
        Err(ParityError::Toml(_))
    ));
}

#[test]
fn a_limit_that_is_negative_or_not_a_number_is_refused() {
    for bad in ["-1.0", "nan", "inf"] {
        let class = format!("[classes.c]\nmax_abs = {bad}\n");
        assert!(
            matches!(
                ToleranceFile::parse(&class),
                Err(ParityError::BadLimit {
                    field: "max_abs",
                    ..
                })
            ),
            "class limit {bad}"
        );
        let kernel = format!("[kernels.k]\nclass = \"probability\"\nmax_rel_l2 = {bad}\n");
        assert!(
            matches!(parse(&kernel), Err(ParityError::BadLimit { .. })),
            "kernel limit {bad}"
        );
    }
}

#[test]
fn kernel_names_come_back_sorted() {
    let file = parse("[kernels.zz]\nclass = \"exact\"\n[kernels.aa]\nclass = \"exact\"\n").unwrap();
    assert_eq!(file.kernel_names().collect::<Vec<_>>(), ["aa", "zz"]);
}

#[test]
fn check_names_every_limit_that_failed() {
    let tolerance = Tolerance {
        max_ulp: Some(1),
        max_scaled_excess: Some(1e-4),
        max_differing_fraction: Some(0.04),
        max_rel_l2: Some(1e-4),
        max_abs: Some(1e-5),
    };
    let verdict = tolerance.check(&agreement());
    assert_eq!(verdict.failures.len(), 3, "{:?}", verdict.failures);
    assert!(verdict.failures[0].starts_with("max_ulp: 2 > 1"));
    assert!(
        verdict
            .failures
            .iter()
            .any(|f| f.starts_with("max_scaled_excess"))
    );
    assert!(verdict.failures.iter().any(|f| f.starts_with("max_abs")));
}

#[test]
fn a_limit_that_cannot_be_judged_fails() {
    let ulp = Tolerance {
        max_ulp: Some(1),
        ..Tolerance::default()
    };
    let fp32 = Agreement {
        max_ulp: None,
        max_scaled_excess: None,
        ..agreement()
    };
    assert!(!ulp.check(&fp32).is_ok());
    let scaled = Tolerance {
        max_scaled_excess: Some(1.0),
        ..Tolerance::default()
    };
    assert!(!scaled.check(&fp32).is_ok());
    assert!(ulp.worst_ratio(&fp32).is_infinite());
    assert!(scaled.worst_ratio(&fp32).is_infinite());
}

#[test]
fn a_nan_measurement_fails_every_limit() {
    let nan = Agreement {
        rel_l2: f64::NAN,
        ..agreement()
    };
    let tolerance = Tolerance {
        max_rel_l2: Some(1.0),
        ..Tolerance::default()
    };
    assert!(!tolerance.check(&nan).is_ok());
    assert!(tolerance.worst_ratio(&nan).is_infinite());
}

#[test]
fn worst_ratio_is_the_largest_measured_over_limit() {
    let tolerance = Tolerance {
        max_ulp: Some(4),
        max_scaled_excess: Some(1e-3),
        max_differing_fraction: Some(0.1),
        max_rel_l2: Some(1e-5),
        max_abs: None,
    };
    // ulp 2/4 = 0.5, scaled 2e-4/1e-3 = 0.2, differing 0.01/0.1 = 0.1, rel_l2 5e-5/1e-5 = 5.
    assert!((tolerance.worst_ratio(&agreement()) - 5.0).abs() < 1e-9);
    assert!(Tolerance::default().worst_ratio(&agreement()).abs() < f64::EPSILON);
}

#[test]
fn a_zero_limit_is_infinitely_crossed_by_any_error() {
    let exact = Tolerance {
        max_ulp: Some(0),
        ..Tolerance::default()
    };
    let one_off = Agreement {
        max_ulp: Some(1),
        ..agreement()
    };
    assert!(exact.worst_ratio(&one_off).is_infinite());
    let equal = Agreement {
        max_ulp: Some(0),
        ..agreement()
    };
    assert!(exact.worst_ratio(&equal).abs() < f64::EPSILON);
}

#[test]
fn a_planted_defect_must_miss_by_the_margin() {
    let tolerance = Tolerance {
        max_rel_l2: Some(1e-5),
        ..Tolerance::default()
    };
    let ratio = tolerance
        .check_planted(&agreement(), "x", PLANTED_MARGIN)
        .unwrap();
    assert!((ratio - 5.0).abs() < 1e-9);
    // 1.5 times the limit fails the check but is not twice it: the limit is too loose to trust.
    let weak = Agreement {
        rel_l2: 1.5e-5,
        ..agreement()
    };
    let err = tolerance
        .check_planted(&weak, "weak defect", PLANTED_MARGIN)
        .unwrap_err();
    assert!(matches!(err, ParityError::DefectNotCaught { ref what, .. } if what == "weak defect"));
}

#[test]
fn a_defect_that_passes_the_tolerance_is_not_caught() {
    let tolerance = Tolerance {
        max_abs: Some(1.0),
        ..Tolerance::default()
    };
    assert!(
        tolerance
            .check_planted(&agreement(), "invisible", PLANTED_MARGIN)
            .is_err()
    );
}

#[test]
fn a_limit_is_twice_the_largest_of_three_figures() {
    assert!((limit_from_figures(1e-5, 3e-5, 2e-5).unwrap() - 6e-5).abs() < 1e-18);
    assert!((limit_from_figures(4.0, 1.0, 2.0).unwrap() - 8.0).abs() < f64::EPSILON);
    assert!(limit_from_figures(0.0, 0.0, 0.0).unwrap().abs() < f64::EPSILON);
}

#[test]
fn a_bad_figure_cannot_loosen_a_limit() {
    for bad in [f64::NAN, -1.0] {
        assert!(matches!(
            limit_from_figures(1.0, bad, 1.0),
            Err(ParityError::BadFigure(_))
        ));
    }
}

#[test]
fn compare_then_check_end_to_end() {
    let want = [f16::from_f32(1.0); 4];
    let mut got = want;
    got[2] = f16::from_bits(want[2].to_bits() + 1);
    let exact = Tolerance {
        max_ulp: Some(0),
        ..Tolerance::default()
    };
    let measured = compare_f16(&got, &want, Scale::Plain).unwrap();
    assert!(!exact.check(&measured).is_ok());
    let within = Tolerance {
        max_ulp: Some(1),
        ..Tolerance::default()
    };
    assert!(within.check(&measured).is_ok());
}

//! The text reading rows of the evidence: how far the served precision's lines agree with FP32's on one set of
//! photos, per network, weights, executor, card class and card. Agreement is not accuracy. Every floor a row is held
//! to is a field of the row, and the field must be the bar stated here (`scripts/codegen/_precision_rows.py` states
//! the same ones): a row cannot loosen its own bar. A card's rows are a set: all four sets, and two bars over them.

use std::collections::{BTreeMap, HashSet};

use serde::Deserialize;

use super::{Dataset, Network, TOLERANCE, check_identity};

/// The sets of one text reading measurement. Only the large photos carry the floors on identical text, because they
/// have no true text to be judged against.
const SETS: [&str; 4] = ["cocotext400", "textocr400", "coco200", "large"];
const LARGE: &str = "large";
/// FP32 lines also found at the served precision: on each set alone, and pooled over the sets.
const LINES_FOUND_FLOOR: f64 = 0.985;
const LINES_FOUND_POOLED_FLOOR: f64 = 0.99;
/// Found lines with identical text on the large photos: all lines, and lines both readings are sure of.
const IDENTICAL_FLOOR: f64 = 0.90;
const SURE_IDENTICAL_FLOOR: f64 = 0.95;
/// Lines per 100 photos on which FP32 finds none, pooled over the sets.
const FALSE_LINES_CEILING: f64 = 1.0;
/// Images whose FP16 pass was not finite.
const NON_FINITE_CEILING: u32 = 0;

/// One text reading row. A share is `None` (JSON `null`) where there is nothing to take it of, and a floor on
/// identical text is `None` outside the large photos; `deserialize_with` keeps such a field required.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Agreement {
    /// The network's role.
    pub network: Network,
    /// The model's repository name.
    pub model: String,
    /// `source.sha256` of the model's `model.json`.
    pub weights_sha256: String,
    /// `rust` or `tensorrt`.
    pub executor: String,
    /// The served precision measured (`fp16`).
    pub precision: String,
    /// The card class (`sm86`).
    pub card_class: String,
    /// The card it was measured on.
    pub card: String,
    /// The set, one of `cocotext400`, `textocr400`, `coco200`, `large`.
    pub dataset: Dataset,
    /// Lines FP32 reads.
    pub fp32_lines: u32,
    /// Of those, the lines the served precision finds.
    pub lines_found: u32,
    /// `lines_found` over `fp32_lines`.
    #[serde(deserialize_with = "Option::deserialize")]
    pub lines_found_share: Option<f64>,
    /// The floor of that share on this set.
    pub lines_found_floor: f64,
    /// The floor of that share pooled over the sets.
    pub lines_found_pooled_floor: f64,
    /// Found lines with identical text.
    pub identical_lines: u32,
    /// `identical_lines` over `lines_found`.
    #[serde(deserialize_with = "Option::deserialize")]
    pub identical_share: Option<f64>,
    /// The floor of that share (large photos only).
    #[serde(deserialize_with = "Option::deserialize")]
    pub identical_floor: Option<f64>,
    /// Found lines both readings score 0.5 or more.
    pub sure_lines: u32,
    /// Of those, the ones with identical text.
    pub sure_identical_lines: u32,
    /// `sure_identical_lines` over `sure_lines`.
    #[serde(deserialize_with = "Option::deserialize")]
    pub sure_identical_share: Option<f64>,
    /// The floor of that share (large photos only).
    #[serde(deserialize_with = "Option::deserialize")]
    pub sure_identical_floor: Option<f64>,
    /// Photos on which FP32 finds no line.
    pub photos_without_fp32_lines: u32,
    /// Lines the served precision reads on those photos.
    pub false_lines: u32,
    /// `false_lines` per 100 of those photos.
    #[serde(deserialize_with = "Option::deserialize")]
    pub false_lines_per_100: Option<f64>,
    /// The ceiling of that figure, pooled over the sets.
    pub false_lines_per_100_ceiling: f64,
    /// Images whose FP16 pass was not finite.
    pub fp16_non_finite: u32,
    /// The ceiling of that count.
    pub fp16_non_finite_ceiling: u32,
    /// The commit of the measuring harness.
    pub tool_commit: String,
    /// The day it was measured.
    pub measured_on: String,
}

impl Agreement {
    fn at(&self) -> String {
        format!("{} {} set {}", self.model, self.executor, self.dataset.name)
    }

    fn is_large(&self) -> bool {
        self.dataset.name == LARGE
    }
}

/// Every row, then what only the rows of one card together show.
pub(super) fn check_all(rows: &[Agreement]) -> Result<(), String> {
    let mut seen = HashSet::new();
    let mut sets: BTreeMap<(Network, &str, &str, &str, &str), Vec<&Agreement>> = BTreeMap::new();
    for row in rows {
        check(row)?;
        let key = (
            row.weights_sha256.as_str(),
            row.executor.as_str(),
            row.precision.as_str(),
            row.card_class.as_str(),
            row.card.as_str(),
            row.dataset.name.as_str(),
        );
        if !seen.insert(key) {
            return Err(format!("{} on {} is listed twice", row.at(), row.card));
        }
        sets.entry((
            row.network,
            row.weights_sha256.as_str(),
            row.executor.as_str(),
            row.card_class.as_str(),
            row.card.as_str(),
        ))
        .or_default()
        .push(row);
    }
    sets.values().try_for_each(|set| check_row_set(set))
}

fn check(row: &Agreement) -> Result<(), String> {
    let at = row.at();
    check_identity(
        &at,
        &row.weights_sha256,
        &row.executor,
        &row.precision,
        &row.dataset,
    )?;
    if !SETS.contains(&row.dataset.name.as_str()) {
        return Err(format!(
            "{at}: the set {:?} is not one of {}",
            row.dataset.name,
            SETS.join(", ")
        ));
    }
    check_counts(row, &at)?;
    check_bars(row, &at)?;
    check_shares(row, &at)?;
    check_figures(row, &at)
}

fn check_counts(row: &Agreement, at: &str) -> Result<(), String> {
    let parts = [
        ("lines_found", row.lines_found, "fp32_lines", row.fp32_lines),
        (
            "identical_lines",
            row.identical_lines,
            "lines_found",
            row.lines_found,
        ),
        ("sure_lines", row.sure_lines, "lines_found", row.lines_found),
        (
            "sure_identical_lines",
            row.sure_identical_lines,
            "sure_lines",
            row.sure_lines,
        ),
    ];
    for (part, count, whole, of) in parts {
        if count > of {
            return Err(format!("{at}: {part} is above {whole}"));
        }
    }
    Ok(())
}

/// The floors and ceilings the row carries are the bars.
fn check_bars(row: &Agreement, at: &str) -> Result<(), String> {
    let large = row.is_large();
    let bars = [
        (
            "lines_found_floor",
            Some(row.lines_found_floor),
            Some(LINES_FOUND_FLOOR),
        ),
        (
            "lines_found_pooled_floor",
            Some(row.lines_found_pooled_floor),
            Some(LINES_FOUND_POOLED_FLOOR),
        ),
        (
            "identical_floor",
            row.identical_floor,
            large.then_some(IDENTICAL_FLOOR),
        ),
        (
            "sure_identical_floor",
            row.sure_identical_floor,
            large.then_some(SURE_IDENTICAL_FLOOR),
        ),
        (
            "false_lines_per_100_ceiling",
            Some(row.false_lines_per_100_ceiling),
            Some(FALSE_LINES_CEILING),
        ),
    ];
    for (name, stated, bar) in bars {
        if !same(stated, bar) {
            return Err(format!("{at}: {name} {stated:?} is not the bar {bar:?}"));
        }
    }
    if row.fp16_non_finite_ceiling != NON_FINITE_CEILING {
        return Err(format!(
            "{at}: fp16_non_finite_ceiling {} is not the bar {NON_FINITE_CEILING}",
            row.fp16_non_finite_ceiling
        ));
    }
    Ok(())
}

/// The shares the row states are its counts'.
fn check_shares(row: &Agreement, at: &str) -> Result<(), String> {
    let of = |part: u32, whole: u32, scale: f64| share(f64::from(part), f64::from(whole), scale);
    let shares = [
        (
            "lines_found_share",
            row.lines_found_share,
            of(row.lines_found, row.fp32_lines, 1.0),
        ),
        (
            "identical_share",
            row.identical_share,
            of(row.identical_lines, row.lines_found, 1.0),
        ),
        (
            "sure_identical_share",
            row.sure_identical_share,
            of(row.sure_identical_lines, row.sure_lines, 1.0),
        ),
        (
            "false_lines_per_100",
            row.false_lines_per_100,
            of(row.false_lines, row.photos_without_fp32_lines, 100.0),
        ),
    ];
    for (name, stated, counted) in shares {
        if !same(stated, counted) {
            return Err(format!(
                "{at}: {name} {stated:?} is not its counts' {counted:?}"
            ));
        }
    }
    Ok(())
}

/// The row's own figures against the bars; the two pooled bars are the row set's.
fn check_figures(row: &Agreement, at: &str) -> Result<(), String> {
    let mut judged = vec![(
        "lines_found_share",
        row.lines_found_share,
        LINES_FOUND_FLOOR,
    )];
    if row.is_large() {
        judged.push(("identical_share", row.identical_share, IDENTICAL_FLOOR));
        judged.push((
            "sure_identical_share",
            row.sure_identical_share,
            SURE_IDENTICAL_FLOOR,
        ));
    }
    for (name, value, floor) in judged {
        match value {
            None => {
                return Err(format!(
                    "{at}: {name} cannot be judged, there is no line to take it of"
                ));
            }
            Some(v) if v < floor => {
                return Err(format!("{at}: {name} {v:.4} is below its floor {floor}"));
            }
            Some(_) => {}
        }
    }
    if row.fp16_non_finite > NON_FINITE_CEILING {
        return Err(format!(
            "{at}: fp16_non_finite {} is above {NON_FINITE_CEILING}",
            row.fp16_non_finite
        ));
    }
    Ok(())
}

/// All four sets, the pooled lines found and the pooled false lines of one card.
fn check_row_set(rows: &[&Agreement]) -> Result<(), String> {
    let Some(first) = rows.first() else {
        return Ok(());
    };
    let at = format!(
        "{} {} on {}, all sets",
        first.executor,
        first.network.name(),
        first.card
    );
    if let Some(missing) = SETS
        .iter()
        .find(|set| !rows.iter().any(|row| row.dataset.name == **set))
    {
        return Err(format!("{at}: no row for the set {missing}"));
    }
    let total = |count: fn(&Agreement) -> u32| -> f64 {
        rows.iter().map(|row| f64::from(count(row))).sum()
    };
    let found = share(
        total(|row| row.lines_found),
        total(|row| row.fp32_lines),
        1.0,
    );
    if found.is_none_or(|v| v < LINES_FOUND_POOLED_FLOOR) {
        return Err(format!(
            "{at}: pooled lines found {found:?} is below {LINES_FOUND_POOLED_FLOOR}"
        ));
    }
    let false_lines = share(
        total(|row| row.false_lines),
        total(|row| row.photos_without_fp32_lines),
        100.0,
    );
    match false_lines {
        None => Err(format!(
            "{at}: false_lines_per_100 cannot be judged, FP32 finds a line on every photo"
        )),
        Some(v) if v > FALSE_LINES_CEILING => Err(format!(
            "{at}: false_lines_per_100 {v:.2} over the sets is above {FALSE_LINES_CEILING}"
        )),
        Some(_) => Ok(()),
    }
}

/// `scale * part / whole`, `None` where there is nothing to take a share of.
fn share(part: f64, whole: f64, scale: f64) -> Option<f64> {
    (whole > 0.0).then(|| scale * part / whole)
}

fn same(stated: Option<f64>, expected: Option<f64>) -> bool {
    match (stated, expected) {
        (Some(a), Some(b)) => (a - b).abs() <= TOLERANCE,
        (None, None) => true,
        _ => false,
    }
}

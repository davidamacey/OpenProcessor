//! What a served precision costs in accuracy, as measured: the accuracy warning of the models page, and the rows
//! `auto` may switch a text network on by.
//!
//! `contracts/json/precision_accuracy.json` (rendered by `scripts/codegen/precision_accuracy_contract.py` from the
//! committed measurements under `docs/benchmarks/precision_accuracy/`) holds two lists. `entries`: one per weights,
//! executor, served precision, card class, card, data set and metric, with the FP32 score, the served score, their
//! ratio and the set. `agreement`: the text reading rows ([`Agreement`]). It is compiled in and read as strictly as
//! the engine's other contract files: an unknown or missing field, a metric outside the bounded set, a ratio that is
//! not the two scores' ratio, a text reading row under one of its bars, or a second row for one key is a defect, and
//! a test parses the compiled-in text, so a defective file cannot ship. The script that renders the file
//! (`scripts/codegen/_precision_rows.py`) holds the same rules; `tests/golden/precision_evidence_cases.json` holds the
//! two together.
//!
//! Each model load asks [`Evidence::readings`] for the entries of what it was actually placed on ([`Served`]: the
//! weights' `model.json` `source.sha256`, the executor that runs it, its precision, the card class), after any
//! `auto` fallback. An entry whose ratio is below [`BAR`] (`MLPerf` Inference's accuracy rule: a reduced precision
//! keeps at least 99 % of the FP32 score) is a warning. A placement with no entry reads "not measured", which is
//! not a pass. The series are in [`super::accuracy_metrics`]. [`Evidence::row_set`] answers the other question: may
//! `auto` serve a text network at FP16 (`super::rows_precision`).

use std::collections::HashSet;
use std::path::Path;
use std::sync::OnceLock;

use serde::Deserialize;

mod agreement;
pub use agreement::Agreement;

/// The committed evidence, compiled in.
const COMPILED: &str = include_str!("../../../../../contracts/json/precision_accuracy.json");

/// The schema this reader takes.
pub const SCHEMA_VERSION: u32 = 2;
/// A served precision keeps at least this share of the FP32 score or it is a warning.
pub const BAR: f64 = 0.99;
/// The metric label of a placement with no entry.
pub const NOT_MEASURED: &str = "none";
/// How far an entry's stored ratio and delta may sit from the ones its two scores give (the JSON text is a
/// shortest round-trip of a double, so this only absorbs a re-computation).
const TOLERANCE: f64 = 1e-9;
/// The sets with true text, whose scores are the accuracy rows of a row set.
const TRUTH_SETS: [&str; 2] = ["cocotext400", "textocr400"];

/// The two networks that read text, the ones the evidence is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Network {
    /// The PP-OCR detector.
    OcrDet,
    /// The PP-OCR recogniser.
    OcrRec,
}

impl Network {
    /// The role as `model.json` consumers and the evidence name it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::OcrDet => "ocr_det",
            Self::OcrRec => "ocr_rec",
        }
    }

    /// The scores a row set of this network holds, on each of [`TRUTH_SETS`].
    fn row_set_metrics(self) -> [Metric; 2] {
        match self {
            Self::OcrDet => [Metric::DetLineHmean, Metric::DetWordHmean],
            Self::OcrRec => [Metric::E2eLineHmean, Metric::E2eWordAccuracy],
        }
    }
}

/// Where an accuracy entry was measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The network alone, in the model harness. Such an entry warns but is never part of a row set.
    ModelHarness,
    /// The running engine, the product's whole path.
    ProductPath,
}

/// What the evidence says of FP16 for one network, weights, executor and card class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowSet {
    /// No card of the class holds a full row set.
    Missing,
    /// An accuracy row of the case is below [`BAR`].
    Missed,
    /// Every row of the case passes and one card holds a full row set.
    Passing,
}

/// The metrics an entry may be about: a bounded set, because the name is a Prometheus label value (the
/// Prometheus naming guide asks that a label's values stay few: <https://prometheus.io/docs/practices/naming/>).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    /// The OCR detector's line-level hmean (ICDAR 2015 protocol).
    DetLineHmean,
    /// The OCR detector's word-level hmean.
    DetWordHmean,
    /// The OCR recogniser's word accuracy.
    RecWordAccuracy,
    /// The OCR recogniser's character error rate (an error: the ratio is FP32's error over the served one).
    RecCer,
    /// The recogniser's line-level hmean through the running engine.
    E2eLineHmean,
    /// The recogniser's word accuracy through the running engine.
    E2eWordAccuracy,
}

impl Metric {
    /// The label value.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::DetLineHmean => "det_line_hmean",
            Self::DetWordHmean => "det_word_hmean",
            Self::RecWordAccuracy => "rec_word_accuracy",
            Self::RecCer => "rec_cer",
            Self::E2eLineHmean => "e2e_line_hmean",
            Self::E2eWordAccuracy => "e2e_word_accuracy",
        }
    }

    fn network(self) -> Network {
        match self {
            Self::DetLineHmean | Self::DetWordHmean => Network::OcrDet,
            Self::RecWordAccuracy | Self::RecCer | Self::E2eLineHmean | Self::E2eWordAccuracy => {
                Network::OcrRec
            }
        }
    }

    fn higher_is_better(self) -> bool {
        self != Self::RecCer
    }
}

/// The set an entry was measured on.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    /// What the set is called.
    pub name: String,
    /// `photos` or `crops`.
    pub unit: String,
    /// How many of them.
    pub items: u32,
    /// The files that pin it, with their digests.
    pub files: Vec<DatasetFile>,
}

/// One pinned file of a [`Dataset`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetFile {
    /// The file's name.
    pub name: String,
    /// Its SHA-256.
    pub sha256: String,
}

/// One measurement: a served precision against FP32 of the same executor.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// The network's role.
    pub network: Network,
    /// The model's repository name.
    pub model: String,
    /// `source.sha256` of the model's `model.json`: the checkpoint the weights were converted from.
    pub weights_sha256: String,
    /// `rust` or `tensorrt`.
    pub executor: String,
    /// The served precision measured (`fp16`).
    pub precision: String,
    /// The card class (`sm86`).
    pub card_class: String,
    /// The card it was measured on.
    pub card: String,
    /// What was measured.
    pub metric: Metric,
    /// Where it was measured.
    pub source: Source,
    /// The FP32 score.
    pub fp32_value: f64,
    /// The served precision's score.
    pub served_value: f64,
    /// Served over FP32 (FP32 over served for an error rate).
    pub ratio: f64,
    /// Served minus FP32 in points, negative for a loss on every metric.
    pub delta_points: f64,
    /// The set.
    pub dataset: Dataset,
    /// The commit of the measuring harness.
    pub tool_commit: String,
    /// The day it was measured.
    pub measured_on: String,
}

impl Entry {
    /// Whether the served precision lost accuracy: strictly below [`BAR`] of FP32 (exactly 99 % passes).
    #[must_use]
    pub fn warns(&self) -> bool {
        self.ratio < BAR
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    schema: u32,
    bar: f64,
    entries: Vec<Entry>,
    agreement: Vec<Agreement>,
}

/// What a model was placed on: the key an entry is looked up by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Served {
    /// `source.sha256` of the model's `model.json`; `None` when it cannot be read.
    pub weights_sha256: Option<String>,
    /// `rust` or `tensorrt`.
    pub executor: &'static str,
    /// `fp16` or `fp32`; `None` when the rust executor's rule cannot be asked (the card is not known).
    pub precision: Option<&'static str>,
    /// The card class, `sm86`; `None` when the card is not known.
    pub card_class: Option<String>,
}

/// What the page shows of one placement: a measured entry or "not measured".
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    /// `rust` or `tensorrt`.
    pub executor: &'static str,
    /// The placed precision, `unknown` when it could not be told.
    pub precision: &'static str,
    /// The metric's label, [`NOT_MEASURED`] with no entry.
    pub metric: &'static str,
    /// The entry's ratio, `-1` with no entry.
    pub ratio: f64,
    /// The entry's delta in points, `0` with no entry.
    pub delta_points: f64,
    /// Whether the ratio is below [`BAR`].
    pub warning: bool,
    /// The card model it was measured on, empty with no entry.
    pub card: String,
    /// The set, empty with no entry.
    pub dataset: String,
    /// The day, empty with no entry.
    pub measured_on: String,
}

/// The rows of the compiled-in file.
#[derive(Debug)]
pub struct Evidence {
    entries: Vec<Entry>,
    agreement: Vec<Agreement>,
}

impl Evidence {
    /// The evidence of `text`, refused on the first defect.
    ///
    /// # Errors
    ///
    /// The sentence naming the defect.
    pub fn parse(text: &str) -> Result<Self, String> {
        let doc: Document = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if doc.schema != SCHEMA_VERSION {
            return Err(format!("schema {} is not {SCHEMA_VERSION}", doc.schema));
        }
        if (doc.bar - BAR).abs() > f64::EPSILON {
            return Err(format!("bar {} is not {BAR}", doc.bar));
        }
        let mut seen = HashSet::new();
        for e in &doc.entries {
            check(e)?;
            let key = (
                e.weights_sha256.as_str(),
                e.executor.as_str(),
                e.precision.as_str(),
                e.card_class.as_str(),
                e.card.as_str(),
                e.dataset.name.as_str(),
                e.metric,
            );
            if !seen.insert(key) {
                return Err(format!(
                    "{}: {} {} {} on {} ({}) is listed twice",
                    e.model,
                    e.executor,
                    e.precision,
                    e.metric.name(),
                    e.card,
                    e.dataset.name
                ));
            }
        }
        agreement::check_all(&doc.agreement)?;
        Ok(Self {
            entries: doc.entries,
            agreement: doc.agreement,
        })
    }

    /// The compiled-in evidence.
    ///
    /// # Errors
    ///
    /// The defect of the compiled-in file; `tests::the_committed_file_is_valid` parses it, so none ships.
    pub fn builtin() -> Result<&'static Self, &'static str> {
        static EVIDENCE: OnceLock<Result<Evidence, String>> = OnceLock::new();
        EVIDENCE
            .get_or_init(|| Self::parse(COMPILED))
            .as_ref()
            .map_err(String::as_str)
    }

    /// The compiled-in evidence, or none at all with the defect in the log: every placement then reads "not
    /// measured" and nothing is switched on. A test parses the compiled-in file, so none ships.
    #[must_use]
    pub fn builtin_or_none() -> &'static Self {
        static NONE: OnceLock<Evidence> = OnceLock::new();
        Self::builtin().unwrap_or_else(|why| {
            tracing::error!("the accuracy evidence is defective, nothing reads as measured: {why}");
            NONE.get_or_init(|| Self {
                entries: Vec::new(),
                agreement: Vec::new(),
            })
        })
    }

    /// Every entry.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Whether the rows allow FP16 for `network` with the weights `weights_sha256` on `executor` and the card
    /// class `card_class`. Every accuracy row of that case must pass, whatever card or set it is of; one card must
    /// hold each score of the network from the running engine on each set with true text, beside its text reading
    /// rows (which have met their bars and cover every set, or the file was refused). Other weights never borrow a
    /// row.
    #[must_use]
    pub fn row_set(
        &self,
        network: Network,
        weights_sha256: &str,
        executor: &str,
        card_class: &str,
    ) -> RowSet {
        let scores: Vec<&Entry> = self
            .entries
            .iter()
            .filter(|e| {
                e.network == network
                    && e.weights_sha256 == weights_sha256
                    && e.executor == executor
                    && e.card_class == card_class
            })
            .collect();
        if scores.iter().any(|e| e.warns()) {
            return RowSet::Missed;
        }
        let measured = |card: &str, metric: Metric, set: &str| {
            scores.iter().any(|e| {
                e.source == Source::ProductPath
                    && e.card == card
                    && e.metric == metric
                    && e.dataset.name == set
            })
        };
        let full = self
            .agreement
            .iter()
            .filter(|a| {
                a.network == network
                    && a.weights_sha256 == weights_sha256
                    && a.executor == executor
                    && a.card_class == card_class
            })
            .any(|a| {
                network.row_set_metrics().into_iter().all(|metric| {
                    TRUTH_SETS
                        .into_iter()
                        .all(|set| measured(&a.card, metric, set))
                })
            });
        if full {
            RowSet::Passing
        } else {
            RowSet::Missing
        }
    }

    /// The readings of what was placed: one per entry that matches `served`, or the one "not measured".
    #[must_use]
    pub fn readings(&self, served: &Served) -> Vec<Reading> {
        let matching: Vec<Reading> =
            match (&served.weights_sha256, served.precision, &served.card_class) {
                (Some(sha), Some(precision), Some(card)) => self
                    .entries
                    .iter()
                    .filter(|e| {
                        e.weights_sha256 == *sha
                            && e.executor == served.executor
                            && e.precision == precision
                            && e.card_class == *card
                    })
                    .map(|e| Reading {
                        executor: served.executor,
                        precision,
                        metric: e.metric.name(),
                        ratio: e.ratio,
                        delta_points: e.delta_points,
                        warning: e.warns(),
                        card: e.card.clone(),
                        dataset: e.dataset.name.clone(),
                        measured_on: e.measured_on.clone(),
                    })
                    .collect(),
                _ => Vec::new(),
            };
        if matching.is_empty() {
            return vec![Reading {
                executor: served.executor,
                precision: served.precision.unwrap_or("unknown"),
                metric: NOT_MEASURED,
                ratio: -1.0,
                delta_points: 0.0,
                warning: false,
                card: String::new(),
                dataset: String::new(),
                measured_on: String::new(),
            }];
        }
        matching
    }
}

/// What both kinds of row must get right before a figure is read: the digests, the executor, the precision and
/// the pinned set.
fn check_identity(
    at: &str,
    weights_sha256: &str,
    executor: &str,
    precision: &str,
    dataset: &Dataset,
) -> Result<(), String> {
    let sha = |s: &str| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    if !sha(weights_sha256) || dataset.files.iter().any(|f| !sha(&f.sha256)) {
        return Err(format!("{at}: a SHA-256 is not 64 lowercase hex digits"));
    }
    if !matches!(executor, "rust" | "tensorrt") {
        return Err(format!(
            "{at}: executor {executor:?} is not rust or tensorrt"
        ));
    }
    if precision != "fp16" {
        return Err(format!("{at}: precision {precision:?} is not fp16"));
    }
    if dataset.name.is_empty() || dataset.items == 0 || dataset.files.is_empty() {
        return Err(format!("{at}: the dataset is not pinned"));
    }
    Ok(())
}

fn check(e: &Entry) -> Result<(), String> {
    let at = format!("{} {} {}", e.model, e.executor, e.metric.name());
    check_identity(
        &at,
        &e.weights_sha256,
        &e.executor,
        &e.precision,
        &e.dataset,
    )?;
    if e.metric.network() != e.network {
        return Err(format!(
            "{at}: metric {} is not one of {}",
            e.metric.name(),
            e.network.name()
        ));
    }
    let scores = [e.fp32_value, e.served_value];
    if scores.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(format!("{at}: a score is not a positive number"));
    }
    let ratio = if e.metric.higher_is_better() {
        e.served_value / e.fp32_value
    } else {
        e.fp32_value / e.served_value
    };
    if (ratio - e.ratio).abs() > TOLERANCE {
        return Err(format!(
            "{at}: ratio {} is not the scores' {ratio}",
            e.ratio
        ));
    }
    let delta = if e.metric.higher_is_better() {
        e.served_value - e.fp32_value
    } else {
        e.fp32_value - e.served_value
    } * 100.0;
    if (delta - e.delta_points).abs() > TOLERANCE * 100.0 {
        return Err(format!(
            "{at}: delta_points {} is not the scores' {delta}",
            e.delta_points
        ));
    }
    Ok(())
}

/// `source.sha256` of the `model.json` in `dir`; `None` when it cannot be read or names none.
#[must_use]
pub fn weights_sha256_in(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("model.json")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    value["source"]["sha256"].as_str().map(str::to_owned)
}

/// The card class of a compute capability: `(8, 6)` is `sm86`.
#[must_use]
pub fn card_class_of((major, minor): (u32, u32)) -> String {
    format!("sm{major}{minor}")
}

#[cfg(test)]
pub(crate) mod test_rows;
#[cfg(test)]
mod tests;

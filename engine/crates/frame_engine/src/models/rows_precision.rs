//! The precision the `rust` executor runs the one-network families at (plan 09 section 3.4): the
//! image encoders (PE and the MobileCLIP image tower), the plate reader and the two PP-OCR networks.
//!
//! The rule is a pure function of the settings, the card, the weights and the accuracy evidence, so it is judged
//! without a card; the card's sessions ([`super::device::CudaSessions`]) ask it once per network they open, and the
//! TensorRT placement ([`super::executor::ExecutorSessions`]) asks the same rule.
//!
//! The two PP-OCR networks have a switch on each executor ([`AUTO_TABLE`], the `[auto]` table of
//! `engine/kernels/precision_bars.toml`): `fp32`, or `evidence`, which lets `auto` run FP16 where the compiled-in
//! accuracy evidence holds a full passing row set for that very case ([`super::accuracy::Evidence::row_set`]).

use gpu_nn::net::fp16::Precision;

use super::accuracy::{Evidence, Network, RowSet, card_class_of};
use super::config::{PrecisionChoice, RowsPrecisions};
use super::executor::Executor;
use super::families::Family;

/// One value of the `[auto]` table for a text network on one executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Switch {
    /// FP32, whatever the evidence says.
    Fp32,
    /// FP16 where the evidence holds a full passing row set for the case, FP32 otherwise.
    Evidence,
}

/// The values of one text network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerExecutor {
    /// On the TensorRT executor.
    pub tensorrt: Switch,
    /// On the `rust` executor.
    pub rust: Switch,
}

impl PerExecutor {
    /// The value on `executor`.
    #[must_use]
    pub fn of(self, executor: Executor) -> Switch {
        match executor {
            Executor::Rust => self.rust,
            Executor::TensorRt => self.tensorrt,
        }
    }
}

/// The values of both text networks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSwitches {
    /// The PP-OCR detector.
    pub ocr_det: PerExecutor,
    /// The PP-OCR recogniser.
    pub ocr_rec: PerExecutor,
}

/// The committed values, held to the `[auto]` table by a test. A value becomes [`Switch::Evidence`] only in the
/// commit that adds the rows measured for it.
pub const AUTO_TABLE: TextSwitches = TextSwitches {
    ocr_det: PerExecutor {
        tensorrt: Switch::Fp32,
        rust: Switch::Fp32,
    },
    ocr_rec: PerExecutor {
        tensorrt: Switch::Fp32,
        rust: Switch::Fp32,
    },
};

/// What `auto` decides a text network by.
#[derive(Debug, Clone, Copy)]
pub struct AutoRule<'a> {
    /// The `[auto]` table's values.
    pub switches: TextSwitches,
    /// The accuracy evidence.
    pub evidence: &'a Evidence,
}

impl AutoRule<'static> {
    /// The product's rule: the committed table and the compiled-in evidence.
    #[must_use]
    pub fn committed() -> Self {
        Self {
            switches: AUTO_TABLE,
            evidence: Evidence::builtin_or_none(),
        }
    }
}

/// The case a network is placed in.
#[derive(Debug, Clone, Copy)]
pub struct AutoCase<'a> {
    /// The executor that would run it.
    pub executor: Executor,
    /// The card class, `sm86`.
    pub card_class: &'a str,
    /// `source.sha256` of the model's `model.json`; `None` when it cannot be read or is not known.
    pub weights_sha256: Option<&'a str>,
}

/// The networks the rule is asked about. The text towers are not here: they have no FP16 form and
/// stay FP32 under every setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowsNet {
    /// The PE-Core image encoder.
    Pe,
    /// The MobileCLIP image tower.
    ClipImage,
    /// The plate reader.
    Plate,
    /// The PP-OCR detector.
    OcrDet,
    /// The PP-OCR recogniser.
    OcrRec,
}

impl RowsNet {
    /// The family whose setting chooses this network's precision.
    #[must_use]
    pub fn family(self) -> Family {
        match self {
            Self::Pe => Family::Pe,
            Self::ClipImage => Family::Clip,
            Self::Plate => Family::Plate,
            Self::OcrDet | Self::OcrRec => Family::Ocr,
        }
    }

    /// What a log line calls the network.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Pe => "the PE image encoder",
            Self::ClipImage => "the MobileCLIP image tower",
            Self::Plate => "the plate reader",
            Self::OcrDet => "the OCR detector",
            Self::OcrRec => "the OCR recogniser",
        }
    }
}

impl RowsNet {
    /// Why `auto` keeps this network FP32 in `case` under `rule`, `None` when `auto` may run it FP16. Only the two
    /// PP-OCR networks have a reason: under [`Switch::Fp32`] the agreement bar their FP16 form misses
    /// (`engine/kernels/precision_bars.toml`), under [`Switch::Evidence`] what the evidence lacks. `fp16` runs any
    /// network FP16 anyway.
    #[must_use]
    pub fn auto_fp32_reason(self, case: AutoCase<'_>, rule: AutoRule<'_>) -> Option<&'static str> {
        let (network, switches, missed_bar) = match self {
            Self::OcrRec => (
                Network::OcrRec,
                rule.switches.ocr_rec,
                "its FP16 form reads 97.98% of lines the same, below the 99% bar (96.88% as a TensorRT engine)",
            ),
            Self::OcrDet => (
                Network::OcrDet,
                rule.switches.ocr_det,
                "its FP16 map binarises to the FP32 mask at 0.889 IoU at worst (TensorRT engine), below the 0.95 bar",
            ),
            Self::Pe | Self::ClipImage | Self::Plate => return None,
        };
        if switches.of(case.executor) == Switch::Fp32 {
            return Some(missed_bar);
        }
        let Some(weights) = case.weights_sha256 else {
            return Some(
                "its weights cannot be read from model.json, so no accuracy row is matched to them",
            );
        };
        let held = rule
            .evidence
            .row_set(network, weights, case.executor.name(), case.card_class);
        match held {
            RowSet::Passing => None,
            RowSet::Missing => {
                Some("there is no accuracy row for this card class and these weights")
            }
            RowSet::Missed => {
                Some("an accuracy row of this card class and these weights misses its bar")
            }
        }
    }
}

/// What a network runs at and why, for the log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RustRows {
    /// The precision the session is built at.
    pub precision: Precision,
    /// The reason, in a sentence.
    pub why: String,
}

impl RowsPrecisions {
    /// The precision `net` runs at on the `rust` executor on a card of compute capability `card`
    /// (major, minor), for the weights `weights_sha256` under `rule`.
    ///
    /// # Errors
    ///
    /// A named `fp16` on a card below 8.0, where the FP16 kernels do not exist: the sentence names
    /// the setting and the card.
    pub fn on_rust(
        self,
        net: RowsNet,
        card: (u32, u32),
        weights_sha256: Option<&str>,
        rule: AutoRule<'_>,
    ) -> Result<RustRows, String> {
        let choice = self.of(net.family()).unwrap_or_default();
        let setting = Self::setting(net.family()).unwrap_or("the precision setting");
        let below = card.0 < 8;
        let (precision, why) = match choice {
            PrecisionChoice::Fp32 => (Precision::Fp32, format!("{setting}=fp32")),
            PrecisionChoice::Fp16 if below => {
                return Err(format!(
                    "{setting}=fp16, but {} runs on a card of compute capability {}.{}: the FP16 \
                     kernels need 8.0 or newer (use auto or fp32)",
                    net.label(),
                    card.0,
                    card.1
                ));
            }
            PrecisionChoice::Fp16 => (Precision::Fp16, format!("{setting}=fp16 names it")),
            PrecisionChoice::Auto if below => (
                Precision::Fp32,
                format!(
                    "compute capability {}.{} is below 8.0, which the FP16 kernels need",
                    card.0, card.1
                ),
            ),
            PrecisionChoice::Auto => {
                let class = card_class_of(card);
                let case = AutoCase {
                    executor: Executor::Rust,
                    card_class: &class,
                    weights_sha256,
                };
                match net.auto_fp32_reason(case, rule) {
                    Some(reason) => (
                        Precision::Fp32,
                        format!("{reason}; {setting}=fp16 runs it FP16 anyway"),
                    ),
                    None => (
                        Precision::Fp16,
                        format!(
                            "compute capability {}.{} has the FP16 kernels",
                            card.0, card.1
                        ),
                    ),
                }
            }
        };
        Ok(RustRows { precision, why })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::models::accuracy::test_rows::{document, evidence, row_set};

    const ALL: [RowsNet; 5] = [
        RowsNet::Pe,
        RowsNet::ClipImage,
        RowsNet::Plate,
        RowsNet::OcrDet,
        RowsNet::OcrRec,
    ];
    const TEXT: [(RowsNet, &str); 2] = [(RowsNet::OcrDet, "ocr_det"), (RowsNet::OcrRec, "ocr_rec")];
    const AMPERE: (u32, u32) = (8, 6);
    const TURING: (u32, u32) = (7, 5);
    const DET: &str = "eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1";
    const REC: &str = "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba";
    const OTHER: &str = "5555555555555555555555555555555555555555555555555555555555555555";

    const ON: PerExecutor = PerExecutor {
        tensorrt: Switch::Evidence,
        rust: Switch::Evidence,
    };
    const BOTH_ON: TextSwitches = TextSwitches {
        ocr_det: ON,
        ocr_rec: ON,
    };

    fn at(net: RowsNet, choice: PrecisionChoice, card: (u32, u32)) -> Result<Precision, String> {
        let rows = RowsPrecisions {
            encoder: choice,
            ocr: choice,
        };
        rows.on_rust(net, card, Some(weights_of(net)), AutoRule::committed())
            .map(|r| r.precision)
    }

    /// The weights the rows of `net` are of: two networks never share a checkpoint.
    fn weights_of(net: RowsNet) -> &'static str {
        if net == RowsNet::OcrRec { REC } else { DET }
    }

    /// Why `auto` keeps `net` FP32 on `executor` for its weights on sm86.
    fn reason(net: RowsNet, executor: Executor, rule: AutoRule<'_>) -> Option<&'static str> {
        let case = AutoCase {
            executor,
            card_class: "sm86",
            weights_sha256: Some(weights_of(net)),
        };
        net.auto_fp32_reason(case, rule)
    }

    /// The full passing row sets of both text networks on `executor`.
    fn both(executor: &str) -> [(Vec<Value>, Vec<Value>); 2] {
        [
            row_set("ocr_det", DET, executor),
            row_set("ocr_rec", REC, executor),
        ]
    }

    #[test]
    fn auto_on_an_8_0_card_runs_fp16_except_the_two_ocr_networks() {
        for net in ALL {
            let want = if matches!(net, RowsNet::OcrDet | RowsNet::OcrRec) {
                Precision::Fp32
            } else {
                Precision::Fp16
            };
            for card in [(8, 0), AMPERE, (8, 9), (12, 0)] {
                assert_eq!(
                    at(net, PrecisionChoice::Auto, card),
                    Ok(want),
                    "{net:?} {card:?}"
                );
            }
        }
    }

    #[test]
    fn the_committed_table_keeps_both_text_networks_fp32_whatever_the_evidence_says() {
        for executor in [Executor::Rust, Executor::TensorRt] {
            let rule = AutoRule {
                switches: AUTO_TABLE,
                evidence: evidence(&both(executor.name())),
            };
            for net in ALL {
                assert_eq!(
                    reason(net, executor, rule).is_some(),
                    matches!(net, RowsNet::OcrDet | RowsNet::OcrRec),
                    "{net:?} {executor:?}"
                );
            }
        }
    }

    /// What the `rust` executor runs `net` at, and why, with both switches on and `held` as the evidence.
    fn switched_on(net: RowsNet, held: &(Vec<Value>, Vec<Value>)) -> RustRows {
        let read = Evidence::parse(&document(&held.0, &held.1)).expect("a valid file");
        let rule = AutoRule {
            switches: BOTH_ON,
            evidence: &read,
        };
        RowsPrecisions::default()
            .on_rust(net, AMPERE, Some(weights_of(net)), rule)
            .expect("auto never refuses")
    }

    #[test]
    fn with_the_switch_on_a_full_passing_row_set_runs_fp16() {
        for (net, network) in TEXT {
            let got = switched_on(net, &row_set(network, weights_of(net), "rust"));
            assert_eq!(got.precision, Precision::Fp16, "{network}: {}", got.why);
        }
    }

    #[test]
    fn with_the_switch_on_anything_less_than_a_row_set_of_the_case_keeps_fp32() {
        const NO_ROW: &str = "no accuracy row for this card class";
        for (net, network) in TEXT {
            let other = if network == "ocr_det" {
                "ocr_rec"
            } else {
                "ocr_det"
            };
            let weights = weights_of(net);
            let mut missed = row_set(network, weights, "rust");
            missed.0[0]["served_value"] = json!(0.4945);
            missed.0[0]["ratio"] = json!(0.989);
            missed.0[0]["delta_points"] = json!((0.4945 - 0.5) * 100.0);
            for (held, says) in [
                ((Vec::new(), Vec::new()), NO_ROW),
                // the other network's rows only
                (row_set(other, weights, "rust"), NO_ROW),
                // a recogniser never borrows another one's row
                (row_set(network, OTHER, "rust"), NO_ROW),
                (row_set(network, weights, "tensorrt"), NO_ROW),
                // one ratio of 0.989
                (missed, "misses its bar"),
            ] {
                let got = switched_on(net, &held);
                assert_eq!(got.precision, Precision::Fp32, "{network}: {}", got.why);
                assert!(got.why.contains(says), "{network}: {}", got.why);
            }
        }
    }

    #[test]
    fn weights_that_cannot_be_read_keep_a_text_network_fp32() {
        let rule = AutoRule {
            switches: BOTH_ON,
            evidence: evidence(&both("rust")),
        };
        let got = RowsPrecisions::default()
            .on_rust(RowsNet::OcrRec, AMPERE, None, rule)
            .expect("auto never refuses");
        assert_eq!(got.precision, Precision::Fp32);
        assert!(got.why.contains("model.json"), "{}", got.why);
    }

    #[test]
    fn a_switch_is_of_one_network_on_one_executor() {
        let sets: Vec<_> = both("tensorrt").into_iter().chain(both("rust")).collect();
        let rule = AutoRule {
            switches: TextSwitches {
                ocr_det: PerExecutor {
                    tensorrt: Switch::Evidence,
                    rust: Switch::Fp32,
                },
                ocr_rec: AUTO_TABLE.ocr_rec,
            },
            evidence: evidence(&sets),
        };
        assert_eq!(reason(RowsNet::OcrDet, Executor::TensorRt, rule), None);
        assert!(reason(RowsNet::OcrDet, Executor::Rust, rule).is_some());
        assert!(reason(RowsNet::OcrRec, Executor::TensorRt, rule).is_some());
        assert!(reason(RowsNet::OcrRec, Executor::Rust, rule).is_some());
    }

    #[test]
    fn every_network_the_committed_table_marks_evidence_has_a_passing_row_set_in_the_committed_file()
     {
        let builtin = Evidence::builtin().expect("valid");
        for (switches, network) in [
            (AUTO_TABLE.ocr_det, Network::OcrDet),
            (AUTO_TABLE.ocr_rec, Network::OcrRec),
        ] {
            for executor in [Executor::Rust, Executor::TensorRt] {
                if switches.of(executor) != Switch::Evidence {
                    continue;
                }
                assert!(
                    builtin.entries().iter().any(|e| {
                        builtin.row_set(network, &e.weights_sha256, executor.name(), &e.card_class)
                            == RowSet::Passing
                    }),
                    "{network:?} on {executor:?} is switched on with no passing row set"
                );
            }
        }
    }

    /// The table of `engine/kernels/precision_bars.toml` is what the product does. The encoders and the plate reader
    /// are FP32 under `auto` exactly where their FP16 form misses its bar; the text networks hold the value of
    /// each executor. The device tests and the real-weights judges read the same table, so a network cannot be
    /// FP16 in the product and FP32 in its judge.
    #[test]
    fn auto_follows_the_auto_table_of_the_precision_bars() {
        use gpu_parity::bars::{AutoPrecision, TextAuto, precision_bars};
        let table = precision_bars().auto;
        for (net, want) in [
            (RowsNet::Pe, table.pe),
            (RowsNet::ClipImage, table.mobileclip),
            (RowsNet::Plate, table.plate_reader),
        ] {
            assert_eq!(
                want,
                AutoPrecision::Fp16,
                "{net:?}: a value of fp32 needs a reason in auto_fp32_reason"
            );
            assert_eq!(
                reason(net, Executor::Rust, AutoRule::committed()),
                None,
                "{net:?}"
            );
        }
        let held = |switch: Switch| match switch {
            Switch::Fp32 => TextAuto::Fp32,
            Switch::Evidence => TextAuto::Evidence,
        };
        for (switches, want, name) in [
            (AUTO_TABLE.ocr_det, table.ocr_det, "ocr_det"),
            (AUTO_TABLE.ocr_rec, table.ocr_rec, "ocr_rec"),
        ] {
            assert_eq!(held(switches.tensorrt), want.tensorrt, "{name} tensorrt");
            assert_eq!(held(switches.rust), want.rust, "{name} rust");
        }
    }

    #[test]
    fn each_ocr_network_says_why_it_stays_fp32() {
        for (net, figures) in [
            (RowsNet::OcrRec, ["97.98", "99%"]),
            (RowsNet::OcrDet, ["0.889", "0.95"]),
        ] {
            let why = RowsPrecisions::default()
                .on_rust(net, AMPERE, Some(weights_of(net)), AutoRule::committed())
                .expect("runs")
                .why;
            for figure in figures {
                assert!(why.contains(figure), "{net:?}: {why}");
            }
        }
    }

    #[test]
    fn auto_below_8_0_runs_everything_fp32() {
        let rule = AutoRule {
            switches: BOTH_ON,
            evidence: evidence(&both("rust")),
        };
        for net in ALL {
            let got = RowsPrecisions::default()
                .on_rust(net, TURING, Some(weights_of(net)), rule)
                .expect("runs");
            assert_eq!(got.precision, Precision::Fp32, "{net:?}");
            assert!(
                got.why.contains("7.5") && got.why.contains("8.0"),
                "{}",
                got.why
            );
        }
    }

    #[test]
    fn a_named_fp16_runs_every_network_fp16_including_the_ocr_networks() {
        for net in ALL {
            assert_eq!(
                at(net, PrecisionChoice::Fp16, AMPERE),
                Ok(Precision::Fp16),
                "{net:?}"
            );
        }
    }

    #[test]
    fn a_named_fp16_below_8_0_is_refused_naming_the_setting_and_the_card() {
        for net in ALL {
            let why = at(net, PrecisionChoice::Fp16, TURING).expect_err("refused");
            let setting = RowsPrecisions::setting(net.family()).expect("a setting");
            assert!(why.contains(setting) && why.contains("7.5"), "{why}");
            assert!(why.contains("fp16"), "{why}");
        }
    }

    #[test]
    fn fp32_is_fp32_on_every_card() {
        for net in ALL {
            for card in [TURING, AMPERE] {
                assert_eq!(at(net, PrecisionChoice::Fp32, card), Ok(Precision::Fp32));
            }
        }
    }

    #[test]
    fn the_encoder_setting_does_not_move_the_ocr_networks_and_the_other_way_round() {
        let on = |rows: RowsPrecisions, net| {
            rows.on_rust(net, AMPERE, Some(weights_of(net)), AutoRule::committed())
                .map(|r| r.precision)
        };
        let encoder = RowsPrecisions {
            encoder: PrecisionChoice::Fp32,
            ocr: PrecisionChoice::Auto,
        };
        assert_eq!(on(encoder, RowsNet::Pe), Ok(Precision::Fp32));
        assert_eq!(on(encoder, RowsNet::Plate), Ok(Precision::Fp16));
        let ocr = RowsPrecisions {
            encoder: PrecisionChoice::Auto,
            ocr: PrecisionChoice::Fp32,
        };
        assert_eq!(on(ocr, RowsNet::Plate), Ok(Precision::Fp32));
        assert_eq!(on(ocr, RowsNet::ClipImage), Ok(Precision::Fp16));
    }
}

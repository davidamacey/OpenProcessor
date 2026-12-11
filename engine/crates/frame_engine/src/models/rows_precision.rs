//! The precision the `rust` executor runs the one-network families at (plan 09 section 3.4): the
//! image encoders (PE and the MobileCLIP image tower), the plate reader and the two PP-OCR networks.
//!
//! The rule is a pure function of the settings and the card, so it is judged without a card; the
//! card's sessions ([`super::device::CudaSessions`]) ask it once per network they open.

use gpu_nn::net::fp16::Precision;

use super::config::{PrecisionChoice, RowsPrecisions};
use super::families::Family;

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
    /// Whether `auto` keeps this network FP32 on every executor (`rust` and `tensorrt` alike): the
    /// recogniser, whose FP16 form reads fewer lines the same than the 99 % bar (97.98 % on the `rust`
    /// executor, 96.88 % as a TensorRT engine); `fp16` runs it FP16 anyway. The one place the rule lives.
    #[must_use]
    pub fn auto_stays_fp32(self) -> bool {
        self == Self::OcrRec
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
    /// (major, minor).
    ///
    /// # Errors
    ///
    /// A named `fp16` on a card below 8.0, where the FP16 kernels do not exist: the sentence names
    /// the setting and the card.
    pub fn on_rust(self, net: RowsNet, card: (u32, u32)) -> Result<RustRows, String> {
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
            PrecisionChoice::Auto if net.auto_stays_fp32() => (
                Precision::Fp32,
                format!(
                    "its FP16 form reads 97.98% of lines the same, below the 99% bar; \
                     {setting}=fp16 runs it FP16 anyway"
                ),
            ),
            PrecisionChoice::Auto => (
                Precision::Fp16,
                format!(
                    "compute capability {}.{} has the FP16 kernels",
                    card.0, card.1
                ),
            ),
        };
        Ok(RustRows { precision, why })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [RowsNet; 5] = [
        RowsNet::Pe,
        RowsNet::ClipImage,
        RowsNet::Plate,
        RowsNet::OcrDet,
        RowsNet::OcrRec,
    ];
    const AMPERE: (u32, u32) = (8, 6);
    const TURING: (u32, u32) = (7, 5);

    fn at(net: RowsNet, choice: PrecisionChoice, card: (u32, u32)) -> Result<Precision, String> {
        let rows = RowsPrecisions {
            encoder: choice,
            ocr: choice,
        };
        rows.on_rust(net, card).map(|r| r.precision)
    }

    #[test]
    fn auto_on_an_8_0_card_runs_fp16_except_the_ocr_recogniser() {
        for net in ALL {
            let want = if net == RowsNet::OcrRec {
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
    fn only_the_recogniser_stays_fp32_under_auto_whatever_executor_runs_it() {
        for net in ALL {
            assert_eq!(net.auto_stays_fp32(), net == RowsNet::OcrRec, "{net:?}");
        }
    }

    #[test]
    fn the_recogniser_says_why_it_stays_fp32() {
        let why = RowsPrecisions::default()
            .on_rust(RowsNet::OcrRec, AMPERE)
            .expect("runs")
            .why;
        assert!(why.contains("97.98") && why.contains("99%"), "{why}");
    }

    #[test]
    fn auto_below_8_0_runs_everything_fp32() {
        for net in ALL {
            let got = RowsPrecisions::default()
                .on_rust(net, TURING)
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
    fn a_named_fp16_runs_every_network_fp16_including_the_recogniser() {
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
        let encoder = RowsPrecisions {
            encoder: PrecisionChoice::Fp32,
            ocr: PrecisionChoice::Auto,
        };
        assert_eq!(
            encoder.on_rust(RowsNet::Pe, AMPERE).map(|r| r.precision),
            Ok(Precision::Fp32)
        );
        assert_eq!(
            encoder
                .on_rust(RowsNet::OcrDet, AMPERE)
                .map(|r| r.precision),
            Ok(Precision::Fp16)
        );
        let ocr = RowsPrecisions {
            encoder: PrecisionChoice::Auto,
            ocr: PrecisionChoice::Fp32,
        };
        assert_eq!(
            ocr.on_rust(RowsNet::Plate, AMPERE).map(|r| r.precision),
            Ok(Precision::Fp32)
        );
        assert_eq!(
            ocr.on_rust(RowsNet::ClipImage, AMPERE).map(|r| r.precision),
            Ok(Precision::Fp16)
        );
    }
}

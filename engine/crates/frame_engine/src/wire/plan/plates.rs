//! What a photo is asked about its number plates. It is no field of the plan's text: the task layer
//! (`front/vision`) puts it on the plan it makes, and a plan that came over the tensor route has none.

use std::collections::BTreeSet;

use serde::Deserialize;

use super::{EnginePlan, LineReaderSpec, RegionDetectorSpec};

/// The number plates of one photo: found by a detector, each read by a line reader, both from the
/// frame that is already decoded.
#[derive(Debug, Clone, PartialEq)]
pub struct PlatesSpec {
    /// The detector run inside each search box.
    pub detector: RegionDetectorSpec,
    /// The reader of one plate.
    pub reader: LineReaderSpec,
    /// Where plates are looked for.
    pub inside: PlateSearch,
    /// Run only when the main detector finds one of these classes; `None` always runs.
    pub if_detected: Option<BTreeSet<u32>>,
    /// The bounds and the rules of the text.
    pub rules: PlateRules,
}

/// Where the plates of a photo are looked for.
#[derive(Debug, Clone, PartialEq)]
pub enum PlateSearch {
    /// The whole frame, as one box.
    WholeFrame,
    /// These boxes, normalized `x1, y1, x2, y2`.
    Boxes(Vec<[f64; 4]>),
    /// The boxes the main detector gives these classes, the best 256 by score.
    Detected(BTreeSet<u32>),
}

/// The bounds of the product's own plate pass (`src/config/library_plates.py`), as
/// `contracts/json/vision_spaces.json` carries them.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PlateRules {
    /// The share of a plate's size added on every side before it is read.
    pub margin: f64,
    /// Plates kept of one vehicle, best first.
    pub per_vehicle: usize,
    /// Plates read in one photo, best first; the others keep their box and have no text.
    pub read_per_photo: usize,
    /// A plate lower than this, in pixels of the photo, is not read.
    pub read_min_px: f64,
    /// Plates of two search boxes that overlap at least this much are one plate.
    pub duplicate_iou: f64,
    /// What a reading must be.
    pub text: PlateTextRules,
}

/// What makes a reading the text of a plate.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PlateTextRules {
    /// The characters a text keeps, capital letters and digits.
    pub allowed: String,
    /// The fewest characters.
    pub len_min: usize,
    /// The most characters.
    pub len_max: usize,
    /// The least mean probability of the characters.
    pub min_confidence: f64,
    /// Words that say there is no reading.
    pub no_reading_words: Vec<String>,
    /// Words that stand where a plate would be.
    pub placeholders: Vec<String>,
    /// The fewest characters by which the start of a placeholder is known.
    pub placeholder_prefix_min: usize,
    /// The fewest characters of a run (`AAA`, `123`, `CBA`) that is no plate.
    pub run_min: usize,
}

impl EnginePlan {
    /// The branches a photo of this plan is counted under, plates and square included.
    pub fn counted(&self) -> Vec<String> {
        let plates = self.plates.as_ref().map(|_| "plates".to_owned());
        let square = self.square.then(|| "square".to_owned());
        let asked = plates.into_iter().chain(square);
        self.branches.iter().cloned().chain(asked).collect()
    }
}

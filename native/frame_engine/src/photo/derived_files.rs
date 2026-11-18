//! Derived files of one photo: what the engine is asked to write and the rule that names each
//! file. The names are the key rule of `src/domain/derived_keys.py`; `contracts/json/
//! derived_key_cases.json` holds the two to it case by case (`tests/derived_key_cases.rs`).
//!
//! This module only names things: it holds the store handle and the pure naming functions. The
//! writes are the photo flow's.

use op_storage::derived::Derived;
use op_storage::durable::Durable;
use op_storage::keys::{ImageId, ProjectId};
use sha2::{Digest, Sha256};

use crate::pyfmt::repr_float;

/// Largest `pad` of a cut, as a share of the box.
pub const MAX_PAD: f64 = 2.0;
/// Largest `min_side` of a cut, in pixels.
pub const MAX_CUT_MIN_SIDE: u32 = 4096;
/// Largest `max_side` of a cut, in pixels (the image editor zooms to 8192).
pub const MAX_CUT_MAX_SIDE: u32 = 8192;
/// The variant of the plain, source-size crop.
pub const PLAIN_VARIANT: &str = "0";

/// A thumbnail the engine can write: `<name>.jpg`, the long side and the JPEG quality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rendition {
    /// The name without the extension.
    pub name: &'static str,
    /// The long side in pixels.
    pub long_side: u32,
    /// The JPEG quality, 1 to 100.
    pub quality: u8,
}

/// The thumbnails, smallest first; `RENDITIONS` of `src/domain/derived_keys.py` is the same table.
pub const RENDITIONS: [Rendition; 3] = [
    Rendition {
        name: "grid_360",
        long_side: 360,
        quality: 80,
    },
    Rendition {
        name: "mid_720",
        long_side: 720,
        quality: 85,
    },
    Rendition {
        name: "preview_1600",
        long_side: 1600,
        quality: 85,
    },
];

/// The store the engine writes derived files to: the durable store and the derived-file view of
/// it. The engine only writes, so the view has no read cache.
#[derive(Debug)]
pub struct DerivedStore {
    /// The derived files of [`DerivedStore::durable`].
    pub derived: Derived,
    /// The durable store (`OP_STORAGE_URL`).
    pub durable: Durable,
}

impl DerivedStore {
    /// The store over `durable`.
    #[must_use]
    pub fn new(durable: Durable) -> Self {
        Self {
            derived: Derived::new(durable.clone(), None),
            durable,
        }
    }
}

/// One crop of a request's `cuts`: a normalised box with the three numbers of its variant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cut {
    /// Normalised `x1, y1, x2, y2`, each in 0 to 1.
    pub bbox: [f64; 4],
    /// Context added on every side, as a share of the box, 0 to [`MAX_PAD`].
    pub pad: f64,
    /// Enlarge the cut until its long side is this; 0 for no bound.
    pub min_side: u32,
    /// Shrink the cut until its long side is this; 0 for no bound.
    pub max_side: u32,
}

/// The `derived` input of a request, validated: which files of one photo to write.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivedRequest {
    /// The project whose folder the files go under.
    pub project: ProjectId,
    /// The photo's wire id.
    pub image: ImageId,
    /// Write the plain crop of each detected object.
    pub crops: bool,
    /// Crops with padding or a size bound, in the order asked.
    pub cuts: Vec<Cut>,
    /// Thumbnails to write.
    pub renditions: Vec<Rendition>,
}

impl DerivedRequest {
    /// Whether the request asks for a cut or a thumbnail, work a plan with no branch may carry.
    #[must_use]
    pub fn has_work(&self) -> bool {
        !self.cuts.is_empty() || !self.renditions.is_empty()
    }

    /// The names of the files this request writes for a photo whose detected or stored boxes are
    /// `boxes`: the plain crops in box order (when `crops`), then the cuts in the order given,
    /// then the thumbnails. A name can repeat; the file is then written once.
    #[must_use]
    pub fn names(&self, boxes: &[[f64; 4]]) -> Vec<String> {
        let plain = boxes
            .iter()
            .filter(|_| self.crops)
            .map(|b| crop_name(*b, 0.0, 0, 0));
        let cuts = self
            .cuts
            .iter()
            .map(|c| crop_name(c.bbox, c.pad, c.min_side, c.max_side));
        let thumbs = self.renditions.iter().map(rendition_file_name);
        plain.chain(cuts).chain(thumbs).collect()
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha256_hex(text: &str, chars: usize) -> String {
    let mut full = hex(&Sha256::digest(text.as_bytes()));
    full.truncate(chars);
    full
}

/// The first 16 hex characters of the SHA-256 of `x1:y1:x2:y2`, each coordinate of the normalised
/// box written with exactly four decimals. The coordinates are finite.
#[must_use]
pub fn box_id(bbox: [f64; 4]) -> String {
    let [x1, y1, x2, y2] = bbox;
    sha256_hex(&format!("{x1:.4}:{y1:.4}:{x2:.4}:{y2:.4}"), 16)
}

/// `0` for the plain crop (no padding, no size bound), else the first 8 hex characters of the
/// SHA-256 of the three numbers as JSON with sorted keys, written as Python writes them.
#[must_use]
pub fn variant(pad: f64, min_side: u32, max_side: u32) -> String {
    if pad == 0.0 && min_side == 0 && max_side == 0 {
        return PLAIN_VARIANT.to_owned();
    }
    let text = format!(
        "{{\"max_side\": {max_side}, \"min_side\": {min_side}, \"pad\": {}}}",
        repr_float(pad)
    );
    sha256_hex(&text, 8)
}

/// The file name of a crop: `<box id>_<variant>.jpg`.
#[must_use]
pub fn crop_name(bbox: [f64; 4], pad: f64, min_side: u32, max_side: u32) -> String {
    format!("{}_{}.jpg", box_id(bbox), variant(pad, min_side, max_side))
}

/// The file name of a thumbnail: `<name>.jpg`.
#[must_use]
pub fn rendition_file_name(rendition: &Rendition) -> String {
    format!("{}.jpg", rendition.name)
}

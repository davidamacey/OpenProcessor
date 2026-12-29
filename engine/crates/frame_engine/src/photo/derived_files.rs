//! Derived files of one photo: what the engine is asked to write and the rule that names each
//! file. The names are the key rule of `src/domain/derived_keys.py`; `contracts/json/
//! derived_key_cases.json` holds the two to it case by case (`tests/derived_key_cases.rs`).
//!
//! It holds the store handle, the pure naming functions and the one write of a derived file
//! ([`DerivedStore::write`]); which files a photo makes is the photo flow's (`derived_flow.rs`).

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use gpu_frame::Chroma;
use op_config::Env;
use op_storage::derived::Derived;
use op_storage::durable::{Durable, STORAGE_URL_KEY};
use op_storage::error::{KeyError, StorageError};
use op_storage::keys::{DerivedKind, ImageId, ProjectId, StorageKey};
use op_storage::local::LocalRoots;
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

/// The JPEG settings of the thumbnails of one request (`derived.jpeg_class`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum JpegClass {
    /// A photo's thumbnails: each rendition's own quality, 4:2:0 chroma.
    #[default]
    Photo,
    /// A video's poster: [`POSTER_QUALITY`] and 4:4:4 chroma, so the poster keeps the colour of the
    /// frame it was cut from.
    Poster,
}

/// The JPEG quality of a [`JpegClass::Poster`] rendition.
pub const POSTER_QUALITY: u8 = 90;

impl JpegClass {
    /// The class called `name` on the wire (`photo`, `poster`).
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "photo" => Some(Self::Photo),
            "poster" => Some(Self::Poster),
            _ => None,
        }
    }

    /// The JPEG quality of `rendition` in this class.
    #[must_use]
    pub const fn quality(self, rendition: &Rendition) -> u8 {
        match self {
            Self::Photo => rendition.quality,
            Self::Poster => POSTER_QUALITY,
        }
    }

    /// The chroma subsampling of this class.
    #[must_use]
    pub const fn chroma(self) -> Chroma {
        match self {
            Self::Photo => Chroma::Yuv420,
            Self::Poster => Chroma::Yuv444,
        }
    }
}

/// The store the engine writes derived files to: the durable store and the derived-file view of
/// it. The engine only writes, so the view has no read cache.
#[derive(Debug)]
pub struct DerivedStore {
    /// The derived files of [`DerivedStore::durable`].
    pub derived: Derived,
    /// The durable store (`OP_STORAGE_URL`).
    pub durable: Durable,
}

/// The settings that name the engine's two read roots, which the store is built beside.
const LANDING_ROOT: &str = "OP_FRAME_ENGINE_LANDING_ROOT";
const SOURCE_ROOT: &str = "OP_FRAME_ENGINE_SOURCE_ROOT";

impl DerivedStore {
    /// The store over `durable`.
    #[must_use]
    pub fn new(durable: Durable) -> Self {
        Self {
            derived: Derived::new(durable.clone(), None),
            durable,
        }
    }

    /// The store `OP_STORAGE_URL` names, built once at the start; `None` when it is unset (the
    /// engine then refuses every request that carries `derived`). `Durable` takes the landing and
    /// source roots only to tell whether a landed photo can be linked, which the engine never
    /// asks, but it needs both, so a set URL with either root unset is refused.
    ///
    /// # Errors
    ///
    /// The text naming the setting: a root that is unset or not a directory, or a URL the store
    /// cannot be built from (a missing directory, another scheme).
    pub fn from_settings(
        env: &Env,
        landing: Option<&Path>,
        sources: Option<&Path>,
    ) -> Result<Option<Arc<Self>>, String> {
        if !env.is_set(STORAGE_URL_KEY) {
            return Ok(None);
        }
        let (Some(landing), Some(sources)) = (landing, sources) else {
            return Err(format!(
                "{STORAGE_URL_KEY} is set, so {LANDING_ROOT} and {SOURCE_ROOT} must be set too"
            ));
        };
        let roots = LocalRoots::new(landing, sources).map_err(|e| e.to_string())?;
        let durable = Durable::from_settings(env, &roots).map_err(|e| e.to_string())?;
        Ok(Some(Arc::new(Self::new(durable))))
    }

    /// Write one derived file of the request's photo under `kind`, unless it is already there:
    /// a file named by its content (box and variant) or by its rendition holds the same bytes
    /// whenever it is made, so an existing one is left alone. The write itself is
    /// [`Derived::put`]: a staging file moved into place, synced, so a reader never sees half a file.
    ///
    /// # Errors
    ///
    /// [`WriteError::Key`] when the name or the request's parts do not make a store key,
    /// [`WriteError::Store`] when the store fails (the photo then answers `derived_failed`).
    pub async fn write(
        &self,
        request: &DerivedRequest,
        kind: DerivedKind,
        name: &str,
        bytes: Bytes,
    ) -> Result<(), WriteError> {
        let key = StorageKey::derived(request.project, kind, &request.image, name)?;
        if self.durable.exists(&key).await? {
            return Ok(());
        }
        self.derived.put(&key, bytes).await?;
        Ok(())
    }
}

/// Why a derived file was not written.
#[derive(Debug)]
pub enum WriteError {
    /// The name or the request's parts do not make a store key (`bad_key`).
    Key(KeyError),
    /// The store failed to answer or to write (`derived_write_failed`).
    Store(StorageError),
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Key(e) => write!(f, "bad_key: {e}"),
            Self::Store(e) => write!(f, "derived_write_failed: {e}"),
        }
    }
}

impl std::error::Error for WriteError {}

impl From<KeyError> for WriteError {
    fn from(e: KeyError) -> Self {
        Self::Key(e)
    }
}

impl From<StorageError> for WriteError {
    fn from(e: StorageError) -> Self {
        Self::Store(e)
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
    /// The JPEG settings of the thumbnails.
    pub jpeg: JpegClass,
}

impl DerivedRequest {
    /// Whether the request asks for a cut or a thumbnail, work a plan with no branch may carry.
    #[must_use]
    pub fn has_work(&self) -> bool {
        !self.cuts.is_empty() || !self.renditions.is_empty()
    }

    /// The files this request writes for a photo whose detected or stored boxes are `boxes`, each
    /// with its kind: the plain crops in box order (when `crops`), then the cuts in the order
    /// given, then the thumbnails. A name can repeat; the file is then written once.
    #[must_use]
    pub fn files(&self, boxes: &[[f64; 4]]) -> Vec<(DerivedKind, String)> {
        let crop = |name| (DerivedKind::Crops, name);
        let plain = boxes
            .iter()
            .filter(|_| self.crops)
            .map(|b| crop(crop_name(*b, 0.0, 0, 0)));
        let cuts = self
            .cuts
            .iter()
            .map(|c| crop(crop_name(c.bbox, c.pad, c.min_side, c.max_side)));
        let thumbs = self
            .renditions
            .iter()
            .map(|r| (DerivedKind::Thumbs, rendition_file_name(r)));
        plain.chain(cuts).chain(thumbs).collect()
    }

    /// The names of [`DerivedRequest::files`], in the same order.
    #[must_use]
    pub fn names(&self, boxes: &[[f64; 4]]) -> Vec<String> {
        self.files(boxes)
            .into_iter()
            .map(|(_, name)| name)
            .collect()
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn sha256_hex(text: &str, chars: usize) -> String {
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

#[cfg(test)]
#[path = "derived_files_tests.rs"]
mod tests;

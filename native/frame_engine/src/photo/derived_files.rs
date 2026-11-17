//! Derived files of one photo: what the engine is asked to write and the rule that names each
//! file. The names are the key rule of `src/domain/derived_keys.py`; `contracts/json/
//! derived_key_cases.json` holds the two to it case by case (`tests/derived_key_cases.rs`).
//!
//! This module only names things: it holds the store handle and the pure naming functions. The
//! writes are the photo flow's.

use std::path::Path;
use std::sync::Arc;

use op_config::Env;
use op_storage::derived::Derived;
use op_storage::durable::{Durable, STORAGE_URL_KEY};
use op_storage::keys::{ImageId, ProjectId};
use op_storage::local::LocalRoots;
use sha2::{Digest, Sha256};

use crate::pyfmt::repr_float;

/// Largest `pad` of a cut, as a share of the box.
pub const MAX_PAD: f64 = 2.0;
/// Largest `min_side` or `max_side` of a cut, in pixels.
pub const MAX_SIDE: u32 = 4096;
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

#[cfg(test)]
mod tests {
    use super::*;

    struct Dirs {
        _root: tempfile::TempDir,
        store: std::path::PathBuf,
        landing: std::path::PathBuf,
        sources: std::path::PathBuf,
    }

    fn dirs() -> Dirs {
        let root = tempfile::tempdir().expect("a directory");
        let make = |name: &str| {
            let dir = root.path().join(name);
            std::fs::create_dir(&dir).expect("made");
            dir
        };
        Dirs {
            store: make("store"),
            landing: make("landing"),
            sources: make("sources"),
            _root: root,
        }
    }

    fn env_of(store: &Path) -> Env {
        Env::from_pairs([(STORAGE_URL_KEY, format!("file://{}", store.display()))])
    }

    #[test]
    fn with_no_storage_url_the_engine_has_no_store() {
        let d = dirs();
        let built =
            DerivedStore::from_settings(&Env::default(), Some(&d.landing), Some(&d.sources));
        assert!(matches!(built, Ok(None)));
    }

    #[test]
    fn a_storage_url_with_a_root_unset_is_refused_naming_both_variables() {
        let d = dirs();
        for (landing, sources) in [
            (None, Some(d.sources.as_path())),
            (Some(d.landing.as_path()), None),
            (None, None),
        ] {
            let err = DerivedStore::from_settings(&env_of(&d.store), landing, sources)
                .expect_err("refused");
            assert!(
                err.contains(LANDING_ROOT) && err.contains(SOURCE_ROOT),
                "{err}"
            );
        }
    }

    #[test]
    fn a_missing_store_directory_or_root_refuses_the_start() {
        let d = dirs();
        let gone = d.store.join("not_here");
        let err = DerivedStore::from_settings(&env_of(&gone), Some(&d.landing), Some(&d.sources))
            .expect_err("refused");
        assert!(err.contains("not_here"), "{err}");
        let err = DerivedStore::from_settings(
            &env_of(&d.store),
            Some(&d.landing.join("nope")),
            Some(&d.sources),
        )
        .expect_err("refused");
        assert!(err.contains("nope"), "{err}");
    }

    #[test]
    fn a_good_url_builds_the_store_once() {
        let d = dirs();
        let built =
            DerivedStore::from_settings(&env_of(&d.store), Some(&d.landing), Some(&d.sources))
                .expect("built");
        assert!(built.is_some());
    }
}

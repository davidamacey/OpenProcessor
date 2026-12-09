//! The settings of the in-process models (plan sections 6.3 and 6.5), read with the engine's other
//! `OP_FRAME_ENGINE_*` settings by [`crate::settings::Settings`]: which model families run in this
//! process while the families are gated, where their files are, the precision of the YOLO
//! detectors, how much card memory stays out of the ledger and which models load at start.
//!
//! A value that is set but malformed or out of range refuses the start, as every other setting.

use std::collections::BTreeSet;
use std::path::PathBuf;

use super::families::Family;
use crate::pyfmt::repr_str;
use crate::settings::{Env, SettingsError, refuse};

const NATIVE_FAMILIES: &str = "OP_FRAME_ENGINE_NATIVE_FAMILIES";
const YOLO_PRECISION: &str = "OP_FRAME_ENGINE_YOLO_PRECISION";
const FACES_PRECISION: &str = "OP_FRAME_ENGINE_FACES_PRECISION";
const MODEL_DIR: &str = "OP_FRAME_ENGINE_MODEL_DIR";
const PRELOAD: &str = "OP_FRAME_ENGINE_PRELOAD";
const VRAM_RESERVE_MIB: &str = "OP_FRAME_ENGINE_VRAM_RESERVE_MIB";

/// The longest model name, as Triton's repository directories are named.
const MAX_NAME_LEN: usize = 128;

/// The precision the face networks (the SCRFD detector and the ArcFace recogniser) run at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FacesPrecision {
    /// FP16 on a card of compute capability 8.0 or newer (the tensor-core convolution needs it) and
    /// FP32 on an older one: the default.
    #[default]
    Auto,
    /// FP32 everywhere.
    Fp32,
    /// FP16; a card below compute capability 8.0 refuses the model.
    Fp16,
}

/// What an unset variable means and what a set one may be.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeSettings {
    /// `OP_FRAME_ENGINE_NATIVE_FAMILIES`: the families the in-process runtime serves (`yolo`, `pe`,
    /// `clip`, `plate`, `faces`, `ocr`); every model of another family goes to the model server
    /// ([`crate::models::Routed`]). Only while the families are gated: the switch retires the
    /// setting. In the order of [`Family::ALL`], no duplicates.
    pub families: Vec<Family>,
    /// `OP_FRAME_ENGINE_YOLO_PRECISION`: `fp32` (the default) or `fp16`; an FP16 batch that
    /// overflows is rerun in FP32 and counted.
    pub yolo_fp16: bool,
    /// `OP_FRAME_ENGINE_FACES_PRECISION`: `auto` (the default: FP16 on compute capability 8.0 and
    /// newer, FP32 below), `fp32` or `fp16`; an FP16 batch that overflows is rerun in FP32 and
    /// counted.
    pub faces_precision: FacesPrecision,
    /// `OP_FRAME_ENGINE_MODEL_DIR`: the repository the in-process models load
    /// `<name>/<version>/model.safetensors` and `model.json` from. Absolute.
    pub model_dir: Option<PathBuf>,
    /// `OP_FRAME_ENGINE_VRAM_RESERVE_MIB`: card memory left out of the ledger, for the CUDA
    /// context, the libraries' workspaces and what the other processes of the card grow into.
    pub vram_reserve_mib: u32,
    /// `OP_FRAME_ENGINE_PRELOAD`: the models loaded before the engine serves, in this order, as
    /// Triton's `--load-model` loads them in explicit mode. A model that is refused (unknown, no
    /// native family, over the ledger) refuses the start with the reason. Needs `MODEL_DIR`.
    pub preload: Vec<String>,
}

impl Default for NativeSettings {
    fn default() -> Self {
        Self {
            families: Vec::new(),
            yolo_fp16: false,
            faces_precision: FacesPrecision::Auto,
            model_dir: None,
            vram_reserve_mib: 1024,
            preload: Vec::new(),
        }
    }
}

impl NativeSettings {
    /// The settings of `env`.
    ///
    /// # Errors
    ///
    /// A value is malformed or out of range, a family is unknown, or families are named without a
    /// directory to load their models from.
    pub(crate) fn read(env: &Env<'_>) -> Result<Self, SettingsError> {
        let d = Self::default();
        let families = read_families(env)?;
        let model_dir = read_model_dir(env)?;
        if !families.is_empty() && model_dir.is_none() {
            return refuse(format!(
                "{NATIVE_FAMILIES} names {} family(ies) but {MODEL_DIR} is not set: the engine \
                 would have no files to load their models from",
                families.len()
            ));
        }
        let preload = read_preload(env)?;
        if !preload.is_empty() && model_dir.is_none() {
            return refuse(format!(
                "{PRELOAD} names {} model(s) but {MODEL_DIR} is not set: the engine would have \
                 no repository to load them from",
                preload.len()
            ));
        }
        Ok(Self {
            families,
            yolo_fp16: read_precision(env)?,
            faces_precision: read_faces_precision(env)?,
            preload,
            model_dir,
            vram_reserve_mib: env.int(VRAM_RESERVE_MIB, d.vram_reserve_mib, 0, 65_536)?,
        })
    }
}

/// A model's repository name: letters, digits, `_`, `-` and `.`, not starting with a separator.
pub(crate) fn valid_name(name: &str) -> bool {
    name.len() <= MAX_NAME_LEN
        && name.starts_with(|c: char| c.is_ascii_alphanumeric())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

fn read_families(env: &Env<'_>) -> Result<Vec<Family>, SettingsError> {
    let Some(raw) = env.raw(NATIVE_FAMILIES) else {
        return Ok(Vec::new());
    };
    let known = || Family::ALL.map(Family::name).join(", ");
    let mut chosen = BTreeSet::new();
    for part in raw.split(',') {
        let name = part.trim();
        if name.is_empty() {
            return refuse(format!(
                "{NATIVE_FAMILIES}={}: an empty entry; a comma-separated list of families ({})",
                repr_str(&raw),
                known()
            ));
        }
        let Some(family) = Family::parse(name) else {
            return refuse(format!(
                "{NATIVE_FAMILIES}: {}: not a family of the in-process runtime ({})",
                repr_str(name),
                known()
            ));
        };
        if !chosen.insert(family) {
            return refuse(format!(
                "{NATIVE_FAMILIES}: {} is listed twice",
                repr_str(name)
            ));
        }
    }
    Ok(chosen.into_iter().collect())
}

fn read_preload(env: &Env<'_>) -> Result<Vec<String>, SettingsError> {
    let Some(raw) = env.raw(PRELOAD) else {
        return Ok(Vec::new());
    };
    let mut names: Vec<String> = Vec::new();
    for part in raw.split(',') {
        let name = part.trim();
        if !valid_name(name) {
            return refuse(format!(
                "{PRELOAD}={}: {} is not a model name (letters, digits, `_`, `-` and `.`)",
                repr_str(&raw),
                repr_str(name)
            ));
        }
        if names.iter().any(|n| n == name) {
            return refuse(format!("{PRELOAD}: {} is listed twice", repr_str(name)));
        }
        names.push(name.to_owned());
    }
    Ok(names)
}

fn read_precision(env: &Env<'_>) -> Result<bool, SettingsError> {
    match env.raw(YOLO_PRECISION).as_deref().map(str::trim) {
        None | Some("fp32") => Ok(false),
        Some("fp16") => Ok(true),
        Some(other) => refuse(format!(
            "{YOLO_PRECISION}={}: `fp32` or `fp16`",
            repr_str(other)
        )),
    }
}

fn read_faces_precision(env: &Env<'_>) -> Result<FacesPrecision, SettingsError> {
    match env.raw(FACES_PRECISION).as_deref().map(str::trim) {
        None | Some("auto") => Ok(FacesPrecision::Auto),
        Some("fp32") => Ok(FacesPrecision::Fp32),
        Some("fp16") => Ok(FacesPrecision::Fp16),
        Some(other) => refuse(format!(
            "{FACES_PRECISION}={}: `auto`, `fp32` or `fp16`",
            repr_str(other)
        )),
    }
}

fn read_model_dir(env: &Env<'_>) -> Result<Option<PathBuf>, SettingsError> {
    let Some(raw) = env.raw(MODEL_DIR) else {
        return Ok(None);
    };
    let path = PathBuf::from(&raw);
    if !path.is_absolute() {
        return refuse(format!(
            "{MODEL_DIR}={}: an absolute path (the engine's working directory is not a contract)",
            repr_str(&raw)
        ));
    }
    Ok(Some(path))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn read(vars: &[(&str, &str)]) -> Result<NativeSettings, String> {
        let map: HashMap<String, String> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        let lookup = move |name: &str| map.get(name).cloned();
        NativeSettings::read(&Env(&lookup)).map_err(|e| e.to_string())
    }

    #[test]
    fn unset_means_no_native_families_and_the_defaults() {
        let s = read(&[]).expect("defaults");
        assert_eq!(s, NativeSettings::default());
        assert_eq!(
            (s.families.len(), s.yolo_fp16, s.vram_reserve_mib),
            (0, false, 1024)
        );
    }

    #[test]
    fn the_faces_precision_is_auto_until_it_is_named_and_a_bad_one_is_refused() {
        assert_eq!(
            read(&[]).expect("reads").faces_precision,
            FacesPrecision::Auto
        );
        for (text, want) in [
            ("auto", FacesPrecision::Auto),
            ("fp32", FacesPrecision::Fp32),
            (" fp16 ", FacesPrecision::Fp16),
        ] {
            let s = read(&[(FACES_PRECISION, text)]).expect("reads");
            assert_eq!(s.faces_precision, want, "{text}");
        }
        let why = read(&[(FACES_PRECISION, "int8")]).expect_err("refused");
        assert!(why.contains(FACES_PRECISION), "{why}");
        // The YOLO setting does not move it.
        let s = read(&[(YOLO_PRECISION, "fp16")]).expect("reads");
        assert_eq!(s.faces_precision, FacesPrecision::Auto);
    }

    #[test]
    fn the_family_list_is_trimmed_ordered_and_needs_its_directory() {
        let s =
            read(&[(NATIVE_FAMILIES, " ocr , pe,yolo "), (MODEL_DIR, "/models")]).expect("reads");
        assert_eq!(s.families, [Family::Yolo, Family::Pe, Family::Ocr]);
        assert_eq!(s.model_dir, Some(PathBuf::from("/models")));
        let why = read(&[(NATIVE_FAMILIES, "pe")]).expect_err("no directory");
        assert!(why.contains(MODEL_DIR), "{why}");
    }

    #[test]
    fn an_unknown_or_repeated_family_is_refused_naming_the_variable_and_the_known_ones() {
        let dir = (MODEL_DIR, "/models");
        for (list, want) in [
            ("pe,,faces", "an empty entry"),
            ("pe,", "an empty entry"),
            ("triton", "not a family"),
            ("yolo26", "not a family"),
            ("pe,faces,pe", "listed twice"),
        ] {
            let why = read(&[(NATIVE_FAMILIES, list), dir]).expect_err(list);
            assert!(
                why.contains(NATIVE_FAMILIES) && why.contains(want),
                "{list}: {why}"
            );
        }
        let why = read(&[(NATIVE_FAMILIES, "triton"), dir]).expect_err("unknown");
        assert!(why.contains("yolo, pe, clip, plate, faces, ocr"), "{why}");
    }

    #[test]
    fn the_preload_list_is_trimmed_ordered_and_needs_its_directory() {
        let s = read(&[
            (PRELOAD, " yolov11_small_trt_end2end , pe_crop_encoder"),
            (MODEL_DIR, "/models"),
        ])
        .expect("reads");
        assert_eq!(s.preload, ["yolov11_small_trt_end2end", "pe_crop_encoder"]);
        assert!(read(&[]).expect("defaults").preload.is_empty());
        let why = read(&[(PRELOAD, "pe_crop_encoder")]).expect_err("no directory");
        assert!(why.contains(MODEL_DIR), "{why}");
    }

    #[test]
    fn a_preload_entry_that_is_no_model_name_or_is_repeated_is_refused() {
        let dir = (MODEL_DIR, "/models");
        for (list, want) in [
            ("a,,b", "not a model name"),
            ("a,", "not a model name"),
            ("../etc", "not a model name"),
            ("a b", "not a model name"),
            ("a,b,a", "listed twice"),
        ] {
            let why = read(&[(PRELOAD, list), dir]).expect_err(list);
            assert!(why.contains(PRELOAD) && why.contains(want), "{list}: {why}");
        }
    }

    #[test]
    fn the_yolo_precision_is_fp32_or_fp16() {
        assert!(!read(&[(YOLO_PRECISION, "fp32")]).expect("reads").yolo_fp16);
        assert!(read(&[(YOLO_PRECISION, "fp16")]).expect("reads").yolo_fp16);
        let why = read(&[(YOLO_PRECISION, "int8")]).expect_err("refused");
        assert!(why.contains(YOLO_PRECISION), "{why}");
    }

    #[test]
    fn the_directory_must_be_absolute() {
        let why = read(&[(MODEL_DIR, "models")]).expect_err("relative");
        assert!(why.contains(MODEL_DIR) && why.contains("absolute"), "{why}");
        assert_eq!(
            read(&[(MODEL_DIR, "/srv/models")])
                .expect("absolute")
                .model_dir,
            Some(PathBuf::from("/srv/models"))
        );
    }

    #[test]
    fn the_reserve_is_ranged() {
        let s = read(&[(VRAM_RESERVE_MIB, "0")]).expect("edges");
        assert_eq!(s.vram_reserve_mib, 0);
        for (name, value) in [
            (VRAM_RESERVE_MIB, "-1"),
            (VRAM_RESERVE_MIB, "65537"),
            (VRAM_RESERVE_MIB, "lots"),
        ] {
            let why = read(&[(name, value)]).expect_err(value);
            assert!(why.contains(name), "{name}={value}: {why}");
        }
    }
}

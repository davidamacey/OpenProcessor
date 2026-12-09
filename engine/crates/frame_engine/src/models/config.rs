//! The settings of the in-process models (plan sections 6.3 and 6.5), read with the engine's other
//! `OP_FRAME_ENGINE_*` settings by [`crate::settings::Settings`]: which models run in this process
//! while the families are gated, where their files are, how much card memory stays out of the
//! ledger and how many scratch slots the arena serves.
//!
//! A value that is set but malformed or out of range refuses the start, as every other setting.

use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::pyfmt::repr_str;
use crate::settings::{Env, SettingsError, refuse};

const NATIVE_MODELS: &str = "OP_FRAME_ENGINE_NATIVE_MODELS";
const MODEL_DIR: &str = "OP_FRAME_ENGINE_MODEL_DIR";
const VRAM_RESERVE_MIB: &str = "OP_FRAME_ENGINE_VRAM_RESERVE_MIB";
const SCRATCH_SLOTS: &str = "OP_FRAME_ENGINE_SCRATCH_SLOTS";

/// The most models the list may name (the repository is a few dozen at most).
const MAX_MODELS: usize = 64;
/// The longest model name, as Triton's repository directories are named.
const MAX_NAME_LEN: usize = 128;

/// What an unset variable means and what a set one may be.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeSettings {
    /// `OP_FRAME_ENGINE_NATIVE_MODELS`: the models the in-process runtime serves; every other
    /// model goes to the model server ([`crate::models::Routed`]). Only while the families are
    /// gated: the switch retires the setting. Sorted, no duplicates.
    pub models: Vec<String>,
    /// `OP_FRAME_ENGINE_MODEL_DIR`: the repository the in-process models load
    /// `<name>/<version>/model.safetensors` and `model.json` from. Absolute.
    pub model_dir: Option<PathBuf>,
    /// `OP_FRAME_ENGINE_VRAM_RESERVE_MIB`: card memory left out of the ledger, for the CUDA
    /// context, the libraries' workspaces and what the other processes of the card grow into.
    pub vram_reserve_mib: u32,
    /// `OP_FRAME_ENGINE_SCRATCH_SLOTS`: concurrent forward passes the scratch arena serves; one
    /// serialises every model on the card.
    pub scratch_slots: u32,
}

impl Default for NativeSettings {
    fn default() -> Self {
        Self {
            models: Vec::new(),
            model_dir: None,
            vram_reserve_mib: 1024,
            scratch_slots: 2,
        }
    }
}

impl NativeSettings {
    /// The four settings of `env`.
    ///
    /// # Errors
    ///
    /// A value is malformed or out of range, or models are named without a directory to load them
    /// from.
    pub(crate) fn read(env: &Env<'_>) -> Result<Self, SettingsError> {
        let d = Self::default();
        let models = read_models(env)?;
        let model_dir = read_model_dir(env)?;
        if !models.is_empty() && model_dir.is_none() {
            return refuse(format!(
                "{NATIVE_MODELS} names {} model(s) but {MODEL_DIR} is not set: the engine would \
                 have no files to load them from",
                models.len()
            ));
        }
        Ok(Self {
            models,
            model_dir,
            vram_reserve_mib: env.int(VRAM_RESERVE_MIB, d.vram_reserve_mib, 0, 65_536)?,
            scratch_slots: env.int(SCRATCH_SLOTS, d.scratch_slots, 1, 16)?,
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

fn read_models(env: &Env<'_>) -> Result<Vec<String>, SettingsError> {
    let Some(raw) = env.raw(NATIVE_MODELS) else {
        return Ok(Vec::new());
    };
    let mut names = BTreeSet::new();
    for part in raw.split(',') {
        let name = part.trim();
        if name.is_empty() {
            return refuse(format!(
                "{NATIVE_MODELS}={}: an empty entry; a comma-separated list of model names",
                repr_str(&raw)
            ));
        }
        if !valid_name(name) {
            return refuse(format!(
                "{NATIVE_MODELS}: {}: not a model name (letters, digits, `_`, `-` and `.`, at most \
                 {MAX_NAME_LEN} characters)",
                repr_str(name)
            ));
        }
        if !names.insert(name.to_owned()) {
            return refuse(format!(
                "{NATIVE_MODELS}: {} is listed twice",
                repr_str(name)
            ));
        }
    }
    if names.len() > MAX_MODELS {
        return refuse(format!(
            "{NATIVE_MODELS}: {} models; at most {MAX_MODELS}",
            names.len()
        ));
    }
    Ok(names.into_iter().collect())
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
    fn unset_means_no_native_models_and_the_defaults() {
        let s = read(&[]).expect("defaults");
        assert_eq!(s, NativeSettings::default());
        assert_eq!(
            (s.models.len(), s.vram_reserve_mib, s.scratch_slots),
            (0, 1024, 2)
        );
    }

    #[test]
    fn the_model_list_is_trimmed_sorted_and_needs_its_directory() {
        let s = read(&[
            (NATIVE_MODELS, " yolo11n_end2end , pe_core.336,a-b "),
            (MODEL_DIR, "/models"),
        ])
        .expect("reads");
        assert_eq!(s.models, ["a-b", "pe_core.336", "yolo11n_end2end"]);
        assert_eq!(s.model_dir, Some(PathBuf::from("/models")));
        let why = read(&[(NATIVE_MODELS, "det")]).expect_err("no directory");
        assert!(why.contains(MODEL_DIR), "{why}");
    }

    #[test]
    fn a_bad_list_is_refused_naming_the_variable() {
        let dir = (MODEL_DIR, "/models");
        for (list, want) in [
            ("a,,b", "an empty entry"),
            ("a,", "an empty entry"),
            ("a b", "not a model name"),
            ("../x", "not a model name"),
            ("-x", "not a model name"),
            ("a/b", "not a model name"),
            ("a,b,a", "listed twice"),
        ] {
            let why = read(&[(NATIVE_MODELS, list), dir]).expect_err(list);
            assert!(
                why.contains(NATIVE_MODELS) && why.contains(want),
                "{list}: {why}"
            );
        }
        let long = "x".repeat(MAX_NAME_LEN + 1);
        assert!(read(&[(NATIVE_MODELS, &long), dir]).is_err());
        let many: Vec<String> = (0..=MAX_MODELS).map(|i| format!("m{i}")).collect();
        let why = read(&[(NATIVE_MODELS, &many.join(",")), dir]).expect_err("too many");
        assert!(why.contains("at most 64"), "{why}");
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
    fn the_reserve_and_the_slots_are_ranged() {
        let s = read(&[(VRAM_RESERVE_MIB, "0"), (SCRATCH_SLOTS, "16")]).expect("edges");
        assert_eq!((s.vram_reserve_mib, s.scratch_slots), (0, 16));
        for (name, value) in [
            (VRAM_RESERVE_MIB, "-1"),
            (VRAM_RESERVE_MIB, "65537"),
            (VRAM_RESERVE_MIB, "lots"),
            (SCRATCH_SLOTS, "0"),
            (SCRATCH_SLOTS, "17"),
        ] {
            let why = read(&[(name, value)]).expect_err(value);
            assert!(why.contains(name), "{name}={value}: {why}");
        }
    }
}

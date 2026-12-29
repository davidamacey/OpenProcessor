//! The settings of the in-process models (plan sections 6.3 and 6.5), read with the engine's other
//! `OP_FRAME_ENGINE_*` settings by [`crate::settings::Settings`]: where the models' files are, the
//! precision of the YOLO detectors, the face networks, the image encoders and the OCR networks, the
//! linear layers of the PE image encoder on the `rust` executor, how much card memory stays out of
//! the ledger and which models load at start.
//!
//! A value that is set but malformed or out of range refuses the start, as every other setting.

use std::path::PathBuf;

use gpu_nn::kernels::linear::Math;
use gpu_nn::net::fp16::Precision;

use super::executor::{ExecutorChoice, ExecutorChoices};
use super::families::Family;
use super::tile_table::TileTableFile;

use crate::pyfmt::repr_str;
use crate::settings::{Env, SettingsError, refuse};

const YOLO_PRECISION: &str = "OP_FRAME_ENGINE_YOLO_PRECISION";
const FACES_PRECISION: &str = "OP_FRAME_ENGINE_FACES_PRECISION";
const PE_PRECISION: &str = "OP_FRAME_ENGINE_PE_PRECISION";
const ENCODER_PRECISION: &str = "OP_FRAME_ENGINE_ENCODER_PRECISION";
const OCR_PRECISION: &str = "OP_FRAME_ENGINE_OCR_PRECISION";
const MODEL_DIR: &str = "OP_FRAME_ENGINE_MODEL_DIR";
const PRELOAD: &str = "OP_FRAME_ENGINE_PRELOAD";
const VRAM_RESERVE_MIB: &str = "OP_FRAME_ENGINE_VRAM_RESERVE_MIB";
const EXECUTOR: &str = "OP_FRAME_ENGINE_EXECUTOR";
const EXECUTOR_FAMILIES: &str = "OP_FRAME_ENGINE_EXECUTOR_FAMILIES";
const TRT_LIB_DIR: &str = "OP_FRAME_ENGINE_TRT_LIB_DIR";
pub(super) const TILE_TABLE: &str = "OP_FRAME_ENGINE_TILE_TABLE";

/// Where `libnvinfer.so.11` is opened when `OP_FRAME_ENGINE_TRT_LIB_DIR` is unset: the frame-engine
/// image's NVIDIA libraries (plan 09 section 7.2).
pub const TRT_LIB_DIR_DEFAULT: &str = "/opt/nvidia/lib";

/// The longest model name, which is also its directory's name in the repository.
const MAX_NAME_LEN: usize = 128;

/// The default of `OP_FRAME_ENGINE_YOLO_PRECISION`. `Auto` runs FP16 where the card has the
/// tensor-core convolution; the plan's fallback for a family that fails its COCO bars is `Fp32`
/// here, one line.
pub(crate) const YOLO_DEFAULT: PrecisionChoice = PrecisionChoice::Auto;

/// The precision a family of networks (the YOLO detectors, the SCRFD and ArcFace face networks)
/// is asked to run at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrecisionChoice {
    /// FP16 on a card of compute capability 8.0 or newer (the tensor-core convolution needs it) and
    /// FP32 on an older one.
    #[default]
    Auto,
    /// FP32 everywhere.
    Fp32,
    /// FP16; a card below compute capability 8.0 refuses the model.
    Fp16,
}

impl PrecisionChoice {
    /// The precision this choice means on a card of `capability` (major, minor). `auto` below 8.0
    /// is FP32 and says so, naming `what`; a named precision is not moved by the card.
    pub fn resolve(self, capability: (u32, u32), what: &str) -> Precision {
        match self {
            Self::Fp32 => Precision::Fp32,
            Self::Fp16 => Precision::Fp16,
            Self::Auto if capability.0 >= 8 => Precision::Fp16,
            Self::Auto => {
                tracing::info!(
                    "{what} stay FP32: compute capability {}.{} is below 8.0, which the FP16 tensor-core convolution needs",
                    capability.0,
                    capability.1
                );
                Precision::Fp32
            }
        }
    }
}

/// The precision choice of each family whose engine is one network writing rows: the image encoders
/// (PE and the MobileCLIP image tower) and the OCR networks with the plate reader. The TensorRT
/// executor runs them FP16 as an `AutoCast` engine; the `rust` executor runs the FP16 forms of the
/// `vit_rs` and `ppocr_rs` crates, by the rule of [`RowsPrecisions::on_rust`] (plan 09 section
/// 3.4). The text towers have no FP16 form and stay FP32 under every setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RowsPrecisions {
    /// `OP_FRAME_ENGINE_ENCODER_PRECISION`.
    pub encoder: PrecisionChoice,
    /// `OP_FRAME_ENGINE_OCR_PRECISION`.
    pub ocr: PrecisionChoice,
}

impl RowsPrecisions {
    /// The choice that applies to `family`; `None` for a family that has its own setting (the
    /// YOLO detectors, the face networks).
    #[must_use]
    pub fn of(self, family: Family) -> Option<PrecisionChoice> {
        match family {
            Family::Pe | Family::Clip | Family::Reid => Some(self.encoder),
            Family::Ocr | Family::Plate => Some(self.ocr),
            Family::Yolo | Family::Faces => None,
        }
    }

    /// The setting that chooses `family`'s precision, for a message that names it.
    #[must_use]
    pub fn setting(family: Family) -> Option<&'static str> {
        match family {
            Family::Pe | Family::Clip | Family::Reid => Some(ENCODER_PRECISION),
            Family::Ocr | Family::Plate => Some(OCR_PRECISION),
            Family::Yolo | Family::Faces => None,
        }
    }
}

/// The precision the linear layers of the PE image encoder multiply at. The encoder's other steps
/// (layer norm, GELU, rotary embedding, attention) are FP32 at every choice: they have no FP16
/// form, so there is no `fp16` here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatmulChoice {
    /// TF32 tensor cores on a card of compute capability 8.0 or newer (the cards that have them)
    /// and FP32 on an older one: the same card rule as [`PrecisionChoice::Auto`].
    #[default]
    Auto,
    /// FP32 multiplies: the exact forward the rung-3 parity judges.
    Fp32,
    /// TF32 multiplies with FP32 storage and accumulation; a card below compute capability 8.0
    /// refuses the model.
    Tf32,
}

impl MatmulChoice {
    /// The math this choice means on a card of `capability` (major, minor). `auto` below 8.0 is
    /// FP32 and says so, naming `what`; a named precision is not moved by the card.
    pub fn resolve(self, capability: (u32, u32), what: &str) -> Math {
        match self {
            Self::Fp32 => Math::Fp32,
            Self::Tf32 => Math::Tf32,
            Self::Auto if capability.0 >= 8 => Math::Tf32,
            Self::Auto => {
                tracing::info!(
                    "{what} stay FP32: compute capability {}.{} is below 8.0, which TF32 tensor cores need",
                    capability.0,
                    capability.1
                );
                Math::Fp32
            }
        }
    }
}

/// What an unset variable means and what a set one may be.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeSettings {
    /// `OP_FRAME_ENGINE_YOLO_PRECISION`: `auto` (the default: FP16 on compute capability 8.0 and
    /// newer, FP32 below), `fp32` or `fp16`; an FP16 batch that overflows is rerun in FP32 and
    /// counted.
    pub yolo_precision: PrecisionChoice,
    /// `OP_FRAME_ENGINE_FACES_PRECISION`: `auto` (the default: FP16 on compute capability 8.0 and
    /// newer, FP32 below), `fp32` or `fp16`; an FP16 batch that overflows is rerun in FP32 and
    /// counted.
    pub faces_precision: PrecisionChoice,
    /// `OP_FRAME_ENGINE_ENCODER_PRECISION`: the precision of the image encoders (PE and the MobileCLIP
    /// image tower; the text towers stay FP32): `auto` (the default: FP16 on compute capability
    /// 8.0 and newer, FP32 below), `fp32` or `fp16`. An FP16 image whose outputs hold a NaN or an
    /// infinity is rerun in FP32 and counted, on both executors. On the `rust` executor a named
    /// `fp16` on a card below 8.0 refuses the model, and at FP16 `PE_PRECISION` below names
    /// nothing (the rerun is the exact FP32 forward).
    pub encoder_precision: PrecisionChoice,
    /// `OP_FRAME_ENGINE_OCR_PRECISION`: the same for the PP-OCR detector and the plate reader. The
    /// PP-OCR recogniser stays FP32 under `auto` (its FP16 form reads 97.98% of lines the same,
    /// below the 99% bar) and runs FP16 only when `fp16` is named.
    pub ocr_precision: PrecisionChoice,
    /// `OP_FRAME_ENGINE_PE_PRECISION`: `auto` (the default: TF32 linear layers on compute
    /// capability 8.0 and newer, FP32 below), `fp32` or `tf32`. TF32 keeps FP32's exponent range,
    /// so no batch is rerun.
    pub pe_precision: MatmulChoice,
    /// `OP_FRAME_ENGINE_MODEL_DIR`: the repository the in-process models load
    /// `<name>/<version>/model.safetensors` and `model.json` from. Absolute.
    pub model_dir: Option<PathBuf>,
    /// `OP_FRAME_ENGINE_VRAM_RESERVE_MIB`: card memory left out of the ledger, for the CUDA
    /// context, the libraries' workspaces and what the other processes of the card grow into; every
    /// lease also keeps it free on the card itself, or the unfilled part of the frame pool where
    /// that is larger (`gpu_runtime::EvictingGovernor`).
    pub vram_reserve_mib: u32,
    /// `OP_FRAME_ENGINE_PRELOAD`: the models loaded before the engine serves, in this order, as
    /// an explicit `RepositoryModelLoad` of each would. A model that is refused (unknown, no
    /// of no family, over the ledger) refuses the start with the reason. Needs `MODEL_DIR`.
    pub preload: Vec<String>,
    /// `OP_FRAME_ENGINE_EXECUTOR` (`auto`, `rust` or `tensorrt`; default `auto`) and
    /// `OP_FRAME_ENGINE_EXECUTOR_FAMILIES` (`family=value`, comma separated, each family at most
    /// once): which executor runs each family's networks (plan 09 section 8). The text towers
    /// (`clip_text` architecture: `pe_text_encoder`, `mobileclip2_s2_text_encoder`) have no
    /// TensorRT form (the build requests no engine of them and they stay FP32), so they run on
    /// the `rust` executor under every value, `tensorrt` included, and the log says so once per
    /// load; a model that has neither form is still refused by name.
    pub executor: ExecutorChoices,
    /// `OP_FRAME_ENGINE_TRT_LIB_DIR`: where `libnvinfer.so.11` is opened. Absolute.
    pub trt_lib_dir: PathBuf,
    /// `OP_FRAME_ENGINE_TILE_TABLE`: the file of tile choices measured on the card
    /// ([`TileTableFile`]), for the FP16 convolutions of the `rust` executor's YOLO, face and OCR
    /// networks. Unset: the built-in rule. Absolute, read once at start; a file that cannot be
    /// read, is not a table or is of another card refuses the start.
    pub tile_table: Option<TileTableFile>,
}

impl Default for NativeSettings {
    fn default() -> Self {
        Self {
            yolo_precision: YOLO_DEFAULT,
            faces_precision: PrecisionChoice::Auto,
            encoder_precision: PrecisionChoice::Auto,
            ocr_precision: PrecisionChoice::Auto,
            pe_precision: MatmulChoice::Auto,
            model_dir: None,
            vram_reserve_mib: 1024,
            preload: Vec::new(),
            executor: ExecutorChoices::default(),
            trt_lib_dir: PathBuf::from(TRT_LIB_DIR_DEFAULT),
            tile_table: None,
        }
    }
}

impl NativeSettings {
    /// The precision choices of the one-network row families.
    #[must_use]
    pub fn rows_precisions(&self) -> RowsPrecisions {
        RowsPrecisions {
            encoder: self.encoder_precision,
            ocr: self.ocr_precision,
        }
    }

    /// The settings of `env`.
    ///
    /// # Errors
    ///
    /// A value is malformed or out of range, or models are named for the start without a
    /// directory to load them from.
    pub(crate) fn read(env: &Env<'_>) -> Result<Self, SettingsError> {
        let d = Self::default();
        let model_dir = read_model_dir(env)?;
        let preload = read_preload(env)?;
        if !preload.is_empty() && model_dir.is_none() {
            return refuse(format!(
                "{PRELOAD} names {} model(s) but {MODEL_DIR} is not set: the engine would have \
                 no repository to load them from",
                preload.len()
            ));
        }
        Ok(Self {
            yolo_precision: read_precision(env, YOLO_PRECISION, YOLO_DEFAULT)?,
            faces_precision: read_precision(env, FACES_PRECISION, PrecisionChoice::Auto)?,
            encoder_precision: read_precision(env, ENCODER_PRECISION, PrecisionChoice::Auto)?,
            ocr_precision: read_precision(env, OCR_PRECISION, PrecisionChoice::Auto)?,
            pe_precision: read_matmul(env, PE_PRECISION)?,
            preload,
            model_dir,
            vram_reserve_mib: env.int(VRAM_RESERVE_MIB, d.vram_reserve_mib, 0, 65_536)?,
            executor: read_executor(env)?,
            trt_lib_dir: read_absolute(env, TRT_LIB_DIR)?.unwrap_or(d.trt_lib_dir),
            tile_table: read_tile_table(env)?,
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

fn read_precision(
    env: &Env<'_>,
    name: &str,
    default: PrecisionChoice,
) -> Result<PrecisionChoice, SettingsError> {
    match env.raw(name).as_deref().map(str::trim) {
        None => Ok(default),
        Some("auto") => Ok(PrecisionChoice::Auto),
        Some("fp32") => Ok(PrecisionChoice::Fp32),
        Some("fp16") => Ok(PrecisionChoice::Fp16),
        Some(other) => refuse(format!(
            "{name}={}: `auto`, `fp32` or `fp16`",
            repr_str(other)
        )),
    }
}

fn read_matmul(env: &Env<'_>, name: &str) -> Result<MatmulChoice, SettingsError> {
    match env.raw(name).as_deref().map(str::trim) {
        None | Some("auto") => Ok(MatmulChoice::Auto),
        Some("fp32") => Ok(MatmulChoice::Fp32),
        Some("tf32") => Ok(MatmulChoice::Tf32),
        Some(other) => refuse(format!(
            "{name}={}: `auto`, `fp32` or `tf32`",
            repr_str(other)
        )),
    }
}

fn read_model_dir(env: &Env<'_>) -> Result<Option<PathBuf>, SettingsError> {
    read_absolute(env, MODEL_DIR)
}

fn read_absolute(env: &Env<'_>, name: &str) -> Result<Option<PathBuf>, SettingsError> {
    let Some(raw) = env.raw(name) else {
        return Ok(None);
    };
    let path = PathBuf::from(&raw);
    if !path.is_absolute() {
        return refuse(format!(
            "{name}={}: an absolute path (the engine's working directory is not a contract)",
            repr_str(&raw)
        ));
    }
    Ok(Some(path))
}

fn read_tile_table(env: &Env<'_>) -> Result<Option<TileTableFile>, SettingsError> {
    let Some(path) = read_absolute(env, TILE_TABLE)? else {
        return Ok(None);
    };
    match TileTableFile::read(path) {
        Ok(file) => Ok(Some(file)),
        Err(why) => refuse(why),
    }
}

const EXECUTOR_VALUES: &str = "`auto`, `rust` or `tensorrt`";

fn read_executor(env: &Env<'_>) -> Result<ExecutorChoices, SettingsError> {
    let default = match env.raw(EXECUTOR).as_deref().map(str::trim) {
        None => ExecutorChoice::Auto,
        Some(text) => match ExecutorChoice::parse(text) {
            Some(choice) => choice,
            None => return refuse(format!("{EXECUTOR}={}: {EXECUTOR_VALUES}", repr_str(text))),
        },
    };
    let mut families: Vec<(Family, ExecutorChoice)> = Vec::new();
    let Some(raw) = env.raw(EXECUTOR_FAMILIES) else {
        return Ok(ExecutorChoices { default, families });
    };
    let names = Family::ALL.map(Family::name).join("`, `");
    for part in raw.split(',') {
        let (family, value) = part.split_once('=').unwrap_or((part, ""));
        let (family, value) = (family.trim(), value.trim());
        let Some(f) = Family::named(family) else {
            return refuse(format!(
                "{EXECUTOR_FAMILIES}={}: {} is not a family (`{names}`)",
                repr_str(&raw),
                repr_str(family)
            ));
        };
        let Some(choice) = ExecutorChoice::parse(value) else {
            return refuse(format!(
                "{EXECUTOR_FAMILIES}={}: {family}={}: {EXECUTOR_VALUES}",
                repr_str(&raw),
                repr_str(value)
            ));
        };
        if families.iter().any(|(g, _)| *g == f) {
            return refuse(format!("{EXECUTOR_FAMILIES}: {family} is listed twice"));
        }
        families.push((f, choice));
    }
    Ok(ExecutorChoices { default, families })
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
    fn unset_means_the_defaults() {
        let s = read(&[]).expect("defaults");
        assert_eq!(s, NativeSettings::default());
        assert_eq!((s.yolo_precision, s.vram_reserve_mib), (YOLO_DEFAULT, 1024));
    }

    #[test]
    fn the_faces_precision_is_auto_until_it_is_named_and_a_bad_one_is_refused() {
        assert_eq!(
            read(&[]).expect("reads").faces_precision,
            PrecisionChoice::Auto
        );
        for (text, want) in [
            ("auto", PrecisionChoice::Auto),
            ("fp32", PrecisionChoice::Fp32),
            (" fp16 ", PrecisionChoice::Fp16),
        ] {
            let s = read(&[(FACES_PRECISION, text)]).expect("reads");
            assert_eq!(s.faces_precision, want, "{text}");
        }
        let why = read(&[(FACES_PRECISION, "int8")]).expect_err("refused");
        assert!(why.contains(FACES_PRECISION), "{why}");
        // The YOLO setting does not move it.
        let s = read(&[(YOLO_PRECISION, "fp16")]).expect("reads");
        assert_eq!(s.faces_precision, PrecisionChoice::Auto);
        let s = read(&[(FACES_PRECISION, "fp32")]).expect("reads");
        assert_eq!(s.yolo_precision, YOLO_DEFAULT);
    }

    /// The choice each of the four one-network families has under `env`.
    fn rows_of(env: &[(&str, &str)]) -> [Option<PrecisionChoice>; 4] {
        let rows = read(env).expect("reads").rows_precisions();
        [Family::Pe, Family::Clip, Family::Ocr, Family::Plate].map(|f| rows.of(f))
    }

    #[test]
    fn the_encoder_precision_moves_the_encoders_only() {
        let auto = Some(PrecisionChoice::Auto);
        assert_eq!(rows_of(&[]), [auto; 4]);
        for (text, want) in [
            ("fp32", PrecisionChoice::Fp32),
            (" fp16 ", PrecisionChoice::Fp16),
        ] {
            let got = rows_of(&[(ENCODER_PRECISION, text)]);
            assert_eq!(got, [Some(want), Some(want), auto, auto], "{text}");
        }
    }

    #[test]
    fn the_ocr_precision_moves_the_ocr_networks_and_the_plate_reader_only() {
        let auto = Some(PrecisionChoice::Auto);
        for (text, want) in [
            ("fp32", PrecisionChoice::Fp32),
            (" fp16 ", PrecisionChoice::Fp16),
        ] {
            let got = rows_of(&[(OCR_PRECISION, text)]);
            assert_eq!(got, [auto, auto, Some(want), Some(want)], "{text}");
        }
    }

    #[test]
    fn the_detectors_the_face_networks_and_the_pe_matmul_have_settings_of_their_own() {
        let s = read(&[(ENCODER_PRECISION, "fp16"), (OCR_PRECISION, "fp16")]).expect("reads");
        assert_eq!(s.yolo_precision, YOLO_DEFAULT);
        assert_eq!(s.faces_precision, PrecisionChoice::Auto);
        assert_eq!(s.pe_precision, MatmulChoice::Auto);
        let rows = s.rows_precisions();
        assert_eq!(
            (rows.of(Family::Yolo), rows.of(Family::Faces)),
            (None, None)
        );
    }

    #[test]
    fn a_bad_encoder_or_ocr_precision_is_refused_naming_it_and_its_choices() {
        for name in [ENCODER_PRECISION, OCR_PRECISION] {
            for bad in ["tf32", "int8"] {
                let why = read(&[(name, bad)]).expect_err(bad);
                assert!(why.contains(name), "{why}");
                assert!(why.contains("`auto`, `fp32` or `fp16`"), "{why}");
            }
        }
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
    fn the_yolo_precision_is_auto_fp32_or_fp16_and_a_bad_one_is_refused_with_its_choices() {
        assert_eq!(YOLO_DEFAULT, PrecisionChoice::Auto);
        for (text, want) in [
            ("auto", PrecisionChoice::Auto),
            ("fp32", PrecisionChoice::Fp32),
            (" fp16 ", PrecisionChoice::Fp16),
        ] {
            let s = read(&[(YOLO_PRECISION, text)]).expect("reads");
            assert_eq!(s.yolo_precision, want, "{text}");
        }
        let why = read(&[(YOLO_PRECISION, "int8")]).expect_err("refused");
        assert!(why.contains(YOLO_PRECISION), "{why}");
        assert!(why.contains("`auto`, `fp32` or `fp16`"), "{why}");
    }

    #[test]
    fn auto_is_fp32_on_compute_capability_7_5_and_fp16_on_8_6() {
        assert_eq!(PrecisionChoice::Auto.resolve((7, 5), "x"), Precision::Fp32);
        assert_eq!(PrecisionChoice::Auto.resolve((8, 0), "x"), Precision::Fp16);
        assert_eq!(PrecisionChoice::Auto.resolve((8, 6), "x"), Precision::Fp16);
        assert_eq!(PrecisionChoice::Auto.resolve((12, 0), "x"), Precision::Fp16);
        // A named precision is never moved by the card; an FP16 below 8.0 is refused at load.
        assert_eq!(PrecisionChoice::Fp32.resolve((8, 6), "x"), Precision::Fp32);
        assert_eq!(PrecisionChoice::Fp16.resolve((7, 5), "x"), Precision::Fp16);
    }

    #[test]
    fn the_pe_precision_is_auto_fp32_or_tf32_and_a_bad_one_is_refused_with_its_choices() {
        assert_eq!(read(&[]).expect("reads").pe_precision, MatmulChoice::Auto);
        for (text, want) in [
            ("auto", MatmulChoice::Auto),
            ("fp32", MatmulChoice::Fp32),
            (" tf32 ", MatmulChoice::Tf32),
        ] {
            let s = read(&[(PE_PRECISION, text)]).expect("reads");
            assert_eq!(s.pe_precision, want, "{text}");
        }
        // FP16 has no PE form (its linear, norm and attention steps are FP32 only), so it is
        // refused rather than quietly run as something else.
        for bad in ["fp16", "int8"] {
            let why = read(&[(PE_PRECISION, bad)]).expect_err(bad);
            assert!(why.contains(PE_PRECISION), "{why}");
            assert!(why.contains("`auto`, `fp32` or `tf32`"), "{why}");
        }
        // The other families' settings do not move it.
        let s = read(&[(YOLO_PRECISION, "fp32"), (FACES_PRECISION, "fp32")]).expect("reads");
        assert_eq!(s.pe_precision, MatmulChoice::Auto);
    }

    #[test]
    fn pe_auto_is_tf32_from_compute_capability_8_0_and_fp32_below() {
        assert_eq!(MatmulChoice::Auto.resolve((7, 5), "x"), Math::Fp32);
        assert_eq!(MatmulChoice::Auto.resolve((8, 0), "x"), Math::Tf32);
        assert_eq!(MatmulChoice::Auto.resolve((8, 6), "x"), Math::Tf32);
        assert_eq!(MatmulChoice::Auto.resolve((12, 0), "x"), Math::Tf32);
        // A named precision is never moved by the card.
        assert_eq!(MatmulChoice::Fp32.resolve((8, 6), "x"), Math::Fp32);
        assert_eq!(MatmulChoice::Tf32.resolve((8, 6), "x"), Math::Tf32);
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
    fn the_executor_is_auto_until_named_and_a_family_may_differ() {
        let d = read(&[]).expect("defaults");
        assert_eq!(d.executor, ExecutorChoices::default());
        assert_eq!(d.trt_lib_dir, PathBuf::from("/opt/nvidia/lib"));
        let s = read(&[
            (EXECUTOR, " rust "),
            (EXECUTOR_FAMILIES, "yolo=tensorrt, faces = auto"),
            (TRT_LIB_DIR, "/usr/lib/x86_64-linux-gnu"),
        ])
        .expect("reads");
        assert_eq!(s.executor.default, ExecutorChoice::Rust);
        assert_eq!(s.executor.of(Family::Yolo), ExecutorChoice::TensorRt);
        assert_eq!(s.executor.of(Family::Faces), ExecutorChoice::Auto);
        assert_eq!(s.executor.of(Family::Ocr), ExecutorChoice::Rust);
        assert_eq!(s.trt_lib_dir, PathBuf::from("/usr/lib/x86_64-linux-gnu"));
    }

    #[test]
    fn a_bad_executor_setting_refuses_the_start_naming_what_is_wrong() {
        for (name, value, want) in [
            (EXECUTOR, "gpu", "`auto`, `rust` or `tensorrt`"),
            (EXECUTOR_FAMILIES, "detector=rust", "not a family"),
            (
                EXECUTOR_FAMILIES,
                "yolo=gpu",
                "`auto`, `rust` or `tensorrt`",
            ),
            (EXECUTOR_FAMILIES, "yolo", "`auto`, `rust` or `tensorrt`"),
            (EXECUTOR_FAMILIES, "yolo=rust,,", "not a family"),
            (EXECUTOR_FAMILIES, "yolo=rust,yolo=auto", "listed twice"),
            (TRT_LIB_DIR, "lib", "absolute"),
        ] {
            let why = read(&[(name, value)]).expect_err(value);
            assert!(
                why.contains(name) && why.contains(want),
                "{name}={value}: {why}"
            );
        }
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

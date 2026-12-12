//! The `ReID` group: the appearance (re-identification) keys of NVIDIA's Gst-nvtracker documentation
//! ("Object Re-ID" key table and "Model Inference", `DeepStream` 9.2).
//!
//! The encoder is a served model of the repository, named by the tracker profile and built with its
//! own batch size, precision and engine (plan 14 section 4.3). The keys that would configure an
//! inference engine of the tracker's own are refused, naming the reason; the keys that describe what the
//! encoder takes and gives (`inferDims`, `inputOrder`, `colorFormat`, `offsets`, `netScaleFactor`,
//! `reidFeatureSize`) are read and kept, so the video service can compare them with the served
//! model's manifest and refuse a disagreement.

use super::ConfigError;
use super::association::DataAssociation;
use super::entry::Entry;

const SERVED_MODEL: &str = "the encoder is a served model named by the tracker profile; its batch size, precision and files belong to the model repository";

/// `reidType`: which uses of the appearance feature are on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReidType {
    /// `DUMMY` (0): no appearance feature.
    Dummy,
    /// `NvDEEPSORT` (1): the feature scores each target-detection pair in the association.
    NvDeepSort,
    /// Both `NvDEEPSORT` and re-association (3): the association term. Re-association itself is not
    /// built yet, so `reidType: 2` is refused and this one scores the association only.
    Both,
}

impl ReidType {
    /// Whether features are kept and extracted at all.
    #[must_use]
    pub fn is_on(self) -> bool {
        self != Self::Dummy
    }

    /// Whether the appearance similarity is a term of the association score.
    #[must_use]
    pub fn scores_association(self) -> bool {
        matches!(self, Self::NvDeepSort | Self::Both)
    }
}

/// `inputOrder` of the encoder's input tensor, the key of Gst-nvinfer's `network-input-order`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputOrder {
    /// `0`: channels, height, width.
    Nchw,
    /// `1`: height, width, channels.
    Nhwc,
}

/// `colorFormat` of the encoder's input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorFormat {
    /// `0`.
    Rgb,
    /// `1`.
    Bgr,
}

/// The `ReID` group.
#[derive(Debug, Clone, PartialEq)]
pub struct ReidConfig {
    /// `reidType`.
    pub reid_type: ReidType,
    /// `reidFeatureSize`: the encoder's output width.
    pub feature_size: usize,
    /// `reidHistorySize`: features kept in each target's gallery.
    pub history_size: usize,
    /// `addFeatureNormalization`: the encoder's output is not unit length. Read and kept for the
    /// video service's manifest check; every [`crate::appearance::Feature`] is normalised on creation.
    pub add_feature_normalization: bool,
    /// `keepAspc`: the crop keeps its aspect ratio when it is resized to the encoder's input.
    pub keep_aspect: bool,
    /// `outputReidTensor`: report each target's feature (`FrameResult::features`).
    pub output_tensor: bool,
    /// `inferDims`: the encoder's input size in the order `inputOrder` gives.
    pub infer_dims: [u32; 3],
    /// `inputOrder`.
    pub input_order: InputOrder,
    /// `colorFormat`.
    pub color_format: ColorFormat,
    /// `offsets`: subtracted from each channel before the scale.
    pub offsets: [f32; 3],
    /// `netScaleFactor`: `y = netScaleFactor * (x - offsets)`.
    pub net_scale_factor: f32,
}

impl Default for ReidConfig {
    /// The documentation's key defaults, with no appearance feature.
    fn default() -> Self {
        Self {
            reid_type: ReidType::Dummy,
            feature_size: 128,
            history_size: 100,
            add_feature_normalization: false,
            keep_aspect: true,
            output_tensor: false,
            infer_dims: [128, 64, 3],
            input_order: InputOrder::Nhwc,
            color_format: ColorFormat::Rgb,
            offsets: [0.0; 3],
            net_scale_factor: 1.0,
        }
    }
}

impl ReidConfig {
    pub(super) fn apply(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "ReID";
        if served_model_key(e, s)? {
            return Ok(());
        }
        match e.key.as_str() {
            "reidType" => self.reid_type = reid_type(e, s)?,
            "reidFeatureSize" => self.feature_size = e.positive(s)? as usize,
            "reidHistorySize" => self.history_size = e.positive(s)? as usize,
            "addFeatureNormalization" => self.add_feature_normalization = e.flag(s)?,
            "keepAspc" => self.keep_aspect = e.flag(s)?,
            "outputReidTensor" => self.output_tensor = e.flag(s)?,
            "inferDims" => self.infer_dims = e.dims(s)?,
            "inputOrder" => self.input_order = input_order(e, s)?,
            "colorFormat" => self.color_format = color_format(e, s)?,
            "offsets" => self.offsets = e.offsets(s)?,
            "netScaleFactor" => self.net_scale_factor = net_scale_factor(e, s)?,
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }

    /// Refuses a combination of keys that would have no effect, which a file can only ask for by
    /// mistake (the keys are read one by one, so the combination is known at the end of the file).
    pub(super) fn check(&self, association: &DataAssociation) -> Result<(), ConfigError> {
        let refuse = |section: &str, key: &str, value: String, reason: &'static str| {
            ConfigError::Unsupported {
                line: 0,
                section: section.to_owned(),
                key: key.to_owned(),
                value,
                reason,
            }
        };
        if self.output_tensor && !self.reid_type.is_on() {
            return Err(refuse(
                "ReID",
                "outputReidTensor",
                "1".to_owned(),
                "the feature output needs reidType 1 or 3",
            ));
        }
        if !self.reid_type.scores_association()
            && (association.weight_reid_similarity > 0.0 || association.min_reid_similarity > 0.0)
        {
            return Err(refuse(
                "DataAssociator",
                "matchingScoreWeight4ReidSimilarity/minMatchingScore4ReidSimilarity",
                format!(
                    "{}/{}",
                    association.weight_reid_similarity, association.min_reid_similarity
                ),
                "the ReID term of the association score needs reidType 1 or 3",
            ));
        }
        Ok(())
    }
}

/// The keys of an inference engine of the tracker's own, which the served encoder replaces: refused
/// with the reason, except `useVPICropScaler: 0`, which is the documented default and is accepted
/// (returns `true`). `false` means the key is not one of these.
fn served_model_key(e: &Entry, section: &str) -> Result<bool, ConfigError> {
    match e.key.as_str() {
        "networkMode" if e.count(section)? == 2 => Err(e.unsupported(
            section,
            "INT8 belongs to the served model, not the tracker file; a quantized encoder is a model of the repository",
        )),
        "useVPICropScaler" if e.count(section)? == 0 => Ok(true),
        "batchSize" | "workspaceSize" | "networkMode" | "onnxFile" | "modelEngineFile"
        | "tltEncodedModel" | "tltModelKey" | "useVPICropScaler" => {
            Err(e.unsupported(section, SERVED_MODEL))
        }
        _ => Ok(false),
    }
}

fn reid_type(e: &Entry, section: &str) -> Result<ReidType, ConfigError> {
    match e.count(section)? {
        0 => Ok(ReidType::Dummy),
        1 => Ok(ReidType::NvDeepSort),
        2 => Err(e.unsupported(section, "target re-association is not built yet")),
        3 => Ok(ReidType::Both),
        _ => Err(e.bad(section, "0, 1 or 3")),
    }
}

fn input_order(e: &Entry, section: &str) -> Result<InputOrder, ConfigError> {
    match e.count(section)? {
        0 => Ok(InputOrder::Nchw),
        1 => Ok(InputOrder::Nhwc),
        _ => Err(e.bad(section, "0 (NCHW) or 1 (NHWC)")),
    }
}

fn color_format(e: &Entry, section: &str) -> Result<ColorFormat, ConfigError> {
    match e.count(section)? {
        0 => Ok(ColorFormat::Rgb),
        1 => Ok(ColorFormat::Bgr),
        _ => Err(e.bad(section, "0 (RGB) or 1 (BGR)")),
    }
}

fn net_scale_factor(e: &Entry, section: &str) -> Result<f32, ConfigError> {
    let value = e.float(section)?;
    if value > 0.0 {
        Ok(value as f32)
    } else {
        Err(e.bad(section, "a number above 0"))
    }
}

impl Entry {
    fn positive(&self, section: &str) -> Result<u32, ConfigError> {
        match self.count(section)? {
            0 => Err(self.bad(section, "a whole number from 1")),
            n => Ok(n),
        }
    }

    /// Three whole numbers from 1, as `[a, b, c]`.
    fn dims(&self, section: &str) -> Result<[u32; 3], ConfigError> {
        let parts = self.list(section, 3)?;
        let mut out = [0u32; 3];
        for (slot, part) in out.iter_mut().zip(parts) {
            *slot = part
                .parse::<u32>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| self.bad(section, "three whole numbers from 1, as [a, b, c]"))?;
        }
        Ok(out)
    }

    /// Three finite numbers, as `[a, b, c]`.
    fn offsets(&self, section: &str) -> Result<[f32; 3], ConfigError> {
        let parts = self.list(section, 3)?;
        let mut out = [0f32; 3];
        for (slot, part) in out.iter_mut().zip(parts) {
            *slot = part
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| self.bad(section, "three numbers, as [a, b, c]"))?;
        }
        Ok(out)
    }

    /// The items of a one-line list `[a, b, c]`, trimmed, exactly `len` of them.
    fn list(&self, section: &str, len: usize) -> Result<Vec<&str>, ConfigError> {
        let inner = self
            .value
            .strip_prefix('[')
            .and_then(|v| v.strip_suffix(']'))
            .ok_or_else(|| self.bad(section, "a list in square brackets"))?;
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() == len {
            Ok(parts)
        } else {
            Err(self.bad(section, "a list of three values"))
        }
    }
}

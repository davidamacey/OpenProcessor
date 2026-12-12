//! The `VisualTracker` group (`NvDCF`).

use super::ConfigError;
use super::entry::Entry;

/// `visualTrackerType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualTrackerType {
    /// `DUMMY` (0): no visual tracker; a target the detector misses goes to shadow mode at once.
    None,
    /// The correlation-filter tracker (the file's `NvDCF_VPI`, 2), see `dcf`.
    Dcf,
}

/// The `VisualTracker` group (`NvDCF`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisualConfig {
    /// `visualTrackerType`.
    pub tracker: VisualTrackerType,
    /// `useColorNames`: the 10-channel colour feature.
    pub use_color_names: bool,
    /// `useHog`: the 18-channel gradient-orientation feature.
    pub use_hog: bool,
    /// `featureImgSizeLevel`, 1 to 5: the feature image size, smallest to largest.
    pub feature_img_size_level: u32,
    /// `featureFocusOffsetFactor_y`: the window centre's vertical offset, as a fraction of the
    /// feature height, from -0.5 to 0.5.
    pub feature_focus_offset_y: f32,
    /// `filterLr`: the learning rate of the filter's moving average.
    pub filter_lr: f32,
    /// `filterChannelWeightsLr`: the learning rate of the channel weights.
    pub filter_channel_weights_lr: f32,
    /// `gaussianSigma`: the standard deviation of the desired response, in feature pixels.
    pub gaussian_sigma: f32,
}

impl Default for VisualConfig {
    fn default() -> Self {
        Self {
            tracker: VisualTrackerType::None,
            use_color_names: true,
            use_hog: false,
            feature_img_size_level: 2,
            feature_focus_offset_y: 0.0,
            filter_lr: 0.075,
            filter_channel_weights_lr: 0.1,
            gaussian_sigma: 0.75,
        }
    }
}

impl VisualConfig {
    pub(super) fn apply(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "VisualTracker";
        let v = self;
        match e.key.as_str() {
            "visualTrackerType" => v.tracker = e.tracker_type(s)?,
            "useColorNames" => v.use_color_names = e.flag(s)?,
            "useHog" => v.use_hog = e.flag(s)?,
            "featureImgSizeLevel" => {
                v.feature_img_size_level = e.count(s)?;
                if !(1..=5).contains(&v.feature_img_size_level) {
                    return Err(e.bad(s, "a whole number from 1 to 5"));
                }
            }
            "featureFocusOffsetFactor_y" => {
                let value = e.float(s)?;
                if !(-0.5..=0.5).contains(&value) {
                    return Err(e.bad(s, "a number from -0.5 to 0.5"));
                }
                v.feature_focus_offset_y = value as f32;
            }
            "filterLr" => v.filter_lr = e.unit(s)?,
            "filterChannelWeightsLr" => v.filter_channel_weights_lr = e.unit(s)?,
            "gaussianSigma" => v.gaussian_sigma = e.variance(s)? as f32,
            // Features are FP32 here whatever the switch says (it picks 8 or 16 bits in the original).
            "useHighPrecisionFeature" => {
                e.flag(s)?;
            }
            "vpiBackend4DcfTracker" => e.cuda_backend(s)?,
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }
}

impl Entry {
    fn tracker_type(&self, section: &str) -> Result<VisualTrackerType, ConfigError> {
        match self.count(section)? {
            0 => Ok(VisualTrackerType::None),
            1 => Err(self.unsupported(
                section,
                "the legacy NvDCF (1) is not implemented; 2 is the correlation-filter tracker",
            )),
            2 => Ok(VisualTrackerType::Dcf),
            _ => Err(self.bad(section, "0 (none) or 2 (correlation filter)")),
        }
    }

    fn cuda_backend(&self, section: &str) -> Result<(), ConfigError> {
        match self.count(section)? {
            1 => Ok(()),
            2 => Err(self.unsupported(section, "the PVA backend is a Jetson one")),
            _ => Err(self.bad(section, "1 (CUDA) or 2 (PVA)")),
        }
    }
}

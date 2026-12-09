//! The tracker's visual keys turned into the tables the kernels take.

use gpu_nn::reference::track::{desired_spectrum, feature_side, twiddles, window};

use super::backend::DcfError;
use crate::config::{TrackerConfig, VisualTrackerType};

/// How strongly the filter is regularised, relative to the mean spectral energy of a channel.
pub const REGULARISATION: f32 = 0.01;

/// Everything a backend needs from the configuration, with the tables built once.
#[derive(Debug, Clone, PartialEq)]
pub struct DcfParams {
    /// Feature image side (a power of two).
    pub n: usize,
    /// The colour channels are on.
    pub use_cn: bool,
    /// The gradient channels are on.
    pub use_hog: bool,
    /// The attention window, `n * n`.
    pub window: Vec<f32>,
    /// The transform's twiddle table.
    pub twiddles: Vec<f32>,
    /// The spectrum of the desired response, `n * n` complex.
    pub desired: Vec<f32>,
    /// `filterLr`.
    pub filter_lr: f32,
    /// `filterChannelWeightsLr`.
    pub channel_weights_lr: f32,
    /// `searchRegionPaddingScale`.
    pub padding_scale: f32,
    /// Targets a backend holds filters for (`maxTargetsPerStream`).
    pub max_targets: usize,
}

impl DcfParams {
    /// The parameters of a configuration that selects the correlation-filter tracker.
    ///
    /// # Errors
    /// [`DcfError::NotConfigured`] when `visualTrackerType` is not the correlation filter.
    pub fn from_config(config: &TrackerConfig) -> Result<Self, DcfError> {
        let v = &config.visual;
        if v.tracker != VisualTrackerType::Dcf {
            return Err(DcfError::NotConfigured);
        }
        let n = feature_side(v.feature_img_size_level);
        Ok(Self {
            n,
            use_cn: v.use_color_names,
            use_hog: v.use_hog,
            window: window(n, v.feature_focus_offset_y),
            twiddles: twiddles(n),
            desired: desired_spectrum(n, v.gaussian_sigma),
            filter_lr: v.filter_lr,
            channel_weights_lr: v.filter_channel_weights_lr,
            padding_scale: config.targets.search_region_padding_scale as f32,
            max_targets: config.targets.max_targets_per_stream as usize,
        })
    }

    /// Channels per target.
    #[must_use]
    pub const fn channels(&self) -> usize {
        10 * self.use_cn as usize + 18 * self.use_hog as usize
    }
}

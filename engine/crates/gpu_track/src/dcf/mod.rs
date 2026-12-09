//! The `NvDCF`-equivalent visual tracker: a discriminative correlation filter per target.
//!
//! Written from NVIDIA's Gst-nvtracker documentation (`DeepStream` 9.2, "`NvDCF` Visual Tracker" and
//! its configuration keys) and the papers in [`gpu_nn::reference::track`]. Per target and frame:
//!
//! 1. the search region is the predicted box grown by `searchRegionPaddingScale * sqrt(w * h)` in
//!    width and height, cropped and resampled to a square feature image (16 or 32 samples a side,
//!    from `featureImgSizeLevel`);
//! 2. the feature channels (`useColorNames`: ten, `useHog`: eighteen) are windowed by a Hann window
//!    whose centre is moved by `featureFocusOffsetFactor_y`, and transformed;
//! 3. the filter's response to the patch is a map whose peak is the displacement of the target
//!    since the filter was learned, and whose peak value is the tracking confidence that feeds
//!    `minTrackerConfidence`; the map looked up at a detection is the visual similarity of the pair;
//! 4. after the tracker settles on a box, the filter moves toward the patch at `filterLr` and the
//!    channel weights toward their reliabilities at `filterChannelWeightsLr`; the desired response
//!    is a Gaussian of `gaussianSigma` feature pixels.
//!
//! The kernels are the `track` area (`gpu_nn::kernels::track`, device code in
//! `engine/kernels/op-nn-kernels/src/track/`); [`CpuBackend`] runs their f32 emulation, which is
//! also the reference the device is judged against; with the crate's `device` feature, `device::GpuBackend`
//! runs them on the card over a frame already in device memory. [`Dcf`] is the [`Visual`](crate::visual::Visual)
//! the tracker takes, over any [`VisualBackend`].
//!
//! Choices the documentation leaves open, each a point for the black-box comparison on captured
//! tracks (plan section 9.3): the colour-name table (ten soft memberships on RGB prototypes) and the
//! gradient channels are this engine's own, as the lookup tables are not published; a feature image
//! side is the nearest power of two to the documented 12 to 36; the confidence is the response peak
//! clamped to 0 to 1; a filter learns only on a frame its target was matched to a detection or
//! tracked with confidence, never while it is in shadow mode.

mod backend;
mod cpu;
#[cfg(feature = "device")]
#[expect(
    unsafe_code,
    reason = "lends the card side's RGB frame to the kernels as a slice that is never freed here"
)]
pub mod device;
mod params;

pub use backend::{Dcf, DcfError, DcfFrame, Raw, Request, Update, VisualBackend, search_region};
pub use cpu::{CpuBackend, RgbFrame};
pub use params::DcfParams;

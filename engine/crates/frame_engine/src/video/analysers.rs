//! The service's [`Analysers`]: the two stages of a request's analysis over a factory of card
//! sides, and the settings every analysis shares.

use std::sync::Arc;

use super::analyser::{AnalyserConfig, FrontCard, StageSetup, TrackCard, stages};
use super::proto::AnalyseRequest;
use super::service::{AnalyseError, Analysers, RunContext};
use super::stage::{StageError, StagePair};

/// Makes the two card sides of a video.
pub trait PixelsFactory: Send + Sync {
    /// The decode side's card.
    type Front: FrontCard;
    /// The track side's card, over the decode side's memory.
    type Track: TrackCard<Memory = <Self::Front as FrontCard>::Memory>;

    /// The card sides of a video whose frames are turned by `rotation_deg`.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the card cannot give them.
    fn open(&self, rotation_deg: i32) -> Result<(Self::Front, Self::Track), AnalyseError>;
}

/// [`Analysers`] over a factory.
pub struct EngineAnalysers<F: PixelsFactory> {
    factory: F,
    config: Arc<AnalyserConfig>,
}

impl<F: PixelsFactory> EngineAnalysers<F> {
    /// Analysers with `config` over `factory`.
    #[must_use]
    pub fn new(factory: F, config: AnalyserConfig) -> Self {
        Self {
            factory,
            config: Arc::new(config),
        }
    }
}

impl<F: PixelsFactory> Analysers for EngineAnalysers<F> {
    fn create(&self, request: &AnalyseRequest, run: RunContext) -> Result<StagePair, StageError> {
        let (front, track) = self
            .factory
            .open(request.rotation_deg)
            .map_err(|e| StageError::Fault(e.0))?;
        stages(
            front,
            track,
            StageSetup {
                config: Arc::clone(&self.config),
                request: request.clone(),
                container: run.container,
                halt: run.halt,
                bounds: run.bounds,
                active_videos: run.active_videos,
            },
        )
    }

    fn labels(&self) -> &[String] {
        &self.config.labels
    }

    fn max_shadow_tracking_age(&self) -> u32 {
        counted_shadow_age(&self.config)
    }
}

/// The tracker's `maxShadowTrackingAge` in the frames the window builder counts (frames any
/// detector ran on). A target ages only on its own detector's frames, so when one detector runs
/// every `slow + 1`-th frame and the other every `fast + 1`-th, a target of the slower one is held
/// for up to `(max_shadow + 1) * ceil((slow + 1) / (fast + 1))` counted frames.
fn counted_shadow_age(config: &AnalyserConfig) -> u32 {
    let shadow = config.tracker.targets.max_shadow_tracking_age;
    let (a, b) = (config.interval + 1, config.faces_interval + 1);
    let (slow, fast) = (a.max(b), a.min(b));
    if slow == fast {
        return shadow;
    }
    shadow.saturating_add(1).saturating_mul(slow.div_ceil(fast))
}

#[cfg(test)]
mod tests {
    use gpu_track::config::TrackerConfig;

    use super::counted_shadow_age;
    use crate::video::analyser::{AnalyserConfig, FaceModel, ObjectModel};
    use crate::wire::plan::FaceSpec;

    fn config(interval: u32, faces_interval: u32) -> AnalyserConfig {
        let mut tracker = TrackerConfig::default();
        tracker.targets.max_shadow_tracking_age = 51;
        AnalyserConfig {
            objects: ObjectModel {
                name: "objects".into(),
                input_size: 640,
                fill: 114,
                threshold: 0.25,
            },
            faces: FaceModel {
                spec: FaceSpec {
                    detector: "faces".into(),
                    input_size: 640,
                    recogniser: String::new(),
                    batch: 1,
                    score_min: 0.5,
                    nms: 0.4,
                    max_faces: 300,
                    coarse: 0,
                    tile_side: 0,
                    overlap: 0,
                    regions: Vec::new(),
                },
            },
            labels: vec!["person".into()],
            interval,
            faces_interval,
            tracker,
            dcf: None,
            inputs: crate::video::settings::DetectorInputs::default(),
        }
    }

    #[test]
    fn both_detectors_on_the_same_frames_count_the_trackers_own_shadow_age() {
        for interval in 0..=4 {
            assert_eq!(counted_shadow_age(&config(interval, interval)), 51);
        }
    }

    #[test]
    fn a_detector_slower_than_the_other_holds_its_targets_for_more_counted_frames() {
        assert_eq!(counted_shadow_age(&config(1, 0)), 104);
        assert_eq!(counted_shadow_age(&config(2, 0)), 156);
        assert_eq!(counted_shadow_age(&config(4, 1)), 156);
        assert_eq!(counted_shadow_age(&config(0, 4)), 260);
    }
}

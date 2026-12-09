//! The service's [`Analysers`]: an analyser per request over a factory of card sides, and the
//! settings every analyser shares.

use std::sync::Arc;

use super::analyser::{AnalyserConfig, Pixels, VideoAnalyser};
use super::proto::AnalyseRequest;
use super::service::{AnalyseError, Analyser, Analysers};

/// Makes the card side of a video.
pub trait PixelsFactory: Send + Sync {
    /// What it makes.
    type Pixels: Pixels + 'static;

    /// The card side of a video whose frames are turned by `rotation_deg`.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the card cannot give one.
    fn open(&self, rotation_deg: i32) -> Result<Self::Pixels, AnalyseError>;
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
    fn create(&self, request: &AnalyseRequest) -> Result<Box<dyn Analyser>, AnalyseError> {
        let pixels = self.factory.open(request.rotation_deg)?;
        Ok(Box::new(VideoAnalyser::new(
            pixels,
            Arc::clone(&self.config),
            request.want_faces,
        )?))
    }

    fn labels(&self) -> &[String] {
        &self.config.labels
    }

    fn max_shadow_tracking_age(&self) -> u32 {
        self.config.tracker.targets.max_shadow_tracking_age
    }
}

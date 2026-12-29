//! The service's [`Analysers`]: the two stages of a request's analysis over a factory of card
//! sides, the settings every analysis shares, and the object detectors a request may name.
//!
//! Each request states its own tasks ([`AnalyseRequest::run_objects`], `object_model`,
//! `want_faces`): [`EngineAnalysers::create`] builds that video's [`AnalyserConfig`] from the
//! shared settings and the facts of the detector it named, so a video runs, and calls, only the
//! models it chose. A request that names a detector the engine cannot run is refused by
//! [`Analysers::check_tasks`] in the handler, before the video takes a slot.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use gpu_frame::CallTurn;
use gpu_track::classes::ClassTrackers;

use super::analyser::{
    AnalyserConfig, FrontCard, ObjectModel, StageSetup, TrackCard, clip_stages, stages,
};
use super::clip::ClipFrames;
use super::encoders::{GroupEncoder, TrackEncoders};
use super::models::{DetectorFacts, ModelFactsError};
use super::proto::AnalyseRequest;
use super::service::{AnalyseError, Analysers, RunContext, TaskRefusal};
use super::settings::OBJECT_THRESHOLD;
use super::stage::{StageError, StagePair};
use super::vectors::TrackVectors;

/// The most object detectors one engine runs (the default and those loaded through `LoadModel`).
pub const MAX_VIDEO_DETECTORS: usize = 8;

/// The letterbox padding value of every object detector (the value it was trained with).
pub const OBJECT_FILL: u32 = 114;

/// Makes the two card sides of a video.
pub trait PixelsFactory: Send + Sync {
    /// The decode side's card.
    type Front: FrontCard;
    /// The track side's card, over the decode side's memory.
    type Track: TrackCard<Memory = <Self::Front as FrontCard>::Memory>;

    /// The card sides of a video whose frames are turned by `rotation_deg`, their model calls queued as
    /// `turn` says, or in a share of their own.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the card cannot give them.
    fn open(
        &self,
        rotation_deg: i32,
        turn: Option<CallTurn>,
    ) -> Result<(Self::Front, Self::Track), AnalyseError>;
}

/// What the engine knows of its detect models: whether one serves, what its manifest says, and
/// how one is loaded.
#[tonic::async_trait]
pub trait Detectors: Send + Sync {
    /// Whether `name` serves calls now.
    fn is_ready(&self, name: &str) -> bool;

    /// The facts of the detect model `name` from its manifest.
    ///
    /// # Errors
    ///
    /// [`ModelFactsError`]: no manifest, not a detector, not a name.
    fn facts(&self, name: &str) -> Result<DetectorFacts, ModelFactsError>;

    /// The newest version folder of the model `name` now, the folder [`Detectors::facts`] reads;
    /// the default reads the facts, an implementation with a cheaper way lists the folders.
    ///
    /// # Errors
    ///
    /// [`ModelFactsError`]: no such model, no version folder.
    fn latest_version(&self, name: &str) -> Result<PathBuf, ModelFactsError> {
        self.facts(name).map(|facts| facts.version)
    }

    /// The library's crop encoder `name` planned against the repository: a PE or MobileCLIP tower
    /// with a square input.
    ///
    /// # Errors
    ///
    /// The text of the refusal when the repository holds no such encoder.
    fn crop_encoder(&self, name: &str) -> Result<GroupEncoder, String>;

    /// Loads `name` unless it already serves; true when this call loaded it.
    ///
    /// # Errors
    ///
    /// The text of the refusal of the load.
    async fn load(&self, name: &str) -> Result<bool, String>;
}

/// An object detector this engine has read the manifest of.
struct Known {
    model: ObjectModel,
    labels: Vec<String>,
    /// The version folder the manifest was read from; `None` for the default when the folder
    /// could not be told at start, which is then never read again.
    version: Option<PathBuf>,
}

/// The object detectors a request may name: the default and those loaded since, each read from
/// its manifest again only when its newest version folder changes, at most [`MAX_VIDEO_DETECTORS`]
/// held at a time: a name whose model no longer serves gives its place to a new one, and the
/// default is never given up.
struct DetectorBook {
    /// The settings every video shares, with no object detector.
    shared: Arc<AnalyserConfig>,
    /// The name of the default detector, which stays in the book.
    default: Option<String>,
    detectors: Arc<dyn Detectors>,
    known: Mutex<HashMap<String, Arc<Known>>>,
}

impl DetectorBook {
    /// `default` is the configuration of the default request: the settings every video shares, and
    /// the object detector it names, which is known from the start.
    fn new(default: AnalyserConfig, detectors: Arc<dyn Detectors>) -> Self {
        let mut known = HashMap::new();
        let default_name = default.objects.as_ref().map(|m| m.name.clone());
        if let Some(model) = default.objects.clone() {
            known.insert(
                model.name.clone(),
                Arc::new(Known {
                    version: detectors.latest_version(&model.name).ok(),
                    model,
                    labels: default.labels.clone(),
                }),
            );
        }
        Self {
            default: default_name,
            shared: Arc::new(AnalyserConfig {
                objects: None,
                labels: Vec::new(),
                ..default
            }),
            detectors,
            known: Mutex::new(known),
        }
    }

    fn held(&self) -> std::sync::MutexGuard<'_, HashMap<String, Arc<Known>>> {
        self.known.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn too_many(name: &str) -> TaskRefusal {
        TaskRefusal::Precondition(format!(
            "too_many_detectors: {name} would be detector {}",
            MAX_VIDEO_DETECTORS + 1
        ))
    }

    /// Makes room for the new name `name` in the full `held` book: the entries whose model no
    /// longer serves go, the default never; refused `too_many_detectors` while all eight serve.
    fn make_room(
        &self,
        held: &mut HashMap<String, Arc<Known>>,
        name: &str,
    ) -> Result<(), TaskRefusal> {
        if held.len() >= MAX_VIDEO_DETECTORS {
            held.retain(|held_name, _| {
                self.default.as_deref() == Some(held_name.as_str())
                    || self.detectors.is_ready(held_name)
            });
        }
        if held.len() >= MAX_VIDEO_DETECTORS {
            return Err(Self::too_many(name));
        }
        Ok(())
    }

    /// Whether the newest version folder of `known`'s model is not the one its facts were read from.
    fn is_stale(&self, name: &str, known: &Known) -> bool {
        known.version.as_ref().is_some_and(|read| {
            self.detectors
                .latest_version(name)
                .is_ok_and(|newest| &newest != read)
        })
    }

    /// The detector `name` as this engine knows it: from the book while its version folder is the
    /// one it was read from, else read from its manifest.
    fn known(&self, name: &str) -> Result<Arc<Known>, TaskRefusal> {
        {
            let mut held = self.held();
            match held.get(name) {
                Some(known) if !self.is_stale(name, known) => return Ok(Arc::clone(known)),
                Some(_) => {}
                None => self.make_room(&mut held, name)?,
            }
        }
        let facts = self.detectors.facts(name).map_err(|e| match e {
            ModelFactsError::NotDetect(why) => {
                TaskRefusal::Invalid(format!("object_model_not_detect: {why}"))
            }
            other => TaskRefusal::Invalid(format!("object_model_unreadable: {other}")),
        })?;
        let known = Arc::new(Known {
            model: ObjectModel {
                name: name.to_owned(),
                input_size: facts.input_size,
                fill: OBJECT_FILL,
                threshold: OBJECT_THRESHOLD,
            },
            labels: facts.labels,
            version: Some(facts.version),
        });
        let mut held = self.held();
        if !held.contains_key(name) {
            self.make_room(&mut held, name)?;
        }
        held.insert(name.to_owned(), Arc::clone(&known));
        Ok(known)
    }

    /// The detector a request runs, `None` when it runs none (or none that was checked).
    fn objects_of(&self, request: &AnalyseRequest) -> Option<Arc<Known>> {
        if !request.run_objects {
            return None;
        }
        self.held().get(&request.object_model).cloned()
    }

    /// The encoders of the video `request` asks for: the profile's groups' and, when it names one,
    /// the library's crop encoder the track vectors are made in (the request's, never the
    /// profile's). A request that names none makes no track vectors.
    fn encoders_of(&self, request: &AnalyseRequest) -> Result<Arc<TrackEncoders>, TaskRefusal> {
        let name = &request.crop_encoder;
        if name.is_empty() {
            return Ok(Arc::clone(&self.shared.encoders));
        }
        let crop = self
            .detectors
            .crop_encoder(name)
            .map_err(|why| TaskRefusal::Invalid(format!("crop_encoder_unreadable: {why}")))?;
        if !self.detectors.is_ready(name) {
            return Err(TaskRefusal::Precondition(format!(
                "model_not_loaded: {name}"
            )));
        }
        Ok(Arc::new(
            (*self.shared.encoders).clone().with_crop(Some(crop)),
        ))
    }

    /// Which classes of the video `request` runs have a track vector, and from where.
    fn track_vectors(&self, request: &AnalyseRequest) -> Result<TrackVectors, String> {
        let encoders = self.encoders_of(request).map_err(|e| e.to_string())?;
        encoders.track_vectors(&self.shared.profile, &self.labels_of(request))
    }

    /// The class names of the detector `request` runs, none without one.
    fn labels_of(&self, request: &AnalyseRequest) -> Vec<String> {
        self.objects_of(request)
            .map_or_else(Vec::new, |known| known.labels.clone())
    }

    fn check(&self, request: &AnalyseRequest) -> Result<(), TaskRefusal> {
        if request.run_objects || request.want_faces {
            // the appearance encoders of the profile serve every video that tracks
            for model in self.shared.encoders.models() {
                if !self.detectors.is_ready(model) {
                    return Err(TaskRefusal::Precondition(format!(
                        "model_not_loaded: {model}"
                    )));
                }
            }
        }
        if !request.run_objects {
            // the labels `config_for` gives the run: the shared configuration's, none
            return self.check_profile(&self.shared.labels);
        }
        let name = &request.object_model;
        if !self.detectors.is_ready(name) {
            return Err(TaskRefusal::Precondition(format!(
                "model_not_loaded: {name}"
            )));
        }
        self.encoders_of(request)?;
        self.check_profile(&self.known(name)?.labels)
    }

    /// The tracker profile against the class names of the detector a video runs: a profile the
    /// labels cannot be resolved against refuses the video, naming why.
    fn check_profile(&self, labels: &[String]) -> Result<(), TaskRefusal> {
        let face_class = i32::try_from(labels.len()).unwrap_or(i32::MAX);
        ClassTrackers::new(&self.shared.profile, labels, face_class)
            .map(drop)
            .map_err(|e| TaskRefusal::Precondition(format!("tracker_profile_refused: {e}")))
    }

    /// The configuration of the video `request` asks for.
    fn config_for(&self, request: &AnalyseRequest) -> Result<Arc<AnalyserConfig>, StageError> {
        if !request.run_objects {
            return Ok(Arc::clone(&self.shared));
        }
        let known = self.objects_of(request).ok_or_else(|| {
            StageError::Fault(format!(
                "the detector {} was not checked before the video started",
                request.object_model
            ))
        })?;
        let encoders = self.encoders_of(request).map_err(|e| {
            StageError::Fault(format!(
                "the crop encoder was not checked before the video started: {e}"
            ))
        })?;
        Ok(Arc::new(AnalyserConfig {
            objects: Some(known.model.clone()),
            labels: known.labels.clone(),
            encoders,
            ..(*self.shared).clone()
        }))
    }

    async fn load(&self, name: &str) -> Result<bool, TaskRefusal> {
        // the manifest first: it says the name is a model of the repository and a detector
        self.known(name)?;
        self.detectors
            .load(name)
            .await
            .map_err(TaskRefusal::Internal)
    }
}

/// [`Analysers`] over a factory.
pub struct EngineAnalysers<F: PixelsFactory> {
    factory: F,
    book: DetectorBook,
}

impl<F: PixelsFactory> EngineAnalysers<F> {
    /// Analysers over `factory`. `default` is the configuration of the default request: the
    /// settings every video shares, and the object detector it names, which is known from the
    /// start.
    #[must_use]
    pub fn new(factory: F, default: AnalyserConfig, detectors: Arc<dyn Detectors>) -> Self {
        Self {
            factory,
            book: DetectorBook::new(default, detectors),
        }
    }

    /// The card sides of the video `request` asks for, and what its two stages start from.
    fn open(
        &self,
        request: &AnalyseRequest,
        run: RunContext,
    ) -> Result<(F::Front, F::Track, StageSetup), StageError> {
        let config = self.book.config_for(request)?;
        let (front, track) = self
            .factory
            .open(request.rotation_deg, run.turn)
            .map_err(|e| StageError::Fault(e.0))?;
        let setup = StageSetup {
            config,
            request: request.clone(),
            container: run.container,
            halt: run.halt,
            bounds: run.bounds,
            active_videos: run.active_videos,
        };
        Ok((front, track, setup))
    }
}

#[tonic::async_trait]
impl<F: PixelsFactory> Analysers for EngineAnalysers<F> {
    fn check_tasks(&self, request: &AnalyseRequest) -> Result<(), TaskRefusal> {
        self.book.check(request)
    }

    fn create(&self, request: &AnalyseRequest, run: RunContext) -> Result<StagePair, StageError> {
        let (front, track, setup) = self.open(request, run)?;
        stages(front, track, setup)
    }

    fn create_clip(
        &self,
        request: &AnalyseRequest,
        run: RunContext,
        frames: Arc<ClipFrames>,
    ) -> Result<StagePair, StageError> {
        let (front, track, setup) = self.open(request, run)?;
        clip_stages(front, track, setup, frames)
    }

    fn labels(&self, request: &AnalyseRequest) -> Vec<String> {
        self.book.labels_of(request)
    }

    fn max_shadow_tracking_age(&self, request: &AnalyseRequest) -> u32 {
        counted_shadow_age(&self.book.shared, request.run_objects, request.want_faces)
    }

    fn track_vectors(&self, request: &AnalyseRequest) -> Result<TrackVectors, String> {
        self.book.track_vectors(request)
    }

    async fn load_model(&self, name: &str) -> Result<bool, TaskRefusal> {
        self.book.load(name).await
    }
}

/// The frames the window builder counts that a target of the profile may go unseen before the
/// track expiry must end it: the largest over the groups of the group's `maxShadowTrackingAge`
/// plus the frames it is held for re-association (`maxTrackletMatchingTimeSearchRange`), each in
/// counted frames (frames any detector ran on). A target ages only on its own detector's frames,
/// so when one detector runs every `slow + 1`-th frame and the other every `fast + 1`-th, a
/// target of the slower one is held for up to `(held + 1) * ceil((slow + 1) / (fast + 1))` counted
/// frames. A video that runs one detector counts that detector's frames, which is the tracker's
/// own age.
fn counted_shadow_age(config: &AnalyserConfig, objects: bool, faces: bool) -> u32 {
    let held = config
        .profile
        .groups()
        .iter()
        .map(|group| {
            let tracker = &group.tracker;
            tracker
                .targets
                .max_shadow_tracking_age
                .saturating_add(tracker.trajectory.hold_frames())
        })
        .max()
        .unwrap_or(0);
    if !(objects && faces) {
        return held;
    }
    let (a, b) = (config.interval + 1, config.faces_interval + 1);
    let (slow, fast) = (a.max(b), a.min(b));
    if slow == fast {
        return held;
    }
    held.saturating_add(1).saturating_mul(slow.div_ceil(fast))
}

#[cfg(test)]
mod tests;

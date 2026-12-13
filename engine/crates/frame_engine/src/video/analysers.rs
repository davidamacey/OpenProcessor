//! The service's [`Analysers`]: the two stages of a request's analysis over a factory of card
//! sides, the settings every analysis shares, and the object detectors a request may name.
//!
//! Each request states its own tasks ([`AnalyseRequest::run_objects`], `object_model`,
//! `want_faces`): [`EngineAnalysers::create`] builds that video's [`AnalyserConfig`] from the
//! shared settings and the facts of the detector it named, so a video runs, and calls, only the
//! models it chose. A request that names a detector the engine cannot run is refused by
//! [`Analysers::check_tasks`] in the handler, before the video takes a slot.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use gpu_track::classes::ClassTrackers;

use super::analyser::{AnalyserConfig, FrontCard, ObjectModel, StageSetup, TrackCard, stages};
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

    /// The card sides of a video whose frames are turned by `rotation_deg`.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the card cannot give them.
    fn open(&self, rotation_deg: i32) -> Result<(Self::Front, Self::Track), AnalyseError>;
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
}

/// The object detectors a request may name: the default and those loaded since, each read from
/// its manifest once, at most [`MAX_VIDEO_DETECTORS`].
struct DetectorBook {
    /// The settings every video shares, with no object detector.
    shared: Arc<AnalyserConfig>,
    detectors: Arc<dyn Detectors>,
    known: Mutex<HashMap<String, Arc<Known>>>,
}

impl DetectorBook {
    /// `default` is the configuration of the default request: the settings every video shares, and
    /// the object detector it names, which is known from the start.
    fn new(default: AnalyserConfig, detectors: Arc<dyn Detectors>) -> Self {
        let mut known = HashMap::new();
        if let Some(model) = default.objects.clone() {
            known.insert(
                model.name.clone(),
                Arc::new(Known {
                    model,
                    labels: default.labels.clone(),
                }),
            );
        }
        Self {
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

    /// The detector `name` as this engine knows it: from the map, else read from its manifest.
    fn known(&self, name: &str) -> Result<Arc<Known>, TaskRefusal> {
        {
            let held = self.held();
            if let Some(known) = held.get(name) {
                return Ok(Arc::clone(known));
            }
            if held.len() >= MAX_VIDEO_DETECTORS {
                return Err(Self::too_many(name));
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
        });
        let mut held = self.held();
        if held.len() >= MAX_VIDEO_DETECTORS && !held.contains_key(name) {
            return Err(Self::too_many(name));
        }
        Ok(Arc::clone(held.entry(name.to_owned()).or_insert(known)))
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
}

#[tonic::async_trait]
impl<F: PixelsFactory> Analysers for EngineAnalysers<F> {
    fn check_tasks(&self, request: &AnalyseRequest) -> Result<(), TaskRefusal> {
        self.book.check(request)
    }

    fn create(&self, request: &AnalyseRequest, run: RunContext) -> Result<StagePair, StageError> {
        let config = self.book.config_for(request)?;
        let (front, track) = self
            .factory
            .open(request.rotation_deg)
            .map_err(|e| StageError::Fault(e.0))?;
        stages(
            front,
            track,
            StageSetup {
                config,
                request: request.clone(),
                container: run.container,
                halt: run.halt,
                bounds: run.bounds,
                active_videos: run.active_videos,
            },
        )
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
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{DetectorBook, Detectors, MAX_VIDEO_DETECTORS, TaskRefusal, counted_shadow_age};
    use crate::video::analyser::{AnalyserConfig, FaceModel, ObjectModel};
    use crate::video::encoders::{Cut, EncoderKind, GroupEncoder};
    use crate::video::models::{DetectorFacts, ModelFactsError};
    use crate::video::proto::AnalyseRequest;
    use crate::wire::plan::FaceSpec;

    fn config(interval: u32, faces_interval: u32) -> AnalyserConfig {
        AnalyserConfig {
            objects: Some(ObjectModel {
                name: "objects".into(),
                input_size: 640,
                fill: 114,
                threshold: 0.25,
            }),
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
            profile: crate::video::test_support::profile(
                "TargetManagement:\n  maxShadowTrackingAge: 51\n",
            ),
            encoders: Arc::default(),
            inputs: crate::video::settings::DetectorInputs::default(),
        }
    }

    #[test]
    fn both_detectors_on_the_same_frames_count_the_trackers_own_shadow_age() {
        for interval in 0..=4 {
            assert_eq!(
                counted_shadow_age(&config(interval, interval), true, true),
                51
            );
        }
    }

    #[test]
    fn a_detector_slower_than_the_other_holds_its_targets_for_more_counted_frames() {
        assert_eq!(counted_shadow_age(&config(1, 0), true, true), 104);
        assert_eq!(counted_shadow_age(&config(2, 0), true, true), 156);
        assert_eq!(counted_shadow_age(&config(4, 1), true, true), 156);
        assert_eq!(counted_shadow_age(&config(0, 4), true, true), 260);
    }

    #[test]
    fn a_video_with_one_detector_counts_that_detectors_own_frames() {
        // the faster detector of an uneven pair does not stretch the slower one's shadow age
        for (objects, faces) in [(true, false), (false, true), (false, false)] {
            assert_eq!(counted_shadow_age(&config(4, 0), objects, faces), 51);
            assert_eq!(counted_shadow_age(&config(0, 4), objects, faces), 51);
        }
    }

    /// The repository of the tests: models that serve, and the manifests they have; it counts
    /// the manifests read and the loads made.
    #[derive(Default)]
    struct Repository {
        serving: Mutex<Vec<String>>,
        manifests: HashMap<String, Result<DetectorFacts, ModelFactsError>>,
        reads: AtomicUsize,
        loads: Mutex<Vec<String>>,
        /// The crop encoders the repository can plan, by name.
        crops: HashMap<String, GroupEncoder>,
    }

    #[tonic::async_trait]
    impl Detectors for Repository {
        fn is_ready(&self, name: &str) -> bool {
            self.serving
                .lock()
                .expect("serving")
                .iter()
                .any(|n| n == name)
        }

        fn facts(&self, name: &str) -> Result<DetectorFacts, ModelFactsError> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            self.manifests
                .get(name)
                .cloned()
                .unwrap_or_else(|| Err(ModelFactsError::Missing(format!("{name}: no folder"))))
        }

        fn crop_encoder(&self, name: &str) -> Result<GroupEncoder, String> {
            self.crops
                .get(name)
                .cloned()
                .ok_or_else(|| format!("crop_encoder `{name}`: no folder"))
        }

        async fn load(&self, name: &str) -> Result<bool, String> {
            self.loads.lock().expect("loads").push(name.to_owned());
            let mut serving = self.serving.lock().expect("serving");
            if serving.iter().any(|n| n == name) {
                return Ok(false);
            }
            serving.push(name.to_owned());
            Ok(true)
        }
    }

    fn detector(classes: &[&str]) -> DetectorFacts {
        DetectorFacts {
            input_size: 320,
            labels: classes.iter().map(|c| (*c).to_owned()).collect(),
        }
    }

    fn book(repository: Arc<Repository>) -> DetectorBook {
        let mut default = config(0, 0);
        default.labels = vec!["person".into()];
        DetectorBook::new(default, repository)
    }

    /// A book whose profile has one group, the default, with the encoder `pe_crop` cut by the box
    /// rule and reporting its feature.
    fn book_with_encoder_group(repository: Arc<Repository>) -> DetectorBook {
        let mut default = config(0, 0);
        default.labels = vec!["person".into()];
        default.profile = crate::video::test_support::profile_of(
            "[[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"d.yml\"\n\
             reid = \"pe_crop\"\ncrop = \"box_rule\"\n",
            &[(
                "d.yml",
                "TargetManagement:\n  probationAge: 1\nReID:\n  reidType: 1\n  reidFeatureSize: 4\n  \
                 reidHistorySize: 4\n  outputReidTensor: 1\n  keepAspc: 0\n",
            )],
        );
        default.encoders = Arc::new(crate::video::encoders::TrackEncoders::new(vec![Some(
            crop_encoder("pe_crop"),
        )]));
        DetectorBook::new(default, repository)
    }

    fn request(model: &str) -> AnalyseRequest {
        AnalyseRequest {
            run_objects: !model.is_empty(),
            object_model: model.into(),
            ..AnalyseRequest::default()
        }
    }

    use std::sync::Arc;

    #[test]
    fn the_default_detector_and_a_video_with_no_detector_need_no_manifest() {
        let repository = Arc::new(Repository::default());
        repository
            .serving
            .lock()
            .expect("serving")
            .push("objects".into());
        let book = book(Arc::clone(&repository));
        assert_eq!(book.check(&request("objects")), Ok(()));
        assert_eq!(book.check(&request("")), Ok(()));
        assert_eq!(repository.reads.load(Ordering::SeqCst), 0);
        let none = book
            .config_for(&request(""))
            .expect("a video with no detector");
        assert!(none.objects.is_none() && none.labels.is_empty());
        let default = book.config_for(&request("objects")).expect("the default");
        assert_eq!(default.labels, ["person"]);
        assert_eq!(default.objects.as_ref().map(|m| m.input_size), Some(640));
    }

    #[test]
    fn the_largest_age_of_any_group_is_the_one_the_expiry_must_exceed() {
        let mut cfg = config(0, 0);
        cfg.profile = crate::video::test_support::profile_of(
            "[[group]]\nname = \"person\"\nclasses = [\"person\"]\nmode = \"cascade\"\ntracker = \"p.yml\"\n\
             [[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"d.yml\"\n",
            &[
                ("p.yml", "TargetManagement:\n  maxShadowTrackingAge: 120\n"),
                ("d.yml", "TargetManagement:\n  maxShadowTrackingAge: 30\n"),
            ],
        );
        assert_eq!(counted_shadow_age(&cfg, true, false), 120);
    }

    #[test]
    fn a_profile_the_detectors_labels_cannot_be_resolved_against_refuses_the_video() {
        let repository = Arc::new(Repository {
            manifests: HashMap::from([("odd".to_owned(), Ok(detector(&["face", "car"])))]),
            serving: Mutex::new(vec!["odd".into()]),
            ..Repository::default()
        });
        let refused = book(repository)
            .check(&request("odd"))
            .expect_err("a detector with a class named face");
        assert!(
            matches!(&refused, TaskRefusal::Precondition(why)
                if why.starts_with("tracker_profile_refused") && why.contains("face")),
            "{refused:?}"
        );
    }

    #[test]
    fn an_encoder_the_profile_names_that_is_not_loaded_refuses_analysis_naming_it() {
        use crate::video::encoders::TrackEncoders;
        let repository = Arc::new(Repository::default());
        repository
            .serving
            .lock()
            .expect("serving")
            .push("objects".into());
        let mut default = config(0, 0);
        default.encoders = Arc::new(TrackEncoders::new(vec![Some(GroupEncoder {
            model: "stub_encoder".to_owned(),
            kind: EncoderKind::Pe,
            cut: Cut::BoxRule,
            input: (224, 224),
            feature_size: 2,
            batch: 32,
        })]));
        let book = DetectorBook::new(default, Arc::clone(&repository) as Arc<dyn Detectors>);
        assert_eq!(
            book.check(&request("objects")),
            Err(TaskRefusal::Precondition(
                "model_not_loaded: stub_encoder".into()
            ))
        );
        assert_eq!(
            book.check(&request("")),
            Ok(()),
            "a video that runs no detector tracks nothing"
        );
        repository
            .serving
            .lock()
            .expect("serving")
            .push("stub_encoder".into());
        assert_eq!(book.check(&request("objects")), Ok(()));
    }

    fn crop_encoder(model: &str) -> GroupEncoder {
        GroupEncoder {
            model: model.to_owned(),
            kind: EncoderKind::Pe,
            cut: Cut::BoxRule,
            input: (224, 224),
            feature_size: 4,
            batch: 32,
        }
    }

    /// A repository that serves the default detector and holds the crop encoder `pe_crop`
    /// (served when `loaded`) and nothing else.
    fn crop_repository(loaded: bool) -> Arc<Repository> {
        let serving = if loaded {
            vec!["objects", "pe_crop"]
        } else {
            vec!["objects"]
        };
        Arc::new(Repository {
            serving: Mutex::new(serving.into_iter().map(str::to_owned).collect()),
            crops: HashMap::from([("pe_crop".to_owned(), crop_encoder("pe_crop"))]),
            ..Repository::default()
        })
    }

    fn with_crop(model: &str) -> AnalyseRequest {
        AnalyseRequest {
            crop_encoder: model.into(),
            ..request("objects")
        }
    }

    #[test]
    fn a_request_that_names_a_crop_encoder_runs_with_it_as_the_space_of_its_track_vectors() {
        let book = book_with_encoder_group(crop_repository(true));
        assert_eq!(book.check(&with_crop("pe_crop")), Ok(()));
        let config = book.config_for(&with_crop("pe_crop")).expect("a config");
        assert_eq!(
            config.encoders.crop().map(|c| c.model.as_str()),
            Some("pe_crop")
        );
        let vectors = book.track_vectors(&with_crop("pe_crop")).expect("a plan");
        let rule = vectors
            .of("person")
            .expect("the group's tracks have a vector");
        assert_eq!(rule.model, "pe_crop");
        assert_eq!(
            rule.source,
            crate::video::vectors::VectorSource::Gallery,
            "the group's encoder is the crop encoder by the box rule"
        );
    }

    #[test]
    fn a_request_that_names_no_crop_encoder_makes_no_track_vectors() {
        let repository = crop_repository(false);
        repository
            .serving
            .lock()
            .expect("serving")
            .push("pe_crop".into());
        let book = book_with_encoder_group(repository);
        assert_eq!(book.check(&request("objects")), Ok(()));
        let config = book.config_for(&request("objects")).expect("a config");
        assert!(config.encoders.crop().is_none());
        assert_eq!(
            book.track_vectors(&request("objects")).expect("a plan"),
            crate::video::vectors::TrackVectors::default()
        );
    }

    #[test]
    fn a_crop_encoder_that_is_not_loaded_refuses_the_video_naming_it() {
        let book = book(crop_repository(false));
        assert_eq!(
            book.check(&with_crop("pe_crop")),
            Err(TaskRefusal::Precondition(
                "model_not_loaded: pe_crop".into()
            )),
            "never a video with no vectors in silence"
        );
    }

    #[test]
    fn a_crop_encoder_the_repository_cannot_plan_is_refused_as_unreadable() {
        let book = book(crop_repository(true));
        let refused = book
            .check(&with_crop("absent"))
            .expect_err("not in the repository");
        assert!(
            matches!(&refused, TaskRefusal::Invalid(why)
                if why.starts_with("crop_encoder_unreadable") && why.contains("absent")),
            "{refused:?}"
        );
    }

    #[test]
    fn a_model_that_is_not_loaded_or_not_a_detector_is_refused_with_its_reason() {
        let repository = Arc::new(Repository {
            manifests: HashMap::from([
                (
                    "pose".to_owned(),
                    Err(ModelFactsError::NotDetect("pose is a pose model".into())),
                ),
                ("other".to_owned(), Ok(detector(&["car"]))),
            ]),
            serving: Mutex::new(vec!["pose".into()]),
            ..Repository::default()
        });
        let book = book(repository);
        assert_eq!(
            book.check(&request("other")),
            Err(TaskRefusal::Precondition("model_not_loaded: other".into())),
            "a model that was not asked to load is not a detector to run"
        );
        let refused = book.check(&request("pose")).expect_err("a pose model");
        assert!(
            matches!(&refused, TaskRefusal::Invalid(why) if why.starts_with("object_model_not_detect")),
            "{refused:?}"
        );
    }

    #[tokio::test]
    async fn a_loaded_detector_is_read_once_and_a_ninth_detector_is_refused() {
        let mut manifests = HashMap::new();
        for i in 0..=MAX_VIDEO_DETECTORS {
            manifests.insert(format!("d{i}"), Ok(detector(&["car", "bus"])));
        }
        let repository = Arc::new(Repository {
            manifests,
            ..Repository::default()
        });
        let book = book(Arc::clone(&repository));
        // the default is detector 1: seven more fit
        for i in 0..MAX_VIDEO_DETECTORS - 1 {
            assert_eq!(book.load(&format!("d{i}")).await, Ok(true));
        }
        assert_eq!(book.load("d0").await, Ok(false), "loaded already");
        assert_eq!(
            repository.reads.load(Ordering::SeqCst),
            MAX_VIDEO_DETECTORS - 1,
            "the manifest of a name is read once"
        );
        let refused = book
            .load(&format!("d{}", MAX_VIDEO_DETECTORS - 1))
            .await
            .expect_err("the ninth");
        assert!(
            matches!(&refused, TaskRefusal::Precondition(why) if why.starts_with("too_many_detectors")),
            "{refused:?}"
        );
        assert_eq!(
            book.check(&request("d0")),
            Ok(()),
            "a loaded one still runs"
        );
        let config = book.config_for(&request("d3")).expect("a loaded detector");
        assert_eq!(config.labels, ["car", "bus"]);
        assert_eq!(config.objects.as_ref().map(|m| m.input_size), Some(320));
    }

    #[tokio::test]
    async fn a_model_that_is_not_a_detector_is_never_loaded() {
        let repository = Arc::new(Repository {
            manifests: HashMap::from([(
                "seg".to_owned(),
                Err(ModelFactsError::NotDetect("seg is a segment model".into())),
            )]),
            ..Repository::default()
        });
        let book = book(Arc::clone(&repository));
        assert!(matches!(
            book.load("seg").await,
            Err(TaskRefusal::Invalid(_))
        ));
        assert!(matches!(
            book.load("absent").await,
            Err(TaskRefusal::Invalid(_))
        ));
        assert!(repository.loads.lock().expect("loads").is_empty());
    }
}

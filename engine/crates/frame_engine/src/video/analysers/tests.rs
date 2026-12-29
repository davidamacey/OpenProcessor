use std::collections::HashMap;
use std::path::PathBuf;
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
    /// A newer upload of a model: its facts, which its newest version folder then holds.
    uploaded: Mutex<HashMap<String, DetectorFacts>>,
}

impl Repository {
    /// The facts the newest version folder holds, without counting a manifest read.
    fn facts_unread(&self, name: &str) -> Result<DetectorFacts, ModelFactsError> {
        if let Some(newer) = self.uploaded.lock().expect("uploaded").get(name) {
            return Ok(newer.clone());
        }
        self.manifests
            .get(name)
            .cloned()
            .unwrap_or_else(|| Err(ModelFactsError::Missing(format!("{name}: no folder"))))
    }

    /// Uploads `name` again: its newest version folder holds other labels and input size.
    fn upload(&self, name: &str, version: &str, classes: &[&str], input_size: u32) {
        self.uploaded.lock().expect("uploaded").insert(
            name.to_owned(),
            DetectorFacts {
                input_size,
                labels: classes.iter().map(|c| (*c).to_owned()).collect(),
                version: PathBuf::from(version),
            },
        );
    }

    /// The model stops serving, as after the frame engine's idle unload.
    fn unload(&self, name: &str) {
        self.serving.lock().expect("serving").retain(|n| n != name);
    }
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
        self.facts_unread(name)
    }

    fn latest_version(&self, name: &str) -> Result<PathBuf, ModelFactsError> {
        self.facts_unread(name).map(|facts| facts.version)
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
        version: PathBuf::from("1"),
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

/// A book holding the default and `count` loaded detectors, `d0` first, all serving.
async fn full_book(repository: &Arc<Repository>, count: usize) -> DetectorBook {
    let book = book(Arc::clone(repository));
    for i in 0..count {
        assert_eq!(book.load(&format!("d{i}")).await, Ok(true));
    }
    book
}

fn repository_of(names: usize) -> Arc<Repository> {
    let manifests = (0..names)
        .map(|i| (format!("d{i}"), Ok(detector(&["car", "bus"]))))
        .collect();
    Arc::new(Repository {
        manifests,
        ..Repository::default()
    })
}

#[tokio::test]
async fn a_full_book_gives_a_place_to_a_detector_that_no_longer_serves() {
    let repository = repository_of(MAX_VIDEO_DETECTORS + 1);
    // the default and seven more: eight held
    let book = full_book(&repository, MAX_VIDEO_DETECTORS - 1).await;
    repository.unload("d0");
    assert_eq!(
        book.load(&format!("d{}", MAX_VIDEO_DETECTORS - 1)).await,
        Ok(true),
        "the ninth name takes the place of the one that no longer serves"
    );
    assert_eq!(
        book.check(&request("d0")),
        Err(TaskRefusal::Precondition("model_not_loaded: d0".into())),
        "the dropped one is not served"
    );
}

#[tokio::test]
async fn a_full_book_of_serving_detectors_refuses_a_ninth_and_drops_none() {
    let repository = repository_of(MAX_VIDEO_DETECTORS + 1);
    let book = full_book(&repository, MAX_VIDEO_DETECTORS - 1).await;
    let refused = book
        .load(&format!("d{}", MAX_VIDEO_DETECTORS - 1))
        .await
        .expect_err("the ninth");
    assert!(
        matches!(&refused, TaskRefusal::Precondition(why) if why.starts_with("too_many_detectors")),
        "{refused:?}"
    );
    for i in 0..MAX_VIDEO_DETECTORS - 1 {
        assert_eq!(book.check(&request(&format!("d{i}"))), Ok(()), "d{i}");
    }
}

#[tokio::test]
async fn the_default_detector_is_never_dropped_when_it_does_not_serve() {
    let repository = repository_of(MAX_VIDEO_DETECTORS + 1);
    // `objects`, the default, is not serving in this repository
    let book = full_book(&repository, MAX_VIDEO_DETECTORS - 1).await;
    for i in 0..MAX_VIDEO_DETECTORS - 1 {
        repository.unload(&format!("d{i}"));
    }
    for i in 0..MAX_VIDEO_DETECTORS - 1 {
        let name = format!("d{}", i + 1);
        assert!(book.load(&name).await.is_ok(), "{name}");
    }
    assert!(
        book.config_for(&AnalyseRequest {
            run_objects: true,
            object_model: "objects".into(),
            ..AnalyseRequest::default()
        })
        .is_ok(),
        "the default is still in the book"
    );
}

#[tokio::test]
async fn a_detector_uploaded_again_is_served_with_the_labels_and_size_of_its_newest_version() {
    let repository = repository_of(1);
    let book = full_book(&repository, 1).await;
    assert_eq!(book.check(&request("d0")), Ok(()));
    assert_eq!(
        book.config_for(&request("d0")).expect("first").labels,
        ["car", "bus"]
    );
    repository.upload("d0", "2", &["plate", "car", "bus"], 640);
    assert_eq!(book.check(&request("d0")), Ok(()));
    let config = book.config_for(&request("d0")).expect("again");
    assert_eq!(config.labels, ["plate", "car", "bus"]);
    assert_eq!(config.objects.as_ref().map(|m| m.input_size), Some(640));
}

#[tokio::test]
async fn a_detector_whose_version_did_not_change_is_not_read_again() {
    let repository = repository_of(1);
    let book = full_book(&repository, 1).await;
    for _ in 0..3 {
        assert_eq!(book.check(&request("d0")), Ok(()));
    }
    assert_eq!(repository.reads.load(Ordering::SeqCst), 1);
}

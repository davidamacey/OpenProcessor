//! The class groups of the tracker profile in a video's analysis (plan 14 section 4.6): each
//! group tracks with its own settings, and the ids are one space.

use super::*;

#[test]
fn each_class_group_tracks_with_its_own_settings_and_the_ids_are_one_space() {
    // person: confirmed on its second sighting; every other class (the default group): its fifth
    const CAR: [f32; 6] = [300.0, 180.0, 400.0, 280.0, 0.9, 1.0];
    let mut cfg = (*config(0)).clone();
    cfg.profile = crate::video::test_support::profile_of(
        "[[group]]\nname = \"person\"\nclasses = [\"person\"]\nmode = \"cascade\"\ntracker = \"person.yml\"\n\
         [[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"default.yml\"\n",
        &[
            ("person.yml", "TargetManagement:\n  probationAge: 1\n"),
            ("default.yml", "TargetManagement:\n  probationAge: 4\n"),
        ],
    );
    let stub = Stub {
        log: Arc::new(Mutex::new(Log::default())),
        objects: vec![PERSON, CAR],
        face_score: 0.0,
        fail_load: false,
        fail_stills: Vec::new(),
        step: 0,
    };
    let mut a = Driver::new(stub, Arc::new(cfg), &faces(false)).expect("an analyser");
    let (mut person_at, mut car_at) = (None, None);
    let mut ids = (None, None);
    for n in 0..8 {
        for o in a.observe(&frame()).expect("observes").obs.objects {
            match (o.class_id, o.target_id) {
                (0, Some(id)) if person_at.is_none() => (person_at, ids.0) = (Some(n), Some(id)),
                (1, Some(id)) if car_at.is_none() => (car_at, ids.1) = (Some(n), Some(id)),
                _ => {}
            }
        }
    }
    let (person_at, car_at) = (person_at.expect("the person"), car_at.expect("the car"));
    assert!(person_at < car_at, "person at {person_at}, car at {car_at}");
    assert_ne!(ids.0, ids.1, "one id space across the groups");
}

mod encoders {
    use super::*;
    use crate::video::encoders::{Cut, EncoderKind, GroupEncoder, TrackEncoders};
    use crate::video::test_support::{EmbedLog, EmbedOutput, FenceLog};

    /// A person group with no encoder and a vehicle group (class `car`) whose tracker file turns
    /// the appearance feature on, with a stub encoder of two values.
    fn config_with_encoder(interval: u32) -> AnalyserConfig {
        let mut cfg = (*config(interval)).clone();
        cfg.profile = crate::video::test_support::profile_of(
            "[[group]]\nname = \"person\"\nclasses = [\"person\"]\nmode = \"cascade\"\ntracker = \"person.yml\"\n\
             [[group]]\nname = \"vehicle\"\nclasses = [\"car\"]\nmode = \"cascade\"\ntracker = \"vehicle.yml\"\n\
             reid = \"stub_encoder\"\ncrop = \"box_rule\"\n\
             [[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"default.yml\"\n",
            &[
                ("person.yml", "TargetManagement:\n  probationAge: 1\n"),
                (
                    "vehicle.yml",
                    "TargetManagement:\n  probationAge: 1\nReID:\n  reidType: 1\n  reidFeatureSize: 2\n  reidHistorySize: 4\n  outputReidTensor: 1\n  keepAspc: 0\n",
                ),
                ("default.yml", "TargetManagement:\n  probationAge: 1\n"),
            ],
        );
        cfg.encoders = Arc::new(TrackEncoders::new(vec![
            None,
            Some(GroupEncoder {
                model: "stub_encoder".to_owned(),
                kind: EncoderKind::Pe,
                cut: Cut::BoxRule,
                input: (224, 224),
                feature_size: 2,
                batch: 32,
            }),
            None,
        ]));
        cfg
    }

    const CAR: [f32; 6] = [300.0, 180.0, 400.0, 280.0, 0.9, 1.0];

    fn run(frames: usize, interval: u32) -> (Vec<Seen>, EmbedLog, FenceLog) {
        let log = EmbedLog::default();
        let fences = FenceLog::default();
        let track = HostTrack::embedding(&log, &fences, 2);
        let seen = run_on(frames, interval, track)
            .into_iter()
            .map(|seen| seen.expect("observes"))
            .collect();
        (seen, log, fences)
    }

    /// Each frame's outcome over `track`.
    fn run_on(frames: usize, interval: u32, track: HostTrack) -> Vec<Result<Seen, AnalyseError>> {
        let stub = Stub {
            log: Arc::new(Mutex::new(Log::default())),
            objects: vec![PERSON, CAR],
            face_score: 0.0,
            fail_load: false,
            fail_stills: Vec::new(),
            step: 0,
        };
        let mut a = Driver::with_track(
            stub,
            track,
            Arc::new(config_with_encoder(interval)),
            &faces(false),
        )
        .expect("an analyser");
        (0..frames).map(|_| a.observe(&frame())).collect()
    }

    #[test]
    fn a_detector_frame_makes_one_embed_call_of_exactly_the_groups_detections_and_other_frames_none()
     {
        let (_, log, _) = run(4, 1);
        let calls = log.lock().expect("log").clone();
        // the detectors run on frames 0 and 2; the person is the other group's, the car the vehicle's
        assert_eq!(calls.len(), 2, "{calls:?}");
        for call in &calls {
            assert_eq!(call.model, "stub_encoder");
            assert_eq!((call.rows, call.shape), (1, [1, 3, 224, 224]));
            // the car's box in frame pixels: the stub's 640 letterbox pads 80 rows above and below
            assert_eq!(call.rois, [[300, 100, 100, 100]]);
        }
    }

    #[test]
    fn the_slot_is_held_until_the_embed_call_is_written_and_released_by_event() {
        let (_, log, fences) = run(4, 1);
        let calls = log.lock().expect("log").len();
        // a slot the decode side let go at its submit would give the track side no frame to read
        // (the embed would fault); one fence per call is what the slot's next writer waits for
        assert_eq!(fences.issued().len(), calls);
        assert!(calls > 0);
    }

    #[test]
    fn the_encoders_feature_reaches_the_tracker_and_the_frames_observation() {
        let (seen, _, _) = run(4, 0);
        let with_features: Vec<usize> = seen
            .iter()
            .map(|s| s.obs.features.len())
            .filter(|n| *n > 0)
            .collect();
        assert!(!with_features.is_empty(), "the car's feature is reported");
        assert!(
            with_features.iter().all(|n| *n == 1),
            "one target has an encoder"
        );
    }

    #[test]
    fn an_encoder_that_answers_not_a_number_is_a_fault_naming_it() {
        let track = HostTrack::default().answering(EmbedOutput::NotANumber);
        let results = run_on(2, 0, track);
        let why = results
            .into_iter()
            .find_map(Result::err)
            .expect("a fault, not a silently dropped feature");
        assert!(
            why.0.contains("stub_encoder") && why.0.contains("finite"),
            "{}",
            why.0
        );
    }

    #[test]
    fn an_encoder_that_answers_zeros_gives_no_feature_and_no_fault() {
        let track = HostTrack::default().answering(EmbedOutput::Zeros);
        for seen in run_on(4, 0, track) {
            let seen = seen.expect("a zero vector is no fault");
            assert!(seen.obs.features.is_empty());
        }
    }
}

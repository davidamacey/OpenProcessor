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

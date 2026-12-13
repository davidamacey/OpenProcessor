//! The host replay of the tracker comparison (plan 14 section 7.1, level 2): the example's library
//! function over a tiny capture.

use std::path::Path;

use gpu_track::profile::Profile;

#[path = "../examples/replay_arms.rs"]
#[expect(
    dead_code,
    reason = "the example's command line is not what the tests call"
)]
mod replay_arms;

use replay_arms::{Options, ReplayError, replay};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/replay");

fn capture() -> String {
    std::fs::read_to_string(Path::new(DIR).join("capture.jsonl")).expect("the capture is readable")
}

fn profile(text: &str) -> Profile {
    Profile::parse(text, Path::new(DIR)).expect("the profile parses")
}

fn fixture_profile() -> Profile {
    Profile::from_file(&Path::new(DIR).join("profile.toml")).expect("the profile reads")
}

#[test]
fn the_tiny_capture_writes_motchallenge_lines_by_class_name() {
    let out = replay(&capture(), "tiny", &fixture_profile(), Options::default()).unwrap();
    let rows: Vec<Vec<&str>> = out.mot.lines().map(|l| l.split(',').collect()).collect();
    assert!(rows.iter().all(|r| r.len() == 8), "{}", out.mot);
    let ids_of = |class: &str| -> Vec<&str> {
        let mut ids: Vec<&str> = rows
            .iter()
            .filter(|r| r[7] == class)
            .map(|r| r[1])
            .collect();
        ids.dedup();
        ids
    };
    // one id each, kept across the skipped frame 5
    assert_eq!(ids_of("car").len(), 1, "{}", out.mot);
    assert_eq!(ids_of("person").len(), 1, "{}", out.mot);
    assert_ne!(ids_of("car"), ids_of("person"));
    let car_frames: Vec<&str> = rows
        .iter()
        .filter(|r| r[7] == "car")
        .map(|r| r[0])
        .collect();
    assert!(
        car_frames.contains(&"5") && car_frames.contains(&"9"),
        "{car_frames:?}"
    );
    // a target is reported after its probation (frame 2), at the filter's box near the detector's
    let first = rows.iter().find(|r| r[7] == "car").unwrap();
    let left: f32 = first[2].parse().unwrap();
    assert_eq!(first[0], "2");
    assert!((110.0..130.0).contains(&left), "{}", out.mot);
    assert_eq!(&first[3..6], ["200.00", "60.00", "40.00"], "{}", out.mot);
    assert!(out.vectors.is_none() && out.timing.is_none());
}

#[test]
fn a_replay_is_deterministic() {
    let a = replay(&capture(), "tiny", &fixture_profile(), Options::default()).unwrap();
    let b = replay(&capture(), "tiny", &fixture_profile(), Options::default()).unwrap();
    assert_eq!(a.mot, b.mot);
}

#[test]
fn track_vectors_and_timing_are_written_when_asked() {
    let options = Options {
        vectors: true,
        timing: true,
    };
    let out = replay(&capture(), "tiny", &fixture_profile(), options).unwrap();
    let vectors = out.vectors.expect("vectors asked");
    // the person ends after its shadow age; the car lives to the last frame
    let ended: Vec<serde_json::Value> = vectors
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(ended.len(), 1, "{vectors}");
    assert_eq!(ended[0]["dim"], 4);
    assert_eq!(ended[0]["clip"], "tiny");
    let timing = out.timing.expect("timing asked");
    assert!(timing.starts_with("frame,live,nanos\n"));
    // eight frames ran (frame 5 was skipped)
    assert_eq!(timing.lines().count(), 1 + 8, "{timing}");
}

#[test]
fn a_capture_without_the_profiles_encoder_is_refused_naming_it() {
    let other = profile(
        &std::fs::read_to_string(Path::new(DIR).join("profile.toml"))
            .unwrap()
            .replace("\"enc\"", "\"other_encoder\""),
    );
    let error = replay(&capture(), "tiny", &other, Options::default()).unwrap_err();
    assert!(
        matches!(error, ReplayError::MissingEncoder { .. }),
        "{error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("other_encoder") && message.contains("`default`"),
        "{message}"
    );
}

#[test]
fn a_class_the_capture_does_not_name_is_refused() {
    let text = capture().replace("\"class\": \"car\"", "\"class\": \"boat\"");
    let error = replay(&text, "tiny", &fixture_profile(), Options::default()).unwrap_err();
    assert!(matches!(error, ReplayError::UnknownClass { .. }), "{error}");
}

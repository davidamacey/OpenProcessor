//! Which pictures the decode side asks the decoder for: one that no detector, no tracker and no
//! still reads is refused before it is mapped, and counted all the same.

use std::sync::atomic::Ordering;

use super::*;
use crate::video::ring::rgb_bytes;
use crate::video::stage::{BASE_SLOTS, surface_bytes};
use crate::video::test_support::show;

/// The picture `n` half seconds into the video.
fn at(n: i64) -> DecodedFrame {
    DecodedFrame {
        pts_us: n * 500_000,
        ..frame()
    }
}

/// Shows `pictures` pictures as the card's decoder does, asking first, and gives which were asked
/// for and what the track side made of each.
fn play(driver: &mut Driver, pictures: i64) -> (Vec<bool>, Vec<String>) {
    let mut asked = Vec::new();
    let mut seen = Vec::new();
    for n in 0..pictures {
        let wanted = driver.decode.wants(&at(n).picture()).expect("an answer");
        if wanted {
            driver.decode.frame(&at(n)).expect("a frame");
        }
        asked.push(wanted);
        match driver.track.next().expect("a ticket") {
            Next::Frame { obs, still, .. } => seen.push(format!("{obs:?} {still:?}")),
            Next::End(_) => panic!("the stream ended"),
        }
    }
    (asked, seen)
}

#[test]
fn only_the_detectors_pictures_are_asked_for_and_the_others_are_counted_and_observed() {
    let (mut asking, log) = analyser(vec![PERSON], 0.0, 1, false);
    let (asked, seen) = play(&mut asking, 6);
    assert_eq!(asked, [true, false, true, false, true, false]);
    assert_eq!(log.lock().expect("log").loads, 3);
    let totals = asking.decode.totals();
    assert_eq!((totals.frames, totals.detector_frames), (6, 3));
    // a decoder that never asks gives every picture: the observations are the same
    let (mut given, _) = analyser(vec![PERSON], 0.0, 1, false);
    let all: Vec<String> = (0..6)
        .map(|n| given.observe(&at(n)).expect("observes"))
        .map(|seen| format!("{:?} {:?}", seen.obs, seen.still))
        .collect();
    assert_eq!(seen, all);
}

#[test]
fn the_visual_tracker_asks_for_every_picture() {
    let pixels = Moving {
        step: -1,
        last_seen: 100,
        loads: Arc::default(),
        slots: HostSlots::default(),
    };
    let mut driver = Driver::new(pixels, visual_config(1), &faces(false)).expect("an analyser");
    for n in 0..4 {
        let picture = DecodedFrame {
            pts_us: n,
            ..frame()
        };
        assert!(
            driver.decode.wants(&picture.picture()).expect("an answer"),
            "picture {n}"
        );
        driver.observe(&picture).expect("observes");
    }
}

#[test]
fn a_video_with_no_detector_asks_for_the_pictures_of_its_stills() {
    let mut cfg = (*config(0)).clone();
    cfg.objects = None;
    cfg.labels.clear();
    let stub = Stub {
        log: Arc::default(),
        objects: Vec::new(),
        face_score: 0.0,
        fail_load: false,
        fail_stills: Vec::new(),
        step: 0,
    };
    let request = AnalyseRequest {
        sample_every_s: 1.0,
        run_objects: false,
        ..AnalyseRequest::default()
    };
    let mut driver = Driver::new(stub, Arc::new(cfg), &request).expect("an analyser");
    let (asked, seen) = play(&mut driver, 6);
    assert_eq!(asked, [true, false, true, false, true, false]);
    let stills = seen.iter().map(|s| s.ends_with("Encoded"));
    assert_eq!(
        stills.collect::<Vec<_>>(),
        asked,
        "each asked for its still"
    );
}

#[test]
fn a_refused_picture_still_makes_the_decoders_charge_true() {
    let slots = HostSlots::default();
    let pixels = Moving {
        step: -1,
        last_seen: 100,
        loads: Arc::default(),
        slots: slots.clone(),
    };
    let mut driver = Driver::new(pixels, config(1), &faces(false)).expect("an analyser");
    let base = BASE_SLOTS
        * rgb_bytes(FrameSize {
            width: W,
            height: H,
        });
    let surface = surface_bytes(PixelFormat::Nv12, W, H);
    let held = || slots.cap.in_use.load(Ordering::SeqCst) - base;
    // before the presentation start: never shown, and the first the decoder says of its surfaces
    let mut early = at(-1);
    early.decode_surfaces = 5;
    assert!(!driver.decode.wants(&early.picture()).expect("an answer"));
    assert_eq!(held(), 5 * surface);
    assert_eq!(driver.decode.frames_shown(), 0, "it is not a shown frame");
    show(&mut *driver.decode, &at(0)).expect("a detector frame");
    let mut plain = at(1);
    plain.decode_surfaces = 6;
    assert!(!driver.decode.wants(&plain.picture()).expect("an answer"));
    assert_eq!(held(), 6 * surface);
}

#[test]
fn a_sink_that_failed_refuses_the_next_picture_with_the_same_error() {
    let stub = Stub {
        log: Arc::default(),
        objects: vec![PERSON],
        face_score: 0.0,
        fail_load: true,
        fail_stills: Vec::new(),
        step: 0,
    };
    let mut driver = Driver::new(stub, config(1), &faces(false)).expect("an analyser");
    let first = show(&mut *driver.decode, &at(0)).expect_err("the card is gone");
    let next = driver
        .decode
        .wants(&at(1).picture())
        .expect_err("the run is over");
    assert_eq!(next.to_string(), first.to_string());
}

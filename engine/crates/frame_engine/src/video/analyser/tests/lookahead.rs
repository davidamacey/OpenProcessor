//! The look-ahead and the admission by bytes (plan 06b sections 4.4 and 9.2, tests 1, 2 and 15):
//! the golden's observations at every look-ahead with answers out of order, the slots a video
//! holds, and the cap a video is admitted under, its decoder's charge made true at its frames.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use gpu_video::session::PixelFormat;

use super::golden::{
    Clip, GoldenCard, Pic, Scramble, clips, config, decoded, fixture_observations, observations_on,
    observations_with, request,
};
use crate::video::analyser::decode::Charged;
use crate::video::analyser::{AnalyserConfig, StageSetup, stages};
use crate::video::encoders::{Cut, EncoderKind, GroupEncoder, TrackEncoders};
use crate::video::ring::{SlotMemory, rgb_bytes};
use crate::video::sampling::{FrameSize, frame_geometry};
use crate::video::stage::{
    BASE_SLOTS, Bounds, Halt, Hold, StageError, StagePair, decoder_estimate, lookahead,
    ring_target, surface_bytes,
};
use crate::video::test_support::{EmbedLog, FenceLog, HostSlots, HostTrack, profile_of};

/// Videos on the card for a look-ahead of 4, 2 and 1 detector frames.
const ACTIVE: [u32; 3] = [1, 2, 4];

fn clip(name: &str) -> Clip {
    clips()
        .into_iter()
        .find(|c| c.name == name)
        .expect("a golden clip")
}

/// The shown size of the clip's first frame.
fn shown(clip: &Clip) -> FrameSize {
    let c = clip.container;
    frame_geometry((0, 0, c.width, c.height), c, clip.rotation).shown
}

/// What admitting `clip` takes from the cap: the ring's base slots and the decoder's estimate.
fn admission_bytes(clip: &Clip) -> usize {
    BASE_SLOTS * rgb_bytes(shown(clip)) + decoder_estimate(clip.container)
}

fn pair(clip: &Clip, slots: &HostSlots, busy: Duration) -> Result<StagePair, StageError> {
    stages(
        GoldenCard {
            slots: slots.clone(),
            scramble: None,
        },
        HostTrack::default(),
        StageSetup {
            config: Arc::new(config(clip)),
            request: request(clip),
            container: clip.container,
            halt: Halt::new(Box::new(|| None)),
            bounds: Bounds {
                busy,
                ..Bounds::for_idle(Duration::from_secs(5))
            },
            active_videos: Arc::new(|| 1),
        },
    )
}

#[test]
fn the_lookahead_follows_the_videos_on_the_card() {
    assert_eq!(ACTIVE.map(lookahead), [4, 2, 1]);
    assert_eq!((lookahead(0), lookahead(3), lookahead(16)), (4, 2, 1));
    assert_eq!(
        ring_target(4, 1, Hold::EveryFrame),
        9,
        "W (interval + 1) + 1"
    );
    assert_eq!(ring_target(4, 1, Hold::DetectorFrames), 6, "W + 2");
    assert_eq!(ring_target(1, 1, Hold::DetectorFrames), BASE_SLOTS);
    assert_eq!(ring_target(4, 1, Hold::Nothing), BASE_SLOTS);
}

// -- test 1: the golden at every look-ahead ------------------------------------------------------

#[test]
fn the_observations_equal_the_golden_at_every_lookahead_and_for_three_videos_at_once() {
    for active in ACTIVE {
        for videos in [1, 3] {
            let scramble = Arc::new(Scramble::default());
            std::thread::scope(|s| {
                for _ in 0..videos {
                    let scramble = Arc::clone(&scramble);
                    s.spawn(move || {
                        for clip in clips() {
                            let card = GoldenCard {
                                slots: HostSlots::default(),
                                scramble: Some(Arc::clone(&scramble)),
                            };
                            assert_eq!(
                                observations_on(&clip, card, active),
                                fixture_observations(clip.name),
                                "{} at {active} videos on the card, {videos} at once",
                                clip.name
                            );
                        }
                    });
                }
            });
            assert!(
                scramble.reordered(),
                "the answers came back in order at {active} videos, {videos} at once"
            );
        }
    }
}

// -- test 2: the slots a video holds -------------------------------------------------------------

#[test]
fn the_decode_side_holds_no_more_slots_than_its_lookahead_and_grows_to_it() {
    // the visual clips without a size change: every slot is of one size
    let visual: Vec<Clip> = clips()
        .into_iter()
        .filter(|c| c.visual && c.name != "size")
        .collect();
    assert!(!visual.is_empty());
    for clip in &visual {
        // W by hand, not through `lookahead`, so the test checks it
        for (active, w) in [(1, 4), (2, 2), (4, 1)] {
            let card = GoldenCard {
                slots: HostSlots::default(),
                scramble: Some(Arc::default()),
            };
            let peak = Arc::clone(&card.slots.peak);
            observations_on(clip, card, active);
            let target = w * (clip.interval as usize + 1) + 1;
            let peak = peak.load(Ordering::SeqCst);
            assert!(
                peak <= target.max(BASE_SLOTS),
                "{} at W {w}: {peak} slots against a target of {target}",
                clip.name
            );
            if active == 1 {
                assert!(
                    peak > BASE_SLOTS,
                    "{}: the ring grew to look ahead",
                    clip.name
                );
            }
        }
    }
}

/// The settings of the visual-free clip with an appearance encoder on the group that takes
/// `class` (every other class: a group without one).
fn encoder_config(clip: &Clip, class: &str) -> AnalyserConfig {
    let mut cfg = config(clip);
    cfg.profile = profile_of(
        &format!(
            "[[group]]\nname = \"tracked\"\nclasses = [\"{class}\"]\nmode = \"cascade\"\ntracker = \"t.yml\"\n\
             reid = \"stub_encoder\"\ncrop = \"box_rule\"\n\
             [[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"d.yml\"\n"
        ),
        &[
            (
                "t.yml",
                "TargetManagement:\n  probationAge: 1\nReID:\n  reidType: 1\n  reidFeatureSize: 2\n  reidHistorySize: 4\n  outputReidTensor: 1\n  keepAspc: 0\n",
            ),
            ("d.yml", "TargetManagement:\n  probationAge: 1\n"),
        ],
    );
    cfg.encoders = Arc::new(TrackEncoders::new(vec![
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

/// The most slots a run of `clip` held, as one of `active` videos on the card, and the encoder
/// calls it made. With `grows_past`, the first encoder call waits until the ring has held more
/// slots than that at once, so the decode side is ahead of the track side by a fact the run
/// reaches, not by the time a loaded host gives it.
fn peak_and_embeds(
    clip: &Clip,
    cfg: AnalyserConfig,
    active: u32,
    grows_past: Option<usize>,
) -> (usize, usize) {
    let card = GoldenCard {
        slots: HostSlots::default(),
        scramble: Some(Arc::default()),
    };
    let peak = Arc::clone(&card.slots.peak);
    let embeds = EmbedLog::default();
    // a slow encoder keeps the track side behind, so the decode side grows the ring to its target
    let mut track = HostTrack::embedding(&embeds, &FenceLog::default(), 2)
        .slow_embeds(Duration::from_millis(40));
    if let Some(slots) = grows_past {
        track = track.first_embed_waits_for_slots_past(&peak, slots);
    }
    observations_with(
        clip,
        cfg,
        card,
        track,
        Bounds::for_idle(Duration::from_secs(5)),
        active,
    );
    let calls = embeds.lock().expect("log").len();
    (peak.load(Ordering::SeqCst), calls)
}

#[test]
fn an_encoder_alone_holds_the_detector_frames_only_not_the_lookahead_of_every_frame() {
    let sort = clip("sort");
    assert!(!sort.visual);
    for (active, w) in [(1u32, 4usize), (2, 2), (4, 1)] {
        let (peak, calls) = peak_and_embeds(
            &sort,
            encoder_config(&sort, "person"),
            active,
            (w == 4).then_some(BASE_SLOTS),
        );
        assert!(calls > 0, "the encoder was called");
        let detector_frames = BASE_SLOTS.max(w + 2);
        if w == 4 {
            assert!(peak > BASE_SLOTS, "the ring grew to look ahead");
        }
        assert!(
            peak <= detector_frames,
            "W {w}: {peak} slots against {detector_frames} (every frame would hold {})",
            w * (sort.interval as usize + 1) + 1
        );
    }
}

#[test]
fn an_encoder_wait_is_inside_the_decode_sides_stall_bound() {
    // the track side's first ticket waits for the encoder longer than the stall of a video with
    // no encoder: the decode side, blocked on a full channel, must not call that a stall
    let sort = clip("sort");
    let track = HostTrack::embedding(&EmbedLog::default(), &FenceLog::default(), 2)
        .slow_first_embed(Duration::from_millis(900));
    let bounds = Bounds {
        answers: Duration::from_millis(250),
        busy: Duration::from_secs(1),
        stall: Duration::from_millis(400),
    };
    observations_with(
        &sort,
        encoder_config(&sort, "person"),
        GoldenCard::default(),
        track,
        bounds,
        1,
    );
}

#[test]
fn a_group_this_video_cannot_reach_holds_nothing() {
    // a faces-only video: the person group's encoder is never asked
    let sort = clip("sort");
    let mut cfg = encoder_config(&sort, "person");
    cfg.objects = None;
    let (peak, calls) = peak_and_embeds(&sort, cfg, 1, None);
    assert_eq!(calls, 0);
    assert_eq!(peak, BASE_SLOTS, "nothing outlives its frame's submit");
}

// -- test 15: admission by bytes -----------------------------------------------------------------

#[test]
fn a_video_that_can_never_fit_is_a_fault_at_once() {
    let clip = clip("marks");
    let slots = HostSlots::capped(admission_bytes(&clip) - 1);
    let start = Instant::now();
    let bound = Duration::from_secs(60);
    let Err(StageError::Fault(why)) = pair(&clip, &slots, bound) else {
        panic!("a fault");
    };
    // far below the wait it must not take, far above what a loaded host adds
    assert!(start.elapsed() < bound / 2, "{:?}", start.elapsed());
    assert!(why.contains("never fits"), "{why}");
    assert_eq!(slots.cap.in_use.load(Ordering::SeqCst), 0);
}

#[test]
fn a_full_card_is_retried_within_the_bound_then_busy_and_a_freed_one_admits() {
    let clip = clip("marks");
    let need = admission_bytes(&clip);
    let slots = HostSlots::capped(need);
    let other = slots.charge(1).expect("room");
    let start = Instant::now();
    let bound = Duration::from_millis(150);
    let Err(StageError::Busy(why)) = pair(&clip, &slots, bound) else {
        panic!("busy");
    };
    assert!(start.elapsed() >= bound, "{:?}", start.elapsed());
    assert!(!why.contains("resume at"), "{why}");
    assert_eq!(slots.cap.in_use.load(Ordering::SeqCst), 1, "nothing kept");
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(60));
        drop(other);
    });
    let pair = pair(&clip, &slots, Duration::from_secs(2)).expect("admitted once freed");
    assert_eq!(slots.cap.in_use.load(Ordering::SeqCst), need);
    drop(pair);
    assert_eq!(slots.cap.in_use.load(Ordering::SeqCst), 0, "all given back");
}

#[test]
fn a_refused_growth_keeps_the_ring_and_the_observations() {
    let clip = clip("marks");
    let slots = HostSlots::capped(admission_bytes(&clip) + rgb_bytes(shown(&clip)));
    let card = GoldenCard {
        slots: slots.clone(),
        scramble: Some(Arc::default()),
    };
    assert_eq!(
        observations_on(&clip, card, 1),
        fixture_observations(clip.name)
    );
    assert_eq!(slots.peak.load(Ordering::SeqCst), BASE_SLOTS + 1);
}

#[test]
fn the_decoders_charge_is_made_true_at_its_frames() {
    let clip = clip("marks");
    let slot = rgb_bytes(shown(&clip));
    let surface = surface_bytes(
        PixelFormat::Nv12,
        clip.container.width,
        clip.container.height,
    );
    let estimate = decoder_estimate(clip.container);
    let slots = HostSlots::capped(BASE_SLOTS * slot + estimate);
    let StagePair { mut decode, track } =
        pair(&clip, &slots, Duration::from_millis(100)).expect("admitted");
    let in_use = || slots.cap.in_use.load(Ordering::SeqCst);
    assert_eq!(in_use(), BASE_SLOTS * slot + estimate);
    let frame = |n: i64, surfaces: usize| {
        let mut f = decoded(&Pic {
            pts_us: n * 40_000,
            width: clip.container.width,
            height: clip.container.height,
        });
        f.decode_surfaces = u32::try_from(surfaces).expect("a count");
        f
    };
    decode.frame(&frame(0, 5)).expect("a reduction");
    assert_eq!(in_use(), BASE_SLOTS * slot + 5 * surface);
    assert_eq!(
        slots.cap.low.load(Ordering::SeqCst),
        BASE_SLOTS * slot + 5 * surface,
        "no moment of the reduction held less than the decoder needs"
    );
    decode.frame(&frame(1, 6)).expect("a top-up inside the cap");
    assert_eq!(in_use(), BASE_SLOTS * slot + 6 * surface);
    let past = estimate / surface + 1;
    let refused = decode.frame(&frame(2, past)).expect_err("past the cap");
    assert!(refused.to_string().contains("busy"), "{refused}");
    assert_eq!(
        in_use(),
        BASE_SLOTS * slot + 6 * surface,
        "the charge held is kept"
    );
    drop((decode, track));
    assert_eq!(in_use(), 0);
}

#[test]
fn a_reduction_inside_a_charge_takes_the_smaller_one_first_and_keeps_the_larger_without_room() {
    let held = |slots: &HostSlots| slots.cap.in_use.load(Ordering::SeqCst);
    // eight surfaces of 100 bytes, and room for the smaller charge beside the larger: exchanged,
    // never under the new need
    let slots = HostSlots::capped(1000);
    let mut charged = Charged::admitted(800, |n| slots.charge(n)).expect("room");
    charged.shrink_to(650, |n| slots.charge(n));
    assert_eq!((charged.bytes(), held(&slots)), (650, 650));
    assert_eq!(slots.cap.low.load(Ordering::SeqCst), 650);
    drop(charged);
    assert_eq!(held(&slots), 0);
    // no room beside it: the whole surface is given back, the part of one is not
    let slots = HostSlots::capped(800);
    let mut charged = Charged::admitted(800, |n| slots.charge(n)).expect("room");
    let other = slots.charge(1).expect_err("a full card");
    assert!(other.to_string().contains("full"), "{other}");
    charged.shrink_to(790, |n| slots.charge(n));
    assert_eq!((charged.bytes(), held(&slots)), (800, 800));
    // a later reduction goes through once whole surfaces made the room
    charged.shrink_to(90, |n| slots.charge(n));
    assert_eq!((charged.bytes(), held(&slots)), (90, 90));
}

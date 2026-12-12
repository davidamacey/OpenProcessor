//! The look-ahead and the admission by bytes (plan 06b sections 4.4 and 9.2, tests 1, 2 and 15):
//! the golden's observations at every look-ahead with answers out of order, the slots a video
//! holds, and the cap a video is admitted under, its decoder's charge made true at its frames.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use gpu_video::session::PixelFormat;

use super::golden::{
    Clip, GoldenCard, Pic, Scramble, clips, config, decoded, fixture_observations, observations_on,
    request,
};
use crate::video::analyser::{StageSetup, stages};
use crate::video::ring::{SlotMemory, rgb_bytes};
use crate::video::sampling::{FrameSize, frame_geometry};
use crate::video::stage::{
    BASE_SLOTS, Bounds, Halt, POLL, StageError, StagePair, decoder_estimate, lookahead,
    ring_target, surface_bytes,
};
use crate::video::test_support::{HostSlots, HostTrack};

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
    assert_eq!(ring_target(4, 1, true), 9, "W (interval + 1) + 1");
    assert_eq!(ring_target(4, 1, false), BASE_SLOTS);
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

// -- test 15: admission by bytes -----------------------------------------------------------------

#[test]
fn a_video_that_can_never_fit_is_a_fault_at_once() {
    let clip = clip("marks");
    let slots = HostSlots::capped(admission_bytes(&clip) - 1);
    let start = Instant::now();
    let Err(StageError::Fault(why)) = pair(&clip, &slots, Duration::from_secs(5)) else {
        panic!("a fault");
    };
    assert!(start.elapsed() < POLL, "{:?}", start.elapsed());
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

//! Target lifecycle and the video service's safety-net expiry.
//!
//! Lifecycle, from the Gst-nvtracker documentation (Target Management): a new target is
//! tentative (on probation, not reported); it becomes active when its age exceeds `probationAge`
//! and a detection is associated with it; a miss during probation raises the shadow age and ends
//! the target when it reaches `earlyTerminationAge`; an active or inactive target that misses is
//! tracked in shadow mode, its shadow age counting every frame without a detection, and ends when
//! the shadow age exceeds `maxShadowTrackingAge`. A target whose visual tracker is still confident
//! (at least `minTrackerConfidence`) stays active through a miss; without a visual tracker
//! (`None`) a miss makes it inactive at once.
//!
//! Expiry, ported from `engine/video_engine/src/core/track_state.cpp`: a track not seen for more
//! than `expiry_frames` detector frames is ended by the video service as a safety net, and that
//! expiry must exceed the tracker's `maxShadowTrackingAge`, otherwise a target the tracker still
//! holds in shadow mode (and may re-associate) is ended by the service and one object becomes two
//! tracks. Both are counted in detector frames, the tracker's own unit: a frame the detector
//! skipped does not age a target, so counting the expiry in every frame would end a held target
//! at detector interval 2 and above.

use std::collections::BTreeMap;

/// Detector frames without a sighting after which the safety net ends a track.
pub const TRACK_EXPIRY_FRAMES: u32 = 150;

/// True when an expiry of `expiry_frames` leaves the tracker's shadow tracking intact.
#[must_use]
pub const fn expiry_exceeds_shadow_age(expiry_frames: u32, max_shadow_tracking_age: u32) -> bool {
    expiry_frames > max_shadow_tracking_age
}

/// A refused lifecycle setting.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum LifecycleError {
    /// The expiry does not exceed the shadow age.
    #[error(
        "track expiry of {expiry} frames does not exceed the tracker's maxShadowTrackingAge of {max_shadow}; a target in shadow tracking would be ended and split in two"
    )]
    ExpiryNotAboveShadowAge {
        /// The expiry asked for.
        expiry: u32,
        /// The tracker's `maxShadowTrackingAge`.
        max_shadow: u32,
    },
    /// The expiry does not exceed the shadow age plus the frames a target is held for re-association.
    #[error(
        "track expiry of {expiry} frames does not exceed maxShadowTrackingAge {max_shadow} plus maxTrackletMatchingTimeSearchRange {search_range}; a target held for re-association would be ended and split in two"
    )]
    ExpiryNotAboveReassociationWindow {
        /// The expiry asked for.
        expiry: u32,
        /// The tracker's `maxShadowTrackingAge`.
        max_shadow: u32,
        /// The tracker's `maxTrackletMatchingTimeSearchRange`.
        search_range: u32,
    },
}

/// Where a target is in its life.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetState {
    /// Created, not yet reported.
    Tentative,
    /// Reported downstream.
    Active,
    /// Tracked in shadow mode, not reported.
    Inactive,
    /// Ended.
    Terminated,
}

/// The `TargetManagement` keys the lifecycle reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LifecycleParams {
    /// `probationAge`.
    pub probation_age: u32,
    /// `earlyTerminationAge`.
    pub early_termination_age: u32,
    /// `maxShadowTrackingAge`.
    pub max_shadow_tracking_age: u32,
    /// `minTrackerConfidence`.
    pub min_tracker_confidence: f32,
    /// Whether a frame the detector skipped counts toward a target's age. `probationAge` is
    /// "length of probationary period in # of frames" (Gst-nvtracker): counted in detector frames
    /// only, a target at detector interval 1 stays on probation twice as long in frames.
    pub age_skipped_frames: bool,
}

/// What happened to a target in one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Observation {
    /// A detection was associated with it.
    Matched,
    /// No detection was associated with it.
    Missed,
}

/// One target's state machine.
#[derive(Debug, Clone)]
pub struct Lifecycle {
    params: LifecycleParams,
    state: TargetState,
    age: u32,
    shadow_age: u32,
}

impl Lifecycle {
    /// A target created from a detection in the current frame (age 1): on probation, or active at
    /// once when `probationAge` is 0.
    #[must_use]
    pub fn new(params: LifecycleParams) -> Self {
        let state = if params.probation_age == 0 {
            TargetState::Active
        } else {
            TargetState::Tentative
        };
        Self {
            params,
            state,
            age: 1,
            shadow_age: 0,
        }
    }

    /// Advances one frame. `tracker_confidence` is the visual tracker's confidence in the target
    /// this frame, `None` when there is no visual tracker. A terminated target stays terminated.
    pub fn step(&mut self, obs: Observation, tracker_confidence: Option<f32>) -> TargetState {
        if self.state == TargetState::Terminated {
            return self.state;
        }
        self.age = self.age.saturating_add(1);
        self.state = match obs {
            Observation::Matched => self.on_match(),
            Observation::Missed => self.on_miss(tracker_confidence),
        };
        self.state
    }

    fn on_match(&mut self) -> TargetState {
        self.shadow_age = 0;
        if self.state == TargetState::Tentative && self.age <= self.params.probation_age {
            TargetState::Tentative
        } else {
            TargetState::Active
        }
    }

    fn on_miss(&mut self, tracker_confidence: Option<f32>) -> TargetState {
        self.shadow_age = self.shadow_age.saturating_add(1);
        if self.state == TargetState::Tentative {
            return if self.shadow_age >= self.params.early_termination_age {
                TargetState::Terminated
            } else {
                TargetState::Tentative
            };
        }
        if self.shadow_age > self.params.max_shadow_tracking_age {
            return TargetState::Terminated;
        }
        match tracker_confidence {
            Some(c) if c >= self.params.min_tracker_confidence => TargetState::Active,
            _ => TargetState::Inactive,
        }
    }

    /// One frame the detector skipped: nothing is associated and nothing ages, but the visual
    /// tracker's confidence still decides whether the target is reported. Gst-nvtracker (Target
    /// Management): a target whose tracker confidence is lower than `minTrackerConfidence` on the
    /// fly is tracked in shadow mode, not reported; it becomes active again when the confidence
    /// returns. Without a localization (`None`) the state does not change. Nothing ages, unless
    /// `age_skipped_frames` is set, which counts the frame toward the age. A terminated target
    /// stays so.
    pub fn step_skipped(&mut self, tracker_confidence: Option<f32>) -> TargetState {
        if self.params.age_skipped_frames && self.state != TargetState::Terminated {
            self.age = self.age.saturating_add(1);
        }
        if matches!(self.state, TargetState::Active | TargetState::Inactive)
            && let Some(c) = tracker_confidence
        {
            self.state = if c >= self.params.min_tracker_confidence {
                TargetState::Active
            } else {
                TargetState::Inactive
            };
        }
        self.state
    }

    /// The current state.
    #[must_use]
    pub fn state(&self) -> TargetState {
        self.state
    }

    /// Frames since creation, the creation frame counted.
    #[must_use]
    pub fn age(&self) -> u32 {
        self.age
    }

    /// Frames in a row without an association.
    #[must_use]
    pub fn shadow_age(&self) -> u32 {
        self.shadow_age
    }
}

/// The safety net: ends a target not seen for more than the expiry before the current detector frame.
#[derive(Debug)]
pub struct ExpiryNet {
    expiry_frames: u64,
    next_seq: u64,
    live: BTreeMap<u64, Sighting>,
}

#[derive(Debug, Clone, Copy)]
struct Sighting {
    seq: u64,
    last_frame: u64,
}

impl ExpiryNet {
    /// A net with `expiry_frames` over a tracker whose shadow age is `max_shadow_tracking_age`.
    ///
    /// # Errors
    /// [`LifecycleError::ExpiryNotAboveShadowAge`] when the expiry does not exceed the shadow age.
    pub fn new(expiry_frames: u32, max_shadow_tracking_age: u32) -> Result<Self, LifecycleError> {
        if !expiry_exceeds_shadow_age(expiry_frames, max_shadow_tracking_age) {
            return Err(LifecycleError::ExpiryNotAboveShadowAge {
                expiry: expiry_frames,
                max_shadow: max_shadow_tracking_age,
            });
        }
        Ok(Self {
            expiry_frames: u64::from(expiry_frames),
            next_seq: 0,
            live: BTreeMap::new(),
        })
    }

    /// Records a sighting of `target_id` at detector frame `frame_no`. A target the net ended and
    /// that shows again starts a new entry (the tracker's own mistake, per the expiry rule).
    pub fn observe(&mut self, target_id: u64, frame_no: u64) {
        let next_seq = &mut self.next_seq;
        let entry = self.live.entry(target_id).or_insert_with(|| {
            *next_seq += 1;
            Sighting {
                seq: *next_seq,
                last_frame: frame_no,
            }
        });
        entry.last_frame = frame_no;
    }

    /// Ends a live target; false when it is not live (never seen, or already ended).
    pub fn end(&mut self, target_id: u64) -> bool {
        self.live.remove(&target_id).is_some()
    }

    /// Ends every live target not seen for more than the expiry before detector frame `frame_no`, in order of
    /// first sight.
    pub fn reap(&mut self, frame_no: u64) -> Vec<u64> {
        let expiry = self.expiry_frames;
        let stale: Vec<u64> = self
            .live
            .iter()
            .filter(|(_, s)| frame_no > s.last_frame && frame_no - s.last_frame > expiry)
            .map(|(&id, _)| id)
            .collect();
        self.take_in_order(stale)
    }

    /// Ends every live target (end of stream), in order of first sight.
    pub fn end_all(&mut self) -> Vec<u64> {
        let all: Vec<u64> = self.live.keys().copied().collect();
        self.take_in_order(all)
    }

    /// Live targets.
    #[must_use]
    pub fn live(&self) -> usize {
        self.live.len()
    }

    fn take_in_order(&mut self, mut ids: Vec<u64>) -> Vec<u64> {
        ids.sort_by_key(|id| self.live.get(id).map_or(u64::MAX, |s| s.seq));
        for id in &ids {
            self.live.remove(id);
        }
        ids
    }
}

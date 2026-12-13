//! What a tracker profile asks of the card: which of its groups run a correlation-filter visual
//! tracker, and with which tables.

use gpu_track::classes::ClassTrackers;
use gpu_track::config::VisualTrackerType;
use gpu_track::dcf::{Dcf, DcfParams};
use gpu_track::profile::{Profile, Resolution};

use super::{AnalyserConfig, TrackCard};
use crate::video::encoders::TrackEncoders;
use crate::video::stage::{Hold, StageError};

/// The correlation filter's tables of each group of `profile`, in the profile's order; `None` for a
/// group whose tracker file selects no visual tracker.
///
/// # Errors
///
/// The text naming the group whose tables do not build.
pub fn visual_params(profile: &Profile) -> Result<Vec<Option<DcfParams>>, String> {
    profile
        .groups()
        .iter()
        .map(|group| {
            (group.tracker.visual.tracker == VisualTrackerType::Dcf)
                .then(|| DcfParams::from_config(&group.tracker))
                .transpose()
                .map_err(|e| format!("group `{}`: the visual tracker: {e}", group.name))
        })
        .collect()
}

/// The trackers of one video: the class groups of its profile over its detector's labels, which
/// group takes each class, and the correlation filter of each group its detections can reach (the
/// groups of the object detector's classes when it runs, the faces' group when `faces` is on). A
/// group no detection reaches has no filter made for it.
///
/// # Errors
///
/// [`StageError::Fault`] when the profile cannot be resolved against the labels, a group's filter
/// tables do not build, or the card gives no backend for a filter.
pub(super) fn open<T: TrackCard>(
    config: &AnalyserConfig,
    faces: bool,
    track: &mut T,
) -> Result<Opened<T::Backend>, StageError> {
    let trackers = ClassTrackers::new(&config.profile, &config.labels, config.face_class())
        .map_err(|e| StageError::Fault(format!("the tracker profile: {e}")))?;
    let resolution = config
        .profile
        .resolve(&config.labels)
        .map_err(|e| StageError::Fault(format!("the tracker profile: {e}")))?;
    let reach = reachable(
        config.profile.groups().len(),
        &resolution,
        config.objects.is_some(),
        faces,
    );
    let visuals = visual_params(&config.profile)
        .map_err(StageError::Fault)?
        .into_iter()
        .zip(&reach)
        .map(|(params, reached)| {
            params
                .filter(|_| *reached)
                .map(|params| track.backend(params).map(Dcf::new))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| StageError::Fault(e.0))?;
    Ok(Opened {
        trackers,
        resolution,
        visuals,
        reach,
    })
}

/// Which of `groups` groups a detection of this video can fall in.
fn reachable(groups: usize, resolution: &Resolution, objects: bool, faces: bool) -> Vec<bool> {
    let mut reach = vec![false; groups];
    if objects {
        for group in &resolution.label_groups {
            reach[*group] = true;
        }
    }
    if faces {
        reach[resolution.face_group] = true;
    }
    reach
}

/// Which frames' slots the track side reads: every frame's when a reachable group has a
/// correlation filter, the detector frames' when a reachable group has an appearance encoder.
pub(super) fn hold_of<B>(
    reach: &[bool],
    visuals: &[Option<Dcf<B>>],
    encoders: &TrackEncoders,
) -> Hold {
    if visuals.iter().any(Option::is_some) {
        Hold::EveryFrame
    } else if reach
        .iter()
        .enumerate()
        .any(|(group, reached)| *reached && encoders.of(group).is_some())
    {
        Hold::DetectorFrames
    } else {
        Hold::Nothing
    }
}

/// What [`open`] makes for a video.
pub(super) struct Opened<B> {
    pub trackers: ClassTrackers,
    /// Which group takes each class of the detector, and the faces.
    pub resolution: Resolution,
    /// One entry per group of the profile: its correlation filter, when it has one.
    pub visuals: Vec<Option<Dcf<B>>>,
    /// Per group of the profile: whether a detection of this video can fall in it.
    pub reach: Vec<bool>,
}

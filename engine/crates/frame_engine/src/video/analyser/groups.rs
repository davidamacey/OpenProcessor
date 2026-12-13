//! What a tracker profile asks of the card: which of its groups run a correlation-filter visual
//! tracker, and with which tables.

use gpu_track::classes::ClassTrackers;
use gpu_track::config::VisualTrackerType;
use gpu_track::dcf::{Dcf, DcfParams};
use gpu_track::profile::{Profile, Resolution};

use super::{AnalyserConfig, TrackCard};
use crate::video::stage::StageError;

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
/// group takes each class, and each group's correlation filter. A video that runs no detector has
/// nothing to track, so no filter is made for it.
///
/// # Errors
///
/// [`StageError::Fault`] when the profile cannot be resolved against the labels, a group's filter
/// tables do not build, or the card gives no backend for a filter.
pub(super) fn open<T: TrackCard>(
    config: &AnalyserConfig,
    detects: bool,
    track: &mut T,
) -> Result<Opened<T::Backend>, StageError> {
    let trackers = ClassTrackers::new(&config.profile, &config.labels, config.face_class())
        .map_err(|e| StageError::Fault(format!("the tracker profile: {e}")))?;
    let resolution = config
        .profile
        .resolve(&config.labels)
        .map_err(|e| StageError::Fault(format!("the tracker profile: {e}")))?;
    let visuals = visual_params(&config.profile)
        .map_err(StageError::Fault)?
        .into_iter()
        .map(|params| {
            params
                .filter(|_| detects)
                .map(|params| track.backend(params).map(Dcf::new))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| StageError::Fault(e.0))?;
    Ok(Opened {
        trackers,
        resolution,
        visuals,
    })
}

/// What [`open`] makes for a video.
pub(super) struct Opened<B> {
    pub trackers: ClassTrackers,
    /// Which group takes each class of the detector, and the faces.
    pub resolution: Resolution,
    /// One entry per group of the profile: its correlation filter, when it has one.
    pub visuals: Vec<Option<Dcf<B>>>,
}

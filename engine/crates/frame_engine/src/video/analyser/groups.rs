//! What a tracker profile asks of the card: which of its groups run a correlation-filter visual
//! tracker, and with which tables.

use gpu_track::config::VisualTrackerType;
use gpu_track::dcf::DcfParams;
use gpu_track::profile::Profile;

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

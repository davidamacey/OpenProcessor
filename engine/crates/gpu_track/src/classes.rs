//! One tracker per class group and one id space for a video (plan 14 section 4.6).
//!
//! NVIDIA's Gst-nvtracker documents one configuration per tracker instance and no per-class
//! configuration (Gst-nvtracker, `DeepStream` 9.2: "Configuration File Settings"; the page's
//! `checkClassMatch` restricts association to same-class objects, and its `useUniqueID` and
//! `preserveStreamUpdateOrder` keys describe ids drawn from one counter across a pipeline's streams).
//! The grouping is this crate's own: a [`Profile`] names the classes of each group, a group has its
//! own tracker file (thresholds, motion noise, appearance settings, target cap), and the trackers of
//! all groups of a video draw their target ids from one [`IdSource`], so an id names one target of
//! the video whatever its group.
//!
//! Routing is by class: a detection's `class_id` is an index into the detector's label list (the
//! profile resolves the labels' names to groups) or the face class. With `checkClassMatch: 1` classes
//! never associate across groups, so splitting by group changes no pairing, it lets each group have
//! its own settings. A group never sees another group's detections or targets, and each group has its
//! own cap `maxTargetsPerStream`.
//!
//! A group's association mode ([`crate::profile::Mode`]) picks its tracker: the cascade ([`SortTracker`], with an optional
//! visual tracker) or one of the standalone modes of [`crate::modes`] (`NvDeepSORT`-equivalent,
//! `ByteTrack`, `BoT-SORT`), which have no visual tracker and are stepped with the same detections, features
//! and `ran` rule. A mode group's refusals are checked before any group moves, like the cascade's.
//!
//! A step takes, besides the detections, one appearance feature per detection (`None` where a
//! detection has none) and one visual tracker per group (`None` for a group without): a group's
//! correlation filter may differ in feature size from another's, and its filters hold only its own
//! targets. The step refuses a frame no group can take before any group moves. The merged
//! [`FrameResult`] lists targets, features and ended targets in id order, with detection indices of
//! the whole frame; ids of one frame are drawn group by group, in the profile's order.

use std::sync::Arc;

use crate::appearance::{AppearanceError, Feature};
use crate::config::TrackerConfig;
use crate::ids::IdSource;
use crate::lifecycle::LifecycleError;
use crate::modes::botsort::BotSort;
use crate::modes::bytetrack::ByteTrack;
use crate::modes::deepsort::DeepSort;
use crate::modes::{FeatureTracker, ModeError};
use crate::profile::{ModeSettings, Profile, ProfileError};
use crate::sort::{Detection, FrameResult, ReidInputError, SortTracker, StepError};
use crate::visual::{NoVisual, Visual};

/// A refused class table.
#[derive(Debug, thiserror::Error)]
pub enum ClassesError {
    /// The profile cannot be resolved against the detector's labels.
    #[error(transparent)]
    Profile(#[from] ProfileError),
    /// A group's mode refuses its settings.
    #[error("group `{group}`: {error}")]
    Mode {
        /// The group's name.
        group: String,
        /// Why.
        error: ModeError,
    },
    /// The face class id is one of the detector's class ids, or not an id at all.
    #[error(
        "the face class id {face_class} must come after the detector's {labels} class ids: a face box would otherwise share a class with an object"
    )]
    FaceClass {
        /// The id given for faces.
        face_class: i32,
        /// How many classes the detector has.
        labels: usize,
    },
}

/// A frame no group can take; nothing was stepped.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FrameInputError {
    /// A detection's class is neither one of the detector's nor the face class.
    #[error(
        "detection {index} has class id {class_id}, which is neither one of the detector's {labels} classes nor the face class {face_class}"
    )]
    UnknownClass {
        /// The detection's index in the frame.
        index: usize,
        /// Its class id.
        class_id: i32,
        /// How many classes the detector has.
        labels: usize,
        /// The face class id.
        face_class: i32,
    },
    /// There is not one feature entry per detection.
    #[error("{features} features for {detections} detections: one entry per detection is needed")]
    FeatureCount {
        /// Detections in the frame.
        detections: usize,
        /// Entries given.
        features: usize,
    },
    /// There is not one visual tracker entry per group.
    #[error("{given} visual trackers for {groups} groups: one entry per group is needed")]
    VisualCount {
        /// Entries given.
        given: usize,
        /// Groups of the profile.
        groups: usize,
    },
    /// A group refuses a visual tracker: its mode has none.
    #[error("group `{group}` has no visual tracker, but one was given")]
    UnexpectedVisual {
        /// The group's name.
        group: String,
    },
    /// A mode group's tracker refused the frame while stepping, after earlier groups may have moved
    /// (a defect of the mode, not of the input), so the stream should be restarted.
    #[error("group `{group}`: {error}")]
    Mode {
        /// The group's name.
        group: String,
        /// The mode's own error.
        error: ModeError,
    },
    /// A group refuses its detections' features.
    #[error("group `{group}`: {error}")]
    Group {
        /// The group's name.
        group: String,
        /// Why.
        error: ReidInputError,
    },
}

/// Why a frame stepped through the class groups failed.
#[derive(Debug, Clone, PartialEq)]
pub enum ClassStepError<E> {
    /// The frame was refused before any group moved.
    Input(FrameInputError),
    /// A group's visual tracker failed; the groups are then in an unspecified frame state, so the
    /// stream should be restarted.
    Visual {
        /// The group's name.
        group: String,
        /// The visual tracker's own error.
        error: E,
    },
}

/// A group's expiry net is not above its shadow age.
#[derive(Debug, thiserror::Error)]
#[error("group `{group}`: {source}")]
pub struct GroupExpiryError {
    /// The group's name.
    pub group: String,
    /// The refusal.
    pub source: LifecycleError,
}

/// The tracker of one group, by association mode.
#[derive(Debug)]
enum GroupTracker {
    Cascade(SortTracker),
    DeepSort(DeepSort),
    ByteTrack(ByteTrack),
    BotSort(BotSort),
}

/// Why a group's step failed.
enum GroupStepError<E> {
    Cascade(StepError<E>),
    Mode(ModeError),
}

impl GroupTracker {
    fn live(&self) -> usize {
        match self {
            Self::Cascade(tracker) => tracker.live(),
            Self::DeepSort(tracker) => tracker.live(),
            Self::ByteTrack(tracker) => tracker.live(),
            Self::BotSort(tracker) => tracker.live(),
        }
    }

    fn step<V: Visual>(
        &mut self,
        detections: &[Detection],
        features: &[Option<Feature>],
        ran: &impl Fn(i32) -> bool,
        visual: Option<&mut V>,
    ) -> Result<FrameResult, GroupStepError<V::Error>> {
        let plain = features.iter().all(Option::is_none);
        let cascade = |tracker: &mut SortTracker| match (visual, plain) {
            (Some(visual), true) => tracker
                .step_with_classes(detections, ran, visual)
                .map_err(StepError::Visual),
            (Some(visual), false) => tracker.step_features_with(detections, features, ran, visual),
            (None, true) => Ok(tracker.step_classes(detections, ran)),
            (None, false) => tracker
                .step_features_with(detections, features, ran, &mut NoVisual)
                .map_err(|error| match error {
                    StepError::Input(input) => StepError::Input(input),
                    StepError::Visual(never) => match never {},
                }),
        };
        match self {
            Self::Cascade(tracker) => cascade(tracker).map_err(GroupStepError::Cascade),
            Self::DeepSort(tracker) => tracker
                .step_classes(detections, features, ran)
                .map_err(GroupStepError::Mode),
            Self::BotSort(tracker) => tracker
                .step_classes(detections, features, ran)
                .map_err(GroupStepError::Mode),
            Self::ByteTrack(tracker) => tracker
                .step_classes(detections, ran)
                .map_err(GroupStepError::Mode),
        }
    }

    fn step_predict_only<V: Visual>(
        &mut self,
        visual: Option<&mut V>,
    ) -> Result<FrameResult, V::Error> {
        match self {
            Self::Cascade(tracker) => match visual {
                Some(visual) => tracker.step_predict_only_with(visual),
                None => Ok(tracker.step_predict_only()),
            },
            Self::DeepSort(tracker) => Ok(tracker.step_predict_only()),
            Self::BotSort(tracker) => Ok(tracker.step_predict_only()),
            Self::ByteTrack(tracker) => Ok(tracker.step_predict_only()),
        }
    }
}

#[derive(Debug)]
struct Group {
    name: String,
    tracker: GroupTracker,
    /// The group's tracker file, for the expiry check (every mode's lifecycle comes from it).
    config: TrackerConfig,
    /// The feature size the group's appearance term takes; `None` for a group with no appearance term.
    feature_dim: Option<usize>,
}

impl Group {
    /// Checks the group's share of a frame's features before any group moves.
    fn check_input(
        &self,
        detections: usize,
        features: &[Option<Feature>],
    ) -> Result<(), ReidInputError> {
        match &self.tracker {
            GroupTracker::Cascade(tracker) => tracker.check_input(detections, features),
            _ => check_mode_features(self.feature_dim, detections, features),
        }
    }
}

/// A mode group takes a feature only of its encoder's size, and none when it has no appearance term.
fn check_mode_features(
    feature_dim: Option<usize>,
    detections: usize,
    features: &[Option<Feature>],
) -> Result<(), ReidInputError> {
    if features.len() != detections {
        return Err(ReidInputError::Count {
            detections,
            features: features.len(),
        });
    }
    for feature in features.iter().flatten() {
        match feature_dim {
            None => return Err(ReidInputError::Off),
            Some(expected) if feature.dim() != expected => {
                return Err(AppearanceError::Dimension {
                    expected,
                    got: feature.dim(),
                }
                .into());
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// What one group is stepped with: the detections routed to it, where each came from in the frame,
/// and their features.
#[derive(Default)]
struct Routed {
    from: Vec<usize>,
    detections: Vec<Detection>,
    features: Vec<Option<Feature>>,
}

/// The trackers of one video, one per class group, sharing one id space.
#[derive(Debug)]
pub struct ClassTrackers {
    groups: Vec<Group>,
    /// For each detector class id, the index of its group.
    label_groups: Vec<usize>,
    face_class: i32,
    face_group: usize,
}

impl ClassTrackers {
    /// The trackers of `profile` for a detector whose classes are named `labels` (a detection's
    /// `class_id` indexes this list); a face detection carries `face_class`.
    ///
    /// # Errors
    /// [`ClassesError::Profile`] when the profile cannot be resolved against the labels,
    /// [`ClassesError::FaceClass`] when `face_class` is not an id after the detector's.
    pub fn new(
        profile: &Profile,
        labels: &[String],
        face_class: i32,
    ) -> Result<Self, ClassesError> {
        let resolution = profile.resolve(labels)?;
        if !usize::try_from(face_class).is_ok_and(|id| id >= labels.len()) {
            return Err(ClassesError::FaceClass {
                face_class,
                labels: labels.len(),
            });
        }
        let ids = Arc::new(IdSource::new());
        let groups = profile
            .groups()
            .iter()
            .map(|group| {
                let mode_error = |error| ClassesError::Mode {
                    group: group.name.clone(),
                    error,
                };
                let ids = Arc::clone(&ids);
                let (tracker, feature_dim) = match group.settings {
                    ModeSettings::Cascade => (
                        GroupTracker::Cascade(SortTracker::with_ids(group.tracker.clone(), ids)),
                        None,
                    ),
                    ModeSettings::DeepSort(params) => (
                        GroupTracker::DeepSort(
                            DeepSort::new(&group.tracker, params, ids).map_err(mode_error)?,
                        ),
                        Some(params.feature_dim),
                    ),
                    ModeSettings::ByteTrack(params) => (
                        GroupTracker::ByteTrack(ByteTrack::new(params, ids).map_err(mode_error)?),
                        None,
                    ),
                    ModeSettings::BotSort(params) => (
                        GroupTracker::BotSort(BotSort::new(params, ids).map_err(mode_error)?),
                        params.feature_dim,
                    ),
                };
                Ok(Group {
                    name: group.name.clone(),
                    tracker,
                    config: group.tracker.clone(),
                    feature_dim,
                })
            })
            .collect::<Result<Vec<_>, ClassesError>>()?;
        Ok(Self {
            groups,
            label_groups: resolution.label_groups,
            face_class,
            face_group: resolution.face_group,
        })
    }

    /// Targets held over all groups, shadow-tracked ones included.
    #[must_use]
    pub fn live(&self) -> usize {
        self.groups.iter().map(|g| g.tracker.live()).sum()
    }

    /// Checks the video service's safety-net expiry against every group's shadow age.
    ///
    /// # Errors
    /// [`GroupExpiryError`] naming the first group whose `maxShadowTrackingAge` the expiry does not
    /// exceed.
    pub fn check_expiry(&self, expiry_frames: u32) -> Result<(), GroupExpiryError> {
        for group in &self.groups {
            group
                .config
                .check_expiry(expiry_frames)
                .map_err(|source| GroupExpiryError {
                    group: group.name.clone(),
                    source,
                })?;
        }
        Ok(())
    }

    /// One frame the detectors ran on, with no appearance features and no visual tracker; `ran` says,
    /// per class id, whether a detector of that class ran (see [`SortTracker::step_classes`]).
    ///
    /// # Errors
    /// [`FrameInputError::UnknownClass`] for a detection of a class nobody has; nothing was stepped.
    pub fn step_classes(
        &mut self,
        detections: &[Detection],
        ran: impl Fn(i32) -> bool,
    ) -> Result<FrameResult, FrameInputError> {
        let mut visuals: Vec<Option<NoVisual>> = (0..self.groups.len()).map(|_| None).collect();
        let features = vec![None; detections.len()];
        match self.step_with(detections, features, ran, &mut visuals) {
            Ok(result) => Ok(result),
            Err(ClassStepError::Input(error)) => Err(error),
            Err(ClassStepError::Visual { error, .. }) => match error {},
        }
    }

    /// One frame the detectors ran on: each group steps on the detections of its classes with their
    /// `features` (one entry per detection, `None` where it has none) and its entry of `visuals`
    /// (`None` for a group with no visual tracker).
    ///
    /// # Errors
    /// [`ClassStepError::Input`] for a frame some group refuses (nothing was stepped),
    /// [`ClassStepError::Visual`] for a visual tracker's own failure.
    pub fn step_with<V: Visual>(
        &mut self,
        detections: &[Detection],
        features: Vec<Option<Feature>>,
        ran: impl Fn(i32) -> bool,
        visuals: &mut [Option<V>],
    ) -> Result<FrameResult, ClassStepError<V::Error>> {
        self.check_visuals(visuals)?;
        let routed = self.route(detections, features)?;
        for (group, part) in self.groups.iter().zip(&routed) {
            group
                .check_input(part.detections.len(), &part.features)
                .map_err(|error| {
                    ClassStepError::Input(FrameInputError::Group {
                        group: group.name.clone(),
                        error,
                    })
                })?;
        }
        let mut merged = Merged::default();
        for ((group, part), visual) in self.groups.iter_mut().zip(&routed).zip(visuals) {
            let result = group
                .tracker
                .step(&part.detections, &part.features, &ran, visual.as_mut())
                .map_err(|error| match error {
                    GroupStepError::Cascade(StepError::Input(error)) => {
                        ClassStepError::Input(FrameInputError::Group {
                            group: group.name.clone(),
                            error,
                        })
                    }
                    GroupStepError::Cascade(StepError::Visual(error)) => ClassStepError::Visual {
                        group: group.name.clone(),
                        error,
                    },
                    GroupStepError::Mode(error) => ClassStepError::Input(FrameInputError::Mode {
                        group: group.name.clone(),
                        error,
                    }),
                })?;
            merged.add(result, &part.from);
        }
        Ok(merged.finish())
    }

    /// One frame the detectors skipped, with no visual tracker: every group's targets move by their
    /// velocity.
    pub fn step_predict_only(&mut self) -> FrameResult {
        let mut merged = Merged::default();
        for group in &mut self.groups {
            match group.tracker.step_predict_only::<NoVisual>(None) {
                Ok(result) => merged.add_unrouted(result),
                Err(never) => match never {},
            }
        }
        merged.finish()
    }

    /// One frame the detectors skipped, with each group's `visuals` (see [`Self::step_with`]).
    ///
    /// # Errors
    /// [`ClassStepError::Input`] when `visuals` is not one entry per group,
    /// [`ClassStepError::Visual`] for a visual tracker's own failure.
    pub fn step_predict_only_with<V: Visual>(
        &mut self,
        visuals: &mut [Option<V>],
    ) -> Result<FrameResult, ClassStepError<V::Error>> {
        self.check_visuals(visuals)?;
        let mut merged = Merged::default();
        for (group, visual) in self.groups.iter_mut().zip(visuals) {
            let result = group
                .tracker
                .step_predict_only(visual.as_mut())
                .map_err(|error| ClassStepError::Visual {
                    group: group.name.clone(),
                    error,
                })?;
            merged.add_unrouted(result);
        }
        Ok(merged.finish())
    }

    fn check_visuals<V: Visual>(
        &self,
        visuals: &[Option<V>],
    ) -> Result<(), ClassStepError<V::Error>> {
        if visuals.len() != self.groups.len() {
            return Err(ClassStepError::Input(FrameInputError::VisualCount {
                given: visuals.len(),
                groups: self.groups.len(),
            }));
        }
        for (group, visual) in self.groups.iter().zip(visuals) {
            if visual.is_some() && !matches!(group.tracker, GroupTracker::Cascade(_)) {
                return Err(ClassStepError::Input(FrameInputError::UnexpectedVisual {
                    group: group.name.clone(),
                }));
            }
        }
        Ok(())
    }

    /// The index of the group that takes a class id.
    fn group_of(&self, class_id: i32) -> Option<usize> {
        if class_id == self.face_class {
            return Some(self.face_group);
        }
        let label = usize::try_from(class_id).ok()?;
        self.label_groups.get(label).copied()
    }

    /// Splits a frame's detections and features by group.
    fn route<E>(
        &self,
        detections: &[Detection],
        mut features: Vec<Option<Feature>>,
    ) -> Result<Vec<Routed>, ClassStepError<E>> {
        if features.len() != detections.len() {
            return Err(ClassStepError::Input(FrameInputError::FeatureCount {
                detections: detections.len(),
                features: features.len(),
            }));
        }
        let mut routed: Vec<Routed> = self.groups.iter().map(|_| Routed::default()).collect();
        for (index, detection) in detections.iter().enumerate() {
            let group = self.group_of(detection.class_id).ok_or_else(|| {
                ClassStepError::Input(FrameInputError::UnknownClass {
                    index,
                    class_id: detection.class_id,
                    labels: self.label_groups.len(),
                    face_class: self.face_class,
                })
            })?;
            let part = &mut routed[group];
            part.from.push(index);
            part.detections.push(*detection);
            part.features.push(features[index].take());
        }
        Ok(routed)
    }
}

/// The groups' results of one frame, merged in id order.
#[derive(Default)]
struct Merged(FrameResult);

impl Merged {
    /// Adds a group's result, its detection indices mapped back to the whole frame through `from`.
    fn add(&mut self, mut result: FrameResult, from: &[usize]) {
        for report in &mut result.reports {
            report.detection = report.detection.map(|local| from[local]);
        }
        self.add_unrouted(result);
    }

    fn add_unrouted(&mut self, result: FrameResult) {
        self.0.reports.extend(result.reports);
        self.0.terminated.extend(result.terminated);
        self.0.features.extend(result.features);
        self.0.ended_appearance.extend(result.ended_appearance);
    }

    fn finish(mut self) -> FrameResult {
        self.0.reports.sort_by_key(|r| r.id);
        self.0.terminated.sort_unstable();
        self.0.features.sort_by_key(|(id, _)| *id);
        self.0.ended_appearance.sort_by_key(|(id, _)| *id);
        self.0
    }
}

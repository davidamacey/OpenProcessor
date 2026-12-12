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
//! A step takes, besides the detections, one appearance feature per detection (`None` where a
//! detection has none) and one visual tracker per group (`None` for a group without): a group's
//! correlation filter may differ in feature size from another's, and its filters hold only its own
//! targets. The step refuses a frame no group can take before any group moves. The merged
//! [`FrameResult`] lists targets, features and ended targets in id order, with detection indices of
//! the whole frame; ids of one frame are drawn group by group, in the profile's order.

use std::sync::Arc;

use crate::appearance::Feature;
use crate::ids::IdSource;
use crate::lifecycle::LifecycleError;
use crate::profile::{Mode, Profile, ProfileError};
use crate::sort::{Detection, FrameResult, ReidInputError, SortTracker, StepError};
use crate::visual::{NoVisual, Visual};

/// A refused class table.
#[derive(Debug, thiserror::Error)]
pub enum ClassesError {
    /// The profile cannot be resolved against the detector's labels.
    #[error(transparent)]
    Profile(#[from] ProfileError),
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
}

impl GroupTracker {
    fn sort(&self) -> &SortTracker {
        match self {
            Self::Cascade(tracker) => tracker,
        }
    }

    fn step<V: Visual>(
        &mut self,
        detections: &[Detection],
        features: &[Option<Feature>],
        ran: &impl Fn(i32) -> bool,
        visual: Option<&mut V>,
    ) -> Result<FrameResult, StepError<V::Error>> {
        let plain = features.iter().all(Option::is_none);
        match self {
            Self::Cascade(tracker) => match (visual, plain) {
                (Some(visual), true) => tracker
                    .step_with_classes(detections, ran, visual)
                    .map_err(StepError::Visual),
                (Some(visual), false) => {
                    tracker.step_features_with(detections, features, ran, visual)
                }
                (None, true) => Ok(tracker.step_classes(detections, ran)),
                (None, false) => tracker
                    .step_features_with(detections, features, ran, &mut NoVisual)
                    .map_err(|error| match error {
                        StepError::Input(input) => StepError::Input(input),
                        StepError::Visual(never) => match never {},
                    }),
            },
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
        }
    }
}

#[derive(Debug)]
struct Group {
    name: String,
    tracker: GroupTracker,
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
            .map(|group| Group {
                name: group.name.clone(),
                tracker: match group.mode {
                    Mode::Cascade => GroupTracker::Cascade(SortTracker::with_ids(
                        group.tracker.clone(),
                        Arc::clone(&ids),
                    )),
                },
            })
            .collect();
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
        self.groups.iter().map(|g| g.tracker.sort().live()).sum()
    }

    /// Checks the video service's safety-net expiry against every group's shadow age.
    ///
    /// # Errors
    /// [`GroupExpiryError`] naming the first group whose `maxShadowTrackingAge` the expiry does not
    /// exceed.
    pub fn check_expiry(&self, expiry_frames: u32) -> Result<(), GroupExpiryError> {
        for group in &self.groups {
            group
                .tracker
                .sort()
                .config()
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
        self.check_visuals(visuals.len())?;
        let routed = self.route(detections, features)?;
        for (group, part) in self.groups.iter().zip(&routed) {
            group
                .tracker
                .sort()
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
                    StepError::Input(error) => ClassStepError::Input(FrameInputError::Group {
                        group: group.name.clone(),
                        error,
                    }),
                    StepError::Visual(error) => ClassStepError::Visual {
                        group: group.name.clone(),
                        error,
                    },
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
        self.check_visuals(visuals.len())?;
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

    fn check_visuals<E>(&self, given: usize) -> Result<(), ClassStepError<E>> {
        if given == self.groups.len() {
            Ok(())
        } else {
            Err(ClassStepError::Input(FrameInputError::VisualCount {
                given,
                groups: self.groups.len(),
            }))
        }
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

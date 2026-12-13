//! Target re-association (plan 14 section 4.2a): a validated target the detector lost is found again
//! among the targets that appear later, by where its path leads and, with `reidType` 2 or 3, by how it
//! looks.
//!
//! Written from the five steps and the key meanings of NVIDIA's Gst-nvtracker documentation ("Target
//! Re-Association", `DeepStream` 9.2, read 12 Dec 2026): *tracklet prediction* ([`Tracklets::lose`]: the
//! path of a lost target is projected and stored), *`ReID` feature extraction* (the gallery of the
//! target, kept by `sort`), *target id acquisition* ([`Tracklets::acquire`]: a new target is checked
//! against the stored tracklets when it is validated, and a new target that matches is a reappearing
//! one), *tracklet matching* (motion and `ReID` similarity combined into a weighted score) and
//! *tracklet fusion* (the new target takes the old id and the galleries merge). The page documents the
//! keys, not the algorithm; where it is silent the choice below is this crate's own and is marked [P].
//! The tracklet similarity as the average `IoU` of the projected and the observed boxes, with an angle,
//! a speed and a size check, is the page's; the projection's velocity seed (a least-squares line over
//! the preparation window) and the region gate are [P], with the virtual trajectory of OC-SORT (Cao et
//! al., CVPR 2023) as the published idea of a projected path that is compared with later boxes.

use std::collections::VecDeque;

use crate::BBox;
use crate::appearance::{Feature, Gallery};
use crate::assoc::{Candidate, greedy_match, iou, size_similarity};
use crate::config::{TrackerConfig, TrajectoryConfig};
use crate::kalman::{BboxKalman, EstimatorKind, NoiseParams};

/// A target that moves less than this fraction of its box's side (the square root of its area) per
/// detector frame has no direction of motion: the line through a still target's jitter points anywhere
/// [P].
const STILL_FRACTION: f32 = 0.05;

/// The last boxes a target was matched to, with the detector frame of each, oldest first.
pub(crate) type Trail = VecDeque<(u64, BBox)>;

/// What the matching reads from the configuration.
pub(crate) struct Params<'a> {
    cfg: &'a TrajectoryConfig,
    /// `reidType` 2 or 3: appearance is part of the score.
    reid: bool,
    /// `checkClassMatch`.
    check_class: bool,
    /// The projection filter's noise: the group's variances scaled by the projection's scales.
    noise: NoiseParams,
    /// The projection filter's measurement variance.
    measurement_var: f64,
}

impl<'a> Params<'a> {
    pub(crate) fn of(config: &'a TrackerConfig) -> Self {
        let (est, cfg) = (&config.estimator, &config.trajectory);
        let kind = match est.kind() {
            EstimatorKind::RegularAspect => EstimatorKind::Regular,
            other => other,
        };
        // The fixed-variance form: the projection has its own noise (the page: "trajectory state
        // estimator's process noise scale"), so the group's height-proportional noise is not carried over [P].
        let noise = NoiseParams {
            kind,
            process_loc: est.process_noise_loc * cfg.process_noise_scale,
            process_size: est.process_noise_size * cfg.process_noise_scale,
            process_vel: est.process_noise_vel * cfg.process_noise_scale,
            height: None,
        };
        Self {
            cfg,
            reid: config.reid.reid_type.reassociates(),
            check_class: config.base.check_class_match,
            noise,
            measurement_var: est.measurement_noise_detector * cfg.measurement_noise_scale,
        }
    }
}

/// A validated target at the frame it was lost.
pub(crate) struct Lost<'a> {
    pub(crate) key: u64,
    pub(crate) id: u64,
    pub(crate) class_id: i32,
    pub(crate) trail: &'a Trail,
    pub(crate) length: u32,
    pub(crate) gallery: Option<&'a Gallery>,
}

/// A target just validated, which may be a lost one come back.
pub(crate) struct Newcomer<'a> {
    pub(crate) class_id: i32,
    pub(crate) trail: &'a Trail,
    pub(crate) gallery: Option<&'a Gallery>,
}

/// The stored path of one lost target.
#[derive(Debug)]
pub(crate) struct Tracklet {
    /// The id the target was reported under.
    pub(crate) id: u64,
    /// The internal key of the target the tracklet came from (what the visual tracker knows it by).
    pub(crate) key: u64,
    class_id: i32,
    /// Frames of life of the target when it was lost.
    pub(crate) length: u32,
    /// The boxes it was last matched to; the fused target's trail starts with them.
    pub(crate) trail: Trail,
    /// The detector frame of the last of them.
    last_frame: u64,
    /// Pixels per detector frame, right and down, of the line through the trail.
    velocity: (f32, f32),
    /// The side of its last box, the unit of "standing still".
    side: f32,
    /// The projected boxes: `path[k - 1]` is the box `k` detector frames after `last_frame`.
    path: Vec<BBox>,
    pub(crate) gallery: Option<Gallery>,
    /// The detector frame the target ended in; `None` while it is still tracked in shadow mode.
    ended: Option<u64>,
}

impl Tracklet {
    /// The track vector of the gallery the target had (see `Gallery::summary`).
    pub(crate) fn summary(&self) -> Option<Feature> {
        self.gallery.as_ref().and_then(Gallery::summary)
    }
}

/// The tracklets of one tracker.
#[derive(Debug, Default)]
pub(crate) struct Tracklets {
    held: Vec<Tracklet>,
}

impl Tracklets {
    /// Stores the projected path of a target that was just lost, unless it is too young to be projected
    /// (`minTrajectoryLength4Projection`).
    pub(crate) fn lose(&mut self, lost: &Lost<'_>, params: &Params<'_>) {
        let cfg = params.cfg;
        let Some(&(last_frame, last)) = lost.trail.back() else {
            return;
        };
        if lost.length < cfg.min_trajectory_length {
            return;
        }
        let window = window(lost.trail, cfg.prep_length);
        let velocity = velocity(&window);
        let path = project(&window, velocity, cfg.projection_length, params);
        self.held.push(Tracklet {
            id: lost.id,
            key: lost.key,
            class_id: lost.class_id,
            length: lost.length,
            trail: lost.trail.clone(),
            last_frame,
            velocity,
            side: last.area().sqrt(),
            path,
            gallery: lost.gallery.cloned(),
            ended: None,
        });
    }

    /// The target of `key` was matched to a detection again: its tracklet is not needed.
    pub(crate) fn found(&mut self, key: u64) {
        self.held.retain(|t| t.key != key);
    }

    /// The target of `key` ended in detector frame `frame`. True when a tracklet holds it (its end is
    /// reported only when the tracklet is released).
    pub(crate) fn end(&mut self, key: u64, frame: u64) -> bool {
        match self.held.iter_mut().find(|t| t.key == key) {
            Some(tracklet) => {
                tracklet.ended = Some(frame);
                true
            }
            None => false,
        }
    }

    /// Releases the tracklets of targets that ended `hold` or more detector frames before `frame`
    /// (`maxTrackletMatchingTimeSearchRange`), in order of id.
    pub(crate) fn release(&mut self, frame: u64, hold: u32) -> Vec<Tracklet> {
        let due = |t: &Tracklet| {
            t.ended
                .is_some_and(|end| frame.saturating_sub(end) >= u64::from(hold))
        };
        let (mut gone, kept): (Vec<_>, Vec<_>) = self.held.drain(..).partition(due);
        self.held = kept;
        gone.sort_by_key(|t| t.id);
        gone
    }

    /// Matches the `newcomers` (targets validated in this frame) to the tracklets, best total score
    /// first, one tracklet to one newcomer. The matched tracklets leave the store and come back with
    /// the index of the newcomer that takes them.
    pub(crate) fn acquire(
        &mut self,
        newcomers: &[Newcomer<'_>],
        params: &Params<'_>,
    ) -> Vec<(usize, Tracklet)> {
        let mut candidates = Vec::new();
        for (row, newcomer) in newcomers.iter().enumerate() {
            for (col, tracklet) in self.held.iter().enumerate() {
                if let Some(score) = score(tracklet, newcomer, params) {
                    candidates.push(Candidate { row, col, score });
                }
            }
        }
        let pairs = greedy_match(candidates, newcomers.len(), self.held.len()).pairs;
        let mut taken: Vec<Option<usize>> = vec![None; self.held.len()];
        for &(row, col) in &pairs {
            taken[col] = Some(row);
        }
        let mut found = Vec::new();
        let mut kept = Vec::with_capacity(self.held.len());
        for (tracklet, owner) in self.held.drain(..).zip(taken) {
            match owner {
                Some(row) => found.push((row, tracklet)),
                None => kept.push(tracklet),
            }
        }
        self.held = kept;
        found.sort_by_key(|&(row, _)| row);
        found
    }
}

/// The last `prep` boxes of a trail (at least the last one: a target is projected from what it was
/// last seen at).
fn window(trail: &Trail, prep: u32) -> Vec<(u64, BBox)> {
    let keep = (prep as usize).max(1);
    let skip = trail.len().saturating_sub(keep);
    trail.iter().skip(skip).copied().collect()
}

/// The least-squares line through the window's box centres: pixels per frame, right and down; still
/// for a single box.
fn velocity(window: &[(u64, BBox)]) -> (f32, f32) {
    if window.len() < 2 {
        return (0.0, 0.0);
    }
    let n = window.len() as f64;
    let mean = |f: &dyn Fn(&(u64, BBox)) -> f64| window.iter().map(f).sum::<f64>() / n;
    let frames = |p: &(u64, BBox)| p.0 as f64;
    let (mean_f, mean_x, mean_y) = (
        mean(&frames),
        mean(&|p| f64::from(p.1.center().0)),
        mean(&|p| f64::from(p.1.center().1)),
    );
    let spread: f64 = window.iter().map(|p| (frames(p) - mean_f).powi(2)).sum();
    if spread <= 0.0 {
        return (0.0, 0.0);
    }
    let slope = |value: &dyn Fn(&(u64, BBox)) -> f64, mean_v: f64| {
        window
            .iter()
            .map(|p| (frames(p) - mean_f) * (value(p) - mean_v))
            .sum::<f64>()
            / spread
    };
    (
        slope(&|p| f64::from(p.1.center().0), mean_x) as f32,
        slope(&|p| f64::from(p.1.center().1), mean_y) as f32,
    )
}

/// The path of the target after its last box: a filter on the scaled noise starts on the window's
/// first box with the line's velocity, is updated through the window ("the length of the trajectory
/// during which the state estimator is updated to make projections") and then predicts
/// `projection_length` frames [P].
fn project(
    window: &[(u64, BBox)],
    velocity: (f32, f32),
    projection_length: u32,
    params: &Params<'_>,
) -> Vec<BBox> {
    let Some(&(mut frame, first)) = window.first() else {
        return Vec::new();
    };
    let var = params.measurement_var;
    let mut filter = BboxKalman::initiate(first, params.noise, var);
    filter.set_velocity(f64::from(velocity.0), f64::from(velocity.1));
    for &(at, bbox) in &window[1..] {
        for _ in frame..at {
            filter.predict();
        }
        filter.update(bbox, var);
        frame = at;
    }
    (0..projection_length)
        .map(|_| {
            filter.predict();
            filter.bbox()
        })
        .collect()
}

/// The total score of a newcomer taking a tracklet, or `None` when a floor is not met.
///
/// The newcomer's boxes are compared with the projected ones on the detector frames both cover. Floors:
/// tracklet similarity (mean `IoU`), the angle between the directions of motion, the speed similarity,
/// the box size similarity, the region (each box's centre inside the projected box grown by
/// `trackletSpacialSearchRegionScale`) and, with `ReID` on, the maximum cosine similarity of the two
/// galleries, which must exist [P: a re-association that has no appearance to compare is refused rather
/// than taken on motion alone].
fn score(tracklet: &Tracklet, newcomer: &Newcomer<'_>, params: &Params<'_>) -> Option<f32> {
    let cfg = params.cfg;
    if params.check_class && tracklet.class_id != newcomer.class_id {
        return None;
    }
    let pairs: Vec<(&BBox, &BBox)> = newcomer
        .trail
        .iter()
        .filter_map(|(frame, bbox)| {
            let ahead = frame.checked_sub(tracklet.last_frame)?;
            let index = usize::try_from(ahead).ok()?.checked_sub(1)?;
            Some((tracklet.path.get(index)?, bbox))
        })
        .collect();
    if pairs.is_empty() {
        return None;
    }
    let count = pairs.len() as f32;
    let tracklet_similarity = pairs.iter().map(|(p, o)| iou(p, o)).sum::<f32>() / count;
    let size = pairs
        .iter()
        .map(|(p, o)| size_similarity(p, o))
        .sum::<f32>()
        / count;
    if tracklet_similarity < cfg.min_tracklet_score
        || size < cfg.min_bbox_size_similarity
        || !pairs
            .iter()
            .all(|(p, o)| in_region(p, o, cfg.spatial_search_region_scale))
        || !motion_agrees(tracklet, newcomer.trail, cfg)
    {
        return None;
    }
    let mut total = cfg.weight_tracklet * tracklet_similarity;
    if params.reid {
        let similarity = tracklet
            .gallery
            .as_ref()
            .zip(newcomer.gallery)
            .and_then(|(old, new)| old.similarity_to(new))?;
        if similarity < cfg.min_reid_similarity {
            return None;
        }
        total += cfg.weight_reid * similarity;
    }
    (total >= cfg.min_overall).then_some(total)
}

/// Whether the centre of `observed` is inside `projected` grown on each side by `scale` of its size.
fn in_region(projected: &BBox, observed: &BBox, scale: f32) -> bool {
    let (cx, cy) = observed.center();
    let (grow_x, grow_y) = (projected.width * scale, projected.height * scale);
    (projected.left - grow_x..=projected.left + projected.width + grow_x).contains(&cx)
        && (projected.top - grow_y..=projected.top + projected.height + grow_y).contains(&cy)
}

/// The angle and the speed of the newcomer's motion against the tracklet's. A newcomer seen once has no
/// motion to compare and passes [P]; so does the angle when either side stands still (no direction), the
/// speed similarity then deciding.
fn motion_agrees(tracklet: &Tracklet, trail: &Trail, cfg: &TrajectoryConfig) -> bool {
    let (Some(&(first_frame, first)), Some(&(last_frame, last))) = (trail.front(), trail.back())
    else {
        return false;
    };
    if last_frame <= first_frame {
        return true;
    }
    let span = (last_frame - first_frame) as f32;
    let (a, b) = (first.center(), last.center());
    let moving = ((b.0 - a.0) / span, (b.1 - a.1) / span);
    let (speed_new, speed_old) = (norm(moving), norm(tracklet.velocity));
    let still = STILL_FRACTION * tracklet.side;
    let similarity = if speed_new < still && speed_old < still {
        1.0
    } else {
        speed_new.min(speed_old) / speed_new.max(speed_old)
    };
    if similarity < cfg.min_speed_similarity {
        return false;
    }
    if speed_new < still || speed_old < still {
        return true;
    }
    let (vx, vy) = tracklet.velocity;
    let cosine = ((moving.0 * vx + moving.1 * vy) / (speed_new * speed_old)).clamp(-1.0, 1.0);
    cosine.acos().to_degrees() <= cfg.max_angle as f32
}

fn norm(v: (f32, f32)) -> f32 {
    v.0.hypot(v.1)
}

//! The polygon of a mask: its largest outer contour, simplified.
//!
//! Python took OpenCV's `findContours` (`RETR_EXTERNAL`, `CHAIN_APPROX_SIMPLE`), the contour of the
//! largest area, and `approxPolyDP` at 0.5 % of the perimeter, doubled until at most 256 points held.
//! This is the same method on `imageproc` (docs.rs/imageproc/0.27.0: `contours::find_contours`,
//! `geometry::{arc_length, approximate_polygon_dp, contour_area}`), with the three OpenCV steps
//! the library does not do. Runs of collinear unit steps are merged into their end points, which is what
//! `CHAIN_APPROX_SIMPLE` stores. A closed contour is split at its point farthest from the first point
//! before Douglas-Peucker runs on each half, as in `approxPolyDP`. And a background column stands before
//! the picture: `find_contours` starts no outer contour at x = 0, so without it an object that the left
//! edge cuts off has none.

use imageproc::contours::{BorderType, find_contours};
use imageproc::geometry::{approximate_polygon_dp, arc_length, contour_area};
use imageproc::point::Point;

/// The fewest points a polygon has.
const MIN_POINTS: usize = 3;
/// The most points a polygon has (`max_polygon_points` of the wire cases).
pub const MAX_POINTS: usize = 256;
/// The first tolerance, as a fraction of the contour's perimeter.
const EPSILON_FRACTION: f64 = 0.005;

/// The largest outer contour of `mask` (nonzero is foreground, `height * width` bytes), simplified to
/// at most [`MAX_POINTS`] points and normalized to the mask's frame. `None` for an empty mask, one
/// whose contour is below a triangle, or one that is a line (no area).
#[must_use]
pub fn mask_polygon(mask: &[u8], width: usize, height: usize) -> Option<Vec<[f64; 2]>> {
    if width == 0 || width.checked_mul(height)? != mask.len() {
        return None;
    }
    let mut padded = Vec::with_capacity(mask.len() + height);
    for row in mask.chunks_exact(width) {
        padded.push(0);
        padded.extend_from_slice(row);
    }
    let image = image::GrayImage::from_raw(
        u32::try_from(width + 1).ok()?,
        u32::try_from(height).ok()?,
        padded,
    )?;
    let mut largest: Option<(f64, Vec<Point<i32>>)> = None;
    for contour in find_contours::<i32>(&image) {
        if contour.border_type != BorderType::Outer || contour.parent.is_some() {
            continue;
        }
        let area = contour_area(&contour.points);
        // The first of equal areas wins, as Python's `max` does.
        if largest.as_ref().is_none_or(|(best, _)| area > *best) {
            largest = Some((area, contour.points));
        }
    }
    let points = merge_collinear(&largest?.1);
    if points.len() < MIN_POINTS {
        return None;
    }
    let mut epsilon = EPSILON_FRACTION * arc_length(&points, true);
    let mut approx = approximate_closed(&points, epsilon);
    while approx.len() > MAX_POINTS {
        epsilon *= 2.0;
        approx = approximate_closed(&points, epsilon);
    }
    if approx.len() < MIN_POINTS || contour_area(&approx) == 0.0 {
        return None;
    }
    let (w, h) = (width as f64, height as f64);
    Some(
        approx
            .iter()
            .map(|p| {
                [
                    (f64::from(p.x - 1) / w).clamp(0.0, 1.0),
                    (f64::from(p.y) / h).clamp(0.0, 1.0),
                ]
            })
            .collect(),
    )
}

/// The contour without its interior points of straight runs and without repeated points.
fn merge_collinear(points: &[Point<i32>]) -> Vec<Point<i32>> {
    let mut distinct: Vec<Point<i32>> = Vec::with_capacity(points.len());
    for &p in points {
        if distinct.last() != Some(&p) {
            distinct.push(p);
        }
    }
    while distinct.len() > 1 && distinct.first() == distinct.last() {
        distinct.pop();
    }
    let n = distinct.len();
    if n < MIN_POINTS {
        return distinct;
    }
    let step =
        |from: Point<i32>, to: Point<i32>| ((to.x - from.x).signum(), (to.y - from.y).signum());
    (0..n)
        .filter(|&i| {
            let (prev, at, next) = (
                distinct[(i + n - 1) % n],
                distinct[i],
                distinct[(i + 1) % n],
            );
            step(prev, at) != step(at, next)
        })
        .map(|i| distinct[i])
        .collect()
}

/// How many times OpenCV walks from a start point to the point farthest from it before it splits.
const SPLIT_ROUNDS: usize = 3;

/// The index of the point farthest from `points[from]`, scanning on from the next one (the first of
/// equal distances wins), as OpenCV's `approxPolyDP` does.
fn farthest_from(points: &[Point<i32>], from: usize) -> usize {
    let n = points.len();
    let origin = points[from];
    let mut best = (from, 0_i64);
    for step in 1..n {
        let at = (from + step) % n;
        let (dx, dy) = (
            i64::from(points[at].x - origin.x),
            i64::from(points[at].y - origin.y),
        );
        let distance = dx * dx + dy * dy;
        if distance > best.1 {
            best = (at, distance);
        }
    }
    best.0
}

/// `approxPolyDP` on a closed curve (OpenCV `approx.cpp`): walk [`SPLIT_ROUNDS`] times from a start
/// point to the point farthest from it, split the curve at the last pair, simplify each half as an
/// open curve with Douglas-Peucker, join them.
fn approximate_closed(points: &[Point<i32>], epsilon: f64) -> Vec<Point<i32>> {
    let n = points.len();
    let (mut from, mut to) = (0, 0);
    for round in 0..SPLIT_ROUNDS {
        to = farthest_from(points, from);
        if to == from {
            return vec![points[0]];
        }
        if round + 1 < SPLIT_ROUNDS {
            from = to;
        }
    }
    let walk = |start: usize, end: usize| -> Vec<Point<i32>> {
        let len = (end + n - start) % n;
        (0..=len).map(|i| points[(start + i) % n]).collect()
    };
    let mut joined = approximate_polygon_dp(&walk(from, to), epsilon, false);
    let back = approximate_polygon_dp(&walk(to, from), epsilon, false);
    joined.extend_from_slice(&back[1..back.len() - 1]);
    joined
}

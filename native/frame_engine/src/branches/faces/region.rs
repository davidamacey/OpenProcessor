//! The regions of the `faces` plan (`faces.regions`, a face a person drew): a detector pass over
//! each region with a margin, and the region's template face, whose five points come from the box.
//!
//! The region pass cuts the box grown by [`REGION_MARGIN`] of its side on each side (inside the
//! frame) and scales it so its longer side fills the detector input, so a small face the pass
//! over the whole frame missed reaches the detector at a size it finds. When that finds nothing
//! either, the template face still gives the box a vector: five points placed in the box at
//! [`TEMPLATE`]'s proportions, aligned to the ArcFace template and embedded like a detected face
//! (the box-based similarity transform ArcFace pipelines fall back to when landmark detection
//! fails). The template faces are the last rows of the settle, one per region in plan order,
//! after the cap, with a score of 0.

use super::passes::DetPass;

/// Share of the region's side added on each side before the region pass is cut.
pub const REGION_MARGIN: f64 = 0.4;

/// SCRFD's five landmarks (left eye, right eye, nose, left and right mouth corner) inside its own
/// box, `x, y` as fractions of the box: the median of 1,358 faces the product's detector found at
/// a score of 0.6 on 300 public photos (`commons_faces`, measured 3 December 2026).
pub const TEMPLATE: [[f32; 2]; 5] = [
    [0.264, 0.387],
    [0.708, 0.382],
    [0.483, 0.577],
    [0.323, 0.753],
    [0.671, 0.749],
];

/// A normalised region in pixels of a `w x h` frame.
fn pixels(region: &[f64; 4], w: i64, h: i64) -> [f64; 4] {
    let (w, h) = (w as f64, h as f64);
    [region[0] * w, region[1] * h, region[2] * w, region[3] * h]
}

/// The detector pass of one region: the frame scaled so the region with its margin fills `net`
/// on its longer side, the window over that part at the input's top-left. `None` for a region
/// with no area in the frame.
pub fn region_pass(w: i64, h: i64, net: i64, region: &[f64; 4]) -> Option<DetPass> {
    let [x1, y1, x2, y2] = pixels(region, w, h);
    let (mx, my) = ((x2 - x1) * REGION_MARGIN, (y2 - y1) * REGION_MARGIN);
    let (gx1, gy1) = ((x1 - mx).max(0.0), (y1 - my).max(0.0));
    let (gx2, gy2) = ((x2 + mx).min(w as f64), (y2 + my).min(h as f64));
    let long = (gx2 - gx1).max(gy2 - gy1);
    if w <= 0 || h <= 0 || long <= 0.0 {
        return None;
    }
    let scale = net as f64 / long;
    let sw = ((w as f64 * scale).round() as i64).max(1);
    let sh = ((h as f64 * scale).round() as i64).max(1);
    let left = ((gx1 * scale).floor() as i64).clamp(0, sw - 1);
    let top = ((gy1 * scale).floor() as i64).clamp(0, sh - 1);
    let (ww, wh) = (net.min(sw - left), net.min(sh - top));
    Some(DetPass {
        scaled: [sw, sh],
        window: [left, top, ww, wh],
        inner: [left > 0, top > 0, left + ww < sw, top + wh < sh],
    })
}

/// The template face of one region: its box in pixels and the five [`TEMPLATE`] points in it.
pub fn template_face(region: &[f64; 4], w: i64, h: i64) -> ([f32; 4], [f32; 10]) {
    let b = pixels(region, w, h).map(|v| v as f32);
    let (bw, bh) = (b[2] - b[0], b[3] - b[1]);
    let mut points = [0f32; 10];
    for (i, [tx, ty]) in TEMPLATE.iter().enumerate() {
        points[2 * i] = b[0] + tx * bw;
        points[2 * i + 1] = b[1] + ty * bh;
    }
    (b, points)
}

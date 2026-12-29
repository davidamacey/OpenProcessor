//! G1 and G2: the coordinates the contract clamps are inside the image, the others are near it,
//! and the shapes hold together.

use op_vision_proto::limits::{
    MAX_CANDIDATES, MAX_FACES, MAX_MASK_CELLS_PER_SIDE, MAX_RESULTS_PER_IMAGE, MAX_TEXT_LINES,
    MAX_TOP_K, MAX_VEHICLE_BOXES,
};
use prost_reflect::{DynamicMessage, ReflectMessage};

use super::{Found, looked, sampled};
use crate::context::Context;
use crate::walk::{Node, integer, messages, number, walk};

/// Where an unclamped coordinate may lie.
const NEAR: std::ops::RangeInclusive<f32> = -1.0..=2.0;
const BOUNDS_TOLERANCE: f32 = 1e-4;

/// The repeated fields of the answers and the most each may hold.
const COUNTS: [(&str, &str, usize); 11] = [
    ("DetectResult", "detections", MAX_RESULTS_PER_IMAGE),
    ("PoseResult", "people", MAX_RESULTS_PER_IMAGE),
    ("SegmentResult", "objects", MAX_RESULTS_PER_IMAGE),
    ("OrientedResult", "boxes", MAX_RESULTS_PER_IMAGE),
    ("ClassifyResult", "regions", MAX_RESULTS_PER_IMAGE),
    ("TextResult", "lines", MAX_TEXT_LINES),
    ("PlatesResult", "plates", MAX_VEHICLE_BOXES),
    ("FacesResult", "faces", MAX_FACES),
    ("EmbedBoxesResult", "vectors", MAX_RESULTS_PER_IMAGE),
    ("PromptResult", "candidates", MAX_CANDIDATES),
    ("ClassifiedRegion", "classes", MAX_TOP_K),
];

fn corners(area: &DynamicMessage) -> [f32; 4] {
    ["x1", "y1", "x2", "y2"].map(|field| number(area, field))
}

fn clamped_box(area: &DynamicMessage) -> Result<(), String> {
    let [x1, y1, x2, y2] = corners(area);
    let inside = [x1, y1, x2, y2].iter().all(|v| (0.0..=1.0).contains(v));
    if inside && x1 <= x2 && y1 <= y2 {
        Ok(())
    } else {
        Err(format!("the box ({x1}, {y1}, {x2}, {y2})"))
    }
}

fn clamped(node: &Node<'_>) -> Result<(), String> {
    let name = node.message.descriptor().name().to_owned();
    match name.as_str() {
        // A mask's rectangle is the box before it was clamped (check G2).
        "Box" if node.field != "grid_box" => {
            clamped_box(node.message).map_err(|why| format!("{why} in `{}`", node.field))?;
        }
        "Point" => {
            let parent = node.parent().map(|p| p.descriptor().name().to_owned());
            if matches!(parent.as_deref(), Some("Quad" | "Keypoint")) {
                for axis in ["x", "y"] {
                    let value = number(node.message, axis);
                    if !(0.0..=1.0).contains(&value) {
                        return Err(format!("`{}`: {axis} is {value}", node.field));
                    }
                }
            }
        }
        "ImageInfo"
            if integer(node.message, "width_px") <= 0
                || integer(node.message, "height_px") <= 0 =>
        {
            return Err("an image with no size".to_owned());
        }
        _ => {}
    }
    let unsized_answer = node.above.is_empty()
        && node
            .message
            .descriptor()
            .get_field_by_name("image")
            .is_some()
        && !node.message.has_field_by_name("image");
    if unsized_answer {
        return Err(format!("{name} with no ImageInfo"));
    }
    for (message, field, most) in COUNTS {
        if message == name && messages(node.message, field).len() > most {
            return Err(format!("{name}.{field} holds more than {most}"));
        }
    }
    Ok(())
}

pub(super) async fn g1(context: &Context) -> Found {
    let answers = sampled(context).await?;
    for answer in &answers {
        walk(answer, &mut clamped)?;
    }
    Ok(looked(!answers.is_empty()))
}

fn near(points: &[DynamicMessage], what: &str) -> Result<(), String> {
    let far = points
        .iter()
        .any(|p| !NEAR.contains(&number(p, "x")) || !NEAR.contains(&number(p, "y")));
    if far {
        Err(format!("{what}: a point far outside the image"))
    } else {
        Ok(())
    }
}

/// The oriented box's `bounds` are the clamped upright box of its corners, and its first side is
/// the shorter one, measured in the image's own pixels.
fn oriented(node: &Node<'_>) -> Result<(), String> {
    let corners_of = messages(node.message, "corners");
    if corners_of.len() != 4 {
        return Err(format!("an oriented box with {} corners", corners_of.len()));
    }
    near(&corners_of, "an oriented box")?;
    let points: Vec<(f32, f32)> = corners_of
        .iter()
        .map(|p| (number(p, "x"), number(p, "y")))
        .collect();
    let mut upright = [1.0f32, 1.0, 0.0, 0.0];
    for (x, y) in &points {
        let (x, y) = (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0));
        upright = [
            upright[0].min(x),
            upright[1].min(y),
            upright[2].max(x),
            upright[3].max(y),
        ];
    }
    let bounds = node
        .message
        .get_field_by_name("bounds")
        .and_then(|value| value.as_message().map(corners))
        .ok_or("an oriented box with no bounds")?;
    if upright
        .iter()
        .zip(bounds)
        .any(|(a, b)| (a - b).abs() > BOUNDS_TOLERANCE)
    {
        return Err(format!(
            "bounds {bounds:?} are not the corners' {upright:?}"
        ));
    }
    let image = node.nearest("image");
    let size = |field| {
        image
            .as_ref()
            .map_or(1.0, |i| integer(i, field).max(1) as f32)
    };
    let (width, height) = (size("width_px"), size("height_px"));
    let side = |from: usize, to: usize| {
        ((points[to].0 - points[from].0) * width).hypot((points[to].1 - points[from].1) * height)
    };
    if side(0, 1) > side(1, 2) * (1.0 + BOUNDS_TOLERANCE) {
        return Err("corner 0 to corner 1 is the longer side".to_owned());
    }
    Ok(())
}

fn mask(node: &Node<'_>) -> Result<(), String> {
    let cells = |field| usize::try_from(integer(node.message, field)).unwrap_or(0);
    let (width, height) = (cells("width_cells"), cells("height_cells"));
    if width.max(height) > MAX_MASK_CELLS_PER_SIDE {
        return Err(format!("a mask of {width} by {height} cells"));
    }
    let expected = (width * height).div_ceil(8);
    let held = node
        .message
        .get_field_by_name("bits")
        .and_then(|value| value.as_bytes().map(prost::bytes::Bytes::len))
        .unwrap_or(0);
    if held != expected || expected == 0 {
        return Err(format!("a mask of {held} bytes, {expected} expected"));
    }
    let rectangle = node
        .message
        .get_field_by_name("grid_box")
        .and_then(|value| value.as_message().map(corners))
        .ok_or("a mask with no grid_box")?;
    if rectangle.iter().all(|v| NEAR.contains(v)) {
        Ok(())
    } else {
        Err(format!("the grid_box {rectangle:?}"))
    }
}

pub(super) async fn g2(context: &Context) -> Found {
    let answers = sampled(context).await?;
    let mut checked = false;
    for answer in &answers {
        walk(answer, &mut |node| {
            match node.message.descriptor().name() {
                "Face" => {
                    let five = messages(node.message, "five_points");
                    if five.len() != 5 {
                        return Err(format!("a face with {} points", five.len()));
                    }
                    near(&five, "a face point")?;
                }
                "OrientedBox" => oriented(node)?,
                "MaskGrid" => mask(node)?,
                "PromptCandidate" => near(&messages(node.message, "outline"), "an outline")?,
                _ => return Ok(()),
            }
            checked = true;
            Ok(())
        })?;
    }
    Ok(looked(checked))
}

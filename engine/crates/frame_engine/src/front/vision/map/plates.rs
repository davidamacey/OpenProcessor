//! `Plates`: the plates of a photo as the caller's own vehicles name them.

use op_vision_proto::v1beta1 as pb;

use crate::branches::plates::PlateRow;

/// The plates of `rows`, found and read by `models` (the detector first). `vehicle` names the box a
/// row's vehicle is for the caller; a plate of a vehicle that is not answered is left out.
pub fn plates(
    rows: &[PlateRow],
    models: Vec<pb::ModelRef>,
    truncated: bool,
    vehicle: impl Fn(usize) -> Option<pb::BoxOrigin>,
) -> pb::PlatesResult {
    let plate = |row: &PlateRow| {
        let vehicle = match row.vehicle {
            Some(at) => Some(vehicle(at)?),
            None => None,
        };
        let [x1, y1, x2, y2] = row.bbox.map(|v| v.clamp(0.0, 1.0) as f32);
        Some(pb::Plate {
            r#box: Some(pb::Box { x1, y1, x2, y2 }),
            text: row.text.clone(),
            score: row.text_score,
            detector_score: row.score as f32,
            vehicle,
        })
    };
    pb::PlatesResult {
        models,
        plates: rows.iter().filter_map(plate).collect(),
        truncated,
    }
}

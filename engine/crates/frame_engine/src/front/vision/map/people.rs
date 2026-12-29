//! `Pose`: the engine's boxes and key points are already normalized and clamped; the names of the
//! points are added here.

use op_vision_proto::v1beta1 as pb;

use super::{Answered, Filter, MapFault, named, ranked};
use crate::front::vision::labels::{COCO_KEYPOINTS, Labels};

/// Values of one key point: `x, y, visibility`.
const KEYPOINT_VALUES: usize = 3;

fn keypoints(values: &[f32]) -> Vec<pb::Keypoint> {
    let points = values.as_chunks::<KEYPOINT_VALUES>().0;
    let named = points.len() == COCO_KEYPOINTS.len();
    points
        .iter()
        .enumerate()
        .map(|(at, &[x, y, visible])| pb::Keypoint {
            name: COCO_KEYPOINTS
                .get(at)
                .filter(|_| named)
                .map_or_else(String::new, |name| (*name).to_owned()),
            point: Some(pb::Point { x, y }),
            score: visible,
        })
        .collect()
}

/// The people, best first, and per person the number of the engine's row (see `detections`). A class
/// filter is applied by the row's class; a person carries no class name in the answer.
///
/// # Errors
///
/// [`MapFault`] for a missing or misshapen output, or a class with no name.
pub fn people(
    answered: &Answered<'_>,
    labels: &Labels,
    filter: &Filter,
) -> Result<(pb::PoseResult, Vec<usize>), MapFault> {
    let boxes = answered.rows::<f32, 4>("pose_boxes")?;
    let scores = answered.list::<f32>("pose_scores", boxes.len())?;
    let classes = answered.list::<i32>("pose_classes", boxes.len())?;
    let (rows, width, values) = answered.table::<f32>("pose_keypoints")?;
    if rows != boxes.len() || (rows > 0 && (width == 0 || !width.is_multiple_of(KEYPOINT_VALUES))) {
        return Err(MapFault::Shape {
            name: "pose_keypoints",
            shape: vec![rows as i64, width as i64],
        });
    }
    let mut kept = Vec::with_capacity(boxes.len());
    let persons = boxes
        .iter()
        .zip(scores)
        .zip(classes)
        .zip(values.chunks_exact(width.max(1)))
        .enumerate();
    for (row, (((&[x1, y1, x2, y2], &score), &class), points)) in persons {
        if !filter.keeps(named(labels, class)?) {
            continue;
        }
        let person = pb::Person {
            r#box: Some(pb::Box { x1, y1, x2, y2 }),
            score,
            keypoints: keypoints(points),
        };
        kept.push((row, person));
    }
    ranked(&mut kept, filter.most(), |(_, p)| p.score);
    let (rows, people) = kept.into_iter().unzip();
    let result = pb::PoseResult {
        model: Some(labels.model_ref()),
        people,
    };
    Ok((result, rows))
}

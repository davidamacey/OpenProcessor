//! `Classify`: the classifier's best classes per region, as names.

use op_vision_proto::v1beta1 as pb;

use super::{Answered, MapFault, Region, named};
use crate::front::vision::labels::Labels;

/// The classes of each region, best first, as many as the plan asked for; `truncated` says regions
/// were left out before.
///
/// # Errors
///
/// [`MapFault`] for a missing or misshapen output, an answer for another number of regions, or a
/// class with no name.
pub fn classes(
    answered: &Answered<'_>,
    labels: &Labels,
    regions: &[Region],
    truncated: bool,
) -> Result<pb::ClassifyResult, MapFault> {
    let count = regions.len();
    let (id_rows, top_k, ids) = answered.table::<i32>("crop_class_ids")?;
    let (score_rows, score_width, scores) = answered.table::<f32>("crop_class_scores")?;
    let sent = answered.list::<bool>("crop_classified", count)?;
    if id_rows != count || (count > 0 && top_k == 0) {
        return Err(MapFault::Shape {
            name: "crop_class_ids",
            shape: vec![id_rows as i64, top_k as i64],
        });
    }
    if score_rows != count || score_width != top_k {
        return Err(MapFault::Shape {
            name: "crop_class_scores",
            shape: vec![score_rows as i64, score_width as i64],
        });
    }
    let rows = ids
        .chunks_exact(top_k.max(1))
        .zip(scores.chunks_exact(top_k.max(1)));
    let mut answers = Vec::with_capacity(count);
    for ((region, &classified), (ids, scores)) in regions.iter().zip(sent).zip(rows) {
        let mut best = Vec::new();
        if classified {
            for (&class, &score) in ids.iter().zip(scores) {
                best.push(pb::ClassScore {
                    class_name: named(labels, class)?.to_owned(),
                    score,
                });
            }
        }
        answers.push(pb::ClassifiedRegion {
            r#box: region.area,
            origin: region.origin,
            classes: best,
            classified,
        });
    }
    Ok(pb::ClassifyResult {
        model: Some(labels.model_ref()),
        regions: answers,
        truncated,
    })
}

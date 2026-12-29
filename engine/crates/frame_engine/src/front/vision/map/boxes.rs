//! `Detect`: the letterbox undone, class numbers turned into names, and the request's filter. The
//! score floor, the overlap threshold and the class rule are applied by the engine, from the plan.

use std::collections::BTreeSet;

use op_vision_proto::limits::MAX_RESULTS_PER_IMAGE;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1 as pb;

use super::{Answered, MapFault, at_most, clamped_box, named, ranked};
use crate::front::vision::labels::Labels;
use crate::geometry::undo_letterbox;

/// What of a box task's rows a request wants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filter {
    keep: Option<BTreeSet<String>>,
    most: usize,
}

impl Filter {
    /// The class names and the row limit of `asked`, against the model's own names.
    ///
    /// # Errors
    ///
    /// [`Reason::ClassNameUnknown`] for a name the model does not have.
    pub fn of(asked: Option<&pb::BoxFilter>, labels: &Labels) -> Result<Self, Reason> {
        let names = asked.map_or(&[][..], |filter| &filter.class_names);
        if names.iter().any(|name| !labels.has(name)) {
            return Err(Reason::ClassNameUnknown);
        }
        Ok(Self {
            keep: (!names.is_empty()).then(|| names.iter().cloned().collect()),
            most: at_most(
                asked.and_then(|filter| filter.max_results),
                MAX_RESULTS_PER_IMAGE,
            ),
        })
    }

    pub(super) fn keeps(&self, name: &str) -> bool {
        self.keep.as_ref().is_none_or(|keep| keep.contains(name))
    }

    pub(super) fn most(&self) -> usize {
        self.most
    }
}

/// The detections, best first, and per detection the number of the engine's row it is: a crop task of
/// the same call answers by the engine's rows.
///
/// # Errors
///
/// [`MapFault`] for a missing or misshapen output, or a class with no name.
pub fn detections(
    answered: &Answered<'_>,
    labels: &Labels,
    filter: &Filter,
) -> Result<(pb::DetectResult, Vec<usize>), MapFault> {
    let boxes = answered.rows::<f32, 4>("det_boxes")?;
    let scores = answered.list::<f32>("det_scores", boxes.len())?;
    let classes = answered.list::<i32>("det_classes", boxes.len())?;
    let [scale, pad_w, pad_h] = answered.array::<f64, 3>("letterbox")?;
    let mut kept = Vec::with_capacity(boxes.len());
    for (row, ((corners, &score), &class)) in boxes.iter().zip(scores).zip(classes).enumerate() {
        let class_name = named(labels, class)?;
        if !filter.keeps(class_name) {
            continue;
        }
        let pixels = undo_letterbox(corners.map(f64::from), scale, (pad_w, pad_h));
        let detection = pb::Detection {
            r#box: Some(clamped_box(pixels, answered.size)),
            class_name: class_name.to_owned(),
            score,
        };
        kept.push((row, detection));
    }
    ranked(&mut kept, filter.most(), |(_, d)| d.score);
    let (rows, detections) = kept.into_iter().unzip();
    let result = pb::DetectResult {
        model: Some(labels.model_ref()),
        detections,
    };
    Ok((result, rows))
}

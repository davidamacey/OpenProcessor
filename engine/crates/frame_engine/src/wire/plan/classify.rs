//! The `crop_classify` settings of the plan: the classification model the branch `classify_crops`
//! runs over the boxes of the crop list, and their parser (the order of the checks is the Python
//! constructor's). Every field is written; the plan has no default for any of them.

use serde::Serialize;

use super::{Parsed, as_object, int, need, string};
use crate::wire::contract::contract;
use crate::wire::json::Json;

/// The classification model the branch `classify_crops` runs, and how a box becomes its input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CropClassifySpec {
    /// Classification model name on the model server.
    pub model: String,
    /// Side of each square crop input, pixels.
    pub size: u32,
    /// Crops sent per model call.
    pub batch: u32,
    /// How a box is fitted to the square, one of the contract's `crop_recipes`.
    pub crop_recipe: String,
    /// Classes answered per box, best first.
    pub top_k: u32,
}

pub(super) fn crop_classify(raw: &Json) -> Parsed<CropClassifySpec> {
    let o = as_object(
        raw,
        "crop_classify",
        &["model", "size", "batch", "crop_recipe", "top_k"],
    )?;
    Ok(CropClassifySpec {
        model: string(
            need(o, "model", "crop_classify.model")?,
            "crop_classify.model",
            None,
        )?,
        size: int(
            need(o, "size", "crop_classify.size")?,
            "crop_classify.size",
            16,
            4096,
        )?,
        batch: int(
            need(o, "batch", "crop_classify.batch")?,
            "crop_classify.batch",
            1,
            1024,
        )?,
        crop_recipe: string(
            need(o, "crop_recipe", "crop_classify.crop_recipe")?,
            "crop_classify.crop_recipe",
            Some(&contract().plan.crop_recipes),
        )?,
        top_k: int(
            need(o, "top_k", "crop_classify.top_k")?,
            "crop_classify.top_k",
            1,
            5,
        )?,
    })
}

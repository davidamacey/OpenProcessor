//! The fake's models, classes and vector spaces.

use op_vision_proto::v1beta1::{ImageInfo, ModelRef, Task, VectorSpace};

pub(crate) const CLASSES: [&str; 3] = ["person", "car", "dog"];
pub(crate) const KEYPOINTS: [&str; 5] = [
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
];
pub(crate) const IMAGE_SPACE: &str = "fake-space";
pub(crate) const IDENTITY_SPACE: &str = "fake-identity";
pub(crate) const DIMENSION: usize = 8;
/// The displayed size of every image, as the fake never opens one.
pub(crate) const IMAGE: ImageInfo = ImageInfo {
    width_px: 640,
    height_px: 480,
};

const REVISION: &str = "fake-1";

/// The models that serve `task`, the default first.
pub(crate) const fn model_names(task: Task) -> &'static [&'static str] {
    match task {
        Task::Unspecified => &[],
        Task::Detect | Task::Analyze | Task::AnalyzeVideo => &["fake-detector"],
        Task::Pose => &["fake-pose"],
        Task::Segment => &["fake-segmenter"],
        Task::Oriented => &["fake-oriented"],
        Task::Classify => &["fake-classifier"],
        Task::Text => &["fake-text-detector", "fake-text-reader"],
        Task::Plates => &["fake-plate-detector", "fake-plate-reader"],
        Task::Faces => &["fake-face-detector", "fake-face-embedder"],
        Task::EmbedImage | Task::EmbedBoxes | Task::EmbedText | Task::Score => &["fake-encoder"],
        Task::SegmentPrompt => &["fake-prompt-segmenter"],
    }
}

pub(crate) fn model_ref(name: &str) -> ModelRef {
    ModelRef {
        name: name.to_owned(),
        revision: REVISION.to_owned(),
    }
}

/// The models of `task` as an answer names them.
pub(crate) fn model_refs(task: Task) -> Vec<ModelRef> {
    model_names(task).iter().copied().map(model_ref).collect()
}

/// The default model of `task`.
pub(crate) fn primary(task: Task) -> Option<ModelRef> {
    model_names(task).first().copied().map(model_ref)
}

pub(crate) fn image_space() -> VectorSpace {
    space(IMAGE_SPACE, "fake-encoder")
}

pub(crate) fn identity_space() -> VectorSpace {
    space(IDENTITY_SPACE, "fake-face-embedder")
}

fn space(name: &str, model: &str) -> VectorSpace {
    VectorSpace {
        name: name.to_owned(),
        dimension: DIMENSION as i32,
        model: Some(model_ref(model)),
        unit_length: true,
    }
}

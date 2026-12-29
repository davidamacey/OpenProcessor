//! How much a request may hold. One table of ceilings, keyed by `Message.field`
//! (`Message.field[]` for one element of a repeated string), and one walk that applies it; each
//! request message only lists its fields. A test holds the table to the proto's own field list, so
//! a field added without a ceiling fails it. What a request may *name* (models, spaces, classes)
//! and what it must hold are the adapter's rules, not these.

use op_vision_proto::limits::{
    CONTENT_HASH_BYTES, MAX_CANDIDATES, MAX_CHUNK_BYTES, MAX_CLASS_FILTER_NAMES,
    MAX_CLASS_NAME_BYTES, MAX_CLIENT_REF_BYTES, MAX_CONDITIONS, MAX_FACES, MAX_KEY_BYTES,
    MAX_NAME_BYTES, MAX_PROMPT_BYTES, MAX_PROMPT_POINTS, MAX_PROMPTS, MAX_RESULTS_PER_IMAGE,
    MAX_SCORE_IMAGES, MAX_TEXT_BYTES, MAX_TEXT_IMAGES, MAX_TEXT_LINES, MAX_TEXTS, MAX_TOP_K,
    MAX_VEHICLE_BOXES, MAX_VEHICLE_CLASSES, SHA256_HEX_BYTES,
};
use op_vision_proto::reason::Reason;

use crate::pb::{
    AnalyzeRequest, Box as Rect, BoxFilter, ClassifyRequest, ClassifySpec, ClipUpload, Condition,
    DetectRequest, DetectSpec, EmbedBoxesRequest, EmbedBoxesSpec, EmbedImageRequest,
    EmbedImageSpec, EmbedTextRequest, FacesRequest, FacesSpec, FileKey, ImageSource, Limits,
    OrientedRequest, OrientedSpec, PlatesRequest, PlatesSpec, Point, PoseRequest, PoseSpec, Prompt,
    Sampling, ScoreRequest, SegmentPromptRequest, SegmentRequest, SegmentSpec, TextRequest,
    TextSpec, VideoChunk, VideoStart, image_source, video_start,
};
use crate::refusal::Refusal;

#[derive(Debug, Clone, Copy)]
enum Ceiling {
    Fixed(usize),
    ImageBytes,
    ChunkBytes,
    TextImages,
    Texts,
    ScoreImages,
    PromptPoints,
}

use Ceiling::{ChunkBytes, Fixed, ImageBytes, PromptPoints, ScoreImages, TextImages, Texts};

const CLIENT_REF: Ceiling = Fixed(MAX_CLIENT_REF_BYTES);
const NAME: Ceiling = Fixed(MAX_NAME_BYTES);
const CLASS_NAMES: Ceiling = Fixed(MAX_CLASS_FILTER_NAMES);
const CLASS_NAME: Ceiling = Fixed(MAX_CLASS_NAME_BYTES);
const RESULTS: Ceiling = Fixed(MAX_RESULTS_PER_IMAGE);

const MALFORMED: Reason = Reason::RequestMalformed;

/// The bytes or items a field may hold, and the reason of the refusal above it.
const RULES: &[(&str, Ceiling, Reason)] = &[
    ("ImageSource.content", ImageBytes, Reason::ImageTooLarge),
    ("FileKey.key", Fixed(MAX_KEY_BYTES), MALFORMED),
    ("FileKey.content_hash", Fixed(CONTENT_HASH_BYTES), MALFORMED),
    ("BoxFilter.class_names", CLASS_NAMES, MALFORMED),
    ("BoxFilter.class_names[]", CLASS_NAME, MALFORMED),
    ("DetectSpec.model", NAME, MALFORMED),
    ("PoseSpec.model", NAME, MALFORMED),
    ("SegmentSpec.model", NAME, MALFORMED),
    ("OrientedSpec.model", NAME, MALFORMED),
    ("ClassifySpec.model", NAME, MALFORMED),
    ("ClassifySpec.boxes", RESULTS, MALFORMED),
    (
        "PlatesSpec.vehicle_boxes",
        Fixed(MAX_VEHICLE_BOXES),
        MALFORMED,
    ),
    (
        "PlatesSpec.vehicle_classes",
        Fixed(MAX_VEHICLE_CLASSES),
        MALFORMED,
    ),
    ("PlatesSpec.vehicle_classes[]", CLASS_NAME, MALFORMED),
    ("EmbedImageSpec.space", NAME, MALFORMED),
    ("EmbedBoxesSpec.space", NAME, MALFORMED),
    ("EmbedBoxesSpec.boxes", RESULTS, MALFORMED),
    ("DetectRequest.client_ref", CLIENT_REF, MALFORMED),
    ("PoseRequest.client_ref", CLIENT_REF, MALFORMED),
    ("SegmentRequest.client_ref", CLIENT_REF, MALFORMED),
    ("OrientedRequest.client_ref", CLIENT_REF, MALFORMED),
    ("ClassifyRequest.client_ref", CLIENT_REF, MALFORMED),
    ("TextRequest.client_ref", CLIENT_REF, MALFORMED),
    ("TextRequest.images", TextImages, MALFORMED),
    ("PlatesRequest.client_ref", CLIENT_REF, MALFORMED),
    ("FacesRequest.client_ref", CLIENT_REF, MALFORMED),
    ("EmbedImageRequest.client_ref", CLIENT_REF, MALFORMED),
    ("EmbedBoxesRequest.client_ref", CLIENT_REF, MALFORMED),
    ("EmbedTextRequest.client_ref", CLIENT_REF, MALFORMED),
    ("EmbedTextRequest.texts", Texts, MALFORMED),
    ("EmbedTextRequest.texts[]", Fixed(MAX_TEXT_BYTES), MALFORMED),
    ("EmbedTextRequest.space", NAME, MALFORMED),
    ("ScoreRequest.client_ref", CLIENT_REF, MALFORMED),
    ("ScoreRequest.images", ScoreImages, MALFORMED),
    ("ScoreRequest.texts", Texts, MALFORMED),
    ("ScoreRequest.texts[]", Fixed(MAX_TEXT_BYTES), MALFORMED),
    ("ScoreRequest.space", NAME, MALFORMED),
    ("Prompt.text", Fixed(MAX_PROMPT_BYTES), MALFORMED),
    ("Prompt.include", PromptPoints, MALFORMED),
    ("Prompt.exclude", PromptPoints, MALFORMED),
    ("SegmentPromptRequest.model", NAME, MALFORMED),
    ("SegmentPromptRequest.client_ref", CLIENT_REF, MALFORMED),
    (
        "SegmentPromptRequest.prompts",
        Fixed(MAX_PROMPTS),
        MALFORMED,
    ),
    ("Condition.class_names", CLASS_NAMES, MALFORMED),
    ("Condition.class_names[]", CLASS_NAME, MALFORMED),
    ("AnalyzeRequest.client_ref", CLIENT_REF, MALFORMED),
    (
        "AnalyzeRequest.conditions",
        Fixed(MAX_CONDITIONS),
        MALFORMED,
    ),
    ("ClipUpload.sha256", Fixed(SHA256_HEX_BYTES), MALFORMED),
    ("VideoStart.client_ref", CLIENT_REF, MALFORMED),
    ("VideoStart.track_space", NAME, MALFORMED),
    ("VideoChunk.data", ChunkBytes, Reason::ClipSequence),
];

/// A request message: it says which of its fields have a ceiling or a range.
pub trait Bounded {
    /// Shows the walk every field of the message that has a ceiling or a range.
    fn walk(&self, walk: &mut Walk<'_>);
}

/// One pass over a request. It keeps the first field that breaks a rule.
#[derive(Debug)]
pub struct Walk<'a> {
    limits: &'a Limits,
    /// The dotted path of the message being walked.
    path: String,
    refused: Option<Refusal>,
}

/// Refuses a request that holds more than the contract or the install's `limits` allow. It reads
/// no file and decodes nothing, so it runs before any of that.
///
/// # Errors
///
/// The refusal of the first field over its ceiling or outside its range, naming the field.
pub fn check(message: &impl Bounded, limits: &Limits) -> Result<(), Refusal> {
    let mut walk = Walk {
        limits,
        path: String::new(),
        refused: None,
    };
    message.walk(&mut walk);
    walk.refused.map_or(Ok(()), Err)
}

impl Walk<'_> {
    /// The ceiling now: an install's live limit is never above the contract's.
    fn ceiling(&self, ceiling: Ceiling) -> usize {
        let live = |value: i64| usize::try_from(value).unwrap_or(0);
        let limits = self.limits;
        match ceiling {
            Fixed(most) => most,
            ImageBytes => live(limits.max_image_bytes),
            ChunkBytes => live(limits.max_chunk_bytes.into()).min(MAX_CHUNK_BYTES),
            TextImages => live(limits.max_text_images.into()).min(MAX_TEXT_IMAGES),
            Texts => live(limits.max_texts.into()).min(MAX_TEXTS),
            ScoreImages => live(limits.max_score_images.into()).min(MAX_SCORE_IMAGES),
            PromptPoints => live(limits.max_prompt_points.into()).min(MAX_PROMPT_POINTS),
        }
    }

    /// The refusal that names `name` under the message being walked.
    fn refusal(&self, reason: Reason, name: &str) -> Refusal {
        let field = if self.path.is_empty() {
            name.to_owned()
        } else {
            format!("{}.{name}", self.path)
        };
        Refusal::new(reason).field(&field)
    }

    fn refuse(&mut self, reason: Reason, name: &str) {
        if self.refused.is_none() {
            self.refused = Some(self.refusal(reason, name));
        }
    }

    /// Refuses a field that holds more than `most`, and says what `most` is.
    fn over(&mut self, reason: Reason, name: &str, most: impl ToString) {
        if self.refused.is_none() {
            self.refused = Some(self.refusal(reason, name).fact("limit", most.to_string()));
        }
    }

    fn len(&mut self, key: &str, name: &str, len: usize) {
        // Fail closed: a field with no row is a defect, never an unbounded field.
        let Some(&(_, ceiling, reason)) = RULES.iter().find(|rule| rule.0 == key) else {
            self.refuse(Reason::EngineFault, name);
            return;
        };
        let most = self.ceiling(ceiling);
        if len > most {
            self.over(reason, name, most);
        }
    }

    fn strings(&mut self, key: &str, element: &str, name: &str, values: &[String]) {
        self.len(key, name, values.len());
        if self.refused.is_none() {
            for value in values {
                self.len(element, name, value.len());
            }
        }
    }

    /// A number that must lie in `low` to `high`, when it is set.
    fn range<T: PartialOrd>(&mut self, name: &str, value: Option<T>, low: T, high: T) {
        if value.is_some_and(|value| !(low..=high).contains(&value)) {
            self.refuse(MALFORMED, name);
        }
    }

    /// A time, which is never negative when it is set. Gives its nanoseconds, zero when unset.
    fn time(&mut self, name: &str, value: Option<prost_types::Duration>) -> i128 {
        let value = value.unwrap_or_default();
        let nanos = i128::from(value.seconds) * 1_000_000_000 + i128::from(value.nanos);
        if nanos < 0 {
            self.refuse(MALFORMED, name);
        }
        nanos
    }

    fn within(&mut self, name: &str, message: &impl Bounded) {
        let outer = self.path.len();
        if outer > 0 {
            self.path.push('.');
        }
        self.path.push_str(name);
        message.walk(self);
        self.path.truncate(outer);
    }

    fn child(&mut self, name: &str, message: Option<&impl Bounded>) {
        if let Some(message) = message {
            self.within(name, message);
        }
    }

    fn each<M: Bounded>(&mut self, name: &str, messages: &[M]) {
        // A list over its ceiling is already refused: its elements are not walked.
        if self.refused.is_none() {
            for message in messages {
                self.within(name, message);
            }
        }
    }
}

impl Bounded for ImageSource {
    fn walk(&self, walk: &mut Walk<'_>) {
        match &self.source {
            Some(image_source::Source::Content(bytes)) => {
                walk.len("ImageSource.content", "content", bytes.len());
            }
            Some(image_source::Source::Key(key)) => walk.within("key", key),
            None => {}
        }
    }
}

impl Bounded for FileKey {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len("FileKey.key", "key", self.key.len());
        walk.len(
            "FileKey.content_hash",
            "content_hash",
            self.content_hash.len(),
        );
    }
}

impl Bounded for BoxFilter {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.strings(
            "BoxFilter.class_names",
            "BoxFilter.class_names[]",
            "class_names",
            &self.class_names,
        );
        walk.range("score_min", self.score_min, 0.0, 1.0);
        walk.range("iou", self.iou, 0.0, 1.0);
        walk.range(
            "max_results",
            self.max_results,
            1,
            MAX_RESULTS_PER_IMAGE as i32,
        );
    }
}

/// The detectors' specs: a model and a filter.
macro_rules! detector_spec {
    ($type:ident) => {
        impl Bounded for $type {
            fn walk(&self, walk: &mut Walk<'_>) {
                walk.len(
                    concat!(stringify!($type), ".model"),
                    "model",
                    self.model.len(),
                );
                walk.child("filter", self.filter.as_ref());
            }
        }
    };
}
detector_spec!(DetectSpec);
detector_spec!(PoseSpec);
detector_spec!(SegmentSpec);
detector_spec!(OrientedSpec);

impl Bounded for ClassifySpec {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len("ClassifySpec.model", "model", self.model.len());
        walk.len("ClassifySpec.boxes", "boxes", self.boxes.len());
        walk.range("top_k", Some(self.top_k), 0, MAX_TOP_K as i32);
    }
}

impl Bounded for TextSpec {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.range("max_lines", self.max_lines, 0, MAX_TEXT_LINES as i32);
    }
}

impl Bounded for PlatesSpec {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len(
            "PlatesSpec.vehicle_boxes",
            "vehicle_boxes",
            self.vehicle_boxes.len(),
        );
        walk.strings(
            "PlatesSpec.vehicle_classes",
            "PlatesSpec.vehicle_classes[]",
            "vehicle_classes",
            &self.vehicle_classes,
        );
    }
}

impl Bounded for FacesSpec {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.range("score_min", self.score_min, 0.0, 1.0);
        walk.range("max_faces", self.max_faces, 1, MAX_FACES as i32);
    }
}

impl Bounded for EmbedImageSpec {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len("EmbedImageSpec.space", "space", self.space.len());
    }
}

impl Bounded for EmbedBoxesSpec {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len("EmbedBoxesSpec.space", "space", self.space.len());
        walk.len("EmbedBoxesSpec.boxes", "boxes", self.boxes.len());
    }
}

/// The calls on one image with one spec.
macro_rules! image_request {
    ($type:ident) => {
        impl Bounded for $type {
            fn walk(&self, walk: &mut Walk<'_>) {
                walk.len(
                    concat!(stringify!($type), ".client_ref"),
                    "client_ref",
                    self.client_ref.len(),
                );
                walk.child("image", self.image.as_ref());
                walk.child("spec", self.spec.as_ref());
            }
        }
    };
}
image_request!(DetectRequest);
image_request!(PoseRequest);
image_request!(SegmentRequest);
image_request!(OrientedRequest);
image_request!(ClassifyRequest);
image_request!(PlatesRequest);
image_request!(FacesRequest);
image_request!(EmbedImageRequest);
image_request!(EmbedBoxesRequest);

impl Bounded for TextRequest {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len(
            "TextRequest.client_ref",
            "client_ref",
            self.client_ref.len(),
        );
        walk.len("TextRequest.images", "images", self.images.len());
        walk.each("images", &self.images);
        walk.child("spec", self.spec.as_ref());
    }
}

impl Bounded for EmbedTextRequest {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len(
            "EmbedTextRequest.client_ref",
            "client_ref",
            self.client_ref.len(),
        );
        walk.strings(
            "EmbedTextRequest.texts",
            "EmbedTextRequest.texts[]",
            "texts",
            &self.texts,
        );
        walk.len("EmbedTextRequest.space", "space", self.space.len());
    }
}

impl Bounded for ScoreRequest {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len(
            "ScoreRequest.client_ref",
            "client_ref",
            self.client_ref.len(),
        );
        walk.len("ScoreRequest.images", "images", self.images.len());
        walk.each("images", &self.images);
        walk.strings(
            "ScoreRequest.texts",
            "ScoreRequest.texts[]",
            "texts",
            &self.texts,
        );
        walk.len("ScoreRequest.space", "space", self.space.len());
    }
}

/// A point of a prompt. `contains` is false for NaN, so that no number that is none gets through.
impl Bounded for Point {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.range("x", Some(self.x), 0.0, 1.0);
        walk.range("y", Some(self.y), 0.0, 1.0);
    }
}

/// The box of a prompt. Only a prompt walks its box: a region of another method may lie outside.
impl Bounded for Rect {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.range("x1", Some(self.x1), 0.0, 1.0);
        walk.range("y1", Some(self.y1), 0.0, 1.0);
        walk.range("x2", Some(self.x2), 0.0, 1.0);
        walk.range("y2", Some(self.y2), 0.0, 1.0);
    }
}

impl Bounded for Prompt {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len("Prompt.text", "text", self.text.len());
        walk.len("Prompt.include", "include", self.include.len());
        walk.len("Prompt.exclude", "exclude", self.exclude.len());
        let most = walk.ceiling(PromptPoints);
        if self.include.len() + self.exclude.len() > most {
            walk.over(MALFORMED, "exclude", most);
        }
        walk.each("include", &self.include);
        walk.each("exclude", &self.exclude);
        walk.child("box", self.r#box.as_ref());
        if self
            .r#box
            .is_some_and(|area| area.x1 >= area.x2 || area.y1 >= area.y2)
        {
            walk.refuse(MALFORMED, "box");
        }
        let pointed = !self.include.is_empty() || !self.exclude.is_empty() || self.r#box.is_some();
        // a pointed object has one candidate
        let candidates = if pointed { 1 } else { MAX_CANDIDATES as i32 };
        walk.range("max_candidates", self.max_candidates, 1, candidates);
        walk.range("score_min", self.score_min, 0.0, 1.0);
    }
}

impl Bounded for SegmentPromptRequest {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len(
            "SegmentPromptRequest.client_ref",
            "client_ref",
            self.client_ref.len(),
        );
        walk.len("SegmentPromptRequest.model", "model", self.model.len());
        walk.child("image", self.image.as_ref());
        walk.len(
            "SegmentPromptRequest.prompts",
            "prompts",
            self.prompts.len(),
        );
        walk.each("prompts", &self.prompts);
    }
}

impl Bounded for Condition {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.strings(
            "Condition.class_names",
            "Condition.class_names[]",
            "class_names",
            &self.class_names,
        );
    }
}

impl Bounded for AnalyzeRequest {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len(
            "AnalyzeRequest.client_ref",
            "client_ref",
            self.client_ref.len(),
        );
        walk.child("image", self.image.as_ref());
        walk.child("detect", self.detect.as_ref());
        walk.child("pose", self.pose.as_ref());
        walk.child("segment", self.segment.as_ref());
        walk.child("oriented", self.oriented.as_ref());
        walk.child("classify", self.classify.as_ref());
        walk.child("text", self.text.as_ref());
        walk.child("plates", self.plates.as_ref());
        walk.child("faces", self.faces.as_ref());
        walk.child("embed_image", self.embed_image.as_ref());
        walk.child("embed_boxes", self.embed_boxes.as_ref());
        walk.len(
            "AnalyzeRequest.conditions",
            "conditions",
            self.conditions.len(),
        );
        walk.each("conditions", &self.conditions);
    }
}

impl Bounded for ClipUpload {
    fn walk(&self, walk: &mut Walk<'_>) {
        let most = walk.limits.max_clip_bytes;
        if self.size_bytes > most {
            walk.over(Reason::ClipTooLarge, "size_bytes", most);
        }
        walk.len("ClipUpload.sha256", "sha256", self.sha256.len());
    }
}

impl Bounded for Sampling {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.time("every", self.every);
        let start = walk.time("start_offset", self.start_offset);
        let end = walk.time("end_offset", self.end_offset);
        walk.range("max_frames", Some(self.max_frames), 0, i32::MAX);
        if self.end_offset.is_some() && end <= start {
            walk.refuse(MALFORMED, "end_offset");
        }
    }
}

impl Bounded for VideoStart {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len("VideoStart.client_ref", "client_ref", self.client_ref.len());
        walk.len(
            "VideoStart.track_space",
            "track_space",
            self.track_space.len(),
        );
        match &self.source {
            Some(video_start::Source::Key(key)) => walk.within("key", key),
            Some(video_start::Source::Upload(upload)) => walk.within("upload", upload),
            None => {}
        }
        walk.child("sampling", self.sampling.as_ref());
        walk.child("detect", self.detect.as_ref());
        walk.child("faces", self.faces.as_ref());
        walk.child("text", self.text.as_ref());
        walk.child("embed_frame", self.embed_frame.as_ref());
        walk.child("plates", self.plates.as_ref());
    }
}

impl Bounded for VideoChunk {
    fn walk(&self, walk: &mut Walk<'_>) {
        walk.len("VideoChunk.data", "data", self.data.len());
    }
}

#[cfg(test)]
#[path = "bounds_tests.rs"]
mod tests;

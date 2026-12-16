//! One photo's detail and the favourite act (`GET {L}/photos/{image_id}`, `POST
//! {L}/photos/annotations`, the trash and restore calls): the models of the web's library, read in
//! part. The phone reads the fields its info sheet shows; the contract test lists every field it does
//! not read (`FIELDS_NOT_READ` in `wire_contract.rs`), so a field is never left out by accident.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::wire::HdrKind;

/// Whether a file is a photo or a video.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DetailMediaKind {
    /// A still image file.
    Photo,
    /// A video file.
    Video,
}

/// When, with what and where one photo was taken (the phone reads the camera and time fields).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct CaptureWire {
    /// Wall-clock capture time, no zone.
    pub taken_local: Option<String>,
    /// Capture time in UTC, set only when an offset is known.
    pub taken_utc: Option<String>,
    /// Minutes east of UTC where it was taken.
    pub offset_minutes: Option<i32>,
    /// The camera's make.
    pub camera_make: Option<String>,
    /// The camera's model.
    pub camera_model: Option<String>,
    /// The lens.
    pub lens_model: Option<String>,
    /// Focal length in millimetres.
    pub focal_length_mm: Option<f64>,
    /// Focal length as on a 35 mm camera.
    pub focal_length_35mm: Option<f64>,
}

/// Where a photo was taken: the phone shows the served label.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PlaceWire {
    /// The place in words, as the server composed it.
    pub label: String,
}

/// An album a photo is in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AlbumRef {
    /// The album's wire id.
    pub album_id: String,
    /// Its title.
    pub title: String,
}

/// A person on a photo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PhotoPersonWire {
    /// The person's wire id.
    pub person_id: String,
    /// Their name, null while unnamed.
    pub name: Option<String>,
    /// Their age when the photo was taken.
    pub age_years: Option<u32>,
}

/// How many of one class of object the detector found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct ObjectCount {
    /// The class id.
    pub class_name: String,
    /// How many.
    pub count: u32,
    /// The name to show; the contract's example leaves this computed field out, so a missing one
    /// reads as empty and the phone shows `class_name`.
    #[serde(default)]
    pub display_name: String,
}

/// The refusal of a motion photo's clip (`PhotoDetail.motion`): the check's code and its served sentence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PhotoMotionWire {
    /// The check's refusal, a closed list the server owns.
    pub code: String,
    /// The served sentence for `code`.
    pub note: String,
}

/// One other file of a photo: motion clip, edited copy, recipe, raw file or sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PhotoFileWire {
    /// What the file is: `motion`, `edited`, `recipe`, `raw`, `sidecar` or `subtitle`.
    pub role: String,
    /// The file's name.
    pub display_name: String,
    /// Its size in bytes.
    pub size_bytes: u64,
    /// The kind of file in words.
    pub format: String,
}

/// The text read in a photo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PhotoText {
    /// The text, empty when none.
    pub ocr: String,
    /// False while the text has not been read yet, and when the read failed (see `failure`).
    pub available: bool,
    /// A plain sentence that says why the read failed; `None` unless it did.
    pub failure: Option<String>,
    /// The reprocess scope that reads the text again (`ocr`); `None` when the read did not fail
    /// or no scope applies.
    pub retry_scope: Option<String>,
}

/// What the person set on a photo (the phone reads the favourite).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PhotoAnnotations {
    /// Whether it is a favourite.
    pub favourite: bool,
}

/// What a box of the in-app display covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum RedactKind {
    /// A face.
    Face,
    /// A licence plate.
    Plate,
}

/// How a covered box is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum RedactStyle {
    /// A blur over the box.
    Blur,
    /// An opaque fill.
    Cover,
}

/// One box to blur or cover, normalized x1, y1, x2, y2 in the picture, already grown by the server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct RedactBox {
    /// What the box covers.
    pub kind: RedactKind,
    /// How to draw it.
    pub style: RedactStyle,
    /// Normalized x1, y1, x2, y2, inside the frame.
    #[cfg_attr(test, schemars(length(min = 4, max = 4)))]
    pub r#box: Vec<f64>,
}

/// A hint of a photo's detail: what a phone read in it, served after the server's own values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PhotoHint {
    /// What the reading is.
    pub kind: crate::wire_hints::HintKind,
    /// Served words for the kind.
    pub label: String,
    /// The phone that sent it, null when that phone is gone.
    pub device: Option<String>,
    /// The framework and OS version that made it.
    pub model: String,
    /// When the server stored it (UTC).
    pub at: String,
    /// The reading.
    pub payload: crate::wire_hints::HintPayload,
}

/// One photo with its provenance (`GET {L}/photos/{image_id}`), as far as the info sheet reads it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct PhotoDetail {
    /// The photo's wire id.
    pub image_id: String,
    /// The original file's name.
    pub file_name: String,
    /// The original file's size in bytes.
    pub file_size_bytes: u64,
    /// The kind of the original file in words: JPEG, HEIC, CR2.
    pub file_format: String,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// When, with what and where it was taken.
    pub capture: CaptureWire,
    /// Where, in words; null without a place.
    pub place: Option<PlaceWire>,
    /// The objects found.
    pub objects: Vec<ObjectCount>,
    /// The text read.
    pub text: PhotoText,
    /// The photo's title.
    pub title: Option<String>,
    /// The photo's caption.
    pub caption: Option<String>,
    /// The caption a vision model wrote; null without one.
    pub machine_caption: Option<String>,
    /// The model that wrote `machine_caption`.
    pub machine_caption_model: Option<String>,
    /// Keyword paths.
    pub keywords: Vec<String>,
    /// The albums it is in.
    pub albums: Vec<AlbumRef>,
    /// What the person set on it.
    pub annotations: PhotoAnnotations,
    /// The people on it.
    pub people: Vec<PhotoPersonWire>,
    /// Its other files.
    pub files: Vec<PhotoFileWire>,
    /// `equirectangular` for a 360-degree photo.
    pub panorama: Option<String>,
    /// `photo`, or `video` for a video file.
    pub media_kind: DetailMediaKind,
    /// Why the clip of a motion photo was not taken out of the file.
    pub motion: Option<PhotoMotionWire>,
    /// How the file carries HDR; null until the photo has been read.
    pub hdr_kind: Option<HdrKind>,
    /// Served words for `hdr_kind`.
    pub hdr_label: Option<String>,
    /// What phones read in it, after the server's own values.
    pub phone_hints: Vec<PhotoHint>,
    /// The boxes to blur or cover while the in-app display action of faces or plates is `blur` or
    /// `hide`; empty under `show`.
    pub redact: Vec<RedactBox>,
    /// True while the analysis that finds the boxes of a covered subject has not settled: show a
    /// placeholder, never the picture.
    pub redact_pending: bool,
    /// True while the in-app display action of faces is `blur` or `hide`: the server sends no
    /// `people`, and the phone shows none.
    pub faces_hidden: bool,
}

impl PhotoDetail {
    /// The people the info sheet may name: none while faces are covered, even if a server sent some.
    #[must_use]
    pub fn visible_people(&self) -> &[PhotoPersonWire] {
        if self.faces_hidden { &[] } else { &self.people }
    }
}

/// The photos an act applies to: the phone names ids only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct LibrarySelection {
    /// The named photos (1 to 5,000).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_ids: Option<Vec<String>>,
}

/// What an act sets: the phone sets the favourite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AnnotationSet {
    /// The value to set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub favourite: Option<bool>,
}

/// `POST {L}/photos/annotations`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AnnotationsRequest {
    /// The photos.
    pub selection: LibrarySelection,
    /// What to set.
    pub set: AnnotationSet,
    /// Only count what would change.
    #[serde(default)]
    pub dry_run: bool,
}

/// `POST {L}/photos/trash` and `POST {L}/photos/restore`: the same body, the photos named by id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct TrashRequest {
    /// The photos.
    pub selection: LibrarySelection,
    /// Only count what would change.
    #[serde(default)]
    pub dry_run: bool,
}

/// The answer of a bulk act.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct LibraryOpResponse {
    /// Whether the call only counted.
    pub dry_run: bool,
    /// Photos the act applied to.
    pub n_photos: u32,
    /// Photos changed, by field.
    pub changes: BTreeMap<String, u32>,
    /// The recorded operation, null on a dry run.
    pub op_id: Option<String>,
    /// The job that finishes a large act; null when inline.
    pub job_id: Option<String>,
}

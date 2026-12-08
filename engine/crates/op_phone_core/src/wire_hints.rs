//! The wire types of the hint and title-draft calls (chapter 17, `INTERFACE.md` sections 7, 10 and
//! 11), named and shaped as the models of `src/schemas/curation/phone.py`, `phone_hints.py` and
//! `phone_titles.py`. Every model here refuses unknown fields, as the rest of the phone's request
//! and answer types do; the contract test compares each with the generated contract.
//!
//! A hint is a second opinion of the phone, stored beside the server's own values; a title request
//! carries words, never a picture and never a face; a draft becomes a memory's title only through
//! the person's own edit.

use serde::{Deserialize, Serialize};

/// The most hints in one `POST .../phone/hints`.
pub const MAX_HINTS_PER_BATCH: usize = 200;
/// The most lines of one text hint.
pub const MAX_TEXT_LINES: usize = 200;
/// The most labels of one labels hint.
pub const MAX_LABELS: usize = 30;
/// The most bytes of one hint's payload as JSON (the server's table check).
pub const MAX_HINT_PAYLOAD_BYTES: usize = 32_768;
/// The most drafts in one `POST .../phone/title_drafts`, and requests in one page.
pub const MAX_TITLE_REQUESTS: usize = 50;
/// The most characters of a draft.
pub const MAX_TITLE_DRAFT_CHARS: usize = 80;

/// What a reading is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum HintKind {
    /// Lines of text with their boxes.
    Text,
    /// Scene or object labels with confidences.
    Labels,
    /// The capture quality, 0 to 1.
    Quality,
    /// The aesthetics score, -1 to 1.
    Aesthetics,
}

impl HintKind {
    /// The word stored and sent.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Labels => "labels",
            Self::Quality => "quality",
            Self::Aesthetics => "aesthetics",
        }
    }

    /// The kind of a stored word.
    #[must_use]
    pub fn from_word(word: &str) -> Option<Self> {
        [Self::Text, Self::Labels, Self::Quality, Self::Aesthetics]
            .into_iter()
            .find(|kind| kind.as_str() == word)
    }
}

/// One line of text the phone read, with its box (normalised `x1, y1, x2, y2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextHintLine {
    /// The text.
    pub text: String,
    /// `x1, y1, x2, y2`, each 0 to 1, with `x1 < x2` and `y1 < y2`.
    #[serde(rename = "box")]
    pub bounds: [f64; 4],
    /// 0 to 1.
    pub confidence: f64,
}

/// The payload of a `text` hint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextHintPayload {
    /// At most 200 lines.
    pub lines: Vec<TextHintLine>,
}

/// One label with its confidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LabelHint {
    /// The framework's label.
    pub label: String,
    /// 0 to 1.
    pub confidence: f64,
}

/// The payload of a `labels` hint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LabelsHintPayload {
    /// At most 30 labels.
    pub labels: Vec<LabelHint>,
}

/// The payload of a `quality` or `aesthetics` hint: one number the framework named.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ScoreHintPayload {
    /// The framework's own name for the number.
    pub name: String,
    /// The number, in the range of the kind.
    pub value: f64,
}

/// The payload of a hint: the shape of its kind (told apart by their required keys).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum HintPayload {
    /// A `text` hint's lines.
    Text(TextHintPayload),
    /// A `labels` hint's labels.
    Labels(LabelsHintPayload),
    /// A `quality` or `aesthetics` hint's number.
    Score(ScoreHintPayload),
}

/// One reading of one photo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HintItem {
    /// The photo's wire id.
    pub image_id: String,
    /// What the reading is.
    pub kind: HintKind,
    /// The framework and OS version that made it, 1 to 100 characters.
    pub model: String,
    /// The reading.
    pub payload: HintPayload,
}

/// What the phone posts to `POST .../phone/hints` (1 to 200 items).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HintBatch {
    /// The device's id.
    pub device_id: String,
    /// The readings.
    pub items: Vec<HintItem>,
}

/// The answer of `POST .../phone/hints`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HintBatchAnswer {
    /// Hints kept.
    pub stored: u32,
    /// Hints for photos the phone may not send readings for.
    pub dropped: u32,
    /// Served when `dropped` is above 0.
    pub dropped_sentence: Option<String>,
}

/// What a memory's template title is filled from, as served words.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TitleFacts {
    /// The memory's kind word (`trip`, `year`, ...), shown to the on-device model as it is.
    pub kind: String,
    /// The period in served words.
    pub period: String,
    /// Days the memory spans.
    pub days: u32,
    /// Places.
    pub places: Vec<String>,
    /// Only people the person named.
    pub people: Vec<String>,
    /// The season's served word.
    pub season: Option<String>,
    /// Words of the event meanings the memory matches.
    pub events: Vec<String>,
}

/// One memory that wants a draft.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TitleRequest {
    /// The memory's wire id.
    pub memory_id: String,
    /// Sent back with the draft: a draft of an older revision is refused.
    pub facts_revision: u32,
    /// What to write about.
    pub facts: TitleFacts,
}

/// One page of `GET .../phone/title_requests`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TitleRequests {
    /// At most 50 memories.
    pub items: Vec<TitleRequest>,
    /// The cursor of the next page; null at the end.
    pub next_cursor: Option<String>,
}

/// One draft the phone wrote.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TitleDraftItem {
    /// The memory.
    pub memory_id: String,
    /// The revision the request carried.
    pub facts_revision: u32,
    /// One line of at most 80 characters.
    pub draft: String,
}

/// What the phone posts to `POST .../phone/title_drafts` (1 to 50 items).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TitleDraftBatch {
    /// The device's id.
    pub device_id: String,
    /// The drafts.
    pub items: Vec<TitleDraftItem>,
}

/// A draft the server did not keep, with its served sentence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TitleDraftRefusal {
    /// The memory.
    pub memory_id: String,
    /// The refusal's code (`title_facts_changed`).
    pub code: String,
    /// Served words for the code.
    pub sentence: String,
}

/// The answer of `POST .../phone/title_drafts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TitleDraftAnswer {
    /// Drafts kept as offered.
    pub stored: u32,
    /// Drafts not kept.
    pub refused: Vec<TitleDraftRefusal>,
}

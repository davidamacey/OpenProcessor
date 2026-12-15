//! The hint queue and the title calls: what the shell reads of its own photos, sent when the network
//! allows, and the drafts its on-device model writes for memories (chapter 17, `INTERFACE.md`
//! section 7). The rules (what a reading may hold, the batches of 200, what stays on a 503) are the
//! core's; this module turns them into records and objects.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use op_phone_core::hints::{FlushSummary, Hints as CoreHints};
use op_phone_core::store::browse::Page;
use op_phone_core::store::hint_assets::UploadedAsset as CoreUploaded;
use op_phone_core::titles::{Titles as CoreTitles, check_draft};
use op_phone_core::wire_hints::{
    HintItem, HintKind as CoreKind, HintPayload as CorePayload, LabelHint, LabelsHintPayload,
    ScoreHintPayload, TextHintLine, TextHintPayload, TitleDraftAnswer, TitleDraftItem,
    TitleDraftRefusal as CoreRefusal, TitleRequest as CoreRequest,
};

use crate::{CancelToken, PhoneError};

/// What a reading is.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum HintKind {
    /// Lines of text with their boxes.
    Text,
    /// Scene or object labels.
    Labels,
    /// The capture quality, 0 to 1.
    Quality,
    /// The aesthetics score, -1 to 1.
    Aesthetics,
}

impl From<CoreKind> for HintKind {
    fn from(kind: CoreKind) -> Self {
        match kind {
            CoreKind::Text => Self::Text,
            CoreKind::Labels => Self::Labels,
            CoreKind::Quality => Self::Quality,
            CoreKind::Aesthetics => Self::Aesthetics,
        }
    }
}

impl From<HintKind> for CoreKind {
    fn from(kind: HintKind) -> Self {
        match kind {
            HintKind::Text => Self::Text,
            HintKind::Labels => Self::Labels,
            HintKind::Quality => Self::Quality,
            HintKind::Aesthetics => Self::Aesthetics,
        }
    }
}

/// One line of text the phone read, with its box in the picture (0 to 1, `x1 < x2`, `y1 < y2`).
#[derive(Debug, Clone, uniffi::Record)]
pub struct TextLine {
    /// The text.
    pub text: String,
    /// Left edge.
    pub x1: f64,
    /// Top edge.
    pub y1: f64,
    /// Right edge.
    pub x2: f64,
    /// Bottom edge.
    pub y2: f64,
    /// 0 to 1.
    pub confidence: f64,
}

/// A label and how sure the framework is of it (0 to 1).
#[derive(Debug, Clone, uniffi::Record)]
pub struct LabelScore {
    /// The framework's label.
    pub label: String,
    /// 0 to 1.
    pub confidence: f64,
}

/// What a reading holds; its shape is the kind's.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum HintPayload {
    /// For `Text`: at most 200 lines.
    Text {
        /// The lines.
        lines: Vec<TextLine>,
    },
    /// For `Labels`: at most 30 labels.
    Labels {
        /// The labels.
        labels: Vec<LabelScore>,
    },
    /// For `Quality` and `Aesthetics`: one number the framework named.
    Score {
        /// The framework's own name for it.
        name: String,
        /// The number, in the kind's range.
        value: f64,
    },
}

/// One reading of one photo, handed in by the shell.
#[derive(Debug, Clone, uniffi::Record)]
pub struct HintReading {
    /// The photo's wire id (the feed's `image_id`).
    pub image_id: String,
    /// What the reading is.
    pub kind: HintKind,
    /// The framework and OS version that made it, such as `Vision, iOS 26.1`.
    pub model: String,
    /// The reading.
    pub payload: HintPayload,
}

impl From<HintReading> for HintItem {
    fn from(reading: HintReading) -> Self {
        let payload = match reading.payload {
            HintPayload::Text { lines } => CorePayload::Text(TextHintPayload {
                lines: lines
                    .into_iter()
                    .map(|line| TextHintLine {
                        text: line.text,
                        bounds: [line.x1, line.y1, line.x2, line.y2],
                        confidence: line.confidence,
                    })
                    .collect(),
            }),
            HintPayload::Labels { labels } => CorePayload::Labels(LabelsHintPayload {
                labels: labels
                    .into_iter()
                    .map(|l| LabelHint {
                        label: l.label,
                        confidence: l.confidence,
                    })
                    .collect(),
            }),
            HintPayload::Score { name, value } => {
                CorePayload::Score(ScoreHintPayload { name, value })
            }
        };
        Self {
            image_id: reading.image_id,
            kind: reading.kind.into(),
            model: reading.model,
            payload,
        }
    }
}

/// What a flush did.
#[derive(Debug, Clone, uniffi::Record)]
pub struct HintFlush {
    /// Readings the server answered for.
    pub sent: u32,
    /// Readings the server kept.
    pub stored: u32,
    /// Readings for photos the phone may not send readings for.
    pub dropped: u32,
    /// The served sentence for the dropped ones.
    pub dropped_sentence: Option<String>,
    /// Readings the server called wrong; the queue gave up on them.
    pub refused: u32,
    /// The served sentence of that refusal.
    pub refusal: Option<String>,
    /// Readings still waiting.
    pub remaining: u64,
}

impl From<FlushSummary> for HintFlush {
    fn from(s: FlushSummary) -> Self {
        Self {
            sent: s.sent,
            stored: s.stored,
            dropped: s.dropped,
            dropped_sentence: s.dropped_sentence,
            refused: s.refused,
            refusal: s.refusal,
            remaining: s.remaining,
        }
    }
}

/// A backed-up photo that is still on the phone and that no reading has covered yet.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct UploadedAsset {
    /// The asset's reference on the phone (PhotoKit's local identifier, Android's media id).
    pub local_ref: String,
    /// The photo's id on the server: the readings are sent for it.
    pub image_id: String,
}

/// A page of [`UploadedAsset`]s; pass `next` as `after` to read the page after it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct UploadedPage {
    /// The photos, oldest first.
    pub items: Vec<UploadedAsset>,
    /// The cursor of the next page; `None` on the last page.
    pub next: Option<String>,
}

impl From<Page<CoreUploaded>> for UploadedPage {
    fn from(page: Page<CoreUploaded>) -> Self {
        Self {
            items: page
                .items
                .into_iter()
                .map(|a| UploadedAsset {
                    local_ref: a.local_ref,
                    image_id: a.image_id,
                })
                .collect(),
            next: page.next,
        }
    }
}

/// The readings the phone made of its photos, waiting to be sent.
#[derive(uniffi::Object)]
pub struct Hints {
    pub(crate) inner: CoreHints,
}

#[uniffi::export(async_runtime = "tokio")]
impl Hints {
    /// Queue readings: all of them, or none when one cannot be sent (a payload of the wrong shape
    /// for its kind, a number outside the kind's range, a box outside the picture, too many
    /// lines or labels). A newer reading of the same photo, kind and model replaces the waiting one.
    pub fn enqueue(&self, readings: Vec<HintReading>) -> Result<u32, PhoneError> {
        let items: Vec<HintItem> = readings.into_iter().map(Into::into).collect();
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX));
        Ok(self.inner.enqueue(&items, now_ms)?)
    }

    /// How many readings wait.
    pub fn pending(&self) -> Result<u64, PhoneError> {
        Ok(self.inner.pending()?)
    }

    /// Send what waits, 200 at a time, oldest first. Call it when the network allows; a failed call
    /// keeps the readings for the next one.
    pub async fn flush(&self, cancel: Arc<CancelToken>) -> Result<HintFlush, PhoneError> {
        Ok(self.inner.flush(&cancel.inner).await?.into())
    }
}

/// The facts a memory's title is written from: words, never a picture or a face.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TitleFacts {
    /// The memory's kind word.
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
    /// Words of the events the memory matches.
    pub events: Vec<String>,
}

/// A memory that wants a draft from this phone.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TitleRequest {
    /// The memory's wire id.
    pub memory_id: String,
    /// Hand this back with the draft.
    pub facts_revision: u32,
    /// What to write about.
    pub facts: TitleFacts,
}

impl From<CoreRequest> for TitleRequest {
    fn from(r: CoreRequest) -> Self {
        Self {
            memory_id: r.memory_id,
            facts_revision: r.facts_revision,
            facts: TitleFacts {
                kind: r.facts.kind,
                period: r.facts.period,
                days: r.facts.days,
                places: r.facts.places,
                people: r.facts.people,
                season: r.facts.season,
                events: r.facts.events,
            },
        }
    }
}

/// A draft the phone wrote for one memory.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TitleDraft {
    /// The memory.
    pub memory_id: String,
    /// The `facts_revision` of the request it answers.
    pub facts_revision: u32,
    /// One line of at most 80 characters.
    pub draft: String,
}

/// A draft the server did not keep.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TitleDraftRefusal {
    /// The memory.
    pub memory_id: String,
    /// The refusal's code, such as `title_facts_changed`.
    pub code: String,
    /// The served sentence.
    pub sentence: String,
}

impl From<CoreRefusal> for TitleDraftRefusal {
    fn from(r: CoreRefusal) -> Self {
        Self {
            memory_id: r.memory_id,
            code: r.code,
            sentence: r.sentence,
        }
    }
}

/// What the server did with the drafts.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TitleDraftResult {
    /// Drafts kept as offered.
    pub stored: u32,
    /// Drafts not kept, each with its served sentence.
    pub refused: Vec<TitleDraftRefusal>,
}

impl From<TitleDraftAnswer> for TitleDraftResult {
    fn from(a: TitleDraftAnswer) -> Self {
        Self {
            stored: a.stored,
            refused: a.refused.into_iter().map(Into::into).collect(),
        }
    }
}

/// The title calls: the memories that want a draft and the drafts sent back. A draft is a
/// suggestion; it becomes a title only when the person uses it on the server.
#[derive(uniffi::Object)]
pub struct Titles {
    pub(crate) inner: CoreTitles,
}

#[uniffi::export(async_runtime = "tokio")]
impl Titles {
    /// The memories that want a draft from this phone.
    pub async fn requests(
        &self,
        cancel: Arc<CancelToken>,
    ) -> Result<Vec<TitleRequest>, PhoneError> {
        Ok(self
            .inner
            .requests(&cancel.inner)
            .await?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// Send drafts. Each is checked first (one line, 80 characters at most); the call fails when
    /// one is not, before anything is sent. A server with drafts off refuses with its own words.
    pub async fn send_drafts(
        &self,
        drafts: Vec<TitleDraft>,
        cancel: Arc<CancelToken>,
    ) -> Result<TitleDraftResult, PhoneError> {
        let mut items = Vec::with_capacity(drafts.len());
        for draft in drafts {
            check_draft(&draft.draft)?;
            items.push(TitleDraftItem {
                memory_id: draft.memory_id,
                facts_revision: draft.facts_revision,
                draft: draft.draft.trim().to_owned(),
            });
        }
        Ok(self.inner.send_drafts(&items, &cancel.inner).await?.into())
    }
}

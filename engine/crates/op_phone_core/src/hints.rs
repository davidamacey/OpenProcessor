//! The hint queue: readings the phone made of its own photos (text, labels, quality, aesthetics),
//! kept until the network allows and sent in batches of 200 (`INTERFACE.md` section 7).
//!
//! The shell puts readings in with [`enqueue`] and asks for [`Hints::flush`] when it may use the
//! network; the core decides what is acceptable, the order and the batches. A reading leaves the
//! queue only when the server answered the batch (kept or dropped by its rule) or called the batch
//! itself wrong (400, 413, 422: waiting never makes it right); a 503, an offline phone, a sign-in
//! problem or a cancel keeps every reading. A hint is a second opinion beside the server's own
//! values and never changes them.

use std::sync::{Arc, Mutex, MutexGuard};

use crate::cancel::Cancelled;
use crate::client::{ApiClient, CancelToken, ClientError};
use crate::store::hints::{next_batch, pending, push, remove};
use crate::store::{Store, StoreError};
use crate::wire_hints::{
    HintItem, HintKind, HintPayload, MAX_HINT_PAYLOAD_BYTES, MAX_HINTS_PER_BATCH, MAX_LABELS,
    MAX_TEXT_LINES,
};

/// Why a hint call failed.
#[derive(Debug, thiserror::Error)]
pub enum HintError {
    /// A reading the server would refuse, named so the shell can fix its reader.
    #[error("a reading cannot be sent: {0}")]
    Invalid(String),
    /// A call failed.
    #[error(transparent)]
    Client(#[from] ClientError),
    /// The store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
}

impl From<Cancelled> for HintError {
    fn from(_: Cancelled) -> Self {
        Self::Client(ClientError::Cancelled)
    }
}

fn invalid(what: &str) -> HintError {
    HintError::Invalid(what.to_owned())
}

fn unit(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

fn length_between(text: &str, least: usize, most: usize) -> bool {
    (least..=most).contains(&text.chars().count())
}

/// Refuse a reading the server would refuse: the payload of the wrong shape for its kind, a number
/// outside the framework's range (quality 0 to 1, aesthetics -1 to 1), a box that is not
/// `x1 < x2, y1 < y2` inside the picture, more than 200 lines or 30 labels, and a payload above
/// 32 KB (`src/schemas/curation/phone_hints.py`, `check_hint`).
///
/// # Errors
///
/// [`HintError::Invalid`] naming the first problem.
pub fn check_hint(item: &HintItem) -> Result<(), HintError> {
    if item.image_id.is_empty() {
        return Err(invalid("a reading names its photo"));
    }
    if !length_between(&item.model, 1, 100) {
        return Err(invalid("a model is 1 to 100 characters"));
    }
    match (&item.payload, item.kind) {
        (HintPayload::Text(payload), HintKind::Text) => {
            if payload.lines.len() > MAX_TEXT_LINES {
                return Err(invalid("a text hint has at most 200 lines"));
            }
            for line in &payload.lines {
                let [x1, y1, x2, y2] = line.bounds;
                if !line.bounds.iter().all(|v| unit(*v)) || x1 >= x2 || y1 >= y2 {
                    return Err(invalid(
                        "a text box is x1, y1, x2, y2 inside the picture with x1 < x2 and y1 < y2",
                    ));
                }
                if !length_between(&line.text, 1, 200) || !unit(line.confidence) {
                    return Err(invalid(
                        "a text line is 1 to 200 characters with a confidence of 0 to 1",
                    ));
                }
            }
        }
        (HintPayload::Labels(payload), HintKind::Labels) => {
            if payload.labels.len() > MAX_LABELS {
                return Err(invalid("a labels hint has at most 30 labels"));
            }
            for label in &payload.labels {
                if !length_between(&label.label, 1, 100) || !unit(label.confidence) {
                    return Err(invalid(
                        "a label is 1 to 100 characters with a confidence of 0 to 1",
                    ));
                }
            }
        }
        (HintPayload::Score(payload), HintKind::Quality | HintKind::Aesthetics) => {
            let (low, high) = if item.kind == HintKind::Quality {
                (0.0, 1.0)
            } else {
                (-1.0, 1.0)
            };
            if !length_between(&payload.name, 1, 60) {
                return Err(invalid("a score is named by 1 to 60 characters"));
            }
            if !(payload.value.is_finite() && (low..=high).contains(&payload.value)) {
                return Err(invalid(&format!(
                    "a {} score is from {low} to {high}",
                    item.kind.as_str()
                )));
            }
        }
        _ => {
            return Err(invalid(&format!(
                "a {} hint carries the payload of its kind",
                item.kind.as_str()
            )));
        }
    }
    let size = serde_json::to_vec(&item.payload).map_or(usize::MAX, |bytes| bytes.len());
    if size > MAX_HINT_PAYLOAD_BYTES {
        return Err(invalid("a hint payload is at most 32 KB"));
    }
    Ok(())
}

/// Queue readings: all of them, or none when one is refused.
///
/// # Errors
///
/// [`HintError::Invalid`] for the first refused reading; [`HintError::Store`].
pub fn enqueue(store: &mut Store, items: &[HintItem], now_ms: i64) -> Result<u32, HintError> {
    for item in items {
        check_hint(item)?;
    }
    store.write(|tx| {
        for item in items {
            push(tx, item, now_ms)?;
        }
        Ok::<(), HintError>(())
    })?;
    Ok(u32::try_from(items.len()).unwrap_or(u32::MAX))
}

/// A server status that says the batch itself is wrong, which no wait repairs.
fn batch_is_wrong(status: u16) -> bool {
    matches!(status, 400 | 413 | 422)
}

/// What a flush did, summed over its batches.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FlushSummary {
    /// Readings the server answered for (kept or dropped by its rule).
    pub sent: u32,
    /// Readings the server kept.
    pub stored: u32,
    /// Readings for photos the phone may not send readings for.
    pub dropped: u32,
    /// The served sentence for the dropped ones.
    pub dropped_sentence: Option<String>,
    /// Readings the server called wrong and the queue gave up on.
    pub refused: u32,
    /// The served sentence of that refusal.
    pub refusal: Option<String>,
    /// Readings still waiting.
    pub remaining: u64,
}

/// The hint queue of one device.
#[derive(Debug, Clone)]
pub struct Hints {
    store: Arc<Mutex<Store>>,
    client: ApiClient,
}

impl Hints {
    /// The queue over the store and the client.
    #[must_use]
    pub fn new(store: Arc<Mutex<Store>>, client: ApiClient) -> Self {
        Self { store, client }
    }

    fn store(&self) -> MutexGuard<'_, Store> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Queue readings; see [`enqueue`].
    ///
    /// # Errors
    ///
    /// As [`enqueue`].
    pub fn enqueue(&self, items: &[HintItem], now_ms: i64) -> Result<u32, HintError> {
        enqueue(&mut self.store(), items, now_ms)
    }

    /// How many readings wait.
    ///
    /// # Errors
    ///
    /// [`HintError::Store`].
    pub fn pending(&self) -> Result<u64, HintError> {
        Ok(pending(self.store().conn())?)
    }

    /// Send what waits, 200 at a time, oldest first, until nothing waits or a call fails. The
    /// readings of a failed call stay for the next flush.
    ///
    /// # Errors
    ///
    /// [`HintError::Client`] (offline, a 503 that outlasted the retries, a refusal that is not the
    /// batch's own, a cancel); [`HintError::Store`].
    pub async fn flush(&self, cancel: &CancelToken) -> Result<FlushSummary, HintError> {
        let mut summary = FlushSummary::default();
        loop {
            let batch = next_batch(self.store().conn(), MAX_HINTS_PER_BATCH)?;
            if batch.is_empty() {
                break;
            }
            let items: Vec<HintItem> = batch.iter().map(|queued| queued.item.clone()).collect();
            let seqs: Vec<i64> = batch.iter().map(|queued| queued.seq).collect();
            let count = u32::try_from(items.len()).unwrap_or(u32::MAX);
            match self.client.send_hints(&items, cancel).await {
                Ok(answer) => {
                    remove(self.store().conn(), &seqs)?;
                    summary.sent += count;
                    summary.stored += answer.stored;
                    summary.dropped += answer.dropped;
                    if answer.dropped_sentence.is_some() {
                        summary.dropped_sentence = answer.dropped_sentence;
                    }
                }
                Err(ClientError::Refused {
                    status, message, ..
                }) if batch_is_wrong(status) => {
                    remove(self.store().conn(), &seqs)?;
                    summary.refused += count;
                    summary.refusal = Some(message);
                }
                Err(error) => return Err(error.into()),
            }
        }
        summary.remaining = pending(self.store().conn())?;
        Ok(summary)
    }
}

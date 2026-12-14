//! The cover read of the grids (`POST {L}/phone/photos/redaction`) and what the core keeps of its
//! answers.
//!
//! The sync feed carries no boxes, so a grid asks for the photos of its visible cells. The answer
//! of a photo is kept in memory while it is *settled* (the server named every box), the photo's
//! row has not changed since, and it is younger than [`FRESH_FOR`]: a privacy setting changed on
//! the server reaches no other message, so the age bounds how long a stale answer can be drawn. A
//! pending answer is never kept, so the next ask reads it again. A photo the core does not hold,
//! an id the server left out and a call that failed are all [`Cover::whole`]: the picture stays
//! covered until a later ask says otherwise.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use super::{ApiClient, CancelToken, ClientError, Route};
use crate::wire_covers::{PhoneCover, PhoneCoverAnswer, PhoneCoverRequest};
use crate::wire_detail::{PhotoDetail, RedactBox};

/// The most photos one call names: half the server's cap, so a call is always accepted.
pub const COVER_BATCH: usize = 100;
/// How long a settled answer is drawn without asking again.
pub const FRESH_FOR: Duration = Duration::from_secs(60);
/// The most answers kept.
const MAX_KEPT: usize = 4_096;

/// What to draw over one photo's picture: the boxes, and whether they are all known yet.
#[derive(Debug, Clone, PartialEq)]
pub struct Cover {
    /// The boxes to blur or cover.
    pub boxes: Vec<RedactBox>,
    /// True while the boxes are not all known: the whole picture is covered.
    pub pending: bool,
}

impl Cover {
    /// The answer for a photo nothing is known about: the whole picture is covered.
    #[must_use]
    pub fn whole() -> Self {
        Self {
            boxes: Vec::new(),
            pending: true,
        }
    }
}

impl From<PhoneCover> for Cover {
    fn from(served: PhoneCover) -> Self {
        Self {
            boxes: served.redact,
            pending: served.redact_pending,
        }
    }
}

impl From<&PhotoDetail> for Cover {
    fn from(detail: &PhotoDetail) -> Self {
        Self {
            boxes: detail.redact.clone(),
            pending: detail.redact_pending,
        }
    }
}

#[derive(Debug)]
struct Kept {
    updated: String,
    cover: Cover,
    at: Instant,
}

/// The settled covers read lately, by photo id.
#[derive(Debug, Default)]
pub struct CoverCache {
    kept: HashMap<String, Kept>,
}

impl CoverCache {
    /// The kept answer of a photo whose row is still the one it was read for (`updated`) and that
    /// is younger than [`FRESH_FOR`] at `now`.
    #[must_use]
    pub fn fresh(&self, image_id: &str, updated: &str, now: Instant) -> Option<Cover> {
        let kept = self.kept.get(image_id)?;
        (kept.updated == updated && now.saturating_duration_since(kept.at) < FRESH_FOR)
            .then(|| kept.cover.clone())
    }

    /// Keep the answer read for a photo whose row said `updated`; a pending answer is not kept, and
    /// it drops what was kept before.
    pub fn keep(&mut self, image_id: &str, updated: &str, cover: Cover, now: Instant) {
        if cover.pending {
            self.kept.remove(image_id);
            return;
        }
        if self.kept.len() >= MAX_KEPT && !self.kept.contains_key(image_id) {
            self.kept
                .retain(|_, k| now.saturating_duration_since(k.at) < FRESH_FOR);
            if self.kept.len() >= MAX_KEPT {
                self.kept.clear();
            }
        }
        self.kept.insert(
            image_id.to_owned(),
            Kept {
                updated: updated.to_owned(),
                cover,
                at: now,
            },
        );
    }

    /// The cover a photo's detail names, which the viewer drew from. Answers whether a grid was
    /// holding another one (it must read again); the detail is kept as the newest answer.
    pub fn observe(&mut self, image_id: &str, updated: &str, cover: Cover, now: Instant) -> bool {
        let disagrees = self.kept.get(image_id).is_some_and(|k| k.cover != cover);
        self.keep(image_id, updated, cover, now);
        disagrees
    }
}

impl ApiClient {
    /// `POST .../phone/photos/redaction`: what to draw over the thumbnails of `image_ids` (at most
    /// [`crate::wire_covers::MAX_COVER_IDS`]).
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn covers(
        &self,
        image_ids: &[String],
        cancel: &CancelToken,
    ) -> Result<PhoneCoverAnswer, ClientError> {
        let request = PhoneCoverRequest {
            image_ids: image_ids.to_vec(),
        };
        self.call(Route::PhotoCovers, Some(&request), cancel).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire_detail::{RedactKind, RedactStyle};

    fn face() -> Cover {
        Cover {
            boxes: vec![RedactBox {
                kind: RedactKind::Face,
                style: RedactStyle::Blur,
                r#box: vec![0.1, 0.1, 0.3, 0.3],
            }],
            pending: false,
        }
    }

    #[test]
    fn a_settled_answer_is_kept_for_the_same_row_and_a_minute() {
        let start = Instant::now();
        let mut cache = CoverCache::default();
        cache.keep("p1", "u1", face(), start);

        assert_eq!(cache.fresh("p1", "u1", start), Some(face()));
        assert_eq!(
            cache.fresh("p1", "u1", start + Duration::from_secs(59)),
            Some(face())
        );
        assert_eq!(cache.fresh("p1", "u1", start + FRESH_FOR), None);
    }

    #[test]
    fn a_row_the_feed_changed_is_asked_again() {
        let start = Instant::now();
        let mut cache = CoverCache::default();
        cache.keep("p1", "u1", face(), start);

        assert_eq!(cache.fresh("p1", "u2", start), None);
        assert_eq!(cache.fresh("other", "u1", start), None);
    }

    #[test]
    fn a_pending_answer_is_not_kept_and_drops_the_one_before() {
        let start = Instant::now();
        let mut cache = CoverCache::default();
        cache.keep("p1", "u1", face(), start);
        cache.keep("p1", "u1", Cover::whole(), start);

        assert_eq!(cache.fresh("p1", "u1", start), None);
    }

    #[test]
    fn a_detail_that_names_other_boxes_is_a_disagreement_and_becomes_the_answer() {
        let start = Instant::now();
        let mut cache = CoverCache::default();
        cache.keep(
            "p1",
            "u1",
            Cover {
                boxes: vec![],
                pending: false,
            },
            start,
        );

        assert!(cache.observe("p1", "u1", face(), start));
        assert_eq!(cache.fresh("p1", "u1", start), Some(face()));
        assert!(!cache.observe("p1", "u1", face(), start));
    }

    #[test]
    fn a_detail_with_nothing_held_is_no_disagreement() {
        let mut cache = CoverCache::default();

        assert!(!cache.observe("p1", "u1", face(), Instant::now()));
    }

    #[test]
    fn a_pending_detail_against_a_settled_answer_is_a_disagreement_that_drops_the_answer() {
        let start = Instant::now();
        let mut cache = CoverCache::default();
        cache.keep("p1", "u1", face(), start);

        assert!(cache.observe("p1", "u1", Cover::whole(), start));
        assert_eq!(cache.fresh("p1", "u1", start), None);
    }

    #[test]
    fn the_cache_never_holds_more_than_its_bound() {
        let start = Instant::now();
        let mut cache = CoverCache::default();
        for n in 0..=MAX_KEPT {
            cache.keep(&format!("p{n}"), "u", face(), start);
        }

        assert!(cache.kept.len() <= MAX_KEPT);
        assert_eq!(
            cache.fresh(&format!("p{MAX_KEPT}"), "u", start),
            Some(face())
        );
    }
}

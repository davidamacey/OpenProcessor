//! The upload route's side of the receiver ([`op_ingest::upload::PartSink`]): it hashes each
//! landed photo, holds it with its admission permit until the request is complete, tells Python
//! once (`INTERFACE.md` section 4.2) and removes the request's landing files whatever the outcome.
//!
//! The map holds only requests in flight in this process, one entry per `upload_id`, and is
//! bounded by the admission permits the entries carry. It is not the truth about anything: a
//! process that dies loses it, and the files it named are left for the reconcile tick.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use op_ingest::admission::WorkPermit;
use op_ingest::upload::{PartSink, ReceivedPart, SinkBatch, SinkError, UploadEnd};
use op_media::imohash::hash_file;
use op_storage::landing::{LandedPhoto, Landing};
use uuid::Uuid;

use super::PyCall;
use super::wire::{UploadedPhoto, UploadedRequest};
use crate::metrics::Metrics;

/// How many ended request ids are remembered. A photo that is still being hashed when its request
/// is aborted must be dropped instead of held for ever, and an abort that follows a failed
/// `finish` must not be counted a second time.
const REMEMBERED_ENDS: usize = 1024;

/// A photo taken from the receiver and not yet told to Python.
struct Staged {
    photo: UploadedPhoto,
    landed: LandedPhoto,
    _permit: WorkPermit,
}

#[derive(Default)]
struct Held {
    open: HashMap<Uuid, Vec<Staged>>,
    ended: VecDeque<Uuid>,
}

impl Held {
    /// Take the entry of `upload_id` and remember that its request ended. `None` when the
    /// request had already ended.
    fn end(&mut self, upload_id: Uuid) -> Option<Vec<Staged>> {
        if self.ended.contains(&upload_id) {
            return None;
        }
        if self.ended.len() == REMEMBERED_ENDS {
            self.ended.pop_front();
        }
        self.ended.push_back(upload_id);
        Some(self.open.remove(&upload_id).unwrap_or_default())
    }
}

/// The sink of the upload route.
pub struct UploadSink {
    landing: Landing,
    py: PyCall,
    metrics: Arc<Metrics>,
    held: Mutex<Held>,
}

impl UploadSink {
    /// A sink that tells Python through `py`, removes files through `landing` and counts into
    /// `metrics`.
    #[must_use]
    pub fn new(landing: Landing, py: PyCall, metrics: Arc<Metrics>) -> Self {
        Self {
            landing,
            py,
            metrics,
            held: Mutex::new(Held::default()),
        }
    }

    fn held(&self) -> Result<MutexGuard<'_, Held>, SinkError> {
        self.held
            .lock()
            .map_err(|_| SinkError::Failed("the upload sink's state is poisoned".to_owned()))
    }

    async fn remove_files(&self, staged: Vec<Staged>) {
        for item in staged {
            if let Err(e) = self.landing.remove(&item.landed).await {
                tracing::warn!(error = %e, "a landing file of an upload was not removed");
            }
        }
    }
}

impl PartSink for UploadSink {
    async fn accept(&self, part: ReceivedPart) -> Result<(), SinkError> {
        let imohash = hash_file(&part.photo.path)
            .await
            .map_err(|e| SinkError::Failed(format!("hashing {}: {e}", part.photo.key.as_str())))?
            .to_hex();
        let upload_id = part.upload_id;
        let staged = Staged {
            photo: UploadedPhoto {
                index: part.index,
                key: part.photo.key.as_str().to_owned(),
                identifier: part.identifier,
                extension: part.extension,
                size: part.photo.size,
                imohash,
                sha256: part.photo.sha256.to_string(),
                stages: None,
                video: None,
            },
            landed: part.photo,
            _permit: part.permit,
        };
        let late = {
            let mut held = self.held()?;
            if held.ended.contains(&upload_id) {
                Some(staged)
            } else {
                held.open.entry(upload_id).or_default().push(staged);
                None
            }
        };
        if let Some(staged) = late {
            self.remove_files(vec![staged]).await;
        }
        Ok(())
    }

    async fn finish(&self, end: UploadEnd) -> Result<SinkBatch, SinkError> {
        let taken = self.held()?.end(end.upload_id);
        let Some(mut staged) = taken.filter(|held| !held.is_empty()) else {
            self.metrics.upload_finished("failed");
            return Err(SinkError::Failed(format!(
                "no photo is held for upload {}",
                end.upload_id
            )));
        };
        staged.sort_by_key(|s| s.photo.index);
        let mut stages_by_file = end.stages_by_file;
        for held in &mut staged {
            let choice = stages_by_file.remove(&held.photo.index).unwrap_or_default();
            held.photo.stages = choice.stages;
            held.photo.video = choice.video;
        }
        let request = UploadedRequest {
            project_key: end.project.0,
            source: end.source,
            run_id: end.run_id,
            stages: end.stages,
            options: end.options,
            photos: staged.iter().map(|s| s.photo.clone()).collect(),
        };
        let started = Instant::now();
        let outcome = self.py.uploaded(&request, &end.grant.forward).await;
        self.metrics.observe_uploaded_call(started.elapsed());
        self.metrics.upload_finished(match &outcome {
            Ok(_) => "ok",
            Err(SinkError::Unavailable { .. }) => "unavailable",
            Err(SinkError::Refused { .. }) => "refused",
            Err(SinkError::Failed(_)) => "failed",
        });
        self.remove_files(staged).await;
        outcome
    }

    async fn abort(&self, upload_id: Uuid) {
        let ended = match self.held() {
            Ok(mut held) => held.end(upload_id),
            Err(e) => {
                tracing::error!(error = ?e, "an aborted upload could not be released");
                None
            }
        };
        if let Some(staged) = ended {
            self.metrics.upload_finished("aborted");
            self.remove_files(staged).await;
        }
    }
}

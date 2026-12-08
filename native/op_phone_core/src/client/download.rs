//! The download of a stored original or a Live Photo member to a file, with resume
//! (`GET {L}/phone/photos/{image_id}/original` and `/members/{role}`).
//!
//! The phone routes answer one `Range` (RFC 9110 sections 14.2 and 15.3.7: `206` with a
//! `Content-Range`, `416` for a range the file does not have), so a download that was cut, or
//! cancelled, continues from the bytes already written. Opening is retried like the feed's; the
//! body has no total limit, only the connect and idle timeouts of the transport.

use std::path::Path;
use std::sync::Arc;

use tokio::io::AsyncWriteExt;

use super::{ApiClient, ByteStream, CancelToken, ClientError, Request, Route, rejected};
use crate::cache::Variant;
use crate::engine::MAX_CUTS;

/// The listener is told at most once per this many bytes, and at the end.
pub const PROGRESS_STEP: u64 = 1 << 20;

/// Told how far a download is: bytes written so far and the total when the server said it.
pub type Progress = Arc<dyn Fn(u64, Option<u64>) + Send + Sync>;

/// Which stored file of a photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaPart {
    /// The original file.
    Original,
    /// The motion clip of a Live Photo.
    Motion,
    /// The edited copy.
    Edited,
}

impl MediaPart {
    /// The cache entry this part is kept as.
    #[must_use]
    pub fn variant(self) -> Variant {
        match self {
            Self::Original => Variant::Original,
            Self::Motion => Variant::Motion,
            Self::Edited => Variant::Edited,
        }
    }

    /// The route of this part of `image_id`.
    #[must_use]
    pub fn route(self, image_id: &str) -> Route<'_> {
        self.variant().route(image_id)
    }
}

/// A finished download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fetched {
    /// The bytes in the file.
    pub size: u64,
    /// The `Content-Type` the server gave.
    pub content_type: Option<String>,
}

/// What a `Content-Range: bytes <start>-<end>/<total>` says.
struct Span {
    start: u64,
    /// The size of the whole file; `None` for `*`.
    total: Option<u64>,
    end: u64,
}

fn parse_content_range(text: Option<&str>) -> Option<Span> {
    let rest = text?.trim().strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    Some(Span {
        start: start.trim().parse().ok()?,
        end: end.trim().parse().ok()?,
        total: match total.trim() {
            "*" => None,
            text => Some(text.parse().ok()?),
        },
    })
}

fn protocol(message: impl Into<String>) -> ClientError {
    ClientError::Protocol(message.into())
}

async fn length_of(path: &Path) -> u64 {
    tokio::fs::metadata(path).await.map_or(0, |m| m.len())
}

async fn remove(path: &Path) {
    // A part file that cannot be removed is overwritten by the next call (a 200 truncates it).
    let _ = tokio::fs::remove_file(path).await;
}

/// How an opened answer is to be read.
struct Plan {
    /// Bytes of the file already in `part` and kept.
    keep: u64,
    /// The size the finished file must have, when the server said it.
    expected: Option<u64>,
}

impl ApiClient {
    /// Download `route` into `part`, continuing a half file left there. The finished size must equal
    /// the `Content-Length` or the `Content-Range` total; otherwise the part file is removed.
    ///
    /// A cancel keeps the part file for the next call.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; a body cut more than `MAX_CUTS` times is [`ClientError::Offline`].
    pub async fn download(
        &self,
        route: Route<'_>,
        part: &Path,
        progress: Option<&Progress>,
        cancel: &CancelToken,
    ) -> Result<Fetched, ClientError> {
        let (mut cuts, mut restarted) = (0, false);
        loop {
            let have = length_of(part).await;
            let request = Request {
                route,
                body: None,
                range_from: (have > 0).then_some(have),
            };
            let (status, stream) = self.open_raw(&request, cancel).await?;
            let plan = match status {
                200 => Plan {
                    keep: 0,
                    expected: stream.content_length(),
                },
                206 => {
                    let span = parse_content_range(stream.header("content-range").as_deref())
                        .filter(|span| span.start == have && span.end >= span.start);
                    let Some(span) = span else {
                        remove(part).await;
                        return Err(protocol("the server answered another range than asked"));
                    };
                    Plan {
                        keep: have,
                        expected: span.total.or(Some(span.end + 1)),
                    }
                }
                416 if !restarted => {
                    // The half file is longer than the file now: start again, once.
                    remove(part).await;
                    restarted = true;
                    continue;
                }
                _ => return Err(rejected(status, stream).await),
            };
            let content_type = stream.header("content-type");
            match self
                .write_body(stream, part, &plan, progress, cancel)
                .await?
            {
                Body::Complete(size) => return Ok(Fetched { size, content_type }),
                Body::Cut => {
                    cuts += 1;
                    if cuts > MAX_CUTS {
                        return Err(ClientError::Offline("the download keeps being cut".into()));
                    }
                    cancel
                        .run(tokio::time::sleep(self.retry().wait(cuts, None)))
                        .await?;
                }
            }
        }
    }

    /// Write the body after `plan.keep` bytes of `part`.
    async fn write_body(
        &self,
        mut stream: ByteStream,
        part: &Path,
        plan: &Plan,
        progress: Option<&Progress>,
        cancel: &CancelToken,
    ) -> Result<Body, ClientError> {
        let mut file = if plan.keep == 0 {
            tokio::fs::File::create(part).await
        } else {
            tokio::fs::OpenOptions::new().append(true).open(part).await
        }
        .map_err(|e| protocol(format!("the download file cannot be written: {e}")))?;
        let (mut written, mut told) = (plan.keep, plan.keep);
        let mut reported: Option<u64> = None;
        let outcome = loop {
            let chunk = match cancel.run(stream.next_chunk()).await {
                Ok(chunk) => chunk,
                Err(cancelled) => {
                    let _ = file.flush().await;
                    return Err(cancelled.into());
                }
            };
            let chunk = match chunk {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break Body::Complete(written),
                // The connection broke or went silent: what is written is kept and resumed.
                Err(_) => break Body::Cut,
            };
            file.write_all(&chunk)
                .await
                .map_err(|e| protocol(format!("the download file cannot be written: {e}")))?;
            written += chunk.len() as u64;
            if let Some(progress) = progress
                && written - told >= PROGRESS_STEP
            {
                told = written;
                reported = Some(written);
                progress(written, plan.expected);
            }
        };
        file.flush()
            .await
            .map_err(|e| protocol(format!("the download file cannot be written: {e}")))?;
        drop(file);
        if let Body::Complete(size) = outcome {
            if plan.expected.is_some_and(|expected| expected != size) {
                remove(part).await;
                return Err(protocol(format!(
                    "the download is {size} bytes, the server said {}",
                    plan.expected.unwrap_or_default()
                )));
            }
            if let Some(progress) = progress
                && reported != Some(size)
            {
                progress(size, Some(size));
            }
        }
        Ok(outcome)
    }
}

/// How a body ended.
enum Body {
    /// The body ended cleanly; the file holds this many bytes.
    Complete(u64),
    /// The connection broke or went silent.
    Cut,
}

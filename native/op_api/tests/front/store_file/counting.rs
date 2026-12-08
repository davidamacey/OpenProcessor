//! A bucket for the `store_file` tests: an in-memory store that counts what it is asked and the
//! bytes it hands out, cuts its streams into chunks, can hold a stream after its first chunk until
//! the test lets it go, and can fail every call.
//!
//! `ObjectStore` is declared with `#[async_trait]`, so its async methods are written the way the
//! macro expands them (a boxed future), which keeps the crate off this test's dependencies.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use axum::body::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, Result,
};
use tokio::sync::Semaphore;

type Boxed<'c, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'c>>;

/// What the test can do to the bucket and learn from it.
pub struct Probe {
    /// Requests for a body (a `get`, not a `head`).
    pub gets: AtomicUsize,
    /// Requests for a size only.
    pub heads: AtomicUsize,
    /// Requests for a body that carried `If-None-Match`.
    pub conditional: AtomicUsize,
    /// Bytes handed out in streams.
    pub returned: AtomicU64,
    /// Every call fails with a store error while this is set.
    pub fail: AtomicBool,
    /// Size of the chunks a stream is cut into (0: one chunk).
    pub chunk: AtomicUsize,
    /// While set, a stream waits for a permit of `gate` before each chunk after its first.
    pub hold_after_first: AtomicBool,
    /// One permit lets one held chunk go on.
    pub gate: Semaphore,
}

/// The bucket: the store the front reads and the probe the test keeps.
pub struct Bucket {
    /// Holds the objects; put them with `ObjectStoreExt::put`.
    pub inner: Arc<InMemory>,
    /// What the test controls and observes.
    pub probe: Arc<Probe>,
}

impl Bucket {
    /// An empty bucket.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(InMemory::new()),
            probe: Arc::new(Probe {
                gets: AtomicUsize::new(0),
                heads: AtomicUsize::new(0),
                conditional: AtomicUsize::new(0),
                returned: AtomicU64::new(0),
                fail: AtomicBool::new(false),
                chunk: AtomicUsize::new(0),
                hold_after_first: AtomicBool::new(false),
                gate: Semaphore::new(0),
            }),
        }
    }

    /// The store to hand to the front.
    pub fn store(&self) -> Arc<dyn ObjectStore> {
        Arc::new(Counting {
            inner: Arc::clone(&self.inner),
            probe: Arc::clone(&self.probe),
        })
    }
}

#[derive(Debug)]
struct Counting {
    inner: Arc<InMemory>,
    probe: Arc<Probe>,
}

impl fmt::Debug for Probe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Probe")
    }
}

impl fmt::Display for Counting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Counting")
    }
}

impl Counting {
    async fn get(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        if self.probe.fail.load(Ordering::SeqCst) {
            return Err(object_store::Error::Generic {
                store: "Counting",
                source: "the bucket is down".into(),
            });
        }
        if options.head {
            self.probe.heads.fetch_add(1, Ordering::SeqCst);
            return self.inner.get_opts(location, options).await;
        }
        self.probe.gets.fetch_add(1, Ordering::SeqCst);
        if options.if_none_match.is_some() {
            self.probe.conditional.fetch_add(1, Ordering::SeqCst);
        }
        let mut result = self.inner.get_opts(location, options).await?;
        if let GetResultPayload::Stream(inner) = result.payload {
            result.payload = GetResultPayload::Stream(self.chunked(inner));
        }
        Ok(result)
    }

    fn chunked(
        &self,
        inner: BoxStream<'static, Result<Bytes>>,
    ) -> BoxStream<'static, Result<Bytes>> {
        let probe = Arc::clone(&self.probe);
        stream::once(async move {
            let mut whole = Vec::new();
            let mut inner = inner;
            while let Some(piece) = inner.next().await {
                match piece {
                    Ok(piece) => whole.extend_from_slice(&piece),
                    Err(e) => return stream::once(async { Err(e) }).boxed(),
                }
            }
            let whole = Bytes::from(whole);
            let size = match probe.chunk.load(Ordering::SeqCst) {
                0 => whole.len().max(1),
                size => size,
            };
            let pieces: Vec<Bytes> = (0..whole.len())
                .step_by(size)
                .map(|at| whole.slice(at..(at + size).min(whole.len())))
                .collect();
            stream::unfold(
                (pieces.into_iter().enumerate(), probe),
                |(mut it, probe)| async move {
                    let (index, piece) = it.next()?;
                    if index > 0 && probe.hold_after_first.load(Ordering::SeqCst) {
                        probe.gate.acquire().await.ok()?.forget();
                    }
                    probe
                        .returned
                        .fetch_add(piece.len() as u64, Ordering::SeqCst);
                    Some((Ok(piece), (it, probe)))
                },
            )
            .boxed()
        })
        .flatten()
        .boxed()
    }
}

impl ObjectStore for Counting {
    fn put_opts<'a, 'b, 'c>(
        &'a self,
        location: &'b Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Boxed<'c, PutResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        self.inner.put_opts(location, payload, opts)
    }

    fn put_multipart_opts<'a, 'b, 'c>(
        &'a self,
        location: &'b Path,
        opts: PutMultipartOptions,
    ) -> Boxed<'c, Box<dyn MultipartUpload>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        self.inner.put_multipart_opts(location, opts)
    }

    fn get_opts<'a, 'b, 'c>(
        &'a self,
        location: &'b Path,
        options: GetOptions,
    ) -> Boxed<'c, GetResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        Box::pin(self.get(location, options))
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_delimiter<'a, 'b, 'c>(&'a self, prefix: Option<&'b Path>) -> Boxed<'c, ListResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        self.inner.list_with_delimiter(prefix)
    }

    fn copy_opts<'a, 'b, 'c, 'd>(
        &'a self,
        from: &'b Path,
        to: &'c Path,
        options: CopyOptions,
    ) -> Boxed<'d, ()>
    where
        'a: 'd,
        'b: 'd,
        'c: 'd,
        Self: 'd,
    {
        self.inner.copy_opts(from, to, options)
    }
}

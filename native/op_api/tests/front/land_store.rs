//! A bucket for the `land` tests: an in-memory store that can refuse a path, hold a download until
//! the test lets it go, and tell what it was asked.
//!
//! `ObjectStore` is declared with `#[async_trait]`, so its async methods are written here the way
//! the macro expands them (a boxed future), which keeps the crate off this test's dependencies.

use std::collections::HashSet;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures_util::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result,
};
use tokio::sync::Semaphore;

type Boxed<'c, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'c>>;

/// What the test can do to the bucket and learn from it.
pub struct Probe {
    /// Paths whose every request answers "access denied".
    pub denied: Mutex<HashSet<String>>,
    /// Paths whose body download waits for a permit of `gate`.
    pub held: Mutex<HashSet<String>>,
    /// One permit lets one held download go on.
    pub gate: Semaphore,
    /// A permit is added each time a held download has begun.
    pub entered: Semaphore,
    /// Body downloads begun, of any path.
    pub bodies: AtomicUsize,
    /// Held downloads in work now.
    pub live: AtomicUsize,
    /// The most held downloads in work at once.
    pub peak: AtomicUsize,
    /// The version asked for by each request that carried one.
    pub versions: Mutex<Vec<String>>,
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
                denied: Mutex::default(),
                held: Mutex::default(),
                gate: Semaphore::new(0),
                entered: Semaphore::new(0),
                bodies: AtomicUsize::new(0),
                live: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
                versions: Mutex::default(),
            }),
        }
    }

    /// The store to hand to the front.
    pub fn store(&self) -> Arc<dyn ObjectStore> {
        Arc::new(Watched {
            inner: Arc::clone(&self.inner),
            probe: Arc::clone(&self.probe),
        })
    }
}

#[derive(Debug)]
struct Watched {
    inner: Arc<InMemory>,
    probe: Arc<Probe>,
}

impl fmt::Debug for Probe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Probe")
    }
}

impl fmt::Display for Watched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Watched")
    }
}

impl Watched {
    fn listed(set: &Mutex<HashSet<String>>, location: &Path) -> bool {
        set.lock().unwrap().contains(location.as_ref())
    }

    async fn get(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        if Self::listed(&self.probe.denied, location) {
            return Err(object_store::Error::PermissionDenied {
                path: location.to_string(),
                source: "AccessDenied".into(),
            });
        }
        if let Some(version) = &options.version {
            self.probe.versions.lock().unwrap().push(version.clone());
        }
        if options.head {
            return self.inner.get_opts(location, options).await;
        }
        self.probe.bodies.fetch_add(1, Ordering::SeqCst);
        if !Self::listed(&self.probe.held, location) {
            return self.inner.get_opts(location, options).await;
        }
        let now = self.probe.live.fetch_add(1, Ordering::SeqCst) + 1;
        self.probe.peak.fetch_max(now, Ordering::SeqCst);
        self.probe.entered.add_permits(1);
        self.probe.gate.acquire().await.unwrap().forget();
        let result = self.inner.get_opts(location, options).await;
        self.probe.live.fetch_sub(1, Ordering::SeqCst);
        result
    }
}

impl ObjectStore for Watched {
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

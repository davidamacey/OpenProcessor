//! CUDA graphs per shape: capture a forward pass once for a batch shape, replay it after.
//!
//! A graph removes the per-launch cost of a model of many small kernels (CUDA C++ Programming
//! Guide, "CUDA Graphs"). It holds raw device addresses, so the buffers it touches must stay
//! where they were captured: [`CapturedGraph`] owns them for the graph's whole life, and its
//! `Drop` waits for a queued replay before the buffers go. Capture needs exclusive use of the
//! card's stream, which the borrow of `&mut Gpu` proves.
//!
//! [`GraphCache`] keeps one graph per shape key, bounded, so a stream of odd shapes cannot grow
//! device memory without limit.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::fmt;
use std::sync::Arc;

use cudakit::Gpu;
use cudakit::cudarc::driver::CudaStream;

use crate::gated;

/// Why a graph could not be stored.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GraphError<E: std::error::Error + 'static> {
    /// The cache already holds its limit of graphs.
    #[error("the graph cache holds its limit of {limit} graphs")]
    Full {
        /// The limit.
        limit: usize,
    },
    /// The capture closure failed.
    #[error("capturing the graph: {0}")]
    Capture(#[source] E),
}

/// At most `limit` graphs, one per shape key.
pub struct GraphCache<K: Ord, G> {
    limit: usize,
    graphs: BTreeMap<K, G>,
}

impl<K: Ord, G> fmt::Debug for GraphCache<K, G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GraphCache")
            .field("limit", &self.limit)
            .field("graphs", &self.graphs.len())
            .finish()
    }
}

impl<K: Ord, G> GraphCache<K, G> {
    /// An empty cache for at most `limit` graphs (at least one).
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            graphs: BTreeMap::new(),
        }
    }

    /// The graph of `key`, if one was captured.
    #[must_use]
    pub fn get(&self, key: &K) -> Option<&G> {
        self.graphs.get(key)
    }

    /// Graphs held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.graphs.len()
    }

    /// Whether no graph is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }

    /// The graph of `key`, captured by `capture` the first time the key is asked for.
    ///
    /// # Errors
    ///
    /// [`GraphError::Full`] for a new key when the cache is at its limit (nothing is evicted: a
    /// graph in use must keep its buffers); [`GraphError::Capture`] with the closure's error.
    pub fn get_or_capture<E: std::error::Error + 'static>(
        &mut self,
        key: K,
        capture: impl FnOnce() -> Result<G, E>,
    ) -> Result<&G, GraphError<E>> {
        let full = self.graphs.len() >= self.limit;
        match self.graphs.entry(key) {
            Entry::Occupied(held) => Ok(held.into_mut()),
            Entry::Vacant(slot) => {
                if full {
                    return Err(GraphError::Full { limit: self.limit });
                }
                Ok(slot.insert(capture().map_err(GraphError::Capture)?))
            }
        }
    }
}

/// A captured forward pass and the buffers it was captured on.
pub struct CapturedGraph<B> {
    // Field order is drop order: the graph goes before its buffers.
    graph: cudakit::Graph,
    stream: Arc<CudaStream>,
    buffers: B,
}

impl<B> fmt::Debug for CapturedGraph<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CapturedGraph").finish_non_exhaustive()
    }
}

impl<B> CapturedGraph<B> {
    /// Capture what `enqueue` queues on `gpu`'s stream, running on `buffers`.
    ///
    /// `enqueue` must use `buffers` and nothing else the graph would outlive; the graph owns them
    /// from here on, so their device addresses cannot change while it exists. Plans and shapes it
    /// needs (cuBLASLt products) must exist already: preparing one during a capture fails.
    ///
    /// # Errors
    ///
    /// `enqueue`'s error, or cudakit's, including an empty capture.
    #[expect(
        unsafe_code,
        reason = "stream capture is cudakit's unsafe call; the buffer contract is kept by ownership"
    )]
    pub fn capture<E: From<cudakit::Error>>(
        gpu: &mut Gpu,
        mut buffers: B,
        enqueue: impl FnOnce(&mut B) -> Result<(), E>,
    ) -> Result<Self, E> {
        // SAFETY: cudakit's contract is (1) buffers stay allocated at their captured addresses for
        // every launch, (2) no other thread uses the stream during the capture, (3) a queued
        // replay finishes before the buffers go. (1) holds because `buffers` moves into the
        // returned value, which hands out no way to replace a buffer; moving the owning struct
        // does not move device memory. (2) holds because `&mut Gpu` is exclusive. (3) is the
        // `Drop` below, which waits on the stream.
        let graph = unsafe { gated::capture_nonempty(gpu, || enqueue(&mut buffers)) }?;
        Ok(Self {
            graph,
            stream: Arc::clone(gpu.stream()),
            buffers,
        })
    }

    /// Queue one replay on the stream the graph was captured from.
    ///
    /// # Errors
    ///
    /// The driver's error.
    pub fn launch(&self) -> Result<(), cudakit::Error> {
        self.graph.launch()
    }

    /// The captured buffers, to read results from.
    #[must_use]
    pub fn buffers(&self) -> &B {
        &self.buffers
    }

    /// The captured buffers, to refill the inputs in place.
    pub fn buffers_mut(&mut self) -> &mut B {
        &mut self.buffers
    }
}

impl<B> Drop for CapturedGraph<B> {
    fn drop(&mut self) {
        // A queued replay would write the buffers freed next.
        if let Err(e) = self.stream.synchronize() {
            tracing::error!(error = %e, "waiting for a graph's last replay failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, thiserror::Error)]
    #[error("capture failed")]
    struct Boom;

    #[test]
    fn a_shape_is_captured_once_and_replayed_after() {
        let mut cache = GraphCache::new(4);
        let mut captures = 0;
        for _ in 0..3 {
            let graph = cache
                .get_or_capture(8u32, || -> Result<u32, Boom> {
                    captures += 1;
                    Ok(80)
                })
                .unwrap();
            assert_eq!(*graph, 80);
        }
        assert_eq!((captures, cache.len()), (1, 1));
        assert_eq!(cache.get(&8), Some(&80));
        assert_eq!(cache.get(&9), None);
    }

    #[test]
    fn each_shape_has_its_own_graph_up_to_the_limit() {
        let mut cache = GraphCache::new(2);
        for shape in [1u32, 2] {
            cache
                .get_or_capture(shape, || Ok::<_, Boom>(shape * 10))
                .unwrap();
        }
        let err = cache.get_or_capture(3, || Ok::<_, Boom>(30)).unwrap_err();
        assert!(matches!(err, GraphError::Full { limit: 2 }));
        // A shape already held is still served at the limit.
        assert_eq!(*cache.get_or_capture(1, || Ok::<_, Boom>(0)).unwrap(), 10);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn a_failed_capture_stores_nothing_and_can_be_retried() {
        let mut cache = GraphCache::<u32, u32>::new(2);
        assert!(matches!(
            cache.get_or_capture(1, || Err::<u32, _>(Boom)),
            Err(GraphError::Capture(Boom))
        ));
        assert!(cache.is_empty());
        assert_eq!(*cache.get_or_capture(1, || Ok::<_, Boom>(5)).unwrap(), 5);
    }

    #[test]
    fn a_limit_of_zero_still_holds_one_graph() {
        let mut cache = GraphCache::new(0);
        assert!(cache.get_or_capture(1u32, || Ok::<_, Boom>(1)).is_ok());
    }
}

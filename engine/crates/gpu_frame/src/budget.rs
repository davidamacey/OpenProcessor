//! Byte accounting and admission: the device cap, the byte counts, and the fair admission
//! by count and bytes (plan 17 sections 2.2 and 2.3).
//!
//! * [`DeviceCap`] is the hard cap on every device allocation the engine makes except the region
//!   and nvJPEG's lane buffers (`OP_FRAME_ENGINE_POOL_MIB`): frames, weight sets, scratch. A
//!   charge past it fails at once as an out-of-memory error; nothing waits on it.
//! * [`ByteCount`] counts what is reported, not capped: nvJPEG's device buffers and its pinned
//!   host buffers, each in its own count. nvJPEG's device buffers only grow (a lane keeps the
//!   largest it needed), so their total is bounded by lanes x the largest photo the route admits;
//!   charged to the cap they would fill it for good once enough lanes saw a large photo and refuse
//!   later photos that fit (`gpu_memory`), which the Python engine, whose lanes allocate outside
//!   its pool limit, never does. Their peak sizes the lane count per card (plan 17 N2). The pinned
//!   bound is structural too: each lane holds one pinned buffer per
//!   backend state, and nvJPEG grows a buffer only to what one photo's host phase needs (its
//!   encoded bytes for `GPU_HYBRID`; its entropy-decoded coefficients for `HYBRID`, which nvJPEG
//!   does not size in its documentation). So the total stays under lanes x 2 x the largest photo
//!   the route admits (`OP_FRAME_ENGINE_MAX_MEGAPIXELS`, `OP_FRAME_ENGINE_MAX_MESSAGE_MIB`), and
//!   the peak is measured, not assumed ([`ByteCount::peak`], reported by the GPU self-test).
//! * [`Admission`] gives out permits by count and by bytes (in KiB, so a 32-bit permit count
//!   covers 4 TiB), first come first served, each wait bounded by a deadline. It is tokio's
//!   semaphore, which is fair also across `acquire_many`: a large request at the head of the
//!   queue holds back later small ones, so a large photo is never starved
//!   (<https://docs.rs/tokio/1.54.1/tokio/sync/struct.Semaphore.html>). A granted permit can fall
//!   to fewer bytes ([`Permit::shrink_to`]); what it gives back goes to that same queue.

use std::any::Any;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};
use tokio::time::Instant;

/// The hard cap on device bytes; [`DeviceCap::reserve`] fails past it.
#[derive(Debug)]
pub struct DeviceCap {
    limit: usize,
    in_use: AtomicUsize,
    peak: AtomicUsize,
    /// What grants the limit, held for the cap's life: the engine's one ledger leases the limit
    /// and the lease returns when the cap is dropped (see [`DeviceCap::backed`]).
    #[expect(dead_code, reason = "held only so its drop returns the lease")]
    backing: Option<Arc<dyn Any + Send + Sync>>,
}

/// A charge refused by the cap: the allocation answers out-of-memory (`gpu_memory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapExceeded {
    /// Bytes the refused charge asked for.
    pub need: usize,
    /// Bytes already counted against the cap when it was refused.
    pub in_use: usize,
    /// The cap in bytes.
    pub limit: usize,
}

impl fmt::Display for CapExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} device bytes asked with {} of {} in use (the frame cap, OP_FRAME_ENGINE_POOL_MIB)",
            self.need, self.in_use, self.limit
        )
    }
}

impl std::error::Error for CapExceeded {}

impl DeviceCap {
    /// A cap of `limit` bytes with nothing counted, shared by every holder of the returned `Arc`.
    pub fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            in_use: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            backing: None,
        })
    }

    /// A cap of `limit` bytes whose limit `backing` was granted: the lease of the engine's one
    /// VRAM ledger. The cap keeps `backing` alive until the last holder of the returned `Arc` drops,
    /// so the ledger counts the frame pool's bytes exactly as long as the pool can charge them.
    pub fn backed(limit: usize, backing: Arc<dyn Any + Send + Sync>) -> Arc<Self> {
        Arc::new(Self {
            limit,
            in_use: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            backing: Some(backing),
        })
    }

    /// Count `bytes` against the cap, or refuse them without counting.
    ///
    /// # Errors
    ///
    /// [`CapExceeded`] when `bytes` more would pass the cap (or overflow `usize`).
    pub fn reserve(&self, bytes: usize) -> Result<(), CapExceeded> {
        let mut current = self.in_use.load(Ordering::Relaxed);
        loop {
            let next = match current.checked_add(bytes) {
                Some(n) if n <= self.limit => n,
                _ => {
                    return Err(CapExceeded {
                        need: bytes,
                        in_use: current,
                        limit: self.limit,
                    });
                }
            };
            match self.in_use.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.peak.fetch_max(next, Ordering::Relaxed);
                    return Ok(());
                }
                Err(seen) => current = seen,
            }
        }
    }

    /// Give back bytes counted by [`DeviceCap::reserve`].
    pub fn release(&self, bytes: usize) {
        self.in_use.fetch_sub(bytes, Ordering::AcqRel);
    }

    /// [`DeviceCap::reserve`] as a value that releases on drop.
    ///
    /// # Errors
    ///
    /// [`CapExceeded`] when `bytes` more would pass the cap; nothing is counted then.
    pub fn charge(self: &Arc<Self>, bytes: usize) -> Result<Charge, CapExceeded> {
        self.reserve(bytes)?;
        Ok(Charge {
            cap: self.clone(),
            bytes,
        })
    }

    /// The cap in bytes.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Bytes counted against the cap now.
    pub fn in_use(&self) -> usize {
        self.in_use.load(Ordering::Acquire)
    }

    /// The highest `in_use` value reached since creation, in bytes.
    pub fn peak(&self) -> usize {
        self.peak.load(Ordering::Acquire)
    }
}

/// Bytes counted against a [`DeviceCap`] until dropped.
#[derive(Debug)]
pub struct Charge {
    cap: Arc<DeviceCap>,
    bytes: usize,
}

impl Charge {
    /// The bytes this charge holds against the cap.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.cap.release(self.bytes);
    }
}

/// Bytes in use and their peak, counted and reported but not capped (see the module
/// documentation for the bound of each count).
#[derive(Debug, Default)]
pub struct ByteCount {
    in_use: AtomicUsize,
    peak: AtomicUsize,
}

impl ByteCount {
    /// Count `bytes` as in use, and raise the peak when needed.
    pub fn add(&self, bytes: usize) {
        let now = self.in_use.fetch_add(bytes, Ordering::AcqRel) + bytes;
        self.peak.fetch_max(now, Ordering::Relaxed);
    }

    /// Stop counting `bytes` that were counted with [`ByteCount::add`].
    pub fn sub(&self, bytes: usize) {
        self.in_use.fetch_sub(bytes, Ordering::AcqRel);
    }

    /// Bytes counted now.
    pub fn in_use(&self) -> usize {
        self.in_use.load(Ordering::Acquire)
    }

    /// The highest `in_use` value reached since creation, in bytes.
    pub fn peak(&self) -> usize {
        self.peak.load(Ordering::Acquire)
    }
}

/// Which bound refused an admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverloadCause {
    /// The count bound (photos in flight, or photos in work).
    Count,
    /// The byte budget.
    Bytes,
}

/// Why no permit was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmitError {
    /// The bound was not free by the deadline: a retryable overload (`RESOURCE_EXHAUSTED`).
    Overload(OverloadCause),
    /// The request is larger than the whole bound and can never fit (`over_budget`).
    NeverFits(OverloadCause),
}

impl fmt::Display for AdmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overload(c) => write!(f, "overload: {c:?} not free by the deadline"),
            Self::NeverFits(c) => write!(f, "larger than the whole {c:?} bound"),
        }
    }
}

impl std::error::Error for AdmitError {}

/// Admission by count and by bytes, fair, with bounded waits.
#[derive(Debug)]
pub struct Admission {
    count: Arc<Semaphore>,
    kib: Arc<Semaphore>,
    max_count: u32,
    total_kib: u32,
    /// What granted permits hold. The semaphores' free counts are not used for this: tokio hands
    /// permits to the waiter at the head of the queue as they free up, before its request is
    /// whole, so they read lower than what was granted.
    held: Arc<Held>,
}

#[derive(Debug, Default)]
struct Held {
    count: AtomicU64,
    kib: AtomicU64,
}

/// Count and bytes held until dropped.
#[derive(Debug)]
pub struct Permit {
    _count: Option<OwnedSemaphorePermit>,
    kib: Option<OwnedSemaphorePermit>,
    bytes: u64,
    units: (u32, u32),
    held: Arc<Held>,
}

impl Permit {
    /// The bytes this permit holds (as asked, before rounding to KiB).
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Falls to `bytes` (as whole KiB, rounded up) and gives the difference back at once, first to
    /// the request at the head of the queue. The count units stay held. A size that frees no whole
    /// KiB changes nothing, so a permit never grows.
    pub fn shrink_to(&mut self, bytes: u64) {
        let freed = kib_of(bytes)
            .and_then(|kib| self.units.1.checked_sub(kib))
            .unwrap_or(0);
        if freed == 0 {
            return;
        }
        let Some(part) = self.kib.as_mut().and_then(|p| p.split(freed as usize)) else {
            return;
        };
        self.bytes = bytes;
        self.units.1 -= freed;
        // before the part goes back, as in `Drop`: the bytes a waiter then takes are never counted twice
        self.held.kib.fetch_sub(u64::from(freed), Ordering::AcqRel);
        drop(part);
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.held
            .count
            .fetch_sub(u64::from(self.units.0), Ordering::AcqRel);
        self.held
            .kib
            .fetch_sub(u64::from(self.units.1), Ordering::AcqRel);
    }
}

/// Bytes as whole KiB, rounded up; `None` past 4 TiB.
pub fn kib_of(bytes: u64) -> Option<u32> {
    u32::try_from(bytes.div_ceil(1024)).ok()
}

impl Admission {
    /// `max_count` units of count and `budget_bytes` (rounded down to whole KiB) of bytes.
    pub fn new(max_count: u32, budget_bytes: u64) -> Self {
        let total_kib = u32::try_from(budget_bytes / 1024).unwrap_or(u32::MAX);
        Self {
            count: Arc::new(Semaphore::new(max_count as usize)),
            kib: Arc::new(Semaphore::new(total_kib as usize)),
            max_count,
            total_kib,
            held: Arc::default(),
        }
    }

    /// Take `count` units and `bytes`, waiting in line until `deadline` at the latest. A
    /// deadline already passed takes them only if they are free at once.
    ///
    /// # Errors
    ///
    /// [`AdmitError::NeverFits`] when `bytes` (as whole KiB) or `count` is larger than the whole
    /// bound; [`AdmitError::Overload`] when the bound was not free by `deadline`.
    pub async fn admit(
        &self,
        count: u32,
        bytes: u64,
        deadline: Instant,
    ) -> Result<Permit, AdmitError> {
        let kib = match kib_of(bytes) {
            Some(k) if k <= self.total_kib => k,
            _ => return Err(AdmitError::NeverFits(OverloadCause::Bytes)),
        };
        if count > self.max_count {
            return Err(AdmitError::NeverFits(OverloadCause::Count));
        }
        let held_count = take(&self.count, count, deadline, OverloadCause::Count).await?;
        let held_kib = take(&self.kib, kib, deadline, OverloadCause::Bytes).await?;
        self.held
            .count
            .fetch_add(u64::from(count), Ordering::AcqRel);
        self.held.kib.fetch_add(u64::from(kib), Ordering::AcqRel);
        Ok(Permit {
            _count: held_count,
            kib: held_kib,
            bytes,
            units: (count, kib),
            held: self.held.clone(),
        })
    }

    /// Count units held by granted permits.
    #[cfg(any(test, feature = "test-support"))]
    pub fn count_in_use(&self) -> u64 {
        self.held.count.load(Ordering::Acquire)
    }

    /// Bytes held by granted permits (whole KiB times 1024).
    pub fn bytes_in_use(&self) -> u64 {
        self.held.kib.load(Ordering::Acquire) * 1024
    }

    /// The count bound given at creation.
    pub fn max_count(&self) -> u32 {
        self.max_count
    }

    /// The byte bound in bytes, rounded down to whole KiB.
    pub fn budget_bytes(&self) -> u64 {
        u64::from(self.total_kib) * 1024
    }
}

async fn take(
    sem: &Arc<Semaphore>,
    n: u32,
    deadline: Instant,
    cause: OverloadCause,
) -> Result<Option<OwnedSemaphorePermit>, AdmitError> {
    if n == 0 {
        return Ok(None);
    }
    match sem.clone().try_acquire_many_owned(n) {
        Ok(p) => return Ok(Some(p)),
        Err(TryAcquireError::Closed) => return Err(AdmitError::Overload(cause)),
        Err(TryAcquireError::NoPermits) => {}
    }
    if deadline <= Instant::now() {
        return Err(AdmitError::Overload(cause));
    }
    match tokio::time::timeout_at(deadline, sem.clone().acquire_many_owned(n)).await {
        Ok(Ok(p)) => Ok(Some(p)),
        Ok(Err(_)) | Err(_) => Err(AdmitError::Overload(cause)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn cap_refuses_past_its_limit_and_releases() {
        let cap = DeviceCap::new(1000);
        let a = cap.charge(600).unwrap();
        assert_eq!(
            cap.reserve(401),
            Err(CapExceeded {
                need: 401,
                in_use: 600,
                limit: 1000
            })
        );
        let b = cap.charge(400).unwrap();
        assert_eq!(cap.in_use(), 1000);
        drop(a);
        drop(b);
        assert_eq!(cap.in_use(), 0);
        assert_eq!(cap.peak(), 1000);
        assert!(
            cap.reserve(usize::MAX).is_err(),
            "an overflowing ask is refused"
        );
    }

    #[test]
    fn a_backed_cap_keeps_its_backing_until_the_last_holder_drops() {
        let backing = Arc::new(());
        let cap = DeviceCap::backed(100, backing.clone());
        let again = cap.clone();
        assert_eq!(Arc::strong_count(&backing), 2);
        drop(cap);
        assert_eq!(Arc::strong_count(&backing), 2, "a holder is left");
        drop(again);
        assert_eq!(Arc::strong_count(&backing), 1);
    }

    #[test]
    fn cap_holds_under_threads() {
        let cap = DeviceCap::new(10_000);
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let cap = cap.clone();
                std::thread::spawn(move || {
                    for _ in 0..10_000 {
                        if let Ok(c) = cap.charge(1_500) {
                            assert!(cap.in_use() <= 10_000);
                            drop(c);
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(cap.in_use(), 0);
        assert!(cap.peak() <= 10_000);
    }

    #[test]
    fn kib_rounds_up() {
        assert_eq!(kib_of(0), Some(0));
        assert_eq!(kib_of(1), Some(1));
        assert_eq!(kib_of(1024), Some(1));
        assert_eq!(kib_of(1025), Some(2));
        assert_eq!(kib_of(u64::MAX), None);
    }

    fn at(ms: u64) -> Instant {
        Instant::now() + Duration::from_millis(ms)
    }

    #[tokio::test(start_paused = true)]
    async fn admission_answers_at_once_when_the_deadline_passed() {
        let a = Admission::new(1, 1 << 20);
        let held = a.admit(1, 10, Instant::now()).await.unwrap();
        assert_eq!(
            a.admit(1, 10, Instant::now()).await.unwrap_err(),
            AdmitError::Overload(OverloadCause::Count)
        );
        drop(held);
        assert!(a.admit(1, 10, Instant::now()).await.is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn admission_refuses_what_never_fits() {
        let a = Admission::new(4, 8 * 1024);
        assert_eq!(
            a.admit(1, 8 * 1024 + 1, at(10)).await.unwrap_err(),
            AdmitError::NeverFits(OverloadCause::Bytes)
        );
        assert_eq!(
            a.admit(5, 0, at(10)).await.unwrap_err(),
            AdmitError::NeverFits(OverloadCause::Count)
        );
        assert!(a.admit(4, 8 * 1024, at(10)).await.is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn bytes_wait_is_bounded_by_the_deadline() {
        let a = Admission::new(8, 100 * 1024);
        let _held = a.admit(1, 90 * 1024, at(0)).await.unwrap();
        let started = Instant::now();
        let err = a.admit(1, 20 * 1024, at(250)).await.unwrap_err();
        assert_eq!(err, AdmitError::Overload(OverloadCause::Bytes));
        assert_eq!(Instant::now() - started, Duration::from_millis(250));
    }

    #[tokio::test(start_paused = true)]
    async fn a_large_waiter_is_served_before_later_small_ones() {
        let a = Arc::new(Admission::new(8, 100 * 1024));
        let first = a.admit(1, 60 * 1024, at(0)).await.unwrap();
        // The large one queues first: 80 KiB cannot fit while 60 are held.
        let large = {
            let a = a.clone();
            tokio::spawn(async move { a.admit(1, 80 * 1024, at(10_000)).await })
        };
        tokio::task::yield_now().await;
        // 30 KiB would fit now (60 + 30 <= 100) but must wait behind the large request.
        let small = {
            let a = a.clone();
            tokio::spawn(async move { a.admit(1, 30 * 1024, at(10_000)).await })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            !small.is_finished(),
            "a later small request does not overtake the large one"
        );
        drop(first);
        let large = large.await.unwrap().unwrap();
        assert_eq!(a.bytes_in_use(), 80 * 1024);
        drop(large);
        assert!(small.await.unwrap().is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn a_shrunk_permit_gives_back_the_difference_and_credits_the_rest_once() {
        let a = Admission::new(4, 100 * 1024);
        let mut p = a.admit(1, 80 * 1024, at(0)).await.unwrap();
        p.shrink_to(30 * 1024 + 1);
        assert_eq!(p.bytes(), 30 * 1024 + 1);
        assert_eq!(a.bytes_in_use(), 31 * 1024, "rounded up to whole KiB");
        assert_eq!(a.kib.available_permits(), 69);
        assert_eq!(a.count_in_use(), 1, "the photo is still in work");
        assert_eq!(a.count.available_permits(), 3);
        assert_eq!(
            a.admit(1, 69 * 1024 + 1, at(0)).await.unwrap_err(),
            AdmitError::Overload(OverloadCause::Bytes)
        );
        let other = a.admit(1, 69 * 1024, at(0)).await.unwrap();
        // a second fall gives back only its own difference
        p.shrink_to(0);
        assert_eq!(a.bytes_in_use(), 69 * 1024);
        assert_eq!(a.kib.available_permits(), 31);
        drop(p);
        assert_eq!(a.kib.available_permits(), 31, "nothing is credited twice");
        drop(other);
        assert_eq!((a.bytes_in_use(), a.count_in_use()), (0, 0));
        assert_eq!(a.kib.available_permits(), 100);
        assert_eq!(a.count.available_permits(), 4);
    }

    #[tokio::test(start_paused = true)]
    async fn a_shrink_that_frees_no_whole_kib_changes_nothing() {
        let a = Admission::new(4, 100 * 1024);
        let mut p = a.admit(1, 80 * 1024, at(0)).await.unwrap();
        for bytes in [80 * 1024 - 1, 80 * 1024, 90 * 1024, u64::MAX] {
            p.shrink_to(bytes);
            assert_eq!(p.bytes(), 80 * 1024, "{bytes}");
            assert_eq!(a.bytes_in_use(), 80 * 1024, "{bytes}");
            assert_eq!(a.kib.available_permits(), 20, "{bytes}");
        }
        drop(p);
        assert_eq!(a.kib.available_permits(), 100);
    }

    #[tokio::test(start_paused = true)]
    async fn what_a_shrink_gives_back_goes_to_the_head_of_the_queue() {
        let a = Arc::new(Admission::new(8, 100 * 1024));
        let mut first = a.admit(1, 100 * 1024, at(0)).await.unwrap();
        let large = {
            let a = a.clone();
            tokio::spawn(async move { a.admit(1, 80 * 1024, at(10_000)).await })
        };
        tokio::task::yield_now().await;
        let small = {
            let a = a.clone();
            tokio::spawn(async move { a.admit(1, 30 * 1024, at(10_000)).await })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        // 50 KiB back would hold the small request, but the large one is ahead of it
        first.shrink_to(50 * 1024);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!large.is_finished() && !small.is_finished());
        first.shrink_to(20 * 1024);
        let large = large.await.unwrap().unwrap();
        assert_eq!(a.bytes_in_use(), 100 * 1024);
        assert!(!small.is_finished(), "nothing is left for the small one");
        drop(large);
        assert!(small.await.unwrap().is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn bytes_in_use_never_pass_the_budget() {
        let a = Arc::new(Admission::new(64, 1024 * 1024));
        let tasks: Vec<_> = (0..64u64)
            .map(|i| {
                let a = a.clone();
                tokio::spawn(async move {
                    let need = (i % 7 + 1) * 100 * 1024;
                    if let Ok(p) = a.admit(1, need, at(60_000)).await {
                        assert!(a.bytes_in_use() <= a.budget_bytes());
                        tokio::time::sleep(Duration::from_millis(i % 5)).await;
                        drop(p);
                    }
                })
            })
            .collect();
        for t in tasks {
            t.await.unwrap();
        }
        assert_eq!(a.bytes_in_use(), 0);
        assert_eq!(a.count_in_use(), 0);
    }
}

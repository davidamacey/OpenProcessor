//! The ring of shown frames of one video (plan 06b section 3): the slots the decode side converts
//! into and the track side reads, each slot reused only after every reader of its last use is
//! finished on the card.
//!
//! The writer's half ([`Ring`]) takes a free slot inside the decoder's display callback, waiting
//! (bounded, polling the run's [`Halt`]) when every slot is held; the shown frame then travels
//! with its ticket as a [`Lease`], and the releasing half ([`Releaser`]) gives it back with the
//! fences of its readers. A slot is written again only after the writer's stream waited for those
//! fences on the card ([`SlotMemory::order_writer_after`]): the CUDA model of in-order streams
//! ordered across one another by events (CUDA Programming Guide 2.5.2 and 2.5.7,
//! `cudaStreamWaitEvent`).
//!
//! Rules (each a test): a slot is written only after every `After` fence of its last release went
//! to `order_writer_after`; the slots of the current size never exceed the target, except the
//! first slot of a new size; a retired slot never returns; no call of the memory runs under the
//! ring's lock; at teardown every remaining fence is ordered before the buffers are dropped; a
//! buffer is never freed ahead of readers the card could neither be ordered after nor the host wait
//! for: it is leaked.

use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use super::sampling::FrameSize;
use super::stage::{BUSY_BOUND, Halt, POLL};

/// The index of a slot in one video's ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(u16);

impl SlotId {
    /// The index.
    #[must_use]
    pub fn index(self) -> usize {
        usize::from(self.0)
    }
}

/// Proof that a reader of a slot has finished, asked without waiting.
pub trait Fence: Send + Sync + 'static {
    /// Whether the reader's work is complete.
    fn is_complete(&self) -> bool;

    /// Blocks the host until the reader's work is complete: the way to keep a free behind the
    /// reads when the card refused to order it ([`SlotMemory::order_writer_after`]).
    ///
    /// # Errors
    ///
    /// [`RingError::Device`] when the wait fails (a lost context).
    fn wait_host(&self) -> Result<(), RingError>;
}

/// The memory side of the ring: the card in production, host buffers and simulated streams in tests.
pub trait SlotMemory: Send + Sync + 'static {
    /// One shown frame (interleaved RGB, `3 * width * height` bytes).
    type Buf: Send + 'static;
    /// A reader's completion on the card.
    type Fence: Fence;
    /// Bytes counted against the memory's cap until dropped: the decoder's surfaces, which the
    /// decoder allocates outside the memory (plan 06b section 3.4).
    type Charge: Send + 'static;

    /// A slot of `size`; never waits (a cap refusal is [`RingError::Busy`]).
    ///
    /// # Errors
    ///
    /// [`RingError::Busy`] when the pool's cap refuses it, [`RingError::Device`] for a fault.
    fn alloc(&self, size: FrameSize) -> Result<Self::Buf, RingError>;

    /// The bytes a slot of `size` takes, for admission and the memory legs.
    fn slot_bytes(&self, size: FrameSize) -> usize;

    /// The cap slots and charges share, in bytes.
    fn limit(&self) -> usize;

    /// Counts `bytes` against the cap until the charge drops; never waits.
    ///
    /// # Errors
    ///
    /// [`RingError::Busy`] when the cap refuses them.
    fn charge(&self, bytes: usize) -> Result<Self::Charge, RingError>;

    /// Makes the writer's stream wait for `fences` on the card; never a host wait.
    ///
    /// # Errors
    ///
    /// [`RingError::Device`] when the card refuses the wait.
    fn order_writer_after(&self, fences: &[Self::Fence]) -> Result<(), RingError>;
}

/// How one use of a slot ended.
#[derive(Debug)]
pub enum Release<F> {
    /// The reader waited for its own stream before its call returned; the variant names that
    /// contract. The visual tracker does not use it: it never waits, and releases with the event
    /// of its stream ([`Release::After`]).
    HostComplete(HostContract),
    /// The reader's stream recorded `F` after its last read of the slot.
    After(F),
}

/// The documented waits a [`Release::HostComplete`] relies on, each pinned by a test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostContract {
    /// `Encoder::encode` returns after its stream was waited for.
    StillEncodeReturned,
}

/// Why the ring gave no slot.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RingError {
    /// The frame pool refused a slot past the busy bound.
    #[error("the frame pool is full: {0}")]
    Busy(String),
    /// The ring was closed.
    #[error("the ring is closed")]
    Closed,
    /// The track side neither progressed nor stopped within the bound.
    #[error("the track stage made no progress within {0:?}")]
    Stalled(Duration),
    /// The run was halted while the ring waited.
    #[error("the run was halted")]
    Halted,
    /// A fault of the card.
    #[error("the card: {0}")]
    Device(String),
}

/// Tickets the track side finished; the stall clock of a waiting `take` restarts at each.
#[derive(Debug, Default)]
pub struct Progress(AtomicU64);

impl Progress {
    /// One more ticket finished.
    pub fn bump(&self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }

    /// Tickets finished so far.
    #[must_use]
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }
}

/// What a ring holds now.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RingStats {
    /// Slots allocated (free, being written or held).
    pub slots: usize,
    /// Free slots.
    pub free: usize,
    /// Slots being written or held by a ticket.
    pub held: usize,
    /// The slot count asked for.
    pub target: usize,
    /// Bytes of the allocated slots.
    pub bytes: usize,
    /// The most bytes allocated at once.
    pub bytes_peak: usize,
    /// Growths the frame pool refused (the ring kept its size).
    pub growth_refused: u64,
}

/// Bytes of one shown frame of `size`: what admission and the memory legs count per slot.
#[must_use]
pub const fn rgb_bytes(size: FrameSize) -> usize {
    3 * size.width as usize * size.height as usize
}

enum Slot<B, F> {
    Free {
        buf: B,
        size: FrameSize,
        fences: Vec<F>,
    },
    /// Taken by the writer or held by a ticket; the buffer travels with it.
    Out {
        size: FrameSize,
    },
    /// Reserved while its buffer is allocated outside the lock.
    Growing {
        size: FrameSize,
    },
    Retired,
}

impl<B, F> Slot<B, F> {
    fn size(&self) -> Option<FrameSize> {
        match self {
            Self::Free { size, .. } | Self::Out { size } | Self::Growing { size } => Some(*size),
            Self::Retired => None,
        }
    }
}

struct State<B, F> {
    slots: Vec<Slot<B, F>>,
    /// The size the writer asked for last: slots of another size retire as they come back.
    size: FrameSize,
    target: usize,
    closed: bool,
    bytes: usize,
    bytes_peak: usize,
    growth_refused: u64,
    /// Buffers of leases dropped without a release, kept until teardown.
    dropped: Vec<(B, Vec<F>)>,
}

struct Shared<M: SlotMemory> {
    memory: Arc<M>,
    state: Mutex<State<M::Buf, M::Fence>>,
    freed: Condvar,
    progress: Arc<Progress>,
}

impl<M: SlotMemory> Shared<M> {
    fn lock(&self) -> MutexGuard<'_, State<M::Buf, M::Fence>> {
        // every update is a few statements with no call that could unwind
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn close(&self) {
        self.lock().closed = true;
        self.freed.notify_all();
    }

    /// Whether a free may follow the reads of `fences`: they are ordered before it on the card, or,
    /// when the card refuses that, waited for on the host. When neither works (a lost context) the
    /// answer is no, and the buffer must not be freed: a stream-ordered free runs ahead of reads on
    /// another stream unless an event orders them first (CUDA Programming Guide 13.x, "Stream
    /// Ordered Memory Allocator").
    fn free_is_safe(&self, fences: &[M::Fence], what: &str) -> bool {
        if fences.is_empty() {
            return true;
        }
        let Err(ordering) = self.memory.order_writer_after(fences) else {
            return true;
        };
        tracing::error!("{what}: the readers could not be ordered before the free: {ordering}");
        match fences.iter().try_for_each(Fence::wait_host) {
            Ok(()) => true,
            Err(waiting) => {
                tracing::error!(
                    "{what}: nor waited for on the host, the memory is leaked: {waiting}"
                );
                false
            }
        }
    }

    /// Frees a buffer once its fences are ordered before the free (outside the lock), else leaks
    /// it (see [`Shared::free_is_safe`]).
    fn retire(&self, buf: M::Buf, fences: &[M::Fence]) {
        if self.free_is_safe(fences, "a retired frame") {
            drop(buf);
        } else {
            let _leaked = ManuallyDrop::new(buf);
        }
    }

    fn give_back(&self, id: SlotId, buf: M::Buf, size: FrameSize, fences: Vec<M::Fence>) {
        let retire = {
            let mut s = self.lock();
            let live = s.slots.iter().filter(|x| x.size() == Some(s.size)).count();
            let keep = !s.closed && size == s.size && live <= s.target.max(1);
            if keep {
                s.slots[id.index()] = Slot::Free { buf, size, fences };
                None
            } else {
                s.slots[id.index()] = Slot::Retired;
                s.bytes -= self.memory.slot_bytes(size);
                Some((buf, fences))
            }
        };
        self.freed.notify_all();
        if let Some((buf, fences)) = retire {
            self.retire(buf, &fences);
        }
    }
}

impl<M: SlotMemory> Drop for Shared<M> {
    /// Teardown: every remaining fence is ordered on the writer's stream, then the buffers drop
    /// (stream-ordered frees, CUDA Programming Guide 4.3), so no reader sees freed memory.
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        let mut fences = Vec::new();
        let mut bufs = Vec::new();
        for slot in std::mem::take(&mut state.slots) {
            if let Slot::Free { buf, fences: f, .. } = slot {
                fences.extend(f);
                bufs.push(buf);
            }
        }
        for (buf, f) in std::mem::take(&mut state.dropped) {
            fences.extend(f);
            bufs.push(buf);
        }
        if self.free_is_safe(&fences, "the ring's teardown") {
            drop(bufs);
        } else {
            let _leaked = ManuallyDrop::new(bufs);
        }
    }
}

/// The writer's half (the decode side).
pub struct Ring<M: SlotMemory> {
    shared: Arc<Shared<M>>,
}

/// The releasing half (the track side). Its drop closes the ring.
pub struct Releaser<M: SlotMemory> {
    shared: Arc<Shared<M>>,
}

/// A slot being written: the sink converts into it, then makes it a lease ([`Writing::shown`]).
/// Dropped without that (a convert error), the slot is free again with no fence.
pub struct Writing<M: SlotMemory> {
    id: SlotId,
    size: FrameSize,
    buf: Option<M::Buf>,
    shared: Arc<Shared<M>>,
}

/// A shown frame held by a ticket; the buffer travels with it. Dropped without
/// [`Lease::release`] (a stop, an unwind), the slot is retired and its buffer kept until teardown.
pub struct Lease<M: SlotMemory> {
    id: SlotId,
    size: FrameSize,
    buf: Option<M::Buf>,
    fences: Vec<M::Fence>,
    shared: Arc<Shared<M>>,
}

/// What a waiting `take` found.
enum Found<B, F> {
    Slot(SlotId, B, Vec<F>),
    Grow(SlotId),
    Wait,
}

impl<M: SlotMemory> Ring<M> {
    /// A ring with `base` slots of `size`, allocated now (admission), and its releasing half.
    ///
    /// # Errors
    ///
    /// The memory's refusal of a base slot.
    pub fn new(
        memory: Arc<M>,
        base: usize,
        size: FrameSize,
        progress: Arc<Progress>,
    ) -> Result<(Self, Releaser<M>), RingError> {
        let mut slots = Vec::with_capacity(base);
        for _ in 0..base {
            slots.push(Slot::Free {
                buf: memory.alloc(size)?,
                size,
                fences: Vec::new(),
            });
        }
        let bytes = base * memory.slot_bytes(size);
        let shared = Arc::new(Shared {
            memory,
            state: Mutex::new(State {
                slots,
                size,
                target: base.max(1),
                closed: false,
                bytes,
                bytes_peak: bytes,
                growth_refused: 0,
                dropped: Vec::new(),
            }),
            freed: Condvar::new(),
            progress,
        });
        Ok((
            Self {
                shared: Arc::clone(&shared),
            },
            Releaser { shared },
        ))
    }

    /// The slot count the writer asks for now. Growth happens in [`Ring::take`]; above the target,
    /// slots retire as they are released.
    pub fn set_target(&self, slots: usize) {
        let retire = {
            let mut s = self.shared.lock();
            s.target = slots.max(1);
            let size = s.size;
            let mut live = s.slots.iter().filter(|x| x.size() == Some(size)).count();
            let mut out = Vec::new();
            for i in 0..s.slots.len() {
                if live <= s.target {
                    break;
                }
                if matches!(&s.slots[i], Slot::Free { .. }) {
                    if let Slot::Free { buf, size, fences } =
                        std::mem::replace(&mut s.slots[i], Slot::Retired)
                    {
                        s.bytes -= self.shared.memory.slot_bytes(size);
                        out.push((buf, fences));
                    }
                    live -= 1;
                }
            }
            out
        };
        for (buf, fences) in retire {
            self.shared.retire(buf, &fences);
        }
    }

    /// A free slot of `size` for one shown frame, after the writer's stream waited for its last
    /// readers. Waits while every slot is held: until one is released or growth within the target
    /// succeeds, the ring closes, `halt` fires (looked at every [`POLL`]), or the track side has not
    /// finished a ticket for `stall`. A new size gets one slot at once (the old-size slots retire
    /// as they come back); its allocation is retried within [`BUSY_BOUND`].
    ///
    /// # Errors
    ///
    /// [`RingError::Closed`], [`RingError::Halted`], [`RingError::Stalled`], [`RingError::Busy`]
    /// for a new-size slot the pool refused past the bound, [`RingError::Device`].
    pub fn take(
        &self,
        size: FrameSize,
        stall: Duration,
        halt: &Halt,
    ) -> Result<Writing<M>, RingError> {
        let mut watched = (self.shared.progress.get(), Instant::now());
        let mut busy_since: Option<Instant> = None;
        loop {
            let (found, retire) = self.look(size)?;
            for (buf, fences) in retire {
                self.shared.retire(buf, &fences);
            }
            match found {
                Found::Slot(id, buf, fences) => {
                    if let Err(e) = self.shared.memory.order_writer_after(&fences) {
                        // the slot's readers are not ordered: never write it again
                        self.shared.lock().slots[id.index()] = Slot::Retired;
                        self.shared.lock().bytes -= self.shared.memory.slot_bytes(size);
                        self.shared.retire(buf, &fences);
                        return Err(e);
                    }
                    return Ok(self.writing(id, size, buf));
                }
                Found::Grow(id) => match self.shared.memory.alloc(size) {
                    Ok(buf) => {
                        let mut s = self.shared.lock();
                        s.slots[id.index()] = Slot::Out { size };
                        s.bytes += self.shared.memory.slot_bytes(size);
                        s.bytes_peak = s.bytes_peak.max(s.bytes);
                        drop(s);
                        return Ok(self.writing(id, size, buf));
                    }
                    Err(RingError::Busy(why)) => {
                        let first = {
                            let mut s = self.shared.lock();
                            s.slots[id.index()] = Slot::Retired;
                            !s.slots.iter().any(|x| x.size() == Some(size))
                        };
                        if first {
                            let since = *busy_since.get_or_insert_with(Instant::now);
                            if since.elapsed() >= BUSY_BOUND {
                                return Err(RingError::Busy(why));
                            }
                        } else {
                            self.shared.lock().growth_refused += 1;
                        }
                    }
                    Err(e) => {
                        self.shared.lock().slots[id.index()] = Slot::Retired;
                        return Err(e);
                    }
                },
                Found::Wait => {}
            }
            if halt.check().is_err() {
                return Err(RingError::Halted);
            }
            let now = self.shared.progress.get();
            if now != watched.0 {
                watched = (now, Instant::now());
            } else if watched.1.elapsed() >= stall {
                return Err(RingError::Stalled(stall));
            }
            let s = self.shared.lock();
            if !s.closed {
                let _ = self
                    .shared
                    .freed
                    .wait_timeout(s, POLL)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }
    }

    /// Under the lock: a free slot of `size`, a place to grow into, or nothing; and the free
    /// slots of an old size, detached to retire outside the lock.
    #[expect(
        clippy::type_complexity,
        reason = "one private step of `take`: what it found and what to retire"
    )]
    fn look(
        &self,
        size: FrameSize,
    ) -> Result<(Found<M::Buf, M::Fence>, Vec<(M::Buf, Vec<M::Fence>)>), RingError> {
        let mut s = self.shared.lock();
        if s.closed {
            return Err(RingError::Closed);
        }
        s.size = size;
        let mut retire = Vec::new();
        for i in 0..s.slots.len() {
            if matches!(&s.slots[i], Slot::Free { size: other, .. } if *other != size)
                && let Slot::Free {
                    buf,
                    size: other,
                    fences,
                } = std::mem::replace(&mut s.slots[i], Slot::Retired)
            {
                s.bytes -= self.shared.memory.slot_bytes(other);
                retire.push((buf, fences));
            }
        }
        if let Some(i) = s.slots.iter().position(|x| matches!(x, Slot::Free { .. }))
            && let Slot::Free { buf, fences, .. } =
                std::mem::replace(&mut s.slots[i], Slot::Out { size })
        {
            return Ok((Found::Slot(slot_id(i)?, buf, fences), retire));
        }
        let live = s.slots.iter().filter(|x| x.size() == Some(size)).count();
        if live < s.target || live == 0 {
            let i = s
                .slots
                .iter()
                .position(|x| matches!(x, Slot::Retired))
                .unwrap_or_else(|| {
                    s.slots.push(Slot::Retired);
                    s.slots.len() - 1
                });
            s.slots[i] = Slot::Growing { size };
            return Ok((Found::Grow(slot_id(i)?), retire));
        }
        Ok((Found::Wait, retire))
    }

    fn writing(&self, id: SlotId, size: FrameSize, buf: M::Buf) -> Writing<M> {
        Writing {
            id,
            size,
            buf: Some(buf),
            shared: Arc::clone(&self.shared),
        }
    }

    /// Wakes every waiter; a later `take` answers [`RingError::Closed`] and a later release
    /// retires its slot.
    pub fn close(&self) {
        self.shared.close();
    }

    /// What the ring holds now.
    #[must_use]
    pub fn stats(&self) -> RingStats {
        stats(&self.shared)
    }

    /// A handle that closes the ring from anywhere (the stage guards).
    #[must_use]
    pub fn closer(&self) -> RingCloser {
        let shared = Arc::clone(&self.shared);
        RingCloser::new(move || shared.close())
    }
}

fn slot_id(i: usize) -> Result<SlotId, RingError> {
    u16::try_from(i)
        .map(SlotId)
        .map_err(|_| RingError::Device(format!("slot {i} past the ring's index")))
}

fn stats<M: SlotMemory>(shared: &Shared<M>) -> RingStats {
    let s = shared.lock();
    let mut out = RingStats {
        target: s.target,
        bytes: s.bytes,
        bytes_peak: s.bytes_peak,
        growth_refused: s.growth_refused,
        ..RingStats::default()
    };
    for slot in &s.slots {
        match slot {
            Slot::Free { .. } => out.free += 1,
            Slot::Out { .. } | Slot::Growing { .. } => out.held += 1,
            Slot::Retired => {}
        }
    }
    out.slots = out.free + out.held;
    out
}

/// Closes a ring whatever its memory (the stage guards close it however a stage ends).
#[derive(Clone)]
pub struct RingCloser(Arc<dyn Fn() + Send + Sync>);

impl RingCloser {
    /// A closer that runs `close`.
    pub fn new(close: impl Fn() + Send + Sync + 'static) -> Self {
        Self(Arc::new(close))
    }

    /// Closes the ring.
    pub fn close(&self) {
        (self.0)();
    }
}

impl std::fmt::Debug for RingCloser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RingCloser").finish_non_exhaustive()
    }
}

impl<M: SlotMemory> Releaser<M> {
    /// Closes the ring.
    pub fn close(&self) {
        self.shared.close();
    }

    /// What the ring holds now.
    #[must_use]
    pub fn stats(&self) -> RingStats {
        stats(&self.shared)
    }

    /// A handle that closes the ring from anywhere.
    #[must_use]
    pub fn closer(&self) -> RingCloser {
        let shared = Arc::clone(&self.shared);
        RingCloser::new(move || shared.close())
    }
}

impl<M: SlotMemory> Drop for Releaser<M> {
    fn drop(&mut self) {
        self.shared.close();
    }
}

impl<M: SlotMemory> Writing<M> {
    /// The slot's buffer, to convert into.
    ///
    /// # Panics
    ///
    /// Never: the buffer is taken only by [`Writing::shown`] and the drop.
    pub fn buf_mut(&mut self) -> &mut M::Buf {
        self.buf.as_mut().expect("a writing slot holds its buffer")
    }

    /// The convert is complete on the card: the slot becomes a lease.
    #[must_use]
    pub fn shown(mut self) -> Lease<M> {
        Lease {
            id: self.id,
            size: self.size,
            buf: self.buf.take(),
            fences: Vec::new(),
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<M: SlotMemory> Drop for Writing<M> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.shared.give_back(self.id, buf, self.size, Vec::new());
        }
    }
}

impl<M: SlotMemory> Lease<M> {
    /// The slot's index.
    #[must_use]
    pub fn id(&self) -> SlotId {
        self.id
    }

    /// The shown frame's size.
    #[must_use]
    pub fn size(&self) -> FrameSize {
        self.size
    }

    /// The slot's buffer.
    ///
    /// # Panics
    ///
    /// Never: the buffer is taken only by the release and the drop.
    #[must_use]
    pub fn buf(&self) -> &M::Buf {
        self.buf.as_ref().expect("a lease holds its buffer")
    }

    /// Records one more reader's end (the still on the decode side, the tracker on the track side).
    pub fn add_reader(&mut self, release: Release<M::Fence>) {
        if let Release::After(fence) = release {
            self.fences.push(fence);
        }
    }

    /// Back to the ring: free with its fences, or retired when the ring is above its target, of
    /// an old size, or closed.
    pub fn release(mut self) {
        if let Some(buf) = self.buf.take() {
            let fences = std::mem::take(&mut self.fences);
            self.shared.give_back(self.id, buf, self.size, fences);
        }
    }
}

impl<M: SlotMemory> Drop for Lease<M> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            let fences = std::mem::take(&mut self.fences);
            let mut s = self.shared.lock();
            s.slots[self.id.index()] = Slot::Retired;
            s.dropped.push((buf, fences));
            drop(s);
            self.shared.freed.notify_all();
        }
    }
}

#[cfg(test)]
mod tests;

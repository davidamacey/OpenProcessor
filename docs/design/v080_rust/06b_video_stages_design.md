# v0.8.0 plan 06b: the staged per-video pipeline (design note for lane D1)

Status: **built. Built: the stage design its video lanes follow, merged. Open: nothing in this note.** Written 9 Dec 2026 on `int/v080` at `eea1621d65` (after lane A1
merged) by lane v8-stages-design, as the note that [06a](06a_video_lanes_and_order.md) card D1 `v8-vp-stages` asks
for before D1 may code. Revised 10 Dec 2026 by lane v8-06b-fix after the independent Opus review of this note
(3 blocking, 14 should-fix, 10 nits; private scratch of the coordinator): each shown frame is now ticketed inside
its display callback with a bounded, polled wait (no spill slots), a stage that dies wakes the other, and commit 3
hands the sinks an event. It replaces plan 05's `05a_video_pipeline_design.md`. The design, the budget and the
parallelism figures are in [plan 06](06_video_gpu_pipeline_plan.md) sections 2.2 to 2.6; this note does not repeat
them.

Paths are under `engine/crates/` unless rooted; "the video tree" is `frame_engine/src/video/`. `T_dec` and `T_trk`
are the two threads of one video, `S_prep` its prep stream (today `GpuPixels::stream`), `S_trk` the visual tracker's
stream (`GpuBackend::stream` in `gpu_track/src/dcf/device.rs`), `S_dec` the decoder's post-processing stream
(`Core::stream` in `gpu_video/src/session.rs`).

## 1. Who the pipeline serves, and what D1 may change

An existing detector finds objects and faces in the user's videos; the user labels them in their own classes, cluster
by cluster, and trains a model. D1 makes the per-video path keep the card busy without changing a single box, id,
still or window: it is a **reorder-only** lane (plan 06 section 5.3). Every decision below is held to that.

What runs today on one blocking thread per video (`video/service.rs` `Run::step`, `video/analyser.rs`
`VideoAnalyser::observe`, `video/card.rs` `GpuPixels`): demux, `parse` (the display callback calls the sink, which
converts, writes the detector inputs, waits for them, calls the object detector, waits, calls the face detector,
waits, steps the tracker, encodes a still and sends events), all **inside** NVDEC's display callback with the
decoder's `Core` mutex held (`session.rs` `Events::display` -> `Core::show`), under `catch_unwind`
(`ffi.rs` `guarded`).

### 1.1 Seams D1 plugs into (all merged before D1 starts)

| From | What D1 relies on | Where |
|---|---|---|
| A1 (merged) | `CallTurn { owner, delay }` on `InferCall`; per-video owner keys (`Card::next_owner`); `VIDEO_CALL_DELAY`; rows-aware batches | `gpu_frame/src/model_calls.rs`, `video/card.rs` |
| A1 (merged) | `InProcess::infer_after(call, Some(Arc<Handoff>))`; `Handoff::slot_gate` for the input slot's reuse | `frame_engine/src/models/{in_process,job}.rs` |
| A2 (merged) | DCF calls take raw addresses, one pinned upload and one pinned read per call; **every call ends with a wait for `S_trk`** (`finish`, the kept learn synchronize) | `gpu_track/src/dcf/device.rs` |
| v8-arena-release (coding now) | **the release rule D1 depends on:** an input slot goes back to the arena only behind the writer's event (`E_in`) **and** the model's read when one was queued, on every path: a call that failed before it queued a read, a queued job removed by `Pending::drop`, an aborted task. Today `slot_gate` is `None` on those paths and the range is free while `S_prep` may still write it (`models/job.rs` `slot_gate`; the photo path's `engine/slots.rs` `Input::drop` alike) | `models/job.rs`, `engine/slots.rs`, `gpu_frame` `InputSlot` |
| B2 (before D1) | one stream per model session, so a hand-off wait stalls only that model; per-image FP16 overflow rerun, so a frame's answer does not depend on its batch-mates; an overflow counter the device legs assert stays 0 (section 7) | `gpu_nn/src/net/cuda/**` (lane worktree `v8-vp-sessions`) |
| v8-video-robust (merged 10 Dec) | `FrameSink::decode_errors(count)`; `Run::pump` counts a damaged picture or sample and goes on; `ParserEvents::panicked` stores `VideoError::Sink`, so a callback panic is a fault; `run_video` under `catch_unwind`; `Outbox::send` | `gpu_video/src/{session,ffi,error}.rs`, `video/service.rs` |
| v8-face-recall (before D1) | the face cap and the detector-frame safety net in `sampling.rs` and `wiring.rs`, which D1 rewrites (commit 5, 1.2); its tracker lifecycle fixes change the outputs the reference dumps hold | `video/{sampling,wiring}.rs`, `gpu_track/src/{lifecycle,sort}.rs` |
| C1 (before D1) | the detector cadence, the expiry counted in detector frames, `MAX_FACES` 300 | `video/{settings,wiring,sampling}.rs`, `gpu_track` |

D1 moves code that these lanes wrote without rewriting their rules, with two named rewires: `Run::pump`'s "damaged
picture, go on" test `self.stop.is_none()` reads `halt.cause().is_none()`, and `Outbox::send` polls `halt` (4.3).
C1's cadence rule moves verbatim to the decode stage. D1 does not re-fix the arena; it follows the merged rule.

### 1.2 Files D1 needs beyond its 06a row (coordinator questions)

06a's row gives D1 the video tree, `frame_engine/Cargo.toml` and the video tests. The design needs three more files
and the device tests' sinks; none is open in another lane once D1's start condition holds, except as noted.

| File | Edit | Why | If refused |
|---|---|---|---|
| `frame_engine/src/engine/gpu.rs` | `video_parts()` also fills `CardParts::calls` with its `Arc<InProcess<CudaDevice>>` | the `ModelCalls` trait has no hand-off parameter (A1 merged only the `CallTurn`), and `Gpu::calls` is private | commit 2 keeps one `S_prep` synchronize per detector frame on `T_dec` |
| `frame_engine/src/video/wiring.rs` | `Card::new` loses its `calls` argument; `Resources::calls` is deleted | follows the row above | as above |
| `gpu_video/src/session.rs` | `Core::show` records the session's one event on `S_dec` after the map instead of synchronizing `S_dec`; `DecodedFrame` gains `ready_event: u64` (a raw `CUevent`, valid for the call) and `decode_surfaces: u32` (the decoder's surfaces, C2's delay included); the module doc's contract becomes "complete on the device once `ready_event` completes" | commit 3: the sink orders `S_prep` after the post-processing on the card, and no sink queues work onto a stream it does not own; the decoder charge is trued to the real surfaces (3.4) | commit 3 is dropped (one blocking call more per frame on `T_dec`); the charge stays the admission estimate |
| `gpu_video/tests/nvdec_device.rs`, `frame_engine/tests/{video_gate_device,video_analyse_device}.rs` | every sink that reads a frame waits on `ready_event` first (a stream wait before its own reads, `cuEventSynchronize` before a host copy): `Counting` (its luma dump), `Reader` (the legacy-default-stream flood check), the two sinks of `video_gate_device.rs`, `Recorder` | without it these tests race the post-processing: a flaky wave, or a false green of the flood check the synchronize exists for | as above |

`session.rs` is C2's file, and v8-video-robust (merged) rewrote `Core::show` (status check, `pending_errors`,
`parser_outcome`): commit 3 is written against that code and lands after C2 merged, or folds into C2's brief.

## 2. Threads, streams, and the frame's path

Two threads per video. `T_dec` is the existing `spawn_blocking` thread of `run_video`; `T_trk` is a scoped thread
(`std::thread::Builder::spawn_scoped`, named `video-trk-<n>` so nsys shows it) inside `std::thread::scope`, which
joins it before `run_video` answers ("all threads spawned within the scope that haven't been manually joined will be
automatically joined", `std::thread::scope` docs). **No new stream:** `S_dec`, `S_prep`, `S_trk`, the session streams
(B2) and the two shared encoder streams exist today.

| Work | Thread | Stream | Waits |
|---|---|---|---|
| `next_packet`, `decode`/`flush` | `T_dec` | host | none before the call |
| map (inside the callback) | `T_dec` | `S_dec` | `cuvidMapVideoFrame` blocks until the picture is decoded (NVDEC guide 4.2.4); after commit 3 the session records `ready_event` instead of synchronizing `S_dec` |
| slot and convert (inside the callback) | `T_dec` | `S_prep` | `Ring::take` waits for a free slot, bounded and polled (3.2 rule 2); `S_prep` waits on the card for `ready_event` and the slot's fences; then **one** host wait for the convert, because `Core::show` unmaps the surface after the sink returns and `cuvidUnmapVideoFrame` is not stream-ordered |
| detector inputs, hand-off, submit (inside the callback, detector frames) | `T_dec` | `S_prep` | an arena slot (`slice_blocking(bytes, POLL)` within `BUSY_BOUND`, normally at once); then none: one event recorded, the model streams wait on it on the card |
| still (inside the callback, due frames) | `T_dec` | an encoder's stream | `Encoder::encode` returns after its stream was waited for (`gpu_frame/src/nvjpeg/encoder.rs`) |
| ticket (inside the callback) | `T_dec` | host | room in the ticket channel, bounded and polled |
| answers, settle, tracker, windows, send | `T_trk` | `S_trk` | one combined answer wait per detector frame (`Answers::wait_all`, usually ready); the DCF's read and learn waits (A2); the outbox send, polled (4.3) |

Per frame, with the visual tracker on (the shipped configuration), on a detector frame:

```text
T_dec   pump: decoder.decode(packet, sink)            no wait before the call
          │ display callback, once per shown frame k (Core mutex held, catch_unwind; T_dec is its only taker)
S_dec     ├─ map ── post-process ──●E_dec              (the session's one event, re-recorded per picture)
T_dec     ├─ ring.take(size, stall, halt)              waits for a free slot, polling halt every POLL
S_prep    ├─ wait(E_dec) [wait(slot k's fences): E1] ─ convert ─► slot k
T_dec     ├─ S_prep.synchronize()                      convert done; the session may unmap
S_prep    ├─ memset bands, resample x2 ─► arena a, b ─●E_in
T_dec     ├─ submit(objects, a, Handoff(E_in)), submit(faces, b, Handoff(E_in)) ─► tasks
model     │     wait(E_in) D2D copy, graph ─●R_a ─●R_b  (Consumed)
encoder   ├─ [still due] encode(slot k), its stream waited
T_dec     └─ tickets.send(Ticket{k, answers, still})   bounded, polled; return; the session unmaps
T_trk   recv(Ticket) ─► answers.wait_all() ─► settle ─► step_with(&lease k) ─► observation ─► windows ─► outbox
S_trk                                          localize: read (sync) ; learn (sync, until E1)
T_trk   lease(k).release(HostComplete(TrackerStepReturned))   [after E1: release(After(E_trk))]
arena a, b      released behind E_in and the model's read (v8-arena-release's rule, 1.1)
```

With the visual tracker off only detector frames need a slot, and `T_dec` releases it right after the submit and
the still: the resamples read it on `S_prep`, the stream the next convert into it writes on, so stream order is
the fence and the slot is not held during channel transit.

**Ordering.** NVDEC calls the display callback in presentation order; the sink numbers shown frames (`seq`, only
frames with `pts >= 0`, as `Run::step` skips the others today) and sends their tickets in that order on one FIFO
channel; `T_trk` takes them in order and faults on a gap (`seq != last + 1`). Answers belong to their ticket, so a
model finishing frame t+2 before frame t changes nothing. Window and track numbering therefore follow the same frame
order as today.

**Events per frame.** The convert's completion is a host `Stream::synchronize` on `S_prep` (no event). `E_dec` is
the session's one event, re-recorded per picture (commit 3): `cudaEventRecord` "can be called multiple times on the
same event and will overwrite the previously captured state. Other APIs such as cudaStreamWaitEvent() use the most
recently captured state at the time of the API call, and are not affected by later calls to cudaEventRecord()"
(CUDA Runtime API, Event Management), and the sink queues its wait before the callback returns, so before the next
record. `E_in`: one per detector frame (`Stream::record`), shared by the frame's calls through one
`Handoff::of(Arc::clone(&e))` each (each its own `Consumed`); dropping it early is safe (`cudaEventDestroy` "does not
block", same page). Slot fences: none in D1 (3.3), one per frame after E1.

**Blocking calls per frame** (the 06a bar). `T_dec`: the map (by NVDEC's design), the convert wait, and on due
frames the still's encode wait; the `S_dec` sync after the map goes with commit 3. The back-pressure waits (slot,
arena, channel) return at once unless the track side or the models lag. `T_trk`: the combined answer wait (one
`block_on` over every answer of the frame, detector frames only), the DCF localize read and the learn wait: at most
3, as card D1's "done when" requires; E1 removes the learn wait.

## 3. The ring of shown frames (`video/ring.rs`)

### 3.1 Types and functions

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotId(u16);                         // index of a slot in one video's ring
/// Proof that a reader of a slot has finished, asked without waiting.
pub trait Fence: Send + Sync + 'static { fn is_complete(&self) -> bool; }

/// The memory side of the ring: the card in production, host buffers and simulated streams in tests.
pub trait SlotMemory: Send + Sync + 'static {
    /// One shown frame (interleaved RGB, `3 * width * height` bytes).
    type Buf: Send + 'static;
    /// A reader's completion on the card.
    type Fence: Fence;
    /// A slot of `size`; never waits (a cap refusal is `RingError::Busy`).
    fn alloc(&self, size: FrameSize) -> Result<Self::Buf, RingError>;
    /// The size a slot of `size` takes, for admission and the memory legs.
    fn slot_bytes(&self, size: FrameSize) -> usize;
    /// Make the writer's stream wait for `fences` on the card; never a host wait.
    fn order_writer_after(&self, fences: &[Self::Fence]) -> Result<(), RingError>;
}

/// How one use of a slot ended: the reader's call waited for its own stream before it returned (the variant
/// names the contract), or the reader's stream recorded `F` after its last read of the slot.
pub enum Release<F> { HostComplete(HostContract), After(F) }
/// The documented waits a `HostComplete` release relies on, each pinned by a test: `GpuBackend` ends every call
/// with a wait for `S_trk` (A2's `finish`, removed by E1); `Encoder::encode` returns after its stream was waited for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostContract { TrackerStepReturned, StillEncodeReturned }
/// thiserror messages: "the frame pool is full", "the ring is closed", "the track stage made no progress
/// within ..", "the card: ..".
pub enum RingError { Busy(String), Closed, Stalled(Duration), Device(String) }
/// Tickets the track side finished; the clock of `T_dec`'s stall bound restarts at each.
pub struct Progress(AtomicU64);

/// The writer's half (owned by `T_dec`).
pub struct Ring<M: SlotMemory> { /* Arc<Shared<M>> */ }
/// The releasing half (owned by `T_trk`): only `Lease::release` and `close` reach the shared state through it.
/// Its drop closes the ring.
pub struct Releaser<M: SlotMemory> { /* Arc<Shared<M>> */ }
/// A slot being written: the sink converts into `buf`, then turns it into a lease.
pub struct Writing<M: SlotMemory> { /* id, size, buf: Option<M::Buf>, Arc<Shared<M>> */ }
/// A shown frame held by a ticket; the buffer travels with it.
pub struct Lease<M: SlotMemory> { /* id, size, buf: Option<M::Buf>, Arc<Shared<M>> */ }

impl<M: SlotMemory> Ring<M> {
    /// Allocates the base slots of `size` (admission, 4.4); fails with `Busy` when the pool refuses.
    pub fn new(memory: Arc<M>, base: usize, size: FrameSize, progress: Arc<Progress>)
        -> Result<(Self, Releaser<M>), RingError>;
    /// The slot count W asks for now (growth and shrinking: 4.4).
    pub fn set_target(&self, slots: usize);
    /// Inside the display callback, once per shown frame: a free slot of `size`, after `order_writer_after`
    /// with its fences. Waits until a slot is free (or growth within the target succeeds), the ring closes,
    /// `halt` fires (polled every `POLL`), or `Progress` has not moved for `stall`. A slot of a new size the
    /// cap refuses is retried within `BUSY_BOUND`, then `Busy`.
    pub fn take(&self, size: FrameSize, stall: Duration, halt: &Halt) -> Result<Writing<M>, RingError>;
    /// Wakes every waiter; later `take` answers `Closed`, a later `release` retires the slot.
    pub fn close(&self);
    pub fn stats(&self) -> RingStats;
}

impl<M: SlotMemory> Writing<M> {
    pub fn buf_mut(&mut self) -> &mut M::Buf;
    /// The convert is complete on the card: the slot becomes a lease. A drop without it (a convert error)
    /// frees the slot with no fence.
    pub fn shown(self) -> Lease<M>;
}

impl<M: SlotMemory> Lease<M> {
    pub fn id(&self) -> SlotId; pub fn size(&self) -> FrameSize; pub fn buf(&self) -> &M::Buf;
    /// Records one more reader's end (the still on `T_dec`, the tracker on `T_trk`).
    pub fn add_reader(&mut self, release: Release<M::Fence>);
    /// Back to the ring: free with its fences, or retired when the ring is above its target, of an old size,
    /// or closed.
    pub fn release(self);
    // Drop without `release` (a stop, a panic unwinding): the slot is retired, never reused, freed at teardown.
}

impl<M: SlotMemory> Releaser<M> { pub fn close(&self); }
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RingStats { pub slots: usize, pub free: usize, pub held: usize, pub target: usize, pub bytes: usize,
                       pub bytes_peak: usize, pub growth_refused: u64 }

/// Bytes of one shown frame of `size`: what admission and the memory legs count per slot.
pub const fn rgb_bytes(size: FrameSize) -> usize;
```

The production `SlotMemory` is `card::GpuSlots { frames: FramePool, prep: Arc<Stream> }`: `alloc` is
`FramePool::alloc(bytes, &prep)` (stream-ordered pool, charged to the engine's cap; `AllocError::Cap` becomes `Busy`);
`Fence` is `gpu_frame::Event`; `order_writer_after` is `prep.wait_event(e)` per fence (`cuStreamWaitEvent`).
The buffer is a `DeviceBuf`, freed on `S_prep` when dropped (`cuMemFreeAsync` semantics: freed when the stream's
preceding work completes, CUDA Programming Guide 4.3).

**No CUDA call under the ring's lock.** `take` reserves a slot (or a growth or new-size placeholder) under the lock
and calls `order_writer_after` or `alloc` after unlocking; `release` and `set_target` detach a buffer to retire under
the lock and drop it (`cuMemFreeAsync` from `PoolAlloc::drop`, on `T_trk` for a release) after unlocking. The model
test's mock `SlotMemory` asserts the lock is not held in any of its calls (9.2 test 4).

### 3.2 States of a slot

```text
          alloc (base at admission | growth to target | a new size)
 Absent ───────────────────────────────────────────────► Free{fences}
   ▲                                                       │ take (sink, may wait): order_writer_after(fences)
   │ teardown or shrink:                                   ▼
   │ order_writer_after(fences), drop buf on S_prep     Writing ── convert error ──► Free{}
   │                                                       │ convert synced: shown()
   │                                                       ▼
 Retired{fences} ◄── release above target, old size, ── Held{readers}  (in a ticket: T_dec, channel, T_trk)
   ▲                 or after close                        │ release(): readers' fences
   └──── Lease dropped without release (stop, unwind) ──── │──────────────► Free{fences}
 (a Retired slot from a drop keeps its buffer until Ring::drop, which runs after T_trk joined)
```

Rules, each a test (section 9.2):

1. A slot is written only after `order_writer_after` received every `After` fence of its last release; `HostComplete`
   releases carry none because their reader already finished on the host.
2. **`take` runs inside the display callback, once per shown frame, and may wait** (bounded by the stall bound,
   polling `halt`). The frame is then converted, submitted, its still encoded and its ticket sent before the
   callback returns. However many frames one `cuvidParseVideoData` call shows (the guide bounds none, 4.1.2: an
   IDR's reorder backlog, a sample of several access units, C2's display delay, the flush), memory is bounded by
   the target alone. Plan 06's review (finding 10(a)) forbade waiting in the callback; none of its reasons holds:
   - only `T_dec` takes the decoder's `Core` mutex (`run`, the callbacks, `Drop`, through `Events::core` and `lock` in
     `session.rs`), and `T_trk` never touches the decoder;
   - `T_trk` frees slots by consuming tickets already sent, and every earlier frame of the call was ticketed before
     this wait, so the wait never depends on a frame not yet ticketed (no deadlock, even with a ring of one slot);
   - a panic in a callback is `VideoError::Sink`, a fault (v8-video-robust: `session.rs` `panicked`, `ffi.rs`
     `guarded`).
3. A size change (new sequence, other crop) allocates one slot of the new size inside the callback and retires the
   old-size slots as they are released, so old and new coexist until then (`RingStats::bytes_peak` counts it); a
   new-size slot the cap refuses is retried within `BUSY_BOUND`, then `Busy`.
4. `close` (from either half, and `Releaser`'s drop) wakes `take`; `take` after `close` answers `Closed`.
5. Teardown: `Ring::drop` runs on `T_dec` after the scope joined `T_trk`, after the decoder was dropped. It calls
   `order_writer_after` with every remaining fence, then drops every buffer on `S_prep`. Since the free is
   stream-ordered after those waits, no reader can see freed memory.

**The sink latches its first error.** NVDEC propagates a callback's failure through `cuvidParseVideoData` (4.1.2)
but does not say later display callbacks of the call stop, and `Core::show` calls the sink for each. After its first
`Err` the sink answers that error at once on every later callback of the call, without touching the ring, the
arena or the models.

### 3.3 The DCF learn synchronize: kept in D1, replaced in E1

A2 kept `learn`'s final `finish()` and the localize read's wait, so every `GpuBackend` call has finished reading the
frame when it returns (module doc of `gpu_track/src/dcf/device.rs`). D1 relies on it explicitly: `T_trk` releases the
tracker's use as `Release::HostComplete(HostContract::TrackerStepReturned)`, and a test pins the contract (a stub
backend that returns before its simulated read completes must make the race test fail; section 9.2). D1 changes no
file of `gpu_track`. The contract is tied to the backend, not unconditional: `TrackCard::release_of_step` requires
`Self::Backend: HostCompleteStep`, a `frame_engine` marker trait implemented for `GpuBackend` and `CpuBackend`
only, so a backend that stops syncing (E1) cannot keep the variant by accident. `FrameView` is `Copy` with no
lifetime, so the view is built and stepped inside one borrow, `step_with(&lease, ..)`. This deviates on purpose from
06a card D1 step 4 ("records the slot's last-use event"); the coordinator records the acceptance in 06a.

E1 then replaces the synchronize without touching the ring: `VisualBackend` gains `fn release_fence(&mut self) ->
Result<Self::Fence, Self::Error>` (an event recorded on `S_trk` after the frame's last kernel; `learn` ends without
`finish`); the pinned upload block becomes two blocks used in turn, each with a "copied" event the host waits for
before rewriting it (CUDA Programming Guide 2.5.2: an asynchronous copy reads the pinned buffer when it runs); the
analyser releases with `Release::After(fence)`; `T_trk` calls `release_fence` once more at the end and on any stop,
so teardown has a fence for everything `S_trk` queued; and a poison guard in test builds writes `0xA5` into a
released slot right after its declared fences, so a reader the analyser forgot to fence fails the replay comparison.

### 3.4 Memory per slot and per video

Coded sizes: 1080p H.264 is coded 1920x1088; 4K 3840x2160. Decoder surfaces are before pitch alignment.

| Part | 1080p | 4K | Count per video |
|---|---|---|---|
| Ring slot, `3 * w * h` of the shown size | 6,220,800 B (5.93 MiB) | 24,883,200 B (23.73 MiB) | base 3; W 2: 5 slots; W 4: 9 slots (plan 06 2.5); `BASE_SLOTS` with the visual tracker off |
| A size change | old and new slots | | until the old slots are released |
| Object input slot (arena), 640 x 640 x 3 | 1,228,800 B | same | one per detector frame in flight (at most W) |
| Face input slot (arena), side `FaceSpec::input_size` (640 today) | 1,228,800 B | same, plus tiles if adopted | one per pass per detector frame in flight |
| Weight cache (`kernels.rs` `WEIGHT_CACHE_BYTES`), from the frame pool | 2 MiB | 2 MiB | one |
| Decoder surface, NV12 (8-bit), coded size | 3,133,440 B | 12,441,600 B | `min_num_decode_surfaces` (`session.rs`) plus C2's delay surfaces |
| Decoder surface, P016 (10-bit), coded size | 6,266,880 B | 24,883,200 B | as above |
| Decoder charge | admission: 8 surfaces x NV12 at the container size rounded up to 16 rows [P]; at the first frame: `decode_surfaces` x the frame's format at coded size | | one; NVDEC's surfaces sit outside `FramePool`, so the charge is the only thing keeping them under the cap |
| Events | `E_dec` one per session, `E_in` per detector frame, alive until the consumers ran | | |
| E1 only | a second pinned upload block, as A2's one block | | one |

At the first frame of each sequence the sink trues the charge to `decode_surfaces` (commit 3) at the frame's coded
size and format: a reduction is given back at once, a refused top-up is retried within `BUSY_BOUND`, then `Busy`.
The decoder is allocated by then, so the cap can be overrun by one video's difference until that frame; the memory
legs measure estimate against real per codec and depth. At W 1 a 1080p 8-bit video holds 3 slots (17.8 MiB), 2.3 MiB
of inputs and the 2 MiB weight cache besides its decoder surfaces. The memory legs (9.3) report each part, so the
45 MiB slope is checked part by part; F3 (NV12 slots) is the fallback if it fails.

## 4. The stages (`video/stage.rs`)

### 4.1 Types and functions

```rust
/// Polled with this period by every wait of a stage: the bound on how late a cancel is seen.
pub const POLL: Duration = Duration::from_millis(20);
/// Total retry time for a busy card (frame pool, input arena, model queue), then UNAVAILABLE (e2e 2).
pub const BUSY_BOUND: Duration = Duration::from_secs(30);
pub const STALL_MARGIN: Duration = Duration::from_secs(5);
/// Plan 06 section 2.5: W = clamp(ceil(LOOKAHEAD_TARGET_BATCH / active videos), 1, MAX_DETECTOR_FRAMES_AHEAD).
pub const LOOKAHEAD_TARGET_BATCH: u32 = 4;
pub const MAX_DETECTOR_FRAMES_AHEAD: u32 = 4;
pub const BASE_SLOTS: usize = 3;

/// `T_dec`'s bound on a slot or channel wait, measured since `T_trk` last finished a ticket: past `T_trk`'s own
/// worst case for one ticket (one answer wait, then a send), so it fires only when `T_trk` is stuck.
pub fn stall_bound(idle: Duration) -> Duration { CALL_TIMEOUT + BUSY_BOUND + idle + STALL_MARGIN }

/// How a run ended other than by finishing (moved here from service.rs, plus `Busy`).
pub enum Stop { Cancelled, ClientGone, Idle, Draining { resume_s: f64 }, Busy(String),
                Stopped, Refused(Refusal), Fault(String) }
pub struct Halt { /* Arc<{ first: Mutex<Option<StopCause>>, external: Box<dyn Fn() -> Option<StopCause> + Send + Sync> }> */ }
impl Halt {
    /// `external` reads the cancel flag and the drain's force stop through `Arc` clones (today borrowed as
    /// `&SlotGuard` and `&Shared` in `service.rs` `stopped`; D1 makes them `Arc`s), so the box is `'static`.
    pub fn new(external: Box<dyn Fn() -> Option<StopCause> + Send + Sync>) -> Self;
    /// Records `cause` if none is recorded yet; true when it was the first.
    pub fn stop(&self, cause: StopCause) -> bool;
    /// `Err(StageError::Halted)` once any cause is recorded or an external flag is set.
    pub fn check(&self) -> Result<(), StageError>;
    /// The external cause when a flag is set, else the first recorded one: a fault the stop itself caused (a
    /// model shut down under a drain answers `Unavailable`) never hides the cancel or the force stop.
    pub fn cause(&self) -> Option<StopCause>;
}
/// `Stop` without the drain's resume time, which only the track side knows (`WindowBuilder::resume_s`).
pub enum StopCause { Cancelled, ClientGone, Idle, Draining { resume_s: f64 }, Busy(String), Stopped,
                     Refused(Refusal), Fault(String) }
/// thiserror messages: "the run was halted", "the card is busy: ..", the fault's text.
pub enum StageError { Halted, Busy(String), Fault(String) }
/// One shown frame as the decode stage numbered it.
pub struct Shown { pub seq: u64, pub t_s: f64, pub geometry: Geometry, pub detect: bool, pub decode_errors: u32 }

/// What the decode stage hands the track stage for one frame: `slot` is `None` on a frame the track side does
/// not read (the visual tracker off), `answers` on a frame with no detector run.
pub struct Ticket<M: SlotMemory> { pub shown: Shown, pub slot: Option<Lease<M>>, pub answers: Option<Answers>,
                                   pub still: StillOutcome, pub jpeg: Vec<u8> }
pub enum Flow<M: SlotMemory> { Frame(Ticket<M>), End(EndOfStream) }
pub struct EndOfStream { pub trailing_errors: u32, pub last_error: Option<VideoError> }
/// One model call's answer in flight: the result's `oneshot::Receiver` and a cancel `oneshot::Sender`.
/// Dropping it drops the cancel sender; the task then stops (below). It never aborts the task.
pub struct Answer { /* result: oneshot::Receiver<Result<Vec<OutputTensor>, CallError>>, cancel: oneshot::Sender<()> */ }
/// The calls of one detector frame and what settling them needs (letterbox, face passes).
pub struct Answers { pub objects: Answer, pub faces: Vec<Answer>, pub canvas: detect::Canvas, pub face_calls: Vec<faces::DetCall> }
impl Answers {
    /// Every answer of the frame in one `block_on` (a join under one timeout of `bound`, polling `halt`): one
    /// blocking call, counted once in `StageClock::blocking`.
    pub fn wait_all(self, bound: Duration, halt: &Halt) -> Result<Answered, StageError>;
}
pub struct Answered { pub objects: Vec<OutputTensor>, pub faces: Vec<Vec<OutputTensor>>, /* canvas, face_calls */ }
/// A model call that owns its input slot; `ready` is the frame's `E_in`.
pub struct OwnedCall { pub model: String, pub input: InputSpec, pub slot: InputSlot,
                       pub outputs: &'static [&'static str], pub turn: CallTurn, pub ready: Arc<dyn EventHandle> }
/// The models as the video submits them (replaces `ModelCalls` in the video tree).
pub trait VideoCalls: Send + Sync + 'static {
    /// Spawns the call on `runtime`; retries `CallError::Overload` after its hint within `BUSY_BOUND`,
    /// with a fresh `Handoff::of(ready)` per attempt.
    fn submit(self: Arc<Self>, call: OwnedCall, runtime: &Handle) -> Answer;
}
impl<D: gpu_runtime::DeviceBackend> VideoCalls for InProcess<D> where D::Buffer: Sync { /* infer_after */ }

/// The decode side of one video (`T_dec`): the decoder's sink. Each shown frame is ticketed inside its display
/// callback (3.2 rule 2); the sink latches its first error (3.2). It owns the `Ring` and the ticket `Sender`.
pub trait DecodeStage: FrameSink + Send {
    /// The end of the stream; sends `Flow::End`.
    fn end(&mut self, end: EndOfStream) -> Result<(), StageError>;
}
/// The track side of one video (`T_trk`). It owns the `Releaser` and the ticket `Receiver`.
pub trait TrackStage: Send {
    /// The next frame's observation in display order, or the end. Bumps `Progress` per finished ticket.
    fn next(&mut self) -> Result<Next, StageError>;
}
pub enum Next { Frame { obs: FrameObs, still: StillOutcome, jpeg: Vec<u8> }, End(EndOfStream) }
/// Both halves of a video, joined by a bounded channel private to them.
pub struct StagePair { pub decode: Box<dyn DecodeStage>, pub track: Box<dyn TrackStage> }
/// The generic halves over a card (`F: FrontCard`, `T: TrackCard`), what `EngineAnalysers::create` builds.
pub fn stages<F, T>(front: F, track: T, setup: StageSetup) -> Result<StagePair, AnalyseError>
where F: FrontCard, T: TrackCard<Memory = F::Memory>;
pub struct StageSetup { pub config: Arc<AnalyserConfig>, pub want_faces: bool, pub container: FrameSize,
                        pub rotation_deg: i32, pub schedule: StillSchedule, pub halt: Halt, pub idle: Duration,
                        pub active_videos: Arc<dyn Fn() -> u32 + Send + Sync>, pub runtime: Handle }
```

**The ticket channel** is `crossbeam_channel::bounded(cap)` (0.5.17, already a workspace dependency) with
`cap = MAX_DETECTOR_FRAMES_AHEAD * (interval + 1) + 1`, the largest ring target, so the slot wait and the channel
wait bound `T_dec` alike. `T_dec` sends with `send_timeout(POLL)` in a loop that checks `halt` and the stall bound;
`T_trk` receives with `recv_timeout(POLL)` and checks `halt`. Dropping either end disconnects it, and a receiver
still gets the messages sent before (crossbeam docs, "Disconnection"); the poll covers the external flags.

**An `Answer` is cancelled, never aborted.** `Pending::drop` waits up to `DRAIN_BOUND` on `Flight`, a `Condvar`
(`models/in_process.rs`), which must not run on a runtime worker. So the call's task `select!`s the call's future
against the cancel receiver; on cancel it moves the future and the `OwnedCall` into `tokio::task::spawn_blocking`
and drops them there, the future first (a queued job is removed, a running unit is waited for) and the slot second,
behind the gate of v8-arena-release's rule. On every path, finished or cancelled, the task drops the future before
the slot (the field order of `OwnedCall` and the task's locals pin it), so the range is never free while a model
copies from it.

### 4.2 The card traits (`video/analyser.rs`, replacing `Pixels` and `Analyser`)

```rust
/// The card on the decode side.
pub trait FrontCard: Send + 'static {
    type Memory: SlotMemory;
    fn memory(&self) -> Arc<Self::Memory>;
    /// Inside the display callback: the shown frame of `frame` (crop of `geometry`, turned) into `into`, after
    /// `S_prep` waited for `frame.ready_event`; complete on the card when it returns (the session unmaps next).
    fn convert(&mut self, frame: &DecodedFrame, geometry: &Geometry,
               into: &mut <Self::Memory as SlotMemory>::Buf) -> Result<(), AnalyseError>;
    /// Writes every call's input from `from` (fill in the pad bands only, then the resamples), records one
    /// event and submits each call by hand-off. Never waits for an answer.
    fn submit(&mut self, from: &Lease<Self::Memory>, calls: &[DeviceCall<'_>], halt: &Halt)
              -> Result<Vec<Answer>, StageError>;
    /// The still of `from`; host-complete on return.
    fn encode_still(&mut self, from: &Lease<Self::Memory>, halt: &Halt) -> Result<Vec<u8>, AnalyseError>;
}
/// The card on the track side.
pub trait TrackCard: Send + 'static {
    type Memory: SlotMemory;
    type Backend: VisualBackend<Error: std::fmt::Display> + Send;
    fn backend(&mut self, params: DcfParams) -> Result<Self::Backend, AnalyseError>;
    /// The tracker's view of a held slot (`FrameView::from_device` on the card: the lease keeps the slot
    /// allocated and unwritten for the length of the step, which is that constructor's safety contract).
    fn view(&self, slot: &Lease<Self::Memory>) -> <Self::Backend as VisualBackend>::Frame;
    /// How the tracker's reads of the slot just stepped end: `HostComplete(TrackerStepReturned)` in D1 (3.3).
    fn release_of_step(&mut self) -> Release<<Self::Memory as SlotMemory>::Fence>
    where Self::Backend: HostCompleteStep;
}
pub trait PixelsFactory: Send + Sync {
    type Front: FrontCard;
    type Track: TrackCard<Memory = <Self::Front as FrontCard>::Memory>;
    fn open(&self, rotation_deg: i32) -> Result<(Self::Front, Self::Track), AnalyseError>;
}
```

`VideoAnalyser<P>` splits along the same line: the cadence (`frame_no % (interval + 1)`, C1's rule), the canvases
(`object_canvas`, `faces::detector_calls`) and the still decision move to the decode half; `detect_objects` /
`detect_faces` become "settle the `Answered`" on the track half; `step`, `observation`, `detection`, `clamp_box` stay
there unchanged. `Card<M: ModelCalls>` becomes `Card<C: VideoCalls>`; `CardParts` gains `calls: Arc<C>`.
`Analysers::create(&self, request, info: &StreamInfo, halt: Halt) -> Result<StagePair, AnalyseError>` replaces the
`Box<dyn Analyser>` factory; `labels` and `max_shadow_tracking_age` stay.

### 4.3 The decode loop and the track loop (`video/service.rs`)

`analyse` keeps its opening (source, decoder, `WindowBuilder`, seek) and then:

```text
let StagePair { decode, track } = pair;                      // both moved into the scope, never borrowed
std::thread::scope(|s| {
    trk = Builder::new().name("video-trk-<n>").spawn_scoped(s, move || {
        let mut track = track;                               // owns the Receiver and the Releaser
        let _guard = StageGuard::new("track", &halt, &ring_closer);   // declared after: drops first
        track_loop(&mut track, builder, outbox, &halt)
    })
    {
        let mut decode = decode;                             // owns the Sender and the Ring
        let _guard = StageGuard::new("decode", &halt, &ring_closer);
        decode_loop(&mut decode, source, decoder, &halt)     // Run::pump's loop, moved, plus decode.end(..)
    }                                                        // Sender dropped here on Ok, Err and unwind alike
    trk.join(): Err(panic) -> the cause is already recorded by the track guard; the payload goes to the log
})
```

`StageGuard`'s `Drop` runs on a return, an `Err` and an unwind: it records `Fault("the <stage> stage panicked")`
when `std::thread::panicking()` (an `Err` recorded its own cause first), then closes the ring; the stage's channel
end drops right after. So a stage that dies wakes the other within `POLL` (a disconnect, or `Closed` in `take`). A
panic on `T_dec` outside the callback unwinds through the scope, which joins the woken `T_trk` and then propagates
it to the robust lane's `catch_unwind` in `run_video`.

`decode_loop` is `Run::pump`'s loop: the sink does the per-frame work in its callbacks, `decode`/`flush` return its
latched error, and the loop maps an error to `halt.cause()` when one is recorded (the cause wins over the error
`decode` returned), else as `Run::pump` maps it today. Its "damaged picture, go on" test reads `halt.cause().is_none()`.

`track_loop` owns the `WindowBuilder` and the `Outbox`; per `Next::Frame` it calls `add_frame` and sends (draining
and idle checks unchanged); on `Next::End` it applies the robust lane's end rules (refusal of a video with no frame,
`last_error`, trailing decode errors on the last window) and sends the last window. `Outbox::send` becomes a loop of
`block_on(timeout(POLL, tx.reserve()))` steps that checks `halt` between steps and keeps the total `idle` bound
(tokio `mpsc::Sender::reserve`; the permit then sends without waiting), so a cancel is seen within `POLL` while a
client reads slowly. `run_video`'s mapping gains `Stop::Busy(what) -> Status::unavailable("the card is busy: {what}")`,
with no "resume at" (section 5).

### 4.4 Look-ahead, admission and growth

- **W** is read before every detector frame from `active_videos()` (the admission snapshot's running count, an
  existing `Admission::snapshot`), and `ring.set_target(W * (interval + 1) + 1)`, or `BASE_SLOTS` with the visual
  tracker off (2). The ring and the channel bound how far `T_dec` runs ahead; a video can hold at most W detector
  frames, so at most W calls per model, in the queues.
- **Admission by bytes.** `stages()` builds the ring with `BASE_SLOTS` slots of the stream's shown size and holds a
  `DeviceCap::charge` for the decoder estimate (3.4) for the run. When `BASE_SLOTS * slot_bytes + charge` exceeds
  `DeviceCap::limit()` the video can never fit: the call ends at once with `Fault` (INTERNAL), which the job counts.
  Otherwise a refusal is retried within `BUSY_BOUND` (the request's slot is held meanwhile), then the call ends
  `Busy`. `video/slots.rs` is not changed: the byte budget is the pool's cap, which photos share.
- **Growth is optional.** `set_target` above the current size allocates lazily inside `take`; a `Busy` refusal
  keeps the size and is counted (`RingStats::growth_refused`), never an error: `take` then waits for a release.
  Shrinking retires slots as they are released.

### 4.5 Stills: one owner

`StillSchedule` leaves `WindowBuilder` (`sampling.rs`: `schedule` field and `wants_still` deleted) and lives in the
decode half. On a detector frame (`Shown::detect`, the "inferred" of today) `T_dec` asks `due(t_s, true)`, encodes
from the slot, settles with `stills::settle`, and calls `taken`/`skipped` at once, so the next decision sees the
outcome exactly as today (the schedule depends only on media time, the detector-frame flag and earlier outcomes).
`WindowBuilder::add_frame(frame, outcome, jpeg)` keeps the window counters and the `WINDOW_MAX_STILLS` close; it
attaches the frame's boxes to the JPEG, so the still still carries the boxes of its own frame. `closed` is only
reached after `finish` or `refuse`, when the decode half has stopped, so no second copy can disagree. A still whose
encoder does not come free within `BUSY_BOUND` is `Skipped` and logged (e2e 23); `Shelf::with` gains a `halt`
argument (its wait polls it) and a guard that returns the encoder (or decrements `made`) when `use_it` panics.

## 5. Failure and cancellation

| Where | What | Cause recorded | Answer |
|---|---|---|---|
| admission | base slots plus decoder charge above `DeviceCap::limit()` | `Fault` | INTERNAL (counted by the job) |
| admission | base slots refused by the cap past `BUSY_BOUND` | `Busy` | UNAVAILABLE "the card is busy" |
| sink (callback) | no slot or channel room while `Progress` stood still for the stall bound | `Fault` ("the track stage stalled") | INTERNAL |
| sink | a new-size slot, an input slot or a charge top-up refused past `BUSY_BOUND` | `Busy` | UNAVAILABLE "the card is busy" |
| sink | convert or event error | `Fault` | INTERNAL |
| sink | called again after its error in the same call | none: the latched error, ring untouched | |
| sink | panic | the robust lane's `panicked` -> `VideoError::Sink` -> `Fault` | INTERNAL, never `video_corrupt` |
| `T_dec` | damaged picture or sample | counted (robust, while `halt.cause()` is `None`), the video goes on | window counters |
| `T_dec` | panic outside the callback | the decode guard: `Fault`; the robust lane's `catch_unwind` in `run_video` | INTERNAL |
| answer | `Overload` past `BUSY_BOUND` (retried in the task) | `Busy` | UNAVAILABLE "the card is busy" |
| answer | `Unavailable` while an external flag is set | the external cause (`Halt::cause` precedence) | CANCELLED / UNAVAILABLE "stopped" |
| answer | `Deadline`, `Unavailable`, `Model` otherwise | `Fault` | INTERNAL |
| `T_trk` | tracker error, settle error, `seq` gap | `Fault` | INTERNAL |
| `T_trk` | panic | the track guard: `Fault`, ring closed, receiver dropped | INTERNAL |
| outbox | closed / no read within `idle` (polled) / draining after a window | `ClientGone` / `Idle` / `Draining` | none / DEADLINE_EXCEEDED / UNAVAILABLE |
| external | `Cancel` / drain grace over | `Cancelled` / `Stopped` | CANCELLED / UNAVAILABLE |

A stall timeout with a cause already in `Halt` answers that cause; "stalled" is only for a `T_trk` that neither
progressed nor stopped.

**`Busy` is not a drain.** The job's client turns any status matching `resume at ([0-9]+(?:\.[0-9]+)?) s` into
`resume_at_s` (`src/clients/video_engine.py` `_RESUME_AT`), and the job treats that as a drain: no failure counted,
a 60 s wait, forever (`src/services/library/video/analyse_job.py` `_backoff`). So `Busy` answers `UNAVAILABLE "the
card is busy: <what>"` with no resume time, which the job counts and bounds by `BACKOFF_S` (9.2 test 15 pins the
text). None is needed: the next call starts at `library_videos.analysed_to_s`, and `_Window` stores the open
window's stills only at window end, so stills sent again are not stored twice (only analysed again).

**On any stop.** The stage that sees it records the cause in `Halt`, its guard closes the ring and its channel end
drops; the other stage sees it within `POLL` and returns (4.3). Tickets still in the channel are dropped by the receiver's drop: each
`Answer` cancels its task (the call's future dropped on `spawn_blocking`, 4.1), each arena slot is released behind
`E_in` and its model's read, each `Lease` is retired. Then `T_dec` drops the decoder and the ring (rule 5 of 3.2).
Every pending call and every slot is released on every path; the service tests check it through `RingStats` and the
arena's `usage()`.

**Lock order.** The `Core` mutex (`T_dec` only) is outer; the ring's mutex is inner, held across no wait and no CUDA
call (3.1); `T_trk` takes only the ring's. Worst case, no cycle: `T_dec` waits in the callback for a slot, tickets
hold every slot, `T_trk` waits on an answer retrying `Overload` with the arena full behind the same model; the models
run without any of these locks, so answers arrive, `T_trk` releases and `T_dec` proceeds.

**Bounds.** `T_dec`'s slot and channel waits: `stall_bound(idle)` since `T_trk`'s last finished ticket, longer than
`T_trk`'s own worst case per ticket, so heavy model load and a slow client never trip it; input slots, new-size
slots, charge top-ups, stills: `BUSY_BOUND`; answers: `CALL_TIMEOUT + BUSY_BOUND` in one `wait_all`; outbox: `idle`
in `POLL` steps. Cancel latency on both threads: `POLL` plus the CUDA call in progress.

## 6. End of the video

`T_dec` reaches `Ok(None)` (or a cut-off tail, robust rules), calls `flush` (whose shown frames are ticketed in their
callbacks like any other), then `end(EndOfStream { trailing_errors, last_error })`. `T_trk` drains every ticket
before `End` (FIFO) and finishes as in 4.3, refusing a video with no decodable frame exactly as `Run::finish` does
today. E1 adds a last `release_fence`.

## 7. Bit identity: why the dumps stay equal

| Output | Today | D1 | Same because |
|---|---|---|---|
| shown pixels | convert into the one RGB buffer | convert into a ring slot | same kernel, same arguments |
| detector inputs | memset whole slot, resample, sync | memset pad bands, resample, event | the resample writes every byte of its window (test: whole-slot memset equals bands-only on letterbox, portrait, odd sizes) |
| detections | one frame per call, batch of 1 to N videos | up to W frames per video per batch | the tile choice is per served batch (`gpu_nn/src/net/tune.rs`, plan 12 F1) and cannot change a bit, so BI-1 holds; B2's per-image overflow rerun replaces the old whole-batch FP32 fallback (`Bound::overflowed`, now removed); FP16 legs assert the counter `op_frame_engine_model_fp16_reruns_total{model}` (images rerun in FP32) is 0, or read `Outcome::reran` of the session |
| tracker | frame order, same detections, same pixels | the same, on `T_trk` | FIFO tickets, `seq` check |
| stills | the frame's JPEG after tracking | before tracking, from the same slot | the JPEG depends on the pixels only; the schedule's inputs are unchanged |
| windows, track ends | `WindowBuilder` | the same calls in the same order | |

**The reference dumps** are cut once by the coordinator, with B2, v8-face-recall and C1 merged, at 1 video and
W 1 (FP16 with the overflow counter at 0, and once in FP32). Every arm (W 1, 2, 4 at 1 and 6 videos) compares to
that one reference; each FP16 device leg asserts the FP16-reruns counter stayed 0, else the leg runs in FP32. The stub
golden cannot see batch variance (the stub detectors are pure functions of their input), so these legs are the
only batch check. D1 cites B2's test only: D2's "batch 1 equals batch 8" is not a D1 prerequisite.

## 8. Timers (`video/metrics.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageName { Demux, Decode, Convert, Inputs, Submit, Still, Wait, Answers, Track, Windows, Send }
impl StageName { pub const fn label(self) -> &'static str; }  // "vdec.demux" .. "vtrk.send"

/// One thread's stage times for one run; `blocking` counts a host wait for the card (a synchronize, an answer
/// wait, a blocking read): the 06a "blocking calls per frame".
pub struct StageClock { /* [Duration; 11], [u64; 11], blocking: u64 */ }
impl StageClock {
    pub fn time<R>(&mut self, stage: StageName, f: impl FnOnce() -> R) -> R;
    pub fn blocking(&mut self);
    pub fn totals(&self) -> Vec<(StageName, Duration, u64)>;
}
/// One run's figures (serde): both clocks, frames, ring and arena peaks.
pub struct RunTotals { pub video_ref: String, pub frames: u64, pub detector_frames: u64,
                       pub stages: Vec<StageTotal>, pub blocking_dec: u64, pub blocking_trk: u64,
                       pub ring: RingStats, pub busy_retries: u64 }
pub struct StageTotal { pub stage: &'static str, pub seconds: f64, pub count: u64 }

/// Where the totals go at the end of a run (`ServiceConfig::on_run_end`): a debug log in the engine;
/// the gate rig appends JSON lines to `OP_GATE_METRICS_OUT`.
pub type RunSink = Arc<dyn Fn(&RunTotals) + Send + Sync>;
```

**No NVTX in D1.** cudarc 0.19.10's `nvtx` opens the shared library `nvToolsExt` (`cudakit-cudarc` `nvtx/sys/mod.rs`
`culib()`), which CUDA 12.9 removed from the toolkit (NVTX v2; 13.x ships only the header-only NVTX3: CUDA 12.9
release notes, and PyTorch issue #152756), so in our CUDA 13 images the ranges would always be off. cudakit 0.3.0
has no `nvtx` feature, and `frame_engine` may not name a cudakit crate (`scripts/codegen/check_layering.py`
`_banned_for`); D1 makes no layering exemption. The stage timers line up with an `nsys --trace=cuda,osrt` timeline
by thread (`video-trk-<n>` and the blocking thread). Ranges, if ever wanted, are a `gpu_frame` item over NVTX3 that
`nsys` injects into, not D1's.

D1 adds no Prometheus series: the video series are P7.5's (plan 05 section 1). `video_gate_device.rs` gains the
`vram_per_slot_parts` rows for ring slots, the size-change peak, arena inputs, the weight cache and the decoder
charge against the real surfaces, and a `vram_base_parts` leg; `scripts/research/video/video_prep_coco.py` runs
COCO val2017 through the video prep path (convert, letterbox, the object detector) for the F1 arms.

## 9. Tests

All lane tests are stub-driven and run with `scripts/dev/native_cargo.sh cargo test -p frame_engine --locked`; device
legs are written and listed "pending wave run" (06a section 1). Bounds are scaled down in the stub tests through
`StageSetup` and the stub card.

### 9.1 The stub card and the golden

- `StubSlots: SlotMemory` with host buffers and **simulated streams**: each stream is a worker thread executing
  queued closures in order; `SimEvent` is a completion flag set when the stream reaches it; `order_writer_after`
  enqueues a barrier on the simulated `S_prep`. This is the CUDA model the design relies on (in-order streams,
  cross-stream order only through events: CUDA Programming Guide 2.5.2, 2.5.7).
- `StubFront`/`StubTrack` over the existing analyser test scenes (`analyser/tests.rs` `Moving`, `CpuBackend`), with
  stub detectors whose answers are a pure function of the input bytes and whose completion order is scripted
  (reversed, interleaved across videos, delayed); a stub decoder that can show many frames in one call, report
  failed pictures (`decode_errors`) and keep calling display after an `Err`.
- **Commit 0 (red first for everything after):** today's path, single thread, on three scripted clips (still
  marks, a burst of shown frames at an IDR, a size change, a skipped-frame run with the visual tracker) and a clip
  with failed pictures: every `Observation`, every event and the window counters, serialized, committed as a golden
  fixture.

### 9.2 Lane tests (each seen red first)

1. Golden equality at windows 1, 2 and 4, at 1 and 3 stub videos, with answers completing out of order.
2. `T_dec` never holds more than the target (4.4) plus the old-size slots of a size change (`RingStats`).
3. **Ring race test.** 10,000 frames, seeded; the simulated tracker reads a slot with a random delay after its launch,
   checksums the slot at the start and at the end of its read; the ring must never let a convert into a slot change
   a checksum mid-read. Red proofs, run once and named in the commit message: a `SlotMemory` wrapper that drops the
   fences, and a stub backend that releases `HostComplete` before its simulated read ended; both must fail it.
4. **Ring model test** (proptest): random take, shown, add_reader, release, fence completion, set_target, size
   change, close and drop-without-release against a reference model; invariants: rule 1 of 3.2; slots at most the
   target plus old-size slots; a retired slot never returns; the mock `SlotMemory` is never called under the ring's
   lock; after teardown every buffer is gone and every fence went to `order_writer_after`.
5. **Callback wait.** A ring of one slot, a stub tracker that stalls and then resumes, one call that shows 20
   frames: all 20 ticketed in order, no extra slot, no fault.
6. **Cancel latency** at most `POLL + 50 ms` with `T_dec` waiting in the callback on a full ring, `T_trk` waiting on
   an answer, and `T_trk` blocked in `Outbox::send` to a client that does not read.
7. **Stage death.** A panic in the sink's submit path, in `T_dec` outside the callback and in `TrackStage::next`:
   the other stage returns within `POLL + 50 ms`, `Halt` holds `Fault` naming the stage, the call ends INTERNAL; a
   panic in the sink is not `video_corrupt`.
8. Cancel, drain, a client that stops reading, and a fault injected in each of: sink, answer, tracker, outbox:
   every lease, arena slot and `Answer` is released (`RingStats`, arena `usage()`, a counter of live stub calls at
   zero); the 18 service tests stay green over the real stage threads.
9. **Stop precedence.** A force stop that makes the stub submit fail `Unavailable` ends UNAVAILABLE "stopped", not
   INTERNAL.
10. **Stall bound.** Answers delayed to just under `CALL_TIMEOUT + BUSY_BOUND` plus a client that reads just inside
    `idle` (scaled): no fault; a `T_trk` that neither progresses nor stops: `Fault` "the track stage stalled".
11. **Answer drop.** Dropping `Answers` whose call is queued, and whose call is running (stub `Flight` held), never
    blocks a runtime worker (a current-thread runtime keeps serving another task), and the arena range is not
    issued again before the stub writer event and the stub read complete.
12. **Latch.** The stub decoder keeps calling display after the sink's `Err`: no slot taken, nothing converted.
13. Decode errors: the failed-pictures golden clip gives today's counters.
14. The still decision after a `Skipped` outcome, after `max_stills`, and on the last frame before `finish`.
15. Admission: base slots refused by the cap -> retried, then UNAVAILABLE "the card is busy"; base slots plus charge
    above `cap.limit()` -> `Fault` at once; growth refused keeps W; no `Busy` text matches the client's
    `resume at ([0-9]+(?:\.[0-9]+)?) s`.
16. Bands-only fill equals whole-slot fill (host reference of the letterbox geometry).
17. `Shelf`: a panic in `use_it` returns the encoder.

### 9.3 Device legs (pending wave run)

- `video_analyse_device`: dumps equal to the coordinator's one reference (section 7) on the 12 capture clips, at W 1,
  2, 4 and at 1 and 6 videos; each FP16 leg asserts the FP16-reruns counter is 0; once in FP32. Then the 91 clips'
  truth rows equal wave C's exactly, both clocks, both truths.
- `video_gate_device`: busy share, blocking calls per frame per thread (from `RunTotals`), events per frame from the
  profile; memory parts at 1, 6, 16 videos, 1080p and 4K, 8-bit and 10-bit.

## 10. Commits, in order (each measurable alone)

| # | Commit | Files | Proof |
|---|---|---|---|
| 0 | `test(video): pin today's observations and events on scripted clips` | `video/analyser/tests.rs`, golden fixture | golden written from today's code |
| 1 | `perf(video): submit the object and face calls of a frame together` (`OwnedCall`, `Answer` with cancel, `Answers::wait_all`, `VideoCalls`) | `video/{stage,card,analyser}.rs`, `engine/gpu.rs`, `video/wiring.rs` | golden equal; tests 11, 13; device dumps |
| 2 | `perf(video): hand detector inputs to the models by event` | `video/card.rs` | golden; one fewer `S_prep` sync per detector frame |
| 3 | `perf(video): order the convert after the decoder by event, not a host wait` | `gpu_video/src/session.rs` (`ready_event`, `decode_surfaces`, the module contract), `gpu_video/tests/nvdec_device.rs`, `frame_engine/tests/{video_gate_device,video_analyse_device}.rs`, `video/card.rs` | one fewer blocking call per frame; device tests wait on the event |
| 4 | `feat(video): a ring of shown frames released by fences, taken in the display callback` | `video/{ring,card,analyser}.rs` | tests 3, 4, 5, 12; golden |
| 5 | `refactor(video): the still schedule has one owner, the decode side` | `video/{sampling,analyser,service}.rs` | test 14; golden |
| 6 | `perf(video): decode and track stages on two threads` (guards, `Halt`, polled outbox) | `video/{stage,service,analyser,analysers}.rs` | tests 6 to 10; golden at W 1 |
| 7 | `perf(video): look ahead W detector frames, admit by bytes, grow optionally` | `video/{stage,ring,card}.rs` | tests 1, 2, 15 |
| 8 | `fix(video): busy waits then UNAVAILABLE, failed stills logged, pad bands only` | `video/{stage,card,stills}.rs` | tests 16, 17 |
| 9 | `feat(video): stage timers, run totals, memory and COCO legs` | `video/metrics.rs`, `tests/{video_gate_device.rs,video_rig/**}`, `scripts/research/video/video_prep_coco.py`, `tests/research_scripts/test_video_prep_coco.py` | dump written |

Commit 1 needs v8-arena-release merged (its slot release rides on that rule). Commit 5 precedes commit 6 because the
stage split needs the still decided on `T_dec`. Commits 1 and 2 run on today's single thread, so their gain is
measured before the stages exist (plan 05 VS3 a, b). Commit 3 lands after C2 merged (or folds into C2,
1.2); commit 7's charge true-up uses its `decode_surfaces` and keeps the admission estimate if commit 3 is
refused. Every commit runs the lane gates of 06a section 1.

## 11. Sources

- CUDA Programming Guide (CUDA 13.5, updated 31 Oct 2026, as fetched for plan 06): 2.5.2 (in-order streams; async
  copies need pinned memory), 2.5.7 (`cudaStreamWaitEvent`), 4.3 (`cudaFreeAsync` frees after preceding work).
- CUDA Runtime API, Event Management (CUDA 13): `cudaEventRecord` (the re-recording wording quoted in section 2 is
  on this page, not on `cudaStreamWaitEvent`'s), `cudaEventDestroy`. Driver API, "API synchronization behavior".
- NVDEC Video Decoder API Programming Guide (Video Codec SDK 13.0): 4.1.1 (`ulMaxDisplayDelay`, no recommended
  values), 4.1.2 (callbacks run synchronously inside `cuvidParseVideoData`, which propagates a callback's failure;
  the end-of-stream flush shows every pending picture), 4.2.2 (`ulNumOutputSurfaces`), 4.2.4 (the map blocks until
  decoded). `cuviddec.h` `CUVIDPROCPARAMS::output_stream` and the SDK's `NvDecoder` (syncs after the map).
- CUDA 12.9 Release Notes (NVTX v2, `libnvToolsExt`, removed from the toolkit); PyTorch issue #152756.
- Rust and crates at the pinned versions: `std::thread::{scope, panicking}`, `Builder::spawn_scoped`; crossbeam-channel
  0.5.17 (`bounded`, `send_timeout`, `recv_timeout`, disconnection); tokio `task::spawn_blocking`, `sync::oneshot`,
  `mpsc::Sender::reserve`, `Handle::block_on`; proptest 1.12; cudakit-cudarc 0.19.10 `src/nvtx/sys/mod.rs`; cudakit
  0.3.0 `[features]`.
- Ours: plan 06 sections 2.3 to 2.6 and 5.3; 06a cards A1, A2, B2, C1, C2, D1, E1, F3; the review of plan 06 (finding
  10, L4 concurrency), the end-to-end video review (items 2, 3, 5, 15, 16, 23, 24, 27) and the review of this note,
  all private scratch of the coordinator; the code named in each section, `src/clients/video_engine.py` and
  `src/services/library/video/analyse_job.py`.

# v0.8.0 plan 06b: the staged per-video pipeline (design note for lane D1)

Status: **design only; nothing here is built.** Written 9 Dec 2026 on `int/v080` at `eea1621d65` (after lane A1
merged) by lane v8-stages-design, as the note that [06a](06a_video_lanes_and_order.md) card D1 `v8-vp-stages` asks
for before D1 may code. It is to be reviewed by a second Opus reader against the code. It replaces plan 05's
`05a_video_pipeline_design.md`. The design, the budget and the parallelism figures are in
[plan 06](06_video_gpu_pipeline_plan.md) sections 2.2 to 2.6; this note does not repeat them.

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
| B2 (before D1) | one stream per model session, so a hand-off wait stalls only that model; per-image FP16 overflow rerun, so a frame's answer does not depend on its batch-mates | `gpu_nn/src/net/cuda/**` (lane worktree `v8-vp-sessions`) |
| v8-video-robust (before D1) | `FrameSink::decode_errors(count)`; `Run::pump` counts a damaged picture or sample and goes on; `ParserEvents::panicked` stores `VideoError::Sink`, so a panic is a fault; `run_video` under `catch_unwind` | `gpu_video/src/{session,ffi,error}.rs`, `video/service.rs` (lane worktree, commits up to `6837ec93ad`) |
| C1 (before D1) | the detector cadence, the expiry counted in detector frames, `MAX_FACES` 300 | `video/{settings,wiring,sampling}.rs`, `gpu_track` |

D1 moves code that these lanes wrote; it does not rewrite their rules. `Run::pump`'s error handling moves verbatim
into the decode loop (section 4.1); C1's cadence rule moves verbatim from `VideoAnalyser::observe` to the decode stage.

### 1.2 Files D1 needs beyond its 06a row (coordinator questions)

06a's row gives D1 the video tree, `frame_engine/Cargo.toml` and the video tests. The design needs four more edits,
each small; none is open in another lane once D1's start condition holds.

| File | Edit | Why | If refused |
|---|---|---|---|
| `frame_engine/src/engine/gpu.rs` | `video_parts()` also fills `CardParts::calls` with its `Arc<InProcess<CudaDevice>>` | the `ModelCalls` trait has no hand-off parameter (A1 merged only the `CallTurn`), and `Gpu::calls` is private | commit 2 keeps one `S_prep` synchronize per detector frame on `T_dec` |
| `frame_engine/src/video/wiring.rs` | `Card::new` loses its `calls` argument; `Resources::calls` is deleted | follows the row above | as above |
| `gpu_video/src/session.rs` | `DecodedFrame` gains `post_stream: u64` (the raw `CUstream` the map post-processed on); `Core::show` drops its `synchronize` | commit 3: the sink orders `S_prep` after `S_dec` on the card | commit 3 is dropped (one blocking call more per frame on `T_dec`) |
| `scripts/codegen/check_layering.py` | a `--crate-externals` row for `cudakit-cudarc` | the `nvtx` feature (section 8) | NVTX waits for the row |

`session.rs` is C2's file: commit 3 lands only after C2 merged, or is folded into C2's brief if C2 has not started.

## 2. Threads, streams, and the frame's path

Two threads per video. `T_dec` is the existing `spawn_blocking` thread of `run_video`; `T_trk` is a scoped thread
(`std::thread::Builder::spawn_scoped`, named `video-trk-<n>` so nsys shows it) inside `std::thread::scope`, which
joins it before `run_video` answers ("all threads spawned within the scope that haven't been manually joined will be
automatically joined", `std::thread::scope` docs). **No new stream:** `S_dec`, `S_prep`, `S_trk`, the session streams
(B2) and the two shared encoder streams exist today.

| Work | Thread | Stream | Waits |
|---|---|---|---|
| `next_packet`, back-pressure wait, `decode`/`flush` | `T_dec` | host | the ring and the ticket channel, bounded, outside the callback |
| map (inside the callback) | `T_dec` | `S_dec` | `cuvidMapVideoFrame` blocks until the picture is decoded (NVDEC guide 4.2.4) |
| convert into a ring slot (inside the callback) | `T_dec` | `S_prep` | `S_prep` waits on the card for `S_dec` (commit 3) and for the slot's fences; then **one** host wait for the convert, because `Core::show` unmaps the surface after the sink returns and `cuvidUnmapVideoFrame` is not stream-ordered |
| detector inputs, hand-off, submit (after `parse` returned) | `T_dec` | `S_prep` | none: one event recorded, the model streams wait on it on the card |
| still (due frames only) | `T_dec` | an encoder's stream | `Encoder::encode` returns after its stream was waited for (`gpu_frame/src/nvjpeg/encoder.rs`) |
| answers, settle, tracker, windows, send | `T_trk` | `S_trk` | one answer wait per detector frame (usually ready); the DCF's read and learn waits (A2); the event channel (`EVENT_QUEUE`) |

Per frame, with the visual tracker on (the shipped configuration), on a detector frame:

```text
T_dec   pump: ring.wait_free(1) ─► decoder.decode(packet, sink)                 after the call: for each shown frame
                 │ display callback (Core mutex held, catch_unwind)              │
S_dec            ├─ map ── post-process ──●E_dec                                │
S_prep           ├─ wait(E_dec) wait(fences of slot k) ─ convert ─► slot k      ├─ memset bands, resample x2 ─► arena a, b ─●E_in
T_dec            ├─ S_prep.synchronize()   (convert done; surface free)           ├─ submit(objects, a, Handoff(E_in))  ─► task
                 └─ push Shown{seq, slot k}; return; session unmaps             ├─ submit(faces,   b, Handoff(E_in))  ─► task
model streams                                                                   │     wait(E_in) D2D copy, graph ─●R_a ─●R_b  (Consumed)
encoder stream                                                                  ├─ [still due] encode(slot k), sync
                                                                                └─ tickets.send(Ticket{k, answers, still})
T_trk   recv(Ticket) ─► answers.wait() ─► settle ─► step_with(view(k)) ─► observation ─► windows ─► outbox
S_trk                                          localize: read (sync) ; learn (sync, until E1)
T_trk   lease(k).release(HostComplete(TrackerStepReturned))   [after E1: release(After(E_trk))]
arena a, b      InputSlot::release_after(handoff.slot_gate())  (R_a, R_b): no write into a before the model read it
```

**Ordering.** NVDEC calls the display callback in presentation order; the sink numbers shown frames (`seq`, only
frames with `pts >= 0`, as `Run::step` skips the others today) and `T_dec` sends tickets in that order on one FIFO
channel; `T_trk` takes them in order and faults on a gap (`seq != last + 1`). Answers belong to their ticket, so a
model finishing frame t+2 before frame t changes nothing. Window and track numbering therefore follow the same frame
order as today.

**Events per frame.** The convert's completion is a host `Stream::synchronize` on `S_prep` (no event).
`E_dec`: one event per frame (commit 3), `E_in`: one per detector frame, shared by every call of that frame (each
call gets its own `Handoff::of(Arc::clone(&e))`, so each has its own `Consumed`). Fences of a slot: none in D1
(section 3.3), one per frame after E1. `Stream::record` creates the event it records (`gpu_frame/src/cuda.rs`); a
reusable per-slot event (`cudaEventRecord` "may be called multiple times on the same event and will overwrite the
previously captured state"; `cudaStreamWaitEvent` waits on "the most recent call to cudaEventRecord", CUDA Runtime
API) is E1's choice if the wave's profile counts creates.

**Blocking calls per frame** (the 06a bar). `T_dec`: the map (by NVDEC's design) and the convert wait; the sync after
the map goes with commit 3. `T_trk`: the answer wait (detector frames), the DCF localize read and the learn wait: at
most 3, as card D1's "done when" requires; E1 removes the learn wait.

## 3. The ring of shown frames (`video/ring.rs`)

### 3.1 Types and functions

```rust
/// Index of a slot in one video's ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotId(u16);

/// Proof that a reader of a slot has finished, asked without waiting.
pub trait Fence: Send + Sync + 'static {
    fn is_complete(&self) -> bool;
}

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

/// How one use of a slot ended.
pub enum Release<F> {
    /// The reader's call waited for its own stream before it returned; the variant names the contract.
    HostComplete(HostContract),
    /// The reader's stream recorded `F` after its last read of the slot.
    After(F),
}

/// The documented waits a `HostComplete` release relies on (each has a test that pins it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostContract {
    /// `GpuBackend` ends every call with a wait for `S_trk` (A2's `finish`); removed by E1.
    TrackerStepReturned,
    /// `Encoder::encode` returns after its stream was waited for.
    StillEncodeReturned,
}

#[derive(Debug, thiserror::Error)]
pub enum RingError {
    #[error("the frame pool is full: {0}")]
    Busy(String),
    #[error("a decode call showed more than {0} frames")]
    Burst(usize),
    #[error("the ring is closed")]
    Closed,
    #[error("no slot came free within the bound")]
    Timeout,
    #[error("the card: {0}")]
    Device(String),
}

/// The writer's half (owned by `T_dec`).
pub struct Ring<M: SlotMemory> { /* Arc<Shared<M>> */ }
/// The releasing half (owned by `T_trk`): only `Lease::release` and `close` reach the shared state through it.
pub struct Releaser<M: SlotMemory> { /* Arc<Shared<M>> */ }
/// A slot being written: the sink converts into `buf`, then turns it into a lease.
pub struct Writing<M: SlotMemory> { /* id, size, buf: Option<M::Buf>, Arc<Shared<M>> */ }
/// A shown frame held by a ticket; the buffer travels with it.
pub struct Lease<M: SlotMemory> { /* id, size, buf: Option<M::Buf>, Arc<Shared<M>> */ }

impl<M: SlotMemory> Ring<M> {
    /// Allocates the base slots of `size` (admission, 4.4); fails with `Busy` when the pool refuses.
    pub fn new(memory: Arc<M>, base: usize, size: FrameSize) -> Result<(Self, Releaser<M>), RingError>;
    /// The slot count W asks for now; growth is tried lazily and a refusal keeps the size, shrinking drops
    /// slots as they are released.
    pub fn set_target(&self, slots: usize);
    /// Blocks `T_dec` until `free` slots exist (or can be allocated within the target), the ring is closed,
    /// `halt` fires, or `bound` passes. Polls `halt` every `POLL`.
    pub fn wait_free(&self, free: usize, bound: Duration, halt: &Halt) -> Result<(), RingError>;
    /// Inside the display callback: a free slot of `size`, or a spill slot; never waits. Calls
    /// `order_writer_after` with the slot's fences before handing it out.
    pub fn take(&self, size: FrameSize) -> Result<Writing<M>, RingError>;
    /// Wakes every waiter; later `take`/`wait_free` answer `Closed`.
    pub fn close(&self);
    pub fn stats(&self) -> RingStats;
}

impl<M: SlotMemory> Writing<M> {
    pub fn buf_mut(&mut self) -> &mut M::Buf;
    /// The convert is complete on the card: the slot becomes a lease.
    pub fn shown(self) -> Lease<M>;
    // Drop without `shown` (a convert error): the slot is free again with no fence.
}

impl<M: SlotMemory> Lease<M> {
    pub fn id(&self) -> SlotId;
    pub fn size(&self) -> FrameSize;
    pub fn buf(&self) -> &M::Buf;
    /// Records one more reader's end (the still on `T_dec`, the tracker on `T_trk`).
    pub fn add_reader(&mut self, release: Release<M::Fence>);
    /// Back to the ring: free with its fences, or dropped when the ring is above its target.
    pub fn release(self);
    // Drop without `release` (a stop, a panic unwinding): the slot is retired, never reused, freed at teardown.
}

impl<M: SlotMemory> Releaser<M> { pub fn close(&self); }
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RingStats { pub slots: usize, pub free: usize, pub held: usize, pub spill_peak: usize, pub target: usize, pub bytes: usize }

/// Bytes of one shown frame of `size`: what admission and the memory legs count per slot.
pub const fn rgb_bytes(size: FrameSize) -> usize;
```

The production `SlotMemory` is `card::GpuSlots { frames: FramePool, prep: Arc<Stream> }`: `alloc` is
`FramePool::alloc(bytes, &prep)` (stream-ordered pool, charged to the engine's cap; `AllocError::Cap` becomes `Busy`);
`Fence` is `gpu_frame::Event`; `order_writer_after` is `prep.wait_event(e)` per fence (`cuStreamWaitEvent`).
The buffer is a `DeviceBuf`, freed on `S_prep` when dropped (`cuMemFreeAsync` semantics: freed when the stream's
preceding work completes, CUDA Programming Guide 4.3).

### 3.2 States of a slot

```text
          alloc (base at admission | growth to target | spill)
 Absent ───────────────────────────────────────────────► Free{fences}
   ▲                                                       │ take (sink): order_writer_after(fences)
   │ teardown or shrink:                                   ▼
   │ order_writer_after(fences), drop buf on S_prep     Writing ── convert error ──► Free{}
   │                                                       │ convert synced: shown()
   │                                                       ▼
 Retired{fences} ◄── release while slots > target ───── Held{readers}  (in a ticket: T_dec, channel, T_trk)
   ▲                                                       │ release(): readers' fences
   └──── Lease dropped without release (stop, unwind) ──── │──────────────► Free{fences}
 (a Retired slot from a drop keeps its buffer until Ring::drop, which runs after T_trk joined)
```

Rules, each a test (section 9.2):

1. A slot is written only after `order_writer_after` received every `After` fence of its last release; `HostComplete`
   releases carry none because their reader already finished on the host.
2. `T_dec` calls `wait_free(1, ..)` before every `decode` and `flush`; inside the callback `take` never waits. A call
   that shows more frames than free slots gets **spill slots** (non-blocking `alloc`), at most `MAX_SPILL_SLOTS` per
   ring; a released slot above the target is retired, so spill memory lives only while those frames are in flight.
3. A size change (new sequence, other crop) retires the slot and allocates one of the new size.
4. `close` (from either half) wakes `wait_free`; `take` after `close` answers `Closed`.
5. Teardown: `Ring::drop` runs on `T_dec` after the scope joined `T_trk`, after the decoder was dropped and the local
   shown list was cleared. It calls `order_writer_after` with every remaining fence, then drops every buffer on
   `S_prep`. Since the free is stream-ordered after those waits, no reader can see freed memory.

**How many frames one call shows.** With `max_display_delay` 0 (`ffi.rs`), one packet usually shows one picture,
but an IDR can release every picture the parser held and `flush` shows the rest, up to the decoded picture buffer
(16 frames for H.264 and HEVC). One free slot before each call plus 16 spill slots covers every conforming stream;
more is `RingError::Burst`, an engine fault (`INTERNAL`), never `video_corrupt`. Spill allocations come from the
same capped pool, so a crafted stream costs at most 16 extra slots for the length of one call.

### 3.3 The DCF learn synchronize: kept in D1, replaced in E1

A2 kept `learn`'s final `finish()` and the localize read's wait, so every `GpuBackend` call has finished reading the
frame when it returns (module doc of `gpu_track/src/dcf/device.rs`). D1 relies on it explicitly: `T_trk` releases the
tracker's use as `Release::HostComplete(HostContract::TrackerStepReturned)`, and a test pins the contract (a stub
backend that returns before its simulated read completes must make the race test fail; section 9.2). D1 changes no
file of `gpu_track`.

E1 then replaces the synchronize without touching the ring:

1. `VisualBackend` gains `fn release_fence(&mut self) -> Result<Self::Fence, Self::Error>`: an event recorded on
   `S_trk` after the frame's last kernel; `learn` ends without `finish`.
2. The pinned upload block becomes two blocks used in turn, each with a "copied" event; before writing a block the
   host waits for its event (normally long complete). This keeps the guarantee the final sync gave the pinned block
   (CUDA Programming Guide 2.5.2: an asynchronous copy reads the pinned buffer when it runs, not when it is queued).
3. The analyser releases with `Release::After(fence)`; `S_prep` waits on it before the next convert into that slot.
4. At the end of the stream and on any stop, `T_trk` calls `release_fence` once more before it returns, so teardown
   has a fence for everything `S_trk` queued.
5. E1's poison guard: in test builds the ring's `SlotMemory` writes `0xA5` into a released slot right after its
   declared fences; a reader the analyser forgot to fence reads poison and the replay comparison fails.

### 3.4 Memory per slot and per video

| Part | 1080p | 4K | Count per video |
|---|---|---|---|
| Ring slot, `3 * w * h` | 6,220,800 B (5.93 MiB) | 24,883,200 B (23.73 MiB) | base 3; W 2: 5 slots; W 4: 9 slots (plan 06 2.5) |
| Spill slot | as a slot | as a slot | 0 at rest; at most 16 while one call shows a burst |
| Object input slot (arena), 640 x 640 x 3 | 1,228,800 B | same | one per detector frame in flight (at most W) |
| Face input slot (arena), side `FaceSpec::input_size` (640 today) | 1,228,800 B | same, plus tiles if adopted | one per pass per detector frame in flight |
| Events | `E_dec` per frame, `E_in` per detector frame, alive until the consumers ran | | |
| Decoder charge at admission (4.4) | 6 surfaces x 3,110,400 B = 18.7 MB | 6 x 12.4 MB (NV12) | one; a [P] estimate set against W0's measured 17 to 19 MiB |

At W 1 (four or more videos) a 1080p video holds 3 slots (17.8 MiB) plus 2.3 MiB of inputs: the plan 06 2.6 rows.
The memory legs of D1 (section 9.3) report each part from `RingStats` and the arena usage, so the 45 MiB slope is
checked part by part; F3 (NV12 slots) is the fallback if it fails.

## 4. The stages (`video/stage.rs`)

### 4.1 Types and functions

```rust
/// Polled with this period by every wait of a stage: the bound on how late a cancel is seen.
pub const POLL: Duration = Duration::from_millis(20);
/// Total retry time for a busy card (frame pool, input arena, model queue), then UNAVAILABLE (e2e 2).
pub const BUSY_BOUND: Duration = Duration::from_secs(30);
/// Plan 06 section 2.5: W = clamp(ceil(LOOKAHEAD_TARGET_BATCH / active videos), 1, MAX_DETECTOR_FRAMES_AHEAD).
pub const LOOKAHEAD_TARGET_BATCH: u32 = 4;
pub const MAX_DETECTOR_FRAMES_AHEAD: u32 = 4;
pub const BASE_SLOTS: usize = 3;
pub const MAX_SPILL_SLOTS: usize = 16;

/// How a run ended other than by finishing (moved here from service.rs, plus `Busy`).
#[derive(Debug)]
pub enum Stop { Cancelled, ClientGone, Idle, Draining { resume_s: f64 }, Busy { resume_s: f64 },
                Stopped, Refused(Refusal), Fault(String) }

/// The run's stop: the first cause wins; the external flags (cancel, the drain's force stop) are polled.
#[derive(Clone)]
pub struct Halt { /* Arc<{ first: Mutex<Option<StopCause>>, external: Box<dyn Fn() -> Option<StopCause> + Send + Sync> }> */ }
impl Halt {
    pub fn new(external: Box<dyn Fn() -> Option<StopCause> + Send + Sync>) -> Self;
    /// Records `cause` if none is recorded yet; true when it was the first.
    pub fn stop(&self, cause: StopCause) -> bool;
    /// `Err(StageError::Halted)` once any cause is recorded or an external flag is set.
    pub fn check(&self) -> Result<(), StageError>;
    pub fn cause(&self) -> Option<StopCause>;
}
/// `Stop` without the resume time, which only the track side knows (`WindowBuilder::resume_s`).
#[derive(Debug, Clone)]
pub enum StopCause { Cancelled, ClientGone, Idle, Draining { resume_s: f64 }, Busy(String), Stopped,
                     Refused(Refusal), Fault(String) }

#[derive(Debug, thiserror::Error)]
pub enum StageError {
    #[error("the run was halted")]
    Halted,
    #[error("the card is busy: {0}")]
    Busy(String),
    #[error("{0}")]
    Fault(String),
}

/// One shown frame as the decode stage numbered it.
#[derive(Debug, Clone, PartialEq)]
pub struct Shown { pub seq: u64, pub t_s: f64, pub geometry: Geometry, pub detect: bool, pub decode_errors: u32 }

/// What the decode stage hands the track stage for one frame.
pub struct Ticket<M: SlotMemory> {
    pub shown: Shown,
    /// `None` on a frame nothing reads (no detector run and no visual tracker).
    pub slot: Option<Lease<M>>,
    /// The detector calls in flight (detector frames only).
    pub answers: Option<Answers>,
    pub still: StillOutcome,
    pub jpeg: Vec<u8>,
}
pub enum Flow<M: SlotMemory> { Frame(Ticket<M>), End(EndOfStream) }
#[derive(Debug, Default)]
pub struct EndOfStream { pub trailing_errors: u32, pub last_error: Option<VideoError> }

/// One model call's answer in flight. Dropping it aborts the task, which drops the call's future
/// (a queued job is cancelled, a running one is waited for, `in_process.rs` `Pending`).
pub struct Answer { /* tokio::task::JoinHandle<Result<Vec<OutputTensor>, CallError>>, Handle */ }
impl Answer {
    /// Waits on `T_trk` for at most `bound`, polling `halt`.
    pub fn wait(self, bound: Duration, halt: &Halt) -> Result<Vec<OutputTensor>, StageError>;
}
impl Drop for Answer { fn drop(&mut self); }   // JoinHandle::abort

/// The calls of one detector frame and what settling them needs (letterbox, face passes).
pub struct Answers { pub objects: Answer, pub faces: Vec<Answer>, pub canvas: detect::Canvas, pub face_calls: Vec<faces::DetCall> }

/// A model call that owns its input: the task it runs in keeps the arena slot until the call's future ended,
/// then releases the slot behind the model's read (`release_after(handoff.slot_gate())`).
pub struct OwnedCall { pub model: String, pub input: InputSpec, pub slot: InputSlot,
                       pub outputs: &'static [&'static str], pub turn: CallTurn, pub ready: Arc<dyn EventHandle> }

/// The models as the video submits them (replaces `ModelCalls` in the video tree).
pub trait VideoCalls: Send + Sync + 'static {
    /// Spawns the call on `runtime`; retries `CallError::Overload` after its hint within `BUSY_BOUND`,
    /// with a fresh `Handoff::of(ready)` per attempt.
    fn submit(self: Arc<Self>, call: OwnedCall, runtime: &Handle) -> Answer;
}
impl<D: gpu_runtime::DeviceBackend> VideoCalls for InProcess<D> where D::Buffer: Sync { /* infer_after */ }

/// The decode side of one video (`T_dec`). It is the decoder's sink.
pub trait DecodeStage: FrameSink + Send {
    /// Back-pressure before a `decode` or `flush`: one free slot and room in the ticket channel. Bounded by
    /// the service's `idle` plus `CALL_TIMEOUT` (the track side either moves or stops within it).
    fn ready_for_call(&mut self) -> Result<(), StageError>;
    /// After `decode`/`flush` returned: inputs, submits, stills and tickets of the frames the call showed.
    fn after_call(&mut self) -> Result<(), StageError>;
    /// The end of the stream; sends `Flow::End`.
    fn end(&mut self, end: EndOfStream) -> Result<(), StageError>;
}

/// The track side of one video (`T_trk`).
pub trait TrackStage: Send {
    /// The next frame's observation in display order, or the end.
    fn next(&mut self) -> Result<Next, StageError>;
}
pub enum Next { Frame { obs: FrameObs, still: StillOutcome, jpeg: Vec<u8> }, End(EndOfStream) }

/// Both halves of a video, joined by a bounded channel private to them.
pub struct StagePair { pub decode: Box<dyn DecodeStage>, pub track: Box<dyn TrackStage> }

/// The generic halves over a card (`F: FrontCard`, `T: TrackCard`), what `EngineAnalysers::create` builds.
pub fn stages<F, T>(front: F, track: T, setup: StageSetup) -> Result<StagePair, AnalyseError>
where F: FrontCard, T: TrackCard<Memory = F::Memory>;
pub struct StageSetup { pub config: Arc<AnalyserConfig>, pub want_faces: bool, pub container: FrameSize,
                        pub rotation_deg: i32, pub schedule: StillSchedule, pub halt: Halt,
                        pub active_videos: Arc<dyn Fn() -> u32 + Send + Sync>, pub runtime: Handle }
```

The ticket channel is `crossbeam_channel::bounded(cap)` (0.5.17, already a workspace dependency) with
`cap = MAX_DETECTOR_FRAMES_AHEAD * (interval + 1) + 1 + MAX_SPILL_SLOTS`; `T_dec` sends with `send_timeout(POLL)` in
a loop that checks `halt`, `T_trk` receives with `recv_timeout(POLL)` likewise. Dropping either end disconnects it
(crossbeam docs, "Disconnection"), so a stage that ends wakes the other at once; the poll covers the external flags.

### 4.2 The card traits (`video/analyser.rs`, replacing `Pixels` and `Analyser`)

```rust
/// The card on the decode side.
pub trait FrontCard: Send + 'static {
    type Memory: SlotMemory;
    fn memory(&self) -> Arc<Self::Memory>;
    /// Inside the display callback: the shown frame of `frame` (crop of `geometry`, turned) into `into`;
    /// complete on the card when it returns (the session unmaps the surface next).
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
    /// How the tracker's reads of the slot just stepped end: `HostComplete(TrackerStepReturned)` in D1.
    fn release_of_step(&mut self) -> Release<<Self::Memory as SlotMemory>::Fence>;
}

pub trait PixelsFactory: Send + Sync {
    type Front: FrontCard;
    type Track: TrackCard<Memory = <Self::Front as FrontCard>::Memory>;
    fn open(&self, rotation_deg: i32) -> Result<(Self::Front, Self::Track), AnalyseError>;
}
```

`VideoAnalyser<P>` splits along the same line: the cadence (`frame_no % (interval + 1)`, C1's rule), the canvases
(`object_canvas`, `faces::detector_calls`) and the still decision move to the decode half; `detect_objects` /
`detect_faces` become "settle the `Answers`" on the track half; `step`, `observation`, `detection`, `clamp_box` stay
there unchanged. `Card<M: ModelCalls>` becomes `Card<C: VideoCalls>`; `CardParts` gains `calls: Arc<C>`.
`Analysers::create(&self, request, info: &StreamInfo, halt: Halt) -> Result<StagePair, AnalyseError>` replaces the
`Box<dyn Analyser>` factory; `labels` and `max_shadow_tracking_age` stay.

### 4.3 The decode loop and the track loop (`video/service.rs`)

`analyse` keeps its opening (source, decoder, `WindowBuilder`, seek) and then:

```text
std::thread::scope(|s| {
    trk = Builder::new().name("video-trk-<n>").spawn_scoped(s, || track_loop(track, builder, outbox, halt))
    dec = decode_loop(decode, source, decoder, halt)        // Run::pump's loop, moved verbatim, plus:
                                                           //   decode.ready_for_call()? before decode/flush
                                                           //   decode.after_call()? after each
                                                           //   decode.end(EndOfStream{..}) at the end
    on Err: halt.stop(cause); ring.close(); drop the sender
    trk.join(): Err(panic) -> StopCause::Fault("the track stage panicked: ..")
})
```

`track_loop` owns the `WindowBuilder` and the `Outbox`; per `Next::Frame` it calls `add_frame` and sends (draining
and idle checks unchanged); on `Next::End` it applies the robust lane's end rules (refusal of a video with no frame,
`last_error`, trailing decode errors on the last window) and sends the last window. It returns its
`WindowBuilder::resume_s()` so `run_video` can answer a `Busy` stop with the resume time. `run_video`'s mapping gains
`Stop::Busy { resume_s } -> Status::unavailable("the card is busy; resume at {resume_s} s")`.

### 4.4 Look-ahead, admission and growth

- **W** is read before every detector frame from `active_videos()` (the admission snapshot's running count, an
  existing `Admission::snapshot`), and `ring.set_target(W * (interval + 1) + 1)`. The ring and the channel bound how
  far `T_dec` runs ahead; a video can hold at most W detector frames, so at most W calls per model, in the queues.
- **Admission by bytes.** `stages()` builds the ring with `BASE_SLOTS` slots of the stream's shown size and holds a
  `DeviceCap::charge` for the decoder estimate (3.4) for the run. A refusal is retried within `BUSY_BOUND` (the
  request's slot is held meanwhile), then the call ends `UNAVAILABLE` with `resume_s` = the request's `start_s`; never
  a fault. `slots.rs` is not changed: the byte budget is the pool's cap, which photos share.
- **Growth is optional.** `set_target` above the current size allocates lazily inside `wait_free`; a `Busy` refusal
  keeps the size and is counted (`RingStats`), never an error. Shrinking retires slots as they are released.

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
| sink (callback) | `take` refused by the cap (spill) | `Busy` | UNAVAILABLE, resume time |
| sink | more than 16 frames shown in one call | `Fault` (`RingError::Burst`) | INTERNAL |
| sink | convert or event error | `Fault` | INTERNAL |
| sink | panic | the robust lane's `panicked` -> `VideoError::Sink` -> `Fault` | INTERNAL, never `video_corrupt` |
| `T_dec` | damaged picture or sample | counted (robust), the video goes on | window counters |
| `T_dec` | input slot not free within `BUSY_BOUND` (polled `slice_blocking(bytes, POLL)`) | `Busy` | UNAVAILABLE |
| `T_dec` | panic outside the callback | the robust lane's `catch_unwind` in `run_video` | INTERNAL |
| answer | `Overload` past `BUSY_BOUND` (retried in the task) | `Busy` | UNAVAILABLE |
| answer | `Deadline`, `Unavailable`, `Model` | `Fault` | INTERNAL |
| `T_trk` | tracker error, settle error, `seq` gap | `Fault` | INTERNAL |
| `T_trk` | panic | `join` -> `Fault` | INTERNAL |
| outbox | closed / no read within `idle` / draining after a window | `ClientGone` / `Idle` / `Draining` | none / DEADLINE_EXCEEDED / UNAVAILABLE |
| external | `Cancel` / drain grace over | `Cancelled` / `Stopped` | CANCELLED / UNAVAILABLE |

**On any stop.** The stage that sees it records the cause in `Halt` (first wins), closes the ring and drops its
channel end. The other stage sees the disconnect or `Halt::check` within `POLL` and returns. Tickets still in the
channel are dropped by the receiver's drop: each `Answer` aborts its task (a queued job is removed, a running unit
is waited for at most `DRAIN_BOUND`, `models/in_process.rs`), each arena slot is released behind its model's read,
each `Lease` is retired. Then `T_dec` drops the decoder, the shown list and the ring (rule 5 of 3.2). Every pending
call and every slot is released on every path; the service tests check it through `RingStats` and the arena's
`usage()`.

**No wait inside the callback.** The sink takes a slot without waiting, converts and waits only for that convert.
Back-pressure waits run in `ready_for_call` before `parse` is entered, so the decoder's `Core` mutex is never held
across a stage wait, and `T_trk` never touches the decoder: there is no lock order between the two threads besides
the ring's own mutex, which no code holds across a wait or a CUDA call.

**Bounds.** `T_dec`'s ring and channel waits: `idle + CALL_TIMEOUT` (the track side either progresses or stops by
its own `idle` bound); input slots and stills: `BUSY_BOUND`; answers: `CALL_TIMEOUT + BUSY_BOUND`; cancel latency:
`POLL` plus the CUDA call in progress.

**Resume after `Busy`.** `resume_s` is the end of the last closed window (`start_s` before any), the point a drain
answers. Stills of the open window already sent are sent again on resume; whether the analysis worker stores them
idempotently by time is a question for the reviewer (a drain never sends a partial window).

## 6. End of the video

`T_dec` reaches `Ok(None)` (or a cut-off tail, robust rules), calls `ready_for_call`, `flush`, `after_call`, then
`end(EndOfStream { trailing_errors, last_error })`. `T_trk` drains every ticket before `End` (FIFO) and finishes as in
4.3, refusing a video with no decodable frame exactly as `Run::finish` does today. E1 adds a last `release_fence`.

## 7. Bit identity: why the dumps stay equal

| Output | Today | D1 | Same because |
|---|---|---|---|
| shown pixels | convert into the one RGB buffer | convert into a ring slot | same kernel, same arguments |
| detector inputs | memset whole slot, resample, sync | memset pad bands, resample, event | the resample writes every byte of its window (test: whole-slot memset equals bands-only on letterbox, portrait, odd sizes) |
| detections | one frame per call, batch of 1 to N videos | up to W frames per video per batch | B2's per-image overflow rerun; batch 1 equals batch N bit for bit (B2's and D2's tests); the comparison also runs once in FP32 (`OP_VIDEO_TEST_FP16` unset) |
| tracker | frame order, same detections, same pixels | the same, on `T_trk` | FIFO tickets, `seq` check |
| stills | the frame's JPEG after tracking | before tracking, from the same slot | the JPEG depends on the pixels only; the schedule's inputs are unchanged |
| windows, track ends | `WindowBuilder` | the same calls in the same order | |

## 8. Timers and NVTX (`video/metrics.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageName { Demux, Decode, Convert, Inputs, Submit, Still, Wait, Answers, Track, Windows, Send }
impl StageName { pub const fn label(self) -> &'static str; }  // "vdec.demux" .. "vtrk.send"

/// The range payload: live targets on `Track`, rows on `Submit`, slots on `Wait`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Payload(pub i64);

/// One thread's stage times for one run. With feature `nvtx` each `time` is also an NVTX range named after
/// the stage, with the payload.
#[derive(Debug, Default)]
pub struct StageClock { /* [Duration; 11], [u64; 11], blocking: u64 */ }
impl StageClock {
    pub fn time<R>(&mut self, stage: StageName, payload: Payload, f: impl FnOnce() -> R) -> R;
    /// A host wait for the card (a synchronize, an answer wait, a blocking read): the 06a "blocking calls per frame".
    pub fn blocking(&mut self);
    pub fn totals(&self) -> Vec<(StageName, Duration, u64)>;
}

/// One run's figures: both clocks, frames, ring and arena peaks.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RunTotals { pub video_ref: String, pub frames: u64, pub detector_frames: u64,
                       pub stages: Vec<StageTotal>, pub blocking_dec: u64, pub blocking_trk: u64,
                       pub ring: RingStats, pub busy_retries: u64 }
#[derive(Debug, Clone, serde::Serialize)]
pub struct StageTotal { pub stage: &'static str, pub seconds: f64, pub count: u64 }

/// Where the totals go at the end of a run (`ServiceConfig::on_run_end`): a debug log in the engine;
/// the gate rig appends JSON lines to `OP_GATE_METRICS_OUT`.
pub type RunSink = Arc<dyn Fn(&RunTotals) + Send + Sync>;
```

NVTX comes from cudarc 0.19.10's `nvtx` feature, reached as `cudakit::cudarc::nvtx` (`Event::message(..)
.payload(Payload::I64(..)).range()`, a guard that ends the range on drop). `frame_engine/Cargo.toml` gains
`nvtx = ["dep:cudakit-cudarc", "cudakit-cudarc/nvtx"]` with an optional `cudakit-cudarc = "=0.19.10"` dependency, so
Cargo unifies the feature onto the one copy cudakit already uses (no second CUDA loader). cudarc loads
`libnvToolsExt` and panics when it is missing (`nvtx/sys/mod.rs`); `metrics.rs` therefore checks
`nvtx::sys::is_culib_present()` once and leaves ranges off when absent, and the wave confirms the library is in the profiling
image before relying on the ranges. Off by default: no range is built in a normal build. Names are the stage labels,
so nsys's `--trace=nvtx` timeline lines up with the stage timers.

D1 adds no Prometheus series: the video series are P7.5's (plan 05 section 1). `video_gate_device.rs` gains the
`vram_per_slot_parts` rows for ring slots, spill peak, arena inputs and the decoder charge, and a `vram_base_parts`
leg; `scripts/research/video/video_prep_coco.py` runs COCO val2017 through the video prep path (convert, letterbox,
the object detector) for the F1 arms.

## 9. Tests

All lane tests are stub-driven and run with `scripts/dev/native_cargo.sh cargo test -p frame_engine --locked`; device
legs are written and listed "pending wave run" (06a section 1).

### 9.1 The stub card and the golden

- `StubSlots: SlotMemory` with host buffers and **simulated streams**: each stream is a worker thread executing
  queued closures in order; `SimEvent` is a completion flag set when the stream reaches it; `order_writer_after`
  enqueues a barrier on the simulated `S_prep`. This is the CUDA model the design relies on (in-order streams,
  cross-stream order only through events: CUDA Programming Guide 2.5.2, 2.5.7).
- `StubFront`/`StubTrack` over the existing analyser test scenes (`analyser/tests.rs` `Moving`, `CpuBackend`), with
  stub detectors whose answers are a pure function of the input bytes and whose completion order is scripted
  (reversed, interleaved across videos, delayed).
- **Commit 0 (red first for everything after):** today's path, single thread, on three scripted clips (still
  marks, a burst of shown frames at an IDR, a size change, a skipped-frame run with the visual tracker): every
  `Observation` and every event, serialized, committed as a golden fixture.

### 9.2 Lane tests (each seen red first)

1. Golden equality at windows 1, 2 and 4, at 1 and 3 stub videos, with answers completing out of order.
2. `T_dec` never holds more than `W * (interval + 1) + 1` slots plus the spill of the current call (`RingStats`).
3. **Ring race test.** 10,000 frames, seeded; the simulated tracker reads a slot with a random delay after its launch,
   checksums the slot at the start and at the end of its read; the ring must never let a convert into a slot change
   a checksum mid-read. Red proofs, run once and named in the commit message: a `SlotMemory` wrapper that drops the
   fences, and a stub backend that releases `HostComplete` before its simulated read ended; both must fail it.
4. **Ring model test** (proptest, a workspace dev-dependency): random sequences of take, shown, add_reader, release,
   fence completion, set_target, close and drop-without-release against a reference model; invariants: rule 1 of
   3.2; slots at most target plus spill; a retired slot never comes back; after teardown every buffer is gone and
   every fence was passed to `order_writer_after`.
5. A cancel while `T_dec` waits on a full ring (stalled stub tracker) returns within `POLL + 50 ms`; likewise while
   `T_trk` waits on an answer.
6. Cancel, drain, a client that stops reading, and a fault injected in each of: sink, `after_call`, answer, tracker,
   outbox: every lease, arena slot and `Answer` is released (`RingStats`, arena `usage()`, a counter of live stub
   calls at zero); the 18 service tests stay green over the real stage threads.
7. The still decision after a `Skipped` outcome, after `max_stills`, and on the last frame before `finish`.
8. Admission: base slots refused by the cap -> retried, then UNAVAILABLE with `start_s`; growth refused keeps W.
9. A panic in `after_call` and in `TrackStage::next` ends the call INTERNAL; a panic in the sink is not
   `video_corrupt`.
10. Bands-only fill equals whole-slot fill (host reference of the letterbox geometry).
11. `Shelf`: a panic in `use_it` returns the encoder.

### 9.3 Device legs (pending wave run)

- `video_analyse_device`: dumps equal to the coordinator's reference dumps on the 12 capture clips, at W 1, 2, 4 and
  at 1 and 6 videos; once in FP32. Then the 91 clips' truth rows equal wave C's exactly, both clocks, both truths.
- `video_gate_device`: busy share, blocking calls per frame per thread (from `RunTotals`), events per frame from the
  profile; memory parts at 1, 6, 16 videos, 1080p and 4K.

## 10. Commits, in order (each measurable alone)

| # | Commit | Files | Proof |
|---|---|---|---|
| 0 | `test(video): pin today's observations and events on scripted clips` | `video/analyser/tests.rs`, golden fixture | golden written from today's code |
| 1 | `perf(video): submit the object and face calls of a frame together` (`OwnedCall`, `Answer`, `VideoCalls`) | `video/{stage,card,analyser}.rs`, `engine/gpu.rs`, `video/wiring.rs` | golden equal; device dumps |
| 2 | `perf(video): hand detector inputs to the models by event` | `video/card.rs` | golden; one fewer `S_prep` sync per detector frame |
| 3 | `perf(video): order the convert after the decoder by event, not a host wait` | `gpu_video/src/session.rs`, `video/card.rs` | one fewer blocking call per frame |
| 4 | `feat(video): a ring of shown frames released by fences` | `video/{ring,card,analyser}.rs` | race and model tests; golden |
| 5 | `refactor(video): the still schedule has one owner, the decode side` | `video/{sampling,analyser,service}.rs` | test 7; golden |
| 6 | `perf(video): decode and track stages on two threads` | `video/{stage,service,analyser,analysers}.rs` | tests 5, 6, 9; golden at W 1 |
| 7 | `perf(video): look ahead W detector frames, admit by bytes, grow optionally` | `video/{stage,ring}.rs` | tests 1, 2, 8 |
| 8 | `fix(video): busy waits then UNAVAILABLE, failed stills logged, pad bands only` | `video/{stage,card,stills}.rs` | tests 10, 11 |
| 9 | `feat(video): stage timers, NVTX ranges, run totals, memory and COCO legs` | `video/metrics.rs`, `frame_engine/Cargo.toml`, `tests/{video_gate_device.rs,video_rig/**}`, `scripts/research/video/video_prep_coco.py`, `tests/research_scripts/test_video_prep_coco.py` | dump written; `nvtx` builds |

Commit 5 precedes commit 6 because the stage split needs the still decided on `T_dec`. Commits 1 and 2 run on
today's single thread, so their gain is measured before the stages exist (plan 05 VS3 a, b). Commit 3 waits for the
coordinator's answer on `session.rs` (1.2). Every commit runs the lane gates of 06a section 1.

## 11. Sources

- CUDA Programming Guide (CUDA 13.5, updated 31 Oct 2026, as fetched for plan 06): 2.5.2 (a stream runs its work in
  order; asynchronous copies need pinned host memory), 2.5.7 (`cudaStreamWaitEvent`: one stream waits for another's
  event on the device), 4.3 (stream-ordered allocation: `cudaFreeAsync` frees after the stream's preceding work).
  CUDA Runtime API, `cudaEventRecord` and `cudaStreamWaitEvent` (re-recording; "the most recent call"; quoted from
  memory, D1 rechecks the pinned toolkit's page). Driver API, "API synchronization behavior".
- NVDEC Video Decoder API Programming Guide (Video Codec SDK 13.0): 4.1.1 (`ulMaxDisplayDelay`), 4.2.2
  (`ulNumOutputSurfaces`: surfaces the client maps at once; one today), 4.2.4 (`cuvidMapVideoFrame` blocks until the
  picture is decoded, post-processes on the given stream), 4.4 (demux, parse and decode, map as separate threads).
- Rust and crates at the pinned versions: `std::thread::scope` and `Builder::spawn_scoped`; crossbeam-channel 0.5.17
  (`bounded`, `send_timeout`, `recv_timeout`, disconnection); tokio `JoinHandle::abort` (dropping a handle does not
  cancel its task) and `Handle::block_on` (from a thread outside the runtime); proptest 1.12; cudarc 0.19.10
  `nvtx` (`safe.rs` `Event::range`, `Payload`).
- Ours: plan 06 sections 2.3 to 2.6 and 5.3; 06a cards A1, A2, B2, C2, D1, E1, F3; the review of plan 06 (finding 10,
  L4 concurrency) and the end-to-end video review (items 2, 3, 5, 15, 16, 23, 24, 27), both private scratch of the
  coordinator; the code named in each section.

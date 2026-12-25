# 11. Lessons from a sibling engine on the same stack, placed against plan 33

The owner runs a second project that builds a Rust GPU engine on the same stack (cudakit-cudarc, cuda-oxide
kernels, tokio, one process per card) for audio models. Its agents shared what they measured and what cost them
time. This file says, in our own words, what each lesson means for the photo and video engine. Their notes are
private to that project, so nothing is quoted and no file of theirs is named. A figure given here is theirs unless
it says "ours", and most were taken on a loaded host. Nothing was built or run for this file. "Checked" means
read in our code on `int/engine-speed`. Paths are under `engine/crates/` unless they start with `scripts/`.

What they do not have: TensorRT in process, NVDEC and nvJPEG. So they have no measurement of two TensorRT calls
in flight, which is our main open question.

## The ten that matter most

| # | Lesson | Our state (checked unless said) | What it changes in plan 33 |
|---|---|---|---|
| 1 | Models that each fill the card do not add up when they share it: a few large models together did only 1.1 to 1.2 times the work of one after another. A call's wall time in a mix can be mostly turn-taking | Ours: the one-model rows add to the full row, and a second process adds nothing. But FP16 text should then have lifted the full plan by about 2 photos/s and did not | The open question stays open. Measure before writing `speed-trt-inflight` (rows 2 and 3) |
| 2 | A small sampler that reads `/proc` and splits each thread's time into running, waiting for a CPU and blocked says where a thread's wall time goes | Nothing like it. Runner threads are named `gpu-model-<model>` (`gpu_runtime/src/runner.rs`); Linux keeps 15 characters, so the two text networks' threads have the same name | New: shorter thread names, and a sampler in the benchmark kit, in every row |
| 3 | One traced run (Nsight Systems, the engine started as its child, graphs traced per node, 1 to 4 % cost) splits a call into card work, gaps and host time. Never attach a profiler to a live engine | Review 03 (E2) asks for this run. No script exists. The engine times a whole launch as one figure | Do it first in the heavy wave. Card time near wall time means a full card. Gaps between nodes mean other streams took turns. Time after the last node means the host |
| 4 | Two passes in flight on ONE stream, with one host wait in the read of the pass before, is enough. A second stream for a model that fills the card gave nothing | The runner allows two in flight and the `rust` executor uses it (`gpu_nn/src/net/cuda/graph/launch.rs`). TensorRT sessions return a finished batch | Confirms `speed-trt-inflight` as one stream, depth two, no second context. A replayed graph writes to fixed addresses, so the copy out is queued on the same stream before the next replay |
| 5 | A sleeping wait cost about 2 ms of CPU where a spinning wait cost about 300 ms. The choice is made per event, not only per context | `speed-runtime` sets the context flag only. Events without the sleeping flag: `gpu_runtime/src/cuda.rs`, `gpu_frame/src/cuda/event.rs`, `gpu_video/src/session.rs` | Corrects `speed-runtime` item 2: the three events follow the setting, or its `block` row is half a test |
| 6 | The CUDA binding waits on a pinned slice's event at every access. Count waits per call and hold each pass to one | Our read helpers wait explicitly and then open the slice, which waits again (cheap when done). Transfers are counted, waits are not | New small item in `speed-trt-inflight`: a wait counter per call and a device test that a detector call has exactly one wait |
| 7 | The compiler cache keys on every `CARGO_*` variable, so a build folder per lane in the environment never hits. The cache server also starts compilers at normal priority, whatever `nice` the caller has | Ours did both: `scripts/dev/native_cargo.sh` exports the folder, and our "niced" builds ran at normal priority | Done for this wave: one shared build folder, used by one lane after another, and no cache server (plan 33, section 6). Tooling item: the wrapper passes the folder as a flag |
| 8 | Ask what batching gains before building for it: TensorRT rows from batch 1 to 8 gained 1.05 times on their largest network and up to 1.95 on small ones | Ours: batches were 1.2 to 1.5 rows for most models in the full plan. The text detector allows batch 1 | Before wave 4 and for `speed-runtime` item 3: replay each engine at 1, 2, 4 and 8 on an idle card, and read rows per batch from the counter |
| 9 | Kernels that read one value per thread per loop turn lose 2 to 4 times against reading several, and a shared-memory layout that puts a warp's reads in one bank cost 4 times in one convolution | One value per turn: the best-class read of the text recogniser and the finite guard (`engine/kernels/op-nn-kernels/src/norm/`). `convmma` is laid out against bank clashes. The attention and FFT kernels: not checked | Adds a method to 04:K3 and 04:K4 (integer keys and bit tests keep their answers in any order; float sums do not, leave them). New wave 3 check: a host-side bank test for every kernel with a shared array |
| 10 | A gain of 1.6 became 1.3 when the run was repeated. Their rule: order A B B A, the median of four pairs, and a gain counts only above twice the spread of A against A. Every row carries an answers hash, the waiting share and the card's power draw | Our kit runs each variant once, in order. It hashes the photo list, not the answers, and reads only utilisation | New kit items before the heavy wave: A B B A, power draw and temperature per row, the sampler of row 2. The answers hash needs the load client (`speed-client`) |

## More, by area

**Inference calls and the card**

- Streams share a limited number of hardware queues (8 by default). Ours: more streams than that, and the row
  with 32 queues moved nothing on small photos. Keep that setting only for the quiet pass at 20 MP.
- The binding tracks a whole allocation, so a write waits for the latest read of any part of it. One slow
  reader can stall a shared copy stream. Watch this in `speed-crops` (`upload_ordered`).
- Batches formed by size (sorted, cut by a budget of padded cells, finer steps) saved them a third or more of
  the padding. Confirms `speed-ocr-widths`. Report the share of padded cells with it.
- FP16 is a decision per model, judged against strict FP32, worst case and not only the mean. One of their
  TensorRT FP16 engines lost accuracy that the same network kept elsewhere, cause unknown. Ours: done for the
  text networks (file 10). For the PE and MobileCLIP vectors, confirm that the reference was strict FP32.
- One matrix algorithm per product, fixed at load, keeps bits equal at any batch size. Ours does this on the
  `rust` executor (`gpu_nn/src/kernels/linear.rs`). No workspace check at load was seen. Test loads on both
  card sizes when 04:R2 is done.
- Destroying a math library handle waits for the whole device and can break a capture on another thread.
  Ours has the gate (`gpu_ctx_gate`). If the shared driver branch adds its own lock, agree one lock order.
- Threads bound to the CPUs of the card's memory node: not measured by them, not present here. A cheap row:
  the same plan with the container's CPUs on the card's node, at 20 MP where decode sets the pace.

**Kernels and cuda-oxide (wave 3)**

- A graph launch costs a few microseconds plus a fraction per node, so launch fusion pays only for small
  work, and nothing when the card is already near 100 % busy. Lowers the card-time priority of batched crop
  launches (01:P11). They may still save host time.
- Traps for every kernel brief: never pass a written buffer as a plain slice (loads may be cached), some
  float functions and loops add stack memory, `max` and `min` differ on signed zero, a launch grid is limited
  to 65,535 per axis, load 16 bytes at once where aligned. Ours: the PTX check has no rule for stack memory.
  New lint: fail on local stack use, with a list of allowed kernels.
- Prove a kernel with reference bytes committed first and a tolerance test that fails by a clear margin on a
  planted fault. One kernel lane at a time, because shared files change every kernel's hash.

**Memory and uploads**

- Free pinned memory only after the copy that reads it. Ours waits in the pinned block's drop. The new
  ordered upload and the in-flight blocks need the same rule and one test each.
- Count memory from the first commit: their leases missed a few MiB per captured shape. Before
  `speed-contexts` raises the number of contexts, add a test that runs every shape and compares with the charge.
- A fake card that copies at once cannot prove ordering: a test would pass with the waits deleted. Use a
  writer that holds copies back (`hold_back` in `gpu_nn/tests/session_streams.rs`) for `speed-trt-inflight`,
  the ordered upload and the event order of `speed-video`.

**Tests and benchmarks**

- No wall-clock limit decides a test: their flaky tests passed 30 of 30 under heavy load once they waited on
  events. Ours with time limits: `op_engine_client/tests/engine/stub_engine.rs`, `op_media/tests/exiftool_pool.rs`,
  `gpu_nn/tests/session_streams.rs`, and the new `frame_engine/src/photo/tests_admit.rs` (short real sleeps).
- A planted-fault check needs the compiler cache off, or a cached build gives a false green.
- `timeout` without `--foreground` can leave a finished test holding a card lock. Use it wherever a script
  takes a lock.
- Correctness tests may share a card. Timing and memory tests take it alone. Both projects use the same
  cards, so the heavy wave books the card.
- Build TensorRT engines on an idle card: the builder times its options, so a busy card can change the choice.
  Whether today's engines were built on a busy card is not known.

## Dead ends they measured, so we do not try them

| Tried | Result | For us |
|---|---|---|
| A second process or MPS on one card | a few percent slower | Same in our baseline |
| Two streams for one model that fills the card | no gain | No second detector context for speed |
| A graph for a network of few, long launches | nothing to save | Skip as a speed item |
| FP16 sums in matrix products on the A6000 | about the same speed. A gain only on consumer cards | Skip on this card |
| Turning event tracking off everywhere | saves microseconds, but races | Only on a private copy stream |
| ONNX Runtime with CUDA | several times slower | Not an option |
| INT8 as a default | a little faster, accuracy over the limit | Not without an accuracy run |
| An FP32 copy for overflow reruns | large, never used | Matches the owner's rule of one precision per model |
| Self-tuning batch control | worse tail latency | Keep fixed settings |

## What we already do the same way

One process per card and one stream per model. Two batches in flight on the `rust` executor. A gate between
captures and device-wide calls. Pinned read-back from a pool, with a wait before free. One algorithm for every
batch size and products summed in FP32. Kernels compiled ahead, tolerances in a file, a PTX check. Device tests
in release mode, one at a time, that fail when an input or a card is missing. Cards selected in bus order.

## Not answered by their notes

The throughput gain of two passes in flight against one. The quiet-host effect of sleeping waits. The cache hit
rate after their fix. The effect of binding threads to the card's memory node. The cause of the FP16 accuracy
loss under TensorRT. How much a pageable copy on one stream delays other streams.

## Added 25 Dec: three more lessons, and one we sent back

Measured by the sibling engine on a consumer card with real models. Read against our code the same day.

**1. A load or a free beside a graph capture gave wrong answers with no error.** Several of their models
shared one stream. While one model captured a graph on it, another thread loaded or unloaded a model on the same
stream without the lock that guards capture. The capture was ended, or failed, or the other thread's work was
recorded into the first model's graph: two runs answered wrongly and reported nothing. Their fix is one lock
for every load, free and capture on a shared stream, and a source test that counts device-wide calls outside
it. The lock is held 130 to 330 ms per model load, so other models wait that long.

Where we stand: we have this lock and this source test already (`engine/crates/gpu_ctx_gate`, its
`tests/call_sites.rs`), and one stream per model. What changed on our side is that a capture now also happens
while serving (wave 1, the text path), so the question is live for us too. Two things follow:

- The source test does not watch the free of pinned host memory (two call sites, in `gpu_frame/src/cuda.rs`
  and `gpu_frame/src/nvjpeg/alloc.rs`). The review of the capture change raised the same point. The card test
  `a_pinned_block_freed_while_another_thread_captures_does_not_break_it` decides it. If it fails, both frees go
  behind the gate and the call joins the list of the source test.
- The card test `a_one_batch_session_captures_while_another_model_serves_and_loads` is the direct form of their
  failing case. Stage B runs it with real model families loading and unloading, more than once, before any
  speed row of wave 1 is believed. A wrong answer here has no error to see, so the row's answer digests are
  compared as well.

**2. Two paths that prepare "the same" input were not bit-equal.** One normalised in FP32 and one in FP64. A
half-precision model downstream then moved some answers far. For us: wherever a host reference and the card
prepare the same input (resize, letterbox, normalisation, the crop warps), they must share one arithmetic, or
the comparison must have a stated tolerance. The parity tools compare answers with bars today. The check to
add is on the prepared input itself, bit for bit, for each model's preprocessing.

**3. A model's memory charge must count what the allocator does, not only the weights.** Their charge said
2.2 GiB and the truth was 3.8 GiB: a cache that allocates a new shape before it evicts an old one, pool gaps,
and library memory. For us: the admission plan charges per model from a table. Stage B measures each model
alone on an empty card (weights, context, the largest shape, the pool after the first calls) and compares with
the table. The text recogniser with many widths is the first to check, since it makes a context per shape.

**4. The one we sent them: a shared build folder can serve stale code.** Cargo judges a crate fresh by file
time, and two worktrees of one workspace share a crate's artifacts in the same build folder. A lane whose
edits are older than the last build of that crate gets the other lane's compiled crate, silently. Rule: before
the first build of a pass on a shared folder, touch every file that differs from the built tree. Merges and
checkouts write new file times, so those are safe.


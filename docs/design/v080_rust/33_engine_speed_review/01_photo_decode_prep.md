# 01: Photo decode and preparation (gpu_frame, frame_engine photo/host/colour/engine, CUDA C kernels)

Checkout `int/v080` at `83582a63d1`. Paths are relative to `W`; `G/` = `engine/crates/gpu_frame/src/`,
`F/` = `engine/crates/frame_engine/src/`, `K/` = `engine/crates/frame_engine/kernels/`.
Read-only review: nothing was built or run. "Evidence run" is `00_evidence_example_ingest.md` (978 files, 153 s,
16 lanes, 16 workers, about half the photos on the host decode route); it is one uncontrolled run.
Marks: **[read]** from the code, **[doc]** from a page fetched for this review, **[prior]** a measurement already in
the repo, **[calc]** arithmetic on those, **[mem]** from memory, not verified.

**Plain answer on size of gain.** In this slice, only three things can be large:
(1) photos hold one of 16 device slots while a CPU decodes them and while they wait for models (P1, P2);
(2) HEIC is decoded in software at about 41 ms per megapixel (P3);
(3) about 63 to 100 ms of host CPU per 20 MP JPEG, which only a hardware JPEG engine (not on GA102) or a batched GPU
Huffman path could remove (P4, P5).
The CUDA C kernels are not the bottleneck: decode plus all preparation was about 3 of 19 kernel ms per large photo
[prior]. Everything else is percent level or protects a small card.

## Map

1. A photo arrives as bytes or a key. A key is read by a job on the finish pool (8 threads), whole file into one `Vec` (`F/photo/mod.rs:452-482`, `F/photo/read/mod.rs:275-297`).
2. `admit` runs on the async runtime thread: header, end-of-image walk over the file, and for the host route the container probe (`F/photo/mod.rs:391-403`).
3. It then waits up to 4 s for the host decode budget (host route only), then for one of 16 worker slots plus device bytes, first come first served (`F/photo/mod.rs:407-427`).
4. Round-1 input slices are taken from the 1 GiB input arena before the decode is submitted (`F/photo/mod.rs:577-585`, `F/photo/rounds.rs:168-183`).
5. One decode job goes to a lane: OS thread + CUDA stream + nvJPEG states. Lanes = min(physical cores, what fits, 24) (`F/lane_budget.rs:78-80`).
6. GPU route, on that one thread: parse, `nvjpegDecodeJpegHost`, `TransferToDevice`, `DecodeJpegDevice` (`G/nvjpeg/ffi.rs:680-693`). One photo per lane, never batched. `GPU_HYBRID` is tried first, then `HYBRID` (`G/nvjpeg/status.rs:25`).
7. Buffers: per lane 2 states, 2 pinned and 2 device buffers, permanently attached (`G/nvjpeg/ffi.rs:545-582`). The compressed input itself is ordinary memory; nvJPEG's staging buffer is pinned.
8. Output is interleaved RGB (`w*h*3`), allocated from a stream-ordered pool. EXIF rotation is a second full frame through `K/orient.cu`. A non-sRGB profile is an in-place gather through a 48 MiB table.
9. Host route (HEIC, RAW, progressive JPEG, PNG...): the same lane thread decodes on the CPU, rotates on the CPU, then copies up from pageable memory (`F/engine/gpu.rs:339-359`).
10. Every round-1 input is then its own fill plus its own horizontal and vertical pass over the **full** frame. A photo therefore gets one decode, 0 or 1 rotated copy, 0 or 1 colour pass, and 2 launches per model input.
11. The lane waits once for its stream (`F/engine/gpu.rs:428`), and only then takes another photo.
12. Round 2 (crop squares, face and text warps, blur, signals, renditions) runs on launch threads (cores/6, at least 2), each with its own stream. Jobs with nothing to read back end with an event, no host wait (`F/engine/gpu.rs:500-507`).
13. Crop JPEGs: pinned 2D copy, then libjpeg-turbo on the finish pool at full crop size by default. Renditions: Lanczos in linear light, then nvJPEG encode.
14. The device slot and bytes return when the last holder of the frame drops it. The flow drops its own hold after round 2 went out and `signals` came back (`F/photo/phases.rs:117-128`).

## Findings

| ID | Finding | Where | Class | Expected gain and load shape | Confidence | Risk | Touches |
|---|---|---|---|---|---|---|---|
| P1 | Host-route photos hold a device slot, frame bytes and input slices during the whole CPU decode | `F/photo/mod.rs:407-427,577-585`, `F/engine/gpu.rs:339-359` | batch, memory | HEIC/RAW-heavy ingest. At most about 1.5x more photos past admission [calc]; nothing on an all-JPEG set | High on the mechanism, medium on the size | Low | Rust only |
| P2 | Frame slot is held through waits for the detector, face and text models; 16 slots and a 4 s wait do not fit 128 in flight, so photos time out and are redone | `F/photo/phases.rs:91-128`, `F/settings.rs:155-189` | batch, config | Full plan, bulk ingest. Budget wait was the largest stage in the evidence run (4,456 s; 483 timeouts) | High on the mechanism, needs measuring for the rate | Low to medium (memory) | Rust only |
| P3 | HEIC is decoded in software (libheif + libde265), one still per lane thread | `F/host/heic.rs:92-120`, `docker/frame-engine/Dockerfile:153` | host | Phone libraries. NVDEC could cut the HEIC decode by an order of magnitude; a better-threaded CPU decoder by a smaller factor | Medium; needs measuring | Medium to high | Rust; NVDEC path is an answer change unless libheif's colour arithmetic is reproduced (`golden_heic`) |
| P4 | 63 to 103 ms host CPU per 20 MP JPEG caps decode near 230 to 255 photos/s on 24 cores; part may be spin waiting | `G/nvjpeg/ffi.rs:680-693`, `G/cuda.rs:63-75` | host, sync | Light plans or few cores. Blocking waits free CPU, not card time. Batched GPU Huffman is the only software route to a multiple | High that it is the ceiling, low on the split | Low (blocking wait), medium (batched) | Rust only |
| P5 | Hardware JPEG path is written but no product code calls it | `G/nvjpeg.rs:252-293`, `F/engine/gpu.rs:313` | config, batch | Ada, Hopper, Blackwell, A100, A30: could remove most of P4. Zero on RTX A6000 and 3080 Ti | High | Medium: its pixels may differ | Rust; possible answer change in decode goldens |
| P6 | Resample scratch is larger than the frame and decides how many photos fit | `F/photo/budget.rs:29-54`, `F/kernels.rs:665-688` | memory | 12 GB card, 20 MP+: reserve about 150 MB to about 75 MB per photo, up to 2x photos in the same budget [calc] | High on the arithmetic | Low if run in row bands | Rust only |
| P7 | nvJPEG buffer growth or release waits for the whole context; photos over 26 MP do it every time | `G/nvjpeg/alloc.rs:135,183`, `G/nvjpeg.rs:302-313` | sync, memory | 45 to 61 MP libraries: each photo stalls all streams of the process. Nothing at 24 MP after warm-up | High on the mechanism, size needs measuring | Low to medium | Rust only |
| P8 | nvJPEG lane buffers share the frame pool, so the pool passes its release threshold and gives memory back mid-run | `G/frame_pool.rs:80`, `G/nvjpeg/alloc.rs:106` | memory, config | Large photos on many lanes; pool peaked at 4.9 GB against a 4.29 GB threshold in the evidence run | High that it triggers, low on cost | Low | Rust only, few lines |
| P9 | Each new crop size waits for the launch stream twice | `F/kernels.rs:732-741`, `G/frame_pool.rs:160-165` | sync | Crop-heavy photos: up to 64 stream waits per 32 crops; undoes the event hand-off | High on the mechanism, medium on size | Low | Rust only |
| P10 | Lanes hold a full buffer set each, busy or not | `F/lane_budget.rs:13-21,78`, `G/nvjpeg/ffi.rs:545-582` | memory | 12 GB card: 2.3 GB held in the evidence run, 5.3 GB measured at 24 lanes [prior] | High | Low (cap), medium (sharing) | Rust only |
| P11 | One pair of launches and one scratch per crop | `F/kernels.rs:665-688` | launch | Crops at small sizes: 64 launches become 2. Tens of percent of the crop step, little end to end | Medium | Medium | CUDA C kernel (cubin rebuild) |
| P12 | Each input re-reads the full frame; equal letterboxes are not shared | `F/photo/rounds.rs:112-167` | kernel, launch | Plans with several detectors or pose. About 0.3 kernel ms per letterbox at 18 MP [prior] | High, small | None (dedupe) | Rust only; a pyramid would be an answer change |
| P13 | Host route extras: CPU rotation, pageable upload, repeated probes, probes on the async thread | `F/host/mod.rs:436-466`, `F/engine/gpu.rs:354`, `F/photo/mod.rs:391-403` | host, copy | RAW, and rotated PNG/JPEG on the host route. Tens of ms per photo against a decode of 0.5 s or more | High, small | Low | Rust only |
| P14 | Sums kernel shape and extra waits | `K/prep.cu:169-200`, `F/kernels.rs:76-77,790-842` | kernel, sync | Blur sums were about 1 kernel ms per large photo [prior]; signals 20 ms wall per photo in the evidence run | Medium | Low, integer sums | Rust (waits), CUDA C (loop) |
| P15 | Rendition path: planar buffer, second buffer, interleave launch, one wait per encode | `F/branches/derivatives.rs:387-408,443-469` | copy, launch, sync | A few percent of a rendition | High, small | Low | Rust only |

### P1: do the host decode before taking the card's memory

What the code does [read]: `admit` takes the host permit, then the device permit, and only then is a job
submitted whose first act is the CPU decode:

```rust
let host = match source.origin { Origin::Host { .. } => Some(self.admit_host(...).await?), ... };
let permit = clock.wait(BUDGET, self.budget.admit(reserve, deadline)).await;
```

`stage_round1` also takes the input slices first (`F/photo/mod.rs:577`). So for the 0.5 s or more a 12 MP HEIC takes
(about 41 ms/MP, `F/host/heic.rs:3-4`), the photo occupies 1 of 16 slots, its device bytes and up to 64 MiB of the
input region while the card does nothing for it. It also occupies a lane a JPEG could use.

Size [calc]: 16 slots x 153 s = 2,448 slot-seconds. The decode stage is 783 s, about 32 %. The host route is most
of it but the counters do not split it. Removing all of it bounds the gain in admission at 1/(1-0.32), about 1.5x,
and only if the models can take the extra photos.

Change:
- Split `DecodeJob` for `Origin::Host` in two. First, a job on a new CPU decode pool, holding only `host_hold`, returns `HostFrame`. Then the device permit and round-1 slices are taken, and a short lane job uploads and resamples.
- Size the CPU pool by cores and by libheif's own threads (see P3). Keep nvJPEG lanes for JPEG.
- `host_hold` must now live until the upload finishes, so decoded frames waiting for a slot stay counted in the 8 GiB host budget.
- Lock order changes: a photo now holds host bytes while waiting for device bytes, which is already today's order (`F/photo/mod.rs:380-382`), so no new deadlock.

Measure: same HEIC-heavy set before and after; photos/s, `budget` stage seconds, slot occupancy by route. Add the
decode route as a label on the decode stage first, or the result cannot be attributed.
Proof of correctness: `golden_heic`, `golden_formats`, and a flow test with the fake device asserting no device permit
is held while a host decode runs.

### P2: the slot is held for the models, and the wait is too short for the queue

What the code does [read]: between the decode and `drop(frame)` the flow awaits, in order, the detector's answer, the
face and text detector answers and their host post-processing, each round-2 launch, and `signals`
(`F/photo/phases.rs:91-128`). The text **recogniser** wait is correctly outside. Renditions and cuts do not need
any model answer from text, but are only started after those awaits (`:119-120`).

Evidence run: text detector 387 ms per photo, of which 336 s total was queueing. The most a slot was held on average
is 16 x 153 / 1,458 admitted = 1.7 s [calc].

Why timeouts are built in [calc]: with up to 112 photos queued for 16 slots at hold time H, the last waits about 7 H.
The limit is 4 s, so any H above about 0.6 s produces timeouts when the queue is full. A timed-out photo has already
been read, walked and probed; the retry does it all again (483 timeouts, plus 3,239 `in_flight` refusals).

Change, cheapest first:
1. Make the wait and the in-flight count agree: either lower `max_in_flight` toward workers plus the photos that are past the frame stage, or let the wait follow the request deadline. Keep refusals at the door (before the file is read).
2. Start renditions, cuts and `signals` right after the decode, so they overlap the text detector instead of following it.
3. Let bytes, not a count of 16, be the limit once P6 lowers the reserve. Derive `workers`, `budget_mib`, `pool_mib` and `input_mib` from the card's free memory; none scale today, so a 48 GB card runs the same 16 photos as a 12 GB one.

An older sweep found raising in-flight gave 13 to 17 % and workers 16 the same (`docs/research/v070_measurement_log.md:1087`),
on the Python engine; re-measure. Sweep: workers 16/24/32/48 with budget scaled, reporting photos/s, rows per batch,
timeouts and peak device bytes. More photos past admission also gives the batchers more rows (1.2 to 1.3 per batch now).
Correctness: no pixel changes; the ordering tests in `F/photo/tests` must hold.

### P3: HEIC

What the code does [read]: `HeifContext::read_from_bytes`, then `decode(... Rgb ...)`, then a row copy into a new `Vec`. The
image ships the libde265 plugin. No thread count is set, so libheif picks its default tile threads (4 [mem]) for each
of up to 16 lanes. `libheif-rs` 3.0.0 offers `set_max_decoding_threads`, and its comment recommends lowering it when
images are already decoded in parallel (`src/context.rs:424-438` of the crate).

Options, in order of cost:
1. **Thread count.** Try 0, 1, 2, 4 per context against the CPU pool size of P1. Same pixels. Hours of work.
2. **ffmpeg plugin** (`libheif-plugin-ffmpegdec` is a Debian package). HEVC decoding is normative, so planes should match. libheif's own README warns that this plugin does not work correctly with all streams and prefers libde265. Needs the HEIC corpus and a licence check.
3. **NVDEC.** The documentation lists HEVC Main/Main10/Main12 up to 8192x8192, minimum 144x144, on GA10x and AD10x [doc: NVDEC Video Decoder API Programming Guide 13.0, capability table]. Phone HEIC is usually a grid of 512x512 HEVC tiles [mem]. The repo already has an NVDEC session (`engine/crates/gpu_video/src/session.rs`). New work: read the HEIF grid, feed tiles, stitch, convert.

For option 3, colour conversion and chroma upsampling must reproduce libheif bit for bit, or `golden_heic` and stored
vectors change. It also competes with video for NVDEC. No GPU HEIC support was found in the nvImageCodec pages read.
Measure first: how many 12 MP HEIC per second one NVDEC engine decodes with `ffmpeg -hwaccel cuda` on public files,
against libheif at 1 to 24 processes. Go only if it is at least 5x.

### P4: the JPEG host phase

Known numbers [prior]:
- Input only, 20 MP, A6000: 226 to 232 photos/s, best 255.5 at 24 threads, falling at 32 and 48; host CPU 92 to 103 ms per photo end to end (`docs/design/v070_rebuild/17_native_engine_plan.md:28,31`).
- Decoder matrix, set B: 63 ms host CPU and 2.87 GPU ms per photo on the same `GPU_HYBRID` decoupled path; nvImageCodec, whose host cost was the same, 1.10x at batch 64; DALI slower (`docs/research/gpu_pipeline_prototypes.md`, section 4).

So other wrappers around nvJPEG do not help large photos. The card part (about 3 ms) would allow about 330/s.

nvJPEG's page says the host phase "is done entirely on the host", that `GPU_HYBRID` in the decoupled API "will use GPU
assisted Huffman decoding", and that `nvjpegDecodeBatched` uses the GPU for baseline interleaved scans only "when batch
size is greater than 50" [doc: nvJPEG 13.5, "nvJPEG Backend" and "Decode API: Decoupled Decoding"].

**The attribution to Huffman is not proven.** 24 lanes x 1 s / 232 photos/s = 103 ms [calc], so the end-to-end CPU
figure is what 24 always-busy threads would show whatever they do, including waiting. And waits do spin:
- `Context::new` keeps the primary context's default flags (`G/cuda.rs:63-75`; cudarc `CudaContext::new` only retains it).
- The default is `CU_CTX_SCHED_AUTO`, which with one context on many cores will "actively spin" [doc: CUDA Driver API, Context Management].
- No crate in `engine/` sets a flag. The pinned cudarc has `CudaContext::set_blocking_synchronize()` (`src/driver/safe/core.rs:385`), unused.

Change A: call `set_blocking_synchronize()` once in `Context::new`. Costs some wake-up latency per wait, frees cores for
libheif, libjpeg and the runtime. Note it applies to TensorRT waits in the same process too. Compare p50 latency for a
single interactive photo.

Change B (experiment, not a plan yet): `nvjpegDecodeBatched` with more than 50 baseline photos, or
`NVJPEG_BACKEND_GPU_HYBRID_DEVICE` (bitstream on the device, batched only, "baseline JPEG images without restart
intervals"). Fifty 20 MP frames are 3 GB before work buffers, so this suits a 48 GB card or smaller photos, not the
12 GB one. The repo has no measurement of either.

Measure: time each of the three nvJPEG phases and the final wait separately on one lane and on 24, with thread CPU time
(`CLOCK_THREAD_CPUTIME_ID`) beside wall time. That one table decides between A, B and nothing.
Relevance: at the full plan's rate (tens of photos/s or less) 24 cores have room, so this matters for light plans,
re-embeds, and hosts with 4 to 8 cores (8 cores at 63 to 100 ms is 80 to 127 photos/s [calc]).

### P5: hardware JPEG engine

`Lane::decode_hardware_batch` and `hardware_ready` exist, with their pool wrapper (`G/nvjpeg.rs:237,252,448`). A
search of `engine/` finds no caller outside `gpu_frame`; the photo path calls `lane.decode` (`F/engine/gpu.rs:313`).
nvJPEG lists hardware decode for A100, A30, Hopper, Ada, Blackwell and Jetson Thor; baseline, single scan, 1 or 3
channels, no 4:1:0 or 4:1:1 [doc]. This server's cards answer status 7 at creation [prior].

Use needs a small gather step in front of the lanes (collect up to `MAX_HARDWARE_BATCH` photos already admitted, bounded
by a few ms), because one-photo calls waste the engine. On this backend only, `nvjpegDecodeParamsSetScaleFactor` gives
scaled output [doc]; that would change answers.
Cannot be tested here. Needs an Ada card and a pixel comparison with `GPU_HYBRID` before it can be on by default.

### P6: scratch in row bands

`scratch = rows x widest output x 12` (`F/photo/budget.rs:31-34`). For 5472x3648 with a 2048-wide rendition: frame
60 MB, scratch 3648 x 2048 x 12 = 90 MB, so 150 MB reserved and 13 photos in 2,048 MiB [calc]. A detector letterbox
alone needs 28 MB.

Render an output in bands of output rows: for each band, the horizontal pass covers only the source rows that band's
vertical weights read. The kernels already take `y0`, `rows` and `ybase` (`K/prep.cu:91-129`), and
`WeightSet` carries `lo`/`hi`, so this is host code in `ResamplePair::launch` plus the formula in `budget.rs`. Each
output pixel sums the same terms in the same order, so the bytes do not change. Rows at band edges are computed twice;
for a 2048-wide output of a 20 MP frame in 4 bands that is about 1 % extra (Lanczos support about 11 rows of 912 per edge) [calc].

Apply only above a threshold (say 32 MB of scratch). Orientation also reserves two frames; with bands it becomes the
largest term for rotated photos. Prove with the existing resample goldens run at band counts 1, 2 and 7.
Note `need_bytes` is held to the Python formula; only `reserve_bytes` should shrink.

### P7 and P8: nvJPEG memory

Every nvJPEG free waits for the whole context, not the lane:

```rust
if c.ctx.synchronize().is_err() { return 1; }   // dev_free, alloc.rs:135; pinned_free, :183
```

`cuCtxSynchronize` "blocks until the current context has completed all preceding requested tasks" [doc], so TensorRT,
native models, other lanes and video in this process are all waited for. It runs when a buffer grows, and for each
buffer of each photo above `RETAIN_PIXELS` = 26,000,000 (`G/nvjpeg.rs:44`), because `synchronize` then
destroys and remakes both states and all four buffers. The photo pays for regrowth too, including fresh
`cuMemHostAlloc` calls. The evidence run's lane buffers fell from a 2.9 GB peak to 2.3 GB; "grow-only" buffers can fall
that way only through this path or a grow that briefly holds old and new.

Change:
- `release_buffers` is called right after the lane's own stream was waited for, and buffers never leave the lane. Give each lane's allocator context a "stream already idle" flag, and wait for the lane stream otherwise. **Check first** which stream nvJPEG passes at destroy: the comment at `alloc.rs:125-126` exists because it may be the default stream.
- Keep the buffers when the next photos are also large: release after N small photos or under memory pressure, not after every large one.
- `nvjpegSetDeviceMemoryPadding` / `nvjpegSetPinnedMemoryPadding` make fewer reallocations; the documentation says padding helps "amortize the need for device memory reallocations" [doc].

P8: `FramePool::new` sets the release threshold to the 4 GiB cap, but nvJPEG's allocations go through the same pool
and are not in that cap. Above the threshold "the allocator will try to release memory back to the OS on the next call
to stream, event or context synchronize" [doc: Driver API, `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD`]. The run peaked at
4.9 GB, so this did happen; its cost is unknown. Fix: a second `MemPool` for nvJPEG, or threshold = cap + lane budget.
The idle trim (`F/engine/idle_trim.rs`) already gives memory back after 30 s.
Measure: 45 MP public photos beside a steady detector load, detector batch time with and without the change; and
`reserved()` sampled each second for P8.

### P9: weight sets

Each distinct (input length, output length, window) is one set. Every crop has its own width and height, so it brings
up to two new sets, and each does `alloc`, `copy_from_host`, `stream.synchronize()`. The module comment justifies the
wait because it is "queued before the photo's own work so the wait finds the stream idle" (`F/kernels.rs:15-17`).
That is no longer true on launch threads: since jobs end with an event, the stream can still be running the previous
photo's work, and the first upload waits for all of it.

The set is "read only by kernels of the thread that uploaded it" (same comment), so stream order is enough. The face
and text warps already do exactly this for their tables: `alloc`, `copy_from_host`, no wait
(`F/branches/ocr/warp.rs:154-161`, `F/branches/faces/warp.rs:326-329`).

Change: a `FramePool::upload_ordered` without the wait, used only by `PrepKernels::weights`. `upload` keeps its wait
for colour tables, which are shared across streams (its comment records a real crash from sharing). Better still, pack all sets of
one job into one buffer and one copy. No pixel changes.
Measure: `cuStreamSynchronize` count and wall time per launch job at 1, 8 and 32 crops. Prove: the crop goldens,
and a stress run with two threads and the 2 MiB cache forced to evict.

### P10: lane buffers

Two steps:
1. Cap default lanes at `workers`; lanes beyond photos in work can never run. No effect at 16/16, 1.8 GB less at 24 lanes [calc from 221 MB per lane].
2. nvJPEG lets a pinned or device buffer "be attached to different decoder states" [doc]. The host phase needs no device buffer, and the device part is about 3 ms against 60 to 100 ms on the host. So attach one of a few shared device buffers just before `TransferToDevice` and return it after an event. Three to four device sets instead of 16 to 24 would hold about 0.7 to 0.9 GB instead of 3.5 to 5.3 GB at 26 MP [calc].

Also: `GPU_HYBRID` and `HYBRID` each have their own buffer pair per lane, although only one runs per photo. Sharing one pair
between the two states is the use nvJPEG's page describes. On a 12 GB card this memory is worth more than speed.

### P11 to P15: smaller items

- **P11.** Pass an array of per-crop parameters and use grid z (or a flattened block index) for the crop, one scratch for the group. Do P9 first: the waits cost more than the launches.
- **P12.** Key round-1 writes by (roi, size, window, fill, shape) and reuse one slice for equal keys. Slices are owned by one call today, so a shared slice needs an `Arc`. A shared half-size level would save more reads but changes every model input; not worth it at 0.3 ms.
- **P13.** Upload the unrotated host frame and use the existing `orient` kernel, whose index arithmetic is the host function's reference (`F/kernels.rs:20-22`), so no pixel changes. Frame bytes then double during rotation, as on the GPU route. Carry `container`, `probe` and `need` from `admit` in `Source` instead of repeating them at decode; `identify`, `probe`, `peak` and `decode` each open a RAW from scratch (`F/host/raw.rs:250-309`). Move the host probe off the runtime thread.
- **P14.** `lap_sums` always launches 64 blocks x 256 threads per rectangle: about 700 grid cells of about 1,000 pixels each is some 45,000 blocks with most threads idle, while a whole-frame rectangle gets only 64 blocks. Size blocks by pixels and launch grid cells separately. Replace the per-pixel 64-bit `%` and `/`, and reuse the row's grey values (15 byte loads per pixel now). In `quality_sums`, write all outputs to one buffer and read it once (three waits now). Sums are integers, so results stay identical.
- **P15.** Give nvJPEG the planar buffer (`NVJPEG_INPUT_RGB`; non-interleaved formats use all channels [doc]) and drop the interleave launch and second buffer. Check that the JPEG bytes are identical.

### nvJPEG options: used and not used

| Option | Today | Verdict |
|---|---|---|
| Decoupled host / transfer / device phases, one state per thread | used | right |
| `GPU_HYBRID` then `HYBRID` | used | right for single photos |
| `HARDWARE` + batched | written, not called | P5 |
| Batched decode over 50, `GPU_HYBRID_DEVICE` | not bound | P4, experiment |
| Buffers shared between states and lanes | not used | P10 |
| Own device and pinned allocators | used, with context-wide waits | P7 |
| Memory padding, `REDUCED_MEMORY_DECODE` | not used | try with P7 and P10 |
| `SetExifOrientation` | not used | would remove the rotated copy; backend support is not stated, and pixels must be compared |
| `SetScaleFactor` | not used | hardware backend only; answer change |
| `SetROI` | not used | no use while every photo needs the full frame |
| `UPSAMPLING_WITH_INTERPOLATION` | used | needed for parity, keep |
| `ENABLE_MEMORY_POOLS` | not used | deprecated, ignored since CUDA 11.1 |

NPP and CV-CUDA were rejected earlier on parity (`docs/design/v080_rust/02_sources.md:92`). With letterbox at about 0.3 kernel
ms, there is nothing to win by reopening that.

### Suggested order

1. Instrument: decode seconds by route, nvJPEG phase times with CPU time, slot hold time, stream-wait count per job.
2. Small Rust changes with no pixel change: P9, P8, lane cap (P10.1), blocking waits (P4 A), wait/in-flight settings (P2.1).
3. P1, then P6, then the worker sweep of P2.
4. P7 with a 45 MP set; P10.2 for the 12 GB card.
5. Feasibility tests only: NVDEC HEIC (P3), batched GPU Huffman (P4 B).

## Already good

- One decode per photo; every branch reads that device frame. No decode or CUDA call on async threads.
- Frames, scratch and rotated copies come from a stream-ordered pool, not `cuMemAlloc` per photo.
- Launch jobs hand off by event, and the frame carries fences so it is not freed early.
- Weights are cached per thread; repeated photo sizes upload nothing.
- Face and text warps are one launch per batch. Horizontal pass touches only the source rows the output needs.
- Crop pixels are copied with a pinned 2D copy; nvJPEG encoders and TurboJPEG compressors are reused.
- Budgets are first come first served, bounded in count and bytes, and released on every path.
- The text recogniser's long queue is not under the frame slot.
- Kernels are prebuilt per architecture, no run-time compile. Colour tables are built once per profile and shared.
- The end-of-image check uses `memchr`, so its cost on the runtime thread is small.

## Correctness notes

- `F/kernels.rs:15-17` states the weight upload finds the stream idle. This is outdated for launch threads (P9). Not a wrong answer, but the reason given no longer holds.
- `F/lane_budget.rs` sizes lanes from free memory at start, before models that load later. On a small card the later load can meet lanes that already took the space.
- Photos above 26 MP need more than the per-lane bytes the lane count was sized for. The overrun is temporary, but nothing counts it against a limit.
- If P9 is done, `upload` must keep its wait for buffers read by other streams. Mixing the two up would bring back the illegal-address crash its comment describes.
- No wrong-pixel bug was found in the kernels read.

## Not read

- `F/host/{png,formats,jxl,jp2,psd,svg,modes}.rs`, `F/colour/{classify,curves}.rs` internals, `F/branches/area.rs`, `F/branches/faces/passes.rs`, `F/photo/{faces,expressions,cut,late,derived_files}.rs` beyond their calls into this path.
- `G/input_arena/free_list.rs`, `G/model_calls.rs`; the batchers and TensorRT sessions (other slices).
- Whether nvJPEG passes the lane's stream or the default one to `dev_free` at destroy: needs a trace.
- libheif's default thread count and the Debian package's version: from memory only.

# 09. Review of plan 33 before wave 1 is coded

Read against `int/engine-speed` on 24 Dec 2026, by reading only: nothing was compiled, run or measured. Paths are
under `engine/crates/` unless they start with another top folder; `FE` = `frame_engine/src`. Statements marked
*(driver docs, memory)* were not looked up. `speed-ocr` was reviewed only for file collisions.

Overall: the findings behind the items are real, but no item is ready exactly as written. Of 16 items, 7 are ready
once the change below is in the card, 5 must be split, and 4 move to wave 2 (or are dropped).

## 1. Problems, most serious first

"Fix first" = the card must change before a lane codes from it.

| ID | Item | Problem | Evidence | Fix to the plan |
|---|---|---|---|---|
| **B1** fix first | video 1 (V3) | **The described method cannot meet its own test.** At the decode callback the engine does not know the picture's time, so it cannot keep the picture a still is due on; that condition (in the review, step 2) is missing from the card. The parser would also still *display* the dropped picture, so an undecoded surface would be mapped. `PicParams` is opaque here, so reading the reference flag needs a hand-written FFI layout and new `unsafe`. "Counters unchanged" is false: `frames` counts shown pictures. | `gpu_video/src/ffi.rs:61-65`; `gpu_video/src/session.rs:347-374,437-457`; `FE/video/analyser.rs:352-363,615,638`; still rule `FE/video/sampling.rs:187-195`; review 06 V3 steps 1, 2 | Wave 1: only map on demand (section 2). Wave 2: drop *packets* before the parser by NAL type, H.264 and HEVC only, keeping the due picture, and define what `frames` counts |
| **B2** fix first | admit 1 | **A shrunk permit makes a permanent refusal out of a temporary one.** A photo whose reserve exceeds the budget runs alone, so its `gpu_memory` is rewritten to the permanent `over_budget`. After a shrink others run beside it, and a round-2 memory refusal caused by load would be recorded as permanent. | `FE/photo/mod.rs:359-363,549`; pinned by `FE/photo/tests.rs:482-504` | Never shrink a photo with `source.reserve > budget_bytes`. Add that test |
| **B3** fix first | admit 1 | **After the shrink, later scratch is charged to nobody.** Round 2, late inputs, signals and renditions allocate `rows x width x 12` bytes each (4000 rows x 1440 = 69 MB) and `DeviceCap` refuses at once, it does not wait. Settings only demand `budget <= pool`. Shipped margins: `library` 512 MiB, `full` 2048 MiB. Wave 0's `BUDGET_MIB=4096` with the 4096 pool leaves **zero**. | `FE/photo/budget.rs:29-54`; `gpu_frame/src/budget.rs:4-6`; `gpu_frame/src/frame_pool.rs:139-142`; `FE/settings.rs:369`; `FE/engine/mod.rs:52-54`; `config_templates/profiles/{library,full}.json` | Shrink to frame bytes **plus the largest scratch the photo's later steps can need** (or state the rule pool - budget >= launch threads x largest scratch and refuse less at start). Wave 0 must raise `POOL_MIB` together with `BUDGET_MIB` |
| **B4** fix first | admit 1 | The permit cannot be shrunk where the card says. It is boxed as `dyn Send + Sync`, moved into the `Frame`, and the frame is put in an `Arc` on the lane. The lane's file list lacks what must change. | `FE/photo/device.rs:66`; `FE/photo/mod.rs:499`; `FE/admission.rs:45-55`; `FE/engine/gpu.rs:426-435`; `FE/photo/fake.rs:466-470` | Name the shape: a trait `FrameHold { fn shrink_to(&mut self, bytes) }` replacing the `dyn`; call it after `lane.synchronize()` (gpu.rs:428) and before `Arc::new(frame)`. Both the count gauge and the KiB must fall; not smaller = no-op. Add the three files to the lane |
| **B5** fix first | admit 2 | **One deadline covers both waits.** With a CPU decode (0.5 s and more) between them, the device wait can expire after the decode was paid, so a refusal throws the decode away and the retry repeats it: the failure 02:F4 complains about, made worse. | `FE/photo/mod.rs:378-415` | A fresh device deadline after the decode (depends on admit 3's rule) |
| **B6** fix first | admit 2 | The card does not say **where** the decode runs. The finish pool also does file reads and crops, so it is the wrong place. It needs a new CPU pool, a new `Device` method, a thread count, `stage_round1` moved after the device permit (it takes input slices before the decode), and release on cancel between two jobs. That is an async and lifetime redesign to write unseen. | `FE/photo/mod.rs:469-472,575-585`; `FE/photo/device.rs:338-343`; `FE/engine/gpu.rs:105-199,339-359,401-403`; `FE/engine/mod.rs:233-240` | Move to wave 2 as its own lane. Pinning tests that change: `FE/photo/host_tests.rs:28,170,401,432,455-491`, `tests_sources.rs:251`, `tests_combined.rs:63`. State the exception: a JPEG nvJPEG refuses is still host-decoded on the lane with the permit (`gpu.rs:393-397`) |
| **B7** fix first | admit 3 | **"Header before `admit`, body after" cannot be built as written.** The JPEG header walk runs to the EOI marker, host routes probe the whole file, the size and hash claim is checked on the whole buffer, a bucket original is one GET, and byte requests are already in memory. "A refused photo is not read twice" is not testable in the engine: the retry is a new request. | `FE/jpeg_header.rs:305,361`; `FE/photo/source.rs:98`; `FE/host/mod.rs:363-407`; `FE/photo/read/mod.rs:203-212,275-297` | Drop this half and its test |
| **B8** fix first | admit 3 | "Stays the cap for interactive calls": the engine cannot tell interactive from ingest; no class reaches the photo. Longer waits also hold an in-flight slot (128) and the file in RAM, and a photo admitted near the deadline is decoded and then fails. | `FE/pipeline.rs:153-219`; `FE/front/mod.rs:352-369` | Define one rule for all: wait `min(setting, deadline - margin)`, margin = one photo's run time, default 4 s unchanged; raising it for ingest is a wave-0 measurement of the setting. The overload text prints the setting (`FE/photo/budget.rs:162,215`) and must print the real wait |
| **B9** fix first | runtime 2 (R4) | "Fairness and due-time tests unchanged" is wrong: two tests pin exactly today's rule. The item may also move vector bits, while section 3 says a lane that moves a byte stops. | `gpu_sched/src/batcher.rs:430-467`; `gpu_sched/tests/batcher.rs:95-108` (4 then 2 becomes 7), `:160-173` ([0,1] becomes [0,1,2]) | Name both tests as rewritten. Write the exception into section 3 and the bar that judges it. Merge this item **last**, alone, so a moved golden points at it |
| **B10** fix first | runtime 3 (R6) | The setting reaches the wrong files. The context is first retained by `Context::new(0)` in `engine/mod.rs`, before `gpu_native::open`; that path does not use `gpu_runtime/src/cuda.rs`. `cuDevicePrimaryCtxSetFlags` has no safe wrapper, so it means new `unsafe` with a strict order. | `FE/engine/mod.rs:199-201`; `FE/engine/gpu_native.rs:55-61`; cudarc 0.19.10 `src/driver/safe/core.rs:385,398` | Use the safe `set_blocking_synchronize` / `set_flags` of cudarc through a **new** method on `gpu_frame::Context` (do not change `Context::new`: about 15 test files call it), called right after line 199. No "already active" case is then left to handle |
| **B11** fix first | runtime 3 (R6) | Default `block` is unmeasured (section 7 asks the question itself). The flag does not cover `cuEventSynchronize` on events made without `CU_EVENT_BLOCKING_SYNC` *(driver docs, memory)*, so the video convert wait keeps spinning. | `gpu_frame/src/cuda/event.rs:57-62,93-105`; `FE/video/card.rs:710-718` | Default `auto` (today's behaviour); flip after the A/B. State what the flag does not cover; video 2 removes that wait |
| **B12** fix first | video 2 (V7) | The card says `peak_maps_at` gives plain frames "the peak rows only". It is the opposite: `peak_at` gives peaks, `peak_maps_at` gives peak plus map. Reading different things on plain and detector frames needs a flag through the traits `Visual` and `VisualBackend` and an optional map (`ResponseMap` asserts `n x n`), in files outside the lane, for about 10 us per frame by the review's own figure. | `gpu_nn/src/kernels/track.rs:680-731`; `gpu_track/src/visual.rs:34,79-112`; `gpu_track/src/dcf/backend.rs:87,135-158`; `gpu_track/src/sort.rs:462,480-492,693` | Split. Wave 1: use `peak_maps_at` on **every** frame (halves the read, no trait change; new layout `[target][4 + n*n]` in `device.rs:480-482,614-621`). `peak_at` then has no product caller: gate or delete it, or `check_rust_unused_pub.py` fails. Peak-only plain frames: drop |
| **B13** fix first | video 2 (V4) | The device wait needs an API that does not exist: the tracker's stream is a cudarc stream, the event a `gpu_frame::Event`. `await_convert` gets only the slot, while each tracked group has its own backend and stream. | `gpu_frame/src/cuda.rs:294,321`; `gpu_track/src/dcf/device.rs:400-404`; `FE/video/analyser.rs:853`; `FE/video/analyser/cards.rs:132` | Add `Event::order(&self, ctx, &CudaStream)` beside `record_on` with the same context check (one new `unsafe`, stated in the card). Change `await_convert(slot, backend)` and call it per visual before `step_with`. Implementers: `card.rs:710`, `test_support.rs:434`, `tests/fences.rs:116` |
| **B14** fix first | crops 4 | One line for two jobs that differ. `run_signals` is one awaited function and needs a start/finish split and a field in `Later`. Renditions already start before the cuts; moving them ahead of round 2 puts a long job in a FIFO launch pool of `cores / 6` threads in front of the crop, face and line launches that feed the models. A test pins the order. It also adds uncharged scratch (B3). | `FE/photo/quality.rs:29-75`; `FE/photo/phases.rs:61-71,107-127`; `FE/engine/mod.rs:52-54`; `FE/photo/text_tests.rs:271-287` | Signals only: start after round 1, collect in `finish`, keep "a failed job ends only the branch". Renditions stay. Add `photo/{quality,phases}.rs` to the lane |
| **B15** fix first | rules, files | `FE/metrics.rs` (976 lines) and `FE/settings.rs` (953) sit under a hard cap of 1000; several lanes add to both and **no lane owns `metrics.rs`** or `engine/mod.rs`. | `scripts/codegen/check_file_size.py:8,51` | One coordinator commit first: split both files by concern. Then the ownership of section 3 |
| **B16** fix first | rules | The plan and `33_engine_speed_review/` are untracked, so a worktree cut from the branch does not have them. `33_engine_speed_baseline.md` is linked and does not exist. | `git status`; plan lines 70, 263 | Commit plan and reviews (and a baseline file) before cutting lanes |
| B17 | admit 1, runtime 3, ocr D0 | A new series is more than a line in `metrics.rs`: the contract list, its JSON, the family golden and the test that fills every family. | `scripts/codegen/frame_engine_contract.py:309-343`; `contracts/json/frame_engine_v1.json`; `frame_engine/tests/golden/metrics_families.json`; `frame_engine/tests/parity_metrics.rs:21-91` | List these in section 3 "Metrics"; one owner regenerates them after the merge. Adding the label `route` to `stage_seconds` changes an existing series read by dashboards and scripts: add a separate series instead |
| B18 | runtime 3 | A new `OP_*` also needs the generated page and key list, and a settings golden. | `src/config/env_catalog.toml:1-6`; `scripts/codegen/env_reference.py`; `FE/../tests/parity_settings.rs:29-54` | Add to section 3 "Settings". No compose line is needed: `env_file` passes it (`docker-compose.yml:13-17,162`) |
| B19 | runtime 1 (R2) | The test place is wrong: `UnitRunner` is `pub(crate)`. Answering early inside `complete_oldest` would break an existing test. | `gpu_runtime/src/unit.rs:79-94,215-221,717-737` | Drain in `launch_unit` after `push_back`: while the front is `Settled`, pop and resolve. Test inline in `unit.rs` |
| B20 | runtime 4 (R13) | The second hash is deliberate: the bytes that are deserialized are the bytes checked. Removing either changes how a corrupt plan is handled. It saves load time only. | `FE/models/trt/device.rs:9-11,139-150`; `FE/models/trt/engine_dir.rs:281-296`; `frame_engine/tests/trt_engine_dir.rs` | Drop from wave 1 |
| B21 | runtime 4 against ocr | `speed-ocr` D0 gives `RangeRows` two counters; its only product constructor call is in `trt/device.rs`, listed as `speed-runtime`'s. `models/metrics.rs` is in no list. | `FE/models/trt/device.rs:228`; `08_ocr_design.md` D0 | With B20 done, give `trt/device.rs` and `models/metrics.rs` to `speed-ocr` |
| B22 | crops 2 (P12) | Each call owns its slice and returns it with the answer; sharing needs an `Arc` through the generic device input and new window accounting in `photo/calls.rs`. Gain about 0.3 ms of kernel time, only with several detectors. | `FE/photo/device.rs:230-244`; `FE/engine/gpu.rs:861-896`; `FE/photo/rounds.rs:112-144`; review 01 P12 | Wave 2 or drop |
| B23 | crops 1 (P9) | The change is right for the weight sets: every user launches on the stream it uploaded on. Two uploads must keep the wait: `Gpu::colour_table` (a temporary stream, read by all lanes) and callers that hand the buffer to another stream. The "stub count of stream waits" cannot be written: the fake device runs no kernels and `FramePool` is concrete. | `FE/kernels.rs:732-741`; `FE/engine/gpu.rs:290-296,828-833`; `FE/branches/derivatives.rs:394-395`; `gpu_frame/src/frame_pool.rs:150-165` | Add `upload_ordered` beside `upload`, used only by `PrepKernels::weights` (and the thread's own table, `gpu.rs:557`). Proof: goldens plus a measured row. Fix the module text `kernels.rs:15-18` |
| B24 | crops 3 (P8) | "No longer count toward the threshold" is not something the driver offers; it is one pool. The fix is a higher threshold or a second pool. | `gpu_frame/src/frame_pool.rs:79-85`; `gpu_frame/src/nvjpeg/alloc.rs:106`; `gpu_frame/src/cuda.rs:703-734` | Threshold = cap + lane budget through a second constructor (11 files call `new`), called at `FE/engine/mod.rs:228` |
| B25 | crops 5 (P15) | Planar input goes into `encoder.rs`, not `derivatives.rs`, and needs "same JPEG bytes" shown on a card. | `gpu_frame/src/nvjpeg/encoder.rs:316-354`; `FE/branches/derivatives.rs:394-407` | Wave 2 |
| B26 | video 3 (V9) | The admission check, the estimate and `true_up` must all add the same term, or the first frame takes it off again. The card also drops the review's bug in the same lines: a reduction gives back the **whole** charge and asks again, so another video can take the room and this one fails busy. | `FE/video/analyser.rs:225-250,411-430`; `FE/video/stage.rs:404-431`; tests `FE/video/analyser/tests/lookahead.rs:35-45,291-360` | Say so; include the fix (charge the smaller amount first or shrink in place). Check the smallest profile (727 MiB pool) still admits what it admits today |
| B27 | video 4 (V11) | Reused events are unsafe here: slots, held pictures and fences keep an `Arc<Event>` and ask the host whether it is done; a re-recorded event answers for later work. The descriptor half is fine, but the block must belong to the video's stream, not to the shared kernels object. | `gpu_frame/src/cuda/event.rs:80-105`; `FE/video/card.rs:162-182,447-449`; `FE/video/kernel.rs:171-198` | Descriptor block in `Writer`, refilled in stream order. Drop "events are reused" |
| B28 | wave 0 | `WORKERS` 24 or 32 alone shrinks each photo's input window (region / workers) to 43 or 32 MiB; 64 MiB is what the largest first round needs. The A/B would measure that, not the count. | `FE/engine/mod.rs:277`; `tests/test_frame_engine_profile_sizes.py` (`LIBRARY` comment) | Raise `OP_FRAME_ENGINE_INPUT_MIB` to 64 x workers in the same run. A winner also changes `config_templates/profiles/*.json` and that test |
| B29 | sections 3, 5 | Section 3: compile and commit per lane, then merge. Section 5: merge, then compile. | plan lines 81-85, 242-245 | Keep section 3's order |
| B30 | section 6 | `gpu_device_tests.sh` reads a git-ignored input file a worktree lacks. Missing: the device-test type check, `tests/native`, the pre-push hooks, contract drift. | `scripts/test/gpu_device_tests.sh:9-10,42`; `.pre-commit-config.yaml:609-690` | Add `--env-file <main checkout>/scripts/test/test_inputs.env`; `pytest tests/native -m native`; `pre-commit run --all-files --hook-stage pre-push`; `make contracts-check` |
| B31 | wave 1 judgement | Five lanes merge before one benchmark, so a slower row has no owner. | plan section 6 | Keep each lane's merge commit separate and revertible; bench once with R4 out and once with it in |

### Review findings in no wave

| Finding | Suggestion |
|---|---|
| 01:P7: every nvJPEG free waits for the whole context (`gpu_frame/src/nvjpeg/alloc.rs:127-146`); photos over 26 MP do it each time (`gpu_frame/src/nvjpeg.rs:302-313`) and stall every model and video | Wave 2. More important than P8 for a library with 45 MP files |
| 01:P10: lanes hold a full buffer set each; matters on the 12 GB card the plan names as a requirement | Wave 2; the lane cap is small |
| 02:F10, 02:F13, 03:R14, 04:K6 to K8, 05:F11, 05:F13, 06:V06, 06:V8, 06:V10 | List under "Not planned here" with one reason each |
| 01:P4 and 05:F12 | Covered by runtime 3 and by the ocr lane; say so |

## 2. Verdict per wave-1 item

| Item | Verdict |
|---|---|
| speed-admit 1 (permit shrink) | **ready with the change stated**: B2, B3, B4, B17 |
| speed-admit 2 (host decode before permit) | **move to wave 2** (B5, B6); pinned upload too, after a measurement |
| speed-admit 3 (wait, header first) | **split**: the wait rule of B8 is ready; "header before admit" is dropped (B7) |
| speed-runtime 1 (answer at once) | **ready with the change stated**: B19 |
| speed-runtime 2 (any batch size) | **ready with the change stated**: B9; merged last |
| speed-runtime 3 (blocking waits) | **ready with the change stated**: B10, B11, B18 |
| speed-runtime 4 (one hash) | **move to wave 2** or drop: B20 |
| speed-crops 1 (weight upload waits) | **ready with the change stated**: B23 |
| speed-crops 2 (shared letterbox) | **move to wave 2** or drop: B22 |
| speed-crops 3 (pool threshold) | **ready with the change stated**: B24 |
| speed-crops 4 (early start) | **split**: signals ready (B14); renditions stay where they are until measured |
| speed-crops 5 (rendition buffer) | **move to wave 2**: B25 |
| speed-video 1 (skip pictures) | **split**: map on demand in wave 1 (a `FrameSink` method, default "wants it", asked in `Core::show` before `make_room`; the skipped picture is still counted, and is never skipped until the decoder's charge has been made true once); dropping pictures is wave 2 (B1) |
| speed-video 2 (tracker waits and reads) | **split**: device wait (B13) and `peak_maps_at` on every frame are ready; peak-only plain frames are dropped (B12) |
| speed-video 3 (charges) | **ready with the change stated**: B26 |
| speed-video 4 (allocations) | **split**: descriptor block ready; event reuse dropped (B27) |

What is left of `speed-crops` is three small changes. It can stay a lane, or go to `speed-admit`, which already
owns the neighbouring files.

### Dependencies between lanes the plan does not state

- Permit shrink and the early signals (crops 4) both raise uncharged scratch: size B3's margin with both in.
- Runtime 2 sends sizes other than the preferred ones more often. Sessions already hold every size, so nothing is
  refused today, but wave 2's `speed-contexts` must be designed from the measured sizes and not before.
- Runtime 3 (`block`) adds a wake-up to each host wait; crops 1 and video 2 remove host waits. Measure the setting
  after those are merged, at one photo in flight and at 128.
- Admit 3's longer waits and `speed-ocr`'s D5 both spend the request deadline: agree one margin.

## 3. Corrected file ownership

Before any lane: the coordinator commits the plan and reviews, and splits `FE/metrics.rs` and `FE/settings.rs`.

| Lane | Owns |
|---|---|
| coordinator (after the merge) | `scripts/codegen/frame_engine_contract.py`, `contracts/`, `tests/golden/metrics_families.json`, `tests/golden/settings_cases.json`, `tests/parity_{metrics,settings}.rs`, `src/config/env_catalog.toml` and its generated files. Lanes list the rows they need in the hand-back |
| `speed-admit` | `gpu_frame/src/budget.rs`; `FE/admission.rs`; `FE/photo/{mod,budget,device,fake}.rs`; `FE/engine/{slots,gpu}.rs`; the budget part of the split settings and metrics files; `FE/photo/tests.rs`. **Not** `FE/front/mod.rs` or `FE/host/` (no item left there) |
| `speed-runtime` | `gpu_runtime/src/{unit,runner}.rs`; `gpu_sched/src/batcher.rs`, `gpu_sched/tests/batcher.rs`; `gpu_frame/src/cuda.rs` (the flag method); `FE/engine/mod.rs`; the wait part of the split settings and metrics files. **Not** `gpu_runtime/src/cuda.rs`, `trt/engine_dir.rs`, `trt/device.rs` |
| `speed-ocr` | its list, **plus** `FE/models/trt/device.rs`, `FE/models/metrics.rs`, `FE/models/trt/range/tests.rs` |
| `speed-crops` | `FE/kernels.rs`; `gpu_frame/src/frame_pool.rs`; `FE/photo/{phases,quality,quality_tests}.rs`. **Not** `FE/branches/{embed,derivatives}.rs` or `FE/photo/rounds.rs` |
| `speed-video` | `FE/video/`; `gpu_video/src/`; `gpu_track/src/dcf/device.rs`; `gpu_nn/src/kernels/track.rs`; `gpu_frame/src/cuda/event.rs`; `frame_engine/tests/video_letterbox_device.rs` |

Overlaps that remain, each one or two independent lines, applied by the owner from the other lane's hand-back:

| File (owner) | Line needed by |
|---|---|
| `FE/engine/mod.rs:228` (`speed-runtime`) | `speed-crops` 3, the pool constructor |
| `FE/engine/gpu.rs:557` (`speed-admit`) | `speed-crops` 1, the ordered upload of the thread's colour table (optional) |

Files near the 1000-line cap that a lane edits: `FE/video/analyser.rs` 977, `gpu_frame/src/cuda.rs` 963,
`FE/engine/gpu.rs` 918, `FE/photo/tests.rs` 903, `FE/kernels.rs` 902, `gpu_nn/src/net/cuda/trunk/session.rs` 897.
`analyser.rs` needs a split before video 3 and video 1 add to it.

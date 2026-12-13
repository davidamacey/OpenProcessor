# Library-only installs: keep the card memory manageable (plan, 12 Dec 2026)

Status: plan, in progress. The owner asked on 12 Dec that the model sizes be manageable
for library-only installs where possible. Branch to code on: `int/v080` (HEAD `17f01df035` when this was written).
Rust lives in `engine/` (not `native/`).

Evidence marks: **[M]** measured (file named), **[E]** read in the code (file:line at `17f01df035`), **[I]** inferred
arithmetic, to be replaced by the step 0 measurement. Names marked **NEW** do not exist yet (checked with `rg`).

## 0. The user's job, and what this plan changes

A user loads photos. An existing detector finds the objects, the user labels them in their own classes, cluster by
cluster, then trains a model. The photo library is the other half: store, find and organize photos.
The owner's framing (12 Dec): **the library runs a lean model set (the lean photo-library preset); the project (curation) side may load
more and bigger models for clustering and labelling.** Today a library-only install on a big card loads and sizes
everything as if it were a project install, because the install is sized by the card, not by what it runs.

Scope: 0.8.0 scope is frozen (no new features). This plan is a fix to existing work (resource use of the engine and
the installer). Section 9 lists the items that would be new features or owner decisions; they are not coded here.

## 1. What was measured

### 1.1 The comparison numbers, corrected for the shared card [M]

Source: the private comparison rows (`rows.jsonl`, `resources.jsonl`: `nvidia-smi` memory of the whole card, 1 s; kept
outside the public tree). Every row on GPU 0 ran beside another process of the host that the gate allowed:
1,286 MiB on every row. The headline "15.3 GB vs 2.1 GB" is card memory, so both sides carry those 1,286 MiB.

| Stack (S1, 2,000 photos) | Card MiB (min-max over the run) | Own MiB (card - 1,286) |
|---|---|---|
| ours, images 0.7.0w16, native executor, `full` profile, 16x16 in flight (11 Dec) | 15,298-15,332 (flat during a run) | **14,012-14,046** |
| ours, stage-cost cells right after an engine restart (11 Dec) | 14,012 rising to 15,298 over the cells | 12,726 rising to 14,012 |
| ours, images 0.7.0w10, 4 in flight (10 Dec) | 12,812-13,077 | 11,526-11,791 (T11 idle: 11,504) |
| reference photo-library stack, stage-matched (S1) | 2,138-2,140 | **about 854** |
| reference stack on S2 / S6 / S4 | 2,174-2,613 | about 890-1,330 |

Findings:
- Our memory is **flat during a run and the same for the lean preset as for `full`** (15,300 against 15,298 on the matched rows): every model is resident from the start whatever the stages.
- It **grows over the stack's life** (12.7 to 14.0 GiB own over the 11 Dec cells) and never comes back.
- The reference stack's own is under 1 GiB on S1 (its ML loads models lazily and unloads them after a model TTL,
  300 s by default).

### 1.2 What the engine itself reported [M]

The frame engine's own `/metrics`, saved at the end of two 10 Dec runs
(two private run folders, same values in both). `op_frame_engine_model_device_bytes` is a model's leases: its weights plus its session arena
(`engine/crates/frame_engine/src/models/metrics.rs:95`, filled from the ledger snapshot at
`models/in_process.rs:296`).

| Item | MiB | Config that sized it |
|---|---|---|
| `pe_image_encoder` | 1,928.5 | FP16 session: FP32 weights 1,210 + FP16 copy about 605 + arena about 114 at batch 32 [I] |
| `pe_text_encoder` | 1,390.4 | FP32 always (no FP16 text session, `vit_rs/src/clip/device.rs:49`), batch 32 |
| `scrfd_10g_bnkps_uint8` | 1,124.8 | max batch 64 (the arena is linear in the max batch, plan 16 row 1) |
| `yolov11_small_trt_end2end` | 954.0 | max batch 64 (profile `full`) |
| `paddleocr_det_trt_uint8` | 846.2 | batch 1, arena planned for a 1920x1920 input (`ppocr_rs/src/graph/det.rs:18`, `models/ocr.rs:50`) |
| `arcface_w600k_r50_uint8` | 812.8 | max batch 128 (committed config) |
| `pe_crop_encoder` | 721.2 | same weights as `pe_image_encoder` at 224 (files byte-identical), batch 32 |
| `paddleocr_rec_trt_uint8` | 657.8 | max batch 16, widths up to 2048 |
| plate detector + reader | 133.6 | |
| **models total** | **8,569** | of which `op_frame_engine_weight_store_bytes` = 3,010 (shared tensors once) |
| input region (`OP_FRAME_ENGINE_INPUT_MIB`) | 1,024 | profile `full` (`config_templates/profiles/full.json`) |
| colour table | 96 | fixed |
| nvJPEG lane buffers | 137-142 | 16 lanes, grow-only |
| **reported total** | **about 9,830** | against 11,504 own at idle: about 1,670 MiB not in any gauge |

The unreported 1,670 MiB [I]: the CUDA context (about 336 MiB measured at W0, plan 16 section 1), the frame pool's
reserved memory (a stream-ordered pool whose release threshold is its whole cap, so it keeps its high-water mark,
`gpu_frame/src/cuda.rs:702`, `frame_pool.rs:80`), the captured graphs and the per-session kernel runtimes.

The +2.5 GiB from w10 (11.5) to w16 (14.0) has no engine scrape; the likely parts [I], to be attributed in step 0:
16 photos in flight instead of 4 (the frame pool high-water, cap 4,096 MiB, budget 2,048 MiB), the **OCR detector's
lazy shapes** (each held shape "costs about 25 MiB of graphs on the card", up to 64 held; S1 asks for 44,
`ppocr_rs/src/buckets.rs:80-85`, so about 1.1 GiB that appears during a run), the recogniser's lazy widths (up to
32, `buckets.rs:79`), and FP16 sessions added for more families (each FP16 session keeps an FP32 copy, 2.2 below).

## 2. Findings in the code

### 2.1 What loads on the card, and who decides [E]

- The engine loads exactly `OP_FRAME_ENGINE_PRELOAD` and nothing on its own: "the engine never loads or evicts on its
  own (preload, on demand and idle unload are Python's policy and arrive as these calls)"
  (`engine/crates/frame_engine/src/repository/native.rs:4-5`; preload at `engine/native.rs:166`).
- Compose default: `OP_FRAME_ENGINE_PRELOAD=${OP_MODEL_PRELOAD:-yolov11_small_trt_end2end,scrfd_10g_bnkps_uint8,
  arcface_w600k_r50_uint8,mobileclip2_s2_image_encoder,mobileclip2_s2_text_encoder,paddleocr_det_trt_uint8,
  paddleocr_rec_trt_uint8,pe_image_encoder,pe_crop_encoder,pe_text_encoder,plate_detector,plate_reader}`
  (`docker-compose.yml:151`).
- `compose_model_preload` (`scripts/lib/compose_files.sh:67-100`, function at `:76`) trims that default only for faces off, for the
  embedding family `OP_CORE_ENCODER` does not name (`compose_inactive_encoder_models`, `:32-41`) and for a missing
  user-supplied plate detector. **It never looks at the tiers for anything but the encoder.** A library-only install
  (`core,cropwright,render`) with the default PE encoder preloads: detector, SCRFD, ArcFace, OCR det and rec, PE
  image, PE crop, PE text, plate detector (if supplied) and reader.
- `footprint_preload` (`scripts/lib/footprint.sh:168-184`) writes a short list only for `tiny` and `small`;
  `standard` prints nothing (the compose default). `OP_MODEL_ON_DEMAND` and `OP_MODEL_IDLE_UNLOAD_S` are
  `true`/`300` for `tiny` and `small` and `false`/`0` for `standard` (`src/config/footprint.py:49-50`, twin in
  `footprint.sh`), and `footprint_env_lines` writes nothing for `standard` (`footprint.sh:244-259`).
- The GPU plan of the installer picks the profile from the card's free memory only: `_profile_for_free_gb` gives
  `full` from 40 GB free (`setup-openprocessor.sh:1035-1036`, used at `:1223`, `:1250`); `_frame_engine_sizes_for_profile`
  gives `full` "1024 4096 2048 16 16" (region, pool, budget, lanes, workers) and every other profile the smallest
  sizes (`:1044-1049`). The plan already knows whether the curation tier is on (`curation_on`, `:1463-1464`) but
  does not use it for the profile.
- The profile rewrites `max_batch_size` of the detector, the FP32 face pair and the MobileCLIP towers
  (`update_config_profile_settings`, `scripts/lib/config.sh:126-160`; mapping `:54-79`; `full` = 64, preferred
  `8, 16, 32, 64`). The uint8 face pair, OCR and plate models keep their committed max (`generate_uint8_engine_config`,
  `scripts/lib/config_models.sh:31-43`): `arcface_w600k_r50_uint8` 128, `scrfd_10g_bnkps_uint8` 16 (V5,
  `42682fe517`, merged 12 Dec, after the comparison build `50a6789aac`), PE image, crop and text 32.
- **Disabled stages do not load models once on-demand is on.** The ingest plan is built from the chosen stages
  (`src/services/engine_inference.py:241-288`) and `plan_models` lists exactly the plan's models
  (`:291-308`); `process_reloading` loads those and only those (`:443-462`, `src/clients/model_residency.py:110-122`).
  With `OP_MODEL_ON_DEMAND=false` (every `standard` install) the preload list decides instead, so a disabled stage's
  model is resident all day.
- the lean photo-library preset (`like_immich` in the code until the rename lane merges) = `embed_frame, faces, ocr, near_duplicates, previews` (`src/domain/processing_choice.py:131-135`):
  PE image (or MobileCLIP image), the face pair, the OCR pair; plus the active family's text tower for search. It
  needs no detector, no crop encoder and no plate models. The library default preset is `full` (`:196`), which does
  need them.
- Not on the card for a library-only install [E]: `api-py` has no CUDA library (only `nvidia-ml-py`; `faiss-cpu`,
  `requirements.txt:25`, `:70`); there is no Triton service in 0.8; the Rust video service is off unless
  `OP_VIDEO_ENGINE_PORT` is set (compose sets none); the DeepStream video engine is profile `video` (opt-in); the
  media and render workers use NVDEC/NVENC per job, not resident. The frame engine is the only resident CUDA process.
  The 1,286 MiB on GPU 0 belonged to another process of the host, not to the install.

### 2.2 What holds memory per model [E]

- **One CUDA context.** Every runtime opens the device's primary context (`gpu_runtime/src/cuda.rs:133`,
  `gpu_frame/src/cuda.rs:70`; cudarc 0.19.10 `CudaContext::new` calls `cuDevicePrimaryCtxRetain`). Nothing to gain.
- **A runtime and stream per capturing session**, kept for the engine's life and reused after an unload
  (`frame_engine/src/models/device.rs:80-103`): kernel modules and a cuBLASLt handle per runtime (small; measured in
  step 0).
- **FP16 sessions keep an FP32 copy of the weights resident.** `PrecisionSessions::load_in_with` always uploads
  the FP32 weights (`upload_f32`, `gpu_nn/src/net/cuda/dual.rs:334`) and, for FP16, the FP16 copy beside them
  (`upload_fp16`, `:373`); the FP32 copy is held by the rerun (`Rerun { _weights }`, `dual/rerun.rs:21-30`). So an
  FP16 model holds 1.5x its FP32 weights. Lane B2 (`v8-vp-sessions`, merged `041fc11fc5`, in the comparison build)
  removed the FP32 graphs and the FP32 warm-up and made the rerun per image (`dual.rs:1-15`, `dual/plan.rs:1-9`);
  it did not remove the FP32 weights. **The TensorRT executor already opens its FP32 rerun engine lazily**, on the
  first flagged image, with a lease of its own, and fails that batch with `Fault::OutOfMemory` when the lease is
  refused (`frame_engine/src/models/trt/device.rs:12-14`, `:229-235`). The two executors differ for no stated reason.
- **Arenas are planned for the largest batch**, linear in `max_batch` (`dual/plan.rs:43-55`; plan 16 row 1): SCRFD
  at 64 about 1,100 MiB, YOLO at 32 about 450 MiB [M on the planner, plan 16 line 46].
- **One graph per batch size `1..=max_batch`** per shape (`gpu_nn/src/net/cuda/graph.rs:66-67`, `dual/plan.rs:25-27`);
  one input buffer per session, not per size (`graph.rs:187-205`).
- **OCR detector lazy shapes**: up to 64 held at about 25 MiB each; recogniser widths up to 32
  (`ppocr_rs/src/buckets.rs:76-85`). The detector arena itself is planned for 1920x1920 at batch 1 because any
  `det_max_side` shape may arrive (`frame_engine/src/models/ocr.rs:44-52`; `OCR_MAX_DET_SIDE = 1920`,
  `src/domain/frame_engine_wire.py:567`). That arena is the PaddleX semantics; it stays.
- **Frame pool**: `cuMemPoolCreate` with `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD` = the whole cap (`gpu_frame/src/cuda.rs:702-731`,
  `frame_pool.rs:80`): it keeps its high-water mark for the engine's life; nothing trims it and no gauge shows it.
- **Input region**: one `cuMemAlloc` of `OP_FRAME_ENGINE_INPUT_MIB` at start (`gpu_frame/src/input_arena.rs:31-45`,
  `frame_engine/src/engine/mod.rs:225-226`); measured peak use 171-179 MiB at 4 in flight [M, `slab_peak_bytes`].
- **Other allocations** go through cudarc's stream-ordered allocator on the device's default pool (cudarc 0.19.10
  `CudaSlice::drop` calls `free_async`), whose release threshold is 0 by default, so freed model memory goes back to the
  driver at the next synchronize (CUDA Runtime API "Stream Ordered Memory Allocator": `cudaMemPoolAttrReleaseThreshold`
  default 0). An unload therefore frees its weights and arena; step 0 checks it on the card.
- **TensorRT executor**: scratch per context with `kUSER_MANAGED` (`gpu_trt/src/context.rs:1-13`), sized by the
  engine's optimisation profile. An engine whose profile max is larger than the config's max still counts as current
  (`covers`: `p.max >= max`, `frame_engine/src/models/trt/engine_dir.rs:378-386`), so lowering `max_batch_size` does
  not shrink TensorRT scratch until the engine is rebuilt. `auto` picks TensorRT for every family where an engine is
  current (`models/executor.rs:113-125`), so both executors matter.
- Weights on disk (FP32 safetensors, comparison build): PE text 1,350 MiB, PE image 1,210,
  PE crop 1,210 (byte-identical to PE image), ArcFace 166, OCR rec 73, OCR det 58, YOLO11 s 36, SCRFD 16, plate
  reader 3.

### 2.3 The breakdown of the 15.3 GB card figure [M + I]

| Part | MiB | Mark |
|---|---|---|
| another process of the host (not ours) | 1,286 | M |
| models: weights + arenas (w9/w10 scrape) | 8,569 | M |
| input region (profile `full`) | 1,024 | M |
| colour table + nvJPEG | about 235 | M |
| context, frame pool reserve, graphs, runtimes | about 1,670 | I (idle own 11,504 minus the above) |
| growth to w16 at 16 in flight: OCR lazy shapes (up to about 1.1 GiB on S1), frame pool high-water at 16 in flight, more FP16 sessions | about 2,500 | I |
| **card** | **about 15,300** | M |

PE-Core L/14-336 against MobileCLIP2-S2: PE image + crop + text hold about 4,040 MiB in the scrape (1,929 + 721 +
1,390); MobileCLIP2-S2 is a 512-d tower in ViT-B-32's cost class (plan 10 section 4). OCR is about 1,500 MiB
(det 846 + rec 658), the face pair about 1,940 MiB at batch 64/128, plate about 134 MiB, segmenter and VLM 0 (not in
the library tiers).

## 3. Documented patterns read first

| Topic | Page | What it gives this plan |
|---|---|---|
| Stream-ordered pools | CUDA Programming Guide 4.3 "Stream-Ordered Memory Allocator" (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html); CUDA Runtime API "Stream Ordered Memory Allocator" (https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html); Driver API (https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MALLOC__ASYNC.html) | release threshold default 0; a high threshold plus `cuMemPoolTrimTo(pool, 0)` after a stream sync at the end of a phase is the documented way to keep a pool warm during work and give memory back after; `CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT` / `_HIGH` and `USED_MEM_CURRENT` / `_HIGH` report what a pool holds |
| Device memory info | CUDA Driver API "Memory Management", `cuMemGetInfo` (https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) | card-wide used/free, already read by the governor's probe |
| Lazy loading | CUDA Programming Guide "Lazy Loading" (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html) | modules load functions on first use (default since CUDA 12.2): per-runtime module cost stays small |
| CUDA graphs | CUDA Programming Guide "CUDA Graphs" (cited by `gpu_nn/src/net/cuda/graph.rs:17`) | a graph keeps its buffers at captured addresses: a size not captured holds no graph memory |
| TensorRT scratch | TensorRT "Weight Streaming" (https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/weight-streaming.html); `ICudaEngine` reference (https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/c-api/classnvinfer1_1_1_i_cuda_engine.html); "Optimizing TensorRT Performance" (https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html) | `getDeviceMemorySizeForProfileV2` is per optimisation profile (a smaller profile max is a smaller scratch); `kUSER_MANAGED` + `setDeviceMemoryV2` lets the application place and share scratch; weight streaming needs `kWEIGHT_STREAMING` at build and a strongly typed network and trades speed for memory |
| cudarc 0.19.10 | crate source `src/driver/safe/core.rs` (`CudaContext::new` retains the primary context; `alloc` / `CudaSlice::drop` use `malloc_async` / `free_async` when the device supports pools) | one context, freed memory returns through the default pool |
| Model TTL | the reference stack's model TTL (300 s, already mirrored by `DEFAULT_IDLE_UNLOAD_S`, `src/clients/model_residency.py:95-96`); Triton "Model Management" (explicit load/unload, cited by `src/services/models/idle_unload.py:6-8`) | lazy load + idle unload is what keeps the reference stack under 1 GiB; we already have both, off on `standard` |

Rejected after reading (with reason): **TensorRT weight streaming** (helps only when a model's weights exceed the
budget; ours fit, and it slows every batch); **one scratch shared by all models** (`kUSER_MANAGED` allows it, but our
models run at once on their own streams since B2; sharing would serialise them; revisit only if step 0 shows
arenas still dominate after the batch caps).

## 4. The budget per install kind

The served budget is a field of the GPU profile, so the installer, the docs and the gate read one number.
NEW field `vram_budget_mib` in `config_templates/profiles/*.json` (own memory of the frame engine process, steady
peak during an S1 ingest at the profile's in-flight count; card memory of other processes excluded).

| Install kind | Profile | Budget (ingest peak, own) | Idle after `OP_MODEL_IDLE_UNLOAD_S` + 60 s | Why |
|---|---|---|---|---|
| Library only, lean preset, PE encoder | NEW `library` | **5,120 MiB** (stretch 4,096) | **2,048 MiB** with the PE text tower resident; **768 MiB** with nothing resident (owner question 1) | floor below |
| Library only, lean preset, MobileCLIP encoder | `library` | 3,328 MiB | 768 MiB | the PE parts swap for MobileCLIP2-S2 |
| Library only, default `full` preset | `library` | 6,656 MiB | as above | adds detector, crop encoder and plate models at the lean batch |
| Project install (curation tier), `full` | `full` (unchanged name) | 10,240 MiB | n/a (standard keeps everything resident) | today's 14,000 minus the batch caps, the lazy FP32 copy and the OCR shape fix |

**The floor for a lean library with PE, and why the reference stack's ~0.85 GiB is not reachable during ingest [I]:**
context and runtimes about 400; weights at their served precision: PE image FP16 605, PE text FP32 1,350, faces about
110, OCR about 130 (2,195); arenas at max batch 16: PE image about 60, SCRFD about 275, ArcFace about 70, OCR det
846 (fixed by the 1920 side), OCR rec about 330 at batch 8 (about 1,580); frames, input region, nvJPEG and colour
table about 800. Total about 5,000 MiB. PE-L (300 M parameters, FP32 text tower) and PP-OCRv6's detector at a 1920
side are 3x to 5x the reference stack's ViT-B-32 and PP-OCRv5 mobile; the model choice is the owner's (section 9), not this plan's.
At idle the same install can be that small: everything but the context, the colour table and (optionally) the text
tower unloads, and the frame pool is trimmed.

The budgets are proposals; step 0 and the wave replace each with the measured value, written into the profile JSON
and `docs-site/docs/deployment/gpu-sizing.mdx` in the same commit. A budget is never raised to make a run pass:
an over-budget run is a red that goes back to a lane (section 7).

## 5. Mechanisms, in order of gain per cost

| # | Mechanism | Gain on a library-only install [I] | Cost | Lane |
|---|---|---|---|---|
| 1 | **Size by what the install runs, not by the card**: no curation tier means profile NEW `library` (lean batch, region, pool, budget, lanes, workers) and `OP_MODEL_ON_DEMAND=true`, `OP_MODEL_IDLE_UNLOAD_S=300`, preload only the active family's text tower | disabled stages never load (lean preset: -954 YOLO, -721 crop, -134 plate); region 1,024 to about 256; pool cap 4,096 to about 1,536; idle unload frees the rest after a run | installer shell + JSON + tests, no engine code | L2 |
| 2 | **Lower committed max batches** where the arena is linear in it: ArcFace uint8 128 to 32, PE text 32 to 8, MobileCLIP text keeps its committed max instead of the profile's | ArcFace about -420, text towers small | config files + one generator | L3 |
| 3 | **FP32 rerun weights loaded on the first flagged image** in the rust executor, as the TensorRT executor already does | PE -1,210, ArcFace -166, OCR det -58, small rest; about -1.45 GiB on any install | `gpu_nn` session code, Opus review | L4 |
| 4 | **Frame pool trimmed when the engine is idle** (`cuMemPoolTrimTo(pool, 0)` after a stream sync, documented pattern) and pool / ledger gauges | the pool high-water (up to the 2,048 budget) back after a run; makes the rest measurable | `gpu_frame` + engine metrics | L1 |
| 5 | **OCR detector lazy shapes held at less cost** (decided from the step 0 per-shape figure: no graph for a lazy shape, or a lower cap where reloads stay rare) | up to about -1.1 GiB on S1 | `ppocr_rs` + `models/ocr.rs` | L5 (wave 2) |
| 6 | **TensorRT engine current only at the config's max batch** (`covers` exact on `max`), so a lowered max rebuilds a smaller engine instead of keeping the old scratch | the TensorRT executor gets mechanisms 1-2 too | one function + tests | L6 |
| 7 | Fewer captured sizes | follows from 1-2 (graphs `1..=max`); no separate change | none | - |
| 8 | One CUDA context | already one (2.2) | none | - |
| 9 | FP16 where parity holds | already the default for every image family on sm_80+ (`env.template:900-915`); the text towers have no FP16 session: new capability, section 9 | - | - |

"Unload, await, then load, never reload in place" is kept: mechanisms 1 and 4 use the existing repository unload
(drain, then free) and the existing Python idle-unload pass (`src/services/models/idle_unload.py`, the allow-list
`BASE_MODELS`, preloaded models never unloaded); mechanism 3 opens a second resident (the FP32 copy) beside a loaded
session and never replaces the session's own weights.

## 6. Lanes

Every brief carries the lane rules of the user's CLAUDE.md and the 8-line corner-cut checklist
(`feedback-lane-briefs-corner-cut-checklist` in memory): names from the code (check with `rg`), keep-lists, no
deviation without asking, one commit per concern with hooks on, no `--no-verify`, no push, no merge. Lanes run light
checks only (unit, contract, lint, type, hooks on touched files); every device, live-harness and GPU leg is written
and listed as **pending wave run**. Every worktree shares the main checkout's `.venv` and `node_modules`; Rust lanes use
the shared `sccache` with a per-lane `CARGO_TARGET_DIR`. Each lane reads the official docs of what it touches
(section 3 pages; cudarc 0.19.10 and cudakit 0.3.0 sources for L1 and L4) and cites them in its commit bodies.

Standing rules that apply to every lane: **no shims** (a retired value is refused, not mapped: e.g. `--profile` keeps
refusing unknown names; nothing keeps the old preload list "for compatibility"); **fail closed** (a model that cannot
load fails the call; an FP32 rerun whose lease is refused fails that batch with `Fault::OutOfMemory`, never an answer
from infinities; an over-budget install refuses nothing at runtime but fails the gate); **no widened tolerances**
(outputs must be byte-equal before and after; budgets are not raised to pass); **class identity by name** (models
and classes by name, never index; nothing here touches class indices). Standards: `rules/rust.md`, `rules/python.md`,
`rules/shell.md` gates; contracts are not touched (no route or wire change); `scripts/codegen` ratchets only shrink.

### L1 `v8-mem-visibility`: pool and ledger gauges, idle trim, the budget script (Sonnet, medium)

Files (only these):
- `engine/crates/gpu_frame/src/cuda.rs`: `MemPool::reserved_bytes()`, `reserved_peak_bytes()` (NEW, `cuMemPoolGetAttribute`
  with `CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT` / `_HIGH`), `MemPool::trim_to(bytes)` (NEW, `cuMemPoolTrimTo`).
- `engine/crates/gpu_frame/src/frame_pool.rs`: expose them on `FramePool` (NEW methods `reserved()`, `trim_idle()`;
  `trim_idle` synchronizes the pool's streams first, as the Programming Guide's example does).
- `engine/crates/frame_engine/src/metrics.rs`: NEW gauges `op_frame_engine_frame_pool_reserved_bytes`,
  `op_frame_engine_frame_pool_reserved_peak_bytes`, `op_frame_engine_ledger_bytes{kind="weights"|"workspace"}`
  (from `VramSnapshot.leased_weights_bytes` / `leased_workspace_bytes`, `gpu_runtime/src/governor.rs:432-443`),
  `op_frame_engine_frame_pool_trims_total`.
- `engine/crates/frame_engine/src/engine/mod.rs`: set the gauges in `check` (the health tick, `:334-350`); call
  `trim_idle` when `op_frame_engine_in_flight` has been 0 for `POOL_IDLE_TRIM` (NEW const, 30 s; no new setting).
- `engine/crates/frame_engine/tests/golden/metrics_families.json` (the new families).
- NEW `scripts/bench/gpu_memory_budget.py` (header, `--help`): reads the engine's `/metrics` URL, the engine
  container's host PID (`docker inspect -f '{{.State.Pid}}'`) and `nvidia-smi --query-compute-apps=pid,used_memory
  --format=csv,noheader,nounits --id=<uuid>`; prints one JSON row (own MiB, card MiB, other processes by PID, every
  gauge of 1.2 plus the new ones, sum of `op_frame_engine_model_device_bytes` by model, loaded models from
  `op_frame_engine_model_executor`); with `--profile-json PATH` compares own MiB with `vram_budget_mib` and exits 3
  when over; `--forbid-models a,b` exits 4 when one of them is loaded.
- NEW `tests/bench/test_gpu_memory_budget.py` (synthetic metrics text and `nvidia-smi` lines; no private data).
Red first: a Rust unit test on the fake pool that the trim runs only after the idle time and only at 0 in flight
(red before `trim_idle` exists); the golden metrics test (red until registered); the script test asserting exit 3 over
budget and exit 4 for a forbidden model. Device leg (pending wave): after a run and 30 s idle, `reserved_bytes` falls
to under 64 MiB and `nvidia-smi` own memory falls by the same amount.

### L2 `v8-mem-library-install`: a library-only install is sized and loaded like a library (Sonnet, high; Opus review of the installer paths)

Files (only these):
- NEW `config_templates/profiles/library.json`: `instance_count` 1, `max_batch_size` 16, `preferred_batch_sizes`
  `[4, 8, 16]`, `frame_engine_input_mib` 256, `frame_engine_pool_mib` 1536, `frame_engine_budget_mib` 1024,
  `frame_engine_lanes` 8, `frame_engine_workers` 8, `vram_budget_mib` 5120, `models` "all". (Starting values [I];
  the region must still hold the largest round of model inputs, `tests/test_frame_engine_profile_sizes.py`.)
- `config_templates/profiles/{micro,minimal,small,standard,full}.json`: add `vram_budget_mib` (full: 10240; the
  others from `docs/design/deployment_profiles_plan.md` section 6.3 caps: micro 3277, minimal 7168, small 10752,
  standard 14336), to be replaced by measurement.
- `setup-openprocessor.sh`: in `recommend_plan` (`:1108` on), when `curation_on == 0` and the card would get
  `standard` or `full`, the profile is `library` (a smaller footprint's cap still wins, `:1305-1320`);
  `_frame_engine_sizes_for_profile` (`:1044`) gains the `library` row; `--profile` validation (`:3805`) accepts
  `library`; `write_footprint_env` (`:2164`) writes the residency lines below.
- `scripts/lib/gpu.sh` (`load_profile`, `get_profile_description`), `scripts/lib/config.sh`
  (`get_batch_sizes_string`: `library` = "4, 8, 16").
- `scripts/lib/footprint.sh` and its twin `src/config/footprint.py`: NEW `residency_lines TIERS` /
  `residency_for(tiers)`: with no `curation` tier, `OP_MODEL_ON_DEMAND=true` and `OP_MODEL_IDLE_UNLOAD_S=300` whatever
  the footprint; with `curation`, the footprint's cells as today. `tests/test_footprint_tables.py` keeps the twins equal.
- `scripts/lib/compose_files.sh` `compose_model_preload`: with no `curation` tier in `OP_TIERS`, the derived preload is
  only the active family's text tower (`pe_text_encoder` or `mobileclip2_s2_text_encoder`; owner question 1 may make
  it empty); every other model loads on demand through the plan.
- `scripts/lib/cli_footprint.sh` (the `footprint set` path writes the same residency lines).
- `env.template` (`:945-966` comments: the library-only rule), `docs-site/docs/deployment/gpu-sizing.mdx` (the
  `library` profile row and the budgets table, measured values after the wave), `CHANGELOG.md` (Changed).
- Tests: `tests/installer/test_gpu_plan.py` (an A6000 with tiers `core,cropwright,render` gets `GPU_PROFILE=library`
  and the library sizes; with `curation` it still gets `full`), `tests/installer/test_compose_model_preload.py`
  (library-only tiers derive the text tower only; with curation the list is today's), `tests/installer/test_footprint_choice.py`
  (residency lines), `tests/test_frame_engine_profile_sizes.py` (the `library` region holds the largest round).
Red first: each of those four tests fails on today's code. A second installer run that adds `curation` must move the
install back to the project values (test: the plan with `curation` after `library` gives `full` and on-demand from
the footprint). Live leg (pending wave): a library-only install, S1 lean preset, `gpu_memory_budget.py
--forbid-models yolov11_small_trt_end2end,pe_crop_encoder,plate_detector,plate_reader` exits 0.

### L3 `v8-mem-batch-caps`: committed max batches (Haiku, low; Sonnet if a pinned test needs judgement)

Files: `models/arcface_w600k_r50_uint8/config.pbtxt` (`max_batch_size` 128 to 32, preferred `[8, 16, 32]`),
`models/pe_text_encoder/config.pbtxt` and `models/mobileclip2_s2_text_encoder/config.pbtxt` (to 8, preferred `[1, 4, 8]`;
a search embeds one query, memory themes embed a handful), `scripts/lib/config_models.sh`
(`generate_mobileclip_text_config` keeps the committed max like `generate_uint8_engine_config`), and the tests that pin
the old values (list them with `rg -n 'max_batch_size' tests engine docs-site`; known: `tests/test_committed_model_configs.py`,
`tests/test_face_batch_limit.py` must still pass unchanged because callers split by `engine_inference.model_max_batch`).
Red first: a test that a photo with 40 faces still gets 40 vectors at max 32 (two calls), written against the
existing split; it passes before and after (a guard, proven by mutating the split). Device leg (pending wave): ArcFace
vectors byte-equal at max 32 and max 128 on the S1 500 faces (batch invariance BI-1, plan 06b).

### L4 `v8-mem-lazy-rerun`: the FP32 copy loads on the first flagged image (Sonnet, high; Opus review)

Files: `engine/crates/gpu_nn/src/net/cuda/dual.rs`, `dual/rerun.rs`, `dual/plan.rs` (if the shape needs a flag),
`engine/crates/vit_rs/src/exec/device/captured.rs`, `engine/crates/frame_engine/src/models/device.rs` (only if the
counters need the new outcome), new `engine/crates/gpu_nn/tests/rerun_lazy.rs` (NEW). Do not touch `dual/queued.rs` or
`run.rs` beyond a call site (V4b just changed them).
Design: the FP16 session uploads only the FP16 copy. The rerun keeps what it needs to rebuild the FP32 copy: the model
folder and the checked digest (the same `weights::read` path the load used), not the host values. On the first image
flagged as overflowed it leases the FP32 bytes from the governor, reads and uploads them, binds the rerun's `Bound`s
(eager, never captured, so late addresses are fine) and keeps them until the model unloads, exactly the TensorRT
executor's contract (`trt/device.rs:12-14`). A refused lease or a failed read fails that batch with
`Fault::OutOfMemory` / `Fault::Failed`; the FP16 rows of the flagged image are never returned. Precision-FP32 sessions
are unchanged.
Red first (host, no card): a fake-device test that loading an FP16 session leases only the FP16 bytes (red today:
FP32 + FP16), and that a flagged image leases the FP32 bytes once, and a refused lease fails the batch. Device legs
(pending wave): the existing overflow fixture ("the device overflow rerun on a fixture whose weights overflow an
activation", `01_lane_cards.md:316`) gives rows byte-equal to the eager FP32 forward; `op_frame_engine_model_device_bytes`
of `pe_image_encoder` drops by the FP32 copy; `op_frame_engine_model_fp16_reruns_total` delta 0 on S1.

### L5 `v8-mem-ocr-shapes`: the OCR detector's lazy shapes (Sonnet, high), wave 2

Starts after step 0 has the per-shape cost (bytes per held shape, from L1's ledger gauge across a run and the
`op_frame_engine_model_shape_loads` counter). Files: `engine/crates/ppocr_rs/src/buckets.rs`, `engine/crates/ppocr_rs/src/exec/**`,
`engine/crates/frame_engine/src/models/ocr.rs`, their tests. Decision rule, written into the lane card by the
coordinator: if graphs are most of the 25 MiB, lazy shapes run eagerly (no graph; the detector's compute per photo
dwarfs the launch cost, stage-cost table: OCR 1,036 ms of worker time per photo); if not, lower `MAX_LAZY_DET` only to
a value whose reload count on S1 2,000 stays under 1 % of photos. No change of the shape set, the 32-multiple rule or
`det_max_side` (those change outputs). Bars: OCR outputs byte-equal on S6 and the T7 rows unchanged.

### L6 `v8-mem-trt-exact`: a TensorRT engine is current only at the config's max batch (Haiku, low)

Files: `engine/crates/frame_engine/src/models/trt/engine_dir.rs` (`covers`: `p.max == max`), its tests and
`engine/crates/frame_engine/tests/golden/trt_engine_cases.json` if a case pins `>=`. Red first: an engine record with
profile max 64 is `Stale` (field `profiles`) for a config max of 16. Docs: the refusal names the batch. Effect: after L2
and L3 the install's `engine-build` rebuilds the affected plans once (minutes); `docs-site` operations page for engines
says so (the lane names the page with `rg`).

### Who touches what (disjoint)

| Lane | Rust | Shell / Python / config |
|---|---|---|
| L1 | `gpu_frame/src/{cuda,frame_pool}.rs`, `frame_engine/src/{metrics.rs,engine/mod.rs}`, golden metrics | `scripts/bench/gpu_memory_budget.py`, its test |
| L2 | none | `setup-openprocessor.sh`, `scripts/lib/{gpu,config,footprint,compose_files,cli_footprint}.sh`, `src/config/footprint.py`, `config_templates/profiles/*`, `env.template`, gpu-sizing page, installer tests |
| L3 | none | `models/{arcface_w600k_r50_uint8,pe_text_encoder,mobileclip2_s2_text_encoder}/config.pbtxt`, `scripts/lib/config_models.sh`, pinned tests |
| L4 | `gpu_nn/src/net/cuda/dual*`, `vit_rs/src/exec/device/captured.rs`, `frame_engine/src/models/device.rs`, new test | none |
| L5 | `ppocr_rs/src/{buckets.rs,exec/**}`, `frame_engine/src/models/ocr.rs` | none |
| L6 | `frame_engine/src/models/trt/engine_dir.rs`, trt golden cases | none |

`CHANGELOG.md` is touched by several lanes; each adds its own line under the same heading and the coordinator
resolves the merge hunk by hunk.

## 7. Sequencing and measurement (coordinator)

Rules: GPU 0 or GPU 1 only, **never GPU 2**. GPU 0 matches the comparison rows (A6000); another host process on
GPU 0 is allowed and recorded, never touched. Every timed block is one exclusive hold
(the host lock wrapper, `exclusive 900`, under 10 minutes), `docker compose -p <name>` always,
cpuset `0-11,24-35`, same inputs as the comparison: S1 2,000 photos (`/data/bench_s1`) and the 500-photo manifest of the
stage-cost table. Tools: the comparison row harness, `scripts/bench/stage_cost.py`,
L1's `gpu_memory_budget.py`. No poll loops; background commands and Monitor with a timeout.

1. **Step 0, baseline (now, before any merge; one GPU window).** A library-only install of HEAD
   (`core,cropwright,render`, the installer's own pick on GPU 0, which today is `full`). Per arm, record own MiB and a
   `/metrics` scrape at: engine ready (before any photo), S1 peak, end of run, 360 s after the run. Arms: S1
   lean preset, S1 `full`. Also: the OCR detector's held shapes and bytes during S1 (scrape every 30 s via the
   harness), one unload of `pe_image_encoder` through the repository API and the own MiB before and after (is the
   memory given back?). Outcome: the real 2.3 table, written into this plan's section 2.3 and the lane cards of L5.
2. **Wave 1 lanes code in parallel now:** L1, L2, L3, L4, L6 (no file overlap). L5 waits for step 0.
3. **Wave 1 merge and one test sweep** on `int/v080` (`--no-ff`): offline suite, `cargo` gates, `--all-files`
   pre-commit, then one GPU window: device legs of L1, L3, L4 (`tests/native`, engine device tests on GPU 0 or 1), then
   the live rows: library-only install from the merged tree, S1 lean preset x3 and `full` x1, S2 lean preset x1,
   the idle reading, and `gpu_memory_budget.py --profile-json config_templates/profiles/library.json`.
   Plus one project install (`full` profile, curation tier) S1 `full` x1 for the project budget.
   Plus one fit check of the lean library on GPU 1 (RTX 3080 Ti, 12 GB), S1 lean preset x1.
4. **Wave 2:** L5 from the step 0 numbers; its sweep with the next batch of merged work.
5. **Write the numbers:** `vram_budget_mib` of each profile = measured peak rounded up to the next 128 MiB (never
   above the proposal without the owner); gpu-sizing page; private rows to the private comparison report (new section "library memory, after").

Bars of the wave (all must hold, else the lever goes back to its lane as code work):
- Memory: own peak within the profile's `vram_budget_mib`; idle reading within section 4's idle column.
- Loaded models: on the lean-preset library, none of `yolov11_small_trt_end2end`, `pe_crop_encoder`,
  `plate_detector`, `plate_reader` ever loaded (`op_frame_engine_model_loads_total` absent or 0 for them).
- Outputs unchanged: stored PE vectors, face vectors and OCR lines of S1 500 byte-equal to the step 0 install
  (batch invariance; the FP16/FP32 choice is unchanged); T5, T4, T7 rows equal.
- Speed: S1 lean-preset T2 median not slower than step 0's slowest run of the same cell; a regression is reported
  with the lever that caused it (one arm per lever only if a regression appears, not a factorial sweep).
- `op_frame_engine_model_fp16_reruns_total` delta 0 on S1 (unchanged expectation; L4's device leg covers the rerun).

## 8. Verification: the plan is done when

- The offline tests of L1-L4 and L6 are green on `int/v080`, each having been seen red before its fix.
- A fresh library-only install on an A6000 writes `GPU_PROFILE=library`, `OP_MODEL_ON_DEMAND=true`,
  `OP_MODEL_IDLE_UNLOAD_S=300` and the text-tower-only preload; with `curation` it writes today's project values.
- The wave's rows meet section 7's bars and the measured budgets are in the profiles and the docs.
- The cleanup pass is done: lane worktrees removed, `CARGO_TARGET_DIR`s cleaned, no scratch left outside `.claude/tmp/`.

## 9. Not in this plan: new features and owner decisions

1. **Text tower residency on a library** (asked): keep the active text tower resident (search answers at once; about
   1.35 GiB with PE, idle 2 GiB) or load it on the first search like the reference stack (idle about 0.75 GiB; the first search
   after 5 quiet minutes waits for the load, a few seconds). Plan default: resident.
2. **The library default preset** (asked): a new library reads as `full` (`processing_choice.py:196`, plan 10 3.2
   "defaults keep today's behaviour"). Making the lean preset the default for libraries changes product behaviour; it
   is the owner's call and not done here. Without it a default library loads the detector, crop encoder and plates
   on its first ingest (budget 6.5 GiB instead of 5).
3. **The library default encoder** (asked): PE-Core is the default and is better on search (recall@1 0.51 against
   the reference stack's 0.29); MobileCLIP2-S2 would bring a lean library to about 3.3 GiB. A default change is the owner's.
4. **FP16 text towers** (new capability, after 0.8.0 unless the owner says otherwise): the token path has no FP16
   session today (`vit_rs/src/clip/device.rs:49-56`); adding one is new engine work with its own parity bar (same top-50
   on the retrieval queries, min cosine 0.999, `00_plan.md:476`). Gain about 0.68 GiB with PE. To file: a GitHub issue
   and a plan file, per the scope freeze.
5. **Smaller OCR or face models for libraries** (new feature): PP-OCRv6 mobile or a lighter face pair would change
   outputs and quality rows; out of scope.
6. **A hard VRAM cap setting for the engine** (not proposed): the gate script enforces the budget at test time; a
   runtime cap would refuse loads and needs an eviction policy, which is new behaviour.

## 10. Open questions for the owner (short)

1. Library text tower: resident (default) or lazy like the reference stack? (section 9.1)
2. The lean preset as the default for new libraries on library-only installs? (9.2)
3. Should a library-only install on a big card keep `full`-class throughput settings (16 lanes, 16 workers) if the
   measurement shows `library` (8 x 8) is slower on S1? The plan keeps the lean values unless the speed bar fails.

## Answers (coordinator, 12 Dec, under the owner's standards rule; the owner may override)

1. Keep the encoder's text model loaded on a library (about 2 GiB idle). A slow first search is a worse experience than 1.25 GiB of idle memory.
2. New libraries keep the `full` default. Owner rule (12 Dec): every ML feature is on by default and each can be switched off; the lean preset stays one click away. Budget for the default: 6.5 GiB ingest peak.
3. PE-Core stays the default library encoder (owner: both encoders fully usable, PE is the stronger search).
4. Throughput settings follow the measurement: if the lean settings are slower on S1, big cards keep the faster settings, as long as they stay inside the install kind's budget.

Note: the lean preset is `like_immich` in the code today and is renamed `photo_library` ("Photo library") by another lane; the plan uses the lean-preset wording until then.

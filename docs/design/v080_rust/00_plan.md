# v0.8.0: the native Rust media backend (master plan)

Status: **built and merged on `int/v080` for 0.8.0 (16 Dec 2026): the native engine, video, deployment, RAW, TensorRT, selectable pipeline, tracker, plug-in detector, env, layout and cleanup lanes of plans 21 to 28. Open after the tag (owner): DS1 (delete the DeepStream path), E9b, C3 and F9 (the tracker default stays A0), C4 (the video gate), and the benchmarks.** Written 2026-12-07/08 from every plan, note and owner
decision on the native engine so far. Base: `int/consolidate` at `efdbd4835`. This folder is the plan of
record for v0.8.0's engine work; it replaces four earlier plans (section 13). Paths are relative to the
repository root; find code by symbol, line numbers drift.

| File | What it holds |
|---|---|
| `00_plan.md` (this) | goal and bars, what stays Python, crate map, per-model decisions, media paths, parity method, packaging, phases and gates, the quiet GPU windows, risks, owner questions |
| [01_lane_cards.md](01_lane_cards.md) | one short card per lane, phase by phase, for a Sonnet lane |
| [02_sources.md](02_sources.md) | sources, measured numbers and evidence behind each decision, the outside-option survey, the results record the lanes fill |
| [05_video_and_detector_speed_plan.md](05_video_and_detector_speed_plan.md) | video and detector speed, the video gate's rows, the three-stack benchmark that replaces the `Routed` comparison, the lanes after phase 5 |
| [06_video_gpu_pipeline_plan.md](06_video_gpu_pipeline_plan.md) | the video GPU pipeline: per-session streams, the staged per-video pipeline, the detector and prep kernels; supersedes plan 05's video speed steps where they overlap |
| [06a_video_lanes_and_order.md](06a_video_lanes_and_order.md) | the one ordered list of the video speed lanes (waves A to F), and which plan 05 lanes remain |
| [06b_video_stages_design.md](06b_video_stages_design.md) | the design note of lane D1: the staged per-video pipeline (decode and track threads, the ring of shown frames, failure and cancellation, bit identity, tests and commits) |
| [09_tensorrt_executor_plan.md](09_tensorrt_executor_plan.md) | the TensorRT executor inside the frame engine (owner, 10 Dec 2026): the executor seam, the trunk and tail cut, engines built per card and refused when stale, settings, tests, lanes T1 to T10; supersedes §5's "TensorRT dropped" and card P6.T |
| [08_raw_and_formats_plan.md](08_raw_and_formats_plan.md) | camera RAW hybrid (the embedded JPEG when it is at least 3,000 px, else a full LibRaw decode on the host route, and a full decode on demand for zoom, print and export), the format sweep of every photo format against v0.7.0, the measured memory formulas of RAW, HEIF, JPEG XL and JPEG 2000, lanes R1 to R4, S1, S2, M1, M2 and wave W8 |
| [10_selectable_pipeline_plan.md](10_selectable_pipeline_plan.md) | selectable processing (owner, 10 Dec 2026): the audit of every stage per surface, one processing choice per project (presets including "Like Immich", custom stages, request overrides that only narrow), dependency effects served to the UI, backfill through the reprocess, per-plan engine metrics, the per-stage cost table and the stage-matched and model-matched Immich cells, lanes P1 to P5 |
| [12_native_fusion_plan.md](12_native_fusion_plan.md) | closing the native-against-TensorRT gap (owner, 11 Dec 2026): what of TensorRT is open and what its licence allows, the engine inspector's fused groups per model against our launches, the root causes (conv tiles chosen for batch 1, per-image GEMMs, no graphs for four families, scalar reader attention), the ranked fusions with library-or-own-kernel choices and the lane cards |
| [11_build_test_once_plan.md](11_build_test_once_plan.md) | build once, test once (owner, 11 Dec 2026): one kernel writer per wave, hooks scoped to the changed crates and their dependents, a ledger that never re-runs a green suite on unchanged inputs, the installer's model steps checked in the product images before a full install, images once per wave; the comparison list (stacks A, B, C1, C2, Immich) |
| [13_video_stage_choice_plan.md](13_video_stage_choice_plan.md) | tasks per video and per file (owner, 11 Dec 2026): a library video choice and a per-video choice stored with its analysis, the video engine running each request's own models (mixed task sets at once, models loaded on demand), per-file stage sets for images, pose and SAM 3 as tasks, video stills and their boxes sent to labeling, lanes VC1 to VC10 |
| [14_tracker_reid_plan.md](14_tracker_reid_plan.md) | tracker identity (owner, 11 Dec 2026): the gaps against the documented NvDCF and NvDeepSORT (ReID appearance term and recovery, REGULAR filter with aspect ratio, height-proportional noise, per-class tracker groups), ByteTrack and BoT-SORT as extra modes, ReID encoders per class (PE-Core-B16 for vehicles and people, ArcFace for faces), the side-by-side comparison on set V, UA-DETRAC, CityFlow and MOT17 with TrackEval, lanes TK1 to TK9 |

Marks: **[E]** measured or read, source in `02_sources.md`; **[P]** this plan's design or arithmetic, not
measured; **[U]** unknown until a lane or window measures it. "§" in a citation is a section of the cited
file; "old:" names a superseded plan (section 13), also readable with `git show efdbd4835:docs/design/<file>`.

## 0. The app's job

OpenProcessor is a self-hosted photo library and dataset-curation backend. A photo or a video comes in,
is **decoded once on the GPU**, and all ML runs from that one decode: detection (YOLO26, YOLO11, the plate
detector, promoted user models), faces (SCRFD, ArcFace), embeddings (PE or MobileCLIP, both fully usable),
OCR (PP-OCRv6), plate reading, and SAM 3 on request. The result is stored and becomes findable. Users label
their own classes cluster by cluster, train models and promote them, which are served at once. The measure
is **photo in to stored and findable**, on a 48 GB card and on a 4 to 12 GB home card, and for a cloud box
processing uploads as fast as possible.

**v0.7.0** is the working Python/Triton release and the **reference output** for every parity gate.
**v0.8.0** makes the media path fast, efficient and light in native Rust: images **and** video, our own
GPU kernels, no Triton, no TensorRT in the target, no DeepStream, no PyTorch in any serving image.

Order (owner, 8 Dec): v0.7.0 is released first; then this plan becomes lane cards (done here); then one
batch of owner questions (section 12); then coding in waves with lanes in worktrees, light checks in
lanes, one test wave per batch, and one quiet GPU window for the measured gates (section 10).

## 1. Goal and bars

The owner's requirements: **fast, efficient, lightweight install, little VRAM, fast start**. In numbers
(today from 02_sources §A; targets are [P] and fixed before any timing; a target may only be loosened to a
measured noise floor, with the reason recorded, never after seeing speed):

| # | Bar | Today (v0.7.0) | v0.8.0 target | Gate |
|---|---|---|---|---|
| B1 | serving image for photo models | Triton 7.06 GB + engine 0.26 GB | engine image at most **750 MB**; Triton image deleted | RT7 |
| B2 | install path | 13.2 GB export image pulled, TensorRT plans built per card (about 27 min first boot) | **no export image, no plan build** at install; verified safetensors downloaded once per model | RT7 |
| B3 | VRAM, standard model set | Triton 20,652 MiB + engine 586 MiB | engine alone at most **6 GiB**; must-pass: at least 15 % below engine plus Triton | RT3(a) |
| B4 | VRAM per family | detector 2,470 MiB; PE image 952 | YOLO26 s weights + arena at batch 32 at most **400 MiB**; PE 336 + 224 at most **1.2 GiB** | family rows |
| B5 | warm start to ready, preload set | Triton ready + plan loads [U, W0-M4] | at most **10 s** warm; cold reported | RT5 |
| B6 | throughput, plans F, C, full (COCO, set P slices) | F 179.8, C 50.1, full 40.3 photos/s on COCO [E] | **not below today by more than the TensorRT-against-TensorRT spread**; the goal is faster and the gain is recorded | RT1 |
| B7 | host CPU per photo | engine + Triton process | not above today | RT2 |
| B8 | interactive latency, one `/detect` photo | queue delays 15 to 25 ms per model in v0.7.0 configs | idle p50 not worse; reported under ingest load | RT4 |
| B9 | faults | separate processes | sticky error: exit 1, ready again within **30 s**; 50 kills at 32 in flight, no lost job | RT6 |
| B10 | accuracy | v0.7.0 outputs | family bars of §9.3; stored vectors min cosine **0.999** or the family does not switch | family gate |
| B11 | `tiny` home card | staged ingest; all-resident "not expected to fit" | all-resident plan on a card held to 3.2 GiB free: measured and reported; the staged default changes only on a pass | RT3(b) |
| B12 | video | DeepStream image 17.3 GB (its other figures are private by its licence) | DeepStream deleted; video hours per wall hour and VRAM per slot not worse | V gate |
| B13 | segmenter | PyTorch image 8.39 GB | sam3rs service image (about 1.2 GB [U]) under its two gates | S gates |

## 2. What stays Python, what goes native

**Stays Python** (hybrid decision of 16 Nov; the full Rust backend rewrite stays parked): FastAPI routes,
Celery jobs and timers, every database write (PostgreSQL), labelling, clustering, training (PyTorch in the
trainer), the VLM (vLLM), the bake-off evaluator, and the **weight converters** (`export/weights/*.py`),
which run only where PyTorch and Ultralytics already live (the export image and the trainer), never in a
serving image. The video playback and transcode jobs stay Celery jobs that drive the hardened ffmpeg child
(section 6.10, question 14). `tritonclient` stays the Python KServe client; only addresses change.

**Goes native** (one Rust process per GPU, `op-frame-engine`): everything between bytes and model outputs.
Image decode (nvJPEG, already native) and video decode (NVDEC, new), orientation, colour and the model
input kernels (already native), **every model forward** (new: our kernels plus cuBLASLt), batching,
residency and the VRAM ledger (new), round-2 crops on the same device frame (already native), renditions
and stills (nvJPEG encode, already native), the tracker (new), and SAM 3 (sam3rs, a separate Rust service
first, then in the engine).

## 3. Today's media path, as the code runs (v0.7.0)

- **Photo** [E, old: rust_gpu_crates_plan §4.1]: `src/clients/frame_engine.py` sends one KServe `ModelInfer`
  per photo to `op-frame-engine` (`engine/crates/frame_engine`). The engine reads the file, decodes with nvJPEG
  (`GpuHybrid`, else `Hybrid`; HEIC, JPEG 2000, JPEG XL, PNG, TIFF, PSD and SVG on the CPU in
  `engine/crates/frame_engine/src/host/`, then one RGB upload), orients and colour-converts on the card, and its
  kernels (`engine/crates/frame_engine/kernels/*.cu`, compiled by NVRTC at every start) write uint8 model inputs
  into a CUDA-IPC region. Round 1 (detector, PE frame, SCRFD, OCR det) and round 2 (PE crops, ArcFace, OCR
  rec, plate reader) go over gRPC to Triton, which gathers inputs into its own batch buffer and returns
  every output to the host. Host post-processing (YOLO settle, SCRFD anchors and NMS, alignment, DB boxes,
  Clipper, CTC) is Rust and bit-identical to Python. Renditions: GPU resize and nvJPEG encode; crop JPEGs:
  copied to the host, CPU resize and encode.
- **Models**: 16 `models/*/config.pbtxt`, all `platform: "tensorrt_plan"`, TensorRT 11.5.0.63. The v0.7.0
  lane c-triton trims instance counts, preloads only the encoder `OP_CORE_ENCODER` names, and shortens
  queue delays; `max_batch_size` is left for Rust.
- **Video analysis**: `engine/video_engine` (8,639 lines of C++ on DeepStream 9.2): NVDEC, `nvinfer`
  YOLO26 FP16, NvDCF tracker (`configs/tracker_nvdcf_perf.yml`), stills, gRPC `op.video_engine.v1`. Image
  built locally only (DeepStream licence: no published benchmarks).
- **Video playback and edits**: Celery jobs (`src/services/library/video/transcode.py`, clip, storyboard,
  preview, analysis copy) run a jellyfin-derived ffmpeg build without libfdk-aac
  (`scripts/release/build_ffmpeg_base.sh`) through `src/clients/hardened_child.py`; one module,
  `src/services/library/video/gpu_media.py`, decides NVDEC (`-hwaccel cuda`, `scale_cuda`) and NVENC
  (`h264_nvenc`, preset p5, VBR with a CQ target), with recorded, never silent CPU fallbacks.
- **Segmenter**: `docker/segmenter/` FastAPI on PyTorch, SAM 3 FP32 weights under BF16 autocast, base64
  JPEG over HTTP, one call per target per image.
- **Where card time goes** [E, plan 17 §0a, N2 pass]: full COCO plan 24.8 ms of card time per photo; PE
  frame plus crops about 14.5 ms (**about 58 %**), detector 0.8 ms (3 %), decode 0.2 ms; about 9 ms for
  SCRFD, ArcFace and the two OCR models, **not yet attributed per model** (W0-M1 does it). Native speed
  is decided by PE, a ViT: almost all GEMMs, which cuBLASLt does as well as TensorRT picks from.

## 4. Crate map and layering

### 4.1 Crates

One cargo workspace `engine/` (exact pins, edition 2024, Rust 1.100; the layout follows the sibling: workspace
root files in `engine/`, every crate in `engine/crates/<crate>/`, the C++ video engine in `engine/video_engine/`, and
the `xtask` tool in `engine/xtask/`) plus the kernel sources in `engine/kernels/`, their own
workspace on cuda-oxide's pinned nightly (the sibling transcription project's `engine/kernels/` pattern).
**Generic leaf crates** know nothing of the product: no dependency on `frame_engine`, `op_*` or a wire
type; their own README; `publish = false` until question 5 is answered. Licence AGPL-3.0-or-later unless
question 5 changes it; ported files keep their Apache-2.0 or MIT notice in `ATTRIBUTION.md`.

| Crate | Kind | Purpose | Starts from |
|---|---|---|---|
| `gpu_sched` | generic, CUDA-free | class queue (interactive, ingest, background) with fairness keys; admission answering `RESOURCE_EXHAUSTED` with a retry hint; `BatcherCore` (Triton dynamic-batcher semantics, §6.3); residency state machine | copy `ot-engine-core` (`queue`, `admission`, `class`) and `ot-engine-gpu/src/batcher.rs`; work unit renamed from audio seconds |
| `gpu_parity` | generic, CUDA-free | tolerance file reader (classes `exact`, `one_rounding`, `accumulation_order`, `fused`, `fp32_reduction`, `probability`; 2x-of-three rule; a kernel with no row fails), scaled-excess metric, `.npy` reader, planted-defect helpers | extract from `ot-whisper::parity` and `ot-nn` `tests/kernel_numerics/` |
| `gpu_kernels_ptx_sm75`, `_sm80`, `_sm120` | generated, `#![no_std]` | committed PTX per tier and exact cubins (80, 86, 89, 90 in sm80; 120 in sm120; 75 only if question 6 says yes), embedded with `include_bytes!`, no build.rs | the shape of `ot-nn-ptx-sm75`/`sm80` |
| `frame_engine_cubins` | generated, `#![no_std]` | exact NVRTC cubins of the seven `frame_engine/kernels/*.cu` files (sm_75, 80, 86, 89, 90, 100, 120, 121; no PTX), one table per file, loaded by `gpu_frame::Kernels::load`; `engine/kernels/frame_cubins.toml` holds the hashes | `cargo xtask kernels frame-cubins` |
| `engine/kernels/op-nn-kernels` | kernel source, own workspace | `#[kernel]` Rust for cuda-oxide, one Cargo feature per area (`conv`, `yolo`, `attn`, `norm`, `ocr`, `frame`, `track`) | new, ported from the sources in 02_sources §C |
| `xtask` | tool | `cargo xtask kernels build|build-cubins|frame-cubins|embeds|check [--rebuild]` in a pinned offline kernel-builder image; per-area hash manifests; `frame-cubins` compiles the frame engine's CUDA C kernels with the pinned NVRTC (C3) | copy `engine/xtask/src/kernels/`, `engine/docker/Dockerfile.kernel-builder` |
| `gpu_nn` | generic | launchers and blocks: conv (implicit GEMM `mma.sync`, FP32 SIMT, 3xTF32, depthwise, uint8 first layer), pool, upsample, layer norm, softmax, rope, flash attention FP16, PSA attention, fused epilogues, top-k, NMS, DFL, arg-max; an f64/FP32 host reference for each | port `ot-nn` (`nattn`, `nconv`, `npool`), `ot-whisper` (`wenc_layernorm`, `wgelu_erf`, `wattn_enc_flash_f16`), yolo.cu kernels, speakrs conv layouts |
| `gpu_runtime` | generic | device by PCI bus id; `EvictingGovernor` (leases, NVML shrink, never over-commit); typed pinned staging; content-addressed weight store (safetensors, sha256 per tensor); scratch arena and memory planner; registry with one runner thread per model; `Model` trait; cuBLASLt plan cache with persisted algorithms; CUDA graph per shape; fake backend for GPU-free tests | copy design of `ot-engine-gpu` (`governor`, `staging`, `registry`, `runner`, `select`, `nvml`, `fake.rs`); `pcm.rs` becomes an image tensor arena; on `cudakit` 0.3.0 |
| `gpu_frame` (exists) | generic | nvJPEG decode lanes and encoder, frame pool, budget, input arena (`input_arena.rs`: the model inputs' staging, first fit), `ModelCalls` trait. Lost `kernels.rs` (NVRTC) in phase 1; `model_server.rs`, `model_server/`, `region.rs` and `slab.rs` went at the switch (lane v8-rust-teardown) | ours |
| `gpu_video` | generic | NVDEC through `libloading` (`libnvcuvid`) into device NV12 slots; demux (`mp4-atom`, Annex-B) | new; the sibling has nothing here (its playback runs ffmpeg children) |
| `gpu_track` | generic | Kalman, association, lifecycle with shadow tracking; NvSORT-, then NvDCF-equivalent | new; core from trackforge (MIT) or ultralytics/inference (AGPL) code |
| `yolors` | model family | YOLO26 and YOLO11, all five Ultralytics tasks (detect, segment, pose, classify, OBB; the non-detect heads are built and parity-tested, no product route yet), plate detector, promoted models, video detector; CLI `info|run|bench|parity|tune` | new; design in 01_lane_cards phase 2 |
| `faces_rs` | model family | SCRFD 10G and ArcFace IResNet-50 forwards (anchors, NMS, alignment stay in `frame_engine`) | new |
| `vit_rs` | model family | PE-Core image 336 and 224 (one weight copy if W0/L0 hashes match), PE text, MobileCLIP2-S2 image and text, plate reader (CCT-S) | new; `ot-encoder` graph pattern, sam3rs PE blocks |
| `ppocr_rs` | model family | PP-OCRv6 medium det (DB, shape buckets) and rec (SVTR); DB boxes, Clipper, CTC stay in `frame_engine` | new |
| `gpu_trt` | optional, feature `trt` | TensorRT C shim (`libop_trt_shim.so` via `libloading`) implementing `Model` for one plan; **built only if a family fails its gate after one optimisation lane** (§5.3) | new |
| `frame_engine` (exists) | product | branches, `kernels/*.cu`, KServe front, settings; new `src/models/` (the `InProcess` filling of `ModelCalls`), `src/video/` (serves `op.video_engine.v1`) | ours |
| `op_segment`, `op_segmenter` | product | SAM 3 candidate building and polygons (library); axum service on `sam3rs` (binary) | new (S lanes) |
| `sam3rs` | external | SAM 3 runtime, crates.io pinned | Apache-2.0 |

**Not created:** no config crate (settings stay in `engine/crates/op_config` and `frame_engine/src/settings.rs`,
GPU profiles in `config_templates/profiles/`); no proto crate (the frame engine's front and
`contracts/json/frame_engine_v1.json` exist); no playback crate (section 6.10).

### 4.2 Layering, enforced by a test

The repository already checks workspace edges: `scripts/codegen/check_layering.py --crates` (hook
`check-crate-layering`, tests in `tests/codegen/test_check_layering.py`) reads `cargo metadata --no-deps`
against `CRATE_DEPENDENCIES`; a crate without a row fails. Each new crate adds its row in the lane that
creates it. The external-crate rules need full metadata, so they become a new `--crate-externals` mode of
the same script, red-tested with a planted wrong edge. The rules are the sibling's
`engine/crates/ot-engine-server/tests/layering.rs`; only the mechanism differs (one test, not two).

```text
gpu_parity, gpu_sched, gpu_kernels_ptx_*  -> {}          (gpu_parity, gpu_sched: no tonic, axum, cudarc, cudakit)
gpu_nn          -> {gpu_kernels_ptx_*}                   + cudakit
gpu_runtime     -> {gpu_sched}                           + cudakit, nvml-wrapper, safetensors
yolors, faces_rs, vit_rs, ppocr_rs -> {gpu_runtime, gpu_nn}   (never each other; never the driver)
gpu_trt         -> {gpu_runtime}                         (feature `trt` only)
gpu_frame       -> {}                                    + cudakit
gpu_video       -> {}                                    + cudakit, libloading, mp4-atom
gpu_track       -> {gpu_runtime, gpu_nn}
op_segment      -> {}                                    + sam3rs ; op_segmenter -> {op_segment, op_config}
frame_engine    -> any of the above except op_segment/op_segmenter (until phase 8)
```

Externals (`--crate-externals`): only `gpu_runtime`, `gpu_nn`, `gpu_frame`, `gpu_video` and `xtask` name
`cudakit` (the xtask for its offline NVRTC step, C3: it loads `libnvrtc` through `cudakit::cudarc` in its own
process and never a driver or a context, and the safe cudarc API gives only PTX, not a cubin);
nobody names upstream `cudarc` (one copy of the CUDA libraries per process, cudakit README), except
`op_segment` through `sam3rs` until sam3rs moves to cudakit (one binary never links both); only
`frame_engine` and `op_segmenter` name `tonic`, `axum` or `prost`; family crates contain no `extern "C"`
and no `libloading`.

### 4.3 Code from the sibling transcription project

Its engine crates (`engine/crates/` of its local checkout) are the blueprint. Read-only; never edited
there; no numbers from it enter this repository (owner answer of 6 Dec). Copy from its `release/v0.8.0`
**tag** once it exists; until then from `integration/v080-w9` at a recorded sha (checked 2026-12-07: tag
absent, branch `release/v0.8.0` present, `integration/v080-w9` at `3f2f0b20d`). Every copied file records
the source path and sha in its header; the coordinator re-diffs at the tag. What is taken and what is not:
02_sources §B. It has **no TensorRT bindings and no image decode**: both are new work here.

## 5. Per-model decisions: TensorRT dropped, kept only as the yardstick

**Superseded in part (owner, 10 Dec 2026):** TensorRT engines become a second executor of the networks inside the frame
engine, chosen per family by a setting and by measurement; see [09_tensorrt_executor_plan.md](09_tensorrt_executor_plan.md).
This section's per-model table and the speed rule still define the `rust` executor's gates.

### 5.1 Why

TensorRT's value is its per-card tuning. Its costs here: the 7.06 GB Triton image, the 13.2 GB export
image and a plan build per card and TensorRT version, about 20.6 GB VRAM for 12 models whose weights are
about 1.5 GB [estimate], plan rebuilds on every TensorRT or GPU change, and outputs that move with batch
composition (PE vectors 0.946 identical share between two captures). Our GEMM-bound models use the same
cuBLASLt tensor-core kernel family TensorRT picks from; conv models depend on our kernels (yolo.cu,
speakrs show they can be written). So **every model is planned native**; TensorRT stays in the repository
only as the measured arm of each family gate, and leaves with Triton at the switch.

### 5.2 Per model

| Model | Card share | TRT VRAM alone | Native crate | Reverses if |
|---|---|---|---|---|
| PE image 336, PE crop 224 | about 58 % | 952 MiB (image) | `vit_rs`, one weight copy, two shape buckets | W0-M7 shows a ViT-L block more than the spread slower and one optimisation lane does not close it |
| YOLO26 s (default and video detector), plate detector (YOLO26 n) | about 3 % | 2,470 MiB | `yolors` | Y-spike beyond 1.5x TensorRT at batch 8 **and** plan F photos/s below the spread after one optimisation lane |
| YOLO11 s end2end, promoted models (any of the five tasks) | per use | [U] | `yolors` | as YOLO26 |
| SCRFD 10G, ArcFace R50 | part of the 9 ms | 1,508 / 700 MiB | `faces_rs` | M1 attributes a large share and our conv loses |
| MobileCLIP2-S2 image | per plan | 1,654 MiB | `vit_rs` | as PE |
| PE text, MobileCLIP text | query path | [U] | `vit_rs` | none expected (batch 1 to 32, GEMM-bound) |
| PP-OCRv6 det, rec | part of the 9 ms | [U] / 1,550 MiB | `ppocr_rs` (det: shape buckets instead of TRT's max batch 1) | M1 shows it dominant and our conv loses |
| Plate reader (CCT-S) | tiny | [U] | `vit_rs` | none expected |
| SAM 3 | on request | not TensorRT | `sam3rs` | sam3rs gates |
| FP32 face pair (`scrfd_10g_bnkps`, `arcface_w600k_r50`) | [U] | | none if L0 finds no caller; else as faces | |

### 5.3 The rules

- **Speed rule** (per family, same hold, ABAB; the TensorRT arm is the same plans timed alone and the
  published v0.7.0 stack, [plan 05](05_video_and_detector_speed_plan.md) §5, since lane v8-rust-teardown
  deleted `Routed`): GPU time per batch at 1, 8 and the largest preferred size, and the photos/s of the plan the
  family belongs to (F for the detector and frame encoder, C for the crop encoder, full for the rest).
  TensorRT is "measurably faster" only when **both** beat native by more than the TensorRT-against-
  TensorRT spread. The verdict is the plan's photos/s: a family slower per batch but inside the spread on
  photos/s ships native.
- **On a loss:** one optimisation lane (fusion, conv path per layer, graphs, layout), one rerun. Still
  losing: that family alone ships `gpu_trt` (full TensorRT in process, about 2 GB) or TensorRT for RTX
  (one library under 200 MB, JIT on the card, but compute capability 7.5, 8.6, 8.9, 12.x only: no A100 or
  H100); measure TensorRT for RTX first for its size. Bar B1 is then restated with the reason.
- NVIDIA math libraries are allowed where measured faster: cuBLASLt for GEMMs from the start; cuDNN
  (through `cudakit::dnn`) only per layer on a recorded measurement (question 3).
- INT8 is research only (PE INT8 failed every vector gate, #213); FP8 and FP4 do not exist on Ampere; BF16
  only where a family's accuracy rows show it is free.

## 6. Media paths: decode once through to stored

### 6.1 Photo (target)

```text
photo bytes (gRPC Bytes, or a store key read in place)
  -> nvJPEG lane (hardware backend where the card has one, F10) -> DeviceFrame in the frame pool
     (non-JPEG formats: CPU decode as today, one upload)
  -> round-1 kernels (prep, orient, colour; offline cubins, no NVRTC) write model inputs straight
     into an input slot leased from the model session (no gather copy)
  -> gpu_sched batcher closes the batch -> runner thread -> family forward on its stream
     (gpu_nn kernels + cuBLASLt plans; weights from the store; activations from the arena; CUDA graph per size)
  -> small outputs into pinned staging inside the graph (boxes [B,300,6] = 7.2 KB/image; 1,024-float vectors)
  -> host post-processing, unchanged and bit-identical (settle, SCRFD NMS, DB/Clipper, CTC)
  -> round-2 kernels on the SAME DeviceFrame (crop squares, face warp, OCR line warp) -> next sessions'
     input slots; device-to-device hand-off by event (cuStreamWaitEvent)
  -> renditions by nvJPEG encode; crop JPEGs on the GPU too after question 12 (F9) -> response -> Python stores
```

Rules: **no branch code changes** (the in-process filling takes the same `InferCall` and returns the same
`OutputTensor`s; only slice hand-out changes); the slice-release rule is kept (a slice returns only after
its writer's stream was waited for and the call ended). During gating the filling was `Routed` (the families in
`OP_FRAME_ENGINE_NATIVE_FAMILIES` went `InProcess`, the rest to the `ModelServer`); lane v8-rust-teardown
deleted `Routed` and the Triton filling, and the TensorRT comparison is now plan 05 §5.

### 6.2 Batcher (Triton's semantics, the subset used; `config.pbtxt` stays the serving config)

| Field | Behaviour |
|---|---|
| `max_batch_size` | cap; the memory plan is made at load for every preferred size and the cap (sizes re-chosen in phase 5 from the WG rows) |
| `preferred_batch_size` | when a runner is free, dispatch the largest preferred size queued, else up to max |
| `max_queue_delay_microseconds` | timer starts at the **oldest** queued request and is **never extended**; a full or preferred batch leaves at once |
| `priority_levels` | three classes: interactive (route calls), ingest, background (reprocess, backfill); strict at dispatch, FIFO within; class from the plan route key the API sends |
| queue policy | bounded; overflow answers `RESOURCE_EXHAUSTED` (`CallError::Overload`); expired deadlines dropped before dispatch |
| `instance_group.count` | runners, each its own stream and OS thread; `KIND_CPU` refused |
| dynamic dims | a batch forms only among equal shapes (the shape is the compatibility key) |
| `model_warmup` | one batch per preferred size at load, which also runs the conv sweep, before ready |
| not built | ensembles, BLS, sequence batcher, response cache, rate limiter (L0 confirms unused) |

Runners are OS threads fed by bounded `crossbeam-channel` queues; every job under `catch_unwind`; a
dropped call is cancelled before dispatch, its outputs discarded after.

### 6.3 Residency, VRAM and weights

- **Weight store**, content-addressed by the per-tensor sha256 in `model.json`: identical tensors are
  resident once per GPU (PE 336/224 if hashes match; the photo and video detector are one model).
- **Activations planned exactly** per batch shape at load; each session owns its arena, leased from the
  one ledger for the model's life (captured graphs bake buffer addresses, so a shared scratch slot cannot
  hold them; the shared `ScratchArena` and `OP_FRAME_ENGINE_SCRATCH_SLOTS` were removed in lane v8-p24b-handoff).
- **States** absent, loading, ready, draining, unloaded; calls hold a refcount; unload drains (bounded);
  promoted models never unloaded (unchanged). Removes the Triton unload race.
- **One ledger**: NVML total minus other processes minus `OP_FRAME_ENGINE_VRAM_RESERVE_MIB`, covering the
  frame pool, nvJPEG lane buffers (capped at the measured knee, F3: 5.3 GB at 24 lanes for 26 MP today),
  weight store and arena; a load beyond budget is refused with a reason; the GPU tier asserts it against
  NVML's per-process figure. Every lease is also checked against the card's free memory (`cuMemGetInfo`,
  the default pool trimmed first) with the arena leases of the load in progress and the reserve kept free,
  and what a load holds beyond its leases (TensorRT contexts and graphs) is measured onto the ledger until
  it unloads (RR12: the budget alone admitted a load the driver refused; `frame_engine/tests/trt_lease_device.rs`).
- **Load**: safetensors mmap, pinned staging, skip resident tensors, warm-up. Exact cubins for our cards,
  so no JIT; cuBLASLt algorithms persisted per card and library version.
- **Policy stays in Python**: preload list, on-demand, idle unload and the home GPU sequencer talk to the
  engine through the KServe repository API.

### 6.4 KServe front and model repository

The front already serves `ServerLive`, `ServerReady`, `ModelReady`, `ModelMetadata`, `ModelInfer` for
`frame_engine`. Phase 4/5 add `ModelInfer` for tensor models (text towers; Triton's binary layout),
`RepositoryIndex`, `RepositoryModelLoad`, `RepositoryModelUnload`, `ModelConfig` and a `ModelStatistics`
subset; every other call answers `UNIMPLEMENTED`. `models/<name>/config.pbtxt` is parsed with
`prost-reflect` text format against the vendored `model_config.proto` (`engine/crates/gpu_frame/proto/`); a set
field outside the subset refuses the model; a golden test parses every tracked config. Each model version
is `models/<name>/<version>/model.safetensors` plus `model.json` (architecture, scale, input shape, class
names: identity is the name, precision per tensor, sha256 of file and of every tensor, source file sha256,
converter versions, verification result). The engine loads only a model whose `model.json` carries a
passing verification and whose hashes match (fail closed, naming both hashes).

### 6.5 Faults, metrics, settings

- In process, decode, kernels and models share one context: a sticky error restarts all (owner accepted,
  6 Dec). The engine refuses with `UNAVAILABLE`, turns readiness false, exits non-zero; fast load keeps the
  window short; every GPU tier runs under `compute-sanitizer` memcheck and racecheck on the short sets.
- New metrics (Triton's names are not imitated): `op_frame_engine_model_inference_count`, `_exec_count`,
  `_queue_seconds`, `_compute_seconds`, `_device_bytes`, `_load_seconds`, `_loads_total`,
  `_unloads_total`, `op_frame_engine_weight_store_bytes`.
- New settings: `OP_FRAME_ENGINE_NATIVE_FAMILIES` (gating only, retired at the switch),
  `OP_FRAME_ENGINE_MODEL_DIR`, `OP_FRAME_ENGINE_VRAM_RESERVE_MIB`,
  `OP_MODEL_PRELOAD`, `OP_MODEL_ON_DEMAND`, `OP_MODEL_IDLE_UNLOAD_S`.
- Retired at the switch (into `src/config/retired_env.py` with "removed:" messages, refused by the
  engine through `engine/crates/op_config/src/retired.rs`): `OP_FRAME_ENGINE_TRITON_URL`,
  `OP_FRAME_ENGINE_TRITON_CHANNELS`, `OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS`,
  `OP_FRAME_ENGINE_TRITON_DEVICE_ID`, `OP_FRAME_ENGINE_TRANSPORT`, `OP_TRITON_PRELOAD`,
  `OP_TRITON_ON_DEMAND`, `OP_TRITON_IDLE_UNLOAD_S`, and `OP_TRITON_URL`, `OP_TRITON_HTTP_URL`,
  `OP_TRITON_MODEL_REPO`, `OP_TRITON_IMAGE` per the L0 inventory.

### 6.6 Weights and conversion

Converters `export/weights/{common,yolo,scrfd,arcface,ppocr,pe,mobileclip,plate_reader}.py` read the
**upstream** checkpoint (never a mirror; pin its sha256), fold batch norm, write FP32 safetensors (FP16 is
made at load, so one file serves every precision) and `model.json`, then **verify**: structure (every
tensor present with its shape, nothing extra, class count equals names: fail closed), numbers (a NumPy FP32
forward built only from the safetensors matches the source framework per module at 1e-4 relative), final
outputs on two built-in public images. They run in the export image (release publishing) and in the
trainer at promotion (promoted models become a manifest, not new code). `.pt` files are converted on
arrival; the serving process never parses a pickle. `scripts/release/publish_onnx_assets.py` publishes the
safetensors next to today's ONNX assets, once per model, not per card.

### 6.7 Video analysis (phase 7)

```text
file -> demux (mp4-atom; MP4/MOV with Annex-B; WebM/Ogg for the codecs accepted today) -> NVDEC (gpu_video)
  -> NV12 surfaces in the frame pool -> planes_to_rgb, orient, prep kernels (as photos)
  -> the SAME resident yolors session as photos (and faces_rs on the face path) -> gpu_track
  -> stills by nvJPEG encode at today's cadence -> op.video_engine.v1 stream (contract unchanged)
```

K slots, `fresh_slots`, `solo`, seek-based resume and today's closed refusal codes are kept behind the
unchanged `engine/video_engine/proto/video_engine_v1.proto`, now served by tonic from `frame_engine`. The
tracker is written from NVIDIA's published Gst-nvtracker documentation and the papers it builds on (SORT,
DeepSORT, correlation filters), with black-box output comparison: **no disassembly of DeepStream
binaries**. `gpu_track` reads the keys `tracker_nvdcf_perf.yml` sets so today's values carry over. One
detector in memory instead of two runtimes' copies, and native video numbers can be published.

### 6.8 Video playback and encode

Today's encode path is already on the card (NVDEC, `scale_cuda`, `tonemap_cuda`, NVENC) and its work is
inside ffmpeg; the Python job only plans arguments, segments and uploads. The sibling's
`ot-engine-playback` proves the same design (a sandboxed ffmpeg child with NVDEC/`scale_cuda`/NVENC and a
fragmented-MP4 segmenter on `mp4-atom`). **Decision [P]: v0.8.0 keeps the ffmpeg child and its Celery
jobs** (hybrid rule; nothing to gain without a measurement), deletes nothing there, and records two later,
measured options: (a) moving the job orchestration into Rust, (b) decode once for video, where the engine
NVENC-encodes the transcode from the same NV12 surfaces it analyses. Question 14 asks the owner.

### 6.9 SAM 3

Phase S (beside phases 0 to 4): a Rust segmenter service `op-segmenter` on the `sam3rs` crate, behind
today's `GET /health` and `POST /segment` plus a new `POST /segment/prompts` (encode once, up to 32
prompts); the uncalled `POST /segment/batch` is not ported. Two gates: Gate 1 judges the library in
process (window W0), Gate 2 the shipped service end to end (window WG); only Gate 2 deletes the Python
segmenter. Phase 8 moves SAM 3 into the engine once (a) shipped, upstream sam3rs has a device-buffer
input and a caller stream, the cudarc copy rule is solved (sam3rs on cudakit), the switch is done, and
framing is still a large share. Design and bars: 01_lane_cards phase S.

## 7. Parity method (the ladder; bars fixed before timing)

"Bit-for-bit against Triton" is impossible: TensorRT FP16 outputs differ from themselves between runs (PE
vectors 0.946 identical share; 197 of 200 frame vectors, 1,258 of 1,302 crop vectors between two runs), and
cuBLAS reproducibility holds only for the same architecture, library version and configuration. So:

| Rung | Compared | Reference | Bar |
|---|---|---|---|
| 1 around the model | decode, orientation, colour, letterbox, model input tensors, NMS, anchor decode, DB, Clipper, CTC, alignment, L2 norm, arg-max, YOLO top-k decode | Python functions via `scripts/codegen/frame_engine_*_goldens.py` and plan 17 capture tools | **bit-identical** (true today; kept) |
| 2 per kernel | every new kernel, several shapes incl. odd sizes | FP32/f64 host reference in Rust plus host emulation of the kernel as written | per-kernel row in `engine/kernels/tolerances.toml` (classes of §4.1, 2x the largest of device agreement, emulation and reference error); `exact` kernels to the bit; planted defects fail by at least 2x |
| 3 per model FP32 | our FP32 forward (TF32 off, fixed cuBLASLt algorithm) | frozen golden: ONNX Runtime CPU FP32 (`intra_op_num_threads=1`, `ORT_DISABLE_ALL`) on the exact ONNX each TensorRT plan is built from (uint8-prefixed), with extra outputs at module cut points; PyTorch FP32 checks the export where a checkpoint exists | per family below; plus **our FP32 outputs bit-identical between two runs and between batch 1 and 8 (BI-1)** |
| 4 product FP16 | our FP16 runtime through the engine on real photos | the published v0.7.0 stack (plan 05 §5, stack B), same photos, same hold; floor = Triton against Triton | `precision` profile of `scripts/bench/parity_gates.json` (P-box, P-item, P-pe-p01, P-pe-median, P-pew-*, P-clip, P-face, P-ocr) plus the family bars of §9.3 and ground truth |

Rung 3 starting tolerances: detection head boxes max abs 1e-3 input px, scores 1e-4, decoded rows identical
keep set and class at IoU 0.999; SCRFD scores 1e-4, boxes 1e-3 px; ArcFace, PE, MobileCLIP, text towers
cosine at least 0.99999 per vector (FP16 recorded: 0.9995); OCR det map max abs 1e-4, DB boxes identical;
OCR rec and plate reader logits 1e-4, decoded text identical on every input. Phase 0 measures ORT against
ORT and ONNX against PyTorch to set the floor; values are committed before any family gate. Golden inputs
are the engine's **own captured uint8 inputs** (public only: 64 `coco_va_200`, 16 `commons_hires_500`,
LFW face crops, COCO-Text 400 lines, `oi_plates_300` crops, 256 fixed prompts, stills of `video_set_v`),
stored under `artifacts_local/native_runtime/reference/` with the tracked manifest
`tests/native/reference_manifest.json`; tiny synthetic fixtures are committed per crate for CPU CI. GPU
tests opt in with `OP_NATIVE_REQUIRE_GPU=1` and then fail, never skip.

## 8. Packaging and image size

- **One binary** `op-frame-engine` holding every kernel (PTX per tier, exact cubins for sm_80, 86, 89, 90,
  120; 75 per question 6). A missing tier is a typed load error, never a silent JIT. `CUDA_CACHE_PATH` on
  a volume only for the PTX fallback on a card with no exact cubin.
- **CUDA user-space libraries** from NVIDIA pip wheels, unpacked in a build stage, sha256-pinned in
  `docker/frame-engine/cuda-pins.txt`: add `libcublasLt.so.13` (551,653,208 bytes for 13.10.0.20), keep
  `libnvjpeg` (6 MB), add `libnvcuvid` only if the driver mount does not provide it (V0 checks), remove
  NVRTC (141 MB) and `nvidia-cuda-runtime` if cudakit does not need it.
- **Weights are not in the image**: verified safetensors in the model repository volume.
- Release profile: `lto = "thin"`, `codegen-units = 1`, `strip = "symbols"` (F13, if v0.7.0 did not).
- Runtime base `debian:trixie-slim` pinned by digest, multi-stage, non-root; Trivy once after all coding,
  changed images only (owner, 6 Dec).

| Image | Today | After v0.8.0 |
|---|---|---|
| `frame_engine` | 258,697,216 bytes (budget) | at most 750,000,000 [P] (cuBLASLt is most of it; own GEMMs would bring about 150 MB, question 3); the budget row moves once, from a measured build |
| `triton` | 7.06 GB | deleted, with its release rows and Trivy entries |
| `export` | pulled at install | not pulled at install; kept for publishing, research and the TensorRT arm until phase 5 |
| video engine (DeepStream) | 17.3 GB, local only | deleted in phase 7 |
| `segmenter` | 8.39 GB | sam3rs service, standalone budget row from the measured build |

## 9. Phases, gates and test waves

### 9.1 Phases

Every lane writes code and runs light checks only (its own tests seen red first, CPU tiers, hooks on
touched files). GPU correctness tiers (kernel GPU half, rungs 3 and 4, sanitizer) run in the coordinator's
test wave per batch under the shared host lock, not timed. Timing rows run only in the quiet windows of
section 10. Lanes list owed GPU rows; nothing is measured twice.

| Phase | Work | Exit gate |
|---|---|---|
| **0 Ground** | workspace on `cudakit::cudarc`; `gpu_parity`; `xtask` and kernel-builder image; `engine/kernels/` skeleton and tolerance file; layering rows and `--crate-externals`; `scripts/native_parity/`; L0 inventory; converter framework | frame-engine goldens green after the move; layering red on a planted edge; `xtask kernels check --rebuild` byte for byte; ORT golden reproduces byte for byte; gate script fails on a missing metric |
| **1 Runtime core** | `gpu_sched`, `gpu_runtime`, `gpu_nn` base, PTX crates; frame-engine `.cu` kernels built offline with `gpu_frame`'s NVRTC options (C3), NVRTC removed; `frame_engine/src/models/` with a stub model; nvJPEG lane cap and hardware-backend probe | batcher property tests; governor and OOM-once on the fake backend; **offline cubins byte-identical to run-time NVRTC on sm_86 and every `engine/crates/frame_engine/tests/golden_*.rs` green**; image without NVRTC starts |
| **2 Detection** | `yolors` Y0 to Y3 (Y-spike in W0 first) | rungs 1 to 4 on YOLO26 s and the plate detector; BI-1; COCO mAP within 0.3; sanitizer clean; YOLO26 s VRAM row |
| **3 ViT family** | `vit_rs`: PE 336/224, plate reader | rung 3 cosine 0.99999 FP32; rung 4 P-pe-*, P-pew-*; stored-vector min cosine 0.999; retrieval recall; PE VRAM row |
| **4 Remaining** | `yolors` Y4, `faces_rs`, `ppocr_rs`, `vit_rs` MobileCLIP and text towers, tensor front | each family's rungs 2 to 4 and ground truth (§9.3); **both encoders native** (owner: PE and MobileCLIP fully usable) |
| **5 Switch** | residency, sharing, repository API, metrics; then delete Triton, `model_server.rs`, `region.rs`, `slab.rs`, `Routed`, the Triton image and rows; Python callers to the engine | WG: family speed rows and RT1 to RT8; size bar; offline suite and `--all-files` pre-commit green after deletions |
| **6 Speed after parity** | only on evidence: fusion, graphs, conv autotune, Winograd/3xTF32 arms, GPU crop JPEGs (F9), device-side SCRFD/OCR-det decode (F4), `gpu_trt` only for a family that still loses | the speed rule; a change ships only on at least 3 % photos/s or 10 % host CPU with family rows unchanged (RT8) |
| **7 Video** | V0 spike, tracker capture, `gpu_video`, `gpu_track` (NvSORT, NvDCF equivalents), engine video service; delete DeepStream | video gate §9.3 |
| **8 SAM 3 in engine** | sam3rs inside `frame_engine` under §6.9's start conditions; delete `op-segmenter` | Gate 2 bars inside the engine |
| **S Segmenter service** (beside 0 to 4) | spike (W0), `op_segment` + `op_segmenter`, multi-prompt callers, image, switch | Gate 1 (W0), Gate 2 (WG) |
| **R Release** | soak and long throughput, docs, CHANGELOG, Trivy, release | release acceptance run |

### 9.2 Batches and waves

| Batch | Lanes (cards) | Its one test wave |
|---|---|---|
| 1 | phase 0 and 1 cards; S0 spike prep | wave 1: offline suite, Rust gates, kernel GPU half, golden capture; **window W0** right after |
| 2 | phase 2; S2, S5a | wave 2: yolors rungs 1 to 4 on GPU (untimed), engine through both fillings |
| 3 | phase 3 and 4 (parallel family lanes); V0, V2-cap, V2a; S3 | wave 3: every family's rungs and ground truth; tracker replay |
| 4 | phase 5 (residency, then switch); V1, V2b; S4, S5b | wave 4: full offline and live suites on the switched tree; **window WG**; family decisions recorded |
| 5 | phase 7 switch, phase 6 lanes chosen by WG, phase 8 if its conditions hold, R | wave 5 and the release acceptance run |

A red from a wave goes back to one lane as code work; the next wave tests it with everything else merged.
Worktrees under `.claude/worktrees/<lane>`, shared `.venv` and `node_modules`, one `CARGO_TARGET_DIR`
per lane; no pkill, no `pgrep -f`, bounded waits only.

### 9.3 Gate bars

Family gate (both arms in one hold, plan 05 §5; ground truth beside agreement so a runtime cannot "agree" with a
wrong answer):

| Family | Ground truth | Agreement with v0.7.0 |
|---|---|---|
| Detection, promoted, plate detector | COCO val mAP 50-95 not below by more than 0.3 point | photos whose detections match (class, IoU 0.9) at least 0.98 |
| Segment, pose heads (YOLO26 and YOLO11) | COCO mask and keypoint mAP within 0.5 of upstream published | none (no product route) |
| Classify, OBB heads (YOLO26 and YOLO11) | top-1 and top-5 on the public validation set equal to the Ultralytics oracle's (top-k sets equal); OBB keep sets equal to the oracle's with rotated IoU | none (no product route) |
| Embeddings (PE, MobileCLIP) | retrieval recall@10 not below by more than the two-run difference | min cosine 0.999 per vector; a miss means no switch, never a silent mix |
| Faces | LFW, CALFW, CPLFW, WIDER FACE AP not below by more than the two-run difference | boxes at IoU 0.9 at least 0.98; embedding min cosine 0.999 |
| OCR | COCO-Text strict F1 not below by more than the two-run difference | identical text share at least 0.98 |
| Text towers | same top-50 on the retrieval queries | min cosine 0.999 |
| Plate reader | the plate evaluation set not below | identical reads at least 0.99 |

Engine gate (decides the switch): RT1 to RT7 as bars B6, B7, B3/B11, B8, B5, B9, B1/B2 of section 1; RT8
as phase 6's adoption rule. Adoption = every family decided, plus RT1, RT2, RT3(a), RT5, RT6, RT7; on a
fail Triton stays, the row goes to one lane, the next wave reruns it.

Video gate (decides DeepStream's deletion; rows and tools in [plan 05](05_video_and_detector_speed_plan.md)
§3.4, owner decisions of 9 Dec): against the judged truth of run RV6 (`docs/research/video_trackers.md`)
purity, coverage and tracks per appearance not worse than NvDCF's (paired bootstrap) whatever question 15
decides (G-track); detection on truth not worse, COCO through the video prep path and judged-face recall
(G-detect, replacing the 0.97 agreement with `nvinfer`); video hours per wall hour (G-speed) and the
video-only process VRAM at 1 and 16 slots (G-vram) not worse. IDF1 against DeepStream's own tracks was
dropped. DeepStream comparisons stay private by its licence; native numbers alone are published.

## 10. The quiet GPU windows: what is measured

Running rules: exclusive holds of at most about 10 minutes through `oplock.sh exclusive` on GPU 0 (A6000,
sm_86), after the host is quiet and the peer sessions confirmed a pause by relay; GPU 1 (3080 Ti, 12 GB)
only with its owner's all-clear; `docker compose -p <test-name>` only; load average recorded at start and
end against a stated ceiling; every row twice (ABAB), the A-against-A spread is the noise floor; public
data only (`coco_va_200`, the COCO 2,000 pin and the 1,702-photo engine list, `commons_hires_500`, a
fixed 200-photo slice of set P, COCO-Text 400, `oi_plates_300`, a 10-clip slice of `video_set_v`); raw rows
under `artifacts_local/native_runtime/<window>/`, summaries in 02_sources §E. Evidence per row: set,
hardware, versions (commit, image digests, weights, PTX manifest and plan hashes), exact command,
remaining bound.

**W0, baseline and decision spikes** (once, after v0.7.0 is released and batch 1 has merged; the Triton
reference does not change after that; about six holds):

| Id | What | How | Decides |
|---|---|---|---|
| M1 | GPU time per batch, every Triton model, at 1, 8, largest preferred | Triton `ModelStatistics` `compute_infer` deltas while the engine runs plans F, C, full; `perf_analyzer --shared-memory cuda` for text towers | attributes the 9 ms; family priorities |
| M2 | VRAM per model: weights, context, instance overhead | Triton empty, each model alone at `count: 1` and shipped count; NVML per process; TensorRT `getDeviceMemorySizeV2` per plan | B3/B4 baselines |
| M3 | TensorRT alone, no Triton | the plans through the TensorRT Python API in the export image, CUDA-graph launch, device input | Triton's own overhead |
| M4 | cold and warm start | compose timestamps to Triton ready and engine ready, page cache dropped and not; per-model load seconds | B5 baseline |
| M5 | NVRTC compile at engine start | timing around `Kernels::load` | what phase 1 removes |
| M6 | Y-spike | yolo.cu (MIT, unchanged, scratch builder image) YOLO11 s FP16 against `yolov11_small_trt_end2end` at 1, 8, 64 | port yolo.cu if within 1.5x at batch 8 |
| M7 | ViT-L/14 block at PE shapes | one PE block in FP16, cuBLASLt GEMMs and flash SDPA, CUDA graph, 577 and 257 tokens, batch 32 and 64 (PyTorch in the export image) against M8's layer sum | `vit_rs` ceiling before Rust is written |
| M8 | TensorRT per-layer profile of every plan | TensorRT Python API `IProfiler` (no `trtexec` pinned) | which kernels matter |
| M9 | host-device copies per photo | `nsys profile`, 200 COCO photos, plan full | copy baseline for Y3 |
| M10 | image sizes | `scripts/release/image_footprint.py` (no GPU) | B1 baseline |
| S-G1 | sam3rs Gate 1 | arms A, B, B32, B+, C, D, D32 (01_lane_cards S0); sm_86 parity first | whether phase S continues |

**WG, the measured gates** (once, after batch 4's code is complete and wave 4 is correct; about nine
holds): per family, GPU ms per batch at 1, 8, max and plan photos/s, native against the same TensorRT
plans timed alone and against stack B (plan 05 §5), ABAB, COCO and set P slices; VRAM per family; RT1 to RT8 (RT3(b) on a card held to 3.2 GiB free
and on GPU 1 with the all-clear; RT6 kill and sticky-fault rows); sam3rs Gate 2 arm F; the max-batch and
preferred sizes re-chosen from these rows; video rows if phase 7's code is complete, else one short extra
hold before phase 7's switch.

## 11. Risks

| Risk | Likelihood | Response |
|---|---|---|
| Native PE slower than TensorRT | medium | M7 before `vit_rs`; one optimisation lane; `gpu_trt` for PE only |
| Conv kernels slower than TensorRT | medium-high | judged on plan photos/s; Y-spike first; cuDNN arm per layer |
| cuda-oxide is early-stage research (NVIDIA's words) | high | PTX and cubins committed, so its breaks never break our build; CUDA C for a kernel it cannot express (recorded in 02_sources §F); toolchain pin shared with the sibling |
| `cudakit`, `sam3rs` have one author each | medium | exact pins; small surface; behind our traits; vendor-and-patch path (`xtask upstream vendor` in the sibling) |
| cuBLASLt keeps the engine image above 0.5 GB | certain | accepted (B1 is 750 MB); own GEMMs only on question 3 |
| Turing (T4) lacks `mma.m16n8k16` and `cp.async` | certain on T4 | sm75 correctness tier only on question 6 |
| One sticky fault restarts decode and models | low frequency | RT6, fast load, sanitizer tier |
| Stored vectors move | certain, small | min cosine 0.999 per family or no switch |
| Tracker port misses NvDCF behaviour | medium-high | replay on identical detections, RV6 truth, NvSORT first; DeepStream stays until the gate |
| A Triton feature in use is missed | medium | L0 before the switch; `UNIMPLEMENTED` fails loudly in a wave |
| Promoted v9, v10, v12 models lose serving at the switch | certain without action | question 17 |
| Shared host load makes timings noisy | high | exclusive holds, ABAB, load ceilings, spread-based bars |
| Copying sibling code before its tag | low | sha per file; re-diff at the tag |
| Over-reading outside wins (vs PyTorch, small layers) | medium | every family gated against TensorRT on our cards |

## 12. Owner questions (one batch)

Plain name first, the earlier code in brackets. Recommendation first; the plan proceeds on it without an
answer, except where marked **blocking**.

1. **What "the same as v0.7.0" means** (research Q1). *Recommended:* bit-identical around the models (as
   now), a stated tolerance against a frozen FP32 reference for the networks, today's agreement gates
   against Triton for the product; our own outputs bit-identical run to run (§7).
   *Answered 8 Dec 2026: recommendation taken.*

2. **Build on the outside `cudakit` crate and move our workspace to its cudarc copy** (research Q2,
   change R1). *Recommended: yes*; exact pins, one author. **Blocking for phase 0.**
   *Answered 8 Dec 2026: recommendation taken. Cudakit, the same crate the sibling transcription engine uses.*

3. **GPU math libraries**: cuBLASLt for every GEMM and cuDNN as a measured per-layer arm, or our own GEMMs
   too (runtime question a). *Recommended: cuBLASLt*; own GEMMs (about 150 MB image instead of 750 MB) only
   where measured faster.
   *Answered 8 Dec 2026: recommendation taken.*

4. **Share code with the sibling transcription project**: copy designs and code now, extract a shared
   crate after both engines use it (research Q3). *Recommended: copy now, extract later.*
   *Answered 8 Dec 2026: recommendation taken.*

5. **Licence and publishing of the generic crates** (`gpu_sched`, `gpu_parity`, `gpu_nn`,
   `gpu_kernels_ptx_*`, `gpu_runtime`, `gpu_video`, `gpu_track`, `yolors`) (Q-N2): AGPL now, Apache-2.0 for
   leaf crates as the sibling did, publish on crates.io or a separate repository later? *Recommended: AGPL,
   `publish = false` now; decide Apache-2.0 and publishing when a shared crate is extracted.*
   *Answered 8 Dec 2026: recommendation taken.*

6. **Turing cards such as the cloud T4** (Q-N1): ship an sm75 correctness tier, or Ampere and newer only.
   *Recommended: the sm75 tier, judged on correctness, since the cloud plan lists `g4dn`.*
   *Answered 8 Dec 2026: recommendation taken.*

7. **Short GPU holds for kernel lanes** (runtime question b), an exception to "no GPU in lanes": at most
   10 minutes through `oplock.sh`, kernel and model tiers only. *Recommended: yes for those tiers; timing
   stays in the windows.*
   *Answered 8 Dec 2026: recommendation taken.*

8. **Two quiet windows**: W0 (baseline and decision spikes, about six holds, includes the sam3rs spike)
   and WG (gates, about nine holds), each booked with the peer sessions. *Recommended: yes.*
   *Answered 8 Dec 2026: recommendation taken.*

9. **SAM 3 weights source** (sam3rs Q1): official gated `facebook/sam3` with a token, or the no-token
   mirror. *Recommended: official by default, three sha256 values we compute pinned, mirror as a fallback
   behind the same hashes; the installer shows the SAM licence and records acceptance.*
   *Answered 8 Dec 2026: recommendation taken.*

10. **A 0.5 minimum segmenter score as a product change** (sam3rs Q2), unless upstream adds a per-call
    threshold. *Recommended: yes; range, stored-target check, contracts, UI slider and docs change together.*
   *Answered 8 Dec 2026: recommendation taken.*

11. **Upstream issues and small PRs** on sam3rs (threshold, image-only load, text-feature reuse, device
    input, building on cudakit, sm_86 cubins) and cudakit (sam3rs Q3). *Recommended: yes, from public
    information only.*
   *Answered 8 Dec 2026: recommendation taken.*

12. **Crop JPEGs on the GPU** (F9): drop the rule that crop JPEGs are byte-equal to OpenCV, judged by the
    rung-4 agreement instead. *Recommended: yes* (removes a CPU resize and encode that is part of today's
    74.7 to 266 ms of host CPU per 20 MP photo).
   *Answered 8 Dec 2026: recommendation taken.*

13. **ICC colour on the GPU with a 33^3 table** (F11) instead of a 48 MiB 2^24 table built on the CPU per
    profile; breaks byte parity with Pillow/lcms2. *Recommended: yes, with a colour-difference bar.*
   *Answered 8 Dec 2026: recommendation taken.*

14. **Video playback and transcode**: keep the ffmpeg child driven by Celery jobs in v0.8.0 (§6.8), or move
    it into the engine now. *Recommended: keep; decode-once video is a later, measured option.*
   *Answered 8 Dec 2026: recommendation taken.*

15. **The RV6 tracker purity case** (pending since 3 Dec) sets which truth the video gate reads.
    *Recommended: the gate requires "not worse than NvDCF" on either reading, so it need not wait.*
   *Answered 8 Dec 2026: recommendation taken.*

16. **The older v0.8.0 feature plan** (`v070_rebuild/10_v080_platform_breadth.md`): move it to v0.9.0, since
    v0.8.0 is the Rust speed release. *Recommended: yes.*
   *Answered 8 Dec 2026: recommendation taken.*

17. **Promoted models of the v9, v10 and v12 families** (research Q8): native YOLO26 and YOLO11 (detect,
    then segment, pose, classify and OBB heads), v5u and v8 almost free; v9, v10 and v12 would lose serving when Triton
    goes. Build their blocks in phase 4, refuse them with a clear reason, or keep `gpu_trt` for them.
    *Recommended: refuse with a reason until asked, since no shipped model uses them.* **Blocking for
    phase 5.**
   *Answered 8 Dec 2026: recommendation taken. Refuse v9, v10 and v12 promoted models with a clear reason.*

**Owner answers of 8 Dec 2026:** all 17 questions take the recommendation. Q2 is yes (`cudakit` 0.3.0). Q17 is to refuse promoted v9, v10 and v12 models with a clear reason. Nothing is blocking now.

**Owner decision of 8 Dec 2026 (yolors tasks):** `yolors` supports all five Ultralytics tasks (detect, segment, pose, classify, OBB) for both the YOLO26 and YOLO11 families. Classify is wanted because the owner will train classifiers on detection crops as a new feature. Segment, pose, classify and OBB are built and tested in the crate (phase 4, P4.1); making them product features (routes, UI) is a later, separate decision.

**Decided here** (from the owner's direction of 6 to 8 Dec and standing rules; the owner may overrule):
one crate per model family, `yolors` first (Q-N4, research Q5); PE right after the first detector (research
Q4); `.pt` converted to verified safetensors on arrival (research Q6); port yolo.cu's MIT kernels with the
CUDA C kept as a measured arm, Y-spike first (research Q7); which TensorRT fallback, only if a family
needs one, TensorRT for RTX measured first (Q-N3); the Python segmenter deleted in the release where
Gate 2 passes, no fallback image (sam3rs Q4, no-shims rule); pose and segment heads gated without a
product route (owner, 6 Dec); Triton and DeepStream deleted only after their gates (owner, 6 Dec).

## 13. What this replaces

Superseded by this folder and deleted on 8 Dec 2026 (owner direction: no clutter). Read any of them at
`efdbd4835` with `git show efdbd4835:docs/design/<file>`:

| Superseded file | Replaced by | Kept in |
|---|---|---|
| `rust_gpu_crates_plan.md` (crate map, TensorRT per model, review findings F1-F16, phases 0-8, packaging, risks, questions) | §4, §5, §8, §9, §11, §12; its findings as cards and §6 notes | 02_sources §A (numbers), §D (findings F1-F16) |
| `rust_image_backend_research.md` (survey, sibling lessons, parity ladder, golden set, tolerances, sam3rs refinements S1-S9, runtime refinements R1-R10, phased plan, `yolors` §9) | §7 (ladder and tolerances), §4.1 (crates), phase 2 and S cards (yolors design, S1-S9 folded in) | 02_sources §B, §C (survey and repository verdicts) |
| `sam3rs_plan.md` (spike, arms, bars, lanes 0-6, gates, weights and licence, questions) | §6.9, phase S cards, questions 9 to 11 | 02_sources §A, §C (upstream facts and claims) |
| `native_image_runtime_plan.md` (runtime design, batcher, residency, front, fallback, faults, video, gates, lanes, owner answers of 6 Dec) | §2 to §10; its owner answers in 02_sources §G | 02_sources §A, §G |

Not replaced: `v070_rebuild/17_native_engine_plan.md` (the as-built frame engine; its decision 4.1, one
filling, and fault rule §1.3 are reopened here with the owner's answers of 6 Dec) and
`v070_rebuild/10_v080_platform_breadth.md` (features, not the engine; question 16).

When v0.8.0's work is done, lasting numbers move to `docs/PERFORMANCE.md`, decisions to
`docs/design/v070_rebuild/reference/decision_register.md`, and this folder is deleted (plan lifecycle,
[README.md](../README.md)).

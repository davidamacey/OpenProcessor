# A native Rust GPU runtime for every image model: evaluation and migration plan

Status: **open, plan only.** Written 2026-12-06 at the owner's request. Nothing here is built, and
nothing starts until the current regular work is finished and green. Base: `int/consolidate`, branch
point `97faa15a7`. This file is written so that a fresh agent with no memory can run every lane from it.
Paths are relative to the repository root. Line numbers drift, so find code by symbol.

**How to read the claims.** Every statement carries one of three marks:

- **[E] evidence:** measured or read, with its source and conditions.
- **[P] proposal:** this plan's design or arithmetic. Not measured.
- **[U] unknown:** a lane measures or reads it before anything depends on it.

Sibling-project evidence (section 3.1) comes from OpenTranscribe v0.8.0, a sibling project still in
progress, read from a local checkout on 2026-12-06. **Before this file is pushed, the owner confirms
that those numbers may appear in this public repository** (question 9). Otherwise the coordinator
replaces them with "owner-held measurement (private)". No numbers from the owner's unpublished
serving repository (ortloom) appear here. Its lessons are cited through the tracked
[serving trade study](../research/v060_serving_backend_trade_study.md) only.

## 0. Answer in short

| Question | Answer |
|---|---|
| What would change? | Today the frame engine (Rust) decodes once on the GPU, runs our kernels, and sends every model call over gRPC and CUDA shared memory to Triton, which runs TensorRT plans. The proposal: run the **same TensorRT plans inside the frame engine process**, behind the existing `ModelCalls` seam (`native/gpu_frame/src/model_calls.rs`), with our own batcher and residency manager. Video moves later from DeepStream to the same runtime. SAM 3 comes in through sam3rs. [P] |
| Will it make ingest faster on an A6000? | **Probably not by much, and this plan does not promise it.** With the native engine the card is already the bound: the full seven-model plan ran at 40.3 photos/s on COCO with the GPU 100 % busy, and at 27.0 on set P with it 99 % busy. On the detector-plus-frame-encoder plan the engine reached 0.948 to 0.993 of the models-alone ceiling [E, section 2.6]. About 58 % of the card time per COCO photo is the PE encoder in TensorRT kernels, and no TensorRT setting beat the shipped PE build [E]. The same plans in another process run the same kernels. The gap that is left (Triton's queue and batch timer, copies, about 0.5 ms of client CPU per photo) is small [E]. |
| Then what does it buy? | Measured gates decide, but the candidate gains are [P]: (1) **less GPU memory**: one CUDA context instead of two, activation memory shared between models that do not run at once, no duplicate runtime. This is the lever for the 4 to 12 GB home cards in [deployment_profiles_plan.md](deployment_profiles_plan.md). (2) **Smaller downloads**: the Triton image (7.06 GB) and later the DeepStream image (17.3 GB) go away, against a TensorRT runtime of a few hundred MB to about 2 GB added to the 256 MB engine image. (3) **Lower latency for interactive routes**, through a priority class while ingest runs. (4) **One process per card to operate**: no shared-memory registration, no unload race. (5) **Video without DeepStream's licence limits** (no published benchmarks, no FOSS coupling, `docs/research/video_engine.md`). |
| Which runtime approach? | **Option D, a hybrid.** (A) TensorRT plans driven from Rust in process, through a thin C ABI shim, for every family that runs on TensorRT today. (C) Hand-written native kernels only where a maintained native implementation already exists and is proven: SAM 3 through sam3rs. **No ONNX Runtime, candle or burn.** [P, section 5] |
| Is it straightforward? | **The photo runtime is medium-sized and low-risk on outputs.** The plans and the export path are unchanged, so parity is close to free (same plan file, same batch, same bits). The work is the shim, a batcher with Triton's semantics, a residency manager, the KServe repository answers, and the Triton deletion. **Video is the large part**: NVDEC decode, demux, rotation, a tracker to replace NvDCF, and stills. [P] |
| Order | (1) Finish the current work. (2) [sam3rs_plan.md](sam3rs_plan.md) runs as written: a separate Rust segmenter service. (3) Phase 0 here: inventory, attribution run and a TensorRT-from-Rust spike, measure only. (4) Gate R0. (5) The photo runtime, behind one switch, with parity rows per family. (6) Triton deleted once every family it serves passes. (7) Video, then DeepStream deleted. (8) SAM 3 inside the engine, under the sam3rs plan's own later conditions. |
| Size, in plain numbers | About 22 lanes. [P estimates] The C++ shim is about 400 lines. `native/gpu_runtime` is about 5,000 to 7,000 Rust lines with tests. The front additions are about 1,500. The native video path is about 8,000 to 12,000 lines and replaces 8,629 lines of C++. The deletions are the Triton image and service, `gpu_frame/src/model_server.rs` with its registration (about 1,340 lines), the IPC export path, the DeepStream engine, and the Triton-only Python code the inventory names. |

## 1. The user's job this serves

A person adds photos and videos, and each one becomes **stored and findable** fast: objects, faces with
their vectors, the frame vector, crop vectors, text, plates, thumbnails. In the workspace, a detector
finds objects, the person labels their own classes cluster by cluster, then trains and promotes a model,
which is served at once. The measure is photo in to stored and findable, on a 48 GB card **and on a 4
to 12 GB home card**. The owner's direction is that every model runs on the GPU from one decode, with no
CPU round trips and no repeated decodes.

A runtime that is not faster on a big card still serves this job if it lets a small card hold the whole
ingest plan resident instead of staging it. That is the main bet of this plan. It is measured, not
assumed.

## 2. What runs today (findings)

### 2.1 Models, runtimes and callers [E]

Read from `models/*/config.pbtxt`, `src/config/faces.py`, `docs/design/deployment_profiles_plan.md`
§1.4, `native/video_engine/` and `docker/segmenter/`.

| Family | Model (server name) | Runtime today | Input | Batching (config) | Main callers |
|---|---|---|---|---|---|
| Detection | `yolov11_small_trt_end2end`, `yolo26_small_trt`; promoted user models (YOLO26) | Triton, TensorRT plan, NMS in the graph (output `[300, 6]`) | uint8 `[3, 640, 640]` | max 64 or 32, preferred 8/16/32(/64), delay 25 ms, 2 instances | frame engine `detect`; promoted models through the model routes |
| Faces | `scrfd_10g_bnkps_uint8`, `arcface_w600k_r50_uint8`; FP32 pair `scrfd_10g_bnkps`, `arcface_w600k_r50` | Triton, TensorRT | uint8 `[3, 640, 640]` / `[3, 112, 112]` | max 64 / 128, delay 5 / 15 ms | frame engine `faces`, `face_embed` (anchors, NMS and alignment in Rust). The FP32 pair stays preloaded (§1.4 of the deployment plan); whether anything still calls it is **[U]** (L0 checks) |
| OCR | `paddleocr_det_trt_uint8`, `paddleocr_rec_trt_uint8` | Triton, TensorRT, dynamic shapes | det `[3, -1, -1]`; rec `[3, 48, -1]` | det max 1; rec max 16, no delay, 2 instances | frame engine `ocr` (DB boxes, line warp, CTC in Rust) |
| Embeddings | `pe_image_encoder` (336), `pe_crop_encoder` (224), `mobileclip2_s2_image_encoder` (256) | Triton, TensorRT FP16 | uint8 squares | max 32 / 64, delay 15 to 25 ms | frame engine `embed_frame`, `embed_crops` |
| Text towers | `pe_text_encoder`, `mobileclip2_s2_text_encoder` | Triton, TensorRT | INT64 tokens (PE: dynamic length) | max 32 / 64, delay 2 / 5 ms | the API directly (`src/clients/pe_text_backends.py`, `src/services/clip_text_encoder.py`) |
| Plates | `identity_text_reader` (fast-plate-ocr); plate detector planned (the plate-reading plan in `docs/design/`; find it with `rg --files docs/design | rg plate`) | Triton, TensorRT | uint8 `[3, 64, 128]` | max 32, delay 2 ms | engine cut plus reader calls (plate plan §2.2) |
| Segmentation | SAM 3 | Python service on PyTorch (`docker/segmenter/`); [sam3rs_plan.md](sam3rs_plan.md) replaces it with a Rust service | host JPEG over HTTP | none | region cascade, open-vocabulary passes |
| Pose | none | none | none | none | none. `model_family_versions_plan.md` keeps pose out of scope |
| Video | YOLO26 (and SCRFD on the face path) through DeepStream `nvinfer`, NvDCF tracker | DeepStream 9.2, C++ (`native/video_engine/`), its own TensorRT 10.16 engines | NVDEC NV12 surfaces | K slots, 16 by default | the API's video client (`op.video_engine.v1`) |

Other Triton users that the deletion must cover: model control and readiness
(`src/clients/model_residency.py`, `src/services/models/triton_control.py`, `model_readiness.py`,
`model_wait.py`), the region worker's pool (`scripts/curation/worker/runner.py`), the bake-off backend
`scripts/curation/bakeoff/backends/triton_trt.py`, the trainer's incumbent comparison
(`docker/trainer/incumbent_compare.py`), the export worker's load step, `export/engine_facts.py` (reads
Triton's memory metric), monitoring, and the bench scripts. L0 produces the full list.

### 2.2 The image path and its seam [E]

- `native/gpu_frame` is the general crate. It holds nvJPEG decode lanes, the frame pool, admission and
  budget, the IPC-exported region and its slab, the NVRTC kernel loader, and the `ModelCalls` trait.
  `ModelServer` (`model_server.rs` plus `model_server/registration.rs`) is the trait's **one filling**:
  Triton over CUDA shared memory, or the inputs copied into the request body (`InputMode::Body`, which
  uses `Region::local`).
- `native/frame_engine` is the product crate. It holds the kernels (`kernels/*.cu`: `prep`, `orient`,
  `colour`, `faces_warp`, `ocr_warp`, `planes_to_rgb`, `signals`) and the branches (`detect`, `embed`,
  `faces/`, `ocr/`, `crops`, `derivatives`, `region`, `colour_names`, `signals`). It also holds the
  KServe front of protocol version 1, settings and metrics.
- Model inputs are written by our kernels into region slices. Triton reads them through the registered
  IPC handle and **gathers them into its own batch buffer**. Outputs come back in `raw_output_contents`
  to the host, where the already-ported Rust post-processing runs.
- Plan 17 fixed the seam on purpose: "an in-process runtime is a second filling only when a measurement
  reopens decision 4.1, and the losing filling is then deleted"
  ([17_native_engine_plan.md](v070_rebuild/17_native_engine_plan.md) §1.5, §4.1). **This plan reopens
  4.1** on the grounds of section 0, and it uses the bar text of 4.1 as the base of its gates
  (section 7.3, question 1).
- Plan 17 §1.3, the fault rule: "A decode or prep fault must not take the models down", kept by having a
  process apart from the model server. An in-process runtime changes this rule (section 6.8, question 2).

### 2.3 Build and export [E]

- Plans are built in the `model-export` image by `export/` with TensorRT `tensorrt-cu13==11.5.0.63`
  (`requirements-export.txt`). They are strongly typed: FP16 is baked into the ONNX by ModelOpt AutoCast.
  The pin "MUST match the Triton image TensorRT", asserted at image build (`Dockerfile.triton`,
  `TRT_VERSION=11.5.0.63`).
- The engine max batch per model is one table, `scripts/lib/trt_engine_batch.tsv`. Workspace targets are
  in `export/trt_build_settings.py`. GPU profiles are in `config_templates/profiles/`. `micro` comes with
  the deployment plan.
- `export/engine_facts.py` records each plan's input and output contract and hashes. It measures device
  memory by loading the plan into Triton and reading `nv_gpu_memory_used_bytes`.
- The PE engine pass (#227) shipped a rope channel permutation, 17 to 25 % faster. **"No builder flag,
  optimization profile, batching setting or instance count beat the shipped build."** INT8 A8W8 was 1.2
  to 1.4x faster but failed every vector gate, so no INT8 ships (#213). Source: `docs/PERFORMANCE.md`.

### 2.4 Residency and model control [E]

- Triton runs `--model-control-mode=explicit` with a preload list. `OP_LOAD_PROFILE=ingest` preloads
  only the ingest models, and `model_residency.ensure_loaded` loads others on first use.
- The footprint table (`src/config/footprint.py`) carries `OP_TRITON_PRELOAD`, `OP_TRITON_ON_DEMAND` and
  `OP_TRITON_IDLE_UNLOAD_S`. The idle-unload tick of deployment §6.2 is **not built yet** (no
  `src/services/models/idle_unload.py`).
- Deployment §6.2 records the Triton unload race: Triton documents nothing about requests in flight
  during an unload. Promoted models are therefore never unloaded.

### 2.5 Video and segmenter [E]

- Video, from `docs/research/video_engine.md`: one DeepStream 9.2 process per GPU, K recycled
  `nvurisrcbin` slots, `nvinfer` YOLO26 FP16, NvDCF tracking, stills by the object encoder, and a grpc++
  contract `op.video_engine.v1`. Its licence forbids publishing DeepStream benchmark results, and use
  "that would cause it to become subject to a FOSS license". The image is 17.3 GB, built locally only. It
  holds 1.5 GB of VRAM at 16 slots while idle. The tracker choice is still pending
  (`docs/research/video_trackers.md`, RV6).
- Segmenter: [sam3rs_plan.md](sam3rs_plan.md) has the facts. sam3rs takes host RGB only, uses one
  stream, has a pool that never releases memory, and has no batching. Option (b), sam3rs inside the frame
  engine, waits for an upstream device-buffer input.

### 2.6 Where the time goes today [E]

Native engine, N2 pass, about 2026-11-16 to 17. One RTX A6000 (PCIe 3.0 x16), two Xeon E5-2680 v3 (24
physical cores), Triton with the shipped plans, one run per row (an indication, not a confidence
interval), warm-up 8 s, window 20 s, host load 6.5 to 19. Raw rows are in the untracked
`artifacts_local/native_engine/n2/rows/`, summary in `artifacts_local/native_engine/n2/NOTES.md`. COCO
list: 1,702 photos. Set P list: 2,000 photos of about 20 MP.

| Plan | List | Native photos/s (best of 32/64/128) | Models alone, Z | GPU busy | Engine CPU ms/photo | Bound |
|---|---|---|---|---|---|---|
| F (detector + frame encoder) | COCO | 179.8 | 198.2 | 99 % | 11.6 | the card |
| F | set P | 123.2 | 199.6 | 100 % | 74.7 | the card: the models plus 2.95 ms/photo of decode device work |
| C (crop encoder) | COCO | 50.1 | 52.8 | 100 % | 32.1 | the card (crop encoder mean batch 26 to 27) |
| C | set P | 78.9 | 103.5 | 100 % | 141.2 | the card |
| Full (7 models), 32 in flight | COCO | 40.3 | not measured | 100 % | 64 | the card (crop encoder mean batch 26.9, queue 489 ms) |
| Full, 32 in flight | set P | 27.0 | not measured | 99 % | 266 | the card (budget wait 735 ms/photo) |

Card time per photo, from plan 17 §0a [E]: decode device work 0.07 to 0.23 ms (COCO), about 3 ms (20
MP); detector about 0.8 ms; frame encoder (336) about 4.2 ms; crop encoder (224) 2.1 to 2.3 ms per crop;
crops per photo 4.67 on COCO and 2.7 to 3.55 on set P. Model-server client CPU per photo is 0.5 ms
(pipeline rows).

What this implies [P, arithmetic]: the full COCO plan spends 1000 / 40.3 = 24.8 ms of card time per photo.
PE frame plus crops is about 4.2 + 4.67 x 2.2 = 14.5 ms (about 58 %), the detector 0.8 ms, decode 0.2
ms. The remaining **about 9 ms is SCRFD, ArcFace and the two OCR models, not yet attributed per model.**
Phase 0's M0 run attributes it through Triton's per-model statistics. No serving layer changes the PE
kernels. The serving-side prize on one card is the gap between 0.948 and 1.0 of the ceiling, plus
whatever Triton's input gather and batch timer cost. Larger prizes are elsewhere: the second card
(plan 17 N2), and memory on small cards (this plan).

### 2.7 Memory and image sizes [E]

Measured 5 Dec 2026, deployment plan §1.2, §1.4 and §1.5, standard install on the development host:

- GPU memory: Triton with 12 models, 20,652 MiB; frame engine, 586 MiB; video engine, 1,540 MiB.
- Each model alone (includes its share of the TensorRT runtime): detector 2,470 MiB, SCRFD uint8 1,508,
  MobileCLIP image 1,654, OCR recogniser 1,550, PE image 952, ArcFace uint8 700, Triton with no model
  390.
- `tiny` bar: peak under 3.2 GiB on a card held to 3.2 GiB free. An all-resident `tiny` plan "is not
  expected to fit", so staged ingest is the default for `tiny`.
- Images: `openprocessor-triton` 7.06 GB, `openprocessor-frame-engine` 256 MB,
  `openprocessor-segmenter` 8.39 GB, `openprocessor-export` 13.2 GB, the DeepStream video image 17.3 GB.
  N2 measured the native engine image at 223 MB.

## 3. What others proved (evidence, not verdicts)

### 3.1 OpenTranscribe v0.8.0 (sibling project, in progress; owner to confirm publication, question 9)

Read on 2026-12-06 from the `release/v0.8.0` branch and its lane worktrees. Nothing was run.

- **What they replaced, and with what.** The Python stack (faster-whisper/CTranslate2 in Celery, plus an
  ONNX Runtime diarization sidecar) became one native Rust engine per GPU: tonic gRPC plus axum, Python
  as a thin gRPC client. It is built on avencera's `cudakit` 0.3 (a driver-only CUDA host stack),
  `speakrs` 0.8.1 (diarization) and `scriptrs` 0.5.1 (Parakeet), plus their own `ot-whisper`.
  - Kernels are Rust compiled offline by NVIDIA's cuda-oxide. The PTX and exact-arch cubins (sm 75, 80,
    86, 89, 90, 120) are committed in artifact crates. GEMMs run through cuBLAS and cuBLASLt, with CUDA
    graphs.
  - The default image is driver-only.
- **Triton and TensorRT were considered and rejected** (scored 83 against 150). Their reasons:
  TensorRT's proprietary licence beside AGPL; a build per GPU and per TensorRT version; an
  autoregressive KV-cache decoder that fits badly outside TensorRT-LLM; word timestamps; a multi-GB
  image. *For us:* we already ship TensorRT plans and build per GPU today. Our models are
  single-pass CNNs and ViTs, not autoregressive decoders. So their main technical reason does not
  transfer; the licence point does (question 3).
- **Measured.** One RTX 3080 Ti 12 GB (sm_86), Whisper turbo, beam 5, one 3,991 s file, host load 35 to
  45:

  | Arm | Speed | WER |
  |---|---|---|
  | Native, device log-mel | 286.5x real time | 0.0523 |
  | Native, host f64 log-mel | 41.1x | 0.0519 |
  | faster-whisper | 78.7x | 0.0485 |

  - 6 of 163 windows' tokens differ from faster-whisper's.
  - Across the three baseline files at beam 5, the host-mel native run was about **2x slower** than
    faster-whisper (RTF 0.0225 against 0.0118).
  - **Lesson:** the runtime swap alone lost; the gain came when the preprocessing moved onto the device.
    We already decode and preprocess on the device.
  - Encoders: MiniLM 0.48 ms with CUDA graphs against 0.93 ms eager; minimum cosine 0.9999989 against the
    reference.
  - No multi-file throughput number for the native engine exists yet.
- **Serving design that transfers.**
  - A dynamic batcher that copies Triton's semantics (preferred sizes, maximum queue delay, queue policy)
    with a priority class queue (live, interactive, batch, backfill) and fairness keys.
  - One runner OS thread per model with bounded input, and panics caught.
  - A VRAM governor of leases whose budget shrinks by what other processes hold (NVML).
  - A registry of "sticky weights, elastic workspaces": evict idle workspaces first, then the weights of
    lazy models idle past a minimum residency, never pinned models or models with work in flight.
  - OOM handled once: shrink and retry once, then fail only that unit.
  - Per-GPU profiles, and cards chosen by PCI bus id.
- **Parity scaffolding that transfers.**
  - One thresholds file read by a gate script, where a missing metric is an input error, never a pass.
  - Per-kernel tolerance files with FP32 host references.
  - Planted-defect tests that must fail by at least 2x the tolerance.
  - GPU tests that fail instead of skipping when a GPU is required.
  - CI without a GPU, and coordinator GPU waves.
- **What failed or was corrected.**
  - A tracker row claimed lanes merged that had never landed.
  - Mirrored safetensors weights differed in every layer (maximum probability delta 0.74) and were dropped.
  - TF32 was rejected in diarization (one file's DER moved 4.5 points, per upstream numbers).
  - An sm75 kernel variant traps on purpose.
  - libdevice math was needed for bit-exact GELU and rsqrt.

### 3.2 avencera (public)

- **speakrs** 0.8.1 (commit `f359ab1`, 2026-11-23, Apache-2.0) runs pyannote community-1 diarization
  natively.
  - It uses a cudarc fork through the driver API with dynamic loading. Kernels are cuda-oxide Rust, PTX
    for sm75, sm80 and sm120, with a cuDNN 9 or cuBLAS 12 fallback per layer.
  - Weights are safetensors. ONNX Runtime is used only for AMD MIGraphX.
  - A batch stream overlaps decode with the GPU. There are CPU and CoreML backends.
  - README, VoxConverse dev (20.3 h): RTX 4090 7.0 % DER in 38.2 s (1,912x) against pyannote on PyTorch
    CUDA at 7.2 % in 2,301.3 s (32x); RTX 5090 2,922x. Its own kernels were 1.4 to 2.0x faster than
    cuDNN and cuBLAS on its layers.
  - *Conditions:* the baseline is a PyTorch pipeline, not TensorRT. The layers are small convolutions
    and LSTMs where libraries are weak.
- **sam3rs** v0.4.0: [sam3rs_plan.md](sam3rs_plan.md) §2. Against PyTorch BF16 on one RTX 5090: encode
  1.28x, text prompt 3.0x. osam on ONNX Runtime CUDA encoded in 134.4 ms against 63.7 ms for sam3rs
  `tf32`. It uses one stream and host input only, and has no batching.
- **No avencera crate is a serving layer** (dynamic batching, multi-model residency, model
  management). The only scheduling is speakrs's in-process queue. 10 of the org's 52 repositories were
  checked.

### 3.3 Our own earlier serving evidence (tracked)

- [Trade study](../research/v060_serving_backend_trade_study.md) §3.7, §9, §10:
  - The same TensorRT kernels run whichever server drives them.
  - Triton's ONNX Runtime backend collapsed to 11 to 15 img/s against about 300 for the TensorRT plan
    (cuDNN plan rebuild per new batch shape).
  - The winning feature of a custom engine is decode-once crop fan-out, which our frame engine now has.
- A lesson from the owner's earlier serving work, carried here as a requirement: start the batching timer
  at the oldest queued request and never extend it. The Triton docs promise that "no request waits
  longer than" the delay. A burst must not push the batch out.

## 4. The state of the options (official docs, read 2026-12-06)

| Option | Facts | Source |
|---|---|---|
| TensorRT from Rust | No maintained TensorRT 10/11 binding on crates.io. `tensorrt-rs` 0.3.0 (2020) covers TensorRT 5 to 7; `easy-tensorrt-sys` covers 8.6 and is stale; `kornia/tensorrt-rs` v0.1.0 is a hand-written C bridge for 10.x, git-only. The C++ API is the runtime interface. The runtime steps: `createInferRuntime`, `deserializeCudaEngine`, `createExecutionContext`, `setTensorAddress`, `setInputShape`, `enqueueV3(stream)`. | <https://crates.io/crates/tensorrt-rs>, <https://github.com/kornia/tensorrt-rs>, <https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html> |
| TensorRT thread safety | Engine: nonmodifying calls are safe, and concurrent `createExecutionContext()` is "supported and tested". Context: one per thread. "Multiple contexts from the same engine may run concurrently in different threads." | <https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html> |
| TensorRT memory | `kUSER_MANAGED` allocation plus `setDeviceMemoryV2()` lets the caller provide enqueue memory and "share it between multiple contexts that are not running concurrently". The size comes from `getDeviceMemorySizeV2()`. `IGpuAllocator` routes TensorRT's allocations but "may not cover every allocation path". | same page |
| TensorRT faults | Sticky CUDA errors: "The only safe software-only recovery is to terminate and restart the inference process." | same page |
| TensorRT portability | "By default, TensorRT engines are only compatible with the type of device where they were built". `kAMPERE_PLUS` and `kSAME_COMPUTE_CAPABILITY` widen it at some throughput cost. `kVERSION_COMPATIBLE` embeds a lean runtime: 11.0 plans run on 11.1 and later, and 10 plans on 11. Such plans need `setEngineHostCodeAllowed(true)` and must be trusted. | <https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html> |
| TensorRT library size | TensorRT 10.x install guide: full runtime about 2 GB, lean runtime (for version-compatible plans) about 500 MB. **[U] for 11.5.** A third-party report found that the lean runtime is a separate package; without it, loading fails with "Unable to load library". | <https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/installing-tensorrt/installing.html>, <https://github.com/roboflow/rf-detr/pull/1580> |
| ONNX Runtime (`ort`) | `ort` 2.0.0-rc.15 wraps ONNX Runtime 1.31 and is still a release candidate. The TensorRT EP page lists ONNX Runtime 1.22 with TensorRT 10.9 and CUDA 12 (the page may lag). The EP partitions graphs and falls back to CUDA or CPU for unsupported nodes. A prebuilt engine can only be wrapped into an EPContext ONNX file. It offers a user compute stream plus IO binding. | <https://docs.rs/ort/latest/ort/>, <https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html> |
| candle, burn | candle: CUDA and cuDNN features, YOLOv8 and CLIP examples. Issue #942 reports YOLOv8 at about 55 ms against about 7 ms on ONNX Runtime CUDA (2023 to 2024, may be outdated). burn: CubeCL backends and ONNX-to-Rust codegen. Neither has TensorRT-class evidence for our models. | <https://github.com/huggingface/candle>, <https://github.com/tracel-ai/burn> |
| cudarc 0.19.10 (our pin) | Driver, NVRTC, cuBLAS, cuBLASLt, cuDNN, NCCL and more; CUDA 11.4 to 13.4; dynamic loading. No NVDEC or NPP. | <https://docs.rs/cudarc/0.19.10> |
| NVDEC from Rust | Several young crates: `shiguredo_nvcodec` (dlopen, decode and encode), `singe-nvdec`, `oxideav-nvidia`, `nvidia-video-codec-sdk` (cudarc 0.16.4). Our nvJPEG pattern (symbols resolved at run time with `libloading`) applies to `libnvcuvid` too. | <https://github.com/shiguredo/nvcodec-rs>, <https://docs.rs/singe-nvdec-sys>, <https://lib.rs/crates/nvidia-video-codec-sdk> |
| nvImageCodec, NPP, CV-CUDA | nvImageCodec 0.8.0 has a C API (nvJPEG, nvJPEG2000, TIFF). NPP is a C API for resize and colour with stream contexts, and has no NMS. CV-CUDA 0.19.0 is Apache-2.0, C/C++/Python, with no Rust bindings. Plan 17 §3 rejected them for our kernels on parity grounds (different arithmetic), and that still holds. | <https://docs.nvidia.com/cuda/nvimagecodec/release_notes_v0.8.0.html>, <https://docs.nvidia.com/cuda/npp/index.html>, <https://github.com/CVCUDA/CV-CUDA> |
| Triton batching semantics to reproduce | `preferred_batch_size`; `max_queue_delay_microseconds` ("no request waits longer than"); `preserve_ordering`; `priority_levels` with a default level; queue policy (`max_queue_size`, timeouts); instance groups; explicit model control. | <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html>, `.../model_configuration.html`, `.../model_management.html` |
| config.pbtxt in Rust | `prost-reflect` 0.16.5 `DynamicMessage::parse_text_format` (feature `text-format`) parses protobuf text format against a descriptor. `protox` is already in the workspace. | <https://docs.rs/prost-reflect/latest/prost_reflect/struct.DynamicMessage.html> |

## 5. Architecture options and the choice

| | A: TensorRT plans in process from Rust | B: ONNX Runtime (`ort`) with the TensorRT EP | C: hand-written native kernels per model (speakrs, sam3rs style) | D: hybrid, A plus C where proven |
|---|---|---|---|---|
| Model files | **the same `.plan` files `export/` builds today** | ONNX plus the EP's own engine cache, a second build path | safetensors plus our own graph code per model | A's plans; sam3rs weights for SAM 3 |
| Output parity with today | same plan, same batch: expected bit-identical **[U, M1 proves]** | a new engine and partitioning: a new parity pass per model | new arithmetic per model: a full parity pass, forever | A: bit-level; SAM 3 per its plan |
| Speed potential | equal to Triton's kernels, minus serving overhead | at best equal (same kernels), with partition risk | could beat libraries only where they are weak (speakrs' small convs). Against TensorRT on YOLO or ViT: unproven, and our PE pass found no lever | A for CNN/ViT; C only where proven |
| Effort | medium: a shim of about 15 calls, a batcher, residency | medium, plus the version lag (EP page: TensorRT 10.9 and CUDA 12 against our 11.5 and CUDA 13.5) | very large: a speakrs-sized project per family | medium |
| Image | TensorRT runtime libraries **[U size]** | ONNX Runtime plus TensorRT | cuBLAS (hundreds of MB) | TensorRT runtime plus cuBLAS (SAM 3) |
| Licence | TensorRT runtime in the AGPL process (question 3) | MIT ONNX Runtime plus TensorRT | cleanest | as A, plus Apache-2.0 sam3rs |
| Risks | ABI of a C++ library; version pin; sticky errors | rc crate; graph partitioning; second build path | huge scope; numerics drift; one-author crates | as A |

**Choice: D.** [P]

- Every family on TensorRT today (detection including promoted user models and the plate detector,
  faces, OCR, embeddings, text towers, the plate reader, the video detector) uses **A**.
- **SAM 3 uses C** through sam3rs, as [sam3rs_plan.md](sam3rs_plan.md) decides, because no TensorRT
  path for SAM 3 exists here, and sam3rs is a measured native implementation.
- B is rejected: a second build path and a partition risk for no kernel gain, a version lag, and a
  release-candidate crate.
- C for the CNN and ViT families is rejected now. It is a research question only (optional lane X1, owner
  question 4), because the PE engine pass found no faster TensorRT setting, and the native wins on record
  (speakrs, sam3rs) are against PyTorch, not TensorRT.

**Per family:**

| Family | Runtime | Pre-processing (ours, on the GPU) | Post-processing | Notes |
|---|---|---|---|---|
| Detection (YOLO11 end2end, YOLO26, promoted, plate detector) | A | `prep.cu` letterbox from the decoded frame | NMS in the graph; host `settle` (Rust) | static shapes, simplest; first parity rows |
| Faces (SCRFD, ArcFace) | A | letterbox, `faces_warp.cu` | anchors and NMS (Rust, finish pool); alignment (`nalgebra`) | already ported in N1b |
| OCR (PP-OCR det, rec) | A | `prep.cu`, `ocr_warp.cu` | DB boxes, Clipper offset, CTC (Rust) | dynamic shapes: one optimization profile per plan, shape per call; batches form only among equal shapes |
| Embeddings (PE 336/224, MobileCLIP 256) | A | `prep.cu` squares | L2 norm (host) | PE is about 58 % of card time per COCO photo |
| Text towers (PE text, MobileCLIP text) | A | tokens from the API | none | served through the engine's KServe front (section 6.6) |
| Plate reader | A | engine cut, resize to 64x128 | arg-max in the graph | opt-in group (plate plan) |
| Pose | A when added | letterbox | keypoint decode (Rust) | not a migration item; a feature only if the owner asks (question 6) |
| Segmentation (SAM 3) | C (sam3rs) | HWC RGB kernel from the device frame (later, option b) | polygons (`native/op_segment`) | sam3rs plan first, as a separate service |
| Video detector (YOLO26, SCRFD) | A, same plans as photos | NVDEC NV12, then `planes_to_rgb.cu`, `orient.cu`, `prep.cu` | tracker (Rust, chosen in V0) | phase V |

**Revisit conditions:**

- B is reconsidered only if a needed model cannot build in TensorRT 11.
- C for a CNN or ViT family is reconsidered only if a native implementation is measured faster than
  that family's TensorRT plan on an A6000, at the vector or box gates of section 7.

## 6. The design (proposal)

### 6.1 Crates and boundaries [P]

| Crate | Holds | Never holds |
|---|---|---|
| `native/gpu_frame` (general, existing) | Unchanged roles. Keeps the `ModelCalls` trait. Loses `model_server.rs` and the IPC export path at the switch (lane R7). | runtime scheduling |
| `native/gpu_runtime` (general, **new**) | The TensorRT shim loader and safe wrappers (`trt/`); the model repository reader (`repository/`: `config.pbtxt` subset, plan hashes); the batcher and runners (`sched/`); residency, the VRAM governor and the scratch arena (`residency/`); the `ModelCalls` filling `InProcess`; per-model metrics | any plan, wire or branch type of the product |
| `native/frame_engine` (product, existing) | Branches and kernels unchanged; the front gains tensor-model `ModelInfer` and repository answers (section 6.6); settings | TensorRT FFI calls (they go through `gpu_runtime`) |
| `native/gpu_runtime/shim/` (C++) | `trt_shim.cpp` and `trt_shim.h`: a C ABI over TensorRT 11's C++ interfaces, built as `libop_trt_shim.so` in the image's build stage, loaded at run time with `libloading`. The crate therefore builds and its tests run on a machine without TensorRT or a GPU, as `gpu_frame` already does. | product logic |

The dependency direction is `frame_engine` to `gpu_runtime` to `gpu_frame`. Lane R1 adds a
cargo-metadata layering test (OpenTranscribe's `tests/layering.rs` pattern): `gpu_runtime` never
depends on `frame_engine`, and no crate but `gpu_runtime` loads TensorRT symbols. When the owner
publishes the general GPU crate (plan 17 N3), `gpu_runtime` goes with `gpu_frame`.

### 6.2 The TensorRT shim [P]

- **Surface, about 15 functions, each returning a status plus a message buffer:**
  - runtime: create, destroy, set logger level;
  - engine: deserialize from bytes, destroy;
  - IO tensor count, name, mode, dtype, shape and profile shape (min, opt, max);
  - `getDeviceMemorySizeV2`;
  - context: create with `kUSER_MANAGED`, destroy, `setDeviceMemoryV2`, `setTensorAddress`,
    `setInputShape`, `setOptimizationProfileAsync`, `enqueueV3(stream)`;
  - an error recorder that reads back the last error text;
  - library version.
- **Linking.** Built against TensorRT 11.5 headers pinned by a hash. Lane R1 confirms the source: the
  TensorRT open-source repository tag that matches 11.5, or the pinned SDK tarball's `include/`. It
  records the headers' licence **[U]**. The runtime libraries come from the pinned NVIDIA wheel
  (`tensorrt-cu13-libs==11.5.0.63`, wheel name and contents **[U]**, M1 reads them), unpacked in a build
  stage as `docker/frame-engine/Dockerfile` already does for NVRTC and nvJPEG.
- **Versions.** A test asserts that the engine image's TensorRT version equals `requirements-export.txt`.
  This replaces the `Dockerfile.triton` assertion at the switch. A plan built by another TensorRT version
  is refused at load, fail closed: the model is not ready and the reason names both versions.
- **Trust.** Plans are deserialized only from the model repository mount. Each plan's sha256 must equal
  the hash `export/engine_facts.py` recorded at build, or the load is refused.

### 6.3 Frames on the GPU, end to end [P, built on E]

```text
photo bytes (gRPC Bytes, no copy)
  -> nvJPEG lane: host entropy phase, device IDCT, colour, orientation   -> DeviceFrame (frame pool)
  -> round-1 kernels (prep.cu, orient.cu, colour.cu) write model inputs into slices of a LOCAL region
       today: slices of the IPC-exported region; Triton gathers them into its batch buffer
  -> runtime batcher: gathers the slices into the model's batch buffer (device to device, one copy)
       [later, only if M0 or the wave shows the gather matters: kernels write straight into a batch slot]
  -> TensorRT enqueueV3 on the runner's stream (the same .plan as today)
  -> outputs: small tensors device to host into pinned staging (boxes 300x6, vectors of 1,024 floats)
  -> host post-processing already ported and parity-tested (settle, SCRFD NMS, DB/Clipper, CTC)
  -> round-2 kernels on the SAME DeviceFrame (crop squares, face warp, OCR line warp) -> next model calls
  -> finish pool: crop JPEGs (libjpeg-turbo), renditions (nvJPEG encode) -> response

video (phase V): demux -> NVDEC -> NV12 device surfaces -> planes_to_rgb.cu, orient.cu, prep.cu
  -> the same runtime and the same detector plan -> tracker (host, Rust) -> stills by nvJPEG encode
SAM 3 (phase S): DeviceFrame -> HWC RGB kernel -> sam3rs encode from a device buffer -> masks, polygons
```

Rules:

- **No branch code changes in phase R.** The in-process filling takes the same `InferCall` (slices,
  names, shapes, deadline) and returns the same `OutputTensor`s. The region becomes local in this mode,
  as body mode already does (`Region::local`).
- **The slice-release rule is kept exactly:** a slice returns only after its writer's stream was waited
  for and the call ended.
- Cross-stream event waits instead of host waits, CUDA graphs per batch size, and slot-direct writes are
  each a measured arm in the wave (section 7.3), never a default without a row.

### 6.4 The batcher: Triton's semantics, the subset we use [P]

Per model, from its `config.pbtxt`:

| Triton field | Runtime behaviour |
|---|---|
| `max_batch_size` | batch cap; checked against the plan's profile max at load (a smaller profile refuses the model) |
| `dynamic_batching.preferred_batch_size` | when a runner is free, dispatch the largest preferred size that is queued; else up to max (Triton docs) |
| `max_queue_delay_microseconds` | the timer starts at the oldest queued request and is **never extended**; a full or preferred batch leaves at once |
| `priority_levels`, `default_priority_level` | three classes: interactive (route calls), ingest, background (reprocess, backfill). Strict priority at dispatch, FIFO within a class. The class comes from the photo's plan route (the API already sends the route key) |
| `default_queue_policy.max_queue_size`, timeouts | bounded queue; overflow answers `RESOURCE_EXHAUSTED` (a new `CallError` variant `Overload`); a request whose deadline passed is dropped before dispatch |
| `instance_group.count` | execution contexts, each with its own stream and runner OS thread (TensorRT: one context per thread) |
| `instance_group.gpus`, `kind` | one process per card, as plan 17 §2.1; `KIND_CPU` refused (no CPU filling) |
| dynamic dims | per-request shapes; a batch forms only among equal shapes (the shape is the fairness key); `setInputShape` per dispatch |
| `model_warmup` | at load, one batch per preferred size on zero inputs, before the model reports ready |
| version directories | `<name>/<version>/model.plan`, the highest version; `MODEL_VERSION` seeds as today |
| not built (L0 confirms unused) | ensembles, BLS, sequence batcher, response cache, rate limiter |

- Runners are plain OS threads fed by bounded `crossbeam-channel` queues, the same pattern as the
  decode, launch and finish pools (plan 17 §2.1).
- Every job runs under `catch_unwind`.
- Dropping a call's future cancels it before dispatch. After dispatch, its outputs are discarded.

### 6.5 Residency, VRAM and cards [P]

- **States:** absent, loading, ready, draining, unloaded.
  - Calls hold a reference count.
  - Unload waits for the count to drain, bounded.
  - New calls to a draining model load it again.
  - This removes the Triton unload race, so the rule that promoted models are never unloaded becomes
    unnecessary. It is kept unchanged in phase R (no behaviour change), and the owner may relax it later.
- **Budget (OpenTranscribe's governor pattern):**
  - Usable bytes are the card's total (NVML), minus the memory other processes hold, minus
    `OP_FRAME_ENGINE_VRAM_RESERVE_MIB` (new).
  - The engine's own pool, region and nvJPEG bytes (plan 17 §2.3) and the runtime's weights and scratch
    are one ledger, extending `gpu_frame::budget`'s `DeviceCap`.
  - A load beyond budget is refused with `RESOURCE_EXHAUSTED` and a reason. Nothing over-commits.
  - TensorRT's own allocations go through an `IGpuAllocator` that counts. The GPU tier asserts the
    ledger against NVML's per-process figure, since the allocator "may not cover every allocation path".
- **Weights and scratch:**
  - Weights stay resident per loaded model.
  - Activation (enqueue) memory comes from a **scratch arena**: K slots, each sized to the largest
    `getDeviceMemorySizeV2()` among the resident models, with K = `OP_FRAME_ENGINE_SCRATCH_SLOTS` (new)
    from the footprint table.
  - A runner takes a slot per dispatch. K = 1 serialises models on a tiny card. On a 48 GB card K equals
    the number of runners: today's concurrency, no saving, no loss.
- **Policy stays where it is:**
  - The preload list and on-demand loading come from the footprint table.
  - The idle-unload policy (deployment §6.2: the allow-list, two clocks, the quiet check) stays in
    Python. It talks to the engine through the same KServe repository API it would use with Triton
    (section 6.6), so deployment lane 4's code carries over with a URL change.
  - The home GPU sequencer (deployment §6.4) unloads through the same API.
- **One GPU (homelab):** the engine is the only resident model process. vLLM, the segmenter service and
  the trainer share the card through the existing sequencer. The governor rereads NVML at every load.
- **Several GPUs:** one engine per card with the same model repository, as plan 17 N2's
  "one engine per card" arm. The API's router spreads photos and text queries across ready engines. The
  footprint table sets the preload list per card.

### 6.6 The engine's KServe front for tensor models and model control [P]

The front already answers `ServerLive`, `ServerReady`, `ModelReady`, `ModelMetadata` and `ModelInfer`
for `frame_engine`. Lane R5 adds:

- `ModelInfer` for tensor models in the runtime's repository whose inputs are not pictures. These are
  the text towers, plus any raw-tensor caller L0 keeps. The binary tensor layout is the same as Triton's.
- `RepositoryIndex`, `RepositoryModelLoad`, `RepositoryModelUnload`, `ModelConfig`, and a subset of
  `ModelStatistics` (inference count, execution count, last inference, queue and compute durations).
  This is what `tritonclient` calls for readiness, loading, idle unload and the model status UI.
- Every other KServe call keeps answering `UNIMPLEMENTED`.

This is the standard KServe v2 protocol the engine already serves, not a compatibility layer. Python
keeps `tritonclient` as its KServe client library. Callers change only the address. The contract
generator (`scripts/codegen/export_api_contracts.py`, `contracts/json/frame_engine_v1.json`) gains the
new calls and their statuses.

### 6.7 Model repository and export [P]

- **Kept:**
  - `models/<name>/config.pbtxt` stays the serving configuration. The engine reads the subset of section
    6.4 through `prost-reflect` text format, against the vendored `model_config.proto` that
    `native/gpu_frame/proto/` already carries. A field that is set and outside the subset refuses the
    model (fail closed). A golden test parses every tracked `models/*/config.pbtxt`.
  - Export writers, `trt_engine_batch.tsv`, the GPU profiles and installed repositories stay unchanged.
- **Changed at the switch (lane R7):**
  - The export worker's load step targets the engine's `RepositoryModelLoad`, the same call to another
    address.
  - `export/engine_facts.py` reads the engine's per-model device bytes (`op_frame_engine_model_device_bytes`,
    new) instead of Triton's `nv_gpu_memory_used_bytes`.
  - The TensorRT version assertion moves from `Dockerfile.triton` to the engine image.
- **Not in this plan:**
  - Building plans inside the engine image at first boot from the published ONNX (deployment question 3)
    is a separate decision after R7, made on measured image sizes.
  - Version-compatible or `kAMPERE_PLUS` plans (deployment question 4) follow that plan's lane 13
    measurement; the shim loads either kind.

### 6.8 Faults [P; rule change, question 2]

- In process, decode, our kernels and TensorRT share one CUDA context. **A sticky error now takes the
  models down with the decode.** TensorRT's guidance is to terminate and restart the process.
- The engine already treats the lost-context codes (plan 17 §1.3) by refusing work with `UNAVAILABLE`,
  turning readiness false and exiting non-zero. The new cost is the restart: the preload set's plans
  must deserialize and warm up again.
- The bar is RT6 (section 7.3). The API's retries and the jobs' `model_wait` cover the window.
- A non-sticky TensorRT failure (`enqueueV3` returns false, or the error recorder reports) fails that
  call's photos with `model_error`, as today.

### 6.9 Metrics [P]

- Per model: `op_frame_engine_model_inference_count`, `_exec_count` (mean batch visible),
  `_queue_seconds`, `_compute_seconds`, `_device_bytes`, `_loads_total` and `_unloads_total` by cause
  (all new).
- Engine-wide: `op_frame_engine_scratch_slots_busy` and the governor's ledger.
- At the switch, the Grafana dashboards, `monitoring/prometheus.yml` and the bench readers move off
  Triton's `nv_inference_*` names. Triton's names are not imitated.

### 6.10 Settings [P]

- **New:**
  - `OP_FRAME_ENGINE_MODEL_RUNTIME` (`triton` or `in_process`). It exists only during the gating period
    and is retired at R7, as the plan 17 rule for two fillings requires.
  - `OP_FRAME_ENGINE_MODEL_DIR` (the repository mount).
  - `OP_FRAME_ENGINE_VRAM_RESERVE_MIB`.
  - `OP_FRAME_ENGINE_SCRATCH_SLOTS`.
- **Retired at R7** (into `src/config/retired_env.py` with "removed:" messages, and refused by the engine
  through `native/op_config/src/retired.rs`):
  - `OP_FRAME_ENGINE_TRITON_URL`, `OP_FRAME_ENGINE_TRITON_CHANNELS`,
    `OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS`, `OP_FRAME_ENGINE_TRITON_DEVICE_ID`,
    `OP_FRAME_ENGINE_TRANSPORT`;
  - the Triton names of the footprint table (`OP_TRITON_PRELOAD`, `OP_TRITON_ON_DEMAND`,
    `OP_TRITON_IDLE_UNLOAD_S`) become `OP_MODEL_PRELOAD`, `OP_MODEL_ON_DEMAND` and
    `OP_MODEL_IDLE_UNLOAD_S` (new);
  - `OP_TRITON_URL`, `OP_TRITON_HTTP_URL`, `OP_TRITON_MODEL_REPO` and `OP_TRITON_IMAGE` per the L0
    inventory.
- `OP_LOAD_PROFILE` keeps its meaning.

### 6.11 Images [P]

- `docker/frame-engine/Dockerfile` gains the TensorRT runtime libraries from the pinned wheel (full or
  lean, as M1 decides), the shim build, and `CUDA_CACHE_PATH`. In phase S it gains cuBLAS 13 for sam3rs.
- The size is measured, and bar RT7 compares it with today's engine plus Triton images.
- At R7 the Triton image, its release rows (`scripts/release/image_budgets.tsv`,
  `scripts/lib/image_keys.sh`, `images.lock`, the security-scan matrix) and its Trivy allow-list
  entries go.

### 6.12 Video (phase V) [P]

The photo runtime comes first, so phase V needs only these new parts:

1. **Demux and NVDEC:**
   - `native/gpu_frame/src/nvdec/`: symbols of `libnvcuvid` resolved at run time, a `Drop` per handle,
     per-slot decoder sessions, NV12 surfaces in the frame pool.
   - Demux: `mp4-atom` (already in the workspace for `op_media` tracks) for MP4 and MOV, with Annex-B
     conversion. WebM and Ogg cover the codecs RV5 accepts (H.264, HEVC 8 and 10 bit, AV1, VP8).
   - Whatever V0 cannot demux natively is refused with today's closed codes. The Video Codec SDK header
     licence is **[U]**, recorded in V0.
2. **Slots:** K slots, `fresh_slots`, `solo` and the seek-based resume of RV5, behind the unchanged
   `op.video_engine.v1` contract (`native/video_engine/proto/video_engine_v1.proto`, served by tonic). The
   API's video client does not change.
3. **Per-source rotation and mixed sizes:** our `orient.cu` and `prep.cu` per frame.
4. **Tracker:** NvDCF exists only inside DeepStream. V0 compares open trackers (SORT family, ByteTrack,
   OC-SORT, optionally ReID through the runtime) against RV6's purity-first bars. If none passes, **video
   stays on DeepStream** (question 5).
5. **Stills:** `gpu_frame`'s nvJPEG encoder on the device frame, at RV5's cadence.

The native video engine shares the resident detector with photos, which is one model in memory instead
of two. Its numbers can be published, which DeepStream's licence forbids.

### 6.13 SAM 3 (phase S) [P]

[sam3rs_plan.md](sam3rs_plan.md) runs first, as written: the spike, Gate 1, the `native/op_segment`
library and the `op-segmenter` service, Gate 2. Phase S is that plan's "option (b)". Its start
conditions are kept: (a2) shipped, an upstream device-buffer input, cudarc features resolved, and
framing still a large share. Phase S also needs **this plan's R7 done**, so that the engine owns its
VRAM ledger.

`native/op_segment` is reused unchanged. The engine adds a branch that converts the device frame to HWC
RGB on the GPU. The `op-segmenter` service and its image are deleted only after phase S passes the sam3rs
plan's Gate 2 bars inside the engine.

### 6.14 What is out of scope [P]

- Pose (question 6).
- A CPU tier (deployment question 1 was answered "no CPU mode now"). The runtime's executor trait leaves
  room for a CPU filling later, but none is built.
- Training and the bake-off evaluator's PyTorch path.
- vLLM.
- New precisions (INT8 failed its gates, and FP8 and FP4 do not exist on Ampere).

## 7. Gates

### 7.1 Data and running rules

- **Public sets:**
  - the COCO 2,000 pin (`scripts/datasets/manifests/coco_bench_2000.json`, and the engine's 1,702-photo
    list);
  - the Commons high-resolution 500 (`commons_hires_500.json`);
  - COCO-Text 400 (OCR);
  - LFW, CALFW, CPLFW and WIDER FACE (faces, as plan 17 N1b);
  - the retrieval baseline (`docs/benchmarks/retrieval_baseline`);
  - the plate plan's public evaluation set;
  - video set V (`scripts/datasets/manifests/video_set_v.json`).
- **Set P** (2,000 photos of about 20 MP) is part of every speed row. Its numbers may be published, and
  its source may not.
- **Timing:**
  - Timing runs take exclusive holds on GPU 0 or GPU 2, whichever is less loaded, measured and recorded.
  - Holds go through the host lock wrapper (`oplock.sh`), about 10 minutes each.
  - Arms run ABAB-interleaved.
  - The load average is recorded at start and end, against a stated ceiling.
  - Compose runs use `docker compose -p native-runtime-<row>` only.
  - GPU 1 (12 GB) is used only with the OpenTranscribe session's all-clear by relay, for short fit
    checks (question 7).
- **Bars** are committed before any timing run. A starting value may be loosened only to a measured noise
  floor (the triton-against-triton spread in the same hold), with the reason recorded. It is never
  changed after seeing speed.
- **Evidence clause of plan 17 §5:** set, hardware, versions (commit, image digests, the sha256 of every
  plan), exact command, the remaining bound, raw files under `artifacts_local/native_runtime/<phase>/`,
  and summaries in section 13 and `docs/benchmarks/native_runtime/`.

### 7.2 Parity per family (filling against filling: same plans, same engine, only `OP_FRAME_ENGINE_MODEL_RUNTIME` differs)

| Family | Outputs | At 1 photo in flight | At 32 in flight | Ground truth (must not drop) |
|---|---|---|---|---|
| Detection, promoted models, plate detector | `det_boxes`, `det_scores`, `det_classes` | identical | share of photos with identical detections not below triton-against-triton | COCO mAP within 0.1 point |
| Embeddings | `whole_embedding`, `crop_embeddings` | bit-identical | minimum cosine and bit-identical share not below triton-against-triton across batch compositions (plan 17 §1.2 rule) | retrieval baseline recall@10 unchanged |
| Faces | `face_*` | identical | as above | LFW, CALFW, CPLFW, WIDER FACE AP not below by more than the two-run difference |
| OCR | `ocr_*` | identical | identical counts; texts identical share not below the floor | COCO-Text strict F1 not below by more than the two-run difference |
| Text towers | vectors | bit-identical at batch 1 | cosine floor | same top-50 on the retrieval baseline queries |
| Plate reader | indices, scores | identical | identical | plate plan evaluation unchanged |
| Statuses, routes, sizes, crop pixels | as plan 17 §1.2 | identical | identical | none |

A bit row that fails for a named reason (for example, a batch composition the two batchers form
differently) is judged by its ground-truth row within the spread. An unexplained difference is a defect.

### 7.3 Speed, memory and operations (the adoption bars) [P starting values]

| Id | Measure | Bar |
|---|---|---|
| RT1 | photos/s, plans F, C and full, COCO and set P, best of 32, 64 and 128 in flight | in process not below Triton by more than the spread |
| RT2 | engine host CPU per photo (cgroup) | not above Triton's engine plus the Triton process's CPU per photo |
| RT3 | device memory | (a) the standard model set: peak of the engine alone not above (engine plus Triton) minus 15 %; (b) the `tiny` set all resident on a card held to 3.2 GiB free: measured and reported; the footprint table's staged default changes only on a pass (deployment §6.3 rule) |
| RT4 | interactive latency: one `/detect` photo, idle and while ingest runs at 32 in flight | p99 under load at least 30 % lower than Triton's; idle p50 not worse |
| RT5 | cold start to ready with the preload set | not above today's Triton ready plus engine ready |
| RT6 | faults | 50 kills at 32 in flight with no lost job; an injected sticky error exits 1 and the engine is ready again within 30 s on the standard preload set; unload of an idle model under load with zero failed calls |
| RT7 | images | the engine image with the runtime is smaller than today's engine plus Triton images |
| RT8 | CUDA graphs, event waits, slot-direct writes | each adopted only on at least 3 % photos/s or 10 % host CPU, with parity unchanged |

**Adoption (Gate R-adopt):** every parity row, plus RT1, RT2, RT5, RT6 and RT7, plus **at least one of
RT3(a) or RT4**. RT3(b) is reported either way. On a failure the answer is "not now":

- `gpu_runtime` and the `in_process` filling are deleted;
- Triton stays;
- the result is recorded in section 13;
- the sam3rs service is unaffected.

### 7.4 Gate R0 (after phase 0; decides whether phase R starts)

M1 must show all of these:

- outputs bit-identical to Triton at equal batch composition for the four spike plans;
- GPU time per batch within 3 % of Triton's `compute_infer`;
- the shim building in the engine's build stage from pinned headers and wheel libraries;
- the four plans resident with a shared scratch arena using at least 25 % less device memory than Triton
  empty plus the same four models in the same hold. If memory misses, phase R starts only when M0 shows a
  latency gap worth RT4.

## 8. Migration order and deletion schedule [P]

| Step | What | Deleted at this step |
|---|---|---|
| 0 | current regular work finished and green | none |
| 1 | sam3rs plan: lane 0 spike, Gate 1, lanes 2 to 5a, Gate 2, lane 5b | the Python segmenter (sam3rs lane 5b) |
| 2 | phase 0 here: L0 inventory, M0 attribution, M1 spike; Gate R0 | none (scratch only) |
| 3 | phase R: R1 to R5, the gating wave RW (families in the order detection, embeddings, faces, plate reader, OCR, text towers, promoted models), Gate R-adopt | none |
| 4 | R7, the photo switch | Triton entirely: `Dockerfile.triton`, the `triton-server` service, `gpu_frame/src/model_server.rs` and `model_server/registration.rs`, the IPC export of `region.rs` (if L0 finds no other user), `OP_FRAME_ENGINE_MODEL_RUNTIME`, Triton-only Python per the L0 table, Triton metrics in dashboards. **Only after every family Triton serves has passed** (question 8) |
| 5 | phase V: V0 spike, Gate V0, V1, V2, wave VW, Gate V-adopt, V3 | DeepStream: `native/video_engine/` (C++), `docker/video-engine/`, the DeepStream image, its licence notes |
| 6 | phase S (sam3rs option b), under the sam3rs plan's start conditions | the `op-segmenter` service and image, after its gate inside the engine |

The families pass in one wave because they share one runtime and the same plans. The order above is the
order the wave runs and reads their rows, cheapest first, so a defect in the runtime shows on the simplest
family.

## 9. Lanes, in order

Standards for every lane:

- **Docs and libraries first:** the brief names the official pages read for the pinned versions
  (TensorRT 11.5 C++ API and "How TensorRT Works", cudarc 0.19.10, tonic 0.14.9, prost-reflect 0.16.5,
  the Triton batcher pages, the NVDEC programming guide).
- **Rust gates of plan 17 §3.1:** `cargo fmt`, clippy `-D warnings` with the workspace lints, `cargo doc`
  with warnings denied, `cargo test --workspace --locked`, `cargo deny` (crates.io only).
- **`unsafe`** only in the shim loader (`gpu_runtime/src/trt/ffi.rs`) and `nvdec/ffi.rs`, each block with
  a SAFETY note. Exact pins in `native/Cargo.toml`. The lock lands in the same commit.
- **Light checks only in lanes.** Red-then-green unit tests are seen failing first. GPU, compose and
  timing runs belong to the coordinator's waves; lanes list them as owed.
- **Docker rules:** multi-stage, slim, non-root, bases pinned by digest, Trivy before any push. Licences
  go in `ATTRIBUTION.md`.
- One commit per concern, hooks on.

| Lane | Model, effort | Depends on | Adds or changes (files) | Tests (light) |
|---|---|---|---|---|
| **L0** inventory | Sonnet, low | none | Fills section 13.1: every Triton caller (`rg -l -i "triton" src scripts docker native export tests docs-site monitoring`), classified as picture via engine, tensor model, model control, metrics, test fake or docs; every model's real callers (is the FP32 face pair still called?); Triton features used (confirms the "not built" row of 6.4) | none (doc lane) |
| **M0** attribution (coordinator GPU hold) | Sonnet, high | L0 | Scratch harness under `.claude/tmp/native-runtime-m0/`. Per row: Triton `ModelStatistics` before and after (queue, `compute_input`, `compute_infer`, `compute_output`, executions and inferences per model), NVML busy and per-process memory, engine stage metrics. Plans F, C and full; route latency idle and under load; COCO, Commons and set P; 32 and 64 in flight. Per-model memory alone per GPU profile (the `engine_facts` method) | output `docs/benchmarks/native_runtime/m0_<date>.json`, section 13.2 |
| **M1** TensorRT-from-Rust spike | Sonnet, high | L0 | Scratch workspace `.claude/tmp/trt-spike/` (cudarc =0.19.10, a C shim compiled with `cc`), the four installed plans (`yolov11_small_trt_end2end`, `pe_crop_encoder`, `scrfd_10g_bnkps_uint8`, `paddleocr_rec_trt_uint8`), captured input tensors of 50 COCO photos (the engine's capture models, plan 17 N0). Measures: bit-equality against Triton at batch 1, 8 and 32 with identical stacked batches; GPU ms per batch (events) against `compute_infer`; host CPU per call; deserialize plus context time; memory with `kSTATIC` against a shared `kUSER_MANAGED` arena; CUDA graph arm; lean against full runtime (one version-compatible rebuild, its speed penalty); weight streaming arm on PE; the wheel's contents and unpacked size; whether any plan needs `libnvinfer_plugin` | section 13.3; the scratch folder deleted after the numbers are copied |
| Gate R0 | coordinator, then owner | M0, M1 | verdict in section 13 | none |
| **R1** runtime crate and shim | Sonnet, high | R0 go | `native/gpu_runtime/{Cargo.toml, build.rs, shim/trt_shim.{h,cpp}, src/lib.rs, src/trt/{ffi,runtime,engine,context,tensor,error}.rs, src/repository/{mod,config,plan_hash}.rs}`; `native/Cargo.toml` (member, exact pins: `prost-reflect`, `cc`); `native/deny.toml` if needed; the layering test `native/gpu_runtime/tests/layering.rs` | `config.pbtxt` subset goldens for every `models/*/config.pbtxt`; refusal of set-but-unsupported fields; dtype and shape mapping; profile choice; hash refusal; all against a stub FFI |
| **R2** batcher | Sonnet, high | R1 | `native/gpu_runtime/src/sched/{mod,queue,batcher,runner,priority,gather}.rs`; `CallError::Overload` in `native/gpu_frame/src/model_calls.rs` | fake clock and fake executor: preferred sizes, timer never extended, priority order, bounded queue answers `Overload`, expired requests dropped, equal-shape batches, cancellation, panic isolation |
| **R3** residency and VRAM governor | Sonnet, high | R1 | `native/gpu_runtime/src/residency/{mod,governor,scratch,allocator}.rs`; `native/gpu_frame/src/budget.rs` (one ledger) | load and unload state machine; drain before unload; refusal beyond budget; scratch slot sizing; NVML read injected |
| **R4** the in-process filling and engine wiring | Sonnet, high | R2, R3 | `native/gpu_runtime/src/filling.rs` (`InProcess: ModelCalls`); `native/frame_engine/src/{main,settings,health,metrics}.rs` (`OP_FRAME_ENGINE_MODEL_RUNTIME`, model dir, reserve, scratch slots; readiness = preload set ready; metrics of 6.9); `docker/frame-engine/Dockerfile` and `cuda-pins.txt` (TensorRT runtime libraries, shim build); `env.template`; the TensorRT version-equality test (`tests/test_dockerfile_hygiene.py` or a new `tests/native/test_trt_version_pin.py`) | stub-runtime engine tests (`native/frame_engine/src/stub*.rs` pattern): the same answers in both fillings; settings refusals |
| **R5** front: tensor models and repository API | Sonnet, high | R4 | `native/frame_engine/src/front/` (tensor `ModelInfer`, repository index, load and unload, `ModelConfig`, statistics subset); `scripts/codegen/export_api_contracts.py` and `contracts/json/frame_engine_v1.json`; `tests/native/` contract test with `tritonclient` against the stub engine | contract test red then green; `make contracts-check` |
| **RW** gating wave (coordinator) | coordinator | R1 to R5 merged | Parity rows of 7.2 and bars of 7.3 under the rules of 7.1; fault rows; RT3(b) on a card held to 3.2 GiB free (the deployment plan's footprint harness); GPU 1 fit check with the relay's all-clear | Gate R-adopt in section 13 |
| **R7a** switch: engine, compose, installer, release | Sonnet, medium | Gate R-adopt; deployment lanes 4, 6 and 8 merged | `docker-compose.yml` and `docker-compose.dev.yml` (no `triton-server`; the engine mounts the model repository; health), `docker-compose.ingest-focus.yml` and the other overlays, `setup-openprocessor.sh`, `openprocessor`, `scripts/lib/{cli_gpu,config,gpu,image_keys,footprint}.sh`, `scripts/release/*` (budgets, build and publish, acceptance, Trivy allow-list), `images.lock`, `.github/workflows/security-scan.yml`; delete `Dockerfile.triton`, `gpu_frame/src/model_server.rs` and `model_server/`, the region IPC export, the retired settings (6.10) in `src/config/retired_env.py`, `scripts/lib/retired_env.sh` and `contracts/json/retired_env.json` | compose, installer and release tests updated; guard test `tests/test_no_triton.py` (`git grep` finds no Triton server path outside `CHANGELOG.md` and `docs/design/`) |
| **R7b** switch: Python callers | Sonnet, medium | R7a | per the L0 table: model control and readiness to the engine address; `export/engine_facts.py`; the export worker's load; bake-off backend and trainer incumbent comparison to the engine; monitoring dashboards; bench readers; test fakes (`docker/test/fake_triton.py` goes; the engine stub serves) | offline suite targets named by L0 |
| **R7c** docs | Haiku (mechanical), Sonnet (architecture pages) | R7a | `CLAUDE.md`, `docs/ARCHITECTURE.md`, `INSTALLATION.md`, `docs/PERFORMANCE.md` (numbers from section 13), docs-site engine, sizing and model pages, `ATTRIBUTION.md` (TensorRT runtime, the shim), `CHANGELOG.md` | docs checker |
| **V0** video spike | Sonnet, high | R7 merged; RV6 decided | Scratch: NVDEC through `libnvcuvid` on set V's codecs into device NV12; demux coverage (`mp4-atom`, WebM, Ogg); detection agreement with DeepStream on sampled frames; tracker candidates scored on RV6's bars; VRAM per slot | section 13.4; Gate V0 |
| **V1** video sources in the engine | Sonnet, high | Gate V0 | `native/gpu_frame/src/nvdec/{mod,ffi,session}.rs`; `native/frame_engine/src/video/{slots,demux,sampling,stills,service}.rs` serving `op.video_engine.v1`; compose service `video-engine-*` points at the engine image | slot admission, seek-resume, refusal codes, rotation; all with a stub decoder |
| **V2** tracker | Sonnet, high | V0 | `native/frame_engine/src/video/track/` (the V0 choice, ported with a published reference implementation's tests) | replay tests in the pattern of `native/video_engine/tests/core_replay.hpp`, ported |
| **VW** video wave (coordinator) | coordinator | V1, V2 | set V: detection agreement F1 at least 0.97 against DeepStream on sampled frames (the comparison stays private by DeepStream's licence); RV6 purity and appearance bars; VRAM; video hours per wall hour, **published for the native engine only** | Gate V-adopt |
| **V3** video switch | Sonnet, medium | Gate V-adopt | delete `native/video_engine/`, `docker/video-engine/`, DeepStream notes in `ATTRIBUTION.md` and `docs/research/video_engine.md` (keep it as a dated record), `OP_VIDEO_DETECTOR_PRECISION` if unused; compose and installer | guard test |
| **S1** SAM 3 in the engine | Sonnet, high | sam3rs plan done; its "later" conditions; R7 | per [sam3rs_plan.md](sam3rs_plan.md) "Later, separate plan: option (b)" | per that plan |
| **X1** (optional, owner's yes only) native PE encoder research | Sonnet, high | R7 | a sam3rs-style PE-Core encoder against the TensorRT plan on an A6000 | research note in `docs/research/` |

## 10. Risks and unknowns

| Risk | Likelihood | What we do |
|---|---|---|
| The runtime is no faster on a big card | high (section 2.6) | The bars do not ask for speed on the A6000 (question 1). Memory or latency must show, or the answer is "not now". |
| The memory gain is smaller than hoped (TensorRT's own allocations outside the arena, weights dominate) | medium | M1 measures it before any product code (R0). RT3 and NVML assertions. |
| Loss of process isolation: one sticky error restarts decode and models together | low frequency, high cost | RT6 restart bar; the API's retries and `model_wait`; question 2 |
| C++ ABI and version pin of TensorRT | medium | about 15 calls; pinned headers and libraries; the version-equality test; load refused on mismatch |
| The two batchers form different batches, so vectors move inside the floor | certain, small | plan 17 §1.2's floor rule (triton against triton across compositions) |
| A Triton feature in use is missed | medium | L0 inventory before R1; the front answers `UNIMPLEMENTED` for the rest, so a missed caller fails loudly in the wave |
| Licence: TensorRT runtime inside the AGPL process and image | open | question 3 (an AGPL section 7 permission, the same question already open for DeepStream and for nvJPEG and NVRTC in the engine). The TensorRT licence's redistribution and benchmark terms **[U]**, read in lane R1. |
| cudarc pre-1.0; sam3rs young, one author | medium | exact pins; the trait seams; sam3rs behind its own plan's gates |
| Video: demux corner cases, NVDEC FFI, no open tracker meets RV6's bars | medium-high | V0 spike first; DeepStream stays if Gate V0 fails (question 5) |
| Shared host load makes timings noisy | high | exclusive holds, ABAB, load ceilings, spread-based bars |
| Over-reading OpenTranscribe's speedups | medium | section 3.1: its gain came from device preprocessing, which we already have; its runtime alone lost |

## 11. No write-then-rewrite: overlaps with current work

| Current or planned work | Effect of this plan | Decision |
|---|---|---|
| Deployment lane 4 (Triton idle unload), lane 2 footprint table | The engine answers the same KServe repository API, so the tick carries over with an address change; the `OP_TRITON_*` names are renamed at R7 | proceed as planned (question 8) |
| Deployment question 3 (publish ONNX; first boot builds plans in the export image) | Unchanged by phase R. Moving the build into the engine image is a separate later decision | proceed as planned |
| sam3rs lane 2 (`native/op_segment` plus `op-segmenter`) | `op_segment` is reused by phase S; the `op-segmenter` binary is replaced later, a trade the sam3rs plan already accepted | proceed as planned |
| Plate plan lanes (engine cut plus reader calls) | engine-internal; the runtime switch does not touch them | proceed |
| Video engine (C++, chapter 14) | replaced in phase V | **flag:** keep new C++ video features minimal until Gate V0; put contract changes in the proto, which phase V keeps |
| Plan 17 decision 4.1 and fault rule §1.3 | reopened and changed by this plan | questions 1 and 2 |

## 12. Owner questions (batched; recommended answers first)

1. **The adoption bar.** Plan 17 said an in-process runtime must be *faster*. On one A6000 the card is
   already the bound, so the same plans cannot be much faster. Accept "not slower, plus measurably less
   GPU memory or lower interactive latency, smaller images and a passing fault test" as the bar?
   *Recommended: yes. Small cards are part of the user's job, and the gates still stop the work if
   nothing measurable is gained.*
2. **The fault rule.** In one process, a rare sticky CUDA fault restarts decode and models together.
   Today the models survive a decode fault. Accept this, with a bar: ready again within 30 s and no lost
   job? *Recommended: yes, with the RT6 rows as the proof.*
3. **Licence.** Add one AGPL section 7 additional permission for NVIDIA's CUDA libraries, TensorRT and
   the Video Codec SDK runtime loaded in process? The same question is already open for DeepStream, and
   it applies to nvJPEG and NVRTC in today's engine. *Recommended: yes, one permission text covering all
   of them.*
4. **Runtime approach.** TensorRT plans in process for every TensorRT family; hand-written kernels only
   for SAM 3 (sam3rs); no ONNX Runtime, candle or burn. And the optional X1 research (our own native PE
   encoder against TensorRT)? *Recommended: yes to the approach; no to X1 for now (our PE engine pass
   found no faster TensorRT setting, and native wins on record are against PyTorch).*
5. **Video.** Replace DeepStream with a native path in the engine after the photo switch, with an open
   tracker held to RV6's bars, and publish its numbers. If no open tracker meets the bars, video stays on
   DeepStream? *Recommended: yes, and start only after RV6 is decided.*
6. **Pose.** Is a pose model wanted? *Recommended: not part of this migration; a feature with its own plan
   if you want it. The runtime will load it like any detector.*
7. **The 12 GB card (GPU 1)** for short fit checks, only with the OpenTranscribe session's all-clear by
   relay. *Recommended: yes.*
8. **Deletion timing.** Delete Triton at the photo switch, once every family it serves has passed, and
   DeepStream at the video switch, rather than both at the very end? And keep deployment lane 4 (Triton
   idle unload) as planned, since it carries over? *Recommended: yes to both. They serve disjoint
   families, and keeping Triton for months after its families pass means two runtimes in parallel.*
9. **Sibling numbers.** May the OpenTranscribe v0.8.0 numbers in section 3.1 stay in this file when it is
   pushed? *Recommended: yes if v0.8.0 is public by then; otherwise the coordinator replaces them with
   "owner-held measurement (private)" before the push.*
10. **GPU windows.** About 2 hours of exclusive time on GPU 0 or GPU 2 for M0 and M1, after the current
    work is green. *Recommended: yes, arranged with the peer session that holds the card.*

## 13. Results record (filled in by the lanes and gates)

### 13.1 L0 inventory

Empty until L0 runs.

### 13.2 M0 attribution

Empty until M0 runs.

### 13.3 M1 spike and Gate R0

Empty until M1 runs.

### 13.4 Phase V

Empty until V0 runs.

When this plan's work is done, its lasting numbers move to `docs/PERFORMANCE.md` and its decisions to
`docs/design/v070_rebuild/reference/decision_register.md`, and this file is deleted, as the lifecycle in
[README.md](README.md) requires.

## 14. Sources

- **Ours:**
  - [17_native_engine_plan.md](v070_rebuild/17_native_engine_plan.md) (§0.1, §0a, §1.2, §1.3, §1.5,
    §2, §4.1)
  - [sam3rs_plan.md](sam3rs_plan.md)
  - [deployment_profiles_plan.md](deployment_profiles_plan.md) (§1.2, §1.4, §1.5, §6.2 to §6.4,
    §10.4, §14)
  - the plate-reading plan in `docs/design/`
  - [the serving trade study](../research/v060_serving_backend_trade_study.md) (§0, §3.7, §5, §9,
    §10)
  - [video_engine.md](../research/video_engine.md)
  - [video_trackers.md](../research/video_trackers.md)
  - [PERFORMANCE.md](../PERFORMANCE.md) (#213, #227, the 0.7.0 stage profile)
  - [VISION_AND_GOALS.md](../VISION_AND_GOALS.md)
  - [model_calls.rs](../../native/gpu_frame/src/model_calls.rs), `native/gpu_frame/src/model_server.rs`
  - `native/frame_engine/src/branches/`, `models/*/config.pbtxt`, `requirements-export.txt`,
    `Dockerfile.triton`
  - [the engine image](../../docker/frame-engine/Dockerfile)
  - N2 rows (untracked): `artifacts_local/native_engine/n2/NOTES.md`
- **OpenTranscribe v0.8.0** (sibling, in progress): the engine design document, the v0.8.0 tracker,
  commits `91fbcc24f` and `aad0cef67`, the `engine/` workspace. Read locally on 2026-12-06; publication
  per question 9.
- **avencera:**
  - <https://github.com/avencera/speakrs> (README benchmarks, commit `f359ab1`)
  - <https://github.com/avencera/sam3rs>
  - <https://github.com/avencera?tab=repositories>
  - <https://github.com/NVlabs/cuda-oxide>
- **TensorRT:**
  - <https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html>
  - <https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html>
  - <https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html>
  - <https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/installing-tensorrt/installing.html>
  - <https://github.com/roboflow/rf-detr/pull/1580>
  - <https://crates.io/crates/tensorrt-rs>
  - <https://github.com/kornia/tensorrt-rs>
- **ONNX Runtime:** <https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html>,
  <https://docs.rs/ort/latest/ort/>
- **candle and burn:** <https://github.com/huggingface/candle>, <https://github.com/tracel-ai/burn>
- **cudarc:** <https://docs.rs/cudarc/0.19.10>
- **prost-reflect:** <https://docs.rs/prost-reflect/latest/prost_reflect/struct.DynamicMessage.html>
- **NVDEC crates:** <https://github.com/shiguredo/nvcodec-rs>,
  <https://docs.rs/singe-nvdec-sys/latest/singe_nvdec_sys/>,
  <https://lib.rs/crates/nvidia-video-codec-sdk>
- **NVIDIA image libraries:**
  - <https://docs.nvidia.com/cuda/nvimagecodec/release_notes_v0.8.0.html>
  - <https://docs.nvidia.com/cuda/npp/index.html>
  - <https://github.com/CVCUDA/CV-CUDA>
- **Triton:**
  - <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html>
  - <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html>
  - <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_management.html>

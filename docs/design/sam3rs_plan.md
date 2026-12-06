# SAM 3 in Rust (sam3rs) for the segmenter: evaluation and integration plan

Status: **open, plan only.** Written 2026-12-05 at the owner's request. Nothing here is built.
Implementation starts only after the current work is complete and green. A fresh agent with no
memory should be able to run every lane below from this file alone. Paths are relative to the repo
root. Line numbers drift, so find code by symbol.

Upstream state read for this plan: `avencera/sam3rs` at commit `0ff21ce21` (release v0.4.0,
2026-11-05), cloned and read without building or running anything.

## 0. Answer in short

| Owner question | Answer |
|---|---|
| Is it feasible for our backend? | **Yes, as a replacement for the Python segmenter service.** sam3rs runs the same model from the same Meta weights, on Ampere and newer GPUs (our A6000s qualify), with no PyTorch. It uses the same CUDA driver API crate and pin as our native engine (`cudarc` 0.19.10) and CUDA 13 libraries, the line our images already use. Its licence is Apache-2.0, which is compatible with our AGPL-3.0. |
| Is it fairly straightforward? | **The service swap is: about four routes and one model wrapper.** Putting it inside the frame engine (decode once, frames stay on the GPU) is not straightforward yet. sam3rs takes host RGB bytes only, so it needs an upstream API addition. |
| Will it speed up processing? | **Probably, mostly in open-vocabulary passes.** Upstream measured 1.28x on image encode and 3.0x on a text prompt against PyTorch BF16, on one RTX 5090. Encode once and answer many prompts (sam3rs's natural API) turns an 8-target open-vocabulary pass from 8 encodes into 1. Upstream never measured our cards (Ampere, sm_86). Our older measurements say service overhead (HTTP, base64, Python) is larger than model time. So the end-to-end gain must be measured before anyone claims it. |
| Will it save GPU memory? | **Likely, but unmeasured on CUDA for images.** Upstream measured video tracking at 3.4-3.7 GB against 5.6-6.0 GB for PyTorch, and Apple image use at 4.7 GB against 7.3 GB. It gives no CUDA peak for image use. Our segmenter has no recorded peak either. The image would shrink from 8.39 GB to roughly 1 GB (no torch). |
| Recommendation | **Spike first, then adopt as option (a2): a small Rust segmenter service built on the sam3rs crate, behind the current HTTP contract plus one new multi-prompt route.** Embedding it in the frame engine (option b) gets its own plan later, once upstream has a device-buffer input. Serving SAM 3 on Triton (option c): not now. |

## 1. The user's job this serves

OpenProcessor plus Cropwright is a self-hosted photo library and a computer-vision workspace. A
detector or segmenter proposes regions, the user labels their own classes by cluster, then trains and
promotes a model. The segmenter (Meta's SAM 3, text-prompted) does two things here:

1. **Open-vocabulary discovery:** it finds objects the detector has no class for. A project's active
   open-vocabulary set lists up to 32 prompts ("traffic cone", "wheel"), and every hit becomes a
   normal item.
2. **Region proposals inside crops:** it rescues regions the detector missed, the segmenter leg of the
   region cascade.

A faster, lighter segmenter means more prompts per photo, bigger libraries processed per hour, and
the segmenter fitting next to Triton on one home GPU.

## 2. What sam3rs is (findings, read from the repo)

### 2.1 Identity and maturity

- Author Praveen Perera (GitHub `avencera`). The repo was created 2026-10-30. Five releases came
  out between 2026-11-03 and 2026-11-05 (v0.1.0 to v0.4.0, `CHANGELOG.md`). The last commit on
  `master` is 2026-11-05. One open draft PR (#24, shared CUDA/Metal API) and a pushed branch dated
  2026-11-20. 12 stars, 0 forks, 0 open issues, 49 commits, one author (GitHub API, read
  2026-12-05).
- About 14,500 lines of Rust host code in `src/`: about 6,700 for the CUDA backend (tests
  included), about 1,700 shared, the rest the Metal backend. Plus about 5,500 lines of device
  kernels (`crates/sam3rs-kernels`).
- Published on crates.io (`cargo add sam3rs`) and PyPI (`sam3rs`, with a `cuda` extra that brings
  the cuBLAS wheel). There is also a prebuilt CLI.
- CI (`.github/workflows/ci.yml`): `cargo deny`, clippy with `-D warnings`, rustfmt, unit and doc
  tests on Ubuntu and Windows, and a check that the shipped PTX matches the kernel sources. **CI has
  no GPU.** The parity and stage tests need a GPU plus the 3.4 GB weights and "run locally"
  (ci.yml comment). Every published GPU number comes from one RTX 5090 (driver 595.99, CUDA 13.2)
  and one M4 Pro (`docs/benchmarks.md`).

### 2.2 How it is built

- `Cargo.toml`: edition 2024, `rust-version = "1.96"` (ours is 1.100, `native/rust-toolchain.toml`).
  Licence `Apache-2.0`.
- CUDA backend: `cudarc = 0.19.10` with features `driver`, `cublas`, `cublaslt`,
  `dynamic-loading`, `cuda-13000`, plus `libloading` to open cuBLAS by soname. **No ONNX Runtime,
  no candle, no burn, no tch, no TensorRT.** GEMMs go through cuBLAS and cuBLASLt. Every other
  kernel is Rust compiled by NVIDIA's experimental cuda-oxide into PTX, shipped prebuilt in
  `kernels/ptx/sam3.sm80.ptx` and `sam3.sm120.ptx`. Building needs no CUDA toolkit. Running needs
  the driver (r580 or newer) and any cuBLAS 13 (`libcublas.so.13`, `libcublasLt.so.13`).
- Regenerating the PTX needs a personal fork of cuda-oxide pinned by commit
  (`crates/sam3rs-kernels/Cargo.toml`: "move back to NVIDIA/cuda-rust main once they merge").
  Consumers use the checked-in PTX. `kernels/ptx/sources.sha256` ties it to the sources.
- Other dependencies: `safetensors` 0.8, `memmap2`, `image` 0.25 (jpeg and png), `regex`,
  `serde_json`, `eyre`, `bytemuck`. `hf-fetch` (same author) comes in only with the default
  `online` feature. All of these are on our `native/deny.toml` allow list.
- GPU model: one CUDA context per device. `Gpu::new` calls `CudaContext::new(ordinal)`, the device's
  primary context, the same call `native/gpu_frame/src/cuda.rs` makes. Everything runs on **one
  stream** with a private memory pool whose release threshold is `u64::MAX`, so freed VRAM is kept,
  never returned to the driver (`src/cuda/gpu.rs` `create_pool`). `Sam3` is `Send` but not
  `Sync`, so calls run one at a time (`src/cuda/pipeline.rs`).
- Precision modes (`src/precision.rs`):
  - `bf16` (default): BF16 backbone with FP32 accumulation, FP32 detector and point decoder.
  - `tf32`.
  - `fp32` (the parity reference).
  - No INT8 or FP8.

### 2.3 What it does

- Loads `model.safetensors`, `vocab.json` and `merges.txt` of `facebook/sam3` (`Sam3::load(dir,
  device, precision)`).
- `encode(&RgbImage)` returns an `Embedding` that stays on the GPU. Input is **host** HWC uint8 RGB,
  uploaded and resized on the GPU to 1008x1008 (`src/cuda/image.rs`). One image per call, no
  batching. Max side 16384.
- `detect(&emb, text, &[BoxPrompt])`: **text-prompted concept segmentation, as in SAM 3**. It runs
  the CLIP text encoder, then the fusion encoder, the 200-query DETR decoder with the presence
  token, and the mask head. It returns every instance above `SCORE_THRESHOLD = 0.5`, each with
  score, a pixel `bbox` (not clamped) and DETR query index. Masks come as full-resolution host
  bytes, one per pixel, all in one reusable buffer.
- Box exemplars, positive and negative (`VISUAL_PROMPT`). Clicks via `segment_points` and
  `segment_points_batch` (up to 16 objects per decoder launch).
- Video: click-to-track from frame 0 with a fixed memory bank (`model.track`).
- Parity gate (`tests/parity.rs`, `docs/parity.md`): 4 images, 13 prompts, against PyTorch FP32.
  - Pass criteria: same kept queries, scores within 0.01, box corners within 0.5 % of the long side,
    mask IoU at least 0.99.
  - Worst case in `bf16`: score delta 0.0070, box delta 1.26 px, mask IoU 0.9964.

### 2.4 What it does NOT do

- **No configurable score threshold.** `detect` keeps only scores above 0.5. Our wire allows
  `min_score` from 0.0 to 1.0 (`docker/segmenter/main.py` `SegmentRequest`, and open-vocab targets
  through `src/services/config_store/open_vocab_validation.py`).
- **No text-feature cache.** Every `detect` call reruns the 24-layer text encoder, except for
  `"visual"`. Our Python service caches text features per prompt
  (`sam3_backend._forward_with_cached_prompt`).
- **No device-memory input and no caller stream.** Its own internal stream only, so the frame
  engine's GPU frames cannot be handed to it today.
- **No image batching.** One image per encode. Probably acceptable: encode is GEMM-bound at
  1008x1008, about 5,000 tokens.
- **No mask polygons or contours.** Our wire needs `mask_polygon` and the rectangularity
  `mask_iou`.
- Always loads the video tracker weights, even for image-only use.
- Video: no text prompts on video, no clicks after frame 0, no SAM 3.1 multiplex. Not relevant
  here: our video path is DeepStream.
- No server, no HTTP: it is a library, a CLI and a Python module.
- JPEG decoding uses the `image` crate, not libjpeg-turbo, which moves scores by "a few
  thousandths". Text cleaning skips `ftfy` and HTML unescaping (README "Known differences").

### 2.5 Upstream's speed and memory claims (RTX 5090, BF16, `dogs.jpg` 2560x1600, masks on host)

| Step | sam3rs | PyTorch 2.14.1 official | Ratio |
|---|---|---|---|
| Encode an image | 30.9 ms | 39.4 ms | 1.28x |
| Text prompt (includes text encoder) | 6.9 ms | 20.7 ms | 3.0x |
| Box prompt | 5.4 ms | 21.8 ms | 4.0x |
| Click | 1.5 ms | 36.2 ms | 24x |
| Video, 3 objects, 720p, peak VRAM | 3.4-3.7 GB | 5.6-6.0 GB (eager) | about -40 % |
| Apple M4 Pro, image, peak memory | 4.7 GB | 7.3 GB | about -36 % |

The click speedups mostly come from PyTorch copying float32 masks to the host
(`docs/benchmarks.md` "Where the time goes"). Our service never makes clicks. **For our workload the
relevant rows are encode (1.28x) and text prompt (3.0x).** Our Python service already caches text
features, so its real prompt cost is below the 20.7 ms PyTorch figure, and the text-prompt ratio
overstates the gain for us.

### 2.6 Licences

- **sam3rs code: Apache-2.0** (`LICENSE`, `NOTICE`). Apache-2.0 code may be combined into an
  AGPL-3.0-or-later work (FSF licence list: Apache-2.0 is compatible with GPLv3, and AGPLv3 section 13
  carries that over).
- **SAM 3 weights: Meta's SAM License** (updated 2025-11-19, copy fetched from the mirror's
  `LICENSE`). Its terms:
  - It allows use, copying, distribution and modification.
  - Redistribution must carry the licence (1.b.i).
  - Published research must acknowledge SAM (1.b.ii).
  - No reverse engineering (1.b.iv).
  - Trade-control and military/ITAR restrictions (1.b.v).
  - Meta may change the terms (section 8).
  This applies today already: our current image even ships SAM-licensed code (the `sam3` Python
  package). sam3rs takes Meta's code out of our image. The weights stay under Meta's licence
  whatever runtime loads them.
- **Licence ambiguity to note:** sam3rs calls itself an independent implementation. Someone could
  argue that a port written by reading Meta's SAM-licensed code is a derivative of "SAM Materials".
  The risk is no worse than today, where we ship Meta's code itself. It is recorded in
  `ATTRIBUTION.md` (lane 6).
- **Weights source:** sam3rs downloads from `avencera/sam3-safetensors`, an ungated Hugging Face
  mirror at a pinned commit (`src/hub.rs` `MODEL_REVISION = deb497b5...`). The mirror claims
  byte-identical copies of `facebook/sam3`'s files. Its `scripts/fetch-models.sh` checks them
  against the official sha256 hashes. We fetch at install time (no `online` feature) and verify
  against the official hash pinned in our repo. See owner question 2.

## 3. What we run today (findings)

### 3.1 The service

- Code:
  - `docker/segmenter/main.py`: FastAPI with `GET /health`, `POST /segment`, `POST /segment/batch`.
  - `docker/segmenter/sam3_backend.py`: `ProcessorPool`, `segment_images`, `mask_polygon`,
    `_bbox_to_norm`, `_rectangularity`.
  - Wire and sizing docs: `docker/segmenter/README.md`.
- Model: `facebook/sam3` file `sam3.pt` at revision `3c879f39826c281e95690f02c7821c4de09afae7`
  (`SAM3_REPO`, `SAM3_CHECKPOINT`, `SAM3_REVISION`). Upstream code is pinned to SAM3_SHA
  `f1647e8d0c1d280991f4d1b7d974c2704537fe66` (root `Dockerfile` stages `builder-segmenter` and
  `segmenter`, on `ml-base` with `torch==2.15.0` from `requirements-ml.txt`).
- Precision: FP32 weights, BF16 autocast. Activation checkpointing is off.
- Compose (`docker-compose.yml` service `segmenter`, profile `segmenter`, host port 4611 mapped to
  8000):
  - Pool: `SEGMENTER_INSTANCES=2`, `SEGMENTER_SHARED_WEIGHTS=1`, so one model and two processors.
  - Masks on (`SEGMENTER_ENABLE_MASKS=1`), `SEGMENTER_COMPILE=0`.
  - GPU from `SEGMENTER_GPU_ID`. Healthcheck is a `python -c` probe of `"loaded":true`, with
    `start_period: 600s`.
- Image: `openprocessor-segmenter` is **8.39 GB** (`docs/design/deployment_profiles_plan.md` §1.5).
  `scripts/release/image_budgets.tsv` row `segmenter ml`.
- Weights are gated. The installer checks token access to `facebook/sam3` (`setup-openprocessor.sh`
  `gated_repos`).

### 3.2 Who calls it

- **Region cascade (crops):** `scripts/curation/worker/client.py` `SegmenterClient`, with its
  circuit breaker, retries and the `OP_SEGMENTER_*` metrics. Configured by `OP_SEGMENTER_URL` or
  `OP_SEGMENTER_URLS`. Callers: `scripts/curation/worker/stage_sam.py` and `crop_gate.py`.
- **Open-vocabulary passes (whole images, resized to 1024 long side by `DEFAULT_IMAGE_MAX_SIDE`):**
  - `src/services/detection/segmenter_http.py` (`segment_once`, `segment_image_http`) plus
    `src/services/curation/open_vocab_run.py`.
  - **One HTTP call per target per image, fanned out with `asyncio.gather`** (`_segment_target`).
    Each call re-encodes the same image.
  - Dry-run estimate: `src/services/curation/reprocess_open_vocab.py` `plan_open_vocab_scope`
    (calls = photos x targets) with `src/services/detection/segmenter_latency.py`.
- Per-image test route: `src/routers/curation/open_vocab_test.py`. Health and model list:
  `src/services/detection/segmenter_health.py`, `src/routers/curation/models.py`.
- Results become boxes (`bbox_norm`) and mask outlines (`mask_polygon`). The worker re-projects crop
  coordinates with `crop_norm_to_source_norm` (`src/services/detection/cascade_detect/`).
- The segmenter wire is an internal service contract, **not** part of `contracts/`. Its tests:
  - Server-side: `tests/curation/segmenter_service/` and `tests/curation/test_segmenter_http.py`.
  - Client-side: `tests/curation/test_segmenter_client_crop_payload.py` and
    `tests/integration/test_segmenter_circuit_breaker.py`.
  - The live-harness fake is `docker/test/fake_segmenter.py`.

### 3.3 Numbers already in the repo (all older, re-measure before relying on them)

- Full-image call on the live stack: 0.28-0.35 s per call, end to end through HTTP. The planning
  default is 0.36 s (`segmenter_latency.DEFAULT_SECONDS_PER_CALL`; also
  `docs/design/sam3_full_image_detection_plan.md` §7).
- Crops under load: 2.5-3.7 s per call (`docs/research/storage_sizing_and_ingest_baselines.md` §6;
  contention with the VLM and Triton).
- About 60 ms model time plus **50-150 ms of HTTP/JSON/base64 framing** per crop
  (`docs/research/vlm_serving_sizing.md`, 2026-05 snapshot).
- Peak VRAM of the segmenter alone: **not recorded anywhere.** The README says "roughly 4 GB in
  bf16" without a measurement. The service logs it (`_log_vram`).
- Installer GPU plan: a single GPU needs at least 12 GB free for the segmenter tier, and one instance
  below 16 GB (`setup-openprocessor.sh`, around `allowed[segmenter]`). In the home layouts the
  segmenter is opt-in and out of scope (`docs/design/deployment_profiles_plan.md`, the table row
  listing `segmenter` as "out of scope for the home layout").

### 3.4 Where the time goes, and what each change can win

Read together, our numbers say model time is small next to the service shell: decode, base64,
JSON and polygon work in Python, plus HTTP. That splits the possible gains in three:

1. **Runtime gain** (PyTorch to sam3rs): encode about 1.3x, prompt up to 3x (5090 figures).
   It touches only the model share of each call.
2. **API-shape gain** (encode once, answer N prompts): an 8-target pass goes from 8 encodes to 1.
   On 5090 figures:

   | Pass shape | Cost |
   |---|---|
   | Today: 8 calls, each encode plus prompt | about 8 x 60 = 480 ms |
   | PyTorch, encode once, then 8 prompts | about 39 + 8 x 21 = 205 ms |
   | sam3rs, encode once, then 8 prompts | about 31 + 8 x 7 = 87 ms |

   **Most of this win does not depend on the runtime.** The bench separates the two (arm C below).
3. **Shell gain** (Rust HTTP service, or no HTTP at all inside the frame engine): this removes most
   of the 50-150 ms of framing per call. Only option (a2) and option (b) get it.

So the size of the end-to-end win is unknown until arms A to D are measured on our A6000s. That is
why the spike comes first.

## 4. Integration options

| | (a1) sam3rs Python package inside the current FastAPI service | (a2) Rust segmenter service on the sam3rs crate | (b) sam3rs inside the frame engine | (c) SAM 3 exported to ONNX/TensorRT on Triton |
|---|---|---|---|---|
| What changes | `sam3_backend.py` model calls only; same `main.py`, wire and tests | New `native/op_segment` (library) + `native/op_segmenter` (axum binary), same wire + one new route; Python service deleted | A new engine branch that segments engine-decoded GPU frames | Export encoder, text encoder and detector; an ensemble or BLS model; a new Triton client |
| Runtime gain | yes | yes | yes | maybe (TensorRT), unmeasured |
| API-shape gain (encode once, N prompts) | yes, with a new route | yes, new route | yes | only with an ensemble that takes image plus N prompts |
| Shell gain | **no** (Python decode, JSON, cv2 stay) | **most** (Rust decode and JSON; base64 over HTTP stays) | **all** (decode once, no HTTP) | partial (gRPC, Triton shared memory) |
| Zero-copy GPU goal | no | no | **yes**, after an upstream device-input API | partial |
| Image | slim Python + numpy + OpenCV + cuBLAS wheel (~1.5 GB est.) | Debian slim + one binary + cuBLAS 13 libs (~1 GB est.), same pattern as `docker/frame-engine/Dockerfile` | inside the existing frame-engine image (+ cuBLAS) | inside the Triton image |
| Fits owner direction ("engine goes native", Rust for the image engine) | partly (Python shell) | **yes** | **yes** | yes (Triton) |
| Upstream dependence | threshold API for `min_score < 0.5` | threshold API for `min_score < 0.5` | threshold + device-buffer input + stream/event hand-off + compatible cudarc features | none, but we own the export forever |
| Effort | small | medium (about 4 routes, a model thread, polygon port, image, compose) | large (engine plan, admission, VRAM budget shared with other branches) | large, and export maintenance on every SAM 3 change |
| Risk | low | low-medium | medium-high | high |

**Choice: (a2).**

- It gets the runtime gain, the API-shape gain and most of the shell gain. It matches the native
  engine's toolchain, gates and image pattern.
- The `native/op_segment` library is written once. A later option (b) imports it unchanged
  (candidate building, polygon, thresholds), so nothing is written and then rewritten.
- (a1) is used only as the spike's measuring vehicle. It is scratch code, not product code. Shipping
  (a1) and later replacing it with (a2) would be write-then-rewrite.
- (c) is not now. No first-party TensorRT export of SAM 3 was checked for this plan. Triton is
  stateless per request, so encode-once-many-prompts needs an ensemble taking an image plus N
  prompts. The only measured non-PyTorch export runtime, osam on ONNX Runtime CUDA, ran 2.1-4.4x
  slower than sam3rs `tf32` (sam3rs README "Results"). Revisit (c) only if (a2) fails its bars, or
  if dynamic batching across many clients becomes the bottleneck at scale-out.

### 4.1 Compatibility checks (to confirm in the spike)

- **Driver and GPU:** the host driver is 620.70.10 (r580 or newer is required). The A6000 is
  compute capability 8.6, so it loads the sm_80 PTX, JIT-compiled at first load. The JIT time must be
  measured. Cache it with `CUDA_CACHE_PATH` on a volume. The fused head-dim-256 attention needs 99 KB
  of shared memory per block, "sm_86 and up" (`src/cuda/ops.rs`). The A6000 is sm_86, so it is at
  the floor. Upstream never ran on Ampere, which is the main unknown.
- **cuBLAS 13:** pin an `nvidia-cublas` 13.2.x wheel next to `docker/frame-engine/cuda-pins.txt`
  (runtime 13.2.86). Upstream tested 13.0.0 to 13.8.2.
- **cudarc features in one workspace:** our workspace enables `cuda-13020` plus `nvrtc`. sam3rs
  enables `cuda-13000`, `cublas` and `cublaslt`. Cargo unifies features, so both version features
  would be on. cudarc's `build.rs` picks the first matching version (13.2), but nobody has checked
  whether the bindings compile with two version features on. The spike runs `cargo check` with both
  in a scratch workspace.
  - If that fails, (a2) lives in its own small workspace (`native/op_segmenter/` with its own
    `Cargo.lock`, same toolchain and gates).
  - (b) would then need upstream to accept `cuda-version-from-build-system` or a matching feature.
- **Triton coexistence:** separate processes and contexts, so the only interaction is contention on
  a shared card. sam3rs never returns freed VRAM to the driver: its idle footprint equals its peak.
  The GPU plan must budget the peak.
- **Home single-GPU footprint:** the segmenter stays opt-in. If the measured peak is around 4-5 GB,
  the installer floor (12 GB free, one instance below 16 GB) can drop. Lane 5 sets it from the
  measurement, not from upstream's claim.

## 5. Measurement plan

### 5.1 Data (public only)

- **COCO val2017 subset:** 500 images, license-filtered, made with
  `scripts/datasets/fetch_coco_subset.py`. Re-encoded to 1024 long side, as the open-vocabulary pass
  does. Prompts are the COCO category names present in each image plus two absent ones, so
  false-positive behaviour is visible.
- **Crops:** 500 crops of 256-1024 px cut around COCO GT boxes of car, truck, bus and motorcycle,
  with part prompts ("wheel", "side mirror", "headlight"). This is the region-cascade workload.
- **Open-vocabulary set:** 300 LVIS v1 val images (COCO 2017 images) with rare-category prompts.
  Check and record the LVIS annotation licence before use.
- Fixed seeds. The image list and prompt list are committed as JSON under `docs/benchmarks/sam3rs/`.
  Images are not committed.

### 5.2 Arms

All arms use the same decoded RGB: decode once with Pillow in the harness and pass raw RGB, so JPEG
decoder differences do not mix into model numerics. Arm F adds the service's own decode.

| Arm | What | Isolates |
|---|---|---|
| A | Current `openprocessor-segmenter` over HTTP `/segment`, instances 1 and 2 | today's end-to-end cost |
| B | Same image, in-process script calling `sam3_backend.segment_images` | shell cost (A minus B) |
| C | Same image, in-process PyTorch: `set_image` once, then N prompts | API-shape gain without a runtime change |
| D | sam3rs Python package `sam3rs[cuda]==0.4.0`, in process, `bf16`: single prompt, then encode once with N prompts | runtime gain (D vs B, D vs C) |
| D32 | Arm D in `fp32` against PyTorch FP32, 50 images | parity only |
| F (after lane 2) | The Rust segmenter service over HTTP, single and multi-prompt routes | the shipped thing |

### 5.3 Metrics

- Latency p50 and p95 per image and per (image, prompt), after 10 warm-ups, over all images.
- Throughput in images/s at client concurrency 1, 2 and 4 (service arms).
- Open-vocabulary pass time per image for 1, 8 and 32 targets.
- Peak VRAM per process: `nvidia-smi --query-compute-apps=pid,used_memory --format=csv -i <gpu>`
  sampled every 100 ms, on GPU 0 or 2 only. Also steady-state after the run, since sam3rs keeps its
  peak.
- Host RAM: `VmHWM` from `/proc/<pid>/status`.
- Cold start: container start to `/health` `loaded: true` for the service arms, model load
  (including PTX JIT, with and without a warm `CUDA_CACHE_PATH`) for the library arms.
- Quality against the Python reference (D vs B, both `bf16`, threshold 0.5):
  - Match detections per (image, prompt) by Hungarian assignment on mask IoU.
  - Report the set agreement F1 (matched at IoU at least 0.9), mean matched mask IoU, score mean
    absolute error, and box corner error as a percentage of the long side.
- Quality against COCO ground truth: mask AP and AP50 (pycocotools) for B and D on the COCO subset,
  plus the mean IoU of GT-matched instances.

### 5.4 Adoption bars (decided before the run)

- **Quality, must pass:**
  - Mean matched mask IoU against the Python reference at least 0.98.
  - Set agreement F1 at least 0.97.
  - Score MAE at most 0.02.
  - COCO mask AP within 1.0 point of arm B.
- **And at least one of:**
  - Single-prompt per-image latency p50 at least 1.5x better than B.
  - 8-target open-vocabulary pass at least 1.5x better than **C**. This is the fair comparison: it
    credits only the runtime, not the API shape.
  - Peak VRAM at least 30 % lower than B with one instance.
- **Operational, must pass:**
  - Cold start no worse than today.
  - Zero crashes or CUDA errors over the full run.
  - No VRAM growth across repeated runs beyond the first-run peak.

If quality passes but neither speed nor memory does, the answer is "not now". The API-shape gain
(arm C) is then taken in the existing Python service as a separate small change, after asking the
owner.

### 5.5 Running rules

- GPU 2 for the timing runs (GPU 0 is the alternative). **Never GPU 1.** Set
  `CUDA_VISIBLE_DEVICES` and the compose `device_ids` explicitly.
- Check free VRAM and `uptime` first. GPU 2 had about 43 GB in use on 2026-12-05, so the run needs a
  window. Ask the peer session that owns the load; never stop its containers.
- Timing runs take the host lock in exclusive mode through the project's lock wrapper, with holds of
  about 10 minutes at most, one arm at a time.
- Use `docker compose -p sam3rs-spike` (never the default project name). Bounded waits only, no
  poll loops.

## 6. Lanes, in order

Owner standards that apply throughout:

- Rust lanes: `cargo fmt`, clippy with `-D warnings`, `cargo deny` (`native/deny.toml`,
  `allow-git = []`, so crates.io releases only).
- Docker: multi-stage, `-slim` base, non-root user, Trivy before publishing.
- Licences in `ATTRIBUTION.md` and the image `NOTICE`.
- Python: ruff, mypy and the repo ratchets.
- Lanes run light checks only. GPU, compose and integration runs happen in the coordinator's wave.
- One commit per concern, hooks on. Plain names in briefs.
- Every brief cites the docs read: sam3rs README, `docs/benchmarks.md`, `docs/parity.md`, docs.rs
  for `sam3rs`, `axum` 0.8, `imageproc`.

### Lane 0: spike (measure only, no product code)

- **Model and effort:** Sonnet, high effort. Runs in scratch `.claude/tmp/sam3rs-spike/`.
- **Steps:**
  1. Fetch the weights.
     - Reference arms: `sam3.pt` at our pinned revision, using the token from `.env` without
        reading it.
     - Candidate arm: `model.safetensors`, `vocab.json` and `merges.txt`.
     - Verify `model.safetensors`' sha256 against the official `facebook/sam3` LFS hash, read from
        the Hugging Face API at our pinned revision. Compare with the mirror at `MODEL_REVISION`.
  2. Build the candidate arm container: `python:3.13-slim-trixie`,
     `pip install --require-hashes "sam3rs[cuda]==0.4.0"`, non-root, no network after install.
     Separately, `cargo check` sam3rs plus our `cudarc` features in a scratch workspace (section
     4.1), and build the `examples/bench.rs` binary once as a cross-check against the published
     numbers on our card.
  3. Write the harness `bench_sam3rs.py` (scratch). It runs arms A-D and D32 over section 5.1's
     data and writes one JSON per arm with section 5.3's metrics.
  4. Run on GPU 2 in a window, under the running rules.
- **Output:**
  - `docs/benchmarks/sam3rs/spike_<date>.json` (public data only).
  - A filled-in section 9 of this file: the numbers, bars met or not, JIT time and the
    cudarc-feature result.
  - No other files. Delete the scratch folder and containers when done.

### Decision gate (coordinator, then owner)

The coordinator compares the spike results with section 5.4 and writes the verdict in section 9.
The owner answers section 8. **Stop here if the bars fail.**

### Lane 1: upstream asks (only with the owner's yes, see question 1)

- **Model and effort:** Sonnet, medium effort.
- Open issues or small PRs on `avencera/sam3rs`:
  - (a) a score threshold per `detect` call, for example `detect_with(&emb, text, boxes,
    DetectOptions { min_score })`. Needed for `min_score < 0.5`.
  - (b) image-only loading that skips the tracker weights, to save VRAM.
  - (c) optional: separate text encoding (`encode_text`, then `detect_with_features`), so a pass
    reuses text features as our Python service does.
  - (d) for option (b) later: `encode` from a caller's device buffer and stream or event.
- We consume only crates.io releases.
- Fallback if (a) is not released when lane 2 starts: see question 3.

### Lane 2: the Rust segmenter

- **Model and effort:** Sonnet, high effort. Worktree `.claude/worktrees/<lane>`.
- `native/op_segment` (library, no HTTP):
  - **Model holder.** `SegmentModel` owns `sam3rs::Sam3` on one dedicated OS thread, fed by a
    bounded `crossbeam-channel` queue (the workspace already pins `crossbeam-channel`). Reasons: one
    stream, and `Sam3` is not `Sync`. A full queue answers 503 rather than blocking a handler. Load
    with `Sam3::load(dir, 0, precision)`, `default-features = false` (no downloads).
    `CUDA_VISIBLE_DEVICES` picks the GPU.
  - **Candidate building:**
    - `bbox_norm` = pixel box divided by width and height, clamped to [0, 1], with corners ordered.
      Do **not** port `_bbox_to_norm`'s "max at most 1.0 means already normalized" guess: sam3rs
      boxes are always pixels.
    - Drop degenerate boxes.
    - `mask_iou` = mask area over mask-bbox area (port `_rectangularity` exactly).
    - `mask_polygon`: largest external contour, start at epsilon 0.005 x perimeter, double until 256
      points or fewer, at least 3 points, normalized (port `mask_polygon`). Use
      `imageproc::contours::find_contours` and `imageproc::geometry::approximate_polygon_dp` rather
      than hand-rolling. Cite the imageproc docs page for the pinned version. Check imageproc's
      licence (MIT) against `native/deny.toml`.
    - Sort by score, apply `min_score` and `max_candidates` (cap 128, as `MAX_CANDIDATES_CAP`).
  - **Multi-prompt:** `segment_prompts(image, &[PromptSpec { text, min_score, max_candidates }])`
    encodes once and runs `detect` per prompt.
- `native/op_segmenter` (binary `op-segmenter`, axum 0.8.9 as in the workspace):
  - `GET /health`: same keys as today (`status`, `reason`, `model`, `device`, `loaded`,
    `instances`, `max_candidates`, `default_min_score`), with `instances` = 1 and `model` =
    `"sam3"`.
  - `POST /segment` and `POST /segment/batch`: today's request and response bodies, byte for byte
    in field names.
  - **New** `POST /segment/prompts`: `{crop_jpeg_b64, prompts: [{text_prompt, min_score,
    max_candidates}], return_masks}` returns `{results: [{prompt, candidates}], crop_size,
    elapsed_ms}`, aligned with the request order. Limit the list to 32 prompts, the open-vocabulary
    ceiling.
  - Body-size limit, request timeout, and an `op-segmenter health` subcommand for the compose
    healthcheck (as `op-frame-engine health`).
  - Env: `SEGMENTER_LISTEN_PORT`, `SEGMENTER_LOG_LEVEL`, `SEGMENTER_MODEL_DIR`,
    `SEGMENTER_PRECISION` (`bf16` default). No `SEGMENTER_INSTANCES`, `SEGMENTER_SHARED_WEIGHTS`,
    `SEGMENTER_COMPILE` or `SEGMENTER_ENABLE_MASKS`: delete them, no shims.
- **Tests (red, then green, light only):**
  - The model sits behind a `Segmenter` trait, so handlers test against a fake with no GPU.
  - Wire golden fixtures are shared with the Python client tests: `tests/fixtures/segmenter_wire/*.json`.
  - Polygon and rectangularity parity uses fixtures generated once from the Python functions before
    they are deleted (synthetic masks: rectangle, L shape, ragged edge, more than 256 points).
  - `min_score` and `max_candidates` rules. Queue-full gives 503. Unready gives 503 with a reason.
- GPU parity against the Python reference is "pending wave run".

### Lane 3: callers use the multi-prompt route (same wave as lane 2)

- **Model and effort:** Sonnet, medium effort.
- `src/services/detection/segmenter_http.py`: add `segment_prompts_once` (one call per image, every
  prompt). Outage raises `SegmenterCallError`, as now.
- `src/services/curation/open_vocab_run.py`: replace the per-target `asyncio.gather` fan-out
  (`_segment_target`) with one `segment_prompts_once` call per image. Keep the per-target
  `min_score` and `max_instances` rules on the wire.
- `src/services/curation/reprocess_open_vocab.py` `plan_open_vocab_scope`: calls become photos, not
  photos x targets.
- `segmenter_latency`: model a per-call base cost plus a per-prompt cost. Seed the defaults from
  the lane 0 numbers.
- `docker/test/fake_segmenter.py`: add the new route.
- The region cascade (`scripts/curation/worker/client.py`) keeps `/segment`, since it sends one
  prompt per crop.
- **Tests:**
  - Client tests against the shared golden fixtures.
  - An open-vocab run test where the fake records **one call per image** (red on today's code).
  - A dry-run estimate test.

### Lane 4: integration tests (written by lanes 2 and 3, run in the wave)

- A live-harness case in `tests/live/` for the region cascade on the Rust service.
- A live open-vocabulary pass on the COCO subset (extend `tests/live/test_live_open_vocab.py`).
- A GPU parity test: Rust service against the frozen arm-B reference JSON from lane 0. Use the
  section 5.4 quality bars as assertions.
- The wave runs them on GPU 0 or 2.

### Lane 5: image, compose, installer, release

- **Model and effort:** Sonnet, medium effort.
- **New `docker/segmenter/Dockerfile`**, modelled on `docker/frame-engine/Dockerfile`:
  - Stages: a wheels stage copies the cuBLAS 13 libraries from the pinned `nvidia-cublas` wheel
    (`docker/segmenter/cuda-pins.txt`), then `rust:1.100.0-slim-trixie` builds `op-segmenter`, then
    a `debian:trixie-slim` runtime.
  - Runtime: non-root user, `LD_LIBRARY_PATH`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`.
  - Licence texts at `/usr/share/licenses/` (Apache-2.0 for sam3rs, SAM License for the weights).
- Delete the `builder-segmenter` and `segmenter` stages from the root `Dockerfile`, then delete
  `docker/segmenter/main.py`, `sam3_backend.py` and `requirements.txt`, together with
  `tests/curation/segmenter_service/` (replaced by lane 2's tests).
- `docker-compose.yml` `segmenter`:
  - Healthcheck becomes `["CMD", "op-segmenter", "health"]`.
  - `start_period` comes from the measured cold start.
  - New env, minus the retired env vars.
  - `CUDA_CACHE_PATH` on a volume.
  - Model directory mounted read-only from `${OP_MODEL_CACHE_DIR}`.
- `docker-compose.dev.yml`: a build block for the new Dockerfile.
- Installer (`setup-openprocessor.sh`):
  - Weight fetch with sha256 check (question 2).
  - `gated_repos` drops `facebook/sam3` if the mirror is chosen.
  - Segmenter VRAM floor and instance rule from the lane 0 peak.
  - Also update `scripts/lib/cli_gpu.sh`.
- Release files:
  - `scripts/lib/image_keys.sh` (Dockerfile path).
  - `scripts/release/image_budgets.tsv`: new family and budget, about 1.2 GB.
  - `scripts/release/build_and_publish.sh`.
  - `images.lock`.
  - Prune the segmenter entries in `scripts/release/trivy-allowlist.txt`.
- Tests:
  - `tests/test_dockerfile_hygiene.py`, `tests/test_release_build_and_publish.py`,
    `tests/test_env_surface.py`.
  - The retired container env vars: check whether `src/config/retired_env.py` covers container
    env, and follow its pattern if so.
  - Trivy on the new image before any push.

### Lane 6: docs

- **Model and effort:** Haiku for mechanical edits, Sonnet for the README.
- Rewrite `docker/segmenter/README.md` (wire including `/segment/prompts`, sizing from lane 0).
- `docker/segmenter/NOTICE`.
- `ATTRIBUTION.md`, the "Meta SAM 3" section: sam3rs Apache-2.0, weights under the SAM License,
  the mirror and hash, and the derivative-work note from section 2.6.
- `env.template`, `INSTALLATION.md`, `docs/CURATION.md`.
- The docs-site segmenter page: concise user page, detailed developer page.
- Measured numbers into `docs/PERFORMANCE.md`.
- `CHANGELOG.md`.
- Then delete this plan file and move its lasting decisions to
  `docs/design/v070_rebuild/reference/decision_register.md`, per the plan lifecycle in
  [docs/design/README.md](README.md).

### Later, separate plan: option (b), segmenter inside the frame engine

Start only when all of these hold:

- (a2) has shipped.
- Upstream has released the device-buffer input (lane 1d).
- The cudarc features resolve in one workspace.
- Measured service framing is still a large share of the per-image cost.

The engine branch would reuse `native/op_segment`. It would take its VRAM from the engine's
admission budget (`gpu_frame::budget`), and convert the engine's decoded frame layout to HWC RGB on
the GPU, or ask upstream for planar input.

## 7. Risks and unknowns

| Risk | Likelihood | What we do |
|---|---|---|
| One-month-old crate, one author, quiet since 2026-11-05 | high | Pin exact versions. Keep sam3rs behind our `Segmenter` trait. Our own GPU parity test (lane 4) guards each upgrade. If it is abandoned, the code is Apache-2.0 and small enough to vendor as a last resort (owner decision). |
| Never run on Ampere; sm_80 PTX JIT on sm_86; smem-heavy kernels at the floor | medium | The spike measures it first. A failure stops the plan at the gate. |
| Kernels regenerate only with a personal fork of experimental cuda-oxide | medium | We consume the checked-in PTX and record `sources.sha256` in the lane 5 SBOM note. We never rebuild PTX ourselves. |
| `min_score < 0.5` not supported | certain today | Upstream ask (lane 1a). Fallback per question 3. |
| VRAM held at peak (pool never releases) | certain | Budget the peak in the GPU plan. It is a dedicated container. |
| cudarc feature clash with our workspace | unknown | Spike check. Separate workspace if needed. |
| Weight mirror trust | low | sha256 pinned to the official file. Official repo as an alternative. |
| Licence: port derived from SAM-licensed code | low | Record it in `ATTRIBUTION.md`. It is no worse than shipping Meta's code, as today. |
| JPEG decode differences (score moves of about 0.001-0.005) | low | Measured in arm F against arm D. Accept if the bars hold. |
| Gains smaller than claimed on our workload | medium | The bars are fixed in advance. "Not now" is a valid outcome. |

## 8. Owner questions

1. **May we open issues or PRs on `avencera/sam3rs`** (score threshold, image-only load, text
   features, later device input)? *Recommended: yes for issues and small PRs, written from
   public information only.*
2. **Weights source:** the official gated `facebook/sam3` with a Hugging Face token (today), or the
   ungated mirror `avencera/sam3-safetensors`, with our installer checking the official sha256?
   *Recommended: the mirror with the official hash pinned in our repo. It is the same bytes,
   verified, and the segmenter tier no longer needs a token.*
3. **If upstream has no score-threshold option when lane 2 starts:** refuse `min_score < 0.5` with a
   clear 422, or carry a small patched copy until upstream releases it? *Recommended: refuse below
   0.5 with a clear message. Every shipped default is 0.5 already. No forked dependency.*
4. **After adoption, delete the Python PyTorch segmenter in the same release** (no fallback image)?
   *Recommended: yes, per the no-shims rule. Lane 4's parity test is the safety net.*
5. **Spike window:** about 1 hour of exclusive GPU 2 time, after the current work is green.
   *Recommended: yes, scheduled with the peer session that holds GPU 2.*

## 9. Spike record (filled in by lane 0 and the decision gate)

Empty until lane 0 runs.

## 10. Sources

- sam3rs repository, commit `0ff21ce21`: `README.md`, `Cargo.toml`, `LICENSE`, `NOTICE`,
  `CHANGELOG.md`, `docs/benchmarks.md`, `docs/parity.md`, `src/cuda/pipeline.rs`,
  `src/cuda/gpu.rs`, `src/cuda/image.rs`, `src/cuda/ops.rs`, `src/output.rs`,
  `src/precision.rs`, `src/hub.rs`, `crates/sam3rs-kernels/Cargo.toml`,
  `crates/sam3rs-python/src/lib.rs`, `.github/workflows/ci.yml`, `deny.toml`:
  <https://github.com/avencera/sam3rs>
- Release and PR history (GitHub API, 2026-12-05): <https://github.com/avencera/sam3rs/releases>
- SAM License text (updated 2025-11-19), from the mirror:
  <https://huggingface.co/avencera/sam3-safetensors/blob/main/LICENSE>
- Meta SAM 3: <https://github.com/facebookresearch/sam3>
- cudarc 0.19.10 `build.rs` (CUDA version feature selection), from the local cargo registry:
  <https://docs.rs/cudarc/0.19.10>
- FSF licence list (Apache-2.0 compatible with GPLv3):
  <https://www.gnu.org/licenses/license-list.html#apache2>
- imageproc contours and polygon approximation: <https://docs.rs/imageproc/latest/imageproc/contours/>
- Ours:
  - [docker/segmenter/README.md](../../docker/segmenter/README.md)
  - [docs/design/sam3_full_image_detection_plan.md](sam3_full_image_detection_plan.md)
  - [docs/research/vlm_serving_sizing.md](../research/vlm_serving_sizing.md)
  - [docs/research/storage_sizing_and_ingest_baselines.md](../research/storage_sizing_and_ingest_baselines.md)
  - [docs/design/deployment_profiles_plan.md](deployment_profiles_plan.md)
  - [docker/frame-engine/Dockerfile](../../docker/frame-engine/Dockerfile)
  - [ATTRIBUTION.md](../../ATTRIBUTION.md)

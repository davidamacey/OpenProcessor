> **Superseded (2026-12-08)** by the v0.8.0 master plan [v080_rust/00_plan.md](v080_rust/00_plan.md), its lane cards
> and [sources](v080_rust/02_sources.md); read those first. Kept as research evidence until deleted.

# SAM 3 in Rust (sam3rs) for the segmenter: evaluation and integration plan

Status: **open, plan only.** Written 2026-12-05 at the owner's request. Nothing here is built.
Implementation starts only after the current work is complete and green. A fresh agent with no
memory should be able to run every lane below from this file alone. Paths are relative to the repo
root. Line numbers drift, so find code by symbol.

Upstream state read for this plan: `avencera/sam3rs` at commit `0ff21ce21` (release v0.4.0,
2026-11-05), cloned and read without building or running anything.

Revised 2026-12-05 after an independent review (`.claude/work/reviews/sam3rs_review.md`): a second
adoption gate after the Rust service (section 6, Gate 2), the 0.5 score floor as a product change
(lane 3), corrected upstream facts, weights verified against hashes we compute, alignment with
`deployment_profiles_plan.md`, a fuller lane 5 file list, and a fairer benchmark.

## 0. Answer in short

| Owner question | Answer |
|---|---|
| Is it feasible for our backend? | **Yes, as a replacement for the Python segmenter service.** sam3rs runs the same model from the same Meta weights, on Ampere and newer GPUs (our A6000s qualify), with no PyTorch. It uses the same CUDA driver API crate and pin as our native engine (`cudarc` 0.19.10) and CUDA 13 libraries, the line our images already use. Its licence is Apache-2.0, which is compatible with our AGPL-3.0. |
| Is it fairly straightforward? | **The service swap is: three kept routes, one new route and one model wrapper** (`/segment/batch` has no caller and is not ported, section 3.2). Putting it inside the frame engine (decode once, frames stay on the GPU) is not straightforward yet. sam3rs takes host RGB bytes only, so it needs an upstream API addition. |
| Will it speed up processing? | **Probably, mostly in open-vocabulary passes, and unproven until two gates pass.** Gate 1 (the spike) judges the library; Gate 2 judges the shipped Rust service end to end, polygon work included. Upstream measured 1.28x on image encode and 3.0x on a text prompt against PyTorch BF16, on one RTX 5090. Encode once and answer many prompts (sam3rs's natural API) turns an 8-target open-vocabulary pass from 8 encodes into 1. Upstream never measured our cards (Ampere, sm_86). Our older measurements say service overhead (HTTP, base64, Python) is larger than model time. So the end-to-end gain must be measured before anyone claims it. |
| Will it save GPU memory? | **Unmeasured for CUDA images.** Upstream measured video tracking at 3.4-3.7 GB against 5.6-6.0 GB for PyTorch, and Apple image use at 4.7 GB against 7.3 GB. Neither is a CUDA image number, and it gives no CUDA peak for image use. Our segmenter has no recorded peak either. The image would shrink from 8.39 GB to a size the spike sets (about 1.2 GB is the working estimate, see section 4; the cuBLAS wheel alone is about 440 MB packed). |
| Recommendation | **Spike first, then adopt as option (a2) only if two gates pass: a small Rust segmenter service built on the sam3rs crate, behind the current HTTP contract plus one new multi-prompt route.** The Python segmenter is deleted only after Gate 2. Embedding it in the frame engine (option b) gets its own plan later, once upstream has a device-buffer input. Serving SAM 3 on Triton (option c): not now. |

## 1. The user's job this serves

OpenProcessor plus Cropwright is a self-hosted photo library and a computer-vision workspace. A
detector or segmenter proposes regions, the user labels their own classes by cluster, then trains and
promotes a model. The segmenter (Meta's SAM 3, text-prompted) does two things here:

1. **Open-vocabulary discovery:** it finds objects the detector has no class for. A project's active
   open-vocabulary set lists up to 32 prompts ("traffic cone", "wheel"), and every hit becomes a
   normal item.
2. **Region proposals inside crops:** it rescues regions the detector missed, the segmenter leg of the
   region cascade.

A faster, lighter segmenter means more prompts per photo and bigger libraries processed per hour.
It does not put the segmenter into the home layouts: `deployment_profiles_plan.md` keeps the
segmenter out of scope for `tiny` and `small` (opt-in, never started by them). A lower VRAM floor
helps the standard layout's single-GPU installs only.

## 2. What sam3rs is (findings, read from the repo)

### 2.1 Identity and maturity

- Author Praveen Perera (GitHub `avencera`). The repo was created 2026-10-30. Five releases came
  out between 2026-11-03 and 2026-11-05 (v0.1.0 to v0.4.0, `CHANGELOG.md`). The last commit on
  `master` is 2026-11-05. PR #24 (shared CUDA/Metal API) was **closed, not merged**, on 2026-11-05;
  the branch `extract-shared-backend-host` was last pushed 2026-11-20. 12 stars, 0 forks, 0 open
  PRs, 0 open issues, 49 commits, one author (GitHub API, read 2026-12-05).
- Adoption so far is tiny: crates.io shows **71 downloads in total** (14 for 0.4.0, read
  2026-12-05). Its CHANGELOG says the Windows build "hasn't been run on a GPU yet". Weigh this in
  the risk row of section 7.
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
  Consumers use the checked-in PTX (two blobs of about 1.8 MB each). `kernels/ptx/sources.sha256`
  ties it to the sources. The kernels crate is excluded from the upstream workspace and depends on
  that fork through a git dependency, so the spike checks that the published 0.4.0 crate
  (`cargo package --list -p sam3rs`, or the crate tarball) really contains the PTX and that
  `sources.sha256` verifies against it.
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
  batching. A maximum side (16384 in the README text) was not found as an explicit check in
  `image.rs`; the spike confirms or drops the number. Our inputs are at most 1024 on the long side.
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
  - Worst case in `bf16`: score delta 0.0070, box delta 1.26 px. Mask IoU: the README says 0.9964;
    `docs/parity.md` gives a lowest bf16 IoU of **0.9914** (a point prompt with hole filling). Our
    use is text prompts, but quote both.

### 2.4 What it does NOT do

- **No configurable score threshold.** `detect` keeps only scores above 0.5. Our wire allows
  `min_score` from 0.0 to 1.0 (`docker/segmenter/main.py` `SegmentRequest`), and so do saved
  open-vocabulary targets (`OPEN_VOCAB_FIELD_RANGES['min_score'] = (0.0, 1.0)` in
  `src/services/config_store/open_vocab_validation.py`, which also feeds `GET /open_vocab/schema`
  and the UI slider; the OpenAPI carries `minimum 0.0`). Shipped **defaults** are all 0.5
  (`DEFAULT_MIN_SCORE` in `src/services/detection/open_vocab_set.py`; the cascade sends no
  `min_score`, `scripts/curation/worker/client.py`), but **user values** below 0.5 are allowed
  today. A floor of 0.5 is therefore a product change (lane 3), not only a 422 at the segmenter.
  `confidence_floor = 0.4` (`src/config/detection_profile.py`) is the detector's floor, not the
  segmenter's, and does not matter here.
- **No text-feature cache.** Every `detect` call reruns the 24-layer text encoder, except for
  `"visual"`. Our Python service caches text features per prompt
  (`sam3_backend._forward_with_cached_prompt`).
- **No device-memory input and no caller stream.** Its own internal stream only, so the frame
  engine's GPU frames cannot be handed to it today.
- **No image batching.** One image per encode. Probably acceptable: encode is GEMM-bound at
  1008x1008, about 5,000 tokens.
- **No mask polygons or contours.** Our wire needs `mask_polygon` and the rectangularity
  `mask_iou`. sam3rs returns **full-resolution host masks** (`output.rs`: `mask(i)` is
  `height * width` bytes) in one reusable buffer, so 32 prompts times several hits per image is a
  lot of CPU contour work. That cost is only measured at Gate 2.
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
(`docs/benchmarks.md` "Where the time goes"). Our service never makes clicks. The video and Apple rows
do not bear on CUDA image inference, so memory is **unmeasured** for us, not "likely lower".
**For our workload the relevant rows are encode (1.28x) and text prompt (3.0x).** Our Python service already caches text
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
- **Weights source (facts checked 2026-12-05):**
  - Official `facebook/sam3` is gated (manual approval). At our pinned revision
    `3c879f39826c281e95690f02c7821c4de09afae7` it already lists `model.safetensors` (LFS sha256
    `6d06f0a5...cc14a`, 3,439,938,512 bytes), `vocab.json` and `merges.txt`. So with a token our
    installer can fetch all three from the **official** repo at our pinned revision.
  - sam3rs's default download is `avencera/sam3-safetensors`, an ungated mirror owned by one person
    (`src/hub.rs` `MODEL_REVISION = deb497b5...`; `hub.rs` has no sha256 check). It lists the same
    sha256 and size for `model.safetensors`, and the same sizes for `vocab.json` (862,328) and
    `merges.txt` (524,619). Its only benefit is "no token".
  - `scripts/fetch-models.sh` is in the **sam3rs** repo, not the mirror. Its hashes come from
    sam3rs, not from Meta, and it skips missing files silently. We do not cite or use it as
    "the official hashes".
  - **We compute three sha256 values ourselves** (`model.safetensors`, `vocab.json`, `merges.txt`)
    from the official repo at our pinned revision, with a token, in lane 0, and pin them in our
    repo. Every fetch, from either source, is verified against those three. The installer
    refuses a mismatch.
  - SAM License (2025-11-19): no clause on mirroring, gating or hosting, and it requires that any
    distribution carries the agreement (1.b.i). Acceptance is "upon your acceptance ... or access"
    (section 8: Meta may change the terms). Two consequences: the installer must **show the SAM
    licence and record the user's acceptance** before it fetches weights from either source (a
    mirror sidesteps Meta's own acceptance step); and the mirror is one person's account, an
    availability risk at runtime, in addition to the same person's crate. The owner decides
    (question 1); this is a licence question, not only a convenience one.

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
  `gated_repos`) and drops the segmenter tier when no token exists (the `hf_token_available` branch
  near the tier plan). `scripts/release/acceptance_run.sh` carries the same token wording.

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
- **`POST /segment/batch` has no caller** in `src/`, `scripts/` or `docker/test`: `rg
  "segment/batch|crops_jpeg_b64"` finds only the route itself, its README and
  `tests/curation/segmenter_service/test_segmenter_wire_surface.py`. It is dead code (a batch of up
  to 64 images, `docs/design/sam3_full_image_detection_plan.md`). **It is not ported**; the Rust
  service keeps `GET /health`, `POST /segment` and the new `POST /segment/prompts`, and the route
  is deleted with the Python service.
- The segmenter wire is an internal service contract, **not** part of `contracts/`. The dry-run
  estimate is different: `estimated_calls` of the open-vocab reprocess scope **is** in
  `contracts/openapi/curation.json`, so lane 3 changing its meaning touches the contract. Its tests:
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
| What changes | `sam3_backend.py` model calls only; same `main.py`, wire and tests | New `native/op_segment` (library) + `native/op_segmenter` (axum binary), same wire (minus the uncalled `/segment/batch`) + one new route; Python service deleted only after Gate 2 | A new engine branch that segments engine-decoded GPU frames | Export encoder, text encoder and detector; an ensemble or BLS model; a new Triton client |
| Runtime gain | yes | yes | yes | maybe (TensorRT), unmeasured |
| API-shape gain (encode once, N prompts) | yes, with a new route | yes, new route | yes | only with an ensemble that takes image plus N prompts |
| Shell gain | **no** (Python decode, JSON, cv2 stay) | **most** (Rust decode and JSON; base64 over HTTP stays) | **all** (decode once, no HTTP) | partial (gRPC, Triton shared memory) |
| Zero-copy GPU goal | no | no | **yes**, after an upstream device-input API | partial |
| Image | slim Python + numpy + OpenCV + cuBLAS wheel (~1.5 GB est.) | Debian slim + one binary + cuBLAS 13 libs (about 1.2 GB working estimate; the cuBLAS wheel is about 440 MB packed and `libcublasLt` is several hundred MB, so lane 0 reads the unpacked size and fixes one number), same pattern as `docker/frame-engine/Dockerfile` | inside the existing frame-engine image (+ cuBLAS) | inside the Triton image |
| Fits owner direction ("engine goes native", Rust for the image engine) | partly (Python shell) | **yes** | **yes** | yes (Triton) |
| Upstream dependence | threshold API for `min_score < 0.5` | threshold API for `min_score < 0.5` | threshold + device-buffer input + stream/event hand-off + compatible cudarc features | none, but we own the export forever |
| Effort | small | medium (3 routes, a model thread, polygon port, image, compose, installer) | large (engine plan, admission, VRAM budget shared with other branches) | large, and export maintenance on every SAM 3 change |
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

- **Driver and GPU:** the host driver is 620.70.10 on all three GPUs (r580 or newer is required).
  The A6000 is compute capability 8.6, so it loads the sm_80 PTX, JIT-compiled at first load. Upstream
  ships PTX for sm_80 and sm_120 only and its author benchmarked only an RTX 5090. The fused
  head-dim-256 attention needs 99 KB of shared memory per block, "sm_86 and up"
  (`src/cuda/ops.rs`), so the A6000 is at the floor. **Correctness (parity) on sm_86 is the first
  spike result, before any timing.** The JIT time is measured in the container. Cache it with
  `CUDA_CACHE_PATH` on a volume and set `CUDA_CACHE_MAXSIZE` too (the default 256 MB cache can
  evict the JIT results of two 1.8 MB PTX modules under load).
- **cuBLAS 13:** pin one `nvidia-cublas` wheel next to `docker/frame-engine/cuda-pins.txt` (runtime
  13.2.86). cuBLAS versions do not follow the CUDA minor number: PyPI shows `nvidia-cublas`
  13.2.0.9 on 2025-12-05 and 13.3.0.5 on 2026-03-09, while `nvidia-cuda-runtime` 13.2.51 came out
  2026-03-09. So the cuBLAS that ships with CUDA 13.2 is probably 13.3.x, not 13.2.x. Lane 5 reads
  the CUDA 13.2 release notes (cuBLAS component version), pins the version the frame-engine image's
  CUDA line implies, and records the check. Upstream tested 13.0.0 to 13.8.2, so any works.
- **cudarc features in one workspace (checked in the cudarc 0.19.10 source):** `native/Cargo.toml`
  pins `cudarc =0.19.10` with `std, driver, nvrtc, cuda-13020, dynamic-loading`; sam3rs pins the same
  version with `std, driver, cublas, cublaslt, dynamic-loading, cuda-13000`. In cudarc's `build.rs`
  `detect_version_from_feature` returns the first match of a descending list (13.2 wins), and the
  `cfg` gates in `src/driver/sys/mod.rs` and `cublaslt/sys/mod.rs` are monotone "since" gates
  (`any(feature = "cuda-13000", ..., "cuda-13040")`); the only `not(...)` gates are for 11.4 and
  11.5. So both version features on is very likely a harmless superset. The spike's `cargo check`
  confirms it.
  - **Declare the features in the new crate only.** `native/Cargo.toml` says features are chosen
    by each member. Adding `cublas`/`cublaslt` to `[workspace.dependencies]` would switch them on
    for `gpu_frame` and `frame_engine` too (cargo unifies features per workspace).
  - Any change under `native/` rebuilds the frame-engine image (`COPY native`), and a new member
    changes `Cargo.lock` (`--locked`), so lane 2 lands the lock in the same commit.
  - If the check fails, (a2) lives in its own small workspace (`native/op_segmenter/` with its own
    `Cargo.lock`, same toolchain and gates).
  - Option (b) later is a separate clash: ownership. `disable_event_tracking()` is called on
    sam3rs's own context object, while the engine's `Context` wraps its own `Arc<CudaContext>`.
    Option (b) would need upstream to accept a caller context or a matching feature. Not needed now.
- **Triton coexistence:** separate processes and contexts, so the only interaction is contention on
  a shared card. sam3rs never returns freed VRAM to the driver (`gpu.rs`: release threshold
  `u64::MAX`), so its idle footprint equals the worst request it has seen. The idle model unload
  of `deployment_profiles_plan.md` (section 6.2) is an allow-list of Triton models and does not
  touch the segmenter; **there is no unload behaviour and none is planned**. On a shared card the
  documented rule is "stop the service to free VRAM" (`docker compose -p <name> stop segmenter`).
- **Health and readiness:** the segmenter has its own `/health` and a roster row
  (`src/services/detection/segmenter_health.py`), separate from `/ready` and the readiness split
  of `deployment_profiles_plan.md` section 6.6 (Triton models only). Keep the `/health` keys
  exactly `loaded`, `reason`, `status` (the reader checks `body.get('loaded')` and `reason`).
- **Single-GPU footprint:** the segmenter stays opt-in. If the measured peak (including the
  32-prompt case) is around 4-5 GB, the installer floor (12 GB free, one instance below 16 GB) can
  drop. Lane 5 sets it from the measurement, not from upstream's claim, and a short fit-and-run
  check on the 12 GB card is optional and needs a relay all-clear (section 5.5).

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
- **Largest request:** one 32-prompt, 1024-px case (the open-vocabulary ceiling). sam3rs's pool never
  shrinks, so its steady footprint equals the worst request seen.
- Fixed seeds. The image list and prompt list are committed as JSON under `docs/benchmarks/sam3rs/`,
  with the **prompt count per image** so the per-(image, prompt) denominators are fixed. Images are
  not committed.
- The frozen reference output (arm B, polygons included) is committed in the same folder as
  compressed JSON, **capped at 5 MB**. If 500 images times prompts exceeds the cap, the committed
  file carries a seeded sample of 100 images and its sha256, and the full file stays in the
  gitignored `artifacts_local/` tree.

### 5.2 Arms

All arms use the same decoded RGB: decode once with Pillow in the harness and pass raw RGB, so JPEG
decoder differences do not mix into model numerics. Arm F adds the service's own decode.

| Arm | What | Isolates |
|---|---|---|
| A | Current `openprocessor-segmenter` over HTTP `/segment`, instances 1 and 2 | today's end-to-end cost |
| B | Same image, in-process script calling `sam3_backend.segment_images`, as shipped (FP32 weights under bf16 autocast, `sam3_backend.py`) | shell cost (A minus B) |
| B32 | Arm B in true PyTorch FP32 | the numeric reference; B against B32 is the noise floor |
| B+ | Arm B as the best PyTorch can do: `SEGMENTER_COMPILE=1`, instances 2 | a baseline that is not handicapped |
| C | Same image, in-process PyTorch: `set_image` once, then N prompts | API-shape gain without a runtime change |
| D | sam3rs Python package `sam3rs[cuda]==0.4.0`, in process, `bf16`: single prompt, then encode once with N prompts | runtime gain (D vs B, D vs C) |
| D32 | Arm D in `fp32` against B32, 50 images | parity only |
| F (Gate 2, after lane 2) | The Rust segmenter service over HTTP, single and multi-prompt routes, polygons included | the shipped thing |

### 5.3 Metrics

- Latency p50 and p95 per image and per (image, prompt), after 10 warm-ups, over all images.
- Throughput in images/s at client concurrency 1, 2 and 4 (service arms).
- Open-vocabulary pass time per image for 1, 8 and 32 targets.
- Arm F also reports the **CPU time of decode, JSON and mask-to-polygon per image** on its own, so
  a loss in the contour path is visible and not folded into "latency".
- Peak VRAM per process, read **in process through NVML** (`nvmlDeviceGetComputeRunningProcesses`
  or the device used-memory counter at each step), not by sampling `nvidia-smi` every 100 ms. Also
  steady-state after the run, since sam3rs keeps its peak. Compare like with like: for the PyTorch
  arms report `torch.cuda.max_memory_reserved` (the caching allocator holds more than it uses)
  and the CUDA context overhead, next to the NVML figure.
- Host RAM: `VmHWM` from `/proc/<pid>/status`.
- Cold start: container start to `/health` `loaded: true` for the service arms, model load
  (including PTX JIT, with and without a warm `CUDA_CACHE_PATH`) for the library arms. The JIT is
  also measured **inside the container**, not only in the library arm.
- Quality against the Python reference (D vs B, both `bf16`, threshold 0.5):
  - Match detections per (image, prompt) by Hungarian assignment on mask IoU.
  - Report the set agreement F1 (matched at IoU at least 0.9), mean matched mask IoU, score mean
    absolute error, and box corner error as a percentage of the long side.
  - **Borderline handling:** at a hard 0.5 cut, instances near 0.5 flip in and out between
    runtimes. Report F1 twice: all detections, and excluding detections within 0.02 of the
    threshold in either runtime. Report the borderline count separately.
  - **Noise floor:** the same metrics for B (bf16) against B32 (FP32), on the 500-image set.
- Quality against COCO ground truth: mask AP and AP50 (pycocotools) for B and D on the COCO subset,
  plus the mean IoU of GT-matched instances.

### 5.4 Adoption bars

Starting values below. Step 4 of lane 0 measures the noise floor first (quality only, no timing),
then the bars are **fixed and committed before the timing runs**. A starting value may be loosened
only to the measured noise floor, with the reason recorded; it is never changed after seeing speed.

- **Quality, must pass:**
  - Mean matched mask IoU against the Python reference at least 0.98.
  - Set agreement F1 at least 0.97 (the borderline-excluded figure decides; the all-detections figure
    is reported).
  - Score MAE at most 0.02.
  - COCO mask AP within 1.0 point of arm B.
- **And at least one of:**
  - Single-prompt per-image latency p50 at least 1.5x better than B.
  - 8-target open-vocabulary pass at least 1.5x better than **C**, and not worse than B+. This is
    the fair comparison: it credits only the runtime, not the API shape, and does not use a
    handicapped baseline.
  - Peak VRAM at least 30 % lower than B with one instance (NVML, like with like, 32-prompt case
    included).
- **Operational, must pass:**
  - sm_86 correctness first: parity on the A6000 must pass before any timing is taken.
  - Cold start no worse than today.
  - Zero crashes or CUDA errors over the full run.
  - No VRAM growth across repeated runs beyond the first-run peak.

**Two gates use these bars.**

- **Gate 1** (after lane 0) judges arms A to D, the library in process. It decides whether lane 2
  starts. It does **not** decide deletion of the Python service.
- **Gate 2** (after lane 2, section 6) judges arm F, the Rust service end to end, against arms A, C
  and B+ with the same quality and speed bars, polygon work included. Only Gate 2 releases the
  deletion of the Python segmenter, its tests and its image.

If quality passes but neither speed nor memory does at Gate 1, the answer is "not now". The
API-shape gain (arm C) is then taken in the existing Python service as the same
`POST /segment/prompts` route (lane 3's caller change is unchanged), after asking the owner. The
same fallback applies if Gate 2 fails.

### 5.5 Running rules

- **GPU for the spike: GPU 0 or GPU 2, whichever is less loaded at the time, measured then**
  (`nvidia-smi` used memory and `uptime`, both recorded in the spike JSON). Do not decide in
  advance. On 2026-12-05 GPU 2 had about 43 GB of 49 GB in use and GPU 0 about 1.3 GB, which left
  GPU 2 too little for the PyTorch arms at instances 2. Set `CUDA_VISIBLE_DEVICES` and the
  compose `device_ids` explicitly.
- **Optional low-VRAM arm on GPU 1** (RTX 3080 Ti, 12 GB, also sm_86). It is the only card that can
  prove the "12 GB floor" lane 5 wants to lower. **GPU 1 belongs to the OpenTranscribe session. Ask
  first, never assume.** The arm runs only if that session agrees by relay at the time, with an
  explicit all-clear, and only a short fit-and-run check (load, one 32-prompt request at 1024 px,
  peak VRAM). Without the agreement the arm is skipped and the floor stays as it is.
- Require a stated `uptime` load-average ceiling before each timing run (the spike JSON records the
  value and the ceiling), and **interleave the arms ABAB** so host contention does not hit the Python
  arms and the Rust arm unequally.
- Ask the peer session that owns a GPU's load for a window; never stop its containers.
- Timing runs take the host lock in exclusive mode through the project's lock wrapper (`oplock.sh`),
  with holds of about 10 minutes at most, one arm at a time.
- Use `docker compose -p sam3rs-spike` (never the default project name). Bounded waits only, no
  poll loops.

## 6. Lanes, in order

Owner standards that apply throughout:

- **Docs and libraries first.** Every brief starts by finding the documented pattern or library and
  citing the pages read, for the pinned version: sam3rs README, `docs/benchmarks.md`,
  `docs/parity.md`, docs.rs for `sam3rs`, `axum` 0.8, `imageproc`, `thiserror`, the cudarc 0.19.10
  docs. Custom code is justified against them.
- **Rust lanes** (`~/.claude/rules/rust.md`):
  - `cargo fmt`, clippy with `-D warnings`, `cargo deny` (`native/deny.toml`, `allow-git = []`, so
    crates.io releases only).
  - `cargo doc` with broken intra-doc links denied, and `missing_docs` on the public library.
  - `cargo test --workspace --locked` (the lock lands in the same commit as a new member).
  - `#![forbid(unsafe_code)]` in both new crates (sam3rs exposes a safe API; if a crate needs
    `unsafe`, the lane says where and why).
  - No `unwrap` or `expect` outside tests, typed errors (`thiserror` in the library, the
    binary maps them to HTTP), `#[expect(..., reason = ...)]` rather than `#[allow]`.
  - Everything bounded (queue, body, timeout, prompt list), and a graceful-shutdown test.
  - Exact version pins in the `native/Cargo.toml` workspace table for every new dependency
    (`sam3rs`, `imageproc`, `thiserror`, and any image or base64 crate), and the licence check in
    `deny.toml` (imageproc is MIT, allowed). `cudarc` features are declared in the new crate only
    (section 4.1).
- **Docker** (`~/.claude/rules/docker.md`, `tests/test_dockerfile_hygiene.py`): multi-stage, `-slim`
  base, non-root user, every base pinned by `@sha256` digest as `docker/frame-engine/Dockerfile`
  does (tags alone are not enough), Trivy before publishing.
- Licences in `ATTRIBUTION.md` and the image `NOTICE`.
- **Python:** ruff, mypy and the repo ratchets.
- Lanes run light checks only. GPU, compose and integration runs happen in the coordinator's wave.
- One commit per concern, hooks on. Plain names in briefs.

### Lane 0: spike (measure only, no product code)

- **Model and effort:** Sonnet, high effort. Runs in scratch `.claude/tmp/sam3rs-spike/`.
- **Steps, in this order:**
  1. **Fetch the weights and compute our hashes.**
     - Reference arms: `sam3.pt` at our pinned revision, using the token from `.env` without
       reading it.
     - Candidate arm: `model.safetensors`, `vocab.json` and `merges.txt` from the **official**
       `facebook/sam3` at our pinned revision (same token).
     - Compute the sha256 of all three files ourselves from those downloads, and compare each
       with the mirror at `MODEL_REVISION` (and with the Hugging Face API's LFS hashes). The three
       values are the pins lane 5 commits; nothing is read from sam3rs's `fetch-models.sh`.
  2. **Build the candidate arm container:** `python:3.13-slim-trixie` pinned by digest,
     `pip install --require-hashes -r <hashes file>` for `sam3rs[cuda]==0.4.0` (the abi3 wheel
     `cp311-abi3-manylinux_2_28_x86_64`, 3.26 MB) plus `nvidia-cublas` (`>=13,<14`, hashed), non-root,
     no network after install. Separately:
     - `cargo check` sam3rs with our `cudarc` features in a scratch workspace (section 4.1).
     - `cargo package --list -p sam3rs` (or the 0.4.0 crate tarball) shows the PTX blobs, and
       `sources.sha256` verifies.
     - Build the `examples/bench.rs` binary once as a cross-check against the published numbers on
       our card, and check whether `image.rs` has a maximum side.
  3. **Correctness on sm_86 first.** Run the parity check of arm D against B32 on a few images
     before anything else. If parity fails on the A6000, stop and report; no timing is taken.
  4. **Noise floor.** Run the quality metrics for B against B32 (section 5.3) and propose the bars
     from them (section 5.4).
  5. Write the harness `bench_sam3rs.py` (scratch). It runs arms A, B, B32, B+, C, D and D32 over
     section 5.1's data and writes one JSON per arm with section 5.3's metrics.
  6. Run on the less-loaded of GPU 0 and GPU 2 (measured, section 5.5), under the running rules,
     ABAB interleaved. The optional GPU 1 check only with the relay agreement.
- **Output:**
  - `docs/benchmarks/sam3rs/spike_<date>.json` (public data only), the committed image and prompt
    lists, and the frozen arm-B reference (section 5.1).
  - A filled-in section 9 of this file: the numbers, bars met or not, JIT time, the cudarc-feature
    result, the three computed hashes, and the unpacked cuBLAS wheel size.
  - Scratch folder and containers deleted when done. The durable numbers do not live in section 9
    of this plan: lane 6 moves them to `docs/PERFORMANCE.md` (and the research notes) before
    the plan is deleted.

### Gate 1 (coordinator, then owner)

The coordinator compares the spike results with section 5.4 and writes the verdict in section 9.
The owner answers section 8. **Stop here if the bars fail.** Passing Gate 1 starts lane 2 and
lane 5a only. It deletes nothing.

### Lane 1: upstream asks (only with the owner's yes, see question 3)

- **Model and effort:** Sonnet, medium effort.
- Open issues or small PRs on `avencera/sam3rs`, written from public information only. Before any
  PR, read the repo's contribution terms (Apache-2.0 inbound is standard; no CLA was seen).
  - (a) a score threshold per `detect` call, for example `detect_with(&emb, text, boxes,
    DetectOptions { min_score })`. This would make `min_score < 0.5` possible and remove lane 3b.
  - (b) image-only loading that skips the tracker weights, to save VRAM.
  - (c) optional: separate text encoding (`encode_text`, then `detect_with_features`), so a pass
    reuses text features as our Python service does.
  - (d) for option (b) later: `encode` from a caller's device buffer and stream or event.
- We consume only crates.io releases.
- If (a) is not released when lane 3b starts, the 0.5 floor is applied as a product change (question 2).

### Lane 2: the Rust segmenter (adds only)

- **Model and effort:** Sonnet, high effort. Worktree `.claude/worktrees/<lane>`.
- **Depends on:** Gate 1 passed.
- `native/op_segment` (library, no HTTP):
  - **Model holder.** `SegmentModel` owns `sam3rs::Sam3` on one dedicated OS thread, fed by a
    bounded `crossbeam-channel` queue (the workspace already pins `crossbeam-channel`). Reasons: one
    stream, and `Sam3` is not `Sync`. A full queue answers 503 rather than blocking a handler. Load
    with `Sam3::load(dir, 0, precision)`, `default-features = false` (no downloads).
    `CUDA_VISIBLE_DEVICES` picks the GPU.
  - **Threading of masks and contours.** sam3rs hands back masks in one reusable host buffer that
    is reused once the result is dropped, so the contour and `mask_iou` work for a prompt must
    finish, or copy the mask, before the next `detect` on the model thread. The lane states its
    choice in the code docs and the benchmark measures it: (1) contour work on the model thread
    (the GPU idles during it, memory bounded by one mask), or (2) copy each mask and run the
    contour work on a blocking pool (memory bounded by masks times hits). JPEG decode and
    `mask_polygon` are CPU-heavy, so by `rules/api.md` they run on a blocking pool (or the model
    thread), never in the async handler.
  - **Candidate building:**
    - `bbox_norm` = pixel box divided by width and height, clamped to [0, 1], with corners ordered.
      Do **not** port `_bbox_to_norm`'s "max at most 1.0 means already normalized" guess: sam3rs
      boxes are always pixels.
    - Drop degenerate boxes.
    - `mask_iou` = mask area over mask-bbox area (port `_rectangularity`).
    - `mask_polygon`: largest external contour, start at epsilon 0.005 x perimeter, double until 256
      points or fewer, at least 3 points, normalized (port `mask_polygon`). Use
      `imageproc::contours::find_contours` and `imageproc::geometry::approximate_polygon_dp` rather
      than hand-rolling, citing the imageproc docs for the pinned version.
    - **Parity rule (not byte equality).** `imageproc` is not byte-equal to
      `cv2.findContours(CHAIN_APPROX_SIMPLE)` plus `cv2.approxPolyDP` (point order, collinear
      points, closed-curve handling, area measure). The tests compare the **polygon area IoU against
      the Python output at least 0.99**, with at most 256 points and at least 3, on the fixtures.
      Rectangularity is compared exactly. Any wider difference is a finding for Gate 2.
    - Sort by score, apply `min_score` and `max_candidates` (cap 128, as `MAX_CANDIDATES_CAP`).
  - **Multi-prompt:** `segment_prompts(image, &[PromptSpec { text, min_score, max_candidates }])`
    encodes once and runs `detect` per prompt. A prompt that fails inside a multi-prompt call
    reports its own error entry in that call's `results`; the other prompts still return.
- `native/op_segmenter` (binary `op-segmenter`, axum 0.8.9 as in the workspace):
  - `GET /health`: same keys as today (`status`, `reason`, `model`, `device`, `loaded`,
    `instances`, `max_candidates`, `default_min_score`), with `instances` = 1 and `model` =
    `"sam3"`. The keys `loaded`, `reason` and `status` stay exact (`segmenter_health.py` reads them).
  - `POST /segment`: today's request and response bodies, byte for byte in field names.
  - **`POST /segment/batch` is not ported** (section 3.2, no caller).
  - **New** `POST /segment/prompts`: `{crop_jpeg_b64, prompts: [{text_prompt, min_score,
    max_candidates}], return_masks}` returns `{results: [{prompt, candidates}], crop_size,
    elapsed_ms}`, aligned with the request order. Limit the list to 32 prompts, the open-vocabulary
    ceiling.
  - Body-size limit, request timeout, and an `op-segmenter health` subcommand for the compose
    healthcheck (as `op-frame-engine health`).
  - Env: `SEGMENTER_LISTEN_PORT`, `SEGMENTER_LOG_LEVEL`, `SEGMENTER_MODEL_DIR`,
    `SEGMENTER_PRECISION` (`bf16` default). No device string: the GPU comes from the compose
    `device_ids` plus `CUDA_VISIBLE_DEVICES`.
  - **Retired env.** The container's `.env` is loaded wholesale (`env_file`), so an upgraded user
    still has `SEGMENTER_INSTANCES`, `SEGMENTER_SHARED_WEIGHTS`, `SEGMENTER_COMPILE`,
    `SEGMENTER_ENABLE_MASKS` and `SEGMENTER_DEVICE` set. "Delete them, no shims" is not the repo
    rule: those names go into `RETIRED_ENV` in `src/config/retired_env.py`, each with a
    "removed: ..." message, and `contracts/json/retired_env.json` is regenerated by
    `scripts/codegen/retired_env_contract.py`. `op-segmenter` calls the shared list at start-up
    through `native/op_config/src/retired.rs` and refuses to start, naming each name (Python's
    guard runs only at Python entry points, so the Rust service must call it itself). `HF_TOKEN` is
    not retired (other services use it): the compose service simply stops passing it.
- **Tests (red, then green, light only).** The model sits behind a `Segmenter` trait; the "red" is
  a failing test against a stub implementation of the trait, before the real code exists. Each rule
  has its own test:
  - queue full gives 503;
  - unready gives 503 with a reason;
  - `min_score` and `max_candidates` (including the 128 cap);
  - degenerate boxes dropped;
  - bbox clamped to [0, 1];
  - more than 32 prompts refused;
  - the retired-env refusal;
  - graceful shutdown.
- **Golden fixtures.** The shared Python and Rust wire cases follow the repo's existing pattern:
  `contracts/json/segmenter_wire_cases.json`, embedded into the Rust crate and drift-checked, as the
  other `contracts/json/*_cases.json` files are. Polygon and rectangularity cases are generated once
  from the Python functions before they are deleted (synthetic masks: rectangle, L shape, ragged
  edge, more than 256 points) and stored in the same file.
- GPU parity against the Python reference is "pending wave run".

### Gate 2: the Rust service end to end (coordinator wave)

- **Depends on:** lanes 2 and 5a landed. Arm F runs from the lane 5a image through a scratch compose
  under `docker compose -p sam3rs-spike`, with the same data, reference and bars as Gate 1
  (section 5.4), on the less-loaded of GPU 0 and 2, ABAB with arms A, C and B+.
- It measures what Gate 1 cannot: the Rust JPEG decode and JSON, the CPU cost of mask-to-polygon on
  full-resolution masks for 32 prompts with several hits each, the mask-buffer choice (lane 2), and
  polygon-area IoU against Python at least 0.99.
- **Pass:** every quality bar, plus at least one speed or memory bar, plus the operational bars, for
  arm F. **Only a pass releases lane 5b (deletion).** On a fail, the Rust service is shelved
  (lane 3 is unaffected), the decision is recorded in section 9, and the owner is asked whether to
  fix the polygon path or to serve `POST /segment/prompts` from the Python service (arm C).

### Lane 3: callers use the multi-prompt route

- **Model and effort:** Sonnet, medium effort.
- **Depends on:** Gate 1 passed and lane 2 landed (so the route exists). The caller change does not
  depend on which runtime serves the route, so it is not rewritten if Gate 2 fails: the fallback
  serves the same `POST /segment/prompts` from the Python service.
- `src/services/detection/segmenter_http.py`: add `segment_prompts_once` (one call per image, every
  prompt). Outage raises `SegmenterCallError`, as now.
- `src/services/curation/open_vocab_run.py`: replace the per-target `asyncio.gather` fan-out
  (`_segment_target`) with one `segment_prompts_once` call per image. Keep the per-target
  `min_score` and `max_instances` rules on the wire.
- `src/services/curation/reprocess_open_vocab.py` `plan_open_vocab_scope`: calls become photos, not
  photos x targets. **`estimated_calls` is in `contracts/openapi/curation.json`**: its meaning
  changes, so the field description is updated and `make contracts` is run and `contracts/` is
  committed in the same commit.
- **Metrics change meaning.** `OP_OPEN_VOCAB_CALL_SECONDS` (labelled `hit`/`miss`/`error`) and
  `segmenter_latency.observe` move from "per target" to "per image call". The lane names the new
  semantics in the metric help text and the docs, and defines partial failure: a prompt that fails
  inside a multi-prompt call counts as `error` for that target and the other targets keep their
  results; a whole-call outage raises `SegmenterCallError` for the image.
- `segmenter_latency`: model a per-call base cost plus a per-prompt cost. Seed the defaults from
  the lane 0 numbers.
- `docker/test/fake_segmenter.py`: add the new route.
- The region cascade (`scripts/curation/worker/client.py`) keeps `/segment`, since it sends one
  prompt per crop.
- **Tests (red, then green):**
  - Client tests against the shared golden fixtures.
  - An open-vocab run test where the fake records **one call per image** (red on today's code).
  - A dry-run estimate test.
  - A partial-failure test (one prompt errors, the others return).

### Lane 3b: the 0.5 score floor (a product change; only if no upstream threshold option)

- **Model and effort:** Sonnet, medium effort.
- **Depends on:** Gate 2 passed and question 2 answered, and no upstream release of lane 1a.
  Skipped entirely if upstream ships a per-call threshold.
- The Rust service answers 422 for `min_score < 0.5` with a clear message. The same change brings
  the rest of the surface in line, otherwise a saved target with 0.3 passes validation and fails at
  run time:
  - `OPEN_VOCAB_FIELD_RANGES['min_score']` in `src/services/config_store/open_vocab_validation.py`
    becomes `(0.5, 1.0)`. It also feeds `GET /open_vocab/schema`, so the UI slider takes the new
    range from the schema (the lane confirms the frontend slider reads the schema and does not
    hard-code 0.0).
  - Stored targets: a check at activation (and a one-time report at upgrade) that names every
    stored target with `min_score < 0.5`. Activation refuses them with a plain message naming the
    target and the new floor; the installer's upgrade output lists them.
  - `src/routers/curation/_open_vocab_schema.py` help text and the docs (`docs/CURATION.md`, the
    docs-site open-vocabulary page) state the floor.
  - `make contracts`, commit `contracts/` in the same commit (the OpenAPI `minimum 0.0` changes).
  - Tests: validation refuses 0.3 and accepts 0.5 (red first), a stored 0.3 target is reported and
    refused at activation, the schema route reports the new range.
- Shipped defaults are 0.5 already (`DEFAULT_MIN_SCORE`); the cascade sends no `min_score`.
  `confidence_floor` (0.4, the detector's floor) is unrelated.

### Lane 4: integration tests (written by lanes 2, 3 and 5a, run in the wave)

- **Scope.** `tests/live/test_live_open_vocab.py` says "The harness has no segmenter". A live case on
  the Rust service therefore needs a GPU segmenter service in `docker/test/compose.yml` (compose
  service, weights, GPU placement), which is new scope. Lane 4 takes one of two shapes, decided
  by the coordinator at Gate 1:
  - **(i) Coordinator-run script outside the harness** (the default): a script under `scripts/` run
    against the Gate 2 scratch stack, covering the region cascade case, a live open-vocabulary pass
    on the COCO subset, and the parity test below. No change to the live harness.
  - **(ii) Harness extension:** the GPU segmenter service is added to `docker/test/compose.yml` and
    the live tests are written in `tests/live/`, as its own lane with its own review.
- A GPU parity test: Rust service against the frozen arm-B reference JSON from lane 0 (section 5.1,
  public data only), with the section 5.4 quality bars as assertions. It lands with Gate 2.
- The wave runs them on the less-loaded of GPU 0 and 2.

### Lane 5a: the new image (adds only; no compose, installer or deletion changes)

- **Model and effort:** Sonnet, medium effort.
- **Depends on:** lane 2.
- **New `docker/segmenter/Dockerfile`**, modelled on `docker/frame-engine/Dockerfile`. The build
  context is the repo root (`COPY native`); because the root `.dockerignore` excludes `contracts/`,
  the Dockerfile takes the named context the frame-engine uses (`--build-context
  contracts_json=contracts/json`) for the embedded contract files.
  - Stages: a wheels stage copies the cuBLAS 13 libraries from the pinned `nvidia-cublas` wheel
    (`docker/segmenter/cuda-pins.txt`; version chosen as section 4.1 says), then
    `rust:1.100.0-slim-trixie` builds `op-segmenter`, then a `debian:trixie-slim` runtime. Every base
    pinned by `@sha256` digest.
  - Runtime: non-root user, `LD_LIBRARY_PATH`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`,
    `CUDA_CACHE_PATH` and `CUDA_CACHE_MAXSIZE` set.
  - Licence texts at `/usr/share/licenses/` (Apache-2.0 for sam3rs, SAM License for the weights).
- The unpacked image size is measured and replaces the "about 1.2 GB" estimate.

### Lane 5b: switch, delete, installer, release (after Gate 2)

- **Model and effort:** Sonnet, medium effort.
- **Depends on (all must be merged first; this lane rewrites files they own):**
  - **Gate 2 passed** (the deletion release).
  - **`deployment_profiles_plan.md` lane 6** (home layout and one worker image: `Dockerfile`,
    `scripts/release/image_budgets.tsv`, `scripts/lib/image_keys.sh`, `docker-compose.yml`).
  - **`deployment_profiles_plan.md` lane 8** (installer and CLI: `setup-openprocessor.sh` GPU floors
    read from the footprint table, exit code 4, `scripts/lib/cli_gpu.sh`).
  - **The pins part B lane** (`docs/design/v070_rebuild/00_master_plan.md`, order 1,
    `deps/pins-part-b`), which edits `docker/segmenter/requirements.txt` and the root `Dockerfile`;
    this lane deletes that file afterwards, so it must not run first.
  - Lane 5a.
- **Delete (only now):** the `builder-segmenter` and `segmenter` stages from the root `Dockerfile`,
  `docker/segmenter/main.py`, `sam3_backend.py` and `requirements.txt`, and
  `tests/curation/segmenter_service/` (replaced by lane 2's tests).
- **Image budget.** Today the row is `segmenter  ml  1000000000` in
  `scripts/release/image_budgets.tsv` (bytes over its `ml` parent; "a value only goes down"). The new
  image is standalone, so this lane **replaces the row with a standalone row** sized from the
  measured image, which is a different kind of change from lowering a value. The coordinator owns
  and approves that row. The one size figure (section 4) comes from lane 5a's measurement.
- `docker-compose.yml` `segmenter` (the service uses `device_ids ['${SEGMENTER_GPU_ID:-0}']`, memory
  reservation and `start_period: 600s` today):
  - Healthcheck becomes `["CMD", "op-segmenter", "health"]`.
  - `start_period` comes from the measured cold start.
  - New env, minus the retired names (lane 2); `HF_TOKEN` no longer passed.
  - `CUDA_CACHE_PATH` on a volume.
  - Model directory mounted read-only from `${OP_MODEL_CACHE_DIR}`.
- `docker-compose.dev.yml` (the `segmenter` build block, its `target: segmenter` goes) and the
  `Makefile` `dev-up` text that names "curation/segmenter".
- **Installer** (`setup-openprocessor.sh`):
  - Weight fetch of the three files, each verified against **our three pinned sha256 values**
    (lane 0), from the official repo when a token exists, and from the mirror as a documented
    fallback otherwise; a mismatch refuses.
  - **The installer shows the SAM licence and records acceptance** before any fetch (section 2.6).
  - `gated_repos` keeps `facebook/sam3` while the official repo is the default source; the
    `hf_token_available` branch that drops the tier changes only if the owner picks the mirror as
    default (question 1).
  - Segmenter VRAM floor and instance rule from the lane 0 peak (`allowed[segmenter]`, read from the
    footprint table once deployment lane 8 has landed).
  - `scripts/lib/cli_gpu.sh` as the same lane-8 rule requires.
- **Release and CI files:**
  - `scripts/lib/image_keys.sh` (Dockerfile path).
  - `scripts/release/image_budgets.tsv` (above).
  - `scripts/release/build_and_publish.sh`, `images.lock`.
  - `scripts/release/acceptance_run.sh` (the segmenter-tier token wording, about its header and
    `--help`).
  - `scripts/release/trivy-allowlist.txt` (prune the segmenter entries).
  - `.github/workflows/security-scan.yml`: the `segmenter` matrix entry (`target: segmenter`, now a
    different Dockerfile) and the `docker/segmenter/**` path filter.
- **Docs-site pages that name the segmenter:**
  `docs-site/architecture-diagrams/specs/region-cascade.workflow.json`,
  `docs-site/docs/reference/licenses.mdx`, `docs-site/src/data/roadmap.json`,
  `docs-site/docs/configuration/advanced.mdx` (the `SEGMENTER_*` rows).
- `env.template`: delete the `SEGMENTER_*` rows named in lane 2.
- Tests:
  - `tests/test_dockerfile_hygiene.py`, `tests/test_release_build_and_publish.py`,
    `tests/test_env_surface.py`, `tests/config/test_retired_env_contract.py` (the new names).
  - Trivy on the new image before any push.

### Lane 6: docs

- **Model and effort:** Haiku for the mechanical edits. Sonnet for the README, `ATTRIBUTION.md`
  and any licence wording (not mechanical).
- Rewrite `docker/segmenter/README.md` (wire including `/segment/prompts`, sizing from lane 0).
- `docker/segmenter/NOTICE`.
- `ATTRIBUTION.md`, the "Meta SAM 3" section: sam3rs Apache-2.0, weights under the SAM License,
  the mirror and the three hashes, and the derivative-work note from section 2.6.
- `env.template`, `INSTALLATION.md`, `docs/CURATION.md` (the floor, if lane 3b ran).
- The docs-site segmenter page: concise user page, detailed developer page.
- Measured numbers move from section 9 into `docs/PERFORMANCE.md`.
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
| One-month-old crate, one author, quiet since 2026-11-05; 71 crates.io downloads in total, no GPU CI, PR #24 closed unmerged | high | Pin exact versions. Keep sam3rs behind our `Segmenter` trait. Our own GPU parity test (lane 4) guards each upgrade. If it is abandoned, the code is Apache-2.0 and small enough to vendor as a last resort (owner decision). The Python segmenter stays until Gate 2. |
| Never run on Ampere; sm_80 PTX JIT on sm_86; smem-heavy kernels at the floor | medium | Parity on sm_86 is the first spike result, before timing. A failure stops the plan at Gate 1. |
| Gate 1 passes but the shipped service loses on CPU work (decode, JSON, mask-to-polygon on full-resolution masks) | medium | Gate 2 measures arm F end to end before anything is deleted (section 5.4). |
| Kernels regenerate only with a personal fork of experimental cuda-oxide | medium | We consume the checked-in PTX, the spike confirms the published crate contains it and `sources.sha256` verifies, and we record it in the lane 5 SBOM note. We never rebuild PTX ourselves. |
| `min_score < 0.5` not supported | certain today | A product change on the config and contract surface (lane 3b, question 2), or an upstream option first (lane 1a). |
| VRAM held at peak (pool never releases); no idle unload | certain | Budget the 32-prompt peak. Dedicated container. On a shared card, "stop the service to free VRAM". The segmenter is out of the home layouts. |
| cudarc feature clash with our workspace | low (source check says a harmless superset) | The spike's `cargo check` confirms. Features declared in the new crate only. Separate workspace if needed. |
| Weights source: the ungated mirror is one person's account (vanish or change); Meta's access gate is bypassed | medium | Official repo by default with a token; the mirror a documented fallback; three sha256 values we compute pinned in our repo; the installer shows and records the SAM licence. Owner decides (question 1). |
| Licence: port derived from SAM-licensed code | low | Record it in `ATTRIBUTION.md`. It is no worse than shipping Meta's code, as today. |
| JPEG decode differences (score moves of about 0.001-0.005) | low | Measured in arm F against arm D. Accept if the bars hold. |
| Gains smaller than claimed on our workload | medium | The bars are fixed in advance, against a fair baseline (arms C and B+). "Not now" is a valid outcome. |
| Lane 5b collides with deployment-profiles lanes 6 and 8 and the pins lane on the same files | certain | Lane 5b names them as predecessors and starts after they merge (section 6). |

## 8. Owner questions

Six short ones. Answers decide the lanes; the plan says what it does without an answer.

1. **Weights: official repo with a token, or the no-token mirror?** Meta's `facebook/sam3` needs a
   Hugging Face token; a mirror by one person has the same bytes today and needs none. *Recommended:
   the official repo as the default, with the three file hashes computed by us and pinned. The
   mirror stays as a documented fallback behind the same hashes. The installer shows the SAM
   licence and records the user's acceptance either way.* The licence has no clause on mirrors,
   but it is your call whether we rely on a third party's copy as the default.
2. **Is a 0.5 minimum score acceptable as a product change?** The new engine cannot return hits
   scoring below 0.5. Today a saved target may use 0.3. *Recommended: yes, if upstream has no
   per-call threshold when we get there. Every shipped default is 0.5 already. The range, the
   stored-target check, the contracts, the UI slider and the docs change together (lane 3b), and
   no forked copy of sam3rs.*
3. **May we open issues and small PRs on `avencera/sam3rs`?** (A score threshold, image-only
   loading, text-feature reuse, later device input.) *Recommended: yes, written from public
   information only; a threshold option from upstream would remove question 2's change.*
4. **Delete the old Python segmenter once the new one proves itself?** Only after the second gate
   (the shipped Rust service measured end to end) passes. *Recommended: yes, same release, no
   fallback image, per the no-shims rule. The gate and the parity test are the safety net.*
5. **Spike window:** about one hour of exclusive time on whichever of GPU 0 and GPU 2 is less
   loaded then, after the current work is green. *Recommended: yes, arranged with the peer session
   that holds the card.* An optional short fit check on GPU 1 (the 12 GB card) needs the
   OpenTranscribe session's agreement by relay at the time; the plan asks first and never assumes.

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
- Official weights repo and its LFS hashes (Hugging Face API, gated, read with a token in lane 0):
  <https://huggingface.co/facebook/sam3>
- Crate and wheel facts (read 2026-12-05): <https://crates.io/crates/sam3rs> (71 downloads),
  <https://pypi.org/project/sam3rs/>, <https://pypi.org/project/nvidia-cublas/> (release dates),
  PR #24 state: <https://github.com/avencera/sam3rs/pull/24> (closed, not merged)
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

> **Superseded (2026-12-08)** by the v0.8.0 master plan [v080_rust/00_plan.md](v080_rust/00_plan.md), its lane cards
> and [sources](v080_rust/02_sources.md); read those first. Kept as research evidence until deleted.

# A native Rust GPU runtime for every image model: evaluation and migration plan

Status: **open, plan only; the owner answered section 12 on 2026-12-06.** Written 2026-12-06 at the
owner's request. Nothing here is built, and nothing starts until the current regular work is finished
and green. Base: `int/consolidate`. This file is written so that a fresh agent with no memory can run
every lane from it. Paths are relative to the repository root. Line numbers drift, so find code by
symbol.

**How to read the claims.** Every statement carries one of three marks:

- **[E] evidence:** measured or read, with its source and conditions.
- **[P] proposal:** this plan's design or arithmetic. Not measured.
- **[U] unknown:** a lane measures or reads it before anything depends on it.

Sibling-project lessons (section 3.1) are qualitative only: the owner decided that the sibling
project's numbers stay out of this repository for now (answer 9). No numbers from the owner's
unpublished serving repository (ortloom) appear here either. Its lessons are cited through the tracked
[serving trade study](../research/v060_serving_backend_trade_study.md) only.

## 0. Answer in short

**The goal (owner, 2026-12-06):** a fully newly written native Rust kernel runtime with no PyTorch, in
which model load is fast and proper, and GPU memory, container size and storage are all lower, and
processing is faster.

| Question | Answer |
|---|---|
| What would change? | Today the frame engine (Rust) decodes once on the GPU, runs our kernels, and sends every model call over gRPC and CUDA shared memory to Triton, which runs TensorRT plans. The proposal: every image model (detection, segmentation, pose, faces, OCR, embeddings, text towers, the plate models, video) runs **inside the frame engine process on our own kernels**, behind the existing `ModelCalls` seam (`native/gpu_frame/src/model_calls.rs`): host code in Rust, device kernels in Rust (cuda-oxide, PTX committed), GEMMs through cuBLASLt, weights from safetensors, with our own batcher, residency manager and weight store. Video moves from DeepStream to the same runtime with a Rust port of its tracker. SAM 3 comes in through sam3rs. The serving images hold no PyTorch, no ONNX Runtime, no Triton and no DeepStream. [P] |
| Where does TensorRT stay? | Only as the **measured comparison per model family**, and as an in-process fallback for a family where it is measurably faster at equal accuracy (section 7.3). The owner's rule: "use TensorRT only if it is the fastest" (answer 4). [P] |
| Will it be faster? | **The owner expects it; the evidence does not yet show it, so a gate per family decides.** On record, native kernels beat PyTorch pipelines and beat cuDNN and cuBLAS on small convolutions and LSTMs (speakrs, sam3rs, section 3.2). Against a tuned TensorRT plan on CNNs and ViTs there is **no evidence either way** [E: none found]. Our PE engine pass found no TensorRT setting faster than the shipped build, and PE is about 58 % of card time per COCO photo [E, section 2.6]. Each family ships on native kernels unless TensorRT is measurably faster at equal accuracy; each result is recorded in section 13.5. |
| What does it buy even where kernels only tie? | [P, measured by the gates] (1) **Less GPU memory**: one CUDA context instead of two, one resident copy of every shared weight per GPU, activation memory planned exactly by us and shared between models that do not run at once, no TensorRT runtime and its kernel images in device memory. (2) **Fast model load**: safetensors read straight into device memory, no plan deserialization, no per-GPU engine build. (3) **Smaller images and storage**: the Triton image (7.06 GB), the DeepStream image (17.3 GB) and the per-GPU plan builds go away; weights are published once per model, not built per card. (4) **One process per card**, no shared-memory registration, no unload race. (5) **Video without DeepStream's licence limits**, so its numbers can be published. |
| Which runtime approach? | **Option C, hand-written native kernels, as the primary path** (answer 4). TensorRT in process (option A) only as a per-family fallback under the gate. **No PyTorch, no ONNX Runtime, no candle or burn** in the runtime. [P, section 5] |
| Is it straightforward? | **No. It is the largest native project in this repository.** Each model family is new arithmetic that must pass accuracy gates against ground truth and against today's TensorRT outputs. That is why the first milestone is **one model end to end** (YOLO26 small detection, section 9), proven with short tests on existing benchmark images and videos, before anything widens (answer 10). |
| Order | (1) Finish the current work. (2) [sam3rs_plan.md](sam3rs_plan.md) runs as written. (3) Phase N1: the runtime core and YOLO26 small end to end, short tests, the detection family gate. (4) Widen: the rest of the YOLO26 family (seg, pose), YOLO11, faces, embeddings, text towers, OCR, plate models, in parallel lanes, each with its family gate. (5) Residency, weight sharing and the repository API; the engine gate. (6) Triton deleted once every family it serves runs natively or on the in-process fallback, and the engine gate passes (answer 8). (7) Video with the Rust tracker; DeepStream deleted after its gate. (8) SAM 3 inside the engine. (9) Soak and long throughput runs, later. |
| Size, in plain numbers | About 30 lanes. [P estimates] `native/gpu_runtime` 6,000 to 8,000 Rust lines with tests; `native/gpu_models` (architectures) 8,000 to 12,000; `native/gpu_kernels` 5,000 to 8,000; the tracker 3,000 to 5,000; the native video path 8,000 to 12,000, replacing 8,629 lines of C++. The deletions are the Triton image and service, `gpu_frame/src/model_server.rs` with its registration (about 1,340 lines), the IPC export path, the DeepStream engine, the Triton-only Python code the inventory names, and the per-GPU plan builds for every family that ships native. |

## 1. The user's job this serves

A person adds photos and videos, and each one becomes **stored and findable** fast: objects, faces with
their vectors, the frame vector, crop vectors, text, plates, thumbnails. In the workspace, a detector
finds objects, the person labels their own classes cluster by cluster, then trains and promotes a model,
which is served at once. The measure is photo in to stored and findable, on a 48 GB card **and on a 4
to 12 GB home card**. The owner's direction is that every model runs on the GPU from one decode, with no
CPU round trips and no repeated decodes.

The owner wants this both faster and lighter (answer 1). A runtime that only ties on a big card still
serves the job if a small card can hold the whole ingest plan resident instead of staging it. Both are
measured, not assumed.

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
| Plates | `identity_text_reader` (fast-plate-ocr); plate detector planned (the plate-reading plan in `docs/design/`) | Triton, TensorRT | uint8 `[3, 64, 128]` | max 32, delay 2 ms | engine cut plus reader calls (plate plan §2.2) |
| Segmentation | SAM 3 | Python service on PyTorch (`docker/segmenter/`); [sam3rs_plan.md](sam3rs_plan.md) replaces it with a Rust service | host JPEG over HTTP | none | region cascade, open-vocabulary passes |
| Pose | none | none | none | none | none. `model_family_versions_plan.md` keeps pose out of scope |
| Video | YOLO26 (and SCRFD on the face path) through DeepStream `nvinfer`, NvDCF tracker (`native/video_engine/configs/tracker_nvdcf_perf.yml`) | DeepStream 9.2, C++ (`native/video_engine/`), its own TensorRT 10.16 engines | NVDEC NV12 surfaces | K slots, 16 by default | the API's video client (`op.video_engine.v1`) |

Other Triton users that the deletion must cover: model control and readiness
(`src/clients/model_residency.py`, `src/services/models/triton_control.py`, `model_readiness.py`,
`model_wait.py`, `model_unload_guard.py`), the region worker's pool (`scripts/curation/worker/runner.py`),
the bake-off backend `scripts/curation/bakeoff/backends/triton_trt.py`, the trainer's incumbent
comparison (`docker/trainer/incumbent_compare.py`), the export worker's load step,
`export/engine_facts.py` (reads Triton's memory metric), monitoring, and the bench scripts. L0 produces
the full list.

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
  4.1** on the owner's answers 1 and 4, and its gates (section 7) are the measurement that decides
  which filling is deleted.
- Plan 17 §1.3, the fault rule: "A decode or prep fault must not take the models down", kept by having a
  process apart from the model server. An in-process runtime changes this rule; the owner accepted the
  change with the RT6 bar (answer 2, section 6.10).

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

- Triton runs `--model-control-mode=explicit`. `OP_TRITON_PRELOAD` lists the models loaded at start,
  and `OP_TRITON_ON_DEMAND=true` loads every other model on first use through
  `model_residency.ensure_loaded`. The older load-profile setting is retired
  (`src/config/retired_env.py`).
- The footprint table (`src/config/footprint.py`) carries `OP_TRITON_PRELOAD`, `OP_TRITON_ON_DEMAND` and
  `OP_TRITON_IDLE_UNLOAD_S`. The idle-unload tick of deployment §6.2 is
  `op.periodic.model_idle_unload` (`src/services/models/idle_unload.py`).
- Deployment §6.2 records the Triton unload race: Triton documents nothing about requests in flight
  during an unload. Promoted models are therefore never unloaded, and a call that fails because its model
  was unloaded is run once more after the model loads (`model_residency.call_reloading`).

### 2.5 Video and segmenter [E]

- Video, from `docs/research/video_engine.md`: one DeepStream 9.2 process per GPU, K recycled
  `nvurisrcbin` slots, `nvinfer` YOLO26 FP16, NvDCF tracking (`tracker_nvdcf_perf.yml`), stills by the
  object encoder, and a grpc++ contract `op.video_engine.v1`. Its licence forbids publishing DeepStream
  benchmark results, and use "that would cause it to become subject to a FOSS license". The image is
  17.3 GB, built locally only. It holds 1.5 GB of VRAM at 16 slots while idle.
- Tracker choice: run RV6 (`docs/research/video_trackers.md`) scored stage A on 3 Dec 2026. No arm
  passed the purity bar as counted, a hand check put most impure boxes down to judging errors, and the
  decision is pending with the owner. The engine ships NvDCF without ReID today.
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
The first wave attributes it through Triton's per-model statistics (the TensorRT baseline rows of
section 7.3). **For native kernels to make ingest faster, they must beat TensorRT on the PE encoder
(a ViT) above all**; winning on the detector alone moves the full plan by a few per cent at most.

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

What this implies [P]: the weights themselves are small next to these figures (YOLO26 small is about
10 M parameters, ArcFace R50 about 44 M, so tens of MB in FP16). Most of each per-model figure is
TensorRT's runtime, kernel images and activation workspace. That is the memory a native runtime can
remove, and the reason answer 1's "less GPU memory" is a realistic target even where speed only ties.
The parameter counts are **[U]** until L0 reads them from the checkpoints.

## 3. What others proved (evidence, not verdicts)

### 3.1 The sibling project (OpenTranscribe), qualitative lessons only

Read on 2026-12-06 from a local checkout of an unreleased branch. Nothing was run. By the owner's
answer 9, none of its numbers appear here.

- **What they replaced, and with what.** A Python speech stack (CTranslate2 Whisper in Celery, plus an
  ONNX Runtime diarization sidecar) became one native Rust engine per GPU: tonic gRPC plus axum, Python
  as a thin gRPC client. It is built on avencera's public crates (`cudakit`, a driver-only CUDA host
  stack; `speakrs`; `scriptrs`) plus its own decoder crate.
  - Kernels are Rust compiled offline by NVIDIA's cuda-oxide. The PTX and exact-arch cubins are
    committed in artifact crates. GEMMs run through cuBLAS and cuBLASLt, with CUDA graphs.
  - The default image is driver-only.
- **Triton and TensorRT were considered and rejected.** Their reasons: TensorRT's proprietary licence
  beside AGPL; a build per GPU and per TensorRT version; an autoregressive KV-cache decoder that fits
  badly outside TensorRT-LLM; word timestamps; a multi-GB image. *For us:* our models are single-pass
  CNNs and ViTs, so their main technical reason does not transfer. The build-per-GPU, image-size and
  licence points do (answer 3 settled the licence).
- **The lesson on speed.** Swapping the runtime alone did not win; the gain came when preprocessing
  moved onto the device. We already decode and preprocess on the device, so **our native gain has to
  come from the kernels themselves, fusion, memory and serving**, not from moving preprocessing. Their
  small encoders ran faster with CUDA graphs than eagerly, at a cosine to the reference indistinguishable
  from 1. They have no multi-file throughput result yet.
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
  - Mirrored safetensors weights differed from the upstream checkpoint in every layer and were dropped.
    *For us:* convert from the upstream checkpoint ourselves and pin every file by sha256.
  - TF32 was rejected in diarization because it moved a quality metric materially.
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
  - Its kernel split, read 2026-12-06 from its README: "Kernels that cuBLAS doesn't cover are Rust,
    written with cuda-oxide"; they "ship as prebuilt PTX", so building needs no CUDA toolkit or
    cuda-oxide. The `bf16` mode uses BF16 tensor-core GEMMs with FP32 accumulation and a fused
    flash-attention kernel; an `fp32` mode is the parity reference.
  - Weights: Meta's official checkpoint as safetensors, downloads pinned to a commit and checked by
    sha256.
  - **This is the template for this plan's kernel layer** (section 6.3).
- **No avencera crate is a serving layer** (dynamic batching, multi-model residency, model
  management). The only scheduling is speakrs's in-process queue. 10 of the org's 52 repositories were
  checked.

### 3.3 Our own earlier serving evidence (tracked)

- [Trade study](../research/v060_serving_backend_trade_study.md) §3.7, §9, §10:
  - The same TensorRT kernels run whichever server drives them.
  - Triton's ONNX Runtime backend collapsed to 11 to 15 img/s against about 300 for the TensorRT plan
    (cuDNN plan rebuild per new batch shape). *For us:* plan every kernel and workspace per batch shape
    at load, never per request.
  - The winning feature of a custom engine is decode-once crop fan-out, which our frame engine now has.
- A lesson from the owner's earlier serving work, carried here as a requirement: start the batching timer
  at the oldest queued request and never extend it. The Triton docs promise that "no request waits
  longer than" the delay. A burst must not push the batch out.

## 4. The state of the options (official docs, read 2026-12-06)

| Option | Facts | Source |
|---|---|---|
| cuda-oxide (device kernels in Rust) | NVlabs. A custom rustc codegen backend plus `cargo oxide`, compiling Rust "ahead of time, Rust → PTX"; the driver compiles the PTX for the card. Shared memory and barriers are covered. Tensor-core (mma) support is **not documented [U]**. Status: "an early-stage research project", "Expect bugs, incomplete features, and API breakage". Pinned toolchain Rust 1.99.1 (our workspace is 1.100). Apache-2.0. | <https://github.com/NVlabs/cuda-oxide> |
| cuBLASLt | Matrix multiply with fused epilogues (bias, activation), FP16 and BF16 tensor-core paths with FP32 accumulation, heuristics per shape. cudarc 0.19.10 wraps it (feature `cublaslt`). Its size in the image is **[U]** (N1a measures). | <https://docs.nvidia.com/cuda/cublas/index.html>, <https://docs.rs/cudarc/0.19.10> |
| safetensors | The Rust crate reads the format zero-copy from a memory map; header with names, dtypes, shapes and offsets. Apache-2.0. | <https://docs.rs/safetensors/latest/safetensors/> |
| TensorRT from Rust (the fallback only) | No maintained TensorRT 10/11 binding on crates.io. `tensorrt-rs` 0.3.0 (2020) covers TensorRT 5 to 7; `easy-tensorrt-sys` covers 8.6 and is stale; `kornia/tensorrt-rs` v0.1.0 is a hand-written C bridge for 10.x, git-only. The runtime steps: `createInferRuntime`, `deserializeCudaEngine`, `createExecutionContext`, `setTensorAddress`, `setInputShape`, `enqueueV3(stream)`. | <https://crates.io/crates/tensorrt-rs>, <https://github.com/kornia/tensorrt-rs>, <https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html> |
| TensorRT thread safety and memory | Context: one per thread; "Multiple contexts from the same engine may run concurrently in different threads." `kUSER_MANAGED` plus `setDeviceMemoryV2()` lets the caller "share it between multiple contexts that are not running concurrently". `IGpuAllocator` "may not cover every allocation path". | <https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html> |
| CUDA faults (applies to any in-process runtime) | Sticky CUDA errors: "The only safe software-only recovery is to terminate and restart the inference process." | same page |
| TensorRT portability and size | "By default, TensorRT engines are only compatible with the type of device where they were built". Full runtime about 2 GB, lean runtime about 500 MB (10.x guide; **[U] for 11.5**). | <https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html>, <https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/installing-tensorrt/installing.html> |
| ONNX Runtime (`ort`) | `ort` 2.0.0-rc.15 wraps ONNX Runtime 1.31, still a release candidate. The TensorRT EP partitions graphs and falls back to CUDA or CPU for unsupported nodes. Rejected (section 5). | <https://docs.rs/ort/latest/ort/>, <https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html> |
| candle, burn | candle: CUDA and cuDNN features, YOLOv8 and CLIP examples. Issue #942 reports YOLOv8 at about 55 ms against about 7 ms on ONNX Runtime CUDA (2023 to 2024, may be outdated). burn: CubeCL backends and ONNX-to-Rust codegen. Neither has TensorRT-class evidence for our models, and both are general frameworks where the owner asked for our own code (answer 4). | <https://github.com/huggingface/candle>, <https://github.com/tracel-ai/burn> |
| cudarc 0.19.10 (our pin) | Driver, NVRTC, cuBLAS, cuBLASLt, cuDNN, cuFFT, NCCL and more; CUDA 11.4 to 13.4; dynamic loading. No NVDEC or NPP. | <https://docs.rs/cudarc/0.19.10> |
| NVDEC from Rust | Several young crates: `shiguredo_nvcodec` (dlopen, decode and encode), `singe-nvdec`, `oxideav-nvidia`, `nvidia-video-codec-sdk` (cudarc 0.16.4). Our nvJPEG pattern (symbols resolved at run time with `libloading`) applies to `libnvcuvid` too. | <https://github.com/shiguredo/nvcodec-rs>, <https://docs.rs/singe-nvdec-sys>, <https://lib.rs/crates/nvidia-video-codec-sdk> |
| DeepStream trackers (the port's reference) | NVIDIA's Gst-nvtracker page documents the NvSORT, NvDeepSORT and NvDCF algorithms and every config key the shipped `tracker_nvdcf_perf.yml` sets. **[U]: not read in this pass; V0 reads it and the DeepStream licence's reverse-engineering clause.** | <https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html> |
| nvImageCodec, NPP, CV-CUDA | nvImageCodec 0.8.0 has a C API. NPP is a C API for resize and colour, no NMS. CV-CUDA 0.19.0 is Apache-2.0, no Rust bindings. Plan 17 §3 rejected them for our kernels on parity grounds, and that still holds. | <https://docs.nvidia.com/cuda/nvimagecodec/release_notes_v0.8.0.html>, <https://docs.nvidia.com/cuda/npp/index.html>, <https://github.com/CVCUDA/CV-CUDA> |
| Triton batching semantics to reproduce | `preferred_batch_size`; `max_queue_delay_microseconds` ("no request waits longer than"); `preserve_ordering`; `priority_levels` with a default level; queue policy (`max_queue_size`, timeouts); instance groups; explicit model control. | <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html>, `.../model_configuration.html`, `.../model_management.html` |
| config.pbtxt in Rust | `prost-reflect` 0.16.5 `DynamicMessage::parse_text_format` (feature `text-format`) parses protobuf text format against a descriptor. `protox` is already in the workspace. | <https://docs.rs/prost-reflect/latest/prost_reflect/struct.DynamicMessage.html> |

## 5. Architecture options and the choice

| | A: TensorRT plans in process from Rust | B: ONNX Runtime (`ort`) with the TensorRT EP | C: hand-written native kernels per model (speakrs, sam3rs style) |
|---|---|---|---|
| Model files | the `.plan` files `export/` builds today, per GPU | ONNX plus the EP's own engine cache, a second build path | safetensors, published once per model; our own architecture code |
| Output parity with today | same plan: bit-identical expected | a new engine: a new parity pass per model | new arithmetic: accuracy gates per family against ground truth and against TensorRT outputs |
| Speed potential | equal to Triton's kernels, minus serving overhead | at best equal, with partition risk | wins on record against PyTorch and against cuDNN and cuBLAS on small layers; **against TensorRT on CNN and ViT: unproven** (section 0) |
| Memory | TensorRT runtime and kernel images per model stay | as A plus ONNX Runtime | only our kernels, the weights once per GPU, an exact activation plan |
| Load | plan deserialization; a plan per GPU and TensorRT version | as A, plus EP cache | safetensors into device memory; PTX compiled once per card by the driver and cached |
| Effort | medium | medium, plus the version lag | very large: each family is new code, which is why one model goes first |
| Image | TensorRT runtime libraries | ONNX Runtime plus TensorRT | cuBLASLt plus our PTX |
| Licence | TensorRT runtime in the AGPL process | MIT ONNX Runtime plus TensorRT | NVIDIA's CUDA libraries only (answer 3's permission) |

**Choice: C is the primary path; A is a per-family fallback under the gate.** [P] The first version of
this plan chose a hybrid with A for every TensorRT family. That changes because the owner asked for our
own Rust code throughout, with TensorRT only where it is the fastest (answer 4), and for no PyTorch and
lower memory, image size and storage (the goal and answer 1).

- **Every image family uses C:** detection (YOLO26 and YOLO11, promoted user models, the plate
  detector), segmentation and pose heads of the YOLO26 family, faces, OCR, embeddings, text towers, the
  plate reader, the video detector, and SAM 3 through sam3rs.
- **The evidence stays honest, as a gate.** Native kernels beating TensorRT on CNNs and ViTs is unproven
  (section 3). So every family is measured against its TensorRT plan, which exists today and costs only
  a harness to time. **A family ships on native kernels unless TensorRT is measurably faster at equal
  accuracy** (section 7.3). On such a loss the family gets one optimization lane; if TensorRT still
  wins, that family runs its plan in process through the shim of section 6.9 (option A), and the
  result is recorded in section 13.5. Triton goes either way.
- **B is rejected:** a second build path and partition risk for no gain, a version lag, a
  release-candidate crate, and not our own code.
- **candle and burn are rejected:** general frameworks with no evidence at TensorRT's level for our
  models; the owner asked for our own code.
- **NVIDIA math libraries are allowed where measured faster than our own kernel**: cuBLASLt for GEMMs
  from the start (sam3rs and speakrs do the same), cuDNN only per layer on a recorded measurement, since
  it adds hundreds of MB to the image **[U size]**. Everything else, including the model graphs, the
  memory planner, the batcher and all non-GEMM kernels, is ours.

**Revisit conditions:**

- A family's fallback to TensorRT is revisited whenever its native kernels change; the gate row is
  rerun.
- B is reconsidered only if neither C nor A can serve a needed model.

## 6. The design (proposal)

### 6.1 Crates and boundaries [P]

| Crate | Holds | Never holds |
|---|---|---|
| `native/gpu_frame` (general, existing) | Unchanged roles. Keeps the `ModelCalls` trait. Loses `model_server.rs` and the IPC export path at the photo switch (lane P1a). | runtime scheduling |
| `native/gpu_kernels` (general, **new**, outside the cargo workspace) | Device kernel sources in Rust for cuda-oxide (`src/*.rs`), any kernel cuda-oxide cannot express as CUDA C (`cuda/*.cu`, each with the reason recorded in section 13.6), and the committed build output `ptx/<kernel>.ptx` plus `ptx/MANIFEST.json` (source sha256 per kernel, toolchain versions). Built by `scripts/native/build_ptx.sh`, never by `cargo build` (cuda-oxide pins its own toolchain, section 4). | host code |
| `native/gpu_runtime` (general, **new**) | The device memory layer (`mem/`: weight store, scratch arena, governor); the safetensors loader (`weights/`); the PTX module loader with the embedded `ptx/` (`kernels/`); typed launch wrappers, one per kernel, and the cuBLASLt wrapper (`ops/`); the memory planner (`plan/`); the batcher and runners (`sched/`); residency (`residency/`); the model repository reader (`repository/`: the `config.pbtxt` subset, `model.json`, hashes); the `ModelCalls` filling `InProcess`; per-model metrics; the TensorRT shim loader `trt/` **only if a family's gate needs it** (section 6.9) | any architecture, wire or branch type of the product |
| `native/gpu_models` (general, **new**) | One module per architecture, written against `gpu_runtime::ops`: `yolo/` (YOLO26 and YOLO11 backbone, neck and heads: detect, segment, pose), `scrfd/`, `iresnet/` (ArcFace), `ppocr/` (det and rec), `vit/` (PE vision, shared transformer blocks), `text/` (PE text, MobileCLIP text), `mobileclip/` (image tower), `identity_text/`; plus FP32 host reference forwards of each block for tests | wire or branch types; kernel source |
| `native/gpu_track` (general, **new**) | The tracker port (section 6.13): Kalman filter, association, track lifecycle with shadow tracking, the NvSORT-equivalent, then the NvDCF-equivalent visual tracker (its GPU kernels live in `gpu_kernels`) | video decode |
| `native/frame_engine` (product, existing) | Branches and kernels unchanged; the front gains tensor-model `ModelInfer` and repository answers (section 6.7); settings; the video service in phase V | model arithmetic (it goes through `gpu_models`) |

The dependency direction is `frame_engine` to `gpu_models` to `gpu_runtime` to `gpu_frame`;
`gpu_track` depends on `gpu_runtime` only. Lane N1a adds a cargo-metadata layering test
(`native/gpu_runtime/tests/layering.rs`): no general crate depends on `frame_engine`, only
`gpu_runtime` loads PTX or library symbols, and `gpu_models` never calls the driver directly. A
pre-commit hook (`scripts/codegen/check_ptx_fresh.py`, new) fails when a kernel source's sha256 differs
from `ptx/MANIFEST.json`, in the same way the contract-drift hooks work. When the owner publishes the
general GPU crates (plan 17 N3), these go with `gpu_frame`.

### 6.2 Weights, model files and conversion [P]

- **Format:** each model version is `models/<name>/<version>/model.safetensors` plus
  `models/<name>/<version>/model.json`: architecture id, scale, input shape, class names (class identity
  is the name, never an index), precision per tensor, the sha256 of the weights file, and the sha256 of
  every tensor (for sharing, section 6.6). `models/<name>/config.pbtxt` stays the serving configuration
  (batching, section 6.5), so there is one serving config before and after the switch.
- **Conversion runs where the source framework already lives, never in the serving image.** A converter
  per family under `export/weights/` (`yolo.py`, `scrfd.py`, `arcface.py`, `ppocr.py`, `pe.py`,
  `mobileclip.py`, `identity_text.py`) reads the upstream checkpoint (PyTorch `state_dict` names where the
  source is PyTorch; the ONNX initializers where the source is Paddle, **[U]** whether their names are
  stable enough, L0 reads them), folds batch norm into the preceding convolution, writes safetensors
  and `model.json`, and records the upstream file's sha256. It runs in the `model-export` image. Lesson
  of section 3.1: weights come from the upstream checkpoint, pinned by sha256, never from a mirror.
- **Promoted user models:** the trainer (which has PyTorch) writes `model.safetensors` and `model.json`
  at promotion through the same `export/weights/yolo.py`, instead of handing an ONNX to the plan build.
  The YOLO module is parameterized by scale and class list, so a promoted model is a manifest, not new
  code.
- **Publication:** the shipped weights are published once per model release as safetensors, with
  hashes in a tracked manifest. An install downloads them; no plan is built per GPU. This replaces the
  per-GPU build path for every family that ships native, which removes the export image from the
  install for those families (deployment question 3 is affected, section 11).
- **Reference outputs:** the same converters write FP32 reference outputs of the source framework for a
  few public images per model (`export/weights/reference.py`) into
  `artifacts_local/native_runtime/reference/<model>/`, with a tracked hash manifest
  (`tests/native/reference_manifest.json`). These are the accuracy references of section 7.2.
- **Trust:** the engine loads weights only from the model repository mount, and refuses a file whose
  sha256 differs from `model.json` (fail closed: the model is not ready, and the reason names both
  hashes).

### 6.3 The kernel layer and the model families [P]

**Rules for every kernel** (sam3rs's pattern, section 3.2):

- Activations NHWC in FP16 with FP32 accumulation, which matches today's FP16 plans; an FP32 mode of
  every kernel is the parity reference.
- Batch norm folded at conversion; bias and activation fused into the producing kernel's epilogue
  (cuBLASLt epilogues for GEMMs, our epilogue for convolutions).
- Every kernel has a host FP32 reference in Rust, a tolerance in
  `native/gpu_kernels/tolerances.toml`, and a planted-defect test that must fail by at least 2x the
  tolerance.
- Kernel and workspace choices are fixed per batch shape **at load**, never per request (section 3.3).
  Per layer, the convolution path (our implicit GEMM, our direct or depthwise kernel, a 1x1 as a
  cuBLASLt GEMM, or cuDNN where recorded) is chosen by a timed sweep at first load on that card and
  cached next to the PTX cache (`CUDA_CACHE_PATH`), keyed by card, driver and weights hash.
- CUDA graphs per batch size and model, adopted only on a measured gain (RT8).
- Tensor-core convolutions need `mma` instructions. Whether cuda-oxide emits them is **[U]**; N1a's
  first task is to find out. If it cannot, those kernels are CUDA C under `gpu_kernels/cuda/`, compiled
  offline to PTX by the same script, and recorded in section 13.6. This is still our own code.

**Shared building blocks, one implementation each** (the full op list per model is **[U]**: L0 reads
each model's operator histogram from its ONNX):

| Block | Used by |
|---|---|
| Convolution (3x3, 1x1, depthwise, strided), fused activation (SiLU, ReLU, PReLU, hard-swish, GELU) | YOLO, SCRFD, ArcFace, PP-OCR, MobileCLIP image, plate reader |
| GEMM (cuBLASLt, bias and activation epilogues) | every transformer block, 1x1 convolutions, heads |
| Attention (one fused kernel, flash-style, as sam3rs), layer norm, softmax, rope | PE vision and text, MobileCLIP, YOLO attention blocks (C2PSA and its YOLO26 successor), PP-OCR rec (SVTR) |
| Upsample, pooling (SPPF max-pool), concatenation as views into one buffer | YOLO, SCRFD, PP-OCR det |
| Decode kernels: boxes (YOLO26 one-to-one head, no NMS), NMS (YOLO11), mask assembly (segment head), keypoints (pose head), top-k | detection, segmentation, pose |

**The YOLO26 family shares one backbone and one set of kernels** [P]:

- `gpu_models/src/yolo/` holds one backbone and neck, parameterized by scale (n, s, m, l, x, depth and
  width multipliers as the upstream model definition) and class list, and three heads:
  `head_detect.rs` (one-to-one, NMS-free), `head_segment.rs` (detect plus mask coefficients and the
  proto branch, assembled by the mask kernel), `head_pose.rs` (detect plus keypoints, decoded by the
  keypoint kernel). YOLO11 reuses the blocks it shares and adds its own head (distribution focal loss
  decode plus the NMS kernel).
- **Adding a head is small:** one head module, its decode kernel and its tests; the backbone, neck and
  every other kernel are unchanged. That is what makes segmentation and pose "trivial to add" (answer 6).
- Code is shared across the family; **weights are shared only where they are identical.** The upstream
  detect, segment and pose checkpoints are trained separately, so their backbones differ. One forward
  through one backbone feeding several heads is possible only for heads trained on a frozen shared
  backbone, which is a trainer option for later, not part of this plan.

**Per family:**

| Family | Architecture module | Pre-processing (ours, on the GPU) | Post-processing | Notes |
|---|---|---|---|---|
| Detection (YOLO26, YOLO11, promoted, plate detector) | `yolo/` | `prep.cu` letterbox from the decoded frame, written straight into the batch slot | decode kernel; host `settle` (Rust) | **the first model: YOLO26 small** (section 9) |
| Segmentation, pose (YOLO26) | `yolo/` heads | as detection | mask assembly, keypoint decode | built and gated in the runtime; product routes for pose are not added now (answer 6) |
| Faces (SCRFD, ArcFace) | `scrfd/`, `iresnet/` | letterbox, `faces_warp.cu` | anchors and NMS (Rust, finish pool); alignment (`nalgebra`) | post-processing already ported in N1b of plan 17 |
| OCR (PP-OCR det, rec) | `ppocr/` | `prep.cu`, `ocr_warp.cu` | DB boxes, Clipper offset, CTC (Rust) | dynamic shapes: the memory plan is per shape bucket; batches form only among equal shapes |
| Embeddings (PE 336/224, MobileCLIP 256) | `vit/`, `mobileclip/` | `prep.cu` squares | L2 norm | PE is about 58 % of card time per COCO photo: the family that decides whether ingest gets faster |
| Text towers (PE text, MobileCLIP text) | `text/` (shares `vit/` transformer blocks) | tokens from the API | none | served through the engine's KServe front (section 6.7) |
| Plate reader | `identity_text/` | engine cut, resize to 64x128 | arg-max | opt-in group (plate plan) |
| SAM 3 | sam3rs (`native/op_segment`) | HWC RGB kernel from the device frame (phase S) | polygons | sam3rs plan first, as a separate service |
| Video detector (YOLO26, SCRFD) | the same modules and the **same resident weights** as photos | NVDEC NV12, then `planes_to_rgb.cu`, `orient.cu`, `prep.cu` | the Rust tracker (section 6.13) | phase V |

### 6.4 Frames on the GPU, end to end [P, built on E]

```text
photo bytes (gRPC Bytes, no copy)
  -> nvJPEG lane: host entropy phase, device IDCT, colour, orientation   -> DeviceFrame (frame pool)
  -> round-1 kernels (prep.cu, orient.cu, colour.cu) write model inputs
       into a batch slot the runtime leased for this call (no gather copy)
  -> runtime batcher closes the batch -> the model's forward on the runner's stream
       (our kernels and cuBLASLt; activations from the scratch arena; weights from the weight store)
  -> outputs: small tensors device to host into pinned staging (boxes, vectors of 1,024 floats)
  -> host post-processing already ported and parity-tested (settle, SCRFD NMS, DB/Clipper, CTC)
  -> round-2 kernels on the SAME DeviceFrame (crop squares, face warp, OCR line warp) -> next model calls
  -> finish pool: crop JPEGs (libjpeg-turbo), renditions (nvJPEG encode) -> response

video (phase V): demux -> NVDEC -> NV12 device surfaces -> planes_to_rgb.cu, orient.cu, prep.cu
  -> the same runtime and the same resident detector -> tracker (Rust) -> stills by nvJPEG encode
SAM 3 (phase S): DeviceFrame -> HWC RGB kernel -> sam3rs encode from a device buffer -> masks, polygons
```

Rules:

- **No branch code changes.** The in-process filling takes the same `InferCall` (slices, names, shapes,
  deadline) and returns the same `OutputTensor`s. Writing straight into a batch slot changes only how
  the filling hands out slices.
- **The slice-release rule is kept exactly:** a slice returns only after its writer's stream was waited
  for and the call ended. Cross-stream event waits replace host waits where measured (RT8).
- During the gating period the filling is `Routed`: models listed in `OP_FRAME_ENGINE_NATIVE_MODELS` go
  to `InProcess`, the rest to today's `ModelServer`. `Routed` and the Triton filling are deleted at the
  photo switch (plan 17's rule for two fillings).

### 6.5 The batcher: Triton's semantics, the subset we use [P]

Per model, from its `config.pbtxt`:

| Triton field | Runtime behaviour |
|---|---|
| `max_batch_size` | batch cap; the memory plan is made for every preferred size and the cap at load |
| `dynamic_batching.preferred_batch_size` | when a runner is free, dispatch the largest preferred size that is queued; else up to max (Triton docs) |
| `max_queue_delay_microseconds` | the timer starts at the oldest queued request and is **never extended**; a full or preferred batch leaves at once |
| `priority_levels`, `default_priority_level` | three classes: interactive (route calls), ingest, background (reprocess, backfill). Strict priority at dispatch, FIFO within a class. The class comes from the photo's plan route (the API already sends the route key) |
| `default_queue_policy.max_queue_size`, timeouts | bounded queue; overflow answers `RESOURCE_EXHAUSTED` (a new `CallError` variant `Overload`); a request whose deadline passed is dropped before dispatch |
| `instance_group.count` | runners, each with its own stream and OS thread |
| `instance_group.gpus`, `kind` | one process per card, as plan 17 §2.1; `KIND_CPU` refused (no CPU filling) |
| dynamic dims | per-request shapes; a batch forms only among equal shapes (the shape is the fairness key) |
| `model_warmup` | at load, one batch per preferred size on zero inputs (this also runs the convolution sweep of 6.3 on a cold cache), before the model reports ready |
| version directories | `<name>/<version>/`, the highest version; `MODEL_VERSION` seeds as today |
| not built (L0 confirms unused) | ensembles, BLS, sequence batcher, response cache, rate limiter |

- Runners are plain OS threads fed by bounded `crossbeam-channel` queues, the same pattern as the
  decode, launch and finish pools (plan 17 §2.1).
- Every job runs under `catch_unwind`.
- Dropping a call's future cancels it before dispatch. After dispatch, its outputs are discarded.

### 6.6 Residency, VRAM and weight sharing [P]

- **One resident copy of shared weights per GPU** (answer 1). The weight store is content-addressed:
  every tensor is keyed by the sha256 recorded in `model.json`. A model holds references to tensors, and
  identical tensors across models (for example, if PE's 336 and 224 encoders share their transformer
  weights, **[U]**, L0 hashes them) are resident once. The detector photos and video use is one model,
  one copy. Unload drops references; a tensor leaves memory when its last reference does.
- **Activation memory is planned exactly.** We own the graph, so `gpu_runtime::plan` computes each
  model's activation liveness per batch shape and packs it into the fewest bytes. The scratch arena has K
  slots sized to the largest plan among resident models, K = `OP_FRAME_ENGINE_SCRATCH_SLOTS` (new) from
  the footprint table. K = 1 serialises models on a tiny card; on a 48 GB card K equals the number of
  runners.
- **States:** absent, loading, ready, draining, unloaded. Calls hold a reference count; unload waits for
  the count to drain, bounded; new calls to a draining model load it again. This removes the Triton
  unload race. The rule that promoted models are never unloaded is kept unchanged at first, and the
  owner may relax it later.
- **Budget (the sibling's governor pattern):**
  - Usable bytes are the card's total (NVML), minus the memory other processes hold, minus
    `OP_FRAME_ENGINE_VRAM_RESERVE_MIB` (new).
  - The engine's own pool, region and nvJPEG bytes (plan 17 §2.3), the weight store and the scratch
    arena are one ledger, extending `gpu_frame::budget`'s `DeviceCap`.
  - A load beyond budget is refused with `RESOURCE_EXHAUSTED` and a reason. Nothing over-commits.
  - With no TensorRT, every device allocation is ours, so the ledger is exact. The GPU tier still
    asserts it against NVML's per-process figure.
- **Load path:** `model.safetensors` is memory-mapped, copied through pinned staging to the weight
  store (tensors already resident are skipped), then warmed up. RT5 bars the time.
- **Policy stays where it is:** the preload list and on-demand loading come from the footprint table;
  the idle-unload policy (deployment §6.2) stays in Python and talks to the engine through the KServe
  repository API (section 6.7); the home GPU sequencer (deployment §6.4) unloads through the same API.
- **One GPU (homelab):** the engine is the only resident model process. vLLM, the segmenter service and
  the trainer share the card through the existing sequencer. The governor rereads NVML at every load.
- **Several GPUs:** one engine per card with the same model repository. The API's router spreads photos
  and text queries across ready engines.

### 6.7 The engine's KServe front for tensor models and model control [P]

The front already answers `ServerLive`, `ServerReady`, `ModelReady`, `ModelMetadata` and `ModelInfer`
for `frame_engine`. Lanes N5 and N8 add:

- `ModelInfer` for tensor models whose inputs are not pictures: the text towers, plus any raw-tensor
  caller L0 keeps. The binary tensor layout is the same as Triton's.
- `RepositoryIndex`, `RepositoryModelLoad`, `RepositoryModelUnload`, `ModelConfig`, and a subset of
  `ModelStatistics` (inference count, execution count, last inference, queue and compute durations).
  This is what `tritonclient` calls for readiness, loading, idle unload and the model status UI.
- Every other KServe call keeps answering `UNIMPLEMENTED`.

This is the standard KServe v2 protocol the engine already serves, not a compatibility layer. Python
keeps `tritonclient` as its KServe client library. Callers change only the address. The contract
generator (`scripts/codegen/export_api_contracts.py`, `contracts/json/frame_engine_v1.json`) gains the
new calls and their statuses.

### 6.8 Model repository [P]

- `models/<name>/config.pbtxt` is read for the subset of section 6.5 through `prost-reflect` text
  format, against the vendored `model_config.proto` that `native/gpu_frame/proto/` already carries. A
  field that is set and outside the subset refuses the model (fail closed). A golden test parses every
  tracked `models/*/config.pbtxt`. `platform: "tensorrt_plan"` becomes a native platform value per model
  as its family switches (L0 names the value the configs will carry).
- `trt_engine_batch.tsv` and the GPU profiles keep their batch caps.
- **Changed at the photo switch (lane P1b):** the export worker's load step targets the engine's
  `RepositoryModelLoad`; `export/engine_facts.py` reads the engine's per-model device bytes
  (`op_frame_engine_model_device_bytes`, new) instead of Triton's `nv_gpu_memory_used_bytes`.

### 6.9 The TensorRT fallback (built only if a family's gate needs it) [P]

If any family ends its gate on TensorRT (section 7.3), lane T1 builds the old option A inside
`gpu_runtime`, and nothing else changes for the other families:

- `native/gpu_runtime/shim/trt_shim.{h,cpp}`: a C ABI of about 15 functions over TensorRT 11's C++
  interfaces (runtime create and destroy; engine deserialize; IO tensor name, mode, dtype, shape and
  profile shape; `getDeviceMemorySizeV2`; context create with `kUSER_MANAGED`, `setDeviceMemoryV2`,
  `setTensorAddress`, `setInputShape`, `setOptimizationProfileAsync`, `enqueueV3(stream)`; an error
  recorder; library version), built as `libop_trt_shim.so` in the image's build stage and loaded at run
  time with `libloading`, so the crate builds and its tests run without TensorRT or a GPU.
- The plan's enqueue memory comes from the same scratch arena; its weights are outside the shared weight
  store (TensorRT owns them), which the family's memory row records.
- A test asserts the engine image's TensorRT version equals `requirements-export.txt`; a plan built by
  another version, or whose sha256 differs from `export/engine_facts.py`'s record, is refused at load.
- If no family needs it, T1 is never built and no TensorRT ships.

### 6.10 Faults [P; rule change accepted, answer 2]

- In process, decode, our kernels and the models share one CUDA context. **A sticky error takes the
  models down with the decode.** The safe recovery is to terminate and restart the process (section 4).
- The engine already treats the lost-context codes (plan 17 §1.3) by refusing work with `UNAVAILABLE`,
  turning readiness false and exiting non-zero. The new cost is the restart: the preload set reloads.
  Fast load (section 6.6) keeps that window short.
- New kernels can fault in new ways, so every GPU test tier runs under `compute-sanitizer` (memcheck and
  racecheck) on the short sets before a family's gate.
- The bar is RT6 (section 7.4). The API's retries and the jobs' `model_wait` cover the window.
- A non-sticky failure (a launch error reported for one call) fails that call's photos with
  `model_error`, as today.

### 6.11 Metrics [P]

- Per model: `op_frame_engine_model_inference_count`, `_exec_count` (mean batch visible),
  `_queue_seconds`, `_compute_seconds`, `_device_bytes`, `_load_seconds`, `_loads_total` and
  `_unloads_total` by cause (all new).
- Engine-wide: `op_frame_engine_scratch_slots_busy`, `op_frame_engine_weight_store_bytes` and the
  shared-tensor count, and the governor's ledger.
- At the photo switch, the Grafana dashboards, `monitoring/prometheus.yml` and the bench readers move
  off Triton's `nv_inference_*` names. Triton's names are not imitated.

### 6.12 Settings and images [P]

- **New settings:**
  - `OP_FRAME_ENGINE_NATIVE_MODELS` (the models `Routed` sends to `InProcess`). It exists only during the
    gating period and is retired at P1a.
  - `OP_FRAME_ENGINE_MODEL_DIR` (the repository mount), `OP_FRAME_ENGINE_VRAM_RESERVE_MIB`,
    `OP_FRAME_ENGINE_SCRATCH_SLOTS`.
- **Retired at P1a** (into `src/config/retired_env.py` with "removed:" messages, and refused by the
  engine through `native/op_config/src/retired.rs`): `OP_FRAME_ENGINE_TRITON_URL`,
  `OP_FRAME_ENGINE_TRITON_CHANNELS`, `OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS`,
  `OP_FRAME_ENGINE_TRITON_DEVICE_ID`, `OP_FRAME_ENGINE_TRANSPORT`; the footprint table's
  `OP_TRITON_PRELOAD`, `OP_TRITON_ON_DEMAND` and `OP_TRITON_IDLE_UNLOAD_S` become `OP_MODEL_PRELOAD`,
  `OP_MODEL_ON_DEMAND` and `OP_MODEL_IDLE_UNLOAD_S` (new); `OP_TRITON_URL`, `OP_TRITON_HTTP_URL`,
  `OP_TRITON_MODEL_REPO` and `OP_TRITON_IMAGE` per the L0 inventory.
- **Images:** `docker/frame-engine/Dockerfile` gains the cuBLASLt runtime library from a pinned NVIDIA
  wheel (unpacked in a build stage, as the image already does for NVRTC and nvJPEG), the embedded PTX,
  and `CUDA_CACHE_PATH` on a volume so the driver's PTX compile and the convolution sweep happen once per
  card. No PyTorch, no ONNX Runtime; TensorRT only if T1 is built; cuDNN only if a recorded layer needs
  it. RT7 compares the size with today's engine plus Triton images. At P1a the Triton image, its release
  rows (`scripts/release/image_budgets.tsv`, `scripts/lib/image_keys.sh`, `images.lock`, the
  security-scan matrix) and its Trivy allow-list entries go.

### 6.13 Video (phase V) [P]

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
4. **The tracker port** (answer 5: find the equivalent, or rebuild it in native Rust):
   - No open tracker is NvDCF; NvDCF exists only inside DeepStream. The port is written from NVIDIA's
     published Gst-nvtracker documentation (algorithm stages and config keys) and the papers it builds
     on (SORT, DeepSORT, discriminative correlation filters), with black-box output comparison. **No
     disassembly or decompilation of DeepStream binaries**; V0 reads the licence clause and records it.
   - `gpu_track` mirrors the config keys the shipped `tracker_nvdcf_perf.yml` sets (for example
     `maxShadowTrackingAge`, `minTrackerConfidence`, `probationAge`), so today's values carry over and
     `native/video_engine/src/core/track_state.cpp`'s expiry rule ports with them.
   - **V2a, the shared core and an NvSORT-equivalent:** Kalman state, cascaded association, track
     lifecycle (tentative, active, shadow, terminated). Host Rust.
   - **V2b, the NvDCF-equivalent:** the correlation-filter visual tracker on the GPU (feature
     extraction and FFT correlation as kernels in `gpu_kernels`, cuFFT through cudarc if measured
     faster), on top of V2a's association. This is the parity target, since NvDCF is what ships.
   - **Parity tests against today's tracker output on existing videos:** lane V2-cap adds a capture
     option to the current engine's batch CLI (`native/video_engine/src/cli/batch_main.cpp`) that writes,
     per frame, the detections that enter the tracker and the tracker's targets (id, box, state,
     terminated list) as JSONL under `artifacts_local/native_runtime/tracker_capture/` (private by the
     DeepStream licence). The Rust tracker replays the **same detections** on the same decoded frames,
     so detector differences do not enter the comparison. The tracks are compared with the RV6 scorer's
     `motmetrics` method (`scripts/research/video/trackers_eval.py`), treating DeepStream's tracks as the
     truth, and also scored against RV6's own judged truth (section 7.5).
5. **Stills:** `gpu_frame`'s nvJPEG encoder on the device frame, at RV5's cadence.

The native video engine shares the resident detector with photos: one model in memory instead of two
runtimes' copies. Its numbers can be published, which DeepStream's licence forbids.

### 6.14 SAM 3 (phase S) [P]

[sam3rs_plan.md](sam3rs_plan.md) runs first, as written: the spike, Gate 1, the `native/op_segment`
library and the `op-segmenter` service, Gate 2. Phase S is that plan's "option (b)". Its start
conditions are kept: (a2) shipped, an upstream device-buffer input, cudarc features resolved, and
framing still a large share. Phase S also needs **this plan's photo switch done**, so that the engine
owns its VRAM ledger.

`native/op_segment` is reused unchanged. The engine adds a branch that converts the device frame to HWC
RGB on the GPU. The `op-segmenter` service and its image are deleted only after phase S passes the sam3rs
plan's Gate 2 bars inside the engine.

### 6.15 What is out of scope [P]

- Product routes and storage for pose and segmentation masks: the runtime runs and gates the whole
  YOLO26 family, but wiring pose into the product waits for its own plan (answer 6).
- A CPU tier (deployment question 1 was answered "no CPU mode now").
- Training and the bake-off evaluator's PyTorch path; vLLM.
- Porting the existing preprocessing kernels (`native/frame_engine/kernels/*.cu`) to Rust: they are
  ours, parity-tested and unchanged by this plan.
- New precisions: INT8 failed its gates, and FP8 and FP4 do not exist on Ampere. BF16 is a kernel option
  only where a family's accuracy row shows it is free.

## 7. Gates

### 7.1 Data and running rules

- **Short tests first** (answer 10). Every row in phases N and V runs on existing benchmark sets, in
  holds of about 10 minutes, until the runtime works end to end. Long soak and throughput runs come
  later (section 7.6).
  - Photos: `scripts/datasets/manifests/coco_va_200.json` (first rows), the COCO 2,000 pin
    (`coco_bench_2000.json`, and the engine's 1,702-photo list), the Commons high-resolution 500
    (`commons_hires_500.json`), a fixed 200-photo slice of set P.
  - Per family: COCO-Text 400 (OCR); LFW (`lfw.pin.json`), CALFW, CPLFW and WIDER FACE (faces, as plan 17
    N1b); the retrieval baseline (`docs/benchmarks/retrieval_baseline`); the plate plan's public set
    (`oi_plates_300.json`); COCO val 2017 masks and keypoints for the segment and pose heads.
  - Video: a fixed 10-clip slice of set V (`scripts/datasets/manifests/video_set_v.json`) first; the
    91 judged clips of RV6 at the video gate.
- **Set P** numbers may be published, and its source may not.
- **Timing:**
  - Timing runs take exclusive holds on GPU 0 or GPU 2, whichever is less loaded, measured and recorded.
  - Holds go through the host lock wrapper (`oplock.sh`), about 10 minutes each.
  - Arms (native against TensorRT) run ABAB-interleaved in the same hold.
  - The load average is recorded at start and end, against a stated ceiling.
  - Compose runs use `docker compose -p native-runtime-<row>` only.
  - GPU 1 (12 GB) is used for short fit checks only with the sibling session's all-clear by relay
    (answer 7).
- **Bars** are committed before any timing run. A starting value may be loosened only to a measured noise
  floor (the TensorRT-against-TensorRT spread in the same hold), with the reason recorded. It is never
  changed after seeing speed.
- **Evidence clause of plan 17 §5:** set, hardware, versions (commit, image digests, the sha256 of every
  weights file, PTX manifest and plan), exact command, the remaining bound, raw files under
  `artifacts_local/native_runtime/<phase>/`, and summaries in section 13 and
  `docs/benchmarks/native_runtime/`.

### 7.2 Correctness per kernel and per model

- **Kernel tier:** every kernel against its FP32 host reference within `tolerances.toml`, at several
  shapes including odd sizes; every planted defect fails by at least 2x the tolerance. Runs on CPU for
  the reference half in lanes; the GPU half in the coordinator's short holds, failing (never skipping)
  when the GPU is missing.
- **Model tier:** each model's FP32 mode against the source framework's FP32 reference outputs
  (section 6.2): maximum and mean absolute error per output within the model's tolerance; its FP16 mode
  against the same references, recorded.
- **Sanitizer:** the model tier passes `compute-sanitizer` memcheck and racecheck at batch 1 and 8.

### 7.3 Family gate: accuracy, and native against TensorRT [P starting values]

Each family is judged on its own, in the order of section 9. Both arms run in the same engine, the
TensorRT arm through today's Triton filling (`Routed`), so the only difference is the runtime.

| Family | Ground truth (native must meet) | Agreement with the TensorRT plan |
|---|---|---|
| Detection, promoted models, plate detector | COCO val mAP 50-95 not below the plan's by more than 0.3 point | share of photos whose detections match (same class, IoU at least 0.9) at least 0.98 |
| Segmentation, pose (YOLO26) | COCO val mask and keypoint mAP not below the upstream published values by more than 0.5 point (no TensorRT plan exists for them today) | none |
| Embeddings | retrieval baseline recall@10 not below the plan's by more than the two-run difference | minimum cosine at least 0.999 per vector on the short sets, so vectors already stored stay comparable; a miss means the family does not switch until fixed, never a silent mix |
| Faces | LFW, CALFW, CPLFW and WIDER FACE AP not below the plan's by more than the two-run difference | face boxes matched at IoU 0.9 at least 0.98; embedding minimum cosine at least 0.999 |
| OCR | COCO-Text strict F1 not below the plan's by more than the two-run difference | identical text share at least 0.98 |
| Text towers | same top-50 on the retrieval baseline queries | minimum cosine at least 0.999 |
| Plate reader | plate plan evaluation not below | identical reads at least 0.99 |

**Speed rule (answer 4).** Per family, in the same hold: GPU time per batch at batch 1, 8 and the
family's largest preferred size (CUDA events on our side, Triton's `compute_infer` on the other), and
engine photos/s for the plan the family belongs to (F for detection and the frame encoder, C for the
crop encoder, full for the rest), on the short COCO and set P slices.

- **TensorRT is "measurably faster"** when both its GPU time per batch and the plan's photos/s beat
  native by more than the TensorRT-against-TensorRT spread.
- **Native ships** when it meets the ground-truth bar and TensorRT is not measurably faster. A native
  arm that is faster is recorded as the gain.
- **On a loss:** one optimization lane for that family (fusion, the convolution path per layer, CUDA
  graphs, layout), then one rerun. If TensorRT is still measurably faster, the family runs its plan in
  process through T1 (section 6.9).
- **Memory** per family (weights plus its scratch plan against Triton's per-model figure) is recorded,
  and judged at the engine gate.
- Every family's decision, with its rows, goes into section 13.5.

### 7.4 Engine gate (N-adopt; decides the photo switch) [P starting values]

| Id | Measure | Bar |
|---|---|---|
| RT1 | photos/s, plans F, C and full, COCO and set P slices, best of 32, 64 and 128 in flight | not below today's Triton path by more than the spread; the goal is faster (answer 1), and the gain is recorded |
| RT2 | engine host CPU per photo (cgroup) | not above Triton's engine plus the Triton process's CPU per photo |
| RT3 | device memory | (a) the standard model set: peak of the engine alone **below** engine plus Triton, target at least 15 % below (answer 1); (b) the `tiny` set all resident on a card held to 3.2 GiB free, and on GPU 1 with the all-clear: measured and reported; the footprint table's staged default changes only on a pass (deployment §6.3 rule) |
| RT4 | interactive latency: one `/detect` photo, idle and while ingest runs at 32 in flight | reported; idle p50 not worse |
| RT5 | cold start to ready with the preload set, cold and warm `CUDA_CACHE_PATH` | warm: below today's Triton ready plus engine ready ("model load is fast", the goal); cold: reported |
| RT6 | faults | 50 kills at 32 in flight with no lost job; an injected sticky error exits 1 and the engine is ready again within 30 s on the standard preload set; unload of an idle model under load with zero failed calls |
| RT7 | images and storage | the engine image is smaller than today's engine plus Triton images; the install's model storage (weights against plans) is reported |
| RT8 | CUDA graphs, event waits | each adopted only on at least 3 % photos/s or 10 % host CPU, with the family rows unchanged |

**Adoption:** every family decided in section 13.5, plus RT1, RT2, RT3(a), RT5, RT6 and RT7. On a
failure the photo switch waits, Triton stays, the failing row goes back to one lane as code work, and the
next wave reruns it. If the native path cannot pass after that, the owner decides with the rows in hand.

### 7.5 Video gate (V-adopt; decides DeepStream's deletion) [P starting values]

- Tracker parity on replayed detections (section 6.13), 10-clip slice first, then RV6's 91 clips: IDF1
  of the Rust tracks against DeepStream's at least 0.95; ID switches not above DeepStream's.
- Against RV6's judged truth, by RV6's method: purity, coverage and tracks per appearance **not worse
  than NvDCF's** on the same clips (paired bootstrap), whatever the owner decides on RV6's open purity
  case.
- Detection agreement on sampled frames against DeepStream's `nvinfer`: F1 at least 0.97 (this
  comparison stays private by DeepStream's licence).
- Video hours per wall hour not below DeepStream's, and VRAM per slot not above (private comparison;
  the native numbers alone are published).

### 7.6 Soak and long throughput (later)

After the photo switch and before the release that ships it: hour-class soak runs on the full public
sets and set P, multi-GPU throughput, and long video runs. Not needed to get the runtime working
(answer 10); a red here goes back to one lane like any other.

## 8. Migration order and deletion schedule [P]

| Step | What | Deleted at this step |
|---|---|---|
| 0 | current regular work finished and green | none |
| 1 | sam3rs plan: lane 0 spike, Gate 1, lanes 2 to 5a, Gate 2, lane 5b | the Python segmenter (sam3rs lane 5b) |
| 2 | N1: runtime core plus YOLO26 small end to end; wave NW1 (short tests); detection family gate | none |
| 3 | widen: N2 to N7 in parallel, wave NW2, a family gate each; optimization lanes for any loss; T1 only if a family still loses | none |
| 4 | N8: residency, weight sharing, governor, repository API; wave NW3; engine gate N-adopt | none |
| 5 | P1, the photo switch | **Triton entirely**: `Dockerfile.triton`, the `triton-server` service, `gpu_frame/src/model_server.rs` and `model_server/registration.rs`, the IPC export of `region.rs` (if L0 finds no other user), `Routed` and `OP_FRAME_ENGINE_NATIVE_MODELS`, Triton-only Python per the L0 table, Triton metrics in dashboards, the per-GPU plan build for every family that shipped native (and with it `trt_build_settings.py` entries and `.plan` handling for those families). **Only after every family Triton serves runs native or on the T1 fallback, and N-adopt passed** (answer 8) |
| 6 | phase V: V0, V2-cap, V1, V2a, V2b, wave VW, Gate V-adopt, V3 | **DeepStream**: `native/video_engine/` (C++), `docker/video-engine/`, the DeepStream image, its licence notes. Only after V-adopt passed (answer 8) |
| 7 | phase S (sam3rs option b), under the sam3rs plan's start conditions | the `op-segmenter` service and image, after its gate inside the engine |
| 8 | soak and long throughput (section 7.6) | the export image's TensorRT toolchain, if no family uses T1 (a separate small lane on measured sizes) |

## 9. Lanes, in order

Standards for every lane:

- **Docs and libraries first:** the brief names the official pages read for the pinned versions
  (cuda-oxide, cuBLASLt, cudarc 0.19.10, safetensors, tonic 0.14.9, prost-reflect 0.16.5, the Triton
  batcher pages, the upstream model definitions of the family, the NVDEC programming guide, the
  Gst-nvtracker page).
- **Rust gates of plan 17 §3.1:** `cargo fmt`, clippy `-D warnings` with the workspace lints, `cargo doc`
  with warnings denied, `cargo test --workspace --locked`, `cargo deny` (crates.io only). The PTX
  freshness hook for `gpu_kernels`.
- **`unsafe`** only in `gpu_runtime/src/kernels/` (launches), `gpu_runtime/src/mem/`, `trt/ffi.rs` if
  built, and `nvdec/ffi.rs`, each block with a SAFETY note. Exact pins in `native/Cargo.toml`. The lock
  lands in the same commit.
- **Light checks only in lanes** (unit tests, CPU references, red then green, hooks on touched files).
  GPU, compose and timing runs belong to the coordinator's short holds; lanes list them as owed.
- **Docker rules:** multi-stage, slim, non-root, bases pinned by digest, Trivy before any push. Licences
  go in `ATTRIBUTION.md`.
- One commit per concern, hooks on. Model: Sonnet high for runtime and kernel lanes; a kernel lane that
  fails twice moves to Opus.

| Lane | Model, effort | Depends on | Adds or changes (files) | Tests (light) |
|---|---|---|---|---|
| **L0** inventory (doc lane, runs beside N1) | Sonnet, low | none | Fills section 13.1: every Triton caller (`rg -l -i "triton" src scripts docker native export tests docs-site monitoring`), classified; every model's real callers (is the FP32 face pair still called?); Triton features used (the "not built" row of 6.5); each model's operator histogram and parameter count from its ONNX (the `onnx` package in the export image); tensor hashes across models (do PE 336 and 224 share weights?); the plate detector's architecture; the Paddle initializer names; the native `platform` value for `config.pbtxt` | none |
| **N1a** runtime core and kernel toolchain | Sonnet, high | none | `native/gpu_kernels/` (cuda-oxide sources, `cuda/`, `ptx/`, `MANIFEST.json`, `tolerances.toml`), `scripts/native/build_ptx.sh`, `scripts/codegen/check_ptx_fresh.py` and its hook; `native/gpu_runtime/{Cargo.toml, src/lib.rs, src/mem/, src/weights/, src/kernels/, src/ops/, src/plan/, src/sched/, src/repository/}`, `tests/layering.rs`; `CallError::Overload` in `native/gpu_frame/src/model_calls.rs`; `native/Cargo.toml` (members, exact pins: `safetensors`, `prost-reflect`, cudarc feature `cublaslt`). First task, recorded in section 13.6: whether cuda-oxide emits the `mma` instructions a tensor-core convolution needs | kernel CPU references and planted defects; safetensors loading and hash refusal; memory planner on toy graphs; batcher with a fake clock (preferred sizes, timer never extended, priority, bounded queue `Overload`, expiry, equal-shape batches, cancellation, panic isolation); `config.pbtxt` goldens |
| **N1b** YOLO26 small end to end: model | Sonnet, high | N1a interfaces (can start beside it) | `native/gpu_models/src/yolo/{mod,blocks,backbone,neck,head_detect}.rs` and the kernels it needs; `export/weights/{yolo,reference}.py`; the converted `yolo26_small` weights and `model.json` in the model repository layout | block-level FP32 host references; manifest parsing; converter unit test on a tiny synthetic checkpoint |
| **N1c** YOLO26 small end to end: engine | Sonnet, high | N1a, N1b | `native/gpu_runtime/src/filling.rs` (`InProcess`, `Routed`); `native/frame_engine/src/{main,settings,health,metrics}.rs` (`OP_FRAME_ENGINE_NATIVE_MODELS`, model dir, reserve, scratch slots; readiness; metrics of 6.11); `docker/frame-engine/Dockerfile` and `cuda-pins.txt` (cuBLASLt, PTX, cache volume); `env.template` | stub-runtime engine tests (`native/frame_engine/src/stub*.rs` pattern): the same answers through both fillings; settings refusals |
| **NW1** short wave (coordinator) | coordinator | N1a to N1c merged | Kernel and model tiers (7.2) on GPU; YOLO26 small through the engine on `coco_va_200`, the COCO pin, the set P slice and stills of the 10-clip set V slice; the TensorRT baseline rows for **every** model in the same holds (Triton `ModelStatistics`, which also attributes the 9 ms of section 2.6); the detection family gate. At most three 10-minute holds | section 13.2, 13.5 |
| **N2** YOLO family widened | Sonnet, high | NW1 green | `yolo/head_segment.rs`, `yolo/head_pose.rs`, the YOLO11 head and NMS kernel, mask and keypoint kernels; the trainer's promotion step writes safetensors (`docker/trainer/`); the plate detector if L0 finds it is a YOLO | head-level references; promoted manifest round trip |
| **N3** faces | Sonnet, high | NW1 green | `gpu_models/src/{scrfd,iresnet}/`; `export/weights/{scrfd,arcface}.py` | block references |
| **N4** embeddings | Sonnet, high | NW1 green | `gpu_models/src/{vit,mobileclip}/` (attention kernel); `export/weights/{pe,mobileclip}.py` | block references; rope against the shipped channel permutation |
| **N5** text towers and the tensor front | Sonnet, high | N4 | `gpu_models/src/text/`; `native/frame_engine/src/front/` tensor `ModelInfer`; contract generator and `contracts/json/frame_engine_v1.json`; `tests/native/` contract test with `tritonclient` against the stub engine | contract test red then green; `make contracts-check` |
| **N6** OCR | Sonnet, high | NW1 green | `gpu_models/src/ppocr/` (det, rec; shape buckets); `export/weights/ppocr.py` | block references; shape-bucket planning |
| **N7** plate reader | Sonnet, medium | NW1 green | `gpu_models/src/identity_text/`; `export/weights/identity_text.py` | block references |
| **NW2** family wave (coordinator) | coordinator | N2 to N7 merged | 7.2 and the family gates of 7.3 for every family, short sets | section 13.5 |
| **N-opt-<family>** (only on a loss) | Sonnet, high, Opus if it fails | NW2 | that family's kernels and layer plan | as the family lane |
| **T1** TensorRT fallback (only if a family still loses) | Sonnet, high | the rerun | section 6.9 | stub FFI tests; version and hash refusal |
| **N8** residency, sharing, repository API | Sonnet, high | NW1 green | `native/gpu_runtime/src/residency/`, content-addressed weight store in `mem/`, governor; `native/gpu_frame/src/budget.rs` (one ledger); the front's repository index, load and unload, `ModelConfig`, statistics subset | state machine; drain before unload; budget refusal; shared tensor refcounts; NVML injected |
| **NW3** engine wave (coordinator) | coordinator | N8 and the family decisions | the RT rows of 7.4, short holds; RT3(b) on a card held to 3.2 GiB free and on GPU 1 with the all-clear; fault rows | Gate N-adopt in section 13 |
| **P1a** photo switch: engine, compose, installer, release | Sonnet, medium | N-adopt; deployment lanes 4, 6 and 8 merged | `docker-compose.yml` and `docker-compose.dev.yml` (no `triton-server`; the engine mounts the model repository), the other overlays, `setup-openprocessor.sh`, `openprocessor`, `scripts/lib/{cli_gpu,config,gpu,image_keys,footprint}.sh`, `scripts/release/*`, `images.lock`, `.github/workflows/security-scan.yml`, weights download in the installer; delete `Dockerfile.triton`, `gpu_frame/src/model_server.rs` and `model_server/`, `Routed`, the region IPC export, the retired settings of 6.12 in `src/config/retired_env.py`, `scripts/lib/retired_env.sh` and `contracts/json/retired_env.json` | compose, installer and release tests; guard test `tests/test_no_triton.py` (`git grep` finds no Triton server path outside `CHANGELOG.md` and `docs/design/`) |
| **P1b** photo switch: Python callers | Sonnet, medium | P1a | per the L0 table: model control and readiness to the engine address; `export/engine_facts.py`; the export worker's load; bake-off backend and trainer incumbent comparison; dashboards; bench readers; test fakes (`docker/test/fake_triton.py` goes; the engine stub serves) | offline suite targets named by L0 |
| **P1c** docs and licence | Haiku (mechanical), Sonnet (architecture pages) | P1a | `CLAUDE.md`, `docs/ARCHITECTURE.md`, `INSTALLATION.md`, `docs/PERFORMANCE.md` (numbers from section 13), docs-site engine, sizing and model pages, `ATTRIBUTION.md`, `CHANGELOG.md`; the AGPL section 7 permission text for NVIDIA's CUDA libraries (answer 3), shown to the owner before any push | docs checker |
| **V0** video spike | Sonnet, high | P1 merged | Scratch: NVDEC through `libnvcuvid` on set V's codecs into device NV12; demux coverage; VRAM per slot; reads the Gst-nvtracker page and the DeepStream licence clause on reverse engineering | section 13.4; Gate V0 |
| **V2-cap** tracker capture | Sonnet, medium | V0 | the capture option in `native/video_engine/src/cli/batch_main.cpp` (section 6.13) and its C++ test | the engine's existing replay tests |
| **V1** video sources in the engine | Sonnet, high | Gate V0 | `native/gpu_frame/src/nvdec/{mod,ffi,session}.rs`; `native/frame_engine/src/video/{slots,demux,sampling,stills,service}.rs` serving `op.video_engine.v1`; compose service points at the engine image | slot admission, seek-resume, refusal codes, rotation; all with a stub decoder |
| **V2a** tracker core and NvSORT-equivalent | Sonnet, high | V0 | `native/gpu_track/src/{kalman,assoc,lifecycle,config,sort}.rs` | replay tests in the pattern of `native/video_engine/tests/core_replay.hpp`, ported; config keys read from `tracker_nvdcf_perf.yml` |
| **V2b** NvDCF-equivalent | Sonnet, high, Opus if it fails | V2a | `native/gpu_track/src/dcf/`, its kernels in `gpu_kernels` | kernel references; replay on captured fixtures (owed GPU rows) |
| **VW** video wave (coordinator) | coordinator | V1, V2a, V2b, V2-cap | the bars of 7.5, 10-clip slice first | Gate V-adopt |
| **V3** video switch | Sonnet, medium | Gate V-adopt | delete `native/video_engine/`, `docker/video-engine/`, DeepStream notes in `ATTRIBUTION.md`, `OP_VIDEO_DETECTOR_PRECISION` if unused; keep `docs/research/video_engine.md` as a dated record; compose and installer | guard test |
| **S1** SAM 3 in the engine | Sonnet, high | sam3rs plan done; its "later" conditions; P1 | per [sam3rs_plan.md](sam3rs_plan.md) "Later, separate plan: option (b)" | per that plan |
| **SOAK** (coordinator, later) | coordinator | P1, and V3 for video | section 7.6 | soak rows in section 13 |

## 10. Risks and unknowns

| Risk | Likelihood | What we do |
|---|---|---|
| Native kernels are slower than TensorRT on CNNs or ViTs, above all on PE | medium-high (no evidence either way; TensorRT is tuned, and our PE pass found no faster setting) | the per-family gate, one optimization lane, then the T1 fallback for that family; the memory, load and image gains do not depend on winning |
| cuda-oxide is an early-stage research project, and its tensor-core support is undocumented | high | PTX committed, so a cuda-oxide break never breaks our build; CUDA C for any kernel it cannot express (section 13.6); N1a finds out first |
| Numerics drift: new arithmetic changes boxes, vectors or texts | certain, small if done right | FP32 references, tolerances, planted defects, ground-truth bars; vectors at minimum cosine 0.999 so stored vectors stay comparable |
| Scope: each family is new code | high | one model end to end first, then parallel family lanes with one wave; families gated independently |
| Loss of process isolation: one sticky error restarts decode and models together | low frequency, high cost | RT6; fast load; the sanitizer tier; the API's retries and `model_wait` |
| The memory gain is smaller than hoped | low-medium | per-family memory rows from NW1 on; RT3(a) is a bar |
| The tracker port misses NvDCF's behaviour | medium-high | replay on identical detections, RV6 truth, NvSORT-equivalent as the first step; DeepStream stays until V-adopt passes |
| DeepStream's licence limits the comparison | certain | comparisons stay private; no disassembly; V0 records the clause |
| A Triton feature in use is missed | medium | L0 before the switch; the front answers `UNIMPLEMENTED` for the rest, so a missed caller fails loudly in a wave |
| Licence of NVIDIA libraries in the AGPL process | settled in principle (answer 3) | one section 7 permission text, drafted in P1c, shown to the owner before a push |
| cudarc pre-1.0; sam3rs young, one author | medium | exact pins; the trait seams; sam3rs behind its own plan's gates |
| Shared host load makes timings noisy | high | exclusive holds, ABAB, load ceilings, spread-based bars |
| Over-reading the sibling project's or avencera's wins | medium | section 3: those wins are against PyTorch or on small layers, and the sibling's came from device preprocessing, which we already have |

## 11. No write-then-rewrite: overlaps with current work

| Current or planned work | Effect of this plan | Decision |
|---|---|---|
| Deployment lane 4 (Triton idle unload), lane 2 footprint table | The engine answers the same KServe repository API, so the tick carries over with an address change; the `OP_TRITON_*` names are renamed at P1a | proceed as planned |
| Deployment question 3 (publish ONNX; first boot builds plans in the export image) | Families that ship native publish safetensors and need no build at install | **flag:** do not grow the first-boot plan build beyond what ships before P1; publish the safetensors next to the ONNX from N1 on |
| Export work on TensorRT build settings (`export/trt_build_settings.py`, new plan builds) | Becomes the comparison arm, then goes for every family that ships native | keep to fixes only; no new TensorRT tuning lanes |
| sam3rs lane 2 (`native/op_segment` plus `op-segmenter`) | `op_segment` is reused by phase S | proceed as planned |
| Plate plan lanes (engine cut plus reader calls) | engine-internal; the plate models become native families N2 and N7 | proceed |
| Video engine (C++, chapter 14) and RV6 | replaced in phase V; RV6's scorer and truth become the tracker's gate | **flag:** keep new C++ video features minimal; put contract changes in the proto, which phase V keeps |
| Plan 17 decision 4.1 and fault rule §1.3 | reopened and changed (answers 1, 2 and 4) | record in the decision register when this plan closes |

## 12. Owner questions and answers

All ten were answered by the owner on 2026-12-06, together with the goal sentence of section 0 and
the scope "every image model (detection, segmentation, pose, faces, OCR, embeddings, video), modelled on
the sibling's native Rust media pipeline and the avencera authors (speakrs, sam3rs)".

1. **The adoption bar.** *Asked:* accept "not slower, plus less GPU memory or lower latency" instead of
   "faster"? **Answered:** faster speed and processing, and less GPU memory if possible; share models
   and weights where possible. *Effect:* RT1 records the speed gain, RT3(a) is a required bar, the weight
   store is content-addressed (sections 6.6, 7.4).
2. **The fault rule.** *Asked:* accept that a rare sticky fault restarts decode and models together,
   with RT6 as the bar? **Answered: yes.** (section 6.10)
3. **Licence.** *Asked:* one AGPL section 7 permission for NVIDIA's CUDA libraries loaded in process?
   **Answered: yes.** *Effect:* the text is drafted in P1c and shown before any push.
4. **Runtime approach.** *Asked:* TensorRT in process for every TensorRT family, hand-written kernels
   only for SAM 3? **Answered:** write our own Rust code fully; use TensorRT only if it is the fastest,
   though the owner believes native kernels are faster. *Effect:* option C is the primary path,
   TensorRT is a per-family comparison and fallback (sections 5, 7.3); the old optional lane X1 is now
   the main work.
5. **Video.** *Asked:* replace DeepStream with an open tracker held to RV6's bars, else keep DeepStream?
   **Answered:** find the equivalent tracker, or rebuild it in native Rust. *Effect:* an NvSORT- then
   NvDCF-equivalent port with parity tests on replayed detections (sections 6.13, 7.5).
6. **Pose.** **Answered:** not needed now; YOLO26 segmentation, pose and detection should be trivial to
   add, the whole family working end to end. *Effect:* one backbone and kernel set with three heads,
   all gated; no pose product route now (section 6.3).
7. **The 12 GB card (GPU 1)** for short fit checks with the sibling session's all-clear. **Answered:
   yes.**
8. **Deletion timing.** **Answered:** if the full native Rust kernels are faster and more efficient,
   remove Triton and DeepStream. *Effect:* each is deleted only after its gate (section 8).
9. **Sibling numbers.** **Answered:** keep the sibling project's numbers out of this repository for now.
   *Effect:* section 3.1 is qualitative; the removed passages are held privately outside the tracked
   tree.
10. **GPU windows.** **Answered:** no 2-hour runs needed; first short tests on existing benchmark images
    and videos to get it working, longer soak and throughput tests later; the first goal is a fully
    working Rust kernel end to end. *Effect:* 10-minute holds on fixed slices (section 7.1), soak in 7.6.

**Still open (new, smaller):**

- **a. NVIDIA math libraries.** This plan reads "our own Rust code fully" as: all host code, model
  graphs and non-GEMM kernels are ours, and cuBLASLt does the GEMMs, as sam3rs and speakrs do (cuDNN
  only per layer on a recorded measurement). Is that acceptable, or should GEMMs be our own kernels
  too? *Recommended: accept cuBLASLt; replace it only where our kernel measures faster.*
- **b. GPU access for kernel lanes.** The standing rule keeps GPU runs out of lanes. Kernel work needs
  quick GPU feedback; may kernel lanes (N1a, N1b, N2 to N7, V2b) take short exclusive holds (at most 10
  minutes, through `oplock.sh`, GPU 0 or 2) for their own kernel and model tiers? *Recommended: yes for
  those tiers only; timing and gate rows stay in the coordinator's waves.*
- **c. RV6's purity case** (pending with the owner since 3 Dec) sets which truth the video gate reads.
  Section 7.5 does not wait for it: the Rust tracker must be no worse than NvDCF on either reading.

## 13. Results record (filled in by the lanes and gates)

### 13.1 L0 inventory

Empty until L0 runs.

### 13.2 NW1: YOLO26 small end to end, and the TensorRT baseline rows

Empty until NW1 runs.

### 13.3 NW3: engine gate N-adopt

Empty until NW3 runs.

### 13.4 Phase V

Empty until V0 runs.

### 13.5 Family decisions (native or TensorRT)

| Family | Accuracy rows | Native GPU ms/batch (1, 8, max) | TensorRT ms/batch | Plan photos/s native / TensorRT | Memory native / Triton | Decision |
|---|---|---|---|---|---|---|
| (filled by NW1, NW2 and any rerun) | | | | | | |

### 13.6 Kernel language record

Which kernels are cuda-oxide Rust and which are CUDA C, with the reason for each CUDA C kernel. Empty
until N1a runs.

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
  - [video_trackers.md](../research/video_trackers.md) (RV6 arms, bars, stage A result)
  - [PERFORMANCE.md](../PERFORMANCE.md) (#213, #227, the 0.7.0 stage profile)
  - [VISION_AND_GOALS.md](../VISION_AND_GOALS.md)
  - [model_calls.rs](../../native/gpu_frame/src/model_calls.rs), `native/gpu_frame/src/model_server.rs`
  - `native/frame_engine/src/branches/`, `models/*/config.pbtxt`, `requirements-export.txt`,
    `Dockerfile.triton`, `native/video_engine/configs/tracker_nvdcf_perf.yml`
  - [the engine image](../../docker/frame-engine/Dockerfile)
  - N2 rows (untracked): `artifacts_local/native_engine/n2/NOTES.md`
- **The sibling project (OpenTranscribe):** its engine design document and `engine/` workspace, read
  locally on 2026-12-06; qualitative lessons only (answer 9).
- **avencera:**
  - <https://github.com/avencera/speakrs> (README benchmarks, commit `f359ab1`)
  - <https://github.com/avencera/sam3rs> (README: kernel split, PTX, precision modes, weights)
  - <https://github.com/avencera?tab=repositories>
- **Kernels and math libraries:**
  - <https://github.com/NVlabs/cuda-oxide>
  - <https://docs.nvidia.com/cuda/cublas/index.html>
  - <https://docs.rs/cudarc/0.19.10>
  - <https://docs.rs/safetensors/latest/safetensors/>
- **TensorRT (comparison and fallback):**
  - <https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html>
  - <https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html>
  - <https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html>
  - <https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/installing-tensorrt/installing.html>
  - <https://crates.io/crates/tensorrt-rs>
  - <https://github.com/kornia/tensorrt-rs>
- **ONNX Runtime:** <https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html>,
  <https://docs.rs/ort/latest/ort/>
- **candle and burn:** <https://github.com/huggingface/candle>, <https://github.com/tracel-ai/burn>
- **prost-reflect:** <https://docs.rs/prost-reflect/latest/prost_reflect/struct.DynamicMessage.html>
- **Video:**
  - <https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html>
  - <https://github.com/shiguredo/nvcodec-rs>,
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

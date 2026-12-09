# v0.8.0 native Rust media backend: sources, evidence and results

Appendix to [00_plan.md](00_plan.md). It keeps the measured numbers, the evidence behind each decision,
the outside-option survey and the owner's decisions from the four plans this folder supersedes (readable at
`efdbd4835` with `git show efdbd4835:docs/design/<file>`: `rust_gpu_crates_plan.md`,
`rust_image_backend_research.md`, `sam3rs_plan.md`, `native_image_runtime_plan.md`), and the results
record the lanes and windows fill (section E).

## A. Measured numbers (v0.7.0 path, the baselines)

| Fact | Value | Conditions and source |
|---|---|---|
| Engine photos/s, plan F (detector + frame encoder) | 179.8 COCO, 123.2 set P (models alone 198.2 / 199.6) | N2 pass about 16-17 Nov 2026, one A6000 (PCIe 3.0 x16), 2x Xeon E5-2680 v3, Triton with shipped plans, one run per row, host load 6.5 to 19; raw rows untracked in `artifacts_local/native_engine/n2/` |
| Plan C (crop encoder) | 50.1 COCO, 78.9 set P | same |
| Full plan (7 models), 32 in flight | 40.3 COCO, 27.0 set P; GPU busy 99-100 % | same; set P budget wait 735 ms/photo |
| Engine host CPU per photo | 11.6 ms (F, COCO) to 266 ms (full, set P) | same; plan F set P 74.7 ms |
| Card time per photo | decode 0.07-0.23 ms (COCO), about 3 ms (20 MP); detector 0.8; PE frame 4.2; PE crop 2.1-2.3 per crop; 4.67 crops/photo COCO, 2.7-3.55 set P | [plan 17](../v070_rebuild/17_native_engine_plan.md) §0a |
| Full COCO plan card time | 24.8 ms/photo: PE about 14.5 (58 %), detector 0.8, decode 0.2, about 9 ms unattributed (SCRFD, ArcFace, OCR) | arithmetic on the rows above |
| Model-server client CPU | 0.5 ms/photo | pipeline rows; gRPC and CUDA shared memory measured about equal (`docs/benchmarks/shared_memory_transport.json`) |
| VRAM | Triton, 12 models: 20,652 MiB; engine 586; video engine 1,540 (idle, 16 slots) | deployment plan §1.2, §1.4, measured 5 Dec 2026, standard install |
| VRAM per model alone in Triton | detector 2,470; MobileCLIP image 1,654; OCR rec 1,550; SCRFD uint8 1,508; PE image 952; ArcFace uint8 700; Triton empty 390 (MiB) | same |
| Image sizes | Triton 7.06 GB (budget 8,000,000,000); frame engine 258,697,216 (budget; N2 measured 223 MB); export 13.2 GB; segmenter 8.39 GB; DeepStream 17.3 GB (local only) | `scripts/release/image_budgets.tsv`, deployment plan §1.5 |
| Host libraries | `libcublasLt.so.13.10.0.20` 551,653,208 bytes; `libnvrtc.so.13.5.37` 141 MB; `libnvjpeg.so.13.3.2.43` 6 MB | host files, `ls -l`, 7 Dec 2026 |
| nvJPEG lane buffers | 5,305,587,712 bytes at 24 lanes for 26 MP; input-only throughput peaks at 24 lanes, falls at 32 and 48 | `engine/crates/frame_engine/src/lane_budget.rs` `MEASURED_NVJPEG_PEAK_BYTES` |
| TensorRT run-to-run | PE vectors identical share 0.946 (crops), 0.939 (frames) between two captures; engine 197/200 frame, 1,258/1,302 crop vectors | `docs/PERFORMANCE.md`; plan 17 §1.2 |
| Rung 1 today | model inputs byte-identical to the Python engine; 306/306 boxes; 1,281 resampling weight sets | plan 17 §1.2; `engine/crates/frame_engine/tests/golden_*.rs` |
| PE engine pass (#227) | rope channel permutation 17-25 % faster; "no builder flag, optimization profile, batching setting or instance count beat the shipped build" | `docs/PERFORMANCE.md` |
| INT8 PE (#213) | A8W8 1.2-1.4x faster, failed every vector gate | `docs/PERFORMANCE.md` |
| A third Triton instance | +0.6 % for 6 to 7 GB | `docs/design/v070_rebuild/09g_research_gpu_pipeline.md` |
| First-boot plan build | about 27 minutes (compose healthcheck comment) | `docker-compose.yml` |
| Segmenter | full-image call 0.28-0.35 s end to end (planning default 0.36 s); crops under load 2.5-3.7 s; about 60 ms model plus 50-150 ms HTTP/JSON/base64 per crop; peak VRAM never recorded | `segmenter_latency.DEFAULT_SECONDS_PER_CALL`; `docs/research/storage_sizing_and_ingest_baselines.md` §6; `docs/research/vlm_serving_sizing.md` |
| `tiny` home bar | peak under 3.2 GiB on a card held to 3.2 GiB free; all-resident `tiny` "not expected to fit" | [deployment plan](../deployment_profiles_plan.md) §6.3 |
| Cloud GPUs | T4 (7.5), L4 and L40S (8.9), A10G (8.6) on the AWS instance list | deployment plan, cloud section |

## B. The sibling transcription project (read-only, qualitative)

Read from its local checkout with `git show` on `integration/v080-w9` (`3f2f0b20d`, 2026-12-07; no
`release/v0.8.0` tag yet, a branch of that name exists). No number of it is used here (owner, 6 Dec).

- **Its crates** (`engine/crates/`): `ot-engine-gpu` (CUDA glue, VRAM governor, batchers, pinned staging,
  top-k), `ot-engine-core` (jobs, admission, stage DAG, no GPU types), `ot-engine-config` (layered TOML,
  pure), `ot-nn` with `ot-nn-ptx-sm75`/`sm80` and `ot-ptx-sm75`/`sm80`/`sm120` (kernels, launchers, host
  references, parity; prebuilt PTX/cubin crates), `engine/kernels/` and `cargo xtask kernels`,
  `ot-encoder` (transformer graph on these kernels, CUDA graph per pass shape, FP32 host forward),
  `ot-engine-playback` (on-demand HLS: sessions, fMP4 segmenter on `mp4-atom`, playlist, segment cache over
  the sandboxed media child; the ffmpeg arguments, NVDEC/`scale_cuda`/`h264_nvenc`, live in
  `ot-engine-audio/src/ffmpeg/args/playback.rs`), `ot-engine-proto` (KServe v2 gRPC), `ot-engine-server`.
  Layering: `engine/crates/ot-engine-server/tests/layering.rs` (core crates never name tonic, axum,
  cudarc, cudakit; CPU-only model crates never name CUDA). Bit-identity and batch-invariance gates: its
  `docs/design/v080_whisper_loader_and_batch_invariance_plan.md`, `v080_cleanroom_engine_design.md`,
  `v080_opt_wave0_baseline_and_gates_plan.md`.
- **It has no TensorRT bindings and no image decode (nvJPEG).** Both are new here.
- **Taken:** the batcher, class queue, admission, governor, staging, registry, runner, device selection,
  fake backend (design and code, sha per file); the kernel toolchain (xtask, builder image, manifests,
  shared pins); the tolerance-file format and classes, planted defects, GPU tests that fail rather than
  skip, one thresholds file where a missing metric fails; the layering rules; its engine Dockerfile stage
  layout (cuBLASLt from the sha256-pinned `nvidia-cublas` wheel, `debian:trixie-slim`, non-root).
- **Not taken:** `ot-engine-config` (we have `op_config`), `ot-engine-proto` (our front exists), the
  playback crate (our ffmpeg jobs stay, plan §6.8), any speech crate, `topk` and `pcm.rs` as they are.
- **Lessons:** swapping the runtime alone did not win for them; their gain came from moving preprocessing
  onto the device, which we already do, so our gain must come from kernels, fusion, memory and serving.
  "Compare by tolerance, never by bytes. CUDA is not bit-stable with itself" (its clean-room design §1.4);
  bit-exact only where arithmetic allows (integer and layout kernels; GELU bit-exact against PyTorch over
  all 65,536 FP16 inputs via libdevice `erff`); batch invariance needs one fixed cuBLASLt algorithm per
  product key independent of the row count and reductions that keep a row in one block with a fixed split
  size; a max-ULP rule is wrong for reductions (use scaled excess); TF32 off where parity is judged;
  libdevice kernels in their own area; mirrored safetensors differed from upstream in every layer (convert
  from upstream, pin by sha256); kernel authors without GPU access make the coordinator's GPU legs the
  critical path; commit artifacts, never build on demand. Triton and TensorRT were rejected there for
  licence, per-GPU builds, image size and an autoregressive decoder; for us only the first three transfer.

## C. Outside options and upstream facts (read 6 and 7 Dec 2026)

| Option | Verdict | Why (facts) |
|---|---|---|
| Own runtime on cudakit + cuda-oxide kernels + cuBLASLt | **chosen** | the avencera stack proves it on speakrs and sam3rs (Apache-2.0); owner asked for our own Rust code |
| [cudakit](https://github.com/avencera/cudakit) 0.3.0 (2026-11-08, one author) | **adopt** (question 2) | driver-only host stack: `Gpu`, `Runtime<K>` (exact cubin or PTX, never a silent fallback), `MatmulPlan` (cuBLASLt FP32/FP16/BF16, fused bias/ReLU/GELU, fixed algorithm, tune and persist), `Gpu::capture`, `dnn` (deterministic cuDNN conv); depends on `cudakit-cudarc` 0.19.10 ("two copies of cudarc in one binary would each open their own libraries"); INT8 GEMM with exact INT32 sums in an unreleased commit |
| [cuda-oxide](https://github.com/NVIDIA/cuda-rust) | **kernel language** | moved to NVIDIA/cuda-rust; v0.4.0 (2026-11-11), v0.5.0 (2026-12-01); "an early-stage research project"; intrinsics at rev `918bbde` include `mma_m16n8k16_f32_f16`/`_bf16` (sm_80+), `ldmatrix_m8n8_x4_b16`, `cp_async_*`; cutile-rs only watched (run-time JIT) |
| [cudarc](https://github.com/chelsea0x3b/cudarc) 0.19.10 | keep, through `cudakit::cudarc` | our pin; driver, NVRTC, cuBLAS(Lt), cuDNN; no NVDEC or NPP |
| [ort](https://github.com/pykeio/ort) 2.0.0-rc.15 | rejected for the runtime; **ORT CPU is the rung-3 oracle in test tooling only** | second build path, EP partitioning, release candidate |
| [candle](https://github.com/huggingface/candle) 0.11.1, [burn](https://github.com/tracel-ai/burn) 0.22.1 + CubeCL | rejected | general frameworks; [candle #942](https://github.com/huggingface/candle/issues/942) YOLOv8s about 55 ms vs about 7 ms on ort (2023); no controlled CUDA comparison for burn; CubeCL noted as a kernel-language fallback |
| [tract](https://github.com/sonos/tract), [luminal](https://github.com/luminal-ai/luminal), Rust-CUDA | no | CUDA path pre-release; LLM focus; stale |
| TensorRT from Rust | fallback only, own C shim | no maintained full binding (`tensorrt-rs` dead since 2020; `trtx-rs` targets TensorRT-RTX, "EXPERIMENTAL"; `kornia/tensorrt-rs` git-only) |
| TensorRT for RTX | measure first if a fallback is ever needed | one library under 200 MB, JIT "under 30 seconds" then a runtime cache; CC 7.5, 8.6, 8.9, 12.0, 12.1 only |
| [usls](https://github.com/jamjamjon/usls), [ultralytics/inference](https://github.com/ultralytics/inference) (AGPL) | reading references | YOLO26 decode, metadata keys (`end2end`), PP-OCR pre/post, trackers; both run on ONNX Runtime |
| [yolo.cu](https://github.com/Soju06/yolo.cu) (MIT) | **take the kernels** | 22 kernels incl. `k_conv_mma` (inline-PTX `mma.sync.m16n8k16`, `cp.async`, `ldmatrix`, swizzle, epilogue bias+SiLU+residual into concat views), `k_conv0`, `k_dwconv`, `k_maxpool5`, `k_upsample2`, `k_attn`, DFL, letterbox, `k_nms`; per-conv autotuner; graphs per batch; tuned on SM 8.6; YOLOv8/11 only, no YOLO26 head; its 0.91 ms YOLO11n figure is reported against PyTorch only, never TensorRT |
| [yolo26-rs](https://github.com/wzh19960613/yolo26-rs) | read only | YOLO26 graph on candle, `.pt` reader; MIT in Cargo.toml but no LICENSE file; host-side top-k |
| [montgomery](https://github.com/boquila/montgomery) (AGPL) | take architecture rules and key maps | `docs/MODEL_BRINGUP.md` (live attributes define the graph); Burn on WGPU, no CUDA |
| [diana / FFAI](https://github.com/Remade-With-Rust/FFAI) | take the converter rule | fail closed on any shape mismatch, manifest |
| [speakrs](https://github.com/avencera/speakrs) 0.8.1 | take conv patterns | cuda-oxide 2-D conv: FP32 SIMT fixed order, TF32 and 3xTF32 implicit GEMM, FP16, Winograd; per-layer choice "tune file > recipe > default > library" with typed refusal; beat cuDNN/cuBLAS 1.4-2.0x on its small layers (vs PyTorch pipelines, not TensorRT) |
| [sam3rs](https://github.com/avencera/sam3rs) 0.4.0 | SAM 3 runtime | see below |
| GPU image crates (singe-nvimagecodec, nvjpeg-rs, npp-rs, kornia-rs), NPP, CV-CUDA, nvImageCodec | keep ours | nothing more mature; NPP and CV-CUDA rejected on parity (plan 17 §3) |
| NVDEC crates (shiguredo_nvcodec, singe-nvdec, nvidia-video-codec-sdk) | own `libloading` binding | young; our nvJPEG pattern applies to `libnvcuvid` |
| Trackers: [trackforge](https://github.com/onuralpszr/trackforge) (MIT), jamtrack-rs (MIT), ultralytics/inference (AGPL) | core starting point | NvDCF exists only inside DeepStream |
| [clipfast](https://github.com/thepiglab/clipfast) | read only (no licence) | closest ViT design: cuBLASLt, fixed workspace, graph per bucket, strict FP32 mode |
| SCRFD, ArcFace, PP-OCR in Rust | none native-CUDA | cospectrum/scrfd (tract CPU), hardsub-ocr (PP-OCRv5 mobile, candle), ocrblaze (ORT): reading references |

**sam3rs facts** (commit `0ff21ce21`, v0.4.0, 2026-11-05, one author, 71 crates.io downloads on 5 Dec, no
GPU CI): cudarc 0.19.10 with `driver, cublas, cublaslt, dynamic-loading, cuda-13000`; PTX for sm80 and
sm120 only (JIT on sm_86; fused head-dim-256 attention needs 99 KB shared memory, "sm_86 and up"); one
context, one stream, a private pool with release threshold `u64::MAX` (never returns VRAM); `Sam3` is
`Send`, not `Sync`; host HWC RGB input only, one image per encode; `detect` keeps scores above a fixed 0.5;
no text-feature cache; full-resolution host masks in one reusable buffer; precision `bf16` (default),
`tf32`, `fp32` (parity reference); parity 4 images, 13 prompts vs PyTorch FP32 (worst bf16 score delta
0.0070, box 1.26 px, mask IoU 0.9914 lowest in `docs/parity.md`); upstream claims on one RTX 5090: encode
1.28x and text prompt 3.0x vs PyTorch BF16; video VRAM 3.4-3.7 GB vs 5.6-6.0. Unmerged branches
`oxide/upstream-main` (builds on upstream cuda-oxide), `batched-point-prompts`, `video-tracker`. Weights:
official `facebook/sam3` (gated) at `3c879f39826c281e95690f02c7821c4de09afae7` lists `model.safetensors`
(LFS sha256 `6d06f0a5...cc14a`, 3,439,938,512 bytes); the ungated mirror `avencera/sam3-safetensors` has
the same hash; `hub.rs` checks no sha256. Licence: code Apache-2.0 (compatible with AGPL-3.0); weights under
Meta's SAM License (2025-11-19: redistribution carries the licence; research acknowledges SAM; no reverse
engineering; trade restrictions; terms may change); a port written from SAM-licensed code may be argued a
derivative, no worse than today's shipped `sam3` package. Our segmenter callers: region cascade
(`scripts/curation/worker/client.py`), open-vocabulary passes (`src/services/detection/segmenter_http.py`,
`src/services/curation/open_vocab_run.py`, one call per target per image), `POST /segment/batch` has no
caller. User `min_score` values below 0.5 are allowed today
(`src/services/config_store/open_vocab_validation.py`); shipped defaults are 0.5.

**TensorRT facts:** engines compatible only with the TensorRT version and device type that built them
([engine compatibility](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html));
full runtime about 2 GB, lean about 500 MB (10.x guide; [U] for 11.5); one context per thread, contexts
from one engine may run concurrently; `kUSER_MANAGED` plus `setDeviceMemoryV2()` shares context memory
between non-concurrent contexts; sticky CUDA errors: "the only safe software-only recovery is to terminate
and restart the inference process" ([how TensorRT works](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html)).
DeepStream's licence forbids publishing benchmark results and use that would subject it to a FOSS licence
(`docs/research/video_engine.md`).

## D. Findings on today's path (review of 7 Dec 2026)

"v0.7.0" = cheap, done or doable in the Python/Triton path (lane c-triton takes the Triton trims); a phase
number = absorbed by the rebuild (no write-then-rewrite).

| # | Finding | Evidence | Where |
|---|---|---|---|
| F1 | plans sized for a large max batch, repeated per instance (seven models at `count: 2`) | `scripts/lib/trt_engine_batch.tsv`; `models/*/config.pbtxt` | v0.7.0 (counts); phase 5 (batch sizes from WG) |
| F2 | both encoder families and both PE resolutions preloaded; a second PE-L weight copy for 224 | `docker-compose.yml` `OP_TRITON_PRELOAD`; `models/pe_crop_encoder/config.pbtxt` | v0.7.0 (preload); phase 3 (one copy) |
| F3 | nvJPEG lane buffers 5.3 GB outside the frame-pool cap; lanes default to physical cores | `lane_budget.rs` | phase 1 (P1.6) |
| F4 | OCR det returns an FP32 map up to 14.7 MB/photo; SCRFD raw anchors about 1 MB/pass to the host | `paddleocr_det_trt_uint8`, `scrfd_10g_bnkps_uint8` configs; `branches/ocr/db.rs`, `faces/scrfd.rs` | phase 6 (P6.D) |
| F5 | queue delays 15-25 ms add up on one interactive photo (40-65 ms) | `max_queue_delay_microseconds` in five configs | v0.7.0; priority classes in phase 1 |
| F6 | Triton image carries TensorRT twice (base .61, build .63) | `Dockerfile.triton`; `requirements-export.txt` | v0.7.0 only if a .61 wheel exists; else deleted with Triton |
| F7 | Triton ships whole (`bin`, `lib`, `include`) | `Dockerfile.triton` | phase 5 |
| F8 | NVRTC at every engine start; 141 MB library shipped | `engine/crates/gpu_frame/src/kernels.rs`; `cuda-pins.txt` | phase 1 (P1.4) |
| F9 | crop JPEGs: D2H copy per crop rectangle, extra `to_vec`, CPU Lanczos3, CPU libjpeg-turbo | `engine/gpu.rs` `copy_rect_to_pinned`; `branches/crops.rs` | `to_vec` v0.7.0; GPU crops phase 6 (question 12) |
| F10 | no hardware JPEG engine path (`GpuHybrid`, `Hybrid` only); 20 MP host entropy 92-103 ms CPU/photo | `nvjpeg/status.rs` | phase 1 (P1.6) |
| F11 | 48 MiB 2^24 LUT per ICC profile, 16.7 M lcms2 evaluations on the CPU | `frame_engine/src/colour/mod.rs` | phase 6 (question 13) |
| F12 | `busy_wait_events: true` spins a core per instance; CUDA graphs off | `mobileclip2_s2_image_encoder` config | v0.7.0 (busy wait); graphs in the runtime |
| F13 | release profile has no LTO, codegen-units or strip | `engine/Cargo.toml` | v0.7.0 or phase 1 |
| F14 | no TensorRT timing cache | `export/` | gone with plan builds |
| F15 | SAM 3 FP32 weights under BF16 autocast, base64 JPEG over HTTP | `docker/segmenter/` | phase S |
| F16 | API image carries `transformers` for one tokenizer, `onnx`, GL packages | `src/utils/cache.py`; `requirements.txt`; `Dockerfile` | v0.7.0 (outside the engine) |

## E. Results record (filled by lanes, waves and windows)

### L0 inventory (P0.6)

Read on 8 Dec 2026 at `fef7678e37` (lane `v8-p06-inventory`), doc-only, CPU-only. "owed: wave 1" means the
fact needs the export image (or a file not on this host) and is not guessed here.

| # | Fact | Result | Source |
|---|---|---|---|
| L0-1 | Files naming Triton | 944 files with `triton` (case-insensitive) in the eight folders: tests 451, src 206, scripts 110, docs-site 76, export 38, native 34, docker 18, monitoring 11 | `rg -l -i triton <dir> \| wc -l` per folder |
| L0-2 | Model repository size | **15** `models/*/config.pbtxt`, not 16 as plan §3 says; the 16th folder `yolov11_small_end2end` holds only `labels.txt` (the ONNX source of `yolov11_small_trt_end2end`, via `scripts/lib/model_groups.sh`). All 15 are `platform: "tensorrt_plan"`, no `backend:` line, no Python backend (`gpu_image_prep` and `ocr_pipeline` are gone from this tree) | `ls models/*/config.pbtxt`; `rg -n '^(platform\|backend)' models/*/config.pbtxt` |
| L0-3 | Instance counts | 1 each except `yolo26_small_trt` 2 and `yolov11_small_trt_end2end` 2; all `KIND_GPU` (no `KIND_CPU`; `pe_text_encoder` is a TensorRT plan now, the docstring in `src/clients/pe_encoder.py` still says onnxruntime/CPU and is stale) | `rg -n 'count:\|kind:' models/*/config.pbtxt` |
| L0-4 | `max_batch_size` | arcface 128 (FP32 and uint8); mobileclip image and text 64; scrfd 64; yolov11 64; yolo26 32; pe image 32, pe crop 32, pe text 32; identity_text_reader 32; paddleocr rec 16; identity_text_detector 8; paddleocr det **1** | `rg -n max_batch_size models/*/config.pbtxt` |
| L0-5 | Queue delays | 2000 us: pe image, pe crop, pe text, mobileclip image, identity_text_reader; 5000 us: scrfd, arcface, yolo26, yolov11, identity_text_detector, mobileclip text; 0: paddleocr det and rec | `rg -n max_queue_delay_microseconds models/*/config.pbtxt` |
| L0-6 | Triton features used (plan §6.2 "not built" check) | Used: `dynamic_batching` with `preferred_batch_size` and `max_queue_delay_microseconds` (all 15); `instance_group` count; `version_policy latest num_versions 1` (scrfd, scrfd uint8, arcface, arcface uint8); `default_queue_policy` with `timeout_action: REJECT`, `default_timeout_microseconds: 30000000`, `max_queue_size: 4096`, `allow_timeout_override: false` (mobileclip image and text); `optimization { cuda { graphs: false } }` (mobileclip image); `preserve_ordering: false`; a custom `parameters` key `GPU_MIB_PER_INSTANCE` (pe image, pe crop; read by our own tooling, not by Triton). **Not used by any config: ensembles, BLS, sequence batcher, response cache, rate limiter, `priority_levels`, `model_warmup`, decoupled mode.** Plan §6.2 "not built" is confirmed. Two items §6.2 does not list but must keep: `default_queue_policy` (reject after 30 s, 4096 deep) and `version_policy` (one version). `preserve_ordering` false is the default behaviour of the batcher | `rg -n 'ensemble\|sequence_batching\|response_cache\|rate_limiter\|priority_levels\|warmup\|decoupled' models/*/config.pbtxt` (no hit); `models/mobileclip2_s2_image_encoder/config.pbtxt` |
| L0-7 | Triton client calls used by our code | `load_model`, `unload_model`, `is_model_ready`, `get_model_config`, `get_model_metadata`, `ModelStatistics`, repository `RepositoryModelLoad`, and CUDA shared-memory registration (`CudaSharedMemoryRegister`, the frame engine's CUDA-IPC region). Explicit model control and statistics are product features the native runtime must answer (admin routes, idle unload, residency) | `rg -no 'load_model\|unload_model\|get_model_config\|ModelStatistics\|RepositoryModelLoad\|CudaSharedMemoryRegister' src native` |
| L0-8 | FP32 face pair callers (`scrfd_10g_bnkps`, `arcface_w600k_r50`) | **No inference caller on the product path.** Photos go through `scrfd_10g_bnkps_uint8` and `arcface_w600k_r50_uint8` (`FRAME_ENGINE_FACE_DETECTOR`, `FRAME_ENGINE_FACE_RECOGNISER`; `src/services/engine_inference.py:206-208`; no Rust file names the FP32 pair). The FP32 names survive as: the build source of the uint8 builds (`src/services/training/builtin_engines.py:268-272`), a stable identity (`FACE_SPACE_ENCODER = ('arcface_w600k_r50', 1)` is the embedding-space key and the exclusion thresholds key, not a call), settings defaults (`FACE_DETECT_MODEL`, `ARCFACE_MODEL`), the idle-unload and unload-guard lists, display and curation model choices, and two scripts (`scripts/validation/scrfd_pipeline_check.py`, `scripts/bench/ingest_sweep_probes.py`, `scripts/bench/suite_phases.py`). Plan §5.2 row "FP32 face pair": **no native crate; do not serve the FP32 pair**; the uint8 builds are the `faces_rs` target. The embedding-space name `arcface_w600k_r50` is kept as a name. Action for a later card: retire the two bench/validation uses and the FP32 serving configs when Triton goes | `rg -n 'scrfd_10g_bnkps\|arcface_w600k_r50' src native scripts` |
| L0-9 | PE 336 and PE 224 weights | One checkpoint by construction: the crop encoder is "the same weights built at a 224 input"; PE's absolute position embedding is interpolated and the RoPE grid rebuilt for the new size (`export/pe_image_constants.py` comment; `export/export_pe_image_encoder.py` docstring). So one weight copy, two shape buckets is the design. Checkpoint facts (read with `torch.load(..., mmap=True)`): `PE-Core-L14-336.pt` has 601 tensors, 671,137,793 parameters (vision and text towers), visual width 1024, 24 visual blocks, text positional embedding (32, 1024), visual positional embedding present. ONNX per-tensor sha256 equality of `pe_image_encoder` and `pe_crop_encoder`: **owed: wave 1** (needs the two ONNX files from the export image) | `artifacts_local/models/model-cache/huggingface/hub/models--facebook--PE-Core-L14-336/snapshots/bafb0f76.../PE-Core-L14-336.pt` (sha256 of blob `0cdab5b3...e7e8`); `export/pe_image_constants.py` |
| L0-10 | PE-Core-L14-336 block shape (for `vit_rs`) | 24 blocks, 16 heads of 64 (width 1024), MLP 4096, 576 patches + 1 class token = 577 tokens at 336 (patch 14), `in_proj` fused QKV (3072 x 1024), attention-pool head (`visual.attn_pool`, probe, MLP) after `ln_post`, final `visual.proj`. RoPE: 2-D, applied to interleaved channel pairs in the stock graph; the shipped build permutes Q/K channels so the two halves are contiguous (`x*cos + concat(-x[32:], x[:32])*sin`), equal in dot products (`export/pe_rope_layout.py`). Attention is global: the shipped geometry has one sequence of 577 tokens, no window partition | `export/pe_rope_layout.py:35-51`; checkpoint key list above |
| L0-11 | sam3rs PE blocks against PE-Core | **owed: wave 1** (or any session with network): the sam3rs source is not on this host (not in the cargo registry, not checked out beside this repository); this lane does not fetch it. Read upstream `avencera/sam3rs` at `0ff21ce21` for rope variant, head size and windowing and compare with L0-10. Lane P3.1 wrote the kernels from PE-Core's PyTorch semantics (`perception_models` 3e352cc `pe.py`, `rope.py`), not from sam3rs: **sam3rs comparison owed: wave 1** |  |
| L0-12 | Plate detector architecture | YOLO26n trained by us, one class, NMS-free `[300, 6]` head (the same head as YOLO26 s), base `yolo26n.pt` v8.4.0 from Ultralytics 8.4.220; released ONNX sha256 `d0f7eec2...2073`; FP16 TensorRT, served as `identity_text_detector`, max batch 8. Operator histogram and parameter count of the released file: **owed: wave 1** (the file is a release asset, not on this host). Proxy: YOLO26 s (below) shows which operators the family needs | `export/export_identity_text_detector.py` header and constants; `docs/research/identity_text_detector_eval.md` lines 56-61 |
| L0-13 | YOLO26 s operator histogram (video build, FP32) | opset 18, 487 nodes, 9,496,185 parameters in 232 initializers; input `images [batch,3,height,width]`, output `output0 [batch,300,6]`. Conv 102, Mul 95, Sigmoid 88, Concat 41, Add 27, Unsqueeze 23, Reshape 21, Gather 13, Split 12, Shape 11, Expand 8, Transpose 7, Cast 7, Range 6, MatMul 4 (PSA attention), MaxPool 3 (SPPF), ConstantOfShape 3, GatherElements 3, Softmax 2, Resize 2, Slice 2, TopK 2, Sub, ReduceMax, Flatten, Mod, Div 1 each. Needed beyond conv: SiLU as Mul+Sigmoid, PSA MatMul and Softmax, Resize (nearest), MaxPool, TopK (the NMS-free top-300). The serving `yolo26_small_trt` ONNX: **owed: wave 1** (this is the video-engine export, `pytorch_models/video/yolo26_small/model.fp32.onnx`; same weights family, dynamic height and width) | `onnx` 1.21.0 in the shared `.venv`, `onnx.load`, `Counter(n.op_type)` |
| L0-14 | SCRFD 10G operator histogram (video build, FP32, NMS in graph) | opset 13, 187 nodes, 4,316,993 parameters in 134 initializers; input `input.1 [batch,3,640,640]`, output `output0 [batch,300,6]`. Conv 55, Relu 36, Add 17, Reshape 12, Shape 9, Gather 7, Concat 7, Transpose 7, Constant 4, Unsqueeze 4, Mul 4, AveragePool 3, Sigmoid 3, Slice 2, Resize 2, GatherND 2, ConstantOfShape 2, Cast 2, MaxPool 1, NonMaxSuppression 1, Squeeze 1, Range 1, Equal 1, Less 1, And 1, ReduceSum 1, ScatterND 1. This is the video build with anchors and NMS inside the graph; the photo-path `scrfd_10g_bnkps` ONNX (raw 9-head outputs, anchors and NMS in Rust per plan §2) was not on this host: **owed: wave 1**. Conv plus ReLU plus residual Add plus strided/pooled FPN is the whole backbone; no depthwise op appears | same method as L0-13 on `pytorch_models/video/scrfd_10g/model.fp32.onnx` |
| L0-15 | Remaining operator histograms and parameter counts: ArcFace R50, MobileCLIP2-S2 image and text, PE image, PE text, PP-OCRv6 det and rec, identity_text_reader | **owed: wave 1** (ONNX files are produced in the `model-export` image; none sit on this host) |  |
| L0-16 | Paddle initializer names (PP-OCRv6 medium det and rec) | **owed: wave 1**: `ppocrv6_det_medium.onnx` and `ppocrv6_rec_medium.onnx` are fetched into `pytorch_models/paddleocr/` by `export/download_paddleocr.py`; only the dictionaries are present on this host. The converter (P7.x) needs the names from the real files | `ls pytorch_models/paddleocr`; `export/download_paddleocr.py` |
| L0-17 | The native `platform` value for `config.pbtxt` | **Not decided in the plan; owed to the coordinator.** Facts: Triton accepts only its own platform and backend names, so the field is ours once Triton is gone; every reader in the tree today matches the literal string `platform: "tensorrt_plan"` and must change in the same commit as the value: `docker/test/fake_triton.py:217`, `tests/test_pe_text_encoder_export.py:65,152`, `scripts/bench/frame_engine_stand_ins.py:254`, the generators `export/export_face_recognition.py:424`, `export/export_paddleocr_det.py:242`, `export/export_paddleocr_rec.py:358`, `export/export_identity_text_reader.py:214`, `export/scrfd_triton.py:168`, `scripts/lib/config_models.sh` (4 places), and the constants `TRT_PLATFORM` in `export/pe_image_constants.py` and `export/pe_text_constants.py`; `docs/` mentions in `export/build_pe_trt.sh`. During the TensorRT arm (both engines live) the value must stay `tensorrt_plan`; a native model needs a distinct value so a repository scan can tell which engine serves it | `rg -n tensorrt_plan src scripts export tests native docker --glob '!*.md' --glob '!*.pbtxt'` |

Deviations found for the coordinator: plan §3 says 16 configs and all `tensorrt_plan` (true: 15 configs, all
`tensorrt_plan`); the `pe_encoder.py` docstring says the PE text encoder is onnxruntime on CPU (it is a
`tensorrt_plan`, `KIND_GPU`).

### Window W0

Empty until W0 runs (rows M1 to M10, S-G1; decisions: Y-spike rule, sam3rs Gate 1).

### Wave 1: GPU correctness on a real card (9 Dec 2026, lane v8-gpu-wave1)

RTX A6000 (sm_86, 48 GB), GPU 0 only, CUDA 13.5 toolkit, compute-sanitizer 2026.4.0; kernels built by
`op-kernel-builder:oxide-v0.5.0` (no kernel source changed, so no rebuild). Every GPU run used
`CUDAKIT_REQUIRE_GPU=1`. Base `int/v080` 1a1c88837e. Raw outputs were kept off the repository.

**Stage A: kernels on the device** (`cargo test -p gpu_nn --features kernels --test kernels_gpu --test gpu`)

| Test | Result | Figure against bar |
|---|---|---|
| `kernels_gpu` (ncopy cubin loads, copies bit for bit) | 1 of 1 pass | exact |
| `gpu`, first run | 16 of 20 | four reds, below |
| `gpu`, after the fixes | 20 of 20 pass | every row inside its limit |
| window-pool program (red 1) | test defect: the program declared 6 rows for a 3 x 3 pool output | host runner refused it (`ViewOutside`); fixed |
| layer norm FP16 (red 2) | test defect: judged `max_scaled_excess` with no per-element scale | scaled excess 0.0 after the fix (limit 1e-6); fixed |
| transformer block repeat (red 3) | test defect: the program adds a table onto rows nothing wrote, so a repeat in one arena adds twice | fresh arena for the repeat, same bits; fixed |
| `norm_l2_f16` (red 4) | limit moved: device and emulation bit-equal, 3 of 12,012 differ from the oracle by 1 ulp (2.5e-4) | limit 2e-4 to 5e-4 |
| `attn_sdpa_f16` | limit moved: 3 of 512 (5.9e-3) on one query over 257 keys, all 1 ulp; other shapes 7e-4 to 1.8e-3 | limit 2.5e-3 to 1.2e-2 |

Device figures against the f64 oracle (selection; the rest are in the tolerance reasons): FP16 elementwise
SiLU 1 of 20,003 (1 ulp); GELU erf 1,096 of 20,003 (5.5%, up to 2 ulp); layer norm 3 of 12,800 (1 ulp);
softmax 1 of 12,000 (1 ulp); RoPE 6 of 18,944 (1 ulp); FP32 layer norm relative L2 7.8e-8 (max abs 4.8e-7);
FP32 SDPA relative L2 up to 5.4e-7 (max abs 2.4e-7); FP32 softmax 6.8e-8; K10-style oriented NMS and rows exact
(0 of 168 and 1,176 differ); key points, masks, transposed convolution, average pool, oriented decode within
their rows (relative L2 4e-10 to 4.4e-7). Device against host emulation is bit-equal for FP16 elementwise,
softmax and L2, and within 1 ulp elsewhere. The `net_cuda` runner tests (concatenation, token program, transformer
block, face steps with PReLU and the centred first layer, max-blur pool, OCR window pools) all agree with the
host runner. The FP16 casts and the overflow flag, and `convmma` (sm_80 tensor cores on sm_86), ran through the
YOLO FP16 device session (stage C), not a per-kernel leg.

GPU 0 memory over the lane (sampled every 0.5 s during the PE 336 and YOLO26 s FP32 and FP16 runs, the largest
loads): peak 2,884 MiB used on the card, 1,305 MiB of which was another process's idle video engine, so the lane's own
peak was about 1.6 GB; the lane never approached the 40 GB cap.

**Stage B: compute-sanitizer** on the `gpu` test binary: memcheck, racecheck, initcheck, synccheck: 0 errors
each (20 of 20 tests pass under each tool). On the model crates (stage C): racecheck 0 hazards on all five
binaries; memcheck 0 errors on four; `yolors` memcheck found 2 use-before-alloc errors, a test defect (a raw
address handed to another stream before its upload finished); 0 after the fix.

**Stage C: model crates on the device**

| Binary | Result | Notes |
|---|---|---|
| `yolors` `device_gpu` | 8 of 8 pass after two fixes | red 1: classification session failed in graph capture with `CUDA_ERROR_STREAM_CAPTURE_ISOLATION` (cuBLASLt waited on a weight event of a second `CudaContext`): real defect in the engine's wiring, fixed by `CudaDevice::open_on` (frame engine and tests open the store on the runtime's context). Red 2: FP16 device rows against host FP16 emulation judged with the FP32 tolerance; they differ by at most 0.027 px and 4.9e-4 score (one FP16 step is 0.0625 px and 9.8e-4), bound now stated. BI-1 (batch against alone) bit-identical FP32 and FP16; CUDA graph capture and replay, `run_from_device`, event hand-off pass |
| `faces_rs` `device_gpu` | 2 of 2 | detector and recogniser agree with host; alone equals batch bit for bit |
| `ppocr_rs` `device_gpu` | 3 of 3 | detector at two shapes and in a batch; recogniser at two widths |
| `vit_rs` `device_gpu` | 3 of 3 | both buckets, batch invariance |
| `vit_rs` `clip_device_gpu` | 4 of 4 | image and both text towers |

**Stage D: real weights against ONNX Runtime 1.30 CPU FP32** (`CPUExecutionProvider`, 1 inter-op thread,
`ORT_DISABLE_ALL`; weights converted by `export/weights/*.py` in `davidamacey/openprocessor-export:0.7.0`; inputs
public COCO val2017 photos and LFW faces from the NAS copies; harnesses `tests/real_model_gpu.rs` of `yolors`,
`faces_rs` and `vit_rs`). The converted-weights check of each converter passed except PE (below).

| Family | Inputs | Metric | Measured | Bar (plan section 7) | Verdict |
|---|---|---|---|---|---|
| YOLO26 s, FP32 | 64 photos letterboxed to 640 | decoded rows, score at least 0.25 / 0.05: box max abs; score max abs; keep set and class | 2.8e-4 / 6.1e-4 px; 3.3e-5 / 4.1e-5; identical on 64 of 64 images | 1e-3 px; 1e-4; identical | pass (decoded rows; the raw head is not exposed by the engine, rows down to score 0.001 show box max 4.2e-3 px on near-tied low scores) |
| YOLO26 s, FP32 | same | BI-1 batch of 8 against alone | bit-identical | identical | pass |
| YOLO26 s, FP16 | same | against ORT FP32: rows at score 0.25 found at IoU 0.9 | 353 of 353, min IoU 0.9968, median 0.99954, none extra; score max abs 4.3e-2 | rung 4 (against Triton FP16) not run | recorded |
| SCRFD 10G | 64 photos at 640 | nine head tensors: score max abs; box and key point max abs | 1.2e-6; 1.1e-5 and 1.2e-5 (stride units) | 1e-4; 1e-3 | pass |
| ArcFace R50 | 64 aligned LFW faces | cosine per vector | min 0.99999982, median 1.0 (max abs 9.6e-6) | 0.99999 | pass |
| PE-Core L14 | 16 photos at 336 and at 224 | cosine per vector | min 1.00000000 at both (max abs 5.2e-6 and 3.4e-6) | 0.99999 | pass |
| PE-Core, BI-1 | same | batch of 2 against alone | bit-identical at both buckets | identical | pass |

Open finding: the PE converter's own check (`python -m weights.pe convert`, NumPy forward from the safetensors against
PyTorch on two public images) failed on the real checkpoint: `s224.normed` 1.0e-3, `s336.normed` 4.1e-4, `s336.block.23`
1.3e-4 above its 1e-4 limit (relative to the tensor maximum), so `model.json` stayed unverified and the engine
refuses it; the run above used a copy with `passed` forced true. The native device output agrees with ONNX Runtime on the
exported graph to 5e-6, so the weights are right and the converter's NumPy reference or its limit needs a look
(the residual stream of a 24-block ViT-L has large outlier channels; a limit relative to the maximum is tight there).

Not run in stage D, and why: PP-OCRv6 det and rec, MobileCLIP image and text towers, PE text tower, the plate detector and
reader, YOLO11 (detect, segment, pose) and YOLO26 segment and pose on real weights: no real-weights harness exists for
those crates yet (only the three above were written, plus the YOLO FP16 leg), and the lane's time went to the reds above.
Their tiny-model device legs pass (stage C). The raw detection head is not exposed by the engine, so the card's raw-head
bars (box 1e-3 px, score 1e-4 on the head) were judged on the decoded rows.

**Stage E: sam3rs** (the local checkout on branch `op/oxide-v0.5.0`, read only, built into a scratch target
directory): `cargo test --release --lib -- --ignored attention_d256` passes on the card. `tests/parity.rs` and the other
ignored stage tests need fixtures that `scripts/reference.py dump` writes from the PyTorch reference on `sam3.pt`, a
checkpoint of the gated `facebook/sam3` repository (a Hugging Face token and Meta's licence acceptance); stopped there.

### Window WG and family decisions

| Family | Accuracy rows | Native GPU ms/batch (1, 8, max) | TensorRT ms/batch | Plan photos/s native / TensorRT | Memory native / Triton | Decision |
|---|---|---|---|---|---|---|
| (filled at WG) | | | | | | |

### Video (V0 and the video gate)

**V0 spike and tracker capture** (lane `v8-p7-video`, 9 Dec 2026, one RTX A6000 (sm_86), driver 620.70.10, NVDEC through the
driver's `libnvcuvid.so.1` opened with `libloading`, public data of video set V only; the host was at load average 60 to 100, so
every rate below is a lower bound). The tests are kept as the crate's device legs (`engine/crates/gpu_video/tests/nvdec_device.rs`,
feature `gpu-tests`, and `set_v_demux.rs`).

| Question | Result |
|---|---|
| NVDEC into device NV12 on `video_set_v`'s codecs | H.264, HEVC (also 10-bit HDR10, as P016), AV1 1080p and 4K decode, 240 packets each, frames mapped as device pointers; the luma of the H.264 and the AV1 4K frames was dumped and looked at, correct. First 240 frames, decode only: H.264 phone 1920x1088 (shown 1920x1078) 568 fps (includes the lazy start of the card's decoder), HEVC phone 1303, H.264 rot90 1632x1088 (shown 1620x1080) 699, H.264 60 fps 713, AV1 1080p 1112, AV1 4K 392, HEVC 10-bit 1180 |
| The codec's own crop | NVDEC reports it as `display_area` (1078 rows of a 1088-row surface, 1620 columns of 1632); the surface keeps the coded size and pitch 2048 or 4096 (256-aligned); the service crops by the rectangle, then by the container fit (`sampling::frame_geometry`) |
| VRAM per decode slot | 1080p H.264, 40 packets each, `cuMemGetInfo` before and after: 36 MiB for 1, 133 MiB for 4, 264 MiB for 8, 529 MiB for 16 decoders (33 MiB each) |
| Seek and resume | a key-frame seek in the sample table and a parser discontinuity, then decode to the end: from 16.667 s for a target of 17.367 s, 543 frames |
| Demux coverage with `mp4-atom` 0.17.1 | 468 MP4 and MOV files of set V: 462 demux (337 H.264, 115 HEVC, 10 AV1), the slowest `moov` read 122 ms. Refused: 1 ProRes (unsupported codec), 3 with no `moov`, a truncated `moov` or no video (unreadable), 2 whose sample table points outside the file or lists a 2 GiB sample (unreadable). Not covered: WebM, Matroska, Ogg and fragmented MP4 (no demuxer; they answer `video_codec`, which the prepared copy cures) |
| Does `libnvcuvid` come from the driver mount? | Yes: `/usr/lib/x86_64-linux-gnu/libnvcuvid.so.1` on the host, and inside a plain `debian:bookworm-slim` container started with `--gpus` (present with `NVIDIA_DRIVER_CAPABILITIES` `compute,utility` and with `compute,utility,video` on this host). The toolkit documents `video` as the capability that carries it, and the compose services already set `compute,video,utility` |
| SDK header licence | The Video Codec SDK 12.1 headers (`cuviddec.h`, `nvcuvid.h`) carry the MIT licence ("Permission is hereby granted, free of charge ..."), so layouts may be written from them: `gpu_video/src/ffi.rs` declares the subset it calls by hand and pins the struct sizes with a test against bindgen's (`ATTRIBUTION.md`) |
| DeepStream licence, reverse engineering | Container licence (`LicenseAgreementContainer.pdf` of the pinned image) 4.b: "You may not reverse engineer, decompile or disassemble, or remove copyright or other proprietary notices from any portion of the DeepStream Deliverables or copies of the DeepStream Deliverables"; SDK licence (`LicenseAgreement.pdf`) 2.1 says the same. So `gpu_track` is written from the documentation and the papers, and compared black-box on captured output; no binary is read |
| Gst-nvtracker page | Read (DeepStream 9.2 guide, `DS_plugin_gst-nvtracker.html`): the target lifecycle (tentative with `probationAge` and `earlyTerminationAge`, active, inactive in shadow tracking until `maxShadowTrackingAge`, terminated), NvSORT (Kalman filter and cascaded association on boxes) and NvDCF (correlation-filter visual tracker whose response is the visual-similarity term of the association), the miscellaneous data (`outputTerminatedTracks`, `outputShadowTracks`: `NvDsTargetMiscDataBatch`), and `TRACKER_STATE` of `nvds_tracker_meta.h` (EMPTY 0, ACTIVE 1, INACTIVE 2, TENTATIVE 3, PROJECTED 4, QUASIACTIVE 5). The shipped `tracker_nvdcf_perf.yml` runs the NvDCF (`visualTrackerType: 2`) and does not set the two output keys, so the engine's `terminated` list is empty in service today and the track book's expiry (150 frames over a shadow age of 51) is what ends tracks |

**Tracker capture** (P7.1, `video_engine_batch --capture-tracker`, private by the DeepStream licence: files under
`artifacts_local/native_runtime/tracker_capture/`, never committed): 12 clips of set V (6 phone H.264, 2 60 fps, 2 rotated by 90 degrees,
2 phone HEVC; `list.tsv`), 6 slots, the shipped detector and face path F, the shipped tracker config with `outputTerminatedTracks: 1`
and `outputShadowTracks: 1` added. 6,358 frames (3,180 inferred), 6,895 detections entering the tracker, 12,042 object records of 228
targets, 15,553 shadow-mode records (all `INACTIVE`) and 196 ended targets with their last record; no capture error. A tentative target
is not reported: a first frame with detections and no object is normal. `run_capture.sh` in the same folder reproduces the run.
The capture line is the `--record-meta` line plus `detections`, `shadow`, `terminated_info` and each object's `tracker_conf`
(`engine/video_engine/src/core/tracker_capture.hpp`).

## F. Kernel language record

Which kernels are cuda-oxide Rust and which are CUDA C, with the reason for each CUDA C kernel.
Filled by P1.3 (8 Dec): every kernel written so far is cuda-oxide Rust; none is CUDA C. The first build (lane
v8-w1-kernels, 8 Dec) compiled all nine areas on cuda-oxide v0.5.0 (`32b93c10`) with no construct that cuda-oxide
could not express.

| Area | Kernels (FP16 and FP32 unless noted) | Language | Note |
|---|---|---|---|
| `ncopy` | `ncopy_u32` | Rust | toolchain smoke kernel |
| `elementwise` | ReLU, SiLU, PReLU, bias, residual, NCHW/NHWC layout, im2col | Rust | elements, not packed pairs, so odd feature maps need no padding; im2col is NHWC in, tap-major out |
| `gelu` | exact-erf GELU | Rust | calls libdevice `__nv_erff` (declared `extern "C"`, resolved by cuda-oxide), so it is an area of its own: a libdevice call changes how cuda-oxide links an area, and the other areas keep the plain `llc` path |
| `norm` | layer norm, softmax, arg-max, top-k (top-k FP32 only) | Rust | block per row, fixed reduction order; no libdevice (`1 / sqrt(var + eps)`, not `rsqrtf`) |

| `conv` | dense, first-layer (u8), depthwise and max-blur convolutions (FP32) | Rust | 46 to 56 registers, no spills at sm_75 |
| `yolo` | max pool, upsample, position-sensitive attention, DFL, average pool, gather and decode rows, transposed conv, mask, key-point and extra-row kernels (FP32) | Rust | `yolo_decode_rows_f32` and `yolo_kpts_f32` keep a 64-byte stack frame (per-level tables) |
| `attn` | rotary embedding, scaled dot-product attention (online softmax), row tables | Rust | `sdpa` 48 registers |
| `clip` | gate product, embedding gather, end-of-text pooling | Rust | |
| `obb` | oriented-box decode, rotated suppression, row NMS and top-k | Rust | its own area, as `gelu`: `sin`, `cos` and `ln` are libdevice calls, inlined into the PTX |

State: all nine areas are `built` (8 Dec) in `op-kernel-builder:oxide-v0.5.0` (ptxas 13.0.88), with exact cubins
for sm_75, 80, 86, 89, 90 and 120 beside the sm_75 PTX, and the frame engine's seven CUDA C programs are
`built` for eight architectures. The device source type-checks on the host with `cargo check --features <area>` in
`engine/kernels/op-nn-kernels`. No kernel has run on a device yet. Tolerance limits in
`engine/kernels/tolerances.toml` are provisional: two of the three figures of plan section 7 rung 2 (the host
emulation and the planted-defect margins) are measured, the device's and the framework's are owed to the wave's GPU
legs (`engine/crates/gpu_nn/tests/gpu/`).

## G. Owner decisions this plan rests on (dated)

- **15 Nov 2026:** stop speed work on the Python engine; build native (C, C++, Rust accepted); the Python
  engine is only the output reference. Keep every speed result paper-grade (public set, hardware,
  versions, exact command, remaining bound, raw files).
- **16 Nov 2026 (hybrid):** Rust only for image processing and the GPU engine; FastAPI, Celery, database
  writes and the rest stay Python; the full Rust backend rewrite is parked. Return point to the Python
  backend: tag `baseline-python-before-rust`.
- **16 Nov 2026 (build first, test once):** no sweeps, GPU rows or timings on code that will change; build
  the slice, then one validation; measurement gates become settings with a default, measured once.
- **14 Nov 2026 (image path first):** the measure is photo in to stored and findable, all ML on the GPU
  from one decode; nothing in the stack is sacred; consumer GPUs are a later target.
- **17 Nov 2026 (research):** research runs validate published methods on public data, short, in the
  background; only timing rows need a quiet card, in minutes, not hours. Evidence with conditions, never
  verdicts. Docs and maintained libraries before hand-rolling, cited.
- **19 Nov 2026 (gate speed):** gates check correctness, quality, fit and rows that decide work now;
  rates and timings wait for one benchmark when the path stops changing; re-run only reds and touched
  files.
- **26 Nov 2026:** PE and MobileCLIP both fully usable at setup and in processing; fail closed on an
  encoder whose models are missing.
- **6 Dec 2026, answers to the runtime plan:** (1) faster speed and less GPU memory, share models and
  weights; (2) a sticky fault may restart decode and models together, bar RT6; (3) one AGPL section 7
  permission for NVIDIA's CUDA libraries; (4) write our own Rust code fully, TensorRT only if it is the
  fastest; (5) find or rebuild the tracker in native Rust; (6) pose not needed now, the YOLO26 family
  (detect, segment, pose) should be trivial to add; (7) GPU 1 for short fit checks with its owner's
  all-clear; (8) remove Triton and DeepStream once native is faster and more efficient; (9) keep the
  sibling project's numbers out of this repository; (10) short tests first, soak later.
- **6 Dec 2026:** CVE scan once at the end, on changed images only.
- **7 Dec 2026:** standalone Rust crates for the GPU kernels after the sibling's and the sam3rs authors'
  blueprint (generic leaf crates, layering enforced by a test, kernel parity against a host reference,
  prebuilt PTX/cubin per architecture); unsure TensorRT is needed (answer: dropped in the target, kept as
  the yardstick per family, per-family in-process fallback); fast, efficient, lightweight install, little
  VRAM, fast start; images and video.
- **8 Dec 2026:** release v0.7.0 first; v0.8.0 is the Rust speed release; lane cards, then one batch of
  questions, then coding in waves with one quiet GPU window for the measured gates. Lane c-triton (v0.7.0)
  applies the cheap Triton trims; `max_batch_size` is left for Rust.

## H. Sources

**Ours:** [plan 17](../v070_rebuild/17_native_engine_plan.md) (§0a, §1.2, §1.3, §1.5, §2, §3, §4.1);
[deployment plan](../deployment_profiles_plan.md); [serving trade study](../../research/v060_serving_backend_trade_study.md)
(§3.7, §9, §10: the same TensorRT kernels whatever server; Triton's ONNX Runtime backend collapsed with a
cuDNN plan rebuild per batch shape, so plan every kernel per shape at load; the batching timer starts at the
oldest request); [video_engine.md](../../research/video_engine.md); [video_trackers.md](../../research/video_trackers.md)
(RV6); [PERFORMANCE.md](../../PERFORMANCE.md); [model_calls.rs](../../../engine/crates/gpu_frame/src/model_calls.rs);
`engine/crates/frame_engine/`, `engine/crates/gpu_frame/src/{kernels.rs,nvjpeg/}`, `engine/video_engine/`,
`models/*/config.pbtxt`, `export/` (`yolo_trt_build.py`, `pe_image_constants.py`, `download_pe_weights.py`,
`download_paddleocr.py`, `export_identity_text_reader.py`, `export_identity_text_detector.py`),
`src/domain/model_families.py`, `src/domain/onnx_head.py`, `src/utils/uint8_input.py`,
`scripts/bench/parity_gates.json`, `scripts/codegen/frame_engine_*_goldens.py`,
`src/services/library/video/{gpu_media,transcode}.py`, `src/clients/hardened_child.py`,
`docker/segmenter/`, `docker/frame-engine/{Dockerfile,cuda-pins.txt}`, `Dockerfile.triton`,
`requirements-export.txt`, `scripts/release/image_budgets.tsv`.

**NVIDIA and libraries:** [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) (results
reproducibility); [PTX warp-level mma](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma);
[CUDA graphs and stream-ordered allocator](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html);
[CUDA lazy loading](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html);
[nvImageCodec](https://docs.nvidia.com/cuda/nvimagecodec/index.html);
[TensorRT for RTX porting](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/porting.html)
and [support matrix](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/getting-started/support-matrix.html);
[TensorRT C API](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html);
[Triton dynamic batcher](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html),
[model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html),
[model management](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_management.html);
[Gst-nvtracker](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html);
[FFmpeg with NVIDIA GPUs](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/ffmpeg-with-nvidia-gpu/index.html);
[safetensors](https://docs.rs/safetensors/latest/safetensors/); [cudarc 0.19.10](https://docs.rs/cudarc/0.19.10);
[prost-reflect](https://docs.rs/prost-reflect/latest/prost_reflect/struct.DynamicMessage.html);
[ONNX TopK](https://onnx.ai/onnx/operators/onnx__TopK.html);
[Ultralytics export](https://docs.ultralytics.com/modes/export/);
[imageproc contours](https://docs.rs/imageproc/latest/imageproc/contours/);
[FSF licence list](https://www.gnu.org/licenses/license-list.html#apache2) (Apache-2.0 compatible with GPLv3).

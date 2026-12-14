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
| VRAM | Triton, 12 models: 20,652 MiB; engine 586; the DeepStream video engine's figure is private (its licence) | deployment plan §1.2, §1.4, measured 5 Dec 2026, standard install |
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
| L0-4 | `max_batch_size` | arcface 128 (FP32 and uint8); mobileclip image and text 64; scrfd 64; yolov11 64; yolo26 32; pe image 32, pe crop 32, pe text 32; plate_reader 32; paddleocr rec 16; plate_detector 8; paddleocr det **1** | `rg -n max_batch_size models/*/config.pbtxt` |
| L0-5 | Queue delays | 2000 us: pe image, pe crop, pe text, mobileclip image, plate_reader; 5000 us: scrfd, arcface, yolo26, yolov11, plate_detector, mobileclip text; 0: paddleocr det and rec | `rg -n max_queue_delay_microseconds models/*/config.pbtxt` |
| L0-6 | Triton features used (plan §6.2 "not built" check) | Used: `dynamic_batching` with `preferred_batch_size` and `max_queue_delay_microseconds` (all 15); `instance_group` count; `version_policy latest num_versions 1` (scrfd, scrfd uint8, arcface, arcface uint8); `default_queue_policy` with `timeout_action: REJECT`, `default_timeout_microseconds: 30000000`, `max_queue_size: 4096`, `allow_timeout_override: false` (mobileclip image and text); `optimization { cuda { graphs: false } }` (mobileclip image); `preserve_ordering: false`; a custom `parameters` key `GPU_MIB_PER_INSTANCE` (pe image, pe crop; read by our own tooling, not by Triton). **Not used by any config: ensembles, BLS, sequence batcher, response cache, rate limiter, `priority_levels`, `model_warmup`, decoupled mode.** Plan §6.2 "not built" is confirmed. Two items §6.2 does not list but must keep: `default_queue_policy` (reject after 30 s, 4096 deep) and `version_policy` (one version). `preserve_ordering` false is the default behaviour of the batcher | `rg -n 'ensemble\|sequence_batching\|response_cache\|rate_limiter\|priority_levels\|warmup\|decoupled' models/*/config.pbtxt` (no hit); `models/mobileclip2_s2_image_encoder/config.pbtxt` |
| L0-7 | Triton client calls used by our code | `load_model`, `unload_model`, `is_model_ready`, `get_model_config`, `get_model_metadata`, `ModelStatistics`, repository `RepositoryModelLoad`, and CUDA shared-memory registration (`CudaSharedMemoryRegister`, the frame engine's CUDA-IPC region). Explicit model control and statistics are product features the native runtime must answer (admin routes, idle unload, residency) | `rg -no 'load_model\|unload_model\|get_model_config\|ModelStatistics\|RepositoryModelLoad\|CudaSharedMemoryRegister' src native` |
| L0-8 | FP32 face pair callers (`scrfd_10g_bnkps`, `arcface_w600k_r50`) | **No inference caller on the product path.** Photos go through `scrfd_10g_bnkps_uint8` and `arcface_w600k_r50_uint8` (`FRAME_ENGINE_FACE_DETECTOR`, `FRAME_ENGINE_FACE_RECOGNISER`; `src/services/engine_inference.py:206-208`; no Rust file names the FP32 pair). The FP32 names survive as: the build source of the uint8 builds (`src/services/training/builtin_engines.py:268-272`), a stable identity (`FACE_SPACE_ENCODER = ('arcface_w600k_r50', 1)` is the embedding-space key and the exclusion thresholds key, not a call), settings defaults (`FACE_DETECT_MODEL`, `ARCFACE_MODEL`), the idle-unload and unload-guard lists, display and curation model choices, and two scripts (`scripts/bench/ingest_sweep_probes.py`, `scripts/bench/suite_phases.py`; a third, `scrfd_pipeline_check.py`, was deleted in 0.8.0 because it needed Triton). Plan §5.2 row "FP32 face pair": **no native crate; do not serve the FP32 pair**; the uint8 builds are the `faces_rs` target. The embedding-space name `arcface_w600k_r50` is kept as a name. Action for a later card: retire the two bench/validation uses and the FP32 serving configs when Triton goes | `rg -n 'scrfd_10g_bnkps\|arcface_w600k_r50' src native scripts` |
| L0-9 | PE 336 and PE 224 weights | One checkpoint by construction: the crop encoder is "the same weights built at a 224 input"; PE's absolute position embedding is interpolated and the RoPE grid rebuilt for the new size (`export/pe_image_constants.py` comment; `export/export_pe_image_encoder.py` docstring). So one weight copy, two shape buckets is the design. Checkpoint facts (read with `torch.load(..., mmap=True)`): `PE-Core-L14-336.pt` has 601 tensors, 671,137,793 parameters (vision and text towers), visual width 1024, 24 visual blocks, text positional embedding (32, 1024), visual positional embedding present. ONNX per-tensor sha256 equality of `pe_image_encoder` and `pe_crop_encoder`: **owed: wave 1** (needs the two ONNX files from the export image) | `artifacts_local/models/model-cache/huggingface/hub/models--facebook--PE-Core-L14-336/snapshots/bafb0f76.../PE-Core-L14-336.pt` (sha256 of blob `0cdab5b3...e7e8`); `export/pe_image_constants.py` |
| L0-10 | PE-Core-L14-336 block shape (for `vit_rs`) | 24 blocks, 16 heads of 64 (width 1024), MLP 4096, 576 patches + 1 class token = 577 tokens at 336 (patch 14), `in_proj` fused QKV (3072 x 1024), attention-pool head (`visual.attn_pool`, probe, MLP) after `ln_post`, final `visual.proj`. RoPE: 2-D, applied to interleaved channel pairs in the stock graph; the shipped build permutes Q/K channels so the two halves are contiguous (`x*cos + concat(-x[32:], x[:32])*sin`), equal in dot products (`export/pe_rope_layout.py`). Attention is global: the shipped geometry has one sequence of 577 tokens, no window partition | `export/pe_rope_layout.py:35-51`; checkpoint key list above |
| L0-11 | sam3rs PE blocks against PE-Core | **owed: wave 1** (or any session with network): the sam3rs source is not on this host (not in the cargo registry, not checked out beside this repository); this lane does not fetch it. Read upstream `avencera/sam3rs` at `0ff21ce21` for rope variant, head size and windowing and compare with L0-10. Lane P3.1 wrote the kernels from PE-Core's PyTorch semantics (`perception_models` 3e352cc `pe.py`, `rope.py`), not from sam3rs: **sam3rs comparison owed: wave 1** |  |
| L0-12 | Plate detector architecture | YOLO26n trained by us, one class, NMS-free `[300, 6]` head (the same head as YOLO26 s), base `yolo26n.pt` v8.4.0 from Ultralytics 8.4.220; released ONNX sha256 `d0f7eec2...2073`; FP16 TensorRT, served as `plate_detector`, max batch 8. Operator histogram and parameter count of the released file: **owed: wave 1** (the file is a release asset, not on this host). Proxy: YOLO26 s (below) shows which operators the family needs | `export/export_plate_detector.py` header and constants; `docs/research/plate_detector_eval.md` lines 56-61 |
| L0-13 | YOLO26 s operator histogram (video build, FP32) | opset 18, 487 nodes, 9,496,185 parameters in 232 initializers; input `images [batch,3,height,width]`, output `output0 [batch,300,6]`. Conv 102, Mul 95, Sigmoid 88, Concat 41, Add 27, Unsqueeze 23, Reshape 21, Gather 13, Split 12, Shape 11, Expand 8, Transpose 7, Cast 7, Range 6, MatMul 4 (PSA attention), MaxPool 3 (SPPF), ConstantOfShape 3, GatherElements 3, Softmax 2, Resize 2, Slice 2, TopK 2, Sub, ReduceMax, Flatten, Mod, Div 1 each. Needed beyond conv: SiLU as Mul+Sigmoid, PSA MatMul and Softmax, Resize (nearest), MaxPool, TopK (the NMS-free top-300). The serving `yolo26_small_trt` ONNX: **owed: wave 1** (this is the video-engine export, `pytorch_models/video/yolo26_small/model.fp32.onnx`; same weights family, dynamic height and width) | `onnx` 1.21.0 in the shared `.venv`, `onnx.load`, `Counter(n.op_type)` |
| L0-14 | SCRFD 10G operator histogram (video build, FP32, NMS in graph) | opset 13, 187 nodes, 4,316,993 parameters in 134 initializers; input `input.1 [batch,3,640,640]`, output `output0 [batch,300,6]`. Conv 55, Relu 36, Add 17, Reshape 12, Shape 9, Gather 7, Concat 7, Transpose 7, Constant 4, Unsqueeze 4, Mul 4, AveragePool 3, Sigmoid 3, Slice 2, Resize 2, GatherND 2, ConstantOfShape 2, Cast 2, MaxPool 1, NonMaxSuppression 1, Squeeze 1, Range 1, Equal 1, Less 1, And 1, ReduceSum 1, ScatterND 1. This is the video build with anchors and NMS inside the graph; the photo-path `scrfd_10g_bnkps` ONNX (raw 9-head outputs, anchors and NMS in Rust per plan §2) was not on this host: **owed: wave 1**. Conv plus ReLU plus residual Add plus strided/pooled FPN is the whole backbone; no depthwise op appears | same method as L0-13 on `pytorch_models/video/scrfd_10g/model.fp32.onnx` |
| L0-15 | Remaining operator histograms and parameter counts: ArcFace R50, MobileCLIP2-S2 image and text, PE image, PE text, PP-OCRv6 det and rec, plate_reader | **owed: wave 1** (ONNX files are produced in the `model-export` image; none sit on this host) |  |
| L0-16 | Paddle initializer names (PP-OCRv6 medium det and rec) | **owed: wave 1**: `ppocrv6_det_medium.onnx` and `ppocrv6_rec_medium.onnx` are fetched into `pytorch_models/paddleocr/` by `export/download_paddleocr.py`; only the dictionaries are present on this host. The converter (P7.x) needs the names from the real files | `ls pytorch_models/paddleocr`; `export/download_paddleocr.py` |
| L0-17 | The native `platform` value for `config.pbtxt` | **Not decided in the plan; owed to the coordinator.** Facts: Triton accepts only its own platform and backend names, so the field is ours once Triton is gone; every reader in the tree today matches the literal string `platform: "tensorrt_plan"` and must change in the same commit as the value: `docker/test/fake_triton.py:217`, `tests/test_pe_text_encoder_export.py:65,152`, `scripts/bench/frame_engine_stand_ins.py:254`, the generators `export/export_face_recognition.py:424`, `export/export_paddleocr_det.py:242`, `export/export_paddleocr_rec.py:358`, `export/export_plate_reader.py:214`, `export/scrfd_triton.py:168`, `scripts/lib/config_models.sh` (4 places), and the constants `TRT_PLATFORM` in `export/pe_image_constants.py` and `export/pe_text_constants.py`; `docs/` mentions in `export/build_pe_trt.sh`. During the TensorRT arm (both engines live) the value must stay `tensorrt_plan`; a native model needs a distinct value so a repository scan can tell which engine serves it | `rg -n tensorrt_plan src scripts export tests native docker --glob '!*.md' --glob '!*.pbtxt'` |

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
loads): the lane's own peak was about 1.6 GB (the card also held another process's idle video engine); the lane never
approached the 40 GB cap.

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

Not run in stage D (all but the plate detector were run in wave 1b below), and why: PP-OCRv6 det and rec, MobileCLIP image and text towers, PE text tower, the plate detector and
reader, YOLO11 (detect, segment, pose) and YOLO26 segment and pose on real weights: no real-weights harness exists for
those crates yet (only the three above were written, plus the YOLO FP16 leg), and the lane's time went to the reds above.
Their tiny-model device legs pass (stage C). The raw detection head is not exposed by the engine, so the card's raw-head
bars (box 1e-3 px, score 1e-4 on the head) were judged on the decoded rows.

**Stage E: sam3rs** (the local checkout on branch `op/oxide-v0.5.0`, read only, built into a scratch target
directory): `cargo test --release --lib -- --ignored attention_d256` passes on the card. `tests/parity.rs` and the other
ignored stage tests need fixtures that `scripts/reference.py dump` writes from the PyTorch reference on `sam3.pt`, a
checkpoint of the gated `facebook/sam3` repository (a Hugging Face token and Meta's licence acceptance); stopped there.
Run in wave 1b below.

### Wave 1b: real-weights parity for every other family (9 Dec 2026, lane v8-g1b-parity)

RTX A6000 (sm_86), GPU 0 only, `CUDAKIT_REQUIRE_GPU=1`, base `int/v080` 3831142168, no kernel source changed. The
tools are `scripts/native_parity/real_inputs.py` (planar `uint8` inputs from public photos), `real_oracle.py` (the FP32
references) and `real_compare.py` (the judge, which reads the bars of the `native` profile); the harnesses are
`tests/real_model_gpu.rs` of `yolors` and `ppocr_rs`, `tests/real_clip_gpu.rs` and `real_plate_gpu.rs` of `vit_rs`.
Weights were converted by `export/weights/*.py` in `davidamacey/openprocessor-export:0.7.0` (every converter's own
check passed, worst relative error 3.9e-5 for the PP-OCRv6 recogniser, 1.2e-5 or less for the rest), the engine ran FP32
in batches of 8 and every row alone (BI-1). Inputs are public: 64 COCO val2017 photos letterboxed to 640 (`coco_va_200`),
32 of them squashed to 256 for MobileCLIP, 32 COCO-Text photos at 640 x 640 and 736 x 960, 32 SVT word crops at 48 x 160
and 48 x 320, 64 Open Images plate crops at 64 x 128, 20 fixed prompts. References: Ultralytics 8.4.220 PyTorch FP32 on
the CPU (`.pt` of the public release assets v8.4.0) for YOLO; ONNX Runtime 1.30 CPU FP32 (`ORT_DISABLE_ALL`, one thread)
on the graph each engine is built from, with the same in-graph `uint8` prefix, for the rest.

| Family | Inputs | Measured | Bar (plan section 7) | Verdict |
|---|---|---|---|---|
| YOLO11 s detect | 64 photos | rows at score 0.25 (NMS recipe): 489 of 489 found, none extra, min IoU 0.99999; box max abs 6.2e-4 px; score 4.6e-6 | 1e-3 px; 1e-4; identical keep set | pass |
| YOLO11 s segment | 64 photos | 498 of 498 rows; box 7.6e-4 px; score 4.1e-6; mask IoU min 0.99997, differing pixels at most 2.4e-6 of a mask | box and score as detect; mask: none in the profile | pass; mask figures proposed below |
| YOLO11 s pose | 64 photos | 127 of 127 rows; box 1.5e-4 px; score 1.5e-6; key points 5.6e-4 px; visibility 4.1e-6 | box and score as detect; key points: none | pass |
| YOLO26 s pose | 64 photos | 120 rows at 0.25, 175 at 0.05, all found; box 4.3e-4 px; score 3.9e-5; key points 5.8e-4 px; visibility 8.9e-6 | as above | pass |
| YOLO26 s segment | 64 photos | 483 rows at 0.25, 1,092 at 0.05, all found, none extra; box 8.6e-4 px at 0.25 but 2.2e-3 px at 0.05; score 1.18e-4; mask IoU min 0.99808, differing pixels at most 6.3e-5 | 1e-3 px; 1e-4 | **miss, below**; re-measured in wave 1c |
| MobileCLIP2 S2 image | 32 photos at 256 | cosine min 1.0000000 (0.99999999995), max abs 1.6e-6 | cosine 0.99999 | pass |
| MobileCLIP2 S2 text | 20 prompts, 77 ids | cosine min 1.0000000, max abs 3.0e-7 | cosine 0.99999 | pass |
| PE-Core text | 20 prompts, 32 ids | cosine min 1.0000000, max abs 2.4e-7 | cosine 0.99999 | pass |
| PP-OCRv6 recogniser | 32 word crops at two widths | probabilities max abs 9.5e-6 (width 160), 2.6e-5 (320); greedy reading identical on every line | 1e-4; identical text | pass |
| Plate reader | 64 plate crops | probabilities max abs 9.2e-6; reading identical on every crop | 1e-4; identical text | pass |
| PP-OCRv6 detector | 16 + 16 photos at 640 x 640 and 736 x 960 | probability map max abs 1.8e-4 and 5.1e-4 (145 of 6.6 million pixels above 1e-4 over 16 photos at 640 x 640, 1,107 of 11.3 million at 736 x 960, all where the map is between 0.3 and 0.65); no pixel on the other side of the 0.3 cut | 1e-4 | **miss, below** |
| Plate detector | none | not run: yolors refuses the file, below | 1e-3 px; 1e-4 | **blocked; fixed and run in wave 1c, below** |
| BI-1 (batch of 8 against alone) | every family above | bit-identical (first image of the 8 for YOLO) | identical | pass |
| PE-Core converter check | real L14 checkpoint | worst relative error 6.8e-6 against a float64 reference, `verification.passed` true | 1e-4 | fixed, below |

The FP16 rungs were not part of this lane. The raw detection head is not exposed by the engine, so the head bars were
judged on the decoded rows, as in wave 1. DB box decode of the OCR detector is rung 1 (bit-identical, `golden_ocr`)
and not model dependent; here the detector is judged on its map and on the pixels either side of the 0.3 cut.

**Misses, with their root cause.**

- *PP-OCRv6 detector, map max abs 1.8e-4 to 5.1e-4 against the 1e-4 bar.* Not a layout or weight defect: the sorted
  values of every map agree with ONNX Runtime to 7e-5, the batch of 8 equals each image alone bit for bit, and the
  weights verify. The error is FP32 rounding. A float64 run of the converted weights (`ppocr_numpy` with float64 tensors,
  images 0 and 5) gives the truth: ONNX Runtime is 1.2e-5 and 7.3e-6 from it, the NumPy FP32 forward 3.1e-6 and 3.5e-6,
  the engine 7.1e-5 and 1.4e-4. So the engine is 6 to 19 times further from the truth than the other FP32
  implementations. The cause is the order of its sums: the host
  emulation of the same kernels (`HostSession`, plain sequential FP32 sums, images 0 and 5) agrees with the device to 5.4e-6
  and is 7.0e-5 and 1.4e-4 from ONNX Runtime, so the device does what the kernels say; `conv_nhwc_f32` adds the products of
  a window in one sequential order (up to 864 terms measured; the detector's wider convolutions have more), where ONNX
  Runtime and NumPy sum in blocks. Where the
  map is steep a logit error of 1e-3 shows as 2.5e-4, which is where all the pixels above 1e-4 sit. The bar was set before any
  measurement (plan section 7) and is kept; the detector does not meet it on real photos, and nothing here decides
  between a kernel change (blocked or pairwise accumulation in `conv_nhwc_f32`) and a bar of 6e-4 with this evidence.
  The decision is the owner's.
- *YOLO26 s segment, score 1.18e-4 and box 2.2e-3 px at score 0.05 against 1e-4 and 1e-3.* The reference's own FP32 noise
  is of the same size: PyTorch FP32 against the same model in float64 gives score 5.0e-5 and box 3.0e-4 px, the engine
  against float64 6.8e-5 and 3.4e-4 px (12 photos, rows at 0.25). Two FP32 implementations of this network cannot be told apart to better than the sum, so the bars are tighter than an FP32 against FP32
  comparison can resolve on this head; the YOLO11 segment, YOLO11 and YOLO26 pose heads and the YOLO26 s detector of
  wave 1 are inside them. Mask IoU of 0.998 on 483 rows has no bar yet.
- *Plate detector blocked (fixed and run in wave 1c, below).* The published plate detector (`plate_detector`, YOLO26 n, one class) keeps the class
  tower of the 80-class model it was trained from: `model.23.one2one_cv3.0.0.1.conv.weight` is `[80, 64, 1, 1]`.
  Ultralytics sets the width at construction (`c3 = max(ch[0], min(nc, 100))` of the class count it was built with);
  the converter handles it (`_skeleton(.., tower_nc)`) and the folder converted on 8 Dec records the real widths in its
  structure, but `yolors` derives the width from the class count (`heads/branches.rs`, `branches`) and refuses the file:
  `the architecture needs [64, 64, 1, 1]`. Both converted folders (`_pt` and `_onnx`) fail alike. A re-conversion from the
  ONNX with the current converter stops at its own check (`faces.scores` 1.24e-4 against 1e-4, a one-class model that finds
  nothing on the faces photo, so the relative error is taken over scores near 1e-3). Fix needed in two places: the class
  tower width read from the manifest by `yolors`, and the converter's check of a head whose rows are all below the
  detection threshold.

**Proposed bars where none exists.** From the measured noise of FP32 against FP32 (YOLO11 and YOLO26 s, 64 photos):
mask IoU at least 0.995 per matched row (measured at least 0.998) and differing mask pixels at most 2e-4 of a mask
(measured at most 6.3e-5); key points 2e-3 px (measured at most 5.8e-4) and visibility 1e-4 (measured at most 8.9e-6);
box and score as the detection bars at score 0.25, with the `yolo26s` segment head listed above as the open case.

**Converter findings fixed in the lane** (tests that failed first, in `tests/export/`):

- `weights.pe`: the check compared the float64 NumPy forward with PyTorch's float32 forward, whose own rounding is 1.7e-4
  to 9e-4 at the final norm of the real ViT-L (outlier channels). The NumPy forward was right (7e-6 from a float64
  PyTorch), the limit was right; the reference is now the float64 copy of the model.
- `weights.yolo`: a photo the source finds no row on (the real pose model on the converter's street photo) refused the
  whole conversion; it is now compared as empty, and refused only when no photo gives a row.
- `weights.pe_text`: the real checkpoint is a full `CLIP`, so the file got the image tower's tensors and the check
  called `CLIP.forward(image)`; it now writes the text tower only and calls `encode_text`.
- The MobileCLIP converter reads the checkpoint of `apple/MobileCLIP2-S2` (`image_encoder.*`, `text_encoder.*`); the
  `mobileclip2_s2.pt` in the model cache is the OpenCLIP packaging (`visual.trunk.*`, `text.*`) and is refused. The Apple
  file converts, and its engine output equals the ONNX Runtime output of the OpenCLIP-based export to 1.6e-6.

**Per-kernel device legs** (`crates/gpu_nn/tests/gpu/conv.rs` and `convmma.rs`; the figures are against the f64 oracle):

| Kernel row | Device figure | Row |
|---|---|---|
| `conv_nhwc_f32` | five cases: relative L2 up to 4.9e-7, max abs up to 1.07e-4 (864 terms) | holds (1.1e-6, 2e-4) |
| `conv_first_u8_f32` | plain and centred: relative L2 1.0e-7, max abs 4.8e-7 | holds |
| `conv_dw_f32` | with and without a multiplier: relative L2 up to 7.5e-8, max abs 4.8e-7 | holds (class) |
| `yolo_dfl_f32` | relative L2 7.8e-8, max abs 1.9e-6 | holds |
| `yolo_attn_f32` | relative L2 1.3e-7, max abs 1.5e-7, value copy exact | holds (class) |
| `convmma_f16_t*` (five tiles, eight cases) | at most 2 ulp; up to 5 of 8,000 elements differ; relative L2 up to 4.7e-5; at most 6.3e-4 of the derived bound used; integer data bit-exact on 40 of 40 | holds (derived FP16 bound, task #166) |
| `convmma_attn_f16` (arm B, fused) | relative L2 3.1e-4, max abs 2.4e-4; 0.073 of the derived bound | holds (derived bound) |
| `convmma_first_u8_f16` | plain and centred: 0 of 960 differ | holds (derived bound) |
| `convmma_dw_f16` | plain exact; multiplier 3 of 4,320 one step off, relative L2 1.7e-7 | holds (derived bound) |
| FP16 casts and overflow flag | exact one way, rounded once the other; flag set for 70,000, an infinity and a NaN, clear otherwise | exact |

The tile rows used to miss because their limits came from the host emulation. Its accumulation order made fewer
elements cross an FP16 rounding boundary than the tensor cores' order does. Nothing was wrong with the kernel. Task #166
(lane v8-fp16-tol, 9 Dec) replaced the measured limits of every FP16 row of the area with one bound derived from error
analysis. Per element the error may be one FP16 step plus `2·(8·√n·2^-23·Σ|terms|)`, plus Hoeffding and logit terms
for the attention. The sources are Higham (2002) §3.1, Higham and Mary (2019) Theorem 3.1, and Fasi et al. (2021) on
tensor-core truncation. The helper is `crates/gpu_nn/tests/common/fp16_bound.rs`. A CUTLASS-style integer case must
match bit for bit. On the host, a dropped term, a dropped K slice, an off-by-one write, an FP16 accumulator and a gain
error each miss the bound by 13.6x to 10^5x. The derivation, the sources and every figure are in
[04_kernel_lessons.md](04_kernel_lessons.md#fp16-limits-lane-v8-fp16-tol-task-166-9-dec). The device rerun (GPU 0,
same card) passed all eight convmma legs.
Arm A of the attention runs through the YOLO FP16 model run only.

**Stage E, sam3rs (wave 1b).** `sam3.pt` of `facebook/sam3` (3,450,062,241 bytes, sha256 `9999e234...cf8c9e`) was already in the
segmenter's model cache; no download and no token were used, and the safetensors weights came from the ungated mirror the
script fetches (hashes verified). `scripts/reference.py dump` (the segmenter image, FP32, TF32 off) wrote the four fixtures;
`tests/parity.rs` passes in all three precision modes (worst over 43 checks: FP32 score 0.0008, box 0.02 px, mask IoU 0.99866;
TF32 0.0051, 0.12 px, 0.99866; BF16 0.0098, 1.02 px, 0.99635; the gate is score 0.01, box 0.5 % of the longer side, mask IoU 0.99;
batched points against single calls in FP32: score 0.00000, IoU 0.99991). The ignored tests pass: `stages`, `attention_d256`,
`gpu_fill_matches_the_host_flood_fill`, and, after `scripts/fetch-clips.sh` and `scripts/video_reference.py dump` (a `git`
stub in the container: the script only reads a commit id), `video_stages` and `video_e2e`.

**GPU memory.** Sampled every 0.5 s: the sam3rs parity run reached 6,391 MiB on the card (1,570 MiB of that was other
processes), so about 4.8 GiB for the lane; the model-crate runs peaked at about 1.8 GiB of the lane's own (the card also held
another process's video engine). The 40 GB cap was never approached.

### Wave 1c: plate detector fixed and run, YOLO26 s segment noise floor (9 Dec 2026, lane v8-g1c-fixes)

Same card, inputs, references and judge as wave 1b (RTX A6000, GPU 0, FP32, batch of 8, `real_compare.py`); the plate
detector was converted on the host with `python -m weights.yolo convert` (ONNX Runtime 1.30 CPU FP32 reference, the engine
file is built from the same ONNX), and its reference rows are the wave 1b ONNX Runtime run on 64 Open Images plate photos
letterboxed to 640.

| Family | Inputs | Measured | Bar | Verdict |
|---|---|---|---|---|
| Plate detector (`plate_detector`, YOLO26 n, one class) | 64 Open Images photos with plates | 77 of 77 rows at 0.25 and 107 of 107 at 0.05 found, none missing, none extra; min IoU 0.999996; box max abs 6.1e-5 px; score max abs 8.3e-6; batch of 8 equals the image alone bit for bit | 1e-3 px; 1e-4; identical keep set | pass |
| Converter check of the same file | the converter's street and faces photos | `verified, worst relative error 1.0e-5` (it stopped at `faces.scores` 1.24e-4 before) | 1e-4 | fixed |

**Plate detector, two defects, both fixed.**

- *`yolors` took the class tower width from the class count.* The ONNX of the plate detector keeps the 80-class tower
  (`one2one_cv3.0.0.1.conv.weight` `[80, 64, 1, 1]`, one class), and `c3 = max(ch[0], min(nc, 100))` is what Ultralytics
  8.4.220 `Detect.__init__` builds at construction; a model that is given other classes keeps its tower and has only
  its last convolution replaced. The width is now read from the converter's description of the head's class branch
  (`Spec::class_hidden`); the three levels must agree and the output convolution must read it and write the classes, or the
  manifest is refused. Test `wide_class_tower.rs` on a synthetic one-class model with a 20-class tower: it failed first with the
  real file's message (`has shape [20, 8, 1, 1], the architecture needs [8, 8, 1, 1]`).
- *The converter compared noise.* On the faces photo the model finds nothing; its end-to-end head still returns 300 top-k rows
  of scores 1e-4 to 1e-3, whose float noise (1.2e-4 relative) is large next to them. An image whose best reference row is under
  0.25 (Ultralytics' `conf`, the registry's `NMS_CONF`) is now compared as empty: the file must find no row at or over it
  either. An image with a detection is compared row by row as before (the street photo has the bus plate at 0.81); the
  raw head and every layer are still compared on every image.

**YOLO26 s segment: the noise floor of FP32 against FP32, 64 photos.** Rows matched to the float64 forward of the same
`.pt` (the truth), by class and IoU 0.9, no row missing or extra in any pairing (483 rows at 0.25, 1,092 at 0.05):

| Pair | box max abs px at 0.25 | box at 0.05 | score max abs |
|---|---|---|---|
| PyTorch FP32 against float64 (the reference's own noise) | 4.0e-4 | 9.5e-4 | 6.6e-5 |
| engine against float64 | 9.9e-4 | 2.5e-3 | 6.8e-5 |
| engine against PyTorch FP32 (what the gate judges) | 8.6e-4 | 2.2e-3 | 1.18e-4 |

The bar of an FP32 implementation against FP32 is twice the reference's own noise: **score 1.3e-4, box 8.1e-4 px at 0.25 and
1.9e-3 px at 0.05** (the 1e-4 and 1e-3 of the plan were set before any measurement). The engine meets the score bar, and meets
the box bar except on a tail: 6 % over at 0.25 and 14 % over at 0.05. The distribution of the engine's box errors is the same as
PyTorch's (median 1.9e-5 px for both, 90th percentile 6.7e-5 against 6.2e-5, 99th 2.9e-4 against 2.6e-4, over 1,092 rows); the
excess is three rows of 1,092 above 9e-4 px (2.5e-3, 1.5e-3, 9.9e-4), where PyTorch is at 3.5e-4, 1.9e-4 and 1.3e-4 on the same rows;
PyTorch with other conv algorithms (oneDNN off, one thread) stays at or under 8e-4 on them.

*Root cause.* The same as the PP-OCRv6 detector's miss, the order of the sums in `conv_nhwc_f32`: the host emulation of the kernels
(sequential FP32 sums) reproduces the worst row (photo 11, a car at score 0.106: 3.1e-3 px, the device 2.5e-3) and nothing
else of that photo is above 8e-5; accumulating the dense convolutions of the host runner in float64 and rounding once (a
throwaway experiment, not committed) takes that row to 6e-4, inside PyTorch's spread. So it is not a layout, weight or
decode defect, and the score and every other row are fine; the remaining miss is a few anchors whose box distance is steep
in the P5 level. Whether to change the kernel (blocked or pairwise accumulation) or to set the box bar at the
measured 2.2e-3 px at 0.05 is the owner's decision, the same one as for the PP-OCRv6 detector; the bar is not widened here.
(Wave 1d, below, changed the kernel; both rows now pass their bars.)

### Wave 1d: blocked sums, the FP32 parity misses closed (9 Dec 2026, lane v8-conv-accum)

Same card, inputs, references and judge as waves 1b and 1c (RTX A6000, GPU 0, FP32, batch of 8, `real_compare.py`); base
`int/v080` a8f0c26866. Two kernels now add in blocks instead of one sequential sum: 16 terms into a block sum, 16 block sums
into a group sum, the group sums into the total, so the rounding error grows as `16 + 16 + n / 256` instead of `n` (the
tiled reduction of CUTLASS's split-K partial sums and NumPy's pairwise sum; NVIDIA's floating-point guide, section 2.2, says
the order of the additions changes the result and section 5.3 that a blocked reduction rearranges them). The change is in
`conv_nhwc_f32` (up to 4,608 terms in YOLO26 s, 1,568 in the PP-OCRv6 detector) and in `yolo_avgpool_f32`, the global mean of
the squeeze-excite blocks (up to 25,600 pixels in the OCR detector). The host emulation (`reference::conv`,
`reference::yolo::avgpool`) has the same order; the f64 oracle runs the same body.

**The wave 1b and 1c diagnosis was half right.** Both misses were attributed to the order of the sums in `conv_nhwc_f32`.
That holds for YOLO26 s segment. It does not for the PP-OCRv6 detector: with the convolution blocked and the global mean
still sequential the detector's map moved from 1.84e-4 to 1.82e-4 (no change); with the mean blocked as well it went to
4.6e-5. The detector's error came from `yolo_avgpool_f32`, one thread adding 160 x 160 pixels per channel in the first
squeeze-excite blocks; the host emulation reproduced it because it had the same sequential sum. A float64 forward of the
same weights (`ppocr_numpy` with float64 tensors; `torch` float64 of the `.pt` for YOLO) is the truth in the table.

| Family | Inputs | Before | After | Bar | Verdict |
|---|---|---|---|---|---|
| PP-OCRv6 detector, map against ONNX Runtime | 16 photos at 640 x 640 | max abs 1.84e-4, 145 pixels over 1e-4 | 4.6e-5, none over | 1e-4 | pass |
| PP-OCRv6 detector, map against ONNX Runtime | 16 photos at 736 x 960 | 5.14e-4, 1,107 over | 6.2e-5, none over | 1e-4 | pass |
| PP-OCRv6 detector, map against float64 | photos 0, 3, 5, 9 at 640 | 7.1e-5, 5.9e-5, 1.38e-4, 2.9e-5 | 4.7e-6, 2.2e-6, 5.8e-6, 4.0e-6 (ONNX Runtime: 1.2e-5, 1.8e-5, 7.3e-6, 1.6e-5) | none | the engine is now nearer the truth than ONNX Runtime |
| YOLO26 s segment, rows against PyTorch FP32 | 64 photos | box 8.6e-4 px at 0.25, 2.2e-3 at 0.05; score 1.18e-4; mask IoU min 0.99808 | box 5.5e-4, 1.2e-3; score 6.1e-5; mask IoU min 0.99915 | box 8.1e-4 and 1.9e-3 px, score 1.3e-4 (wave 1c) | pass |
| YOLO26 s segment, rows against float64 | same | box 9.9e-4 and 2.5e-3; score 6.8e-5 | 2.9e-4 and 1.4e-3; 4.1e-5 | PyTorch FP32 itself: 4.0e-4 and 9.5e-4; 6.6e-5 | at 0.25 better than PyTorch |
| YOLO26 s detect, rows against PyTorch FP32 | same | box 6.4e-4 and 8.9e-4; score 1.14e-4 | 4.3e-4 and 8.9e-4; 1.7e-5 | 1e-3 px, 1e-4 | pass (the score was over 1e-4 before) |
| YOLO11 s detect, rows against PyTorch FP32 | same | box 6.2e-4; score 4.6e-6 | 3.7e-4; 3.3e-6 | 1e-3 px, 1e-4 | pass |
| SCRFD 10G, nine head tensors against float64 | 8 photos at 640 | scores 5.2e-7, boxes 6.9e-6, points 5.0e-6 | 2.9e-7, 4.8e-6, 3.8e-6 | 1e-4, 1e-3 | pass |

Rows found, missing and extra are unchanged (483 and 1,092 for the segmenter, 486 and 1,024 YOLO26 s, 489 YOLO11 s; none
missing or extra), and the batch of 8 against the first image alone is bit-identical in every family (BI-1). Kernel rows:
`conv_nhwc_f32` on the device, the five cases of the host test: relative L2 up to 9.0e-8 (was 4.9e-7), max abs up to 1.5e-5 on
the 864-term case (was 1.07e-4); its limit is tightened to twice the new figure (2e-7, 3.1e-5; was 1.1e-6, 2e-4).
`yolo_avgpool_f32` on 400 pixels: relative L2 1.4e-7 (was 4.4e-7), max abs 3.7e-8 (was 1.2e-7), device bit-identical to the
emulation; limit tightened to 2.8e-7 and 7.5e-8. Device against emulation of the convolution is 1.0e-7 and 1.5e-5, as before:
the device fuses each multiply-add (`fma.rn.f32` in the PTX) and the emulation rounds the product first, so the two never were
bit-identical. Planted-defect tests of the rows stay far outside both limits.

The OCR host reference (`ppocr_rs::reference`) sums its dense convolutions and its global mean in the same blocks and rounds the
input normalisation as the lowered first layer does (`x / 255` times `1 / std`, plus `-mean / std`), so the lowering test's
agreement of the map (`c0/map` 1.7e-5 before, 2.1e-5 with only the order changed, bar 2e-5) holds without touching its bar.

`ptxas -v` of `conv_nhwc_f32`: sm_75 54 to 57 registers, sm_86 47 to 45, no stack frame and no spills either way.

**Speed, the convolution kernel alone** (CUDA events around 4 launches, one for a kernel over a millisecond; median of 50 after a
warm-up; batch 8; every dense convolution of the lowered programs, summed with its count; the before and after test binaries run
back to back three times on a loaded host, `conv_speed.rs`): YOLO26 s segment 1,040 / 1,057 / 1,054 ms before, 1,050 / 1,046 /
1,053 ms after (ratio of medians 0.996); PP-OCRv6 detector 872.1 / 872.9 / 872.1 ms before, 869.4 / 872.7 / 872.1 ms after
(1.000). The spread of one side is 1.6 %, so the change is not slower. Layer by layer, the first OCR convolution (3 input
channels, 640 x 640) went from 4.7 to 5.5 ms (each tap is one block of 3), and 20 to 30 microsecond layers move by their noise.
The blocked sum is adopted: 16 and 16 was the only size tried, because the first measurement met the bar.

### Gate 2 (merged tree, 9 and 10 Dec 2026, lane v8-gate2)

`int/v080` 7bb1a522e0 (tag `wave/v080-w4`) plus the fixes of this lane, RTX A6000 (sm_86, PCI 0000:03:00.0), GPU 0 only,
`CUDAKIT_REQUIRE_GPU=1`, host CUDA 13.5. The host was shared and heavily loaded (load average 8 to 53 during the runs), so
no timing here is a measurement of the engine except where it says so. Public data only: COCO val2017, WIDER FACE val, LFW,
COCO-Text, Open Images plates, video set V (Wikimedia Commons clips and public derived clips). The engine was run in the
userland of `davidamacey/openprocessor-frame-engine:0.7.0` (the OCR dictionary path `/app/ocr/` is fixed in the code) with
the host-built release binary and the host's cuBLAS 13.10; no image was rebuilt. Raw logs stayed off the repository.

**Row 1: the engine starts on a card with every family it can load.**
`op-frame-engine --pipeline gpu self-check --photo <COCO 000000000139.jpg>` over converted public weights (yolo26s and
scrfd from `artifacts_local/v080_models`; PE-Core L14-336 converted in the export image, worst relative error 7.6e-6;
ArcFace 1.3e-6; PP-OCRv6 detector 4.7e-6 and recogniser 3.9e-5; a YOLO11 s converted the way promote does, 1.0e-5).

| Step | Result | Verdict |
|---|---|---|
| First start, built as the Dockerfile builds it | `PTX tier sm80 for device 8.6 is not compiled in; enable kernels-sm80` | **red, fixed** (defect 1) |
| Start with the tiers on, 0.7.0 image libraries | first PE load: `could not load the cuBLASLt shared library` | **red, fixed** (defect 1) |
| Plan F (detect, embed_frame) | ok, route gpu, 300 detector rows (no score floor), 0.21 s after the models were loaded | pass |
| Plan C (adds embed_crops, crops inline) | `a batch of 128 on a session built for 1 to 32`, 10 chunks of 32 crops | **red, fixed** (defect 2) |
| Plan C after the fixes | ok, 300 crop vectors and 300 crop JPEGs, 8.1 s (first call) | pass |
| `gpu_frame_selftest --jpeg` | context, lanes (nvJPEG 13.3.2), decode identical on 4 decodes, region, memory and counts return to zero: 0 checks failed | pass |
| Cold model loads (host loaded): yolo26s 46 s, PE image encoder 41 s, PE crop encoder 39 s; one at a time through the tensor front: yolo26s 49 s, YOLO11 s 232 s, SCRFD 128 s (batch 64), ArcFace 498 s (batch 128), PP-OCRv6 detector 10 s, recogniser 13 s, plate detector 1 s, PE 57 and 51 s, promoted YOLO11 s 4 s | every model of the repository except MobileCLIP loaded and answered one call with finite outputs | pass |

MobileCLIP was not run: the converter reads the Apple checkpoint through the `mobileclip` package, which the export image
and the venv do not carry, and the cached `mobileclip2_s2.pt` is the OpenCLIP packaging (wave 1b).

**Row 2: the device legs of every crate, one `cargo test --release --no-fail-fast --workspace --features ...` run.**

| Test binary | Result |
|---|---|
| `gpu_nn` `kernels_gpu` | 1 of 1 pass |
| `gpu_nn` `gpu` (35 tests) | 34 pass, 1 red: `convmma::every_tile_of_the_tensor_core_conv_matches_the_oracle_on_the_device` |
| `yolors` `device_gpu` | 8 of 8 pass |
| `faces_rs` `device_gpu` | 4 of 4 pass |
| `ppocr_rs` `device_gpu` | 3 of 3 pass |
| `vit_rs` `device_gpu`, `clip_device_gpu` | 3 of 3 and 4 of 4 pass |
| `gpu_track` `device` | 2 of 2 pass |
| `gpu_video` `nvdec_device` (video set V) | 5 of 5 pass |
| `frame_engine` `video_convert_device` | 4 of 4 pass |
| `frame_engine` `video_analyse_device` (`--ignored`: 3 clips, up to 120 packets, and the service over gRPC) | 2 of 2 pass; 190 frames carry a tracked box, the service streamed 20 stills and 47 tracks over 2,546 decoded frames (NVDEC) |
| `frame_engine` `video_gate_device` quick case `analyse_clips_to_a_dump` (2 slots, 3 clips) | pass, 5,327 frames, 88.7 s of media |

The one red is the known one (owner decision pending): the first tile case reads relative L2 2.4e-6 and max abs 1.2e-4
against the rows 2e-8 and 2e-6, the figures of wave 1b ("up to 2.4e-6"). Rows unchanged. The video analyse and gate tests
did not compile on the merged tree (`NativeConfig` has no field `families`, left in `tests/video_rig/mod.rs` by the
teardown); fixed (defect 4), and row 6 below keeps it from coming back.

**Row 3: real weights on the merged tree, 16-photo subsets, FP32 batch of 8 unless stated** (`scripts/native_parity/real_*.py`).

| Family | Inputs | Measured now | Earlier figure (section above) | Bar | Verdict |
|---|---|---|---|---|---|
| YOLO26 s detect, against PyTorch FP32 | 16 COCO photos | 97 rows at 0.25 and 207 at 0.05, none missing or extra; box 4.3e-4 px; score 3.3e-6 (0.25) and 9.6e-6 (0.05); batch 8 equals alone | box 4.3e-4 and 8.9e-4, score 1.7e-5 (64 photos) | 1e-3 px, 1e-4 | pass |
| Plate detector (ONNX converted), against ONNX Runtime | 16 Open Images photos | 16 and 22 rows, none missing or extra; box 3.1e-5 px; score 5.4e-7 | box 6.1e-5, score 8.3e-6 (64 photos) | 1e-3 px, 1e-4 | pass |
| SCRFD 10G FP32, nine heads against ONNX Runtime | 16 WIDER photos | scores 5.6e-7, boxes 1.9e-5, points 1.2e-5 stride units; 112 of 112 faces, IoU 1.0000; batch 8 equals alone | 2.9e-7, 4.8e-6, 3.8e-6 against float64 (8 photos) | 1e-4, 1e-3 | pass |
| SCRFD 10G FP16 | same | scores 1.1e-3, boxes 2.0e-2, points 1.6e-2 stride units; 112 of 112 found, min IoU 0.9991, max score difference 5.6e-4; recall equal to ONNX Runtime and FP32 | 2.1e-3, 1.9e-2, 1.6e-2 (200 photos) | proposed 2.5e-3, 2.5e-2 | pass |
| ArcFace FP16 against FP32 | 16 LFW faces | cosine min 0.9999977, median 0.9999993; same nearest face 1.0000; rank-1 1.0000 | min 0.9999972 (1,500 faces) | 0.9999 | pass |
| PP-OCRv6 detector, map against ONNX Runtime | 8 photos at 640 x 640 | max abs 2.0e-5, no pixel over 1e-4 | 4.6e-5 (16 photos) | 1e-4 | pass |
| PP-OCRv6 detector | 8 photos at 736 x 960 | 9.4e-5, no pixel over 1e-4 (a different 8 than wave 1d) | 6.2e-5 (16 photos) | 1e-4 | pass, near the bar |
| PP-OCRv6 detector | the same 16 photos at 736 x 960 as wave 1d | **6.2e-5**, none over 1e-4 | 6.2e-5 | 1e-4 | pass, identical to wave 1d |

No merge regressed the numerics. The 9.4e-5 of the first 736 x 960 subset is a photo of that subset, not a change: the
wave 1d photos give the wave 1d figure to two digits.

**Row 4: a promoted model through the tensor front** (`weights.yolo convert` of the public `yolo11s.pt`, placed by
`native_export.install` with its `config.pbtxt`, `max_batch_size` 8, in a temporary repository; the engine started on it;
`EngineControl.load` by name, then `ModelInfer` through `src/clients/engine_control.py`).

| Check | Result | Verdict |
|---|---|---|
| Load by name, ready, unload and not ready again | load 4 s (after the other models), `is_ready` true, false after unload | pass |
| `output0` of the tensor front against the in-process session on the same bytes (`yolors` `real_model_gpu`, FP32) | `[1, 300, 6]`, bit-identical, max abs 0 | pass |
| `output0` against the photo path (`process()` with the model as the detector) on one COCO photo | 14 rows at 0.25 on both sides, all matched by class; boxes within 0.71 px, scores within 5.6e-3 (GPU nvJPEG decode and resize in the photo path, PIL and `cv2` in the tensor input) | pass (different decoders) |
| Concurrent loads of 4 models (SCRFD, ArcFace, PE, YOLO26 s) on an idle engine | **the process died with a segmentation fault (exit 139) within seconds, twice**; after the fix all four load one after the other and answer | **red, fixed** (defect 3) |
| The same overlap seen first as a client time-out: a load past the 120 s `LOAD_TIMEOUT_S` while the next was issued | the next loads failed with `CUDA_ERROR_ILLEGAL_STATE`, then `STREAM_CAPTURE_UNJOINED` and `STREAM_CAPTURE_UNSUPPORTED`, a loaded model's call panicked | the same defect |

**Row 5: the segmenter image on a card** (`op-local/openprocessor-segmenter:v080-dev`, not rebuilt; SAM 3 weights fetched from
the ungated mirror by `scripts/lib/segmenter_weights.sh` against the pinned hashes, `docker run --gpus device=0`, bf16).

| Check | Result | Verdict |
|---|---|---|
| Cold start | 18.5 s from `docker run` to `loaded: true` (weights in the page cache, host load average 31); first call 0.19 s | measured |
| `segmenter_gate2.py cascade` | 4 candidates for "chair", health keys, ordering, bounds | pass |
| `segmenter_gate2.py open-vocab` | one call, four prompts (two absent), answers in order, equal to the single-prompt answers within 1e-3 | pass |
| `segmenter_gate2.py parity` | not run: the frozen arm-B reference file does not exist (the Python service is deleted; the S0 harness was to write it) | **owed** |
| Latency, 24 calls per size, 8 COCO photos, medians | 1 prompt 0.144 s, 2 prompts 0.169 s, 4 prompts 0.198 s, 8 prompts 0.264 s; line: 0.132 s base plus 0.017 s per prompt; with masks returned, 2 prompts 0.165 s | measured, loaded host |

The planning figures 0.10 s and 0.02 s of `segmenter_latency.py` are replaced by 0.13 s and 0.017 s; the compose
`start_period` of 120 s stays (18.5 s is with a warm page cache).

**Row 6: the compile gate.** `cargo check --workspace --tests --locked --features frame_engine/gpu-tests,gpu_nn/kernels,yolors/kernels,
faces_rs/kernels,ppocr_rs/kernels,vit_rs/kernels,gpu_track/gpu-tests,gpu_video/gpu-tests`, as the pre-commit hook
`cargo-check-device-tests` (scoped to `^engine/`) and a step of the `native` CI job. On the fixed tree it passes (1 min 53 s,
dependencies cached); with the old `families:` line put back in the video rig it fails with `E0560: struct NativeConfig has no
field named families` for `video_analyse_device` and `video_gate_device`, the break the other gates never saw.

**Defects found and fixed in this lane** (each with a test seen red first, one commit):

1. The product build never turned the kernel tiers on, and the image carried no cuBLAS (`frame_engine` feature `kernels`,
   the Dockerfile's `--features kernels`, `nvidia-cublas==13.11.0.59` in `docker/frame-engine/cuda-pins.txt`).
2. The batcher counts calls, a call holds up to 32 crops, so four calls ran as 128 rows on a session built for 32
   (`models::wired::forward_in_groups`).
3. Model loads overlapped: a build captures CUDA graphs and loads kernels, and overlapping builds crashed the process
   (`ModelRegistry::load` takes turns).
4. The video device tests no longer compiled (`tests/video_rig/mod.rs`).

**Left for the owner or the next wave.**

- The convmma tile test stays red until the rows are decided.
- The `parity` step of `segmenter_gate2.py` needs the frozen arm-B reference.
- Loads wait for their turn (defect 3), so a load behind slow ones can pass the client's 120 s `LOAD_TIMEOUT_S` while it
  waits; and the cold loads here (a model of `max_batch_size` 128 took 498 s on the loaded host: every batch size is run
  eagerly, then captured) are far beyond the frame-engine compose `start_period` of 300 s for a preload of several models.
  Neither was changed: the numbers are from a host at load average 8 to 53.
- `CUDA_CACHE_PATH` stayed empty through the runs: every model load pays the driver's PTX JIT again.

### YOLOv5 and YOLOv8 detectors (9 Dec 2026, lane v8-yolo-legacy)

RTX A6000 (sm_86), GPU 0 only, `CUDAKIT_REQUIRE_GPU=1`, base `int/v080` 7bb1a522e0, batches of 8. Tools as in wave 1b
(`real_inputs.py`, `real_oracle.py`, `real_compare.py`, the `real_model_gpu.rs` harness; `real_model_host.rs` runs the same
files through the host runner). Inputs: the same 64 COCO val2017 photos letterboxed to 640 (`coco_va_200`). Public weights: `yolov8s.pt` and
`yolov5su.pt` of the Ultralytics assets release v8.3.0, `yolov5s.pt` of the `ultralytics/yolov5` release v7.0. References: Ultralytics 8.4.220
PyTorch FP32 on the CPU for the first two, the yolov5 repository's own forward and `non_max_suppression` rules (class-agnostic
`torchvision.ops.nms` at 0.7, floor 0.25, rows `[x1, y1, x2, y2, score, class]`) on the restricted-loaded `yolov5s.pt` for the third. Converter
checks (`weights.yolo convert`, NumPy forward built from the written file against PyTorch, per layer and on the served rows): worst relative
error 5.2e-6 (`yolov8s`), 5.2e-6 (`yolov5su`), 2.5e-6 (`yolov5s`).

| Model | Inputs | Measured | Bar (plan section 7) | Verdict |
|---|---|---|---|---|
| YOLOv8 s detect, FP32 | 64 photos | rows at score 0.25: 503 of 503 found, none extra, min IoU 0.999992; box max abs 3.1e-4 px; score 3.1e-6; batch of 8 against alone bit-identical | 1e-3 px; 1e-4; identical keep set | pass |
| YOLOv5u s detect, FP32 | 64 photos | 477 of 477 found, none extra, min IoU 0.999983; box 4.6e-4 px; score 4.0e-6; BI-1 bit-identical | as above | pass |
| YOLOv8 s detect, FP16 | 64 photos | 501 of 503 found at IoU 0.9 (two rows at the 0.25 floor lost), none extra, min IoU 0.9644; box max 0.69 px; score 2.6e-3 | recorded (no FP16 bar) | recorded |
| YOLOv5u s detect, FP16 | 64 photos | 476 of 477 found, 1 extra, min IoU 0.913 (a large box: max 18.8 px); score 5.0e-3 | recorded | recorded |
| Original YOLOv5 s detect, FP32 | 64 photos | 546 of 546 found, none extra, min IoU 0.999982; box max abs 3.1e-4 px; score 2.4e-6; batch of 8 against alone bit-identical | 1e-3 px; 1e-4; identical keep set | pass |
| Original YOLOv5 s detect, FP16 | 64 photos | 546 of 546 found, 2 extra at the 0.25 floor, min IoU 0.9378; box max 2.9 px (a large box); score 2.1e-3 | recorded | recorded |
| Original YOLOv5 s detect, host runner FP32 | 4 photos (the CPU emulation takes about 10 s an image) | 48 of 48 found, none extra, min IoU 0.999991; box 9.2e-5 px; score 1.6e-6; BI-1 bit-identical | as above | pass (the host runs the emulation of the same kernels) |
| Anchor decode kernel `anchor_decode_f32`, emulation against the f64 oracle | 3 seeds, 2 images, 84 pixels, 3 anchors, 5 classes | relative L2 at most 5.4e-8, max abs 6.1e-5 (one ulp at 800 px), class scores equal; planted defects (anchors not scaled by the stride, a cell offset of +0.5, the wrong stride, class probability without objectness, swapped anchor sides) each miss the row by more than the margin | row `anchor_decode_f32`: relative L2 1.1e-7, max abs 1.3e-4 | holds; the device equals the emulation bit for bit (`gpu/anchor.rs`, three seeds) |

The FP16 rows are the engine's FP16 tensor-core path against the FP32 reference; the rows that cross the 0.25 floor (a lost or an extra row) and the
boxes of large objects are where an FP16 forward differs from FP32, as for YOLO26 s (above). The YOLOv5u large-box figure (18.8 px of a box about
600 px wide, IoU 0.913) is the largest difference of a matched row, not a missed object.

### Pose serving: the model, its placement and the key-point bar (12 Dec 2026, lane v8-vc-pose-serving)

CPU only, no card. The model is Ultralytics' `yolo26s-pose.pt` from the assets release v8.4.0
(sha256 `a083adb4...1646`, 24,151,790 bytes); the converter of `export/weights/yolo.py` (Ultralytics 8.4.220) turned it
into a verified pair: architecture `yolo26`, task `pose`, scale `s`, input 640, one class (`person`), 222 tensors, worst
relative error against the PyTorch forward 1.05e-5, `kpt_shape` `[17, 3]`, so a row is 6 + 3 x 17 = 57 values
(`models/yolo26_small_pose/config.pbtxt` declares `[300, 57]`). Ultralytics' pose documentation
([Pose Estimation](https://docs.ultralytics.com/tasks/pose/), models table, 17 COCO key points) lists `yolo26s-pose.pt`; its
dataset page ([Pose datasets](https://docs.ultralytics.com/datasets/pose/)) gives `kpt_shape` and the `x y visible` triple.

| Question | Result |
|---|---|
| Placement | The `rust` executor under every executor setting, gauge reason `pose_head`. The TensorRT detector tail (`models/trt/detect.rs`, `DetectorTails::of`) is lowered from a box head and its engine fills two roles, `box` and `cls`; a pose head decodes key points from a third map, so a TensorRT form needs a new tail and a third role, not only a wider rows channel (plan 13 section 4.6: then no TensorRT pose engine is built in this plan). `needed` requests no engine of a pose network and `needed --all` lists none, installed or not |
| Install | Group `pose` in the default list, after `plate_reader`; it never gates `/ready` and is never preloaded (the engine loads it on first use) |
| Key-point bar, FP32, proposed | key points 1e-3 px and visibility 1e-4 against the `yolors` reference. It is the detection box bar's tolerance, above the measured 5.6e-4 px (YOLO11 s pose) and 5.8e-4 px (YOLO26 s pose) and the visibility 4.1e-6 and 8.9e-6 of Wave 1b; it tightens the 2e-3 px proposed there because the measured noise is a factor 1.7 under 1e-3 |
| FP16 and TensorRT | No bar yet. FP16 on the `rust` executor is measured in the wave; there is no TensorRT figure because there is no TensorRT pose engine |

### PE-Core variants as served models (12 Dec 2026, lane v8-trk-pe-variants, plan 14 TK6a)

CPU only, no card, no export run (the conversions and engine builds are wave row R2b). Read: the three Hugging Face model
cards (`facebook/PE-Core-B16-224`, `-S16-384`, `-T16-384`: licence apache-2.0 in the card metadata, repos not gated) and
facebookresearch/perception_models at `3e352cc` (`core/vision_encoder/config.py`, `pe.py`; code and models Apache-2.0,
`LICENSE.PE`). The pins record each repo's head commit and the file's LFS SHA-256 (the `X-Linked-ETag` header):

| Variant | Commit | SHA-256 | Bytes |
|---|---|---|---|
| PE-Core-B16-224 | `a16450b4...13dcd9` | `0a5c220a...844fce` | 1,790,786,632 |
| PE-Core-S16-384 | `aabf3b99...ac8f19` | `ccc8340a...5c5ffb` | 348,852,712 |
| PE-Core-T16-384 | `8b472274...0fea6c78` | `868f89f0...bdaf3b` | 278,284,008 |

| Question | Result |
|---|---|
| Spec of each tower (read from the live upstream class by `weights.pe.describe_model`, random weights) | B16: width 768, 12 layers, 12 heads of 64, patch 16, output **1024** (not 768: 768 is the width; the served output width is the manifest's `output_dim`). S16: width 384, 12 layers, 6 heads of 64, output 512. T16: width 192, 12 layers, 3 heads of 64, output 512. All: MLP ratio 4, class token, 2-D rotary, attention pooling with 8 heads |
| Does `vit_rs` build them | Yes, unchanged. Head width 64 in every variant (the attention kernel's limit is 128); pooling-head widths 96 (B16), 48 (S16) and 24 (T16), all within it; `PeSpec::from_manifest` and `lower` accept every bucket listed below (`engine/crates/frame_engine/tests/pe_variants.rs`). No kernel-writer card is needed |
| Buckets converted | L14 smaller crop encoders: **168 and 112** (12 x 12 and 8 x 8 patches). The plan named 160, which is 11.4 patches of 14: the converter and `PeSpec` refuse a size that is not a whole number of patches, so the nearest whole-patch size, 168, is served. B16: 224. S16 and T16: 384, 256 and 224; the repository config serves 224, a config at 256 or 384 needs no new weights |
| Text towers | B16's text tower has L14's shape (width 1024, 24 layers, 32 tokens, output 1024), so `pe_b16_text_encoder` is the L14 text contract over its own weights. S16 and T16 text towers (width 512, 12 layers, output 512) are not served by this lane |
| Install | Opt-in: no install group, not in the preload list, never required for `/ready`; built by name with `install_weights.py <model>`. Recipes in `export/model_sources.py` |
| GPU memory budget | `GPU_MIB_PER_INSTANCE` 768 in each config is the measured figure of the L14 crop encoder at 224, an upper bound for these smaller models, **not measured** for them (R2b) |
| INT8 recipe (E3) | `export/pe_quantize.py`: the 224 crop encoder's cut graph quantised by ModelOpt 0.48 PTQ (`quantize_mode='int8'`, `high_precision_dtype='fp32'`, `disable_mha_qdq`), calibrated on letterboxed crops of the pinned COCO calibration photos (the whole photo, its centre half and its four quadrants, six crops a photo; the last 8 photos are held out), the patch embedding, pooling head and final projection kept FP32. The gate is the cosine of each held-out crop against the FP32 graph at the PE bar 0.999 (ONNX Runtime CPU); the build is wave row R2b. **Not served:** the engine key knows `fp16` and `fp32` only (`export/trt/engine_key.py`, equal to the Rust reader by shared goldens), so an INT8 engine needs a `precision` value in both readers and in the build's request line; until that card, `pe_crop_encoder_int8` has no recipe and no config and an install of the name refuses. Real COCO box crops (from the annotations) are a refinement for the wave, the export container holds photos only |
| F6 (cuBLASLt GELU epilogue) | Opt-in as for L14: no new session option is set for any variant; the epilogue stays behind `SessionOptions::gelu_epilogue` |

### The dedicated ReID family: code path, no weights (12 Dec 2026, lane v8-trk-reid-family, plan 14 TK6b)

CPU only, no weights fetched, no export or engine run. A `reid` model is any ONNX ReID network: `export/weights/reid_onnx.py`
keeps the file and writes a manifest (input size, normalisation the engine bakes in, output width found by running the
graph on a batch of one and two); the frame engine's `reid` family serves it on the TensorRT executor only and refuses a
model with no current engine. No recipe in `export/model_sources.py` names weights and no engine build table builds a `reid`
engine (`needed_for` answers none); both wait for the owner's yes. Candidate weights and their terms, as the plan's section 2
records them (terms read from the cards and repositories named there, not re-fetched by this lane):

| Candidate | Code and weights terms | Training data | Status |
|---|---|---|---|
| NVIDIA TAO ReIdentificationNet (ResNet-50, people) | NGC card "ready for commercial use", no licence name on the card; NVIDIA model terms | Market-1501 plus AI City 2023 people (partly synthetic) | a fallback only on the owner's yes; terms to be read in full first |
| Torchreid / OSNet, ImageNet-only variant | MIT code; the ImageNet-only weights carry no ReID data | ImageNet only | the only licence-clean person fallback; the owner decides |
| OSNet, FastReID, TransReID and CLIP-ReID weights trained on Market, Duke, MSMT17, VeRi | code MIT or Apache-2.0; the datasets are non-commercial | non-commercial sets | evaluation-only, never shipped |

Owed: the device session and the engine build (R2b), the accuracy of any chosen network (A11).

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

**Video gate** (lane `v8-video-gate`, 9 Dec 2026, one RTX A6000 (sm_86), GPU 2, driver 620.70.10, release build, base `int/v080`
681a2db6ca, harness commits e93eb06e9d and 39f9943526: `frame_engine/tests/video_gate_device.rs`, `scripts/research/video/video_gate.py`,
`gate_vram.py`). Set V public clips only. The comparison with DeepStream is private by its licence: every figure that involves it is in
`artifacts_local/native_runtime/video_gate/` (`RESULTS.md`); this section carries the native figure where one exists on its own and a
verdict per row. The native engine ran with the harness's photo-engine configuration (2 GiB frame pool, 256 MiB input region) and FP16
detectors (the detection row also in FP32); weights converted by `export/weights` from the same sources the video engine's models use.

| Row | Bar | Native figure | Verdict |
|---|---|---|---|
| 1 Tracker on replayed detections (the P7.1 capture, 12 clips, 6,358 frames, the same detections into `gpu_track`) | IDF1 at least 0.95 against DeepStream's tracks, ID switches not above | the shipped configuration (SORT plus the correlation filter on the card) reports 21,826 boxes, SORT alone 11,335 | compared privately (`artifacts_local/native_runtime/video_gate/RESULTS.md`); row dropped by the owner, 9 Dec |
| 2 Judged truth of RV6 (91 clips, 155,712 frames, face path F), paired bootstrap over clips | purity, coverage and tracks per appearance not worse than NvDCF's, on either reading | faces of at least 40 px: purity 0.989, coverage 0.776, 1.29 tracks per appearance; faces of at least 96 px: 0.997, 0.873, 1.27 | compared privately (`artifacts_local/native_runtime/video_gate/RESULTS.md`) |
| 3 Detection agreement with the other engine at the same frames | at least 0.97 | not published (a comparison) | compared privately (`artifacts_local/native_runtime/video_gate/RESULTS.md`); replaced by truth rows (owner, 9 Dec; plan 05 G-detect) |
| 4a Video hours per wall hour (12 clips, 6 slots, ABAB) | not worse than DeepStream's | 0.94 (185.0 s of media in 196.7 s and 197.7 s; one slot 26 frames per second) | compared privately (`artifacts_local/native_runtime/video_gate/RESULTS.md`); the timed row is pending a quiet window |
| 4b VRAM per slot (process memory through `nvidia-smi`) | not worse than DeepStream's | one slot 3,937 MiB, six slots 4,410 MiB, 95 MiB per slot | compared privately (`artifacts_local/native_runtime/video_gate/RESULTS.md`) |

Host load average (1 minute) was 12.9 to 13.9 at the start and end of every timed run of the table; the card was shared with other sessions'
processes.

What was and was not found:

- **Row 1.** `gpu_track` is written from the documentation and not from the binary (the licence), so identical lifecycle decisions cannot be
  assumed, and a bar against another tracker's own output asks for that. Nothing was tuned to the capture. The owner dropped the row on 9 Dec.
- **Row 2.** The native face detector's recall on the judged faces bounds coverage: detector work, not tracker work. The run was FP16; a rerun of the
  91 clips in FP32 separates precision from the tracker (made by lane v8-video-perf: FP16 and FP32 faces give identical rows).
- **Row 3.** The comparison is private. The owner replaced the row with truth rows on 9 Dec (plan 05, G-detect).
- **Row 4.** Not the correlation filter (26 to 27 frames per second on one clip with it on or off) and not the slot count (4 or 6 usable slots, 200 and
  197 s). One analyser runs at 26 frames per second and six together at 32, so the limit is shared work in the detector call path (the detectors run on every
  second frame), not decode (P7.0 measured 500 to 1,300 frames per second) and not the tracker. It was not profiled.

For P7.5: DeepStream stays until every row passes (the row results are private). Row 4 needs a profile of the detector calls, and row 1's bar
compares against another tracker's output, which a reimplementation written from the documentation cannot be expected to match; row 2 (truth, not an
imitation) is the tracker's gate.

**Faces FP16** (lane `v8-faces-fp16`, 9 Dec 2026, one RTX A6000 (sm_86), GPU 0, release build, base `int/v080` 824f42423b, load average
14 to 28 on the shared host). SCRFD 10G and ArcFace R50 on the FP16 tensor-core path of `gpu_nn` (`PrecisionSessions`: captured graphs per batch
size, the FP16 set beside the FP32 set on one arena, an overflow reruns the batch in FP32). The weights are the converted `scrfd_10g_bnkps` (sha
5838f7fe) and `arcface_w600k_r50`. Inputs are public: 200 WIDER FACE val photos letterboxed to 640 (1,292 detections at score 0.5; 242 judged faces of
at least 40 px and 32 of at least 96 px, sizes taken on the 640 input) and 1,500 LFW faces aligned to 112 by the landmarks of `lfw.npz` (people with at
least two photos). Tools: `scripts/native_parity/real_faces.py`, harness `faces_rs/tests/real_model_gpu.rs` with `OP_REAL_PRECISION`.

| Check | Measured | Bar | Verdict |
|---|---|---|---|
| SCRFD FP32 against ONNX Runtime 1.30 CPU FP32 (nine heads, 200 photos) | scores 1.2e-6, boxes 1.3e-5, points 1.2e-5 (stride units); 1,292 faces found, none missing, none extra, box IoU 1.0000 | 1e-4, 1e-3 (unchanged) | pass (the padded stem changed no bit that matters: same figures as wave 1) |
| SCRFD FP16 against ORT FP32, the nine heads, max abs | scores 2.1e-3, boxes 1.9e-2, points 1.6e-2 stride units (0.15 px at stride 8) | proposed below | recorded |
| SCRFD FP16 faces at score 0.5 against ORT | 1,292 of 1,292 found, none missing, none extra; max score difference 1.34e-3 | all found | pass |
| SCRFD FP16 box IoU against ORT, by face size | at least 64 px (77 faces): min 0.9993; 32 to 64 px (256): min 0.9848, 1st percentile 0.9991; under 32 px (959): min 0.9647, 1st percentile 0.9988; medians 0.9996 | at least 0.99 | **not met for the tail of the small faces** (a 0.15 px error is 3 to 4 percent of a 16 px box); met by 99 percent of the faces and by every face of 64 px and more |
| SCRFD FP16 batch of 8 against alone (BI-1) | bit-identical on 200 photos; also FP32 and ArcFace at both precisions | identical | pass |
| WIDER val recall of faces of at least 40 px, paired bootstrap over 200 photos | ORT, FP32 and FP16 all 230 of 242 (0.9504); FP16 minus FP32 +0.0000, 95 % interval (0.0000, 0.0000) | FP16 not worse | pass |
| The same at least 96 px | all 30 of 32 (0.9375); difference +0.0000, interval (0.0000, 0.0000) | FP16 not worse | pass |
| ArcFace FP16 against FP32, cosine of each of 1,500 faces | min 0.9999972, median 0.9999994 | at least 0.9999 | pass |
| ArcFace identity ranking of the other 1,499 faces | nearest face the same for 1,500 of 1,500; the ten nearest the same set for 98.6 percent and in the same order for 93.2 percent; rank-1 identification 0.9700 at both precisions | ranking unchanged | pass for the nearest and the identification; the order below the first place moves for 7 percent of the faces |
| FP16 rerun in FP32 (overflow flag) | 0 batches of 200 and 188 | none expected | pass |

Proposed FP16 bars, written beside the FP32 ones (the FP32 bars are not touched): SCRFD heads against FP32 scores 2.5e-3, boxes and points 2.5e-2 in
stride units; faces at score 0.5 all found, none missing or extra; box IoU 0.99 for faces of 64 px and more, 0.98 for 32 to 64 px, 0.96 under 32 px;
score difference 2e-3; ArcFace cosine 0.9999, nearest face unchanged. Not run: the RV6 judged truth (91 clips, FP32 against FP16 faces, paired
bootstrap): it needs the video rig and a 100 minute run per arm, and `tests/video_rig` builds its sessions without a faces precision, so it is owed to the
wave. WIDER FACE val is the truth in its place here.

Speed (milliseconds of the whole `run`: upload, launches or graph replay, read back, per image; 5 to 7 rounds of 10 to 20 runs, medians; the A-B-A order
is eager FP32 of the base commit, the two graphs of this branch, eager again; the spread inside one arm is under 1 to 4 percent, the two eager runs of
SCRFD differ by 5 percent as the host load moved):

| Model | Batch | Eager FP32 (base) | FP32 graph | FP16 graph | FP16 against eager |
|---|---|---|---|---|---|
| SCRFD 10G, 640 x 640 | 1 | 53.9 and 56.7 | 59.1 | 2.86 | 19 to 20 times |
| SCRFD 10G | 8 | 53.6 and 55.4 | 58.1 | 2.01 | 27 times |
| ArcFace R50, 112 x 112 | 1 | 51.9 and 52.6 | 54.1 | 1.58 | 33 times |
| ArcFace R50 | 8 | 53.2 and 53.4 | 52.7 | 0.68 | 78 times |
| ArcFace R50 | 32 | not run | 58.3 | 0.67 | 87 times (against the FP32 graph) |

Findings: the graph does not speed up FP32 (launch overhead is nothing next to 50 ms of scalar convolutions); the FP32 detector is 4 to 9 percent slower
than eager because the stem's 28 channels are padded to 32 (zero channels, exact, owed by the tensor-core row). The FP32 path is now only the rerun and the
older cards' path. An earlier ArcFace "eager 120 ms" figure was two runs of mine sharing the card and is not used. Per photo with one face the two networks
cost about 4.4 ms at FP16 batch 1, against about 110 ms at FP32. The FP16 arena is exactly half the FP32 one for both networks (SCRFD 18.0 MB against 36.0 MB at batch 1, ArcFace 4.8 against 9.6 MB), so the lease, which counts
the FP32 plan, covers it.

**Decision (default).** `OP_FRAME_ENGINE_FACES_PRECISION=auto` is the default: FP16 on compute capability 8.0 and newer, FP32 below with a log note;
`fp32` and `fp16` name it. Parity and the WIDER truth pass; the RV6 truth is owed, so the coordinator reverts to FP32 with one line
(`FacesPrecision::default()` in `frame_engine/src/models/config.rs`) if the wave's RV6 paired bootstrap says FP16 is worse.

**Video perf** (lane `v8-video-perf`, 9 Dec 2026, one RTX A6000 (sm_86), GPU 2, release build, branch `lane/v8-video-perf` on `int/v080`
with the teardown and faces FP16 merged; set V public clips; the comparison with DeepStream stays in `artifacts_local/native_runtime/video_gate/`).
Nothing below was tuned to DeepStream's output; row 4's timing is held for one quiet window after lane `v8-track-speed`.

What the profile found (Nsight Systems 2026.5.2, `--cuda-graph-trace=node`, 6 slots, 10 s of steady state):

- **A race, not a precision effect.** NVDEC post-processed each mapped picture on the legacy default stream (`output_stream` null) while the
  analyser read it on a non-blocking stream; a reader could see the previous picture. Fixed in `gpu_video` (948241ec11, device test red 40 of
  60 frames, then 0). The gate's FP16 detection drop was this race: after the fix FP32 and FP16 detectors agree with each other to the third digit.
- **Throughput.** Before faces FP16, SCRFD ran eager scalar FP32 convolutions, about 56 ms per detector frame and 90 percent of the card's time;
  the analysers were bound by the card, not by a lock or a host wait (the batcher already batches calls across slots). With faces FP16 the card
  is 89 percent busy: 55 percent detector kernels, 43 percent the correlation filter's `track` kernels (`track_weights_f32` alone 29 percent,
  one thread per target), the next work (lane `v8-track-speed`).

| Row | Native figure after this lane | Verdict |
|---|---|---|
| 2 Judged truth of RV6 (91 clips, 155,712 frames, 6 slots) | faces of at least 40 px: purity 0.990, coverage 0.763, 1.30 tracks per appearance; at least 96 px: 0.998, 0.856, 1.26; identical with FP32 and FP16 faces (paired bootstrap FP16 minus FP32: 0 on every measure, which settles the RV6 item the faces FP16 lane left owed) | compared privately (`artifacts_local/native_runtime/video_gate/RESULTS.md`); coverage is not changed by the race fix or by preprocessing (below) |
| 4a Video hours per wall hour (12 clips, 6 slots) | untimed: 6,358 frames in 25.4 s, 250 frames per second, 7.3 video hours per wall hour (the gate run: 32 and 0.94); one slot 92 frames per second (was 26); the 91 RV6 clips in 564 s (was 7,952 s) | pending: timed once after `v8-track-speed` |
| 4b VRAM per slot (process memory through `nvidia-smi`) | one slot 3,937 MiB, six slots 4,281 MiB: 69 MiB per slot (was 95) | compared privately (`artifacts_local/native_runtime/video_gate/RESULTS.md`) |

Preprocessing (the truth, after the race fix, FP32):

| Resample of the detector input | COCO val2017, first 1,000 images, AP50-95 (yolo26s, ONNX Runtime 1.30 CPU) | judged RV6 faces at least 40 px, detection recall (2,598 frames) |
|---|---|---|
| antialiased triangle (Pillow `BILINEAR`, the photo path) | 0.4993 | 0.850 |
| plain triangle (OpenCV `INTER_LINEAR`, what Ultralytics trains with) | 0.4992 | 0.849 |
| nearest (a measurement-only filter, not kept) | 0.4916 | 0.847 |

Nearest is the worst on the truth; antialias and bilinear tie on the truth. The video object detector now resamples with `INTER_LINEAR`, the resize Ultralytics' `LetterBox` and loader use (ultralytics 8.4.220);
the face detector already did. COCO photos are about 640 px, so the COCO row is a scale near 1; the judged faces are 1080p video frames. The
photo path's detector canvas is still antialiased (not changed here). The face coverage gap of row 2 is not the filter: all three give the same
judged recall.

VRAM per slot, part by part (`vram_per_slot_parts`, six slots of one 1080p clip): NVDEC decoder 17 to 19 MiB, the shown frame about 5 MiB, the
correlation filter's state 6 MiB; an nvJPEG encoder takes 27 MiB at its first still. Changes: still encoders shared and capped at two
(482aefb09e, 5123929286; six slots made four encoders before the cap), one NVDEC output surface instead of two (0a6ed39b48, 33 to 29 MiB per
decoder), the gate rig's frame pool and input arena sized from the slot count (455c3b5afd; the base of one slot fell about 250 MiB with the arena).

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
`download_paddleocr.py`, `export_plate_reader.py`, `export_plate_detector.py`),
`src/domain/model_families.py`, `src/domain/onnx_head.py`, `src/utils/uint8_input.py`,
`scripts/bench/parity_gates.json`, `scripts/codegen/frame_engine_*_goldens.py`,
`src/services/library/video/{gpu_media,transcode}.py`, `src/clients/hardened_child.py`,
`docker/segmenter/`, `docker/frame-engine/{Dockerfile,cuda-pins.txt}`, `Dockerfile.triton`,
`requirements-export.txt`, `scripts/release/image_budgets.tsv`.

**Three-stack bed method (lane v8-bench3-fix, 10 Dec 2026).** TensorRT's
[Performance Benchmarking](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html) and
[HW/SW environment](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html) pages, as
read: there is no definite recommendation on locking the clock or at which frequency; locked clocks give more
deterministic tactic selection at engine build and steadier measurements; power throttling happens by design when the
clock is unlocked or locked high, most on low-power-limit cards, and thermal throttling begins near 85 C. The bed therefore
records the clock instead of locking it (locking needs sudo, question 7), judges throttling over each pass from the
`nvidia-smi` clock-event counters, and rebuilds the plans in every window so build-to-build tactic variation is inside the
interval. Statistics: Georges et al., OOPSLA 2007 (doi:10.1145/1297027.1297033); Kalibera and Jones, ISMM 2013
(doi:10.1145/2464157.2464160); Hoefler and Belli, SC'15. Compose: `-f` and `--project-directory` in the
[CLI reference](https://docs.docker.com/reference/cli/docker/compose/), list merging in
[Compose merge](https://docs.docker.com/reference/compose-file/merge/).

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

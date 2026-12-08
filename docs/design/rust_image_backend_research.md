> **Superseded (2026-12-08)** by the v0.8.0 master plan [v080_rust/00_plan.md](v080_rust/00_plan.md), its lane cards
> and [sources](v080_rust/02_sources.md); read those first. Kept as research evidence until deleted.

# Pure-Rust GPU image backend: research, parity method and phased plan

Status: **research and plan only, nothing built.** Written 2026-12-06 at the owner's request, for the
work that starts **after the `beta-completion` tag** (TRACKER section 12g item 6). Read-only research:
no product code, no builds, no containers, no GPU jobs.

This document **adds to, and does not replace,** the two plans already written for this goal:

- [native_image_runtime_plan.md](native_image_runtime_plan.md) (written 2026-12-06, owner answers in its
  section 12): the runtime design, crates, lanes, gates and deletion schedule. It lives on the
  integration branch `int/consolidate` (file `docs/design/native_image_runtime_plan.md` there); the main
  checkout's `main` branch does not have it yet.
- [sam3rs_plan.md](sam3rs_plan.md) (2026-12-05, same branch): SAM 3 through sam3rs.

What this document contributes: the survey of outside options with sources (section 3), the
**parity method** the owner asked for ("bit-for-bit, or within a stated tolerance, against today's
Python/Triton outputs", section 5), what to reuse from the sibling project's crates (section 4),
concrete refinements to both plans (sections 6 and 7), a phased plan with exit checks that the
native runtime plan's lanes slot into (section 8), and the design of **`yolors`**, a native Rust YOLO
runtime that is to detection what sam3rs is to SAM 3 (section 9, added the same day at the owner's
request).

Owner rule kept here: the sibling project's (OpenTranscribe's) numbers stay out of this repository
(native runtime plan, answer 9). Section 4 is qualitative.

## 0. The recommendation in plain words

**Build our own Rust runtime, as the native runtime plan already says, on the avencera/OpenTranscribe
stack: `cudakit` for the GPU host layer, kernels in Rust compiled to PTX ahead of time, cuBLASLt for the
matrix multiplies, weights as safetensors. Do not adopt a general framework (candle, burn, ort) for the
runtime.** Add three things the current plans do not yet have:

1. **A parity ladder with four rungs, not one bar.** "Bit-for-bit against Triton" is impossible by
   definition: today's TensorRT FP16 outputs are not even bit-identical to themselves between two runs,
   because a result depends on the batch it was computed in (measured: 94.6 % of crop vectors identical
   between two captures, `docs/PERFORMANCE.md`; plan 17 §1.2). So:
   - **Rung 1, bit-exact:** everything that is not a neural network (decode, preprocessing kernels,
     NMS, anchor decode, CTC, alignment, normalisation) stays **equal to the bit** to the Python
     reference, as the frame engine already proves with its golden files.
   - **Rung 2, per kernel:** each GPU kernel against an FP32 host reference in Rust, inside a written
     tolerance (bit-exact where the operation allows it, for example integer and copy kernels).
   - **Rung 3, per model in FP32:** our FP32 forward against a **frozen FP32 golden** written once by
     the source model run in FP32 on the CPU (ONNX Runtime CPU on the very ONNX file we build TensorRT
     plans from today, plus the PyTorch checkpoint where one exists), inside per-output tolerances.
     This is the "compare bit for bit or within a stated tolerance" rung.
   - **Rung 4, product agreement:** our FP16 runtime against today's Triton outputs with the
     repository's existing `precision` gate profile (`scripts/bench/parity_gates.json`): boxes at
     IoU 0.95, vectors at cosine p01 0.995 and median 0.999, OCR exact share 0.98. Its noise floor is
     Triton against Triton in the same hold.
2. **Run-to-run determinism as a feature we can have and Triton cannot:** a fixed cuBLASLt algorithm
   per shape fixes the summation order and therefore the output bits (cudakit `MatmulPlan`, persisted
   `MatmulAlgo`). With batch-invariant kernels our vectors can be bit-identical across runs and batch
   sizes. This is worth making a stated goal in FP32 mode and measuring in FP16.
3. **One model end to end first, YOLO26 small**, exactly as the native runtime plan's N1, but preceded
   by a **phase 0 that builds the golden set and harness before any kernel**, so every later lane has a
   fixed target. That model is built as **`yolors`**, a separate general crate for every Ultralytics
   detector we serve (section 9): its tensor-core convolution starts from the MIT-licensed kernels of
   yolo.cu, its YOLO26 graph from yolo26-rs and montgomery, its runtime habits from sam3rs and speakrs.

Why not a framework: candle, burn and ort each bring either a second engine with its own numerics and
memory manager (ort plus the TensorRT execution provider, a second build path), or general kernels with
no evidence at TensorRT's level for our models (candle, burn). The owner asked for our own Rust code
throughout (native runtime plan, answer 4). The avencera stack already proves the approach on two
production-shaped models (speakrs, sam3rs) and is Apache-2.0, which our AGPL-3.0 can include.

Why it is credible but not a sure win: no public evidence shows hand-written kernels beating a tuned
TensorRT plan on CNNs or ViTs (native runtime plan §0, §3). The memory, load-time and image-size gains
do not depend on winning speed; the per-family gate (native runtime plan §7.3) decides speed honestly.

## 1. What we already have

### 1.1 Rust and C++ pieces (on `int/consolidate`, `native/`)

| Piece | Language | What it does | Relevance |
|---|---|---|---|
| `native/gpu_frame` | Rust | nvJPEG decode lanes (symbols loaded at run time), frame pool, admission and budget (`budget.rs`), IPC-exported region and slab, NVRTC kernel loader (`kernels.rs`), the `ModelCalls` trait (`model_calls.rs`), and its one filling `ModelServer` (Triton over CUDA shared memory, `model_server.rs`) | the seam the new runtime fills: `InferCall` in, `OutputTensor`s out |
| `native/frame_engine` | Rust plus CUDA C kernels (`kernels/*.cu`: `prep`, `orient`, `colour`, `faces_warp`, `ocr_warp`, `planes_to_rgb`, `signals`), compiled at run time by NVRTC | decode once, write model inputs, post-processing already ported: YOLO settle, SCRFD anchors and NMS, face alignment, DB boxes and Clipper offset, CTC | stays; only the model call changes |
| `native/video_engine` | C++ on DeepStream 9.2 | NVDEC, `nvinfer` YOLO26 FP16, NvDCF tracker, gRPC `op.video_engine.v1` | replaced in the native runtime plan's phase V |
| `native/op_media`, `op_api`, `op_server`, `op_storage`, ... | Rust | media metadata, the API front and upload path, storage | unaffected |

Facts on the workspace (`native/Cargo.toml`): Rust 1.100, edition 2024, exact pins, `cudarc =0.19.10`
with `driver, nvrtc, cuda-13020, dynamic-loading`, `nvml-wrapper 0.13.0`, `libloading 0.9.1`, licence
`AGPL-3.0-or-later`.

**The parity method already in use (the base to extend):**

- `scripts/codegen/frame_engine_*_goldens.py` run the **Python reference functions** and write JSON
  goldens under `native/frame_engine/tests/golden/` (`faces.json`, `ocr_ctc.json`, `ocr_db.json`,
  `ocr_lines.json`, `mobileclip_squares.json`, `renditions.json`, ...). Rust tests embed them with
  `include_str!` and assert "equal to the bit" where the arithmetic allows (SCRFD passes, decode, merge,
  NMS, normalisation: `native/frame_engine/tests/golden_faces.rs`) and "to the reference's precision"
  where it does not (alignment). Floats are written as their shortest decimal and parsed back as
  float32, so the text round-trips exactly.
- Plan 17 §1.2 (`docs/design/v070_rebuild/17_native_engine_plan.md`): model input tensors
  byte-identical to the Python engine, 306 of 306 boxes identical, 1,281 resampling weight sets
  byte-identical; vectors held to a floor measured as **Python against Python in the same hold**,
  because TensorRT outputs depend on batch composition.
- `scripts/bench/parity_gates.json` (profile `precision`) and `scripts/bench/parity_metrics.py`: the
  product-level gate for "numerics moved by rounding only".
- `scripts/bench/gpu_prep_parity.py compare`, `pe_gpu_parity.py`: capture and compare tools.

### 1.2 Models we ship and the gap per model

Read from `models/*/config.pbtxt` and `export/*.py` on `int/consolidate`. "Source" is where the golden
FP32 reference comes from (section 5.3).

| Model (server name) | Architecture | Source of weights and FP32 reference | Today | Gap to native | Size of gap |
|---|---|---|---|---|---|
| `yolo26_small_trt` (and promoted user models; the video detector) | YOLO26 s, one-to-one head, no NMS | Ultralytics `.pt` (AGPL-3.0), ONNX export | TRT FP16, uint8 `[3,640,640]` in, `[300,6]` out | conv (3x3, 1x1, depthwise, strided), SiLU, C2PSA-style attention, upsample, concat, SPPF, box decode | medium; the template for everything |
| `yolov11_small_trt_end2end` | YOLO11 s, NMS unrolled in the graph | Ultralytics `.pt` | TRT FP16 | as above plus DFL decode and an NMS kernel (NMS already exists in Rust on the host for SCRFD) | small after YOLO26 |
| `identity_text_detector` (plate detector) | our own **YOLO26n**, one class, the NMS-free `[300,6]` head (`export/export_identity_text_detector.py` refuses any other head) | released ONNX asset only (`export/onnx_assets.py`, pinned sha256), no `.pt` in the install | TRT FP16 via `export/yolo_trt_build.py` | same YOLO module, scale n, one class (channel padding, section 9.4) | small after YOLO26 |
| `scrfd_10g_bnkps_uint8` (+ FP32 twin) | SCRFD 10G (ResNet-like backbone, FPN, anchor heads) | insightface ONNX | TRT | conv, BN folded, ReLU, FPN add, upsample; anchors and NMS already in Rust | medium |
| `arcface_w600k_r50_uint8` (+ FP32 twin) | IResNet-50, PReLU | insightface ONNX | TRT | conv, PReLU, BN, FC, L2 norm (L2 norm already in Rust) | small-medium |
| `paddleocr_det_trt_uint8` | PP-OCRv6 medium det (DB) | PaddlePaddle ONNX (`PP-OCRv6_medium_det_onnx`) | TRT, dynamic H and W, max batch 1 | conv stack, dynamic shapes; DB post already in Rust | medium (dynamic shapes) |
| `paddleocr_rec_trt_uint8` | PP-OCRv6 medium rec (SVTR-style) | PaddlePaddle ONNX (`PP-OCRv6_medium_rec_onnx`) | TRT, `[3,48,-1]` | conv plus transformer blocks, CTC already in Rust | medium |
| `pe_image_encoder` (336), `pe_crop_encoder` (224) | Meta Perception Encoder ViT with 2D rope | PyTorch (`export/download_pe_weights.py`) | TRT FP16 with rope channel permutation (#227) | ViT block: LayerNorm, QKV GEMM, rope, attention, MLP GELU; **58 % of card time per COCO photo** | large and decisive for speed |
| `pe_text_encoder` | PE text transformer | PyTorch | TRT (#493, median cos 0.99998) | tokens in; shares ViT blocks | small after PE image |
| `mobileclip2_s2_image_encoder` (256), `mobileclip2_s2_text_encoder` | MobileCLIP2-S2 (hybrid conv / attention image tower), text transformer | PyTorch (open_clip / Apple) | TRT FP16 | reparameterised conv blocks, attention | medium |
| `identity_text_reader` (plate reader) | fast-plate-ocr `cct-s-v2-global-model` (compact convolutional transformer) | Keras model released as ONNX (MIT code) | TRT, uint8 `[3,64,128]`, arg-max in the graph | small conv tokenizer plus transformer blocks, arg-max | small |
| SAM 3 | ViT backbone, text encoder, DETR decoder, mask head | Meta checkpoint (SAM License) | PyTorch service (`docker/segmenter/`) | **sam3rs already implements it** | integration only (section 6) |

## 2. The goal restated as checks

The owner's 6 Dec goal, as testable statements:

1. Every shipped model runs in one Rust process per GPU, no Python, no PyTorch, no Triton, no ONNX
   Runtime, no DeepStream in the serving image.
2. FP32 mode first. Each model's FP32 output matches the frozen FP32 golden within its stated tolerance
   (rung 3), and everything around the model matches to the bit (rung 1).
3. FP16 mode next, judged by the product agreement gate against today's Triton outputs (rung 4) and by
   ground truth (native runtime plan §7.3).
4. INT8 only after parity, per family, under the same gates (the INT8 attempt on PE failed every vector
   gate in #213, so INT8 is opt-in research, not a plan item).

## 3. Options compared

All facts read 2026-12-06 from the projects' GitHub pages, releases and crates.io (via `gh` and the
web), unless marked. "Coverage" counts our families: YOLO11/26 (incl. the plate detector), SCRFD,
ArcFace, PE, MobileCLIP2, PP-OCR det/rec, the plate reader, SAM 3. Apache-2.0 and MIT code may be
included in our AGPL-3.0 product; AGPL-3.0 code is compatible as is.

### 3.1 Runtimes and approaches

| Option | GPU path | Our coverage today | FP32 / FP16 / INT8 | Licence | Maintenance (2026-12-06) | Effort for us | Risk | Verdict |
|---|---|---|---|---|---|---|---|---|
| **Own runtime on cudakit + cuda-oxide kernels + cuBLASLt** (the native runtime plan's option C) | driver API only; our PTX/cubins; cuBLASLt GEMMs; cuDNN optional per layer | SAM 3 via sam3rs; ViT blocks (layer norm, GELU, flash attention) portable from the sibling's `ot-nn`/`ot-whisper`; **no 2-D conv yet anywhere** | all three; FP32 with TF32 off as reference; INT8 GEMM with exact INT32 sums in cudakit (local commit `7d99658`, not yet released) | Apache-2.0 (cudakit, cuda-oxide, sam3rs, speakrs) | cudakit 0.3.0 (2026-11-08), one author; cuda-oxide moved to [NVIDIA/cuda-rust](https://github.com/NVIDIA/cuda-rust), v0.5.0 on 2026-12-01, "early-stage research project" | very large (each family is new arithmetic) | high (speed vs TensorRT unproven; young toolchain) | **recommended primary path** (owner answer 4) |
| [ort](https://github.com/pykeio/ort) (ONNX Runtime bindings) with CUDA or TensorRT EP | ONNX Runtime CUDA EP or TensorRT EP; IoBinding takes our device pointers | every family (any ONNX) | as ONNX Runtime / TensorRT | Apache-2.0 / MIT (ONNX Runtime); TensorRT proprietary | v2.0.0-rc.15 (2026-10-19, ONNX Runtime 1.31), still a release candidate | small-medium | medium (second build path, EP partitioning, version lag) | **rejected for the runtime** (native runtime plan §5); **used as the FP32 CPU golden oracle in test tooling only** (section 5.3) |
| [usls](https://github.com/jamjamjon/usls) (vision model zoo on ort) | ort EPs plus its own CUDA preprocessing | YOLO v5 to 13 and **26** (detect, seg, pose), PP-OCR DB + SVTR (v4/v5), CLIP, MobileCLIP (version unverified), SAM, SAM 2, SAM 3; **no SCRFD, ArcFace or PE** | FP32/FP16/INT8 via ORT | MIT | v0.2.0-alpha.3 (2026-02-05), last push 2026-07-30 | small | medium (alpha, follows ort RCs) | **reference code only** (pre/post-processing of YOLO26 and PP-OCR) |
| [ultralytics/inference](https://github.com/ultralytics/inference) (official Rust YOLO crate) | ort CUDA / TensorRT | YOLOv8, YOLO11, YOLO26 (detect, seg, pose, OBB, classify) plus trackers (BoT-SORT, ByteTrack, OC-SORT, ...) | via ORT | **AGPL-3.0** or Enterprise | v0.0.64 (2026-12-04), active | small | low as reference | **reference code** for YOLO26 decode and trackers (licence-compatible with us) |
| [candle](https://github.com/huggingface/candle) | own CUDA kernels, optional cuDNN, cudarc 0.19.10 | examples: YOLOv3, YOLOv8, CLIP, MobileCLIP, ViT, DINOv2, segment-anything, TrOCR; no SCRFD, ArcFace, PP-OCR det/rec, PE, SAM 3 | FP16/BF16; no INT8 for vision | Apache-2.0 | candle-core 0.11.1 (2026-10-31), active | medium | high for speed: [issue #942](https://github.com/huggingface/candle/issues/942) (open) reports YOLOv8s about 55 ms against about 7 ms on ort (2023 data, no newer comparison found) | rejected (general framework, weak conv evidence) |
| [burn](https://github.com/tracel-ai/burn) + [CubeCL](https://github.com/tracel-ai/cubecl), [burn-onnx](https://github.com/tracel-ai/burn-onnx) | CubeCL CUDA (Rust DSL to PTX), fusion, autotune | burn-onnx model checks: YOLOv8, YOLO11x, ArcFace, CLIP ViT-B/32; no SCRFD, PP-OCR, PE, MobileCLIP2, SAM | FP16/BF16 | Apache-2.0 | burn 0.22.1 (2026-10-20), CubeCL 0.12.0-pre.3 | medium | high: no controlled CUDA comparison found | rejected as runtime; CubeCL noted as an alternative kernel language if cuda-oxide stalls |
| [tract](https://github.com/sonos/tract) | CPU; new `tract-cuda` (cudarc, cuDNN; conv, gemm, flash attention) at 0.23.12-pre | ONNX in general; CUDA vision readiness unverified | LLM-oriented quant | Apache-2.0 / MIT | 0.23.11 (2026-11-27) | medium | high (CUDA path pre-release) | watch only |
| TensorRT in process (native runtime plan option A, fallback T1) | TensorRT plans | every family (today's plans) | FP32/FP16/INT8 | TensorRT proprietary (owner answer 3 permits NVIDIA libraries) | no maintained full-TensorRT 10/11 Rust binding: [tensorrt-rs](https://crates.io/crates/tensorrt-rs) dead since 2020, [trtx-rs](https://github.com/rustnn/trtx-rs) targets TensorRT-RTX and says "EXPERIMENTAL", [tensorrt-infer](https://github.com/LdDl/tensorrt-infer) 0.1.0 with 3 stars, `baracuda-tensorrt` alpha | medium (own C shim, as the native runtime plan §6.9) | low technically | **fallback per family only**, as already planned |
| [luminal](https://github.com/luminal-ai/luminal) | graph compiler, CUDA "lite" | a YOLO11n example | LLM-focused | Apache-2.0 | crates.io 0.2.0 (2024), repo active | n/a | high | no |
| [Rust-CUDA](https://github.com/Rust-GPU/rust-cuda) | Rust to NVVM | none | n/a | Apache-2.0 | "being rebooted", last release 2022 | n/a | high | no (cuda-oxide is the maintained path) |

### 3.2 Supporting pieces (decode, preprocessing, video, tracking)

| Need | What exists | Verdict |
|---|---|---|
| GPU JPEG decode | ours: nvJPEG lanes in `native/gpu_frame` (symbols loaded with `libloading`), parity-tested; outside: [singe-nvimagecodec](https://docs.rs/singe-nvimagecodec/latest/singe_nvimagecodec/) 0.2.0 (2026-11-27, 15 downloads), `baracuda-nvjpeg`/`baracuda-nvimagecodec` (alpha), [nvjpeg-rs](https://github.com/elftausend/nvjpeg-rs) (stale since 2024) | **keep ours**; nothing outside is more mature |
| Resize, letterbox, colour | ours: `native/frame_engine/kernels/*.cu` through NVRTC, bit-identical to Python; outside: [npp-rs](https://github.com/vansweej/npp-rs) (minimal, 2021), [kornia-rs](https://github.com/kornia/kornia-rs) 0.2.0 (CPU or CUDA operators, fused NV12 to CHW), no CV-CUDA or DALI bindings | **keep ours** (plan 17 §3 already rejected NPP and CV-CUDA on parity grounds) |
| Video decode (NVDEC) | young crates (`shiguredo_nvcodec`, `singe-nvdec`, `nvidia-video-codec-sdk`), listed in the native runtime plan §4 | as the native runtime plan's phase V (our own `libloading` binding) |
| Trackers | [trackforge](https://github.com/onuralpszr/trackforge) (MIT, 0.5.1, 2026-11-01: ByteTrack, DeepSORT, OC-SORT, Deep OC-SORT, BoT-SORT), [jamtrack-rs](https://github.com/kadu-v/jamtrack-rs) (MIT: ByteTrack, BoostTrack), ultralytics/inference trackers (AGPL-3.0); [Similari](https://github.com/insight-platform/Similari) stale since 2025-03; [Savant](https://github.com/insight-platform/Savant) stays tied to DeepStream | **new input for the native runtime plan's V2a**: start the shared Kalman/association core from trackforge or ultralytics/inference code (licence-compatible) rather than from a blank file; NvDCF-equivalent (V2b) stays ours |
| DeepStream-like pipeline in Rust | none found (no Rust `nvinfer` crate; Holoscan has no Rust API found) | build ours, as planned |

### 3.3 What the survey changes

1. **Nobody has a pure-Rust CUDA CNN detector with credible numbers.** Every Rust YOLO with CUDA
   numbers runs through ort (usls, ultralytics/inference, yolo-rs); montgomery's GPU numbers are Burn
   on WGPU, not CUDA. Hand-written CUDA YOLO kernels with published per-op parity exist in C++
   (yolo.cu, section 9.2), and hand-written 2-D convolutions in cuda-oxide Rust exist in speakrs
   (section 9.2), but neither has been compared with a TensorRT plan. So the conv kernels are the
   novel, risky part, and the plan should measure them first (phase 2 is YOLO26 small, which the native
   runtime plan already chose).
2. **The ViT side is much closer than the plans assume.** PE-Core-L14-336 (`export/pe_image_constants.py`)
   is a ViT-L/14; SAM 3's image encoder is also a Perception Encoder ViT, which sam3rs implements with
   cuBLASLt GEMMs and a fused flash-attention kernel, and the sibling has FP16 flash attention, layer
   norm and bit-exact GELU kernels with host references. **PE, the family that decides whether ingest
   gets faster (58 % of card time), can start from existing kernels.** Whether sam3rs's PE blocks match
   PE-Core's (rope variant, head size, any windowed attention) is unverified: phase 0 reads both.
3. **cuda-oxide has a release line now** ([NVIDIA/cuda-rust](https://github.com/NVIDIA/cuda-rust)
   v0.4.0 on 2026-11-11, v0.5.0 on 2026-12-01; the NVlabs URL redirects). sam3rs has an unmerged branch
   `oxide/upstream-main` (2026-11-09, "Build kernels with upstream cuda-oxide"), so the personal-fork
   problem the sam3rs plan records is on its way out upstream.
4. **cuda-oxide exposes the Ampere tensor-core instructions** (section 4.4), which answers the native
   runtime plan's first N1a question at the intrinsic level.

## 4. What the sibling project teaches, and which crates to reuse

Read on 2026-12-06 from the sibling project's local checkout, worktree
`.claude/worktrees/release-v0.8.0` (branch `release/v0.8.0`; `master` has no `engine/`), plus the local
clones of `avencera/cudakit` and `NVlabs/cuda-oxide`. Nothing was built or run. Qualitative only (owner
answer 9 of the native runtime plan).

### 4.1 The stack in one paragraph

The sibling engine (`engine/`, Rust 1.97.1, edition 2024, exact pins, unwrap/expect/panic denied) is
built on **`cudakit` 0.3.0** (avencera, Apache-2.0): a CUDA host stack that loads only the driver at
run time, never `libcudart`, with optional cuBLAS, cuBLASLt and cuDNN loaded under a run-time policy.
Device kernels are **Rust written for cuda-oxide** (`#[kernel] pub fn`), built offline by
**`cudakit-build`** into PTX plus exact-architecture cubins, and **committed** as small artifact crates
(`ot-ptx-sm75`, `ot-ptx-sm80`, `ot-ptx-sm120`, ...), so building and running need no CUDA toolkit,
no nightly compiler and no GPU. All GEMMs are cuBLASLt `MatmulPlan`s through cudakit (FP16 operands,
FP32 accumulation, a fixed algorithm, fused bias and GELU). CUDA graphs are captured per pass shape.
Weights are safetensors with a sha256 per tensor in a manifest.

### 4.2 How close to "bit-identical to Python" they really get

The owner's note (TRACKER 12g item 6) says "bit-identical to Python". The sibling's own design is more
precise, and the distinction matters for our plan:

- **Bit-exact where the arithmetic allows it:** integer and layout kernels (im2col, embedding gather,
  KV writes, arg-max, top-k) are in an `exact` tolerance class and compared to the bit. GELU is
  bit-exact against PyTorch's CUDA GELU **over all 65,536 FP16 inputs** by calling libdevice `erff`
  (a table generated by PyTorch, `scripts/wn_oracle/oracle_gelu_table.py`).
- **Bit-identical to itself across batch sizes ("BI-1"):** on one card, build and tune file, a result
  does not depend on its batch neighbours or the batch size. Mechanism: one fixed cuBLASLt algorithm
  per product key `(site, n, k, operands, output)`, independent of the row count; their own reductions
  keep each row inside one thread block with a fixed split size (not a fixed split count). Source:
  `docs/design/v080_whisper_loader_and_batch_invariance_plan.md` in that worktree; the cudakit side is
  `MatmulPlan` with a persisted `MatmulAlgo` (cudakit `docs/design.md`: "A
  `MatmulPlan` fixes one cuBLASLt algorithm, since the algorithm decides the summation order and so
  the output bits").
- **Within a stated tolerance everywhere else.** Their principle (`v080_cleanroom_engine_design.md`
  §1.4): **"Compare by tolerance, never by bytes. CUDA is not bit-stable with itself."** Accumulations
  in layer norm, GEMV and attention are judged by a "scaled excess" bound (a Higham-style forward-error
  bound relative to each element's own terms `Σ|x·w|`), fused attention by relative L2, and models by
  task metrics.
- **FP32 mode with TF32 off** (`Math::Fp32`) is the parity reference mode; TF32 was turned off where
  it moved a quality metric.

So "bit-identical" is achievable for the non-network code and for run-to-run stability, and
"tolerance against an FP32 golden" is the honest bar for the network arithmetic. Section 5 adopts
exactly this split.

### 4.3 Their parity scaffolding (the method to copy)

| Piece | Where (sibling worktree) | Copy for us as |
|---|---|---|
| Oracle scripts, run once by the coordinator in a throwaway environment, outputs cached by input sha256 | `scripts/wn_oracle/`, `scripts/encoder_oracle/` (`kernel_refs.py`, `real_refs.py`), `scripts/model_parity/oracle_<model>.py`, `compare.py`, `run-model-parity.sh` | `scripts/native_parity/oracle_<family>.py` run in the `model-export` image (section 5.3) |
| Committed small fixtures; real-model oracle outputs git-ignored with a committed sha256 manifest | each crate's `tests/fixtures/` (`kernel_refs/`, `synth/`, `gelu/`) | `native/gpu_models/tests/fixtures/` (synthetic, tiny); `artifacts_local/native_runtime/reference/` plus `tests/native/reference_manifest.json` (the native runtime plan §6.2 already names these) |
| Tolerance file per kernel with classes `exact`, `one_rounding`, `accumulation_order`, `fused`, `fp32_reduction`, `probability`; per-kernel limit = 2x the largest of (measured device agreement, host emulation of the kernel as written, host reference against PyTorch); a kernel without a tolerance fails; loosening needs a `reason` | `engine/crates/ot-nn/tests/kernel_tolerances.toml`, `ot_whisper::parity::ToleranceFile` | `native/gpu_kernels/tolerances.toml` with the same classes and rule |
| Planted defects that must fail the committed limit by at least 2x (unbiased variance, subnormal flush, a dropped chunk) | `tests/kernel_numerics/` (`main.rs`, `emulate.rs`) | the same for our conv, attention, norm and decode kernels |
| One thresholds file, one gate script; a missing metric is an input error, never a pass; a unit test keeps the comparer's tolerances equal to the file | `docs/benchmark-corpus/parity_thresholds.json` (schema `ot-parity-thresholds/v1`), `scripts/parity_gate.py` | extend our `scripts/bench/parity_gates.json` with a `native` profile rather than a second file |
| GPU tests opt-in by an environment variable, and then **fail, never skip**, without a GPU | `OT_NN_REQUIRE_GPU=1`, `OT_WHISPER_REQUIRE_GPU=1`; `real_device.rs`: "a skip is never silent" | `OP_NATIVE_REQUIRE_GPU=1` for our GPU tiers |
| Kernel builds only in a pinned builder image, offline, with a byte-for-byte rebuild check; lanes commit kernel source, the coordinator commits artifacts | `scripts/kernel-builder.sh`, `cargo xtask kernels build|check --rebuild`, `engine/docker/Dockerfile.kernel-builder`, per-area manifests `engine/kernels/manifests/*/<area>.manifest`, the `engine-kernels` pre-commit hook | `scripts/native/build_ptx.sh` and `check_ptx_fresh.py` of the native runtime plan, made to match this pattern |

### 4.4 Crates and code to reuse, by name

| Reuse | What it gives us | How |
|---|---|---|
| **`cudakit` 0.3.0** (crates.io, Apache-2.0) | driver-only host stack: `Gpu` (context, stream, device attributes), `Runtime<K>` module cache that loads an exact cubin or PTX and never falls back silently, `Profile` build policy, `DeviceTensor`, `MatmulPlan` (cuBLASLt, FP32/FP16/BF16, fused bias/ReLU/GELU, fixed algorithm, tune and persist), `MatmulCache`, `Gpu::capture` (CUDA graphs), `dnn` (a deterministic cuDNN convolution planner with fused bias, residual and ReLU) | depend directly; it replaces most of what the native runtime plan's `gpu_runtime/src/{kernels,ops}` would hand-write. See the cudarc caveat below |
| **`cudakit-build` 0.3.0** | offline cuda-oxide build, cubin pinning with ptxas, PTX tier crates, artifact check | call from our build script, as the sibling's `xtask` does |
| **cuda-oxide at rev `918bbde`** (the sibling's pin) | Rust device kernels. Its intrinsic catalogue at that revision lists the Ampere tensor-core building blocks: `cuda_intrinsics::matrix::mma_m16n8k16_f32_f16` and `mma_m16n8k16_f32_bf16` (sm_80+), `ldmatrix_m8n8_x4_b16` (sm_75+), `cp_async_*` (`cuda-oxide/intrinsics/generated-reference.md`, "validated" at code generation; no GPU-run claim there) | this answers the native runtime plan's open item "whether cuda-oxide emits the `mma` instructions a tensor-core convolution needs": **yes at the intrinsic level**; N1a still proves it on a GPU |
| sibling `ot-engine-gpu` patterns (AGPL-3.0, same owner) | `BatcherCore` (Triton-like preferred sizes, max queue delay, reject on full, compatibility keys so different shapes never share a batch), `ModelRunner` (one OS thread per model, graceful shutdown), `EvictingGovernor` (leases against a budget that shrinks by NVML's view of other processes), `ModelRegistry` (sticky weights, elastic workspaces, OOM handled once), pinned staging pools, GPU selection by PCI bus id | **copy the design, not the crate** for now: the crate carries speech types (`DevicePcm`, audio-second accounting). Extracting a shared generic crate is an owner question (section 10, Q3) |
| sibling `ot-engine-core` | `ClassQueue` (live, interactive, bulk, backfill; fairness keys), admission with `RESOURCE_EXHAUSTED` and a retry hint | same: design to copy |
| sibling `ot-nn`, `ot-whisper` kernels (Apache-2.0) | `wenc_layernorm`, `wgelu_erf` (bit-exact GELU), `wattn_enc_flash_f16` (FP16 flash attention) and their host references: a ViT block needs exactly these | port into `native/gpu_kernels` with attribution (Apache-2.0 into AGPL is allowed); they are the starting point for PE, MobileCLIP, the PP-OCR recogniser and the plate reader |
| sibling `ot-encoder` | how a transformer model graph is assembled on these kernels, one CUDA graph per pass shape, an FP32 host reference forward | the template for `gpu_models/src/vit/` |
| **not available there** | 2-D convolution, pooling, resize, NMS kernels (only 1-D `nconv_im2col1d` and `nconv_grouped` exist) | not in the sibling's crates; **but avencera's speakrs has 2-D convolutions in cuda-oxide** (ResNet34 3x3 and 1x1 shortcuts: fixed-order FP32 SIMT, TF32 and 3xTF32 tensor-core implicit GEMM, FP16, Winograd; Apache-2.0), read on 2026-12-06 and described in section 9.2. Pooling, resize and NMS remain ours |

**The cudarc caveat (a decision for phase 0).** cudakit depends on `cudakit-cudarc` 0.19.10, a fork of
cudarc 0.19.10 whose library name is still `cudarc` (versioned Linux sonames first, safer Windows DLL
loading). Its README warns: "two copies of cudarc in one binary would each open their own libraries"
and asks consumers to reach cudarc through `cudakit::cudarc`. Our `native/Cargo.toml` pins upstream
`cudarc =0.19.10` for `gpu_frame` and `frame_engine`. Phase 0 must pick one: move the whole native
workspace to `cudakit::cudarc` (recommended: the same version, and one copy of the libraries in the
process), or keep cudakit out and write the equivalent ourselves. cudakit's default API floor is
`cuda-12040`; ours is `cuda-13020`, which a feature union resolves (sam3rs plan §4.1 checked the
monotone feature gates).

### 4.5 Lessons the sibling recorded that apply to images

- Library GEMM algorithm choice depends on the row count, so batch invariance needs a fixed
  algorithm per product key. Our batches vary all the time (dynamic batching), so this matters more
  for us than for them.
- A plain max-ULP rule is wrong for reductions; use the scaled-excess bound.
- TF32 off wherever parity is judged.
- A libdevice call changes how cuda-oxide links a kernel area: keep such kernels in their own area.
- Kernel authors who may never touch a GPU make the coordinator's GPU legs the critical path (the
  native runtime plan's open question b asks the owner for short kernel-lane GPU holds for this reason).
- cuda-oxide is early-stage: commit artifacts, never build on demand.
- Mirrored weights can differ from upstream: convert from the upstream checkpoint, pin every file by
  sha256 (native runtime plan §3.1 already records this).

## 5. The parity method

### 5.1 Why not "bit-for-bit against Triton"

1. **Triton's FP16 outputs are not stable with themselves.** "The PE vectors are not bit-identical
   between two captures (identical share 0.946 for crops, 0.939 for frames) because the FP16 engine's
   result depends on the batch it ran in" (`docs/PERFORMANCE.md`, the API CPU against FP16 reference
   verdict). Plan 17 §1.2 records the same for the frame engine (197 of 200 frame vectors, 1,258 of
   1,302 crop vectors identical between two runs).
2. **Different kernels sum in a different order.** Floating-point addition is not associative; any two
   implementations of a convolution or attention that are not the same code produce different low
   bits. NVIDIA's own determinism guidance for cuBLAS says results are reproducible only for the same
   architecture, the same library version and the same configuration, and not across stream or
   workspace settings ([cuBLAS, "Results reproducibility"](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility)).
3. **TensorRT plans are FP16 and fuse and reorder freely**; their numerics are a property of the plan
   build, not of the model.

Therefore bit-for-bit is the bar only where the arithmetic is ours on both sides and defined exactly
(rung 1), and the network arithmetic is held to a frozen FP32 golden within a written tolerance (rung
3), with the product judged by agreement gates whose floor is Triton against Triton (rung 4).

### 5.2 The four rungs

| Rung | What is compared | Reference | Bar | Runs |
|---|---|---|---|---|
| 1. Around the model | decode, orientation, colour, letterbox and model input tensors, NMS, anchor decode, DB boxes, Clipper, CTC, alignment, L2 norm, arg-max | the Python functions, through the existing `scripts/codegen/frame_engine_*_goldens.py` pattern and plan 17's capture tools | **bit-identical** (already true today; kept) | CPU in lanes; GPU in waves |
| 2. Per kernel | every new GPU kernel (conv variants, depthwise, pooling, upsample, layer norm, softmax, rope, attention, decode kernels) | an FP32 (or FP64 for reductions) **host reference in Rust**, plus a host emulation of the kernel as written | per-kernel tolerance in `native/gpu_kernels/tolerances.toml` with the sibling's classes; `exact` class compared to the bit; planted defects fail by at least 2x | CPU half in lanes, GPU half in short holds |
| 3. Per model, FP32 | our forward in FP32 mode (FP32 weights and activations, TF32 off, fixed cuBLASLt algorithm) | the **frozen FP32 golden** of section 5.3 | per output: max and mean absolute error, and relative L2, inside the model's tolerance (5.4); plus **run-to-run and batch-size bit-identity of our own outputs** (BI-1) | GPU, short holds |
| 4. Product, FP16 | our FP16 runtime through the frame engine, real photos | today's Triton path, same engine, same photos, same hold (`Routed` filling of the native runtime plan §6.4) | the existing `precision` profile of `scripts/bench/parity_gates.json` (P-box, P-item, P-pe-p01, P-pe-median, P-pew-*, P-clip, P-face, P-ocr) plus the native runtime plan's family bars (§7.3); the noise floor is Triton against Triton in the same hold | coordinator waves |

Ground truth (COCO mAP, LFW and friends, COCO-Text F1, retrieval recall) sits beside rung 4 as the
native runtime plan §7.3 already defines; rung 4 alone would let a runtime "agree" with a wrong answer.

### 5.3 The golden set (phase 0 builds it once)

- **Inputs:** the exact uint8 model input tensors the frame engine writes today (byte-identical to
  the Python engine's, rung 1), captured from public images only: 64 photos from
  `scripts/datasets/manifests/coco_va_200.json`, 16 from `commons_hires_500.json`, face crops from LFW,
  text lines from COCO-Text 400, plate crops from `oi_plates_300.json`, and for the text towers a fixed
  list of 256 prompts. Capturing the **engine's own inputs** means rung 3 compares only the model, never
  a decoder or resampler difference.
- **Reference runtime:** **ONNX Runtime on the CPU in FP32**, run on the **same ONNX file** each model's
  TensorRT plan is built from today (`export/` writes them), in the `model-export` image, which already
  carries the Python stack. Why this one reference for every family:
  - it is the one representation every family has (PyTorch for YOLO, PE and MobileCLIP; Paddle's own
    ONNX for PP-OCRv6; insightface ONNX for SCRFD and ArcFace; Keras-released ONNX for the plate reader);
  - CPU FP32 has no TF32 and no batch-dependent kernel choice; set `intra_op_num_threads=1` and
    graph optimisation off (`ORT_DISABLE_ALL`) so the result is reproducible run to run (to be
    confirmed in phase 0 by running it twice and comparing bytes);
  - ORT is test tooling here only, never in the runtime image.
- **Second reference where a PyTorch checkpoint exists** (YOLO, PE, MobileCLIP): the PyTorch FP32
  forward on the CPU, once, to confirm the ONNX export itself is faithful (ONNX against PyTorch inside
  a small tolerance). This catches an export bug that would otherwise become our "truth".
- **Graphs with steps ORT cannot run** (none expected: our ONNX files are TensorRT-ready but use
  standard ops; YOLO11's NMS is unrolled in the graph, `export/yolo_trt_build.py`): if phase 0 finds a
  TensorRT-only plugin, the golden is taken before that node and the rest is a rung-1 comparison.
- **Outputs written:** raw output tensors (`.npy`, little-endian, float32) per model and input, plus
  per-layer activations for the first model of each family at a few named cut points (backbone stages,
  neck outputs, one ViT block), so a parity failure can be bisected to a block. Stored under
  `artifacts_local/native_runtime/reference/<model>/` with a tracked sha256 manifest
  (`tests/native/reference_manifest.json`, as the native runtime plan §6.2 names); a tiny synthetic
  subset (random weights, small shapes) is committed under `native/gpu_models/tests/fixtures/` so CPU
  CI can run block-level tests.
- **Triton captures for rung 4:** the same photos through today's engine and Triton, twice, in one hold
  (the second capture is the noise floor), with `gpu_prep_parity.py` and `pe_gpu_parity.py`.

### 5.4 Starting tolerances (fixed before any timing, loosened only to a measured floor)

| Family | Rung 3 (FP32 native against FP32 golden) | Rung 3 FP16 (recorded, not gated) | Rung 4 (FP16 product) |
|---|---|---|---|
| Detection (YOLO26, YOLO11, plate detector) | raw head outputs: max abs error at most 1e-3 on box coordinates in input pixels, 1e-4 on scores; after decode: identical boxes at IoU at least 0.999 and identical class and keep set | reported | P-box, P-item; COCO mAP bar of native runtime plan §7.3 |
| Faces (SCRFD, ArcFace) | SCRFD scores max abs 1e-4, boxes 1e-3 px; ArcFace cosine at least 0.99999 per vector | reported | P-face; face AP and LFW bars |
| Embeddings (PE 336/224, MobileCLIP image) | cosine at least 0.99999 per vector, max abs at most 1e-4 | cosine at least 0.9995 | P-pe-p01, P-pe-median, P-pew-*, P-clip; **cosine at least 0.999 so stored vectors stay comparable** |
| Text towers | cosine at least 0.99999 | cosine at least 0.9995 | top-50 identical on the retrieval queries |
| OCR det | probability map max abs 1e-4; DB boxes identical | reported | P-ocr; COCO-Text F1 |
| OCR rec, plate reader | logits max abs 1e-4; decoded text identical on every input | reported | identical text share at least 0.98 (OCR), 0.99 (plates) |
| All | **our own FP32 outputs bit-identical between two runs and between batch 1 and batch 8** | our FP16 outputs: bit-identical share reported (goal: 1.0, the BI-1 property) | |

These are starting values in the spirit of the sibling's rule (2x the largest of measured agreement,
host emulation and reference error); phase 0 measures ONNX-against-PyTorch and ORT-against-ORT to set
the floor, and the values are committed before any family gate.

### 5.5 Where the tests live

- `scripts/native_parity/` (new, Python, export image): `capture_inputs.py` (engine input capture,
  reusing plan 17's capture models), `oracle_ort.py`, `oracle_torch.py`, `compare.py`, and a
  `native` profile in `scripts/bench/parity_gates.json` read by one gate script; a missing metric fails.
- `native/gpu_kernels/tolerances.toml` and per-kernel tests; `native/gpu_models/tests/` block tests on
  committed synthetic fixtures (CPU CI) and model tests on the git-ignored golden set (GPU, opt-in by
  `OP_NATIVE_REQUIRE_GPU=1`, then fail-never-skip).
- Every GPU tier runs under `compute-sanitizer` memcheck and racecheck on the short sets (native
  runtime plan §6.10).

## 6. Refinements to the sam3rs plan

The sam3rs plan stands as written; its two gates, the (a2) service choice and the option (b) "later"
conditions are right. These changes are proposed here rather than edited into
`docs/design/sam3rs_plan.md`, because that file lives on `int/consolidate` in the coordinator's
integration worktree and this pass writes only this file. The coordinator applies them when lane 0 is
briefed.

| # | Section of `sam3rs_plan.md` | Change | Why (source) |
|---|---|---|---|
| S1 | header, §2.1 | Restate upstream state as of 2026-12-06: still v0.4.0 (2026-11-05), no `master` commit since; unmerged branches `oxide/upstream-main` (2026-11-09, "Build kernels with upstream cuda-oxide"), `batched-point-prompts`, `video-tracker`, `metal-backend`, `cublas-version-floor`, `remove-sam3-cu`; no open issues. | `gh api repos/avencera/sam3rs/branches`, `/commits` |
| S2 | §2.2, §7 risk "personal fork of cuda-oxide" | Lower the risk: cuda-oxide now has releases under [NVIDIA/cuda-rust](https://github.com/NVIDIA/cuda-rust) (v0.5.0, 2026-12-01) and sam3rs has a branch building on upstream. We still consume the shipped PTX only. | section 3.3 |
| S3 | lane 0 step 0 (new) | Clone `avencera/sam3rs` at tag `v0.4.0` into the owner's repositories folder as `sam3rs` (TRACKER A.1); no local clone exists today (`cudakit`, `speakrs`, `cuda-oxide` do). | a listing of that folder on 2026-12-06 |
| S4 | §4.1 cudarc features, "Later: option (b)" | Add the **cudarc copy rule**: if the native workspace adopts cudakit (section 4.4 here), it links `cudakit-cudarc`, while sam3rs 0.4.0 links upstream `cudarc` 0.19.10. Two binaries in one workspace (`op-segmenter`, `op-frame-engine`) may each link a different one; **one binary must never link both** (cudakit README: two copies each open their own libraries). Option (b) therefore also needs sam3rs on cudakit (or on the same cudarc), as a new upstream ask. | cudakit `README.md` "cudarc" |
| S5 | lane 1 (upstream asks) | Add (e): "build on cudakit" (cudakit's own docs already cite sam3rs as a consumer of its tuned cuBLASLt plans, so this may be upstream's direction), and (f): exact sm_86 cubins in the shipped artifacts, removing the first-load JIT on Ampere cards. | cudakit `docs/design.md` |
| S6 | §5.2 arm D32, §5.4 | Name D32 against B32 as **rung 3** of this document's ladder and record it as a result (not only "parity only, 50 images"); add a **determinism row**: arm D run twice on the same inputs, outputs compared byte for byte, and once at a different prompt order. sam3rs uses one stream; whether its cuBLASLt algorithm choice is fixed run to run is unknown, and a byte difference is a finding, not a failure. | section 4.2 (BI-1); cudakit design.md on tuning flipping near-ties |
| S7 | §2.3 (new note) and the native runtime plan's N4 | Phase 0 compares sam3rs's PE backbone blocks (attention, rope, layer norm, MLP) with PE-Core-L14-336's (`export/pe_image_constants.py`); where they match, the native PE lane ports those kernels and their tests instead of writing new ones. | section 3.3 item 2 |
| S8 | lane 2 `native/op_segment` | Write the host-side post-processing (`mask_polygon`, rectangularity, candidate building) against the same golden-file pattern as the frame engine (`scripts/codegen/*_goldens.py` writing JSON from the Python functions, Rust tests with `include_str!`), which the plan already chooses (`contracts/json/segmenter_wire_cases.json`): keep rectangularity **bit-exact**, polygons by area IoU at least 0.99 as written. | section 5.2 rung 1 |
| S9 | "Later: option (b)" | Add the start condition already in the native runtime plan §6.14: the native photo switch is done, so the engine owns its VRAM ledger; and sam3rs's pool, which never returns memory, is taken from the engine's scratch arena or capped through an upstream option. | native runtime plan §6.14; sam3rs plan §2.2 (`create_pool` release threshold `u64::MAX`) |

## 7. Recommended architecture, and refinements to the native runtime plan

### 7.1 The architecture in one picture

```text
API (Python, FastAPI, Celery)  --gRPC (KServe v2 + op.frame_engine.v1)-->  op-frame-engine (one per GPU, Rust)
                                                                              |
  photo bytes -> nvJPEG decode once (gpu_frame) -> DeviceFrame (frame pool)   |  today, unchanged
  -> our CUDA C prep kernels via NVRTC (prep, orient, colour, warps)          |  today, unchanged, bit-identical
  -> write straight into a batch slot leased from the runtime                 |  new (no gather copy)
  -> runtime batcher (Triton semantics, priority classes) -> runner thread   |  new: sibling BatcherCore design
  -> model forward: cuda-oxide kernels (PTX + sm_86 cubins) + cuBLASLt plans  |  new: gpu_models on cudakit
       weights: safetensors, content-addressed store, one copy per GPU        |  new
       activations: planned per batch shape at load, scratch arena            |  new
  -> small outputs to pinned host memory -> host post-processing (already    |  today, unchanged, bit-identical
     ported: settle, SCRFD NMS, DB/Clipper, CTC)
  -> round-2 kernels on the SAME DeviceFrame (crops, face warp, line warp)    |  today, unchanged
```

The runtime **sits beside Triton during the gating period** behind the existing `ModelCalls` seam
(`native/gpu_frame/src/model_calls.rs`), with the `Routed` filling sending listed models in process and
the rest to Triton, so rung 4 compares the two runtimes inside the same engine on the same frames. It
**replaces Triton** at the photo switch, once every family runs natively (or on the in-process
TensorRT fallback) and the engine gate passes (native runtime plan §8, owner answer 8).

### 7.2 Engine choice per model (starting point; each family's gate decides)

| Model | Kernels | GEMM / conv path | Reuse first | Notes |
|---|---|---|---|---|
| YOLO26 s (first), YOLO11 s, plate detector, promoted models, video detector | conv 3x3/1x1/depthwise/strided with fused BN-folded bias + SiLU epilogue; C2PSA attention; upsample; SPPF; box decode | FP32 correctness first by **im2col + cuBLASLt GEMM** (simple, deterministic with a fixed algorithm, easy to check); then our implicit-GEMM conv on `mma.sync` for speed; cuDNN through cudakit's deterministic `dnn` planner as a **measured arm** (it fuses bias, residual and ReLU, not SiLU, so SiLU would cost a separate pass) | ultralytics/inference and usls YOLO26 decode code as reading reference | the conv kernels are the riskiest new code; measure them first |
| SCRFD 10G, ArcFace R50 | conv + ReLU / PReLU, FPN add, FC | same conv path; FC via cuBLASLt | the frame engine's SCRFD anchors, NMS, alignment, L2 norm (bit-identical today) | no public Rust implementation exists anywhere |
| PE-Core-L14-336 (frame 336, crop 224), PE text | ViT block: layer norm, QKV GEMM, 2-D rope with the shipped channel permutation, flash attention, GELU MLP | cuBLASLt plans; our attention kernel | sibling `wenc_layernorm`, `wgelu_erf`, `wattn_enc_flash_f16`; sam3rs PE blocks (S7) | the frame and crop encoders very likely load the same checkpoint (`export/pe_image_constants.py`: the crop build is "the 336 build" fed at 224): one resident weight copy, two shape buckets, instead of two TensorRT plans with two copies (confirm by tensor hashes in phase 0) |
| MobileCLIP2-S2 image and text | reparameterised conv blocks (fold at conversion), attention stages | conv path plus ViT blocks | candle and usls MobileCLIP code as reading reference | |
| PP-OCRv6 medium det and rec | det: conv stack, dynamic H and W; rec: conv + SVTR transformer | conv path; cuBLASLt; shape buckets | usls DB/SVTR (v4/v5) as reading reference; our DB, Clipper, CTC (bit-identical today) | batches only among equal shapes |
| Plate reader (fast-plate-ocr CCT-S) | conv tokenizer + transformer blocks + arg-max | ViT blocks | ViT kernels from PE | tiny; good second transformer to prove the blocks |
| SAM 3 | sam3rs (its own kernels and cuBLASLt) | — | sam3rs as is | separate service first (sam3rs plan), then in the engine |

### 7.3 Refinements to the native runtime plan (proposed; that plan is the owner of these lanes)

| # | Native runtime plan section | Proposed change | Reason |
|---|---|---|---|
| R1 | §6.1 crates, `gpu_runtime/src/{mem,kernels,ops}` | **Build `gpu_runtime` on `cudakit`** (context and stream, module loading by exact identity, `MatmulPlan`/`MatmulCache`, graph capture, optional `dnn`) and move the native workspace to `cudakit::cudarc`. Our own code keeps the weight store, memory planner, batcher, residency and the `ModelCalls` filling. | the host layer exists, is Apache-2.0 and is used by two production-shaped engines; avoids writing it twice (owner rule: no hand-rolling what a maintained library does) |
| R2 | §6.1 `gpu_kernels`, `scripts/native/build_ptx.sh`, `check_ptx_fresh.py` | Use `cudakit-build` in a **pinned, offline kernel-builder image** with a byte-for-byte rebuild check and per-area manifests (sibling `scripts/kernel-builder.sh`, `engine/kernels/manifests/`); ship sm_80 PTX plus exact sm_86 cubins (A6000, 3080 Ti) so no first-load JIT on our cards; lanes commit kernel source, the coordinator commits artifacts. | section 4.3 |
| R3 | §6.3 "Rules for every kernel" | Add the sibling's tolerance **classes** and the 2x-of-three rule, the **scaled-excess** metric for reductions, TF32 off in FP32 mode, libdevice kernels in their own area. | section 4.2, 4.5 |
| R4 | §6.3, §7.2 | Add **batch invariance (BI-1) as a stated property**: one fixed cuBLASLt algorithm per product key independent of row count, persisted per card and cuBLASLt version; own reductions keep a row in one block with a fixed split size. Gate: FP32 outputs bit-identical across runs and batch sizes; FP16 identical share reported. | vectors stored in the library stop moving with batch composition, which Triton cannot offer (`docs/PERFORMANCE.md`: 0.946 identical share between captures) |
| R5 | §6.2 reference outputs | Make the golden **ONNX Runtime CPU FP32 on the exact ONNX the TensorRT plan is built from**, with PyTorch FP32 as a check of the export where a checkpoint exists, inputs captured from the engine itself (section 5.3). | one oracle for every family, including PP-OCRv6 (Paddle) and the plate reader (Keras) |
| R6 | §9 order | Move **N4 (PE embeddings) right after NW1**, ahead of faces and OCR, and let **N7 (plate reader)** run beside it as the small second transformer. | PE is about 58 % of card time per COCO photo, and its kernels largely exist (section 3.3 item 2); the speed question is answered earliest |
| R7 | §6.6 weight sharing, L0 | Record the likely PE frame/crop shared checkpoint as the first sharing target (one model, two shape buckets). | section 7.2 |
| R8 | §6.13 V2a | Start the tracker core from MIT or AGPL Rust code (trackforge, ultralytics/inference) rather than a blank file; NvDCF-equivalent stays ours. | section 3.2 |
| R9 | §4 table row "cuda-oxide" | Update: repository is now NVIDIA/cuda-rust with releases (v0.5.0); the Ampere `mma.sync m16n8k16`, `ldmatrix` and `cp.async` intrinsics are in its catalogue at the sibling's pinned revision `918bbde`; the toolchain (nightly, cuda-oxide revision, ptxas, LLVM) is pinned once for both projects. | section 4.4 |
| R10 | §2.2, plan 17 decision 4.1 | No change; noted here only that the in-process filling keeps the existing rung-1 goldens untouched (no branch code changes). | |

## 8. Phased plan with exit checks

Each phase lists the native runtime plan lanes it contains. "Light" checks run in lanes; GPU, compose
and timing rows run in the coordinator's short holds (about 10 minutes, `oplock.sh`, GPU 0 or 2), as
both plans require. Nothing starts before the `beta-completion` tag.

### Phase 0: parity harness, golden set and toolchain (no model code)

- **Work:**
  - L0 inventory (native runtime plan §9), plus: operator histogram per ONNX, tensor hashes (PE
    frame/crop sharing), sam3rs PE blocks against PE-Core (S7), plate detector architecture.
  - Toolchain decisions recorded: cudakit adoption and the workspace move to `cudakit::cudarc` (R1);
    cuda-oxide revision shared with the sibling, kernel-builder image (R2).
  - `scripts/native_parity/` (`capture_inputs.py`, `oracle_ort.py`, `oracle_torch.py`, `compare.py`),
    the `native` profile in `scripts/bench/parity_gates.json`, the gate script.
  - `native/gpu_kernels/tolerances.toml` skeleton with the classes; the planted-defect harness.
  - Golden set captured (section 5.3) into `artifacts_local/native_runtime/reference/` with
    `tests/native/reference_manifest.json`; synthetic fixtures committed.
- **Exit checks:**
  - ORT-CPU golden reproduced byte for byte on a second run.
  - ONNX against PyTorch FP32 inside the starting tolerance for YOLO26, PE, MobileCLIP (or the export
    bug is found and fixed first).
  - The gate script fails on a missing metric (red test) and on a planted wrong golden.
  - Engine input capture byte-identical to the Python engine's on the 80 photos (rung 1 holds).
  - `cargo deny`, clippy and the layering test pass with cudakit in the workspace (the frame engine's
    existing tests still green: one cudarc copy).
- **Reuse:** sibling `scripts/model_parity/` and `scripts/encoder_oracle/` structure; our
  `gpu_prep_parity.py`, `pe_gpu_parity.py`, `parity_metrics.py`.

### Phase 1: SAM 3 through sam3rs (independent service)

- **Work:** the sam3rs plan, lanes 0 to 6, with S1 to S9 above.
- **Exit checks:** its Gate 1 and Gate 2; the rung-3 D32 row and the determinism row recorded.
- Runs beside phase 0 (different code, different service); its GPU spike shares the coordinator's hold
  schedule.

### Phase 2: one model end to end, YOLO26 small, FP32 then FP16

- **Lanes:** N1a (runtime core on cudakit, kernel area, batcher, memory planner), N1b (the YOLO module,
  built as the `yolors` crate: its phases Y1 and Y2, section 9.7; `export/weights/yolo.py`), N1c
  (in-process filling, `Routed`, settings, image; yolors Y3), wave NW1.
- **Exit checks:**
  - Rung 2: every conv/upsample/pool/decode kernel within tolerance, planted defects fail by 2x.
  - Rung 3, FP32: head outputs within section 5.4's bars against the golden; decoded detections
    identical; **outputs bit-identical across two runs and between batch 1 and batch 8** (BI-1).
  - Rung 4, FP16: P-box and P-item of the `precision` profile against Triton in the same hold, Triton
    against Triton as the floor; COCO mAP bar (native runtime plan §7.3).
  - `compute-sanitizer` memcheck and racecheck clean at batch 1 and 8.
  - TensorRT baseline rows for **every** model taken in the same holds (attributes the unexplained
    9 ms of the native runtime plan §2.6).
  - Detection family decision recorded (native or TensorRT, speed rule of §7.3).

### Phase 3: the ViT family (PE first), plus the plate reader

- **Lanes:** N4 (PE 336/224 as one model with two shape buckets, MobileCLIP image), N5 (text towers and
  the tensor front), N7 (plate reader); reuse of the sibling's ViT kernels and sam3rs blocks per S7.
- **Exit checks:** rung 3 cosine bars in FP32 and BI-1; rung 4 P-pe-*, P-pew-*, P-clip; retrieval
  recall bar; **stored-vector rule: minimum cosine 0.999 against today's vectors, or the family does
  not switch**; embedding family decision recorded. This phase answers "can native beat TensorRT on
  PE" and therefore whether ingest gets faster.

### Phase 4: the remaining families, in parallel

- **Lanes:** N2 (YOLO11, segment and pose heads, plate detector, promoted models: yolors Y4), N3 (SCRFD, ArcFace),
  N6 (PP-OCRv6 det and rec with shape buckets), wave NW2, one optimisation lane per family that loses,
  T1 only if a family still loses.
- **Exit checks:** each family's rungs 2 to 4 and its ground-truth bar; decisions in the native runtime
  plan §13.5.

### Phase 5: residency, sharing, engine gate, photo switch

- **Lanes:** N8 (content-addressed weight store, governor, repository API), NW3 (engine gate RT1 to
  RT8), then P1a to P1c (Triton deleted).
- **Exit checks:** the engine gate; RT3(a) memory below engine plus Triton; RT5 cold start; RT6 faults;
  the offline suite and `--all-files` pre-commit green after the deletions.

### Phase 6: speed after parity (FP16 tuning, then INT8 research)

- FP16 is already required for phase 2 to 5's rung 4 (today's product runs FP16 plans). This phase is
  the **optimisation** pass once parity holds: fusion, CUDA graphs (RT8 rule), implicit-GEMM conv
  tuning, cuDNN arms per layer.
- INT8 per family only as research with the same gates (cudakit's INT8 GEMM with exact INT32 sums is
  the building block); PE INT8 failed every vector gate before (#213), so no INT8 ships without a pass.

### Phase 7 and 8: video and SAM 3 inside the engine

- Phase V and phase S of the native runtime plan, unchanged apart from R8.

### Size, in plain numbers

The native runtime plan's estimate stands: about 30 lanes and 30,000 to 45,000 new Rust lines across
`gpu_runtime`, `gpu_models`, `gpu_kernels`, the tracker and the native video path. Adopting cudakit
(R1) removes an estimated 2,000 to 3,000 lines from `gpu_runtime` (the device layer, module loading,
GEMM wrappers, graph capture) [estimate, not measured]. Phase 0 adds about 1,500 lines of Python
tooling and tests [estimate].

## 9. yolors: a native Rust YOLO runtime

Added 2026-12-06 at the owner's request. Research and plan only; nothing was built or run. Every
repository named here was read with `gh repo view`, `gh api` (licence, commits, tree) and a shallow
clone read in lane scratch (code, tests and docs, not only the README). Numbers that other projects
publish are marked **[reported, unverified]**: none was reproduced here.

### 9.0 In plain words

- **What it is.** `yolors` is our own Rust crate that runs the Ultralytics detectors we serve (YOLO26
  and YOLO11, including the plate detector and models users train and promote) directly on the NVIDIA
  GPU with our own kernels: no Python, no PyTorch, no ONNX Runtime, no TensorRT in the serving
  process. It is to detection what sam3rs is to SAM 3.
- **Nothing on GitHub can be adopted as is.** The closest pieces each cover a different half:
  - **yolo.cu** has the fast part: hand-written CUDA kernels for the whole YOLO11 pipeline (tensor-core
    convolution, attention, letterbox, decode, NMS, one CUDA graph per batch size), MIT licence. It is
    C++, FP16 only, and it does **not** run YOLO26.
  - **yolo26-rs** and **montgomery** have the YOLO26 graph in Rust (and montgomery also YOLO11 and the
    rest of the family), but on general frameworks (candle; Burn on WGPU), with no CUDA kernels of
    their own.
  - **speakrs** shows that 2-D convolutions written in Rust for cuda-oxide reach library speed on our
    kind of card, and sam3rs shows how to run a whole model on one stream with a fixed memory pool,
    three precision modes and per-stage parity tests.
- **So we build yolors from these parts**, inside the native runtime plan: kernels ported from yolo.cu
  into cuda-oxide Rust, the YOLO26 head and blocks added (yolo.cu lacks them), the graph and the
  checkpoint-reading rules from montgomery's bring-up guide, the runtime habits from sam3rs and
  speakrs, and the parity method of section 5.
- **First proof, cheap and early:** time yolo.cu's own kernels (YOLO11 small) against our TensorRT plan
  on the same card in one short hold. yolo.cu has only ever been compared with PyTorch, never with
  TensorRT. If its kernels cannot come close to TensorRT on our A6000, a Rust port will not either,
  and the detection family keeps the TensorRT fallback.
- **Weights:** official and custom `.pt` files, and the ONNX-only plate detector, are converted once to
  safetensors by a converter that also proves the conversion (a forward pass from the converted file
  alone must match the source model); the engine loads only verified safetensors.
- **Correctness first:** FP32 against ONNX Runtime on the CPU, on the very ONNX file we build TensorRT
  from today; then FP16 against today's Triton outputs; INT8 only as research later.

### 9.1 Our YOLO models, and what a runtime must match

Read from `models/*/config.pbtxt`, `export/ultralytics_export.py`, `src/domain/model_families.py` and
Ultralytics 8.4.220 (`requirements-test.txt`; the installed package's `nn/modules/head.py`,
`block.py`, `cfg/models/26/yolo26.yaml`, `engine/exporter.py`).

| Model | Architecture | Head as served | Contract |
|---|---|---|---|
| `yolo26_small_trt` (default detector, video detector) | YOLO26 s (`yolo26.yaml`: Conv, C3k2, SPPF `k=5 n=3 shortcut=True` with an activation-free `cv1`, C2PSA, Upsample, Concat; the last neck block is `C3k2(..., attn=True)`, a Bottleneck plus a PSABlock) | **one-to-one, NMS-free:** `reg_max: 1` (no DFL bins: the box branch outputs four distances directly), `end2end: True`; Ultralytics `fuse()` drops the one-to-many branch; `Detect.postprocess` takes the top 300 anchors by their best class score, then the top 300 of those anchors times classes (`get_topk_index`; with `dynamic=True` export the group count is 1) | uint8 `[3,640,640]` in, `[300,6]` rows `[x1,y1,x2,y2,score,class]` in letterboxed pixels out; max batch 32 |
| `identity_text_detector` (plate detector) | YOLO26 **n**, one class | as above | as above; max batch 8; ONNX-only asset |
| `yolov11_small_trt_end2end` | YOLO11 s (C3k2 without attention, SPPF with the older `cv1` that keeps SiLU in `yolo11n.pt`, see montgomery below, C2PSA) | **DFL** with 16 bins, then **NMS inside the ONNX graph** (Ultralytics `NMSModel`: score above `conf` 0.25, the top `max_det*5` = 1,500 candidates, boxes scaled by `1/max(H,W)` and by `1/nc`, **class-agnostic** NMS at IoU 0.7 (`model_families.export_kwargs`), keep the first 300, zero rows after) | as above; max batch 64 |
| promoted user models | any family `model_families.FAMILIES` accepts: yolov5u, v8, v9, v10 (one-to-one), 11, 12, 26 (one-to-one); any scale; any class count | one-to-one or NMS as above | the same `[300,6]` contract (`src/domain/onnx_head.py`) |

What this means for yolors: two heads cover everything we ship today (YOLO26's NMS-free top-k head,
YOLO11's DFL plus class-agnostic NMS); the backbone blocks are C3k2 (with and without its attention
variant), SPPF, C2PSA, plain and depthwise Conv, Upsample and Concat. Promoted v5u and v8 reuse the
same blocks (C2f is the parent of C3k2); v9, v10 and v12 bring their own blocks (RepNCSPELAN4/ADown,
SCDown/C2fCIB, A2C2f area attention) and are a scope question (section 10, Q8).

### 9.2 Per-repository verdicts

"Licence" is judged against our AGPL-3.0: MIT and Apache-2.0 code may be included with its notice;
AGPL-3.0 code may be included as is; code without a licence may be read but not copied.

| Repository | What is real (read in the code) | Licence | Activity (2026-12-06) | Versions and heads | DFL and NMS (YOLO11) | NMS-free head (YOLO26) | GPU path | Verdict |
|---|---|---|---|---|---|---|---|---|
| [Soju06/yolo.cu](https://github.com/Soju06/yolo.cu) | One CUDA file, `engine/engine.cu` (2,096 lines with graph parser and CLI; the README says about 1,200): 22 `__global__` kernels, among them `k_conv_mma` (implicit GEMM with inline-PTX `mma.sync.m16n8k16`, `cp.async` pipelines, `ldmatrix`, swizzled shared memory; epilogue bias + SiLU + residual into strided concat views), `k_conv0` (3-channel first layer), `k_dwconv`, `k_maxpool5`, `k_upsample2`, `k_softmax_rows`/`k_attn` (C2PSA), `k_softmax_ch` + `k_decode` (DFL), `k_preprocess` (letterbox, `cv2.INTER_LINEAR` half-pixel rule, pad 114), `k_nms` (bitonic sort plus greedy suppression), OBB, segment and classify kernels; a per-conv autotuner; CUDA graphs per batch size 1..max; C API `engine/yolo.h`; a gRPC server with deadline-aware dynamic batching and nvJPEG. `export/export.py` (733 lines) walks the Ultralytics module tree, folds BN, writes a flat op graph and FP16 OHWI weights, and checks the decomposed graph against Ultralytics layer hooks at 1e-4 in FP32; `test/compare.py` checks every op of the engine at 3 % max relative error (an FP16-level bar). FP16 storage everywhere; default accumulation is a hybrid FP16 window flushed to FP32 every K=64 (`ACC32=1` for pure FP32 accumulation); needs channel counts that are multiples of 8 (it zero-pads the class branch for custom class counts). Uses the CUDA runtime (`cudart`), tuned on SM 8.6 only, which is **our cards' architecture** (A6000 and 3080 Ti are SM 8.6) | MIT (LICENSE file) | created 2026-07-12, last commit 2026-07-30, 5 stars, one author | YOLOv8 and YOLO11, n to x; detect, segment, classify, OBB | **yes** (asserts 16 DFL bins; NMS on the GPU, class-wise by default) | **no**: no one-to-one branch, DFL assumed, `C3k2(attn=True)` not handled | own CUDA kernels; no cuDNN, cuBLAS or TensorRT | **take the kernels** (port to cuda-oxide; keep the CUDA C build as a measured arm, Y2). Its numbers, YOLO11n 640 FP16 0.91 ms network plus decode plus NMS and 1.04 ms end to end on an RTX 3060 Ti, are **[reported, unverified]** and compared only with PyTorch eager and `ultralytics predict`, never with TensorRT |
| [wzh19960613/yolo26-rs](https://github.com/wzh19960613/yolo26-rs) | 36.8k lines of Rust on candle 0.10.2 (current is 0.11.1): blocks `conv_block`, `c3k`, `c3k2`, `bottleneck`, `sppf`, `c2psa`, `psa_block`, `attention` (`key_dim = head_dim/2`, scale `key_dim^-0.5`, a depthwise `pe` conv), detect head with `one2one_cv2`/`one2one_cv3` and `reg_max = 1`, `postprocess_topk` (copies predictions to the host and selects there); a pure-Rust `.pt` reader for YOLO26/YOLOE-26 checkpoints (zip plus pickle, no Python); SAHI slicing; training behind a feature that needs a patched candle (`doc/EN/candle-0.10.2-patch-guide.md`). 19 unit tests; **no published comparison with Ultralytics or PyTorch** | `MIT` in `Cargo.toml`, **no LICENSE file** in the repository | 4 commits, 2026-06-27 to 06-28 (the first is the whole code), 3 stars; crates.io 0.1.1, 750 downloads | YOLO26 and YOLOE-26: detect, classify, segment, pose, OBB, semantic | no YOLO11 | **yes** (one-to-one branches, top-k on the host) | candle CUDA (generic kernels) | **read for the YOLO26 graph and the `.pt` key layout**; do not depend on it (single drop, stale candle, host-side top-k) |
| [boquila/montgomery](https://github.com/boquila/montgomery) | 62k lines of Rust on Burn 0.23.0-pre.1: YOLOX, YOLOv3-tiny, v8, v10, 11, 12, 26 modules (`src/models/<id>/{blocks,body,head,weights}.rs`), detection, segmentation, semantic, depth, classification, training; weights as Burnpack converted from the official `.pt` by Python tools (`tools/export_checkpoint_state.py`, per-family fixture exporters); `end2end_topk_detections` for one-to-one heads, class-aware NMS for the others. **`docs/MODEL_BRINGUP.md` is the most useful text found**: how `parse_model` rewrites YAML arguments, that `C3k2` forces `c3k=True` at m/l/x, the cls-tower `legacy` switch, and that a released checkpoint's pickled attributes, not current source, define its graph (`yolo11n.pt` predates the SPPF `act=False` change, `yolov10n.pt` has the old inlined C2PSA). Its own reference checks: YOLO26n backbone, head and decoded tensors pass; object counts match Ultralytics on 69 of 72 model and image pairs | AGPL-3.0 (LICENSE file) | created 2026-08-27, commits daily (last 2026-12-05), v0.2.0 on 2026-12-03, 17 stars | as listed | **yes** (v8, 11, 12 heads; class-aware NMS) | **yes** (v10 and 26, top-k) | **Burn on WGPU** (Vulkan, Metal, WebGPU); the `gpu` feature enables no CUDA backend | **take the architecture rules and the checkpoint-key maps** (AGPL, so code may be copied with attribution); not the runtime. Its GPU timings (yolo26n batch 1, 347 images/s on an RTX 5080 under Windows) are **[reported, unverified]** and not CUDA |
| [kornia/kornia-yolo](https://github.com/kornia/kornia-yolo) | 4 source files, YOLOv8 on candle 0.8.4, CPU NMS | Apache-2.0 in `Cargo.toml`, no LICENSE file | one day of commits, 2025-03-30; stale | YOLOv8 detect | v8 DFL + NMS | no | candle | **no use** |
| [Remade-With-Rust/diana](https://github.com/Remade-With-Rust/diana) | **README only**; the code is `crates/ffai-diana` in [Remade-With-Rust/FFAI](https://github.com/Remade-With-Rust/FFAI): YOLO26 on candle, **CPU and WebAssembly only**, a converter `tools/diana_convert.py` to safetensors plus a manifest that fails closed on any shape mismatch, `Rect` (Ultralytics `auto=True`) and `Square` letterbox. Reports mAP equal to PyTorch to four decimals on a 45-image COCO holdout and 2.89x slower than ONNX Runtime on the CPU (its own failed speed gate) **[reported, unverified]** | FFAI: MIT OR Apache-2.0 | FFAI active (last 2026-12-05), 6 stars; `ffai-diana` 0.11.2 | YOLO26 detect, depth | no | yes (CPU) | none | **take the converter rule** (fail closed on shapes, manifest) and the rect/square note; nothing else |
| [ultralytics/inference](https://github.com/ultralytics/inference) | Ultralytics' Rust crate on ONNX Runtime (CUDA and TensorRT providers), with a cudarc NVRTC letterbox kernel writing straight into the provider's input (`src/cuda_inference.rs`); reads the `end2end` metadata key to pick top-k or NMS (`src/postprocessing.rs`); trackers | AGPL-3.0 | daily, v0.0.64 (2026-12-04), 241 stars | v8, 11, 26: detect, segment, pose, OBB, classify | yes | yes | ONNX Runtime | **reference only** (decode semantics, metadata keys, tracker code); not in the runtime (owner's rule: no ONNX Runtime) |
| [avencera/sam3rs](https://github.com/avencera/sam3rs) | One context and **one stream**; a **private CUDA memory pool** whose release threshold is `u64::MAX`, buffers freed in stream order, so the prompt path is capturable as a CUDA graph (`src/cuda/gpu.rs`); cuBLASLt plans keyed per GEMM shape with a bounded tuning (8 candidates, a 5 % margin before the heuristic's choice is replaced) and a 32 MiB workspace (`src/cuda/blaslt.rs`); PTX tiers sm80 and sm120 embedded; precision modes `fp32` (the parity reference), `tf32`, `bf16`; `docs/parity.md`: per-stage tests on the reference's exact inputs, a per-output gate | Apache-2.0 | v0.4.0 (2026-11-05), branches to 2026-11-20 | n/a | n/a | n/a | cuda-oxide kernels + cuBLAS(Lt) | **take the runtime pattern** (stream, pool, graph-safe buffers, precision modes, stage parity) |
| [avencera/speakrs](https://github.com/avencera/speakrs) | cuda-oxide kernels (`crates/speakrs-cuda-kernels`) including **2-D convolutions**: ResNet34 3x3 with folded bias, residual and ReLU fused, fixed-order FP32 SIMT (`resnet.rs`), tensor-core implicit GEMM in TF32, **3xTF32 that reaches FP32-level error on tensor cores** (`wideconv/tc3.rs`), FP16 (`wideconv/h16.rs`), Winograd F(2x2,3x3) (`wideconv/winograd.rs`), stride 2 and 1x1 shortcuts; weight packing kernels; committed PTX tier crates; per-layer selection "tune file > built-in recipe > default > library", and in GPU-specific builds a typed error naming layer, batch and math mode instead of a silent library fallback (`docs/cuda.md`); a concurrent stage pipeline (`adr/002-consolidate-cuda-modes.md`) | Apache-2.0 | 0.8.1 (2026-11-23), 194 stars | n/a | n/a | n/a | cuda-oxide + optional cuDNN/cuBLAS | **take the conv kernel patterns** (tile and staging layout, 3xTF32 FP32 mode, Winograd as a later arm, the selection order and typed refusals); its kernels are NCHW, ReLU and ResNet-shaped, so they are templates, not drop-ins |
| [NVIDIA/cuda-rust](https://github.com/NVIDIA/cuda-rust) (cuda-oxide) | cuda-oxide (SIMT kernels in Rust, ahead of time to PTX, toolchain pinned to Rust 1.99.1 by `cargo oxide`), cutile-rs (Tile model, **JIT** at first launch; Ampere supported from Tile IR 13.2), host crates `cuda-core`/`cuda-async` (streams, graphs). "An early-stage research project" | Apache-2.0 | daily; cuda-oxide v0.5.0 (2026-12-01), 4,162 stars | n/a | n/a | n/a | n/a | **kernel language** as section 4; cutile-rs only watched (its run-time JIT conflicts with committed artifacts); its host crates are not adopted while cudakit covers the host side |
| [coreylowman/cudarc](https://github.com/chelsea0x3b/cudarc) (now chelsea0x3b) | Driver, NVRTC, cuBLAS(Lt), graphs | MIT OR Apache-2.0 | v0.19.10 (2026-09-24), the version we pin | n/a | n/a | n/a | n/a | **keep**, through `cudakit::cudarc` (section 4.4 caveat) |

Found while searching, recorded so nobody repeats the search: [iltranqui/lightnet](https://github.com/iltranqui/lightnet)
(Apache-2.0, Darknet `.cfg` YOLO with cuda-oxide and cutile-rs backends, work in progress, no parity
claimed) proves cuda-oxide convolutions in a YOLO setting but not the Ultralytics graph;
[pavel807/yolo-rust](https://github.com/pavel807/yolo-rust) (no licence, one day of commits) runs
YOLO26 on Burn/CubeCL. Neither changes the verdicts.

**Faces, OCR and CLIP-style encoders, searched again (2026-12-06).** Still no native-CUDA Rust
implementation of SCRFD, ArcFace or PP-OCR exists: [cospectrum/scrfd](https://github.com/cospectrum/scrfd)
runs on tract (CPU), [prabhat0206/scrfd](https://github.com/prabhat0206/scrfd) on ONNX Runtime;
[magsubs/hardsub-ocr](https://github.com/magsubs/hardsub-ocr) (Apache-2.0) implements PP-OCRv5
**mobile** det and rec as candle modules (Metal and CPU), [sundarshahi/ocrblaze](https://github.com/sundarshahi/ocrblaze)
(Apache-2.0) runs PP-OCRv5 on ONNX Runtime and reports lines equal to RapidOCR; we ship PP-OCRv6
**medium**, so these are reading references only. For ViT encoders,
[thepiglab/clipfast](https://github.com/thepiglab/clipfast) (no licence: read, do not copy) is the
closest design to ours: Rust + CUDA, cuBLASLt and CUTLASS GEMMs, safetensors, a fixed preallocated
workspace, one CUDA graph per shape bucket, a strict FP32 parity mode with TF32 off reporting minimum
cosine 0.9999999 against open_clip FP32 **[reported, unverified]**. [wzh19960613/mobileclip2-b-rs](https://github.com/wzh19960613/mobileclip2-b-rs)
is MobileCLIP2-**B** on candle (we ship S2). Section 3's conclusions for these families stand.

### 9.3 What to take from each, by name

| Take | From | Into yolors as |
|---|---|---|
| Implicit-GEMM tensor-core convolution (dense-K packing over `(ky, kx, ci)`, `mma.sync.m16n8k16`, `cp.async` stages, swizzle, `ldmatrix`), epilogue bias + SiLU + residual written into strided concat slices, the 3-channel first-layer kernel, depthwise, max-pool, upsample, DFL decode, GPU NMS, the per-conv tile autotune, CUDA graph per batch size, results copied into pinned memory inside the graph | yolo.cu `engine/engine.cu` (MIT) | `gpu_kernels/src/conv/` and `gpu_kernels/src/yolo/`, ported to cuda-oxide with the MIT notice in `ATTRIBUTION.md`; the measured rejections in yolo.cu's README (two-pass im2col for stride 2, 64x256 tiles, `cp.async.ca`, `cuda::pipeline`) are recorded as not to retry without new evidence |
| Attention on the GEMM kernel (C2PSA's QKᵀ reading K in place by a stride trick, then PV), measured there as faster than their first dedicated kernel | yolo.cu | the first attention arm; a fused flash-style kernel (sibling and sam3rs pattern) is the second arm, chosen by measurement |
| The YOLO26 graph: C3k2 with the PSABlock variant, SPPF with `n` and `shortcut`, one-to-one head branches with `reg_max = 1`, the attention shapes | yolo26-rs (read), montgomery `src/models/yolo26/` (AGPL), checked against Ultralytics 8.4.220 source | `yolors/src/arch/blocks/` and `heads/detect_e2e.rs` |
| Bring-up rules: derive the graph from the checkpoint's keys **and live attribute values**, YAML rewriting of `parse_model`, the `legacy` cls tower, `C3k2` `c3k` at m/l/x, per-stage golden fixtures | montgomery `docs/MODEL_BRINGUP.md` | the converter's arch-spec writer (section 9.5) and the Y0 checklist |
| Fail closed on any shape mismatch; safetensors plus a manifest; rect versus square letterbox | diana (`tools/diana_convert.py`, MIT OR Apache-2.0) | the converter's structural check |
| One stream per model session, a private pool sized at load and never returned mid-run, buffers freed in stream order, nothing allocated per request, so every batch shape is graph-capturable; precision modes with FP32 as the reference; per-stage parity tests | sam3rs (Apache-2.0) | `yolors/src/exec/` |
| Conv kernel layouts that keep FP32 sums in a fixed order; 3xTF32 for FP32-level error at tensor-core speed; Winograd as a later arm; per-layer choice "tune file > recipe > default", typed refusal instead of silent fallback; overlapping pipeline stages | speakrs (Apache-2.0) | `gpu_kernels/src/conv/` FP32 variants; `yolors/src/plan/tune.rs` |
| Decode semantics and metadata keys (`end2end`, `names`, `imgsz`, `stride`) | ultralytics/inference (AGPL), Ultralytics source | `yolors/src/heads/`, `model.json` fields |
| The parity method: oracle scripts in a throwaway environment, a tolerance class per kernel with the 2x-of-three rule, planted defects, one thresholds file where a missing metric fails, GPU tests that fail rather than skip | the sibling project (section 4.3) | section 9.6 |

### 9.4 The crate design

**Where it lives.** `native/yolors` is a general library crate in the native workspace (licence
`AGPL-3.0-or-later` like the workspace; publishable later beside `gpu_frame` as the native runtime plan
§6.1 foresees). It **replaces** the planned `gpu_models/src/yolo/`. Dependency direction:
`frame_engine` to `yolors` to `gpu_runtime` (cudakit: device, stream, module loading, cuBLASLt plans,
graph capture) to `gpu_frame`. Kernels live in `native/gpu_kernels` in two areas: `conv` (shared with
SCRFD, ArcFace, PP-OCR det and MobileCLIP's conv stages) and `yolo` (decode, top-k, NMS, attention
helpers). yolors never calls the driver directly; the layering test of N1a gains that rule.

**Modules.**

| Module | Holds |
|---|---|
| `arch/spec.rs` | the architecture spec read from `model.json`: family, scale, class names (identity is the name), `reg_max`, `end2end`, strides, input size, and the module list with each module's live attributes (kind, channels, kernel, stride, groups, activation, `c3k`, `attn`, SPPF `n`/`shortcut`/`act`) |
| `arch/graph.rs` | lowering of the spec to a flat op list (Conv, DWConv, residual add fused into the producing conv, MaxPool, Upsample, Concat as a view into one buffer, Attention, Head), the same decomposition yolo.cu's exporter writes |
| `arch/blocks/` | `conv`, `c2f` (parent of `c3k2`), `c3k`, `bottleneck`, `sppf`, `c2psa`, `psa_block`, `attention`; later `a2c2f` (v12), `scdown`/`c2fcib` (v10) only if asked |
| `heads/` | `detect_e2e.rs` (YOLO26 and v10: box distances to corners times stride, sigmoid scores, two-stage top-k), `detect_dfl.rs` (v8/11: DFL over 16 bins, then NMS), later `segment.rs` (mask coefficients, proto, mask assembly), `pose.rs` |
| `weights/` | safetensors through mmap, sha256 check against `model.json` (refuse on mismatch, naming both hashes), layout change at load (OIHW to OHWI, channels padded to multiples of 8 as yolo.cu does: the plate detector's one class is padded to 8 and the decode ignores the pad), FP16 copy for the FP16 mode |
| `plan/` | per (batch size, precision): buffer liveness and arena offsets (concat buffers shared as views), kernel variant per layer from `tune.rs` (timed once per card, driver and weights hash; the key excludes the batch size so a result never depends on its batch, section 9.6) |
| `exec/` | `Session`: one stream, the arena and input slots allocated at load, `lease_input(b)` returning device input slots the frame engine's `prep.cu` writes into, `run(b)` launching the captured graph for that batch size, completion as a CUDA event; outputs `[B,300,6]` on the device and in a pinned host ring |
| `reference/` | FP32 host forward in Rust of every op and block (rung 2) and of tiny synthetic models (CPU CI) |
| `parity/` | `.npy` golden loading, the comparison metrics, the tolerance file reader |
| `src/bin/yolors.rs` | developer CLI: `info`, `run`, `bench`, `parity`, `tune`; no product wiring |
| `prep.rs` (optional) | a letterbox kernel with the `cv2.INTER_LINEAR` half-pixel rule for standalone use only; the product keeps the frame engine's bit-identical `prep.cu` |

**Kernel list** (each with a host FP32 reference, a tolerance class and a planted defect, section 5.2).

| # | Kernel | Area | Modes | Source to start from |
|---|---|---|---|---|
| K1 | conv implicit GEMM, tensor cores, FP16 in, FP32 accumulation; 1x1 and 3x3, stride 1 and 2; tiles 64x64 and 64x128, 4 or 8 warps; epilogue bias + SiLU + optional residual; output to a strided view | conv | fp16 | yolo.cu `k_conv_mma` (pure FP32 accumulation, its `ACC32` path, as the default; its FP16-window mode only as a measured option) |
| K2 | conv FP32: fixed-order SIMT (strict reference) and 3xTF32 tensor-core (fast FP32) | conv | fp32 | speakrs `resnet.rs`, `wideconv/tc3.rs` (re-laid out NHWC, SiLU epilogue) |
| K3 | first conv from uint8 NCHW input, `v / 255.0` fused (the same float division the uint8 prefix of `src/utils/uint8_input.py` performs) | conv | both | yolo.cu `k_conv0` (its 3-channel stride-2 kernel; the uint8 read and the division are ours) |
| K4 | depthwise conv 3x3 (cls tower DWConv, PSA `pe`) | conv | both | yolo.cu `k_dwconv`, `k_dwconv8` |
| K5 | max-pool 5x5 stride 1 pad 2, run `n` times (SPPF) | yolo | both | yolo.cu `k_maxpool5` |
| K6 | nearest upsample x2 (or folded into the next conv's address arithmetic, measured) | yolo | both | yolo.cu `k_upsample2` |
| K7 | PSA attention: QKᵀ and PV on K1 by the stride trick, row softmax with scale `key_dim^-0.5`; arm B: one fused flash-style kernel | yolo | both | yolo.cu `k_attn`, `k_softmax_rows`; sam3rs and sibling attention kernels |
| K8 | DFL decode (softmax over 16 bins per side, expectation, distances to corners, times stride, sigmoid class scores) | yolo | FP32 math | yolo.cu `k_softmax_ch`, `k_decode` |
| K9 | one-to-one decode and two-stage top-k (best class per anchor, top 300 anchors, top 300 of anchors times classes), ties broken by the **lower index**, which is the ONNX `TopK` rule the golden follows | yolo | FP32 math | new (bitonic or radix select per image) |
| K10 | NMS as Ultralytics' `NMSModel` exports it: score filter, top 1,500, the same box scaling, class-agnostic IoU 0.7 greedy, first 300, zero padding | yolo | FP32 math | yolo.cu `k_nms`, changed to agnostic and to `NMSModel`'s scaling |
| K11 | later: mask assembly (segment), keypoint decode (pose) | yolo | | yolo.cu `k_mask_assemble` |
| K12 | later, research: INT8 conv (`mma.sync` s8, per-channel weight scales) | conv | int8 | none yet |

**Precision modes** (sam3rs pattern): `fp32` (strict, the parity reference: SIMT FP32, TF32 off),
`fp32x3` (3xTF32, judged against `fp32` and kept only if inside rung 3's tolerance), `fp16` (the
product mode, matching today's FP16 plans), `int8` later.

**GPU-resident frames, batching and reuse.**

- Input is the existing contract, uint8 `[B,3,640,640]`, in **fixed device slots** that the frame
  engine's `prep.cu` writes straight into (photo path) or that the video path fills from NVDEC
  through `planes_to_rgb.cu` and `prep.cu` (phase V). Nothing is copied through the host.
- Everything is allocated at load: weights, the activation arena for the maximum batch, input slots,
  the pinned output ring. A request allocates nothing; CUDA graphs need fixed addresses, which this
  gives (sam3rs pattern).
- One graph per batch size in the model's preferred sizes (`config.pbtxt`), captured at load, adopted
  only on a measured gain (native runtime plan RT8). The batcher (native runtime plan §6.5) forms
  batches; yolors only runs them.
- Hand-off to the next model without the host: yolors records an event at the end of its graph; the
  frame engine's stream waits on it (`cuStreamWaitEvent`). The `[B,300,6]` rows (7.2 KB per image)
  are copied into pinned memory inside the graph, the host `settle` step (Rust, bit-identical to
  Python today) chooses the boxes, and the frame engine's round-2 kernels cut the crops from the
  **same device frame** straight into the PE crop encoder's input slots. Only the boxes cross PCIe.
  A device-side settle and crop compaction (no host step at all) is a later, measured option, because
  the host step is what keeps rung 1 bit-identical.

### 9.5 Weights: conversion from `.pt` and ONNX, with a verifier

The converter is `export/weights/yolo.py` (named in the native runtime plan §6.2). It runs in the
`model-export` image and in the trainer at promotion (both have Ultralytics 8.4.220 pinned), never in
the serving image.

- **From `.pt`** (official and custom-trained): load with Ultralytics, take `ema` or `model`, call
  `fuse()` (folds batch norm; for one-to-one heads it drops the one-to-many branch), and write every
  convolution's FP32 weight and bias. The spec is written from the **live modules** (class, channels,
  kernel, stride, groups, activation, `c3k`, `attn`, SPPF arguments), not from the YAML or the current
  source, per montgomery's bring-up rules. FP32 is stored; FP16 is made at load, so one file serves
  every precision mode.
- **From ONNX** (the plate detector's release asset; any model shipped only as ONNX): read the
  initializers, match Conv nodes to the spec in graph order (node names `/model.N/...` where the export
  kept them; shapes always), and refuse any initializer left unmatched. Batch norm is already folded by
  the Ultralytics export.
- **Output:** `model.safetensors` plus `model.json` (spec, class names, input size, head kind,
  Ultralytics version, the source file's sha256, every tensor's sha256), as §6.2 of the native runtime
  plan.
- **The verifier**, `export/weights/yolo.py verify`, run by the converter before it writes and again on
  demand:
  1. structure: every tensor the spec needs is present with the expected shape, nothing extra, the
     class count equals the names (fail closed, diana's rule);
  2. numbers: a NumPy FP32 forward built **only from the safetensors and the spec** (the decomposed
     graph, as yolo.cu's level-1 check) matches the source framework, per module, at 1e-4 relative:
     Ultralytics PyTorch with layer hooks for `.pt`, ONNX Runtime CPU for ONNX;
  3. the final `[300,6]` rows match the source's on the converter's two built-in public images.
  It writes its versions and the golden hashes into `model.json`. **The engine loads only a model whose
  `model.json` carries a passing verification**; anything else is not ready, with the reason.

### 9.6 The parity harness for yolors (FP32 first)

The section 5 ladder, made concrete for detection:

- **Oracle:** ONNX Runtime on the CPU, FP32, `intra_op_num_threads=1`, graph optimisation off, on the
  **uint8-prefixed FP32 ONNX that the TensorRT plan is built from with FP16 off**
  (`add_uint8_input` over `models/<name>_end2end/1/model.onnx`, `export/yolo_trt_build.py`), so the
  oracle takes exactly the bytes Triton takes. Extra graph outputs are added at every top-level module
  boundary (`/model.N/` tensors) and at the raw head tensor before top-k or NMS, so a failure bisects
  to a block. Second check of the export itself: Ultralytics PyTorch FP32 on the CPU with layer hooks.
- **Inputs:** the frame engine's own captured input tensors (section 5.3) from `coco_va_200` (64),
  `commons_hires_500` (16), `oi_plates_300` for the plate detector, and stills from `video_set_v`.
- **What is compared, in order:**
  1. **decode alone, bit-exact (rung 1):** the oracle's raw head tensor fed into K9 or K10 must give
     the oracle's `[300,6]` byte for byte, including the order of equal scores (ONNX `TopK` keeps the
     lower index first; for ONNX Runtime's NMS the tie order is **[U]**, and phase Y0 measures it);
  2. **kernels (rung 2):** each kernel against its host reference inside its tolerance class;
  3. **network in FP32 (rung 3):** module outputs and the raw head inside section 5.4's detection row
     (box coordinates 1e-3 input pixels, scores 1e-4), then decoded rows identical in keep set and
     class with IoU at least 0.999;
  4. **batch and run invariance:** FP32 and FP16 outputs bit-identical between two runs and between
     batch 1, 8 and the model's maximum. Implicit GEMM sums each output over K in a fixed order whatever
     the batch, so this holds as long as no split-K is used and the tuned variant does not depend on the
     batch size (or all variants are proven bit-identical);
  5. **FP16 product (rung 4):** P-box and P-item against Triton in the same hold, Triton against Triton
     as the floor, plus the COCO mAP bar of the native runtime plan §7.3;
  6. **timing:** yolors FP16 against the TensorRT plan, same card, same hold, batch 1 and the preferred
     sizes, under the native runtime plan's speed rule.
- **Where:** `scripts/native_parity/` (section 5.5) with an `oracle_ort.py --family yolo` mode;
  `native/yolors/tests/` for the CPU tiers on committed synthetic fixtures; GPU tiers opt in with
  `OP_NATIVE_REQUIRE_GPU=1` and then fail rather than skip; `compute-sanitizer` on the short sets.

### 9.7 Phases with exit checks

GPU and timing rows run in the coordinator's short holds (GPU 0 or 2, about 10 minutes), never in
lanes. Nothing starts before the `beta-completion` tag.

| Phase | Work | Exit checks | Native runtime plan lane |
|---|---|---|---|
| **Y-spike** (one hold, before Y1) | Build yolo.cu unchanged (MIT, CUDA C) in a scratch builder image; export `yolo11s.pt` with its exporter; time its pipeline against our `yolov11_small_trt_end2end` plan at batch 1, 8 and 64 on GPU 0 | numbers recorded in the native runtime plan §13.2. **Decision rule:** if yolo.cu's network time is within 1.5x of TensorRT's at batch 8, port it (Y2); if not, record it, and the detection family's default stays the TensorRT fallback (T1) while Y1 still builds the FP32 path for parity and the later optimisation lane | NW1 (early row) |
| **Y0** converter and goldens | `export/weights/yolo.py` convert and verify for `yolo26s.pt`, `yolo11s.pt`, the plate detector ONNX and one promoted public-data model; oracle outputs with module cut points; the ONNX Runtime NMS tie-order measurement | verifier passes on all four; a planted wrong tensor and a planted wrong shape each fail; the oracle reproduces byte for byte on a second run | phase 0, L0 |
| **Y1** FP32 path | `arch/`, `weights/`, `plan/`, `exec/`, `reference/`; K2, K3 (FP32), K4 to K9 in FP32; YOLO26 s | rung 1 (decode on golden heads, bit-exact), rung 2, rung 3 on YOLO26 s and the plate detector; invariance check; sanitizer clean | N1a, N1b |
| **Y2** FP16 path | K1 (port of yolo.cu), K7 both arms, CUDA graphs per batch size, `tune.rs`; the yolo.cu CUDA C build kept as a measured arm in the same holds | rung 4 on YOLO26 s against Triton; COCO mAP bar; timing row against TensorRT and against the yolo.cu arm; family decision recorded (§13.5) | N1b, NW1 |
| **Y3** in the engine | `Routed`/`InProcess` filling for the YOLO models, input slots leased to `prep.cu`, event hand-off to round 2, crops into PE slots | the engine answers identically through both fillings (stub tests); rung 4 through the engine on the 80 photos; no host pixel copies (nsys capture shows only the box copy) | N1c |
| **Y4** family widened | YOLO11 head (K8, K10), the plate detector, promoted models (custom class counts, all scales), then segment and pose heads (K11) | rungs 1 to 4 per model; a promoted model round trip (train on public data, convert, verify, serve); NMS keep sets equal to the oracle's | N2 |
| **Y5** speed after parity | fusion, Winograd and 3xTF32 arms, tile autotune per card, then INT8 research (K12) under the same gates | the native runtime plan's speed rule; INT8 ships only with a pass | N-opt-detection |

**Size [estimate, not measured]:** yolors about 6,000 to 9,000 Rust lines (graph, weights, plan,
exec, heads, references, tests) and 3,000 to 4,000 kernel lines; yolo.cu's whole engine (2,100
CUDA lines plus a 730-line exporter) is the floor for the kernels, and montgomery's 62,000 lines
include training and five other tasks we do not need.

### 9.8 How yolors plugs into the native runtime plan

- **Crates (§6.1):** `native/yolors` takes the place of `gpu_models/src/yolo/`; `gpu_models` keeps
  the other families. The conv kernels it brings (K1 to K4) are the shared conv blocks of §6.3's table
  and serve SCRFD, ArcFace and PP-OCR det next.
- **Weights (§6.2):** `export/weights/yolo.py` as above; the trainer's promotion writes verified
  safetensors through it.
- **Kernel rules (§6.3):** unchanged, with two additions: the tuned variant is keyed without the batch
  size, and the `fp32x3` mode is accepted only inside rung 3.
- **Lanes (§9 there):** N1b and N2 are yolors Y1/Y2 and Y4; NW1 gains the Y-spike row; the
  "first task" question of N1a (does cuda-oxide emit `mma`) is answered at the intrinsic level by
  section 4.4 and in practice by speakrs's tensor-core kernels; N1a still proves it on our card.
- **Video (§6.13):** the video detector is the same `Session` and the same resident weights, fed from
  NVDEC slots.
- **Fallback (§6.9):** if Y2 loses the speed rule, detection uses the in-process TensorRT fallback and
  yolors stays the FP32 reference and the base for the optimisation lane; the decision is recorded,
  not re-argued.

## 10. Open questions for the owner

Few, plain, recommendation first. The native runtime plan's still-open questions a (cuBLASLt for
GEMMs), b (short GPU holds for kernel lanes) and c (RV6 purity) are not repeated.

1. **What "the same as Python" means.** Today's TensorRT outputs differ from themselves between runs, so
   nothing can match them bit for bit. *Recommended:* bit-identical for everything around the models
   (as now), a stated tolerance against a frozen FP32 reference for the models themselves, and today's
   agreement gates against Triton for the product (section 5). The new runtime's own outputs should be
   bit-identical run to run, which Triton cannot do.
2. **Use the avencera `cudakit` crate as our GPU base layer**, and move our Rust workspace to its cudarc
   copy. *Recommended: yes.* It is Apache-2.0, already used by OpenTranscribe, speakrs and scriptrs, and
   avoids writing the same layer twice. One author maintains it; we pin exact versions.
3. **Share code with OpenTranscribe now, or copy designs now and extract a shared crate later?** (The
   batcher, VRAM governor, model registry and parity tooling would serve both.) *Recommended: copy the
   designs now, extract a shared public crate after both engines use them,* so the beta of neither
   project waits on the other.
4. **Do the PE encoder right after the first detector**, before faces and OCR. *Recommended: yes.* It is
   most of the card time per photo, and its kernels largely exist already, so it answers "will ingest
   get faster" earliest.

On yolors (section 9):

5. **Build `yolors` as its own general crate** (`native/yolors`, in place of the planned
   `gpu_models/src/yolo/`), publishable later like sam3rs. *Recommended: yes.* One home for every
   Ultralytics detector we serve, with its own CLI for parity and timing.
6. **`.pt` files are converted to verified safetensors when they arrive** (install, upload, promotion),
   rather than read by the serving engine itself. *Recommended: convert.* The converter runs where
   Ultralytics already lives, proves the conversion with a forward pass, and the serving process never
   parses a pickle. A Rust `.pt` reader exists (yolo26-rs) and could be added later if you want the
   engine to take `.pt` directly.
7. **Port yolo.cu's MIT CUDA kernels into Rust (cuda-oxide), keeping the original CUDA C as a measured
   arm**, and keep the CUDA C version only if the Rust port is slower on our cards (the reason recorded
   in the native runtime plan §13.6). *Recommended: yes.* And run the one-hold **Y-spike** first: yolo.cu
   against our TensorRT plan, which tells us cheaply whether hand-written YOLO kernels can compete.
8. **Scope of YOLO versions:** YOLO26 and YOLO11 (detect, then segment and pose) are built natively;
   promoted v5u and v8 come almost free; promoted v9, v10 and v12 models stay on the TensorRT fallback
   (or are refused natively) until you ask for them. *Recommended: yes,* because no model we ship uses
   them.

## 11. Sources

**Ours (on `int/consolidate` unless noted):**

- [native_image_runtime_plan.md](native_image_runtime_plan.md), [sam3rs_plan.md](sam3rs_plan.md)
- [17_native_engine_plan.md](v070_rebuild/17_native_engine_plan.md) §1.2 (bit-identity rules)
- `docs/PERFORMANCE.md` (the API CPU against FP16 reference verdict: PE vectors not bit-identical
  between captures; #213 INT8; #227 PE engine pass)
- `native/Cargo.toml`, `native/gpu_frame/src/model_calls.rs`, `native/frame_engine/kernels/*.cu`,
  `native/frame_engine/tests/golden_faces.rs`, `native/frame_engine/tests/golden/`
- `scripts/codegen/frame_engine_pixel_goldens.py` and the other `frame_engine_*_goldens.py`,
  `scripts/bench/parity_gates.json`, `scripts/bench/parity_metrics.py`
- `models/*/config.pbtxt`; `export/pe_image_constants.py`, `export/download_pe_weights.py`,
  `export/download_paddleocr.py` (PP-OCRv6 medium), `export/export_identity_text_reader.py`
  (fast-plate-ocr `cct-s-v2-global-model`), `export/export_identity_text_detector.py`,
  `export/yolo_trt_build.py`, `export/video_models.py`
- `artifacts_local/plan_hub/TRACKER.md` §11 (issues #367, #500), §12g (beta milestone), §16 (A.1, A.2)
  (untracked, main checkout)
- GitHub issues [#367](https://github.com/davidamacey/OpenProcessor/issues/367) (second segmenter
  backend), #500 (Python GPU speed epic, closed, superseded by the Rust engine), #510 (12 GB profile)

**The sibling project (OpenTranscribe), local, read only, qualitative:**
the worktree `release-v0.8.0` of its local checkout: `engine/Cargo.toml`, `engine/crates/`
(`ot-engine-core`, `ot-engine-gpu`, `ot-nn`, `ot-whisper`, `ot-encoder`), `engine/kernels/`,
`engine/xtask/src/kernels/`, `scripts/kernel-builder.sh`, `scripts/model_parity/`,
`scripts/encoder_oracle/`, `scripts/wn_oracle/`, `scripts/parity_gate.py`,
`docs/benchmark-corpus/parity_thresholds.json`, `engine/crates/ot-nn/tests/kernel_tolerances.toml`,
`docs/design/v080_cleanroom_engine_design.md`, `docs/design/v080_whisper_loader_and_batch_invariance_plan.md`,
`docs/design/v080_opt_wn_native_whisper_plan.md`, `docs-site/docs/developer-guide/engine-kernels.md`.

**avencera and NVIDIA:**

- cudakit: <https://github.com/avencera/cudakit>, <https://crates.io/crates/cudakit> (0.3.0); local
  clone (`README.md`, `docs/design.md`, `docs/guide.md`, `CHANGELOG.md`)
- sam3rs: <https://github.com/avencera/sam3rs> (releases, branches, commits read with `gh`)
- speakrs: <https://github.com/avencera/speakrs> (0.8.1)
- cuda-oxide: <https://github.com/NVIDIA/cuda-rust> (releases cuda-oxide v0.4.0, v0.5.0); local clone
  at `918bbde`, `cuda-oxide/intrinsics/generated-reference.md`
- cudarc: <https://github.com/chelsea0x3b/cudarc>, <https://docs.rs/cudarc/0.19.10>
- cuBLAS results reproducibility: <https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility>
- PTX ISA, warp-level matrix instructions:
  <https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma>

**Other options surveyed (read 2026-12-06):**

- ort: <https://github.com/pykeio/ort> (v2.0.0-rc.15), IoBinding:
  <https://github.com/pykeio/ort/blob/main/docs/content/perf/io-binding.mdx>
- usls: <https://github.com/jamjamjon/usls>
- ultralytics/inference: <https://github.com/ultralytics/inference> (AGPL-3.0, v0.0.64)
- Ultralytics licences: <https://docs.ultralytics.com/models/yolo11/>, <https://docs.ultralytics.com/models/yolo26/>
- candle: <https://github.com/huggingface/candle>, issue <https://github.com/huggingface/candle/issues/942>
- burn: <https://github.com/tracel-ai/burn>, <https://github.com/tracel-ai/burn-onnx>,
  CubeCL <https://github.com/tracel-ai/cubecl>
- tract: <https://github.com/sonos/tract>
- TensorRT from Rust: <https://crates.io/crates/tensorrt-rs>, <https://github.com/rustnn/trtx-rs>,
  <https://github.com/LdDl/tensorrt-infer>, <https://docs.rs/baracuda-tensorrt/latest/baracuda_tensorrt/>
- luminal: <https://github.com/luminal-ai/luminal>; Rust-CUDA: <https://github.com/Rust-GPU/rust-cuda>
- GPU image crates: <https://docs.rs/singe-nvimagecodec/latest/singe_nvimagecodec/>,
  <https://github.com/elftausend/nvjpeg-rs>, <https://github.com/vansweej/npp-rs>,
  <https://github.com/kornia/kornia-rs>
- Trackers and pipelines: <https://github.com/onuralpszr/trackforge>, <https://github.com/kadu-v/jamtrack-rs>,
  <https://github.com/insight-platform/Similari>, <https://github.com/insight-platform/Savant>

**yolors (section 9, read 2026-12-06 with `gh` and shallow clones in lane scratch, nothing built):**

- yolo.cu: <https://github.com/Soju06/yolo.cu> (`README.md`, `docs/BRIEFING.md`, `engine/engine.cu`,
  `engine/yolo.h`, `export/export.py`, `test/compare.py`, `LICENSE`)
- yolo26-rs: <https://github.com/wzh19960613/yolo26-rs> (`Cargo.toml`, `src/network/`, `src/detect/head.rs`,
  `src/network/head/topk.rs`, `src/pt_loader/`, `doc/EN/`); <https://crates.io/crates/yolo26-rs>
- montgomery: <https://github.com/boquila/montgomery> (`README.md`, `docs/MODEL_BRINGUP.md`,
  `docs/performance-comparison.MD`, `src/models/`, `src/lib.rs`, `Cargo.toml`, `tools/`)
- kornia-yolo: <https://github.com/kornia/kornia-yolo>; diana: <https://github.com/Remade-With-Rust/diana>,
  code in <https://github.com/Remade-With-Rust/FFAI> (`crates/ffai-diana/Cargo.toml`)
- ultralytics/inference: `src/cuda_inference.rs`, `src/postprocessing.rs`, `src/metadata.rs`, `Cargo.toml`
- sam3rs: `src/cuda/gpu.rs`, `src/cuda/blaslt.rs`, `docs/parity.md`, `README.md` (precision modes)
- speakrs: local clone at `f359ab1`: `docs/cuda.md`,
  `adr/002-consolidate-cuda-modes.md`, `crates/speakrs-cuda-kernels/src/{resnet.rs,wideconv.rs,wideconv/}`
- cuda-rust: <https://github.com/NVIDIA/cuda-rust> `README.md`, `cutile-rs/README.md` (Tile IR
  architecture table)
- Also read: <https://github.com/iltranqui/lightnet>, <https://github.com/pavel807/yolo-rust>,
  <https://github.com/cospectrum/scrfd>, <https://github.com/prabhat0206/scrfd>,
  <https://github.com/magsubs/hardsub-ocr>, <https://github.com/sundarshahi/ocrblaze>,
  <https://github.com/thepiglab/clipfast>, <https://github.com/wzh19960613/mobileclip2-b-rs>
- Ultralytics 8.4.220 source (the version `requirements-test.txt` pins): `ultralytics/nn/modules/head.py`
  (`Detect.postprocess`, `get_topk_index`, `fuse`), `nn/modules/block.py` (`C3k2`, `SPPF`),
  `cfg/models/26/yolo26.yaml`, `engine/exporter.py` (`NMSModel`); export modes:
  <https://docs.ultralytics.com/modes/export/>
- ONNX `TopK` (ties keep the lower index first): <https://onnx.ai/onnx/operators/onnx__TopK.html>
- CUDA graphs: <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs>; stream-ordered
  memory pools: <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#stream-ordered-memory-allocator>
- Ours: `export/ultralytics_export.py`, `export/yolo_export_settings.py`, `src/domain/model_families.py`,
  `src/domain/onnx_head.py`, `src/utils/uint8_input.py`, `models/{yolo26_small_trt,yolov11_small_trt_end2end,identity_text_detector}/config.pbtxt`

When the work this document feeds is planned into lanes, its lasting content moves into the native
runtime plan and the sam3rs plan, and this file is deleted, per the plan lifecycle in
[README.md](README.md).

> **Superseded (2026-12-08)** by the v0.8.0 master plan [v080_rust/00_plan.md](v080_rust/00_plan.md), its lane cards
> and [sources](v080_rust/02_sources.md); read those first. Kept as research evidence until deleted.

# Standalone Rust GPU crates for the image engine, and the TensorRT decision per model

Status: **open, plan only; nothing built.** Written 2026-12-07 at the owner's request (direction of 7
Dec). Read-only pass: no builds, no containers, no GPU runs. Base: `int/consolidate`. Paths are relative
to the repository root; line numbers are as read on 2026-12-07 at `e3dcef170` and drift, so find code by
symbol.

**What the engine is for.** A photo comes in, is decoded once on the GPU, and goes through detection
(YOLO26, YOLO11, the plate detector), faces (SCRFD, ArcFace), embeddings (PE and MobileCLIP), OCR
(PP-OCRv6), plate reading, and SAM 3 on request. It is stored and becomes findable. Users label their own
classes cluster by cluster and train and promote models, which are served at once. The owner wants this
engine as **standalone Rust crates with our own GPU kernels: fast, small to install, little VRAM, fast
to start, high throughput.**

This plan **builds on, and does not repeat:**

- [native_image_runtime_plan.md](native_image_runtime_plan.md): runtime design, gates (§7), lanes (§9),
  owner answers (§12). Called "the runtime plan" below.
- [rust_image_backend_research.md](rust_image_backend_research.md): options survey, the four-rung parity
  ladder (§5), reuse list (§4), `yolors` (§9). Called "the research doc".
- [sam3rs_plan.md](sam3rs_plan.md): SAM 3 through sam3rs, unchanged.

It adds: the **crate map** after the sibling project's (OpenTranscribe, "OT") engine blueprint (section 2), the **TensorRT
decision per model** with its costs and the exact measurements (section 3), a **review of today's
processing path** (section 4), the **build order** with gates (section 5), **packaging** (section 6),
risks and owner questions (sections 7, 8).

## 0. In plain words

- **TensorRT is not needed in the target design for any model we ship.** TensorRT's value is speed, and
  for our models that speed comes mostly from two things anyone can call: NVIDIA's GEMM libraries
  (cuBLASLt, which we use directly) and fused convolution kernels (which yolo.cu and speakrs show can be
  written by hand). What TensorRT costs us is weight: a 7.06 GB Triton image, a 13.2 GB export image to
  build plans on every card, about 20.6 GB of VRAM for 12 models where the weights themselves are about
  1.5 GB [estimate], and plans that break on every TensorRT or GPU change.
- **So every model is planned native** (our kernels plus cuBLASLt), and **TensorRT stays only as the
  measuring stick** until each model family passes its gate, then it is deleted. If a family loses the
  speed gate after one optimisation lane, that family alone runs its plan in process (the runtime plan's
  fallback T1). The table in section 3.3 gives the per-model call and what would reverse it.
- **The one model that decides whether ingest gets faster is PE** (the image encoder, about 58 % of card
  time per photo). It is a ViT, which is almost all matrix multiplies, exactly the work cuBLASLt does as
  well as TensorRT does. That is why native has a real chance there. The detector, by contrast, is about
  3 % of card time: native wins there on memory and install size even at equal speed.
- **Lightweight, in numbers [P targets, measured in section 3.5]:** serving image from 7.32 GB (Triton
  plus engine) to at most 750 MB; standard-set VRAM from about 21 GB to at most 6 GiB; no per-card plan
  build at install (the 13.2 GB export image leaves the install path); warm start to ready in at most
  10 s.
- **The crates follow OT's engine:** CUDA-free scheduling core, a GPU host crate on `cudakit`, a kernel
  crate with host references and tolerance files, kernels in Rust built offline into committed PTX and
  cubins per architecture, layering rules in the existing crate-layering hook, and **one crate per model family** (`yolors` first).

## 1. Where this plan changes earlier conclusions

| # | Earlier conclusion (where) | Change here | Why |
|---|---|---|---|
| C1 | One `native/gpu_models` crate with a module per architecture (runtime plan §6.1) | **One crate per family:** `yolors`, `faces_rs`, `vit_rs`, `ppocr_rs` (section 2) | standalone and publishable like sam3rs; each family is gated and decided alone; parallel lanes never share a crate; the research doc already split out `yolors` (§9.4) |
| C2 | `gpu_runtime` depends on `gpu_frame` and holds the `InProcess` filling (runtime plan §6.1) | `gpu_runtime` knows nothing about decode; the `InProcess` filling of `ModelCalls` lives in `frame_engine` (`src/models/`) | a model runtime usable without our decoder; OT's `ot-engine-gpu` has no decode dependency either |
| C3 | The frame engine's CUDA C kernels stay compiled by NVRTC at start (research doc §3.2, §7.1) | **Compile them offline with the same NVRTC build and options** (`native/gpu_frame/src/kernels.rs` reproduces CuPy's rule) into committed cubins per architecture; drop NVRTC from the runtime image | removes a 141 MB library (`libnvrtc.so.13.5.37`, host file size) and the compile at every start; same compiler and options give the same cubin, checked byte for byte (section 5, phase 1) |
| C4 | Parity helpers live in the kernel crate (OT `ot-nn` reaches them through `ot-whisper`) | A small CUDA-free `gpu_parity` crate | model crates run their CPU tiers without a GPU dependency; avoids OT's `ot-nn -> ot-whisper` coupling |
| C5 | OT code is taken from its `release/v0.8.0` tag | **That tag does not exist** (`git tag -l 'release/*' 'v0.8*'` is empty on 2026-12-07). Copy from `integration/v080-w9` at a recorded sha; re-check against the tag when it exists | facts |
| C6 | Kernel tiers sm_80 and sm_86 (research doc R2) | Tiers **sm80** (cubins 80, 86, 89, 90) and **sm120** (cubin 120), plus an **sm75 correctness tier** for T4 if the owner wants Turing (Q-N1) | the cloud plan lists T4 (`docs/design/deployment_profiles_plan.md` §cloud); `mma.sync.m16n8k16` and `cp.async` need sm_80 |
| C7 | The TensorRT fallback is full TensorRT through a C shim (runtime plan §6.9) | Unchanged as the default fallback; **TensorRT for RTX is recorded as the lighter alternative** to measure first if any family ever needs a fallback | a single library under 200 MB with on-device JIT, against about 2 GB for full TensorRT; but it covers compute capability 7.5, 8.6, 8.9, 12.x only, so no A100 or H100 (section 3.2) |
| C8 | "Faster" judged per family by GPU time and plan photos/s (runtime plan §7.3) | Kept. Spelled out here: the speed rule is judged on the **plan's photos/s**; a native family that is slower per batch but inside the spread on photos/s ships | the detector is 3 % of card time; its memory and install gain should not be lost to a per-kernel loss the user never sees |

## 2. The crate map

### 2.1 Crates

All under `native/` (one cargo workspace, exact pins, edition 2024) except the kernel sources, which are
their own workspace on cuda-oxide's nightly (OT's `engine/kernels/` pattern). "New / reuse" says where
the code starts. OT crates are read from the sibling project's local checkout, branch `integration/v080-w9`
(`engine/crates/`), never edited there.

| Crate | Kind | One-line purpose | New / reuse | Licence |
|---|---|---|---|---|
| `gpu_sched` | generic, CUDA-free | class queue (live, interactive, bulk, backfill) with fairness keys, admission with `RESOURCE_EXHAUSTED` and retry hint, `BatcherCore` (Triton dynamic-batcher semantics, compatibility keys, timer from the oldest request), residency state machine (absent, loading, ready, draining, unloaded) | **copy design and code** from OT `ot-engine-core` (`queue`, `admission`, `class`) and `ot-engine-gpu/src/batcher.rs`; drop `AudioSeconds` | AGPL-3.0-or-later |
| `gpu_runtime` | generic | device selection by PCI bus id, `EvictingGovernor` (leases, NVML shrink, never over-commit), typed pinned staging (`PinnedPool<Upload|Download>`), content-addressed weight store (safetensors, sha256 per tensor), scratch arena and memory planner, model registry and one runner thread per model, `Model` trait that family crates implement, kernel module runtime (`cudakit::Runtime`), cuBLASLt plan cache with persisted algorithms, CUDA graph capture per shape, a fake backend for GPU-free tests | **copy design** from OT `ot-engine-gpu` (`governor`, `staging`, `registry`, `runner`, `select`, `nvml`, `fake.rs`); replace `pcm.rs` by an image tensor arena; build on `cudakit` 0.3.0 | AGPL-3.0-or-later |
| `gpu_nn` | generic | launchers and blocks: conv (implicit GEMM `mma`, FP32 SIMT, 3xTF32, depthwise, uint8 first layer), pool, upsample, layer norm, softmax, rope, flash attention FP16, PSA attention, fused epilogues (bias, SiLU, GELU, PReLU, ReLU, residual), top-k, NMS, DFL, arg-max; f64 host reference of each; `blocks` (ConvBnAct, transformer block, MLP) | **port** OT `ot-nn` (`nattn`, `nconv`, `npool`) and `ot-whisper` (`wenc_layernorm`, `wgelu_erf`, `wattn_enc_flash_f16`), yolo.cu kernels, speakrs conv layouts (research doc §9.3) | AGPL-3.0-or-later; ported files keep their Apache-2.0 or MIT notice in `ATTRIBUTION.md` |
| `gpu_parity` | generic, CUDA-free | tolerance file reader (classes `exact`, `one_rounding`, `accumulation_order`, `fused`, `fp32_reduction`, `probability`; 2x-of-three rule; a missing kernel fails), scaled-excess metric, `.npy` golden reader, planted-defect helpers | **extract** from OT `ot-whisper::parity` and `ot-nn` `tests/kernel_numerics/` | AGPL-3.0-or-later |
| `gpu_kernels_ptx_sm75`, `_sm80`, `_sm120` | generated, `#![no_std]` | committed PTX per tier and exact cubins per architecture, embedded with `include_str!`/`include_bytes!`, no build.rs | **copy the shape** of OT `ot-nn-ptx-sm75`/`sm80` | Apache-2.0 (generated from Apache-2.0 sources, as OT does) or AGPL (Q-N2) |
| `native/kernels/op-nn-kernels` | kernel source, own workspace | `#[kernel]` Rust for cuda-oxide, one Cargo feature per area (`conv`, `yolo`, `attn`, `norm`, `ocr`, `frame`) | new, from the sources above | as `gpu_nn` |
| `xtask` (new in `native/`) | tool | `cargo xtask kernels build|build-cubins|embeds|check [--rebuild]` in a pinned offline kernel-builder image; per-area hash manifests `native/kernels/manifests/<area>.manifest` | **copy** OT `engine/xtask/src/kernels/` and `engine/docker/Dockerfile.kernel-builder` | AGPL-3.0-or-later |
| `gpu_frame` (existing) | generic | nvJPEG decode lanes, frame pool, budget, `ModelCalls` trait. Loses `model_server.rs`, `model_server/`, `region.rs`, `slab.rs` (Triton IPC) at the photo switch, and `kernels.rs` (NVRTC) in phase 1 | ours | AGPL-3.0-or-later |
| `yolors` | model family | YOLO26 and YOLO11 (detect, later segment and pose), the plate detector, promoted user models, the video detector; CLI `info|run|bench|parity|tune` | new (research doc §9) | AGPL-3.0-or-later |
| `faces_rs` | model family | SCRFD 10G and ArcFace IResNet-50 forwards (anchors, NMS, alignment stay in `frame_engine`, bit-identical today) | new | AGPL-3.0-or-later |
| `vit_rs` | model family | PE-Core image (336 and 224 buckets, one weight copy if L0 confirms), PE text, MobileCLIP2-S2 image and text, plate reader (CCT) | new, from OT `ot-encoder` graph pattern and sam3rs PE blocks (research doc S7) | AGPL-3.0-or-later |
| `ppocr_rs` | model family | PP-OCRv6 medium det (DB, shape buckets) and rec (SVTR); DB boxes, Clipper and CTC stay in `frame_engine` | new | AGPL-3.0-or-later |
| `gpu_trt` | optional, feature `trt` | TensorRT shim loader (`libop_trt_shim.so` via `libloading`), implements `Model` for a plan; **built only if a family's gate needs it** | runtime plan §6.9 (T1) | AGPL-3.0-or-later; TensorRT under NVIDIA's licence (owner answer 3) |
| `gpu_video`, `gpu_track` | phase V | NVDEC through `libloading` into device NV12 slots; tracker port | runtime plan §6.13; **OT has nothing to reuse here**: its playback runs ffmpeg children (`ot-engine-audio/src/ffmpeg/args/playback.rs`), which would copy frames through the host | AGPL-3.0-or-later |
| `frame_engine` (existing, product) | product | branches, `kernels/*.cu`, KServe front, settings, and the new `src/models/` (`InProcess` filling: wires `gpu_runtime` sessions to `gpu_frame`'s `ModelCalls`, leases input slots to `prep.cu`, event hand-off to round 2) | ours | AGPL-3.0-or-later |
| `sam3rs` (external) | model | SAM 3 in `op-segmenter` first, in the engine in phase 8 | crates.io, pinned (sam3rs plan) | Apache-2.0 |

**Not created, on purpose:** no `gpu_config` (OT's `ot-engine-config`): engine settings stay in
`native/op_config` and `frame_engine/src/settings.rs`, with GPU profiles in `config_templates/profiles/`;
a second config crate would duplicate them. No proto crate: the frame engine's front and
`contracts/json/frame_engine_v1.json` already exist.

### 2.2 Layering (the existing crate-layering hook, extended)

The repository already enforces workspace edges: `scripts/codegen/check_layering.py --crates` (pre-commit
hook `check-crate-layering`) reads `cargo metadata --no-deps` against its `CRATE_DEPENDENCIES` table,
and a crate without a row fails. **Extend that, do not add a second test** (OT keeps the same rule in
`engine/crates/ot-engine-server/tests/layering.rs`; only the mechanism differs). Each new crate gets its
row below in the lane that creates it; the external-crate rules after the map need full metadata, so
they become a new `--crate-externals` mode of the same script, red-tested with a planted wrong edge.

```text
gpu_parity          -> {}                                   (CUDA-free)
gpu_sched           -> {}                                   (CUDA-free; no tonic, axum, cudarc, cudakit)
gpu_kernels_ptx_*   -> {}
gpu_nn              -> {gpu_kernels_ptx_*}                  + cudakit
gpu_runtime         -> {gpu_sched}                          + cudakit, nvml-wrapper, safetensors
yolors, faces_rs,
vit_rs, ppocr_rs    -> {gpu_runtime, gpu_nn}                (never each other; never the driver directly)
gpu_trt             -> {gpu_runtime}                        (feature `trt` only)
gpu_frame           -> {}                                   + cudakit (moves from cudarc, research doc R1)
gpu_video           -> {gpu_runtime}
gpu_track           -> {gpu_runtime, gpu_nn}
frame_engine        -> any of the above
```

External rules (`--crate-externals`): only `gpu_runtime`, `gpu_nn` and `gpu_frame` may name `cudakit`;
nobody names upstream `cudarc` (one copy of the CUDA libraries per process: cudakit README); only
`frame_engine` names `tonic`, `axum` or `prost`; family crates contain no `extern "C"` and no
`libloading`.

### 2.3 What is reused from OT, and how

| OT piece (path on `integration/v080-w9`) | Use | Note |
|---|---|---|
| `engine/crates/ot-engine-gpu/src/batcher.rs`, `governor.rs`, `staging.rs`, `registry.rs`, `runner.rs`, `select.rs`, `fake.rs` | copy into `gpu_sched` / `gpu_runtime`, record the OT sha in each file header | generic apart from `pcm.rs` and `topk` |
| `engine/crates/ot-engine-core/src/{queue,admission,class}.rs` | copy into `gpu_sched` | rename `AudioSeconds` to a generic work unit |
| `engine/crates/ot-engine-server/tests/layering.rs` | its rules only (no tonic or CUDA in the CUDA-free crates; one cudarc copy) | our mechanism is `scripts/codegen/check_layering.py --crates` |
| `engine/xtask/src/kernels/*`, `engine/kernels/manifest.toml`, `engine/docker/Dockerfile.kernel-builder`, `scripts/kernel-builder.sh` | copy | same cuda-oxide rev `918bbde`, nightly `2026-08-28`, LLVM 21 `llc`, `ptxas` 13.0.88; shared pin with OT |
| `engine/crates/ot-nn/tests/kernel_tolerances.toml`, `tests/kernel_numerics/` | copy the format and classes | our kernels, our limits |
| `engine/crates/ot-nn/src/kernels/{attn,conv,pool}` and the Whisper encoder kernels | port | Apache-2.0 sources |
| `engine/docker/Dockerfile` (cuBLASLt pulled from the `nvidia-cublas` wheel, sha256-pinned; `debian:trixie-slim` runtime; non-root) | copy the stage layout | our frame-engine Dockerfile already does the same for NVRTC and nvJPEG |
| Not reused: `ot-engine-playback` (ffmpeg children), `ot-engine-proto` (audio messages), any speech crate | | |

## 3. TensorRT: keep or drop, per model

### 3.1 What TensorRT gives and what it costs, plainly

TensorRT takes a model file, tries many kernel variants for every layer on the card it runs on, fuses
layers, and saves the winners as a **plan**. Its strength is that tuning. Its costs, for us:

- **Install size.** The Triton image is 7.06 GB (budget 8,000,000,000 bytes, `scripts/release/image_budgets.tsv`).
  Plans must be built on each card type and TensorRT version ("By default, TensorRT engines are
  compatible only with the version of TensorRT used to build them" and tied to the device type, [engine
  compatibility](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html)),
  so every install also pulls the 13.2 GB export image and spends minutes building.
- **VRAM.** Triton with 12 models: 20,652 MiB. Each model alone: detector 2,470 MiB, MobileCLIP image
  1,654, OCR recogniser 1,550, SCRFD 1,508, PE image 952, ArcFace 700; Triton empty 390 (runtime plan
  §2.7). The weights are a small part (YOLO26 s is about 10 M parameters, 20 MB in FP16). The rest is
  TensorRT's runtime, its kernel images and per-instance activation memory sized for the maximum batch.
- **Startup.** Plan deserialisation per model plus Triton's own start [U: M4 measures].
- **Maintenance.** A TensorRT upgrade means rebuilding every plan on every card; the pin must match
  between `requirements-export.txt` and `Dockerfile.triton` (`TRT_VERSION=11.5.0.63`). Output bits move
  with batch composition (PE vectors 0.946 identical share between two captures, `docs/PERFORMANCE.md`).
- **Speed.** The benchmark to beat. Our PE pass found no TensorRT setting faster than the shipped build.

### 3.2 The choices, with costs

| Choice | Install (serving) | VRAM | Startup | Speed | Maintenance |
|---|---|---|---|---|---|
| **Today: TensorRT plans in Triton** | Triton 7.06 GB + engine 0.26 GB; export image 13.2 GB to build plans | 20.6 GB, 12 models | Triton ready plus plan loads [U] | reference | plan rebuild per card and TensorRT version; two processes; shared-memory registration |
| **TensorRT in process (T1, full)** | engine + TensorRT runtime, "about 2 GB" full or "about 500 MB" lean (TensorRT 10.x install guide; [U] for 11.5) | Triton's context and gather buffers go; TensorRT kernel images and per-context memory stay (context memory shareable with `kUSER_MANAGED`) | plan deserialise | same kernels as today | a C++ shim (about 15 functions), still a plan per card; export image stays |
| **TensorRT for RTX** (alternative fallback) | one library under 200 MB ([porting guide](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/porting.html)) | [U] | JIT on the card "under 30 seconds" first time, then a serialised runtime cache | [U] against TensorRT | engine tied to the library version; **compute capability 7.5, 8.6, 8.9, 12.0, 12.1 only** ([support matrix](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/getting-started/support-matrix.html)): no A100 (8.0) or H100 (9.0) |
| **Native: our kernels + cuBLASLt** (chosen) | engine binary with embedded PTX and cubins (a few MB) + `libcublasLt.so.13` (551,653,208 bytes for 13.10.0.20, host file) + `libnvjpeg` (6 MB); no NVRTC (C3) | weights once per GPU in FP16 (about 1.5 GB for the standard set [estimate]) + one planned activation arena + 32 MiB cuBLASLt workspace per stream + one context | safetensors mmap to device; exact cubins shipped so no JIT on our cards; cuBLASLt algorithms persisted per card | [U]: the gate; GEMM-bound models (PE, text towers, SVTR) start from the same library kernels TensorRT picks from; conv models depend on our kernels | our kernels to maintain per family; cuda-oxide is young (PTX committed, so its breaks never break our build) |
| **Native without cuBLASLt** (own GEMMs, runtime plan question a) | engine about 0.15 GB | as native | as native | GEMMs must match cuBLASLt: hard on ViT-L | highest |
| ONNX Runtime, candle, burn | rejected (runtime plan §5, research doc §3) | | | | |

### 3.3 The decision per model

"Card share" is plan 17 §0a and runtime plan §2.6 arithmetic for the full COCO plan (24.8 ms of card time
per photo). "TRT VRAM" is the model alone in Triton.

| Model | Card share | TRT VRAM | Decision | Why | Reverses if |
|---|---|---|---|---|---|
| PE image 336, PE crop 224 | about 58 % together | 952 (image) | **native** (`vit_rs`), one weight copy for both buckets if L0's hashes match | ViT-L/14: GEMMs plus attention; cuBLASLt FP16 with FP32 accumulation and our flash attention cover it; kernels exist in OT and sam3rs; batch-invariant vectors become possible | M7 shows our block more than the TRT-against-TRT spread slower and one optimisation lane does not close it: T1 for PE only |
| YOLO26 s (default and video detector) | about 3 % | 2,470 | **native** (`yolors`) | memory and install win dominates; conv kernels from yolo.cu | Y-spike (M6) beyond 1.5x TensorRT at batch 8 **and** the F plan's photos/s below the spread after Y5 |
| YOLO11 s end-to-end | per use | [U] | **native** (`yolors` Y4) | same blocks plus DFL and NMS kernels | as YOLO26 |
| Plate detector (YOLO26 n) | small | [U] | **native** (`yolors`) | same module, scale n | as YOLO26 |
| SCRFD 10G | part of the unattributed 9 ms | 1,508 | **native** (`faces_rs`) | plain conv net; shares `gpu_nn` conv | M1 attributes a large share and the conv kernels lose |
| ArcFace R50 | same | 700 | **native** (`faces_rs`) | conv + PReLU + FC; FC on cuBLASLt | as SCRFD |
| MobileCLIP2-S2 image | per plan | 1,654 | **native** (`vit_rs`) | conv stages plus attention; heavy TensorRT footprint for a small model | as PE |
| PE text, MobileCLIP text | query path, latency | [U] | **native** (`vit_rs`) | small batches, GEMM-bound; TensorRT gives no tuning edge at batch 1 to 32 | none expected |
| PP-OCRv6 det | part of 9 ms | [U] | **native** (`ppocr_rs`) | dynamic H and W are TensorRT's weak spot (optimisation profiles, max batch 1 today); native shape buckets batch equal shapes | M1 shows it dominant and our conv loses |
| PP-OCRv6 rec | part of 9 ms | 1,550 | **native** (`ppocr_rs`) | conv plus SVTR transformer: GEMM-bound | as PE |
| Plate reader (CCT-S) | tiny | [U] | **native** (`vit_rs`) | tiny transformer; second proof of the ViT blocks | none expected |
| SAM 3 | on request | not TensorRT | **sam3rs** | PyTorch service goes; never TensorRT | sam3rs plan's gates |

**Net:** no model is planned on TensorRT. TensorRT stays in the repository only as the reference arm of
each family gate, and goes with Triton at the photo switch (runtime plan §8). If a family keeps it, that
family alone ships `gpu_trt` (or TensorRT for RTX, Q-N3), and the image size bar (section 6.3) is
re-stated with the reason.

### 3.4 Why native has a fair chance, and where it does not

- **GEMM-bound models (PE, text towers, SVTR, plate reader): good chance of parity.** TensorRT's
  matrix multiplies on Ampere come from the same family of tensor-core kernels that cuBLASLt exposes with
  fused bias and GELU epilogues. The remaining TensorRT edge is fusion of layer norm, residual and
  softmax into neighbours, which a fused flash-attention kernel and fused epilogues recover. [P; M7
  measures one ViT-L block before `vit_rs` is built.]
- **Conv-bound models (YOLO, SCRFD, ArcFace, PP-OCR det, MobileCLIP stages): uncertain.** TensorRT tunes
  a conv tactic per layer; our implicit-GEMM kernel is one family of tactics. yolo.cu has a per-conv
  autotuner but was never compared with TensorRT; speakrs beat cuDNN on small convs, not TensorRT
  (research doc §9.2). These families matter less to throughput (detector 3 %), so a small loss is
  acceptable under C8.
- **What native wins whatever the speed:** one context, weights once, planned activations, no plan
  builds, run-to-run identical vectors. These are measured in the engine gate (runtime plan RT3, RT5,
  RT7).

### 3.5 The measurements (one quiet GPU window)

All in **one exclusive window** on GPU 0 (A6000, sm_86), through `oplock.sh exclusive`, after the host is
quiet; GPU 1 (3080 Ti, 12 GB) only for M2b with the peer all-clear. Public data only: the
`coco_va_200` and `commons_hires_500` manifests, `oi_plates_300`, COCO-Text 400. Each row twice (ABAB);
the A-against-A spread is the noise floor. Rows are written to `artifacts_local/rust_gpu_crates/window1/`
and summarised in the runtime plan §13.2.

| Id | What | How | Output |
|---|---|---|---|
| M1 | GPU time per batch, every Triton model, batch 1, 8 and its largest preferred size | Triton model statistics `compute_infer` deltas while the frame engine runs plans F, C and full; `perf_analyzer --shared-memory cuda` for the text towers | per-model ms per batch; **attributes the unexplained 9 ms** (runtime plan §2.6) |
| M2 | VRAM per model, split runtime vs activations | Triton empty; each model alone at `count: 1` then at its shipped `count`; NVML per-process bytes; plus TensorRT's `getDeviceMemorySizeV2` per plan from a Python TensorRT script in the export image | weights, context memory, instance overhead per model |
| M2b | the `tiny` set on GPU 1 | as M2 | home-card floor today |
| M3 | TensorRT alone, no Triton | the same plans through the TensorRT Python API in the export image, CUDA-graph launch, device input | Triton's serving overhead per model (what T1 would save) |
| M4 | cold and warm start | `docker compose -p <test-name> up` timestamps to Triton `/v2/health/ready` and frame engine ready, page cache dropped (cold) and not (warm); per-model load seconds from Triton's log | today's startup bar for RT5 |
| M5 | NVRTC cost at engine start | frame engine start log timing around `Kernels::load` for the 7 `.cu` files | what C3 removes |
| M6 | Y-spike | yolo.cu (MIT, built in a scratch builder image) YOLO11 s FP16 against `yolov11_small_trt_end2end` at batch 1, 8, 64 | research doc §9.7 decision rule |
| M7 | ViT-L/14 block at PE shapes, the native recipe without writing it | in the export image (it inherits `torch==2.15.0` from the ml image): one PE block in FP16, GEMMs through cuBLASLt (PyTorch's default for FP16 matmul) and attention through `scaled_dot_product_attention` (flash), captured in a CUDA graph; 577 and 257 tokens, batch 32 and 64 | block time against the same block's layer sum from M8; a proxy for `vit_rs`'s ceiling before any Rust is written |
| M8 | TensorRT per-layer profiles for every plan | the TensorRT Python API with an `IProfiler` (the export image has `tensorrt-cu13==11.5.0.63` and Polygraphy 0.53.6; no `trtexec` binary is pinned) | share of time in conv, GEMM, attention and fused element-wise per model: which kernels matter |
| M9 | host-device copies per photo | `nsys profile` of 200 COCO photos through plan full | count and bytes of H2D/D2H and Triton's gather copy |
| M10 | image sizes | `scripts/release/image_footprint.py` (no GPU) | baseline for section 6.3 |

## 4. Review of today's processing and setup

### 4.1 The photo path today, as the code runs it

The Python frame engine is gone: `src/clients/frame_engine.py` sends one KServe `ModelInfer` per photo
(a `PhotoFile` store key, or the bytes) to `op-frame-engine` (`native/frame_engine`). The engine reads
the file, decodes with nvJPEG (`GpuHybrid`, else `Hybrid`; non-JPEG formats on the CPU, then a full RGB
upload), orients and colour-converts on the card, and its kernels (`prep.cu`, `faces_warp.cu`,
`ocr_warp.cu`) write uint8 model inputs into a CUDA-IPC region. Round 1 calls the detector, PE frame,
SCRFD and OCR det over gRPC to Triton; Triton copies the inputs device to device into its own batch
binding and **returns every output to the host** in `raw_output_contents`. The host runs SCRFD decode
and NMS, OCR DB post-processing and the box rules. Round 2 cuts PE crops, aligned faces and text lines
from the same device frame and calls PE crop, ArcFace and OCR rec. Renditions are resized and encoded on
the GPU (nvJPEG encoder); crop JPEGs are copied to the host and resized and encoded on the CPU. All 16
`models/*/config.pbtxt` are `platform: "tensorrt_plan"`; no Python or ensemble models run in Triton.

### 4.2 Findings

Read by a review pass on 2026-12-07 and spot-checked by hand (evidence lines re-read). **Now** = worth
doing in today's Python/Triton path (cheap, independent, survives until the switch); **Rust** = absorbed
by the rebuild (do not spend on it now; no write-then-rewrite). Estimates are marked [est.] and are
measured in window 1 before anyone acts on them.

| # | Kind | Finding | Evidence | Fix | When |
|---|---|---|---|---|---|
| F1 | efficiency | **Plans sized for a large maximum batch and repeated per instance.** Each instance holds activation memory for its profile's maximum; seven models run `count: 2`. A 10 M-parameter detector costs 2,470 MiB alone. | `scripts/lib/trt_engine_batch.tsv:4-11` (ArcFace 128, SCRFD 64, MobileCLIP image 128); `count: 2` at `models/yolov11_small_trt_end2end/config.pbtxt:29`, `yolo26_small_trt:29`, `identity_text_detector:29`, `identity_text_reader:39`, `paddleocr_det_trt_uint8:34`, `paddleocr_rec_trt_uint8:38`, `mobileclip2_s2_text_encoder:44`; `docs/design/v070_rebuild/09g_research_gpu_pipeline.md:147` (a third instance gave +0.6 % for 6 to 7 GB) | `count: 1` for the plate pair, OCR det/rec and MobileCLIP text unless M1 shows a gain; maximum batch 32 for ArcFace, SCRFD and MobileCLIP image; re-measure with `op-fe-loadgen` | **Now** (VRAM 30 to 50 % lower on those models [est.]) |
| F2 | efficiency | **Both embedding families and both PE resolutions are preloaded by default**, although a library uses one encoder; the crop plan holds a second copy of the PE-L weights. | `docker-compose.yml:166` (`OP_TRITON_PRELOAD` lists MobileCLIP image and text and PE image, crop and text); `models/pe_crop_encoder/config.pbtxt:3-7` ("same weights ... built at this input size"); `OP_CORE_ENCODER` in `src/config/settings.py:51` | preload only the encoder `OP_CORE_ENCODER` names; the other loads on demand (`OP_TRITON_ON_DEMAND` exists) | **Now** (default list); one weight copy for two buckets is **Rust** (`vit_rs`) |
| F3 | efficiency | **nvJPEG lane buffers: 5.3 GB of VRAM** at 24 lanes for 26 MP photos, outside the frame-pool cap; lanes default to the physical core count, while input-only throughput peaks at 24 lanes and falls at 32 and 48. | `native/frame_engine/src/lane_budget.rs:8-12` (`MEASURED_NVJPEG_PEAK_BYTES = 5_305_587_712`, 24 lanes, 26 MP) | cap lanes at the measured knee per card size; release oversized lane buffers after a large photo | **Rust** (the engine is already Rust: do it in phase 1 inside `gpu_frame`, it is not throwaway) |
| F4 | speed | **Large outputs cross PCIe and gRPC.** OCR det returns an FP32 `[1,H,W]` probability map up to 1920x1920 (up to 14.7 MB per photo); SCRFD returns raw anchor tensors (12,800 + 3,200 + 800 anchors x 15 floats, about 1 MB per pass). | `models/paddleocr_det_trt_uint8/config.pbtxt` output `fetch_name_0` `dims: [1,-1,-1]` FP32; `models/scrfd_10g_bnkps_uint8/config.pbtxt:26-66`; host decode in `native/frame_engine/src/branches/ocr/db.rs`, `faces/scrfd.rs` | in process, threshold the map and run the SCRFD decode on the device so only boxes cross; rung 1 keeps the host result bit-identical | **Rust** (a graph edit now would need a new rung-1 golden pass for faces and OCR) |
| F5 | speed | **Batching delays add up on a single interactive photo**: detector 25 ms, MobileCLIP image 25 ms, PE and ArcFace 15 ms; round 2 waits on round 1, so an idle `/detect` or one-photo ingest can wait 40 to 65 ms in queues alone. | `max_queue_delay_microseconds` at `models/yolov11_small_trt_end2end/config.pbtxt:24`, `mobileclip2_s2_image_encoder:30`, `pe_image_encoder:40`, `pe_crop_encoder:44`, `arcface_w600k_r50_uint8:19` | 2 to 5 ms delays with the same preferred sizes; bulk fills batches anyway at 32 to 128 in flight; measure at 1, 8 and 32 in flight | **Now**; the Rust batcher adds priority classes so interactive work does not wait behind bulk |
| F6 | weight | **The Triton image carries TensorRT twice**: the base keeps the 11.5.0.61 `libnvinfer` (825 MB, "a layer cannot remove it") and the build installs 11.5.0.63 to match the export pin. | `Dockerfile.triton:62-73`, `:110-116`; `requirements-export.txt:9` (its comment still names 11.4.0.106: stale) | pin export and Triton to the base's .61 if a .61 wheel exists [U], else leave it | **Now** only if the wheel exists; otherwise **Rust** (the image is deleted) |
| F7 | weight | **Triton ships whole** (`bin/`, `lib/`, `include/`) on a CUDA deep-learning runtime base for 16 plans. | `Dockerfile.triton:28-31`, `:164-169` | drop `include/` now [est. small]; the rest goes with Triton | **Rust** |
| F8 | speed, weight | **Kernels compiled by NVRTC at every engine start** (in-memory cache only) and NVRTC shipped in the image (141 MB library). | `native/gpu_frame/src/kernels.rs:122` (`nvrtc_version`), `:151` (`nvrtc_compile`); `docker/frame-engine/cuda-pins.txt:3` | C3: offline NVRTC with the same options, committed cubins | **Rust** (phase 1) |
| F9 | speed | **Crop JPEGs: device-to-host copy of every crop rectangle, an extra `to_vec`, CPU Lanczos3 resize, CPU libjpeg-turbo encode**, while renditions already use GPU Lanczos and nvJPEG encode. Host CPU per photo is 74.7 ms (plan F, 20 MP) to 266 ms (full plan, 20 MP). | `native/frame_engine/src/engine/gpu.rs:688` (`copy_rect_to_pinned`); `native/frame_engine/src/branches/crops.rs:120-126`; CPU figures in the runtime plan §2.6 | resize and encode crops on the GPU with the rendition kernels; drop the `to_vec` now; the byte-equal-to-OpenCV crop rule needs an owner decision | `to_vec` **Now**; GPU crops **Rust** |
| F10 | speed | **No hardware JPEG engine path**: backends are `GpuHybrid` then `Hybrid`; at 20 MP the host entropy phase bounds decode (92 to 103 ms host CPU per photo). | `native/gpu_frame/src/nvjpeg/status.rs:19` | probe `NVJPEG_BACKEND_HARDWARE` and batched decode per device (A100, H100, L4-class cloud cards have the engine; GA102 has none); nvImageCodec only if it removes the host phase on our cards | **Rust** (`gpu_frame`) |
| F11 | efficiency | **Colour conversion builds a 48 MiB 2^24 LUT per ICC profile** with 16.7 M lcms2 evaluations on the CPU. | `native/frame_engine/src/colour/mod.rs:8-12` | a 33^3 CLUT with tetrahedral interpolation (about 108 KB) on the card; breaks byte parity with Pillow/lcms2, so owner decision | **Rust**, after a decision |
| F12 | efficiency | **One CPU core spins per instance** (`busy_wait_events: true`), and CUDA graphs are off everywhere. | `models/mobileclip2_s2_image_encoder/config.pbtxt:56-60` | `busy_wait_events: false` unless M1 shows a loss; graphs on fixed-shape plans are the Rust runtime's job (RT8) | **Now** (busy wait); graphs **Rust** |
| F13 | weight | **Release profile has no LTO, codegen-units or strip.** | `native/Cargo.toml:202-203` (only `panic = "unwind"`) | `lto = "thin"`, `codegen-units = 1`, `strip = "symbols"`; measure size and a COCO plan F row | **Now** (trivial; the engine binary survives into the rebuild) |
| F14 | speed | **No TensorRT timing cache**: every first install builds plans (the compose healthcheck comment says about 27 minutes). | no `timing_cache` anywhere under `export/` or `scripts/` (searched); `export/yolo_trt_build.py:116` (`opt = max_batch // 2`) | a shared timing cache per card and TensorRT version | **Now** only if installs keep building plans for months; otherwise **Rust** removes plan builds |
| F15 | efficiency | **SAM 3 keeps FP32 weights under BF16 autocast and receives base64 JPEG crops** over HTTP JSON. | `docker/segmenter/sam3_backend.py:212-218`; `docker/segmenter/main.py:222-226` | sam3rs plan replaces the service | **Rust** (sam3rs plan) |
| F16 | weight | **The API image carries `transformers` for one tokenizer**, `onnx`, and `libgl1`/`libglib2.0-0t64` with no OpenCV in its runtime set. | `src/utils/cache.py:36` (`CLIPTokenizer`); `requirements.txt` (transformers, onnx); `Dockerfile:69-70` | `tokenizers` alone; `onnx` to the export set; drop the GL packages after an import check | **Now** (outside the GPU engine but on the install path) |

Not findings: the Triton transport itself (gRPC against shared memory measured about equal,
`docs/benchmarks/shared_memory_transport.json`) and the engine's client CPU (0.5 ms per photo): the
cost is the data moved (F4), not the protocol.

## 5. Build order, phases and gates

Every phase obeys the lane rules: lanes write code and run CPU tiers, hooks on touched files and short
GPU kernel tiers only if the owner answers the runtime plan's question b; timing, VRAM and gate rows run
in the coordinator's windows. Rung numbers are the research doc's §5.2 ladder: rung 1 bit-identical
around the model, rung 2 per kernel against an f64/FP32 host reference, rung 3 FP32 model against the
frozen ONNX Runtime CPU golden, rung 4 FP16 product against today's Triton outputs with Triton against
Triton as the floor.

| Phase | Work (crates) | Gates to exit |
|---|---|---|
| **0. Ground** | workspace move to `cudakit::cudarc` (R1); `gpu_parity`; `xtask` and kernel-builder image; `native/kernels/` skeleton; `check_layering.py` rows and `--crate-externals`; research doc phase 0 (golden set, `scripts/native_parity/`); window 1 (M1 to M10); the "now" fixes of section 4 | frame engine goldens green after the cudakit move; layering test red on a planted wrong edge; `xtask kernels check --rebuild` byte-for-byte; golden set reproduces byte for byte; M1 to M10 recorded |
| **1. Runtime core** | `gpu_sched` (batcher, queue, admission) and `gpu_runtime` (governor, staging, weight store, arena, registry, runner, fake backend); `frame_engine/src/models/` with a stub model; **C3:** frame-engine `.cu` kernels built offline by NVRTC with `gpu_frame`'s CuPy options into `gpu_kernels_ptx_*`, NVRTC removed | batcher property tests (OT's proptest set) pass; fake-backend tests for governor refusals and OOM-once; **C3 gate: offline cubins byte-identical to the run-time NVRTC output on sm_86, and every `native/frame_engine/tests/golden_*.rs` green**; image without NVRTC starts |
| **2. Detection** (`yolors` Y0 to Y3) | research doc §9.7 | rungs 1 to 4 on YOLO26 s and the plate detector; FP32 outputs bit-identical across two runs and batch 1/8 (BI-1); COCO mAP within 0.3 point of the plan; P-box, P-item; `compute-sanitizer` clean; **VRAM: weights + arena for YOLO26 s at batch 32 at most 400 MiB** [P] against 2,470 today; speed rule C8 on plan F |
| **3. ViT family** (`vit_rs`: PE 336/224, then plate reader) | research doc phase 3 | rung 3 cosine at least 0.99999 FP32; rung 4 P-pe-*, P-pew-*; stored-vector rule min cosine 0.999; retrieval recall bar; **plan C photos/s at least today's** (this is the speed verdict); PE VRAM at most 1.2 GiB for both buckets [P] |
| **4. Remaining families in parallel** | `yolors` Y4 (YOLO11, promoted), `faces_rs`, `ppocr_rs`, `vit_rs` MobileCLIP and text towers | each family's rungs 2 to 4 and ground-truth bar (runtime plan §7.3); decisions into runtime plan §13.5 |
| **5. Switch** | residency, weight sharing, KServe repository calls, engine gate RT1 to RT8; delete Triton, `model_server.rs`, `region.rs`, `slab.rs`, the Triton image and its release rows | RT1 to RT8; section 6.3 size bar; VRAM bar of section 0; offline suite and `--all-files` pre-commit green after deletions |
| **6. Speed after parity** | fusion, CUDA graphs per shape (RT8 rule), conv autotune per card, Winograd/3xTF32 arms; INT8 research only | runtime plan speed rule; INT8 ships only with a pass |
| **7. Video** | `gpu_video`, `gpu_track`; DeepStream deleted | runtime plan §7.5 |
| **8. SAM 3 in the engine** | sam3rs inside `frame_engine` (sam3rs plan, option b) | its gates |

SAM 3 as a separate Rust service (sam3rs plan lanes 0 to 6) runs beside phases 0 to 4.

## 6. Packaging

### 6.1 What ships

- **One binary**, `op-frame-engine`, statically holding every kernel: `gpu_kernels_ptx_*` embed PTX per
  tier and exact cubins for sm_80, 86, 89, 90, 120 (and 75 if Q-N1 says yes). Kernels never ship as loose
  files; a missing tier is a typed load error, never a silent JIT (cudakit `Runtime` rule). Tier
  features are chosen at build (`kernels-sm80`, `kernels-sm120`); the release build turns all on.
- **CUDA user-space libraries** from NVIDIA's pip wheels, unpacked in a build stage and sha256-pinned in
  `docker/frame-engine/cuda-pins.txt` (the existing pattern): `libcublasLt.so.13` (new), `libnvjpeg`
  (kept), `libcudart` only if cudakit needs it (it loads the driver only); **NVRTC removed** (C3).
- **Weights are not in the image.** Verified safetensors plus `model.json` per model in the model
  repository volume, published once per model (not per card) as release assets next to today's ONNX
  assets (`scripts/release/publish_onnx_assets.py` gains safetensors). Converters (`export/weights/*.py`)
  run in the trainer at promotion and in the export image for release publishing only; **the install no
  longer pulls the export image or builds plans** after the switch.
- `CUDA_CACHE_PATH` on a volume only for the PTX fallback on cards without an exact cubin.
- Runtime base `debian:trixie-slim`, non-root user, multi-stage, Trivy before publishing (global rule).

### 6.2 The kernel build

`cargo xtask kernels build` runs only in `docker/kernel-builder/Dockerfile` (new; OT's
`Dockerfile.kernel-builder` with the same cuda-oxide revision, nightly, LLVM and `ptxas`), offline,
`--locked`. Lanes commit kernel source; the coordinator builds and commits artifacts. A pre-commit hook
(`xtask kernels check`, GPU-free) fails when a source hash differs from its manifest, the same way the
contract-drift hooks work.

### 6.3 Size targets

| Image | Today | Target after phase 5 |
|---|---|---|
| `frame_engine` | 258,697,216 bytes (budget) | **at most 750,000,000** [P]: about 259 MB minus NVRTC plus cuBLASLt, plus model code (M10 measures; the budget row moves once, from a measured build) |
| `triton` | 7.06 GB (budget 8,000,000,000) | **deleted** |
| `export` (install path) | 13.2 GB pulled at install for plan builds | **not pulled at install**; kept for release publishing and research |
| video engine (DeepStream) | 17.3 GB, local only | deleted in phase 7 |
| segmenter | 8.39 GB | sam3rs plan's target (about 1.2 GB) |

If the owner chooses own GEMMs over cuBLASLt (runtime plan question a), the engine target drops to about
150 MB; this plan does not assume it.

## 7. Risks

| Risk | Likelihood | Response |
|---|---|---|
| Native PE slower than TensorRT | medium | M7 before `vit_rs` starts; one optimisation lane; T1 for PE only |
| Conv kernels slower than TensorRT | medium-high | C8 judges by plan photos/s; Y-spike first; cuDNN through `cudakit::dnn` as a measured arm per layer |
| cuda-oxide young (NVIDIA "early-stage research project") | high | PTX/cubins committed; CUDA C for any kernel it cannot express, recorded in runtime plan §13.6; toolchain shared with OT |
| `cudakit` single maintainer | medium | exact pin; the surface we use is small (context, module load, MatmulPlan, graphs); vendor-and-patch path exists in OT (`xtask upstream vendor`) |
| cuBLASLt size (551 MB) keeps the image above 0.5 GB | certain | accepted for now; own GEMMs only if the owner asks (question a) |
| Turing (T4) lacks `mma.m16n8k16` and `cp.async` | certain on T4 | sm75 correctness tier (im2col + cuBLASLt, SIMT attention) if Q-N1 says yes; otherwise T4 is unsupported by the native engine |
| Loss of process isolation (one sticky error restarts decode and models) | low frequency | runtime plan §6.10, RT6 |
| Stored vectors move | certain, small | min cosine 0.999 per family or the family does not switch; never a silent mix |
| Copying OT code before its tag exists | low | record the sha per file; re-diff at the tag |

## 8. Owner questions

Plain name first, the code in brackets. Recommendations first.

From the research doc (section 10, still open):

1. **A separate, general YOLO crate** (Q5): build `yolors` as its own crate for every Ultralytics
   detector we serve, publishable later. *Recommended: yes.*
2. **Convert `.pt` files to verified safetensors on arrival** (Q6) at install, upload and promotion,
   instead of the engine reading pickles. *Recommended: convert.*
3. **Port the MIT yolo.cu kernels to Rust, keep the CUDA C as a measured arm** (Q7), with the one-window
   Y-spike first. *Recommended: yes.*
4. **Which YOLO versions run natively** (Q8): YOLO26 and YOLO11 (detect, then segment and pose); promoted
   v5u and v8 come almost free; v9, v10 and v12 refused natively until asked. *Recommended: yes.*

New in this plan:

5. **Turing cards such as the cloud T4** (Q-N1): ship an sm75 correctness tier (slower GEMM-based
   convolution, no TensorRT), or support Ampere and newer only. *Recommended: the sm75 tier, since the
   cloud plan lists `g4dn`; it is judged on correctness, not speed.*
6. **Licence of the generic crates** (Q-N2): keep everything AGPL-3.0-or-later (the standing rule), or
   make the generic leaf crates (`gpu_nn`, `gpu_parity`, `gpu_kernels_ptx_*`) Apache-2.0 as OT did with
   `ot-nn`, so a shared crate with OT and upstream contributions stay possible. *Recommended: AGPL now;
   decide Apache-2.0 when a shared crate is extracted (research doc Q3).*
7. **If a family ever needs TensorRT** (Q-N3): full TensorRT in process (about 2 GB, every GPU) or
   TensorRT for RTX (under 200 MB, no A100/H100). *Recommended: decide only if it happens; measure
   TensorRT for RTX first because of its size.*
8. **One crate per model family** (Q-N4, change C1) instead of one `gpu_models` crate. *Recommended:
   yes.*

## 9. Sources

Ours: [native_image_runtime_plan.md](native_image_runtime_plan.md) §2, §5, §6, §7, §12;
[rust_image_backend_research.md](rust_image_backend_research.md) §4, §5, §9, §10;
[sam3rs_plan.md](sam3rs_plan.md) §0; [deployment_profiles_plan.md](deployment_profiles_plan.md) (cloud
GPUs, `kAMPERE_PLUS`); `native/Cargo.toml`, `native/gpu_frame/src/kernels.rs`,
`docker/frame-engine/Dockerfile`, `docker/frame-engine/cuda-pins.txt`, `scripts/release/image_budgets.tsv`;
host files `/usr/local/cuda-13.5/lib64/libcublasLt.so.13.10.0.20`, `libnvrtc.so.13.5.37`,
`libnvjpeg.so.13.3.2.43` (sizes with `ls -l`).

OT, read with `git show` on `integration/v080-w9` of the sibling project's local checkout (qualitative only, runtime plan answer 9): `engine/Cargo.toml`,
`engine/crates/{ot-engine-core,ot-engine-gpu,ot-engine-config,ot-nn,ot-nn-ptx-sm75,ot-nn-ptx-sm80,ot-ptx-sm75,ot-encoder,ot-engine-playback,ot-engine-proto,ot-engine-server}`,
`engine/crates/ot-engine-server/tests/layering.rs`, `engine/kernels/manifest.toml`,
`engine/xtask/src/kernels/`, `engine/docker/{Dockerfile,Dockerfile.kernel-builder}`,
`engine/crates/ot-nn/tests/kernel_tolerances.toml`, `docs/design/v080_cleanroom_engine_design.md`,
`docs/design/v080_optimization_plan.md`, `docs/design/v080_opt_wave0_baseline_and_gates_plan.md`.

NVIDIA docs read 2026-12-07:
[TensorRT engine compatibility](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html)
(version and hardware compatibility, lean runtime in version-compatible plans, `kAMPERE_PLUS` cost);
[TensorRT for RTX porting guide](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/porting.html)
and [support matrix](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/getting-started/support-matrix.html);
[CUDA lazy loading](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html)
(default on Linux since CUDA 12.2; defers module memory);
[nvImageCodec](https://docs.nvidia.com/cuda/nvimagecodec/index.html) (0.10.1-beta, C API, nvJPEG,
nvJPEG2000, nvTIFF backends, batch decode); cudarc, cuBLAS reproducibility, CUDA graphs and stream-ordered
pools as cited in the research doc §11.

When this plan's lanes are briefed, its lasting content moves into the runtime plan and this file is
deleted (plan lifecycle, [README.md](README.md)).

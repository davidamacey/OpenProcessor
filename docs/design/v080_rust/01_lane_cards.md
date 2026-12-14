# v0.8.0 lane cards

One card per lane, in phase order. Design, bars and gates: [00_plan.md](00_plan.md) (cited as "plan §N");
sources and evidence: [02_sources.md](02_sources.md). A lane reads its card, the plan sections it cites,
and the code it names; nothing else is required.

## Rules for every lane (read first)

1. **Docs and libraries first.** Before code, read the official docs of every package the card touches,
   for the pinned version (user guide, configuration, changelog), and cite the pages in the commit body.
   Use a library's built-in feature before writing one; justify custom code against the doc.
2. **Red first.** Each new test is seen failing against a stub or the old code, then passing.
3. **Light checks only:** unit and contract tests, CPU references, `cargo fmt`, clippy `-D warnings`,
   `cargo doc` (warnings denied), `cargo test -p <crate> --locked`, `cargo deny`, ruff and mypy on touched
   Python, hooks on touched files. **No GPU, Docker, compose, database, integration, timing or full suite
   in a lane** (unless the owner answers question 7 yes for kernel tiers). List every owed GPU row in the
   report as "pending wave run".
4. **Names from code.** Every file, symbol and setting a card names is checked with `rg` first; a
   mismatch, or any deviation from the card, is asked of the coordinator before coding, not after.
5. **Keep-lists.** Nothing outside the card's file list changes; nothing the card says to keep is
   deleted; superseded code is deleted in the same change (no shims, no dead code).
6. Worktree `.claude/worktrees/<lane>` on branch `lane/<lane>`; the main checkout's `.venv` and
   `node_modules`; `export CARGO_TARGET_DIR` to the lane's own folder in the shell of every commit.
   Exact pins in `engine/Cargo.toml`; `Cargo.lock` lands in the same commit as a new dependency.
7. One commit per concern, conventional message, hooks on; never `--no-verify`, never push, never merge.
   No pkill, no `pgrep -f`; every wait bounded.
8. `unsafe` only in launch wrappers, memory and FFI modules, each block with a `// SAFETY:` note;
   `#![forbid(unsafe_code)]` elsewhere. No `unwrap`/`expect` outside tests; typed errors (`thiserror`);
   `#[expect(..., reason = ...)]`, not `#[allow]`. Every queue, body, timeout and list bounded.
9. Copied sibling code: a header naming the source path and sha (plan §4.3); its licence notice in
   `ATTRIBUTION.md` when the source is Apache-2.0 or MIT.

Model and effort: Sonnet high for runtime, kernel and model lanes (Opus after two failed attempts);
Sonnet medium for wiring and switch lanes; Haiku for mechanical docs.

---

## Phase 0: ground

### P0.1 Workspace on `cudakit::cudarc`
- **Goal:** one copy of the CUDA libraries per process; `gpu_frame` and `frame_engine` reach cudarc only
  through `cudakit`.
- **Files:** `engine/Cargo.toml` (add `cudakit =0.3.0` with the features the two crates use, remove the
  upstream `cudarc` entry), `engine/crates/gpu_frame/**`, `engine/crates/frame_engine/**` (import paths only),
  `engine/deny.toml` if needed.
- **Inputs:** owner question 2 answered yes.
- **Library:** cudakit 0.3.0 `README.md` ("cudarc" section: reach cudarc through `cudakit::cudarc`),
  `docs/design.md`; cudarc 0.19.10 feature gates (`cuda-13020` and cudakit's `cuda-12040` floor resolve by
  feature union).
- **Tests:** existing `engine/crates/frame_engine/tests/golden_*.rs` and engine stub tests unchanged and green;
  `cargo tree -d -p frame_engine` shows one cudarc.
- **Done when:** workspace builds and tests with no upstream `cudarc` in `cargo metadata`.

### P0.2 Layering rows and `--crate-externals`
- **Goal:** plan §4.2 enforced by the existing layering test. (`xtask` may name `cudakit` for the offline
  NVRTC step of P1.4; upstream `cudarc` stays banned for it too.)
- **Files:** `scripts/codegen/check_layering.py` (rows for every new crate as they land; new mode
  `--crate-externals` reading full `cargo metadata`), `.pre-commit-config.yaml` (hook entry),
  `tests/codegen/test_check_layering.py`.
- **Library:** `cargo metadata` JSON format (Cargo book, "cargo metadata"); rules from the sibling's
  `engine/crates/ot-engine-server/tests/layering.rs`.
- **Tests (red):** a planted family-to-family edge fails; a planted upstream `cudarc` in a family crate
  fails; a planted `tonic` in `gpu_sched` fails; a crate without a row fails.
- **Done when:** both modes pass on the tree and fail on each planted edge.

### P0.3 `gpu_parity`
- **Goal:** the CUDA-free parity crate (plan §4.1, §7).
- **Files:** `engine/crates/gpu_parity/{Cargo.toml,README.md,src/*.rs,tests/*.rs}`; workspace member; layering row.
- **Library:** sibling `ot-whisper` `parity` module and `ot-nn/tests/kernel_tolerances.toml`,
  `tests/kernel_numerics/` (format, six classes, 2x-of-three rule, `reason` required to loosen);
  `npyz` or `ndarray-npy` for `.npy` if either is already allowed by `deny.toml`, else a reader of the
  documented NumPy `.npy` v1/v2 header (NumPy "NPY format" page).
- **Tests (red):** a kernel with no tolerance row fails; a loosened row without `reason` fails; the
  scaled-excess metric matches hand-computed cases; a planted defect (unbiased variance, subnormal flush,
  dropped chunk) fails its limit by at least 2x.
- **Done when:** crate builds with no CUDA crate (layering checks it).

### P0.4 Kernel toolchain
- **Goal:** kernels in Rust built offline into committed PTX and exact cubins (plan §4.1, §8).
- **Files:** `engine/xtask/` (`kernels build|build-cubins|embeds|check [--rebuild]`),
  `docker/kernel-builder/Dockerfile`, `engine/kernels/op-nn-kernels/` (skeleton, one feature per area,
  `rust-toolchain.toml`), `engine/kernels/manifests/<area>.manifest`, `engine/kernels/tolerances.toml`
  (empty classes), `engine/crates/gpu_kernels_ptx_sm80/`, `_sm120/` (and `_sm75/` on question 6) as empty
  `#![no_std]` crates, a GPU-free pre-commit hook `xtask kernels check`.
- **Library:** sibling `engine/xtask/src/kernels/`, `engine/kernels/manifest.toml`,
  `engine/docker/Dockerfile.kernel-builder` (same cuda-oxide rev `918bbde`, nightly `2026-08-28`, LLVM 21
  `llc`, `ptxas` 13.0.88: one pin for both projects); `cudakit-build` 0.3.0 docs; cuda-oxide README
  (NVIDIA/cuda-rust).
- **Tests (red):** `check` fails when a source hash differs from its manifest; `check --rebuild` in the
  builder image reproduces committed artifacts byte for byte (run by the coordinator; owed).
- **Done when:** one trivial kernel (a copy kernel, class `exact`) builds, embeds and loads through
  `cudakit::Runtime` in a CPU-only test of the loader path (fake device).

### P0.5 Parity harness (Python tooling)
- **Goal:** golden set and gate script of plan §7.
- **Files:** `scripts/native_parity/{capture_inputs,oracle_ort,oracle_torch,compare}.py` (header, `--help`),
  a `native` profile in `scripts/bench/parity_gates.json`, `tests/native/reference_manifest.json`
  (schema only), tests under `tests/native/`.
- **Library:** ONNX Runtime Python API (`SessionOptions.intra_op_num_threads`,
  `GraphOptimizationLevel.ORT_DISABLE_ALL`); ONNX `TopK` (ties keep the lower index); our
  `scripts/bench/parity_metrics.py`, `gpu_prep_parity.py`, `pe_gpu_parity.py`; sibling
  `scripts/model_parity/` structure.
- **Tests (red):** the gate fails on a missing metric (input error, never a pass); fails on a planted
  wrong golden; a unit test keeps the comparer's tolerances equal to the profile file.
- **Done when:** tests green; the capture and oracle runs are owed to wave 1 (export image, GPU shared).

### P0.6 L0 inventory (doc lane, Sonnet low)
- **Goal:** facts every later card needs, written into 02_sources §E "L0".
- **Read:** `rg -l -i triton src scripts docker native export tests docs-site monitoring`; each model's
  real callers (is the FP32 face pair still called?); Triton features used (plan §6.2 "not built"); each
  ONNX's operator histogram and parameter count (the `onnx` package in the export image, owed if it needs
  the image); tensor hashes across models (do PE 336 and 224 share weights?); the plate detector's
  architecture; Paddle initializer names; the native `platform` value for `config.pbtxt`; sam3rs PE blocks
  against PE-Core-L14-336 (`export/pe_image_constants.py`: rope variant, head size, windowing).
- **Done when:** the table is filled with each fact's source; unknowns are marked owed.

### P0.7 Converter framework and publishing
- **Goal:** `model.json` schema, common converter and verifier (plan §6.4, §6.6).
- **Files:** `export/weights/{__init__,common,reference}.py`, `contracts/json/model_manifest_v1.json`
  (schema, drift-checked like the other `contracts/json` files), `scripts/release/publish_onnx_assets.py`
  (safetensors next to ONNX), tests in `tests/export/`.
- **Library:** safetensors Python API (`safetensors.numpy.save_file`), hugging face safetensors format
  spec; `hashlib.sha256` per tensor.
- **Tests (red):** a missing tensor, an extra tensor, a wrong shape and a class-count mismatch each fail
  closed; the manifest round-trips.
- **Done when:** a synthetic tiny model converts and verifies on CPU.

## Phase 1: runtime core

### P1.1 `gpu_sched`
- **Goal:** batcher, class queue, admission, residency states (plan §6.2, §6.3), CUDA-free.
- **Files:** `engine/crates/gpu_sched/**`; layering row.
- **Inputs:** P0.2.
- **Library:** copy sibling `ot-engine-core/src/{queue,admission,class}.rs`,
  `ot-engine-gpu/src/batcher.rs` (sha header); Triton docs "Dynamic batcher", "Model configuration"
  (`preferred_batch_size`, `max_queue_delay_microseconds`, priority levels, queue policy); `proptest`.
- **Tests (red):** fake clock: preferred sizes; timer from the oldest request never extended; strict
  priority, FIFO within a class; bounded queue answers `Overload`; expired deadline dropped before
  dispatch; equal-shape batches only; cancellation before dispatch; panic isolation; the sibling's
  proptest set.
- **Done when:** all green; no CUDA crate in its tree.

### P1.2 `gpu_runtime`
- **Goal:** governor, staging, weight store, arena and planner, registry, runner, `Model` trait, cuBLASLt
  plan cache, graph capture, fake backend (plan §4.1, §6.3).
- **Files:** `engine/crates/gpu_runtime/**`; layering row; pins `safetensors`, `nvml-wrapper` (exists),
  `memmap2`.
- **Inputs:** P0.1, P1.1.
- **Library:** cudakit `Gpu`, `Runtime`, `DeviceTensor`, `MatmulPlan`/`MatmulCache` (fixed algorithm per
  product key, persisted), `Gpu::capture` (docs/guide.md); safetensors crate (zero-copy from mmap);
  nvml-wrapper 0.13; sibling `ot-engine-gpu/src/{governor,staging,registry,runner,select,nvml,fake}.rs`
  (design copy); CUDA programming guide "CUDA Graphs", "Stream-ordered memory allocator".
- **Tests (red):** on the fake backend: a load beyond budget refused with a reason; NVML shrink honoured;
  OOM shrinks once and retries once, then fails only that unit; tensor refcounts shared across two models;
  hash mismatch refuses naming both hashes; planner packs a toy graph's liveness into the expected bytes;
  runner shutdown is graceful.
- **Done when:** green without a GPU; GPU tier owed.

### P1.3 `gpu_nn` base and PTX crates
- **Goal:** the kernel launch layer and the first shared kernels (layout, im2col, element-wise epilogues
  bias/SiLU/GELU(erf)/ReLU/PReLU/residual, layer norm, softmax, arg-max, top-k).
- **Files:** `engine/crates/gpu_nn/**`, kernel sources under `engine/kernels/op-nn-kernels/src/{norm,elementwise}/`,
  rows in `engine/kernels/tolerances.toml`; artifacts committed by the coordinator.
- **Inputs:** P0.3, P0.4.
- **Library:** sibling `ot-nn` (`nconv`, `npool`, `nattn`) and `ot-whisper` (`wenc_layernorm`, `wgelu_erf`
  with libdevice `erff` in its own area); cuda-oxide intrinsics reference at `918bbde`.
- **Tests (red):** each kernel's host reference against hand values; planted defects; the GPU half owed.
- **Done when:** launchers compile against embedded PTX; CPU tiers green.

### P1.4 Frame-engine kernels offline, NVRTC removed (C3)
- **Goal:** the seven `engine/crates/frame_engine/kernels/*.cu` compiled offline by the same NVRTC with the same
  options into committed exact cubins per architecture (sm_75, 80, 86, 89, 90, 100, 120, 121; no PTX); no NVRTC
  at run time. The step is in `engine/xtask` and names `cudakit` (plan §4.2); the embed crate is
  `frame_engine_cubins`.
- **Files:** `engine/crates/gpu_frame/src/kernels.rs` (load embedded cubins/PTX instead of compiling),
  `engine/xtask` (an NVRTC step in the builder image), `docker/frame-engine/Dockerfile` and
  `cuda-pins.txt` (drop `nvidia-cuda-nvrtc`), the embed crate for frame kernels.
- **Library:** NVRTC user guide (compile options, `nvrtcGetCUBIN`); the CuPy-matching option rule already
  in `engine/crates/gpu_frame/src/kernels.rs`.
- **Tests (red):** a test that the loader refuses a missing architecture with a typed error.
- **Gate (wave 1):** offline cubins byte-identical to run-time NVRTC output on sm_86; every
  `engine/crates/frame_engine/tests/golden_*.rs` green; the image starts without NVRTC.
- **Done when:** CPU tests green, gate rows owed.

### P1.5 In-process filling and settings
- **Goal:** `frame_engine/src/models/` with `InProcess` and `Routed` fillings of `ModelCalls`, a stub model
  family, input slots leased to `prep.cu`, event hand-off (plan §6.1).
- **Files:** `engine/crates/frame_engine/src/models/**`, `src/settings.rs`, `src/health.rs`, `src/metrics.rs`;
  `CallError::Overload` in `engine/crates/gpu_frame/src/model_calls.rs`; `env.template`; `src/config/` env
  surface tests if they list engine variables.
- **Settings:** `OP_FRAME_ENGINE_NATIVE_FAMILIES`, `OP_FRAME_ENGINE_MODEL_DIR`,
  `OP_FRAME_ENGINE_VRAM_RESERVE_MIB` (`OP_FRAME_ENGINE_SCRATCH_SLOTS` was removed with the shared arena, P2.4).
- **Library:** the existing stub pattern (`engine/crates/frame_engine/src/stub*.rs`); tonic 0.14 docs.
- **Tests (red):** the same answers through `Routed` and the old filling on the stub; settings refusals;
  `Overload` maps to `RESOURCE_EXHAUSTED`.
- **Done when:** branch code unchanged (diff shows none under `src/branches/`).

### P1.6 Decode fixes in `gpu_frame`
- **Goal:** nvJPEG lane count capped at the measured knee with oversized lane buffers released (F3);
  hardware JPEG backend and batched decode where the card has the engine (F10); release profile (F13) if
  v0.7.0 did not set it.
- **Files:** `engine/crates/gpu_frame/src/nvjpeg*`, `engine/crates/frame_engine/src/lane_budget.rs`, `engine/Cargo.toml`
  `[profile.release]`.
- **Library:** nvJPEG docs (`NVJPEG_BACKEND_HARDWARE`, `nvjpegDecodeBatched`, backend support per GPU);
  Cargo profiles (`lto`, `codegen-units`, `strip`).
- **Tests (red):** lane count never exceeds the knee for the card size table; a backend probe falls back
  with a recorded reason on a card without the engine (fake status).
- **Done when:** CPU tests green; size and throughput rows owed to WG.

## Phase 2: detection (`yolors`)

Y-spike first (W0-M6). **Decision rule:** yolo.cu within 1.5x of TensorRT network time at batch 8 means
port its kernels (P2.3); otherwise P2.2 still builds the FP32 path and detection's speed is decided at WG.

`yolors` modules: `arch/spec.rs` (spec from `model.json`: family, scale, class names, `reg_max`,
`end2end`, strides, input size, live module attributes), `arch/graph.rs` (flat op list; residual fused
into the producing conv; concat as views), `arch/blocks/` (`conv`, `c2f`, `c3k`, `c3k2` incl. `attn=True`,
`bottleneck`, `sppf`, `c2psa`, `psa_block`, `attention`), `heads/{detect_e2e,detect_dfl}.rs` (later
`segment`, `pose`, `classify`, `obb`; phase 4), `weights/` (mmap, hash check, OIHW to OHWI, channels padded to multiples of 8),
`plan/` (liveness and arena per batch and precision; `tune.rs` keyed without batch size), `exec/`
(`Session`: one stream, arena and input slots at load, `lease_input(b)`, `run(b)` launches the captured
graph, completion as an event, outputs `[B,300,6]` on device and in a pinned ring), `reference/` (FP32
host forward of every op and block), `src/bin/yolors.rs` (CLI). Precision modes: `fp32` (SIMT, TF32 off,
the reference), `fp32x3` (3xTF32, kept only inside rung 3), `fp16` (product), `int8` later.

Kernels (area; source): K1 conv implicit GEMM `mma.sync.m16n8k16`, FP16 in, FP32 accumulate, 1x1 and 3x3,
stride 1/2, epilogue bias+SiLU+residual to strided views (conv; yolo.cu `k_conv_mma`, `ACC32` path); K2
FP32 conv SIMT and 3xTF32 (conv; speakrs `resnet.rs`, `wideconv/tc3.rs`, re-laid NHWC); K3 first conv from
uint8 with `v / 255.0` fused (yolo.cu `k_conv0`); K4 depthwise 3x3 (`k_dwconv`); K5 max-pool 5x5 (yolo;
`k_maxpool5`); K6 upsample x2 (`k_upsample2`); K7 PSA attention on K1 by the stride trick, arm B fused
flash-style (yolo.cu `k_attn`; sibling and sam3rs attention); K8 DFL decode (`k_softmax_ch`, `k_decode`);
K9 one-to-one decode and two-stage top-k, ties to the lower index (new); K10 NMS as Ultralytics
`NMSModel` exports it (score filter > 0.25, boxes scaled by `1/(max side * nc)`, class-agnostic IoU 0.7, first 300, zero
pad; from `k_nms`; the `max_det*5` top-k runs only for TensorFlow and OBB-ONNX exports in 8.4.220, so the detect path has none,
measured by P2.1; ONNX Runtime keeps the lower index on equal scores in `TopK` and `NonMaxSuppression`); K11 mask assembly, keypoint decode (later); K12 INT8 conv (research); K13 classify head tail: global
average pool, linear and softmax over channels (later; Ultralytics `nn/modules/head.py` `Classify.forward`: `Conv`
1x1 to 1280 channels (K1), `AdaptiveAvgPool2d(1)`, `Dropout(p=0.0)` (identity at inference), `Linear`, then
`softmax(1)` in inference and export mode; the `Conv` reuses K1); K14 OBB decode (later; `OBB.forward_head`: angle
branch `cv4` per level, `(sigmoid - 0.25) * pi` for YOLO11 `OBB` and the raw angle for YOLO26 `OBB26`; `OBB.decode_bboxes`
calls `utils/tal.py` `dist2rbox`, which rotates the ltrb distances by the angle into centre, width, height); K15 rotated
NMS (later; `utils/nms.py` `nms_boxes(..., rotated=True)` runs `TorchNMS.fast_nms` with `utils/metrics.py`
`batch_probiou` as the IoU, boxes as xywhr, class offset first; tie order and the `regularize_rboxes` step in
`utils/ops.py` are read from the installed 8.4.220 source and pinned by the oracle). yolo.cu's
measured rejections (two-pass im2col for stride 2, 64x256 tiles, `cp.async.ca`, `cuda::pipeline`) are not
retried without new evidence.

### P2.1 Y0: converter and goldens
- **Task note:** `model.json` records the task (detect, segment, pose, classify, obb); the spec refuses a task without a head.
- **Goal:** `export/weights/yolo.py convert|verify` for `yolo26s.pt`, `yolo11s.pt`, the plate detector
  ONNX asset and one promoted public-data model; oracle outputs with module cut points.
- **Files:** `export/weights/yolo.py`, `scripts/native_parity/oracle_ort.py --family yolo`, tests.
- **Library:** Ultralytics 8.4.220 source (`nn/modules/head.py` `Detect.postprocess`, `get_topk_index`,
  `fuse`; `block.py` `C3k2`, `SPPF`; `cfg/models/26/yolo26.yaml`; `engine/exporter.py` `NMSModel`);
  montgomery `docs/MODEL_BRINGUP.md` (spec from live attributes, `c3k` at m/l/x, legacy cls tower,
  pickled attributes define the graph); diana converter rule (fail closed on shapes).
- **Tests (red):** verifier passes on the four; a planted wrong tensor and a wrong shape each fail; the
  ONNX Runtime NMS tie order measured and recorded (owed if it needs the image).
- **Done when:** converted manifests verified; goldens owed to wave 2.
- **Result (merged 8 Dec, 5d07be24dd):** four models verified at 1e-4 (worst 8.1e-5, YOLO26s layer 19, FP32 noise
  against an FP64 forward). The converter reads all five tasks from the head class but converts detect only.
  Owed: the export image copies `scripts/native_parity/` (wave 1). Settle the m/l/x tolerance (1e-4 or 2e-4) on
  measurement against an FP64 forward.

### P2.2 Y1: FP32 path
- **Task note:** `model.json` records the task; `arch/spec.rs` refuses a task that has no head built yet.
- **Goal:** `engine/crates/yolors` with `arch`, `weights`, `plan`, `exec`, `reference`; K2, K3 (FP32), K4 to K9 in
  FP32; YOLO26 s and the plate detector.
- **Inputs:** P1.2, P1.3, P2.1.
- **Library:** sam3rs `src/cuda/gpu.rs` (one stream, private pool, graph-safe buffers), speakrs
  `docs/cuda.md` (typed refusal instead of silent fallback), the kernel sources above.
- **Tests (red):** decode alone bit-exact on golden heads (rung 1, CPU); every block against `reference/`
  on committed synthetic fixtures; spec parsing refuses an unknown module.
- **Gate (wave 2):** rung 2, rung 3 within plan §7; BI-1; sanitizer clean.
- **Done when:** CPU tiers green.

### P2.3 Y2: FP16 path
- **Goal:** K1 port, K7 both arms, CUDA graph per batch size, `tune.rs`; yolo.cu CUDA C kept as a measured
  arm in a scratch builder image.
- **Tests (red):** tune key never includes batch size (a unit test); graphs captured once per size.
- **Gate:** wave 2 rung 4 on YOLO26 s, COCO mAP bar; WG timing row and family decision.
- **Result (CPU tiers, lane v8-p23-fp16):** built and judged on the host: `gpu_nn` area `convmma` (source-only, sm_80 tier;
  K1 as five block-tile entries `convmma_f16_t*` of one macro, K7 arm A `convmma_vtrans_f16` plus two K1 launches over strided views
  (`ConvMma::attn_gemm`), K7 arm B `convmma_attn_f16` for key_dim 32 and head_dim 64), their host emulations
  (`reference::convmma`), launchers, tolerance rows and ABI tests; `yolors::plan::tune` (key = one image's layer shape, never a
  batch), `weights::fp16` (dense weights FP16 at load, refuses an overflow), `plan::arena(.., Precision)`, CLI `info --precision`
  and `tune`; `gpu_nn::net::cuda::CapturedSession` (one graph per batch size, captured once at load) under `DeviceSession`;
  `docker/bench/yolocu/Dockerfile` (yolo.cu at its pinned commit, the measured CUDA C arm).
  **Slice 1 (6e98dbceea):** FP16 first-layer, depthwise, max-pool and upsample kernels, FP16/FP32 cast kernels with a device overflow
  flag (a non-finite stored value sets `flag[0]`), host emulations, tolerance rows. **Slice 2 (ba393ba3e0):** the FP16 host runner
  (`run_fp16`, `HostSession::run_at` returning `Outcome {answers, precision, fell_back}`): every FP16 step rounds and flags, an
  overflow is the typed `HostError::Fp16Overflow` and the batch reruns in FP32; the heads (decode, DFL, softmax, NMS, masks) are an
  FP32 island behind cast kernels (ranking and ties are where FP16 loses; the cost is small); a conv with `c_in % 8 != 0` is refused
  (no tensor-core form); attention takes arm B at key_dim 32 and head_dim 64, arm A where tokens and key_dim are multiples of 8,
  else the FP32 kernel with casts. Measured on the `tiny_detect_w8` fixture: FP16 vs FP32 score within 1e-3, box within 3.5e-2.
  **Slice 3 (lane v8-p23c-fp16dev, the device lowering, CPU tiers):** `gpu_nn::net::fp16::Fp16Program` rewrites a program for the
  card: a format per buffer (two-byte FP16 or four-byte FP32), an FP16 twin plus a cast for every buffer both an FP16 step and an
  island step touch (the cast target is the f32 island scratch, planned in the arena), the attention as the fused kernel, the
  two-product form (three FP16 scratch buffers and a zero bias) or the FP32 kernel between casts (`attention_form`, shared with the
  host runner), FP16 weights for the dense and first-layer convolutions. `launches_fp16` lowers it (per-buffer element sizes in the
  places, `u16` pools and views, ops `ConvMma` with the tile injected through `TileChoice`, `First16`, `Dw16`, `Pool16`, `AttnFlash`,
  `AttnGemm`, `Cast`; typed refusals for a view off a 16-byte row, a ReLU after the residual, the max-blur pool and the pooling
  window). `Bound` owns the pass's overflow word and `CapturedSession::run` returns `Fp16Overflow` after a replay that flagged it.
  `yolors`: `plan::arena_fp16` (replaces the element-size heuristic), `plan::tune::Tiles`, `weights::fp16::for_program` and
  `WeightStore::load_f16` (a weight FP16 cannot hold, or one read in the other format, is refused by tensor name),
  `DeviceSession::with_precision` / `run_at` returning `Outcome {answers, precision, fell_back}` with the FP32 graphs as the rerun
  (one arena, the FP32 weights shared), the fallback control flow shared with `HostSession::run_at`. The `convmma` area is **built**
  on v0.5.0 (sm75 and sm80 variants, no spills, `check --rebuild` byte for byte) and the FP16 entry macros are scoped to their
  areas. Red-first: 16 tests in `gpu_nn/tests/net_fp16_device.rs`, 6 in `yolors/tests/device_fp16_lowering.rs`, the control flow in
  `exec/mod.rs`, `load_f16` in `gpu_runtime`. **Limits, owed:** the device flags overflow only in the casts at the island boundary
  (the host flags every FP16 step), so a non-finite value that a later ReLU clamps goes unseen: a per-step flag in the K1 epilogue
  is the fix; a buffer an island step writes and an FP16 step reads has no cast and is refused (`Interleaved`); the two-product
  attention's scratch is sized per image times the batch. **Follow-up not done:** coalesced FP16 epilogue stores in K1 (the speakrs
  author measured 5.3%): a change to the mma fragment store order that cannot be proved without a card. **Pending wave run:** build
  of `convmma` on the 918bbde pin (v0.5.0 done); `tests/gpu` legs of the area (device against emulation and oracle, the tolerance
  rows' device figures, `compute-sanitizer`), `yolors/tests/device_gpu.rs::the_fp16_device_rows_are_the_host_fp16_rows_and_batch_invariant`;
  the device overflow rerun on a fixture whose weights overflow an activation; graph capture and replay on a card (replay equals the
  eager pass, BI-1 through graphs); the measured tune (tile per layer shape, persisted table); rungs 2 to 4 and the COCO mAP bar on
  YOLO26 s; the yolo.cu arm timed against TensorRT and `convmma` at 1, 8 and 64 (Y-spike decision rule); WG timing.

### P2.4 Y3: in the engine
- **Goal:** `InProcess` serves the YOLO models; input slots leased to `prep.cu`; event hand-off to round 2;
  crops written into PE crop input slots.
- **Files:** `engine/crates/frame_engine/src/models/yolo.rs` (wiring only), settings for the model list.
- **Tests (red):** the engine answers identically through both fillings on the stub.
- **Gate (wave 2):** rung 4 through the engine on the 80 photos; an nsys capture shows only the box copy
  crossing PCIe.
- **Result (lane v8-p24-wiring, CPU tiers):** every family is wired. `frame_engine::models::wired` is the seam: `Forward`
  (device ranges in, every output out), `WiredModel` (the writers' `Ready` waited, an input of the wrong size refused, the outputs
  in the order asked) and `WiredBuilder`/`Wiring` (the governor leases the session's arena, then the session opens through the
  registry's weight store, so a model that does not fit is refused with the governor's arithmetic before anything is allocated).
  Each family is a `SessionPlan` and a constructor: `yolo.rs` (new; `output0` as `[rows, 300, 6]` padded rows; precision from
  `OP_FRAME_ENGINE_YOLO_PRECISION`, an FP16 batch that overflows reruns in FP32 and is counted in
  `op_frame_engine_model_fp16_fallbacks_total`), `pe.rs`, `clip.rs` (the text towers read the host copy of the INT64 ids, padded to
  the context), `plate_reader.rs`, `faces.rs`, `ocr.rs`; `rows.rs` turns a session's output rows into the model server's
  tensors (embeddings, plate `indices`/`scores`, the nine SCRFD heads, the OCR map and CTC read); `families.rs` is `Families`
  for `NativeRepository` (a model's family is its `model.json` architecture; a family not enabled answers `NotNative` and stays
  with Triton) and `device.rs` is `CudaSessions`, the card's sessions. Each crate got an additive `run_from_device` in a new
  file (`gpu_nn::net::cuda::Runner::copy_input_from_device`, a device-to-device copy of one range per call of a batch into the
  session's own input; `yolors` as `run_from_device_at` with the FP32 rerun). Engine start (`engine/native.rs`,
  `engine/gpu_native.rs`): the ledger, the frame pool through `lease_frame_pool` (a pool that does not fit refuses the start),
  staging, weight store, arena, registry, `InProcess`, `NativeFamilies`, `NativeRepository`; the `Gpu` routes by model name
  (`Routed` over `Held<ModelServer>`), the front serves the repository, the health tick samples the gauges. Setting:
  `OP_FRAME_ENGINE_NATIVE_FAMILIES` (yolo, pe, clip, plate, faces, ocr; an unknown family refuses the start) replaces
  `OP_FRAME_ENGINE_NATIVE_MODELS`, which never shipped. `Routed` stays until P5.2.
  **Deviations, decided with the coordinator:** a session keeps its own arena (captured graphs bake device addresses, so the
  registry's shared scratch slots would need one captured graph per slot and batch size); the builder leases `arena_bytes` from
  the governor and reports no scratch, and a plan of nothing asks the registry for one 256-byte slot (`ScratchArena::ensure`).
  Revisit only if WG measures VRAM pressure; the option is one captured graph per (slot, batch size). The registry's shared
  `ScratchSlot` now has no user: deleted by the next Result's lane. Input is copied device to device into the
  session's input (about 5 MB per 640 x 640 image, microseconds), not read in place: zero-copy input is a later optimisation on
  evidence. The input slots stay region slab slices (`Region::local` or the exported region) that `prep.cu` fills; their lease and the
  stream-wait event hand-off are the next Result's. The OCR shape buckets are a placeholder table
  (`native::default_ocr_shapes`) until the wave measures them.
  **Owed (pending wave run):** a card start with each family; `tests/gpu` legs of `run_from_device` per crate (device copy then run
  equals the host reference and `run`); the frame pool's NVML per-process check (the probe reports the declaration);
  rung 4 through the engine on the 80 photos and the nsys capture that shows only the box copy crossing PCIe (the copy into
  the session's input is on the device); the OCR buckets.
- **Result (lane v8-p24b-handoff, CPU tiers; finishes what the previous Result owed):**
  *Event hand-off.* `DeviceSource` (`gpu_nn::net::cuda`) carries the writer's `ReadyEvent` (a raw `CUevent`) and a `Consumed`
  place; `Runner::copy_input_from_device` makes its stream wait for the event with `cuStreamWaitEvent` before the copy and,
  after it, records its own event into `Consumed`. `models::Handoff` replaces `Ready` and `DeviceEvent` (host-wait based, deleted):
  it owns the writer's event, `first_inputs` puts it on each job's device range, `InProcess::infer_after` takes it, and
  `WiredModel` and the stub family no longer wait on the host. On the card, a launch job (round-2 crops into the PE crop slots,
  face and text warps, late round-1 fills) records `gpu_frame::Event` on its stream and returns without the stream wait when
  nothing on the host reads its work (no blur sums, no signals picture, no body transport, no `OP_FRAME_ENGINE_STAGE_SYNC`) and
  the models are in process; the frame it read is fenced (its allocating stream waits on the readers' events before the
  stream-ordered free), and a call for a model that stays on Triton waits for the event on the blocking pool first.
  *Slot lease.* `Slice::release_after` and `Slab::give_after` return a slot behind a `Gate`; `Input` gates its slot on the model's
  read of it (`Handoff::slot_gate`), so nothing is reused before that event completes, and a waiter looks again every 1 ms
  (`GATE_POLL`) instead of blocking on the card. The device-to-device copy into the session's own input stays (graphs need fixed
  addresses). *Dead code.* The registry's shared `ScratchArena`/`ScratchSlot` had one remaining user, the registry's own plumbing
  (a slot taken for every unit; `Model::run`/`warm_up` took `&mut ScratchSlot`; `ModelBuilder::scratch_bytes`,
  `RuntimeSettings::{slot_wait, resize_wait}`, `JobError::ScratchBusy`, `LoadError::Arena`, `Residents::arena`, the
  `scratch_slots_busy` series and `OP_FRAME_ENGINE_SCRATCH_SLOTS`); all of it is deleted with `e833b17505` and its test. The
  memory planner stays (`gpu_nn` plans with it). *Preload.* `OP_FRAME_ENGINE_PRELOAD` (comma list, needs `OP_FRAME_ENGINE_MODEL_DIR`)
  loads models through `NativeRepository` before the front serves, in order, like Triton's `--load-model`; a model that is unknown,
  of no enabled family or over the ledger refuses the start with its name and the repository's reason (Triton marks it
  `UNAVAILABLE` and carries on). *Stub repository.* The stub pipeline serves `OP_FRAME_ENGINE_MODEL_DIR` through the same
  `NativeRepository` with `StubFamilies` over a fake card: index, load, unload, `ModelReady`, `ModelConfig`
  (`tests/native/test_native_repository_stub.py`), so the Python callers can test against the engine and drop
  `docker/test/fake_triton.py`. No wire or proto change.
  **Deviations:** the decode lanes keep their stream wait (nvJPEG frees its encoded inputs and reuses its buffers there; removing it
  needs the decoder's lifetime reworked: a later step on measured evidence); the hand-off covers the launch pool only.
  **Owed (pending wave run):** `yolors/tests/device_gpu.rs::a_range_handed_off_by_event_is_read_after_its_writer_and_reports_its_read`;
  a launch job on a card handing off and the PE crop call answering equal to the host-waited one; an nsys capture showing the
  model's wait on the writer's event and only the box copy crossing PCIe; rung 4 on the 80 photos; the native pytest
  `test_native_repository_stub.py` (needs the release binary); the earlier owed rows (card start per family, NVML per-process
  check, OCR buckets) stand.

## Phase 3: ViT family (`vit_rs`)

### P3.1 PE image 336 and 224
- **Goal:** one PE-Core-L14 model, two shape buckets, one weight copy if L0's hashes match.
- **Files:** `engine/crates/vit_rs/**` (blocks: layer norm, QKV GEMM, 2-D rope with the shipped channel
  permutation of #227, flash attention FP16, GELU MLP; FP32 reference forward), kernels in areas `attn`
  and `norm`, `export/weights/pe.py`, `engine/crates/frame_engine/src/models/pe.rs`.
- **Inputs:** P1.2, P1.3, W0-M7, L0 (sam3rs block comparison).
- **Library:** sibling `ot-encoder` (graph assembly, one CUDA graph per pass shape, FP32 host forward);
  sam3rs PE backbone kernels where L0 found them equal; cudakit `MatmulPlan` fused bias/GELU epilogues;
  `export/pe_image_constants.py`, `export/download_pe_weights.py`.
- **Tests (red):** rope against the shipped permutation on fixtures; block references; converter verify.
- **Gate (wave 3):** rung 3 cosine 0.99999, BI-1, rung 4 P-pe-*, P-pew-*, min cosine 0.999 against stored
  vectors, retrieval recall; WG speed (the decisive row, plan C).
- **Result (CPU tiers, lane v8-p31-pe):** `engine/crates/vit_rs` (reference, lowering to `gpu_nn::net::Program`, host runner,
  weights, plan), kernel areas `attn` (rope, sdpa, addrows, setrows) and `norm_l2` (source only), `export/weights/pe.py`
  (`pe_numpy.py`), `models/pe.rs` (refuses to build until the registry wiring, card P2.4). One weight copy serves both buckets
  (the converter verifies the one file against PyTorch at 336 and 224). The sdpa kernel is the SIMT online-softmax form in
  FP32 and FP16; the tensor-core `mma` flash form of the sibling's `nattn_flash_lens_h64` is the owed speed arm. cuBLASLt's
  GELU epilogue is the tanh approximation (cudakit 0.3.0), so GELU is a step of its own (`gelu_erf`). Owed (pending wave
  run): the device legs `tests/gpu/attn.rs`, the build of `attn` and `norm` in the builder image, the device legs of
  `vit_rs::exec::DeviceSession` (`vit_rs/tests/device_gpu.rs`) and of the transformer block (`gpu_nn` `tests/gpu/net_cuda.rs`),
  the card's rungs, the sam3rs comparison (L0-11), per-tensor equality of the two shipped ONNX files (L0-9).
  The tensor-table check and entries of `model.json` now live in `gpu_runtime::manifest`, shared by `yolors` and `vit_rs`.
  **Device runner (lane v8-p31-pe, after the merge of v8-p22b-device):** the `gpu_nn::net::cuda` runner lowers and launches every vit
  step (`Runner::with_transformer`; products on cuBLASLt, one per image so the plan key is independent of the batch, BI-1);
  `vit_rs::exec::DeviceSession` holds both buckets in one arena. Persisting the cuBLASLt algorithms (`gpu_runtime::PlanStore`)
  is the engine wiring's: `gpu_nn` may not depend on `gpu_runtime`, so `Runner::linear_plans` exposes the cache to insert into.

### P3.2 Plate reader (CCT-S)
- **Goal:** fast-plate-ocr `cct-s-v2-global-model` in `vit_rs` (conv tokenizer, transformer blocks,
  arg-max).
- **Files:** `engine/crates/vit_rs/src/cct/`, `export/weights/plate_reader.py`, engine wiring.
- **Library:** `export/export_plate_reader.py` (the shipped graph); the PE blocks of P3.1.
- **Gate (wave 3):** decoded text identical on every golden input (rung 3); identical reads at least 0.99.
- **Result (CPU tiers, lane v8-p32-plate):** `vit_rs::cct` (spec, tensors, lowering, weights, FP32 reference, arg-max decode and text,
  `HostSession`, `DeviceSession`), `export/weights/plate_reader.py` (+ `plate_reader_numpy.py`), `models/plate_reader.rs`
  (refuses until the registry wiring, card P2.4). The source graph is not the PE block: it uses dynamic tanh (`gamma * tanh(alpha x) + beta`)
  instead of layer norm, SiLU instead of GELU, 2 heads of 56 (4 of 28 in the token reducer), a max-blur stem and a token reducer of ten
  learned queries, so the lane reuses `Linear`, `Sdpa`, `AddRows`, `SetRows` and `Conv` and adds only what nothing did: attention heads of any
  width up to 128 (the lane layout covered 32/64/96/128; device source, emulation, launcher and validation changed together) and the `MaxBlur` step
  (`conv_maxblur_f32`, a 2x2 pool and a 3x3 stride-2 blur padded at the end only). A dense layer with SiLU is a 1x1 `Conv` (its epilogue is
  `act(sum + bias) + residual`); dynamic tanh is two depthwise 1x1 `Conv` steps, `tanh(z) = 2 sigmoid(2z) - 1`, weights made at load. The converter
  folds the source's one-hot patch unfolding and dense layer into one 2x2 stride-2 convolution (checked one-hot first). Verified against ONNX Runtime
  on the real released graph: worst relative error 3.7e-6 at the stem, every block, the reducer and the probabilities; decoded text identical on
  six synthetic crops. Rust: the reference matches ONNX Runtime stage by stage on a tiny synthetic fixture (random weights, `tests/fixtures/tiny_cct`),
  the lowered program matches the reference, decoded classes and text equal the source graph's, an image alone or in a batch gives the same bits.
  Owed (pending wave run): the device legs (`tests/gpu/attn.rs` heads of 56 and 28, `tests/gpu/net_cuda.rs` max blur), the build of the `conv`
  and `attn` areas in the builder image (`conv_maxblur_f32`, the changed `attn_sdpa_*`), the numerics rows' device figures, the card's rung 3 on the
  real reader (`DeviceSession` against the model server on the golden crops) and the 0.99 identical-reads share on real plate photos (public data), the
  speed row of the reader.

## Phase 4: remaining families (parallel lanes)

### P4.1 Y4: YOLO family widened
- **Goal:** YOLO11 head (K8, K10), promoted models (custom class counts, every scale), all five tasks for
  YOLO26 and YOLO11 (owner decision 8 Dec 2026): segment and pose heads (K11), classify (K13), OBB (K14, K15);
  `export/weights/yolo*.py` converts and verifies the four non-detect tasks (today it reads them and refuses);
  trainer promotion writes verified safetensors for every task, including cls and obb models. No product
  route or UI for the non-detect tasks here; that is a later decision.
- **Files:** `engine/crates/yolors/src/heads/{detect_dfl,segment,pose,classify,obb}.rs`, `docker/trainer/`
  promotion step, `src/domain/model_families.py` only to refuse families outside native support per question 17.
- **Tests (red):** NMS keep sets equal to the oracle's; classify top-k (indices and order) equal to the oracle's;
  OBB keep sets equal to the oracle's with rotated IoU (`batch_probiou`); promoted manifest round trip (train on
  public data, convert, verify, serve: the serve part owed).
- **Owed, not built here (trainer):** `src/services/training/promote_job.py` records `task='detect'` and
  `family='yolo26'` as fixed values, and `docker/trainer/` builds detection datasets (`images/` and `labels/`
  boxes, `data.yaml`); no `task=classify` or `task=obb` path was found (no classification folder-per-class dataset
  export, no oriented-box labels, no promotion of those tasks). Adding them is owed to the classifier-on-crops
  feature and to whichever lane takes cls and obb promotion; P4.1 only makes the promotion step task-aware.
- **Result (lane v8-p41a-clsobb, CPU tiers):** classify (K13) and OBB (K14, K15) for YOLO26 and YOLO11: the
  converter writes and verifies both (tiny synthetic models at 1e-4, `export/weights/yolo*.py`); `gpu_nn` has the
  kernels (`yolo_avgpool_f32`; the new `obb` area: `obb_decode_f32`, `obb_suppress_f32`, `obb_rows_nms_f32`,
  `obb_rows_topk_f32`, source-only), the steps and both runners; `yolors` has `heads/{classify,obb}.rs`, templates
  for YOLO11 and the classification body, and `Answer`. Findings: `regularize_rboxes` is defined and never called
  in 8.4.220 (not applied); `torch.argsort(descending=True)` in `fast_nms` is unstable for ties (engine rule: lower
  index); `fast_nms` is not greedy NMS. Owed: the GPU rows (`tests/gpu/obb.rs`, `tests/device_gpu.rs`), the kernel
  build and the provisional tolerances.
- **Result (lane v8-p41b-segpose, CPU tiers):** segment and pose for YOLO26 and YOLO11. The converter writes and
  verifies both (tiny synthetic models at 1e-4 per layer, rows, masks against Ultralytics `process_mask`;
  `export/weights/yolo*.py`); `scripts/native_parity/oracle_yolo_task.py` is the Ultralytics oracle of masks and
  keypoints. `gpu_nn` has the K11 kernels in the `yolo` area (`yolo_convt2_f32` for `Proto.upsample`,
  `yolo_rows_extra_f32`, `yolo_kpts_f32`, `yolo_mask_logits_f32`, `yolo_masks_f32`, source-only), four steps and both
  runners; `yolors` has `heads/{segment,pose,proto}.rs`, the YOLO26 and YOLO11 templates, the reference forward
  of all four models (the YOLO11 NMS rows as `NMSModel`, the oracle of K10) and `Answer::{Segmented, Posed}`.
  Findings: Ultralytics binarizes the mask logits (`gt_(0)`), so the kernel evaluates no sigmoid (`sigmoid(v) > 0.5` is
  `v > 0`); `Proto26` adds P4 and P5 to P3 (a nearest upsample commutes with the 1x1 convolution, so the lowering
  upsamples first and adds through the convolution's residual); `Pose26` has a separate `cv4_kpts` and decodes
  `(raw + anchor) * stride`, `Pose` `(raw * 2 + (anchor - 0.5)) * stride`; segment and pose serve class-agnostic NMS
  like detect (`export_kwargs`). **Not built:** the YOLO11 heads (detect, segment, pose) parse, agree with their
  template and run in the reference, but the lowering refuses them naming K10, the axis-aligned suppression, which
  no lane has built (the card lists it with the YOLO11 head; P4.1a built only the rotated one). Owed: the GPU rows
  (`tests/gpu/segpose.rs`, `tests/device_gpu.rs`), the kernel build and the provisional tolerances, the mask buffer's
  size at 640 x 640 (the answer holds 300 masks of input size, 123 MB an image: the engine wiring decides how many
  rows leave the card).

- **Result (lane v8-k10-nms, CPU tiers):** K10, the axis-aligned NMS, and with it the YOLO11 detect, segment and pose heads. Device
  source in the `yolo` area (no libdevice call, so no area of its own, unlike the rotated NMS): `yolo_boxes_f32`, `yolo_nms_f32` (one
  block per image, greedy: the best live candidate is kept and the ones it overlaps above 0.7 are dropped, `k` rounds, lower anchor on
  equal scores, boxes as `multiplier * (box / size)` with the class shift of class-wise NMS) and `yolo_rows_nms_f32`; `gpu_nn` has the
  launchers, the steps `BoxDecode` and `Nms`, both runners, `reference::nms` and `shape::Scaling`; `yolors` has `heads/detect_dfl.rs`
  and the NMS tail of `segment` and `pose` (the spec now records the recipe of every one-to-many head). Findings: `NMSModel` is
  `torchvision.ops.nms`, which is greedy (the rotated head's `fast_nms` is not); the detect path has no `max_det * 5` top-k
  (`tests/export/test_yolo_converter.py` `test_nms_export_has_no_top_k_before_nms`, Ultralytics 8.4.220 `engine/exporter.py`); two boxes
  without area overlap as NaN and suppress nothing; `tiny_detect11` is the new YOLO11 detector fixture (`make_task_fixtures.py --only`).
  The plate detector is YOLO26 n (one-to-one head) and lowers through the decode alone, pinned by `tests/detect_nms.rs`. Owed (pending
  wave run): the kernel build in the builder image, the device legs (`tests/gpu/`, `tests/device_gpu.rs`) and the provisional
  `exact` rows of `tolerances.toml`, which the device leg confirms.

- **Result (lane v8-yolo-legacy, GPU 0):** the older YOLO detectors. **YOLOv8** (`C2f` blocks) and **YOLOv5u**, Ultralytics' anchor-free
  YOLOv5 (`C3` blocks, a 6 x 6 stem with padding 2), convert and run: `yolors` has `Module::{C2f, C3}`, `ClassTower::{Depthwise, Plain}`
  (both families keep `legacy = True`: two 3 x 3 convolutions per class tower, read from the live module and checked against the template),
  the templates `yolov8.json` and `yolov5u.json`, padding `(k - 1) / 2` and one CSP block for `C3` and `C3k`; the converter reads a
  released checkpoint that records no yaml file name, scale or task (the run's `model` argument, the depth and width multiples, the head
  class). Public weights, 64 COCO val2017 photos, GPU 0: `yolov8s` and `yolov5su` meet the YOLO11 bars in FP32 (numbers in
  `02_sources.md` section E). **Original YOLOv5** (the `ultralytics/yolov5` repository's `.pt`; anchors, objectness times class):
  `export/weights/yolov5_pt.py` reads the pickle with `torch.load(weights_only=True)` under `torch.serialization.safe_globals`, binding the
  repository's dotted names to Ultralytics' own classes of the same layout plus two small stubs, so no class of that repository is vendored or
  run, and a global outside the list refuses the file by name; `Focus` (v5.0) is written as the exact 6 x 6 stride 2 convolution and `SPP`
  as `SPPF`. The head is `Module::DetectAnchors`, lowered to a plain 1 x 1 convolution per level with the sigmoid fused, the new step
  `AnchorDecode` (kernel `anchor_decode_f32`, a new area `anchor`, anchors as a tensor of the checkpoint in input pixels) and the K10 NMS.
  The upload route validates such a file with the same loader. Findings: Ultralytics' checkpoints keep `yaml_file` as the trainer's path
  or not at all; a released `yolov8s.pt` has no `task`; the YOLOv5 `SPPF` keeps the `SiLU` of `cv1`. Original `yolov5s.pt` (v7.0) on the
  card, 64 photos: FP32 546 of 546 rows, box 3.1e-4 px, score 2.4e-6, batch equals alone; FP16 recorded; the anchor kernel built by the
  coordinator in the pinned image (the lane's own `docker` calls were refused by the permission check), device equal to the emulation bit for
  bit. **Owed:** the check of the owner's own model (the lane was refused access to its folder; the converter and engine take any original
  YOLOv5m, so the run is one command). **P6 and Focus/SPP (lane v8-yolo-p6):** the P6 forms, a fourth level at stride 64 and usually a
  1280 px input, convert and run: families `yolov8-p6` (`C2` blocks in its neck: `Module::C2`), `yolov5u-p6` (`yolov5s6u.pt`) and
  `yolov5-p6` (the original `yolov5s6.pt`, 1280 px by default when the checkpoint records no size), with built-in templates, the box decode
  of `yolo_boxes_f32` over up to four levels (the `yolo` area rebuilt by the coordinator; the anchor decode already took four), tiny fixtures
  `tiny_detect8_p6`, `tiny_detect5u_p6`, `tiny_detect_v5_p6` and `tests/p6_detect.rs`; the other heads stay at three levels. The v5.0
  release of the original repository (`Focus` stem, `SPP`, repeats 3/9/9) is the family `yolov5-v5` (its template, the restricted load
  admitting the NumPy array its trainer saves; the later yamls' template refuses it). Real public weights, 8 COCO val2017 photos, FP32,
  batch of 8 (`scripts/native_parity/real_compare.py`): `yolov5s6u.pt` (Ultralytics assets v8.4.0) on GPU 0 and `yolov5s6.pt`
  (`ultralytics/yolov5` v7.0) on GPU 0, `yolov5s.pt` of v5.0 (Focus and SPP) on GPU 2, all with the converter's check passed (worst relative
  error 6.9e-6, 9.3e-6, 3.5e-6): rows missing 0, extra 0, min IoU 0.999988, 0.999997, 0.99999, box 4.3e-4, 3.7e-4, 1.8e-4 px, score
  2.1e-6, 1.9e-6, 1.7e-6, first image alone bit-identical to the batch. No published `yolov8-p6` weight: the fixture stands for it. Owed:
  the device leg of `yolo_boxes_f32` over four levels in `tests/gpu/` (the model rows above run it), the FP16 rows of these models.

### P4.2 Faces (`faces_rs`)
- **Goal:** SCRFD 10G and ArcFace IResNet-50 forwards on the shared conv blocks; FC on cuBLASLt.
- **Files:** `engine/crates/faces_rs/**`, `export/weights/{scrfd,arcface}.py`, engine wiring.
- **Library:** insightface ONNX graphs (the shipped ones); the frame engine's anchors, NMS, alignment, L2
  norm stay as they are.
- **Gate (wave 3):** rung 3 (SCRFD scores 1e-4, boxes 1e-3 px; ArcFace cosine 0.99999); face bars plan §9.3.
- **Result (lane v8-p42-faces, CPU tiers):** `export/weights/{scrfd,arcface}.py` convert the shipped graphs by walking
  them node by node (`face_onnx.py`; the real files verify at 3.7e-6 and 1.4e-6 against ONNX Runtime) with exact folds
  only (the box scale, the pixel normalisation as a scale of the first layer, the classifier's two batch norms). The
  crate `faces_rs` has the manifest, weights, recipes, `lower` and the FP32 reference of each network, `HostSession` and
  `DeviceSession`; the lowered programs equal the reference and ONNX Runtime on committed tiny fixtures (scores `1e-4`,
  box and keypoint distances `1e-3` px, cosine `0.99999`) and an image alone is the same bits as in a batch. Reused
  without a new kernel: the stem's max pool is the max-blur step with a one-tap kernel, a shortcut's average pool plus
  1 x 1 convolution is one 2 x 2 stride-2 convolution, an ArcFace block batch norm (ahead of a padded convolution, so it
  cannot fold) is a 1 x 1 depthwise convolution. New in `gpu_nn`: `Activation::ReluAfterResidual` (the ResNet block's
  ReLU after the shortcut), `FirstConv.centred` (a mean of 127.5 cannot fold into a bias under zero padding),
  `Step::Prelu` with `conv_prelu_f32`, and `Step::MapLinear` (the classifier over a whole map on cuBLASLt, lowered to
  the existing product with rows 1); the `conv` area stays source-only. Engine wiring: `models/faces.rs`, a
  `ModelBuilder` that refuses to build until P2.4. Owed (wave run): the `conv` area build (the epilogue, the centred
  first layer, `conv_prelu_f32`), `gpu_nn` `tests/gpu/net_cuda.rs` and `faces_rs` `tests/device_gpu.rs` (`--features
  kernels`), the provisional tolerance of `conv_first_u8_f32` with centring, and the wave-3 gate on LFW, CALFW, CPLFW and
  WIDER FACE. Not built here: an FP16 plan; the SCRFD anchors, NMS, alignment and the embedding's normalisation stay in
  `frame_engine`.

- **Result (lane v8-faces-fp16, GPU 0):** both networks run on the FP16 tensor-core path and as captured graphs at FP32 and FP16
  (`gpu_nn::net::cuda::PrecisionSessions`, shared with `yolors`, whose `DeviceSession` is now that plus its answer split). New FP16 steps in the `convmma`
  area (rebuilt in the pinned image): K1's epilogue takes `Activation::ReluAfterResidual` (through the shared `common::epilogue`), `convmma_maxblur_f16`
  (the detector's stem pool) and `convmma_prelu_f16` (ArcFace); `maxblur_entry!` and `prelu_entry!` in `common.rs` are the one source of the FP32 and FP16
  kernels (the FP32 conv area was rebuilt from them; its device tests pass and the real SCRFD FP32 figures against ONNX Runtime are unchanged).
  Shared pieces moved into `gpu_nn`: `net::tune` (tile choice), `net::half` (weight conversion refused by tensor name), `net::fp16::Precision`.
  `faces_rs` pads every channel count to a multiple of 8 with exact zeros (SCRFD's stem has 28). Engine: `OP_FRAME_ENGINE_FACES_PRECISION`
  (`auto`, default, FP16 on sm_80 and newer; `fp32`; `fp16`), `CudaSessions::with_faces_precision`, FP32 reruns counted in the existing metric. Measured
  figures, the proposed FP16 bars and the default decision: `02_sources.md` section E, "Faces FP16": SCRFD 54 to 57 ms per image eager, 59 FP32 graph,
  2.9 ms (batch 1) and 2.0 ms (batch 8) at FP16; ArcFace 52 to 53 ms eager, 0.67 to 1.6 ms at FP16; FP16 finds every face FP32 finds (1,292 of
  1,292), recall on WIDER val identical, ArcFace cosine at least 0.9999972 and the same nearest face for 1,500 of 1,500. **Owed:** the RV6 paired bootstrap,
  the box IoU tail of faces under 64 px (min 0.9647 against the 0.99 asked), the wave's `tests/gpu` legs of the new kernels in a full run (the five tile rows
  keep their open finding), `OP_FRAME_ENGINE_FACES_PRECISION` in the video rig, and the merge of `int/v080` into this branch (not done by the lane: the
  merge was refused by the permission check).

### P4.3 OCR (`ppocr_rs`)
- **Goal:** PP-OCRv6 medium det (conv stack, dynamic H and W in shape buckets) and rec (conv + SVTR).
- **Files:** `engine/crates/ppocr_rs/**`, `export/weights/ppocr.py`, engine wiring.
- **Library:** `export/download_paddleocr.py` (the ONNX files); usls DB/SVTR as reading reference only.
- **Tests (red):** shape-bucket planning; batches only among equal shapes.
- **Gate (wave 3):** det map max abs 1e-4, DB boxes identical; rec text identical; COCO-Text F1, identical
  text share 0.98.
- **Result (lane v8-p43-ocr, CPU tiers):** `engine/crates/ppocr_rs` (spec and tensor table from the manifest, FP32 host
  reference, lowering of both networks to `gpu_nn::net::Program`s at one input shape, shape-bucket planning,
  `HostSession` and `DeviceSession`, the detector's cell decoder and the recogniser's arg-max read) and
  `export/weights/ppocr.py` (+ `ppocr_graph`, `ppocr_parse`, `ppocr_numpy`): the converter walks the two shipped ONNX
  files by dataflow, folds bias adds, batch norms and the neck's three-branch sums, and verifies a NumPy forward from
  the written file against ONNX Runtime at every stage (the real `ppocrv6_det_medium.onnx` and `ppocrv6_rec_medium.onnx`
  convert and verify at 3.3e-6 and 4.7e-5 relative on this host, and so do the tiny fixtures). New in `gpu_nn`: the
  `conv_window_f32` kernel and the `Window` step (end-padded 2 x 2 max pool of both stems, the recogniser's 3 x 2 mean,
  the `(2, 1)` row pick) and the hard-sigmoid conv epilogue (source only). Folded exactly at lowering: the input
  normalisation (a 1 x 1 first layer, so convolutions pad zeros of the normalised map), the 2 x 2 `SAME_UPPER`
  convolutions (3 x 3 with a zero first row and column), resize by 4 and 8 (chained upsamples), sums (residual
  epilogues) and both transposed convolutions (1 x 1 phases; `decode::unshuffle_map` puts the 16 values of a cell in
  place), the class head padded to a multiple of four. `frame_engine::models::ocr::OcrBuilder` is a `ModelBuilder`
  that reports the memory plan of its largest bucket and refuses to build until the registry wiring (P2.4). Owed: the
  builder-image build of `conv` (`conv_window_f32`, the hard-sigmoid epilogue), the device legs (`gpu_nn`
  `tests/gpu/net_cuda.rs`, `ppocr_rs` `tests/device_gpu.rs`), an arg-max step on the card (the recogniser is read back
  as probabilities today; TensorRT returned only indices and scores), the engine's use of the native detector at
  batch above 1, and the wave-3 gate.

### P4.4 MobileCLIP, text towers and the tensor front
- **Goal:** MobileCLIP2-S2 image (reparameterised conv folded at conversion, attention stages) and both
  text towers in `vit_rs`; tensor `ModelInfer` in the front; both encoders fully usable.
- **Files:** `engine/crates/vit_rs/src/{mobileclip,text}/`, `export/weights/mobileclip.py`,
  `engine/crates/frame_engine/src/front/` (tensor `ModelInfer`), `scripts/codegen/export_api_contracts.py`,
  `contracts/json/frame_engine_v1.json` (`make contracts`, committed in the same commit),
  `tests/native/` contract test with `tritonclient` against the stub engine.
- **Library:** KServe v2 inference protocol (binary tensor extension); `src/clients/pe_text_backends.py`,
  `src/services/clip_text_encoder.py` (callers).
- **Gate (wave 3):** cosine bars, top-50 identical, P-clip.
- **Result (lane v8-p44b-cliplower, CPU tiers):** the three towers are lowered to `gpu_nn::net::Program`s
  (`vit_rs::mobileclip::graph`, `vit_rs::text::graph`) and run by `vit_rs::clip::{HostSession, DeviceSession}`; the lowered
  programs equal the reference at every stage of the committed fixtures. New in `gpu_nn`: the `clip` kernel area
  (`clip_scale_f32` the gate product, `clip_gather_f32` the embedding gather from `i32` ids, `clip_eot_f32` the end-of-text
  pooling; source only), the channel multiplier of `conv_dw_f32`, ReLU in the conv epilogue, `causal` on `attn_sdpa_*`, the
  steps `ChannelScale`, `Gather`, `PoolEot` (the pixel mean is the `GlobalPool` of P4.1a), `Program::input` (planar `uint8` or
  token ids with a vocabulary), `run_tokens`, `Runner::with_clip` and `Bound::upload_ids`. `models/clip.rs` is a
  `ModelBuilder` (scratch from the plan) that refuses to build until the registry wiring (P2.4). Owed: the builder-image build of `clip`, `conv`, `attn`, the device legs (`gpu_nn`
  `tests/gpu/clip.rs` and `net_cuda.rs`, `vit_rs` `tests/clip_device_gpu.rs`), and the wave-3 gate.
  **Result (lane v8-p44c-front, CPU tiers):** the tensor `ModelInfer` is in the front (`front/tensor.rs`): KServe v2 binary
  tensors (`raw_input_contents`, little-endian, row-major) for the two text towers, checked against `tensor_models` of
  `contracts/json/frame_engine_v1.json` (count, names, datatype, shape, batch 1 to `max_batch_size`, byte size; unknown model
  `NOT_FOUND`, a wrong request `INVALID_ARGUMENT` with the contract's text), `ModelReady` and `ModelMetadata` for them,
  `Pipeline::infer_tensors` to the pipeline (the stub answers from the bytes it was sent; `GpuPipeline` stages the inputs in
  region slices on a finish thread and calls the model server, the same `ModelCalls` call the in-process filling takes). Owed:
  the GPU leg of `Gpu::infer_host` and the `Routed`/`InProcess` filling of `GpuPipeline` (P2.4 replaces its `ModelServer`).
  **Result (lane v8-tensor-all, CPU tiers):** the tensor `ModelInfer` serves every tracked model, not only the text towers:
  `tensor_models` of the contract is now one entry per `models/<name>/config.pbtxt` (15: YOLO11/YOLO26 and the plate-text
  detector, both SCRFD and both ArcFace, PP-OCR det and rec, PE image and crop, MobileCLIP image and both text towers, the plate
  reader), read by `scripts/codegen/frame_engine_contract.py` with Triton's own `ModelConfig` message
  (`tritonclient.grpc.model_config_pb2`), with the same names, datatypes and shapes, batch 1 to `max_batch_size`, byte size and
  outputs filter as the towers; the contract-drift hook now also fires on a `config.pbtxt` edit. The answer check accepts a free
  output dimension (`-1`: the OCR map, the recogniser's steps). The inputs reach a model the way the towers' do (`Gpu::infer_host`
  stages every input in a region slice, the in-process session reads the device range), so no family needed new code. Readiness:
  a model of an enabled native family is ready only while the repository has it loaded (`GpuPipeline::tensor_model_ready`; the
  stub does the same over its repository), so `ModelReady` of a detector keeps meaning "loaded". `RepositoryIndex` lists a model
  never asked to load `UNAVAILABLE` / `unloaded` (the Python normalisation in `triton_control._engine_row` can go). The stub answers
  every table model from the bytes (`(row byte sum + column) % 97`, `FP32` over 97 or `INT32`; a free output dimension follows the
  first input's dimension in the same place from the end). Open: a model with no tracked `config.pbtxt` (a promoted or bake-off
  candidate with another name) is `NOT_FOUND` on the tensor front until the table follows the repository's configs; the float
  `scrfd_10g_bnkps` and `arcface_w600k_r50` are tabled, and whether their native sessions take a float input is a GPU row (the engine's own calls send `uint8`).
  **Result (lane v8-tensor-dyn, CPU tiers):** the open item is closed: the tensor front serves every model the repository holds.
  A shipped model (a name in `tensor_models` of the contract) keeps exactly its pinned table, and the contract's drift test stays.
  Any other name is tabled by the repository from the model's own `config.pbtxt` (`ModelRepository::tensor_model`,
  `ServingConfig::tensor_model`), so a promoted model, a bake-off candidate under its own name and `yolov11_small_end2end` are
  `NOT_FOUND` until their folder exists, `UNAVAILABLE` until loaded, and answer what their config declares once loaded. One
  source per kind of fact: the config for the serving interface (input and output names, KServe datatypes, shapes, batch limit),
  because it is the file the shipped table is generated from (a test pins that every tracked config gives exactly the
  contract's entry), the file `ModelConfig` and the load already read, and the file a promote writes
  (`src/domain/fused_detector_config.py`); the manifest `model.json` carries the graph and the verification verdict, never the
  wire interface, and it stays the load-time gate (`Spec::from_manifest` refuses `passed: false`, so the model never becomes
  ready and a call answers `UNAVAILABLE`; the new test `a_promoted_model_whose_manifest_did_not_verify_is_refused...`). The
  table of a loaded model is held from the config it loaded with and dropped at unload (no file read per call, a rewritten
  config changes nothing until the next load); an unloaded model is tabled from disk so a malformed request is still
  `INVALID_ARGUMENT` before `UNAVAILABLE`, as for a shipped one. A config that cannot be tabled (no input or output, a string
  tensor, outside the subset, another model's name) is `INVALID_ARGUMENT`. Readiness of a non-shipped model is "loaded in the
  repository" in `GpuPipeline` and the stub. Also needed for a model added after the start: `Routed::is_native` now also asks the
  in-process registry (`Holds`), so a promoted native model is called in process instead of going to the model server, and the
  per-model device-bytes gauge samples every model the registry holds. Tests: `repository/config_tests.rs`,
  `repository/dynamic_tests.rs`, `models/tests/family.rs`, `tests/native/test_native_tensor_dynamic.py`. Pending wave run: the
  GPU legs (a converted promoted YOLO26 loaded and called through `Gpu::infer_host` and `Routed` on a card) with the promote
  path of lane v8-py-cutover.

## Phase 5: residency and the switch

### P5.1 Residency, sharing, repository API, metrics
- **Files:** `engine/crates/gpu_runtime/src/residency/`, the content-addressed store, governor;
  `engine/crates/gpu_frame/src/budget.rs` (one ledger); the front's `RepositoryIndex`, `RepositoryModelLoad`,
  `RepositoryModelUnload`, `ModelConfig`, `ModelStatistics` subset; `config.pbtxt` reader (`prost-reflect`
  text format, vendored proto); metrics of plan §6.5.
- **Library:** prost-reflect 0.16.5 `DynamicMessage::parse_text_format`; Triton "Model management".
- **Tests (red):** state machine; drain before unload; budget refusal; shared tensor refcounts; a golden
  parse of every tracked `models/*/config.pbtxt`; a set field outside the subset refuses.
- **Result (lane v8-p51-residency, CPU tiers):** the state machine (`gpu_sched::Residency`), drain before
  unload, budget refusal by the governor and the content-addressed weight store with its refcounts were
  merged with P1.2 and already have their tests (`gpu_runtime/tests/registry.rs`, `weights.rs`); this lane added
  `ModelRegistry::status` (state, last refusal reason, calls holding), `models::ledger` (the frame pool's
  `DeviceCap` is a lease of the governor, `DeviceCap::backed`), `repository::config` (`config.pbtxt` on
  prost-reflect text format, subset table, golden table of the 15 tracked configs; a colon is put before a
  message list because prost-reflect 0.16.5 requires one and Triton's files omit it) and the repository calls
  on the front (`front/repository.rs`, `repository::NativeRepository`, `ModelReady` for repository models).
  The series of plan 6.5 already existed (`models/metrics.rs`). Owed: the engine wiring that builds the
  governor, registry and `NativeRepository` at start and passes `Families` (P2.4, P5.2), the frame pool taken
  through `lease_frame_pool`, the nvJPEG lane buffers as a second external lease, the GPU tier asserting the
  ledger against NVML's per-process figure, and `instance_group.count` runners (the registry runs one).

### P5.2 Switch: engine, compose, installer, release
- **Inputs:** WG passed for every family; questions 17 answered; deployment-profile lanes that own the same
  files merged first.
- **Files:** `docker-compose.yml`, `docker-compose.dev.yml`, other overlays (no `triton-server`; the engine
  mounts the model repository), `setup-openprocessor.sh` and `openprocessor` (weights download, verified;
  no plan build), `scripts/lib/{cli_gpu,config,gpu,image_keys,footprint}.sh`, `scripts/release/*`,
  `images.lock`, `.github/workflows/security-scan.yml`, `scripts/release/image_budgets.tsv` (coordinator
  approves rows), `src/config/retired_env.py`, `scripts/lib/retired_env.sh`,
  `contracts/json/retired_env.json`, `engine/crates/op_config/src/retired.rs`.
- **Delete:** `Dockerfile.triton`, `docker/triton/`, `engine/crates/gpu_frame/src/model_server.rs` and
  `model_server/`, `region.rs` and `slab.rs` IPC export (if L0 found no other user), `Routed`,
  `OP_FRAME_ENGINE_NATIVE_FAMILIES`, the `.plan` build path and TensorRT build settings for every native
  family.
- **Tests (red):** `tests/test_no_triton.py` (`git grep` finds no Triton server path outside
  `CHANGELOG.md` and `docs/design/`); compose, installer, release and retired-env tests.
- **Result (lane v8-p52-switch, CPU tiers):** built: (1) the `OP_TRITON_*` settings are `OP_MODEL_*`
  (preload, on-demand, repository) with the old names in the retired lists, and an upgrade of a 0.7.0 `.env` renames them in
  place (`d6d5f2a8ae`); (2) no compose file has `triton-server`: the frame engine mounts the model repository and reads
  `OP_FRAME_ENGINE_PRELOAD` (set from `OP_MODEL_PRELOAD`), `OP_FRAME_ENGINE_MODEL_DIR` and
  `OP_FRAME_ENGINE_NATIVE_FAMILIES`; the home overlay's Triton override, the ports 4600 to 4602 and the per-card
  NUMA-pinned Triton overlay are gone; (3) the installer, `./openprocessor models install` and the groups install a verified
  weights pair per model through `export/install_weights.py` (hashes checked, a pair that differs is not kept); no plan is
  built, so `export`, `--build-target`, `--workspace`, the TensorRT stamps, `scripts/lib/{export,export_steps,model_stamps,
  triton_load,trt_settings,uint8_config_heal,paddleocr_*}.sh`, `scripts/export_paddleocr.sh` and the TensorRT `make export-*` targets are
  deleted; the GPU plan key is `engine=` and the export memory floor is gone; (4) `Dockerfile.triton`, `docker/triton/`,
  the Triton smoke check, its CI matrix row and dependabot entry and the `triton` budget row are deleted;
  `tests/test_no_triton.py` is the guard. Tests: the removed behaviour's tests are deleted with rows in
  `tests/parity/ledger/p52-switch.tsv`; the rest are renamed or fixed at the real name.
  **Release blocker:** the weights pairs for MobileCLIP and the plate reader (`plate_reader`) are not published
  yet; their groups report `unavailable` (installer exit 3, group status `unavailable`, rc 5) until the pairs are
  published with `scripts/release/publish_onnx_assets.py`. v0.8.0 cannot ship before they are.
  **Owed:** live install and upgrade runs on the stack (pending wave run); Rust `model_server.rs`, `Routed` and
  `OP_FRAME_ENGINE_TRITON_*` stay until their lane removes them (rows still in the docs); the Python promote, bake-off
  and `docker/trainer/incumbent_compare.py` Triton paths belong to lane v8-py-cutover; the `export/` TensorRT builders
  (`export/export_*.py`, `trt_build_settings.py`, `README.md`) are left for a later export lane. Multi-card placement:
  `FRAME_ENGINE_GPU_ID=0,2` is one engine placing each model on its cards; the per-card Triton overlay and its NUMA CPU pinning
  have no replacement yet and, if wanted, are a feature of the engine, not of compose.
- **Triton-final (lane v8-triton-final, CPU tiers; Python, harness, Helm and the small reds done; the Rust and export removals
  left):** built: (1) the model resolver (`src/clients/model_server.py`: family list, family cache, `server_for`) is deleted, the engine
  is the only model server; residency, `ModelControlService` (was `TritonControlService`), the models status route, the
  promote, unload and periodic reload paths, the serving inventory (the engine's gRPC index), the trainer's incumbent comparison
  and the bake-off backend (`engine_model.py`) call `EngineControl` at `OP_FRAME_ENGINE_URL`; the TensorRT promote branch
  (`EngineBuilder`, `model.plan`, the HTTP load, warm-up and unload) and `OP_TRITON_HTTP_URL` are gone, and `promote()` takes a
  required native converter; (2) `TRITON_URL`, `TRITON_METRICS_URL` and `OP_TRITON_URL` are retired (removed; stripped from an
  upgraded `.env`) and leave compose and `Settings`; (3) files renamed to engine names (`model_client*`, `model_pool`,
  `model_router`, `model_deadline`, `sync_model`, `model_control`, `model_promote`, `model_load`, `model_reload`,
  `unload_marker`, `yolo_labels`), wire and database names (`triton_name`, `kind: 'triton'`, `services.triton`) unchanged because
  they are contracts; (4) harness: `docker/test/fake_triton.py`, its compose entries and tests are deleted, the stub engine serves
  the repository seeded by `verify-data-init` (`OP_FRAME_ENGINE_MODEL_DIR`) and a promote's model, the real-engine overlay runs the
  engine alone on `OP_TEST_MODELS`; (5) Helm: `templates/triton.yaml` is `frame-engine.yaml` (one container, the model repository
  read-only, `OP_FRAME_ENGINE_URL` for the API pods); (6) the converters' two COCO check photos are bundled in
  `export/weights/public_photos/` (notice and ATTRIBUTION entry), so a native promote needs no network; (7) the small reds:
  `matroska-demuxer` in ATTRIBUTION, the full-CLIP converter test skips like its siblings, the frame engine logs to stderr (as
  `op-server` and `op-segmenter` do; `tracing_subscriber::fmt()` writes stdout by default), the calendar SSRF fixtures and the
  scrape-job test name `frame-engine`, and the Rust keepalive test no longer reads Triton flags from compose. Tests of removed
  behaviour are deleted with rows in `tests/parity/ledger/triton-final.tsv`.
  **Owed (not done, and why):** (a) the Rust removal: `gpu_frame`'s `model_server.rs`, `model_server/`, `region.rs`, `slab.rs`, the
  `Routed` calls, `OP_FRAME_ENGINE_TRITON_*`, `OP_FRAME_ENGINE_TRANSPORT`, `OP_FRAME_ENGINE_REGION_MIB`,
  `OP_FRAME_ENGINE_NATIVE_FAMILIES` and the N0 bed. They cannot be cut as deletions: `engine/gpu.rs` and `engine/mod.rs` build the
  decode lanes around the region registered with the model server (`Gpu { server, calls }`), `photo/fake.rs` and the loadgen's
  `z_mode` use `Slab`, and the native families are still switched on by `OP_FRAME_ENGINE_NATIVE_FAMILIES` (compose and Helm set
  it to every family). It needs the lane frames moved to the frame pool first and a GPU run to prove it, so the five
  `_OWED` entries of `tests/test_no_triton.py` stay, with their reason; their retirement entries (`src/config/retired_env.py`,
  `contracts/json/retired_env.json`, `scripts/lib/retired_env.sh`) follow the deletion; (b) the `export/` TensorRT builders
  (`export_*.py`, `trt_utils.py`, `yolo_trt_build.py`, `build_pe_engine.py`, the `model_export` job and its two routes,
  `engine_builds`): `export/weights/arcface.py` imports constants from `export_face_recognition.py`, and the routes are an API
  contract, so the deletion is its own lane; the four CLI hint strings that named `triton-server` now name the engine; (c)
  the per-image author, licence and Flickr URL of the two bundled photos are to be copied from `instances_val2017.json`;
  (d) the promote request's `fp16` field and the frontend checkbox have no meaning now (a contract and frontend change);
  (e) the `scripts/bench` Triton readers (`triton_snapshot`, `TritonModels`) and the Triton-HTTP `/metrics` probes of the
  benchmark suites; (f) live rows pending wave run: the harness with the stub repository (`verify-data-init` seed, a promote through
  `fake_consumers.py`), `compose.real-engine.yml`, the Helm pod on a cluster, a native promote with a real run.
- **Export native (lane v8-export-native, CPU tiers; Python, image and docs done; the bench Triton readers and the N0 bed left):**
  built: (1) `POST /models/upload` and `POST /models/{name}/export` run `weights.yolo convert` in a subprocess
  (`src/services/models/convert_run.py`) and place the verified pair as a new version of the model's own name, `config.pbtxt`
  and `labels.txt` first and the manifest last (`src/services/models/native_export.py`, `model_folder.py`); a file that fails
  verification, is not a detector or names a model no upload created is refused with a typed error and leaves nothing behind;
  the job row, Idempotency-Key and 409 `job_busy` are unchanged; the `formats`, `formats_completed`, `formats_pending`,
  `triton_trt*`, `embedded_nms` and `track` wire fields, `engine_builds` (now `model_uploads`), `engine_facts` and the
  head-kind engine names are deleted and the contracts regenerated; (2) the TensorRT builders are deleted with their tests
  (`export_*`, `trt_utils`, `trt_build_settings`, `yolo_trt_build`, `build_pe_engine`, the Triton config renderers, the PE ONNX
  export and its rotary and rearrange shims, `ocr_graph`, `ultralytics_export`, the `--formats plan` path of the bake-off
  quantizer), 282 ledger rows (both commits) in `tests/parity/ledger/export-native.tsv`; what other code needed moved first
  (`weights/arcface.py` owns its pixel normalisation, `export/plate_reader_source.py` is the line reader's pinned source,
  `export/clip_loaders.py` the research CLIP loaders); (3) the export image has no TensorRT (the `engine-builder` and
  `builder-engine` stages, the pin and the preflight checks are gone) and keeps PyTorch from the layer it shares with ml,
  trainer and render, the converters and the two bundled photos: 8,452,595,371 bytes by `docker image inspect` (13.2 GB as
  0.7.0), 359,484,928 bytes on top of the ml layers, budget 396,000,000; (4) the promote `fp16` field and its checkbox are
  gone (the engine's `OP_FRAME_ENGINE_YOLO_PRECISION` decides); (5) the per-image licence, Flickr URL and author of the two
  bundled COCO photos are in their notice. **Finding for the owner:** id 1584 is CC BY-NC-ND 2.0 and id 11051 CC BY-ND 2.0, not
  the permissive terms the old notice implied; the files ship unchanged but the NonCommercial term is a restriction on
  every use of the first, so a replacement photo with a public-domain or CC BY licence is the clean fix (it moves the
  converters' numerical check inputs). **Owed and deferred:** the `scripts/bench` Triton readers (`triton_snapshot`,
  `TritonModels`, `parse_triton_stats`, the Triton-HTTP probes of `suite_probes`, `ingest_sweep_probes`, `run_baseline`,
  `gpu_decode_bench`) and the whole N0 comparison bed (stand-in TensorRT plans, `compose.n0.yml`, `frame_engine_bed.sh`,
  `test_n0_bed`), which has no model server left and whose plan builder is now gone; **P7.5 deletion items** (DeepStream
  stays until the video gate passes): `export/video_models.py`, `fused_onnx.py`, `video_quantize.py`, `scrfd_end2end.py`,
  `make export-video-models`, ModelOpt, `polygraphy`, `nvidia-cudnn-cu13` and the `LD_LIBRARY_PATH` of the export stage.
  Live rows pending the wave: an upload and an export through `model-export-worker` against a real engine, the DB tests of
  the handler and routes rewritten in the previous commit.

- **Rust teardown (lane v8-rust-teardown, CPU tiers; closes owed item (a) of Triton-final):** built: (1) every model runs in
  process: `Routed`, `Held`, `Holds` and the server branch of the engine's calls are deleted, the `Gpu` calls `InProcess`
  directly and always hands a launch job's inputs off by event; `OP_FRAME_ENGINE_NATIVE_FAMILIES` is gone (every family serves,
  an unknown architecture is still `NotNative`; small cards choose what loads with `OP_MODEL_PRELOAD`, as before); readiness is
  the context; `self-check` loads the plans' models through the repository; (2) `gpu_frame`'s `model_server.rs`,
  `model_server/`, its build-time gRPC client, `region.rs` and `slab.rs` are deleted: the IPC export and registration go, and
  what stays (one `cuMemAlloc`, first fit, the bounded wait, the gate release) is the input arena
  (`gpu_frame::input_arena::{InputArena, InputSlot}`, `input_arena/free_list.rs`) that `prep.cu` writes into and the sessions
  copy from (`run_from_device`), decided with the coordinator (option B; slots from the frame pool are later speed work);
  `photo/fake.rs` keeps the same free list; `op-fe-loadgen` loses its `z` and `regions` commands (Triton only), and the
  `op_frame_engine_region_registrations` series is deleted; (3) settings: `OP_FRAME_ENGINE_TRITON_{URL,CHANNELS,DEVICE_ID}`,
  `_TRANSPORT`, `_INSTANCE` and `_NATIVE_FAMILIES` are removed and `_REGION_MIB` / `_TRITON_TIMEOUT_SECONDS` are renamed
  `_INPUT_MIB` / `_CALL_TIMEOUT_SECONDS` in every home (the three retired lists, `migrate_retired_env` renames with the value
  and strips the rest, compose, Helm, env.template, the installer profiles and GPU plan, the docs); the engine now refuses
  any retired name at start (`settings::refuse_retired`, read from `contracts/json/retired_env.json`, blank is unset);
  (4) the N0 bed, its hold and fault scripts, their tests and the comparison page are deleted; (5) `_OWED` of
  `tests/test_no_triton.py` is deleted, the guard is unchanged. Commits `22bb79097d`, `3729dab6aa`, `4621745d3f` (the video
  card side alone), `d11634b101`, `4f11ad2fd6`; deleted tests in `tests/parity/ledger/rust-teardown.tsv`.
  **Contract names that still say Triton (left, owner's call for a later contract rename):** `triton_name` (curation and core
  OpenAPI, `job_kinds.json`), `kind: 'triton'`, `services.triton` of `/health`, the `triton_model_name` column
  (`src/db/models/training.py`, `embedding_spaces`), and the metric `op_frame_engine_triton_call_errors` (field
  `Metrics::triton_errors`).
  **Owed:** `scripts/bench/frame_engine_stand_ins.py`, `frame_engine_capture_model.py` (Triton stand-in models, with their test)
  and the stand-in, `compare-inputs` and crop-count paths of `gpu_prep_parity.py`, which only served the bed and the `z` mode.
  **Pending wave run (GPU 0):** a card start with the input arena and no region export (`GpuPipeline::start`,
  `gpu_native::open` with every family; `CUDA_VISIBLE_DEVICES=0 target/release/op-frame-engine --pipeline gpu self-check
  --photo <coco.jpg>` with `OP_FRAME_ENGINE_MODEL_DIR` set); the event hand-off now always taken by `launch_on_thread`
  (round-2 crops, warps) and `Gpu::infer`/`infer_host` through `InProcess` only; the video card side without the body copy
  (`cargo test -p frame_engine --features gpu-tests --test video_analyse_device --test video_gate_device`); the `gpu_frame`
  self-test's arena check (`CUDA_VISIBLE_DEVICES=0 cargo run -p gpu_frame --example gpu_frame_selftest -- --jpeg <a.jpg>`).

### P5.3 Python callers
- **Files** (per the L0 table): `src/clients/model_residency.py`, `src/services/models/{triton_control,
  model_readiness,model_wait,model_unload_guard,idle_unload}.py`, `src/config/footprint.py` (renamed
  keys), `scripts/curation/worker/runner.py`, `scripts/curation/bakeoff/backends/triton_trt.py`,
  `docker/trainer/incumbent_compare.py`, `export/engine_facts.py` (reads
  `op_frame_engine_model_device_bytes`), dashboards and `monitoring/prometheus.yml`, bench readers;
  `docker/test/fake_triton.py` deleted (the engine stub serves).
- **Tests:** the offline suite targets L0 names; red first where behaviour changes.
- **Result (lane v8-p53-callers, CPU tiers):** built: (1) the resolver `src/clients/model_server.py` (a model goes to the
  engine when its `model.json` architecture is in a family of `OP_FRAME_ENGINE_NATIVE_FAMILIES`, else Triton; nothing is
  read while no family is named; a 30 s family cache) and `src/config/model_repo.py`; (2) the engine repository client
  `src/clients/engine_control.py` (index, load, unload, ready, config, statistics over `tritonclient.grpc.aio`, every call
  with a `client_timeout`, failing closed as `EngineControlError`); (3) residency and control dispatch
  (`model_residency`, `TritonControlService`; readiness, the job wait, idle unload and the unload guard follow); (4) text-tower
  routing (`sync_triton.routed_url`, `PEEncoder`, `EmbeddingService`, the engine's channel options in
  `TritonClientManager`); (5) measurement and dashboards (`export/engine_facts.model_device_mib` reads
  `op_frame_engine_model_device_bytes`; the ingest profile report, `run_baseline` and three Grafana dashboards read the
  engine's `op_frame_engine_model_*`); (6) other callers (region worker readiness, bake-off backend refuses a detector Triton
  does not serve and bounds its calls, the incumbent compare says why it skips). Tests: the new
  `tests/clients/` suite runs against a real gRPC test engine (`tests/clients/_engine_server.py`), plus
  `tests/export/test_engine_device_memory.py` and `test_triton_backend_readiness.py`; offline suite on the final tree
  40282 passed, 234 skipped, 17 failed, of which 2 were this lane's (the region-worker readiness stub lacked
  `client_timeout`; `engine_control` pulled `tritonclient` into the Celery app import) and are fixed; the other 15 are
  not in this lane's files (engine/ docs env checks, `export/weights` pins and sample names, release bundle, UK spelling,
  a layering plant, a Dockerfile digest) and go to the wave.
  **Owed and deferred:** the `OP_TRITON_*` key rename is owned by P5.2 (coordinator ruling); the model-repo dir resolver
  duplicates in `services/training/triton_repo.py` and `utils/class_names.py` retire with `OP_TRITON_MODEL_REPO` in P5.2;
  the engine's empty `state` for a never-loaded model is normalised in Python, and the engine should emit UNAVAILABLE
  "unloaded" itself (finding for the engine); not routed: the training promote path (`triton_promote.py`,
  `triton_http.py`), the `/models` status route (`nv_inference_*` metrics) and detector tensor calls (the engine serves
  tensor `ModelInfer` for the text towers only). `docker/test/fake_triton.py` stays: the engine stub now serves the repository calls (index, load, unload, ready, config; `OP_FRAME_ENGINE_MODEL_DIR`), but its tensor `ModelInfer` is the text towers only and the promote success path (`triton_promote.py`, `triton_http.py`) still speaks Triton's HTTP, so the live harness still needs a model server for the detector, face and OCR tensor calls and the promote load and warm-up; the deletion belongs with the detector tensor routing (the stub serving those models) and the promote re-route, and the harness rows (`tests/live`, `tests/compose/test_fake_triton_*`, `tests/test_triton_keepalive.py`) are pending wave run.
  Live checks owed to the wave: load, unload, ready and statistics against a real engine, text-tower queries, `/ready`
  with `OP_FRAME_ENGINE_NATIVE_FAMILIES` set.
- **Result (lane v8-py-cutover, CPU tiers; what P5.3 left as "not routed", now routed):**
  (1) the config home of the engine's address (`src.config.frame_engine.frame_engine_url`, so the trainer image and the
  bake-off reach the resolver without `src.core`); (2) the `/models` status route (`src/services/models/server_status.py`):
  each model's index row and counters come from the server that holds it, the engine's `RepositoryIndex` and one
  all-models `ModelStatistics` call for a native family (counters `inference_count`, `execution_count`,
  `compute_infer`; the engine counts no failed inferences, so `inference_failed` is 0), Triton's index and `nv_inference_*`
  otherwise; same response schema, no contract change; (3) detector tensor calls: the bake-off backend (and the cluster
  sample's PE embed) and the trainer's incumbent comparison use the resolver and the engine's tensor `ModelInfer`,
  `ModelMetadata` and `ModelReady`; the P5.3 refuse and skip paths are gone; the backend decodes the fused `[300, 6]`
  rows with the shared `decode_output` (it decoded a raw head before); the trainer image copies
  `src/clients/model_server.py`; (4) the training promote path: with `yolo` native the promote converts the run's
  `best.pt` (export image, `weights.yolo convert`, verified) instead of building a plan, places `model.json` and
  `model.safetensors`, and the engine loads, warms and serves it; unload, the periodic reload and the family cache follow
  the model's server; a refusal of the model is a 502 with a rollback, an unreachable engine is the soft not-loaded
  result. Tests: `tests/clients/test_{models_status_servers,detector_tensor_on_engine,incumbent_compare_on_engine,
  promote_on_engine}.py` against the real gRPC test engine (`tests/clients/_engine_server.py`, now serving the
  detector, face and PE image tensor models, all-models statistics, `ModelMetadata` and the not-ready refusal; the
  contract's `tensor_models` of lane v8-tensor-all wins for any name it lists), plus export-worker and trainer-image tests.
  **Owed:** `docker/test/fake_triton.py` stays (the engine stub binary must serve the detector, face and OCR tensor
  models first: lane v8-tensor-all; then repoint `docker/test/compose.yml`, `tests/test_triton_keepalive.py` and
  `tests/compose/test_fake_triton_*`, and delete it last); the trainer compose service needs `OP_FRAME_ENGINE_URL` and
  `OP_FRAME_ENGINE_NATIVE_FAMILIES` (lane v8-p52-switch owns compose); the converter's verification fetches two public
  COCO photos once (network, cached under the temp dir), so an offline export worker fails a native promote closed;
  a live native promote with a real trained run, the real engine's tensor warm-up and the status page against a real
  engine are pending wave run.

### P5.4 Docs and licence (Haiku mechanical, Sonnet for architecture)
- `CLAUDE.md`, `docs/ARCHITECTURE.md`, `INSTALLATION.md`, `docs/PERFORMANCE.md` (numbers from WG),
  docs-site engine, sizing and model pages, `ATTRIBUTION.md` (cudakit, cuda-oxide outputs, yolo.cu MIT,
  speakrs, sam3rs, sibling-derived files), `CHANGELOG.md`; the AGPL section 7 permission text for NVIDIA's
  CUDA libraries (owner answer of 6 Dec), shown to the owner before any push. Docs checker green.

## Phase 6: speed after parity (only on WG evidence)

- **P6.F `<family>` optimisation lane** (on a lost speed rule): fusion, conv path per layer (our implicit
  GEMM, depthwise, 1x1 as cuBLASLt, cuDNN arm), CUDA graphs, layout; one rerun at the next wave/hold.
- **P6.T `gpu_trt`** (only if a family still loses): C shim of about 15 functions over TensorRT
  (runtime, deserialize, IO names, `getDeviceMemorySizeV2`, context with `kUSER_MANAGED`,
  `setDeviceMemoryV2`, `setTensorAddress`, `setInputShape`, `enqueueV3`, error recorder, version), loaded
  with `libloading`; enqueue memory from the arena; a plan whose TensorRT version or sha256 differs is
  refused. Measure TensorRT for RTX first. Docs: TensorRT C++ API, "How TensorRT works" (thread safety,
  `kUSER_MANAGED`).
- **P6.C GPU crop JPEGs** (after question 12): crops resized and encoded with the rendition kernels and
  nvJPEG; drop the `to_vec` and the host copy (F9).
- **P6.D device-side decode** (F4): SCRFD anchor decode and an OCR-det threshold on the device so only
  boxes cross; needs a new rung-1 golden pass.
- **P6.I ICC on the GPU** (after question 13): 33^3 CLUT, tetrahedral interpolation, colour-difference bar.

## Phase 7: video

### P7.0 V0 spike (scratch, Sonnet high)
- NVDEC through `libnvcuvid` (`libloading`) on `video_set_v`'s codecs into device NV12; demux coverage
  with `mp4-atom`; VRAM per slot; whether `libnvcuvid` comes from the driver mount. Read the Gst-nvtracker
  page and the DeepStream licence clause on reverse engineering; record both in 02_sources §E.
  Docs: NVIDIA Video Codec SDK "NVDEC Video Decoder API Programming Guide"; the SDK header licence.
- **Result (lane v8-p7-video, 9 Dec):** NVDEC decodes H.264, HEVC (also 10-bit, as P016) and AV1 through the driver's
  `libnvcuvid.so.1` opened with `libloading`, into device NV12 on GPU 2: 392 to 1,303 decoded frames per second on a
  loaded host, 33 MiB per 1080p H.264 slot; `mp4-atom` demuxes 462 of the 468 MP4 and MOV files of set V (the six refusals
  are ProRes, a missing, a truncated and a damaged `moov`, and two bad sample tables). `libnvcuvid` comes from the
  driver mount. The Video Codec SDK headers are MIT, so layouts were written from them; the DeepStream licences forbid
  reverse engineering (container 4.b, SDK 2.1), so `gpu_track` stays documentation-only. All numbers, with the
  Gst-nvtracker reading, are in 02_sources section E. The spike is kept as the crate's device tests.

### P7.1 Tracker capture (C++)
- A capture option in `engine/video_engine/src/cli/batch_main.cpp` writing per frame the detections that
  enter the tracker and its targets (id, box, state, terminated list) as JSONL under
  `artifacts_local/native_runtime/tracker_capture/` (private by the DeepStream licence); C++ test.
- **Result (lane v8-p7-video, 9 Dec, `f344d5407b`):** `video_engine_batch --capture-tracker FILE`: the
  `--record-meta` line plus `detections` (read at the nvtracker sink pad), `shadow`, `terminated_info` (the tracker's
  two lists, with state and age) and each object's `tracker_conf`; the pipeline refuses a capture whose tracker config
  lacks `outputTerminatedTracks` and `outputShadowTracks`. ctest 127 of 127 in the video-engine build image. One capture
  of 12 clips (6,358 frames, 228 targets) is in `artifacts_local/native_runtime/tracker_capture/` (`capture.jsonl`,
  `frames.jsonl`, `events.jsonl`, `list.tsv`, `run_capture.sh`) for P7.3's and P7.4's replay tests.

### P7.2 `gpu_video` and the engine's video service
- **Files:** `engine/crates/gpu_video/{src/{lib,ffi,session,demux}.rs}`;
  `engine/crates/frame_engine/src/video/{slots,sampling,stills,service}.rs` serving `op.video_engine.v1` (proto
  unchanged); compose service points at the engine image.
- **Tests (red):** slot admission, seek-resume, refusal codes, rotation, all with a stub decoder.
- **Result (lane v8-p7-video, 9 Dec, CPU tiers plus the spike's card runs on GPU 2):** `engine/crates/gpu_video` (`annexb`,
  `demux`, `ffi`, `session`, `error`): MP4 and MOV sample tables with key-frame seeks, the NAL forms the parser takes, NVDEC
  through `libnvcuvid` (parser and decoder as owning types, frames mapped as device NV12, P016 for 10-bit, the codec's crop and
  coded size reported), `PacketSource` and `Decoder` as traits. `engine/crates/frame_engine/src/video/` serves `op.video_engine.v1`
  from the unchanged proto (`build.rs` compiles `engine/video_engine/proto`): `slots` (the admission rules of the C++ engine, as
  guards that release on drop), `sampling` (still schedule, container fit and rotation, track book on `gpu_track`'s expiry net,
  windows; the C++ `core/` tests ported on the same fixtures, copied to `tests/fixtures/video/`), `stills` (quality 95, the 8 MiB
  skip rule), `service` (request checks, refusal mapping, per-video run on a blocking thread, bounded event queue, drain with
  the time to resume at, a TCP round trip test), `device` (the MP4 source and the NVDEC decoder factory). Tests: gpu_video 24
  (annexb 7 seen red on a stub; demux 16 and set V coverage, seek and discontinuity red under mutation), frame_engine video 54
  (slots 10, sampling 21, service 18, stills 3, device 2; six red under a mutation of the solo hold, the slot test, the window length,
  the rotation and the cancel check); fmt, clippy `-D warnings`, doc and the layering checks clean. NVDEC device legs
  (`tests/nvdec_device.rs`, feature `gpu-tests`) ran on GPU 2 for the spike: pending wave run on the merged tree.
  **Owed, in order:** (1) the real `Analyser` (planes to RGB with crop and rotate kernels on the NV12 or P016 frame, the resident
  `yolors` and `faces_rs` sessions, `gpu_track` on the boxes, nvJPEG still encode through `gpu_frame`) and the server wiring
  (settings, listener, `Facts` from the model repository; `main.rs` and compose belong to the switch lane, P7.5); (2) WebM and
  Matroska (and fragmented MP4) demux: refused with `video_codec` meanwhile, which the prepared copy cures; (3) the video gate's
  rows. Names of the service's counters: `WindowCounters.decoder` is now `nvdec` (it was `nvv4l2decoder`), `host_frame_bytes` is 0 by
  construction; the Python worker reads neither.
- **Result addendum (lane v8-p72b-analyser, 9 Dec, CPU tiers plus short device runs on GPU 2, an RTX A6000; branch
  `lane/v8-p72b-analyser`):** owed items (1) and (2) are done; (3) is the switch lane's.
  - *Demux:* `gpu_video` reads WebM and Matroska (`matroska` on `matroska-demuxer` 0.8.1: VP8, VP9, H.264 and HEVC, key-frame
    seeks, the codec's parameter sets from `avcC` and `hvcC`) and fragmented MP4 (`fragments` on `mp4-atom` 0.17.1: `moof`, `traf`,
    `tfhd`, `tfdt`, `trun` with the `trex` and `tfhd` defaults, B-frame composition offsets). `demux::open` picks the reader by the
    file's first bytes. Fixtures in `tests/fixtures` (a few kilobytes each) decode on the card (`nvdec_device`, the five new
    containers). Tests: gpu_video 26 unit, demux 18, fragments 3, matroska 8; of nine mutations of the new code (seek, base offset,
    defaults, rotation, matrix, range and others) eight turned a test red, the ninth removed dead code, which was then deleted.
  - *Colour and 10-bit:* `DecodedFrame.colour` (`ColourSpec`: matrix from the stream's matrix coefficients, else BT.709 from 720
    rows up and BT.601 below, and the range flag). `kernels/video.cu` (a new file: `planes_to_rgb.cu` and `orient.cu` read the photo
    path's layouts, not a pitched NV12 with a coded size larger than the crop) turns NV12 or P016 into the shown RGB frame with the
    crop, the clockwise turn (as `nvvideoconvert` flip-method 3) and bilinear chroma; P016 is scaled by 1/256 onto the 8-bit
    scale, so both share the coefficients. HDR (PQ, HLG) streams are converted with their own matrix and no tone mapping, as the
    C++ engine did. The cubins (8 architectures) and their hashes are committed, built by the pinned builder image. Tests:
    `convert` 12 on the CPU against a host reference of the same arithmetic; device leg (4 tests): the card's output equals the
    host reference, maximum difference 0, for NV12, P016, rotated and cropped frames.
  - *Analyser:* `video/analyser.rs` (`VideoAnalyser` over a `Pixels` seam; 16 tests with a stub and, for the visual tracker, the
    CPU backend), `card.rs` (the card side over the photo engine's context, pool, input region, resample kernels, nvJPEG and
    `ModelCalls`, so a video frame meets the resident models the way a photo does), `models.rs` (the detectors' manifests from the
    repository), `settings.rs` (`OP_VIDEO_ENGINE_PORT`, `OP_VIDEO_MEDIA_ROOTS`, `OP_VIDEO_OBJECT_MODEL`, `OP_VIDEO_FACE_MODEL`),
    `wiring.rs` (`spawn`, called from `main` when the port is set; `Facts` read from the repository each time; the drain at
    SIGTERM). The detector runs every second frame (thresholds 0.25 and 0.5 as the C++ engine), the tracker is `gpu_track` with
    `tracker_nvdcf_perf.yml` read in place, detections no target takes are reported as boxes with no track, stills are nvJPEG.
    frame_engine video tests: 92 (was 54); `models` 4, `settings` 6, `convert` 12, `analyser` 16.
  - *Visual tracker on the card:* `gpu_track::dcf::device::GpuBackend` (feature `device`; `gpu_track` is now a crate that may name
    `cudakit`, one line in `check_layering.py`, and keeps `forbid(unsafe_code)` without the feature). It runs the six `track`
    kernels over the shown RGB frame lent by the card side (`FrameView::from_device` is `unsafe`, with the contract and a SAFETY
    comment at the one call). With the shipped configuration (`visualTrackerType: 2`) every frame is converted, because each
    target is localized in each frame; detector frames and skipped frames go through `step_with` and `step_predict_only_with`.
    Device parity (`tests/device.rs`, 2 tests): response maps, peaks and displacements of the device and the host backend agree to
    1e-6 over four learn and localize steps on three moving textured targets.
  - *Device figures of the `track` kernels* (`gpu_nn` `tests/gpu/track.rs`, `OP_NUMERICS_MEASURE=1`, sm_86): features relative L2
    7.2e-7, max_abs 1.5e-6 (over the emulated limit 1.1e-6); train A 4.2e-7 and 6.1e-5, lambda 6.2e-7; weights 2.6e-7 and 2.6e-8;
    respond 4.7e-6 and 2.7e-6 (nine times the emulated relative L2: someone should look at the kernel's division and contraction);
    peak 6.6e-7 and 1.4e-6 on the chained response. `tolerances.toml` now holds twice the larger of the emulated and device figure
    in each row, with the reason. The fft row has no stage of its own in the leg and stays "device figure pending".
  - *Pipeline on the card* (debug build, one video at a time, four clips 810x1080 to 1620x1080, HEVC and H.264, one rotated 90,
    first 400 packets each): 11 to 12 frames/s with the visual tracker on or off (decode, conversion, the detectors on every second
    frame, stills; not a gate figure, no release build was timed). The rotated and the HDR clip's stills were looked at.
  - *Against the P7.1 capture* (same clips; the capture's detections differ from ours because its detector, its preprocessing and
    its confidence handling are not ours, so the figures are not an agreement test; nothing was tuned to it). Boxes carried in the
    frames both ran, visual tracker on / off (capture): 275 / 132 (150), 859 / 296 (413), 543 / 128 (228), 1329 / 998 (870); boxes
    matched at IoU 0.5 with the same class: 44 / 38, 371 / 225, 170 / 89, 681 / 650. Mean track length in frames, on / off
    (capture): 15.2 / 4.0 (11.5), 162.8 / 41.3 (98.6), 126.0 / 52.0 (54.0), 15.7 / 11.3 (13.4). Id switches (one of our tracks
    spanning several of the capture's ids; a capture track spanning several of ours), on: 16 and 1, 0 and 12, 5 and 7, 142 and 52;
    off: 17 and 1, 1 and 4, 4 and 3, 136 and 45. The visual tracker keeps targets the detector misses, so on all four clips it
    carries more boxes and longer tracks than the capture; the fourth clip (a busy street) switches ids a lot with either setting.
  - *Costs to plan for (P7.5 slots):* with the filter on, every slot holds the shown RGB frame (width x height x 3, 5 MB for
    1620x1080, 25 MB at 4K) and the filter state of 150 targets (about 5 MB with `featureImgSizeLevel: 2`, a 16-sample side).
  - *Deviations and notes:* (a) an early device run used the RTX 3080 Ti because `CUDA_DEVICE_ORDER=PCI_BUS_ID` was not set; it
    was rerun on GPU 2 and nothing reported here comes from it. (b) The commit that adds Matroska says eight record parsers; it
    is seven. (c) `gpu_track` and `frame_engine` both name the tracker file as `video_engine/configs/tracker_nvdcf_perf.yml`
    through `include_str!`; when the C++ engine directory goes at the switch, the file moves with a new home for it. (d) The device
    backend opens its own kernel runtime on card 0 (the in-process runtime's is private to the sessions); both retain the card's
    primary context. (e) No frame is converted twice: the photo path's resample reads the same RGB buffer the filter reads.
  - *Owed:* the device legs ran once each on GPU 2 in this lane and are pending the wave run on the merged tree (`gpu_nn` track leg,
    `gpu_track` device, `gpu_video` `nvdec_device`, `frame_engine` `video_convert_device` and `video_analyse_device`); the video
    gate's rows; compose, the image and the installer's video service (the gated `OP_VIDEO_ENGINE_PORT` call in `main.rs` is the
    one place P7.5 replaces); a release-build timing of the pipeline.

- **Result addendum: Video perf (lane v8-video-perf, 9 Dec, GPU 2, release builds; branch `lane/v8-video-perf`):** figures and the
  per-row table in 02_sources section E, "Video perf"; DeepStream comparisons in `artifacts_local/native_runtime/video_gate/RESULTS.md`.
  - *Profile:* nsys with CUDA, OS runtime and graph-node traces at 1 and 6 slots. The analysers did not serialize on a lock, a host
    wait or one stream: the card was busy, 90 percent of it in SCRFD's eager scalar FP32 convolutions (moved to lane v8-faces-fp16, merged).
    With FP16 faces the card is 89 percent busy, 43 percent of it the `track` kernels (lane v8-track-speed). Calls already batch across
    slots through the model's dynamic batcher, so no new batcher was written.
  - *Fixes:* `gpu_video` maps each picture on the decoder's own stream and finishes it before the sink reads (948241ec11; the race made
    the gate's FP16 detection drop); one NVDEC output surface (0a6ed39b48); still encoders shared, at most two (482aefb09e, 5123929286);
    the video object detector resamples with `INTER_LINEAR` (009e896298); the device rig compiles again on int/v080 and sizes its pool and
    input arena from `OP_GATE_SLOTS` (455c3b5afd); harness legs `detect_at_judged_frames` and `vram_per_slot_parts`, filter overrides
    (d539c0018c).
  - *Rows:* native figures only here (the comparisons are private): 2 coverage unchanged by the race fix and by FP16 faces; 4b 69 MiB
    per slot (was 95); 4a untimed 250 frames per second at 6 slots (was 32), timed once after v8-track-speed.
  - *Tests:* gpu_video device `a_mapped_frame_is_complete_for_a_reader_on_its_own_stream` (red 40 of 60, then 0); frame_engine
    `video::card::tests` (5, two red under a mutation of the limit, one under dropping a value after a failed use) and
    `both_detectors_see_the_frame_resampled_as_they_were_trained` (red, then green).
  - *For the coordinator:* the photo path's detector canvas (`branches::detect::canvas`) is antialiased, not the resize the detector was
    trained with; antialias and `INTER_LINEAR` tie on COCO val, so it was left as it is.
  - *Owed:* row 4a timed in one quiet window after v8-track-speed (the private harness in `artifacts_local/native_runtime/video_gate/perf_harness/`); the device legs on
    the wave's merged tree; row 1 is unchanged (the bar compares against another tracker's own output).

### P7.3 `gpu_track` core and NvSORT-equivalent
- **Files:** `engine/crates/gpu_track/src/{kalman,assoc,lifecycle,config,sort}.rs`; config keys read from
  `tracker_nvdcf_perf.yml` (`maxShadowTrackingAge`, `minTrackerConfidence`, `probationAge`, ...); the
  expiry rule of `engine/video_engine/src/core/track_state.cpp` ported.
- **Library:** trackforge (MIT) or ultralytics/inference trackers (AGPL) as the starting core; the
  Gst-nvtracker page; SORT and DeepSORT papers.
- **Tests (red):** replay tests in the pattern of `engine/video_engine/tests/core_replay.hpp`, ported.

### P7.4 NvDCF-equivalent
- **Files:** `engine/crates/gpu_track/src/dcf/`, its kernels in area `track` (feature extraction, FFT
  correlation; cuFFT through cudakit only if measured faster).
- **Tests:** kernel references; replay on captured fixtures (GPU owed). Opus if it fails twice.
- **Result (CPU tiers, lane v8-p74-nvdcf):** the visual tracker is built and judged on the host. `gpu_track::dcf` (params from
  the `VisualTracker` keys and `searchRegionPaddingScale`, `Dcf` over a `VisualBackend`, `CpuBackend` on the f32 emulation) plugs
  into the tracker through `visual::Visual` (`SortTracker::step_with`, `step_predict_only_with`): a missed target stays active
  while the response peak is at least `minTrackerConfidence` (the P7.3 open point "goes inactive at once" is closed for a
  tracker with a visual tracker; `step` without one is unchanged), the response map looked up at a detection is the visual
  similarity of the pair (`matchingScoreWeight4VisualSimilarity`, `minMatchingScore4VisualSimilarity`), the localization is a
  second Kalman measurement (`measurementNoiseVar4Tracker`), and a filter learns on matched or confidently tracked targets only.
  Area `track` (`engine/kernels/op-nn-kernels/src/track/`, `track_{features,fft_lines,train,respond,weights,peak}_f32`, no
  libdevice call) is `built` for sm_75 with cubins for sm_75/80/86/89/90/120; `ptxas -v`: no spills, 38 to 72 registers;
  `check --rebuild` is byte-identical. The FFT is our own radix-2, one thread per row or column; cuFFT through cudakit was not
  used (cudakit 0.3.0's `libraries` feature enables cuBLAS, cuBLASLt and cuDNN, not cuFFT, and adding FFI was ruled out).
  The feature side is the nearest power of two to the documented 12 to 36 (16 for levels 1 and 2, 32 for 3 to 5). Tests, red
  first: kernel numerics and planted defects (`gpu_nn/tests/numerics_track.rs`), ABI table, config keys, the filter on
  translated synthetic patches (`gpu_track/tests/dcf.rs`), the tracker against a scripted visual tracker
  (`tests/visual_seam.rs`), and replay of `crossing.jsonl` and `interval.jsonl` with frames drawn from the records' ground truth
  (`tests/replay.rs`: no id switch, the dropout bridged, ends on the expected frames). **Owed, pending wave run:** the device leg
  (`gpu_nn/tests/gpu/track.rs`, `--features kernels`, `CUDAKIT_REQUIRE_GPU=1`; the tolerance rows are provisional until it
  adds the device's figure); a device `VisualBackend` over `gpu_nn::kernels::track` (it needs the video engine's device-frame
  hand-off, P7.2, and an RGB conversion of the decoded NV12 frame); replay on real DeepStream captures (lane v8-p7-video) with
  the black-box comparison of plan section 9.3, including the colour-name table, confidence definition and learning policy
  listed in the `dcf` module documentation; a measured comparison of the line FFT with a shared-memory block FFT.
  **Since (lane v8-p72b-analyser, see the P7.2 addendum):** the device leg ran on GPU 2 and the `track_*` rows hold the device
  figures; the device `VisualBackend` is `gpu_track::dcf::device`; the first replay on the P7.1 capture clips is reported there.
  The colour-name table, the confidence and the learning policy were not touched by it.

  **Track speed (lane v8-track-speed, 9 Dec):** the Nsight profile of the video service put the visual-tracker kernels at 3.8 s,
  43 % of the card's busy time (`track_weights_f32` alone 29 %). Each kernel timed alone on the A6000 (GPU 0), median of 50
  samples of 8 launches, the shipped configuration (ten colour channels, side 16) at 4 / 16 / 64 targets, and the widest shape
  (28 channels, side 32, 16 targets); before then after, microseconds:

  | kernel | 4 / 16 / 64 targets, before | after | 28 ch, side 32, before | after |
  |---|---|---|---|---|
  | `track_weights_f32` | 663 / 816 / 1,023 | 12 / 13 / 13 | 10,644 | 26 |
  | `track_train_f32` | 141 / 251 / 375 | 12 / 12 / 13 | 1,489 | 26 |
  | `track_fft_lines_f32` (both passes) now `track_fft2_f32` (one launch) | 70 / 70 / 71 | 6 / 7 / 14 | 244 | 52 |
  | `track_peak_f32` | 26 / 29 / 34 | 3.5 / 3.5 / 6 | 106 | 4 to 10 |
  | `track_features_f32`, `track_respond_f32` | 22, 12 | unchanged | 32, 22 | unchanged |

  One `learn` plus one `localize` of 16 targets (side 16) therefore needs about 1.36 ms of kernel time before and 0.11 ms after
  (12x). `weights` and `train` are a block per target (and channel) with warp and block sums; the FFT is a shared-memory block
  per image running both passes; the arg-max is a block per target. The host emulation follows the new sum order; no
  tolerance row was widened (the device figures of `train` and `weights` fell, and `track_fft2_f32` now has a device leg of its
  own, relative L2 1.0e-7 against a row of 2.2e-7). The device backend (`gpu_track::dcf::device`) holds a pool of per-call
  buffers sized for `maxTargetsPerStream` and allocates nothing per call: 70 to 80 us of host time per `learn` plus `localize`
  became 27 us (the `cuEventDestroy` flood of the profile). cudarc's `disable_event_tracking` was measured (enqueue of seven
  launches 70 us with tracking, 34 us without) and not adopted: it is a context-wide switch (cudakit-cudarc 0.19.10, `unsafe`,
  "it is up to the user to ensure proper synchronization between multiple streams"), and the video engine shares the context.
  Tests, red first: the 2^24-then-ones hand values of `train`'s lambda and `weights`' reliability (host red on the sequential
  order, device red on the old cubins); the device legs of the transform (both sides, inverse of the forward) and of the peak
  (planted ties, last sample, a late warp, an all-equal map) guard the rewrites. **Owed, pending wave run:** the end-to-end
  video run (`video_analyse_device`) with the Nsight profile again, which lane v8-video-perf owns; the sm_80 and sm_120 cards;
  `features` (22 us, a thread per target pixel summing up to 64 bilinear samples) is the largest kernel left and was not changed.

### P7.5 Video switch
- After the video gate: delete `engine/video_engine/`, `docker/video-engine/`, DeepStream notes in
  `ATTRIBUTION.md`, `OP_VIDEO_DETECTOR_PRECISION` if unused; keep `docs/research/video_engine.md` as a dated
  record; compose and installer; guard test.

### L-v Video demux and decode robustness (plan 05 section 6.3; lane v8-video-robust)
- **Result (lane v8-video-robust, CPU tiers):** e2e 1, 3, 6, 7, 8, 9, 13, 20, 25 and 26 of plan 05 section 6.5, one
  commit per concern, each test seen failing on the old code (the compile-only reds are named in the commit).
  - **Clock (e2e 1, 26).** A track sits where its edit list puts it (leading empty edits are a dwell, the first non-empty
    edit's `media_time` the media shown first, no edit list the earliest `dts + ctts`), and the start is the earliest first
    shown sample over the video and audio tracks, FFmpeg's `start_time`. `StreamInfo.start_s` reports it. Per the
    coordinator the clock follows the container, not v0.7.0's DeepStream clock; a video-only clip still starts at 0.
    Matroska: the earliest block timestamp of the video and audio tracks within one second of the earliest (the first
    cluster's blocks; the crate does not expose cluster boundaries). `scripts/research/video/clock_parity.py` with the
    ignored test `clock_dump`: 463 of 463 set V clips agree with ffprobe on start and first frame within 1 ms.
    The three FFmpeg clips of v0.7.0's clock tests are fixtures of the crate.
  - **Robustness.** `stsz` count bounded before the table is built (e2e 7; the old code aborted the process on a 16 GiB
    allocation); a panic in a decoder callback is a Sink fault, a parser failure no callback explains stays a driver
    fault, `run_video` runs under `catch_unwind` and ends with `INTERNAL` (e2e 3); a failed or concealed picture
    (`cuvidGetDecodeStatus`) and a damaged or cut-off sample are counted in `decode_errors` and the video goes on, only a
    video that never gave a frame is refused (e2e 8); the decoder key has the surface count and the interlacing (e2e 6);
    an interlaced sequence is made with adaptive deinterlacing (e2e 9); Matroska header stripping is undone and every
    other content encoding is refused by name (e2e 13); a Matroska seek goes through the Cues in doubling windows (e2e 20).
  - **Owed, pending wave run (one card, `--features gpu-tests`):** `nvdec_device`: `frames_come_out_in_presentation_
    order_one_for_every_sample` (e2e 25, B-pyramid H.264, two-B H.264, VFR with B frames, x265), `a_mid_stream_sequence_
    change_of_the_same_size_decodes` (e2e 6), `an_interlaced_clip_decodes_to_one_deinterlaced_frame_each` (e2e 9; prints a
    comb ratio, no threshold yet); the `DecodeStatus` size (192) and the `cuvidGetDecodeStatus` verdicts on a damaged
    clip; `clock_parity.py` on the 91 RV6 clips (`OP_VIDEO_CLOCK_LIST`).
  - **Not done / deviations.** (a) e2e 24's two allocations per packet stay (no behaviour change; the packet reads still
    copy once into the Annex B buffer). (b) `cuvidReconfigureDecoder` is not used: a new decoder is made when the
    surface count or interlacing changes. (c) The demuxer still maps a failed `read_exact_at` (EIO) to `SampleTable`, which
    the service treats as a cut-off file after a first frame; telling EIO from a short file needs the path in the
    demuxer. (d) A stream whose every picture reports `Error` ends with no frame and gets the no-frame refusal
    (`video_codec` or `video_unreadable`), not `video_corrupt`: the status is counted, not raised as an error. (e) What
    v0.7.0's `nvv4l2decoder` gave on the interlaced fixture was not checked.

## Phase 8: SAM 3 in the engine

### P8.1 (only under plan §6.9's start conditions)
- A `frame_engine` branch converting the device frame to HWC RGB on the GPU and calling sam3rs from a
  device buffer on the engine's stream; `engine/crates/op_segment` reused unchanged; VRAM from the engine's ledger
  (sam3rs's never-returning pool capped or taken from the arena). Delete `op-segmenter` and its image after
  Gate 2's bars pass inside the engine.

## Phase S: the Rust segmenter service

Bars (fixed before timing; loosened only to the measured noise floor B against B32): quality must pass
(mean matched mask IoU at least 0.98 against the Python reference; set F1 at least 0.97 with detections
within 0.02 of the 0.5 cut excluded, both figures reported; score MAE at most 0.02; COCO mask AP within 1.0
of arm B); and at least one of (single-prompt p50 at least 1.5x better than B; 8-target pass at least 1.5x
better than C and not worse than B+; peak VRAM at least 30 % lower than B, NVML, 32-prompt case included);
and operational (sm_86 parity before any timing, cold start not worse, zero CUDA errors, no VRAM growth
beyond the first-run peak). If quality passes but speed and memory fail, `POST /segment/prompts` is served
from the Python service instead (ask the owner).

### S0 Spike (lane prepares; coordinator runs in W0)
- Scratch `.claude/tmp/sam3rs-spike/`. Steps: (1) fetch `sam3.pt` and the official `model.safetensors`,
  `vocab.json`, `merges.txt` at revision `3c879f39826c281e95690f02c7821c4de09afae7` with the token from
  `.env` (never read), compute the three sha256 values ourselves, compare with the mirror and the LFS
  hashes; (2) candidate container `python:3.13-slim-trixie` by digest with `sam3rs[cuda]==0.4.0` and a
  hashed `nvidia-cublas`, non-root; `cargo check` sam3rs with our cudarc features; confirm the published
  crate carries the PTX and `sources.sha256` verifies; (3) sm_86 parity of D32 against B32 first, stop on a
  fail; (4) noise floor B against B32, propose bars; (5) harness for arms A (service, instances 1 and 2),
  B (in process as shipped), B32 (true FP32), B+ (`SEGMENTER_COMPILE=1`, instances 2), C (PyTorch encode
  once, N prompts), D (sam3rs bf16, single and N prompts), D32 (fp32, 50 images, plus a determinism row run
  twice and once in a different prompt order). Data: 500 COCO val2017 images at 1024 long side with present
  plus two absent category prompts; 500 vehicle-part crops; 300 LVIS rare-category images (licence
  recorded); one 32-prompt case. Image and prompt lists and a frozen arm-B reference (at most 5 MB) under
  `docs/benchmarks/sam3rs/`.

### S2 `op_segment` and `op_segmenter`
- **Files:** `engine/crates/op_segment` (library), `engine/crates/op_segmenter` (axum 0.8.9 binary `op-segmenter`),
  `contracts/json/segmenter_wire_cases.json` (drift-checked).
- **Design:** `SegmentModel` owns `sam3rs::Sam3` on one OS thread behind a bounded `crossbeam-channel`
  (full answers 503); `Sam3::load(dir, 0, precision)`, `default-features = false`; contour work on the model
  thread or copied masks on a blocking pool (choice documented, measured at Gate 2). Candidates: `bbox_norm`
  = pixel box over width and height, clamped, corners ordered (do not port `_bbox_to_norm`'s guess); drop
  degenerate boxes; `mask_iou` = mask area over box area (exact); `mask_polygon` = largest external
  contour, epsilon 0.005 x perimeter doubled until at most 256 points, at least 3 (`imageproc::contours::
  find_contours`, `geometry::approximate_polygon_dp`; area IoU against Python at least 0.99); sort by score,
  `min_score`, `max_candidates` capped at 128. Routes: `GET /health` with keys `status`, `reason`, `model`,
  `device`, `loaded`, `instances`, `max_candidates`, `default_min_score` (`loaded`, `reason`, `status`
  exact); `POST /segment` (today's bodies); new `POST /segment/prompts` `{crop_jpeg_b64, prompts:
  [{text_prompt, min_score, max_candidates}], return_masks}` returning `{results: [{prompt, candidates}],
  crop_size, elapsed_ms}`, at most 32 prompts, per-prompt errors in place; `op-segmenter health`
  subcommand. Env: `SEGMENTER_LISTEN_PORT`, `SEGMENTER_LOG_LEVEL`, `SEGMENTER_MODEL_DIR`,
  `SEGMENTER_PRECISION`. Retired (into `src/config/retired_env.py`, refused at start through
  `engine/crates/op_config/src/retired.rs`): `SEGMENTER_INSTANCES`, `SEGMENTER_SHARED_WEIGHTS`,
  `SEGMENTER_COMPILE`, `SEGMENTER_ENABLE_MASKS`, `SEGMENTER_DEVICE`.
- **Library:** sam3rs 0.4.0 README, `docs/parity.md`, docs.rs; axum 0.8; imageproc; thiserror.
- **Tests (red, behind a `Segmenter` trait stub):** queue full 503; unready 503 with reason; `min_score` and
  128 cap; degenerate boxes; clamp; more than 32 prompts refused; retired-env refusal; graceful shutdown;
  polygon and rectangularity goldens generated once from the Python functions.

### S3 Callers use the multi-prompt route
- `src/services/detection/segmenter_http.py` (`segment_prompts_once`); `src/services/curation/
  open_vocab_run.py` (one call per image, replacing the per-target `asyncio.gather`);
  `src/services/curation/reprocess_open_vocab.py` (`estimated_calls` = photos; `make contracts`);
  `OP_OPEN_VOCAB_CALL_SECONDS` and `segmenter_latency` move to per-image-call semantics (base plus
  per-prompt cost); `docker/test/fake_segmenter.py`. The region cascade keeps `/segment`.
- **Tests (red):** the fake records one call per image; dry-run estimate; partial failure.

### S3b The 0.5 floor (only on question 10 yes and no upstream threshold)
- 422 for `min_score < 0.5`; `OPEN_VOCAB_FIELD_RANGES['min_score']` becomes `(0.5, 1.0)`; stored targets
  below 0.5 reported at upgrade and refused at activation; schema help text, docs, `make contracts`.

### S4 Integration tests
- A coordinator script under `scripts/` against the Gate 2 scratch stack (region cascade case, an
  open-vocabulary pass, a GPU parity test against the frozen arm-B reference with the quality bars).

### S5a Image
- `docker/segmenter/Dockerfile` modelled on `docker/frame-engine/Dockerfile`: wheels stage with cuBLAS 13
  from a pinned `nvidia-cublas` (`docker/segmenter/cuda-pins.txt`), `rust:1.100.0-slim-trixie` build,
  `debian:trixie-slim` runtime, all by digest, non-root, `CUDA_CACHE_PATH` and `CUDA_CACHE_MAXSIZE`,
  licence texts (Apache-2.0, SAM License). Measure the unpacked size.

### S5b Switch (after Gate 2)
- Delete the `builder-segmenter` and `segmenter` stages of the root `Dockerfile`, `docker/segmenter/
  {main.py,sam3_backend.py,requirements.txt}`, `tests/curation/segmenter_service/`; standalone budget row;
  compose healthcheck `op-segmenter health`, measured `start_period`, model dir read-only, no `HF_TOKEN`;
  installer fetches the three files against our pinned hashes, shows and records the SAM licence; release
  files, security-scan matrix, Trivy allow-list; docs-site segmenter pages; `env.template`.
- **Retired names (from S2):** S2 already refuses `SEGMENTER_INSTANCES`, `SEGMENTER_SHARED_WEIGHTS`,
  `SEGMENTER_COMPILE`, `SEGMENTER_ENABLE_MASKS` and `SEGMENTER_DEVICE` at start, but the installer still writes
  `SEGMENTER_INSTANCES` into `.env`. S5b stops writing them and, on upgrade, removes them from an existing `.env`
  (test: an upgrade of a 0.7.0 `.env` starts clean). Until S5b merges, no compose stack runs from `int/v080`;
  Gate 2 runs `op-segmenter` on its own.

- **Result (lane v8-p52-switch):** built: `docker-compose.yml` runs the segmenter from `docker/segmenter/Dockerfile`
  (`OP_SEGMENTER_IMAGE`, own context `contracts_json`, own budget row 748000000 against 679,674,356 measured plus about
  10%); the model folder `${OP_MODEL_CACHE_DIR}/sam3` is mounted read-only at `SEGMENTER_MODEL_DIR=/models/sam3`, a volume
  holds `CUDA_CACHE_PATH=/var/cache/op-segmenter/cuda`, the environment is `SEGMENTER_PRECISION`, `SEGMENTER_LISTEN_PORT`,
  `SEGMENTER_LOG_LEVEL` only, no `HF_TOKEN`; the healthcheck is the image's `op-segmenter health`. The installer fetches the
  three SAM 3 files on the host against the pins and hashes in `scripts/lib/segmenter_weights.sh`
  (`OP_SEGMENTER_WEIGHTS_SOURCE` names a folder or https mirror instead of the gated download), shows and records the SAM
  License, and removes `SEGMENTER_INSTANCES`, `SEGMENTER_SHARED_WEIGHTS`, `SEGMENTER_COMPILE`, `SEGMENTER_ENABLE_MASKS` and
  `SEGMENTER_DEVICE` from an upgraded `.env`. Release: `image_keys.sh` row, `contracts_json` build context, the Trivy SBOM scan
  of `docker/segmenter/vendored-c-libraries.cdx.json` beside the image scan.
  **Provisional:** `start_period` is 120 s (cold load of 3.4 GB plus the first kernel JIT); measure it at Gate 2 and set the
  measured value. **Owed:** live install and upgrade runs (pending wave run); the files of `docker/segmenter/` and the
  root `Dockerfile` stages are deleted by lane v8-seg-cutover, merged beside this one.

### S6 Docs
- `docker/segmenter/README.md`, `NOTICE`, `ATTRIBUTION.md` (sam3rs Apache-2.0, weights under the SAM
  License, the hashes, the derivative-work note), `docs/CURATION.md` (floor), numbers into
  `docs/PERFORMANCE.md`, `CHANGELOG.md`.
- **Result (lane v8-seg-cutover, CPU tiers; S3, S4, S5a, the deletions of S5b and the docs of S6):**
  - S3: the open-vocabulary pass makes one `POST /segment/prompts` call per image. `segment_prompts_once` and
    `segment_image_prompts_http` (which fails the whole image when any prompt slot errored) replace
    `segment_image_http`; `open_vocab_run` times one call per image; `segmenter_latency` is a base plus a per-prompt
    cost (planning figures 0.10 s and 0.02 s, **Gate 2 replaces them with measured values**); `estimated_calls` is the
    photo count; the stand-in segmenter serves the route. The region cascade keeps `/segment`.
  - S5a: `docker/segmenter/Dockerfile` (digest-pinned bases, `nvidia-cublas` 13.11.0.59 by hash, non-root, cache
    variables, licence texts). Built locally as `op-local/openprocessor-segmenter:v080-dev`: **679,674,356 bytes**
    unpacked (cuBLAS 564 MB, binary 8.5 MB). CPU run: not_ready with the no-driver reason, `op-segmenter health` exits 1.
  - Deleted: the Python service, its tests, the root Dockerfile's two stages, the drift hook and generator. The frozen
    `contracts/json/segmenter_wire_cases.json` stays under `polygon_goldens.rs`.
  - S4: `scripts/validation/segmenter_gate2.py` (steps `cascade`, `open-vocab`, `parity`) and `segmenter_parity.py`;
    the arm-B reference file format is `load_reference`'s docstring, to be written by the S0 harness.
  - **Owed (Gate 2, needs the GPU and the weights):** load of the three weight files in this image on a card;
    cuBLAS 13.11 against sam3rs (its README tests 13.0.0 to 13.8.2); the three steps of the script; the measured
    `start_period`, base and per-prompt seconds; the image's unpacked size against a budget row (owned by lane
    v8-p52-switch). **Owed to lane v8-p52-switch:** `image_keys.sh`, `build_and_publish.sh` (named context),
    `image_budgets.tsv`, `docker-compose.dev.yml` (`target: segmenter`), compose and installer, security-scan matrix
    plus the `trivy sbom` of `vendored-c-libraries.cdx.json`, docs-site segmenter pages; until then
    `tests/compose/test_image_policy.py[segmenter]` and one `test_images_build_and_overlays.py` case are red.

## Plan 05 lanes

- **Result (lane v8-bench3, plan 05 L-b, CPU tiers):** the three-stack bed is written, not run. `docker/bench/three_stacks/`:
  `config.env` (GPU 0, refs, port blocks 6700/6800/6900, model subset, services, stack B's image digests, empty until
  filled) and `up.sh` (`worktree`, `env`, `secrets`, `check`, `images`, `up [--video]`, `down`, `ps`, `remove`, `--dry-run`;
  always `-p opbench-<x>` under a timeout, the default project refused). `scripts/research/bench3/`: `rules.py` (order A B C C B A
  twice, load above 8 and active throttle void a pass, spread above 10 % voids a stack, a difference counts beyond twice the
  larger spread), `run_hold.py` (plan JSON in; `rows.jsonl` and `hold_summary.json` out; warm-up; void reruns; bus-id guard;
  output only under `artifacts_local/`, default from `git rev-parse --git-common-dir`), `accuracy_equal.py` (`pair`: 98 %
  agreement at IoU 0.9 by class name, mAP within 0.3 point, cosine 0.999, "not equal work"; `d1`: D1's two bars),
  `report.py` (stack B video rows and their comparisons only in `private.json`). `scripts/research/detector_speed/trt_arm.py`
  (graph replay, device input, median of 50, batch 1 to 64; runs in the export image). 75 tests in
  `tests/research_scripts/test_bench3_*.py` and `test_trt_arm.py`, ruff, mypy and the hooks green.
  **Owed to the coordinator's window:** fill `BENCH_DIGEST_B_*`; run `up.sh check <x>` per stack (the service lists are read from
  the compose files, not run); confirm A's compose honours `OP_TRITON_PRELOAD` (it showed no such variable at the tag); write the
  plan JSON for `run_hold.py` (commands per stack, the loadgen and ingest clients); run `trt_arm.py` in each export image.
  Tests of the real `RealHost`, the `up.sh` bring-up and the TensorRT backend need a stack and a GPU: pending wave run.

- **Result (lane v8-bench3-fix, review of the bed: 36 findings, 10 blocking):** every compose call passes absolute `-f`
  files under `env -i`; a bed overlay (`overlay.py`) restricts stack A to the plan's models, publishes the engine gRPC on
  loopback and mounts the datasets read-only; stack C builds its postgres image; `up.sh models` pins one ONNX set and
  records every hash (A and B build from it, C converts it), `digests` fills `BENCH_DIGEST_B_*`, `purge` removes a stack's
  volumes. Throttling is judged by clock-event counter deltas over each pass, the load at its start, and foreign GPU
  processes; privacy is an allowlist recomputed in `report.py`; the accuracy gate is per pair and fails closed;
  statistics are medians with order-statistic intervals and paired block ratios with a bootstrap interval; client
  wrappers (`clients/`), `dump.py`, `gt.py` and `evidence.py` exist; `trt_arm.py` verifies its precision and takes real
  inputs. Tests are pure Python with fakes (no stack, GPU or docker up). **Still the window's:** `up.sh check`, the
  builds, the model installs, the 20-photo compatibility check (section 5.3 of plan 05), and BL-1.

- **Result (lane v8-face-recall, plan 05 L-k; GPU 2, release builds, base `int/v080`; native figures only, the other arm's figures stay
  in `artifacts_local/native_runtime/video_gate/RESULTS.md`):**
  - *Scoring.* The judged moments and the other arm's dumps run two frame times ahead of the container clock (H.264 High with two
    B-frame reorder frames; the judged frame labelled `t` is container frame `t` minus two frame times, checked pixel by pixel against
    an ffmpeg decode). `scripts/research/video/clock_correction.json` (default 2 frames, per-clip override) and
    `trackers_eval.ClockCorrection` re-time the truth; `video_gate judged`, `trackers_eval score` and `face_review` take
    `--clock-correction`. Without it scoring is as registered. Every figure below is on the corrected clock unless marked "as
    scored"; the merge of `int/v080` with the container-clock demuxer moved no frame time (dumps equal to the frame and time).
  - *Attribution (FR0).* As scored, 279 of 1,652 judged faces of 40 px or more were missed; aligned, 188 are: 181 tracker lifecycle
    (the detector found the face on the judged frame, no track reported it: 87 reported only later, 80 never within 12 frames,
    9 with a gap, 5 ended early), 6 detector misses, 1 localization. The misses are spread over every face size and resolution, so
    the input scale (FR1) and tiles (FR2) cannot help; the lever is the lifecycle. `face_review.py` writes the contact sheets and
    `f7_added_crops.jsonl` (633 crops, judged in round 3: 91 real faces; extended truth 1,725 faces).
  - *Fixes (review items).* 10: a target the visual tracker has lost is not reported on a skipped frame (`Lifecycle::step_skipped`,
    `0cd9afbd4b`); 4: the safety net counts detector frames, so a held target is not split at interval 2 or more (`abf24f7b5d`);
    12: the face cap is 300 (`45a715b821`). Each test red first. Reported rows do not move with them (arm B0 equals the bare tree).
  - *Options, built and left off by default.* FR5 `age_skipped_frames` (`TargetManagement`, not a file key): a frame the detector
    skipped counts toward a target's age, as `probationAge` is "length of probationary period in # of frames" (`58ffec9c33`). FR4
    `AnalyserConfig.faces_interval` and `SortTracker::step_classes`: faces on frames the object detector skips (`31d6bfb544`); the
    cost is a count, SCRFD calls per media second twice those of interval 1. The device gate test reads `OP_GATE_ARM`
    (`early`, `probation`, `age_skipped`, `face_interval`, `face_score`, `min_conf`, `new_iou`, `shadow`).
  - *Arms, 91 clips, 40 px, corrected clock, native (coverage / purity / tracks per appearance); round-2 truth, then extended truth
    for coverage and tracks per appearance:*

    | Arm | Settings over the product's | Coverage r2 | Coverage ext | Purity ext | Tracks/app. ext | Against the other arm, extended 40 px (T1) |
    |---|---|---|---|---|---|---|
    | B0 | none (as scored: 0.763 on round 2) | 0.859 | 0.856 | 0.989 | 1.322 | coverage not worse (point lower), tracks per appearance worse |
    | F5a | `age_skipped=1` | 0.928 | 0.928 | 0.990 | 1.329 | coverage better, tracks per appearance worse |
    | F5b | `early=2` | 0.868 | 0.866 | 0.989 | 1.325 | coverage not worse, tracks per appearance worse |
    | F4 | `face_interval=0` (F5a adds nothing with it) | 0.930 | 0.928 | 0.988 | 1.301 | coverage better, tracks per appearance worse |
    | G4 | F4, `shadow=102`, `new_iou=0.5` | 0.925 | 0.922 | 0.987 | 1.272 | coverage better, tracks per appearance worse |
    | G6 | F4, `shadow=102`, `new_iou=0.3` | 0.916 | 0.914 | 0.985 | 1.260 | coverage better, tracks per appearance worse (not worse at 96 px, and on round 2 at both) |

    Purity is not worse than the other arm's in any arm, on either truth, at 40 or 96 px. At 96 px on the extended truth G6's
    coverage is not worse and its tracks per appearance (1.261) is not significantly worse (the interval touches zero); no arm passes
    tracks per appearance at 40 px on the extended truth. `shadow` 153 gave nothing over 102 (G5); `min_conf=0.25` (G1) gave nothing over F4.
  - *Where the rest is.* On appearances both arms cover, the native arm still averages 1.28 to 1.30 tracks against the other's
    1.24: of 226 splits in an arm with faces every frame, 123 are a new target born after the old one ended and 103 overlap in
    time (46 of them the same face reported twice). It is not a selection effect of covering more appearances.
  - *Not adopted.* No arm meets the adoption rule on all three rows on the extended truth, and `shadow` and `new_iou` are global
    keys (objects too), unmeasured for objects. The defaults are unchanged. Coverage at 40 px is closed by FR5 alone at no GPU cost
    (0.928) or by FR4 (0.930, 2x SCRFD calls); tracks per appearance needs the duplicate and rebirth causes above (coordinator
    decision, plan 05 section 3.5 round two).
  - *Tests (CPU).* `test_face_misses`, `test_face_sheets`, `test_face_review` and four clock tests in `test_trackers_eval`; `gpu_track` lifecycle, visual seam
    and sort tests (red first for items 4, 10, 12; the FR5 and FR4 tests written with the code); `frame_engine` video unit tests
    (103); ruff, mypy, clippy, doc and the hooks green. **Pending wave run:** the device gate rows were run by this lane on GPU 2
    untimed as briefed; the timed cost of FR4 (GPU ms per detector frame) is not measured.

## Plan 06

### C1 v8-video-interval (plan 05 L-s; the interval, the tracker choice, the split causes)

**Result** (GPU 2, release builds, untimed, base `int/v080` 291aba9666; native figures only, the other arm's figures stay in
`artifacts_local/native_runtime/video_gate/RESULTS.md`, "lane v8-video-interval"):

- *Settings.* `OP_VIDEO_OBJECT_INTERVAL` (0 to 4, default 1, replaces the constant `DETECTOR_INTERVAL`; the face detector
  runs on the same frames), `OP_VIDEO_TRACKER` (`nvdcf` default, `sort`: the same keys with no visual tracker) and
  `OP_VIDEO_TRACKER_FEATURE_LEVEL` (1 to 5, unset keeps the file's 2, refused with `sort`), in `env.template` and
  `wiring::tracker_config` (`c7addd0931`). Our feature side is the nearest power of two to the documented 12 to 36, so
  levels 1 and 2 are both 16 and 3 to 5 are 32: VS9's cost arm is level 2 against 3, not 1 against 2. Items 4, 10 and 12
  were done by v8-face-recall; the interval reaches the window builder through the counted shadow age
  (`EngineAnalysers::max_shadow_tracking_age`, `(51 + 1) * ceil((slow + 1) / (fast + 1))` when the detectors run at
  different intervals), and `WindowBuilder::new` raises the expiry above it (`94c13ebad5`).
- *Why the face tracks split.* In the face-recall dumps the cascade's first stage refuses a detection at IoU 0.65 to 0.72
  with a target its visual tracker still holds, because the visual similarity is under
  `minMatchingScore4VisualSimilarity` (0.5356); under `minIouDiff4NewTarget` (0.7418) the detection starts a second
  target on the same face while the first goes on, reported on its visual confidence, and ends some frames later. That
  is most of "the same face twice" and of the short rebirths. Longer rebirths come back where the face was last seen
  while the shadow target's prediction ran on. The "jumps" are coasting duplicates and fast pans, not matching jumps.
- *Fixes* (`gpu_track::sort`, `TargetManagement.recovery`, not file keys; `3a87ba5dce`, `eac8be7561`): a recovery stage
  after the cascade gives a confirmed detection left over to a validated target it overlaps at
  `minMatchingScore4TentativeIou` (by overlap), or, for a target the detector missed, that overlaps its last matched box at
  `minMatchingScore4Iou` with the size floor (where last seen, OC-SORT's observation-centric recovery; the filter
  restarts at the detection); only targets missed for at most 15 detector frames (ByteTrack's 30-frame lost-track
  buffer): unbounded, a different person at the same place after a cut joined the old track and purity fell 0.011. A
  jump bound (a match farther from the last box than a size per detector frame refused) was built and run (arm X5): the
  same judged rows as without it, so it is not in the tree.
- *Arms, 91 clips, 40 px, corrected clock (coverage / purity / tracks per appearance); round-2 truth, then extended
  truth:*

  | Arm | Settings over the product's of `int/v080` | Coverage r2 | Coverage ext | Purity ext | Tracks/app. ext | Tracks/app. ext 96 px | Against the other arm, all four rows |
  |---|---|---|---|---|---|---|---|
  | B0 | none (= C0, the lane binary with nothing on: the dump is byte-identical) | 0.859 | 0.856 | 0.989 | 1.322 | 1.301 | tracks per appearance worse |
  | F5a | FR5 | 0.928 | 0.927 | 0.990 | 1.329 | 1.329 | tracks per appearance worse |
  | F4a | FR4 | 0.930 | 0.927 | 0.988 | 1.301 | 1.304 | tracks per appearance worse |
  | X1 | by overlap, unbounded | 0.866 | 0.863 | 0.986 | 1.273 | 1.255 | coverage (r2 40) and tracks per appearance (40 px) worse |
  | X3 | both rules unbounded, FR5 | 0.939 | 0.936 | 0.980 | 1.240 | 1.233 | meets all three (purity not worse) |
  | Y2 | both rules, bound 15 | 0.874 | 0.869 | 0.984 | 1.242 | 1.231 | coverage worse (r2 40) |
  | **Y3** | **both rules, bound 15, FR5 (the new default)** | **0.939** | **0.937** | **0.985** | **1.246** | **1.251** | **meets all three: coverage better or not worse, purity better, tracks per appearance not worse** |
  | Y4 | both rules, bound 15, FR4 (2x SCRFD) | 0.939 | 0.936 | 0.982 | 1.253 | 1.258 | meets all three; nothing over Y3 |

  X2 (both rules unbounded) and X4 (with FR4) are in the private results; X5 equals X3 on every judged row.
- *Adopted* (`wiring::tracker_config`, `2da2e3da2e`): Y3, the
  cheapest arm that meets the other arm on coverage, purity and tracks per appearance (plan 05 section 3.5); it costs no
  detector call (FR4 adds nothing). Against today's default (B0), paired: coverage +0.08, tracks per appearance -0.077,
  purity -0.005 (significant, small). Of the impure tracks (21 against 16), seven are continuously matched tracks whose
  judged identity changes between two moments in every arm (truth labels); the rest are recoveries after a few to 22
  missed detector frames.
- *The age bound, arms Y3b11 and Y3b8* (the coordinator's rule: the smallest bound whose purity is not significantly
  worse than B0 and that still meets the other arm). Both still meet the other arm on all three rows (purity better);
  coverage is unchanged and tracks per appearance rises by at most 0.004 (ext 40 px: 1.247 and 1.250 against Y3's
  1.246). Paired against B0, purity at 40 px is no longer significantly worse (ext: -0.0041 with bound 11 and -0.0047 with
  8, intervals touching zero), but at 96 px it still is (-0.006 on both truths, for every bound): no bound gives both, so
  **the default stays Y3, bound 15**. **Known trade, for the owner:** purity 0.005 below today's default (significant at
  96 px on both truths and at 40 px with bound 15), with seven of the impure tracks likely truth-label cases, against
  coverage +0.08 and tracks per appearance -0.077, and purity above the other arm's on every row.
- *Objects* (no object truth in this harness; the rules act on objects too): Y3 against B0, object tracks 15,579 to 14,135,
  tracked boxes 1,035,153 to 982,514, boxes per track 66 to 70; the crossing and interval replays are unchanged by the
  recovery stage (FR5 alone moves the interval scene's first report from frame 4 to 2).
- *Tests.* Settings parsing and refusal, `tracker_config` (default, sort, level, the adopted rules), the counted shadow
  age, the raised expiry; `gpu_track` replay with nine real split cases (box and score sequences only: five duplicates,
  three rebirths, one other-person case), each red without its rule; crossing and interval replays identical with the
  rules on; config tests (off in the file and by default, refused as file keys). Clippy, doc, fmt, hooks green.
  **Pending wave run:** VS8 (`OP_GATE_ARM=interval=2` and `interval=4` over the new default) and VS9 (`tracker=sort`;
  `level=3` as the cost arm), both truths and clocks; the bound-8 arm if wanted; object identity rows (no object truth
  here). No timed row is owed: the default adds no detector call.

### C2 v8-vp-decode-delay (plan 06 L3 item 5)

**Result.** `NvdecFactory::open_with_display_delay(ordinal, delay)` (`open` is delay 0): the parser's `max_display_delay`
(`ulMaxDisplayDelay`) and `delay` more decode surfaces than the stream asks for (`decode_surfaces`), so the surface count in
the `SequenceKey` follows the delay and a changed count rebuilds the decoder. Nothing sets it yet (no env var; the video
card chooses after the wave). Red first: `the_parser_shows_pictures_after_the_display_delay` and
`the_decode_surfaces_follow_the_display_delay` failed (0 vs 2, 4 vs 6) with the delay ignored, green with it. Device leg
`a_display_delay_shows_the_same_frames_in_the_same_order` (4 fixture clips with B frames and a sequence change; same pts and
luma hash per frame, same order, delay 2 vs 0) passed on GPU 2 (tiny run). **Pending wave run:** the measuring test
`decode_rate_and_decoder_memory_at_delay_0_and_2` (prints `DELAYROW` lines, delay 0,2,0,2); adoption by plan 06 5.3 (gain
more than twice the same-arm spread and the memory row still passing) is the wave's call.

### D1 v8-vp-stages (plan 06 L4 with plan 05 L-m and VS3; design note 06b)

**Result** (base `int/v080` dca284d246; ten commits, 06b section 10's 0 to 9 in order; lane checks only, no card). Each
video runs on two threads. The decode side is the decoder's sink: inside each display callback it takes a slot of a
ring of shown frames (fences decide when a slot is written again; the tracker's use ends when its step returns), converts
into it after the decoder's `ready_event` (`Stream::wait_raw_event`, no host wait on the decode stream), writes and
submits the frame's object and face calls together (one event, no input sync), encodes the still when due (the
still schedule now has one owner) and tickets the frame. The track side (`video-trk-<n>`) waits for the answers once,
settles them, steps the tracker and feeds the windows and the client. Look-ahead W = clamp(ceil(4 / active), 1, 4)
sets the ring's target, and growth is optional. A video is admitted by bytes: its base slots plus a decoder estimate
(8 NV12 surfaces) are charged to the frame pool's cap, and the charge is made true at the first frame. A video that
can never fit is a fault. A busy card (cap, input arena, model overload after its hints) is retried within 30 s, then
UNAVAILABLE "the card is busy" with no resume time. Detector inputs are filled in the pad bands only (`video/bands.rs`;
`gpu_frame::Stream::memset_2d`, approved). Stage timers and run totals (`video/metrics.rs`) go to
`ServiceConfig::on_run_end`, and the gate rig appends them to `OP_GATE_METRICS_OUT`. **Bit identity:** the golden
(seven scripted clips: marks, a burst of seven shown frames in one call, a size change with a turn, skipped frames
under the visual tracker, failed pictures with counters, frames far apart, the tracker without its visual part) was
written from the single-thread code first. It stays equal after every commit, and its observations stay equal at W 1,
2 and 4, for one video and for three at once, with answers completing out of order. **Blocking host calls per frame:**
the decode side has the convert's wait (the decoder unmaps when the callback returns) on every frame it converts, plus
the still's encode on due frames. The decode stream's synchronize and the per-call input syncs are gone. The track side
has one answer wait per detector frame and the visual tracker's step (its read and learn waits, A2's; at most 3).
`RunTotals` counts them (`blocking_dec`, `blocking_trk`). Every 06b section 9.2 test (1 to 17) was seen red first:
by mutation where code existed, or written before its code, as the commit messages name. Test 1's equality is
an invariance: its red proof is the reorder check (red with stub answers faster than the converts). Test 9's red
proof is at the halt (`a_fault_the_stop_caused_never_hides_the_stop`), because the service test passes either way when
the track side sees the stop by its poll first. **Pending wave rows:** `video_analyse_device` dumps against the
reference on the 12 capture clips at W 1, 2, 4 (`OP_VIDEO_TEST_ACTIVE` 1, 2, 4) and at 1 and 6 videos, FP16 with the
reruns counter at 0 and once FP32, then the 91 clips both clocks both truths; `video_gate_device` busy share and
blocking calls per frame per thread from `OP_GATE_METRICS_OUT`; `vram_per_slot_parts` (decoder charge estimate
against the reported surfaces) and `vram_base_parts` at 1, 6, 16 videos, 1080p and 4K, 8- and 10-bit;
`coco_through_the_video_prep` plus `scripts/research/video/video_prep_coco.py score`; the device tests
`a_stream_waits_for_an_event_handed_over_raw` and `a_2d_memset_writes_its_rows_only`; the slot wait and the
overload retry on the resident models. **Deviations from 06b:** answers come back over std `mpsc` with `recv_timeout`
instead of `block_on` (still one wait); `HostCompleteStep` bounds the backend type, not the method; `stages()` lives
in `analyser.rs` and takes `Bounds` (answers, stall, busy) so the tests can scale them; `Shown.ran` (which detectors
ran) replaces `detect`; `Answers.objects` is optional (`faces_interval`); `SlotMemory` carries the cap
(`limit`, `Charge`, `charge`) instead of a separate `DeviceCap` handle; `FrontCard::submit` and `encode_still` take
the halt; the pad bands live in a new `video/bands.rs`, and `video/test_support.rs` holds the host slots and track
side the tests share; the gate rig's detector helpers moved to `video_rig/detections.rs` and gpu_frame's cuda tests to
`cuda/tests.rs` (file size cap); no NVTX (06b section 8). **Open item:** this lane reads the full face output. After
D1 merges into `int/v080`, where E3 already is, a small follow-up lane switches the video caller to `cells::NAMES` and
`InProcess::detector_floor`. Refused in the lane: `git merge --no-ff int/v080` (the coordinator kept it refused).

### A2 v8-vp-trackio (plan 06 L6 steps 1 to 3; the learn sync stays)

**Result.** The device backend of the visual tracker no longer lends the frame or the pool to the kernels as
cudarc slices. `gpu_nn::kernels::track` has launchers that take `Span`/`SpanMut` (address and checked length,
`*_at`); the view-taking launchers are thin wrappers over them (the `gpu_nn` device tests still use those).
`GpuBackend` owns its buffers as `DevBuf` (address read once), uploads one pinned block per call (boxes, slots,
rates, one copy) and reads one pinned block per localize (peaks and response maps, one copy); every launch and copy
is on the backend's one stream. The context-wide `disable_event_tracking` is not used. Counted on GPU 2 with nsys
(`a_steady_state_round_creates_no_event_and_blocks_twice`, renamed `a_steady_state_round_creates_no_event_and_waits_for_its_stream_once` by lane TK12; per round of one learn and one localize): cuEventCreate
4 to 0, cuEventDestroy 4 to 0, cuEventRecord 46 to 0, cuStreamWaitEvent 66 to 0, uploads 5 to 2, reads 2 to 1,
cuStreamSynchronize 1 to 2 (the read now waits on the stream; the learn wait is the kept one), launches 9 to 9.
The answers equal the old backend's bit for bit (`device_answers.txt`, recorded from the old code first). Four
cuEventSynchronize calls per round remain: cudarc's `PinnedHostSlice` accessors wait on an event that is never
recorded, so they return at once. **Owed:** lane E1 removes the learn sync and must then keep the pinned upload block
from being refilled while a copy reads it (every call ends with a stream wait today and the code comment says so).

### v8-vp-sessions (B2, plan 06 L2: a stream per session, per-image FP16 overflow, FP16-only captures)

**Result.** The ~175 s engine load was the eager FP32 warm-up pass before each FP32 graph capture (W0: 166 of 175 s;
all 192 captures and instantiates cost 0.24 s), and those FP32 graphs existed only as the rerun of an FP16 overflow.
`gpu_nn::net::cuda::PrecisionSessions` now captures its own precision only (an FP16 session: FP16 graphs for sizes 1 to
`max_batch`, no FP32 graph, no FP32 warm-up), plans the arena for that precision (`SessionShape`, `session_arena_bytes`:
the largest FP16 plan, or one FP32 image when larger) and reports `load_report()` (eager passes, graphs) beside a
process-wide `graphs_captured()` that a test reads before and after traffic. The casts set one overflow word per image
(`run16.rs`: one launch per image on its slices, no kernel change); only the flagged images run again in FP32, eagerly, in
chunks that fit the arena, on a small input gathered on the card (`dual/rerun.rs`), so the other images keep their FP16 bytes
and a video's rows no longer depend on its batch-mates. An FP32 request on an FP16 session takes the same eager path. At
load the FP16 and FP32 plans must agree on the bytes and values of one image, else the load is refused. Outputs and overflow
words are read into one pinned block per session with one wait (`run/readback.rs`); blocks are pooled and never freed
while the process runs, and every read is reported to the weight store's transfer sink. The session replays on aliases of
the weight buffers made on its own stream: required, not defensive (cudarc keys the event wait on the slice's own context
object, and records the tensor's read event into the capture; the capture passes without them on this driver by leniency).
`CudaSessions::session_runtime` opens a kernel runtime for the sessions that capture graphs (box detectors, face networks;
one stream per model) and keeps it for the next session; the transformer and OCR sessions share the engine's first runtime.
The governor lease of a detector is the session's own plan (`Sessions::yolo_precision`, `faces_precision`, required).
`yolors::exec::Outcome` carries `reran`; `op_frame_engine_model_fp16_reruns_total{model}` counts images rerun (the
`..._fp16_fallbacks_total` series counts batches), so a video FP16 leg asserts it stays 0 and production shows a silent rerun.
A model that fails after it queued its read of the producer's slot waits for that read before the error returns
(`Runner::copy_input_from_device`, `PrecisionSessions::run_from_device_at`; closes the gap the arena-release lane left).
Tests (device legs on GPU 2, `gpu_nn/tests/session_streams.rs`, `frame_engine/tests/session_streams_device.rs`, the lease
asserts in `yolors`/`faces_rs` `device_gpu.rs`), each seen red first: the whole-batch rerun gave `reran` 3 for 1; two
sessions on one runtime failed "two streams"; freeing a pinned block took the whole 60 s hold of a stream held back by a host
function (allocating 2 ms, freeing device memory microseconds), and dropping a runtime took 12 s of a 12 s hold against 0.4 ms
for the session; a call that failed after queuing its read returned while the read still waited for the producer's event.
The rerun image is compared with an independent FP32 session, the chunk test forces `rerun_max + 1` flagged images in mixed
order and a batch of all overflows, the lease tests compare with the planners' own largest plan, `SessionShape` and the
size check run on any machine. Measured (UNTIMED, host load 60 to 100, GPU 2 shared with another tenant at 90 %, real YOLO26
small FP16 max 32 and SCRFD 10G FP16 max 64, debug build): arena 900 to 450 MiB and 2,200 to 1,100 MiB; session load 8.2 s
(YOLO) and 11.3 s (SCRFD) against W0's 47.7 and 126 s; VRAM after the load +576 and +1,248 MiB per session (W0's parts: about
1,090 and 2,430 MiB), so the base falls by about 1.7 GiB (estimate, the whole engine not re-run). **Owed (wave):** the
real-engine load and base VRAM with the full model set on GPU 0 (the permission system refused a GPU 0 run for this lane; the
runtime-per-capture-session and the pooled runtimes and pinned blocks add to the base by the peak number of capture sessions),
the cost of one cast launch per image at batch 64 in a profile, the 12-clip dumps equal, overlap of the two detectors in an
nsys profile, the photo rows. **Known:** loading a session still waits for another stream's pending work (module loads and
allocations synchronise in the driver); an unload does not. The registry drops a model on its runner thread outside the
entries lock, so no lock is held across the wait. **Lanes that share the files:** D2 (`v8-vp-rect`) edits
`frame_engine/src/models/{yolo,faces}.rs` after this change (06a card D2 says so).

### v8-vp-convref (A3, e2e item 27)

Result: `engine/crates/frame_engine/tests/video_convert_device.rs` (GPU 2, `gpu-tests`) compares `video.cu` with `to_rgb_host` on random NV12 and P016 frames: odd sizes, padded rows, crops, turns 0/90/180/270, BT.601/709/2020, limited and full range. Every case is bit-identical (max difference 0, 0 bytes differ), so the asserts are exact (`== 0`). The new `vprep` area can use `to_rgb_host` as its oracle. Not covered: P016 at 180/270 and non-709 matrices on P016.

### v8-vp-sched (A1, plan 06 L1 with plan 05 L-a, and a turn for the lower classes)

Result: the batcher counts rows. `gpu_sched::Submission` carries `rows` (the batch dimension of the call) and an
optional `delay`; `preferred_batch_sizes`, `max_batch` and the out-of-memory shrink are in rows; a batch is filled in
queue order with the items of its key that still fit; a call with more rows than `max_batch` is refused at submit
(`Refused::TooManyRows`, `SubmitError::TooManyRows`, `CallError::Model` `InvalidArgument`). A group is due at the earliest
due time of its items, so a zero-delay call leaves at once with every queued item of its key and releases no other key.
`gpu_frame::InferCall` gains `turn: CallTurn { owner, delay }`, the seam the video card calls through; the card gives each
video its own key (a counter per card, never the photos' default key) and a delay of `VIDEO_CALL_DELAY` (zero until the
wave measures 0 to 1 ms). New series: `op_frame_engine_model_batch_rows` and `..._queue_wait_seconds` (histograms by model).
`NativeFamilies` now wraps every family's builder in `Metered`, so the real path feeds `inference_count`, `exec_count`,
`queue_seconds`, `compute_seconds`, `load_seconds` and the two histograms (before, only stubs did); the test goes through the
wired path of every family.
`ClassQueue` gives a lower class a turn after 16 consecutive higher-class pops (`DEFAULT_TURN_AFTER`, set per batcher with
`BatcherCore::with_turn_after`), so the background class cannot starve; interactive still waits for at most one lower batch.
Stub tests prove photos and videos both keep their turns while the other floods the model.
**Not done, by decision:** `analysers.rs` is untouched (the key is a card counter, not a hash of `video_ref`, so
`GpuPixels::open` keeps its signature for the device tests); the event hand-off is not on the `ModelCalls` trait
(`gpu_frame` cannot name `Handoff`, and the video path has no writer event until the stage lane); the turn count is not an
`OP_*` setting (`BatcherConfig` literals live in `repository/config.rs`).
**Owed to the wave (GPU 2):** queue time and rows per batch at 1 and 6 videos from the two new series; a video call's
mean wait under 0.5 ms at one video; service tests with the video rig.

### v8-convert-check (a custom detector must verify)

Result: the YOLO converter's self-check no longer needs a detection. `export/weights/yolo.py` compares the raw head
outputs (`head.boxes`, `head.scores` and a task's extras, before any row selection) of the NumPy forward against the
source framework on the check photos at the existing 1e-4, per image, as final outputs `<image>.raw.*` (the same
tensors were already in the module errors; they now are the final-output check too). The final-row comparison stays
for well-separated rows; tied rows are skipped, an image with nothing found still must find nothing. Red first: a
synthetic detector with class biases at -30 (nothing fires on the photos) failed with "no well-separated leading
rows"; it now converts and verifies (YOLO26, YOLO11), and a corrupted weight on it still fails above rtol. Covers
`.pt` of every family incl. original YOLOv5 and seg/pose/obb. ONNX: see `v8-onnx-check`.

### v8-onnx-check (an uploaded ONNX detector must verify too)

Result: an ONNX source is checked on the graph's own pre-selection head tensor `[1, 4+nc, anchors]` (the `Concat`
that joins the head's `Sigmoid` to the boxes; the graph output itself for a non-end2end export), read by adding it
to a copy of the graph's outputs (ONNX Runtime `InferenceSession.run`: any named graph value can be an output).
It is compared elementwise with the NumPy forward (`head.decoded`, boxes as corners or centre-size, whichever the
export serves) at the existing 1e-4, so a detector that finds nothing on the check photos converts, for the raw,
top-k and fused-NMS exports. A graph without that tensor still needs comparable rows and otherwise refuses naming
`--check-images DIR` (the converter CLI and `convert_run.convert_command(check_images=)`); the HTTP upload route
does not expose that option yet.

### v8-vp-kernels (B1: the two hot kernels, the `vprep` area, the row compaction, the tracker's maps)

**Result.** Five kernel changes, each with its oracle or golden bytes committed before the kernel and each built in the
pinned image by the coordinator (ptxas, sm_75 / sm_80 / sm_86): K1 first layer `conv_first_u8_f32` and
`convmma_first_u8_f16` (lane per output channel, a warp per strip of 32 pixels, 27 `shuffle` plus `mul_add` in the old
order; 64 regs, 4,480 B smem, no spills), K2 `norm_topk_select` (exact 4-pass radix select, no atomics; 60 / 38 / 38
regs, 25,612 B static smem, 0 spills; shared memory limits it to 3 resident blocks per SM on sm_86's 100 KB, 768 threads, and 2 on sm_75's 64 KB), K4a `vprep_{nv12,p016}_rgb_u8` (29 and 26 regs on sm_75, 0 spills), K4b
`vprep_letterbox_u8` (up to eight canvases per launch; 61 / 48 / 46 regs, no smem), K3 `norm_rows_above_f32` (18
regs), K5 `track_peak_f32` with a stride (32 regs, 256 B smem). New area `vprep` (13 areas). **Exactness:** the first
layer equals 14 golden cases of the old kernels (695,244 B and 347,622 B) byte for byte, both paths (3 x 3 per pixel,
other k per element); the top-k equals the oracle on ties, NaN and zeros up to n = 65,536 and k = 512; K4a equals the
old `video.cu` cubin on 14 golden cases (210,921 B; the old cubin equals `to_rgb_host` with 0 differences, so the
reference is one) and K4b the old `prep.cu` cubin on 8 golden canvases (118,464 B), the host forms
(`reference::vprep`, `first_u8_fused`, `topk_radix`, `rows_above`, `peak_maps`) reproduce the goldens before any
kernel ran; tolerance rows are all `exact`, none widened. **Red first:** the 3 x 3 first layer without padding
came out all zero on the first build (golden case "3x3 s2 p0 oc8 odd"); the golden test caught it, the cause is a
ptxas `sub.s64` of two zero-extended `u32` that left the high word at -1 (evidence in the lane report: PTX lines,
the Rust expression and SASS shape), and the fix is 32-bit coordinate arithmetic with a launcher reach check and a
permanent test (`a_layer_without_padding_sees_every_tap`). **Lessons** (04_kernel_lessons.md): cudakit-build's PTX lint
refuses shared atomics, so the top-k histogram uses `match_any_sync`; the PTX of a committed kernel can be loaded
and probed with injected stores. **Owed to the wave (GPU 0 or 2, booked window):** kernel time per frame (design
targets: first layer 0.32 to at most 0.03 ms, top-k 0.17 to at most 0.02 ms, both top-k calls under 60 us at batch 8),
the 64-photo YOLO rows identical, and the end-to-end callers: none of K3, K4a, K4b and K5 has a caller yet (E1 reads
K5's buffer; F1 and E2 switch the prep; the detector decode adopts K3). **Wart left for a later lane:** the top-k
launcher still sizes a `partial` buffer of `rows * ceil(n / 2048) * k` keys although the kernel stages only
`rows * k`; dropping it needs the program IR (`Decode.buffers.scratch`, the heads of `yolors` and `faces_rs`),
which is outside B1's files, so the argument stays as real staging.

### v8-vp-rect (D2, plan 06 L5's shape part: a fixed shape set of 640 x 640, 640 x 384 and 384 x 640)

**Result.** Both detectors can now be served at three fixed shapes from one arena; the video does not use them yet (F1).
*Geometry* (`frame_engine/src/geometry.rs`): `letterbox_rect(w, h, target_w, target_h)` with one scale for both axes and the
margin of each axis split on that axis (the square form is the same function and equal to the Python goldens to the bit on
the 4,000 golden rows); `DetShape` (`Square`, `Wide`, `Tall`) with `DetShape::of_frame(w, h)`, a pure function of the frame
(`3w >= 5h` is wide, `5w <= 3h` is tall, else square, integer arithmetic) and `hw(side)` (the short side is three fifths of the
long side down to a multiple of 32, so 384 at 640); no least-recently-used set and no fallback that depends on load.
`detect::canvas_rect`, `faces::passes::{fit_rect, whole_pass_rect}` and `faces::rect_call` (a `DetCall` now carries `net_w` and
`net_h`, so the settle decodes against the call's own grid; the two orientations have the same number of anchors, so only the call
tells them apart). *Sessions:* `PrecisionSessions::{shared_arena, load_in}` (`gpu_nn`): the arena is allocated once for the largest
plan of any shape (`shared_arena_bytes`), each shape is one session on the model's own runtime and stream, every graph of every
shape is captured at load, and `SessionShape::in_arena` gives the FP32 rerun chunk of each shape the images that fit the shared arena.
`yolors` and `faces_rs` gain `DeviceSession::{shared_arena, in_arena}`; `YoloBuilder::with_shapes` and `FacesBuilder::with_shapes`
lease the largest plan over the set at the session's precision; `NativeFamilies::with_rect_shapes(true)` (off by default, F1 turns it
on) serves every square-converted detector and SCRFD at the three shapes, and `Sessions::{yolo, faces}` take the shapes. A call runs at
the shape of its own input (`first_input_hw`); a batch of two shapes or a shape the model was not built for is refused, never run at
a near one. `gpu_nn::net::tune::{layer_keys_of, TuneTable::unmeasured}` list the layer rows of the whole set (a layer's key holds its
output height and width, so the rectangles have rows of their own). Tests, each seen red first: the geometry undo tests (four of
them failed with the rect form ignoring the second axis), the rect canvas, `fit_rect` and the face top-left pass (failed with the
second axis ignored), the shared arena and the one-arena size check on the card (failed with the arena not shared: `25600` against
`51200` bytes), `DetShape` and the lease of the set (compile red). Device legs on GPU 2 (tiny): one arena for three shapes,
`graphs_captured` equal before and after traffic at every shape (3 x 5 graphs at load), the weights resident once (the store's
`resident_bytes` equal after the second and third shape), batch 1 equal to batch 5 bit for bit at each shape in FP16 and FP32, shapes
in another order and against the shape alone bit for bit, and the tiny YOLO26 and SCRFD rows at each shape equal to the host session.
**Rung 3 at the rect shapes** (real YOLO26 s and SCRFD 10G weights, 16 public photos each, FP32 on GPU 2, correctness only):
the references are the existing rung-3 path with a size argument, no new reference code under `export/weights/` (nothing needs
exporting): `real_inputs.py letterbox_rect --hw` (COCO val2017, `coco_va_200.json`) and `real_faces.py wider --hw` (WIDER FACE val
on the NAS), the torch oracle of `real_oracle.py yolo` on `yolo26s.pt` (sha256 `646f8bc3...` is the pin in `export/model_sources.py`;
Ultralytics' network is fully convolutional, so any multiple of 32 runs) and ONNX Runtime CPU on `scrfd_10g_bnkps.onnx` (sha256
`5838f7fe...` is the pin of `export/scrfd_constants.py`; its input is dynamic in height and width), and the harnesses take
`OP_REAL_HW`. YOLO26 s against the torch FP32 forward, rows matched by class and IoU 0.9: at 384 x 640 score max 1.26e-4, box max
1.5e-4 px at 0.25 and 6.7e-4 px at 0.05, 91 and 198 rows found, none missing or extra, min IoU 0.99999; at 640 x 384 score max
4.0e-5, box max 5.3e-4 px at both floors, 85 and 221 rows, none missing or extra: inside the committed bars of 02_sources (score
1.3e-4, box 8.1e-4 px at 0.25 and 1.9e-3 px at 0.05; no tolerance changed). SCRFD against ONNX Runtime (head tensors, in stride
units): 384 x 640 scores 4.2e-7, boxes 1.1e-5, points 1.0e-5; 640 x 384 scores 3.6e-7, boxes 1.2e-5, points 1.1e-5 (the bar is
1e-4 for scores and 1e-3 px for boxes); 112 and 84 faces at 0.5 found with none missing or extra, box IoU 1.0000. Batch 8 equals
alone, bit for bit, on every file (both models, both shapes, FP32 and FP16). Measured, no bar yet: YOLO26 s FP16 against the FP32
reference score max 8.1e-3 (384 x 640) and 1.9e-2 (640 x 384), box max 0.18 and 0.37 px, one row of 198 and of 221 at 0.05 missing
and one extra; SCRFD FP16 scores 9.1e-4, box IoU min 0.9991, recall of WIDER faces equal to FP32. **Owed (wave):** the real-engine
load with the shape set on GPU 0 (load time and VRAM of three shapes against one: three lowerings and 15 more graphs per model; the
square and the rectangles share the weights and the arena, the extra memory is the per-shape input and rerun buffers and the
graphs), the 91-clip and COCO truth rows (F1), measured tile rows for the rectangles (`layer_keys_of` and `unmeasured` list what a
tune has left; the heuristic serves them until then), the 64-photo rows through `NativeFamilies::with_rect_shapes`, and nsys of
the rect shapes' kernels. **Not done, by design:** the video stays on the square (F1); the plan's `Sessions` default of one shape
keeps photos unchanged.

### v8-vp-facerows (E3, plan 06 L7 host side: face rows compacted on the card)

**Result.** The face decode reads only the cells that hold an anchor at or above the detector's floor, gathered on the
card by K3 (`norm_rows_above_f32`), and the host no longer splits, copies and decodes the whole grid. *Manifest:*
`model.json` gains an optional top-level `decode_score_floor` (0 < f <= 1; the shipped SCRFD converter writes 0.3, the
photo and video thresholds are 0.5; the field is in `ModelManifest`, `ModelSpec`, the structure check and the
regenerated `contracts/json/model_manifest_v1.json`, and `faces_rs::manifest::Manifest` reads it as `Option<f32>` and
refuses a value that is not a score). A manifest without it reads `None`, which means every anchor is read: a folder
converted before this change keeps the full read (tested), and `verify` of such a folder now reports the missing floor, so
it is re-exported to gain it. *The kernel's unit is a cell, not an anchor:* an SCRFD output row is a cell of 30 floats
(two anchors: scores, then boxes, then landmarks), so one K3 launch per score column (key 0 and key 1) gathers the cells
any anchor of which is at or above the floor, and the host merges the two lists by cell id (a cell found by both is kept
once, order by cell id; `scrfd::order_rows`). No kernel change. The read is about 2 x 31 kB per image at the cap of 256
cells per column instead of the 1 MB grid. *Session:* `gpu_nn::net::cuda::{RowsRead, RowsReadSpec, ImageRows, KeptRows,
CompactRead}` (`run/rows_read.rs`), `Bound::read_compact`, `CapturedSession::{with_rows_read, run_compact,
run_compact_from_device}`, `PrecisionSessions::{with_rows_read, run_compact_at, run_compact_from_device_at}`
(`CompactOutcome`, `dual/compact.rs`), `faces_rs::exec::DeviceSession::{with_compact_rows, run_compact_*,
compact_floor}`. After the replay the counts are zeroed on the session stream, the launches follow on that stream, and the
counts, the kept rows and the FP16 overflow words come back through the session's one pinned block with one wait (no
second block; the guard that the block is large enough refused a test cap larger than the grid, as it should). A crowd
above the cap in either column reads that image whole from the arena; an image the FP16 casts flagged is rerun in FP32
and answered whole; an FP32 request on an FP16 session is answered whole; a session built without the read refuses.
*Decode:* `scrfd::decode_rows(row_ids, values, net_h, net_w, threshold)` (cell ids ascending and unique; the stride comes
from the id's level, the centre from its index; the box and landmark expressions are `decode`'s through
`Dets::push_anchor`); the layout comes from the call's own height and width (the two rect shapes both have 7,680
anchors). *Protocol:* the compact answer is four tensors (`face_cell_counts`, `face_cell_floor`, `face_cell_ids`,
`face_cell_values`, `branches/faces/cells.rs`), asked for by output name through `InferJob.outputs`; a call for cells is
always answered (the session's compact read, or whole images from the full read when the session has none or the batch
also holds a call for the grid), and `settle` refuses a compact answer whose floor is above its threshold instead of
decoding it. The photo caller asks for cells when `Device::detector_floor(model)` (default `None`, which keeps the full
read) is at or under the plan's `score_min` in f32, the same comparison the kernel makes. The floor reaches the caller
from the manifest through `models/floors.rs`: a table owned by one engine (`NativeFamilies::with_floors`,
`InProcess::with_floors`; no global), filled when a detector loads, replaced by a reload and removed when the session is
dropped. **For D1:** `video/analyser.rs` is untouched and still asks for the nine tensors; it gets the floor through
`InProcess::detector_floor(model)` and can then ask for `cells::NAMES` when its threshold (0.5) is at or above it;
`settle` already takes either answer.
**Tests, red first.** `decode_rows` (compile red: the entry, `cells_in`, `order_rows` and `CELL_FLOATS` were missing)
equals `decode` bit for bit on the whole grid and on the cells above a floor at 640 x 640, 384 x 640 and 640 x 384
(thresholds at and above the floor), on equal scores with the NMS that follows, on NaN scores and NaN boxes, and refuses
unordered, repeated, outside or short rows. The manifest tests fail without the field (Python: no such attribute;
Rust: no such field); mutations (the photo flow always asking for the grid; the floor check removed) fail the photo and
settle tests. **Device legs (GPU 2, tiny detector, card 0 of `CUDA_VISIBLE_DEVICES=2`, `compact_gpu`, 5 tests):** at the
three shapes of the rect set (64 x 64, 64 x 96, 96 x 64; the tiny shapes of D2's own legs) in FP32 and FP16, the
kept cells are exactly the cells of the full read with an anchor at or above the floor, with the same bits, and cells
above the floor at only the first anchor, only the second and both are all present (asserted non-empty at every shape
and precision); an image alone reads the same cells as in the batch; a crowd above the cap is read whole (bits equal
the full read) while the other images of the batch stay compact; the FP32 request on the FP16 session is whole; a
session without the read refuses. Mutating the launcher to one key column fails them. The detections of the compact
path equal the full path's through `decode_rows` equal to `decode` on those cell sets plus the photo flow with the same
faces. **Host time** (release, CPU only, a synthetic 640 x 640 image: low-noise scores and 12 faces' worth of cells, 300
images, the pinned-block-to-`Vec` copy of the full read included, the card's read in neither): per image 536 us before
(forward 430 = split into nine tensors and copy into their bytes, settle 106 = read back, decode over 16,800 anchors, NMS)
and 10 us after (3 + 6), the same 12 faces per image; `cargo test -p frame_engine --release --lib host_time --
--ignored --nocapture`. **Owed (wave, booked GPU window):** the real SCRFD 10G at 640 x 640 and at the rect shapes on
64 photos, FP32 and FP16, compact against full (the detections and the kept-cell sets), with the floor from a
re-exported manifest; nsys of the read (K3 time, D2H bytes per frame, runner time inside `cuMemcpyDtoHAsync`) and the
on-card host time; `cargo test -p faces_rs --features kernels --test compact_gpu` re-run in the wave; the 91-clip
face rows once D1 asks for cells. **Deviations:** the floor is a top-level manifest field (the card's file list named
`faces_rs/src/manifest.rs`; `ScrfdSpec` denies unknown fields, and the floor is a decode attribute, not a graph one),
so `export/weights/common.py` and the contract changed; the two-launch merge of the two anchors per cell is new to the
plan (it assumed one key column); files outside the card's list, with main's approval: `gpu_nn/src/net/cuda/{run.rs,
run/readback.rs, run/rows_read.rs, graph.rs, graph/device_input.rs, dual.rs, dual/compact.rs, mod.rs}`,
`faces_rs/src/exec/{device.rs, device/rows.rs, mod.rs}` and its tests, `frame_engine/src/models/{floors.rs,
in_process.rs, device.rs, mod.rs}`, `engine/{native.rs, gpu.rs}`, `photo/{device.rs, fake.rs}`, `branches/faces/cells.rs`;
`tests/export/test_video_models.py::test_the_padding_side_is_the_photo_engines_for_each_model` fails on this branch
without my change (it reads `geometry.rs` for a line D2 rewrote), left for its owner. **Cleanup:** the lane's build
folders were removed.


### top-k scratch (task 187)

Result. Lane B1's one-block radix top-k (`norm_topk_select`) stages only the `k` selected keys of each row in `partial`, so the scratch is `rows * k` `u64`, not the old multi-block `rows * ceil(n / 2048) * k`.
- `TopkSizes::partial` is now `rows * k`; `TOPK_CHUNK` is deleted. `TopkSizes::words_per_image(k)` (`2 * k`) is the one size a program buffer takes.
- `yolors` `decode_step` (two top-ks) and the oriented head's suppression (one) use it. `faces_rs` and `ppocr_rs` have no `Decode` or `ObbNms` step (SCRFD uses `Nms`, which has no top-k keys), so they had nothing to size.
- Red first: `a_wide_decode_needs_only_the_keys_the_kernel_stages` (gpu_nn `net_cuda_lower`) and `the_decode_scratch_holds_only_the_two_top_k_selections_at_a_real_input_size` (yolors `device_lowering`, 640 x 640) failed on the old sizing, pass now.
- Bytes saved per session (from the sizes, not measured), YOLO26s at 80 classes, 8400 anchors, `k = 300`, batch 32: decode scratch 10,200 words per image (40,800 B) to 1,200 (4,800 B), so 1,305,600 B to 153,600 B, 1,152,000 B (1.10 MiB) saved. SCRFD at batch 64: 0 B, it has no top-k scratch.
- Pending wave run: the `exact_kernels` top-k rows and one real-model decode on the GPU.

### L-f yolors bench

**Result** (plan 05 L-f; GPU 0 correctness run only, no timing claim):

- `yolors bench <model> [--batches 1,8,16,32,64] [--precision fp32|fp16] [--warmup 10] [--samples 50] [--device 0]`
  prints one JSON row per batch; `--help` lists every field (model, sha256 of the weight file, precision, batch, device name,
  compute capability, driver release, cudakit version, warm-up and sample counts, replay and full-run median/p10/p90 ms per
  batch and per image, `fp16_reruns`). It needs a build with the `kernels` feature.
- *Replay* is `CapturedSession::time_replay`: two CUDA events on the session's stream around `graph.launch()` only, input
  staged beforehand (`stage`), nothing read back. *Run* is `DeviceSession::run_at` on the host clock (upload, replay, overflow
  flag, read-back, per-image FP32 rerun). `fp16_reruns` sums `Outcome::reran` over the timed runs only.
- The model is loaded once at the largest batch asked; every batch uses its own captured graph. Pixels are a fixed
  pseudo-random planar image set, so a rerun count belongs to that input; DW1 should note that a real-photo run may differ.
- Tests (host): `engine/crates/yolors/tests/bench_cli.rs`, seen red first (the module and the command did not exist; the
  `Vec<usize>` clap argument panicked on a good list until `Batches` replaced it).
- Owed to DW1: the timed rows (release build, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, the real models). The `tiny_*` fixtures other
  than `tiny_detect_v5*` do not open in the CLI (`Spec::from_manifest` does not know their scale `t`).
- Real input (lane v8-bench-inputs): `yolors bench --inputs <pin>.f32` feeds the file `scripts/research/detector_speed/input_pin.py`
  writes from COCO photos (the same pin as the `.npz` `trt_arm.py` reads); rows repeat when the file is short and every row
  carries `input` (`pseudo-random` without the flag, else file and row count). A pin that does not fit the model is exit 2
  before any card is opened. GPU 0 correctness run on `tiny_detect_v5` passed, no timing claim.

## Release

- **R1 Soak** (coordinator): hour-class runs on the public sets and set P, multi-GPU throughput, long video.
- **R2** CHANGELOG, `docs/PERFORMANCE.md`, decision register entries, delete this folder; Trivy once on the
  changed images; release on the owner's go.

## Coordinator jobs (not lanes)

Merge finished lanes `--no-ff`; one test wave per batch (plan §9.2); build and commit kernel artifacts
(`xtask kernels build` in the builder image) for lanes that changed kernel sources; book and run W0 and WG
(plan §10) with the peer sessions; record results in 02_sources §E; remove merged worktrees and lane cargo
folders; at each phase exit an independent review of the test and CI pipeline for duplicate runs and
rebuilds.

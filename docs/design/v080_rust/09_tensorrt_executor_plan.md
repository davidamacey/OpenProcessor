# v0.8.0 plan 09: the TensorRT executor inside the Rust frame engine

Status: **plan only; nothing here is built.** Written 10 Dec 2026 on `int/v080` at `1c26b2a5ca` from the owner's decision
of 10 Dec 2026. A fresh implementation agent executes it from this file plus the files it names. Paths are under
`engine/crates/` unless they start at the repository root or with `docs/`, `export/`, `scripts/`, `docker/`, `tests/`.
Marks: **[E]** measured or read (source given), **[P]** this plan's design or arithmetic, **[U]** unknown until a lane
or a window measures it. Codes are local to this file: lanes T1 to T10, windows WT1 and WT2.

**What this plan changes in the earlier plans.** [00_plan.md](00_plan.md) §5 ("TensorRT dropped, kept only as the
yardstick"), §5.3's "on a loss" rule and the P6.T card of [01_lane_cards.md](01_lane_cards.md) are superseded by this
plan: TensorRT becomes a second, permanent executor of the networks, chosen per family by a setting and by measurement.
Bars B1 and B2 of 00_plan §1 are restated in section 7.4. Everything around the networks stays as 00_plan, plans 05, 06
and 06a describe it. Lane T10 rewrites the superseded text in those files and in `docs/VISION_AND_GOALS.md`; until it
merges, this plan wins where they disagree.

**No DeepStream figure** appears here (plan 05 §5.6). TensorRT-against-native timings stay in the private DW1 rows
until BL-1 is closed and the owner approves; this file states them only qualitatively.

## 0. The job, and the decision

The user loads photos and videos; an existing detector finds the objects (vehicles, people, faces, text, plates); the
user labels their own classes cluster by cluster and trains a model. The engine's speed decides how fast a 500k-photo
library or a day of video becomes findable and labelable, so the networks must run at TensorRT speed.

**Owner decision, 10 Dec 2026.**

- v0.8 keeps the native Rust pipeline around the models: GPU decode (nvJPEG, NVDEC), GPU preprocessing (the `vprep`
  kernels), per-session streams and arenas, the staged video pipeline, box decode and NMS, the Rust NvDCF-class tracker,
  stills, renditions and storage.
- The networks gain a second executor: **TensorRT engines run inside the frame engine process**, on our CUDA streams,
  reading and writing our device buffers (zero copy). This aims to match or beat Triton plus TensorRT and DeepStream while
  the images stay far smaller than Triton's (7.06 GB) and DeepStream's (17.3 GB).
- Our own Rust and cuda-oxide kernels stay as the `rust` executor.
- The executor is a setting per family. `auto` means TensorRT where an engine is built and measured faster, else
  `rust`. Speed is always proven by an A/B inside the same pipeline.

## 1. Where things stand

| Fact | Value | Source |
|---|---|---|
| Detector speed, DW1 (RTX A6000, graph replay timed by GPU events, the same 64 COCO photos) | Our YOLO26 n and s FP16 are slower than TensorRT 11.5 at every batch measured. Our FP32 is an order of magnitude slower: it has no tensor-core path, and TensorRT runs FP32 layers on TF32 tensor cores by default (`BuilderFlag::kTF32`, "Enabled by default") | [E] private rows `artifacts_local/native_runtime/detector_speed/rows/{native,trt_b}.jsonl`; TensorRT C++ API `BuilderFlag` |
| TensorRT 11.5.0.63 runtime libraries, x86_64 | `libnvinfer.so.11` 825,086,672 bytes; `libnvinfer_plugin.so.11` 47,121,840; `libnvonnxparser.so.11` 3,627,808; builder resources 118 to 461 MB per architecture (sm86 179,825,352) | [E] `davidamacey/openprocessor-export:0.7.0`, `tensorrt_libs/` |
| TensorRT 11.5.0.63 lean runtime | `libnvinfer_lean.so.11` 109,122,632 bytes plus `libnvinfer_vc_plugin.so.11` 1,017,200; the wheel `tensorrt_lean_cu13_libs-11.5.0.63-py3-none-manylinux_2_28_x86_64.whl` (45,781,078 bytes, sha256 `931d52c6e63e525b7123d1c662968718543b4471872725488c3fa2bbc5cc7095`); exports `createInferRuntime_INTERNAL` and `getInferLibVersion`; needs only libc, libm, libstdc++, libgcc_s (CUDA runtime linked in). The docs' "approximately 40 MiB" is out of date | [E] read 10 Dec 2026 from PyPI; `nm -D`, `readelf -d` |
| TensorRT plans of the DW1 detectors (stack B build, max batch 64) | YOLO26 s FP16 23,103,484 bytes, FP32 42,012,516; YOLO26 n FP16 8,245,148; YOLO26 m FP16 45,435,764; YOLO11 s FP16 27,651,396; a few minutes of build per plan on a loaded host; YOLO26 s FP16 at max batch 64 reports about 2.4 GB of activation memory | [E] `artifacts_local/native_runtime/detector_speed/plans/b/` and its build logs |
| v0.7.0 build path | `export/yolo_trt_build.py` (tag `v0.7.0`): ModelOpt AutoCast FP16 bake (TensorRT 11 has no FP16 builder flag), `export/uint8_input.py` prepends a `uint8` input that the engine scales itself, one optimisation profile with every dynamic axis bounded (batch 1 to max, fixed square side), atomic plan write; plans built per card by the `model-export` service at install, about 27 minutes of first boot | [E] `git show v0.7.0:export/yolo_trt_build.py`; 00_plan §1 B2 |
| v0.8 install path today | `scripts/lib/model_setup.sh` runs `export/install_weights.py` in the `model-export` container: the publisher's checkpoint, pinned by sha256, converted to `model.safetensors` plus `model.json`; no ONNX for an engine, no plan build | [E] code |
| The seam in the engine | `frame_engine/src/models/families.rs` trait `Sessions<D>` opens each family's run object (`DetectRun` in `models/yolo.rs`, `RowsRun` in `models/rows.rs`); `CudaSessions` (`models/device.rs`) is today's only implementation. Batcher, runner thread, OOM rule, arena lease (`models/wired.rs` `Wiring::load`) and the per-session stream (`CudaSessions::session_runtime`) sit above or beside it | [E] code |
| Per-image FP32 rerun | `gpu_nn::net::cuda::PrecisionSessions` (`net/cuda/dual.rs`): an FP16 graph flags images whose casts overflowed; those images alone rerun eagerly in FP32; counted in `op_frame_engine_model_fp16_fallbacks` and `op_frame_engine_model_fp16_reruns` | [E] code |
| Video uses the photo sessions | the video service calls the same registry models through `gpu_frame::ModelCalls` (`frame_engine/src/video/wiring.rs`); detectors serve a fixed set of three input shapes from one arena (lane v8-vp-rect) | [E] code |
| Layering | `scripts/codegen/check_layering.py` already lists `gpu_trt -> {gpu_runtime}` as a planned crate; family crates may hold no `extern "C"` and no `libloading` | [E] code |
| Running lanes whose files this plan must not touch until they merge | v8-vp-stages (06a D1: the video tree, `gpu_frame/src/cuda.rs`, `gpu_video/src/session.rs`, the video rig); v8-yolo-auto (plan 05 L-p: `models/config.rs`, `engine/gpu_native.rs`, `video/wiring.rs`, `settings.rs`, `tests/golden/settings_cases.json`, `env.template`); v8-yolo-p6 (`yolors/**`, the YOLO decode in `gpu_nn`, `export/weights/yolo*.py`) | [E] `git worktree list`, branch diffs |

## 2. Documented patterns read first (pinned versions)

Each lane re-reads the pages for its versions and cites them in its commits (01_lane_cards rule 1).

| Topic | Source | What we take | Custom code, and why |
|---|---|---|---|
| Runtime objects | TensorRT 11.5 C++ API, `NvInferRuntime.h` at tag `v11.5` of `github.com/NVIDIA/TensorRT` (commit `7fe18f085276e1e1dd1f872c5b6568143b31b57d`, Apache-2.0 headers) | `createInferRuntime_INTERNAL`, `IRuntime::deserializeCudaEngine`, `ICudaEngine::createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED)`, `getDeviceMemorySizeV2`, `getDeviceMemorySizeForProfileV2`, `getNbIOTensors`, `getIOTensorName`, `getTensorIOMode`, `getTensorDataType`, `getProfileShape`, `IExecutionContext::setOptimizationProfileAsync`, `setInputShape`, `setTensorAddress` ("at least 256-byte alignment"), `setDeviceMemoryV2`, `enqueueV3(cudaStream_t)`, `IRuntime::setGpuAllocator`, `setErrorRecorder`, `ICudaEngine::getEngineStat` | a C ABI shim (section 3.6), because TensorRT exports no C ABI |
| Migration to 11.x | "Migrating from TensorRT 10.x to 11.x" and "C++ Migration Patterns for TensorRT 11.x" | weak typing removed (no `kFP16`/`kINT8` builder flags), `setDeviceMemoryV2(void*, int64_t)` replaces `setDeviceMemory`, `createExecutionContextWithoutDeviceMemory` removed | none |
| CUDA graphs | "Optimizing TensorRT Performance", section "CUDA Graphs" (11.5) | `enqueueV3` is capturable when the network needs no mid-pipeline CPU work (no loops, conditionals, data-dependent shapes); call `enqueueV3` once after a shape change before capturing; a graph is bound to its context's state and to the device-memory, input and output addresses; one execution context per captured graph, sharing memory through `setDeviceMemoryV2`; no default-stream or synchronous calls during capture | none: our capture already runs every size eagerly first (`gpu_nn/src/net/cuda/graph.rs`) |
| Engine compatibility | "Engine Compatibility" (11.x): `BuilderFlag::kVERSION_COMPATIBLE`, `kEXCLUDE_LEAN_RUNTIME`, `IRuntime::loadRuntime`, `setEngineHostCodeAllowed`; hardware compatibility levels | version-compatible (VC) engines run on the lean runtime; "version-compatible engines can be slower ... the lean runtime contains fewer operator implementations" (8.6 release notes: most networks within 10 %, one case 22 %) | none; measured in WT2 |
| Known issues | TensorRT 11.4.1 release notes (creating a context of a VC engine may segfault while resolving a matmul); 11.4.0 (capturing an engine with data-dependent shapes may fail with CUDA error 900); 11.1.0 (`compute-sanitizer` memcheck may report errors inside TensorRT) | each is a named test in section 9 | none |
| Mixed precision | NVIDIA Model Optimizer "AutoCast (ONNX)" guide: `convert_to_mixed_precision(..., low_precision_type="fp16", keep_io_types=True)`; a node stays FP32 when its inputs or outputs exceed `data_max` (default 512) on the calibration data, or an initializer exceeds `init_max` (65504); `nodes_to_exclude`, `op_types_to_exclude` | the FP16 engine is a strongly typed graph whose overflow-prone nodes stay FP32, decided at build time on public calibration photos | none |
| TF32 | TensorRT C++ API `BuilderFlag::kTF32` ("Allow (but not require) computations on tensors of type kFLOAT to use TF32 ... Enabled by default"); clearing it, or `NVIDIA_TF32_OVERRIDE=0`, disables it | product FP32 engines keep TF32; the rung-3 parity engines are built with it cleared | none |
| Rust crates surveyed (10 Dec 2026) | `baracuda-tensorrt` 0.1.0-alpha.263 (C++ vtable shim plus `libloading`; licence and TensorRT versions not stated); `kornia-tensorrt` (Apache-2.0, C shim plus bindgen, targets TensorRT 10.3 on Jetson, 11 commits, no release); `tensorrt-infer` 0.1.0 (one release, TensorRT up to 10.x); `trtx` (TensorRT-RTX only, "EXPERIMENTAL - NOT FOR PRODUCTION"); `tensorrt-rs` (TensorRT 5 to 7, abandoned); `ort` with its `tensorrt` feature (ONNX Runtime's execution provider: its own sessions, streams and memory, not our buffers) | the shape of the kornia and baracuda shims: a C header over the C++ classes, `createInferRuntime_INTERNAL` resolved at run time | none of them is maintained for TensorRT 11 with user-managed memory, our allocator and graph capture, so a thin shim of our own is justified (section 3.6) |
| Licence | the TensorRT Software License Agreement bundled in the 11.5.0.63 wheels (sha256 `64bd290f0251405f783ba1d2e155c500542be69795e51147a1d9f11a57bda8cc`, identical in the full and lean wheels), its Supplement §12.1; the BL-1 record (private) | section 7.2 | none |

## 3. The executor interface

### 3.1 Where the seam is

The seam is the family's run object, one level below the registry: `Sessions<D>` in `frame_engine/src/models/families.rs`.
Everything above it is shared and is not duplicated: the `gpu_sched` batcher, the runner thread per model
(`gpu_runtime::ModelRegistry`), the OOM shrink-and-retry rule (`gpu_runtime/src/unit.rs`), the arena lease
(`models/wired.rs` `Wiring::load`), the input hand-off by event (`gpu_nn::net::cuda::DeviceSource`), the metrics
(`models/metrics.rs`) and every branch (`InferCall` in, `OutputTensor`s out).

- **New `frame_engine/src/models/executor.rs`**: `enum Executor { Rust, TensorRt }`; `enum ExecutorChoice { Auto, Rust,
  TensorRt }` read from the settings (section 8); `fn resolve(family, model, choice, verdict, engine_status) ->
  Resolution { executor, reason }`; the verdict table `const VERDICTS: [(Family, Executor); 6]`, every entry `Rust` until
  a measured gate (section 9.4) flips it, with the row it rests on in a comment; `struct ExecutorSessions { rust:
  CudaSessions, trt: Option<TrtSessions>, choices }` implementing `Sessions<CudaDevice>` by calling the resolved
  executor's method. The registry and the branches never learn which executor ran.
- **New `frame_engine/src/models/trt/`**: `TrtSessions` (the TensorRT side of `Sessions`), one file per run kind:
  `detect.rs` (implements `DetectRun`), `rows.rs` (implements `RowsRun`, with `compact_rows` for SCRFD), `engine_dir.rs`
  (finds, checks and refuses engines, section 4.4), `mod.rs`.
- `CudaSessions` (`models/device.rs`) is not changed; `families.rs` builds `ExecutorSessions` instead of handing
  `CudaSessions` on directly. `engine/gpu_native.rs` opens the TensorRT library only when some family resolves to
  `tensorrt` (section 3.6).
- The executor is fixed at load: a loaded model never changes executor; a setting change takes effect at the next load
  (unload and load through the repository API, or a restart), as the precision settings do today.

### 3.2 The cut: the network in TensorRT, every rule around it in Rust

Each family's forward is split at one cut. **The trunk** (the convolutions, attention and every op before the cut) runs
in TensorRT. **The tail** (every op after the cut) is the same `gpu_nn` steps the `rust` executor runs, lowered from the
same program, so decode, top-k, NMS, rows-above reads and the L2 norm are the same kernels in both executors and stay
bit-identical given the same trunk outputs (rung 1 of 00_plan §7 keeps holding).

**Rule:** the cut is the input of the family program's first tail step, where the tail steps are `Dfl`, `BoxDecode`,
`AnchorDecode`, `Decode`, `Nms`, `ObbDecode`, `ObbNms`, `GlobalPool` of a classify head, the head `Softmax`, and the
final `L2Norm` (`gpu_nn/src/net/program.rs` enum `Step`). Everything TensorRT would need a plugin for (NMS: v0.7.0 used
`EfficientNMS`) is therefore ours, and no TensorRT plugin library ships.

| Family | Trunk in TensorRT ends at | Tail in `gpu_nn` |
|---|---|---|
| YOLO26, YOLO11, YOLOv8, YOLOv5u, plate detector (detect) | the per-level box and class maps of the head convolutions | DFL, box decode, top-k, NMS (or the one-to-one top-k of YOLO26), `[B,300,6]` rows |
| YOLOv5 anchor head | the per-level head maps | anchor decode, NMS |
| segment, pose, OBB, classify heads | the maps their first tail step reads | their tail steps (no product route; parity only) |
| SCRFD | the nine score, box and landmark maps | the rows-above compact read (lane v8-vp-facerows); anchors and NMS stay host Rust in `frame_engine` |
| ArcFace, PE image and crop, MobileCLIP image and text, PE text | the embedding before `L2Norm` | `L2Norm` |
| PP-OCR det | the probability map | none on the card (DB boxes and Clipper stay host Rust) |
| PP-OCR rec, plate reader | the logits | none on the card (CTC stays host Rust) |

The tail is lowered by a new function per family crate that emits the program from the cut on (YOLO:
`yolors/src/arch/tail.rs`); its input buffers are declared by a new `ProgramInput::Maps` variant in
`gpu_nn/src/net/program.rs` (the buffers the trunk fills, with shapes and dtype `f32`). The red-first test of the cut is
on the CPU: the host runner on `[trunk steps of the full program] + [lowered tail]` equals the host runner on the full
program, bit for bit, on the crate's fixtures.

### 3.3 Memory, streams and graphs: TensorRT gets our pointers

Per loaded model, `TrtSessions` builds one `TrunkSession` (new `gpu_nn/src/net/cuda/trunk.rs`):

- **Stream.** The session's own kernel runtime and stream from `CudaSessions::session_runtime()` (the same per-model
  stream the rust executor uses). TensorRT receives that stream's raw `CUstream` in `enqueueV3`. The context is the
  card's primary context, which TensorRT's statically linked CUDA runtime also uses; the runner thread binds it before
  any TensorRT call.
- **One arena, leased once.** `Wiring::load` leases the arena from the governor before anything is allocated, as for
  every family. Its layout: the session input (`DeviceInput`, `uint8 [max_batch][3][h][w]` per shape), the trunk outputs
  (each at a 256-byte aligned offset, `gpu_runtime::planner::ALIGNMENT` is 256), the tail program's activations (planned by
  `gpu_runtime::planner` as today), and TensorRT's scratch (`getDeviceMemorySizeForProfileV2`, the largest over the
  profiles). The arena size is computed from `engine.json` before the engine is deserialized (section 4.2) and checked
  against the deserialized engine afterwards (a mismatch refuses the load).
- **Weights.** TensorRT allocates the engine's weights itself. `IRuntime::setGpuAllocator` is given an allocator that
  calls back into Rust: each allocation is a `governor.lease_weights(model, bytes)` plus `DeviceBackend::alloc`, held for
  the engine's life; a refused lease returns null, deserialization fails, and the load is refused as over budget with the
  governor's arithmetic (`LoadError::Vram`). TensorRT weights are not shared through the `WeightStore` (an engine embeds
  its own), so PE image 336 and PE crop 224, two engines, hold their weights twice: the VRAM rows of WT2 show the cost.
- **Contexts.** One `IExecutionContext` per (shape, batch size) the session serves, each created with `kUSER_MANAGED` and
  given the same scratch range through `setDeviceMemoryV2`. They run one at a time on the one stream, so sharing the range
  is the documented pattern. One optimisation profile per input shape (the detectors' three shapes; one for the others),
  `min 1, opt` the preferred size, `max` the model's `max_batch` from `config.pbtxt`.
- **Addresses.** `setTensorAddress` binds the input to `DeviceInput`'s address and each output to its trunk-output
  offset, once per context, before capture. The frame engine's slices are copied device to device into `DeviceInput`
  exactly as today (`run/device_input.rs`, with the `ready` and `consumed` events); binding TensorRT straight to the
  slice addresses is not possible with captured graphs, because a graph bakes its addresses.
- **Graphs.** For each (shape, batch): set the profile and the input shape, `enqueueV3` once eagerly (TensorRT's rule),
  then capture `[enqueueV3] + [tail launches] + [read-back into pinned staging]` as one graph with cudakit's
  `Gpu::capture_nonempty`, the same capture `CapturedSession` does. The batch sizes are `1..=max_batch`, as for the rust
  executor; bucketed sizes (plan 05 D2) only if the start bar B5 fails.
- **Read-back** reuses `run/readback.rs` and `run/rows_read.rs` unchanged.

`TrunkSession` holds no TensorRT type: it takes a `Trunk` trait object (`fn enqueue(&mut self, batch, shape, stream:
u64) -> Result<(), TrunkError>`, `fn scratch_bytes()`, `fn outputs()`) that `frame_engine` implements over `gpu_trt`.
This keeps `gpu_nn` free of FFI and lets the fake trunk of the tests (section 9.1) drive it.

### 3.4 Precision and overflow

The per-image FP32 rerun is replaced by what TensorRT offers, plus one runtime guard:

1. **Build time (the replacement).** The FP16 engine is built from an AutoCast mixed-precision ONNX
   (`keep_io_types=True`) calibrated on the public calibration set (the 64-photo COCO pin of DW1 for detectors, LFW crops
   for ArcFace, `coco_va_200` frames for PE and MobileCLIP, COCO-Text crops for OCR). Nodes whose values exceed
   `data_max` stay FP32. Because the cut is before the box decode, the pixel-space boxes that made Ultralytics raise
   `data_max` are never in the FP16 graph; each family keeps the default 512 unless its accuracy rows show a need, and a
   changed value is recorded in `engine.json` with the reason.
2. **Run time (the guard).** The tail's first launch of an FP16 TensorRT session marks an image whose trunk outputs hold a
   non-finite value (a new `exact` kernel in the `norm` area of `engine/kernels/op-nn-kernels`, one flag per image, read
   with the rows). A flagged image is rerun alone on the model's **FP32 engine** (TF32 allowed), which loads on the first
   flag (a governor lease; refused: that image fails with `JobError::OutOfMemory`, never an answer from infinities) and is
   counted in the existing `op_frame_engine_model_fp16_fallbacks` and `op_frame_engine_model_fp16_reruns`. The guard
   sees only the trunk outputs, not internal activations: an overflow that is squashed inside the trunk is caught by the
   accuracy bars, not by the flag. Both facts are written in the docs.
3. **Settings keep their meaning.** `OP_FRAME_ENGINE_YOLO_PRECISION` and `OP_FRAME_ENGINE_FACES_PRECISION` (after lane
   L-p: `auto`, `fp32`, `fp16`) choose the engine: `fp16` the AutoCast engine, `fp32` the FP32 engine with TF32. The
   strict FP32 engine (TF32 cleared) is built only by the parity tier for rung 3 (section 9.2), never installed.
4. **Batch independence.** TensorRT picks tactics per profile, so an image's output may differ between batch sizes. BI-1
   of 00_plan §7 (bit-identical between batch 1 and 8) therefore applies to the `rust` executor only; the TensorRT executor
   is held to rung 4 agreement at batch 1, 8 and the largest preferred size, and to run-to-run bit identity at a fixed batch
   (one graph, one tactic set) [U, measured in WT1].

### 3.5 Faults

- TensorRT reports through an `IErrorRecorder` implemented in the shim; every error becomes a typed `gpu_trt::TrtError`
  with TensorRT's code and text, and `Fault::Failed` for the unit. A failed `enqueueV3` or graph launch synchronizes the
  session stream before the call returns (the slot-release rule of `run_from_device_at`).
- A sticky CUDA error restarts the engine as today (00_plan §6.5); no TensorRT-specific path.
- A panic in a TensorRT callback never crosses the FFI boundary: every callback body is `catch_unwind`ed and answered
  with TensorRT's failure value.

### 3.6 FFI: the recommendation

**A thin C ABI shim of our own, compiled into a new `gpu_trt` crate, with the TensorRT headers vendored and the library
opened at run time.**

- `engine/crates/gpu_trt/shim/op_trt_shim.h` (plain C, about 25 functions over opaque handles: library version, runtime
  create and destroy with a logger, error recorder and allocator given as C function-pointer tables, deserialize, IO
  tensor list, profile shapes, device memory size per profile, context create `kUSER_MANAGED`, set profile, set input
  shape, set tensor address, set device memory, enqueue, engine stat, destroy calls) and `op_trt_shim.cpp`, which calls the
  C++ classes through the vendored headers. `build.rs` compiles it with the `cc` crate (pinned exact). The Rust side
  declares the C functions by hand in `src/ffi.rs` (about 25 declarations; `bindgen` would add libclang to every build for
  a header this small), all `unsafe` confined to `ffi.rs` and `library.rs`, each block with a `// SAFETY:` note.
- The headers (`NvInfer.h`, `NvInferRuntime.h`, `NvInferRuntimeBase.h`, `NvInferRuntimeCommon.h`, `NvInferImpl.h`,
  `NvInferLegacyDims.h`, `NvInferRuntimePlugin.h`, `NvInferPluginBase.h`, `NvInferVersion.h`, only those the runtime
  headers include) are copied unchanged from tag `v11.5` (commit `7fe18f085276e1e1dd1f872c5b6568143b31b57d`) into
  `gpu_trt/include/`, a header line naming the tag added as for Triton's protos; Apache-2.0, recorded in `ATTRIBUTION.md`.
  So the shim builds everywhere, CI included, with no TensorRT install and no link to `libnvinfer`.
- At start, `gpu_trt::Library::open(dir)` loads `libnvinfer_lean.so.11` or `libnvinfer.so.11` (which one: section 4.2,
  `runtime`) with `libloading` (workspace pin `=0.9.1`), resolves `createInferRuntime_INTERNAL`, `getInferLibVersion` and
  `getInferLibBuildVersion`, and refuses a library whose major and minor differ from the vendored header's (11.5), naming
  both. The shim receives the resolved `createInferRuntime_INTERNAL` pointer; it never links TensorRT.
- `gpu_trt` depends on `gpu_runtime` (the lease types and `ModelId`), `libloading`, `thiserror`, `tracing`; not on
  cudakit (it takes raw `u64` stream and device addresses). Layering: the existing `gpu_trt -> {gpu_runtime}` row; the
  `--crate-externals` rules already allow `libloading` outside family crates.
- **Why not `cxx`:** `cxx` bridges Rust and C++ types safely but still needs a C++ wrapper per method; TensorRT's API is
  virtual classes behind `mImpl` pointers, which `cxx` cannot bind directly, so it adds a build dependency without
  removing the wrapper. **Why not an existing crate:** section 2's survey; none supports TensorRT 11's user-managed memory,
  a custom allocator and capture with a maintained release. The decision is reopened if one does.
- `gpu_trt::fake` implements the same `TrtApi` trait as the shim-backed `Library`, so every rule above the FFI is tested
  without a card or a TensorRT library (the pattern of `gpu_runtime::fake`).

## 4. Engine lifecycle

### 4.1 Where an engine comes from: the same source as the safetensors

1. **The ONNX of the pinned source.** For each model, the publisher's checkpoint the converter already pins
   (`export/model_sources.py`, sha256) is exported to ONNX by the upstream exporter (YOLO: Ultralytics
   `YOLO(pt).export(format="onnx", dynamic=True)`; SCRFD and ArcFace: the upstream ONNX is the source; PE, MobileCLIP,
   PP-OCR and the plate reader: the v0.7.0 exporters, restored from tag `v0.7.0` under `export/trt/sources/`).
2. **The cut.** `onnx.utils.extract_model` (the ONNX library's documented extractor) keeps the graph from the input to
   the cut tensors of section 3.2. The cut map (ONNX tensor name to tail buffer, shape, dtype) is written by a function of
   the family's converter spec module, read-only use of `export/weights/*_spec.py`, never a second copy of the spec.
3. **The `uint8` prefix**, restored from `v0.7.0:export/uint8_input.py`: the engine takes the same planar `uint8` input
   the frame kernels write today and applies the model's own scale and mean in the graph.
4. **Identity proof.** ONNX Runtime CPU on the cut ONNX against the family's NumPy reference forward from our
   `model.safetensors` (`export/weights/*_numpy.py`) at the cut tensors, on the converters' two built-in public images,
   at the converters' bar (1e-4 relative). Fail: no engine. This proves the engine and the `rust` executor carry the same
   weights; `engine.json` records the checkpoint's sha256 (equal to `model.json`'s source sha256) and the cut ONNX's.
5. **Build** in the export image with the TensorRT Python API (as v0.7.0): AutoCast FP16 (or FP32), a strongly typed
   network, the profiles of section 3.3, `kTF32` kept (cleared only by `--strict-fp32` for the parity tier),
   `kVERSION_COMPATIBLE | kEXCLUDE_LEAN_RUNTIME` when the runtime is lean, a persistent timing cache per card and TensorRT
   version, an atomic write of `engine.plan` and `engine.json` together.

Weight-stripped engines refitted at load from our safetensors (`kSTRIP_PLAN`, `IRefitter`) were considered and not
adopted: they need a name map from ONNX initializers to our tensors and a second loader in the engine, while step 4 already
proves identity.

### 4.2 Files and the key

```text
models/<name>/<version>/model.safetensors, model.json        (unchanged)
models/<name>/<version>/trt/<key>/engine.plan, engine.json   (new; <key> = first 16 hex of the key digest)
${OP_MODEL_CACHE_DIR}/tensorrt/11.5.0.63/{lib,python,wheels}  (the fetched TensorRT wheels, section 7.1)
${OP_MODEL_CACHE_DIR}/tensorrt/timing/<cc>_<trt>.cache        (timing caches)
```

`engine.json` (schema 1; the Python writer and the Rust reader share one golden file,
`frame_engine/tests/golden/trt_engine_cases.json`, generated by `scripts/codegen/frame_engine_trt_goldens.py` as
`settings_cases.json` is):

| Field | Holds |
|---|---|
| `model`, `version`, `family` | repository name and version, family name of `Family` |
| `source_sha256`, `onnx_sha256`, `model_json_sha256`, `safetensors_sha256` | the identity of step 4 |
| `trt.version`, `trt.runtime`, `trt.version_compatible` | `"11.5.0.63"`, `"lean"` or `"full"`, bool |
| `card.compute_capability`, `card.name` | `"8.6"`, `"NVIDIA RTX A6000"` (from NVML on the build card) |
| `build.precision`, `build.tf32`, `build.autocast`, `build.optimization_level`, `build.calibration_sha256`, `build.tool` | `fp16` or `fp32`; bool; `data_max`, `init_max`, excluded nodes and the reason; level; sha256 of the calibration list; the git sha of `export/trt/` |
| `io.inputs`, `io.outputs`, `cut` | names, dtypes, shapes with `-1`; the cut map |
| `profiles` | per input shape `[h, w]`: min, opt, max batch; `device_memory_bytes` per profile |
| `plan_sha256`, `plan_bytes`, `weights_bytes` | the plan file; `getEngineStat(kTOTAL_WEIGHTS_SIZE)` |

The key digest is sha256 over the canonical JSON of `source_sha256`, `onnx_sha256`, `safetensors_sha256`, `trt`, `card`,
`build` and `profiles`. Two cards of different models on one host have different keys and live side by side.

### 4.3 Build at install and upgrade

- **What is built.** The engine binary says which engines its settings need: a new subcommand `op-frame-engine engines
  needed --model-dir /models` prints JSON lines (model, version, family, precision, shapes, max batch) for every model of
  the preload list (and, with `--all`, of the repository) whose family resolves to `tensorrt` or to `auto` with a
  `tensorrt` verdict; `op-frame-engine engines check` prints each engine's status (current, missing, stale with the field)
  and exits 0 only when every needed engine is current. One source of truth: the build never re-derives the verdicts,
  shapes or batch sizes.
- **Where.** A new compose service `engine-build` (profile `setup`, the export image, the GPU `${FRAME_ENGINE_GPU_ID}`, so
  the engine is built on the frame engine's card; mounts `./models` read-write and the TensorRT cache folder), run by a new
  model-setup step after the weights steps: `_ms_build_engines` runs `python /app/export/trt/build_engines.py
  --needed <the engine's JSON>`. A failed build fails that step, as a failed conversion does; under `auto` the engine
  then serves that family with `rust` and says so (section 4.4).
- **CLI.** `./openprocessor models engines [--rebuild]` runs the same two steps; `models repair` runs `engines check` and
  rebuilds what is missing or stale; `update` and `upgrade` run `engines check` after the image pull (a new engine image
  may carry a new TensorRT pin).
- **Install time and disk.** [U] measured in WT1 on the standard preload set: per engine build seconds, total minutes,
  bytes on disk. The v0.7.0 baseline is about 27 minutes for every plan [E, 00_plan B2]; DW1's detector plans were 8 to
  45 MB each at FP16 [E]. The bar (section 7.4): the default preload set builds in at most the v0.7.0 time on the A6000,
  and engines plus TensorRT cache take at most 4 GB per card model [P].

### 4.4 Refusing a stale engine (fail closed), and `auto`

`frame_engine/src/models/trt/engine_dir.rs` checks, in this order, and names both values in every refusal:

1. `engine.json` exists and parses at schema 1; `engine.plan` matches `plan_sha256`.
2. `model_json_sha256`, `safetensors_sha256` and `source_sha256` equal the loaded model's `model.json`.
3. The opened library's version equals `trt.version` exactly (build number included), and its kind equals `trt.runtime`
   (a lean library and a non-VC plan, or the reverse, is refused). VC forward compatibility is never relied on.
4. The card's compute capability and NVML name equal `card`.
5. `build.precision` is the precision the settings ask for.
6. The profiles cover every shape and every batch size `1..=max_batch` the session will serve.
7. After deserialization: the IO tensors equal `io` and `cut`, every IO tensor has a linear format, and
   `getDeviceMemorySizeForProfileV2` equals `profiles[].device_memory_bytes`.

What a failed check does depends on the choice:

| Choice for the family | Engine current | Engine missing or stale |
|---|---|---|
| `tensorrt` | TensorRT | the load is **refused** with the reason (`ModelStatus` and `/health` carry it); the start fails if the model is preloaded |
| `auto`, verdict `tensorrt` | TensorRT | `rust`, with the reason in the log once per load, in `ModelStatus`, and in `op_frame_engine_model_executor{model, executor, reason}` (a gauge of 1 per loaded model; reasons `chosen`, `verdict_rust`, `engine_missing`, `engine_stale`) |
| `auto`, verdict `rust` | `rust` | `rust` |
| `rust` | `rust` | `rust` |

A stale engine never runs. Under `auto` the `rust` executor answers instead: it is a gated executor that passes the same
bars against the same reference, not a guess; the reason is loud. Owner question 4 asks whether `auto` should refuse
instead.

### 4.5 GPU change and TensorRT upgrade

A card of another model or compute capability changes the key: `engines check` reports `stale: card`, the engine refuses
or falls back as above, and `models repair` (or the next `update`) builds new engines; old key folders are removed by
`build_engines.py --prune` after the new ones are current. A TensorRT version bump is a pin change in
`docker/tensorrt/tensorrt-pins.txt` and the engine image together (the vendored headers, the shim and the expected
version move in one commit), which makes every engine stale by design.

## 5. Families, in order

| Order | Family (`Family`) | Models | ONNX source | Plugins needed | Notes |
|---|---|---|---|---|---|
| 1 | Yolo, detect | `yolov11_small_trt_end2end`, `yolo26_small_trt`, `identity_text_detector`, promoted YOLO26/YOLO11/v8/v5u models | Ultralytics export of the pinned `.pt` | none (the cut is before top-k and NMS) | photo and video detector are one model; promoted models build at promotion in `model-export-worker` (same script) |
| 2 | Faces | `scrfd_10g_bnkps_uint8`, `arcface_w600k_r50_uint8` | the pinned insightface ONNX | none | SCRFD keeps its rows-above compact read on the card; the video faces path uses it |
| 3a | Pe, Clip | `pe_image_encoder`, `pe_crop_encoder`, `pe_text_encoder`, `mobileclip2_s2_image_encoder`, `mobileclip2_s2_text_encoder` | v0.7.0 exporters restored | none expected [U: the v0.7.0 PE ONNX had a rearrange shim, `v0.7.0:export/pe_rearrange_shim.py`] | text towers take `int32` token ids: `ProgramInput::Tokens` keeps its layout |
| 3b | Ocr | `paddleocr_det_trt_uint8`, `paddleocr_rec_trt_uint8` | v0.7.0 paddle2onnx path restored | none | the detector's shape buckets (`ppocr_rs::buckets`) become one profile per bucket |
| 3c | Plate | `identity_text_reader` | v0.7.0 exporter restored | none | tiny; adopt only if measured faster |
| later | SAM 3 | `op-segmenter` service | none today | [U] | only if the sam3rs gates and a measured share justify it; not planned here |
| none | YOLOv9, v10, v12 promoted | | | | refused with a reason (00_plan question 17), whatever the executor |

## 6. Video

The video service already calls the registry's detector and SCRFD sessions, so the TensorRT executor serves video with no
video code change: NVDEC decode, the `vprep` kernels writing `uint8` inputs, the cross-slot batcher, the tracker
(`gpu_track`), stills and the staged pipeline (06a D1) stay Rust; only the trunk of the two networks moves to TensorRT.
That is the DeepStream-class path: hardware decode, TensorRT inference and a GPU tracker in one process, with no
GStreamer and no `nvinfer`.

- The detectors' three input shapes (lane v8-vp-rect) are three profiles of one engine (section 3.3).
- The video gate (plan 05 §3.4: G-track, G-detect, G-speed, G-vram, truth rows on both clocks per 06a §1) runs with two
  native arms, `rust` and `tensorrt`, in the same build; its comparison with DeepStream stays private.
- **Route to retiring the DeepStream image:** when either native arm passes every row of the private gate, card P7.5
  (01_lane_cards) deletes `engine/video_engine/`, `docker/video-engine/`, the compose services `video-engine-0` and
  `video-engine-1`, the DeepStream export path (`export/fused_onnx.py`, `export/video_models.py`,
  `export/video_quantize.py`, the `video` group's DeepStream steps in `scripts/lib/model_setup.sh`), and
  `OP_VIDEO_DETECTOR_PRECISION`. `nvidia-modelopt` stays in the export image (it now builds the FP16 engines); its
  comment in `requirements-export.txt` changes in lane T2.

## 7. Image, licence and CVE scan

### 7.1 Recommendation: fetch the TensorRT runtime at install; ship no TensorRT bytes in our images

- **Frame-engine image:** gains only the shim (compiled into `op-frame-engine`, under 1 MB [P]) and the vendored headers'
  notice. No TensorRT library is copied into it. Budget row `frame_engine` in `scripts/release/image_budgets.tsv` moves by
  the measured build only (coordinator).
- **At install** a new step fetches NVIDIA's own wheels from NVIDIA's package index, pinned by version and sha256 in
  `docker/tensorrt/tensorrt-pins.txt` (`pip download --no-deps --only-binary=:all: --require-hashes`), unpacks them with
  `zipfile` into `${OP_MODEL_CACHE_DIR}/tensorrt/11.5.0.63/` (`lib/` for the runtime, `python/` for the builder's
  bindings), shows the TensorRT licence and records its acceptance in `.install/state.json` (the SAM 3 licence pattern of
  00_plan question 9). Compose mounts `lib/` read-only into the frame engine at `/opt/tensorrt/lib` and both folders into
  `engine-build`.
- **Runtime kind:** **lean** (`libnvinfer_lean.so.11`, 110,139,832 bytes with the VC plugin) if WT2 shows VC engines on
  the lean runtime within the TensorRT-against-TensorRT spread of the full runtime on plan photos/s (section 9.4), else
  **full** (`libnvinfer.so.11`, 825,086,672 bytes; no plugin library either way). The builder needs the full library and
  the card's builder resource at build time only; they stay in the cache folder, never in an image.
- **Why fetch rather than bake** [E, from the bundled SLA]: Supplement §12.1 grants distribution of "the libnvinfer and
  libnvinfer_plugin libraries" in binary form as a component of our product, and requires that our customers'
  distributions be "on terms at least as restrictive"; it does not name the lean runtime or the builder resources, and SLA
  restriction (xii) forbids use that makes the software subject to an open-source licence. Fetching NVIDIA's wheel on the
  user's machine distributes nothing of NVIDIA's from our images, keeps them small, and leaves the AGPL label true for
  everything we ship. The BL-1 record (private) found no benchmarking clause in the TensorRT SLA; its open gaps concern
  publishing stack-B figures, not this design.
- **If the owner prefers baking** (question 1): the lean runtime in the image adds 110,139,832 bytes to the
  `frame_engine` row (full: 825,086,672); the image is labelled as the owner decided for the Triton image (10 Dec):
  `org.opencontainers.image.licenses` covers our files with AGPL-3.0-or-later and names the NVIDIA components as under
  NVIDIA's terms, the SLA text ships at `/usr/share/doc/tensorrt/LICENSE.txt`, and the AGPL section 7 permission text for
  NVIDIA's libraries (00_plan P5.4) names TensorRT.

### 7.2 Dockerfiles

- `docker/frame-engine/Dockerfile`: the build stage already installs `g++` (for libjpeg-turbo), which `cc` uses for the
  shim; no new stage; the runtime stage stays `debian:trixie-slim` pinned by digest, non-root user `engine`, and adds
  nothing (libstdc++ is already present for libheif). `ENV OP_FRAME_ENGINE_TRT_LIB_DIR=/opt/tensorrt/lib` is the default
  the code also holds.
- The export image's Dockerfile target `export` is unchanged; `engine-build` puts the cache's `python/` on `PYTHONPATH`
  and its `lib/` on `LD_LIBRARY_PATH` through compose `environment`.

### 7.3 CVE scan scope

Trivy reads Debian packages and `Cargo.lock` only. Following the frame-engine Dockerfile's existing rule, the TensorRT
wheels are listed in a new CycloneDX file `docker/tensorrt/tensorrt.cdx.json` (purl `pkg:pypi/...@11.5.0.63` per wheel,
sha256) and scanned beside the image with `trivy sbom --severity HIGH,CRITICAL --exit-code 1`; the release checklist
(`docs/releases/RELEASE_CHECKLIST.md`) adds that line and a manual check of NVIDIA's product security bulletins for
TensorRT 11.5, since NVIDIA advisories may not reach the purl databases. One scan after all coding, changed images only
(owner, 6 Dec).

### 7.4 Bars B1 and B2, restated [P]

- **B1:** the frame-engine image stays at most 750 MB with the TensorRT executor built in (no TensorRT bytes in it under
  the recommendation).
- **B2:** an install with `--executor rust` keeps B2 as written (no engine build). The default install fetches the
  TensorRT wheels once (about 46 MB compressed for lean; the builder set is larger [U]) and builds the needed engines once
  per card model and TensorRT version, within the time and disk bars of section 4.3.

## 8. Settings

Names follow the engine's `OP_FRAME_ENGINE_*` style (`models/config.rs`); three new variables, read with the other
native settings; a malformed value refuses the start, as every setting does.

| Variable | Values | Default | Meaning |
|---|---|---|---|
| `OP_FRAME_ENGINE_EXECUTOR` | `auto`, `rust`, `tensorrt` | `auto` | the executor of every family unless overridden |
| `OP_FRAME_ENGINE_EXECUTOR_FAMILIES` | comma list of `family=value`, family one of `yolo`, `faces`, `pe`, `clip`, `ocr`, `plate` (the `Family` names), value as above | unset | per-family overrides; an unknown family, a repeated family or a bad value refuses the start |
| `OP_FRAME_ENGINE_TRT_LIB_DIR` | absolute path | `/opt/tensorrt/lib` | where the TensorRT runtime library is opened; needed by host-run tests and the wave rigs |

`auto`: a family runs on `tensorrt` when its verdict (`VERDICTS` in `models/executor.rs`) is `tensorrt` and a current
engine exists, else on `rust` (section 4.4). The installer flag `--executor auto|rust|tensorrt` writes
`OP_FRAME_ENGINE_EXECUTOR` to `.env`; `rust` also skips the TensorRT fetch and the engine build. The `env.template` block
of the frame engine gains the three lines with this text; the docs-site model page explains the choice.

## 9. Tests

### 9.1 Offline (lanes; CPU only)

| Test | Lane | Red first against |
|---|---|---|
| `gpu_trt`: the shim compiles against the vendored headers; the library loader refuses a library of another major or minor version, and a missing symbol, naming both | T1 | a stub loader that accepts everything |
| `gpu_trt::fake`: deserialize, IO list, profile shapes, contexts, the allocator callback refusing a lease makes deserialization fail with `LoadError::Vram`, the error recorder maps codes, a panicking callback returns TensorRT's failure | T1 | stubs |
| `gpu_nn`: a `ProgramInput::Maps` program validates and plans; host run of trunk plus lowered tail equals the full program bit for bit (YOLO fixtures, every head kind) | T3a | `lower_tail` returning the full program |
| `gpu_nn`: `TrunkSession` with a fake `Trunk` on the fake device: arena layout (256-byte alignment of every trunk output), one context per (shape, batch), refusal of a batch outside the profiles | T3a | stubs |
| `engine.json` round trip and every refusal of section 4.4 (one case per field, both values in the text), shared golden file Python to Rust | T2 (writer), T3b (reader) | a reader that accepts any file |
| executor resolution: every row of the section 4.4 table, settings parsing (golden `settings_cases.json`) | T3b | `resolve` returning `Rust` |
| `TrtSessions` over the fake: a stale engine under `tensorrt` refuses the load; under `auto` serves `rust` with the reason and the gauge; the FP16 non-finite flag reruns only the flagged image on the FP32 engine and counts it | T3b | stubs |
| `export/trt`: the key, atomic placement, `--prune` keeps current keys, the cut on a tiny ONNX made with `onnx.helper`, the `uint8` prefix against NumPy, the identity proof refusing a mismatched ONNX, the pins refusing a wrong hash | T2 | stubs |
| installer: the new steps in dry-run order, `--executor rust` skips them, `engines check` failure fails `models repair` | T4 | the old step list |
| layering: `gpu_trt` row real, `libloading` allowed for `gpu_trt` only among `gpu_*` crates that need it, family crates still refused | T1 | a planted wrong edge |

### 9.2 The coordinator's waves (GPU, untimed; GPU 2, under the shared host lock)

Each lane lists these as "pending wave run".

- **T1 device legs:** build a tiny public conv ONNX (`gpu_trt/tests/fixtures/tiny.onnx`) on the card; deserialize, enqueue
  on a cudakit stream, capture `enqueueV3` in a graph and replay, outputs equal to ONNX Runtime; two contexts on one profile
  sharing scratch; lean runtime with a VC engine and full runtime with a non-VC engine; the 11.4.1 VC context issue tried
  on a matmul network.
- **Parity per family** (bars of 00_plan §7 as waves 1 and 1b applied them, 02_sources §E, "G1" and "G1b"): rung 3 with the
  strict FP32 engine (TF32 cleared) against the frozen ONNX Runtime golden at the cut and after the tail; rung 4 of the
  FP16 and FP32 (TF32) engines against the `rust` executor and against v0.7.0 (stack B) on the same photos; run-to-run bit
  identity at a fixed batch; batch 1 against 8 reported (section 3.4).
- **COCO mAP equality:** COCO val2017, 5,000 photos, plan 05 D1's bars for the TensorRT executor: mAP50-95 within 0.3
  point of our FP32 run and of stack B, agreement at IoU 0.9 at least 0.98, the MLPerf 99 % rule, and the fallback counter's
  delta 0 over the run. Faces: WIDER FACE AP, LFW, CALFW, CPLFW; embeddings: retrieval recall and min cosine 0.999; OCR:
  COCO-Text strict F1 (00_plan §9.3).
- **Engine-cache refusal on the card:** an engine built on GPU 0 (A6000) loaded on GPU 1 (3080 Ti, same compute capability,
  another name; only with its owner's all-clear) is refused by name; a plan with one byte changed is refused by sha.
- **Sanitizer:** `compute-sanitizer` memcheck and racecheck on the short sets; a report inside TensorRT is recorded against
  the 11.1.0 known issue, a report in our tail kernels or the shim fails.

### 9.3 Timed rows (quiet windows, GPU 0 exclusive holds, plan 05 §5.4 protocol)

- **WT2 (about 5 holds, after T3b and T8 merge):** L3 model rows at batch 1, 8, 16, 32, 64 per detector and the faces:
  `rust` and `tensorrt` through `op-frame-engine bench-model` (lane T8; graph replay timed by events, the DW1 method) and
  the same engine through `trt_arm.py`, so in-process TensorRT is shown to add nothing to TensorRT alone; lean (VC) against
  full; L1 plan F photos/s with each executor (the same image, only the setting differs) and stack B; VRAM per family
  (weights, scratch, contexts) against B4.
- **BW and VG (plan 05 §6.4 job 10):** every family's speed rule with both executors; plans F, C and full photos/s; video
  frames/s and video hours per wall hour at 1, 6 and 16 slots, with `rust` and `tensorrt` arms; the truth rows on both
  clocks; VRAM per slot. ABAB, paired ratios and intervals as plan 05 §5.4.

### 9.4 Verdicts

A family's verdict flips to `tensorrt` (lane T10 edits `VERDICTS`, citing the rows) when **both** its GPU ms per batch at
the preferred size and its plan's photos/s (video: hours per wall hour) beat `rust` by more than the larger same-arm
spread, with every accuracy bar passed. A kernel-lane win (section 10) flips it back the same way. Lean replaces full when
its paired ratio interval against full includes no loss larger than the TensorRT-against-TensorRT spread.

## 10. Kernel work that continues (plan 05 L-g scope, widened)

The `rust` executor keeps improving, judged against the TensorRT arm in the same pipeline; `auto` picks it wherever it
wins. Lane L-g (plan 05 §6.2 files, carded after WT2's per-kernel table) owns, in this order:

1. **A TF32 tensor-core FP32 path** (`mma.sync` with `.tf32` operands on compute capability 8.0 and newer) as the product
   FP32, judged by D1's accuracy bars like FP16; strict FP32 stays the rung-3 reference path.
2. **Fused epilogues:** convolution plus bias plus SiLU plus residual add in one kernel, then the FP16 residual stream (D4).
3. **`cp.async` multistage pipelining** of the implicit-GEMM convolution (sm_80 and newer).
4. **Tile autotuning** per card, persisted and keyed by layer shape (`gpu_nn/src/net/tune.rs`).
5. **Depthwise convolution** kernels where the families use them.
6. **INT8**: research only, after the above (PE INT8 failed every vector gate, #213).

Each change: a rung-2 row with its planted defect, BI-1, FP16 within the derived bound; the coordinator builds the kernels.

## 11. Lane cards

Rules: 01_lane_cards "Rules for every lane" and 06a §1 apply (docs first, red first, light checks only, own worktree under
`.claude/worktrees/<lane>`, the main checkout's `.venv`, own `CARGO_TARGET_DIR`, one commit per concern, hooks on, no GPU,
kernel builds by the coordinator, bounded waits, no `pkill` or `pgrep -f`). Rust tests: `scripts/dev/native_cargo.sh cargo
test -p <crate> --locked`; Python: `.venv/bin/python -m pytest <files> -v`. Every hand-back answers the corner-cut
checklist:

1. Which test went red first, on which commit, and how did it fail?
2. Which docs pages (with versions) were read, and where are they cited?
3. Every file, symbol and setting named: checked with `rg` against the code?
4. Any deviation from the card: asked before coding?
5. Anything outside the file list changed? (Must be no.)
6. Anything the card keeps deleted? Anything superseded left behind?
7. Any test bent to pass, skipped, or weakened?
8. Which GPU rows are owed as "pending wave run"?

Model and effort per card; "after" lists merges that must land first. No two cards that can be open at once share a file.

### T1 `v8-trt-ffi`: the `gpu_trt` crate (Opus, high). After: none.
- **Files:** new `engine/crates/gpu_trt/**` (`Cargo.toml`, `README.md`, `build.rs`, `shim/op_trt_shim.{h,cpp}`,
  `include/*.h` vendored, `src/{lib,ffi,library,runtime,engine,context,allocator,errors,fake}.rs`, `tests/{library,fake,
  allocator}.rs`, `tests/fixtures/tiny.onnx` with its generator script in `tests/fixtures/`); `engine/Cargo.toml` (member,
  `cc` pin); `engine/Cargo.lock`; `engine/deny.toml` only if `cc`'s licence needs it; `scripts/codegen/check_layering.py`
  (`gpu_trt` out of `PLANNED_CRATES` into a real row); `tests/codegen/test_check_layering.py`; `ATTRIBUTION.md` (the
  vendored headers).
- **API:** `Library::open(dir, RuntimeKind)`, `Runtime::new(&Library, Allocator, Logger)`, `Engine::deserialize`,
  `Engine::{io_tensors, profiles, device_memory_for_profile, total_weights}`, `Context::new_user_managed`,
  `Context::{set_profile, set_input_shape, set_tensor_address, set_device_memory, enqueue}`, trait `TrtApi` over all of
  it, `fake::FakeTrt`.
- **Done when:** section 9.1 rows of T1 green; clippy, `cargo doc`, `cargo deny`, layering hooks green; device legs of 9.2
  listed pending.

### T2 `v8-trt-build`: ONNX cut, engine build, `engine.json`, TensorRT fetch (Sonnet, high; Opus review of the key and the refusals). After: none.
- **Files:** new `export/trt/{__init__,onnx_cut,uint8_input,build_engines,engine_key,calibration}.py`, new
  `export/install_tensorrt.py`, new `docker/tensorrt/tensorrt-pins.txt`, new
  `scripts/codegen/frame_engine_trt_goldens.py` and its output `engine/crates/frame_engine/tests/golden/trt_engine_cases.json`,
  `requirements-export.txt` (the ModelOpt comment only), new `tests/export/{test_trt_engine_key,test_build_engines,
  test_onnx_cut,test_install_tensorrt}.py`. YOLO sources only here (`export/trt/sources/yolo.py`); reads
  `export/weights/yolo_spec.py` and `yolo_numpy.py` without editing them.
- **Library:** ONNX `onnx.utils.extract_model`; ModelOpt AutoCast guide (0.48.0); TensorRT 11.5 Python API (`Builder`,
  `IBuilderConfig`, `OnnxParser`, timing cache, `BuilderFlag.VERSION_COMPATIBLE`, `EXCLUDE_LEAN_RUNTIME`, `TF32`); pip
  "Secure installs" (`--require-hashes`).
- **Done when:** 9.1 rows of T2 green; ruff and mypy on touched files; the build of a real engine listed pending wave run.

### T3a `v8-trt-trunk`: tail lowering and the trunk session (Sonnet, high; Opus review before merge). After: v8-yolo-p6.
- **Files:** `gpu_nn/src/net/program.rs` (`ProgramInput::Maps`), new `gpu_nn/src/net/cuda/trunk.rs` and
  `trunk/` submodules, `gpu_nn/src/net/cuda/mod.rs` (exports), `gpu_nn/src/net/cuda/graph.rs` (only a capture entry point
  `TrunkSession` can call, if one is needed; asked first), new `gpu_nn/tests/trunk.rs`; new `yolors/src/arch/tail.rs`,
  `yolors/src/arch/mod.rs` (export), new `yolors/tests/tail.rs`; the non-finite flag kernel: new
  `engine/kernels/op-nn-kernels/src/norm/finite.rs`, `engine/kernels/op-nn-kernels/src/norm/mod.rs` (module line),
  `gpu_nn/src/kernels/norm.rs` (launcher), `gpu_nn/src/reference/norm.rs` (host reference), new
  `gpu_nn/tests/numerics_finite.rs`, its `exact` row in `engine/kernels/tolerances.toml` (the generated set is the
  coordinator's).
- **Keep:** `PrecisionSessions`, `CapturedSession` and the rust executor's behaviour unchanged.
- **Done when:** 9.1 rows of T3a green; device legs pending.

### T3b `v8-trt-exec`: the executor in the frame engine (Opus, high). After: T1, T2, T3a, v8-yolo-auto (L-p).
- **Files:** new `frame_engine/src/models/executor.rs`, new `frame_engine/src/models/trt/{mod,detect,rows,engine_dir}.rs`
  and their tests, `frame_engine/src/models/{families,config,metrics,mod}.rs`, `frame_engine/src/engine/gpu_native.rs`,
  `frame_engine/src/settings.rs` (the refusal tests), `frame_engine/tests/golden/settings_cases.json` and its generator,
  `frame_engine/src/main.rs` (subcommands `engines needed` and `engines check`), `frame_engine/Cargo.toml` (`gpu_trt`),
  `scripts/codegen/check_layering.py` (`frame_engine -> gpu_trt` is already allowed; no edit expected), `env.template` (the
  three lines), `docs-site/docs/getting-started/model-export.mdx`.
- **Done when:** 9.1 rows of T3b green; YOLO rungs 3 and 4 and the COCO rows listed pending wave run.

### T4 `v8-trt-install`: fetch, build step, compose, CLI (Sonnet, medium). After: T2, T3b.
- **Files:** `scripts/lib/model_groups.sh`, `scripts/lib/model_setup.sh` (steps `tensorrt_fetch`, `engines_build`),
  `scripts/lib/env_generator.sh`, `setup-openprocessor.sh` (`--executor`), `openprocessor` and the `scripts/lib/cli_*.sh`
  file that holds `models` (found with `rg`), `docker-compose.yml` (service `engine-build`; the frame engine's
  `/opt/tensorrt/lib` mount), `docker-compose.dev.yml` if it repeats either, `INSTALLATION.md` (the executor and licence
  step), and the matching tests under `tests/` (found with `rg model_setup`).
- **Done when:** dry-run order test, `--executor rust` skip test, compose config test green; a real install on the card is
  the wave's.

### T5 `v8-trt-image`: image, SBOM, release checklist (Sonnet, medium). After: T1, T4.
- **Files:** `docker/frame-engine/Dockerfile` (comment block, `ENV OP_FRAME_ENGINE_TRT_LIB_DIR`),
  `docker/frame-engine/vendored-c-libraries.cdx.json` (the shim's headers), new `docker/tensorrt/tensorrt.cdx.json`,
  `docs/releases/RELEASE_CHECKLIST.md`. The budget value in `scripts/release/image_budgets.tsv` is the coordinator's, from a
  measured build.
- **Done when:** hadolint and the image-key tests green; the build, footprint and Trivy rows are the wave's.

### T6 `v8-trt-faces` (Sonnet, high). After: T3b.
- **Files:** new `export/trt/sources/faces.py`; new `faces_rs/src/scrfd/tail.rs` and its line in
  `faces_rs/src/scrfd/mod.rs` only if SCRFD's tail is more than the rows-above read (asked first); `frame_engine/src/models/trt/faces.rs` (new), new `tests/export/test_trt_faces_sources.py`.
- **Done when:** offline cut and identity tests green; WIDER FACE, LFW, CALFW, CPLFW and the video face rows pending.

### T7 `v8-trt-encoders` (Sonnet, high). After: T3b. Parallel with T6.
- **Files:** new `export/trt/sources/{pe,mobileclip,ppocr,plate}.py` (restored from tag `v0.7.0` with their tests ported),
  new `frame_engine/src/models/trt/{embed,ocr}.rs`, new `tests/export/test_trt_encoder_sources.py`.
- **Done when:** offline tests green; embedding, OCR and plate rows pending.

### T8 `v8-trt-bench` (Sonnet, medium). After: T3b.
- **Files:** new `frame_engine/src/bench_model.rs`, `frame_engine/src/main.rs` (subcommand `bench-model --model <name>
  --executor rust|tensorrt --inputs <pin>.f32 --batches ...`, printing the rows of `yolors::exec::bench`),
  `scripts/research/bench3/` stack-C arm `tensorrt` (the files found with `rg`), their tests.
- **Done when:** offline tests of the row format and the arm green; WT2 is the coordinator's.

### T9 `v8-trt-video` (Sonnet, medium). After: 06a D1 (v8-vp-stages), T3b, T6.
- **Files:** `frame_engine/tests/video_rig/**`, `frame_engine/tests/video_gate_device.rs` (an executor arm per run).
- **Done when:** the rig compiles with both arms; the video gate runs are the coordinator's.

### T10 `v8-trt-docs` (Haiku for the mechanical parts, Sonnet for architecture). After: WT2 (verdicts), owner answers.
- **Files:** `docs/VISION_AND_GOALS.md` (the v0.8.0 paragraph), `docs/design/v080_rust/00_plan.md` (§1 B1, B2; §4.1 the
  `gpu_trt` row; §5; §8), `docs/design/v080_rust/01_lane_cards.md` (P6.T replaced by a pointer here),
  `docs/design/README.md`, `docs/ARCHITECTURE.md`, `docs-site` engine and model pages, `ATTRIBUTION.md` (TensorRT row, the
  AGPL section 7 permission draft shown to the owner), `CHANGELOG.md`, and `VERDICTS` in `models/executor.rs` with the
  rows each verdict rests on.
- **Done when:** `.venv/bin/python scripts/docs/check_docs_vs_code.py` green.

**Order.** T1, T2 now (disjoint from every running lane). T3a when v8-yolo-p6 merges. T3b when T1, T2, T3a and L-p have
merged. Then T4, T6, T7, T8 in parallel (disjoint), T5 after T4, T9 after D1. Wave WT1 after T3b (YOLO), again after T6
and T7. WT2 after T8. T10 last. L-g continues on its own start conditions (plan 05 §6.2).

## 12. Coordinator jobs, in order

| # | When | What |
|---|---|---|
| 1 | now | ask the owner section 14's questions; brief T1 and T2 |
| 2 | v8-yolo-p6 merged | brief T3a |
| 3 | T1, T2, T3a, L-p merged | brief T3b; fetch the pinned TensorRT wheels into the main checkout's `artifacts_local/` for the wave rigs |
| 4 | T3b merged | wave WT1 (YOLO): T1 device legs, YOLO rungs 3 and 4, COCO mAP, refusal on the card, sanitizer; brief T4, T6, T7, T8 |
| 5 | T6, T7 merged | wave WT1 again for faces, encoders, OCR, plate |
| 6 | T8 merged | window WT2 (section 9.3) |
| 7 | WT2 done | verdicts; lean or full; brief T10; card L-g from WT2's per-kernel table |
| 8 | D1, T9 merged | the video gate's two native arms in VG; P7.5 when it passes |

## 13. Risks

| Risk | Likelihood | Response |
|---|---|---|
| A VC engine on the lean runtime crashes at context creation (11.4.1 known issue) or is slower | medium | the T1 leg on a matmul network; WT2 lean-against-full row; full runtime is the fallback, owner question 2 |
| TensorRT activation memory at large batches breaks B4 (2.4 GB reported at batch 64 for YOLO26 s FP16) | high | max batch and profiles per family from the WT2 VRAM rows; the governor refuses a load that does not fit |
| PE image and crop engines hold their weights twice | certain | measured in WT2; a two-profile single engine is tried if the VRAM bar fails |
| Many contexts per model slow the start (B5) | medium | measured in WT1; bucketed batch sizes (plan 05 D2) only on a B5 failure |
| Capture of `enqueueV3` fails for a family (data-dependent shapes) | low (the cut removes NMS and top-k) | the T1 leg; such a family stays `rust` |
| FP16 overflow inside the trunk escapes the output guard | low | AutoCast keeps large nodes FP32; COCO and family accuracy bars; fallback counter delta 0 |
| Stored vectors differ slightly between executors | certain, small | both executors pass min cosine 0.999 against the same reference; the executor is visible in `ModelStatus` |
| Redistribution terms of NVIDIA's libraries | medium | fetch at install (section 7.1), owner question 1 |
| A TensorRT upgrade changes behaviour | medium | exact pin; every engine stale on a bump; the wave reruns the family rows |
| Sanitizer noise from TensorRT (11.1.0 known issue) | certain | recorded against the issue; our kernels must stay clean |

## 14. Owner questions (recommendation first; the plan proceeds on it unless marked blocking)

1. **Where the TensorRT runtime comes from.** *Recommended:* fetched at install from NVIDIA's package index (pinned,
   licence shown and recorded), never baked into our images: no NVIDIA bytes redistributed, frame-engine image unchanged in
   size. Alternative: bake the lean runtime (+110 MB) or the full one (+825 MB) into the frame-engine image, labelled as for
   the Triton image. **Blocking for T4 and T5** (T1 to T3b proceed).
2. **Lean or full runtime.** *Recommended:* lean with version-compatible engines if WT2 shows it within the TensorRT
   spread of full, else full.
3. **Default install builds engines.** *Recommended:* yes, for the families whose verdict is `tensorrt`; `--executor rust`
   gives the light install with no fetch and no build. Bar B2 is restated as in section 7.4.
4. **`auto` with a missing or stale engine.** *Recommended:* serve that family with `rust`, loudly (log, `ModelStatus`,
   gauge), and rebuild through `models repair`; explicit `tensorrt` refuses. Alternative: `auto` refuses too.
5. **Verdicts measured on the A6000 (sm_86) apply to every card** until another card class is measured. *Recommended:*
   yes.

## 15. Sources (read 10 Dec 2026)

- TensorRT 11.x documentation: "Migrating from TensorRT 10.x to 11.x",
  https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x.html; "C++ Migration Patterns",
  https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-c-api-patterns.html; "Optimizing
  TensorRT Performance" (CUDA Graphs), https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/performance/optimization.html;
  "Engine Compatibility", https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html;
  "Precision Control", https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/precision-control.html;
  release notes 11.1.0, 11.4.0, 11.4.1,
  https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/release-notes-11/11.4.1.html.
- TensorRT headers, tag `v11.5`, https://github.com/NVIDIA/TensorRT/tree/v11.5/include (Apache-2.0).
- NVIDIA Model Optimizer, "AutoCast (ONNX)", https://nvidia.github.io/Model-Optimizer/guides/8_autocast.html; Ultralytics
  PR 27086 (`data_max` and the detect head), https://github.com/ultralytics/ultralytics/pull/27086.
- Rust crates: https://docs.rs/baracuda-tensorrt/latest/baracuda_tensorrt/, https://github.com/kornia/tensorrt-rs,
  https://lib.rs/crates/tensorrt-infer, https://docs.rs/trtx, https://github.com/mstallmo/tensorrt-rs.
- PyPI JSON of `tensorrt-lean-cu13-libs` 11.5.0.63, https://pypi.org/pypi/tensorrt-lean-cu13-libs/11.5.0.63/json, and the
  wheel's bundled `LICENSE.txt` (TensorRT SLA with Supplement §12).
- In the repository: plan 05 §2, §4, §5 and §6; plan 06a §1 and §2; 00_plan §4 to §10; `git show v0.7.0:export/`.

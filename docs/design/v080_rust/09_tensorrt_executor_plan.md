# v0.8.0 plan 09: the TensorRT executor inside the Rust frame engine

Status: **built. Built: the TensorRT executor lanes, merged. Open: none.** Written 10 Dec 2026 on `int/v080` at `1c26b2a5ca` from the owner's decision
of 10 Dec 2026, revised the same day with the owner's answers to section 14 (full runtime baked into our image, TensorRT
the install default, `auto` preferring TensorRT on every card). A fresh implementation agent executes it from this file plus the files it names. Paths are under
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
| Engine compatibility | "Engine Compatibility" (11.x): `BuilderFlag::kVERSION_COMPATIBLE`, `kEXCLUDE_LEAN_RUNTIME`, `IRuntime::loadRuntime`, `setEngineHostCodeAllowed`; hardware compatibility levels | not used now: engines are version-locked and run on the full runtime. Version-compatible engines on the lean runtime are a later option (section 7.5): "version-compatible engines can be slower ... the lean runtime contains fewer operator implementations" (8.6 release notes: most networks within 10 %, one case 22 %) | none |
| Known issues | TensorRT 11.4.1 release notes (creating a context of a VC engine may segfault while resolving a matmul); 11.4.0 (capturing an engine with data-dependent shapes may fail with CUDA error 900); 11.1.0 (`compute-sanitizer` memcheck may report errors inside TensorRT) | each is a named test in section 9 | none |
| Mixed precision | NVIDIA Model Optimizer "AutoCast (ONNX)" guide: `convert_to_mixed_precision(..., low_precision_type="fp16", keep_io_types=True)`; a node stays FP32 when its inputs or outputs exceed `data_max` (default 512) on the calibration data, or an initializer exceeds `init_max` (65504); `nodes_to_exclude`, `op_types_to_exclude` | the FP16 engine is a strongly typed graph whose overflow-prone nodes stay FP32, decided at build time on public calibration photos | none |
| TF32 | TensorRT C++ API `BuilderFlag::kTF32` ("Allow (but not require) computations on tensors of type kFLOAT to use TF32 ... Enabled by default"); clearing it, or `NVIDIA_TF32_OVERRIDE=0`, disables it | product FP32 engines keep TF32; the rung-3 parity engines are built with it cleared | none |
| Rust crates surveyed (10 Dec 2026) | `baracuda-tensorrt` 0.1.0-alpha.263 (C++ vtable shim plus `libloading`; licence and TensorRT versions not stated); `kornia-tensorrt` (Apache-2.0, C shim plus bindgen, targets TensorRT 10.3 on Jetson, 11 commits, no release); `tensorrt-infer` 0.1.0 (one release, TensorRT up to 10.x); `trtx` (TensorRT-RTX only, "EXPERIMENTAL - NOT FOR PRODUCTION"); `tensorrt-rs` (TensorRT 5 to 7, abandoned); `ort` with its `tensorrt` feature (ONNX Runtime's execution provider: its own sessions, streams and memory, not our buffers) | the shape of the kornia and baracuda shims: a C header over the C++ classes, `createInferRuntime_INTERNAL` resolved at run time | none of them is maintained for TensorRT 11 with user-managed memory, our allocator and graph capture, so a thin shim of our own is justified (section 3.6) |
| Licence | the TensorRT Software License Agreement bundled in the 11.5.0.63 wheels (sha256 `64bd290f0251405f783ba1d2e155c500542be69795e51147a1d9f11a57bda8cc`, identical in the full and lean wheels), its Supplement §12.1; the BL-1 record (private) | section 7.1 | none |

## 3. The executor interface

### 3.1 Where the seam is

The seam is the family's run object, one level below the registry: `Sessions<D>` in `frame_engine/src/models/families.rs`.
Everything above it is shared and is not duplicated: the `gpu_sched` batcher, the runner thread per model
(`gpu_runtime::ModelRegistry`), the OOM shrink-and-retry rule (`gpu_runtime/src/unit.rs`), the arena lease
(`models/wired.rs` `Wiring::load`), the input hand-off by event (`gpu_nn::net::cuda::DeviceSource`), the metrics
(`models/metrics.rs`) and every branch (`InferCall` in, `OutputTensor`s out).

- **New `frame_engine/src/models/executor.rs`**: `enum Executor { Rust, TensorRt }`; `enum ExecutorChoice { Auto, Rust,
  TensorRt }` read from the settings (section 8); `fn resolve(family, model, choice, verdict, engine_status) ->
  Resolution { executor, reason }`; the verdict table `const VERDICTS: [(Family, Executor); 6]`, every entry `TensorRt` (owner,
  10 Dec: TensorRT is expected to be at least as fast on every card) until a measured row on the A6000 (section 9.4) sets
  a family to `Rust`, with the row it rests on in a comment; `struct ExecutorSessions { rust:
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
  every family. Its layout: the trunk outputs (each at a 256-byte aligned offset,
  `gpu_runtime::planner::ALIGNMENT` is 256, and each bound by the map it declares, not by position), the tail program's
  activations (planned by `gpu_runtime::planner` as today), and TensorRT's scratch (`getDeviceMemorySizeForProfileV2`, the
  largest over the profiles) at a **512-byte** aligned offset: `setDeviceMemoryV2` asks for the card's CUDA memory alignment
  property (`cudaGetDeviceProperties()`, `textureAlignment`; TensorRT 11.5 answers "memory must be aligned on 512 byte
  boundary"), twice what `setTensorAddress` asks of a tensor. `gpu_runtime::planner::CONTEXT_MEMORY_ALIGNMENT` is 512; the
  arena itself starts at a `cuMemAlloc` address (a multiple of 512, checked when the contexts are bound) and a card that
  reports another alignment refuses the load. A context given an allocation of its own is always aligned, so only a layout
  that places scratch at an offset of a shared arena shows the rule (`frame_engine/tests/trt_preload_device.rs`). The session input (`DeviceInput`, `uint8 [max_batch][3][h][w]` per shape) is its own
  allocation beside the arena, as for the rust executor, so the hand-off by event (`run/device_input.rs`) is unchanged;
  the lease covers `TrunkLayout::device_bytes(guard)`: the arena, the input, one byte for the tail's empty input and, with
  the guard, one `u32` flag per image. The arena size is computed from `engine.json` before the engine is deserialized (section 4.2) and checked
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
  then capture `[enqueueV3] + [non-finite guard] + [tail launches]` as one graph with cudakit's
  `Gpu::capture_nonempty`, the same capture `CapturedSession` does. The batch sizes are `1..=max_batch`, as for the rust
  executor; bucketed sizes (plan 05 D2) only if the start bar B5 fails.
- **Read-back** reuses `run/readback.rs` unchanged and follows the replay (it is not inside the graph); the guard's flags
  come down in the same pinned download as the rows, one wait. The compact rows-above read (`run/rows_read.rs`) is added to
  `TrunkSession` by card T6, which SCRFD needs.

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
   **The one-network families take the same choice** (lane `v8-enc-fp16`): `OP_FRAME_ENGINE_ENCODER_PRECISION` for PE and
   the MobileCLIP image tower and `OP_FRAME_ENGINE_OCR_PRECISION` for the PP-OCR detector and recogniser and the plate
   reader (`auto`, `fp32`, `fp16`; `auto` is FP16 from compute capability 8.0). `OP_FRAME_ENGINE_PE_PRECISION` keeps its
   own meaning, the matmul math of the `rust` executor (`auto`, `fp32`, `tf32`), so it is not reused. `needed` asks for the
   FP16 and the FP32 engine of these families under `auto` and `fp16`, exactly as for the trunk; the build is the same
   AutoCast bake on the family's own calibration input (PE and MobileCLIP at their square side, the detector at the
   first served side, the recogniser at 48 rows by the first width bucket), at the default `data_max` of 512: a family
   gets its own value only when its accuracy rows (below) show the need, recorded in `engine.json` with the reason.
   The load follows the trunk's rules: the FP16 engine runs with the guard and the FP32 engine is the rerun; a missing
   or stale FP16 engine under `auto` serves the FP32 engine (or `rust` when there is none) with the reason in the log
   and the gauge; a named `fp16` is refused instead under `tensorrt`, and under `auto` it is served by the `rust` executor,
   which has the FP16 forms (lane `v8-fp16-wire`). **On the `rust` executor** the card's sessions apply one rule
   (`RowsPrecisions::on_rust`): `auto` at compute capability 8.0 or newer runs PE, the MobileCLIP image tower, the plate
   reader and the OCR detector FP16 and the OCR recogniser FP32 (its FP16 form reads 97.98 % of lines the same, bar 99 %,
   not met); `auto` below 8.0 runs everything FP32; a named `fp16` runs every network that has an FP16 form FP16, the
   recogniser included, and a card below 8.0 refuses with a sentence naming the setting and the card; `fp32` is the
   unchanged exact forward. The text towers stay FP32 under every setting. The reruns reach the same two counters. The guard and the rerun are the trunk's own: one flag per
   image from the `norm` area, `Reruns` over the FP32 engine, the same two counters. The recogniser's best-class read
   (`run_best_from_device`) reads the flags with the arg-max, and a flagged image's steps are replaced by the FP32
   engine's best classes. The accuracy bars the wave holds these engines to, against the FP32 engine: encoders cosine
   at least 0.999 per image and search recall unchanged; OCR recognised text identical on at least 99 % of the lines of
   the check photos and detector box IoU at least 0.95; plate text identical.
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
- At start, `gpu_trt::Library::open(dir)` loads `libnvinfer.so.11` (the full runtime, baked into the image, section 7.1)
  with `libloading` (workspace pin `=0.9.1`), resolves `createInferRuntime_INTERNAL`, `getInferLibVersion` and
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
   For a detector the cut ends in the layout the lowered tail reads (`yolors` `heads/branches.rs`): per level a
   `Transpose` (0, 2, 3, 1) and a `Reshape` to `[batch][H * W][C]`, then one `Concat` over the levels (axis 1, level 0
   first) per role, and a `Sigmoid` on the class buffer (the class branch's last convolution carries it in the lowered
   program). The engine's outputs are two flat anchor buffers, `box_rows` (`[batch][anchors][4 * reg_max]`, raw) and
   `cls_rows` (`[batch][anchors][nc]`, probabilities); each says what it fills in `engine.json` (below), so a reader
   binds by identity and not by size.
3. **The `uint8` prefix**, restored from `v0.7.0:export/uint8_input.py`: the engine takes the same planar `uint8` input
   the frame kernels write today and applies the model's own scale and mean in the graph.
4. **Identity proof.** ONNX Runtime CPU on the cut ONNX against the family's NumPy reference forward from our
   `model.safetensors` (`export/weights/*_numpy.py`) at the cut tensors, on the converters' two built-in public images,
   at the converters' bar (1e-4 relative), **in the layout of step 2**: the NumPy forward's `[C][anchors]` maps are
   transposed and (classes) passed through the sigmoid the same way, so a wrong level order, a missing transpose or a
   missing sigmoid fails here whatever the sizes of the outputs. Fail: no engine. This proves the engine and the `rust` executor carry the same
   weights; `engine.json` records the checkpoint's sha256 (equal to `model.json`'s source sha256) and the cut ONNX's.
5. **Build** in the export image with the TensorRT Python API (as v0.7.0): AutoCast FP16 (or FP32), a strongly typed
   network, the profiles of section 3.3, `kTF32` kept (cleared only by `--strict-fp32` for the parity tier),
   version-locked engines (no `kVERSION_COMPATIBLE`), a persistent timing cache per card and TensorRT version, an atomic write of `engine.plan` and `engine.json` together.

Weight-stripped engines refitted at load from our safetensors (`kSTRIP_PLAN`, `IRefitter`) were considered and not
adopted: they need a name map from ONNX initializers to our tensors and a second loader in the engine, while step 4 already
proves identity.

### 4.2 Files and the key

```text
models/<name>/<version>/model.safetensors, model.json        (unchanged)
models/<name>/<version>/trt/<key>/engine.plan, engine.json   (new; <key> = first 16 hex of the key digest)
${OP_MODEL_CACHE_DIR}/tensorrt_timing/<cc>_<trt>.cache       (timing caches of the builder)
```

`engine.json` (schema 1; the Python writer and the Rust reader share two golden files,
`frame_engine/tests/golden/trt_engine_cases.json` and `engines_needed_cases.json`, generated by
`scripts/codegen/frame_engine_trt_goldens.py` as `settings_cases.json` is; the `found` text of every refusal in them is
normative):

| Field | Holds |
|---|---|
| `schema_version`, `built_at` | `1`; UTC `YYYY-MM-DDTHH:MM:SSZ` of the build (informational: never keyed, never checked; it decides only which of two current engines runs) |
| `model`, `version`, `family` | repository name and version, family name of `Family` |
| `source_sha256`, `onnx_sha256`, `model_json_sha256`, `safetensors_sha256` | the identity of step 4 |
| `trt.version`, `trt.lib_version`, `trt.cuda` | `"11.5.0.63"` (`tensorrt.__version__`), `110500` (`getInferLibVersion()`: major x 10000 + minor x 100 + patch; the build refuses a library whose number disagrees with the version), `"cu13"` (the wheel's CUDA flavour) |
| `card.compute_capability`, `card.name` | `"8.6"`, `"NVIDIA RTX A6000"`: read from the CUDA device TensorRT builds on (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES` set before TensorRT starts) and cross-checked against NVML by PCI bus id; a disagreement refuses the build |
| `build.precision`, `build.tf32`, `build.autocast`, `build.optimization_level`, `build.recipe`, `build.calibration_sha256`, `build.tool` | `fp16` or `fp32`; bool; `data_max`, `init_max`, excluded nodes and the reason (`null` for fp32); level; the recipe number (`RECIPE_VERSION` in `export/trt/engine_key.py`, bumped by any change of what a plan is; the Rust engine holds the same number); sha256 of the calibration list (`null` for fp32); a digest of the text of `export/trt/` (provenance only: not keyed, not checked) |
| `io.inputs`, `io.outputs`, `cut` | names, dtypes and shapes exactly as the deserialised engine reports them (`-1` where dynamic). An input has `layout` `nchw`. An output has `layout` `nrc` (`[batch][rows][C]`) and the identity of the buffer it fills: `role` (`box` or `cls`), `levels` (the stride of each level, in the order their rows follow each other) and `sources` (the ONNX tensor each level was made from, same order); a reader binds an output to its buffer by role and refuses a mismatch, because two outputs can be the same size (golden case `current_with_two_equal_size_outputs`). `cut` is the map from output to tail buffer |
| `profiles` | per input shape `[h, w]`: min, opt, max batch, `device_memory_bytes`, and `outputs` (each output's shape with the input at the profile's shape and largest batch, as an execution context resolves it, `[max batch, sum over levels of (H / stride) * (W / stride), C]` for a detector, so the arena is sized before the engine is deserialised; the build refuses an engine that resolves otherwise) |
| `plan_sha256`, `plan_bytes`, `weights_bytes` | the plan file; `getEngineStat(kTOTAL_WEIGHTS_SIZE)` |

The key digest is sha256 over the canonical JSON (sorted keys, no white space, ASCII only, integers only) of the
**inputs of the build**: `source_sha256`, `onnx_sha256`, `safetensors_sha256`, `trt`, `card`, `build` without `tool`, and
`profiles` as shape, min, opt, max only. What the build measured or recorded (`device_memory_bytes`, the resolved output
shapes, `built_at`, `tool`, `weights_bytes`, the plan hash) is in the file and outside the key. Two cards of different
models on one host have different keys and live side by side. The folder and both files are written 0755 and 0644, by a
single rename of a scratch folder.

### 4.3 Build at install and upgrade

- **What is built.** The engine binary says which engines its settings need: a new subcommand `op-frame-engine engines
  needed --model-dir /models` prints JSON lines (model, version, family, precision, shapes, max batch) for every model of
  the preload list (and, with `--all`, of the repository) whose family resolves to `tensorrt`, or to `auto` with a
  `tensorrt` verdict (every family by default, section 8); `op-frame-engine engines check` prints each engine's status (current, missing, stale with the field)
  and exits 0 only when every needed engine is current. One source of truth: the build never re-derives the verdicts,
  shapes or batch sizes. **The request line** (one JSON object per line, held by `engines_needed_cases.json`):
  `{"model", "version", "family", "precision", "shapes", "max_batch", "opt_batch"}`; every field required, none
  unknown; numbers are JSON integers (`1.0`, `"1"` and `true` are refused); `model` follows the repository's model-name
  rule (`valid_name`: ASCII letters, digits, `_`, `-`, `.`, starting with a letter or digit, at most 128 bytes, so never a
  path); `shapes` are distinct `[h, w]` pairs, `1 <= opt_batch <= max_batch`. The refusal text of a bad line is built by
  the reader and is normative (`not JSON`, `duplicate key <k>`, `non-finite number at <path>`, `missing field <path>`,
  `unknown field <path>`, `wrong type at <path>`, `invalid value at <path>`). The build prints one JSON line per engine
  (`current`, `built`, `stale`, `missing`, `failed` with the exception type and message) and one engine failing, from our
  own refusal or a library's `RuntimeError`, never stops the others.
- **Calibration.** The FP16 bake observes 64 public COCO val2017 photos under CC BY 2.0 (COCO licence id 4), pinned by
  name and SHA-256 in `export/trt/calibration_photos.tsv` and fetched into the export image at its build; a missing or
  changed photo refuses the build. The two photos bundled for the converters' checks are for tests only. The digest of
  the list is in `engine.json` and a changed set makes the engine stale.
- **Where.** A new compose service `engine-build` (profile `setup`, the export image, which carries the TensorRT builder again as
  in v0.7.0; the GPU `${FRAME_ENGINE_GPU_ID}`, so the engine is built on the frame engine's card; mounts `./models`
  read-write and `${OP_MODEL_CACHE_DIR}/tensorrt_timing`), run by a new model-setup step after the weights steps, by
  default on every install (owner, 10 Dec): `_ms_build_engines` runs `python /app/export/trt/build_engines.py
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

`frame_engine/src/models/trt/engine_dir.rs` checks, in this order, and names both values in every refusal (status
`missing`, `corrupt` or `stale`; the field names are `CHECK_ORDER` of `export/trt/engine_key.py` and the golden file):

0. **No symbolic links.** The key folder, `engine.json` and `engine.plan` must be what the build wrote, regular folders
   and files: a link is `corrupt` (`symlink`). `--prune` removes a link without following it.
1. Both files exist; `engine.json` parses **as strictly as serde with `deny_unknown_fields`**: a duplicate key, `NaN` or an
   infinity, a missing or unknown field, a value of another JSON type (`"yes"` or `1` for a boolean, `true` or `1.0` for
   an integer) and a value the schema forbids are `corrupt`, with the words listed in 4.3. Another `schema_version` is
   `stale`. `engine.plan` matches `plan_sha256` and `plan_bytes`; the folder name is the key of the file's inputs (a
   tampered field under the old name is `corrupt`, `key`).
2. `model`, `version`, `model_json_sha256`, `safetensors_sha256` and `source_sha256` equal the loaded model's.
3. The opened library's `version`, `getInferLibVersion()` and CUDA flavour equal `trt` exactly (build number included).
   TensorRT's version forward compatibility is never relied on.
4. The card's compute capability and NVML name equal `card`. A card type with no measured row still gets TensorRT when its
   engine builds and passes these checks (owner, 10 Dec); its rows are measured when such a card is available.
5. `build.precision` is the precision the settings ask for; `build.tf32` is the product's (`true`: an engine built with TF32
   cleared by the parity tier is never taken for a product engine); `build.recipe` is the engine's own `RECIPE_VERSION`.
6. The installer (not the frame engine, which does not know them) also checks `onnx_sha256`, `build.autocast` and
   `build.calibration_sha256` against what it would build now: a changed calibration set or AutoCast setting rebuilds.
7. The profiles cover every shape and every batch size `1..=max_batch` the session will serve.
8. After deserialization: the IO tensors equal `io` and `cut`, every IO tensor has a linear format,
   `getDeviceMemorySizeForProfileV2` equals `profiles[].device_memory_bytes`, and the outputs at each profile resolve to
   `profiles[].outputs`.

**Which engine runs.** Of the current engines of a model the one with the highest `built_at`, then the greatest folder
name. A folder starting with `.` is scratch (`.tmp-<pid>-<start>-...`, `.old-<pid>-<start>-<key>`: the owning process and
its start time are in the name) and is skipped by the reader; `--prune` removes one only when its process is gone and it
has not been touched for 30 minutes. With none current, the refusal reported is that of the folder that got furthest in
the check order (the greatest folder name on a tie). Both rules are cases of the golden file (`verdict_cases`). No file
lock guards any of this: the name is the claim.

What a failed check does depends on the choice:

| Choice for the family | Engine current | Engine missing or stale |
|---|---|---|
| `tensorrt` | TensorRT | the load is **refused** with the reason (`ModelStatus` and `/health` carry it); the start fails if the model is preloaded |
| `auto`, verdict `tensorrt` (the default for every family) | TensorRT | `rust`, with the reason in the log once per load, in `ModelStatus`, and in `op_frame_engine_model_executor{model, executor, reason}` (a gauge of 1 per loaded model; reasons `chosen`, `verdict_rust`, `engine_missing`, `engine_stale`, `text_tower`, `pose_head`, `landmark_model`) |
| `auto`, verdict `rust` | `rust` | `rust` |
| `rust` | `rust` | `rust` |

A text tower (`pe_text_encoder`, `mobileclip2_s2_text_encoder`; architecture `clip_text`) has no TensorRT form: the
build requests no engine of it (`needed`, `embed::serving` is `None`) and it stays FP32 under every setting, so it
runs on the `rust` executor whatever the choice for its family, `tensorrt` included, with reason `text_tower` in the
gauge and one log line per load. The same holds for a pose network (`pose_head`) and for the face landmarker pair
(`facemesh_v2`, `blendshape_v2`; `landmark_model`). This is not a fallback: a model that has neither a TensorRT form nor a `rust` form
still refuses the load by name.

A stale engine never runs. Under `auto` the `rust` executor answers instead: it is a gated executor that passes the same
bars against the same reference, not a guess; the reason is loud (owner, 10 Dec: fall back loudly under `auto`, refuse
under an explicit `tensorrt`).

### 4.5 GPU change and TensorRT upgrade

A card of another model or compute capability changes the key: `engines check` reports `stale: card`, the engine refuses
or falls back as above, and `models repair` (or the next `update`) builds new engines; old key folders are removed by
`build_engines.py --prune` after the new ones are current. A TensorRT version bump is one commit that moves the pin in
`docker/frame-engine/cuda-pins.txt`, the pin in `requirements-export.txt` and the vendored headers of `gpu_trt` together
(`tests/test_tensorrt_pins.py` holds the three equal); it makes every engine stale by design.

## 5. Families, in order

| Order | Family (`Family`) | Models | ONNX source | Plugins needed | Notes |
|---|---|---|---|---|---|
| 1 | Yolo, detect | `yolov11_small_trt_end2end`, `yolo26_small_trt`, `plate_detector`, promoted YOLO26/YOLO11/v8/v5u models | Ultralytics export of the pinned `.pt` | none (the cut is before top-k and NMS) | photo and video detector are one model; promoted models build at promotion in `model-export-worker` (same script) |
| 2 | Faces | `scrfd_10g_bnkps_uint8`, `arcface_w600k_r50_uint8` | the pinned insightface ONNX | none | SCRFD keeps its rows-above compact read on the card; the video faces path uses it |
| 3a | Pe, Clip | `pe_image_encoder`, `pe_crop_encoder`, `pe_text_encoder`, `mobileclip2_s2_image_encoder`, `mobileclip2_s2_text_encoder` | v0.7.0 exporters restored | none expected [U: the v0.7.0 PE ONNX had a rearrange shim, `v0.7.0:export/pe_rearrange_shim.py`] | text towers take `int32` token ids: `ProgramInput::Tokens` keeps its layout |
| 3b | Ocr | `paddleocr_det_trt_uint8`, `paddleocr_rec_trt_uint8` | v0.7.0 paddle2onnx path restored | none | each network is one FP32 engine with one range optimisation profile (detector 32x32..1920x1920, recogniser 48x16..48x2048), so it serves every shape the text path asks; the frame engine makes a context and graph per shape on first use ([29_ocr_range_profiles_plan.md](29_ocr_range_profiles_plan.md)). **RR5 result:** the first answer, fixed profiles per bucket, missed the shapes the preprocess asks for (region cuts, uncommon photo sizes, lines wider than 320) and the family ran on `rust` meanwhile; the range engines replace it, and an install whose OCR engines are missing or of fixed profiles runs the family on `rust` (reason `engine_missing` or `engine_stale`) until they are built |
| 3c | Plate | `plate_reader` | v0.7.0 exporter restored | none | tiny; adopt only if measured faster |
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

### 7.1 Decision (owner, 10 Dec 2026): bake the full runtime into the frame-engine image

- **What ships.** `libnvinfer.so.11` (825,086,672 bytes) and `libnvinfer_plugin.so.11` (47,121,840 bytes) of TensorRT
  11.5.0.63, the two libraries Supplement §12.1 of the TensorRT SLA allows to be redistributed, copied from NVIDIA's
  `tensorrt-cu13-libs` wheel in the image's `wheels` stage beside the CUDA libraries, into `/opt/nvidia/lib`. The plugin
  library is loaded by no engine of section 5 (the cut needs no plugin); it ships per the owner's answer so a later family
  that needs one does not change the image. Nothing else of TensorRT ships in the frame-engine image: no builder resources,
  no ONNX parser, no lean runtime.
- **Size.** The `frame_engine` row of `scripts/release/image_budgets.tsv` grows by about 872 MB plus the shim (under 1 MB
  [P]); the coordinator sets the value from a measured build (only the coordinator edits a value).
- **Labels and notices**, as the owner decided for the Triton image (AGPL for our files, NVIDIA components under NVIDIA's
  terms): `org.opencontainers.image.licenses="AGPL-3.0-or-later AND LicenseRef-NVIDIA-TensorRT-SLA"`; the SLA text from the
  wheel at `/usr/share/doc/tensorrt/LICENSE.txt`; a short `/usr/share/doc/openprocessor/LICENSING.txt` naming which paths
  are NVIDIA's (`/opt/nvidia/lib/*`) and that the AGPL does not apply to them; the AGPL section 7 permission text for
  NVIDIA's libraries (00_plan P5.4) names TensorRT. If the Triton image's relabel lands first with other wording, T5 uses
  that wording, so the two images say the same thing.
- **The export image** carries the TensorRT builder again, as in v0.7.0: `tensorrt-cu13==11.5.0.63` in
  `requirements-export.txt`, installed in the root `Dockerfile`'s export stage with `--extra-index-url
  https://pypi.nvidia.com` (the v0.7.0 recipe, `git show v0.7.0:Dockerfile`). The `export` budget row grows by the
  measured bytes (coordinator).
- **Open owner item before any public release** (nothing is published until it is settled; the owner wants to learn more
  about the licensing first):
  1. Supplement §12.1 requires that our customers' distributions be "on terms at least as restrictive as those applicable
     for your use" of TensorRT within our application. How that reads next to the AGPL of our own files, and what end-user
     terms the published images must carry, is open.
  2. §12.1 names only `libnvinfer` and `libnvinfer_plugin`. The export image's builder resources
     (`libnvinfer_builder_resource_*`) and `libnvonnxparser` (open source, Apache-2.0 upstream) are not named; the export
     image shipped them in v0.7.0 too.
  3. SLA restriction (xii) forbids use that makes TensorRT subject to an open-source licence; the AGPL section 7
     permission must keep TensorRT outside the AGPL's terms.
  The BL-1 record (private) found no benchmarking clause in the TensorRT SLA; its open gaps concern publishing stack-B
  figures, not this item.

### 7.2 Dockerfiles

- `docker/frame-engine/Dockerfile`: the `wheels` stage adds the TensorRT libs wheel to its pinned list
  (`docker/frame-engine/cuda-pins.txt`, version and sha256; NVIDIA's index as an extra index) and copies the two libraries
  and the licence file; the build stage already installs `g++` (for libjpeg-turbo), which `cc` uses for the shim; the
  runtime stage stays `debian:trixie-slim` pinned by digest, non-root user `engine`, libstdc++ already present (libheif
  needs it). `OP_FRAME_ENGINE_TRT_LIB_DIR` defaults to `/opt/nvidia/lib`, already on `LD_LIBRARY_PATH`.
- Root `Dockerfile`, export stage: the `tensorrt-cu13` pin as above; nothing else changes there.
- One TensorRT version everywhere: an offline test (`tests/test_tensorrt_pins.py`, lane T5) reads
  `docker/frame-engine/cuda-pins.txt`, `requirements-export.txt` and `engine/crates/gpu_trt/include/NvInferVersion.h` and
  fails unless all three name 11.5.0.63.

### 7.3 CVE scan scope

Trivy reads Debian packages and `Cargo.lock` only. Following the frame-engine Dockerfile's existing rule, the two TensorRT
libraries are added to `docker/frame-engine/vendored-c-libraries.cdx.json` (purl of the wheel at 11.5.0.63, sha256 of
each library) and scanned beside the image with `trivy sbom --severity HIGH,CRITICAL --exit-code 1`; the release
checklist (`docs/releases/RELEASE_CHECKLIST.md`) adds a manual check of NVIDIA's product security bulletins for TensorRT
11.5, since NVIDIA advisories may not reach the purl databases. The export image is scanned as before. One scan after all
coding, changed images only (owner, 6 Dec).

### 7.4 Bars B1 and B2, restated [P]

- **B1:** the frame-engine image is at most the measured build with the TensorRT runtime, target at most 1.75 GB, still
  below a quarter of the Triton image (7.06 GB). The 750 MB bar of 00_plan holds for a build without the runtime only as a
  record; lane T10 rewrites B1.
- **B2:** the default install (owner, 10 Dec: TensorRT is the default) pulls the export image with the builder and builds
  the needed engines once per card model and TensorRT version, within the time and disk bars of section 4.3. An install
  with `--executor rust` builds no engine and keeps B2 as written for the build step (the export image is still pulled for
  the weight conversion, as today).

### 7.5 Later, if the licensing allows: the lean runtime

The lean runtime (`libnvinfer_lean.so.11` plus its VC plugin, 110,139,832 bytes, section 1) with version-compatible
engines (`kVERSION_COMPATIBLE | kEXCLUDE_LEAN_RUNTIME`) would cut about 715 MB from the image. It is not named in
§12.1, VC engines can be slower, and 11.4.1 lists a crash at context creation of a VC engine. It is a measured option
for later: a WT2-style row against the full runtime on plan photos/s, adopted only within the TensorRT-against-TensorRT
spread and only after the licensing item of 7.1 allows it. Nothing in this plan builds for it.

## 8. Settings

Names follow the engine's `OP_FRAME_ENGINE_*` style (`models/config.rs`); three new variables, read with the other
native settings; a malformed value refuses the start, as every setting does.

| Variable | Values | Default | Meaning |
|---|---|---|---|
| `OP_FRAME_ENGINE_EXECUTOR` | `auto`, `rust`, `tensorrt` | `auto` | the executor of every family unless overridden |
| `OP_FRAME_ENGINE_EXECUTOR_FAMILIES` | comma list of `family=value`, family one of `yolo`, `faces`, `pe`, `clip`, `ocr`, `plate` (the `Family` names), value as above | unset | per-family overrides; an unknown family, a repeated family or a bad value refuses the start |
| `OP_FRAME_ENGINE_TRT_LIB_DIR` | absolute path | `/opt/nvidia/lib` | where `libnvinfer.so.11` is opened; set only by host-run tests and the wave rigs |

`auto` (owner, 10 Dec): a family runs on `tensorrt` on every card where a current engine exists, unless its measured
A6000 verdict (`VERDICTS` in `models/executor.rs`, `TensorRt` for every family until a row says otherwise) is `rust`;
with no current engine it runs on `rust`, loudly (section 4.4). New card types are measured when one is available, and a
family's verdict may then become per compute capability. The installer flag `--executor auto|rust|tensorrt` (default
`auto`) writes `OP_FRAME_ENGINE_EXECUTOR` to `.env`; `rust` also skips the engine build. The `env.template` block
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
| `export/trt`: the key, atomic placement, `--prune` keeps current keys, the cut on a tiny ONNX made with `onnx.helper`, the `uint8` prefix against NumPy, the identity proof refusing a mismatched ONNX | T2 | stubs |
| installer: the new steps in dry-run order, `--executor rust` skips them, `engines check` failure fails `models repair` | T4 | the old step list |
| TensorRT pins: the frame-engine pin, the export pin and the vendored header version agree | T5 | a planted mismatch |
| layering: `gpu_trt` row real, `libloading` allowed for `gpu_trt` only among `gpu_*` crates that need it, family crates still refused | T1 | a planted wrong edge |

### 9.2 The coordinator's waves (GPU, untimed; GPU 2, under the shared host lock)

Each lane lists these as "pending wave run".

- **T1 device legs:** build a tiny public conv ONNX (`gpu_trt/tests/fixtures/tiny.onnx`) on the card; deserialize, enqueue
  on a cudakit stream, capture `enqueueV3` in a graph and replay, outputs equal to ONNX Runtime; two contexts on one profile
  sharing scratch; the image's `libnvinfer.so.11` opened from `/opt/nvidia/lib` by the built engine image.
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
  the same engine through `trt_arm.py`, so in-process TensorRT is shown to add nothing to TensorRT alone; L1 plan F photos/s with each executor (the same image, only the setting differs) and stack B; VRAM per family
  (weights, scratch, contexts) against B4.
- **BW and VG (plan 05 §6.4 job 10):** every family's speed rule with both executors; plans F, C and full photos/s; video
  frames/s and video hours per wall hour at 1, 6 and 16 slots, with `rust` and `tensorrt` arms; the truth rows on both
  clocks; VRAM per slot. ABAB, paired ratios and intervals as plan 05 §5.4.

### 9.4 Verdicts

Every family starts at `tensorrt` (owner, 10 Dec). A family's verdict becomes `rust` (lane T10, or the lane that wins,
edits `VERDICTS`, citing the rows) when its TensorRT engine fails an accuracy bar of 9.2, or when `rust` beats `tensorrt`
on **both** its GPU ms per batch at the preferred size and its plan's photos/s (video: hours per wall hour) by more than
the larger same-arm spread on the A6000. A kernel-lane win (section 10) is such a row. The verdict returns to `tensorrt`
the same way. Rows on another card type, when one is available, may give that compute capability its own verdict.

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
- **API:** `Library::open(dir)` (opens `libnvinfer.so.11`), `Runtime::new(&Library, Allocator, Logger)`, `Engine::deserialize`,
  `Engine::{io_tensors, profiles, device_memory_for_profile, total_weights}`, `Context::new_user_managed`,
  `Context::{set_profile, set_input_shape, set_tensor_address, set_device_memory, enqueue}`, trait `TrtApi` over all of
  it, `fake::FakeTrt`.
- **Done when:** section 9.1 rows of T1 green; clippy, `cargo doc`, `cargo deny`, layering hooks green; device legs of 9.2
  listed pending.

### T2 `v8-trt-build`: ONNX cut, engine build, `engine.json` (Sonnet, high; Opus review of the key and the refusals). After: none.
- **Files:** new `export/trt/{__init__,onnx_cut,uint8_input,build_engines,engine_key,calibration}.py`, new
  `scripts/codegen/frame_engine_trt_goldens.py` and its output `engine/crates/frame_engine/tests/golden/trt_engine_cases.json`,
  new `tests/export/{test_trt_engine_key,test_build_engines,test_onnx_cut}.py`. The TensorRT Python API is imported
  lazily, so the offline tests run in the main `.venv` with a fake builder (TensorRT is not installed there). YOLO sources only here (`export/trt/sources/yolo.py`); reads
  `export/weights/yolo_spec.py` and `yolo_numpy.py` without editing them.
- **Library:** ONNX `onnx.utils.extract_model`; ModelOpt AutoCast guide (0.48.0); TensorRT 11.5 Python API (`Builder`,
  `IBuilderConfig`, `OnnxParser`, timing cache, `BuilderFlag.TF32`).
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

### T4 `v8-trt-install`: build step, compose, CLI (Sonnet, medium). After: T2, T3b, T5.
- **Files:** `scripts/lib/model_groups.sh`, `scripts/lib/model_setup.sh` (step `engines_build`, on by default),
  `scripts/lib/env_generator.sh`, `setup-openprocessor.sh` (`--executor`), `openprocessor` and the `scripts/lib/cli_*.sh`
  file that holds `models` (found with `rg`), `docker-compose.yml` (service `engine-build`, section 4.3),
  `docker-compose.dev.yml` if it repeats the export image's build, `INSTALLATION.md` (the executor, the engine build and
  the NVIDIA licence note of section 7.1), and the matching tests under `tests/` (found with `rg model_setup`).
- **Done when:** dry-run order test, `--executor rust` skip test, compose config test green; a real install on the card is
  the wave's.

### T5 `v8-trt-image`: TensorRT in the frame-engine and export images (Sonnet, medium). After: T1.
- **Files:** `docker/frame-engine/Dockerfile` (the `wheels` stage copies `libnvinfer.so.11`, `libnvinfer_plugin.so.11`
  and the licence file; the labels and `/usr/share/doc/openprocessor/LICENSING.txt` of section 7.1; the comment block),
  `docker/frame-engine/cuda-pins.txt` (the TensorRT libs wheel, version and sha256), the root `Dockerfile` (export stage:
  NVIDIA's extra index for the TensorRT pin), `requirements-export.txt` (`tensorrt-cu13==11.5.0.63`; the ModelOpt comment
  now names the FP16 engine build), `docker/frame-engine/vendored-c-libraries.cdx.json` (the shim's headers and the two
  TensorRT libraries), new `tests/test_tensorrt_pins.py` (section 7.2), `docs/releases/RELEASE_CHECKLIST.md` (the TensorRT
  security-bulletin check). The budget values in `scripts/release/image_budgets.tsv` are the coordinator's, from measured
  builds.
- **Done when:** the pins test (red first against a planted mismatch), hadolint and the image-key tests green; the image
  builds, footprint and Trivy rows are the coordinator's.

### T6 `v8-trt-faces` (Sonnet, high). After: T3b.
- **Files:** new `export/trt/sources/faces.py`; `gpu_nn/src/net/cuda/trunk/session.rs` (the compact rows-above read of
  `CapturedSession`, `with_rows_read` and `run_compact`, added to `TrunkSession`: SCRFD's rows-above read has no other
  home); new `faces_rs/src/scrfd/tail.rs` and its line in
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

### T11 `v8-nms-params`: suppression settings per model and per request, one GPU suppression (Sonnet, high; Opus review before merge). After: v8-yolo-perclass, T3b.
- **Why (owner, 10 Dec):** the score floor, the overlap threshold and per-class versus class-agnostic suppression are a
  user's choice, not constants. Today yolors reads them from `model.json`, but the frame engine's raw-output detectors
  suppress on the host in `frame_engine/src/branches/raw_suppress.rs` with `IOU_THRESHOLD = 0.45` fixed, and `/detect`'s
  `confidence` only filters after suppression (it can raise the floor, never lower it).
- **Scope:**
  1. One suppression. Raw-output detectors use the GPU suppression of `gpu_nn` (`net/cuda/nms.rs`), the same kernel that
     runs after a TensorRT trunk and after a rust trunk. Delete the host copy in `raw_suppress.rs`. Its pinned cases
     (`tests/golden/raw_suppression_cases.json`) become a GPU parity test and must still pass.
  2. Per model: the score floor, the overlap threshold, per-class or agnostic, and the maximum detections are stored on
     the model record next to today's confidence floor. Defaults come from the model file. They are served and edited
     through the existing model routes, with bounds `0..=1` and a maximum detections no larger than the arena.
  3. Per request: `/detect` and its `/v1` twin take `iou` and `agnostic` beside `confidence`, and every value may go
     either side of the model's default. Thresholds reach the kernel without recapturing graphs: either a small device
     buffer written on the stream before the replay, or `cudaGraphExecKernelNodeSetParams`. The lane cites the CUDA
     Programming Guide's graph-update section and picks one.
  4. Ingest (library and projects) uses the per-model settings; per-request values exist on the inference API only.
  5. `make contracts` in the same commit as the wire change.
- **Tests (red first):**
  - a per-request `iou` changes the kept count on an overlapping fixture;
  - per-class keeps two overlapping boxes of different classes and agnostic keeps one;
  - two replays in a row with different thresholds give the two host-reference answers;
  - the per-model setting persists;
  - out-of-bounds values answer 422.
- **Done when:** offline and native tests are green, the GPU leg passes on the lane's assigned card, and the contracts are
  regenerated.
- **As built (lane `v8-nms-params`).** The `raw` output mode is deleted rather than ported (a stored profile naming it is
  refused at load, by field; migration 0071), so `raw_suppress.rs` has no GPU twin to be tested against. The kernel reads
  four floats per image (floor, overlap, class rule, row limit) from a device buffer that `Runner::set_suppression`
  writes on the stream before each replay (CUDA C++ Programming Guide, "CUDA Graphs": a replay reuses the arguments of
  its capture, a buffer's contents are free to change), so no graph is recaptured. A model's own values come from its
  program; the plan's per-detector `suppression` object overrides them per call (`InferJob.suppression`), and an FP32
  rerun of a flagged image writes the row of just that image. A TensorRT engine ends at the head's box and class maps; the
  tail lowered from the same program (`lower_tail`) runs decode, top-k and suppression on our kernels inside the same
  `TrunkSession`, so a YOLO11 engine takes all four values per call exactly as the `rust` executor does
  (`TrunkRun::set_suppression`, `TrtDetect`). Only a head with no suppression of its own (YOLO26's top-k) filters `conf`
  (strictly above) and `max_det` on the answer and refuses `iou` and `agnostic`, in the PUT route too.
- **Open items.**
  - Oriented-box (OBB) NMS is out of this card: it keeps its own recipe and takes no per-call values until a later card
    gives it the same buffer.
  - Pending the wave (no GPU, database or Docker in a lane): the device legs of `gpu_nn/tests/net_nms.rs`,
    `yolors/tests/device_gpu.rs`, the query-plan test `tests/db/test_model_suppression_plans.py` and a live `/detect`
    run with two thresholds against the same photo.

**Order.** T1, T2 now (disjoint from every running lane). T3a when v8-yolo-p6 merges. T3b when T1, T2, T3a and L-p have
merged. T5 when T1 has merged (it runs beside T2 and T3a, so the wave's images carry TensorRT by the time T3b merges).
Then T4 (after T5), T6, T7, T8 in parallel (disjoint), T9 after D1, T11 after T3b and v8-yolo-perclass. Wave WT1 after T3b (YOLO), again after T6
and T7. WT2 after T8. T10 last. L-g continues on its own start conditions (plan 05 §6.2).

## 12. Coordinator jobs, in order

| # | When | What |
|---|---|---|
| 1 | now | owner answers recorded (section 14); brief T1 and T2 |
| 2 | v8-yolo-p6 merged; T1 merged | brief T3a; brief T5 |
| 3 | T1, T2, T3a, L-p merged | brief T3b; build the frame-engine and export images with TensorRT (T5) under local-only tags for the wave rigs |
| 4 | T3b merged | wave WT1 (YOLO): T1 device legs, YOLO rungs 3 and 4, COCO mAP, refusal on the card, sanitizer; brief T4, T6, T7, T8 |
| 5 | T6, T7 merged | wave WT1 again for faces, encoders, OCR, plate |
| 6 | T8 merged | window WT2 (section 9.3) |
| 7 | WT2 done | verdicts (a family set to `rust` only on a row); brief T10; card L-g from WT2's per-kernel table |
| 8 | D1, T9 merged | the video gate's two native arms in VG; P7.5 when it passes |

## 13. Risks

| Risk | Likelihood | Response |
|---|---|---|
| The frame-engine image grows by about 872 MB | certain | accepted by the owner (10 Dec); B1 restated (section 7.4); the lean runtime is the later option of section 7.5 |
| A card type with no measured row runs a family slower on TensorRT than on `rust` | low | owner expects TensorRT at least as fast on newer cards; rows are taken when such a card is available, and a verdict per compute capability follows |
| TensorRT activation memory at large batches breaks B4 (2.4 GB reported at batch 64 for YOLO26 s FP16) | high | max batch and profiles per family from the WT2 VRAM rows; the governor refuses a load that does not fit |
| PE image and crop engines hold their weights twice | certain | measured in WT2; a two-profile single engine is tried if the VRAM bar fails |
| Many contexts per model slow the start (B5) | medium | measured in WT1; bucketed batch sizes (plan 05 D2) only on a B5 failure |
| Capture of `enqueueV3` fails for a family (data-dependent shapes) | low (the cut removes NMS and top-k) | the T1 leg; such a family stays `rust` |
| FP16 overflow inside the trunk escapes the output guard | low | AutoCast keeps large nodes FP32; COCO and family accuracy bars; fallback counter delta 0 |
| Stored vectors differ slightly between executors | certain, small | both executors pass min cosine 0.999 against the same reference; the executor is visible in `ModelStatus` |
| Redistribution terms of NVIDIA's libraries (end-user terms "at least as restrictive"; builder resources not named in §12.1) | medium | open owner item of section 7.1; nothing is published until it is settled |
| A TensorRT upgrade changes behaviour | medium | exact pin; every engine stale on a bump; the wave reruns the family rows |
| Sanitizer noise from TensorRT (11.1.0 known issue) | certain | recorded against the issue; our kernels must stay clean |

## 14. Owner answers (10 Dec 2026) and the open item

1. **Where the TensorRT runtime comes from:** baked into the frame-engine image for now, for simplicity: the full runtime
   (`libnvinfer`, `libnvinfer_plugin`, the files Supplement §12.1 allows to be redistributed), labelled as the Triton image
   (AGPL for our files, NVIDIA components under NVIDIA's terms). No install-time fetch. Section 7.1.
2. **Lean or full:** moot while the full runtime is baked; the lean runtime stays a measured option for later, if the
   licensing allows (section 7.5).
3. **Default install:** TensorRT, engines built at install; `--executor rust` stays an option (section 4.3, 7.4).
4. **`auto` with a missing or stale engine:** falls back to `rust` loudly (log, `ModelStatus`, the executor gauge); an
   explicit `tensorrt` refuses (section 4.4).
5. **Other cards:** `auto` prefers TensorRT for every family on every card where a valid engine builds; `rust` only when
   no valid engine exists or the measured A6000 verdict says `rust` wins for that family; new card types are measured when
   available (sections 8, 9.4).

**Open owner item before any public release:** the licensing questions of section 7.1 (end-user terms "at least as
restrictive" next to the AGPL; the export image's builder resources and ONNX parser, which §12.1 does not name; the AGPL
section 7 permission keeping TensorRT outside the AGPL). The owner reads up on them first; nothing with TensorRT inside is
published until he decides.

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
- PyPI JSON of `tensorrt-lean-cu13-libs` 11.5.0.63, https://pypi.org/pypi/tensorrt-lean-cu13-libs/11.5.0.63/json (the
  lean sizes of section 1), and the TensorRT wheels' bundled `LICENSE.txt` (TensorRT SLA with Supplement §12).
- In the repository: plan 05 §2, §4, §5 and §6; plan 06a §1 and §2; 00_plan §4 to §10; `git show v0.7.0:export/`.

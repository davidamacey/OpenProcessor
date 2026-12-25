# v0.8.0 plan 12: closing the native-against-TensorRT gap with TensorRT's fusions, done our way

Status: **built in part. Built: fusion F1 to F6 and K1 to K4, merged. Open: the rest, only on evidence.** Written 11 Dec 2026 on `lane/v8-fusion-plan` (base `f530699708`, `int/v080`
line) from the owner's question "can we see TensorRT's code and put its tricks into our Rust path?" and the per-model
timings of lane v8-permodel (11 Dec, RTX A6000, TensorRT 11.5.0.63, FP16 except the OCR recogniser). A fresh
implementation agent executes it from this file plus the files it names. Paths are under `engine/` unless they start with
`docs/`, `scripts/` or `docker/`.

**Checked on 25 Dec 2026 against the code** ([plan 33, file 13](33_engine_speed_review/13_why_tensorrt_is_faster.md), section 4.1): card K3 of this plan (the exact GELU inside the convolution, and layer norm with the rotary step as one kernel) is not in the code, and no result of step S0 was found, so the gains of section 5 are still estimates. Two fusions built here are under suspicion of costing more than they save and wait for a timed test: the 128-row tiles from batch 8 (plan 33, 12:Y1) and the joined squeeze-and-excite gate of the text detector (13:N0).

Marks: **[E]** measured or read (source given), **[P]** this plan's design or arithmetic, **[U]** unknown until a wave
measures it. Codes are local to this file: step S0, lanes F1 to F7 (host code) and K1 to K3 (kernel code), windows W1 and
W2.

**No TensorRT-against-native figure appears here**, as in [09_tensorrt_executor_plan.md](09_tensorrt_executor_plan.md):
the ratios stay in the private rows of lane v8-permodel until BL-1 of
[05_video_and_detector_speed_plan.md](05_video_and_detector_speed_plan.md) is closed and the owner approves. This file
names the gaps by rank and gives native times and native arithmetic only.

## 0. The job

The user's photos go through a detector, faces, OCR and the encoders once, at ingest; the user then labels their own
classes cluster by cluster and trains a model. Ingest speed is what turns a 500k-photo library into something findable
and labelable. Plan 09 keeps TensorRT as an executor, so this plan is not a precondition for speed: it makes the `rust`
executor (one image, no engine build per card, batch-invariant bits) close enough that `auto` can prefer it.

Gap ranks from the v8-permodel rows (largest first, FP16, batch 32): plate reader, ArcFace, OCR recogniser (FP32
engine), OCR detector (batch 1), YOLO11, SCRFD, PE crop 224, PE image 336. At batch 1 the two executors are close for
every model except the plate reader and the OCR detector **[E]**. That shape (close at batch 1, apart at batch 32) is
the main clue in section 3.

## 1. The owner's question: can we read TensorRT's code?

**What is open.** github.com/NVIDIA/TensorRT (Apache-2.0) holds "the sources for TensorRT plugins and ONNX parser, as
well as sample applications", a subset of the GA release; its tools folder holds Polygraphy and ONNX GraphSurgeon
**[E]** (repository README and `tools/` listing, read 11 Dec 2026). The plugins (`skipLayerNormPlugin`,
`embLayerNormPlugin`, `bertQKVToContextPlugin`, `fcPlugin`, ...) are readable C++ around their kernels.

**What is closed.** The builder, the tactic selection, the Myelin graph compiler that generated most of the layers
below (`__myl_*`, `__mye*`) and the kernels themselves ship only as binaries (`libnvinfer.so.11`); building the open
repository needs the GA package for them **[E]** (README build steps).

**What the licence says.** LICENSE AGREEMENT FOR NVIDIA SOFTWARE DEVELOPMENT KITS (v. 24 May 2021, TensorRT
supplement v. 25 Feb 2021), §2.1: "You cannot reverse engineer, decompile or disassemble, or remove copyright or other
proprietary notices from any portion of the SDK or copies of the SDK." The supplement makes only "the runtime files .so
and .dll" distributable **[E]** (docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html, read 11 Dec 2026).
§2.5 also forbids subjecting the SDK to an open-source licence (as recorded in plan 05 §BL-1). The cuDNN SLA has the
same §2.1 wording and the same "runtime files .so and .dll" distribution clause **[E]**
(docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html).

**So:** no disassembly of `libnvinfer`, cuDNN or cuBLAS (no `cuobjdump`/`nvdisasm` on their binaries, no dumping of
their kernels), and nothing copied from them into this AGPL tree. The legitimate route, used below, is what NVIDIA
documents for engine owners: the engine inspector on our own engines, Nsight Systems kernel names on our own runs, the
TensorRT Layer Fusion Catalog, and open libraries that implement the same ideas (CUTLASS, BSD-3-Clause; cuBLASLt
epilogues; cuDNN's documented graph API).

## 2. What TensorRT shows about our engines

### 2.1 How it was read

`IEngineInspector.get_engine_information(LayerInformationFormat.JSON)` in `davidamacey/openprocessor-export:0.7.0w18`,
on GPU 1 (RTX 3080 Ti, sm_86, the engines' architecture), the engines the product installer built for lane
v8-permodel's comparison repository (`<repository>/<model>/1/trt/<key>/`), mounted read-only **[E]** (this lane, two
bounded `docker run` calls). Every engine
reports `ProfilingVerbosity.LAYER_NAMES_ONLY`: the installer builds with TensorRT's default, so the JSON holds fused
layer names only, no tactic names, formats or precisions (TensorRT docs, "Engine Tools and Debugging": `kDETAILED` adds
"TacticName", formats and the fused ONNX nodes). No engine was rebuilt. Step S0 gets the tactics another way.

Reading the names (TensorRT Layer Fusion Catalog, docs.nvidia.com/deeplearning/tensorrt/latest/performance/fusion-catalog.html):
`A + B` and `PWN(...)` are vertical fusions into one kernel; `A || B` is a horizontal fusion of layers with one input;
`__myl_<Ops>` is one Myelin-generated kernel whose name lists the ops it fused; `Reformatting CopyNode` and `... copy`
are layout or concatenation copies.

### 2.2 Per model: TensorRT's groups against our launch sequence

Layer counts are per optimisation profile **[E]**. "Ours" is the native FP16 program as lowered today **[E]** (files
named per row).

| Model | TensorRT layers / profile | TensorRT groups (repeating unit) | Our launches for the same unit | Where ours is built |
|---|---|---|---|---|
| Plate reader (CCT, 512 tokens, width 112, 2 heads of 56, 5 + 3 blocks, a 10-slot reducer) | 204 (1 profile; 146 Myelin) | `__myl_MulReshTranReshTanhMulAdd` (dynamic tanh norm, one kernel); `key+query+value/MatMul` (one QKV GEMM over the whole batch); `__myl_ReshAddTran` (bias + head layout); `MatMul` (scores, batched over images and heads); `__myl_TranReshMaxrSubExpSumDiv` (softmax); `MatMul_1`; `__myl_FcAdd` (out-proj + residual); `dense_1` MatMul, `__myl_Silu`, `dense_2` MatMul, `__myl_...SiluAdd...TanhMulAdd...` (SiLU + residual + next block's norm in one kernel) | DyT = 2 depthwise 1x1 launches; QKV `Linear` = **one cuBLASLt launch per image**; `Sdpa` on the **scalar** `attn_sdpa_f16` (head 56 is not 64 or 32, so `vit16::takes` refuses it); out-proj `Linear` per image; DyT 2 launches; fc1 and fc2 on `convmma` (SiLU, residual fused) with a 32x32 tile (section 3.1). The family runs **eagerly**, no CUDA graph | `crates/vit_rs/src/cct/graph.rs` (`dyt`, `block`, `pointwise`); `crates/gpu_nn/src/kernels/linear.rs` (`Linear::run`, the `for image in 0..batch` loop); `crates/gpu_nn/src/net/cuda/lower16.rs` (`sdpa16`); `crates/frame_engine/src/models/device.rs` (which families capture) |
| ArcFace R50 (112x112) | 139 (1) | `BatchNormalization` (alone); `Conv + PWN(PRelu)`; `Conv + Add` (residual); `Gemm` with Myelin pointwise around it; 24 of 24 PReLUs fused | per block: `affine` (BN), `convmma` conv1, **`prelu` launch**, `convmma` conv2 + residual; `MapLinear` = one cuBLASLt launch per image | `crates/faces_rs/src/arcface/graph.rs` (`block`); `crates/gpu_nn/src/net/faces.rs` |
| OCR detector (PP-OCRv6 det, 15 shape profiles) | 197 | `Conv + PWN(... Erf ...)` (1x1 conv + exact GELU, 13); `Conv + Add` (35); `Conv + Relu` (14); SE: `ReduceMean`, convs, `PWN(HardSigmoid, Mul)`; `ConvTranspose + Add + Relu` | per block: `dw` conv, `Window` (stride-2 rows), SE = `GlobalPool` + 2 convs + `ChannelScale` (4 launches), `pw1` `Linear` (cuBLASLt), **separate `Gelu`**, `pw2` `Linear` (+ residual). The family runs **eagerly** | `crates/ppocr_rs/src/graph/body.rs` (`block`, `squeeze_excite`, `linear`) |
| OCR recogniser (FP32 engine, TF32 allowed) | 331 (8) | `Conv + reshape + Add` (linear + residual, 59); `__myl_MoveDivErfAddMulMul` (exact GELU **not** fused into the GEMM, 14); `__myl_MulAddMinMaxMul` (hard-swish); `MatMul` in Myelin | `Linear` per image; `Sdpa`; `LayerNorm`; separate activations; FP32 without TF32 on our side (rung-3 rule) | `crates/ppocr_rs/src/graph/rec.rs`, `body.rs` |
| YOLO11 s (640) | 224 (3) | `Conv + PWN(Sigmoid, Mul)` (SiLU fused, every conv); `Conv + PWN(SiLU) + PWN(Add)` (bottleneck residual fused); `cv1 \|\| cv2` (two 1x1 convs on one input, one launch); `Split_output copy` and reformat copies (concats are copies) ; `__myl_CastMulTanhMulAddMulCast` (a SiLU Myelin did not fuse) | `convmma` with bias + SiLU + residual in the epilogue, concats written in place through strided views (no copy) | `crates/yolors/src/arch/`, `crates/gpu_nn/src/net/tune.rs` |
| Plate detector (YOLO26 n) | 269 (3) | as YOLO11 | as YOLO11 | as YOLO11 |
| SCRFD 10G | 92 (3) | `Conv + Relu`; `Conv + Add + Relu`; head `Conv + scale + Mul \|\| Conv \|\| Conv` (the three heads of a level as one launch) | `convmma` with ReLU / residual / `ReluAfterResidual` fused | `crates/faces_rs/src/scrfd/` |
| PE image 336 / crop 224 (ViT-L/14) | 259 / 262 (1) | per block: `__myl_CastMeanSub...MulAdd` (layer norm, one kernel), `__myl_Fc` (QKV), `__myl_TranResh...Neg...Conc...Mul` (rotary + head layout, one kernel), `__myl_MulAddTranMul`, `_gemm_mha_v2` (fused attention), `__myl_FcAdd` (out-proj + residual), layer norm, `__myl_Fc` (fc1; no separate GELU kernel appears between fc1 and fc2, so GELU sits inside a Myelin GEMM kernel), `__myl_FcAdd` (fc2 + residual) | per block: `LayerNorm`, QKV `Linear` per image, `Rope`, `vit16` flash attention, out `Linear` per image (+ residual as `beta = 1`), `LayerNorm`, fc1 `Linear` per image, **separate `Gelu`**, fc2 `Linear` per image (+ residual). The family runs **eagerly** | `crates/vit_rs/src/arch/graph.rs`; `crates/gpu_nn/src/kernels/linear.rs` |

### 2.3 What the comparison says

1. **For the convolution networks (YOLO, SCRFD, the plate detector, most of ArcFace) we already have TensorRT's
   vertical fusions**: bias, activation and residual in the convolution's epilogue (`convmma`, `common::epilogue`), and
   concatenation without copies, which TensorRT does not even have. The fused-layer names cannot explain the gap there.
   What TensorRT also does is pick a kernel (tactic) per layer **for the batch the profile serves**. Section 3.1 shows we
   do not.
2. **The fusions we lack** are few: PReLU into the convolution (ArcFace, 24 launches), GELU into the 1x1 convolution
   (OCR detector), the norm as one kernel (CCT's DyT is two launches), horizontal fusion of sibling 1x1 convolutions
   (YOLO `cv1 || cv2`, SCRFD heads), and GELU next to fc1 (PE).
3. **The bigger differences are not fusions.** They are structural: per-image GEMM launches where TensorRT runs one GEMM
   over the batch, no CUDA graph for four families, a scalar attention for a head size our tensor-core kernel refuses, and
   convolution tiles picked for batch 1.

## 3. Root causes on our side, with the arithmetic

### 3.1 Convolution tiles are chosen for one image, whatever the batch [E]

`gpu_nn::net::tune::choose` reads the **per-image** output size (`ConvKey` has no batch, on purpose). The module's own
doc says why that is not needed for bits: "the `K` axis is walked in steps of 16 whatever the tile, so the choice cannot
change an output bit". The `convmma` kernel confirms it: every output element is summed by one thread, slice by slice,
in K order (`engine/kernels/op-nn-kernels/src/convmma/conv_mma.rs`, module doc). The key rule is only there so that a
persisted tune table holds for every batch.

What it costs, ArcFace R50 **[P]** (MACs per 112x112 face, counted from `faces_rs::arcface::spec`'s stages):

| Stage | Map | Channels | MACs (G) | Share | Tile `choose` picks at every batch |
|---|---|---|---|---|---|
| stem + layer1 | 112x112, 56x56 | 64 | about 1.07 | 17 % | `T64x64W8` |
| layer2 | 28x28 | 128 | about 1.05 | 17 % | `T64x64W8` |
| layer3 (14 blocks) | 14x14 | 256 | about 3.35 | 53 % | **`T32x32`** (196 pixels x 256 channels = 16 blocks of 64 < 24) |
| layer4 | 7x7 | 512 | about 0.81 | 13 % | **`T32x32`** |

So two thirds of ArcFace's arithmetic runs on the smallest tile even at batch 32, where `M = 32 x 196 = 6,272` rows
would fill the card with `T64x128`. At batch 1 the small tile is right, which matches "close at batch 1, apart at 32".
The same rule puts the CCT reader's fc1/fc2 (512 rows, 112 channels) on `T32x32` and the small pyramid levels of YOLO,
SCRFD and the plate detector on 64x64 tiles.

### 3.2 Linear layers launch one GEMM per image [E]

`gpu_nn::kernels::linear::Linear::run` loops `for image in 0..batch` over `gpu.matmul_bias`, "one product per image so
that an image's bits do not depend on the batch it travels in". `MapLinear` (ArcFace's fc) does the same
(`net/faces.rs`). `attn_gemm` (`kernels/convmma.rs`) loops per image as well.

What it costs **[P]**: PE-L/14 at 336 has 577 tokens. Per image, the out-proj and fc2 GEMMs are `577 x 1024` outputs:
with a 128 x 256 CTA tile that is 5 x 4 = 20 CTAs on an 84-SM A6000, a quarter of the card, launched 32 times in a row
at batch 32. They are about 42 % of PE's GEMM work. The CCT reader's GEMMs are smaller still (`512 x 336`, `512 x
112`), so per-image launches there are mostly launch and tail time. TensorRT's QKV and FC layers are single GEMMs over
`batch x tokens` rows (section 2.2).

Bits: a GEMM whose algorithm is fixed (tile, stages, **split-K = 1**, no stream-K) sums each output element in one CTA
in K order, so folding the batch into `M` with the same algorithm should give the per-image bits. cuBLAS promises
bit-identical results only "from a given toolkit version ... on GPUs with the same architecture and the same number of
SMs" (cuBLAS docs §2.1.4 "Results reproducibility"); it does not promise row independence across `M`. So F2 proves it
with a byte test before it switches anything, and keeps the loop where the test fails.

### 3.3 Four families run without CUDA graphs [E]

`frame_engine::models::device::CudaSessions` captures graphs only for the box detectors, the face networks and the
video models; OCR, the plate reader and the ViTs "run eagerly and share `runtime`". The plate reader and the OCR
detector are the two models apart at batch 1, and both are many small launches. Capturing changes no kernel and no bit
(`gpu_nn::net::cuda::graph`, CUDA C++ Programming Guide "CUDA Graphs").

### 3.4 The reader's attention misses the tensor-core kernel [E]

`vit16::takes` accepts head sizes 64 and 32; CCT heads are 56, so `sdpa16` lowers to the scalar `attn_sdpa_f16`. Per
image and block that is 2 x 2 x 512 x 512 x 56 x 2 FLOP, about 117 MFLOP, about 30 GFLOP over 8 blocks at batch 32
**[P]**, all off the tensor cores.

### 3.5 The convolution kernel itself [E/P]

`convmma` tiles stop at 64 x 128 with `BK = 32` and 3 `cp.async` stages, and the epilogue stores one `u16` per element
(`conv_mma.rs` module doc: "one `u16` store per element instead of a `half2` pair"). CUTLASS's SM80 FP16 implicit-GEMM
defaults are larger CTA tiles (128 x 128 and 128 x 256 with `BK = 32` or 64), 3 to 5 stages, and an epilogue that stages
the tile through shared memory for 128-bit stores (CUTLASS `media/docs/cpp/implicit_gemm_convolution.md`,
`efficient_gemm.md`). Step S0 reads the tile sizes of TensorRT's chosen kernels from their names in an Nsight Systems
trace. The kernel lessons record that 64 x 256 tiles were measured and rejected
([04_kernel_lessons.md](04_kernel_lessons.md), `tune.rs` module doc); 128-row tiles were never tried.

## 4. The routes: library or our own kernel

The project's rule is "never hand-roll what a maintained library already does" (00_plan §5.3: cuBLASLt from the start,
cuDNN only per layer on a recorded measurement). Per fusion:

| Need | Library route | Cost of the library | Own-kernel route | Choice and reason |
|---|---|---|---|---|
| Batched linear (3.2) | cuBLASLt, already shipped (`libcublasLt.so.13`, cudakit 0.3.0 `Matmul`). One GEMM with `M = batch x rows` needs no new API when an image's rows are contiguous (`layout.img == rows x layout.pix`); a strided batch needs `CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT` / `STRIDED_BATCH_OFFSET`, which cudakit's `Matmul` does not expose | none (already in the image) | none | **cuBLASLt.** Pin the algorithm per per-image key with `Gpu::matmul_plan_with(spec, algo)` and `matmul_algo_config` (cudakit 0.3.0 docs) so the batch never changes it. A strided-batch builder goes on the upstream ledger ([03_upstream_ledger.md](03_upstream_ledger.md)) only if F2 meets a strided layout |
| GELU next to a GEMM (PE fc1, OCR `pw1`) | cuBLASLt `CUBLASLT_EPILOGUE_GELU_BIAS` (cudakit `Epilogue::GeluBias`) | none; but cuBLASLt's GELU is the **tanh approximation** (cuBLAS docs, `cublasLtEpilogue_t`), the models use exact erf GELU, and cudakit's docs record cuBLASLt not fusing GELU for TF32 operands on one card | a GELU (erf) act code in the `convmma` epilogue when the 1x1 runs there | **Try cuBLASLt `GeluBias` first (F6) under the unchanged rung-4 bars**; if any bar fails, keep the separate kernel for PE and move OCR's `pw1` to `convmma` with an erf act code (K3). Never widen a bar to admit tanh |
| Conv + bias + act + residual (all CNNs) | CUTLASS 2.x/3.x SM80 implicit GEMM with `LinearCombinationSilu`/`LinearCombinationGELU`/`LinearCombinationResidualBlock` epilogues or the epilogue visitor tree (BSD-3-Clause; headers `include/cutlass/epilogue/thread/linear_combination_{silu,gelu,residual_block}.h`, `include/cutlass/epilogue/threadblock/fusion/visitors.hpp`, verified 11 Dec). cuDNN 9 graph API: conv-fprop with a pointwise epilogue chain on NHWC, compute capability 8.0/8.6 included (cuDNN docs, "Graph API", generic runtime fusion engines) | CUTLASS: C++ templates, so a cubin built offline with nvcc (the builder image has `ptxas` only; it needs the toolkit) and a launch ABI mirrored in Rust; no runtime size. cuDNN: 847 MB of `libcudnn*.so.9` in the export image plus `libnvrtc` 110 MB, which the runtime-compiled engines `dlopen` (cuDNN "Building and Running a cuDNN Dependent Program"), against a frame-engine budget of 750 MB of which cuBLASLt is 552 MB (00_plan §8); `cudakit::dnn` wraps only FP32 NCHW `ConvBiasActivationForward` with ReLU, no FP16 NHWC and no graph API | `convmma` already fuses bias, act and residual; what it lacks is tiles and pipeline depth (3.5), whose ideas CUTLASS documents | **Own kernel (K1, K2), with CUTLASS as the documented design and as the yardstick**: run `cutlass_profiler --operation=conv2d` on the hot layer shapes in a scratch container on GPU 1 (S0) and set K1's bar from it. Escalate to CUTLASS cubins only if K1 stays more than 1.3x behind CUTLASS's profiler time on the hot layers after one rerun. **cuDNN rejected** for the image budget, the NVRTC runtime dependency (the engine loads no NVRTC by design) and the missing FP16 graph binding. CuTe DSL is not an option: its own SLA (CUTLASS `media/docs/pythonDSL/license.rst`) is not BSD and limits distribution |
| PReLU in the conv (ArcFace) | CUTLASS has no per-channel PReLU functor ready-made; cuDNN pointwise would need `CMP_GT` + `BINARY_SELECT` | as above | one more act code reading a per-channel slope | **Own kernel (K2)**: the epilogue already reads a per-channel bias the same way |
| DyT, SE gate, layer norm + rotary | none applies (pointwise chains on our own layouts) | | one pointwise kernel per chain | **Own kernel (K2, K3)**, written so the intermediate FP16 rounding of today's sequence is kept: then the fused output is byte-identical to the unfused one |
| Attention, head 56 | cuDNN SDPA (same budget objection); TensorRT plugins carry binaries | | zero-pad heads 56 -> 64 so the existing `vit16_attn_h64_f16` takes them, no kernel change | **Padding (F4)**: zero channels add exact zeros to every dot product, and the extra output channels are dropped by zero weight columns in the out-proj |
| Later: FP32 networks (OCR recogniser, FP32 rows) | TF32 in cuBLASLt (`Math::Tf32`, already offered for PE) | none | a TF32 `mma.m16n8k8` path in `convmma` | not in this plan's lanes: the FP32 rung-3 rule (no TF32) stands; a TF32 product row is a separate owner question (section 9) |
| Later: INT8 | | | | research only (00_plan §5.3; PE INT8 failed its gates) |

Layout: the native path is already NHWC (channels-last) with channel strides padded to multiples of 8, which is the
layout TensorRT's FP16 convolution tactics and CUTLASS's `TensorNHWC` kernels use. No layout lane is needed.

## 5. The ranked list

Ranked by expected gain on the models where the gap is largest. Gains are **[P] estimates** from sections 3.1 to 3.5 on
native time; S0 replaces them with measured shares before any lane after wave A starts. "Bits" says which bar applies:
**exact** = the new program's output bytes equal today's program's on every model it touches, at batch 1, 8 and 32;
**rung 4** = the unchanged FP16 product bars of 00_plan §7 (`scripts/bench/parity_gates.json`, the per-model cosine
and decode bars) plus the kernel's own `engine/kernels/tolerances.toml` row made by 00_plan §7's rule.

| # | Change | Lane | Models | Expected native gain [P] | Bits |
|---|---|---|---|---|---|
| 1 | Conv tile chosen for the served batch (`M = batch x pixels`) | F1 | ArcFace (two thirds of its MACs leave `T32x32`), CCT fc1/fc2, YOLO, SCRFD, plate detector at batch 8 and 32 | ArcFace batch 32: 25-45 % off; YOLO/SCRFD batch 32: 5-15 % | exact |
| 2 | One cuBLASLt GEMM over the batch with a pinned split-K-free algorithm | F2 | PE (out-proj and fc2 run on a quarter of the card per image), CCT reader, OCR recogniser, ArcFace fc | PE batch 32: 15-30 %; reader batch 32: 15-25 % | exact (proved by test; else the loop stays) |
| 3 | CUDA graphs for OCR det, OCR rec, the CCT reader, PE | F3 | plate reader, OCR det (the two models apart at batch 1) | reader batch 1: 30-50 %; OCR det batch 1: 15-35 % | exact |
| 4 | Larger `convmma` tiles (128 x 128, 128 x 256, 128 x 64), 4 stages, 128-bit epilogue stores through shared memory | K1 | every CNN at batch 8 and 32 | 15-35 % on the conv time of YOLO, SCRFD, ArcFace, OCR det | exact (K order unchanged; emulation `gpu_nn::reference::convmma` unchanged) |
| 5 | Reader attention on `vit16` by zero-padding heads 56 -> 64 | F4 | plate reader | reader batch 32: 15-25 % | rung 4 |
| 6 | Epilogue and pointwise fusions: PReLU into conv1 (ArcFace), DyT as one kernel (CCT), SE gate scale fused with the pool's consumer (OCR det) | K2 | ArcFace, reader, OCR det | 3-8 % each | exact (intermediate FP16 rounding kept) |
| 7 | GELU next to the GEMM: cuBLASLt `GeluBias` (PE fc1, OCR `pw1`), else erf act code in `convmma` | F6, K3 | PE, OCR det | PE 3-5 %; OCR det 5-10 % at batch 1 | rung 4 |
| 8 | Horizontal fusion of sibling 1x1 convs (YOLO `cv1 \|\| cv2`, SCRFD heads) into one `convmma` launch over concatenated weights | F5 | YOLO, SCRFD, plate detector | 1-4 % | exact (each output element's K sum is unchanged) |
| 9 | Layer norm + rotary as one kernel (PE) | K3 | PE | 1-3 % | exact |

By model, in gap order: plate reader = 3, 2, 5, 1, 6 (DyT); ArcFace = 1, 4, 6 (PReLU), 2 (fc); OCR det = 3, 7, 4, 6
(SE); OCR rec = 2, 3 (its FP32 gap is mostly TF32, section 4); YOLO and SCRFD = 1, 4, 8; PE = 2, 7, 3, 9.

## 6. Step S0: measure before lanes after wave A (coordinator, wave job, GPU 1)

Wave A (F1, F2, F3, K1) is safe without S0: every one of its changes is exact. S0 runs in the first wave window and
decides waves B and C.

1. **Nsight Systems per model**, native and TensorRT executors, batch 1, 8 and 32, on GPU 1
   (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`), through the existing bench
   `crates/frame_engine/tests/permodel_timing_device.rs` (one test name per model), e.g.
   `timeout 900 nsys profile -t cuda,nvtx --cuda-graph-trace=node -o <repo>/.claude/tmp/s0/<model>_<executor>_b<n> <test command>`,
   then `nsys stats -r cuda_gpu_kern_sum`. Record per model: launches per batch, the ten heaviest kernels and their
   share, GPU-idle time between launches (host-bound or not). TensorRT's kernel names carry tile sizes and stages
   (e.g. `..._tilesize128x128x64_stage4_...`): reading a profiler's kernel names on our own run is the documented use
   of Nsight and of the engine inspector, not reverse engineering.
2. **Optional detailed engines** (only if the kernel names leave a layer unclear): rebuild a **scratch** copy of the
   ArcFace and YOLO11 FP16 engines with `trtexec --onnx=<the product ONNX> --fp16 --profilingVerbosity=detailed
   --exportLayerInfo=<json> --exportProfile=<json>` in the export image on GPU 1, output under `<repo>/.claude/tmp/s0/`.
   Never written into the model repository; never replaces a product engine.
3. **CUTLASS yardstick**: `cutlass_profiler --operation=conv2d --n=32 ...` for ArcFace layer3/layer4 and the three
   heaviest YOLO11 and OCR-det shapes from step 1, built in a scratch container (`nvcr.io/nvidia/cuda` devel image,
   CUTLASS 4.9.0 source), GPU 1, deleted after. Its times set K1's bar (section 7, K1).
4. Write the measured shares into this file's section 5 (replace the [P] estimate column with [E] values, native times
   only) and the TensorRT comparison into the private rows. Wave B starts from that table.

GPU 1 is an RTX 3080 Ti (sm_86, 80 SMs, 12 GB): its rows are comparisons on one card, not A6000 figures. The A6000
confirmation is window W2 on a booked GPU 0 window (section 8). GPU 2 is never used.

## 7. Lane cards

Every lane: own worktree `<repo>/.claude/worktrees/<lane>` on `lane/<lane>` from the wave's base; the main checkout's
`.venv`, `node_modules` and Rust caches (`scripts/dev/native_cargo.sh`, own `CARGO_TARGET_DIR`); one commit per concern,
hooks on (never `--no-verify`); no push, no merge; **no GPU, compose, integration or full-suite run in a lane**: device
tests are written and listed "owed to the wave"; red-then-green at unit level (host emulation, lowering tests). One
kernel writer per wave ([11_build_test_once_plan.md](11_build_test_once_plan.md) §2.1): only the K lane of a wave touches
`engine/kernels/`, `crates/gpu_kernels_ptx_*` or `crates/gpu_nn/src/kernels/embedded.rs`; its build runs once in that
lane (`docker/kernel-builder/run.sh build <area>` then `check --rebuild`). Read the docs of every package you touch at the
pinned version (cudakit 0.3.0 on docs.rs, cuBLAS 13 `cublasLt` pages, CUTLASS 4.9.0 docs) and cite the pages in the
commit body.

Checklist for every brief (corner cuts that cost us before):
1. Names, files and functions come from the code, not from this plan's prose; a mismatch is reported, not guessed.
2. No bar in `tolerances.toml`, `parity_gates.json` or a test assertion is widened, ever; a new entry point gets a new
   row by 00_plan §7's rule.
3. "exact" means bytes, compared on device by a test owed to the wave, not a tolerance.
4. A fallback path stays only where a test shows the new path cannot hold (and the reason is in the code).
5. No dead code: the superseded path is deleted in the same lane unless item 4 keeps it.
6. Batch invariance (BI-1) tests keep passing; none is relaxed.
7. Deviation from the card: ask the coordinator first.
8. Report: commits, tests added (red seen), device tests owed, anything refused.

### Wave A (host lanes in parallel; K1 is the wave's kernel writer)

**F1 conv tile by the served batch** (Sonnet, effort medium)
- Files: `crates/gpu_nn/src/net/tune.rs` (`choose`, `ConvKey`, `TuneTable`), `crates/gpu_nn/src/net/cuda/lower16.rs`
  (`conv16`, `tiles.conv(c)`), the `TileChoice` trait in `crates/gpu_nn/src/net/cuda/`, the capture path in
  `crates/gpu_nn/src/net/cuda/graph.rs` (one graph per batch size, so a lowering per batch size). Read the call sites of
  `TileChoice` first; programs are lowered per batch for capture, so the batch is known at lowering.
- Change: `choose` takes `rows = batch x pixels` (yolo.cu's own rule, which the module doc says it deviated from only for
  the key rule); the persisted tune table keys gain the batch bucket (1, 2-8, 9+), measured rows owed to the wave. Update
  the module doc: the tile is per served batch because it cannot change a bit.
- Tests: host test that ArcFace layer3 at batch 32 picks `T64x128` and at batch 1 keeps `T32x32` (red first);
  existing `numerics_convmma.rs` emulation tests unchanged; device test owed: ArcFace, YOLO11, SCRFD, CCT program
  outputs byte-identical before/after at batch 1, 8, 32 (`crates/faces_rs/tests/`, `crates/yolors/tests/device_gpu.rs`,
  `crates/vit_rs/tests/device_gpu.rs`), plus the BI-1 tests.
- Rows owed (wave, GPU 1): permodel rows for ArcFace, YOLO11, SCRFD, plate detector, plate reader at 1/8/32.

**F2 one GEMM over the batch** (Sonnet, effort high: bits)
- Files: `crates/gpu_nn/src/kernels/linear.rs` (`Linear::run`, `product_of`), `crates/gpu_nn/src/net/faces.rs`
  (`MapLinear`), the plan store in `crates/gpu_runtime/src/plans.rs` (persisted algorithms).
- Change: the plan key stays the per-image geometry; its algorithm is chosen once (cuBLASLt heuristic at the per-image
  shape, or tuned at a fixed representative batch), forced to split-K 1 and no stream-K through
  `matmul_algo_config`/`matmul_plan_with` (cudakit 0.3.0); when the views are contiguous per image
  (`layout.img == rows x layout.pix` for source and destination), run one launch with `rows x batch` rows using that
  algorithm (`cublasLtMatmulAlgoCheck` through cudakit refuses an algorithm that cannot take it: then the loop runs and
  the reason is logged once). `attn_gemm`'s per-image loop is out of scope (YOLO's C2PSA runs the flash arm).
- Tests: host test of the contiguity rule and the plan key (red first); device test owed: for every linear shape of PE
  336, PE 224, the CCT reader and the OCR recogniser, batched output bytes equal the per-image loop's at batch 1, 8, 32
  (`crates/gpu_nn/tests/gpu/`); BI-1 tests. If any shape fails the byte test, that shape keeps the loop (checklist 4).
- Rows owed: PE 336, PE 224, plate reader, OCR rec, ArcFace at 1/8/32.

**F3 graphs for the eager families** (Sonnet, effort high)
- Files: `crates/frame_engine/src/models/device.rs` (`CudaSessions`, `session_runtime`), the OCR, CCT and ViT session
  constructors it calls, `crates/gpu_nn/src/net/cuda/graph.rs` (`CapturedSession`, `PerBatch`).
- Change: the OCR recogniser (per batch size), the CCT reader (per batch size), PE 336 and 224 (per batch size) and the
  OCR detector (per shape bucket at its served batch) get a session runtime of their own and captured graphs, as the
  face networks do. cuBLASLt plans are built in the eager first run before capture (graph.rs module doc). VRAM per
  captured graph is recorded in the lane report (the arena is reused; graphs add little).
- Tests: host tests that the families report capture; device tests owed: graph replay output bytes equal the eager run
  for each family at every captured size (`crates/gpu_nn/tests/gpu/capture_isolation.rs` pattern); a session unload
  and reload leaves no runtime leak.
- Rows owed: OCR det 640 and 960 at batch 1, plate reader 1/8/32, PE 1/8/32, OCR rec 1/8/16.

**K1 larger tiles and a deeper pipeline in `convmma`** (Sonnet, effort high; the wave's kernel writer)
- Files: `engine/kernels/op-nn-kernels/src/convmma/conv_mma.rs` (new `tile_entry!` lines), `.../convmma/mod.rs`
  (`STAGES`, `tile_shared_bytes`), `engine/kernels/manifest.toml`, `engine/kernels/tolerances.toml` (new rows, class
  `exact` against the emulation), `crates/gpu_nn/src/kernels/convmma.rs` (`Tile` enum, launcher, dynamic shared memory
  opt-in above 48 KiB), `crates/gpu_nn/src/net/tune.rs` (`choose` offers the new tiles), `crates/gpu_nn/src/reference/`
  (the emulation needs no change: K order is unchanged; prove that in a host test).
- Change, in this order, each a commit: (a) entries `t128x128` (2x2 warps of 64x64, MI 4, NI 8), `t128x64`, `t128x256`
  (2x4 warps), checking `ptxas -v` for zero spills and recording registers (kernel lessons: shrink the warp tile rather
  than spill); (b) `STAGES` 4 where shared memory allows (per-tile stage count is a const generic); (c) an epilogue that
  writes the FP16 tile to shared memory and stores 16 bytes per thread when the destination view's pixel stride and
  base are 16-byte aligned, the scalar store otherwise. The values stored are the same rounded halves.
  Use the typed `ldmatrix_x4` shared forms the kernel lessons recommend.
- Tests: `numerics_convmma.rs` emulation equality for the new entries on odd shapes (red: the entry missing); device test
  owed: every new tile byte-identical to `T64x128` on the ArcFace, YOLO11 and OCR-det layer shapes, at batch 1, 8, 32
  (`crates/gpu_nn/tests/gpu/convmma.rs`); `cargo xtask kernels check`.
- Bar (set by S0 step 3): on GPU 1, K1's best tile per hot layer within 1.3x of CUTLASS's profiler time, else the CUTLASS
  escalation of section 4 is opened as a new card.
- Rows owed: `conv_speed`-style per-layer times (extend `crates/gpu_nn/tests/gpu/conv_speed.rs` to `convmma` at batch
  32), then permodel rows for every CNN.

### Wave B (after S0; F4, F5, F6 in parallel, K2 the kernel writer)

**F4 reader attention on tensor cores by head padding** (Sonnet, effort high)
- Files: `crates/vit_rs/src/cct/graph.rs` (`block`, `reducer`, `scratch`: the QKV view becomes `3 x heads x 64`),
  `crates/vit_rs/src/cct/weights.rs` and the recipe layer (zero rows in the QKV weight and bias, zero columns in the
  out-proj weight), `crates/vit_rs/src/cct/reference.rs` (unchanged maths: the padding is exact zeros).
- The reducer's 4 heads of 28 pad to 32 (`vit16_attn_h32_f16`).
- Tests: host lowering test that every CCT `Sdpa` lowers to `SdpaFlash16` (red first); the CPU reference of the padded
  program equals the unpadded one bit for bit in f64 (zeros); device test owed: rung-4 bars of the plate reader
  (best class of every slot identical on `oi_plates_300` crops, the reader's logit bar) unchanged.
- Rows owed: plate reader 1/8/32.

**F5 horizontal fusion of sibling 1x1 convolutions** (Sonnet, effort medium)
- Files: `crates/yolors/src/arch/` (C3k2 `cv1`/`cv2` siblings, the head's parallel 1x1s), `crates/faces_rs/src/scrfd/`
  (score/box/landmark heads of a level), the weight recipes (concatenate along output channels), the view layout so
  each consumer reads its channel range of one buffer.
- Bits: each output element's K sum is unchanged, so exact. Tests: lowering tests (one `ConvMma` where two were); device
  bytes owed.
- Do this lane only if S0 shows the sibling launches above 2 % of the model's time.
- Done (lane v8-fuse-siblings, 12 Dec; the 2 % condition was waived by the owner): YOLO `C3`/`C3k` `cv1`||`cv2`, the plain
  class tower's first 3x3 pair of each head level, and SCRFD's `reg`||`kps` (3x3, not 1x1). SCRFD's `cls` (sigmoid) is
  left as its own launch, because a launch has one activation.
- Follow-up (owner K2/K3): a per-channel-range activation in `convmma`'s epilogue, then SCRFD's three heads per level
  become one launch (`Builder::conv_siblings` takes a third range).

**F6 GELU with the GEMM through cuBLASLt** (Sonnet, effort medium)
- Files: `crates/gpu_nn/src/kernels/linear.rs` (`Epilogue::GeluBias` when the step is followed by a `Gelu` on the same
  view), the lowering that merges `Linear` + `Gelu` (`crates/gpu_nn/src/net/cuda/lower16.rs`), PE (`vit_rs/src/arch/graph.rs`)
  and OCR (`ppocr_rs/src/graph/body.rs`) programs.
- Bar: rung 4 unchanged (PE cosine and recall bars, OCR det map and DB boxes identical bars). Fail -> revert for that
  model and record why; OCR's `pw1` then goes to K3.
- Status (12 Dec, lane `v8-fuse-gelu`): `Linear::run_gelu` (FP16, no residual), `Op::LinearGelu16`, `Fp16Program::with_gelu_epilogue` / `SessionOptions::gelu_epilogue`. **PE image encoder: kept** (real weights, GPU 1, 16 COCO photos per bucket: min cosine 0.999982 at 336 and 0.999912 at 224, base 0.999981 and 0.999879, bar 0.999). **OCR detector: reverted**: 640x640, 16 images, base FP16 matched every box at IoU 0.95 (16 of 16 images identical) while the fused form matched 13 of 16 images (one box at IoU 0.59), below the 0.98 image bar; `pw1` goes to K3 (erf act code in `convmma`). Owed: nsys single-kernel check.
- Device check owed: nsys shows one kernel for the GEMM + GELU (cudakit's `Epilogue::Gelu` doc records cuBLASLt running
  a separate epilogue kernel for TF32 on one card; FP16 is what this lane uses, check anyway).

**K2 epilogue and pointwise fusions** (Sonnet, effort high; the wave's kernel writer)
- (a) PReLU act code in `convmma`: a per-channel slope operand read like `bias`; the epilogue rounds the conv result to
  FP16 and back before the PReLU, so the bytes equal today's `convmma` + `convmma_prelu_f16` pair. ArcFace's `block`
  (`crates/faces_rs/src/arcface/graph.rs`) lowers conv1 + `prelu` to one step; the stem's `First` + `prelu` stays unless
  S0 shows it matters. Delete the separate PReLU launch where it is no longer used (checklist 5).
- (b) DyT as one pointwise kernel: `sigmoid(2 alpha x)` rounded to FP16 as today, then `2 gamma s + (beta - gamma)`
  rounded; `crates/vit_rs/src/cct/graph.rs` `dyt` lowers to one step. The two depthwise 1x1 launches go.
- (c) SE gate: only if S0 shows the OCR det SE launches above 3 %: fuse `ChannelScale` into the next `dw` or `Linear`'s
  input is not possible with cuBLASLt, so fuse `GlobalPool` + `se1` + `se2` (tiny) into one kernel per block instead.
- Tests: emulation rows per new entry (`exact`), host tests red first; device bytes owed for ArcFace, the reader and
  OCR det against the unfused program at batch 1, 8, 32.

### Wave C (only what S0 and wave B's rows still justify)

**K3**: an erf GELU act code in `convmma` and OCR's `pw1` moved from cuBLASLt to `convmma` (if F6 failed for OCR); the
PE layer norm + rotary pointwise kernel. Rung 4 for the GELU move (different K order from cuBLASLt), exact for the
layer norm + rotary fusion. **F7**: the CUTLASS cubin escalation, only if K1 missed its bar; its card is written then
(nvcc in the builder image, a C `extern "C"` wrapper per configuration, BSD-3 attribution in `ATTRIBUTION.md`).

## 8. Proof and windows

| What | Where | Proves |
|---|---|---|
| Byte equality old program against new, per model, batch 1, 8, 32 | wave run, GPU 1 | the exact rows of section 5 |
| BI-1 (batch 1 against batch 8 bits) | wave run, GPU 1 | batch invariance kept |
| Rung 4 bars (`parity_gates.json` profile `precision`, family bars of 00_plan §9.3) | wave run, GPU 1 | F4, F6, K3 |
| `permodel_timing_device.rs` rows, native and TensorRT, ABAB, same minute | **W1**, GPU 1, after each wave | the gain of each lane; ranks recomputed; ratios to the private rows |
| nsys per model, launch count and GPU idle | W1, GPU 1 | the fusion happened (fewer kernels) and the host is no longer the limit |
| The same permodel rows on the A6000 | **W2**, a booked GPU 0 window, once after wave B | the card the owner's rows were measured on |

A lane's gain counts only when the permodel row moves beyond the run-to-run spread of the same row (two runs back to
back). The final bar is the plan-09 per-family choice: `auto` prefers whichever executor is faster on the plan's photos/s.

## 9. Open for the owner (one batch, recommendations given)

1. **TF32 for the FP32 networks** (OCR recogniser, the FP32 rows): TensorRT's FP32 engines use TF32; ours do not, by the
   rung-3 rule. Recommendation: keep FP32 exact as the reference path, and add the OCR recogniser in FP16 (as every other
   model already is) rather than a TF32 product path.
2. **CUTLASS in the build** if K1 misses its bar: adds nvcc to the kernel-builder image (no runtime size). Recommendation:
   yes, decided on S0's numbers.
3. **cuDNN**: rejected here for size and NVRTC (section 4). Recommendation: keep rejected; revisit only if a future card's
   conv tactics cannot be matched.

## 10. Sources

- TensorRT repository README and `tools/`, `plugin/` listings: https://github.com/NVIDIA/TensorRT (read 11 Dec 2026).
- TensorRT SLA §1.1(3), §2.1, supplement §2: https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html.
- cuDNN SLA §2.1, supplement §2: https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html.
- TensorRT "Engine Tools and Debugging" (IEngineInspector, ProfilingVerbosity, `--profilingVerbosity=detailed
  --dumpLayerInfo --exportLayerInfo`): https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-tools.html.
- TensorRT Layer Fusion Catalog: https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/fusion-catalog.html.
- cuDNN Graph API (runtime fusion engines, ConvolutionFwd g1/g2 rules, NHWC, compute capability 8.0 and 8.6):
  https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html; NVRTC at run time:
  https://docs.nvidia.com/deeplearning/cudnn/latest/installation/build-run-cudnn.html.
- cuBLAS 13 docs: `cublasLtEpilogue_t` (GELU is the tanh approximation), §2.1.4 results reproducibility:
  https://docs.nvidia.com/cuda/cublas/.
- CUTLASS 4.9.0 (BSD-3-Clause): https://github.com/NVIDIA/cutlass, `media/docs/cpp/implicit_gemm_convolution.md`,
  `media/docs/cpp/efficient_gemm.md`, the epilogue headers named in section 4; CuTe DSL licence
  `media/docs/pythonDSL/license.rst`.
- cudakit 0.3.0 (`matmul`: `Epilogue`, `matmul_plan_with`, `matmul_algo_config`; `dnn`: FP32 NCHW only): the crate source
  in the Cargo registry and https://docs.rs/cudakit/0.3.0.
- Our code as cited per row; sizes of `libcudnn*.so.9` and `libnvrtc.so.13` measured in
  `davidamacey/openprocessor
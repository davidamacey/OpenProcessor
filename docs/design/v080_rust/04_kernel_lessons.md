# Kernel lessons: what others learned first

Read this before writing or changing a kernel in `engine/kernels/` or a model crate in `engine/crates/`.
It collects lessons that other projects have measured or hit with cuda-oxide and cudakit, so we do not
pay for them again. Add to it when a lane learns something that would help the next lane. Things worth
reporting upstream go to [03_upstream_ledger.md](03_upstream_ledger.md) instead.

## Where the knowledge lives

| Source | What it is | How to read it |
|---|---|---|
| OpenTranscribe engine, branch `integration/dec-next` | The sibling engine. It runs the same toolchain and the same cudakit line (`shared/v080`). Its proven kernels are flash attention (`nattn`), conv (`nconv`), pooling (`npool`), heads, embeddings, gelu, norm and top-k. Its developer guide `docs-site/docs/developer-guide/engine-kernels.md` gives the rebuild procedure and the byte-for-byte proof. | Read-only, from a local clone of the sibling engine: `git show integration/dec-next:<path>`. Port a kernel with its header and an ATTRIBUTION entry instead of re-deriving it. |
| The cudakit/sam3rs/speakrs author | His blog post "Writing GPU kernels in Rust: speakrs 60x faster than pyannote" (26 Oct 2026) and his NVIDIA/cuda-rust issues 1462 to 1468. | `gh issue view <n> -R NVIDIA/cuda-rust` |
| NVIDIA cuda-rust | The compiler, its book (appendix `supported-features.md`), and examples at the pinned commit. | Read the book in the cargo git checkout at the pin. |
| Reference repos (local read-only clones) | `eider` (Apache-2.0: cuda-oxide attention, cuBLASLt), `grout` (Apache-2.0: cuTile inference, fused norm, CUDA graphs, memory pool), `inferrous` (Apache-2.0: INT8 kernels, research grade), `kernels-community-rs` (no licence: ideas only, never copy). | Read for patterns. |

## Before you write a kernel

1. Check whether OpenTranscribe or `gpu_nn` already has the op at the same precision. If one does, reuse it.
2. Measure what the change can move before building heavy machinery. The speakrs author's exhaustive
   proof harness took five days, and a cheap end-to-end check would have caught most of the same bugs in hours.
   Run the end-to-end parity check early. The per-kernel matrix of every shape, tier and card comes after it.

## Compiler and assembler (cuda-oxide, ptxas)

- **Tensor-core instructions are raw `ptx_asm!`.** This covers `mma.sync`, `ldmatrix` and `cp.async`. cuda-oxide
  emits them only for sm_80 and newer, so sm_75 cards need an unfused path or a typed refusal. Sources:
  OpenTranscribe 731d6352c, cuda-rust #1467.
- **Prefer the typed `ldmatrix_x{1,2,4}_shared_u32` forms.** With an opaque u32 shared address, LLVM hoists part
  of it out of the loop and ptxas can no longer fold the offset into the `LDS` immediate. That costs about 24 SASS
  instructions in a measured kernel. Sources: cuda-rust #1465, llvm-project#233612.
- **Ordering across `sync_threads()` for raw pointers and `ptx_asm!` is not documented.** Where shared-memory order
  matters, make those accesses side-effecting asm (cuda-rust #1463).
- **ptxas over-unrolls small loops with a constant trip count.** It issues every load at once. Hand-emit
  `.pragma "nounroll"` (cuda-rust #1468).
- **`#[unroll]` works on counted `while` loops**, not on `for` loops or helpers. Large warp tiles spill accumulators
  to local memory, so shrink the tile rather than accept spills. Check ptxas `-v` for registers and spill bytes in
  every area.
- **sm_75 scalar intrinsics** (`fma_rn_f32`, `mul_rn_f32`, `ex2_approx_f32`) were floored at sm_80 (#1462).
  cuda-oxide v0.5.0 added sm_75 scalar intrinsics, so check before reaching for a `ptx_asm!` workaround.
- **These work** (OpenTranscribe kernels, book appendix): static and dynamic `SharedArray`, const generics, generics
  with trait bounds (static dispatch), raw pointers across inlined helpers. Rust float methods lower to libdevice.
  Use wide vector loads only where data is moved.
- **Rounding that must not change.** Write the round-to-nearest out explicitly, because ptxas may contract it
  (OpenTranscribe 42571def4). Exact FP32 means no TF32 (OpenTranscribe 98bf3860f).
- **Never read out of bounds.** A position outside its table writes a NaN row or is clamped (OpenTranscribe
  18081f4d5, 4a9327694, 27c14f3cb).

## What changed with cuda-oxide v0.5.0

Both projects moved to v0.5.0 (commit `32b93c104dc6`) on stable Rust 1.99.1. OpenTranscribe rebuilt every area
byte-identical with no source change; our wave-1 build needed only the `#[device]` fixes below.

- **A `&[T]` parameter is a read-only load** (`ld.global.nc`). Never write a buffer passed as `&[T]` in the same
  launch, and never alias source and destination. Registers rose on some OpenTranscribe kernels for this reason
  (72 to 87 at most on sm_86); try `#[launch_bounds]` if one slows down.
- **`SharedArray` indexing is bounds-checked** and emits `trap`. `#[kernel(unchecked_indexing)]` opts out; use it
  only where the index is proven in range, with a comment saying why.
- **A helper that reads the thread index must be `#[device]`**, and a `#[device]` function takes no `impl Trait`
  parameter (use a named generic). `#[inline(always)]` beside `#[device]` is a warning, because `#[device]`
  already inlines.
- **Native `max.f32`/`min.f32`** are emitted with no source change; a `+0`/`-0` tie returns `+0`.
- **libdevice is reflected with `PREC_SQRT`/`PREC_DIV` = 1.** Explicit `_rn` libdevice operations still stop FMA
  contraction (OpenTranscribe 42571def4).
- **`redux.sync` helps only `u32`/`i32` reductions on sm_80+**; its `f32` form needs sm_100a/103a, so softmax
  and layer-norm keep the shuffle butterfly.
- **Host `cargo check`/`clippy` of a kernel crate on stable needs `RUSTC_BOOTSTRAP=1`** (E0554 otherwise);
  `cargo oxide` sets it itself.
- **The hidden unroll marker changed form** to `__unroll_config(const { __unroll_factor(N) })` (found in sam3rs).
- **The tensor-core area built unchanged.** `convmma` (mma.sync, cp.async, ldmatrix-free fragments, shared memory above
  48 KiB for no tile) compiled on v0.5.0 with no source change; `ptxas -v` for sm_80 shows no spills, 61 to 100 registers
  for the five tile entries, 140 for the fused attention, and local frames of 48 to 160 bytes (fragment arrays).
- **128-row `convmma` tiles (plan 12 K1, 11 Dec).** `t128x128` (2 x 2 warps of 64 x 64), `t128x64` (2 x 2 warps of
  64 x 32) and `t128x256` (2 x 4 warps of 64 x 64) compile unchanged from the same `run::<..>` body: `ptxas -v` sm_80 and
  sm_86, no spills, 222, 144 and 242 registers (255 is the limit). The typed `ldmatrix_x4_shared_u32` with one
  `cvta_generic_to_shared_u32` per tile array compiled in the same body and every old tile's output digest on 54 layer and
  batch cases (GPU 1) is unchanged, registers of the old entries 55 to 94 against 61 to 100 before. A tile above 48 KiB
  needs `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` at load (`gpu_nn::kernels::convmma`);
  `cp_async_wait_group` takes a compile-time constant, so a stage count that varies needs a literal in each arm
  (`if STAGES == 4 { wait(2) } else { wait(1) }`, both arms literal). The three 128-row tiles run four stages (`STAGES` is
  a const generic of the body and an argument of `tile_entry!`); with four stages sm_80 uses 145, 220 and 238 registers
  and still no spill.
- **Staged 16-byte epilogue (plan 12 K1 c).** The tile goes to shared memory (`BM x (BN + 8)` halves, one 16-byte segment
  of row padding against bank conflicts) and a thread stores one `cuda_device::vector::U16x8` (`ld.shared` 128-bit, a
  generic `st.v4`) where the view's strides are multiples of 8 and its base is 16-byte aligned; any other view, and a
  partial group of channels, takes `u16` stores. A mutation that skipped the alignment check died with
  `CUDA_ERROR_MISALIGNED_ADDRESS` in the device test, so the test sees it. The epilogue's loops stay rolled, which copies
  the accumulators to the stack after the mainloop (`STL`/`LDL`, not spills): an `#[unroll]` epilogue is a candidate if a
  trace shows the epilogue.
- **Now obsolete:** workarounds for the sm_80 floor on scalar intrinsics (`__nv_rsqrtf`, `fma.rn.f32` through
  `ptx_asm!`; OpenTranscribe 28682d9a6, 6a3f6ad9f), and unique names for generic `#[device]` helpers
  (ledger U1).
- **Still true:** `mma`/`ldmatrix`/`cp.async` are sm_80 only (sm_75 variants are typed refusals or stubs);
  shared-memory pointers cannot cross function, closure or struct boundaries (OpenTranscribe uses macros);
  fragment loops need `seq!` to unroll; a libdevice call changes area linking (OpenTranscribe gave GELU its own
  area, b9026a6fd); slice parameters are a pointer and a `u64` length in the ABI (1f5711de5); dynamic shared
  memory above 48 KiB needs a host opt-in.

## What the `track` area (card P7.4) taught

- **A new area rebuilds every area's manifest.** cudakit-build hashes the whole kernel crate directory into each area's
  manifest, and the crate's `Cargo.toml` and `lib.rs` change when an area is added, so `build track` alone leaves the other
  eleven reporting "kernel sources changed". Run `docker/kernel-builder/run.sh build` (all areas, about 3 minutes), then
  `check --rebuild`; the other areas' PTX and cubins come out byte-identical and only their manifest hashes change.
  The `fetch` cache of another checkout may lack crates a newer workspace needs: run `fetch` in your own.
- **A float method can pull in libdevice.** `f32::ceil`, `sqrt`, `exp`, `sin` and `cos` lower to `__nv_*` calls, which
  change how an area links (the `gelu` and `obb` areas exist for that). Keep an area libdevice-free where it can: take
  window, Gaussian, twiddle and colour tables from the host as parameters, round up with an integer cast, and replace a
  gradient's `atan2` with half-wave rectified directional derivatives.
- **One thread per line is enough for a tiny FFT.** A 16 or 32 point radix-2 transform per thread, in place in global memory
  (bit reversal, then `log2 n` butterfly stages), needs no shared memory or barrier and had no spills (40 registers). A
  shared-memory block FFT is the speed arm if the device leg measures the line kernel as the cost.
- **Do not point-sample a region far larger than the feature image.** Bilinear sampling 111 pixels down to 16 aliased a
  fine background into a static pattern the filter locked onto (a moving target was lost). Cell means over up to 8 x 8
  sub-samples fixed it; a smooth test texture, not a pixel-scale one, is the honest fixture for a correlation tracker.
- **Report the parabola's height, not the sample's.** A correlation peak between two samples read 0.3 to 0.5 lower than
  one on a sample, which made the tracker's confidence jump with sub-sample motion.

## What the track speed lane taught (9 Dec, lane v8-track-speed)

- **Profile the serial loops first.** `track_weights_f32` (one thread per target, each adding 256 to 1,024 terms for every
  channel, twice) took 663 us at 4 targets and 10.6 ms at 28 channels and a 32 side, 29 % of the video service's GPU time.
  A block per target with a warp per channel (lane-strided partial sums, then the xor butterfly of `common::block_reduce`,
  the reliabilities in a `SharedArray`) takes 12 us and 26 us. `track_train_f32` (one thread per target and channel adding
  256 terms) became a block of 256 threads per target and channel with `common::block_sum`: 141 us to 12 us. Both kernels
  are more accurate for it (a shorter chain: the device lambda error fell from 6.2e-7 to 3.6e-7), and the emulation had
  to follow the order (`warp_sum` and `block_sum` in `reference::track`, generic over `Real`, so the f64 oracle sums in
  the same order too).
- **A tiny FFT wants a block, not a thread.** The one-thread-per-line FFT kept its line in global memory, so every butterfly
  waited on a store to reach a load: 70 us for 640 lines. One block per image in shared memory, `n * n / 2` threads, one
  butterfly per thread per stage and a barrier between stages, with the row pass and the column pass in one launch (the
  bit reversal done while moving the data, the inverse's `1 / n` scale folded into the moves), runs in 7 us (16 side) and 52
  us (32 side, 28 channels, 16 targets) with the same butterflies, so the result keeps the emulation's arithmetic.
  `SharedArray` indexing is bounds-checked on v0.5.0, so the kernel works through the raw pointer of `as_raw_mut_ptr`, as
  `norm::l2` does, and a `static mut` array per buffer needs no `unsafe` beyond that call.
- **An arg-max is a reduction too.** `track_peak_f32` scanned the 256 to 1,024 samples of a map on one thread (25 to 106 us).
  Every thread starts from the origin sample and takes the first strictly greater sample of its own stride; warp xor
  butterflies (`shuffle_xor_f32` for the value, `shuffle_xor` for the index) and the warp partials keep the larger value
  and, on a tie, the lower index, which is the first maximum in row-major order a sequential scan returns, a NaN origin
  included. 3.5 us to 9.5 us. A planted-tie device test (`gpu/track.rs`) guards the order.
- **Check what the host pays per call, not only the card.** The device backend allocated six buffers a call
  (`alloc_zeros`, `clone_htod`); with cudarc's event tracking on (the default), each slice creates two events and destroys
  them on drop, which is the 56 thousand `cuEventDestroy` of the Nsight profile. The backend now holds one pool sized for
  `maxTargetsPerStream` and copies into the front of it (`memcpy_htod` into a `slice_mut`): 70 to 80 us of host time a
  frame pair (a `learn` and a `localize`) became 27 us.
- **Do not switch event tracking off for a buffer.** cudarc 0.19 (cudakit-cudarc 0.19.10) has
  `CudaContext::disable_event_tracking`, an `unsafe` switch of the whole context: every slice created after it, by any
  thread, goes untracked, and the caller must order every cross-stream use itself (docs: "Safety: It is up to the user to
  ensure proper synchronization between multiple streams"). Seven track launches enqueued in 70 us with tracking on and
  34 us with it off on one thread, so it is worth about 40 us a frame, but the video engine shares the context with the
  decoder and the model streams, and an allocation racing the switch would lose its events silently. Not adopted; the
  pool already removed the create-and-destroy part.
- **A measurement is a cudaEvent pair around several launches, repeated.** `gpu_nn/tests/gpu/track_speed.rs`
  (`OP_TRACK_BENCH=1`) times each kernel alone as a median of 50 samples of 8 launches; two builds run back to back
  agreed within 1 %. A card shared with other work moves a 6 us kernel to 12 us, so compare builds run in the same minute.

## What the blocked sums taught (wave 1d, lane v8-conv-accum)

- **A long FP32 sum in one thread is a defect at 25,000 terms and a tail at 4,000.** A sequential sum of n terms
  has a rounding error that grows as n. Two parity misses had this one cause in two different kernels: the 1.4e-4
  to 5e-4 map of the PP-OCRv6 detector (the squeeze-excite global mean, `yolo_avgpool_f32`, one thread adding up to
  25,600 pixels) and the 2.5e-3 px box tail of YOLO26 s segment (`conv_nhwc_f32`, up to 4,608 terms).
- **Sum in blocks.** 16 terms into a block sum, 16 block sums into a group sum, the group sums into the total: the
  error grows as `16 + 16 + n / 256`, the tiled reduction of production libraries (CUTLASS's split-K partial sums,
  NumPy's pairwise sum). On random sums of 864 to 9,216 terms the mean error fell 3.9x to 10x and the worst 6x to 19x
  against the sequential sum, and three levels of 16 match a full pairwise tree within 1.3x. Nothing needs shared
  memory, a barrier or a different thread mapping, so the kernel keeps one thread per output and its
  batch-invariant bits.
- **Find the kernel before changing one.** The convolution change alone left the OCR detector's miss untouched (1.82e-4
  against 1.84e-4 before): the cause was another kernel. Compare the engine and the framework against a float64
  forward of the same weights, then try one kernel at a time; the host emulation of the program shows which op
  accumulates the most terms (`Step::GlobalPool`, `Step::Window`).
- **The device fuses, the emulation does not.** `acc += a * b` in the kernel is `fma.rn.f32` in the PTX (ptxas and the
  cuda-oxide backend contract it), while the host emulation rounds the product first. Device and emulation therefore
  differ by up to 1.5e-5 on the deepest case whatever the order, and are never bit-identical. A kernel that wants
  the product rounded first must say so (the `_rn` libdevice operations stop the contraction).
- **A sum order is checked by a hand value, not by a tolerance.** `2^24` followed by ones: a sequential FP32 sum
  keeps `2^24` (each `+ 1` rounds back), a block sum recovers the ones of later blocks. The cases in
  `reference_yolo_hand_values.rs` and on the device (`conv::the_dense_conv_adds_in_blocks_on_the_device`) fail on
  the old order and pass on the new one.

## What the video perf lane taught (lane v8-video-perf, 9 Dec)

- **A library call that takes a stream runs on the legacy default stream when given null, and the engine's streams do not
  wait for it.** `cuvidMapVideoFrame` post-processes the picture (block-linear to pitch) on `CUVIDPROCPARAMS::output_stream`.
  With null, a reader on a `CU_STREAM_NON_BLOCKING` stream read the surface before it was written, on 40 of 60 frames
  under load. Give every such call a stream of its own and finish it (or hand an event on) before the consumer reads,
  as the Video Codec SDK's `NvDecoder` does. Look for the same null-stream default in nvJPEG, NPP and cuBLAS calls.
- **Two runs that should agree tell you about races.** The fault showed only as two runs of the same FP32 model on the
  same frames disagreeing on 21 percent of the frames, the stale answer being exactly the one of two frames earlier.
  Diff two identical runs before blaming precision.
- **Profile with graph nodes traced.** `nsys --cuda-graph-trace=node` shows the kernels inside captured graphs; without
  it a graphed model looks free and the eager one carries all the time.
- **Count what a per-slot object allocates on first use.** An nvJPEG encoder state takes its buffers at its first
  encode (27 MiB at 1080p), not at creation; measure per process (`nvidia-smi --query-compute-apps`) after each part.

## Shipping

- **Ship exact cubins for every target beside the PTX.** PTX-only cost a 1.9 s cold JIT against 5 ms warm
  (speakrs). Our targets: sm_75, 80, 86, 89, 90 and 120.
- **Split kernel crates per tier** when crates.io's size limit bites. Our `gpu_kernels_ptx_sm*` crates do this.
- **Cache kernel hashes per process.** speakrs' T4 startup fell from 2.3 s to 0.6 s.
- **The builder runs with no network.** `CARGO_HOME` keeps `bin/` and `cuda-oxide/` (cargo-oxide's backend)
  (OpenTranscribe 8b23655d5). The kernel crate's `cuda-device` revision must equal the installed cargo-oxide revision.

## Speed (measured by speakrs, CNN workload)

- FP16 tensor cores for the conv trunk gave 1.69x end to end on T4.
- Keeping the residual stream in FP16 between blocks saved 8 to 10 %.
- Coalesced FP16 epilogue stores saved 5.3 %.
- Winograd for wide layers added 15 to 16 %.
- A fused conv + abs + max-pool ran 2.1x faster with bit-identical output.
- Use exact batch sizes, never one item at a time for a partial batch.
- Overlap CPU work with the GPU (+20 %), prepare the next batch while the current one runs, and upload
  overlapping inputs once.
- **Cards differ:**
  - On one card FP16 Winograd lost to TF32 (0.64 to 0.71x).
  - On A100, scalar FP32 layers lost 8x to cuDNN's TF32 tensor cores until they moved to TF32 too.
  - Profile on each card. A per-GPU tune that takes under 30 s (our `tune.rs`) pays off.

## FP16 numerics

- FP16 operands with an FP32 accumulator.
- Weights that would overflow FP16 stay off the FP16 path at load (our `weights::fp16` refuses them by name).
- The kernel flags a scaled activation that is not finite or overflowed. The host then reruns that batch in
  FP32 kernels. Return a typed result, never a silent wrong answer.
- A NaN is never selected, so an overflowed pass leaves top-k ranks with nothing to select: they answer
  `(u32::MAX, -inf)` (`common::NO_INDEX`). **Every kernel that indexes with a selection's ids tests for it
  first.** The end-to-end heads did not (the gather, box rows, extras and oriented rows), and the box-row
  kernel trapped on an out-of-range slice index while the session loaded (lane v8-k3-nanfault, found by
  compute-sanitizer: `Trace/breakpoint trap at yolo_decode_rows_f32`). They now write NaN candidates and zero
  rows, as the NMS rows already did through `score > 0`; the cast flag still marks the image for the rerun.
- speakrs' FP16 changed the error rate from 7.0125 % to 7.0118 %. Judge by the task metric, not by bitwise
  equality alone.

## FP16 limits (lane v8-fp16-tol, task #166, 9 Dec)

**The problem.** The five `convmma_f16_t*` rows took their limits from the host emulation's figures doubled. The
tensor cores add in another order, so a few more elements cross an FP16 rounding boundary: 2 ulp, up to 3 elements
in 1,024, relative L2 2.4e-6 against 2e-8. A limit copied from one machine's order fails another correct machine.
Making it wider until it passes would not show that the test can still catch a bug.

**What others do.**

| Source (version read) | Reference | Tolerance |
|---|---|---|
| Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed. (SIAM 2002), section 3.1 | exact inner product | `\|fl(xᵀy) − xᵀy\| ≤ γ_n \|x\|ᵀ\|y\|`, `γ_n = nu/(1 − nu)`, any order. The error is relative to the terms, not to the result. |
| Higham and Mary, "A New Approach to Probabilistic Rounding Error Analysis", SIAM J. Sci. Comput. 41(5), A2815–A2835 (2019; MIMS EPrint 2018.33) | the same | Theorem 3.1: if rounding errors are independent with mean zero, `γ_n` becomes `γ̃_n(λ) ≈ λ√n·u`. That holds with probability ≥ `1 − 2n·exp(−λ²(1−u)²/2)` for any order. Lemma 2.3 is Hoeffding's inequality. |
| Fasi, Higham, Mikaitis, Pranesh, "Numerical behavior of NVIDIA tensor cores", PeerJ Comput. Sci. 7:e330 (2021); "Accurate Models of NVIDIA Tensor Cores", arXiv 2512.07004 | measured hardware | Products are exact. Alignment and normalisation **truncate** (round toward zero). An A100 with FP16 inputs adds 8 products and the accumulator per normalisation, keeping 24 fractional bits. Each step is wrong by less than `2^-23`, with a bias toward zero. |
| CUTLASS `test/unit/conv/device/conv2d_testbed.h`, `gemm/device/testbed.h` (main, tag v4.9.0) | host `reference::host::Conv2d`/`Gemm` in the kernel's accumulator type | FP16 operands are integers in [−5, 5] (`TensorFillRandomUniform(..., bits = 0)`). The result is compared bit for bit (`TensorEquals`), so on such data there is **zero tolerance**. |
| PyTorch `torch.testing.assert_close` (docs 2.15) | caller's expected tensor | `\|a − e\| ≤ atol + rtol·\|e\|`: float16 rtol 1e-3, atol 1e-5; bfloat16 1.6e-2, 1e-5; float32 1.3e-6, 1e-5. An rtol of 1e-3 is about one FP16 step (`2^-10`). The page does not say how the defaults were chosen. |
| Polygraphy `comparator/compare.py` (TensorRT repo main, 2547f7a8) | another runner, usually ONNX Runtime FP32 | atol = rtol = 1e-5 by default. An element fails only when it misses **both**. `check_error_stat` takes `elemwise` (default), `max`, `mean`, `median` or `quantile`. FP16 engines are judged by loosening these per output. |
| MLPerf Inference rules (`inference_rules.adoc`, master d3eba2f2) | the FP32 reference model | Most models must reach 99 % of FP32 accuracy, and a high-accuracy variant 99.9 %. YOLO11l on COCO: 99 % (yolo-99, 0.5287 mAP) or 95 % (yolo-95, 0.5073). |

**The rule (one helper, `engine/crates/gpu_nn/tests/common/fp16_bound.rs`).** Each FP16 output is compared with the
f64 oracle computed on the same FP16 values and rounded once. Per element:

```text
|got − want| ≤ step16(want) + 2·( λ·√n·u_acc·M  +  λ·‖u_t·t‖₂  +  logit terms )
λ = 8,  u_acc = 2^-23,  n = terms + 8 epilogue roundings,  M = L·(Σ|x·w| + |bias|) + |residual|
```

- `step16(want)` comes from the two final roundings, device and oracle, half a step each. It is roughly PyTorch's
  float16 rtol. `gpu_parity::scaled_excess` already subtracts it.
- The accumulation term is Higham–Mary with `f(K) = √n`. `u_acc` is `2^-23`, not `2^-24`, because tensor cores
  truncate. `M` is Higham's `|x|ᵀ|y|` carried through the epilogue. `L` is the activation's largest slope: 1.1 for
  SiLU, 0.25 for sigmoid, 1 for ReLU and none.
- `λ = 8`: the failure probability is `2n·e^-32`, 2.2e-11 for the deepest case (864 terms).
- The factor 2 covers results that cross into the next FP16 binade.
- `‖u_t·t‖₂` (Hoeffding) covers terms rounded on their own before the sum. In the attention, `p` is rounded to FP16
  before `P·V`: `u_t = 2^-11`, or the subnormal half step over `p`. The logit terms carry the FP32 error of `q·k` and
  the scale, of the `exp` argument and of `exp` itself (libdevice, 2 ulp) into `p`.
- The row in `tolerances.toml` is `max_scaled_excess = 1`, with the per-element scale set to that bound. No measured
  figure appears in it.

The same rule is used for `convmma_f16_t*` (5), `convmma_attn_f16`, `convmma_first_u8_f16`, `convmma_dw_f16` and
`convmma_maxblur_f16`. Rows that only move bits stay `exact` (vtrans, prelu, maxpool, upsample, both casts).

**Limits of the rule.**

- Truncation is biased, so Model 2.1 (mean zero) holds only approximately. With zero-mean terms (every leg's data)
  the partial sums wander and the drift stays of order `√n`. With terms of one sign, it grows as about `n/6` FP32
  steps of `M`. That stays under the bound up to n ≈ 9,000. Deeper same-sign sums need the deterministic `n·u_acc`.
- The bound allows a one-step flip in every element, so a store that truncates instead of rounding to nearest
  passes it. The integer case (CUTLASS's method) catches that store: the sums are exact, values above 2,048 need
  rounding, and ties are included (538 such sums on the host).

**Faults that must miss the bound by at least 2x** (`numerics_convmma.rs`, host; ratio = worst element's excess over
its bound):

| Fault | Ratio over the five conv cases |
|---|---|
| one product dropped (last channel of the centre tap) | 115 to 20,526 |
| the last 16-wide K slice dropped (tile edge) | 620 to 86,579 |
| outputs written one pixel off (wrong offset) | 5,479 to 105,410 |
| FP16 accumulator (HFMA per term) | 13.6 to 70 |
| 0.5 % gain error (wrong scale) | 15.2 to 353 |

Other rows: depthwise centre tap dropped 35,195 and 58,341, depthwise 0.5 % gain 522 and 505, first layer divisor
256 for 255 209, first layer wrong centring 83,938, max blur one pixel off 246,248, attention 1 % gain 4.1.

Red proof: with λ raised to 8,000 (a bound 1,000x too loose) four of these tests fail: the conv faults, the
depthwise, the first layer and the attention. At λ = 8 they pass.

**Device (RTX A6000, GPU 0, 9 Dec).** All five tiles on eight cases: at most 2 ulp, at most 5 differing elements
(5 of 8,000), relative L2 up to 4.7e-5. The largest share of its bound any element uses is 6.3e-4: the deep case's
2-ulp element near zero. Bounds per element run from 1.8e-5 (1x1, 16 terms) to 1.3e-2 (3x3, 864 terms of
magnitude about 200). On integer data all 40 tile and case pairs match the oracle bit for bit. Attention arm B uses
0.073 of its bound; the first layer, depthwise and max blur use 0. The old rows (2e-8, 2e-6, 8e-4) failed on relative
L2 in every tile.

**Model level.** FP16 is judged by the task metric against FP32, the MLPerf method. Plan §9.3 sets detection COCO
mAP 50-95 "not below by more than 0.3 point". On a model near 0.47 mAP that is about 99.4 % of the reference, tighter
than MLPerf's yolo-99 (99 % of FP32). The precision profile of `scripts/bench/parity_gates.json` (P-box 0.98 of
images matched at IoU 0.95, no unmatched box at confidence 0.5 or more) adds agreement on top. The bars meet the
standard. One point is for the coordinator: §9.3 compares against v0.7.0 (TensorRT FP16). MLPerf compares against
FP32. Comparing the FP16 engine against **our own FP32 run** on the same photos as well would make the 0.3 point a
fraction of FP32, as MLPerf states it.


## What the video kernels lane taught (9 Dec, lane v8-vp-kernels)

- **Commit the golden bytes before the kernel changes, and make the host function of the new order
  reproduce them first.** The first layer's golden fixtures (14 cases) were written by the old kernel,
  and `reference::conv::first_u8_fused` (a table of correctly rounded quotients, one `f32::mul_add` per
  tap in the old order, an outside tap adding nothing) matched them byte for byte before a line of the
  new kernel existed. When the new kernel then failed one case (every layer without padding summed to
  zero) the question was already narrowed to the device.
- **Shapes that the usual cases never reach are the cases to commit.** The failure showed only at
  `pad == 0`: every other first-layer case in the tree has padding. Put the degenerate shapes
  (no padding, one pixel, one column, a channel count that fills no lane group, taps wholly outside)
  in the golden set.
- **Look at the PTX by loading it yourself.** `ctx.load_module(Ptx::from_src(text))` of the committed
  `.ptx` (driver JIT, no builder) lets a test inject `st.global` debug stores after any instruction
  (`str::replacen` on the text; declare the scratch registers after `.reg .pred %p<N>;`) and read the
  registers of every lane back. It found, in minutes and without a kernel build, that
  `sub.s64 %rd44, %rd31, %rd18` of two zero-extended `u32` left a high word of all ones when the
  subtrahend was 0 (inputs' high words 0). It is code-generation dependent (other injected stores made
  the same PTX correct) and shows with the builder's ptxas 13.0.88 and with the driver's JIT. Use
  32-bit arithmetic (`i32`/`u32`) for small coordinates; a first-layer window needs no 64-bit.
  Exact PTX, registers and the Rust expression are in the lane report.
- **A shared atomic cannot pass cudakit-build's PTX lint on cuda-oxide v0.5.0.** `ptx_lint.rs` taints every
  register derived from `cvta.shared.u64` and refuses a narrowing `cvt`/`mov` of it; the shared atomic's
  lowering reaches `atom.shared` through such an address whether it is taken from `as_raw_mut_ptr` or by
  indexing a `SharedArray<BlockAtomicU32, N>`. The rejected PTX is not kept, so the message
  (`norm_topk_select: %rd38`) is all there is. A histogram without atomics: per-warp counters, with
  `warp::match_any_sync` grouping the lanes that share a digit and the lowest lane of a group adding the
  group's size (`norm_topk_select`, 4 passes of 8 bits over a 32-bit key). Global atomics
  (`&[DeviceAtomicU32]` parameters) are not affected.
- **Plain loads and stores through `SharedArray::as_raw_mut_ptr` are fine** (every norm, track and first-layer
  kernel does), also inside `#[inline(always)]` helpers.
- **A lane per output channel and a shuffle per tap.** For a layer whose window is 27 values and whose output
  has up to 32 channels, one warp per pixel (lane `j` loads tap `j / 3`, channel `j % 3`; every lane takes the
  27 values with `warp::shuffle_f32`; weights in registers from a shared tile; the lanes store 32
  consecutive channels) needs no division, loads each byte once, and writes coalesced. 64 registers, no
  spills. A `[f32; 27]` indexed by literals through a macro stays in registers.
- **Tie order by tiles, not atomics.** Ties are won by the lower index. Count, per tile of 32 scores, the
  scores above the threshold and equal to it; one thread scans the tiles in index order into each tile's
  first output slot and the ties before it; each lane then ranks itself with `ballot` and `lanemask_lt`.
  The result is deterministic and needs no atomic.
- **The kernel crate directory is part of `check`.** cudakit-build hashes all of `op-nn-kernels/`, so a
  stray `target/` (a host `cargo check` with the default target dir) or a scratch file there makes
  `xtask kernels check` fail at the next commit; set `CARGO_TARGET_DIR` outside the repository for host
  type-checks, and commit no commit between a kernel edit and its build.
- **A launcher that takes `&CudaStream` cannot zero a buffer.** cudarc 0.19.10's `memset_zeros` is a method of
  `Arc<CudaStream>`; the launchers hold a plain reference. A kernel that counts with atomics
  (`norm_rows_above_f32`) therefore documents "zeroed by the caller on this stream first", as the FP16
  overflow flag of `convmma_layers` does.
- **A warp-aggregated global atomic needs no shared memory:** `ballot` the keepers, the lowest lane adds the vote
  count to the counter (`fetch_add` on a `&[DeviceAtomicU32]` parameter), `shuffle` the base to the warp and add
  `lanemask_lt` bits below the lane (`norm_rows_above_f32`, 18 registers).

## What the epilogue and pointwise fusions taught (plan 12 K2, 12 Dec, lane v8-fuse-k2)

- **A fusion is a lowering choice, the program keeps its steps.** `gpu_nn::net::cuda::fuse16` recognises a step
  sequence in the FP16 lowering (a dense convolution with no activation or residual then the `PReLU` over its
  output; `GlobalPool` and the two 1 x 1 convolutions of a squeeze-excite gate whose two one-pixel results nothing
  else reads; two pointwise depthwise convolutions on one view) and launches one op for it. The `Program` is also the
  FP32 reference's and the host FP16 runner's, so it keeps the steps and the host runner stays the unfused model;
  each condition that would make the kernel differ from the sequence (an activation, a residual, another view, an
  intermediate someone reads, a cast between the steps) keeps the launches, and a test per condition holds that.
- **Keep the intermediate rounding and the fused bytes are the sequence's.** The `PReLU` epilogue rounds the sum to
  FP16 before it multiplies the negative values, the gate stores the pooled vector and the hidden one as FP16, the
  pair reads the first result back as FP16. The device tests (`tests/gpu/fusions.rs`, GPU 1) compare the fused
  launch with the separate launches on the real layer shapes at batch 1, 8 and 32: 144 PReLU outputs (six ArcFace
  shapes, eight tiles), 168 gates (seven OCR detector shapes, eight tiles for the unfused side), 36 pairs.
- **One row of an `mma` is a row.** The gate's two products have one pixel per image, so a block of eight warps fills
  an `m16n8k16` with the one row in lanes 0 to 3 of the A fragment (the other rows zero) and reads the B fragment from
  the weights in global memory with no shared staging: an output element of `mma` depends on its own row of A, its
  own column of B and the accumulator only, so the bytes equal the 64-row tile's. The pool's sum order is the pool
  kernel's, shared as the `avgpool_sum` macro (a shared-memory pointer cannot cross a function), so the group sums
  cannot drift between the two.
- **The emulation of an `mma` is not the instruction.** The host emulation sums the 16 products exactly and rounds
  once; against it the device gates differ in 5 of about 31,800 elements by one FP16 step, so a kernel built on `mma`
  keeps the `fused` tolerance class and the bytes of the launches it replaces are the proof. A kernel with no `mma`
  (`convmma_dwpair_f16`) sits on the same class only because the device's exponential is libdevice's.
- **Moving a loop body into a macro re-emits the area.** `ocr16_gpool_f16` and `yolo_avgpool_f32` came out with the
  same arithmetic and group order and renumbered registers (the lane index is 32-bit now); their device tests pass.
  Restructuring the epilogue of the tile entries shortened the PTX by a sixth and changed no output byte: the
  digests of the 64 x 128 tile on 54 layer and batch cases (ArcFace, YOLO, OCR detector shapes, GPU 1) equal those
  of the build before it.

## What the PE precision lane taught (10 Dec, lane v8-pe-tf32)

Measured on GPU 1 (RTX 3080 Ti, sm_86), PE-Core L14 at 224 (257 tokens) and 336 (577 tokens), one image per product.

- **TF32 products are a small win on a GeForce card.** cuBLASLt per block (qkv, proj, fc1, fc2, heuristic's first
  algorithm): 336 FP32 0.851 ms, TF32 0.592 ms, so the encoder went 42.9 to 34.4 ms per image (1.25x), and 17.1 to
  13.5 ms at 224 (1.27x). GeForce GA102 runs TF32 at its FP32 rate; measure a professional card before quoting a gain.
- **TF32 keeps the vectors.** Min cosine against our FP32 0.99996 over 1,000 photos, recall@10 unchanged, and the
  heuristic's first algorithm per product gives the same bits across batch sizes and processes.
- **The heuristic's first TF32 algorithm is not always the fastest.** 257 x 1024 x 4096: first 0.173 ms, best of 8
  0.142 ms (FP32 0.143 ms). A persisted tune (`MatmulCache::insert`) would win this back without changing bits run to run.
- **FP16 products would be about 2.5x faster than TF32** (e.g. 577 x 1024 x 1024: 0.027 ms against 0.056 ms), but the
  scalar `attn_sdpa` is no faster in FP16 than in FP32 (577 tokens: 0.875 against 0.862 ms per layer). After TF32 the
  attention is about 60 % of the encoder at 336. The next speed step for PE is a tensor-core flash attention for key
  and value dimension 64 (OpenTranscribe's `ot-whisper-kernels/src/wattn/flash.rs` on integration/dec-next is that
  shape, `HEAD_DIM = 64`), then FP16 linear, norm and GELU steps in the dual machinery, which today covers only the
  convolution families.

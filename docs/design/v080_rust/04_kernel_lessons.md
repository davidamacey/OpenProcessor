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
- speakrs' FP16 changed the error rate from 7.0125 % to 7.0118 %. Judge by the task metric, not by bitwise
  equality alone.

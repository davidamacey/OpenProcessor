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

# engine/kernels

Device kernels of the GPU engine, written in Rust with [cuda-oxide](https://github.com/NVIDIA/cuda-rust)
and built offline into committed PTX and exact-architecture cubins (plan section 4.1 and 8 of
`docs/design/v080_rust/00_plan.md`). The toolchain is [`cudakit-build`](https://docs.rs/cudakit-build/0.3.0),
called by `engine/xtask`.

| Path | What it is |
|---|---|
| `op-nn-kernels/` | The kernel crate: its own workspace and `Cargo.lock`, one module and one Cargo feature per area (`src/<area>.rs`) |
| `rust-toolchain.toml` | cuda-oxide's pinned stable Rust (with `rustc-dev`), used only by the kernel build |
| `manifest.toml` | Every area's state (`source-only` or `built`) and entry points |
| `manifests/<area>.manifest` | cudakit-build's hashes of the sources, PTX and cubins of an area; written by `build` |
| `tolerances.toml` | One tolerance row per entry point, in the `gpu_parity` file format |
| `../crates/gpu_kernels_ptx_sm75`, `_sm80`, `_sm120` | The generated tier crates holding the PTX and cubins |
| `../crates/gpu_nn/src/kernels/embedded.rs` | The generated module that embeds them (features `kernels-sm75`, `kernels-sm80`, `kernels-sm120`) |
| `frame_cubins.toml` | State and SHA-256 hashes of the frame engine's CUDA C kernels and their cubins (see "The frame engine's CUDA C kernels") |
| `../crates/frame_engine_cubins` | The generated crate embedding those cubins, one table per kernel file |

## Checking (any machine, no GPU)

```bash
scripts/dev/native_cargo.sh cargo xtask kernels check
```

`check` fails when a committed artifact is stale or edited by hand (hash of the sources, PTX or cubin
against its manifest), when the embed module is stale, when an entry point of `manifest.toml` is missing
from the Rust source, the PTX or `tolerances.toml` (or the reverse), and when a kernel feature of `gpu_nn`
is on in a default build while an area is still `source-only`. It also lints every committed PTX
(`engine/xtask/src/kernels/ptx_lint.rs`): a `sub.s64` of two registers that only hold `cvt.u64.u32`
results fails, because ptxas folds a zero subtrahend of such a subtraction into a high word of all ones
(a tap coordinate `o * stride + t - pad` written in 64 bits summed a layer without padding to 0). The
source rule is `coordinate` in `op-nn-kernels/src/common.rs`: narrow to `u32` or `i32` before subtracting.
It runs as the pre-commit hook `engine-kernels`.

## Adding an area

1. `engine/kernels/op-nn-kernels/src/<area>.rs` with `#[kernel] pub fn <area>_<name>(..)` (or, for several entries of one signature, a `<kind>_entry!(<area>_<name>, ..)` macro invocation per entry, the first argument naming the kernel: `convmma`'s block tiles), a feature
   `<area> = []` in its `Cargo.toml` and `#[cfg(feature = "<area>")] pub mod <area>;` in `src/lib.rs`.
2. `Area::new("<area>", &[Tier::Sm75, ..])` in `engine/xtask/src/kernels/projects.rs` (every area ships
   the sm75 baseline).
3. An `[[area]]` table in `manifest.toml` with `state = "source-only"` and its `entry_points`, and a
   `[kernels.<entry>]` row per entry in `tolerances.toml`.
4. `cargo xtask kernels embeds`, then `cargo xtask kernels check`.

A lane commits source only. The coordinator builds in the pinned image (below), which flips the area to
`built` and commits the PTX, cubins, manifest, tier crates and embed module in one commit.

## Building (the builder image, no GPU, once per wave)

```bash
docker build -f docker/kernel-builder/Dockerfile -t op-kernel-builder:oxide-v0.5.0 docker/kernel-builder
docker/kernel-builder/run.sh fetch                # the one step with network
docker/kernel-builder/run.sh build ncopy          # PTX and cubins of one area, then check (about 10 s per area)
docker/kernel-builder/run.sh check --rebuild      # cubins rebuilt with the pinned ptxas, byte for byte
```

The image carries cuda-oxide v0.5.0 (`32b93c104dc6e6445a9884f8e16f4862f2da951f`, tag `cuda-oxide/v0.5.0` of
NVIDIA/cuda-rust), the official stable Rust `1.99.1` it pins (with `rustc-dev`; no nightly since cuda-oxide v0.3.0),
LLVM 21 and the CUDA 13.0.88 `ptxas`. cudakit-build 0.3.0 drives it unchanged: its pin field
`cuda_oxide_nightly` is only the `cargo +<toolchain>` string. A pin moves in `projects.rs`, the Dockerfile and the kernel crate together
(a unit test keeps them equal), followed by a rebuild of every area.

Rebuild one area later with `docker/kernel-builder/run.sh build <area>`. Its closing `check` also looks at the other
areas, so after a pin move or a merge that adds entry points it reports the areas not yet rebuilt as stale; build
each in turn and the last one ends green. What `ptxas` reports per entry (registers, stack frame, spills,
shared memory) is not stored in the manifests: read it with
`docker run --rm --network none -v "$PWD:/src" op-kernel-builder:oxide-v0.5.0 ptxas -v -arch=sm_75 /src/engine/crates/gpu_kernels_ptx_sm75/ptx/<area>.sm75.ptx -o /dev/null`.

### cuda-oxide rules the first build showed

- A helper that calls `thread::index_1d` must be `#[device]`; unannotated, the call
  resolves to a host stub that panics and the build stops with "only works inside `#[kernel]` / `#[device]`
  functions". `#[device]` implies `alwaysinline`, so a separate `#[inline(always)]` only draws an
  unused-attribute warning.
- A `#[device]` function takes no `impl Trait` parameter: name the type (`F: Fn(f32) -> f32`).
- Helpers that use only the `warp::` and `threadIdx_x` intrinsics, shared-memory scratch passed as a raw
  pointer, libdevice calls and `impl Fn` closures in non-`#[device]` inline helpers (the block reductions of
  `common.rs`) lower as they are.

## The areas

| Area | Source | Entry points | Host side |
|---|---|---|---|
| `ncopy` | `src/ncopy.rs` | `ncopy_u32` | `gpu_nn::kernels` (smoke test) |
| `elementwise` | `src/elementwise/` | `elementwise_{relu,silu,prelu,bias,residual,nchw_to_nhwc,nhwc_to_nchw,im2col}_{f16,f32}` | `gpu_nn::kernels::elementwise` |
| `gelu` | `src/gelu.rs` | `gelu_erf_{f16,f32}` | `gpu_nn::kernels::gelu` |
| `norm` | `src/norm/` | `norm_{layernorm,l2,softmax,argmax}_{f16,f32}`, `norm_argmax_small_f32` (one thread per row, for rows of up to 256), `norm_topk_select`, `norm_rows_above_f32`, `norm_finite_flag_f32` | `gpu_nn::kernels::norm` |
| `conv` | `src/conv.rs` | `conv_{nhwc,first_u8,dw,maxblur,prelu}_f32` | `gpu_nn::kernels::conv` |
| `yolo` | `src/yolo/` | `yolo_{maxpool5,upsample2,attn,dfl,avgpool,gather_scores,decode_rows,convt2,rows_extra,kpts,mask_logits,masks,boxes,nms,rows_nms}_f32` (the last three are K10, the YOLO11 head's axis-aligned NMS: no libdevice call, so no area of its own) and `yolo_mask_grid_u8` (plan 34: the mask as a 160 x 160 grid of bits over each asked row's box, one thread per output byte, byte for byte `gpu_nn::reference::segpose::mask_grids`) | `gpu_nn::kernels::yolo` |
| `attn` | `src/attn/` | `attn_{rope,sdpa,addrows,setrows}_{f16,f32}` | `gpu_nn::kernels::attn` |
| `clip` | `src/clip/` | `clip_{scale,gather,eot}_f32` | `gpu_nn::kernels::clip` (the CLIP family, card P4.4: the gate product of a squeeze-excite block, the embedding gather from `i32` token ids, the end-of-text pooling) |
| `convmma` | `src/convmma/` | `convmma_f16_t{128x256,128x128,128x64,64x128,64x64w8,64x64w4,64x32,32x32}`, `convmma_attn_f16`, `convmma_vtrans_f16`, `convmma_{first_u8,dw,maxpool5,upsample2}_f16`, `convmma_dwpair_f16`, `convmma_se_gate_f16`, `convmma_cast_{f16_f32,f32_f16}` | `gpu_nn::kernels::convmma` and `convmma_layers` (card P2.3, K1 and K7, and the FP16 layers and island casts of the FP16 lowering, which run on any tier: the FP16 implicit-GEMM convolution on `mma.m16n8k16` with one entry per block tile, the fused attention, the value transpose of the stride-trick arm; sm_80 and newer, the sm_75 variant traps and the host refuses it) |
| `ocr16` | `src/ocr16/` | `ocr16_{window,gpool,scale}_f16` | `gpu_nn::kernels::ocr16` (lane v8-ocr-fp16: the FP16 forms of the pooling window (maximum or mean, end padding, stride; a 1 x 1 window is a strided pick), the global average pool and the per-channel gate product of a squeeze-excite block, the layers no other FP16 area covers; FP16 storage and FP32 arithmetic, one rounding on each store, no `mma`, every tier; host references are the f64 oracles of `reference::conv::window`, `reference::yolo::avgpool` and `reference::clip::scale_channels` over the FP16 values) |
| `vit16` | `src/vit16/` | `vit16_attn_h{64,32}_f16` | `gpu_nn::kernels::vit16` (the attention of the FP16 vision transformers on tensor cores for heads of 64 and 32 channels: FlashAttention-2's forward pass on `mma.m16n8k16` with `cp.async` double-buffered 64-key tiles, FP32 scores and accumulators, an online softmax, probabilities rounded to FP16 for `P V`; queries, keys, values and output are strided views; sm_80 and newer, the sm_75 variant traps and the host never loads it; host reference is the f64 oracle `reference::attn::sdpa_oracle` over the FP16 values) |
| `obb` | `src/obb/` | `obb_{decode,suppress,rows_nms,rows_topk}_f32` | `gpu_nn::kernels::obb` (own area: sin, cos and ln are libdevice calls) |
| `track` | `src/track/` | `track_{features,fft2,train,respond,weights,peak}_f32` | `gpu_nn::kernels::track` (card P7.4, the visual tracker of `gpu_track::dcf`: the search-region crop as cell means of an RGB frame into colour-name and gradient channels under a window, the radix-2 2-D FFT with one shared-memory block per image, the moving-average correlation filter, its response, the per-channel reliability weights and the sub-pixel response peak; no libdevice call, since window, Gaussian, twiddle and colour tables are host parameters; feature sides 16 and 32) |
| `anchor` | `src/anchor.rs` | `anchor_decode_f32` | `gpu_nn::kernels::anchor` (the original YOLOv5 head: for every pixel and anchor of every level (up to four), the box `xy = (2 s + cell - 0.5) * stride`, `wh = (2 s)^2 * anchor` as `[x1, y1, x2, y2]` and the class scores objectness times class probability, from the sigmoid of the head's 1x1 convolutions; the anchors are a weight of the program; no libdevice call; device equals the host emulation bit for bit) |
| `vprep` | `src/vprep/` | `vprep_{nv12,p016}_rgb_u8`, `vprep_letterbox_u8` | `gpu_nn::kernels::vprep` (plan 06 K4a: a decoded NV12 or P016 frame, named by its device address, to interleaved RGB with the crop and a quarter-turn rotation done on the way; the same bytes as the retired `frame_engine/kernels/video.cu` cubin on its 14 golden cases, host form `gpu_nn::reference::vprep`; a frame turned a quarter or three quarters is read along a source row; plan 06 K4b: up to eight model-input canvases from one interleaved RGB frame in one launch, the bytes of `prep.cu`'s `resample_h` then `resample_v` on its eight golden canvases, host form `gpu_nn::reference::vprep::letterbox`; no libdevice call, no tensor core, every tier) |

`_f16` takes FP16 bits (`u16`), `_f32` FP32; arithmetic is FP32 and an FP16 store rounds once. The
`conv` and `yolo` areas are FP32 only (the reference precision of the detection family, card P2.2): they
read and write strided views of NHWC buffers. `norm_topk_select` takes `k` up to 512 for the detector's 300
rows; `norm_rows_above_f32` copies the rows of every image whose key column is at or above a floor (up to a cap per image, the true count beside them; plan 06 K3: the face detector's 16,800 anchors become the few that score), one global atomic add per warp; `norm_finite_flag_f32` sets one flag per image of a buffer that holds a NaN or an infinity (the guard of a TensorRT FP16 trunk's outputs, plan 09 section 3.4). `attn` is the vision
transformer's (card P3.1): the half-split 2-D rotary embedding in place, attention with an online softmax (one
warp per query row, four rows per warp and eight warps per block sharing key and value tiles staged in shared memory,
each row keeping the one-row-per-warp arithmetic bit for bit; heads of 1 to 128 channels, a lane past the end of a head adding 0; the tensor-core form is the owed speed arm) and row tables for the class
token and the position embedding. `conv_dw_f32` takes a channel multiplier (output `o` reads input `o / m`, PyTorch's
`groups = c_in`), the conv epilogue has a ReLU (`conv::ACT_RELU`), and `attn_sdpa_*` a `causal` flag (query `i` sees keys `0..=i`).
For the face family (card P4.2) the conv epilogue also has `ACT_RELU_AFTER_RESIDUAL` (`max(sum + bias + residual, 0)`, a
ResNet block's ReLU after its shortcut), `conv_first_u8_f32` takes `centred` (pixels read as `(v - 127.5) / 255`, so zero
padding stays mid-grey after a normalisation with a mean of 127.5) and `conv_prelu_f32` is the per-channel PReLU in place.
All
twelve areas are `built` (first build 8 Dec 2026 on cuda-oxide v0.5.0; `convmma` 9 Dec 2026, which ships an `sm75` and an `sm80` variant; a full `check --rebuild` byte-for-byte proof). `track` (9 Dec 2026) under `ptxas -v` for `sm_75`: no stack frames or spills, 38 to 72 registers (the feature kernel 72, the weights kernel 66, the rest under 45). `convmma` under `ptxas -v` for `sm_80` and `sm_86` (11 Dec 2026, plan 12 K1): no spills in any entry; sm_80 registers 54 to 96 for the five 64-row and 32-row tile entries (sm_86: 54 to 94), 148 for `t128x64`, 222 for `t128x128` and 240 for `t128x256` (of 255; sm_86: 141, 200, 240), 140 for the fused attention, 22 for the casts; the three 128-row tiles run four `cp.async` stages (`Tile::stages`), the others three; the epilogue stages the tile in shared memory and stores 16 bytes per thread where the view allows; local frames are 16 to 144 bytes for the small tiles and 344, 600 and 528 bytes for the three 128-row ones (the accumulators are copied to the stack for the epilogue's rolled loops: `STL`/`LDL` after the mainloop, none inside it).
`convmma` fusions (plan 12 K2, 12 Dec 2026): a tile entry takes a `slope` operand and the act code `ACT_PRELU` (6) applies a per-channel `PReLU` to the result rounded to FP16 (the convolution and the `PReLU` layer after it, one launch; the entry's own stack frames and registers are unchanged); `convmma_se_gate_f16` is a squeeze-excite block's global pool and two 1 x 1 convolutions in one block per image (`ptxas -v` sm_80: 37 registers, no stack frame, 480 bytes of constants, dynamic shared memory `se_shared_bytes`); `convmma_dwpair_f16` is two pointwise depthwise convolutions in one launch (23 registers, no stack frame). Every fused kernel stores the bytes of the launches it replaces; the FP16 lowering chooses them (`gpu_nn::net::cuda::fuse16`), the program and the host FP16 runner keep the separate steps.
Each kernel has a host reference
(f64 oracle) and an emulation of the kernel as written in `gpu_nn::reference`, a tolerance row, and a
launcher whose parameter list `crates/gpu_nn/tests/kernel_abi.rs` compares with the source. Type-check
the device source on the host (no GPU, no ptxas) with
`cd engine/kernels/op-nn-kernels && cargo check --offline --features elementwise,gelu,norm,conv,yolo,attn,obb,clip,convmma,track`
(add `tier-sm80` to type-check the tensor-core bodies of `convmma`, which the sm_75 variant replaces with a trap).
`cargo test -p gpu_nn --test numerics` judges the emulations and planted defects against the rows
(`OP_NUMERICS_MEASURE=1` prints the figures to re-measure a limit); `crates/gpu_nn/tests/gpu/` is the
device leg (`--features kernels`, `CUDAKIT_REQUIRE_GPU=1`).

## The `ncopy` area

`ncopy_u32` is the toolchain's smoke kernel (tolerance class `exact`). The CPU-only loader-path test keeps
using `crates/gpu_nn/tests/fixtures/ncopy.sm75.ptx`, a hand-written PTX checked with `ptxas -arch=sm_75`, on a
fake device
(`tests/loader_path.rs`); `tests/kernels_gpu.rs` runs the built one on a device (`--features kernels`,
`CUDAKIT_REQUIRE_GPU=1`).

## The frame engine's CUDA C kernels

The eight files of `crates/frame_engine/kernels/*.cu` are not cuda-oxide kernels: NVRTC compiles them
offline, once, with the options CuPy 14.2.0 passes (`-ftz=true`, `-arch=sm_<arch>`,
`--device-as-default-execution-space`; `engine/xtask/src/kernels/frame/mod.rs`), into one exact cubin
per file and architecture (75, 80, 86, 89, 90, 100, 120, 121: every architecture NVRTC 13.2 lists in
`--gpu-architecture` that the engine served at run time). The engine no longer loads NVRTC: `gpu_frame`'s
`Kernels::load` picks the device's cubin from the tables of `frame_engine_cubins` and refuses a card the
build has no cubin for with `KernelError::Architecture` (no PTX, no JIT).

```bash
docker/kernel-builder/run.sh frame-cubins      # compile every file for every architecture, then check
docker/kernel-builder/run.sh check --rebuild   # also recompile and compare every cubin byte for byte
scripts/dev/native_cargo.sh cargo xtask kernels check --project frame-engine   # any machine, no GPU
```

The builder image carries the NVRTC build the engine image used to carry (the `nvidia-cuda-nvrtc` wheel
pinned in `docker/kernel-builder/Dockerfile`, first on `LD_LIBRARY_PATH`); the xtask refuses any other
major.minor, and a unit test keeps the wheel pin and `NVRTC_VERSION` equal. `kernels/frame_cubins.toml` is
`built` since 8 Dec 2026; `check` fails when a `.cu` file changed after its cubins were built,
a cubin was edited by hand, a file is not declared in `PROGRAMS`, or the embed crate is stale.

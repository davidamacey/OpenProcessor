# 04: The custom Rust GPU kernels (cuda-oxide) and their host side

Base: `int/v080` at `83582a63d1`. Paths are relative to that worktree; `K/` = `engine/kernels/op-nn-kernels/src/`, `N/` = `engine/crates/gpu_nn/src/`.
`models/` alone = `engine/crates/frame_engine/src/models/`.
Read only: nothing was built or run. Times quoted from repo docs are marked "doc"; everything else about size is arithmetic from the code and needs measuring.
Operation counts of the committed PTX (`div`, `trap`, `ld.global`) were made with a text scan of `engine/crates/gpu_kernels_ptx_sm75` and `_sm80`. ptxas may still improve on them; registers and stack were not read.

**Honest size.** On the default (TensorRT) path these kernels are the small part of a batch; the network is the large part. The kernel rewrites below can be about 10x on the kernel itself, but are a few percent to low tens of percent of a detector batch. Nothing in this slice gives 5 to 10x end to end. The clearest end-to-end cases are small batches, small networks (nano detectors), 1280-pixel inputs and images with many detections.

## Map

Default path (TensorRT trunk, Rust tail), `N/net/cuda/trunk/session.rs`:

1. One session per model, one captured CUDA graph per (input shape, batch size), one stream. Every `run_*` waits for its read, so a TensorRT session has one batch outstanding (finding K9). Only the `rust` executor's session can queue a second.
2. A run: copy the canvases into the session input (`copy_input_from_device`), write the suppression settings, `graph.launch()`, read back (`session.rs:565-593`).
3. The graph: zero the flags, the TensorRT enqueue, one `norm_finite_flag_f32` launch per trunk output when the engine is FP16, then the tail (`session.rs:263-304`).
4. YOLO11/v8 style tail: `yolo_dfl_f32`, `yolo_boxes_f32`, `norm_argmax_f32`, `yolo_nms_f32`, `yolo_rows_nms_f32` (`K/yolo/{dfl,nms}.rs`, `N/net/cuda/nms.rs`).
5. YOLO26 style tail: `norm_argmax_f32`, `norm_topk_select`, `yolo_gather_scores_f32`, `norm_topk_select`, `yolo_decode_rows_f32` (`N/net/cuda/run_heads.rs:20-83`).
6. SCRFD: `norm_rows_above_f32` per key, compact pinned read, one wait. Embedders: L2 norm. Text detector: no card tail, whole map read back. Text recogniser: `norm_argmax_f32` after the graph, then three reads.
7. Video: `vprep_nv12_rgb_u8` or `vprep_p016_rgb_u8` (one RGB frame), then `vprep_letterbox_u8` (all canvases of the frame in one launch).
8. Tracker: `track_features_f32`, `track_fft2_f32`, then respond, weights, train, peak. `localize` and `learn` each run once a frame on different regions.
9. Photo canvases use CUDA C (`engine/crates/frame_engine/kernels/prep.cu`), another reviewer's slice.

`rust` executor path (not the default; also the only path for pose models, `engine/crates/frame_engine/src/models/yolo.rs:71-74`):

10. FP16 program lowered by `N/net/cuda/lower16.rs` to `convmma` (implicit GEMM), `vit16` (flash attention), cuBLASLt products, and one-thread-per-element layers. Captured into graphs the same way.
11. Segment, oriented-box and classify networks are refused by the engine (`models/yolo.rs:86-92`), so their kernels are parity tools only today.

## Findings

Group 1 is every install's path. Group 2 matters only with `OP_FRAME_ENGINE_EXECUTOR=rust` or for pose. IDs K1 to K9 are Group 1, R1 to R7 Group 2. K9 was found last and ranks first; its ID says nothing about its rank.

| ID | Finding | Where | Class | Expected gain and load shape | Confidence | Risk | Touches |
|---|---|---|---|---|---|---|---|
| K9 | The two-batches-in-flight launch exists only for the `rust` executor; every TensorRT session runs each batch to its end before the next is queued | `engine/crates/frame_engine/src/models/wired.rs:52-54`, `models/rows.rs:89-96,115-122`; no `launch` or `finish` in `models/trt/`; `N/net/cuda/graph/launch.rs` is the `rust` form | sync, host | Doc estimate for video: 50 to 150 us of host gap per 4 to 13 ms batch, 1 to 4 %. More for small batches and models with host work after the read | High on the gap, medium on size | Medium: buffer lifetime and guard order | Rust only (**no builder**); no answer change |
| K1 | Arg-max uses a 256-thread block for every anchor, though a row has 1 to 80 classes | `K/norm/select.rs:106-137`, `N/kernels/norm.rs:158-164,342`, called from `N/net/cuda/run_heads.rs:27-29` | launch, kernel | At least 10x on that kernel. All YOLO detectors; grows with batch and input size | High on the waste, medium on ms | Low, exact integer keys | cuda-oxide kernel (**needs kernel builder**); no answer change |
| K2 | YOLO11/v8 tail decodes every anchor, then scans every anchor in global memory three times per kept box | `K/yolo/dfl.rs:31-59`, `K/yolo/nms.rs:211-265` | kernel, memory | About 10x on the tail kernels in ordinary scenes. Best at small batch, 1280 input, crowded images | High on the work, medium on ms | Medium: order and ties must match | cuda-oxide kernels (**needs kernel builder**); same rows by design |
| K3 | Text recogniser best-class read: two device allocations and three blocking pageable copies per batch, arg-max outside the graph | `N/net/cuda/run/best_read.rs:62-74,91-99`, `N/net/cuda/trunk/session.rs:620-640` | sync, copy | Fixed cost per batch removed; matters for many small text batches | High on the pattern, medium on size | Low | Rust only (**no builder**) |
| K4 | FP16 finite guard is a separate full read of every trunk output, then the tail reads the same floats again | `N/net/cuda/trunk/session.rs:285-300`, `K/norm/finite.rs:26-41` | memory, launch | Order 0.1 to 0.2 ms per batch of 32 at 640 (bandwidth arithmetic); one launch per output fewer | Medium | Low | cuda-oxide kernel (**needs kernel builder**); do with K1 and K2 |
| K5 | Video letterbox does rows x columns taps per output pixel with single-byte loads | `K/vprep/letterbox.rs:68-93` | kernel | Up to about 2x on that kernel at 4K; noise at 1080p | High on the work, low on the end effect | Low if the sum order is kept | cuda-oxide kernel (**needs kernel builder**) |
| K6 | Tracker features: per-channel bilinear sampling, byte by byte, bounds-checked; HOG recomputes neighbours | `K/track/features.rs:59-82,165-169` | kernel | Tens of percent of the features kernel as configured; about 5x less sampling only with HOG on (off by default) | High on the work, low on ms | Low for sampling; HOG sharing may change last bits | cuda-oxide kernel (**needs kernel builder**) |
| K7 | YOLO26 tail runs a second full top-k over k x classes gathered scores | `N/net/cuda/run_heads.rs:39-54`, `K/norm/select.rs:225-` | launch, kernel | Small: tens of microseconds per batch | Medium | Medium: ties | cuda-oxide kernel (**needs kernel builder**) |
| K8 | One-thread-per-element tail kernels split a 64-bit index with runtime divides | `K/common.rs:231-235`, `K/yolo/{dfl,nms}.rs`, `K/yolo/nms.rs:297-304` | kernel | Noise alone; take it when K2 rewrites them | High | Low | cuda-oxide kernel (**needs kernel builder**) |
| R1 | Tile table is never filled in the product; wide-tile thresholds are marked unmeasured | `engine/crates/frame_engine/src/models/device.rs:59,77`, `N/net/tune.rs:128-135` | config | Unknown until swept; likely tens of percent on layers that pick wrong | High that it is empty, low on gain | Low: K order is the same for every tile | Rust only (**no builder**) plus a card sweep |
| R2 | cuBLASLt takes the heuristic's first algorithm and never times others | `N/kernels/linear.rs:179` (`MatmulCache::new(None)`), docs `04_kernel_lessons.md` "PE precision lane" | config | Doc: 0.173 to 0.142 ms on one TF32 product, about 18 %. Applies to transformers only | Medium (measured on TF32, not on today's FP16) | Medium: another algorithm can change last bits | Rust only (**no builder**) |
| R3 | Depthwise, max pool, PReLU and scale run one thread per element with scalar half loads and up to 25 loads per output | `K/common.rs:366-434,574-630`, `K/ocr16/`, `K/convmma/layers.rs` | kernel | 2x or more on those kernels; useful for the text detector and MobileCLIP, small for YOLO | Medium | Low if order is kept | cuda-oxide kernel (**needs kernel builder**) |
| R4 | Layer norm reads its row from global memory three times, one 256-thread block per token | `K/norm/layernorm.rs:29-57` | memory, kernel | Up to about 3x fewer reads; two launches per transformer block | Medium | Low | cuda-oxide kernel (**needs kernel builder**) |
| R5 | Convolution epilogue: rolled loops over the accumulators, a divide per row, two passes | `K/convmma/conv_mma.rs:286-332,344-370` | kernel | Percent level, largest on 1x1 layers with few K steps | Low | Low | cuda-oxide kernel (**needs kernel builder**) |
| R6 | Fusions still missing: rotary into attention or layout, SCRFD sibling heads, exact GELU after the text detector's 1x1 | `docs/design/v080_rust/12_native_fusion_plan.md` sections 2.2 and 5, `N/net/cuda/fuse16.rs` | launch | Percent level per model | Medium | Medium | Mixed: some lowering only, GELU epilogue **needs kernel builder** |
| R7 | Mask kernels compute all 300 ranks over the whole image, padded ranks included | `K/yolo/masks.rs:22-60,77-130` | kernel, memory | Order of magnitude on those kernels, but no product route uses them | High | Low | cuda-oxide kernel (**needs kernel builder**); only when segmentation ships |

### K9: the default executor never has a second batch queued

What it does.
- `gpu_runtime/src/runner.rs` allows `MAX_IN_FLIGHT = 2` launched batches, so the card has work while the host reads and answers the first.
- `Forward::launch` has a default that runs the pass to the end: `self.forward(jobs).map(Launch::Done)` (`wired.rs:52-54`). `RowsRun::launch_rows` and `launch_compact` have the same default (`rows.rs:89-96,115-122`).
- The `rust` executor overrides them (`models/device.rs:325-350,428-485`) through `CapturedSession::launch_from_device`.
- `models/trt/` has no `launch` or `finish` at all, and `TrunkSession` offers only blocking `run_*` calls. So on the default executor the card sits idle for this model from the end of one batch until the host has read it, built the answers and queued the next.

Other models' streams can fill that gap when many are busy. The gain shows when one model is the bottleneck, when batches are short, or when there is host work after the read (the text detector's map).

Better pattern. The one already in `N/net/cuda/graph/launch.rs`: queue input copies, graph and pinned output copies on the one stream, record an event, return, and queue the next batch behind it. Stream order keeps the shared arena safe; each batch owns its pinned block and event.

Sketch.
- `N/net/cuda/trunk/session.rs`: `launch_from_device`, `launch_compact_from_device` and (with K3) `launch_best_from_device`, returning a pending run that holds a pinned block and an event; `wait_*` beside them. Reuse `Block` and the free list of `Readback`.
- Copy the guard flags out in the same queue, before the next graph zeroes them.
- `models/trt/{detect,embed,faces,range}.rs`: implement `launch*` and `finish*`.
- An image over the compact cap is read whole today. With a second batch queued the arena may be overwritten, so follow `launch.rs`'s re-stage rule.
- Extra memory is one more pinned host block per session; no device memory for the arena.

Measure. Idle time between graph launches on a model's stream (nsys, `--cuda-graph-trace=graph`) and throughput of one detector at batch 1, 8, 32 under constant load.

Proof. Two batches with different inputs and different suppression settings queued back to back answer as two separate runs; a flagged image in the first batch only; an over-cap image in the first batch; a failed launch leaves the stream idle before the slot is released.

### K1: arg-max per anchor

What it does. The launcher gives every row its own block: `grid_dim: (rows, 1, 1)`, `block_dim: (ROW_THREADS, 1, 1)` with `ROW_THREADS = 256` (`N/kernels/norm.rs:69,158-164`). In the kernel each thread starts at its own index and steps by 256:

```rust
let mut i = tid;
while i < d { ... i += THREADS; }
let winner = block_max(best, warp_best);   // 5 u64 shuffles, 2 barriers, 8 shared reads
```

- `run_heads.rs:27-29` calls it with `d = nc` for every anchor.
- A 640 x 640 input has 8,400 anchors, so 8,400 blocks (2.15 million threads) per image.
- With 80 classes 176 of 256 threads have nothing to do. With one class (a plate detector) 255 of 256.
- At 256 threads a block, an 84-SM card holds at most 8 blocks per SM (2,048 threads per SM, from memory), so 672 blocks. Batch 32 is 268,800 blocks, about 400 rounds of the card.

Better pattern. One thread per row, scanning its few classes. Batch 32 becomes 1,050 blocks of 256, under two rounds. The Best Practices Guide section 11.3 ("Thread and Block Heuristics") asks for blocks in the thousands and full warps; the point here is that the threads have no work.
A warp per row is the alternative for about 32 to 256 classes: coalesced loads, shuffles, no barrier.

Sketch.
- `K/norm/select.rs`: new entry `norm_argmax_small_f32(x, index, value, d)`; thread `t = index_1d()` owns row `t`; loop `c in 0..d` with the same `sort_key` and `>`; same `NO_INDEX` / `-inf` answer; value re-read from `x`.
- `N/kernels/norm.rs::argmax`: choose the entry by `d` (start with `d <= 256`, set the threshold by measurement). Keep the block-per-row form for the text recogniser (18,712 classes).
- Add the entry to `norm.rs` ENTRIES, `engine/kernels/manifest.toml`, `tolerances.toml` (class `exact`) and the emulation in `N/reference/select.rs`.

One thread reading 80 consecutive floats is not coalesced across the warp. If 80 classes shows memory stalls, use the warp form there and the thread form for few classes.

Measure. Kernel time at `d` = 1, 10, 80 and batch 1, 8, 32 with `nsys --cuda-graph-trace=node`, old against new, plus the detector's whole batch time.

Proof. Byte equality of `index` and `value` with the old entry on random rows, ties, `-0.0`/`+0.0`, all-NaN rows and `-inf` rows; the existing detector parity tests must not move.

### K2: score first, decode late, suppress over a compact list

What it does.
- `yolo_dfl_f32`: one thread per (anchor, side), three passes over the bins, two `exp` per bin and one IEEE divide per bin (`dfl.rs:39-56`). That is 33,600 threads per 640 image, for every anchor.
- `yolo_nms_f32`: one 256-thread block per image. Each kept box costs three sweeps over all anchors in global memory: find the top score (`nms.rs:213-222`), find its lowest anchor (`:230-239`), suppress (`:249-262`), with two block reductions between them.
- Every live candidate rebuilds its scaled box in every round, four divides each (`nms_box`, `:119-139`).
- Up to `max_det` = 300 rounds (`engine/crates/yolors/src/heads/mod.rs:29`).

Two consequences:
- The launch lasts as long as the image with the most kept boxes. One crowded photo holds the whole batch.
- At 1280 x 1280 there are 33,600 anchors, so every round costs four times more.

Better pattern. NVIDIA's EfficientNMS plugin does this: a filter kernel first rejects scores under the threshold and compacts the survivors, and with its fused box decoder only the top-scoring boxes are decoded. Source: TensorRT repository, `plugin/efficientNMSPlugin/README.md`, read through a search result of a mirror, not the original page. The README also says a very low threshold makes the atomic filter slow, so it switches to a dense form below 0.007. The plugin itself is deprecated since TensorRT 10.12; only the method is useful here.

Sketch.
1. `yolo_candidates_f32`: arg-max per anchor (K1's body); where `best > conf`, append `(anchor, class, score)` to a per-image list. Use the ballot plus one atomic per warp of `norm_rows_above_f32`. The list order is then not deterministic, so either compare on `(score, lowest anchor)` in every later step or compact in anchor order by counting, as `norm_topk_select` does.
2. `yolo_decode_candidates_f32`: DFL and box decode for list entries only, with the same expressions and the same order of the sum. Store the plain box and the scaled, class-shifted box once.
3. `yolo_nms_compact_f32`: greedy rounds over the list in shared memory. Six floats per candidate: 1,024 candidates are 24 KB. One reduction on the key `(score, !anchor)` replaces the two reductions and two of the sweeps.
4. Above the shared-memory cap, fall back to today's loop for that image. It must not truncate: that would change answers.
5. Extra columns (key points) keep indexing by anchor, so `yolo_rows_nms_f32` needs only the kept anchor ids.

The threshold is per image and read from the parameter buffer (`nms.rs:194-200`), so the captured graph can launch for the capacity and let empty blocks return.

Files: `K/yolo/{dfl,nms}.rs`, `N/kernels/yolo/`, `N/net/cuda/nms.rs`, `N/net/heads` steps and buffers, `N/reference/`, `engine/crates/yolors/src/heads/branches.rs:371-425`.

Measure. Tail kernels alone at batch 1, 8, 32 on COCO images with few and many objects, `conf` 0.25 and 0.001, 640 and 1280.

Proof. Rows byte-identical to today's tail on the parity set, plus synthetic ties, all-below-threshold, more than 300 survivors, list over the cap, class-wise and agnostic. `div.rn.f32` and `exp` must stay the same expressions or boxes move in the last bit.

### K3: best-class read

```rust
let mut index = runner.stream.alloc_zeros::<u32>(rows)?;
let mut value = runner.stream.alloc_zeros::<f32>(rows)?;
runner.norm.argmax::<f32>(...)?;
Ok((runner.stream.clone_dtoh(&index)?, runner.stream.clone_dtoh(&value)?))
```
(`best_read.rs:62-74`; `read_best_flagged` adds a third `clone_dtoh` of the flags, `:92-94`.)

- Two device allocations per batch. The Best Practices Guide section 10.3 ("Allocation") calls them expensive.
- Three pageable copies. The repo's own `N/net/cuda/run/readback.rs:3` says a pageable `clone_dtoh` is a synchronous staged copy that the driver may serialise against other work of the context, so it can also slow other models' streams.
- The detectors already do this properly: `run/rows_read.rs` queues pinned copies and waits once (`:202`).

Sketch. Give `TrunkSession` a `BestRead` buffer pair sized for its largest context (as `with_rows_read` does at `session.rs:506-537`); put the arg-max in the captured graph or launch it right after the graph; queue index, value and flags into the pinned block with `memcpy_dtoh_async`; one synchronize. For range engines with a session per shape, share one buffer.

Measure. Wall time of the read section at small widths and batches, and the time other streams wait during it (nsys, memcpy row).

Proof. Existing `engine/crates/gpu_nn/tests/gpu/trunk.rs:543-605` cases for `run_best_from_device`, unchanged.

### K4: fold the finite guard into the readers

For an 80-class YOLO11 head each image has 8,400 x (64 + 80) floats = 4.8 MB. The guard reads all of it, then the DFL and the arg-max read it again. At batch 32 that is 155 MB, 0.2 ms at an A6000's 768 GB/s (published peak, from memory).
The recogniser is the same shape of waste: every row of 18,712 floats is read by the guard and again by the arg-max.

- The K1 kernel already touches every class score: OR the exponent test there and set the flag with `norm_finite_flag_f32`'s ballot.
- With K2 only candidates read box bins, so box maps still need their own scan, or the guard's meaning changes to "scores and used boxes". That is a decision for the owner, not a free speed-up: today a bad value anywhere refuses the image.
- For the recogniser the fused form covers the whole output, with no change of meaning.

Proof: the guard tests with a NaN, `+inf` and `-inf` planted in each output, at the first and last element, for every image of a batch.

### K5: letterbox

Each output pixel sums `rows * cols` taps, each three byte loads (`letterbox.rs:70-93`). With an antialiased triangle filter that is about 7 x 7 at 1080p to 640 and about 13 x 13 at 4K. A two-pass form needs about 39M against 21M pixel reads at 4K by my count, so at most about 1.9x.

The kernel already sums a row (`h`) and then adds `wr * h`, and neighbouring output rows share source rows. A block of 32 x 8 or taller output pixels can compute each source row's horizontal sums once into shared memory and then do the vertical sums. The order of operations stays the same, so the bytes do too.

The repo records 0.04 ms per frame at 1080p for the older two-pass kernel (doc), so do this only if a 4K or 8K trace shows it.

### K6: tracker features

- `cell_rgb` calls `sample` three times per sub-sample, one per channel (`features.rs:73-75`). Each recomputes the same clamps and weights and does four bounds-checked byte loads. The committed PTX has 60 `ld.global` byte loads and 74 `trap` sites in this kernel.
- Computing coordinates once and loading three channels per corner keeps the arithmetic and drops most of the checks.
- With HOG on, each pixel computes four neighbour cell means (`:166-169`) that adjacent pixels also compute. HOG is off by default (`engine/crates/gpu_track/src/config/visual.rs:41-43`) and in the committed perf profile.
- Doc: features are about 0.12 of 0.16 ms of tracker time per frame. That is small against decode and detection unless many streams share a card.

### R1 and R2: tuning that is wired but not used

- `TuneTable` overrides the tile heuristic with measured entries, but the frame engine builds `TuneTable::new()` (`models/device.rs:77`) and so do `faces_rs` and `vit_rs`. Only the `yolors` command line can load one.
- `WIDE_FROM_BATCH = 8` is documented in the code as unmeasured (`tune.rs:128-131`); `WIDE_TILE_CTAS = 160` is a reasoned guess for an 80-SM card.
- Plan: sweep each distinct layer shape and batch bucket once per card type, store the JSON beside the engine files, load it in `CudaSessions`. The module says the K order is the same for every tile, so output bits should not move; the existing tile digest test proves it.
- For cuBLASLt, time the first 8 candidates per product key at build time and insert the winner (`MatmulCache::insert`), keeping the split-K = 1 rule of `fold_refusal`. NVIDIA's cuBLAS page did not return its cuBLASLt section to my reads, so "candidates are ordered by estimated time" is from memory and unverified.

### R3 to R5: kernel shape in the network

- **Depthwise.** One thread per output element, `k * k` scalar loads, three 64-bit splits that fall back to 32-bit divides at run time, eight trap sites. The guide's section 12.1.4 says integer division and modulo "should be avoided". Use a block per spatial tile, a warp per 32 channels (loads and stores then coalesce), and shared-memory staging of the window.
- **Max pool 5x5.** 25 loads per output (`common.rs:602-622`). A row pass then a column pass in a shared-memory tile needs 10 and keeps the winner rule: the first maximum in row order, with NaN kept.
- **Layer norm.** Stage the row once in shared memory or registers (a row of 1,024 over 256 threads is four values per thread) and compute mean, variance and output from it. The sums keep their order, so the bits stay.
- **Convolution epilogue.** The repo already lists unrolling it as a candidate. The accumulators are indexed by loop variables there, which cuda-oxide keeps in local memory according to `K/vit16/flash.rs:50-53`. Check for `STL`/`LDL` first; the `unroll!` macro of that file is the ready fix.
- **FP32 accumulation is not a cost.** `mma.m16n8k16` with FP16 inputs has a native FP32 accumulator, which CUTLASS also uses by default (from memory, unverified).

### Where a custom kernel can beat or replace a TensorRT step

- **Decode and suppression:** already ours and in the same graph as the engine. K1 and K2 are the improvement. Do not move them into the engine.
- **Letterbox and normalise:** the video path makes `uint8` canvases in one launch and normalises inside the network's first layer. Nothing to gain by adding a step.
- **Encoder crops:** `vprep_letterbox_u8` already takes up to 8 canvases per launch from one RGB frame. Using the same idea for photo crops would replace a two-pass resample per crop; it depends on `prep.cu`, which I did not review in depth. Needs measuring.
- **Text detector map:** the whole FP32 probability map goes to the host for box finding. Thresholding to bits on the card would cut the copy, but the host box score needs the probabilities (`engine/crates/frame_engine/src/branches/ocr/fill.rs`). Converting the map to FP16 or 8 bits is an answer change.

## Suggested order

1. K9 and K3 together (Rust only, no builder): both change the read path of the same session.
2. K1, with K4's class-score flag, in one kernel build of the `norm` area.
3. A trace of the YOLO11 tail, then K2 if the tail is above about 5 % of a batch.
4. R1 and R2 sweeps only if the `rust` executor stays a supported choice.
5. K5 and K6 only if a 4K or many-stream trace names them.

## Already good

- Trunk and tail replay as one captured graph on one stream; detector and SCRFD reads are pinned with one wait.
- `norm_rows_above_f32` compacts with a ballot and one atomic per warp.
- `norm_topk_select` is a radix select with no global atomics.
- YOLO26's tail decodes boxes only for selected anchors.
- `vprep_letterbox_u8` makes every canvas of a frame in one launch.
- Tracker sums, FFT and weights were already moved from serial threads to blocks (doc: 663 to 12 us, 141 to 12 us); uploads and reads are pooled and pinned.
- `convmma` uses `cp.async` stages, typed `ldmatrix`, bank-swizzled tiles, 16-byte stores, and bias, activation, residual and PReLU in the epilogue.
- `vit16` is a fused online-softmax attention with double-buffered key tiles, the method of FlashAttention-2 (arXiv 2307.08691).
- Batched linear layers fold into one cuBLASLt product when the algorithm allows it.
- First layer uses a 256-entry table instead of a divide per tap on the 3 x 3 path.

## Correctness notes

- No wrong-answer bug found in what I read.
- Bounds checks survive into device code as `trap` sites in almost every tail and element kernel. That is a safety choice and a small cost; a trap ends the whole CUDA context, so an ABI mistake takes down every model, not one batch.
- K4 as applied to box maps would weaken today's guard. See its section.

## Not read

- `K/obb/` in depth, `K/yolo/attn.rs`, `K/convmma/attn_flash.rs`, `K/clip/`, `K/ocr16/window.rs`, `K/attn/rope.rs`: only headers or PTX counts.
- `convmma` register and spill numbers of the committed cubins (needs `cuobjdump`, not run).
- `N/net/cuda/dual.rs` and the FP32 rerun path beyond the read functions.
- `prep.cu` and the photo path, the batcher and stream scheduling: other reviewers' slices.
- Whether `engine/video_engine` (the C++ DeepStream engine) or the Rust video path is the shipped default for video; K5 and K6 apply only to the Rust one.

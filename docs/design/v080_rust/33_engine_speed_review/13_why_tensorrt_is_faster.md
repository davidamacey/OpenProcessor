# 13. Why TensorRT is fast, and what is left for our own kernels after plan 12

Written 24 Dec 2026 from the official documentation and from our code at `int/engine-speed`. Nothing was built, run or measured for this file.

**Rule for figures.** This file holds mechanisms, our own times and our own arithmetic. It holds no TensorRT time and no comparison figure. Those are in a private rows file kept outside the repository, which must stay out of the public tree until licence record BL-1 of plan 05 is closed and the owner approves (plan 05, section 5.6). If a part of this file moves to `docs/`, keep that rule.

**This file builds on plan 12.** `docs/design/v080_rust/12_native_fusion_plan.md` answered the same owner question on 11 Dec, and most of it is built. Here "P12" means that plan. New points are marked **New**.

Paths are relative to the repo root. Short forms: `GN/` = `engine/crates/gpu_nn/src/`, `FE/` = `engine/crates/frame_engine/src/`, `K/` = `engine/kernels/op-nn-kernels/src/`. Source numbers like [T1] point to section 8.

---

## 1. Short version for the owner

**What TensorRT is.** A compiler for neural networks. You give it a network and a card. It spends minutes building a file called an *engine*, made for that network on that card. Running the engine is then fast.

**Some words first**

| Word | Meaning |
|---|---|
| Kernel | A small program that runs on the graphics card |
| Kernel launch | One start of a kernel. A network is about a hundred launches or more, one after the other |
| Fusion | Doing several steps of the network inside one kernel |
| Tensor core | A special circuit in the card that multiplies small blocks of numbers at once. It is the fastest arithmetic on the card |
| FP32, FP16 | Numbers stored in 4 bytes or 2 bytes. FP16 is less exact and much faster on tensor cores |
| Tile | The piece of a layer that one group of threads works on |
| Tactic | TensorRT's word for one of several kernels that can do the same layer |

**Why it is fast, in six points**

1. **It joins steps.** Three steps become one kernel, so the results between them never travel to the card's main memory and back.
2. **It removes work before it runs.** Fixed values are computed once, at build time.
3. **It tries many kernels and times them on your card.** For each layer it keeps the choice that gives the fastest whole network. This is the point we copy least.
4. **It uses the tensor cores wherever it can,** and arranges the data so that they can be fed.
5. **It has one kernel for the whole attention step** of our picture encoders.
6. **It plans all memory in advance,** and lets the card replay the whole network without asking the processor at each step.

**Where our own kernels stand.** Better than "hand-written loops" suggests. We already do points 1, 2, 4, 5 and 6 for most of our models at FP16. Plan 12 built much of that. With one photo at a time the two are close for most models. With 8 or 32 at a time TensorRT is ahead.

**The main thing we do not do is point 3.** Our code picks the tile with a rule of thumb. The table that should hold measured choices exists, and it is empty in the product. One part of that rule is marked "unmeasured" in our own code, and it may be making our detectors slower since 12 Dec (section 5.2).

**And one of our own fusions looks like a mistake.** Reading the code for this file, I found a likely reason why our text detector became nearly twice as slow at FP16 on 12 Dec (section 5.3). It is cheap to test. **Test it before the 25 Dec comparison, or our side of the text detector row will look worse than it has to.**

**So, your question: do we fall back to TensorRT?** Yes, and it is even the other way round. The engine uses TensorRT **first**, for every model that has a current engine. Our kernels run when an engine is missing or out of date, and for the few models that have no TensorRT form. With the default setting a missing engine does not stop a photo, and the log says which side ran. Person matching is the one exception: it has no form of ours.

One correction to a common belief. That order is a decision you made on 10 Dec ("expected to be at least as fast"). The code calls it a "measured verdict", but no measured row has been entered yet.

**What I recommend**

- Keep TensorRT for the detectors, faces, text and picture vectors.
- Spend kernel effort first on the work *around* the networks. TensorRT never sees that work, and both executors gain from it.
- Do the two cheap tests now: the text detector's joined step, and the tile rule. Neither changes an answer. Our kernels run pose today, and they run everything on a card with no engine yet.

---

## 2. What TensorRT does when it builds an engine

The networks in our examples: the YOLO detector, the picture encoder (PE), and the text detector (DB). For each step, "P12 state" says what our side already has.

### 2.1 Clean up the graph

- **In plain words.** It drops steps nobody needs and computes fixed parts once. NVIDIA: the builder "eliminates dead computations, folds constants, reorders, and combines operations" [T1].
- **Our example.** A YOLO layer is trained as convolution, then batch normalization, then the SiLU activation. *Batch normalization* multiplies each channel by a fixed number and adds another. With fixed weights this can be folded into the convolution's own weights. NVIDIA names this case: weights are combined "such as convolution with batch normalization" [T2].
- **Why it is faster.** One step is gone. No launch, no read, no write.
- **P12 state: done.** Our weight files are folded before the engine sees them. ArcFace keeps one batch normalization per block that has no convolution in front of it (`export/weights/arcface.py:9-15`). P12 saw TensorRT keep that one as its own layer too.

### 2.2 Join steps into one kernel (fusion)

- **In plain words.** The convolution finishes a value and applies the activation at once, while the value is still inside the chip.
- **Our example.** Take a layer with 40 x 40 positions and 256 channels at FP16. Its output is 40 x 40 x 256 x 2 bytes = 0.82 MB per photo. As three kernels, that amount is written, read, written, read and written: five trips. As one kernel it is one trip. (My arithmetic. The input reads are the same in both cases.)
- **Why it is faster.** NVIDIA gives three reasons: fewer launches, no intermediate results in the card's memory, and special kernels that become possible [T3]. A launch costs processor time "on the order of microseconds" [T3].
- **What it joins.** The fusion list [T4] has convolution with ReLU, with GELU, with an addition (the shortcut connection), with a scale, and with a "generic activation" after pointwise steps are joined. SiLU is not named in the list. P12 saw it fused in our own engines, as `Conv + PWN(Sigmoid, Mul)`.
- **Side by side.** P12 also saw `cv1 || cv2`: two small convolutions with the same input in one launch.
- **P12 state: done, with small gaps.** See section 4.

### 2.3 Choose a kernel for each layer by timing it

- **In plain words.** For each layer TensorRT has several tactics. It runs them on your card and takes the average of at least four runs [T3]. Then it picks the set with the lowest total for the whole network, *including* the cost of changing the data layout between layers [T1].
- **Our example.** The same 3 x 3 convolution appears in YOLO at 80 x 80, 40 x 40 and 20 x 20 positions. The best tile can differ for each, and again for a batch of 1 or 32. TensorRT tunes for the "optimization point" of each input range [T1].
- **Why it is faster.** No rule of thumb fits every layer, batch and card. Timing does not need a rule.
- **Limits, from NVIDIA.** The result is "not a guarantee of the global fastest implementation" [T3]. Other work on the card during the build "can perturb the timings" [T1]. So build engines on a quiet card.
- **P12 state: the place for it is built, the measurements are not.** This is the largest open item.

### 2.4 Feed the tensor cores

- **In plain words.** Tensor cores want small number formats and channel counts in multiples of 8. TensorRT names matrix multiply, convolution and deconvolution as the layers that can use them [T3].
- **How much it matters on the RTX A6000**, peak rates from NVIDIA [H1]:

  | Way of computing | Peak, trillion operations a second |
  |---|---|
  | FP32, normal circuits | 38.7 |
  | TF32 on tensor cores (FP32 storage, rounded inputs) | 77.4 |
  | FP16 on tensor cores | 154.8 |

- **New: gaming cards differ.** The RTX 3080 has the same chip family. Its TF32 peak (29.8) equals its plain FP32 peak. Its FP16 peak is 119 when the sums are kept in FP16 and only 59.5 when they are kept in FP32 [H1]. Our kernels keep sums in FP32. TensorRT decides for itself: sums use "the input type or a wider type, at the whim of the optimizer" [T5]. So on a GeForce card TensorRT may have an edge in hardware that we gave up for accuracy. On the A6000 both forms have the same peak. The paper does not list the 3080 Ti.
- **The price.** Rounder sums can hurt answers. Our own PE recipe keeps two groups of layers in FP32 because TensorRT's FP16 "accumulates them too coarsely" (`export/trt/sources/pe.py:76-80`).
- **FP32 models.** TensorRT uses TF32 by default for them [T6]. Our FP32 path does not, by our own rule.
- **P12 state: done at FP16.** Not done at FP32, on purpose.

### 2.5 Pick the data layout

- **In plain words.** A picture can be stored color plane by color plane (NCHW), or position by position with all channels together (NHWC). Tensor cores work better with the second. TensorRT changes layouts inside, "including to HWC and other more complex formats", and you cannot set this yourself [T1].
- **Our example.** The photo enters as planes. The first layer changes that. P12 saw the extra copies in the engine's layer list as `Reformatting CopyNode`.
- **P12 state: done.** We store positions first, with channels padded to 8 (`GN/net/cuda/lower16.rs:78`). We also join channel groups by writing in place, where P12 saw TensorRT make copies.

### 2.6 One kernel for attention

- **In plain words.** *Attention* compares every patch of the photo with every other patch. It is the main step of the PE encoder, next to large matrix products.
- **Our example.** A PE photo at 336 has 577 patches and 16 heads. The table of all comparisons is 577 x 577 x 16 x 2 bytes = 10.7 MB per photo and layer. The fused kernel never stores it. NVIDIA describes the memory use as falling from the square of the length to the length itself [T7].
- **Why it is faster.** "Reduced memory traffic, better hardware utilization, less kernel launch, and synchronization overhead" [T7].
- **How much, from NVIDIA.** One release lost this fusion for the DeBERTa model at FP16 and became 16.7 % slower on an RTX 4090. The next release fixed it [T8].
- **Limits.** Head sizes from 16 to 256 in steps of 8. TensorRT "can decide not to fuse" [T7]. So we check. The baseline shows our FP16 PE engines have it in all 25 attention blocks (`docs/design/v080_rust/33_engine_speed_baseline.md`).
- **P12 state: done** for head sizes 64 and 32 on our side, and for the plate reader by padding 56 to 64.

### 2.7 The text detector's last part, as one worked example

The DB head turns a small map into a map of the photo's text. It ends with convolutions and *transposed convolutions*, which make a map twice as large. P12 saw TensorRT do `ConvTranspose + Add + Relu` in one kernel. We do the same arithmetic as a 1 x 1 convolution that writes four positions (`engine/crates/ppocr_rs/src/graph/mod.rs:17`). So the head is not where we fall behind. The body is: many small steps, of which several are not on tensor cores (section 4).

---

## 3. What it does when it runs, and what it costs

### 3.1 At run time

| What | Source | Do we do the same? |
|---|---|---|
| One launch for each fused group | [T3] | yes |
| Memory planned in advance. Results that are never needed together share the same memory | [T2] | yes, `engine/crates/gpu_runtime/src/planner.rs` |
| No waiting for the processor between layers | [T3], [C1] | yes |
| *CUDA graph*: the list of launches is recorded once and replayed as one command | [T3], [C1] | yes, for every image model. No for the text towers |

**How we use TensorRT.** We cut each network before its last steps. TensorRT runs the trunk. Our kernels do the decode, the top-k and the overlap removal. Both parts replay as one recorded graph (`GN/net/cuda/trunk/session.rs:2`). So the tail is already ours, on both executors.

**An advantage we have at the moment.** Our executor can queue a second batch while the first one runs. Our TensorRT sessions cannot yet. That is a gap in our code, not in TensorRT, and `speed-trt-inflight` of plan 33 closes it.

### 3.2 What it costs

| Cost | Detail |
|---|---|
| Build time | NVIDIA: seconds "to tens of minutes (or longer)" [T3]. Our notes say about 30 minutes or more for all models at first start |
| Tied to card and version | By default an engine runs only on the same card model and the same TensorRT version [T2]. Looser modes exist and "can be slower" because they leave kernels out [T9]. Our key uses the strict form (plan 09, section 4.2) |
| Changing sizes | A range of sizes is allowed, but some kernels exist only for one fixed size [T10]. The first run after a size change is slower [T3] |
| Size on disk | The runtime library is about 825 MB in our image |
| Licence | Closed source. No taking apart. Only the `.so` files may be passed on [T11] |

### 3.3 Things that do not run on TensorRT here, and why

None of these is a limit of TensorRT. Each is a choice about what we built.

| Model | Why it has no TensorRT form here | Source |
|---|---|---|
| Text towers (PE and MobileCLIP search text) | They take word numbers, and our TensorRT session accepts only image planes. Plan 09 card T7 left them out | `export/trt/sources/mobileclip.py:13` |
| Pose | Our TensorRT tail reads two maps, and pose has a third one with the key points | `FE/models/executor.rs:169-171` |
| Face landmarks and expressions | No tail was written | `FE/models/executor.rs:172-174` |
| Segment, oriented boxes, classify | Not reachable through the engine at all yet, on either executor | file 12 |

---

## 4. TensorRT's techniques against our kernels, after plan 12

### 4.1 The table

"Lane" names the merge that built it.

| Technique | Ours | What plan 12 built | What it left open, and why |
|---|---|---|---|
| Fold batch normalization and constants | yes | was there before | nothing |
| Activation, bias and shortcut inside the convolution | yes | was there before. PReLU for ArcFace: lane K2 (`f3a068ceb8`) | the exact GELU in the text detector's convolution (part of card K3) |
| Join small pointwise chains | mostly | the reader's norm and the text detector's gate as one launch each: lane K2 | layer norm with rotary in PE (card K3). **New: the gate likely lost more than it saved, section 5.3** |
| Sibling convolutions in one launch | mostly | YOLO and two of SCRFD's three heads: lane F5 (`56487cb318`) | the third SCRFD head has another activation, and a launch has only one |
| GELU inside the matrix product | PE only | lane F6 (`5a429a9f6b`). The library's GELU is an approximation. PE passed the bar | the text detector failed its box bar with it, so it was taken back |
| One matrix product for the whole batch | yes | lane F2 (`433f75a277`) | falls back to one product per photo where the bits could change |
| Fused attention on tensor cores | yes | reader heads padded from 56 to 64: card F4 | nothing seen |
| Replay as one recorded graph | yes | lane F3 (`8c19b316b9`): PE, reader and text networks | text towers |
| Memory plan | yes | was there before | nothing |
| Channels-last layout, padded to 8 | yes | was there before | nothing |
| Kernel chosen for the batch served | partly | lane F1 and K1 (`77db19e07a`): the rule now looks at the batch, and larger tiles exist | **the rule was never measured** |
| Kernel chosen by timing on the card | **no** | the table and its file format exist (`GN/net/tune.rs`) | **the product always passes an empty table** (`FE/models/device.rs:77`) |
| Matrix algorithm chosen by timing | **no** | the store exists (`engine/crates/gpu_runtime/src/plans.rs`) | the first suggestion is taken untimed (`GN/kernels/linear.rs:179`) |
| Tensor cores for FP32 models | **no** | by rule: our FP32 is the exact reference | owner question 1 of P12 |

**New: the status line of plan 12 says more than the code does.** It reads "F1 to F6 and K1 to K4, merged". Card K3 of that plan was the exact GELU in the convolution and the joined layer norm and rotary step. I found neither. `K/convmma/` has no GELU, and `GN/net/cuda/lower16.rs:239-240` still launches layer norm and rotary apart. The branches named `v8-k3-nanfault` and `v8-k4-transpose` are other work with similar names. The line should be corrected.

**New: its measuring step was not found either.** Step S0 was to trace both executors and compare our convolution with NVIDIA's open library CUTLASS. I found no result, and `.claude/work/v080_remaining_audit.md:59` lists it as owed. So the gains in P12's ranking are still estimates. P12 allowed the gate fusion only if S0 showed those launches above 3 % of the time. The commit says that condition was waived.

### 4.2 How each kind of layer runs today on our executor

| Layer | How it runs | On tensor cores? | Where |
|---|---|---|---|
| Convolution, FP16 | As a matrix product whose input is gathered on the fly. Tiles from 32 x 32 to 128 x 256. FP16 numbers, FP32 sums | yes, on cards from compute capability 8.0 | `K/convmma/conv_mma.rs` |
| Convolution, FP32 | Plain multiply and add, staged in shared memory | no | `K/conv.rs:10-17` |
| Depthwise convolution (one filter for each channel) | One thread for each output value | no | `K/common.rs:362` |
| Pooling, upsampling, scale | One thread for each output value | no | `K/common.rs` |
| Linear layer | NVIDIA's library cuBLASLt, one product per batch | yes at FP16. TF32 is possible for PE | `GN/kernels/linear.rs` |
| Attention, FP16 | One fused kernel | yes | `K/vit16/flash.rs`, `K/convmma/attn_flash.rs` |
| Layer norm | A launch of its own, which reads the row again for each pass | no | `K/norm/layernorm.rs` |
| Rotary position step | A launch of its own | no | `K/attn/rope.rs` |

By family: YOLO and SCRFD are almost all tensor-core convolution. ArcFace adds its norms. PE and the reader are linear layers and attention. The text networks are a mix, and `auto` keeps them at FP32 on our executor (`FE/models/rows_precision.rs:59-66`), which is our slowest path. The text towers are FP32 and launched one step at a time (`engine/crates/vit_rs/src/clip/device.rs:7-9`).

**No waiting inside a network.** We found no synchronization with the processor between layers. The waits are at the end, for the read.

### 4.3 How much room there is

YOLO26 s at 640 needs about 10.3 billion multiply-and-add steps per photo (file 12). On 11 Dec our kernels needed 1.355 ms per photo at batch 8. That is about 15 trillion operations a second, about a tenth of the A6000's FP16 peak.

NVIDIA says 100 % is not practical [T3], so this is not a promise. It shows that the limit is feeding the tensor cores, not the tensor cores themselves.

---

## 5. What is left to close after plan 12

This is the input for the next kernel wave. Sizes are my guesses for one lane: small is under a day, medium is a few days, large is more.

### 5.1 First, the work around the network

TensorRT never sees this work, so nothing it does can beat us here. Every item helps **both** executors.

| Work | State | Next step | Where |
|---|---|---|---|
| Decode, resize, letterbox | on the card, one decode for all models | share one letterbox between models with the same size and fill (file 12, Y5) | `FE/photo/rounds.rs` |
| Crops for faces and box vectors | on the card | make many crops in one launch, as the video path does (file 04) | plan 33, `speed-crops` |
| Best class per position | one group of 256 threads for each position | let one group handle many positions (04:K1) | `K/norm/select.rs` |
| Overlap removal for YOLO11 and v8 | scans the full list again for each kept box | drop weak boxes first (04:K2) | `K/yolo` |
| Masks | computed for 300 rows, even empty ones | compute kept rows only, send bits (file 12, Y3) | `K/yolo/masks.rs` |
| Two batches in flight | our executor only | the same for TensorRT | plan 33, `speed-trt-inflight` |
| PE weights | the photo engine and the crop engine each hold a copy | one engine with two input sizes, if accuracy allows. Saves memory, not time | plan 09 |

**How to judge it.** Count photos per second for the whole plan. A stage that shares the card with others can get faster while the photo rate stays the same. The baseline saw exactly that with FP16 text.

### 5.2 The tile rule: what the documents say about finding Y1

**The finding.** Our own FP16 detector times went up between 11 and 14 Dec, at batch 8 and 32 only (file 12, Y1). YOLO26 s at batch 8 went from 10.84 to 13.11 ms. Batch 1 and FP32 did not move. The larger tiles were merged on 11 Dec and are used from batch 8. The cause is not proven. The host was busy and the card reported its power limit on 14 Dec.

**What NVIDIA's documents say about tile size**

- Larger tiles reuse data better, "but launch fewer CTAs and may not fully occupy the GPU for small problem sizes" [L1]. A *CTA* is one group of threads that works on one tile.
- *Occupancy* is the number of thread groups of 32 (*warps*) that are active on one processor of the card (*SM*), divided by the most it can hold. "It's a good practice to have occupancy as high as possible which hides latency and increases performance" [C2].
- An SM of our cards holds at most 48 warps and 16 blocks, and offers kernels at most 100 KB of *shared memory*, the fast on-chip memory that holds the tiles [C3].
- That SM has four parts. Each has one tensor core and one scheduler [H1].

**New: our tile rule looks at only half of this.** It asks whether there are enough tiles for all SMs (`WIDE_TILE_CTAS = 160`, `GN/net/tune.rs:135`). It never asks how many fit on **one** SM. From our tile sizes and the 100 KB limit:

| Tile | Shared memory each | Tiles on one SM | Warps on one SM (of 48) | Warps for each tensor core |
|---|---|---|---|---|
| 64 x 64, 8 warps | 24 KB | 4 | 32 | 8 |
| 64 x 128 | 36 KB | 2 | 16 | 4 |
| 128 x 64 | 48 KB | 2 | 8 | 2 |
| 128 x 128 | 64 KB | **1** | **4** | **1** |
| 128 x 256 | 96 KB | **1** | 8 | 2 |

(My arithmetic from `tile_entry!` in `K/convmma/conv_mma.rs` and `tile_shared_bytes` in `K/convmma/mod.rs:52`. Register use may lower the numbers further. I did not check that.)

**What this suggests.** With the 128 x 128 tile, each tensor core has one warp to serve it. When that warp waits for memory, the tensor core has nothing to do. And with one tile per SM, no other tile can work while this one loads its first data or writes its results. The gain on the other side is real too: a 128 x 128 tile loads half as much input per result as a 64 x 64 tile. Which effect wins is a matter of measurement.

This fits the pattern for YOLO: only batch 8 and up, and only FP16. It is still a hypothesis. One fact speaks against a simple answer. ArcFace got faster at batch 32 in the same days, from 18.98 to 16.85 ms, with the same tile rule and a new PReLU fusion. So expect the best tile to differ by layer, which is the case for a measured table.

**It depends on the card.** Compute capability 8.0 (A100) offers 164 KB, so two 128 x 128 tiles fit. Compute capability 9.0 offers 228 KB. Capability 8.6 and 8.9 (RTX 30 and 40 series) offer 100 KB [C3]. A tile taken from an A100 recipe can be wrong on an A6000.

**The test, in order**

1. Set `WIDE_FROM_BATCH` out of reach and time YOLO26 s, YOLO11 s, SCRFD and pose at batch 1, 8 and 16. Same card, order A, B, B, A. Small. No kernel build.
2. Time every tile for every layer shape and batch group. Store the winners and load them in the engine. Small to medium. The table, the file format and the reader exist.
3. Only if large tiles lose: add a 128 x 128 tile with 8 warps and 3 stages. It needs 48 KB, so two fit, with 16 warps on an SM. Medium, one kernel build.

**Risk to answers: none.** The order of the sums is the same for every tile (`GN/net/tune.rs:4-10`). The byte tests prove it.

### 5.3 New: the text detector's joined gate

**The finding.** Our own FP16 text detector times on the A6000, one photo at a time, from the two private runs:

| Input | Precision | 11 Dec | 14 Dec |
|---|---|---|---|
| 736 x 992 | FP16 | 15.15 ms | 27.2 ms |
| 736 x 992 | FP32 | 37.2 ms | 36.2 ms |
| 1280 x 1920 | FP16 | 51.1 ms | 95.2 ms |
| 1280 x 1920 | FP32 | 114.9 ms | 111.0 ms |

This is batch 1, where the large tiles of 5.2 are never used. So it is a different cause. File 12 does not list it.

**The likely cause.** The network has five *gates* (squeeze and excite). Each one averages the whole map for each channel, then computes one factor per channel.

- Before: the average was its own launch, with one block for every 32 channels (`GN/kernels/ocr16.rs:131-137`). Up to 28 SMs shared the work.
- Since commit `c98150855b` (12 Dec): one launch does all of it, with **one block per photo** that takes the channel groups one after another (`GN/kernels/convmma.rs`, `se_gate`, and the `while tile <` loop in `K/convmma/se_gate.rs`). At batch 1 one SM works and 83 wait.

**The arithmetic fits.** I counted the reads that each warp makes one after another, from the network's five gates:

| Input | Reads in a row | Extra time seen | Time for each read |
|---|---|---|---|
| 736 x 992 | 48,128 | 12.1 ms | 0.25 microseconds |
| 1280 x 1920 | 162,000 | 44.1 ms | 0.27 microseconds |

Two sizes give nearly the same time for each read. It is about 450 to 490 clock ticks at 1.8 GHz. The audio project measured 513 ticks for a kernel that waits for one read at a time (file 11). FP32 does not use the joined gate, and its times did not move. YOLO has no gates, and its batch 1 did not move.

**It is not proven.** Other changes landed in the same days. It is a strong lead with a cheap test.

**The test.** Let `fuse16::find` skip the gate, and time both sizes. The three separate launches still exist. Small, Rust only, no kernel build. **Answers: same bytes.** A device test already compares the two forms (`engine/crates/gpu_nn/tests/gpu/fusions.rs`).

**The fix, if the test confirms it.** Keep the average as its own launch with a block for every 32 channels. Join only the two tiny products after it. Then load several values at a time in the average.

**The lesson.** A joined kernel saves a launch, worth microseconds. It must not lose parallel work to get there. Count the blocks before and after each fusion.

### 5.4 Inside the network: the ranked list

| # | Item | TensorRT advantage it removes | Size | Answers | How to measure |
|---|---|---|---|---|---|
| N0 | Undo the joined gate, then join it better (5.3) | none. It repairs our own fusion | small, then a kernel build | same bytes | text detector at 736 x 992 and 1280 x 1920 |
| N1 | Tile test and measured table (5.2) | choice by timing | small, then medium | same bytes | time per batch, both arms, same sitting |
| N2 | Step S0 of P12: one trace per model, and CUTLASS's own profiler on the hot layers | none. It tells us which item below matters | small | none | share of each kernel in the batch |
| N3 | Time the first 8 cuBLASLt suggestions for each product and store the winner | choice by timing | small | last digits may differ between cards | time per product, then PE at real batch sizes |
| N4 | Text networks at FP16 on our executor | tensor cores | small to switch, medium to prove | slight change | text accuracy check, on our executor |
| N5 | Exact GELU inside the convolution, for the text detector (P12 K3) | fusion | medium, kernel build | slight change | box bar of P12 |
| N6 | Staged layer norm, depthwise and pooling kernels | less memory traffic | medium, kernel build | same bytes if the order of sums is kept | only if N2 shows more than about 2 % |
| N7 | Unroll the convolution's last loop (04:R5) | less memory traffic | small, kernel build | same bytes | count local memory loads first |
| N8 | An activation for each channel range, then all three SCRFD heads in one launch | fusion | small, kernel build | same bytes | SCRFD time |
| N9 | Record the text towers as graphs, then FP16 | launch overhead, tensor cores | small, then medium | none, then slight | time of one search query |

Notes:

- **N3.** cuBLASLt returns its suggestions "in the order of increasing estimated compute time" [L3]. So the first one is an estimate, not a timing. This answers a question file 04 left open. We measured the difference once: 0.173 ms for the first against 0.142 ms for the best of 8 (`docs/design/v080_rust/04_kernel_lessons.md:412`). cudakit has `Gpu::tune_matmul` for this [L4]. Keep the rule that one choice serves all batch sizes.
- **N4.** File 10 found no accuracy loss that can be told from chance on photos with known text. But it ran the TensorRT engines. The older check that keeps our executor at FP32 used stricter bars (`FE/models/rows_precision.rs:59-66`). Repeat the file 10 test with our executor before changing `auto`.
- **TF32 instead of FP16.** On a GeForce card of the RTX 30 series, TF32 has no higher peak than FP32 [H1]. Our own measurement there still gained 1.25 times on PE. On the A6000 the peak is twice as high. FP16 is the better goal on both.
- **N9.** Search text is one short query at a time. This is about waiting time for a person, not about ingest.

### 5.5 Libraries and other routes

| Route | What it offers | Why not now |
|---|---|---|
| cuBLASLt | matrix products, with bias, ReLU or GELU joined [L3] | already in use. It has no SiLU and no convolution |
| CUTLASS (BSD-3) | open recipes for the same convolution and attention kernels [L1], [L2] | use it as the measuring stick first. P12 sets the bar: go further only if we stay more than 1.3 times behind it |
| cuDNN | full convolution library. Its graph interface joins a convolution with following pointwise steps at FP16 on our cards, channels last [L5] | P12 rejected it: 847 MB, it compiles at run time, and cudakit offers only an FP32, channels-first form [L6]. Its licence raises the same open-source question as TensorRT's |
| cuDNN "JIT" package | **New.** A smaller cuDNN with only the run-time compiled part, for compute capability 8.0 and later. NVIDIA calls it "a significant reduction" in size [L5] | no size is stated. Run-time compilation stays. Weigh the package before reopening the question, and only if N1 and N2 leave a large gap |
| Winograd | a way to do 3 x 3 convolutions with fewer multiplications: 16 instead of 36 for a small block, 2.25 times fewer [S1] | the transforms add work of their own and need memory for their results [S1]. One project gained 15 to 16 % on wide layers, and FP16 Winograd lost to TF32 on one card (`04_kernel_lessons.md:211-217`). Research only |

**What our kernel compiler (cuda-oxide) can do.** Tensor-core instructions from compute capability 7.5 upward are available to it [O1]. So the language does not stop us from matching these kernels. Three limits:

- Its ready-made tile library (`cute-rs`) refuses compute capability 8.0, 8.6, 8.9 and 9.0, and needs a compiler under NVIDIA's own licence [O2]. It is no help on our cards.
- Its safety checks can cost a lot in tight loops. NVIDIA's own example falls from about 7,160 to 2,942 billion operations a second when written naively [O3]. The remedies are documented.
- NVIDIA calls it "an early-stage research project" [O4].

### 5.6 Where we can win and where we cannot, honestly

**We can match or beat it**

- at one or two photos at a time, where we are already close
- in everything before and after the network
- when two small steps of *our* pipeline can be joined, which TensorRT cannot know about
- on a card with no engine yet, since ours starts at once
- in models with unusual steps that TensorRT would run as many small layers

**We probably cannot soon**

- large batches of plain convolutions. TensorRT has more kernels to choose from, and picks them by timing
- new chip families. RTX 40 cards use the same tensor-core instructions as ours. Hopper and Blackwell add new ones [O1], and each needs new kernels from us

**What matters for photo ingest.** In the baseline most models saw batches of 1.2 to 1.5 rows. The text detector always gets one. Only the box vectors get large batches. So a gap at batch 32 costs less in daily use than it looks. The exception is the PE crop encoder, and file 33's baseline puts box vectors at 41 % of the model work on small photos.

---

## 6. Decision table

"Today" means the setting `auto` with a current engine (`FE/models/executor.rs:126-134`). Private comparison rows are kept outside the repository.

| Family | Today | Private rows? | Our kernels should be chosen when | Recommended stance |
|---|---|---|---|---|
| YOLO26 detect | TensorRT | yes, FP16 | N1 is done and a run at batch 1 to 8 shows a win beyond the spread | Keep TensorRT. Do N1, since it also serves pose |
| YOLO26 pose | **ours** | no, no engine can be built | already the only choice | Invest a little: N1, then an FP16 accuracy check. A TensorRT form needs a third map (file 12, Y2) |
| YOLO26 segment | not reachable | no | a product route exists | Work around the network first: the mask form (file 12, Y3) |
| YOLO26 oriented boxes | not reachable | no | a product route exists | Our decode is ready. Give the trunk to TensorRT when the general map list exists |
| YOLO26 classify | not reachable | no | a product route exists | The simplest one to open. Start on ours, since it needs no engine |
| SCRFD (find faces) | TensorRT | yes | N1 and N8 show a win at batch 1 to 2 | Keep TensorRT |
| ArcFace (know faces) | TensorRT | yes | a run at batch 1 to 2 shows a win | Keep TensorRT. A candidate for a changed verdict at small batches |
| PE photo encoder | TensorRT | yes | N3 is done and batch 1 to 2 wins | Keep TensorRT. Good second candidate |
| PE crop encoder | TensorRT | yes | the gap at batch 8 to 32 closes | Keep TensorRT. Speed up the crops around it |
| Text towers | **ours** | no | already the only choice | Invest a little: N9. A TensorRT form is possible and low in value |
| MobileCLIP photo encoder | TensorRT when its engine exists | no | a comparison exists | Measure first |
| Text detector (PaddleOCR) | TensorRT | yes | N0, N4 and N5 are done, and a run shows a win | Keep TensorRT. Do N0 first. Then work on the reads and the queue around it |
| Text recogniser (PaddleOCR) | TensorRT | yes | N4 is done | Keep TensorRT. Use FP16 |
| Plate detector | TensorRT if built | yes | as YOLO26 detect | As YOLO26 detect |
| Plate reader | TensorRT | yes | a new run at batch 1 to 8 wins on the A6000 | Keep TensorRT. Good candidate after padding and graphs |
| Person matching (ReID) | TensorRT only | no | we ship no weights | Leave it |

**A small change that would help.** The verdict is one word per family. The evidence differs by batch size and by card. If a run confirms a win only at small batches, the verdict needs a batch limit beside it. Do not add that before a row asks for it.

---

## 7. What carries over to any Rust kernel engine on this stack

Written to be handed to another project as it is. It names no model of ours and no comparison figure.

**Before writing kernels**

1. Trace one run and list the kernels by share of time. Fix the largest first. Skip anything under about 2 %.
2. Compare a hot layer with CUTLASS's own profiler. It is open and shows what a good kernel reaches on that card.
3. Use the library first. cuBLASLt already gives tuned matrix products with bias, ReLU or GELU joined.

**Make the forward pass fast**

4. **Fold at load time.** Batch normalization, scales and constants go into the weights. They cost nothing at run time.
5. **Join steps.** Activation, bias and shortcut belong at the end of the convolution or matrix product. A joined kernel saves a launch and a trip through memory. If you keep the rounding between steps, the bytes stay the same, and the test is simple. **Count the thread blocks before and after.** A joined kernel with one block for each item can leave almost the whole card idle at batch 1. Time it at batch 1 on the largest input before keeping it.
6. **Use FP16 inputs with FP32 sums.** It is the safe form. Know the price: some gaming chips have half the peak in that form.
7. **Store channels last, padded to a multiple of 8.** Convert once at the entrance, never between layers.
8. **Use one fused kernel for attention.** Never store the score table. If a head size does not fit, pad it with zeros. Zeros do not change the result.
9. **Choose tiles by timing, not by rule.** Key the table by layer shape, group of batch sizes and card. Store it beside the weights.
10. **Check two limits for each tile:** are there enough tiles for all SMs, and do at least two tiles fit into one SM's shared memory? The limit is 100 KB on RTX 30 and 40 series cards and 164 KB on an A100.
11. **Time the matrix library's suggestions too.** Its first one is only an estimate. Keep one choice for all batch sizes if equal answers matter, and check that it fits every card you support.
12. **Load 16 bytes at a time and keep several loads in flight.** Threads next to each other should read values next to each other. The card moves memory in pieces of 32 bytes.

**Batching**

13. **One product for the whole batch,** not one per item.
14. **Batch what is waiting.** NVIDIA calls it opportunistic batching: wait a short time, take what came, run. Make the wait zero when the card is idle. A fixed wait is pure delay for a single request.
15. **Measure what batching gives before building for it.** If one item already fills the card, a larger batch adds delay and little else. On RTX 40 series cards and later, smaller batches can even win, because results stay in the cache.
16. **Group by size.** For audio that means length. Limit a batch by its total padded size, not by its count, and report the share of padding.
17. **Record one graph for each batch size you serve.** Do not pad a half-full batch to the full size.

**Asynchronous work**

18. **Record the network as a CUDA graph.** It pays off with many small launches. It does not work where the next step depends on a result. Record the fixed parts of a decoding loop and keep the decision outside.
19. **Keep two batches in flight on one stream.** One runs while the next is prepared. Go beyond that only if a trace shows an idle card.
20. **Wait once per batch, at the end,** and count the waits in a test. Hidden waits in a binding can undo the design.
21. **Never copy from ordinary memory in the hot path.** Use pinned memory, allocated once and reused.
22. **Models that each fill the card do not get faster by running together.** More streams fill gaps. They add no arithmetic.

**Proof**

23. Compare with an exact FP32 run of your own, model by model. Report the worst item, not only the mean.
24. Run A, B, B, A in one sitting on a quiet card. A gain counts only if it is larger than the difference between the two A runs.
25. Read NVIDIA's documents, the names of kernels in your own traces, and open libraries. Do not take NVIDIA's binaries apart. The licence forbids it.

---

## 8. Sources

All pages were read on 24 Dec 2026. TensorRT's pages describe 11.5.1, and we run 11.5.0.63. "Primary" means NVIDIA's own documentation or the owner of the code.

**TensorRT** (primary, under `https://docs.nvidia.com/deeplearning/tensorrt/latest/`)

| Mark | Page | Used for |
|---|---|---|
| T1 | `inference-library/capabilities.html` | what the builder does, formats, timing, profiles |
| T2 | `architecture/how-trt-works.html` | folding of batch normalization, memory sharing, engine limits |
| T3 | `performance/optimization.html` | batching, launch cost, fusion reasons, tensor cores, timing, build time, graphs |
| T4 | `performance/fusion-catalog.html` | list of fusions |
| T5 | `inference-library/precision-control.html` | type of the sums |
| T6 | `inference-library/accuracy-considerations.html` | TF32 default, FP16 range |
| T7 | `inference-library/transformers-fused-attention.html` | fused attention |
| T8 | `getting-started/release-notes-11/11.3.0.html`, `11.4.0.html` | effect of a lost attention fusion |
| T9 | `inference-library/engine-compatibility.html` | cards and versions |
| T10 | `inference-library/dynamic-shapes-basics.html`, `dynamic-shapes-advanced.html` | changing sizes |
| T11 | `reference/sla.html` | licence |
| | `performance/tuning.html`, `performance/best-practices.html`, `performance/benchmarking.html`, `inference-library/engine-tools.html`, `inference-library/data-format-desc.html`, `inference-library/transformers-rope.html`, `inference-library/quantized-types-explicit-quantization.html`, `inference-library/plugins-cpp.html`, `reference/glossary.html`, `reference/troubleshooting-faq.html`, `architecture/architecture-overview.html`, `_static/operators/Convolution.html`, `_static/operators/Normalization.html`, the `IBuilderConfig` class page, release notes 11.4.1, 11.5.0 and 11.5.1 | background, nothing quoted |

**CUDA and hardware** (primary)

| Mark | Page | Used for |
|---|---|---|
| C1 | `https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html` | graphs |
| C2 | `https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html` | occupancy (2.3.7), memory pieces of 32 bytes (2.3.4.1) |
| C3 | `https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html` | warps and blocks for each SM, Table 35 (shared memory), Table 36 (tensor-core types) |
| | `https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html`, `https://developer.nvidia.com/cuda/gpus` | terms, card list |
| H1 | `https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf` | peak rates (Tables 2 and 3), parts of an SM |
| | `https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html` | FP16 background |

**Libraries** (primary)

| Mark | Page | Used for |
|---|---|---|
| L1 | CUTLASS `media/docs/cpp/implicit_gemm_convolution.md`, `https://github.com/NVIDIA/cutlass` | convolution as a matrix product, tile size |
| L2 | CUTLASS `media/docs/cpp/efficient_gemm.md` and `README.md` | pipelining, licence |
| L3 | `https://docs.nvidia.com/cuda/cublas/index.html` | order of suggestions (3.4.23), joined steps |
| L4 | `https://docs.rs/cudakit/0.3.0/cudakit/index.html` | timing of matrix products |
| L5 | `https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html` | joined convolution, JIT package |
| L6 | `https://docs.rs/cudakit/0.3.0/cudakit/dnn/index.html` | what our binding offers |
| | cuDNN overview, core concepts, EULA, install page, CUDA graphs page, and the archived 8.9.1 interface page | algorithm names, licence |

**cuda-oxide** (primary, under `https://nvidia.github.io/cuda-rust/cuda-oxide/`)

| Mark | Page | Used for |
|---|---|---|
| O1 | `advanced/matrix-multiply-accelerators.html`, `appendix/supported-features.html` | tensor-core instructions |
| O2 | `cute/support-matrix.html`, `cute/build-with-cutlass.html` | `cute-rs` limits |
| O3 | `gpu-safety/bounds-checks.html` | cost of checks |
| O4 | `https://github.com/NVIDIA/cuda-rust`, `README.md` | state of the project |

**Secondary**

| Mark | Page | Used for |
|---|---|---|
| S1 | Lavin and Gray, "Fast Algorithms for Convolutional Neural Networks", `https://arxiv.org/pdf/1509.09308` | Winograd |

**Our own files:** plans 05, 09, 12 and 33, `04_kernel_lessons.md`, and files 04, 12, 13 and 14 of this folder. Observations marked "P12 saw" come from the engine inspector on our own engines, recorded in P12 section 2.

### Looked for and not found

- **Which convolution algorithm TensorRT uses.** "Winograd" and "implicit GEMM" are not found in the TensorRT documentation I read. Do not say that TensorRT uses Winograd.
- **A full list of tactics,** or how many there are for a layer. Not found in the documentation.
- **SiLU fusion by name.** Only the general activation entry. Our own engines show it.
- **Sibling convolutions in one launch.** Not found in the fusion list. Our own engines show it.
- **How much each technique is worth in general.** Only the single attention case in 2.6. I give no other share.
- **Tensor-core peak rates of the RTX 3080 Ti.** The paper lists the 3080 and 3090.
- **The size of cuDNN's JIT package.** Not found in the documentation.
- **Which convolutions in our engines sum in FP16.** The builder decides, and our engines keep layer names only.
- **Proof of the tile and gate explanations.** The documents and the arithmetic support them. Only a run can prove them.

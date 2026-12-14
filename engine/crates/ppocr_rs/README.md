# ppocr_rs

The OCR family of the native engine (plan section 4.1, card P4.3): the PP-OCRv6 medium text detector
(DB) and recogniser (SVTR over CTC), each from a converted model. The architecture of a model, its
weights, the memory plan of a forward pass at one input shape, execution on `gpu_nn` and an FP32 host
reference of both networks. DB boxes, Clipper and the CTC collapse stay in `frame_engine`.

| Module | What it does |
|---|---|
| `manifest` | the part of `model.json` this crate reads (architecture `ppocr_det` or `ppocr_rec`, the model's `spec`, the tensor table, verification) |
| `spec` | `DetSpec` and `RecSpec` from the manifest's `spec` (stem widths, the depthwise blocks with strides, squeeze-excite widths and residuals, the detector's four feature taps and neck, the recogniser's heads, layers and layer-norm epsilons, the input normalisation); anything the crate does not build is a `SpecError` |
| `tensors` | the tensors each network needs (names, shapes), checked against the manifest; the same table as `export/weights/ppocr.py` `expected_shapes` |
| `weights` | safetensors mapped and checked against the manifest (names, shapes, dtype, SHA-256) into a `Checkpoint`; `Recipe` re-lays a tensor for a step, `build` makes a program's weights |
| `graph` | `lower_det(spec, (h, w))` and `lower_rec(spec, width)`: the flat `gpu_nn::net::Program` of a pass at one input shape, the recipe of each weight and the stages by name |
| `buckets` | `Shape` (a detector size or a recogniser width), `plan_batches` (calls batch only with calls of their own shape), `batch_limit` (the most images whose plan fits a budget) |
| `plan` | the arena of a batch from the buffers' liveness (`gpu_runtime::planner`) |
| `exec` | `HostSession`: the program on the host runner of `gpu_nn`, with the plan's arena offsets; `DeviceSession`: the same programs on a card, one per shape in one arena, FP32 or FP16 by the `Precision` of its builder, every batch size of a shape a captured graph (`exec/device/captured.rs`) |
| `reference` | the FP32 NCHW forward of both networks as the converter's NumPy forward states it, the oracle of the tests |
| `decode` | the detector's `[rows][16]` cells to the `[h][w]` map; the recogniser's best class and probability per column |

The crate names no driver and no kernel: it lowers to `gpu_nn` steps and `gpu_nn` runs them.

## The networks

Both read `uint8` BGR planes and share a body: a stem (a 3 x 3 stride-2 convolution, two 2 x 2
convolutions padded at the end, a 2 x 2 max pool padded at the end, a 3 x 3 stride-2 convolution),
a 1 x 1 convolution, and depthwise blocks `dw 3 x 3 -> [squeeze-excite] -> 1 x 1 -> GELU -> 1 x 1
[+ the stream]`. The detector (any size that is a multiple of 32, 32 to 1920 a side) adds a feature
pyramid over four block outputs, depthwise 9 x 9 convolutions, four stacks of 7 x 7, 5 x 5 and 3 x 3
convolutions and two transposed convolutions to a probability map. The recogniser (48 rows by 16 to
2048 columns) pools its body's output to one row, forms one token per column and runs two
transformer layers (eight heads, a SiLU MLP) and a class head over 18,710 classes.

## What the lowering folds (each exactly, each tested)

- The input normalisation is a 1 x 1 first layer from the `uint8` planes (`1 / std` on the diagonal,
  bias `-mean / std`), so the convolutions after it pad zeros of the *normalised* map as the ONNX
  graphs do. Folding it into the stem convolution would be wrong at the border.
- A 2 x 2 convolution padded at the end (`SAME_UPPER`) is a 3 x 3 convolution, padding on both
  sides, with a zero first row and column.
- The max pool of the stem is a `gpu_nn::net::Window` padded at the end; the recogniser's 3 x 2
  average pool is a mean window; a depthwise convolution at stride `(2, 1)` is the stride-1
  convolution then a 1 x 1 window at stride `(2, 1)` (a row pick).
- The neck's three parallel branches (`k x k`, `k x 1`, `1 x k` on one input, summed) are one `k x k`
  convolution (the converter folds them).
- A nearest-neighbour resize by 4 or 8 is two or three upsamples by 2; a sum of a map with a
  convolution's output is the convolution's residual epilogue; the pyramid's sums, the bottom-up
  sums and the branch stacks' skips all are.
- Each transposed convolution (2 x 2, stride 2) is a 1 x 1 convolution into four phases per pixel.
  The two together write `[(h / 4) * (w / 4)][16]`; `decode::unshuffle_map` puts the sixteen values
  of a cell at their pixels, so no pixel-shuffle kernel is needed.
- The recogniser's class head is padded to a multiple of four classes (cuBLASLt wants 16-byte rows);
  the pad logits are minus `1e30`, so their probability is zero.

New in `gpu_nn` for this crate: the `conv_window_f32` kernel and the `Window` step (a maximum, a mean
or a strided pick over a window, with end padding) and the hard-sigmoid conv epilogue.

## The FP16 path

`DeviceSession::with_precision` (and `det_with_precision`, `rec_with_precision`) takes a
`gpu_nn::net::fp16::Precision`, the way the YOLO and face builders do. Both precisions replay a captured CUDA
graph per shape and batch size (`exec/device/captured.rs`, `PrecisionSessions`; a shape lowered on its first call is
captured then), and `Precision::Fp32` answers the bytes the eager runner did: an FP32 recogniser reads its
probabilities by a pageable copy and its best classes on the card from the replayed graph. `Precision::Fp16` lowers the same program a second time into a
`gpu_nn` FP16 program (FP16 activations and weights, FP32 accumulation) and runs it as the FP16 graph
of `PrecisionSessions`, with a finite flag per image: an image whose flag trips is run again in FP32
(eagerly, on the shared arena). It needs a card of compute capability 8.0 or newer and the `convmma`
and `ocr16` kernel areas; otherwise the builder refuses, there is no fallback to another path.
`tiles` is the measured tensor-core tile table (the heuristic where it has none).

- FP16: every convolution (the input is the normalised map padded from 3 to 8 channels, because a
  tensor-core convolution wants channels in multiples of 8; the padded weights are zero), the max
  and mean windows, the squeeze-excite pool and gate product, GELU, the SiLU MLP, layer norm (FP32
  statistics), attention (FP32 softmax) and the transformer's linear layers (cuBLASLt,
  FP16 inputs, FP32 compute).
- FP32 island: the recogniser's class-head linear layer and its softmax (the 18,710-way probabilities
  decide the text; documented practice is to keep the logits and the softmax in FP32), and the
  program's output buffer. The `Linear` and global-pool steps run FP16 only when every reader of their
  result is FP16 (`gpu_nn::net::fp16::island_steps`).
- Weights are re-laid by the same `weights::build` (the padded input channels are zero in the
  recipe) and the FP16 program holds them as FP16 on the card.

Measured on real PP-OCRv6 weights (set of 120 public COCO photos and 120 rendered lines; the numbers
are in the lane report, not repeated here): the detector map differs from FP32 by at most 0.089 and
its DB boxes (the engine's thresholds) agree at IoU 0.95 for 98.2 percent of boxes; the recogniser's
text is identical on every rendered line and on 97.1 percent of crops of photographs, the rest being
near-tie reads of tiny non-text crops. Engine wiring (`frame_engine`'s OCR builder choosing the
precision) is not part of this crate and is not done yet.

## Tests

```bash
cd engine && cargo test -p ppocr_rs --locked
```

`tests/fixtures/` holds synthetic fixtures (random weights, never a real checkpoint) written by
`tests/fixtures/make_fixtures.py` from tiny graphs with the operators and constants of the real
exports (`tests/export/ppocr_tiny.py`) through the converter `export/weights/ppocr.py`: a detector
of 7 blocks (inputs of 64 x 96, 32 x 32 and 96 x 64) and a recogniser of 5 blocks and two layers
(widths 72, 75 and 48), each with ONNX Runtime's tensor at every stage. `goldens.rs` judges the
reference against ONNX Runtime, `lowering.rs` the lowered programs on the host runner against the
reference at every stage of every shape (and batch invariance, the memory plan, the steps),
`refusals.rs` every typed refusal, `buckets.rs` the bucket planning and the decoders,
`device_lowering.rs` the device lowering (every view at the host runner's word, every op naming a
kernel the launcher tables list) and `device_gpu.rs` the card (pending wave run: `--features kernels`,
`CUDAKIT_REQUIRE_GPU=1`). `fp16_lowering.rs` checks the FP16 lowering on the host (padding the input to eight
channels changes no value), `fp16_real_gpu.rs` judges FP16 against FP32 on the real converted models
(`OP_REAL_DET_DIR`, `OP_REAL_REC_DIR`: map difference, text identity) on a card, and the bench
`benches/fp16_device_time.rs` prints the replay time of the two graphs per stage (CUDA events, median of 30;
`benches/shape_cost.rs` prints what a new shape costs):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 OP_REAL_DET_DIR=.. OP_REAL_REC_DIR=.. \
  cargo test -p ppocr_rs --features kernels --release --test fp16_real_gpu -- --ignored --nocapture
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 OP_REAL_DET_DIR=.. OP_REAL_REC_DIR=.. \
  cargo bench -p ppocr_rs --features kernels --bench fp16_device_time
```

## Not built yet

The device session's GPU gate (rung 2 and 3: the detector's map within 1e-4 of ONNX Runtime and DB boxes
identical, the recogniser's text identical, COCO-Text F1; batch invariance and the sanitizer on the
card: the code is built, the runs are owed), the `conv_window_f32` kernel's build in the builder image,
the registry wiring (card P2.4; `frame_engine::models::ocr::OcrBuilder` reports the memory plan and
refuses to build until then), an arg-max step on the card (the recogniser's answer is read back as
probabilities, `decode::best_classes` takes the class and its probability; the shipped TensorRT build
returned only those two; the FP16 graphs do not have it either), the engine's choice of the FP16 path (`frame_engine`
builds the sessions at FP32), the plate reader's FP16 form (it lives in `vit_rs`). See `docs/design/v080_rust/01_lane_cards.md`, phase 4.

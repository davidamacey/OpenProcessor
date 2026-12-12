# Plan 17a: the op inventory of the face landmarker graphs (lane CQ2, commit 3)

Status: **a finding, not a plan of work.** Written 12 Dec 2026 by lane CQ2 (`v8-cq-engine`) as the first step of
plan 17's native `expressions` branch ([17_culling_and_photo_quality_plan.md](17_culling_and_photo_quality_plan.md)
section 3.2, "Forwards"). The rule there: every op of both `.tflite` graphs maps to an existing `gpu_nn` block, and an
op with no block stops the lane and becomes a card for the wave's kernel writer. **One op has no block: the transpose
of a token buffer in the blendshape model.** Lane CQ2 stops after this inventory; section 3 is the card.

## 1. What was read, and how

- The bundle `face_landmarker.task` (3,758,596 bytes, sha256
  `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`, the upstream object plan 17 section 3.2 names).
  Its members: `face_landmarks_detector.tflite` (sha256 `c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5`)
  and `face_blendshapes.tflite` (sha256 `4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082`).
- Each graph was parsed with LiteRT's generated schema reader, `ai_edge_litert.schema_py_generated` (object API
  `ModelT`, `SubGraphT`, `OperatorT`, `BuiltinOperator`; `ai-edge-litert` 2.4.1, `flatbuffers` 25.12.19, the main
  `.venv`), as CQ3's converter reads it. Each graph has one subgraph. `DEQUANTIZE` ops (float16 weights widened to
  FP32) are left out of the tables: the converter folds them into FP32 weights (plan 17 section 3.2, conversion step 3).
- MediaPipe's graph sources at the tag the coordinator fetched (`face_landmarks_detector_graph.cc`,
  `face_blendshapes_graph.cc`) for what runs around the two models.

## 2. The tables

### 2.1 FaceMesh V2 (`face_landmarks_detector.tflite`): every op has a block

Input `input_12` FLOAT32 `[1, 256, 256, 3]`; outputs `Identity` `[1, 1, 1, 1434]` (478 points of x, y, z),
`Identity_1` `[1, 1, 1, 1]` (the face-presence logit: `face_landmarks_detector_graph.cc` splits it as output 1 and
applies `TensorsToFloatsCalculator` with `SIGMOID`, then thresholds it), `Identity_2` `[1, 1]` (the tongue score,
not read by the landmarker graph; lane CQ3's converter cuts it, so `facemesh_v2` has the two outputs
`face_landmarks` and `presence`, the latter with `apply: sigmoid`).

| Op | Count | Shapes | `gpu_nn` block |
|---|---|---|---|
| `CONV_2D` 3 x 3, stride 2, `SAME`, 3 to 16 | 1 | 256 x 256 to 128 x 128 | `Step::First` (`FirstConv`, the uint8 planes read as `v / 255`, `centred: false`). See the note on `SAME` below |
| `CONV_2D` 1 x 1 | 63 | 128 x 128 down to 2 x 2, 8 to 128 channels | `Step::Conv` (`ConvKind::Dense`, `k: 1`) |
| `CONV_2D` 2 x 2, stride 2, `VALID` | 6 | 128 to 2 | `Step::Conv` (`k: 2`, `stride: 2`, `pad: 0`; SCRFD's average pool is the same shape) |
| `CONV_2D` 2 x 2, `VALID`, on the 2 x 2 map (the three heads) | 3 | to 1 x 1 x 1434, 1 x 1 x 1, 1 x 1 x 1 | `Step::Conv` (`k: 2`) or `Step::MapLinear`; the presence head takes `Activation::Sigmoid` |
| `DEPTHWISE_CONV_2D` 3 x 3, stride 1, `SAME`, multiplier 1 | 34 | every level | `Step::Conv` (`ConvKind::Depthwise`, `pad: 1`); the biases are all zero |
| `PRELU`, one slope per channel (`[1, 1, C]`) | 69 | every level | `Step::Prelu` (`gpu_nn::net::faces::Prelu`) |
| `ADD` (residual) | 34 | every level | the `residual` of the `Conv` that ends each block (`act(sum + bias) + residual`, `act` is `None` here; the `PRELU` after the add is its own step) |
| `MAX_POOL_2D` 2 x 2, stride 2, `VALID` | 6 | 128 to 2 | `Step::Window` (`WindowMode::Max`, window and stride `(2, 2)`) |
| `PAD` of the channels only (`[[0,0],[0,0],[0,0],[0,C]]`, C = 16, 32, 64) | 3 | after the pools at 64, 32, 16 | no step: the shortcut of the down block is the pooled map with zero channels after it, so the block's last 1 x 1 convolution is two `Conv` steps writing disjoint channel ranges of one buffer (the first `C` channels with the pooled view as `residual`, the next `C` without), the weights split at load |
| `LOGISTIC` | 1 | `[1, 1, 1, 1]` | none: it is the tongue head's (`Identity_2`), which CQ3 cuts; the presence head (`Identity_1`) takes `Activation::Sigmoid`, the sigmoid MediaPipe applies outside the model (CQ3's `presence.apply`) |
| `RESHAPE` | 1 | `[1, 1, 1, 1]` to `[1, 1]` | none (a view) |

**`SAME` at stride 2 (the first layer only).** TensorFlow's `SAME` pads `max((out - 1) * stride + k - in, 0)` =
1 pixel for 256 at stride 2, all of it at the bottom and the right (TensorFlow `tf.nn` padding docs). `FirstConv`
pads `pad` pixels on every side. The two agree with no new block in either of two ways, each exact: run the network
on the crop turned 180 degrees with every spatial kernel turned 180 degrees at load (every later layer is a symmetric
`SAME` 3 x 3 at stride 1, a 1 x 1, or a `VALID` 2 x 2 at stride 2 on an even map, so each map is the turned map and
the 1 x 1 heads are unchanged; the turn is free in the warp's inverse matrix), or run the first layer at stride 1,
`pad: 1`, and take every other pixel from the second one (`Step::Window`, 1 x 1 window, stride 2). The family lane
picks one and tests it against the f64 reference.

### 2.2 Blendshape V2 (`face_blendshapes.tflite`): one op has no block

Input `serving_default_input_points:0` FLOAT32 `[1, 146, 2]`; output `StatefulPartitionedCall:0` FLOAT32 `[52]`. An
MLP-Mixer: a two-step token embedding, four mixer blocks of 97 tokens (one learned token and 96) by 64 channels, a
head on the learned token. The 52 output names are **not** in the model's metadata (its metadata entries are only
`min_runtime_version` and `CONVERSION_METADATA`); they are `kBlendshapeNames` in `face_blendshapes_graph.cc`.

| Op | Count | Where | `gpu_nn` block |
|---|---|---|---|
| `MEAN`, `SUB`, `MUL`, `SUM`, `SQRT`, `MEAN`, `DIV` | 1 each (7) | the input: centre the 146 points and divide by their mean distance from the centre | the host, beside the 146-point subset it already takes (plan 17 section 3.2, "Between the two models (host)"); 292 floats |
| `RESHAPE`, `STRIDED_SLICE` (full range) | 1 + 1 | the input | none (views) |
| `MUL` by the constant 0.5 | 1 | the input | folded into the next weights at load (a power of two, so exact) |
| `TRANSPOSE` `[146, 2]` to `[2, 146]` | 1 | the input | the host, where the input is made |
| `CONV_2D` 1 x 1 | 2 | the token embedding: 146 to 96 over the points, then 2 to 64 over x and y | `Step::Conv` (`k: 1`) or `Step::Linear` |
| `TRANSPOSE` `[2, 96]` to `[96, 2]` | 1 | between the two embedding products | **no block** |
| `CONCATENATION` of a learned token `[1, 64]` before the 96 | 1 | after the embedding | `Step::SetRows` (the table written into token 0; the embedding writes from row 1) |
| `MEAN`, `SQUARED_DIFFERENCE`, `MEAN`, `ADD` eps, `RSQRT`, `MUL` gain, `MUL`, `NEG`, `MUL`, `ADD` | 8 layer norms | twice per block, over the 64 channels of each token | `Step::LayerNorm` (`gpu_nn::net::vit::LayerNorm`) with the gain, a zero bias and `eps` = 1.0132789611816406e-06 (the float16 constant in the graph) |
| `TRANSPOSE` `[97, 64]` to `[64, 97]` and back | 8 | around the token-mixing products of each block | **no block** |
| `CONV_2D` 1 x 1 with `RELU` | 8 | the first product of each MLP (97 to 384 over tokens, 64 to 256 over channels) | `Step::Conv` (`k: 1`, `Activation::Relu`) |
| `CONV_2D` 1 x 1 | 8 | the second product of each MLP | `Step::Conv` (`k: 1`) with the block's shortcut as `residual` |
| `ADD` (residual) | 8 | after each MLP | the `residual` of that `Conv` |
| `STRIDED_SLICE` | 2 | token 0 | a `View` (`row_off: 0`, one row) |
| `CONV_2D` 1 x 1, 64 to 52 | 1 | the head | `Step::Conv` (`k: 1`, `Activation::Sigmoid`) |
| `LOGISTIC` | 1 | the head | the head's `Activation::Sigmoid` |
| `RESHAPE`, `STRIDED_SLICE` | 1 + 1 | the output | none (views) |

**Why the transposes have no block.** A token-mixing product reads one channel of every token (97 values) and writes
one channel of every token. `gpu_nn`'s products (`Step::Linear`, `Step::Conv`, `Step::MapLinear`) all read the channels
of one token or one whole flattened map, and no `Step` moves a value from one token's channel to another token
(`Window` picks pixels, `Gather` reads a weight table, `MapLinear` with a block-diagonal weight would need 24,576 x
6,208 values, about 610 MB, per product). Nine of the ten transposes run on the device.

**Input scale.** CQ3's converter folds the model's `x / 255` into the first filter (`normalize.folded_into`,
`input_range` 0 to 255). The family lane checks what `FirstConv` does with the uint8 planes before it loads that
filter, so the scale is applied once.

## 3. Card for the wave's kernel writer: a transpose step in `gpu_nn`

- **What:** a `Step` (for example `Step::Transpose`) that writes `dst[i][c][t] = src[i][t][c]` for every image `i` of
  a token buffer of `rows` tokens by `c` channels: `dst` has `c` rows of `rows` channels. Shapes used: `[2, 96]` and
  `[97, 64]` both ways; the views are whole buffers.
- **No new device code is needed:** `gpu_nn::kernels::elementwise` already launches `nhwc_to_nchw` (`dst[n][c][h][w] =
  src[n][h][w][c]`): a token buffer is an NHWC map with `h * w = rows`, and its NCHW form is the transposed buffer.
- **Files** (all outside lane CQ2's permission): `gpu_nn/src/net/program.rs` (the `Step` variant and its
  validation), `gpu_nn/src/net/host.rs` (the host runner), the CUDA runner under `gpu_nn/src/net/cuda/` (`run_ops.rs`
  or beside the other element-wise steps), the FP16 program if the family runs at FP16 (`net/fp16.rs`, `run16.rs`).
- **Tests:** the host runner against a plain loop; the device runner byte-exact against the host on both shapes and a
  batch of 1, 2 and 16 (a transpose moves values, so equality is exact).
- **Then:** lane CQ2's commits 4 and 5 (the `facemesh_v2` and `blendshape_v2` families, the `expressions` branch)
  continue on a branch from the integration branch with the step merged and lane CQ3 merged. With them, in one
  change: both models in the faces install group (`scripts/lib/model_groups.sh`) and the compose `OP_MODEL_PRELOAD`
  default beside the architectures that serve them (no install names a model the engine refuses, so neither is
  added before then); the names from CQ3's manifests (`face_landmarks`, `presence`, `blendshapes`,
  `landmark_subset`, `normalize`; NHWC maps, OHWI and 1HWO filters; the 52 names read by name); the `ExpressionSpec`
  fields `landmarker`, `blendshapes` and `min_side_px` as plan 17 section 3.2 names them.
- **Owed row:** A-C1 is measured through an engine device test or not at all; the product wire gets no 478-point
  output for it (coordinator, 12 Dec 2026).

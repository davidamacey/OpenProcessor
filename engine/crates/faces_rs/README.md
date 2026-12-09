# faces_rs

The face family of the native engine (plan section 4.1, card P4.2): the SCRFD 10G detector
(`scrfd_10g_bnkps` of insightface) and the ArcFace IResNet-50 recogniser (`w600k_r50`). A converted
model's architecture, its weights, the memory plan of a forward pass, execution on `gpu_nn` and an FP32
host reference of each network.

What stays in the frame engine: the SCRFD anchors and box decode, the non-maximum suppression, the
five-point alignment and the embedding's L2 normalisation. This crate answers the raw heads of the
shipped graph and the raw embedding.

| Module | What it does |
|---|---|
| `manifest` | the part of `model.json` this crate reads (architecture `scrfd` or `iresnet`, the family's `spec`, the tensor table, verification) |
| `weights` | safetensors mapped and checked against the manifest (names, shapes, dtype, SHA-256) into a `Checkpoint` |
| `recipe` | how each weight of a lowered program is made from the checkpoint (a convolution's taps in the kernels' layout, a pooled shortcut as one 2 x 2 convolution, the classifier's rows in NHWC order) |
| `scrfd` | `ScrfdSpec`, the tensor table, `lower` (the program), `Heads` (the answer) and `reference` (the FP32 forward) |
| `arcface` | `ArcfaceSpec`, the tensor table, `lower`, and `reference` |
| `plan` | the arena of a batch from the buffers' liveness (`gpu_runtime::planner`) |
| `exec` | `HostSession` (the program on the host runner of `gpu_nn`, with the plan's arena offsets) and `DeviceSession` |

The crate names no driver and no kernel. `gpu_nn` owns the kernels, their launchers and the host runner;
this crate owns what is specific to the two networks.

## What the lowering does with the graph

The converters (`export/weights/{scrfd,arcface}.py`) read the shipped ONNX graphs by walking their nodes and
fold what is exact: the learned scale of each SCRFD box branch into its convolution, the pixel
normalisation `(v - 127.5) / std` into the first convolution (the first layer reads `(v - 127.5) / 255`,
so zero padding keeps meaning mid-grey), and ArcFace's two classifier batch norms into the fully connected
layer. The lowering then uses only shared steps, plus two small ones:

| Source op | In the program |
|---|---|
| SCRFD stem `MaxPool 2x2/2` | the max-blur step with a one-tap kernel |
| `AveragePool 2x2/2` then 1 x 1 convolution (shortcut) | one 2 x 2 convolution at stride 2, taps are the weight over four |
| `Add` then `ReLU` of a basic block | the convolution's residual with the epilogue `ReluAfterResidual` |
| neck `Resize` (nearest, x2) and `Add` | the upsample step and a convolution's residual |
| head `Sigmoid` | the class convolution's epilogue |
| ArcFace block `BatchNorm` before a padded convolution | a 1 x 1 depthwise convolution (scale and shift) |
| ArcFace `PRelu` | `Prelu` (in place, `conv_prelu_f32`) |
| ArcFace flatten and `Gemm` | `MapLinear`: one cuBLASLt product per image over the whole last map |

The three SCRFD levels write one output buffer, `[sum of cells][anchors * 15]` (scores, box distances,
keypoints per cell), which `scrfd::Heads::split` turns into the nine tensors of the shipped graph.

## Tests

`tests/fixtures/make_fixtures.py` writes `tiny_scrfd/` and `tiny_arcface/` (random weights; the node
structure of the published exports) and ONNX Runtime's tensors on the source graphs; the Rust tests compare
the FP32 reference and the lowered program with them at every stage (detector scores `1e-4`, box and
keypoint distances `1e-3` px, embedding cosine `0.99999`, plan section 9.3), and refuse a damaged file, a
missing or an extra tensor, another family and a size the strides do not divide. The device tests
(`tests/device_gpu.rs`) need the kernel areas built (`--features kernels`) and are a wave row.

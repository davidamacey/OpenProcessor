# vit_rs

The vision-transformer family of the native engine (plan section 4.1, card P3.1): the PE-Core image
encoder at two shape buckets, 336 (the frame encoder) and 224 (the crop encoder), from one weight
file. The architecture of a converted model, its weights, the memory plan of a forward pass, execution
on `gpu_nn` and an FP32 host reference of every block. Card P3.2 adds the plate reader
(`cct-s-v2-global-model` of `fast-plate-ocr`), under `cct` (below).

| Module | What it does |
|---|---|
| `manifest` | the part of `model.json` this crate reads (architecture `pe`, the family's `spec`, the tensor table, verification) |
| `arch::spec` | `PeSpec` from the manifest's `spec` (every attribute of the live `VisionTransformer`); `Bucket` (height, width, grid, tokens: a bucket is `(height, width)`, a square one is a number in the manifest, a rectangle `[height, width]`); anything the crate does not build (no class token, another pooling head, layer scale) is a `SpecError` |
| `arch::tensors` | the checkpoint tensors the architecture needs (names, shapes), checked against the manifest |
| `arch::graph` | `lower(spec, (height, width), stop)`: the flat `gpu_nn::net::Program` of a pass at a bucket, and the plan of its weights |
| `weights` | safetensors mapped and checked against the manifest (names, shapes, dtype, SHA-256) into a `Checkpoint`; `build` makes a bucket's weights from it (`layout`, `tables`) |
| `plan` | the arena of a batch from the buffers' liveness (`gpu_runtime::planner`) |
| `exec` | `HostSession`: the program on the host runner of `gpu_nn`, with the plan's arena offsets |
| `reference` | the FP32 forward of every block and of the model as PyTorch states it (interleaved rotary pairs, the checkpoint's layouts), the oracle of the tests |
| `cct` | the plate reader: `spec`, `tensors`, `graph` (lowering), `weights`, `reference`, `decode` (arg-max and text), `exec` (`HostSession`, `DeviceSession`) |
| `arch::builder` | the accumulator of a lowering (buffers, weights, steps), shared by both families |
| `mobileclip` | the MobileCLIP2-S2 image tower (card P4.4): `MciSpec`, the tensor table, the FP32 reference forward of the converted, folded tower and its lowering (`graph`) |
| `text` | the CLIP-style text towers of MobileCLIP2-S2 and PE-Core (card P4.4): `TextSpec`, the tensor table, the FP32 reference forward from token ids and its lowering (`graph`) |
| `clip` | what the two lowered towers share: the weight recipes, `HostSession` and `DeviceSession` |

The crate names no driver and no kernel. `gpu_nn` owns the kernels (areas `attn`, `norm`, `gelu`),
their launchers and the host runner; this crate owns what is specific to the family.

## One weight copy, two buckets

`PE-Core-L14-336.pt` is the only checkpoint: the crop encoder is "the same weights built at a 224
input" (`export/pe_image_constants.py`). The file keeps PyTorch's tensors and layouts. What a bucket
changes is made at load, by PyTorch's own rules (`core/vision_encoder/pe.py`
`_sample_abs_posemb`, `rope.py` `Rope2D.update_grid`): the position embedding of the patches resampled
bilinearly to the bucket's grid (`F.interpolate`, `align_corners=False`), and the rotary tables of
the grid (positions `1..=grid` along each axis, the class token's angles zero). A bucket is a
`(height, width)` in pixels, both whole numbers of patches: the position embedding is resampled to
`(grid_h, grid_w)` (each axis by its own ratio), the rotary tables give each patch its column index along
the first half of a head's channels and its row index along the second, row-major as `Rope2D.update_grid`
builds them, and the program's input is the planar `uint8` `[3][height][width]`. Three weights of the program
differ in size between the buckets (the position table and the two rotary tables); the lowering is otherwise
the same steps over `grid_h * grid_w + 1` tokens. The attention kernels take any token count, so a rectangle
needs no kernel change. The TensorRT build (`export/trt/sources/pe.py`) still refuses a non-square shape.

## The shipped channel permutation

The stock graph rotates interleaved channel pairs; the shipped build permutes the query and key
channels of every head so the pairs become two contiguous halves (even channels, then odd:
`export/pe_rope_layout.py`, issue #227 in the card's words), which changes no query-key dot product,
and rotates as `x * cos + concat(-x[half:], x[:half]) * sin`. Here the permutation is applied at load
to the query and key rows of `in_proj_weight` and `in_proj_bias` and to the tables
(`weights::layout::permute_qk`, `tables::rope_tables_half_split`); the rotary step is the `attn_rope`
kernel. The reference keeps PyTorch's interleaved form, so a test of the lowering against the
reference is a test of the permutation.

## The program

Per bucket, `lower` emits: the patch embedding (`First`: the 14x14 stride-14 convolution of the `uint8`
planes, with `(x / 255 - 0.5) / 0.5` folded into the weights, doubled, and the bias `-sum(w)`; exact
because the convolution has no padding), `SetRows` (class token plus the first position row) and
`AddRows` (the bucket's position table), `LayerNorm` (`ln_pre`); per block `LayerNorm`, `Linear` (the
fused `qkv`), `Rope` in place on the query and key channels, `Sdpa`, `Linear` with the residual stream
as its residual, `LayerNorm`, `Linear`, `Gelu` (exact erf), `Linear` with the residual; the head
`LayerNorm`, the attention-pooling head (the learned query is the constant `probe * Wq^T + bq`, made
at load; one `Sdpa` of one query over the tokens; out projection, residual MLP), `Linear` (`proj`, no
bias) and `L2Norm`. GELU is a step of its own because cuBLASLt's GELU epilogue is the tanh
approximation (cudakit 0.3.0 `Epilogue::Gelu`), not PE's exact erf.

## The plate reader

A compact convolutional transformer over one 64 x 128 RGB crop, ten character slots, 37 classes
(`export/weights/plate_reader.py` converts the released ONNX graph; the manifest's class names are the
alphabet, a class is its character). One image's pass lowers to the existing steps plus one: a stem of `First`
and three `Conv` 3x3 with SiLU and the new `MaxBlur` (a 2x2 max pool and a 3x3 stride-2 blur, both padded at the end:
`conv_maxblur_f32`); the patch embedding as one `Conv` 2x2 stride 2 (the converter folds the source's one-hot unfolding
and dense layer) and `AddRows`; five pre-norm blocks; a token reducer (ten learned queries attend over the 512 tokens:
`SetRows`, `Linear`, `Sdpa` with 10 queries over 512 keys); three blocks over the ten tokens; a 1x1 `Conv` head to the logits.
A block is `DyT`, a fused qkv `Linear`, `Sdpa` (heads of 56, or 28 in the reducer), `Linear` with the stream as its residual, `DyT`,
two 1x1 `Conv` with SiLU, the second with the stream as its residual (the convolution epilogue is `act(sum + bias) + residual`,
and cuBLASLt has no SiLU epilogue).

The heads are padded with zero channels to the widths the tensor-core attention takes (`cct::spec::attention_head_dim`: 56 to
64, 28 to 32): the fused projections have `heads x 64` (blocks) or `heads x 32` (reducer) channels per part, their
weights carry zero rows (`CctWeight::HeadRows`, the bias and the reducer's `ReducerQueries` likewise), the output
projection reads the padded context through zero columns (`CctWeight::HeadCols`), and the softmax scale stays the real
head's (`56^-0.5`). A zero channel adds an exact `0.0` to every query-key dot product and carries a zero value, so on the host runner
the padded program has the bits of the unpadded one (`cct::graph` unit test), and at FP16 every attention lowers to
`vit16_attn_h64_f16` or `vit16_attn_h32_f16` (`tests/cct_fp16_lowering.rs`). On a card the products' K is 112 to 128 for the
output projection, so cuBLASLt may pick another algorithm: device bits are held to the rung-4 bars, not to the old bytes.

Dynamic tanh, `gamma * tanh(alpha * x) + beta`, is two depthwise 1x1 `Conv` steps through the same epilogue
(`tanh(z) = 2 sigmoid(2z) - 1`: `sigmoid(2 alpha x)` then `2 gamma s + (beta - gamma)`), the weights made at load
(`cct::graph::CctWeight`); the reference computes the true `tanh`, so a lowering test against it proves the identity.
`decode::read` takes the first maximum of each slot's logits (as `numpy.argmax`) and its probability, and
`Read::text` spells the classes read with the pad character dropped wherever it stands, as the frame engine
does (`branches/ocr/slots.rs`).

## Tests

```bash
cd engine && cargo test -p vit_rs --locked
```

`tests/fixtures/` holds synthetic fixtures (random weights, never a real checkpoint) written by
`tests/fixtures/make_fixtures.py` from `perception_models`' own `VisionTransformer` (the commit the
export image pins) through the converter `export/weights/pe.py`: a tiny tower (width 128, two blocks
of two heads of 64, patch 4, trained at 32 px, buckets 32 and 24) with PyTorch's output at every
stage for two images per bucket, the tables of each bucket and single-op cases. `torch_goldens.rs`
judges the reference and the tables against PyTorch (and the shipped permutation), `lowering.rs` the
lowered program on the host runner against the reference at every stage of both buckets, batch
invariance (an image alone or in a batch gives the same bits) and the memory plan, `refusals.rs`
every typed refusal. `tests/fixtures/make_rect_fixtures.py` adds `tiny_pe/golden_rect.safetensors`: PyTorch's tables
and every stage at 24 x 32 and 32 x 24 pixels (a 6 x 8 and an 8 x 6 patch grid) and the embedding at 192 x 256 (a
48 x 64 grid, 3073 tokens), from the committed weights; `rect_buckets.rs` judges the tables, the reference, the
lowered host program, the manifest forms of a bucket and the planning of the 128 x 384 and 256 x 128 buckets
against them, and `square_guard.rs` holds the square buckets' lowering to the bytes recorded before shapes became
`(height, width)`.

The plate reader's fixtures (`tests/fixtures/tiny_cct`, written by `make_cct_fixtures.py` through the converter from a
tiny synthetic graph with the Keras export's node names: 16 x 32 input, tokens of 24 channels in heads of 12, a reducer of
4 heads of 6, random weights) hold ONNX Runtime's output at every stage on six synthetic crops and single-layer cases.
`cct_goldens.rs` judges the reference against them (and the max-blur pool, dynamic tanh and a SiLU convolution
at even and odd sizes), `cct_lowering.rs` the lowered program on the host runner (every stage, the decoded
classes and text identical to the source graph's, batch invariance, the steps and the memory plan), `cct_fp16_lowering.rs` the FP16 lowering of a
reader of the product's shape (every attention on a `vit16` kernel), `cct_refusals.rs` every typed refusal.

## Precision

Every session type has a `Precision` parameter, chosen the way the detector and face crates choose theirs:
`exec::DeviceSession::with_precision(runtime, owner, model, max_batch, (Precision, Math))` (PE, both buckets),
`clip::DeviceSession::image_with_precision(runtime, owner, model, (max_batch, Precision))` (the MobileCLIP image tower),
`cct::exec::DeviceSession::with_precision(runtime, owner, model, (max_batch, Precision))` (the plate reader). `new` and
`image` are the FP32 forms. The PE, the plate reader and the MobileCLIP image tower replay a captured CUDA graph per bucket and batch size at either
precision (`exec/device/captured.rs`, `gpu_nn::net::cuda::PrecisionSessions`), and an FP32 replay answers the bytes of the
eager runner it replaced, which the parity rows judge (`Math::Tf32` still picks TF32 products for PE; FP16 takes none: the head island keeps exact FP32 products). The text towers still launch eagerly (`EagerSet`;
a token program has no captured form and no FP16 session). The MobileCLIP image tower's products are FP32 (no engine
setting names TF32 for it).

`Precision::Fp16` builds, per program, a `gpu_nn::net::cuda::PrecisionSessions` in one arena shared by the buckets
(`exec/device/captured.rs`), so the guard is the one the detectors have and this crate adds none:

- activations are FP16 and the weights FP16 where a tensor-core kernel reads them; every product is cuBLASLt with FP16
  operands and FP32 accumulation (cudakit `Operands::F16`, split-K kept in the compute type); layer norm and the
  attention softmax take FP32 statistics, the rotary tables stay FP32, and the final projection and L2 normalisation
  run in FP32 behind a cast of the residual stream (`gpu_nn::net::fp16::island_steps`);
- attention of heads of 64 and 32 channels runs on tensor cores (`vit16` area, FlashAttention-2's forward pass on
  `mma.m16n8k16`: FP32 scores and accumulators, an online softmax, probabilities rounded to FP16 for `P V`); the other
  heads (the pooling head's 128) use the scalar `attn_sdpa_f16`, which is FP32 arithmetic on FP16 storage; the plate reader's heads of 56 and
  28 are zero-padded to 64 and 32 and run on the tensor-core kernels (section "The plate reader");
- the casts to FP32 flag a value that is not finite and the casts to FP16 one that does not fit, per image; a batch with
  such an image is refused naming it (`PrecisionError::NonFinite`, `fp16_non_finite`) and no image is rerun at another
  precision: one precision per loaded model. `Outcome::precision` names the precision the rows were computed in
  (`run_at`, `run_image_at`, `run_from_device_at`); the engine counts the refusal in `op_frame_engine_model_fp16_non_finite`.
  `run` returns the rows only.

A card below compute capability 8.0 refuses an FP16 session with a typed error, as the detectors do. Wiring the setting into
`frame_engine` (a precision beside `OP_FRAME_ENGINE_PE_PRECISION`) is the engine's, after its own precision settings land.
The tiny plate reader's convolutions read 4 channels and have no tensor-core form (`Fp16Error::ConvInput`); the real reader's
read 48 to 112.

Measured by `benches/fp16_speed.rs` on real PE-Core-L14-336 weights (an RTX 3080 Ti, release build; `cargo bench -p vit_rs --features kernels --bench fp16_speed` prints the
table, GPU events around the whole `run`: upload, launches, read back; median of 31 runs, milliseconds per image):

| Bucket, batch | FP32 | TF32 products | FP16, scalar attention | FP16, tensor-core attention |
|---|---|---|---|---|
| 336, 1 / 8 / 32 | 43.8 / 42.4 / 43.2 | 36.1 / 34.5 / 34.4 | 29.7 / 27.3 / 28.7 | 11.3 / 9.85 / 9.85 |
| 224, 1 / 8 / 32 | 18.3 / 17.8 / 17.7 | 15.4 / 14.8 / 14.7 | 10.9 / 10.4 / 10.1 | 6.19 / 5.85 / 5.84 |

(The scalar-attention row was timed in an earlier run of the same binary before the `vit16` kernels existed; its FP32 rows of
that run, 43.6 / 42.4 / 43.5 and 39.0 / 18.3 / 18.2, agree with this table's.) Accuracy against the FP32 session, 16 public
photos per bucket: cosine of every image at least 0.99998 (bucket 336) and 0.99992 (bucket 224); an image alone has the bits it has in a
batch; no image overflowed. The plate reader on 600 real plate crops reads the same ten slots as FP32 on 598 of them (99.67%; each of the
two that differ differs in one slot). MobileCLIP is checked on the tiny synthetic tower only until a converted real tower is on the card.

## Not built yet

The plate reader's `cct::exec::DeviceSession` (shared `exec::CapturedSet` with the PE session) is written but has not run on a
card; its device tests and the kernels it needs (`conv_maxblur_f32`, `attn_sdpa_*` at the padded heads of 64 and 32, `vit16_attn_h*_f16` at FP16) are pending wave run;
the engine wiring is `frame_engine::models::plate_reader` (refuses until the registry wiring, card P2.4).

`exec::DeviceSession` runs both buckets in one arena, weights through the `WeightStore`, the products on
cuBLASLt one per image, multiplied in FP32 (the exact forward rung 3 judges) or on TF32 tensor cores
(`OP_FRAME_ENGINE_PE_PRECISION`, `auto` by default: TF32 on compute capability 8.0 and newer); its device
tests are `tests/device_gpu.rs` (needs the `attn`, `gelu`, `norm` and `conv` areas built). Not built yet:
the comparison of the sibling sam3rs PE blocks with PE-Core (L0-11, owed to wave 1). See
`docs/design/v080_rust/01_lane_cards.md`, phase 3.

## The CLIP family (card P4.4, CPU tiers)

`export/weights/mobileclip.py` and `pe_text.py` convert the MobileCLIP2-S2 image tower and the two text
towers (architectures `mobileclip` and `clip_text` in `model.json`). The image tower is converted *folded*:
the structural reparameterisation is the library's own `reparameterize()` (as `export/utils.py` calls it), and
the batch norms and layer scales are folded into neighbouring convolutions and products, so what the engine
reads is a plain network of convolutions (dense, depthwise, depthwise with doubled channels), linear layers,
exact GELU, squeeze-excite gates and attention (head width 32 over the 8x8 map's 64 pixels). Both text towers
share one canonical tensor set (PE's names): token embedding, learned positions, pre-norm blocks, final norm,
the row of the largest id (end of text), a bias-free projection; MobileCLIP's is non-causal at a fixed 77
tokens, PE's causal and variable up to 32. The tokenizer stays in Python; the tower takes ids.

`tests/clip_goldens.rs` judges the reference against PyTorch at every stage on `tests/fixtures/tiny_mci`,
`tiny_mc_text` and `tiny_pe_text` (`make_clip_fixtures.py`: the real source classes at a small size, random
weights; goldens are the *unfolded* source model, so agreement proves the folds exact). `clip_refusals.rs` holds
the typed refusals.

## The CLIP family lowered (card P4.4)

`mobileclip::graph::lower` and `text::graph::lower` turn the towers into `gpu_nn::net::Program`s (the same flat steps over
the same buffers as PE's), and `clip` holds what they share: `Lowered` (the program and the recipe of each weight:
`Recipe::{Plain, DenseTaps, DepthwiseTaps, Transposed, Head, Zeros}` re-lay the checkpoint's tensors), `clip::build`,
`clip::HostSession` (the host runner on the memory plan's offsets) and `clip::DeviceSession` (the device runner, weights
through the `WeightStore`, one arena for every batch size; `ImageFiles` and `TextFiles` load a folder).

- **Image tower.** `First` (3x3 stride 2 from the `uint8` planes), the depthwise convolutions (`ConvKind::Depthwise`, with the
  channel multiplier where a stage doubles its width: output `o` reads input `o / m`), 1x1 convolutions as `Linear`, `Gelu`, the
  squeeze-excite gate (`GlobalPool`, two 1x1 `Conv` steps carrying the ReLU and the sigmoid, `ChannelScale`), the attention
  stage (`Linear`, `Sdpa` of heads of 32, `Linear` with the stream as residual) and the head (`GlobalPool`, `Linear` of the
  transposed projection, `L2Norm`). A depthwise convolution cannot write the buffer it reads, so a stage swaps two stream
  buffers. `Stop::{Stage(name), Pooled, Embedding}` ends the program at a stage the reference reports.
- **Text towers.** The program's input is token ids (`ProgramInput::Tokens { len, vocab }`, `i32`): `Gather`, `AddRows` (the
  first `len` rows of the position table), pre-norm blocks with `Sdpa` (`causal` for PE's tower), `LayerNorm`, `PoolEot` (the
  row at the first largest id), `Linear` of the transposed projection, `L2Norm`. A fixed-length tower (MobileCLIP's) is lowered
  for its full context, the variable one for any length up to it; the tokenizer stays in Python.
- **Refusals.** An id outside the vocabulary is refused before anything runs (`HostError::Operands` on the host,
  `Bound::upload_ids` on the card, naming the id and its position); the kernel itself only guards memory (zeros).

`tests/clip_lowering.rs` holds the lowered towers to the reference at every stage of the fixtures (host runner, batch
invariance, the memory plan, refusals), `clip_device_lowering.rs` the device lowering (every view at the host runner's offset,
every op naming a kernel the launcher tables list), `clip_device_gpu.rs` the card (pending wave run: `--features kernels`,
`CUDAKIT_REQUIRE_GPU=1`, the `clip` area and the others built in the builder image).

**Not built yet:** the registry wiring (card P2.4; `frame_engine::models::clip::ClipBuilder` reports the memory plan and
refuses to build until then), the tensor `ModelInfer` front of the card, the GPU gate (cosine bars, top-50 identical, P-clip,
speed), the FP16 path.

# yolors

The YOLO family of the native engine (plan section 4.1, card P2.2): the architecture of a converted
model, its weights, the memory plan of a forward pass, execution on `gpu_nn`, and an FP32 host
reference of every block. YOLO26 **detect** is built; every other task is refused with a typed error.

| Module | What it does |
|---|---|
| `manifest` | the part of `model.json` this crate reads (architecture, scale, **task**, input shape, class names, tensor table, verification) |
| `arch::live`, `arch::spec` | `Spec` from the manifest's `spec` (the live graph the P2.1 converter read); the family's built-in template (`templates/yolo26.json`, the Ultralytics yaml, resolved the way `parse_model` does) only checks it, and a difference is `SpecError::Disagrees`; `Task` is an enum; an unknown module, family, scale or task is a `SpecError` |
| `arch::graph`, `arch::blocks` | lowering to a `gpu_nn::net::Program`: one launch per convolution, pool, upsample or attention; residuals fused into the convolution, concatenations and splits as channel views |
| `heads` | `detect_e2e` (the one-to-one head, decode to `[rows, 6]`); `check_task` refuses the tasks without a head |
| `weights` | safetensors mapped and checked against the manifest (names, shapes, dtype, SHA-256), `OIHW` to `OHWI`, input channels padded to a multiple of 8 |
| `plan` | the arena of a batch from the buffers' liveness (`gpu_runtime::planner`) |
| `exec` | `HostSession`: the program on the host runner of `gpu_nn`, with the plan's arena offsets; `DeviceSession`: the same program on a card through `gpu_nn::net::cuda`, weights through the `WeightStore`, one arena allocation per session |
| `reference` | the FP32 NCHW forward of every block and of the whole model, the oracle of the tests |
| `src/bin/yolors.rs` | `info`, `run`, `parity` (host); `bench` and `tune` refuse until the device legs are measured |

The crate names no driver and no kernel. `gpu_nn` owns the kernels, their launchers and the host
runner; this crate owns what is specific to the family.

## What a manifest must say

`model.json` is `contracts/json/model_manifest_v1.json` **plus a `task` key** (`detect`, `segment`,
`pose`, `classify`, `obb`; no default). Tensors are the Ultralytics state-dict keys of the *fused*
model: batch norm folded into the convolution (`model.2.cv1.conv.weight`, `.conv.bias`), a plain
`nn.Conv2d` keeping `.weight` and `.bias`, and the end-to-end head's `one2one_cv2` / `one2one_cv3`
branches (`Detect.fuse` with `end2end` set drops the one-to-many branch and keeps these names).
`make_fixtures.py` writes exactly that for a tiny model.

## Tests

```bash
cd engine && cargo test -p yolors --locked
```

`tests/fixtures/` holds synthetic fixtures (random weights, never a real checkpoint) written by
`tests/fixtures/make_fixtures.py` from Ultralytics' own modules (8.4.220): a tiny YOLO26 model with
PyTorch's output at every layer, one case per block, and decode goldens with deliberate ties.
`tests/decode_goldens.rs` is rung 1 (decode bit-identical to `Detect.postprocess`),
`src/arch/tests.rs` judges every block (reference against PyTorch, lowering against reference),
`tests/model_fixture.rs` the whole model, `tests/spec_refusals.rs` and `tests/manifest_spec.rs` every typed refusal,
`tests/device_lowering.rs` the device runner's view offsets against the host runner's (any machine) and
`tests/device_gpu.rs` the device session against the host one (pending wave run: `--features kernels`,
`CUDAKIT_REQUIRE_GPU=1`).

## Not built yet

The device executor's GPU gate (rungs 2 and 3, batch invariance on the card, sanitizer: the code is
built, the runs are owed), the FP16 path and CUDA graphs, `tune.rs`, the pinned output ring, the DFL head (YOLO11), the other
tasks. See `docs/design/v080_rust/01_lane_cards.md`, phase 2.

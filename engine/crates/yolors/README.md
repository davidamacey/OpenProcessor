# yolors

The YOLO family of the native engine (plan section 4.1, card P2.2): the architecture of a converted
model, its weights, the memory plan of a forward pass, execution on `gpu_nn`, and an FP32 host
reference of every block. Built: YOLO26 **detect**, **classify** and **obb** (oriented boxes) of both families
(YOLO26 and YOLO11); segment, pose and YOLO11 detect are refused with a typed error. The older detectors: **YOLOv8** (`C2f`),
**YOLOv5u** (Ultralytics' anchor-free YOLOv5, `C3` and a 6 x 6 stem) and the **original YOLOv5** (the `ultralytics/yolov5` repository's
anchor-based head with objectness, from its `.pt` through `export/weights/yolov5_pt.py`). Each of the three also has its **P6** form: a
fourth level at stride 64 (`yolov8-p6.yaml`, `yolov5-p6.yaml` of Ultralytics, `yolov5s6.yaml` of the original repository; the YOLOv8 one has the `C2` block in its neck),
families `yolov8-p6`, `yolov5u-p6` and `yolov5-p6`; only the detection head takes four levels.

| Module | What it does |
|---|---|
| `manifest` | the part of `model.json` this crate reads (architecture, scale, **task**, input shape, class names, tensor table, verification) |
| `arch::live`, `arch::spec` | `Spec` from the manifest's `spec` (the live graph the P2.1 converter read); the built-in template of the family and task (`templates/{yolo26,yolo11,yolov8,yolov5u,yolov5,cls}.json`: the Ultralytics yaml rows plus the task's head row, resolved the way `parse_model` does) only checks it, and a difference is `SpecError::Disagrees`; `Task` is an enum; an unknown module, family, scale or task is a `SpecError` |
| `arch::graph`, `arch::blocks` | lowering to a `gpu_nn::net::Program`: one launch per convolution, pool, upsample or attention; residuals fused into the convolution, concatenations and splits as channel views |
| `arch::pad` | a hidden map of a head whose width is not a multiple of 8 (the 85-channel trunk of a 17-keypoint pose model, the class tower of a detector with 65 to 100 classes) widened with zero channels, so the tensor-core convolution, which copies whole 16-byte rows, can read it; the checkpoint's tensors keep their shapes |
| `heads` | `detect_anchors` (the original YOLOv5 head: a plain 1x1 convolution per level with the sigmoid fused, the `anchor_decode_f32` step with the anchors as a tensor of the checkpoint, then the greedy NMS; up to four levels); every one-to-many NMS head (anchor, DFL, segment, pose) takes the manifest's `postprocess` `nms` recipe class-wise (`agnostic: false`, the class shifted by `class / classes` as `NMSModel` does, extras following the kept box) or class-agnostic; `detect_e2e` (the one-to-one head, decode to `[rows, 6]`); `detect_dfl` (YOLO11's one-to-many head: DFL, box decode and the greedy NMS of `NMSModel`, K10, rows `[x1, y1, x2, y2, score, class]` zero padded to 300; segment and pose serve the same way for YOLO11); `classify` (1x1 `Conv` to 1280, mean, `Linear` padded to a multiple of four classes, softmax); `obb` (`cv2`/`cv3`/`cv4` branches, DFL for YOLO11, `dist2rbox`, then the one-to-one top-k of YOLO26's `OBB26` or the rotated Fast-NMS of YOLO11's `OBB`, rows `[x, y, w, h, score, class, angle]`); `check_task` refuses the tasks without a head |
| `weights` | safetensors mapped and checked against the manifest (names, shapes, dtype, SHA-256), `OIHW` to `OHWI`, input channels padded to a multiple of 8; `weights::fp16` makes the dense convolution weights FP16 at load and refuses one FP16 cannot hold |
| `plan` | the arena of a batch from the buffers' liveness (`gpu_runtime::planner`), per precision (`Precision::Fp16` halves the buffers whose steps all have FP16 kernels); `plan::tune`: the tile of each dense convolution layer, keyed by the layer shape of one image (never a batch size), a heuristic from yolo.cu's rule and a measured table that overrides it |
| `exec` | `HostSession`: the program on the host runner of `gpu_nn`, with the plan's arena offsets (`run_at(Precision::Fp16, ..)` runs the FP16 emulations of the kernels; an activation that is not finite refuses the batch with `fp16_non_finite` (`HostError::Fp16Overflow`), never a second run at another precision), answering [`Answer`] per image (detections, oriented detections or class probabilities by the model's task); `DeviceSession`: the same program on a card through `gpu_nn::net::cuda`, weights through the `WeightStore`, one arena allocation per session, one CUDA graph per batch size captured at load and replayed by `run(b)` |
| `reference` | the FP32 NCHW forward of every block and of the whole model, the oracle of the tests |
| `src/bin/yolors.rs` | `info [--precision fp16]`, `run`, `parity`, `tune` (host); `bench` refuses until the device legs are measured |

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
`tests/task_heads.rs` the oriented-box and classification models of both families (tiny fixtures `tiny_obb26`, `tiny_obb11`, `tiny_cls26`, `tiny_cls11`, written by `make_task_fixtures.py` through the converter): spec, reference against `PyTorch`, top-k order and keep sets through the host runner, batch invariance, planted angle form and tensor, device lowering;
`tests/legacy_detect.rs` the YOLOv8 and YOLOv5u models (`tiny_detect8`, `tiny_detect5u`) and `tests/p6_detect.rs` their P6 forms (`tiny_detect8_p6`, `tiny_detect5u_p6`, `tiny_detect_v5_p6`: a 1 x 1 map at stride 64), `tests/original_yolov5.rs` the original YOLOv5 ones (`tiny_detect_v5`, and `_focus`, the v5.0 graph with its `Focus` stem, `SPP` and repeats 3/9/9, family `yolov5-v5`; `make_yolov5_fixture.py`): spec, reference against PyTorch, keep set through the host runner, batch invariance, planted defects; `tests/real_model_host.rs` runs a real converted model on the host runner for the parity gate;
`tests/device_lowering.rs` the device runner's view offsets against the host runner's (any machine) and
`tests/device_gpu.rs` the device session against the host one (pending wave run: `--features kernels`,
`CUDAKIT_REQUIRE_GPU=1`).

## Segment and pose (YOLO26)

`heads/segment.rs` and `heads/pose.rs` lower YOLO26's one-to-one heads: the detection branches, a coefficient
or keypoint branch, the prototype head (`heads/proto.rs`: `Proto26`, the 2x transposed convolution is the
`ConvT2` step), then `RowsExtra` appends each selected anchor's coefficients or decoded keypoints to the rows
and `Masks` is `process_mask(upsample=True)`. The answer of a segmentation model is one buffer per image,
300 rows of `[x1, y1, x2, y2, score, class, coefficients..]` followed by the row's packed 0/1 mask at the
network input's size ([`Segmentations`](src/detections.rs)); a pose answer is rows with keypoints.
`tests/segpose_heads.rs` holds the reference, the host runner and the device lowering against Ultralytics'
goldens (`tests/fixtures/make_task_fixtures.py`, masks from `scripts/native_parity/oracle_yolo_task.py`).

## Not built yet

The device executor's GPU gate (rungs 2 and 3, batch invariance on the card, sanitizer: the code is
built, the runs are owed; the same for the classification and oriented-box models in `tests/device_gpu.rs`), the FP16 lowering of the device runner (the `convmma` kernels of `gpu_nn` exist, source-only, with their host emulations; the program steps, buffers and FP16 variants of the depthwise, pool, upsample, first-layer and decode kernels that would run them are not lowered), the measured tune, the pinned output ring, the device runs of K10 (`tests/gpu/`, pending wave run). See `docs/design/v080_rust/01_lane_cards.md`, phase 2.

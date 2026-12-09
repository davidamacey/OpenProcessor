# Model Export Scripts

This folder contains scripts for exporting models into the model repository the frame engine serves (`models/<name>/<version>/`).

## Overview

The export process transforms PyTorch models into the files the frame engine loads. `./openprocessor models install|repair` fetches the verified files for a normal install; these scripts build them yourself.

## Where these scripts run

In the `model-export` image (the `export` target of the root `Dockerfile`), never in the API image: it carries TensorRT and ModelOpt. `./openprocessor models install|repair` and `export`, and the `make` export targets, start it as a one-shot container (`docker compose run --rm model-export ...`; profile `setup`). The API's own upload and export routes, and the promote of a trained run (`export/promote_tasks.py`: the run's ONNX through `yolo_trt_build.py`), are served by the long-running `model-export-worker` service of the same image (profile `export`, or `training` with the trainer: `docker compose --profile export up -d model-export-worker`); they answer 503 naming it while it is down.

## Export Scripts

| Script | Purpose | Output |
|--------|---------|--------|
| `ultralytics_export.py` | Every Ultralytics detection family (YOLOv5u, v8, v9, v10, 11, 12, 26): the documented `nms` export argument gives one `[batch, 300, 6]` output tensor (`x1, y1, x2, y2, score, class`, letterboxed input pixels); anything else is refused | fused ONNX + TensorRT engine, `config.pbtxt`, `labels.txt` |
| `export_scrfd.py` | SCRFD-10G face detection + landmarks; `--uint8` builds `scrfd_10g_bnkps_uint8` for the frame engine | TensorRT engine |
| `export_face_recognition.py` | ArcFace face embeddings; `--uint8` builds `arcface_w600k_r50_uint8` for the frame engine | TensorRT engine |
| `export_mobileclip_image_encoder.py` | MobileCLIP image encoder | TensorRT engine |
| `export_mobileclip_text_encoder.py` | MobileCLIP text encoder | TensorRT engine |
| `download_pe_weights.py` | Pinned, SHA-256-verified PE-Core-L14-336 checkpoint (both PE exporters) | HF cache |
| `export_pe_image_encoder.py` | PE-Core-L14-336 image encoder (curation `pe_embedding`); `--crop`: the crop encoder at 224 | ONNX + `config.pbtxt` |
| `build_pe_trt.sh` | PE-Core ONNX → TensorRT engine, through `build_pe_engine.py` in this image (Polygraphy), on the frame engine's card (`FRAME_ENGINE_GPU_ID`) | TensorRT engine |
| `build_pe_engine.py` | One dynamic-shape plan from an ONNX with min, opt and max shapes and a workspace (the installer's PE steps and the bench stand-in tool call it) | TensorRT engine |
| `export_pe_text_encoder.py` | PE-Core-L14-336 text encoder (semantic-search queries), parity-gated | ONNX, then the TensorRT FP16 plan |
| `export_paddleocr_det.py` | PP-OCRv6 text detection; builds `paddleocr_det_trt_uint8` for the frame engine | TensorRT engine |
| `export_paddleocr_rec.py` | PP-OCRv6 text recognition; builds `paddleocr_rec_trt_uint8` (uint8 input, the arg-max over the character probabilities in the graph, `ocr_graph.py`) for the frame engine | TensorRT engine |
| `export_identity_text_reader.py` | Opt-in line reader for text on a marked object (install group `identity_text`): downloads the pinned model and its config, refuses a config that differs from the engine plan, wraps the graph (planar uint8 `x`, `indices` and `scores` per character slot) and builds `identity_text_reader` for the frame engine | TensorRT engine, `config.pbtxt` |
| `export_identity_text_detector.py` | The plate detector (install group `identity_text_detector`, in the default install): fetches its released ONNX (`onnx_assets.py`; source order: `OP_ONNX_ASSET_SOURCE` if set, then the bundle's `/app/onnx_assets`, then the release URL; no source answers: exit 3, the installer reports the group `unavailable`), refuses a file that is not the pinned SHA-256, an ONNX without the NMS-free `[300, 6]` head or whose class differs from `labels.txt`, and builds the FP16 engine `identity_text_detector` | TensorRT engine, `config.pbtxt` |
| `download_face_models.py` | Download pre-trained face models | PyTorch weights |
| `download_paddleocr.py` | Download PP-OCRv6 models | ONNX models |
| `download_pytorch_models.py` | Download YOLO11 PyTorch models | PyTorch weights |
| `video_models.py` | The video engine's two detectors as ONNX graphs plus `manifest.json` (`op-video-models-1`): YOLO26 small and SCRFD 10G, each ending in `[batch, 300, 6]`; `scrfd_end2end.py` appends the SCRFD decode and NMS to the graph, `video_quantize.py` makes the INT8 Q/DQ graphs (ModelOpt PTQ, head kept FP32). `make export-video-models` | `pytorch_models/video/` |
| `export_worker.py` | The `model-export-worker` service: runs the builds `POST /models/upload` and `POST /models/{model_name}/export` queue (a `jobs` row on the `gpu_export` queue; read it at `GET /models/export/{task_id}`), then loads the models into the frame engine (a loaded model is unloaded first). It runs `ultralytics_export.py` for every head kind (the head kind only names the engine: `{name}_trt` for the NMS-free head of YOLO26 and YOLOv10, `{name}_trt_end2end` for an embedded-NMS head); a job queued by an older version has no head kind and fails with "re-upload the model" | the job row |

## Model Directory Structure

```text
pytorch_models/
├── yolo11s.pt                          # YOLO11 PyTorch model
├── arcface_w600k_r50.onnx              # ArcFace ONNX model
├── mobileclip2_s2/                     # MobileCLIP checkpoint
├── mobileclip2_s2_image_encoder.onnx   # MobileCLIP image encoder ONNX
├── mobileclip2_s2_text_encoder.onnx    # MobileCLIP text encoder ONNX
├── pe_image_encoder.onnx               # PE-Core-L14-336 image encoder ONNX
└── pe_text_encoder.onnx                # PE-Core-L14-336 text encoder ONNX (installed into the model repository by make pe-export-text-triton; the API does not mount it)

models/
├── yolov11_small_end2end/              # the fused ONNX the engine below is built from
│   └── 1/model.onnx
├── yolov11_small_trt_end2end/          # YOLO11 TensorRT, fused [300, 6] output
│   ├── 1/model.plan
│   ├── config.pbtxt
│   └── labels.txt
├── yolo26_small_trt/                   # YOLO26 TensorRT (NMS-free head)
│   ├── 1/model.plan
│   ├── config.pbtxt
│   └── labels.txt
├── scrfd_10g_bnkps/                    # SCRFD-10G face detection TensorRT
│   ├── 1/model.plan
│   └── config.pbtxt
├── arcface_w600k_r50/                  # ArcFace TensorRT
│   ├── 1/model.plan
│   └── config.pbtxt
├── scrfd_10g_bnkps_uint8/              # frame engine's SCRFD (uint8 `images`, `--uint8`)
├── arcface_w600k_r50_uint8/            # frame engine's ArcFace (uint8 `images`, `--uint8`)
├── mobileclip2_s2_image_encoder/       # MobileCLIP image encoder
│   ├── 1/model.plan
│   └── config.pbtxt
├── mobileclip2_s2_text_encoder/        # MobileCLIP text encoder
│   ├── 1/model.plan
│   └── config.pbtxt
├── pe_image_encoder/                   # PE-Core-L14-336 image encoder
│   ├── 1/model.plan
│   └── config.pbtxt
├── pe_crop_encoder/                    # the same weights at a 224 input: the object-crop encoder
│   ├── 1/model.plan
│   └── config.pbtxt
├── pe_text_encoder/                    # PE-Core-L14-336 text encoder (optional)
│   ├── 1/model.plan                    #   --install-triton (TensorRT FP16)
│   └── config.pbtxt                    #   tensorrt_plan, KIND_GPU
├── paddleocr_det_trt_uint8/            # frame engine's detector (uint8 `x`)
├── paddleocr_rec_trt_uint8/            # frame engine's recogniser (uint8 `x`, arg-max in the graph)
└── identity_text_reader/               # opt-in line reader (uint8 `x`, `indices` and `scores` per character slot)
```

## Usage

### YOLO11 Object Detection

```bash
# Export the default detector as a TensorRT engine
make export-models

# Or directly (any Ultralytics detection checkpoint):
docker compose run --rm model-export python /app/export/ultralytics_export.py \
    --models small \
    --formats trt
```

### SCRFD Face Detection

```bash
docker compose run --rm model-export python /app/export/export_scrfd.py
```

### Face Recognition (ArcFace)

```bash
# Download pre-trained model
docker compose run --rm model-export python /app/export/download_face_models.py

# Export to TensorRT
docker compose run --rm model-export python /app/export/export_face_recognition.py
```

### MobileCLIP (Visual Search)

```bash
# Export both image and text encoders
make export-mobileclip

# Or individually:
docker compose run --rm model-export python /app/export/export_mobileclip_image_encoder.py
docker compose run --rm model-export python /app/export/export_mobileclip_text_encoder.py
```

### PE-Core Encoders (Curation Embeddings)

**Required by the curation subsystem.** PE-Core-L14-336 (Meta's Perception
Encoder) provides both towers of one shared 1024-d embedding space:

| Tower | Consumer | Serving | Contract (hardcoded in `src/clients/pe_encoder.py`, `src/clients/pe_text_backends.py`) |
|-------|----------|---------|-----------------------------------------------------|
| Image (frame) | the frame engine's `embed_frame` branch → the frame `pe_embedding` field (near-dup, frame search, embedding viz) | frame engine `pe_image_encoder`, **required** | `images` UINT8 `[B, 3, 336, 336]` → `image_embeddings` FP32 `[B, 1024]` |
| Image (crops) | the frame engine's `embed_crops` branch → the item and box vectors (clustering, search by picture, text search over crops) | frame engine `pe_crop_encoder`, **required** | `images` UINT8 `[B, 3, 224, 224]` → `image_embeddings` FP32 `[B, 1024]` |
| Text  | `PEEncoder.encode_text` → `GET /curation/projects/{project}/search/text` queries | **frame engine `pe_text_encoder`** only (one shared GPU TensorRT FP16 instance for every uvicorn worker); there is no in-process fallback | `text_tokens` INT64 `[B, T≤32]` → `text_embeddings` FP32 `[B, 1024]` |

Both embeddings come out L2-normalized. See
[`docs/CURATION.md`](../docs/CURATION.md#models-you-must-supply) for what
depends on them.

**Fresh deployment, end to end** (export container = `model-export`; it has torch,
`perception_models`, TensorRT and the HF cache mounted from `./cache/huggingface`):

```bash
make pe-download        # 0. weights: pinned commit + SHA-256 into the HF cache
make pe-export-image    # 1. image tower -> pytorch_models/pe_image_encoder.onnx
make pe-build-trt       # 2. -> models/pe_image_encoder/1/model.plan
make pe-export-crop     # 2b. the crop encoder: the same weights at 224 -> pytorch_models/pe_crop_encoder.onnx
make pe-build-crop-trt  # 2c. -> models/pe_crop_encoder/1/model.plan
make pe-export-text-triton  # 3. text tower -> pytorch_models/pe_text_encoder.onnx
                             #    + builds, gates and installs models/pe_text_encoder/1/model.plan + config.pbtxt
# 4. load both models in the frame engine: both are in the
#    default OP_MODEL_PRELOAD list of docker-compose.yml already (a shorter
#    OP_MODEL_PRELOAD in .env must name them), then
make restart-triton
make pe-text-status     # expect "backend": "triton"
```

`make export-pe` runs steps 0–3 (with the text tower installed) plus the restart.

#### 0. Weights — `download_pe_weights.py`

Fetches `facebook/PE-Core-L14-336` : `PE-Core-L14-336.pt` (~2.7 GB, both
towers) with `huggingface_hub`, **pinned** to repo commit
`bafb0f76541d399057e980a25947f67acec76575` and verified against SHA-256
`0cdab5b338cbaa1e7a5dcd1b2fb4c9f4d5df1abd289564658edbab64a650e7e8` (the
Hub's LFS object id). The repo is **not gated** (Apache-2.0) — no
`huggingface-cli login` needed. Both exporters call the same resolver, so
they reuse the cached file; pass `--checkpoint-path` to either exporter to
use a hand-copied checkpoint (air-gapped hosts) — it is still checksum
verified. `download_pe_weights.py --verify-file <path>` checks a file
offline. The API's PyTorch fallback loads through `perception_models`' own
`hf_hub_download` into the same cache.

#### 1–2. Image tower — `export_pe_image_encoder.py` + `build_pe_trt.sh`

The ONNX export and the TensorRT build both run in the model-export image (TensorRT and Polygraphy are
installed there; the frame engine only serves the result). `build_pe_trt.sh` runs `build_pe_engine.py` through
`docker compose run ... model-export` on the card named by `FRAME_ENGINE_GPU_ID` (the plan is built for the
card that serves it); `PE_BUILD` replaces that command:

```bash
docker compose run --rm model-export python /app/export/export_pe_image_encoder.py
ONNX_PATH=./pytorch_models/pe_image_encoder.onnx bash export/build_pe_trt.sh
```

`build_pe_trt.sh` exits `3` when the TensorRT build fails (PE's attention-pooling head has, on some
TensorRT releases, used ops the ONNX parser rejects). The engine is FP16 with a uint8 input;
if the FP16 bake or the FP16 build fails, `build_pe_trt.sh` exits `4` instead of shipping an FP32
engine, and `ALLOW_FP32=1` is the explicit opt-in to one (`BAKE_FP16=0` needs it too). The installer
records any FP32 fallback as `degraded` in its precision ledger. The build installs
into `models/pe_image_encoder/` and renders the matching `config.pbtxt`
(`tensorrt_plan`). The committed `models/pe_image_encoder/config.pbtxt`
is the rendered default (TensorRT, max batch 32).

The exporter's last step is `pe_rope_layout.py`: it rewrites the ONNX in place so the rotary
embedding works on contiguous even/odd channel halves instead of interleaved pairs (the query and key
channels of the QKV projection are permuted to match). The function is the same (cosine 1.0000 in
FP32 on ONNX Runtime) and the TensorRT engine is about 24 percent faster. An ONNX exported before
this step has the old layout: re-run the exporter, or `python export/pe_rope_layout.py IN.onnx
OUT.onnx`, then rebuild the engine. A graph that is not PE-Core's is left as exported, with a warning.

| Flag | Purpose |
|------|---------|
| `--checkpoint-path`, `--no-verify-checkpoint` | Use a local checkpoint / skip the SHA-256 check. |
| `--method optimum` | Export `facebook/PE-Core-L14-336-hf` via Optimum instead of `perception_models`. Needs no local PE install, but names its tensors `pixel_values`/`image_embeds` — the exporter reports the mismatch rather than shipping a model the client can't call. That HF repo **is gated**: set `HF_TOKEN`. |
| `--config-only` | Re-render just `config.pbtxt` (what the build script calls). |
| `--models-dir`, `--max-batch`, `--gpus` (pins the encoder to those cards; omit it to run one instance per visible GPU), `--instance-count` | Target repository and instance tuning. `--max-batch` must match the engine's profile. |
| `--skip-validate` | Skip the ONNX Runtime probe (which also catches a static leading axis — see below). |

> **Trace batch size matters.** The image exporter traces with a batch-**2**
> dummy on purpose. With batch 1, PE's attention pool bakes the batch
> dimension into a Reshape as a constant volume; the frame engine then loads the model
> fine and rejects every request with batch > 1. The validation step detects
> and reports this — re-export rather than editing `config.pbtxt`.

#### 3. Text tower — `export_pe_text_encoder.py`

```bash
docker compose run --rm model-export python /app/export/export_pe_text_encoder.py [--benchmark]
```

Exports `clip.encode_text(tokens, normalize=True)` — causal transformer,
final LayerNorm, EOT (argmax) pooling, projection, L2 norm — to
`pytorch_models/pe_text_encoder.onnx` (~1.4 GB, text weights only), then
gates it:

- **Contract check** (ORT CPU probe): tensor names/dtypes, 1024-d output,
  dynamic batch axis **and** dynamic token axis.
- **Parity gate**: ORT vs PyTorch eager on a fixed prompt set (short, long,
  punctuation, non-ASCII, one longer than the 32-token context) at batch 1
  and 8, both with full 32-token input and with the client's EOT-trimmed
  input; fails below cosine **0.9999** (`--parity-threshold`). Reference
  run: min cosine 1.0000000, max |diff| 4.8e-7.
- `--benchmark` times PyTorch eager vs ORT, full vs trimmed, batch 1 and 8.

Why a dynamic token axis: the text tower's mask is strictly causal and the
pooled vector is read at the EOT position, so padding after a row's EOT can
never affect it. The client drops that tail (`T = max EOT index + 1`), so a
typical 3–7 word query runs ~9 positions instead of 32 — the largest single
CPU latency win. The legacy TorchScript tracer bakes the traced length into
the `nn.MultiheadAttention` reshapes, so this exporter uses the
`torch.export`-based exporter (`dynamo=True`, opset 18) with symbolic
`Dim`s.

Text encoding runs on the frame engine only: the API sends tokens to the `pe_text_encoder`
model and keeps no in-process encoder, so N uvicorn workers share one ~1.4 GB
instance instead of loading N copies. The `OP_PE_TEXT_*` variables are
retired and refused at startup. `GET /health/pe_text` (`make pe-text-status`)
reports whether the model is ready. Tokenization stays in Python with
PE's own `SimpleTokenizer`.

Reference CPU numbers (Xeon E5-2680 v3, 8 intra-op threads on a shared,
loaded host — treat as relative; median ms per call, typical queries):

| Backend | Batch 1, full (T=32) | Batch 1, trimmed (T=9) | Batch 8, full | Batch 8, trimmed (T=9) | Warm-up | RSS |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch eager (full) | 113.6 | 69.3 | 603.4 | 186.6 | 12.0 s | 6.1 GB |
| ONNX Runtime CPU (trimmed) | 94.2 | 48.0 | 536.5 | 205.4 | 4.3 s | 2.8 GB |

Net effect for a single query: ~114 ms → ~48 ms, half the memory, a third
of the warm-up. At batch 8 both backends are within noise once trimmed —
the tower is weight-bandwidth bound in FP32 on this CPU.

model serving. `--install-triton` builds the **TensorRT FP16 plan** (`KIND_GPU`): FP16 is baked into the ONNX (`trt_utils.bake_fp16_onnx`), the plan is built with the Python
builder over an optimization profile of batch 1..`--max-batch` (opt 1) and 2..32 tokens (opt 12), then
compared with the FP32 ONNX Runtime graph over a set of distinct prompts of many lengths. **The export
refuses to install an engine below median cosine 0.999 or p01 0.995** (`pe_text_engine.py`) and leaves any
existing plan untouched. Measured 2026-11-13 on 2,400 distinct COCO val2017 captions (RTX A6000, TensorRT
11.4.0.106): median cosine 0.99998, p01 0.99995, min 0.99978; a batched call equals the batch-1 call to
1.3e-5; plan 681 MiB on disk, built in 59 s.

Engine-side latency (RTX A6000 under trtexec, GPU compute, tokens T=12 or 13; ONNX Runtime CPU FP32 in the
export image, default threads, loaded shared host, 2026-11-14):

| Backend | Batch 1 p50 / p99 | Batch 8 | Batch 32 |
|---|---:|---:|---:|
| TensorRT FP16 plan | 1.37 ms / 1.38 ms | 2,778 queries/s | 3,609 queries/s |
| ONNX Runtime CPU FP32 | 46.1 ms / 73.0 ms | 42 queries/s | 45 queries/s |

These are engine-side figures; the gRPC hop and tokenization come on top in a request.

```bash
docker compose run --rm model-export python /app/export/export_pe_text_encoder.py \
    --install-triton --models-dir /app/models      # = make pe-export-text-triton
# pe_text_encoder is already in the default OP_MODEL_PRELOAD list of docker-compose.yml
```

`models/pe_text_encoder/config.pbtxt` (committed) is the rendered default
(`--config-only` re-renders it): `text_tokens` `dims: [ -1 ]` so trimmed
batches are accepted.

| Flag | Purpose |
|------|---------|
| `--checkpoint-path`, `--no-verify-checkpoint` | As for the image exporter. |
| `--onnx-out` | Destination (default `/app/pytorch_models/pe_text_encoder.onnx`). |
| `--install-triton`, `--models-dir`, `--gpus`, `--instance-count`, `--max-batch` | Model-repo entry (the TensorRT plan). |
| `--config-only` | Re-render only `config.pbtxt` (no torch needed). |
| `--skip-validate`, `--skip-parity`, `--parity-threshold` | QA gates. A failed gate exits 1 and never installs into the model repository. |
| `--benchmark`, `--bench-threads`, `--bench-iterations` | Latency table. |

#### Sources relied on

- facebookresearch/perception_models — `core/vision_encoder/pe.py`
  (`CLIP.encode_text`, `TextTransformer` causal mask + argmax pooling),
  `config.py` (`PE-Core-L14-336`: text context 32, width 1024, output 1024;
  `fetch_pe_checkpoint` → `hf://facebook/PE-Core-L14-336:PE-Core-L14-336.pt`),
  `tokenizer.py` (`SimpleTokenizer`), commit `3e352cc`:
  <https://github.com/facebookresearch/perception_models>
- Hugging Face model card + API for `facebook/PE-Core-L14-336` (license,
  gating, commit, LFS SHA-256): <https://huggingface.co/facebook/PE-Core-L14-336>
- PyTorch `torch.onnx.export(..., dynamo=True, dynamic_shapes=...)`:
  <https://docs.pytorch.org/docs/stable/onnx_export.html>
- ONNX Runtime Python API / threading (`SessionOptions.intra_op_num_threads`,
  `CPUExecutionProvider`): <https://onnxruntime.ai/docs/performance/tune-performance/threading.html>
- Polygraphy `CreateConfig` profiles and memory pool limits, used by `build_pe_engine.py`:
  <https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/polygraphy/index.html>

### PP-OCRv6 (Text Recognition)

```bash
# Download PP-OCRv6 models
docker compose run --rm model-export python /app/export/download_paddleocr.py

# Export detection and recognition (the frame engine's builds: uint8 input; the recogniser answers indices and scores)
docker compose run --rm model-export python /app/export/export_paddleocr_det.py
docker compose run --rm model-export python /app/export/export_paddleocr_rec.py
```

### Video engine detectors

```bash
# FP32 ONNX (nvinfer builds it as FP16) and INT8 Q/DQ ONNX of YOLO26 small and SCRFD 10G
make export-video-models VIDEO_CALIBRATION_DIR=/path/to/public/photos
```

Writes `pytorch_models/video/manifest.json` (schema `op-video-models-1`) and, per model, `model.fp32.onnx`,
`model.int8_qdq.onnx` and `labels.txt`, plus `calibration_<model>.txt`, the 512 public photos the INT8 graph was
calibrated on. Both graphs end in `[batch, 300, 6]` (`x1, y1, x2, y2, score, class` in letterboxed input pixels).
The INT8 graphs quantise the backbone and neck only: the head, the decode and the NMS stay FP32. The manifest's
`input` holds the `nvinfer` keys (`net-scale-factor`, `offsets`, `model-color-format`, `symmetric-padding`, ...) that
equal what the photo engine feeds each model. `yolo26s.pt` must already be in `pytorch_models/`. The licence of each
model is in its manifest entry; SCRFD's pretrained weights are for non-commercial research use (`ATTRIBUTION.md`).

## Model Specifications

### YOLO11 Object Detection

- Input: `images` `[B, 3, 640, 640]` UINT8 RGB, letterboxed; the engine divides by 255 in the graph
  (`export/uint8_input.py`, added after the FP16 bake)
- Output: `output0` `[B, 300, 6]` (`x1, y1, x2, y2, score, class` in letterboxed input pixels, zero rows as padding)
- Dynamic batching: 1-64 (configurable)

### SCRFD-10G Face Detection

- Input: `[B, 3, 640, 640]` FP32, RGB, (x-127.5)/128.0 normalized
- Output: 9 tensors (3 FPN strides x score/bbox/kps), CPU post-processed
- Dynamic batching: 1-32

### ArcFace Embeddings

- Input: `[B, 3, 112, 112]` FP16, aligned face crops
- Output: `[B, 512]` L2-normalized embeddings
- Dynamic batching: 1-128

### MobileCLIP Image Encoder

- Input: `[B, 3, 256, 256]` FP32, normalized [0, 1]
- Output: `[B, 512]` L2-normalized embeddings
- Dynamic batching: 1-128

### MobileCLIP Text Encoder

- Input: `[B, 77]` INT64 token IDs
- Output: `[B, 512]` L2-normalized embeddings
- Dynamic batching: 1-64

### PE-Core-L14-336 Image Encoder (frame vector)

- Input: `images` `[B, 3, 336, 336]` UINT8 RGB
  (resize shorter edge to 336, center-crop — see
  `scripts/bench/pe_preprocess.py`, the Python copy of the rule); the engine applies PE-Core's
  `(x / 255 - 0.5) / 0.5` itself (`export/uint8_input.py`, run by `build_pe_trt.sh`
  after the FP16 bake)
- Output: `image_embeddings` `[B, 1024]` FP32, L2-normalized
- Dynamic batching: 1-32 (engine profile min=1 / opt=8 / max=32)

### PE-Core Crop Encoder (`pe_crop_encoder`, object-crop vector)

- The same weights and the same text tower as the frame encoder, built at a 224 input
  (`export_pe_image_encoder.py --crop`, `PE_ROLE=crop build_pe_trt.sh`; `make pe-export-crop`,
  `make pe-build-crop-trt`). PE's own code interpolates the absolute position embedding and rebuilds
  the 2-D RoPE grid for another input size (`core/vision_encoder/pe.py` `_sample_abs_posemb`, `rope.py`
  `update_grid`); the rotary-layout pass is told the 257 tokens of a 224 input
  (`pe_rope_layout.Geometry.for_input`).
- Input: `images` `[B, 3, S, S]` UINT8 RGB, `S` = `PE_CROP_SIZE` (224 by default, or 336: `make pe-export-crop` and `make pe-build-crop-trt` read it, as does the installer; any other value exits 2): the **whole** box scaled to fit the square, aspect
  kept (antialiased when the box is larger than 224 px, plain bilinear when smaller: Pillow
  `BILINEAR`, the rule beside `letterbox_geometry` in `src/domain/image_geometry.py`), on a square of grey 128 (`scripts/bench/pe_preprocess.py` `letterbox_crop_rgb`; the frame engine
  cuts the same square on the GPU, `engine/crates/frame_engine/src/branches/embed.rs`). 128 is the value that stays at
  the normalized zero: PE's transform has no pad (it squashes the image,
  `core.vision_encoder.transforms.get_image_transform`) and normalizes with mean 0.5, std 0.5.
- Output: `image_embeddings` `[B, 1024]` FP32, L2-normalized; dynamic batching 1-32
- Its vectors are a space of their own per size (`pe_core_l14_crop224` or `pe_core_l14_crop336` in
  `examples/embedding/catalog.tsv`), not comparable with the frame encoder's or with each other; the
  planning figure `GPU_MIB_PER_INSTANCE` is 768 at 224 and 1024 at 336 (`export/pe_image_constants.py`). The API reads the model name and size from `PE_CROP_MODEL` and
  `PE_CROP_SIZE` and sends them in the engine plan (`crop_embed`); a smaller dedicated crop encoder
  later is a model, a size and those two settings.

### PE-Core-L14-336 Text Encoder

- Input: `text_tokens` `[B, T]` INT64, `T <= 32` — PE `SimpleTokenizer` ids,
  trimmed after the batch's last EOT by the client
- Output: `text_embeddings` `[B, 1024]` FP32, L2-normalized
- Served by the frame engine `pe_text_encoder` (`tensorrt_plan`, GPU, max batch 32,
  the only text backend)

### PP-OCRv6 Detection

- Input: `[B, 3, H, W]` FP32, dynamic size
- Output: Text region polygons

### PP-OCRv6 Recognition

- Input: `[B, 3, 48, W]` FP32, dynamic width
- Output: Character sequence probabilities

## TensorRT Build Settings

All exports use these common settings:

- Precision: FP16 (configurable)
- Workspace: 4 GB, except the PE image encoder and the PaddleOCR recognizer (8 GB)
- Optimization profiles for dynamic batching

Workspace and engine max batch come from one place, `export/trt_build_settings.py`
(`scripts/lib/trt_settings.sh` for the shell builds):

| Setting | Effect |
|---|---|
| `OP_TRT_BUILD_TARGET=small` (implied by `GPU_PROFILE=minimal` or `small`) | 2 GB workspace for every engine; engine max batch halved, never below 16 and never raised |
| `OP_TRT_BUILD_TARGET=micro` (implied by `GPU_PROFILE=micro`) | 1 GB workspace for every engine; engine max batch at most 4 |
| `OP_TRT_WORKSPACE_GB=N` | workspace of every engine, whole GB, wins over the target |

An invalid value fails the build. The values are recorded in the engine stamp, so a change
rebuilds the engine. The workspace caps only the build's scratch memory; serve-time memory is
set by the max batch and the instance count. Pass them to the installer's export with
`./openprocessor models install --build-target small --workspace 2`; `.env` keys of the same
names are read by the `model-export-worker` as well.

## Troubleshooting

### "Model file not found"

Download PyTorch models first:

```bash
make download-models
```

### "Failed to build TensorRT engine" / `permanent:oom`

The build card also holds the frame engine's loaded models. Free it, or rebuild with the small target
(`./openprocessor models repair --build-target small`). Check GPU memory:

```bash
docker compose exec api-py nvidia-smi
```

### The frame engine fails to load a model

Verify file structure and restart the frame engine:

```bash
ls -lh models/{model_name}/1/
docker compose restart frame-engine
```

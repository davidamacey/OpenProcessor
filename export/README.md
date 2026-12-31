# Model export and conversion

## Overview

The frame engine serves every model itself from `models/<name>/<version>/`: a `model.safetensors` and a
`model.json` (the manifest, which records the architecture, the class names and the result of the
verification), plus the model's `config.pbtxt` and `labels.txt`. Nothing is built for a particular GPU: no
TensorRT plan, no ONNX file is needed to serve a model.

The scripts here do two jobs.

- **Convert** a source checkpoint to a verified weight pair. Each family has a converter in `weights/`; it
  folds what can be folded, writes the pair, then checks the written folder: the structure against the
  architecture the source defines, then a NumPy forward built only from the safetensors against the source
  framework (PyTorch for a `.pt`, ONNX Runtime for an ONNX) on two public photos, at 1e-4 relative. A pair that
  does not pass is refused and leaves nothing behind (`weights/common.py`, `require_loadable`).
- **Install** every default model (`install_weights.py`, which `./openprocessor models install` runs): nothing is
  republished, so it downloads the publisher's own file (`model_sources.py` pins each by SHA-256;
  `source_fetch.py` resumes a stopped transfer and never keeps a wrong file), converts it with the family's
  converter on this machine, and places the pair only when it passes the converter's own check and records the
  pinned source. A second run changes nothing. The plate detector is the one model with no public source: you
  supply it (`<model cache>/pytorch_models/plate_detector/plate_detector.pt` or `.onnx`).

## Where these scripts run

In the `export` image (compose service `model-export`, profile `setup`; `model-export-worker`, profile `export`,
for the API's upload and export jobs). The image holds PyTorch, Ultralytics, the ONNX tools, OpenCLIP and the
PE package, and the converters; the API image holds none of them. It needs no GPU for conversion. The image
also carries ModelOpt, which only the DeepStream video tier uses (`video_quantize.py`).

The scripts run as `python /app/export/x.py` or, for the converters, `cd /app/export && python -m weights.<family>`
with `PYTHONPATH=/app`.

## Files

| Path | What it does |
|---|---|
| `weights/yolo.py` | Ultralytics checkpoint (`.pt`) or the ONNX of an Ultralytics export to a verified detector pair (detect, segment, pose, obb, classify) |
| `weights/scrfd.py`, `weights/arcface.py` | SCRFD-10G face detector and ArcFace IResNet-50 from the pinned ONNX files |
| `weights/mobileclip.py` | MobileCLIP2-S2 image and text towers |
| `weights/pe.py`, `weights/pe_text.py` | PE-Core image tower (frame and crop sizes) and text tower |
| `weights/ppocr.py` | PP-OCRv6 detector and recogniser |
| `weights/plate_reader.py` | The plate line reader (its published source: `plate_reader_source.py`) |
| `weights/common.py` | The manifest schema (`contracts/json/model_manifest_v1.json`), the checks, `require_loadable` |
| `weights/public_photos/` | The two public photos of the numerical checks, with their licence notice |
| `install_weights.py`, `model_sources.py`, `source_fetch.py` | Install every default model: the pinned publisher files, their download, and the conversion |
| `export_worker.py`, `export_tasks.py`, `promote_tasks.py` | The Celery handlers of the `gpu_export` queue: upload, export and promote |
| `hub_pins.py` | A Hugging Face file pinned to a commit and a SHA-256 |
| `preflight.py`, `sync_model_seed.py` | The image's self-check and the sync of the committed model-repository seed |
| `video_models.py`, `video_quantize.py`, `fused_onnx.py`, `scrfd_end2end.py` | The DeepStream video tier's FP32 and INT8 ONNX (see below) |
| `trt/` | The TensorRT engine build: `build_engines.py` (the shipped models from their recipes' checkpoints, a promoted or uploaded model from the `source.pt` or `source.onnx` kept beside its weights), the calibration photo list, the engine key, the ONNX cut and the per-model sources in `trt/sources/` |
| `weights/*_numpy.py`, `weights/reference.py` | NumPy and reference forward passes the converters check their ONNX against |
| `convert_legacy.py` | The 0.8.0 upgrade: converts again, in place, a detector uploaded or promoted in 0.7.0 |
| `download_pe_weights.py`, `pe_text_constants.py` | The PE-Core checkpoint download and the variant and parity prompts the converters read |
| `pe_quantize.py` | INT8 Q/DQ graph of the PE-Core crop encoder by ModelOpt post-training quantisation |
| `scrfd_constants.py`, `scrfd_onnx.py` | The SCRFD source constants and its ONNX steps |
| `onnx_cache.py`, `utils.py` | Reuse of ONNX files already in the shared model cache; shared helpers |
| `clip_loaders.py` | The reference CLIP text towers as PyTorch modules, for the research scripts only |

## Usage

### Your own detector: upload or export through the API

`POST /models/upload` takes a `.pt` or the `.onnx` of an Ultralytics export; `POST /models/{model_name}/export`
converts the stored weights of a promoted or uploaded model again. Both queue a `model_export` job for the
`model-export-worker` service (start it with `docker compose --profile export up -d model-export-worker`; while
it is down both routes answer `503` naming it). The job:

1. loads the checkpoint with Ultralytics' restricted loader (never a plain unpickle) and refuses a file that is
   not a detector;
2. runs `weights.yolo convert` in a subprocess of its own;
3. places the result in the model repository as a new version of the model's own name: `config.pbtxt` and
   `labels.txt` first, then the pair with the manifest last (`src/services/models/native_export.py`).

Served families (`SERVED_ARCHITECTURES`, `src/domain/model_families.py`): YOLO26, YOLO11, YOLOv8, YOLOv5u, their
P6 forms and the original YOLOv5 (`.pt` only). Refused with `family_not_served`: YOLOv3, YOLOv6, YOLOv7, YOLOv9,
YOLOv10, YOLO12, RT-DETR; not served as an upload: segmentation, oriented boxes, classification, pose and non-square input; an ONNX with
external data is refused (`model_refused`); `class_names_invalid` for a class name that is empty, has no
letter or digit or repeats another's slug. Limits in plain words:
[Your own detector](../docs-site/docs/guides/your-own-detector.mdx).

A model whose verification fails, whose file is not a detector, or whose name belongs to a model no upload
created is refused with a typed error and leaves nothing behind; an upload replaces the stored weights only
after the conversion was verified. The job row, the `Idempotency-Key` and the `409 job_busy` rules are the ones
of every job.

### By hand

```bash
# A detector
docker compose -p openprocessor run --rm --no-deps -T model-export bash -c \
  'cd /app/export && python -m weights.yolo convert /app/pytorch_models/yolo26s.pt --out /app/models/yolo26s/1 --name yolo26s'
# Check a written folder again
docker compose -p openprocessor run --rm --no-deps -T model-export bash -c \
  'cd /app/export && python -m weights.yolo verify /app/models/yolo26s/1 /app/pytorch_models/yolo26s.pt'
```

Every converter has the same two commands, `convert` and `verify`; their module docstrings give the arguments.
`make download-models` downloads the publishers' pinned files into the model cache (`cache/pytorch_models/`, or `OP_MODEL_CACHE_DIR`) without converting them.

### PE-Core encoders

`weights/pe.py` converts the image tower; the frame encoder is built at 336 and the crop encoder (the same
weights) at the size `PE_CROP_SIZE` names, 224 by default or 336. `weights/pe_text.py` converts the text tower.
The installer's `pe` group converts the three pairs from the pinned checkpoint.

### Video engine detectors

Until the DeepStream video tier is replaced (plan P7.5) its detectors are still exported here:

```bash
make export-video-models VIDEO_CALIBRATION_DIR=/path/to/public/photos
```

`video_models.py` writes the FP32 ONNX of YOLO26 small (through `fused_onnx.py`) and SCRFD 10G (with the decode
and NMS in the graph, `scrfd_end2end.py`) and the INT8 Q/DQ graphs (`video_quantize.py`, ModelOpt), calibrated
on public photos, with a `manifest.json` into `<model cache>/pytorch_models/video/`. These files, ModelOpt in the export
image and the image's cuDNN path are what P7.5 deletes with the tier.

## Model specifications

| Model | Input | Output |
|---|---|---|
| YOLO detector | `images` `[B, 3, 640, 640]`, letterboxed | `output0` `[B, 300, 6]`: `x1, y1, x2, y2, score, class` in letterboxed input pixels (the NMS-free head of YOLO26 as is; NMS in the graph for the other families, `src/domain/model_families.py`) |
| SCRFD-10G | RGB `(x - 127.5) / 128`, uint8 input | boxes, landmarks, scores over three strides |
| ArcFace w600k r50 | `[B, 3, 112, 112]` aligned face, `(x - 127.5) / 127.5` | 512-dim embedding |
| MobileCLIP2-S2 image / text | `[B, 3, 256, 256]` / 77 tokens | 512-dim embedding |
| PE-Core-L14-336 image | `[B, 3, 336, 336]` | 1024-dim embedding |
| PE-Core crop encoder | `[B, 3, S, S]`, `S` = `PE_CROP_SIZE` | 1024-dim embedding, a vector space of its own |
| PE-Core text | 32 tokens | 1024-dim embedding |
| PP-OCRv6 detection / recognition | BGR planes | text map / character probabilities (18,710 classes) |

The engine's precision for the YOLO detectors is its own setting, `OP_FRAME_ENGINE_YOLO_PRECISION`
(`auto`, the default, `fp32` or `fp16`; `auto` is FP16 on compute capability 8.0 and newer and FP32 on an
older card such as sm_75); the weight pair is always FP32.

## Troubleshooting

### "Model file not found"

Put the checkpoint in the model cache's `pytorch_models/` (`cache/pytorch_models/` by default; the export and API containers mount it) or run `make download-models`. With a model store (`--model-store`, INSTALLATION.md) the file goes in the store's
`pytorch_models/` instead.

### A conversion ends with `FAILED:`

The converter wrote a folder whose numbers differ from the source framework's, or the source is a model it does
not convert (the original YOLOv5 ONNX, a raw one-to-many head). The message names the check; nothing is placed.

### The frame engine fails to load a model

Read `./openprocessor logs frame-engine`. The usual causes are a pair whose `model.json` has
`verification.passed` false (convert it again), a missing `config.pbtxt`, or a model that does not fit the
engine's device-memory budget.

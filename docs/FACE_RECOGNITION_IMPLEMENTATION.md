# Face Detection & Recognition Implementation

Face pipeline of the native frame engine: **SCRFD 10G** detection with 5-point landmarks, **Umeyama
similarity alignment**, and **ArcFace w600k_r50** for 512-dim face embeddings. Both networks run in-process
on the GPU (no model server); the API only builds the plan and reads the result.

## Pipeline Overview

```text
API route (/faces/recognize, ingest, analyze)
└── frame engine, one decode of the photo on the GPU
    ├── `faces` branch: SCRFD passes cut from the frame (whole frame, optional coarse square, tiles)
    │   └── anchors, box and landmark decode, one NMS over all passes (host)
    └── `face_embed` branch: each face warped to 112x112 by its landmarks straight from the
        full-resolution frame, ArcFace, L2 normalisation
```

The API never decodes the photo. Sources: `engine/crates/frame_engine/src/branches/faces/` (`scrfd.rs`,
`passes.rs`, `align.rs`, `warp.rs`, `embed.rs`, `region.rs`) and the network crate
`engine/crates/faces_rs` (it answers the raw SCRFD heads and the raw embedding; anchors, NMS, alignment and
normalisation stay in the frame engine).

---

## Models

| | SCRFD 10G (`scrfd_10g_bnkps`) | ArcFace (`arcface_w600k_r50`) |
|---|---|---|
| Role | detection, boxes and 5 landmarks | 512-d identity embedding |
| Input | 640x640 RGB (`FACE_INPUT_SIZE` in `src/services/engine_faces.py`) | 112x112 aligned crop |
| Output | 9 head tensors (3 strides x scores, boxes, landmarks) | 512 floats, L2-normalized |
| Served as | `scrfd_10g_bnkps_uint8` | `arcface_w600k_r50_uint8` |

The served builds take uint8 pixels; the normalization is folded into the first convolution at conversion.
Landmark order: left eye, right eye, nose tip, left mouth corner, right mouth corner.

**Precision.** `OP_FRAME_ENGINE_FACES_PRECISION` is `auto` (the default), `fp32` or `fp16`. `auto` runs FP16
on a card of compute capability 8.0 or newer and FP32 on an older one; `fp16` on an older card refuses the
model; an FP16 batch that overflows is rerun in FP32 and counted. Read in
`engine/crates/frame_engine/src/models/config.rs`.

**Weights.** Nothing is built into an engine file. `./openprocessor models install --only faces` fetches the
publisher's ONNX files and `export/weights/scrfd.py` and `export/weights/arcface.py` convert them on the
machine to FP32 `model.safetensors` plus `model.json`. Each converter verifies the result (a NumPy forward
against ONNX Runtime at 1e-4 relative) and refuses a graph it does not recognize. The frame engine loads the
files from `OP_FRAME_ENGINE_MODEL_DIR`.

---

## Passes for large photos

The plan's `FaceSpec` (`engine/crates/frame_engine/src/wire/plan.rs`) carries `score_min`, `nms` (0.4),
`max_faces` (128, the rest counted in `face_overflow`) and the pass options:

| Field | Meaning (0 = off) |
|---|---|
| `coarse` | an extra pass of the whole frame in this square |
| `tile_side` | the frame scaled to this longer side and cut into detector-sized tiles |
| `overlap` | input pixels neighboring tiles share (must be below the detector size) |
| `regions` | boxes a person drew; each adds a pass over itself and always ends with one face to embed |

The whole-frame pass always runs. Tile starts and the letterbox arithmetic are in `passes.rs`. The routes
above send the whole-frame pass only (and `regions` when a person drew boxes); `coarse`, `tile_side` and
`overlap` are for plans that ask for them.

---

## Response shape

`/faces/recognize` answers `FaceRecognizeResponse` (`src/schemas/visual_search.py`): `num_faces`, `faces`
(each a flat `box` `[x1, y1, x2, y2]`, flat 10-float `landmarks`, `score`, `quality`), `embeddings` (one
512-float list per face, same order), `status`, `image`, `model` and `total_time_ms`. Coordinates are
normalized 0.0-1.0.

---

## Key Source Files

| File | Purpose |
|------|---------|
| `src/routers/faces.py` | API endpoints: /faces/detect, /recognize, /verify, /search, /identify |
| `src/services/engine_faces.py` | The face spec of the engine plan (`face_spec`) and the reader of its face outputs (`face_result`) |
| `src/config/faces.py` | Served model names, `OP_FACES_ENABLED` |
| `engine/crates/frame_engine/src/branches/faces/` | Passes, decode, alignment, warp, embedding |
| `engine/crates/faces_rs/` | The SCRFD and ArcFace networks and their host reference |
| `export/weights/scrfd.py`, `export/weights/arcface.py` | ONNX to the verified weight pair |

---

## Where faces are stored

A face is a row of `faces` in the record of its project (the core project for `/ingest`): the box, the five
landmarks, the detection score and the quality, with its 512-d ArcFace embedding in the face space's vector table.
The tables are described in [The storage record](../docs-site/docs/developer-guide/storage-record.mdx).

**Persons.** Grouping faces into people is a separate step on the stored embeddings, not part of the
engine call; see [Library people](../docs-site/docs/guides/library-people.mdx) and [CURATION.md](CURATION.md).
`POST /persons/cluster` gives every face a person and keeps ids stable across re-runs. A person
that was named or merged is locked: the clusterer never moves its faces. The routes are under `/persons`.

**Switching faces off.** `OP_FACES_ENABLED=false` (installer flag `--no-faces`) turns the face models off
deployment-wide: the face, person and `/search/face` routes answer `400 faces_disabled`, and ingest and
analyze skip faces. `./openprocessor faces purge` deletes stored face data.

---

## API Endpoints

### Face Detection

```text
POST /faces/detect
POST /v1/faces/detect
```

Detect faces with SCRFD 10G. Returns face boxes, 5-point landmarks, and confidence scores.

### Face Recognition

```text
POST /faces/recognize
POST /v1/faces/recognize
```

Detect faces + extract ArcFace 512-dim embeddings.

### Face Verification (1:1)

```text
POST /faces/verify
POST /v1/faces/verify
```

Compare two face images and return match/no-match with similarity score.

### Face Search

```text
POST /faces/search
POST /v1/faces/search
```

Find matching identities for a face among the stored faces.

### Face Identification (1:N)

```text
POST /faces/identify
POST /v1/faces/identify
```

Identify all people in image against the face database.

---

## Setup

```bash
# Fetch the publisher's SCRFD and ArcFace files and convert them on this machine
# (export/weights/scrfd.py and arcface.py); the frame engine loads the result at start
./openprocessor models install --only faces
```

---

## Testing

```bash
# Download test images
make download-test-images

# Quick face test
make test-faces-quick

# Full face endpoint tests (detect, recognize, verify, landmarks)
make test-faces

# Full system test
OP_API=http://127.0.0.1:4603 OP_API_KEY=<key> OP_TEST_FACE_IMAGES=<dir of JPEGs with faces> .venv/bin/python -m pytest tests/gpu/test_gpu_core_routes.py -q --no-cov -m gpu
```

---

## References

- [InsightFace GitHub](https://github.com/deepinsight/insightface)
- [SCRFD Paper (ICLR 2022)](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)
- [InsightFace Model Zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md)
- [LFW Dataset](https://vis-www.cs.umass.edu/lfw/)

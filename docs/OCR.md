# PP-OCRv6 OCR Documentation

Complete guide for deploying and using PP-OCRv6 text detection and recognition on NVIDIA Triton Inference Server.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Model Specifications](#model-specifications)
3. [Prerequisites](#prerequisites)
4. [Setup and Deployment](#setup-and-deployment)
5. [Configuration](#configuration)
6. [API Usage](#api-usage)
7. [Performance Tuning](#performance-tuning)
8. [The frame engine's `ocr` branch](#the-frame-engines-ocr-branch)
9. [The opt-in line reader](#the-opt-in-line-reader)
10. [Troubleshooting](#troubleshooting)
11. [File Reference](#file-reference)

---

## Architecture Overview

The text path is the frame engine's `ocr` branch, which calls two Triton models:

```text
                              +-------------------+
                              |  frame engine     |
                              |  `ocr` branch     |
                              +--------+----------+
                                       |
              +------------------------+------------------------+
              |                                                 |
    +---------v-----------------+              +----------------v----------+
    | paddleocr_det_trt_uint8   |              | paddleocr_rec_trt_uint8   |
    |    (TensorRT)             |              |    (TensorRT)             |
    |   DB++ Detection          |              | SVTR-LCNet Recog          |
    +---------------------------+              +---------------------------+
```

### Components

| Model | Architecture | Purpose |
|-------|-------------|---------|
| `paddleocr_det_trt_uint8` | DB++ (Differentiable Binarization) | Detect text regions in images |
| `paddleocr_rec_trt_uint8` | SVTR-LCNet | Recognize text within cropped regions |

Both are built from the PP-OCRv6 ONNX files (`ppocrv6_det_medium.onnx`, `ppocrv6_rec_medium.onnx`): the exporters add the uint8 input and the normalisation to the graph, and for the recogniser the arg-max over the characters. There are no float-input builds; Profile validation refuses an OCR model whose `x` input is not `TYPE_UINT8` (`ocr_model_unusable`), and `/ready` names such a model when the deployment requires it.

The medium tier is the one shipped. On 400 public photos with word boxes it found 0.044 more of the lines a person would copy than the small tier (95% confidence interval +0.032 to +0.057), at 1.31 times the time per photo and 1.18 GB more GPU memory in the research run (Paddle, FP32). Method and every arm tried: [copy_text_ocr_v2_results.md](research/copy_text_ocr_v2_results.md). Both tiers read the same 18,708-character dictionary, and the recognition export checks that against the model repo's `inference.yml` before it builds.

### Data Flow

1. **Input**: Raw image bytes (JPEG/PNG), decoded once by the API; the same oriented frame is sent to Triton and reported as `image_size`
2. **Preprocessing**: Decode with EXIF orientation applied (transparency composited onto white), scale so the long side is 640 to 960 px, then stretch each axis to its own multiple of 32 (no padding, as PaddleOCR's `DetResizeForTest`); the detector graph normalizes with the ImageNet mean and std (`(x/255 - mean) / std`, the detector's `inference.yml`)
3. **Detection**: Probability map identifying text regions
4. **Post-processing**: Threshold, contour detection, box expansion (unclip) in the engine (a port of Clipper's polygon offset, `engine/crates/frame_engine/src/branches/ocr/offset.rs`)
5. **Cropping**: Perspective transform to extract text crops
6. **Recognition**: CTC decoder produces text strings
7. **Output**: Text strings with bounding boxes and confidence scores

---

## Model Specifications

### Detection Model (DB++)

| Property | Value |
|----------|-------|
| **Model** | PP-OCRv6 Medium Detection |
| **Architecture** | DB++ (Differentiable Binarization) |
| **Input Shape** | `[B, 3, H, W]` where H,W are multiples of 32, max 960 |
| **Input Format** | FP32, BGR, normalized `(x/255 - mean) / std` with the ImageNet mean/std; the uint8 detector builds this in its graph from the uint8 pixels it receives |
| **Output Shape** | `[B, 1, H, W]` probability map |
| **Output Range** | [0, 1] sigmoid probabilities |
| **Max Batch Size** | 4 |

### Recognition Model (SVTR-LCNet)

| Property | Value |
|----------|-------|
| **Model** | PP-OCRv6 Medium Recognition (Multilingual) |
| **Architecture** | SVTR-LCNet |
| **Input Shape** | `[B, 3, 48, W]` where W is 48-2048 (dynamic) |
| **Input Format** | FP32, BGR, normalized (x/127.5 - 1) |
| **Output Shape** | `[B, T, 18710]` character probabilities |
| **Output Format** | Softmax probabilities for CTC decoding |
| **Character Set** | 18710 classes (18708 from dict + blank + space) |
| **Max Batch Size** | 64 |

### Dictionary Configuration

The recognition model uses `ppocrv6_dict.txt` with 18708 characters:

- Chinese, Japanese, Korean characters
- English uppercase/lowercase letters
- Digits 0-9
- Common punctuation and symbols (multilingual)
- Special tokens: blank (index 0), space (index 18384)

---

## Prerequisites

### Hardware Requirements

- NVIDIA GPU with at least 4GB VRAM
- Recommended: RTX 3000/4000 series or A-series datacenter GPUs
- 16GB+ system RAM for TensorRT engine building

### Software Requirements

- Docker with NVIDIA Container Toolkit
- NVIDIA GPU with TensorRT 11 support (Triton 26.11)
- Python 3.10+ with the following packages:
  - `onnx`, `onnxruntime-gpu`

---

## Setup and Deployment

### Step 1: Download and export

Engines are built inside the `model-export` container. `./openprocessor models install`
does this for a normal install. To build the OCR engines by hand:

```bash
./scripts/export_paddleocr.sh all        # download, build both engines
./scripts/export_paddleocr.sh download   # ONNX files only (also: trt, det, rec, reload, status, clean)
```

or run the Python exporters directly, as in [export/README.md](../export/README.md#pp-ocrv6-text-recognition).
The builds use TensorRT 11 strongly-typed mode and the `--memPoolSize`-style workspace
(`export/trt_build_settings.py`: detection 4 GB, recognition 8 GB). The dynamic shapes are
detection `1x3x32x32` to `4x3x960x960` (opt `736x736`) and recognition `1x3x48x48` to
`64x3x48x2048` (opt `32x3x48x320`). The old `--workspace=<MB>` flag causes
`Cudnn Error: CUDNN_STATUS_NOT_SUPPORTED`.

### Step 3: Setup Dictionary

The dictionary file must be in the recognition model directory:

```bash
# Verify dictionary exists (should have 18708 lines, plus blank+space = 18710 total)
wc -l models/paddleocr_rec_trt_uint8/ppocrv6_dict.txt

# Expected output: 18708 lines
# Total classes: 18710 (18708 dict + blank token + space token)
```

### Step 4: Deploy and Test

#### Restart Triton

```bash
# Reload all models
docker compose restart triton-server

# Or load specific models via API
curl -X POST localhost:4600/v2/repository/models/paddleocr_det_trt_uint8/load
curl -X POST localhost:4600/v2/repository/models/paddleocr_rec_trt_uint8/load
```

#### Verify Models Loaded

```bash
curl -s localhost:4600/v2/models | jq '.models[] | select(.name | startswith("paddle") or startswith("ocr"))'
```

Expected output:

```json
{"name": "paddleocr_det_trt_uint8", "state": "READY"}
{"name": "paddleocr_rec_trt_uint8", "state": "READY"}
```

#### Run Tests

```bash
make test-ocr

# Or use curl with any image of text
curl -X POST http://localhost:4603/ocr/predict -F "image=@your_image.jpg"
```

---

## Configuration

The Triton configs are the source of truth; read them rather than a copy here.

The batch size, instance count, GPU and queue delay of each model are in its file:
`models/paddleocr_det_trt_uint8/config.pbtxt` and `models/paddleocr_rec_trt_uint8/config.pbtxt` (`tensorrt_plan`, dynamic
batching). Both models ship one instance: a second one holds its own plan memory and gave no throughput
(the installer's profile pass keeps them at one on every profile, `triton_instance_cap` in `scripts/lib/config.sh`).

The branch returns up to `max_lines` texts per image: the quadrilaterals, texts, detection scores,
recognition scores (the mean over a line's characters) and `ocr_char_min` (the lowest single-character probability
of each line). The frame engine's OCR branch (`engine/crates/frame_engine/src/branches/ocr/`) hands them to the
region cascade, which stores the last as `text_conf_char_min` on a region box; the `/ocr/predict` and `/analyze`
responses do not carry it (each line there has `det_score` and `rec_score` only). The installer GPU profiles set the instance counts.

---

## API Usage

### Extract Text (Single Image)

```bash
curl -X POST http://localhost:4603/ocr/predict \
    -F "image=@your_image.jpg" \
    -F "min_det_score=0.5" \
    -F "min_rec_score=0.8"
```

Response:

```json
{
  "status": "success",
  "texts": ["Hello", "World"],
  "boxes": [[x1,y1,x2,y2,x3,y3,x4,y4], ...],
  "boxes_normalized": [[0.1, 0.2, 0.5, 0.3], ...],
  "det_scores": [0.95, 0.88],
  "rec_scores": [0.99, 0.97],
  "num_texts": 2,
  "image_size": [480, 640]
}
```

### Batch Processing

```bash
curl -X POST http://localhost:4603/ocr/batch \
    -F "images=@image1.jpg" \
    -F "images=@image2.jpg" \
    -F "images=@image3.jpg"
```

### Search Images by Text

```bash
curl -X POST "http://localhost:4603/search/ocr?text=invoice&top_k=10"
```

### Python Client

```python
import requests

def extract_text(image_path: str, api_url: str = "http://localhost:4603") -> dict:
    """Extract text from an image using OCR API."""
    with open(image_path, 'rb') as f:
        response = requests.post(
            f"{api_url}/ocr/predict",
            files={"image": f},
            data={"min_det_score": 0.5, "min_rec_score": 0.8}
        )
    return response.json()

# Usage
result = extract_text("your_image.jpg")
print(f"Found {result['num_texts']} text regions:")
for text, score in zip(result['texts'], result['rec_scores']):
    print(f"  '{text}' (confidence: {score:.2f})")
```

---

## Performance Tuning

### Optimizing Detection

| Parameter | Tuning |
|-----------|--------|
| `max_batch_size` | Increase for batch processing |
| `instance_count` | Match to GPU utilization |
| `max_queue_delay` | Lower for latency, higher for throughput |

### Optimizing Recognition

| Parameter | Tuning |
|-----------|--------|
| `max_batch_size` | Increase for batch processing |
| `instance_count` | Increase on 24 GB+ cards for parallel crops |
| Dynamic width | Narrow the range (set in the engine build) if text length is known |

### Memory Optimization

1. **Reduce max shapes** if you know image sizes:

   ```bash
   --maxShapes=x:4x3x640x640  # Instead of 960x960 (the client scales up to 960 px)
   ```

2. **Precision** follows the ONNX dtypes (TensorRT 11 builds are strongly typed; there is no `--fp16` switch)

3. **Enable CUDA graphs** for repeated inference:

   ```protobuf
   optimization {
     cuda {
       graphs: true
     }
   }
   ```

### Throughput

Measured `/ocr/predict` throughput and latency are in [PERFORMANCE.md](PERFORMANCE.md); this page holds no numbers.

--------------|------------|---------------|
| Single image | 15-20 RPS | 50-70ms |
| Batch (4 images) | 40-50 RPS | 100-150ms |

---

## The frame engine's `ocr` branch

The frame engine (`engine/crates/frame_engine/`, see [ARCHITECTURE](ARCHITECTURE.md)) runs OCR as a branch of one photo's plan: the photo is decoded once on the GPU and
the text detector's input and every text line are cut from that resident full-resolution frame by CUDA kernels. The API's `/ocr` route and the region cascade both use it.

| Step | Where | What |
|---|---|---|
| Detector input | GPU kernel | the frame resized as PaddleX `DetResizeForTest` does (`det_limit` `min` raises the shorter side to `det_side`, `max` caps the longer; never beyond `det_max_side`, the detector engine's profile, 1920), written as uint8 BGR |
| Detector | `paddleocr_det_trt_uint8` | uint8 input, `(x/255 - mean)/std` in the graph, probability map out |
| Text boxes | host, on the map | PaddleOCR's DB post-process (threshold 0.2, box score 0.45, unclip 1.4, Clipper polygon offset ported to Rust), reading order |
| Line crops | GPU kernel | each quadrilateral warped from the full-resolution frame to 48 pixels high straight into the recogniser batch (perspective cut, quarter turn of a tall line, resize composed into one sampling) |
| Recogniser | `paddleocr_rec_trt_uint8` | batches by PaddleOCR's recipe (sorted by width over height, padded to the widest, at least 320, at most `batch` lines), uint8 input, arg-max in the graph: a call returns `indices` and `scores` `[B, T]`, no `[B, T, 18710]` tensor |
| Text | host | CTC collapse of the small tensor |

Outputs (`ocr_quads` `[n, 8]` in source pixels, `ocr_texts`, `ocr_scores`, `ocr_char_min`, `ocr_det_scores`, `ocr_overflow`): `src/domain/frame_engine_wire.py`. A photo with no text costs the detector call and
nothing else; past `max_lines` the lowest detector scores are dropped and counted in `ocr_overflow`.

Device memory (RTX A6000, TensorRT 11, the plans run at their profile maximum, and loaded into Triton; the table is for two instances each, the shipped config runs one): the detector profile is 1 x 1920 x 1920 (one call per photo)
and the recogniser's 16 x 48 x 2048 (`UINT8_MAX_BATCH` in the two exporters; the wire's `ocr.batch` and `ocr.det_max_side` are bounded by the same numbers). One execution context needs 385 MiB
(detector) and 734 MiB (recogniser) on top of 32 MiB of weights each; the model server's process grew by 828 MiB for the detector and 1,552 MiB for the recogniser, 2.4 GB for the pair
(1.2 GB at one instance each). Larger profiles only reserve memory the branch never uses: 4 x 1920 and 64 x 2048 cost 3.3 GB and 5.9 GB loaded (9.3 GB the pair). For comparison the FP32 pair
needs 400 and 1,768 MiB per context at its maximum, and the recogniser's `[B, T, 18710]` output adds 1.2 GB of buffers at batch 64 that the arg-max build does not have.

What differed from the Python pipeline the branch replaced, one factor at a time on the 400 COCO-Text images of the public set (strict end-to-end F1 at recogniser confidence 0.8; that pipeline's own value was 0.186):

| Difference | Replaced pipeline | `ocr` branch (the reference: PaddleX release/3.3, the code PaddleOCR 3.x runs) | Effect alone |
|---|---|---|---|
| Detector size | long side to 960, up to 640 if smaller (`engine/crates/frame_engine/src/branches/ocr/`) | `DetResizeForTest`: the short side raised to 736, never shrunk, capped by the engine profile (1920) | 0.193 to 0.238 (spotted words 0.431 to 0.501) |
| Channel order into the detector | RGB after normalising BGR | BGR, as the model's `inference.yml` (`DecodeImage img_mode: BGR`) | 0.186 to 0.193 |
| Box score and thresholds | centre pixel of the map, 0.4 / 1.5 / 1000 candidates, dilation | mean of the map inside the box, the model's 0.45 / 1.4 / 3000, no dilation | precision up, recall down, F1 equal |
| Crop interpolation | linear | bicubic in the reference; the kernel samples the frame once, bilinear | none |
| Recogniser batching | one call per crop | PaddleOCR's recipe (sorted, padded to the widest, at least 320) | +0.018 character accuracy on COCO-Text word crops (0.5706 against 0.5522) |

A 20 MP photo is read at 1920 x 1280 by default. On synthetic labels pasted onto public 12 to 22 MP photos, a line of text 16 pixels high or more is found
(recall 0.98); text 12 pixels high is found 79% of the time at 1920 and 100% of the time with tiles of 1920 pixels at native resolution (about 9 detector calls per photo);
today's 960 size finds 10% of the 12-pixel text and 44% of the 16-pixel text. Tiling is not part of the branch.

## The plate detector

`identity_text_detector` finds licence plates on a photo or on the cut of one vehicle; the readers below read the characters inside the box it finds. It is OpenProcessor's own YOLO26n, trained on public Open Images photos (AGPL-3.0, training images credited in an attribution file released with the weights, model card included). It is in the default install (`./openprocessor models install --only identity_text_detector` builds it alone); its ONNX is fetched from the release assets, see [Plate model groups](../INSTALLATION.md#plate-model-groups). Measured results and the fitted readable floors (a plate 32 px high, a vehicle 534 px wide) are in [the research note](research/identity_text_detector_eval.md). Intended use: reading plates in your own photos; not surveillance and not owner lookup.

## The opt-in line reader

A region profile can read each region cut with one dedicated model instead of the detector and the recogniser above. The model reads the whole cut as one line of at most 10 characters (`identity_text_reader`: `cct-s-v2-global-model` of `fast-plate-ocr` 1.1.0, whose code is MIT; its weights' training data are not stated by the publisher, see [ATTRIBUTION.md](../ATTRIBUTION.md)). It is part of the default install (the plate reader that reads each plate cut beside PP-OCR); this builds it again alone:

```bash
./openprocessor models install --only identity_text
```

The profile picks it with `text_recognizer: line_reader`, `text_line_reader_model` and `text_line_reader_version` (all three are served by `GET /config/vocabulary` and checked on validation: the model must be in the Triton repository and READY on activation). A profile with `text_recognizer: ocr`, the default, reads as described above.

### Two readers on one cut (`text_recognizer: pair`)

With `text_recognizer: pair` the region worker reads each cut twice, with PP-OCR and with the line reader, and folds the two readings into one text (`resolve_reader_pair` in `src/domain/text_consensus.py`). The profile names the line reader as above; `text_reader` must be `ocr`.

| The two readers | Stored and shown |
|---|---|
| Both read, the texts equal after the profile's normaliser | That text, tier `confident`, choice `readers_agree` |
| Both read, the texts differ | The line reader's text, tier `partial`, `text_disagreement` true, choice `readers_disagree`; PP-OCR's text is kept beside it |
| One read, the other read nothing valid | The one text, tier `partial`, choice `ocr_only` or `line_reader_only` |
| Neither | No text |

The tier comes from the agreement, never from a character probability, so `text_confident_char_min` has no effect (validation warns). The two readers see the same pixels and their errors are correlated, so the agreement is a measured tier, not a proof. A valid vote still ranks above both. The region worker and the re-read job store one `box_texts` row per reader that read, `line_reader` and `ocr`, each under its own model and version (PP-OCR's row keeps no probability when the line reader's text is the one shown); a single-reader profile stores the one `ocr` row it always did. The fold reads both rows and applies the same rule. `GET .../identity_text/words` serves the words of each agreement.

Unlike `line_reader`, a `pair` profile activates when the line reader is not installed: validation answers the warning `reader_missing` (never an error), and a run that asks `line_reader_installed` first reads with PP-OCR alone. Every other missing model, PP-OCR's included, still refuses the profile.

In the engine the plan carries `ocr.line_reader` (model, input height and width, the characters of the model's classes and the pad character). With it the `ocr` branch makes no detector call: the whole frame is stretched to the reader's input by the same resampler, the reader answers the best class and its probability for each of its character slots, and the answer is one row of the same six `ocr_*` tensors. Empty slots (the pad class) are dropped wherever they are; `ocr_scores` is the mean and `ocr_char_min` the lowest probability of the kept slots; the box is the whole picture and `ocr_det_scores` is 1.0, because no detector scored it. A picture whose slots are all empty has no row. The model is built by `export/export_identity_text_reader.py` (uint8 input, the arg-max over the classes in the graph) and its tracked `models/identity_text_reader/config.pbtxt` batches concurrent calls (`max_batch_size: 32`).

---

## Troubleshooting

### Common Errors

#### HTTP status of an OCR failure

`POST /ocr/predict` answers `422` when the image cannot be decoded or is too small, and `502`
when Triton or the OCR pipeline fails; Triton being unreachable after retries is `503`. An image
with no text is a `200` with `num_texts: 0`. `POST /analyze` and `/analyze/batch` keep the rest of
the analysis and set `ocr_error` when OCR failed (`faces_error` likewise when the face stage failed). `POST /ocr/batch` lists a failed image under
`failures`.

#### "Cudnn Error: CUDNN_STATUS_NOT_SUPPORTED"

**Cause**: Insufficient TensorRT workspace memory.

**Solution**: Use correct syntax for workspace allocation:

```bash
# TensorRT 10 and 11 syntax:
--memPoolSize=workspace:4G

# Not:
--workspace=4096  # Deprecated
```

#### "Engine deserialization failed"

**Cause**: TensorRT engine was built with different GPU or TensorRT version.

**Solution**: Rebuild the engine on the target GPU:

```bash
rm models/paddleocr_det_trt_uint8/1/model.plan
rm models/paddleocr_rec_trt_uint8/1/model.plan
./scripts/export_paddleocr.sh trt
```

#### "Model not found: paddleocr_det_trt_uint8"

**Cause**: Model not loaded or config error.

**Solution**:

1. Check model files exist:

   ```bash
   ls -la models/paddleocr_det_trt_uint8/1/model.plan
   ls -la models/paddleocr_rec_trt_uint8/1/model.plan
   ```

2. Check Triton logs:

   ```bash
   docker compose logs triton-server | grep -i error
   ```

3. Reload models:

   ```bash
   curl -X POST localhost:4600/v2/repository/models/paddleocr_det_trt_uint8/load
   ```

#### Empty OCR Results

**Cause**: Detection threshold too high or preprocessing mismatch.

**Solution**:

1. Lower detection threshold:

   ```bash
   curl -X POST ... -F "min_det_score=0.3"
   ```

2. Check preprocessing:
   - Input should be BGR, not RGB
   - Normalization: the detector uses the ImageNet mean/std, `(x / 255 - mean) / std`
   - Each axis stretched to a multiple of 32 (boxes are mapped back as original size over map size, so the map must cover the whole image)

#### GPU Out of Memory

**Cause**: Multiple models competing for GPU memory.

**Solution**:

1. Unload unused models:

   ```bash
   curl -X POST localhost:4600/v2/repository/models/yolov11_small_trt/unload
   ```

2. Reduce instance count in config.pbtxt

---

## File Reference

### Model Files

```text
models/
├── paddleocr_det_trt_uint8/      # the engine's detector (config.pbtxt, built plan)
├── paddleocr_rec_trt_uint8/      # the engine's recogniser
│   ├── config.pbtxt, built plan
│   └── ppocrv6_dict.txt          # Character dictionary (18708 chars, multilingual), committed; the engine image copies it
├── identity_text_reader/         # the plate reader, a line reader (config.pbtxt, built plan)
└── identity_text_detector/       # the plate detector of the default install (config.pbtxt, labels.txt, built plan)
```

### Source Files

```text
export/
├── download_paddleocr.py         # Download ONNX models
├── export_paddleocr_det.py       # Export detection to TRT
└── export_paddleocr_rec.py       # Export recognition to TRT

scripts/
└── export_paddleocr.sh           # Automated export script

src/
├── services/ocr_service.py       # OCR service wrapper
└── clients/triton_client.py      # Triton gRPC client
```

---

## References

- [PaddleOCR GitHub](https://github.com/PaddlePaddle/PaddleOCR)
- [Triton Inference Server Documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)

---

**Version History**

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2025-01-02 | Initial PP-OCRv5 implementation |
| 1.1 | 2025-01-10 | Added workspace memory fix documentation |
| 2.0 | 2026-01-26 | Consolidated documentation |
| 3.0 | 2026-01-27 | Switched to multilingual model (18385 classes), removed PaddleX dependency |
| 4.0 | 2026-11-10 | Switched to PP-OCRv6 small (18710 classes), ImageNet detector normalisation, added `rec_char_min` |
| 5.0 | 2026-12-04 | Switched to PP-OCRv6 medium detection and recognition (same dictionary): 0.044 more lines found on 400 public photos |

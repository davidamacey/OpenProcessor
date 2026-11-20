# Wide-gamut colour and HEIC photos: run R6 (chapter 3)

| Field | Value |
|---|---|
| Status | Registered 2026-11-20 before any score was read |
| Decision: | pending (filled in after the full run) |
| Feeds | chapter 4 lane H1 (the HEIC decoder and its settings) |
| Code | `scripts/research/colour_heic/` (exact pins in `requirements.txt`), tests in `tests/research_scripts/test_colour_heic.py` |
| Raw outputs | `artifacts_local/research/r6/` (private; never tracked) |

## 1. Registration

### 1.1 Question

Does converting a wide-gamut photo to sRGB before the models give the same vector as the sRGB
original, and does every HEIC photo of the HEIC sample decode?

### 1.2 Data

- Colour: 500 photos drawn with `random.Random(20261120).sample` from the sorted file list of
  `coco_val2017` (5,000 public photos). Each is re-encoded once as Display P3 (profile
  `icc_displayp3`, 1 file, 480 bytes, CC0; sRGB to P3 by Little CMS through Pillow `ImageCms`,
  relative colorimetric, JPEG quality 95, 4:4:4). The "on" arm is that twin as written. The "off" arm is
  the same JPEG with its ICC segment cut out byte for byte (no second compression), which the
  engine reads as sRGB, as a decoder without colour management does.
- HEIC: the 400 HEIC files of `private_lib_sample_v1` (register row `heic_sample`, a pointer, owner
  ruling of 18 November). Owner ruling of 20 November: machine-only processing; no picture is
  viewed; every output and this note hold counts, sizes, timings and rates only. No file name or
  path is written to any tracked file or log line.
- Split: nothing is fitted; both halves are scored on all of their items.

### 1.3 Method

- Colour: the vector of each photo comes from the Rust engine (branch `embed_frame`, model
  `PE_IMAGE_MODEL` at `PE_SIZE`), called by file key. Cosine between the sRGB original and each
  twin arm, per pair. Difference of mean cosine (on minus off): paired bootstrap, 10,000
  resamples, seed 20261120.
- HEIC: each file decoded on the CPU with `pillow-heif` (libheif binding). Reference decode:
  ImageMagick `convert` on the system libheif (`heif-convert` is not installed on the host).
  Compared per file: oriented width and height, and the SHA-256 of the 8-bit RGB pixels; a mean
  absolute pixel difference is also recorded for files whose checksum differs. Failures are
  counted by exception class and bit depth only.
- Timing: decode time per megapixel on the CPU, 3 repetitions, load average recorded beside each.

### 1.4 Metrics and bar

- Colour: cosine at least 0.99 for every pair with the conversion on (rate with its Wilson 95%
  interval and n).
- HEIC: 0 failed decodes of 400.

### 1.5 If the bar is missed

A colour miss is a defect of the engine's conversion, reported to the engine owner with the
profile kinds that failed; today's behaviour stays. A HEIC failure holds lane H1 for the
coordinator's decision. The bar is never moved.

## Results

### HEIC decode counts (run 20 November, CPU, `--no-timing`)

pillow-heif 1.8.1 (libheif 1.23.6 wheel, LGPL-3.0) against the ImageMagick reference decode on the system libheif.

| Measure | Value |
|---|---|
| Files | 400 |
| Decoded | 400 (0 failed; bar of 0 failed met) |
| Oriented size matches reference | 400 of 400 |
| Pixel checksum identical | 0 of 400 (libheif versions differ) |
| Mean absolute pixel difference of the 400 differing | 0.019 on the 0-255 scale (worst file 0.084) |
| Total decoded | 4,881 megapixels |

Not yet run: the colour half (engine vectors, GPU window), decode timing per megapixel (quiet host) and the decision.

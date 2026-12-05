# Wide-gamut colour and HEIC photos: run R6 (chapter 3)

| Field | Value |
|---|---|
| Status | Registered 2026-11-20 before any score was read |
| Decision | see the Decision line at the end of the results |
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

### Colour half: engine vectors (run 20 November, GPU 2, gate image `gate-c36f5faa8`)

Vectors from the Rust engine (branch `embed_frame`, `PE_IMAGE_MODEL` at `PE_SIZE`) by file key, 500 pairs; the
conversion counter of the engine rose by 567 converted frames (the 500 "on" twins plus 67 other tagged frames), so the
"on" arm was converted on the card.

| Arm (cosine to the sRGB original) | At least 0.99 | Rate (Wilson 95%) | Min / p1 / p5 / median |
|---|---|---|---|
| Conversion on (twin as written) | 448 of 500 | 0.896 (0.866 to 0.920) | 0.870 / 0.968 / 0.983 / 0.996 |
| Conversion off (profile removed) | 447 of 500 | 0.894 (0.864 to 0.918) | 0.901 / 0.973 / 0.986 / 0.996 |

- Bar (cosine at least 0.99 for every pair with the conversion on): **missed**, 52 pairs below 0.99.
- Mean cosine on minus off: +0.00024, paired bootstrap 95% interval -0.000005 to +0.00045: the conversion made no
  measurable difference to the vector at this sample. 41 pairs are below 0.99 in both arms (11 only with it on, 12 only
  with it off), so the misses follow the photo, not the arm; the twin is a JPEG re-encode (quality 95), which this run
  did not separate from the colour effect (a control re-encoded in sRGB was not part of the registered method).
- Per the card's "if the bar is missed": reported to the coordinator for the engine owner; profile kinds that failed: all
  misses are Display P3 twins (the only profile in the colour half). The decision and the cause are not settled here.

### HEIC decode timing (run 21 November, CPU, one process)

The first 100 files of the sorted sample (1,219 megapixels), decoded three times in a row under the host's exclusive
lock (no other OpenProcessor job; the other project on the host had paused its GPU and heavy CPU work). The 100 files
also passed the comparison again: 100 decoded, 100 sizes matching, mean absolute difference 0.019 (worst 0.084).

| Repetition | Milliseconds per megapixel | Load average (1 min) |
|---|---|---|
| 1 | 41.3 | 5.9 |
| 2 | 41.3 | 4.9 |
| 3 | 42.1 | 5.0 |

A 12-megapixel HEIC photo decodes in about half a second on one CPU process with pillow-heif 1.8.1 (libheif 1.23.6).
The host was not idle (load about 5 on a many-core host); the three repetitions agree within 2%.

Decision: HEIC bar met (400 of 400 decode, sizes match the reference, about 41 ms per megapixel on one CPU
process), so chapter 4 lane H1 may build on libheif 1.23.6. libheif is LGPL-3.0: how it is linked in the engine
image is the owner's call, recorded with H1. Colour bar missed (448 of 500 pairs at cosine 0.99 or more with the
conversion on, and no measurable difference between on and off): today's behaviour stays, and the miss goes to the
engine owner with its one cause still open (the twins' JPEG re-encode was not separated from the colour change).

## Reproduce

Scripts in `scripts/research/colour_heic/` (pins in `requirements.txt`; each has a module docstring with usage). HEIC arm: `heic_decode.py` (pillow-heif against the ImageMagick reference decode, counts and timings only). Colour arm: `make_twins.py` (Display P3 twins of a seeded sample of public photos), `engine_vectors.py` (whole-frame vectors from the running engine, one folder per arm), `score_colour.py` (cosine of each sRGB photo against its twin, conversion on and off). Public data: the COCO photos behind the twins and the `icc_displayp3` profile (`scripts/datasets/fetch_icc_profile.py`); the HEIC files are the private library sample, reported as counts only.

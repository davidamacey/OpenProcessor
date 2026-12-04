# Large photo decode plan: every valid photo above 100 MP imports

Status: plan, not built. Written 2026-12-04 against `int/consolidate` at `3e91324d4`. Planner: read only,
no code changed. Owner decisions needed: **none** (the defaults below follow the documented library
limits and are named so they can be changed later).

## 1. The user's job and the defect

A person imports photos from a modern phone or camera. Some have 100 to 200 megapixels or more:
Samsung's 200 MP mode (12000 x 16000, JPEG), Panasonic high-resolution mode (16736 x 11168, 187 MP JPEG),
Fujifilm GFX100 HEIF (11648 x 8736, 101.8 MP, just over today's cap), pixel-shift TIFFs (23296 x 17472,
407 MP), stitched panoramas. Every valid photo must import with its thumbnails, embeddings, faces, text,
signals and colours, and its original must stay untouched.

Today the frame engine refuses any photo above `OP_FRAME_ENGINE_MAX_MEGAPIXELS` (100) as `huge`; ingest
stores it as `decode_failed` with "it has more pixels than the engine accepts"
(`src/services/curation/ingest_gpu_decode.py:119-123`). In the ch9 places set two valid geotagged JPEGs
failed this way (`.claude/tmp/op-combined/source/ch9r2c/geo2k/`). Both are **progressive** JPEGs,
4:2:0, with an ICC profile and no orientation tag (read with Pillow, 2026-12-04):

| File | Size | MP | Route today | Where refused |
|---|---|---|---|---|
| `BcoPi0XN2y0.jpg` (7.9 MB) | 9000 x 13500 | 121.5 | `cpu_progressive` | `host::admit`, `max_megapixels` |
| `jxUtxAAaW8k.jpg` (13.7 MB) | 9999 x 14999 | 150.0 | `cpu_progressive` | `host::admit`, `max_megapixels` |

## 2. Why the cap exists (keep the protection, change the answer)

- **Origin.** `edb30be266` (2026-10-12, "GPU front end that decodes each photo once on the GPU") added
  `MAX_MEGAPIXELS=100` to the Triton GPU front end's `route()`: a photo above it returned `huge` and
  **took the API's CPU path** (Pillow). Pillow's own bomb guard then refused only above
  `2 x Image.MAX_IMAGE_PIXELS` = 178.96 MP. So 100 MP was a *GPU route gate*, never a refusal.
- **Regression.** When the API stopped decoding (2026-11-15, CHANGELOG "Ingest runs one photo at a time
  from the frame engine ... the API no longer decodes photos"; native host route `248ddb64b`) the
  fallback went away and `huge` became a hard refusal. The host route ported the gate unchanged
  (`native/frame_engine/src/host/mod.rs:221-237`: past 2 x Pillow's limit, and past
  `max_megapixels`), and `jpeg_header::route` refuses a baseline JPEG above it
  (`native/frame_engine/src/jpeg_header.rs:337-345`).
- **What it protects (still true, keep it).**
  1. *GPU memory.* nvJPEG's per-lane device buffers only grow to the largest photo a lane decoded and sit
     outside `OP_FRAME_ENGINE_POOL_MIB` (`native/gpu_frame/src/budget.rs:7-18`). Measured
     5,305,587,712 B over 24 lanes at a 26 MP largest photo, i.e. about 8.1 MiB per megapixel per lane
     (`native/frame_engine/src/lane_budget.rs:7-20`). A 150 MP photo on nvJPEG would pin about 1.19 GiB
     per lane, about 28.5 GiB over 24 lanes, for good.
  2. *The frame budget.* `minimal`, `small` and `standard` write `OP_FRAME_ENGINE_BUDGET_MIB` 630 and a
     pool cap of 727 MiB, sized to hold exactly one 100 MP frame (CHANGELOG, "A photo the frame engine
     can never hold fails alone"; commit `3108fc43c`). A 150 MP frame (450 MB RGB plus resample scratch)
     answers `over_budget` there.
  3. *Decompression bombs.* A 45-byte PNG can claim 60000 x 60000 (`tests/golden/host/huge_png_bomb.png`).

**Rule kept:** no frame larger than the cap ever reaches the card or the frame budget. **Rule changed:**
a photo larger than the cap is decoded *reduced* to fit under it, once, instead of being refused. A
separate absolute ceiling still refuses bombs.

## 3. Prior art and documentation consulted

- **libjpeg-turbo / TurboJPEG 3** (vendored source in `turbojpeg-sys` 1.2.0, libjpeg-turbo 3.1.0; the
  engine image links 3.1.2): `tj3SetScalingFactor` decodes at any supported factor, "generally limited to
  multiples of 1/8"; scaled size is `TJSCALED(dim, sf)` = ceil(dim x num / denom); `TJPARAM_FASTDCT` is
  ignored when scaling (bindings.rs doc of `tj3SetScalingFactor`). README: IDCT scaling supports
  1/8 ... 7/8 (and up to 2/1); only 1/4 and 1/2 are SIMD-accelerated (`jddctmgr.c` also has a SIMD 6x6).
  `TJPARAM_MAXPIXELS` "return[s] an error if the number of pixels in the source image exceeds the specified
  limit. This allows security-critical applications to guard against excessive memory consumption"
  (`int`, so up to 2^31 - 1). `TJPARAM_MAXMEMORY` caps intermediate buffers "used with progressive JPEG
  ... decompression" in MB; with `jmemnobs.c` an allocation past it fails with `JERR_NO_BACKING_STORE`
  instead of allocating. A progressive (multi-scan) decode keeps a whole-image coefficient buffer:
  `jdcoefct.c:835-860` (`need_full_buffer`, per component `jround_up(width_in_blocks, h_samp)` x
  `jround_up(height_in_blocks, v_samp)` blocks of 64 `JCOEF` = 128 bytes). Docs:
  <https://libjpeg-turbo.org/Documentation/Documentation>.
- **nvJPEG** (<https://docs.nvidia.com/cuda/nvjpeg/index.html>): `nvjpegDecodeParamsSetScaleFactor`
  "is currently supported only when nvJPEG decoder handle is created using NVJPEG_BACKEND_HARDWARE"
  (factors 1/2, 1/4, 1/8). The hardware decoder exists on A100, A30, Hopper, Ada, Blackwell, Jetson Thor
  (section 1.5); the RTX A6000 and RTX 3080 Ti (GA102) have none, and the engine uses `GPU_HYBRID` then
  `HYBRID` (`native/gpu_frame/src/nvjpeg.rs`). `nvjpegDecodeParamsSetROI` "is not supported when the
  nvJPEG decoder handle is created using NVJPEG_BACKEND_HARDWARE"; on other backends it decodes a
  full-resolution window, so reducing a whole frame by ROI tiles would re-run Huffman per tile and still
  hold the full image's buffers on the card. The docs state no decode dimension limit. CHANGELOG already
  records "nvJPEG's reduced-scale decode needs the hardware backend of the A100 and H100 class".
  Conclusion: no GPU reduced decode on our cards; reduced decodes run on the host route.
- **libvips** (<https://www.libvips.org/API/current/ctor.Image.jpegload.html>,
  `how-it-opens-files.html`, `ctor.Image.thumbnail.html`): `jpegload shrink` 1, 2, 4, 8 "during load ...
  very much faster than decompressing the whole image and then shrinking later"; `thumbnail` uses
  "any shrink-on-load features available in the image load library" first (it names JPEG); formats
  without it are fully decompressed ("unavoidable for many file formats"), large ones to a temporary disc
  file; sequential access keeps "a small cache of the most recent 100 or so lines".
- **Immich** (upstream immich-app/immich at `a51a43856`, read only):
  `server/src/repositories/media.repository.ts:253-257` opens every image with sharp
  `limitInputPixels: false, unlimited: true` (no pixel cap, no bomb guard);
  `decodeImage` (`:170-173`) decodes the source to a raw full-resolution bitmap and only then resizes
  (`transform`, `:243-250`, in linear light), so this checkout does not use shrink-on-load; one decode
  feeds the preview (`media.service.ts:267-297`, `image.preview.size`) and the thumbnail. Immich imports
  any size and pays full-size host memory; we keep its "one decode feeds every output" and do better on
  memory by decoding reduced, and keep a bomb ceiling it lacks.
- **Other decoders in the engine** (`native/frame_engine/Cargo.toml`): `libheif-rs` 3.0.0 over libheif
  1.23 (no tile-decode API in the binding; `SecurityLimits` with `max_image_size_pixels`, default
  32768^2 = 2^30, and `max_total_memory`); `jpeg2k` 0.11.0 over `openjp2` 0.7.2
  (`DecodeParameters::reduce(r)` = "Reduce the decoded image by a factor of 2^reduce", `max_mem_alloc`);
  `png` 0.18.1 (`Limits { bytes }`), `image` 0.25.10 (`Limits`, today `no_limits()`), `tiff` 0.11.3
  (`Limits`, today `unlimited()`), `jxl-oxide` 0.12.6, `resvg` (SVG already rasterised at
  `RASTER_SIDE` 1600, `host/svg.rs:34`). None of HEIC/AVIF, PNG, TIFF, WebP, GIF, BMP, PSD, JPEG XL offers
  a DCT-style scaled decode here.
- **Existing engine code reused, not re-written:** the host area resize, a port of OpenCV 5.0.0
  `INTER_AREA` (`native/frame_engine/src/branches/area.rs`, `resize_area`, golden `tests/golden/area.json`);
  the host orientation (`kernels::orient_host`); the fair count-and-bytes admission
  (`gpu_frame::Admission`, tokio semaphore, `native/gpu_frame/src/budget.rs:222-300`). No new crate.

## 4. What each output needs as input (the frame is never the bottleneck)

All outputs are cut from the one upright frame. Under the rule below the frame of an over-cap photo is
at least 2/8 of each side and at most 100 MP, so its long edge is at least about 10,000 px for any
photo up to the ceiling.

| Output | Input it is made at | Source |
|---|---|---|
| Detector (YOLO11/YOLO26) | 640 x 640 letterbox | `models/*_trt/config.pbtxt` `dims: [3, 640, 640]`, `engine_builds.py:130` |
| Faces (SCRFD) | 640 letterbox; ArcFace aligned 112 x 112 from the frame | `engine_inference.py:80`, `faces/align.rs:16` |
| Frame and crop embeddings | 224 to 336 squares (PE, MobileCLIP) | plan `embed.size`, `crop_embed.size` (16 to 4096) |
| Signals (blur, exposure) and colour counts | the picture at a 2,048 px long edge | `branches/signals.rs:34`; 9_lanes/INTERFACE.md item 4 |
| Renditions | `grid_360`, `mid_720`, `preview_1600`; ThumbHash at 100 | 1_lanes/INTERFACE.md section 7; `derivatives.rs:43` |
| OCR detector | `det_limit` `min`, `det_side` 736, `det_max_side` 1920 | `engine_inference.py:82,222-224`, `frame_engine_wire.py:752` |
| OCR recogniser | each line warped from the full frame to height 48, width up to 2048 | `ocr/lines.rs:15`, `ocr/mod.rs:60` |
| Crops | from the frame, capped by `OP_FRAME_ENGINE_CROP_MAX_SIDE` | `branches/area.rs`, `crops.rs` |
| Cut variants (editor zoom) | up to 8192 long side, never enlarged | `photo/derived_files.rs:23-27` |

Everything except OCR line recognition and cut variants reads far less than the reduced frame, so their
values do not change in any way a user sees. The 1_lanes and 9_lanes INTERFACE rule "decode once, by
content" is kept: one decode, one frame, all branches.

## 5. The rule

Definitions: `cap` = `OP_FRAME_ENGINE_MAX_MEGAPIXELS` x 10^6 pixels (default 100 MP). Its meaning
changes from "largest photo decoded" to **"largest frame the engine holds"**.

1. **Hard ceiling (bomb guard), every format, from the header before any allocation:** a side over
   **65,535** px or more than **2^30 = 1,073,741,824 pixels** answers `huge` (refused, not retried).
   65,535 is JPEG's own side limit; 2^30 is libheif's default `max_image_size_pixels` (32768^2). It
   replaces the ported Pillow gate (`2 x MAX_IMAGE_PIXELS`, 178.96 MP), which would refuse Samsung's
   192 MP photo. Constants in code, not settings.
2. **At or under the cap:** unchanged (same route, same decode, same pixels, same answers).
3. **Above the cap and under the ceiling:** the photo is decoded at scale `s = M/8`, the largest
   `M` in 7..1 with `TJSCALED(w, s) x TJSCALED(h, s) <= cap` (`TJSCALED(d, M/8)` = ceil(d x M / 8)),
   on the host route, once. If no `M` fits (only possible with a lowered cap), `huge`.
4. **Host memory for that decode** is reserved before it starts from a new host admission,
   `OP_FRAME_ENGINE_HOST_DECODE_MIB` (default **4096**, range 256 to 1,048,576), one
   `gpu_frame::Admission` instance, bytes only, waiting at most `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`.
   A need above the whole host budget answers `over_budget` (refused); a wait that runs out answers the
   same retryable status the frame budget answers today. Decoders get the same number as their own limit
   (`TJPARAM_MAXMEMORY`, libheif `max_total_memory`, `png::Limits`, `image::Limits`, `tiff::Limits`,
   `openjp2 max_mem_alloc`), so the estimate and the allocation cannot drift apart.
5. **The answer is in the photo's pixels** (section 7): `size` is the photo's upright size; every
   pixel-unit output is mapped from frame pixels to photo pixels by `1/s`. Nothing on the Python side
   or in the database learns a new coordinate space.

Scale for real sizes (cap 100 MP):

| Photo | MP | `s` | Frame | Frame MP |
|---|---|---|---|---|
| 9000 x 13500 (`BcoPi0XN2y0`) | 121.5 | 7/8 | 7875 x 11813 | 93.0 |
| 9999 x 14999 (`jxUtxAAaW8k`) | 150.0 | 6/8 | 7500 x 11250 | 84.4 |
| 11648 x 8736 (GFX100 HEIF) | 101.8 | 7/8 | 10192 x 7644 | 77.9 |
| 12000 x 16000 (Samsung 200 MP) | 192.0 | 5/8 | 7500 x 10000 | 75.0 |
| 16736 x 11168 (Panasonic high-res) | 186.9 | 5/8 | 10460 x 6980 | 73.0 |
| 23296 x 17472 (pixel-shift TIFF) | 407.0 | 3/8 | 8736 x 6552 | 57.2 |
| 40000 x 26000 (panorama) | 1040 | 2/8 | 10000 x 6500 | 65.0 |
| 60000 x 60000 (bomb PNG) | 3600 | - | refused `huge` | - |

Why the largest M/8 and not only 1/2, 1/4: it keeps the most detail the cap allows (the brief's rule).
The cost is that 7/8, 5/8, 3/8 IDCTs are scalar C; Huffman decoding, which is the same at every scale,
dominates a progressive decode, so the difference is measured in verification (section 12), not assumed.

New route reason: a **baseline** JPEG above the cap (today `Refused("huge")`) now routes to the host as
`cpu_large`. Every other over-cap photo keeps its existing route reason (`cpu_progressive`,
`cpu_not_jpeg`, ...); the reduction is not a route.

## 6. Per format: how the reduced decode is done

| Container (`host/mod.rs` `Container`) | Reduced decode | Host need reserved (bytes) |
|---|---|---|
| JPEG baseline (incl. CMYK/YCCK lenient path) | TurboJPEG `tj3SetScalingFactor(M/8)` in both `strict` and `lenient` (`host/jpeg.rs`), `TJPARAM_MAXPIXELS` = 2^30. Output is `TJSCALED` dims; then `orient_host`. Strip-based, no whole-image buffer | output `Wf x Hf x 3` (CMYK: `x 4` then `x 3`) |
| JPEG progressive / multi-scan | same call; libjpeg keeps the whole-image coefficient buffer | coefficient bytes (formula in section 3, from the SOF sampling factors; `jpeg_header.rs` gains the per-component `h`/`v` factors) + output; `TJPARAM_MAXMEMORY` = ceil(coefficients / MiB) + 1 |
| JPEG 2000 | `DecodeParameters::reduce(r)`, `r` = largest with `2^-r >= s`, then `area::resize_area` to the ladder size | `(W/2^r) x (H/2^r) x` sample bytes x components, + 3 B/px RGB copy, + output |
| SVG | nothing: already rasterised at a 1600 px long side | none |
| HEIC / HEIF / AVIF (libheif) | full decode (libheif decodes grid tiles into one image; the Rust binding has no tile API), then `resize_area` to the ladder size, then the plane copy is dropped. `SecurityLimits`: `max_image_size_pixels` 2^30, `max_total_memory` = the reserve | `W x H x 9` (YCbCr planes up to 3 B/px at 10 bit, libheif's interleaved RGB 3, the engine's copy 3) + output |
| PNG (`png` crate), TIFF, WebP, GIF, BMP (`image`, `tiff`), PSD, JPEG XL | full decode, Pillow's mode conversion (`modes.rs`) to RGB8, then `resize_area` to the ladder size | `W x H x (decoded bytes per pixel + 3)` + output; bytes per pixel from the header where the probe reads it (PNG IHDR, TIFF `BitsPerSample` x `SamplesPerPixel`, PSD depth/channels), else the bound 8 |

Notes:
- Orientation is applied after the reduction (fewer pixels to move). The colour step (ICC table on the
  card after upload) is unchanged.
- `host::decode_checked` compares the decoded size with the *reduced* upright size from `admit`.
- Streaming row-band shrinking for PNG/TIFF (memory = one band) is not built: over-cap PNGs are not
  photos in practice, and a 407 MP 16-bit TIFF fits the default budget (407 x (6 + 3) MB + 172 MB =
  3.84 GB < 4096 MiB = 4.29 GB). It is the next step if a real library hits `over_budget`.
- Later and only on measured evidence: nvJPEG hardware-backend scaling (1/2, 1/4, 1/8) on A100-class
  cards. Not on the A6000 or 3080 Ti.

## 7. What each derived output gets, and the answer's coordinates

The engine keeps computing in frame pixels internally. At one place, `ordered()` in
`native/frame_engine/src/photo/mod.rs:579-604` (every answer passes through it), a new function
`photo_pixels::to_photo(outputs, s)` maps the pixel-unit outputs to the photo's pixels. At `s = 1` it
returns the tensors untouched, so every existing golden stays byte-identical.

| Output | Mapping at scale `s` | Result for the user |
|---|---|---|
| `size` | photo upright size (from the header), not the frame's | `photos.width/height` are the real photo's |
| `det_boxes` | unchanged (letterbox pixels) | - |
| `letterbox`, `det_letterbox` `[scale, pad_w, pad_h]` | `scale x s`, pads unchanged: `(l - pad) / (S x s)` = frame px / `s` | Python's `inverse_letterbox_coords` and `items_for_detectors` give photo pixels and normalise by the photo size, unchanged code |
| `face_boxes`, `face_landmarks` | `x / s` | `side_px`, `yaw_deg` (`ingest_library.py:219-221`) in photo pixels |
| `ocr_quads` | `x / s` | text boxes in photo pixels |
| `region_boxes`, request `boxes`, `cuts` | normalised, unchanged | - |
| `blur_sums`, `face_blur_sums`, `quality_sums`, `colour_counts`, embeddings, scores, texts, JPEG bytes | unit-free or measured on the frame / 2,048 px picture, unchanged | blur of a box is measured on the reduced frame (slightly sharper per pixel); signals use the fixed 2,048 px picture so the library keeps one scale |
| Renditions, ThumbHash, crops | made from the frame | identical in size; at most `1/s` less source detail, invisible at 360 to 1600 px |
| Cut variants up to 8192 | made from the frame, never enlarged | a zoom on a reduced photo tops out at the frame (at least ~7500 px on the long side for the sizes above). The original is still served unchanged (section 9) |

A unit test walks every output name in `contracts/json/frame_engine_v1.json` and requires it to be in
exactly one of two lists (pixel-unit, unit-free) in `photo_pixels.rs`, so a future pixel output cannot be
forgotten. The lane also confirms every request input is normalised (`wire/request.rs`,
`wire/derived.rs`); none is in pixels today.

No new wire output (no `decode_scale`): nothing would read it. The engine counts reduced decodes in a new
metric `op_frame_engine_reduced_decodes_total{container}` and logs `s` at debug level; host admission
bytes in use go in `op_frame_engine_host_decode_bytes_in_use`.

## 8. OCR at reduced scale

- **Detection loses nothing.** The text detector input is capped at 1920 px on the long side whatever
  the frame (`det_max_side`). Any frame of an over-cap photo is longer than 1920 px, so the detector sees
  the same picture at full scale or reduced. The smallest line it finds (`db.rs` `MIN_SIZE` 3 px in the
  map) is about 3 x 15000 / 1920 = 23 px tall in a 15,000 px photo, today and after.
- **Recognition loses a little on small lines.** Lines are warped from the frame to a height of 48.
  A line `H` px tall in the photo is `s x H` in the frame; it is upsampled (or less downsampled) where
  `s x H < 48`. Affected: lines between 23 px and `48 / s` px tall: 23 to 55 px at 7/8, 23 to 64 px at
  6/8, 23 to 77 px at 5/8. Larger lines are unaffected. At 6/8 a 40 px line is read from 30 px of source
  instead of 40.
- **No tiled second pass.** A second pass would re-decode line regions at full scale with TurboJPEG
  `tj3SetCroppingRegion`. libjpeg still entropy-decodes every MCU row above the region (skipping only the
  IDCT), so each band costs roughly half to a whole full-scale decode (1 to 3 s at 150 MP progressive) plus
  its coefficient buffer, for a gain only on 23 to 64 px lines. That breaks "decode once" for a marginal
  gain and is not built. A tiled *detector* pass for small text in large photos is a separate feature
  that would help every photo over about 20 MP, at or under the cap too (today's limit is the 1920 px
  detector input, not the decode). Not in this plan.

## 9. The original and the served original

- The original file is never written: folder-read originals stay under `source/<root>/<path>`, uploaded
  ones are stored under `store/projects/<key>/originals/<xx>/<sha256>` (9_lanes/INTERFACE.md item 7). The
  engine reads them by key and only decodes in memory.
- Downloads serve the original bytes unchanged: `send_stored_original`
  (`src/routers/curation/_derived_send.py:95-112`), phone `GET /library/phone/photos/{image_id}/original`,
  sharing `_original` (`src/routers/curation/sharing/_pictures.py:132`). Verification checks the sha256.
- `photos.width/height` record the photo's real size (section 7), so the UI, prints and statistics see
  150 MP, not 84 MP.

## 10. Memory bounds and GPU limits

- **GPU:** unchanged. A frame is never above the cap (100 MP x 3 B = 300 MB plus scratch), which the
  630 MiB profile budget already holds. Frame need of `jxUtxAAaW8k`: 7500 x 11250 x 3 = 253 MB + scratch
  `rows x widest x 12` = 11250 x 1067 x 12 = 144 MB = 397 MB. Over-cap photos never go to nvJPEG, so the
  lane sizing (26 MP, 8.1 MiB/MP/lane) and `setup-openprocessor.sh` profile numbers stay as they are.
- **Host, per over-cap decode** (reserved from `OP_FRAME_ENGINE_HOST_DECODE_MIB`, default 4096 MiB):

| Photo | Decoder working set | Output | Reserved |
|---|---|---|---|
| `BcoPi0XN2y0` progressive 4:2:0 | coefficients 1125 x 1688 x 128 + 2 x 563 x 844 x 128 = 365 MB | 279 MB | 0.64 GB |
| `jxUtxAAaW8k` progressive 4:2:0 | 1250 x 1875 x 128 + 2 x 625 x 938 x 128 = 450 MB | 253 MB | 0.70 GB |
| Samsung 200 MP baseline | strips only | 225 MB | 0.23 GB |
| Samsung 200 MP progressive 4:4:4 | 192 MP x 6 B = 1152 MB | 225 MB | 1.38 GB |
| GFX100 HEIF 10 bit | 101.8 MP x 9 B = 916 MB | 234 MB | 1.15 GB |
| 407 MP 16-bit TIFF | 407 x (6 + 3) = 3663 MB | 172 MB | 3.84 GB |
| 1 GP 8-bit PNG | 1074 x 6 = 6442 MB | 201 MB | refused `over_budget` at the default |

- With 4096 MiB the engine runs several over-cap decodes at once (about six 150 MP progressive JPEGs, or one
  407 MP TIFF) and never more than 4 GiB of decoder memory beyond today's host route. Under-cap decodes are not
  admitted here (their behaviour is unchanged; bounding them is out of scope).
- **Order, no deadlock:** frame budget permit (async, `photo/mod.rs` `admit`), then host permit (async,
  same function, only for over-cap photos), carried in the decode job; the lane drops the host permit as
  soon as `host::decode_checked` returns, before the upload. Both admissions are FIFO-fair with bounded
  waits.
- **Time (estimates to measure, section 12):** progressive 150 MP on one lane core 1 to 3 s; libheif
  about 41 ms/MP (CHANGELOG) = about 4.2 s for 102 MP; area resize single-threaded about 1 to 3 s at
  400 MP. All far inside the worker deadline (`DEADLINE_SECONDS` 120 s, `src/clients/frame_engine.py:74`).

## 11. Files

Rust, lane L1 (`native/`):

| File | Change |
|---|---|
| `frame_engine/src/scale.rs` (new) | `Scale { num, den: 8 }`, `fn reduced(w, h, cap_pixels) -> Result<Scale, &'static str>` (the ladder, `TJSCALED`), `MAX_SOURCE_PIXELS = 1 << 30`, `MAX_SOURCE_SIDE = 65_535`; unit tests with the table of section 5 |
| `frame_engine/src/lib.rs` | `mod scale; mod photo_pixels` wiring as the crate does |
| `frame_engine/src/jpeg_header.rs` | `route`: ceiling then `Cpu("large")` instead of `Refused("huge")`; parse per-component sampling factors into `JpegHeader`; tests at :450-466 updated (10001 x 10000 -> `Cpu("large")`, 65535 x 65535 -> `Refused("huge")`) |
| `frame_engine/src/host/mod.rs` | `admit(data, max_megapixels, host_budget_bytes)`: ceiling (replaces `MAX_IMAGE_PIXELS` gate), the scale, the host need; `Admitted` gains `photo_size`, `scale`, `host_need`; `decode(data, scale)`; module doc rewritten |
| `frame_engine/src/host/jpeg.rs` | `tj3SetScalingFactor`, `TJPARAM_MAXPIXELS`, `TJPARAM_MAXMEMORY` in `strict` and `lenient`; output buffer from `TJSCALED` dims |
| `frame_engine/src/host/{heic,png,formats,jp2,jxl,psd}.rs` | decoder limits from the reserve; `jp2` `reduce`; shared post-decode shrink via `branches::area::resize_area` (one helper in `host/mod.rs`, not per format) |
| `frame_engine/src/photo/source.rs` | `Source` gains `photo_size` and `scale`; `size` stays the frame (what the lanes and budget use); need/reserve on the frame |
| `frame_engine/src/photo/budget.rs` | `HostDecodeBudget` over `gpu_frame::Admission` (bytes only) next to `GpuBudget`; gauge |
| `frame_engine/src/photo/mod.rs` | `admit`: `over_budget` for a host need above the host budget, the host permit; `ordered` calls `photo_pixels::to_photo` and answers `photo_size` |
| `frame_engine/src/photo/photo_pixels.rs` (new) | the mapping of section 7 and the contract-walk test |
| `frame_engine/src/engine/gpu.rs` | `host_frame` passes the scale; drops the host permit after decode |
| `frame_engine/src/photo/fake.rs` | the fake lane takes the same path (it calls `decode_checked`) |
| `frame_engine/src/settings.rs` | `host_decode_mib`, `OP_FRAME_ENGINE_HOST_DECODE_MIB` (default 4096, 256..1,048,576), refusal text tests; doc of `max_megapixels` reworded |
| `frame_engine/src/metrics.rs` | the two metrics; `cpu_large` comes from the contract list |
| `op_engine_client/src/answer/branches.rs` | `CpuReason::Large`, `"cpu_large"` |
| `frame_engine/tests/golden_formats.rs` | header-only claims at :268-275 raised past the ceiling (40,000^2) so they stay `huge`; a 20,000^2 PNG claim with a 512 MiB host budget answers `over_budget` before any allocation |
| `frame_engine/tests/golden/host/cases.json` | `huge_png_header` (20000 x 20000, 400 MP, truncated) now admitted then `decoder`; edit the case with a one-line reason; `huge_png_bomb` stays `huge` |
| `frame_engine/src/photo/tests.rs:729`, `photo/host_tests.rs:123-124,194,277-283` | `huge` cases use a past-ceiling header; a `cpu_large` sample for the route walk |
| `frame_engine/tests/large_photo.rs` (new) | the 150 MP test (section 12) |
| `frame_engine/tests/golden/scaled/` (new) + `scripts/codegen/frame_engine_scaled_goldens.py` (new) | goldens (section 13) |

Python and contract, first commit of L1 (the shared vocabulary both lanes need):
`src/domain/decode_route.py` (`'large'` in `CPU_REASONS`), `make contracts` (regenerates
`contracts/json/frame_engine_v1.json` `decode_routes`), `tests/test_decode_route_vocabulary.py`.

Lane L2 (words and docs): `src/services/curation/ingest_gpu_decode.py:119-123` (`huge`: "it is larger
than any photo the engine decodes (over 1,073 megapixels or a side over 65,535 pixels)"; `over_budget`:
"it needs more memory than the engine's budget holds for one photo"), `tests/curation/test_ingest_gpu_decode.py:161,190`,
`tests/curation/test_open_vocab_test_route.py:102` if its words move, `env.template` (reword
`OP_FRAME_ENGINE_MAX_MEGAPIXELS`, add `OP_FRAME_ENGINE_HOST_DECODE_MIB` commented with its default),
`docs-site/docs/operations/frame-engine.mdx`, `docs-site/docs/configuration/advanced.mdx`,
`docs-site/docs/deployment/gpu-sizing.mdx`, `docs-site/docs/architecture/frame-engine-and-ingest.mdx`,
`setup-openprocessor.sh:940` comment, `CHANGELOG.md` (Unreleased, Fixed: "Photos above 100 megapixels
import"). `scripts/bench/*` mention the setting for bench runs only; leave them.

## 12. Tests (red first)

Every new test is run and seen failing on the unchanged code before the fix commit.

1. **The 150 MP test (red first, the defect itself)** - `native/frame_engine/tests/large_photo.rs`, its own
   test binary, one `#[test]` running both cases in sequence. At test time it builds, in memory, never
   committed: a 9999 x 14999 RGB buffer filled with a cheap pattern (`(x ^ y) & 0xFF` per channel) and
   one bright 400 x 400 square at a known normalised position; encodes it with `turbojpeg-sys`
   `tj3Compress8` twice, progressive 4:2:0 (`TJPARAM_PROGRESSIVE`) and baseline 4:2:0, quality 80; drops
   the RGB buffer. For each: `jpeg_header::route` + `source::decide` with the default settings admit it
   (red today: `Err("huge")`), route `cpu_progressive` / `cpu_large`, frame 7500 x 11250, photo size
   9999 x 14999; `host::decode_checked` returns 7500 x 11250 RGB; the square's centre in the frame divided
   by the frame size equals its normalised position within 1 frame pixel. Peak memory about 1.2 GB,
   a few seconds; the lane runs it once.
2. `scale.rs`: the table of section 5 exactly, the ceiling edges (65,535 / 65,536 sides; 2^30 and
   2^30 + 1 pixels), `huge` when no step fits a lowered cap, `s = 1` at and under the cap.
3. `jpeg_header` route table: baseline over the cap -> `Cpu("large")`; past the ceiling -> `Refused("huge")`.
4. `host::admit` with a tiny cap (0.01 MP) on small corpus files of every container (`tests/golden/host`,
   `golden/heic`, `golden/formats`): a reduced frame of the ladder size, the host need from the formula,
   and the frame decodes to that size. Over-cap HEIC/PNG/TIFF/JP2 are covered this way without large files.
5. Host admission: a need above the host budget is `over_budget` with no decoder call; two needs that
   together pass the budget run one after the other; the permit is released after the decode (gauge
   returns to 0).
6. `photo_pixels`: identity at `s = 1` (same bytes); `face_boxes`, `face_landmarks`, `ocr_quads` x `1/s`;
   letterbox `scale x s`; the contract walk classifies every output.
7. Flow test in `photo/host_tests.rs` (fake models): a small JPEG with cap 0.01 MP answers `ok`, `size` =
   the photo size, `decode_route` `cpu_large`; a fake detector box maps to the same normalised box as at
   full scale within one frame pixel.
8. Settings: `OP_FRAME_ENGINE_HOST_DECODE_MIB` default, range and refusal texts.
9. Python: `test_decode_route_vocabulary.py` (`cpu_large`), `test_ingest_gpu_decode.py` new words (red
   first on the old words), `tests/native/test_native_front_contract.py` unchanged and green.
10. All existing goldens (renditions, signals, area, host corpus except the one edited case, wire
    answers) pass unchanged: proof that photos at or under the cap are untouched.

## 13. Goldens

- New `scripts/codegen/frame_engine_scaled_goldens.py` (header, `--help`) writes
  `native/frame_engine/tests/golden/scaled/`: three small JPEGs made with Pillow (96 x 64 baseline 4:2:0
  with EXIF orientation 6; 80 x 60 progressive 4:4:4; 64 x 48 grey) and, for scales 1/2 and 1/4, the RGB
  Pillow produces with `Image.draft('RGB', ...)` (libjpeg `scale_denom`, accurate DCT, fancy upsampling,
  TurboJPEG's defaults too) then `ImageOps.exif_transpose`. The engine's reduced decode must equal them
  byte for byte; if the Pillow wheel's libjpeg-turbo and the engine's differ in a scaled IDCT, a maximum
  difference of 1 is allowed with the versions recorded in the JSON.
- For 7/8, 3/4, 5/8, 3/8 (which Pillow's `draft` cannot make) the golden holds the `TJSCALED` sizes and a
  PSNR floor of 38 dB against `resize_area` of the full decode.
- Non-JPEG reduced frames are `resize_area` of the full decode, already held to OpenCV by
  `tests/golden/area.json`; the test asserts the composition, not new pixels.
- `golden/host/cases.json`: the one edited case (section 11).

## 14. Verification on the stack (coordinator's wave, not a lane)

On the integration stack that owns `.claude/tmp/op-combined/` (always `docker compose -p <that name>`,
GPUs per the host rules), after the wave's suites are green:

1. Rebuild the frame engine image once from the merged tree; restart the engine.
2. Re-ingest the two failed files into a scratch library project (copy them into a fresh source folder
   under `.claude/tmp/`), plus two generated at run time into the same folder and deleted after:
   a 12000 x 16000 baseline JPEG (Samsung size) and a 12000 x 10000 PNG (non-JPEG path).
3. Check for each: ingest status ok; `photos.width/height` equal the file's (9000 x 13500,
   9999 x 14999, 12000 x 16000, 12000 x 10000); `decode_route` `cpu_progressive`, `cpu_progressive`,
   `cpu_large`, `cpu_not_jpeg`; grid, mid and preview renditions and ThumbHash exist; a frame vector,
   signals and colour rows exist; place rows from GPS exist for the two geotagged files; faces and text
   rows exist when the picture has any; `op_frame_engine_reduced_decodes_total` rose by 4; the engine log
   names scales 7/8, 6/8, 5/8, 7/8 (the PNG: 120 MP -> 7/8 = 10500 x 8750 = 91.9 MP).
4. The served original's sha256 equals the source file's (download route).
5. `preview_1600` of each against a Pillow `thumbnail` of the original: PSNR at least 35 dB; look at
   the two real previews.
6. Record per photo the engine `DECODE` stage seconds and the engine container's peak RSS
   (`docker stats` over the ingest); expect under 3 s and under 1.5 GB above idle for the 150 MP file.
   Re-run a baseline 150 MP decode at 1/2 once to record the scalar-IDCT cost of 6/8 versus 4/8; this is a
   number for the record, it does not change the rule unless 6/8 is more than twice as slow.
7. Re-ingest a handful of ordinary photos from the same set: answers byte-identical to before (route,
   size, renditions' bytes).

## 15. Lanes and order

Lane rules: `artifacts_local/plan_hub/chapters/LANE_RULES.md`. Each lane in its own worktree under
`.claude/worktrees/`, light checks only (unit and contract tests, the 150 MP test once, hooks on touched
files), one commit per concern, hooks on.

- **L1 engine (Sonnet, effort high; unsafe FFI and memory bounds).** Base: the integration branch.
  Commits in order:
  1. vocabulary: `decode_route.py` `large`, `make contracts`, `op_engine_client` `CpuReason::Large`,
     metrics label (the shared interface; L2 may branch from here);
  2. `large_photo.rs` red test (commit the failing test only if the lane's hook policy allows a red
     commit; otherwise keep it unstaged and show the red run in the report);
  3. `scale.rs` + ceiling in `jpeg_header::route` and `host::admit`;
  4. TurboJPEG scaled decode + limits;
  5. other containers: shrink helper, decoder limits, `jp2` `reduce`;
  6. host admission + setting;
  7. `photo_pixels` answer mapping;
  8. goldens script and goldens, edited host case, test updates.
  Report: the red then green runs, the measured time and peak of test 1, any deviation asked first.
- **L2 words and docs (Sonnet, effort medium).** Branches from L1 commit 1 (it names
  `OP_FRAME_ENGINE_HOST_DECODE_MIB`, which the docs check accepts only once code reads it; if L1 commit 6
  is not merged yet, L2's docs commit waits for it, or L2 rebases onto L1 after commit 6). Python words +
  tests, env.template, the four docs-site pages, installer comment, CHANGELOG.
- **Coordinator:** review and merge L1 then L2 (`--no-ff`), one wave: `cargo test` for the workspace,
  offline pytest, `pre-commit run --all-files`, `make contracts-check`, then section 14 on the stack.
  Reds go back to one lane.

## 16. Standards applied and how they are checked

- Rust (`rules/rust.md`): fmt, clippy, cargo-deny in hooks; no new crate (reuse `turbojpeg-sys`,
  `jpeg2k`, `area.rs`, `gpu_frame::Admission`); every `unsafe` block has a SAFETY note (existing pattern
  in `host/jpeg.rs`).
- Python: ruff, mypy hooks; wire contract regenerated in the same commit (pre-commit contract-drift hook).
- Fail closed: ceiling and host budget refuse before any allocation; decoder limits mirror the reserve.
- No dead code or shims: the Pillow `MAX_IMAGE_PIXELS` gate and its comments are deleted, not kept
  beside the ceiling.
- Docs vs code: `scripts/docs/check_docs_vs_code.py` (routes, `OP_*` names, links) in L2.
- Database: no schema change; `photos.decode_route` is `text` with no check list
  (`native/op_db/schema/head.sql:3938`).
- Review question for the merge: is every pixel-unit output mapped (the contract walk), and does any
  photo at or under the cap answer differently (it must not).

## 17. Out of scope

- A tiled OCR detector pass for small text in large photos (section 8).
- Bounding host memory of under-cap host decodes (unchanged behaviour).
- nvJPEG hardware-backend scaling on A100-class cards.
- Streaming row-band decode for PNG/TIFF (section 6), unless a real library hits `over_budget`.

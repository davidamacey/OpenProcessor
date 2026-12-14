# Large photo decode plan: every valid photo above 100 MP imports

Status: built and merged (lanes L1 and L2). The `large_photo` engine test exists (`engine/crates/frame_engine/tests/large_photo.rs`); its run and the section 14 stack check wait for the test round (checked 14 Dec 2026, `int/v080` at `b426208575`). Revised 2026-12-04 after an independent review (answers in section 18), against
`int/consolidate` at `f5725c081`. Planner: read only, no code changed. Owner decisions needed: **none**.
The defaults below follow the documented library limits and are named so they can be changed later.

## 1. The user's job and the defect

A person imports photos from a modern phone or camera. Some have 100 to 200 megapixels or more:
- Samsung's 200 MP mode (12000 x 16000, JPEG);
- Panasonic high-resolution mode (16736 x 11168, 187 MP JPEG);
- Fujifilm GFX100 HEIF (11648 x 8736, 101.8 MP, just over today's cap);
- pixel-shift TIFFs (23296 x 17472, 407 MP);
- stitched panoramas.

Every valid photo must import with its thumbnails, embeddings, faces, text, signals and colours, and its
original must stay untouched.

Today the frame engine refuses any photo above `OP_FRAME_ENGINE_MAX_MEGAPIXELS` (100) as `huge`. Ingest
stores it as `decode_failed` with "it has more pixels than the engine accepts"
(`src/services/curation/ingest_gpu_decode.py:119-123`). In the ch9 places test set (`geo2k`), two valid
geotagged JPEGs failed this way. Both are **progressive** JPEGs, 4:2:0, with an ICC profile and no
orientation tag (read with Pillow on 2026-12-04):

| File | Size | MP | Route today | Where refused |
|---|---|---|---|---|
| `BcoPi0XN2y0.jpg` (7.9 MB) | 9000 x 13500 | 121.5 | `cpu_progressive` | `host::admit`, `max_megapixels` |
| `jxUtxAAaW8k.jpg` (13.7 MB) | 9999 x 14999 | 150.0 | `cpu_progressive` | `host::admit`, `max_megapixels` |

## 2. Why the cap exists (keep the protection, change the answer)

- **Origin.** `edb30be266` (2026-10-12, "GPU front end that decodes each photo once on the GPU") added
  `MAX_MEGAPIXELS=100` to the Triton GPU front end's `route()`. A photo above it returned `huge` and
  **took the API's CPU path** (Pillow). Pillow's own bomb guard then refused only above
  `2 x Image.MAX_IMAGE_PIXELS` = 178.96 MP. So 100 MP was a *GPU route gate*, never a refusal.
- **Regression.** The API stopped decoding on 2026-11-15 (CHANGELOG: "the API no longer decodes photos";
  native host route `248ddb64b`). The fallback went away and `huge` became a hard refusal.
  - The host route ported the gate unchanged: past 2 x Pillow's limit, and past `max_megapixels`
    (`engine/crates/frame_engine/src/host/mod.rs:221-237`).
  - `jpeg_header::route` refuses a baseline JPEG above the cap (`engine/crates/frame_engine/src/jpeg_header.rs:337-345`).
- **What it protects. These are still true, so keep them:**
  1. *GPU memory.* nvJPEG's per-lane device buffers only grow to the largest photo a lane has decoded.
     They sit outside `OP_FRAME_ENGINE_POOL_MIB` (`engine/crates/gpu_frame/src/budget.rs:7-18`).
     - Measured: 5,305,587,712 B over 24 lanes with a 26 MP largest photo, about 8.1 MiB per megapixel
       per lane (`engine/crates/frame_engine/src/lane_budget.rs:7-20`).
     - A 150 MP photo on nvJPEG would pin about 1.19 GiB per lane, about 28.5 GiB over 24 lanes, for good.
  2. *The frame budget.* `minimal`, `small` and `standard` write `OP_FRAME_ENGINE_BUDGET_MIB` 630 and a
     pool cap of 727 MiB. That is sized to hold exactly one 100 MP frame (commit `3108fc43c`;
     `setup-openprocessor.sh` `_frame_engine_sizes_for_profile`).
  3. *Decompression bombs.* A 45-byte PNG can claim 60000 x 60000
     (`engine/crates/frame_engine/tests/golden/host/huge_png_bomb.png`).

**Rule kept:** no frame larger than the cap ever reaches the card or the frame budget.

**Rule changed:** a photo larger than the cap is decoded once, *reduced* to fit under it, instead of being
refused. A separate absolute ceiling still refuses bombs.

## 3. Prior art and documentation consulted

- **libjpeg-turbo / TurboJPEG 3.** Read in the vendored source of `turbojpeg-sys` 1.2.0 (libjpeg-turbo
  3.1.0); the engine image links 3.1.2 (`docker/frame-engine/Dockerfile:17`).
  - `tj3SetScalingFactor` takes only an exact entry of the library's table (`src/turbojpeg.c:183-200`,
    checked at `:1995-2000`, otherwise "Unsupported scaling factor"). The table, as reported by
    `tj3GetScalingFactors`: 2/1, 15/8, 7/4, 13/8, 3/2, 11/8, 5/4, 9/8, 1/1, **7/8, 3/4, 5/8, 1/2, 3/8,
    1/4, 1/8**.
  - The scaled size is `TJSCALED(dim, sf)` = ceil(dim x num / denom). `TJPARAM_FASTDCT` is ignored when
    scaling (doc of `tj3SetScalingFactor`). README: only 1/4 and 1/2 are SIMD-accelerated (`jddctmgr.c`
    also has a SIMD 6x6).
  - `TJPARAM_MAXPIXELS` (an `int`) refuses a source with more pixels. `TJPARAM_MAXMEMORY` (MB, `int`,
    0 = no limit, `turbojpeg.c:791`) caps libjpeg's pool. `TJPARAM_SCANLIMIT` caps progressive scans "to
    guard against an exploit of the progressive JPEG format" (bindings doc).
  - Multi-scan files keep a whole-image coefficient buffer. `jdinput.c:153-154` says
    `has_multiple_scans` is true when `comps_in_scan < num_components` *or* the file is progressive.
    `jdcoefct.c:835-860` allocates per component `jround_up(width_in_blocks, h_samp)` x
    `jround_up(height_in_blocks, v_samp)` blocks of 128 bytes.
  - Every pool allocation counts against `max_memory_to_use` (`jmemmgr.c:747`, `jmemnobs.c:69-71`). Past
    it the no-backing-store build fails with `JERR_NO_BACKING_STORE` (`jmemmgr.c:759-775`,
    `jmemnobs.c:91`).
  - `JPEG_MAX_DIMENSION` is 65500 (`jmorecfg.h:157`).
  - Docs: <https://libjpeg-turbo.org/Documentation/Documentation>.
- **nvJPEG** (<https://docs.nvidia.com/cuda/nvjpeg/index.html>).
  - `nvjpegDecodeParamsSetScaleFactor` "is currently supported only when nvJPEG decoder handle is created
    using NVJPEG_BACKEND_HARDWARE". The hardware decoder is on A100, A30, Hopper, Ada, Blackwell and
    Jetson Thor (section 1.5). The RTX A6000 and RTX 3080 Ti (GA102) have none, and the engine uses
    `GPU_HYBRID` then `HYBRID`.
  - `nvjpegDecodeParamsSetROI` is not supported on the hardware backend. Elsewhere it decodes a
    full-resolution window, so it cannot reduce a whole frame cheaply.
  - The docs state no decode dimension limit.
  - Conclusion: no GPU reduced decode on our cards. Reduced decodes run on the host route.
- **libvips** (<https://www.libvips.org/API/current/ctor.Image.jpegload.html>, `how-it-opens-files.html`,
  `ctor.Image.thumbnail.html`).
  - `jpegload shrink` 1, 2, 4, 8 is "very much faster than decompressing the whole image and then
    shrinking later".
  - `thumbnail` uses shrink-on-load first.
  - Formats without it are fully decompressed ("unavoidable for many file formats"), large ones to a disc
    file.
- **Immich** (upstream repository, commit `a51a43856`).
  - `server/src/repositories/media.repository.ts:253-257` opens every image with sharp
    `limitInputPixels: false, unlimited: true`: no pixel cap and no bomb guard.
  - `decodeImage` decodes to a raw full-size bitmap and only then resizes (`:170-173`, `:243-250`). One
    decode feeds the preview and the thumbnail (`server/src/services/media.service.ts:267-297`).
  - We keep "one decode feeds every output", and do better on memory and bombs.
- **Other decoders in the engine** (`engine/crates/frame_engine/Cargo.toml`):
  - `libheif-rs` 3.0.0: no tile-decode API; `SecurityLimits::set_max_image_size_pixels` and
    `set_max_total_memory`; the default pixel limit is 32768^2 = 2^30.
  - `jpeg2k` 0.11.0 over `openjp2` 0.7.2: `DecodeParameters::reduce(r)`, "Reduce the decoded image by a
    factor of 2^reduce", and `max_mem_alloc`.
  - `png` 0.18.1 (`Limits`, `Reader::output_buffer_size`).
  - `image` 0.25.10 (`Limits`, `ImageDecoder::total_bytes`).
  - `tiff` 0.11.3 (`Limits`).
  - `jxl-oxide` 0.12.6.
  - `resvg`: SVG is already rasterised at `RASTER_SIDE` 1600 (`host/svg.rs:34`).
  - Only JPEG and JPEG 2000 have a reduced decode.
- **Existing engine code reused, not re-written:**
  - the host area resize, a port of OpenCV 5.0.0 `INTER_AREA` (`engine/crates/frame_engine/src/branches/area.rs`
    `resize_area`, golden `tests/golden/area.json`);
  - `kernels::orient_host`;
  - the fair count-and-bytes admission `gpu_frame::Admission` (`engine/crates/gpu_frame/src/budget.rs:222-300`;
    `NeverFits` and `Overload` are distinct).
  - No new crate.

## 4. What each output needs as input

Every output is cut from the one upright frame. Under the rule below, the frame of an over-cap photo is at
least 1/4 of each side and at most 100 MP. Its long edge is therefore about 6,700 px or more for any photo
up to the ceiling (a 711 MP square photo at 1/4 is 6,670 px).

| Output | Input it is made at | Source |
|---|---|---|
| Detector (YOLO11, YOLO26) | 640 x 640 letterbox | `models/*_trt/config.pbtxt` `dims: [3, 640, 640]` |
| Faces (SCRFD) | 640 letterbox; ArcFace aligned to 112 x 112 from the frame | `src/services/engine_inference.py:80`, `branches/faces/align.rs:16` |
| Frame and crop embeddings | squares of 224 to 336 | plan `embed.size`, `crop_embed.size` |
| Signals (blur, exposure) and colour counts | the picture at a 2,048 px long edge | `branches/signals.rs:34` |
| Renditions | `grid_360`, `mid_720`, `preview_1600`; ThumbHash at 100 | `src/domain/derived_keys.py` `RENDITIONS`, `branches/derivatives.rs:43` |
| OCR detector | `det_limit` `min`, `det_side` 736, `det_max_side` 1920 | `engine_inference.py:82,222-224`, `frame_engine_wire.py:752` |
| OCR recogniser | each line warped from the frame to height 48 | `branches/ocr/lines.rs:15` |
| Inline crops | the box at frame resolution; `OP_FRAME_ENGINE_CROP_MAX_SIDE` defaults to 0, no cap | `settings.rs:189` |
| Cut variants (editor zoom) | up to 8192 on the long side, never enlarged | `photo/derived_files.rs:23-27` |

The "decode once, by content" rule is kept: one decode, one frame, all branches.

## 5. The rule

`cap` = `OP_FRAME_ENGINE_MAX_MEGAPIXELS` x 10^6 pixels (default 100 MP). Its meaning changes from "largest
photo decoded" to **"largest frame the engine holds"**.

1. **Hard ceiling (bomb guard).** Checked from the header before any allocation:
   - more than **2^30 = 1,073,741,824 pixels**, any format, answers `huge` (libheif's default
     `max_image_size_pixels`);
   - a JPEG side over **65,500** answers `huge` (`JPEG_MAX_DIMENSION`).

   Other containers get no side ceiling, so a 100,000 x 5,000 panorama imports. Each decoder keeps its own
   format limit (WebP 16,383, for example). These are constants, not settings. They replace the ported
   Pillow gate (178.96 MP), which would refuse Samsung's 192 MP photo.
2. **At or under the cap:** same route, same decode, same pixels, same answers. The two exceptions:
   - host-route decodes now wait on the host budget (rule 4);
   - a progressive JPEG with more than `TJPARAM_SCANLIMIT` 500 scans is refused as `decoder`. Real
     encoders write tens of scans at most; libjpeg's default progressive script writes 10.
3. **Above the cap and under the ceiling:** the photo is decoded once on the host route at scale `s`.
   - `s` is the largest entry of `tj3GetScalingFactors` that is at most 1 and gives
     `TJSCALED(w, s) x TJSCALED(h, s) <= cap`.
   - The ladder is read once at start from the library and kept in lowest terms (7/8, 3/4, 5/8, 1/2,
     3/8, 1/4, 1/8). It is never built as `M/8`: 6/8, 4/8 and 2/8 are not in the table.
   - The same `s` and the same `TJSCALED` sizes are the target for every container.
   - If no entry fits (only possible with a lowered cap), `huge`.
4. **Host memory.** Every host-route decode, under or over the cap, reserves its need before it starts
   from one new host admission (`HostDecodeBudget`, a `gpu_frame::Admission`, bytes only).
   - The need formula is in section 6.
   - The budget is `OP_FRAME_ENGINE_HOST_DECODE_MIB`. Default: the larger of the floor and
     min(8192, a quarter of the memory the engine can use). That memory is the cgroup `memory.max` when
     it is a number, else `MemAvailable` (procfs), read once at start, as `lanes` is derived from cores.
   - The **floor** is the need of the most expensive container path for a photo of exactly `cap` pixels
     with a file of `OP_FRAME_ENGINE_MAX_MESSAGE_MIB`. About 2.5 GiB at the defaults; the code computes it
     from the same table.
   - A set value below the floor refuses the start, naming the floor. So no photo that imports today can
     be refused by the new budget.
   - A need above the whole budget answers `over_budget` (refused), and the engine logs at warn level
     "host decode needs N MiB, `OP_FRAME_ENGINE_HOST_DECODE_MIB` is M".
   - A wait that runs out answers the retryable overload the frame budget answers today.
   - The one nvJPEG-refused fallback (`engine/gpu.rs:458-461`) runs inside the lane and cannot wait. It
     stays at scale 1, under the cap, unadmitted, as today (a stated limit in section 17).
5. **Decoder limits equal the reserve.** Every decoder gets the photo's whole reserve as its own limit, so
   the estimate and the allocation cannot drift apart:
   - `TJPARAM_MAXMEMORY` = ceil(reserve / MiB), at least 1;
   - libheif `max_total_memory`, `png::Limits.bytes`, `image::Limits.max_alloc`,
     `tiff::Limits.decoding_buffer_size` and `intermediate_buffer_size`, openjp2 `max_mem_alloc`.

   This replaces today's unlimited settings: `host/png.rs:128`, `host/formats.rs:31,110`, and the fixed
   `4 << 30` at `host/jp2.rs:28` and `host/jxl.rs:38`. The reserve always exceeds libjpeg's own pool
   (coefficients plus a few MB of row buffers), because it also counts the output and the file.
6. **Order and deadline.** One deadline (`now + OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`) covers both waits.
   - The host permit is taken first, then the frame budget permit. Host RAM held while waiting for the
     card is cheaper than the card held idle while waiting for RAM; on the small profiles the card holds
     one photo.
   - No deadlock: a photo that holds both never asks for more.
   - The host permit rides in a new `DecodeJob` field and is dropped by the lane after
     `copy_from_host`, when the host frame `Vec` is dropped (`engine/gpu.rs:412-425`). It is not dropped
     when `decode_checked` returns.
7. **The answer is in the photo's pixels** (section 7). `size` is the photo's upright size. The
   pixel-unit outputs are mapped from frame pixels to photo pixels per axis. Python and the database learn
   no new coordinate space.
8. **New route reason `cpu_over_cap`.** A baseline JPEG above the cap (today `Refused("huge")`) now
   routes to the host as `cpu_over_cap`. Every other over-cap photo keeps its existing reason
   (`cpu_progressive`, `cpu_not_jpeg`, ...). The name avoids the preview rate bucket `gpu_large`
   (`src/services/curation/bulk_ingest/preflight_rates.py:28`).

Scale for real sizes (cap 100 MP):

| Photo | MP | `s` | Frame | Frame MP |
|---|---|---|---|---|
| 9000 x 13500 (`BcoPi0XN2y0`) | 121.5 | 7/8 | 7875 x 11813 | 93.0 |
| 9999 x 14999 (`jxUtxAAaW8k`) | 150.0 | 3/4 | 7500 x 11250 | 84.4 |
| 11648 x 8736 (GFX100 HEIF) | 101.8 | 7/8 | 10192 x 7644 | 77.9 |
| 12000 x 16000 (Samsung 200 MP) | 192.0 | 5/8 | 7500 x 10000 | 75.0 |
| 16736 x 11168 (Panasonic high-res) | 186.9 | 5/8 | 10460 x 6980 | 73.0 |
| 23296 x 17472 (pixel-shift TIFF) | 407.0 | 3/8 | 8736 x 6552 | 57.2 |
| 40000 x 26000 (panorama) | 1040 | 1/4 | 10000 x 6500 | 65.0 |
| 60000 x 60000 (bomb PNG) | 3600 | - | refused `huge` | - |

Why the largest entry and not only 1/2 or 1/4: it keeps the most detail the cap allows. The 7/8, 5/8 and
3/8 IDCTs are scalar C, but Huffman decoding is the same at every scale and dominates a progressive
decode. The difference is measured in section 14, not assumed.

## 6. Per format: the reduced decode and the host need

**Need (bytes)** = encoded file length + the decode path's peak + the frame `Wf x Hf x 3`
+ another `Wf x Hf x 3` when `reorients(tag)` (`orient_host` allocates a second buffer,
`kernels.rs:567-579`).

`W x H` is the source size, `Wf x Hf` the frame. The path peaks below are upper bounds read from the code.

**The lane measures them.** A test binary with a counting `#[global_allocator]` decodes one small corpus
file per path. It asserts:
- each estimate is at least the measured peak;
- each estimate is at most 1.5 x the measured peak.

The bytes-per-pixel constants live next to the formula in `host/need.rs`.

| Container, path (`host/mod.rs` `Container`) | Reduced decode | Path peak |
|---|---|---|
| JPEG, one scan with all components (strict or lenient) | `tj3SetScalingFactor(s)` in `strict` and `lenient` (`host/jpeg.rs`); `MAXPIXELS` 2^30; output at `TJSCALED` size. Strip-based. | 0 beyond the frame (libjpeg row buffers are inside `MAXMEMORY`) |
| JPEG CMYK/YCCK (lenient) | same | `Wf x Hf x 4` (CMYK buffer before `cmyk_to_rgb`) |
| JPEG progressive, or a scan with fewer components than the frame | same; whole-image coefficients | coefficients by the `jdcoefct.c` formula, from the SOF sampling factors |
| JPEG 2000 | `reduce(r)`, `r` = largest with `2^-r >= s`, capped at the codestream's decomposition levels (COD `SPcod`); then `resize_area` to the target | `(W/2^r) x (H/2^r) x 4 x components` (openjp2 `i32` samples) + 3 B/px RGB |
| SVG | nothing: always rasterised at 1600 | none |
| HEIC, HEIF, AVIF (libheif) | full decode (libheif decodes grid tiles into one image; the binding has no tile API), then `resize_area` | `W x H x 9`: YCbCr planes up to 3 B/px at 10 bit, libheif's interleaved RGB 3, the engine's copy 3; measured |
| PNG 8-bit | full decode, mode conversion (`modes.rs`), then `resize_area` | `output_buffer_size()` + `W x H x 3` |
| PNG 16-bit | same | `output_buffer_size()` x 2 (`wide: Vec<u16>`, `host/png.rs:~175-181`) + `W x H x 3`; 19 B/px for RGBA |
| TIFF CMYK (`tiff` crate) | same | decoded samples (8 B/px at 16 bit) + `W x H x 4` mapped + `W x H x 3` |
| TIFF, WebP, GIF, BMP (`image` crate) | same | `ImageDecoder::total_bytes()` + `W x H x 3` (measured for a crate-side copy) |
| PSD, JPEG XL | same | measured; bound 4 B per sample (`jxl-oxide` renders `f32`) x channels + 3 B/px |

Notes:
- `jpeg_header` gains the per-component sampling factors (SOF) and `Ns` of the first SOS, so "one scan
  with all components" is known from the header (`jdinput.c:153-154`).
- Orientation is applied after the reduction, so there are fewer pixels to move. The colour step (the ICC
  table on the card after upload) is unchanged.
- `host::decode_checked` compares the decoded size with the reduced upright size from `admit`.
- libheif limits are set inside `heic::open()`, because `probe`, `profile` and `decode` each open a
  context.
- **File-read limit.** Every photo is read whole into memory. Today the largest file is
  `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` (default 256, range up to 2047; `engine/mod.rs:139-143`); a larger
  file answers `too_large` (`photo/read/mod.rs:205`).
  - Phone and camera JPEG and HEIF files of 100 to 200 MP are 15 to 60 MB and pass.
  - A 407 MP 16-bit TIFF is about 2.4 GB uncompressed. It is refused at any setting; compressed (about
    1.2 GB) it needs the setting raised, which holds that many bytes in RAM per photo in flight. That is
    a stated limit (section 17), written in the docs and in the refusal words.
- Not built: streaming row-band shrinking for PNG/TIFF (memory = one band). It is the next step if a
  real library hits `over_budget`.
- Later, and only on measured evidence: nvJPEG hardware-backend scaling on A100-class cards.

## 7. What each derived output gets, and the answer's coordinates

The engine keeps computing in frame pixels internally. At one place, `ordered()` in
`engine/crates/frame_engine/src/photo/mod.rs:579-604`, a new `photo_pixels::to_photo(outputs, photo, frame)` maps
the outputs. Every answer passes through it once (`:535`); `derived` outputs are appended after it.
- At `photo == frame` it returns the tensors untouched, so every answer of a photo at or under the cap is
  byte-identical.
- Ratios are per axis on the upright sizes: `rx = photo_w / frame_w`, `ry = photo_h / frame_h`.
  `TJSCALED` rounds up, so these differ from `1/s` by up to one frame pixel at the far edge.

Three classes of output; a test walks every name in `contracts/json/frame_engine_v1.json` and requires
each to be in exactly one:

| Class | Outputs | Mapping |
|---|---|---|
| Pixel-unit | `size` | the photo's upright size |
| | `face_boxes`, `face_landmarks`, `ocr_quads` | x by `rx`, y by `ry` |
| | `letterbox`, `det_letterbox` `[scale, pad_w, pad_h]` | `scale x frame_long / photo_long`; pads unchanged; a zero row stays zero |
| | `det_boxes` | none: they are in letterbox pixels and follow the letterbox |
| Unit-free tensors | scores, classes, `det_source`, embeddings, `crop_embedded`, `face_embedded`, `blur_sums`, `face_blur_sums`, `face_overflow`, `ocr_scores`, `ocr_char_min`, `ocr_det_scores`, `ocr_overflow`, `region_*` (normalised to the given box), `quality_sums`, `colour_counts` | unchanged |
| Bytes | `status`, `decode_route`, `branch_status`, `detector_errors`, `ocr_texts`, `crop_jpegs`, `derivative_jpegs`, `derived_names`, `thumbhash` | unchanged |

The letterbox scale is `640 / frame_long`, so the new scale equals `640 / photo_long`. That is exactly
the letterbox of the photo itself: the long axis is exact. On the short axis the error is under one
frame pixel (under 1.6 photo px at 5/8). One letterbox pixel is about 23 photo px in a 15,000 px photo,
so this is far below the detector's own precision.

Python then:
- normalises by the answer `size` (`engine_inference.py:560-575, 606-611`; `ingest_library.py:219-221`);
- applies `(l - pad) / scale` (`src/utils/affine.py:60-63`).

No Python code changes. Request inputs `boxes` and `cuts` are normalised (`wire/request.rs`,
`wire/derived.rs`); none is in pixels.

What the user gets:
- `photos.width/height` are the real photo's (for example 9999 x 14999).
- Face `side_px` and `yaw_deg` are in photo pixels.
- Renditions and ThumbHash are the same sizes as before, with at most `1/s` less source detail; this is
  invisible at 360 to 1600 px.
- Inline crops are `s` times smaller on each side than an unreduced decode would give, because the crop
  side cap defaults to 0. Crop embeddings read 224 to 336 squares and are unaffected. A person viewing a
  crop at full size sees the frame's resolution.
- Cut variants of up to 8192 on the long side are never enlarged. A zoom on a reduced photo tops out at
  the frame, about 6,700 px or more on the long side.
- `blur_sums`, `face_blur_sums`, `box_var` and `face_sharpness` (`quality_signals.py:103-119`) are
  measured on the frame, which reads sharper per pixel. A box on a reduced photo is not comparable with
  one on an unreduced photo of the same scene. The same is already true between a 12 MP and a 48 MP
  photo. Signals use the fixed 2,048 px picture, so the library keeps one scale.
- The original is served unchanged (section 9).

No new wire output: nothing would read a `decode_scale`.

The engine adds two metrics:
- `op_frame_engine_reduced_decodes_total{container}`;
- `op_frame_engine_host_decode_bytes_in_use`.

Both get a row in `docs-site/docs/operations/monitoring.mdx` and a `native_only` entry with a reason in
`engine/crates/frame_engine/tests/golden/metrics_families.json`. The engine logs `s` at debug level.

## 8. OCR at reduced scale

- **Detection loses nothing.** The detector input is capped at 1920 px on the long side whatever the frame
  (`det_max_side`). Every over-cap frame is longer than 1920. The smallest line found (`db.rs` `MIN_SIZE`
  3 px in the map) is about 3 x 15000 / 1920 = 23 px tall in a 15,000 px photo, before and after.
- **Recognition loses a little on small lines.** Lines are warped from the frame to height 48. A line `H`
  px tall in the photo is `s x H` in the frame. Lines between 23 px and `48 / s` px are read from fewer
  source pixels than before:

  | Scale | Lines affected |
  |---|---|
  | 7/8 | 23 to 55 px |
  | 3/4 | 23 to 64 px |
  | 5/8 | 23 to 77 px |
  | 3/8 | 23 to 128 px |
  | 1/4 (photos over about 711 MP) | 23 to 192 px |

  Larger lines are unaffected.
- **No tiled second pass.** It would re-decode line regions at full scale with `tj3SetCroppingRegion`.
  - libjpeg still entropy-decodes every MCU row above the region; only the IDCT is skipped. Each band
    costs half to a whole full-scale decode (1 to 3 s at 150 MP progressive) plus its coefficient
    buffer.
  - The gain is limited to lines of 23 to 64 px at the common scales.
  - It breaks "decode once" and is not built.
  - A tiled *detector* pass for small text in large photos is a separate feature. It would help every
    photo over about 20 MP, under the cap too, because the limit today is the 1920 px detector input, not
    the decode.

## 9. The original and the served original

- The original file is never written.
  - Folder-read originals stay under `source/<root>/<path>`.
  - Uploaded ones are under `store/projects/<key>/originals/<xx>/<sha256>` (`src/services/erasure/files.py`).
  - The engine reads them by key and decodes only in memory.
- Downloads serve the original bytes unchanged:
  - `send_stored_original` (`src/routers/curation/_derived_send.py:95-112`);
  - phone `GET /library/phone/photos/{image_id}/original`;
  - sharing `_original` (`src/routers/curation/sharing/_pictures.py:132`).

  Verification checks the sha256.
- `photos.width/height` record the photo's real size, so the UI, prints and statistics see 150 MP, not
  84 MP.

## 10. Memory bounds and GPU limits

**GPU: unchanged.**
- A frame is never above the cap. A square 100 MP frame is 300 MB plus about 192 MB of resample scratch,
  which the 630 MiB profile budget holds.
- For `jxUtxAAaW8k`: 7500 x 11250 x 3 = 253 MB, plus scratch 11250 x 1067 x 12 = 144 MB, total 397 MB.
- Over-cap photos never go to nvJPEG, so the lane sizing (26 MP, 8.1 MiB/MP/lane) and the installer's
  profile numbers stay as they are.

**Host need per decode** (section 6 formula, upper bounds before measurement):

| Photo | File | Path peak | Frame (+ orient copy) | Need |
|---|---|---|---|---|
| `BcoPi0XN2y0` progressive 4:2:0 | 8 MB | coefficients 365 MB | 279 MB | 0.65 GB |
| `jxUtxAAaW8k` progressive 4:2:0 | 14 MB | 450 MB | 253 MB | 0.72 GB |
| Samsung 200 MP baseline, orientation 6 | ~40 MB | 0 | 225 + 225 MB | 0.49 GB |
| Samsung 200 MP progressive 4:4:4, orientation 6 | ~40 MB | 1152 MB | 225 + 225 MB | 1.64 GB |
| GFX100 HEIF 10 bit (arrives upright) | ~30 MB | 916 MB | 234 MB | 1.18 GB |
| 100 MP 16-bit RGBA PNG at the cap (the floor's path) | 256 MiB (max file) | 1.9 GB | 300 + 300 MB | 2.7 GB |
| 407 MP 16-bit TIFF, compressed, read limit raised | ~1.2 GB | 3663 MB | 172 MB | 5.0 GB: needs a budget of 5 GB or more |
| 1 GP 8-bit PNG | over the read limit | - | - | `too_large` |

Budget at the defaults:
- On a large host: 8192 MiB. About eleven 150 MP progressive JPEGs decode at once (with the `full`
  profile's 16 workers, `setup-openprocessor.sh` `_frame_engine_sizes_for_profile`).
- On a 16 GB machine: the floor, about 2.5 to 2.8 GiB. The non-`full` profiles run one worker
  (`64 727 630 1 1`), so one photo decodes at a time, as today.

The budget is not a reservation of RAM; it is a ceiling on concurrent decoder memory. Before this change
there was none.

**Time (estimates, measured in section 14):**
- progressive 150 MP on one lane core: 1 to 3 s;
- libheif: about 41 ms/MP (CHANGELOG), about 4.2 s for 102 MP;
- single-threaded area resize: 1 to 3 s at 400 MP.

All are well inside the worker deadline (`DEADLINE_SECONDS` 120 s, `src/clients/frame_engine.py:74`).

## 11. Files

Rust, lane L1 (`engine/`):

| File | Change |
|---|---|
| `frame_engine/src/scale.rs` (new) | `Scale { num, denom }` in lowest terms; the ladder from `tj3GetScalingFactors` (entries `<= 1/1`, largest first); `fn reduced(w, h, cap_pixels)`; `MAX_SOURCE_PIXELS = 1 << 30`, `JPEG_MAX_SIDE = 65_500`; tests: the section 5 table, every ladder entry is in the library table, ceiling edges |
| `frame_engine/src/host/need.rs` (new) | the need formula and bytes-per-pixel table of section 6; the floor; the counting-allocator test lives in `tests/host_need.rs` (new) |
| `frame_engine/src/lib.rs` | module wiring |
| `frame_engine/src/jpeg_header.rs` | `route`: ceiling, then `Cpu("over_cap")` instead of `Refused("huge")`; SOF sampling factors and first SOS `Ns` into `JpegHeader`; tests at `:450-466` updated |
| `frame_engine/src/host/mod.rs` | `admit(data, max_megapixels, file_len)` returns `Admitted { size (frame upright), stored, photo_size, scale, need, icc }`; the Pillow `MAX_IMAGE_PIXELS` gate deleted; `decode(data, scale)`; the shared post-decode shrink helper over `branches::area::resize_area`; module doc rewritten |
| `frame_engine/src/host/jpeg.rs` | scaling, `MAXPIXELS`, `MAXMEMORY`, `SCANLIMIT` 500 in `strict` and `lenient`; output from `TJSCALED` |
| `frame_engine/src/host/{heic,png,formats,jp2,jxl,psd}.rs` | limits from the reserve (`heic::open`); `jp2` `reduce` with the level cap; the shrink helper call; `png.rs:232` test call |
| `frame_engine/src/photo/source.rs` | `Source` gains `photo_size`, `scale`, `host_need`; frame budget need/reserve on the frame |
| `frame_engine/src/photo/budget.rs` | `HostDecodeBudget` over `gpu_frame::Admission`; gauge |
| `frame_engine/src/photo/mod.rs` | `admit`: one deadline, host permit first (`over_budget` on `NeverFits`, warn log with the cause), then the frame permit; `ordered` calls `photo_pixels::to_photo` |
| `frame_engine/src/photo/device.rs` | `DecodeJob` gains `host_hold: Option<Box<dyn Send + Sync>>` |
| `frame_engine/src/photo/photo_pixels.rs` (new) | the mapping of section 7 and the three-class contract walk |
| `frame_engine/src/engine/gpu.rs` | `host_frame` passes the scale and drops `host_hold` after `copy_from_host` |
| `frame_engine/src/engine/mod.rs` | build `HostDecodeBudget` from settings |
| `frame_engine/src/photo/fake.rs` | the fake lane takes the same path (it calls `decode_checked`) and drops `host_hold` |
| `frame_engine/src/stub_picture.rs:96`, `frame_engine/tests/stub_picture.rs:172` | `host::decode(data, Scale::ONE)` |
| `frame_engine/src/settings.rs` | `host_decode_mib: Option<u32>` (`OP_FRAME_ENGINE_HOST_DECODE_MIB`, 256..1,048,576, unset = derived); the range table at `:655-667`; refusal text tests; `max_megapixels` doc reworded |
| `frame_engine/src/metrics.rs` | the two metrics; `cpu_over_cap` comes from the contract |
| `frame_engine/tests/golden/metrics_families.json`, `tests/parity_metrics.rs` | `native_only` entries with reasons; a sample of each labelled family in `used()` |
| `op_engine_client/src/answer/branches.rs:119` | `CpuReason::OverCap`, the `ALL` array from 8 to 9 entries |
| `frame_engine/src/photo/host_tests.rs:123-124,194,262-293` | `huge` cases use a past-ceiling header; a `cpu_over_cap` sample for the route walk |
| `frame_engine/src/photo/tests.rs:729` | `huge` with a past-ceiling header |
| `frame_engine/tests/golden_host.rs:50-54`, `golden_heic.rs:57,71,112`, `host_jpeg_extraneous.rs:21-22`, `host_tiff_sinar.rs:50-51` | the new `admit` signature |
| `frame_engine/tests/golden_formats.rs:268-275` | header-only claims raised past the ceiling (40,000^2) so they stay `huge`; a 20,000^2 PNG claim with a budget of 256 MiB answers `over_budget` before any allocation |
| `frame_engine/tests/golden_jpeg_header.rs:123-135`, `tests/golden/jpeg_header.json` | regenerated (section 13); `cpu:over_cap` joins the seen list |
| `frame_engine/tests/golden/host/cases.json` | regenerated size-rule fields (section 13) |
| `frame_engine/tests/reduced_decode.rs` (new) | the lane-size tests (section 12, item 1) |
| `frame_engine/tests/large_photo.rs` (new) | the 150 MP test, `#[ignore = "owed to the sweep: ..."]` |
| `frame_engine/tests/golden/scaled/` (new) | goldens (section 13) |

Scripts (L1):
- `scripts/codegen/frame_engine_size_rule_goldens.py` (new): the size-rule oracle and golden rewriter
  (section 13), with a `--check` mode run by a pytest test (`tests/test_native_goldens.py`).
- `scripts/codegen/frame_engine_scaled_goldens.py` (new).

Python and contract, in the L1 commit that adds the route (section 15):
- `src/domain/decode_route.py` (`'over_cap'` in `CPU_REASONS`);
- `make contracts` (`contracts/json/frame_engine_v1.json` `decode_routes`);
- `tests/test_decode_route_vocabulary.py`.

Lane L2 (words, docs, settings rows):
- `src/services/curation/ingest_gpu_decode.py:119-123`:
  - `huge`: "it is larger than any photo the engine decodes (over 1,073 megapixels, or a JPEG side over
    65,500 pixels)";
  - `over_budget`: "it needs more memory to decode than the engine's budget holds for one photo";
  - `too_large` words name the file-size limit.
- `tests/curation/test_ingest_gpu_decode.py:161,190`, and `tests/curation/test_open_vocab_test_route.py:102`
  if its words move.
- `env.template`:
  - `:812` ("the largest the engine decodes" becomes "the largest frame the engine holds; a larger photo
    is decoded reduced");
  - `:829` (the cap);
  - a commented `OP_FRAME_ENGINE_HOST_DECODE_MIB` with the derived default and the floor.
- `docs-site/docs/operations/frame-engine.mdx` (`:47`, `:103`, `:133-136`, plus which setting to raise
  for `over_budget` (host or frame) and for `too_large`).
- `docs-site/docs/configuration/advanced.mdx:114`.
- `docs-site/docs/deployment/gpu-sizing.mdx:47-52`.
- `docs-site/docs/architecture/frame-engine-and-ingest.mdx:29`.
- `docs-site/docs/operations/monitoring.mdx` (`op_decode_route_total` reasons, the two metrics).
- `scripts/release/acceptance_phases.sh:568` comment (host decodes are policy).
- `setup-openprocessor.sh:940` comment.
- `CHANGELOG.md` Unreleased:
  - **Fixed**: photos above 100 MP import;
  - **Changed**: `OP_FRAME_ENGINE_MAX_MEGAPIXELS` is the largest frame held, not a refusal limit; host
    decodes wait on a host budget; the 500-scan limit;
  - **Added**: `OP_FRAME_ENGINE_HOST_DECODE_MIB`.
- No retired-env entry: the variable is new. No compose line: `env_file` passes it.

## 12. Tests (red first)

Every new test is run and seen failing on the unchanged code for the right reason (`Err("huge")`, a wrong
size), not for a compile error, before the fix commit.

1. **Lane-size reduced decode** (`tests/reduced_decode.rs`). At test time, never committed, a 4000 x 3000
   image is made in memory: a smooth gradient plus one bright 200 x 200 square at a known normalised
   position. It is encoded with `turbojpeg-sys` `tj3Compress8` as progressive 4:2:0 and as baseline
   4:2:0, quality 80, and once more with EXIF orientation 6.
   - Each file goes through `jpeg_header::route`, `source::decide` and `host::decode_checked` with
     `OP_FRAME_ENGINE_MAX_MEGAPIXELS` set to 10, 7, 5, 2, 1 and 0.5. That gives scales 7/8, 3/4, 5/8,
     3/8, 1/4 and 1/8.
   - Assert: the route (`cpu_progressive` or `cpu_over_cap`); the frame size equals `TJSCALED`; the photo
     size is 4000 x 3000 (3000 x 4000 when rotated); the square's centre lands at its normalised
     position within one frame pixel; the coefficient estimate and `MAXMEMORY` pass.
   - Red today: `Err("huge")`. Each case runs in well under a second.
2. **The 150 MP test** (`tests/large_photo.rs`, `#[ignore = "owed to the sweep: about 1.5 GB and
   seconds"]`). Same construction at 9999 x 14999, progressive and baseline. It expects frame
   7500 x 11250 at 3/4 and photo size 9999 x 14999.
   - Run by the coordinator's wave: `cargo test -p frame_engine --release --test large_photo -- --ignored`.
   - Pass rule: both decode; the square within one frame pixel; peak RSS recorded.
   - Listed as "Owed" in the lane report.
3. `scale.rs`: the section 5 table; every ladder entry in the library table; ceiling edges (2^30 and
   2^30 + 1 pixels; a JPEG side of 65,500 and 65,501; a 100,000 x 5,000 PNG admitted); `huge` when no
   entry fits a lowered cap; scale 1 at and under the cap.
4. `jpeg_header`: baseline over the cap gives `Cpu("over_cap")`; past the ceiling gives `Refused("huge")`;
   `Ns` and sampling factors read from SOF and SOS (one non-interleaved baseline file, one interleaved).
5. `host::admit` with a tiny cap (0.01 MP) on small files of every container (`tests/golden/host`,
   `golden/heic`, `golden/formats`): the frame has the ladder size and decodes to it. JPEG 2000 includes
   a one-level codestream whose `r` is capped. This covers over-cap HEIC, PNG, TIFF and JP2 without large
   files.
6. Host need (`tests/host_need.rs`, counting allocator): estimate >= measured peak and <= 1.5 x, per path.
   - `MAXMEMORY` test: a small progressive JPEG with the limit at its reserve decodes; at the coefficient
     estimate minus 64 KiB it fails closed as `decoder`.
7. Host admission:
   - a need above the budget is `over_budget` with no decoder call and the warn log;
   - two needs that together pass the budget run one after the other;
   - `NeverFits` and a timed-out wait stay distinct (refused or retryable);
   - the permit is released only after the upload (gauge back to 0), and orientation 6 reserves the
     second frame;
   - the host permit is taken before the frame permit, under one deadline.
8. Settings: `OP_FRAME_ENGINE_HOST_DECODE_MIB` unset gives the derived value; below the floor is refused
   naming the floor; out of range is refused.
9. `photo_pixels`: identity at `photo == frame` (same bytes); per-axis mapping; the letterbox long axis is
   exact; the three-class contract walk.
10. Flow test in `photo/host_tests.rs` (fake models): a small JPEG with cap 0.01 MP answers `ok`; `size` is
    the photo size; `decode_route` is `cpu_over_cap`; a fake detector box maps to the same normalised box
    as at full scale within one frame pixel.
11. Python:
    - `test_decode_route_vocabulary.py` (`cpu_over_cap`);
    - `test_ingest_gpu_decode.py` new words (red first on the old words);
    - `tests/native/test_native_front_contract.py` unchanged and green.
12. Every existing golden not regenerated in section 13 passes unchanged: renditions, signals, area, wire
    answers, and the rest of the host corpus. That shows photos at or under the cap are untouched.

## 13. Goldens

- **Size-rule goldens, regenerated by a script.** The generator of `tests/golden/jpeg_header.json`
  (`scripts/codegen/frame_engine_goldens.py`) and the host corpus generator were deleted with the Python
  engine.
  - **New** `scripts/codegen/frame_engine_size_rule_goldens.py` (header, `--help`, about 80 lines,
    standard library only). It is an independent oracle of section 5's size rule: the ladder table,
    `TJSCALED`, the ceiling, `over_cap`.
  - It rewrites only the size-rule fields:
    - the `route` of every `jpeg_header.json` case, from the header fields the JSON already holds;
    - the `status`/`route` of host `cases.json` entries, from the PNG IHDR or other header size.
  - It leaves every other field alone.
  - `--check` fails on any difference and is run by a test in `tests/test_native_goldens.py`.
  - Effect today:
    - the 11 `refused:huge` cases of `jpeg_header.json` become `cpu:over_cap`;
    - it adds two genuine `refused:huge` cases (a 65,000 x 20,000 header, 1.3 GP, and a JPEG side of
      65,501);
    - `huge_png_header` (20000 x 20000, 400 MP, a header only) becomes admitted, then `decoder` when the
      decode finds no data;
    - `huge_png_bomb` (3.6 GP) stays `huge`.
  - The two JSONs are otherwise frozen. Say so in their `generator` field.
- **Scaled JPEG pixels:** new `scripts/codegen/frame_engine_scaled_goldens.py` (header, `--help`) writes
  `engine/crates/frame_engine/tests/golden/scaled/`.
  - Inputs: three small JPEGs made with Pillow: 96 x 64 baseline 4:2:0 with EXIF orientation 6; 80 x 60
    progressive 4:4:4; 64 x 48 grey.
  - For scales 1/2 and 1/4: Pillow's `Image.draft('RGB', ...)` then `ImageOps.exif_transpose`.
  - **First the lane checks on one file that this equals TurboJPEG's scaled decode at default settings,
    and records the result in the JSON.** Pillow's draft passes `decoderconfig = (scale, 0)`
    (`PIL/JpegImagePlugin.py:474`, Pillow 13.0.0), and what its C decoder does with the DCT method and
    upsampling there is not visible in the wheel.
  - If it is equal, the golden is byte for byte. If not, the golden is Pillow's full decode resized by
    area with a PSNR floor of 38 dB, the rule used for 7/8, 3/4, 5/8 and 3/8, which `draft` cannot make.
  - A passing exact check is never weakened.
- Non-JPEG reduced frames are `resize_area` of the full decode, which `tests/golden/area.json` already
  holds to OpenCV. The test asserts the composition, not new pixels.

## 14. Verification on the stack (coordinator's wave, not a lane)

On the integration stack that holds the ch9 places set. Always `docker compose -p <that stack's name>`,
GPUs per the host rules. After the wave's suites are green:

1. Rebuild the frame engine image once from the merged tree and restart the engine. Run the owed
   `large_photo` test (section 12, item 2).
2. Re-ingest into a scratch library project, from a fresh source folder in the repo's scratch area:
   - the two failed files;
   - a 12000 x 16000 baseline JPEG with orientation 6 (Samsung size), generated at run time;
   - a 12000 x 10000 PNG, generated at run time. It is compressible, so under the 256 MiB read limit;
     check its size first.

   Delete the generated files afterwards.
3. For each photo, check:
   - ingest status ok;
   - `photos.width/height` are the upright file size: 9000 x 13500, 9999 x 14999, 16000 x 12000 (the
     Samsung-size file is stored 12000 x 16000 with orientation 6), and 12000 x 10000;
   - `decode_route`: `cpu_progressive`, `cpu_progressive`, `cpu_over_cap`, `cpu_not_jpeg`;
   - the grid, mid and preview renditions and the ThumbHash exist;
   - a frame vector, signals and colour rows exist;
   - place rows exist for the two geotagged files;
   - face and text rows exist when the picture has any;
   - `op_frame_engine_reduced_decodes_total` rose by 4;
   - the engine log names scales 7/8, 3/4, 5/8, 7/8 (the PNG: 120 MP at 7/8 is 10500 x 8750 = 91.9 MP).
4. The served original's sha256 equals the source file's (download route).
5. Compare each `preview_1600` with a Pillow `thumbnail` of the original: PSNR at least 35 dB. Look at the
   two real previews.
6. Record per photo the engine `DECODE` stage seconds and the engine container's peak RSS (`docker stats`
   over the ingest). Expect under 3 s and under 1.5 GB above idle for the 150 MP file.
   - Decode a baseline 150 MP file at 1/2 once, to record the scalar-IDCT cost of 3/4 against 1/2.
   - This is a number for the record. It does not change the rule unless 3/4 is more than twice as slow.
7. Re-ingest a handful of ordinary photos from the same set. Their answers are byte-identical to before
   (route, size, rendition bytes).

## 15. Lanes and order

Lane rules: each lane works in its own worktree and runs light checks only: unit and contract tests, the
lane-size reduced-decode tests, and hooks on touched files. One commit per concern, hooks on, every commit
green.

**L1 engine** (Sonnet, effort high: unsafe FFI and memory bounds). Base: the integration branch. Commits
in order, each green:
1. `scale.rs` (ladder from `tj3GetScalingFactors`, ceiling constants) with its tests.
2. The route, with its vocabulary in the same commit:
   - `jpeg_header::route` gives `Cpu("over_cap")` and the ceiling; SOF/SOS fields;
   - `decode_route.py` `over_cap` and `make contracts`;
   - `CpuReason::OverCap` and `DecodeRoute::ALL` 9;
   - the `cpu_over_cap` sample in the route walk (`host_tests.rs:262-293`), built from a small
     over-cap header with a tiny cap;
   - the size-rule goldens script and the regenerated `jpeg_header.json`.

   **L2 branches from this commit.**
3. The red reduced-decode tests (`tests/reduced_decode.rs`), committed together with the TurboJPEG scaled
   decode that makes them green: scaling, `MAXPIXELS`, `MAXMEMORY`, `SCANLIMIT`. The red run is shown in
   the report.
4. Host need table and counting-allocator test, plus the other containers: the shrink helper, decoder
   limits, `jp2` `reduce`, libheif limits in `open()`.
5. Host admission and the setting: derived default, floor, permit order, `host_hold`, `over_budget` and
   the warn log.
6. `photo_pixels` answer mapping and the contract walk.
7. Scaled goldens, host `cases.json` regenerated, the remaining test updates, metrics and their parity
   entries.
8. `large_photo.rs` (`#[ignore]`, owed to the wave).

Report: red then green runs, the Pillow-draft equality result, any deviation asked about first.

**L2 words and docs** (Sonnet, effort medium). Branches from L1 commit 2. Its docs commit names
`OP_FRAME_ENGINE_HOST_DECODE_MIB`, which the docs check accepts only once code reads it, so that commit
waits for L1 commit 5. L2 then rebases onto it.

**Coordinator.** Review and merge L1, then L2 (`--no-ff`). Run one wave:
- `cargo test` for the workspace, plus the owed `large_photo` test;
- the offline pytest;
- `pre-commit run --all-files`;
- `make contracts-check`;
- then section 14 on the stack.

Reds go back to one lane.

## 16. Standards applied and how they are checked

- Rust: fmt, clippy and cargo-deny in the hooks. No new crate: reuse `turbojpeg-sys`, `jpeg2k`,
  `area.rs`, `gpu_frame::Admission`, `procfs`. Every `unsafe` block has a SAFETY note (the existing
  pattern in `host/jpeg.rs`).
- Python: ruff and mypy hooks. The wire contract is regenerated in the same commit as the route (the
  contract-drift hook).
- Fail closed:
  - the ceiling and the host budget refuse before any allocation;
  - decoder limits equal the reserve;
  - a host budget set below the floor refuses the start.
- No dead code and no shims: the Pillow `MAX_IMAGE_PIXELS` gate and its comments are deleted, not kept
  beside the ceiling. Both new metrics have a docs row.
- Docs against code: `scripts/docs/check_docs_vs_code.py` (routes, `OP_*` names, links) in L2.
- Database: no schema change. `photos.decode_route` is `text` with no check list
  (`engine/crates/op_db/schema/head.sql:3938`).
- Review questions for the merge:
  - Is every output in exactly one class of the contract walk?
  - Does any photo at or under the cap answer differently? It must not, except by waiting.
  - Does every decoder limit come from the reserve?

## 17. Stated limits and out of scope

- Files larger than `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` (default 256, at most 2047) answer `too_large`.
  This covers uncompressed pixel-shift TIFFs and gigapixel PNGs. Raising the setting holds that many bytes
  per photo in flight. Reading files by key without the message limit is a separate change.
- The nvJPEG-refused fallback (`engine/gpu.rs:458-461`) decodes on the host at scale 1 without the host
  budget, as today. It is rare (phone DNG previews) and always under the cap.
- A tiled OCR detector pass for small text (section 8).
- Streaming row-band decode for PNG and TIFF (section 6).
- nvJPEG hardware-backend scaling on A100-class cards.

## 18. Review answers

The review had 24 findings: 2 blocking, 15 should-fix, 7 notes. All are fixed except where noted.

1. Blocking, TurboJPEG fractions: fixed. The ladder comes from `tj3GetScalingFactors` in lowest terms;
   3/4, 1/2 and 1/4 are used, never 6/8 (sections 3, 5, 11).
2. Blocking, `MAXMEMORY`: fixed. One number, the whole reserve in MiB (at least 1), for every decoder
   (section 5.5). The "+1" rule is gone; a fail-closed test is added (section 12.6).
3. Non-interleaved baseline: fixed. SOS `Ns` is read, and the coefficient path is used when it is short
   (section 6).
4. Orientation copy and permit lifetime: fixed. The orientation copy is in the need, and the permit is
   dropped after `copy_from_host` (sections 5.6, 6).
5. Under-cap host decodes: fixed. Every host-route decode is admitted. The floor keeps every photo that
   imports today importable; only the nvJPEG-refused fallback is exempt, as a stated limit.
6. Permit order and carrier: fixed. Host first, one deadline, `DecodeJob.host_hold`, `photo/device.rs`
   in the table.
7. `jpeg_header.json` goldens: fixed. They are regenerated by a new size-rule oracle script with
   `--check` (section 13). There are 11 `refused:huge` cases, not 17.
8. Missing call sites and tests: fixed. All the listed files are in section 11.
9. L1 commit 1 red: fixed. The vocabulary lands with the route, the `ALL` array and the route-walk
   sample (section 15, commit 2).
10. 150 MP test in a lane: fixed. A lane-size test with the cap lowered through the setting covers all six
    scales; the 150 MP test is `#[ignore]`, owed to the wave; a gradient replaces the XOR pattern.
11. Side ceiling: fixed. 65,500 for JPEG only, no side ceiling for other containers.
12. Non-JPEG need under-counted: fixed. 16-bit PNG and CMYK TIFF copies are counted, and the estimates
    are measured with a counting allocator (bounds 1.0 to 1.5 x).
13. File-read limit: fixed as a stated limit, in the docs and the refusal words (sections 6, 17).
    Disagree only with raising the default here: that is a separate change with its own RAM cost.
14. Mapping table: fixed. Crop row corrected, three classes, per-axis ratios, the letterbox long axis
    exact, the blur comparability sentence.
15. Fixed 4096 MiB default: fixed. Derived from cgroup or available memory, capped at 8192, floored at
    the cap-size need.
16. Standards items: fixed. CHANGELOG Changed and Added, `env.template:812`, the settings range table and
    tests, `monitoring.mdx`, no retired env.
17. Pillow draft: fixed. The lane checks equality first and records it, then falls back to the PSNR rule
    without weakening a passing check.
18. libheif and openjp2: fixed. Limits set in `heic::open()`, `reduce` capped at the codestream's levels
    with a one-level test, and the existing limits listed.
19. `over_budget` words: fixed. A warn log names the setting, the docs say which setting to raise, and a
    test keeps `NeverFits` and a timeout distinct.
20. Frame long-edge claim: fixed. "About 6,700 px or more"; OCR line ranges include 3/8 and 1/4.
21. Wrong citation and stale base: fixed. `engine_builds.py` dropped; the base is now `f5725c081`.
22. `cpu_large` name: partly agree. Renamed to `cpu_over_cap`, not `cpu_reduced`: progressive and
    non-JPEG over-cap photos keep their own reasons, so the reason names why nvJPEG was skipped, not the
    reduction.
23. `SCANLIMIT`: fixed. 500 on every host JPEG decode, listed as a Changed entry.
24. Metrics with no reader: fixed. `monitoring.mdx` rows and `metrics_families.json` entries.

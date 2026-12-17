# v0.8.0 plan 08: camera RAW (preview first, full decode when needed), and every photo format proven end to end

Status: **partly built. Built: R1 to R4 (camera RAW decode, hybrid, docs), merged. Open: S1, S2 and M1 (format set, format sweep, memory formulas) only where plan 21 carried them.** Written 2026-12-10 on `int/v080` at `1c26b2a5ca`. Revised the same day after
the owner answered the four questions (§9.2): RAW handling is now **hybrid**. Paths are relative to the
repository root; find code by symbol, because line numbers drift. Marks as in [00_plan.md](00_plan.md): **[E]** measured
or read (the source is in section 10), **[P]** this plan's design or arithmetic, **[U]** unknown until a lane or wave
measures it. A lane reads its own card in section 8, the sections that card cites, and the code it names.

## 0. The app's job, and what the owner decided on 10 Dec

OpenProcessor ingests a person's photo library ([VISION_AND_GOALS](../../VISION_AND_GOALS.md)). The native frame
engine decodes each photo once. Every model branch then runs from that one frame on the GPU: the detector, faces,
embeddings, OCR, the quality signals and the renditions. A user labels the detected objects in their own classes,
cluster by cluster, and trains a model. A RAW shooter's library is mostly RAW files, so for them the RAW **is** the
photo.

The owner decided on 10 Dec 2026:

1. **RAW is hybrid.**
   - At ingest, a camera RAW is decoded from its embedded JPEG when that JPEG's long side is at least **3,000
     px**. This is the existing `raw_preview` path, and it stays.
   - LibRaw decodes the sensor data in full when the preview is smaller than that, or missing, or not usable.
   - LibRaw also decodes it in full, on demand, whenever a full-resolution picture is asked for: zoom, print and
     export.
   - The 3,000 px bar is a named constant, not a setting.
   - Evidence: §3.6, from `artifacts_local/raw_decoder_survey_20261210/previews.md`.
2. **Every supported format is proven end to end** on the v0.8 GPU engine, with the model outputs compared against
   the v0.7.0 engine.
3. Development is **neutral**: camera white balance, sRGB, auto-brightness. A RAW beside its camera JPEG stays a
   member of the JPEG's photo. LibRaw runs **in process**. Nothing already stored needs re-decoding, because no one
   runs this code yet. These are the answers to §9.2.

## 1. The decisions of this plan, in one table

| Topic | Decision | Where |
|---|---|---|
| RAW decoder | **LibRaw 0.22.3**, the newest release (tag `0.22.3`), built from its unmodified source as a static library inside a new workspace crate `engine/crates/libraw_sys`. It runs on the CPU decode lanes of the host route. | §3.1, §4.1 |
| Why LibRaw | On the 1,950 public RAW files of the metadata test set, LibRaw decodes **1,881 (96.5 %)** and rawler 0.8.0 decodes **1,792 (91.9 %)** [E]. LibRaw also has a documented raw-memory limit, AHD and X-Trans demosaic, highlight modes, and 18 years of maintenance. | §3.1 |
| Development | Camera white balance; the camera matrix to sRGB; the sRGB tone curve; LibRaw's auto-brightness; highlights clipped; AHD for Bayer sensors and one-pass X-Trans; 8-bit output. The engine applies the orientation itself (`orient_host`). No inset crop. No setting. | §3.2, §4.4 |
| CPU or GPU | **CPU.** Measured cost: 4 to 8 s per 24 to 61 MP photo on one core, and 16 s for a 40 MP X-Trans photo [E]. With the hybrid, this cost falls only on the RAWs with no usable preview (6 of the 26 surveyed) and on full-resolution requests. A GPU demosaic stays a later phase, taken only on evidence. | §3.3 |
| Detection | By content. The JPEG, HEIF, PNG, JPEG XL, JPEG 2000, PSD and SVG signatures are checked first. A file the `image` crate takes for GIF, BMP or WebP is `image`. Every other file (TIFF signature or unknown) is asked of LibRaw: if LibRaw opens it, it is `raw`; if not, it is `image`. | §4.2 |
| Route name | New decode route **`cpu_raw`** (contract `frame_engine_v1.json`, `CPU_REASONS`). | §4.6 |
| Refusals | No new status. LibRaw "unsupported" maps to `decoder`, a data or I/O error to `corrupt`, a size limit to `huge`. A new counter `op_frame_engine_host_refusals_total{container,reason}`. Python words the reason plainly. | §4.6 |
| Embedded-JPEG path | **Kept**: the front call `raw_preview`, the `raw_previews` derived files and `decode_input`. | §4.7 |
| The hybrid rule | `decode_input` decides from a named constant, `RAW_PREVIEW_MIN_LONG_SIDE = 3000` (`src/domain/raw_formats.py`), and a pure rule, `preview_serves`. The preview is used when four things hold: (1) its long side is at least 3,000 px; (2) its aspect is within 0.5 % of the full frame's; (3) the engine decodes it; (4) every cut the call asks for fits in its pixels. Otherwise the RAW file itself goes to the engine, which decodes it in full. | §4.7 |
| Fallback reasons | `preview_small`, `no_embedded_jpeg`, `not_a_jpeg`, `preview_aspect` and `preview_unreadable` (ingest), plus `cut_too_large` (on demand). Each is logged and counted (`op_raw_decode_source_total{source, reason}`). None is a failure any more. `not_a_raw` stays a refusal. LibRaw's own refusals keep plain reasons. | §4.6, §4.7 |
| On-demand full decode | Every on-demand derived file passes through `derived_files._render` and then `call_engine`. A cut larger than the preview can serve makes the call send the RAW: the editor's zoom levels (1,280 / 2,560 / 4,096 / 8,192, served at the whole-frame sides 2,048 / 4,096 / 8,192), `GET .../images/{image_id}/file?max_dim=`, print cuts up to 8,192, export cuts and the share's `full` picture. A preview-ingested photo records the RAW's full developed size, so these requests ask for full-resolution pixels. | §4.7 |
| Canon R5 Mark II CR3 | Its preview is a Canon H.265 frame (LibRaw `LIBRAW_THUMBNAIL_H265`; rawpy's "thumb type 4" is `LIBRAW_IMAGE_H265`). LibRaw documents it as "not complete HEIC file". Our HEIF decoder needs an `ftyp` box, so it cannot take it, and wrapping the frame ourselves would be hand-rolling a HEIF muxer. **The full decode is the route.** | §3.7 |
| RAW + JPEG pairs | Unchanged (owner answer): the JPEG is the photo, and the RAW is its member file and is not decoded. | §4.9 |
| Format sweep | One tool, `scripts/research/bench3/format_sweep.py`. It sends 40-odd public files to the published v0.7.0 stack (B) and to v0.8 (C) in the three-stack bed, on GPU 0, then applies bars fixed here. RAW is tested on both paths: a preview-path RAW is ingested by B and C alike; a full-decode RAW goes to C as the RAW and to B as C's developed frame saved as PNG. One more level checks the full-resolution request on C. | §5 |
| Memory formulas | `host_need.rs` gains a real-sample mode. It measures peak RSS for RAW, HEIF, AVIF, JPEG XL and JPEG 2000 at 24 to 151 MP. Bar: need between 1 and 1.5 times the measured peak. | §6 |

## 2. Today, as the code runs (v0.7.0 and `int/v080`)

- **RAW is decoded through its embedded JPEG.** `examples/formats/accepted.tsv` lists 29 `raw` rows (decoder column
  `exiftool`, note "the front decides by content and reads the embedded JPEG"). For a RAW candidate file
  (`src/domain/raw_formats.py`, `is_raw_candidate`), `src/services/curation/raw_preview.py` `decode_input` calls the
  front's `POST /internal/photo-path/v1/raw_preview` (`engine/crates/op_api/src/photo_path/raw_preview.rs`). That call
  reads the largest of `JpgFromRaw`, `PreviewImage` and `OtherImage` through the ExifTool pool
  (`engine/crates/op_media/src/preview.rs`, `read_embedded_jpeg`) and keeps it at
  `projects/<key>/derived/raw_previews/<sha256[0:2]>/<sha256>.jpg` (`StorageKey::raw_preview`,
  `src/domain/storage_keys.py` `raw_preview_key`). The engine then decodes that JPEG. Failures carry the ingest
  kinds `not_a_raw`, `no_embedded_jpeg` and `undecodable_picture` (`src/services/curation/ingest_models.py`). Bytes
  sent by a client are never treated as a RAW, so `/detect` refuses a RAW upload as `decoder`.
- **The host route** (`engine/crates/frame_engine/src/host/mod.rs`) picks a container by content: `Jpeg`, `Heif`,
  `Png`, `Jxl`, `Jp2`, `Psd`, `Svg`, then `Image` (GIF, BMP, TIFF, WebP through the `image` crate). `admit` reads the
  size from the header, and `need_of` estimates the bytes a decode needs. Every decoder except libheif gets that
  need as its own memory limit. `decode_checked` refuses a frame whose size differs from the probe. The JPEG
  route's reason becomes `decode_route` `cpu_<reason>` in `photo/source.rs` `decide`.
- **Memory formulas:** JPEG, PNG, TIFF, BMP, WebP, GIF, PSD and SVG are measured by
  `engine/crates/frame_engine/tests/host_need.rs`, which runs a child process and reads its `VmHWM`. The test's
  own docstring says "HEIF, JPEG XL and JPEG 2000 have no encoder in the tree, so their paths are not measured
  here". `heic::peak` (6 B/px), `jxl::peak` (5 B per sample) and `jp2::peak` are estimates read from code.
- **The owner decision of 2026-11-16 (eight minor formats refused).** It refused ICO, JPEG 2000, PCX, PPM, QOI, SGI,
  TGA and palette TIFF (`artifacts_local/plan_hub/reference/00_direction/decisions_log_31_to_33_hybrid.md` item 27b).
  **RAW was not among them**: RAW was in scope through the preview (`docs/design/photo_library/90_owner_questions.md`
  row E1: "RAW through the embedded JPEG preview; full RAW decode later"). JPEG 2000 was later accepted in chapter 9
  (`host/jp2.rs`). This plan carries out E1's "full RAW decode later" wherever the preview does not serve, and changes nothing about
  the other seven.
  The `image` crate's `ico`, `pnm`, `qoi` and `tga` features stay compiled but refused (`formats::ACCEPTED`).
- **ExifTool already reads RAW metadata** (capture time, GPS, camera, lens, orientation) for the library's metadata
  pass (`engine/crates/op_media/src/exiftool/`; ExifTool's supported formats list). That pass was validated on this
  same test set in chapter 4. Nothing about it changes.
- **Renditions and thumbnails** are made by the engine from the decoded frame (GPU resize, nvJPEG encode, the
  `derivatives` branch). A RAW gets them from its full decode with no extra code.

## 3. Research and evidence

### 3.1 Decoders compared

Measured on this host on 2026-12-10, on the 1,950 `raw.pixls.us` files of the **metadata test set** (registry row
`metadata_testset`: 2,012 files from 1,010 camera models; 1,804 of the RAW files are CC0, the rest CC BY-NC-SA 4.0 and
local only). Raw results are kept in `artifacts_local/raw_decoder_survey_20261210/` (one JSON line per file).

- LibRaw: rawpy 0.28.0 with its bundled LibRaw **0.22.2**; open, unpack and a half-size `dcraw_process`.
- rawler: **0.8.0** `decode_file`.

| | LibRaw (0.22.3 to ship; 0.22.2 measured) | rawler 0.8.0 (dnglab) | rawloader / imagepipe |
|---|---|---|---|
| Language, safety | C++ (CVE history: TALOS-2026 fixes in the 202611 snapshot changelog) | pure Rust; panics (`todo!()`, `unimplemented!()` in `imgop/develop.rs`) can be caught | pure Rust |
| Licence | LGPL-2.1 or CDDL-1.0, user's choice. LGPL-2.1 is compatible with AGPL-3.0-or-later through its §3 GPL conversion (FSF licence list) | LGPL-2.1 (`rawler/Cargo.toml`) | LGPL-2.1 / LGPL-3.0 |
| Maintenance | releases 0.22.0 (2025-12-25) to 0.22.3 (2026-10-26); snapshot 202611; repository pushed 2026-12-07 | 0.8.0 released 2026-08-30; repository pushed 2026-12-10; "API is not yet stable" (README) | rawloader pushed 2026-08; no CR3 |
| **Coverage, measured** | **1,881 / 1,950** | **1,792 / 1,950** | not measured (no CR3: excluded) |
| Coverage by format (LibRaw / rawler) | — | CR2 142/142, CR3 110/110, RAF 131/131, ORF 91/91, DNG 248/246, NEF 247/242, ARW 193/187, RW2 390/384, PEF 35/33, SRW 27/26, IIQ 29/27, 3FR 8/5, X3F 18/0, GPR 0/0 | |
| Neither decodes (61) | GoPro GPR (17, VC-5: needs the GPR SDK), Nikon HE/HE* "8bit compressed" (Z 8, Z 9, Z f, Z6_3), Nikon Z5_2 and Z50_2, some Samsung phone DNGs, Casio `.cam`, Light `.lri`, SJCAM and Paralenz `.RAW` | | |
| Only rawler decodes (8) | Samsung Galaxy S23 and S23+ and SM-S901E DNGs, two Panasonic DMC-FZ38 RW2, two old Canon CRW, one ARRI `.ari` | | |
| Memory bound | `rawparams.max_raw_memory_mb` ("stop processing if raw buffer size grows larger than that value", default 2048); compile-time per-allocation and file-size limits | none: `develop.rs` clones the whole image and converts it to f32 | none documented |
| Output | developed 8- or 16-bit RGB in a chosen space (`output_color` 1 = sRGB), or linear camera data | `RawDevelop` steps: Rescale, Demosaic (PPG for Bayer, **bilinear** for X-Trans), CropActiveArea, WhiteBalance, Calibrate, CropDefault, SRgb; **no highlight handling** | needs `imagepipe` to develop |
| Speed (one core) | AHD 3.8 s per 24 MP, 7.5 s per 61 MP (§3.3) | not measured | |

**Recommendation: LibRaw.** It decodes 89 more of these public files than rawler, including the 2024 to 2026 bodies a
RAW shooter is most likely to own. It has the only documented memory bound of the candidates. Its development is
the reference that rawpy, Immich (through libvips) and dcraw users already get. Rawler's real advantage is memory
safety. That is answered by the newest release and a fuzz smoke. LibRaw runs in process (owner answer Q4), as
libheif does.

**Packaging.** No crate on crates.io ships LibRaw 0.22 (checked on crates.io 2026-12-10):

- `rsraw-sys` 0.1.1 vendors 0.21.3;
- `libraw-rs-sys` 0.0.4 vendors 0.20.1;
- the `rsraw` 0.2.0 fork that vendors 0.22.3 exists only on GitHub, and `deny.toml` has `allow-git = []`.

Debian trixie ships `libraw23t64` 0.21.4, which is too old for the newest bodies.

So the engine gets its own sys crate, `engine/crates/libraw_sys`. It is the usual Rust `-sys` pattern with the
C source bundled, as `libsqlite3-sys`' `bundled` feature does. It holds:

- the unmodified 0.22.3 source;
- a `build.rs` modelled on `rsraw-sys`'s, which is MIT (header and `ATTRIBUTION.md` per lane rule 9);
- bindgen output, checked in, for the C API in `libraw/libraw.h`, limited to the calls of §4.4.

### 3.2 The development pipeline (what the frame is)

The product needs a developed sRGB frame, as Pillow would give for a JPEG. LibRaw's `dcraw_process` does each step;
the engine sets only these parameters (`libraw_output_params_t`, LibRaw data structures page):

| Step | LibRaw parameter | Value | Why |
|---|---|---|---|
| Black and white level | automatic from the file | — | per camera, from LibRaw's tables or the DNG tags |
| White balance | `use_camera_wb` | 1 (as shot); LibRaw falls back to its daylight multipliers when the file has none | the photographer's own balance |
| Camera to XYZ to output | `use_camera_matrix` 1 (default), `output_color` 1 | sRGB primaries | the colour step then has nothing to convert (the frame's `icc` is `None`) |
| Tone curve | `gamm[0]` = 1/2.4, `gamm[1]` = 12.92 | the sRGB curve (dcraw's `-g 2.4 12.92`) | LibRaw's default is BT.709 (2.222, 4.5); the product's frames are sRGB |
| Brightness | `no_auto_bright` 0, `bright` 1.0, `auto_bright_thr` 0.01 (defaults) | brightens until 1 % of pixels clip | close to a camera JPEG's exposure; neutral development (owner answer Q2) |
| Highlights | `highlight` 0 | clip | the default; blend and rebuild cost time and change colours |
| Demosaic | `user_qual` 3 (AHD) for Bayer; 2 when `idata.filters == 9` (X-Trans: one pass instead of three) | | DHT and AAHD measured at 2x to 3.4x the memory and time (§3.3) |
| Output depth | `output_bps` 8 | | the frame is 8-bit RGB |
| Orientation | `user_flip` 0 | the engine orients | the same `orient_host` and `frame` rule as every other format (§4.5) |
| Reduction | `half_size` 1 only when the admitted scale is at most 1/2 | | a 2x2 superpixel, no demosaic (0.29 s instead of 3.8 s at 24 MP) |
| Crop | none | LibRaw's visible area (`sizes.width`, `sizes.height`) | can be up to about 1 % larger than the camera JPEG (6024 x 4024 against 6000 x 4000); `adjust_to_raw_inset_crop` must run after `unpack`, so the probe could not predict it |
| Threads | no OpenMP | | the engine owns its decode lanes, as for `jxl-oxide` and `jpeg2k` |

### 3.3 Cost, measured

rawpy 0.28.0 (LibRaw 0.22.2), `OMP_NUM_THREADS=1` unless stated. The host was shared (load 25 to 60), so the times
are upper bounds. Peak RSS includes Python's own baseline (about 25 MiB) and the file bytes.

| Photo | Sensor (raw) | Output | open + unpack | AHD | linear | half size | AHD, 4 threads | peak RSS |
|---|---|---|---|---|---|---|---|---|
| Sony A7 III ARW, 24 MP | 6048 x 4024 | 6024 x 4024 | 0.27 s | 3.77 s | 1.49 s | 0.29 s | 1.15 s | 353 MiB |
| Nikon D850 NEF 12-bit lossless, 45 MP | 8288 x 5520 | 8288 x 5520 | 2.21 s | 8.17 s | 2.93 s | | | 635 MiB |
| Canon R5 Mark II CR3, 45 MP | 8480 x 5650 | 8222 x 5488 | 0.96 s | 5.62 s | | | | 645 MiB |
| Sony A7R IV ARW, 61 MP | 9600 x 6376 | 9568 x 6376 | 0.45 s | 7.53 s | 3.36 s | 0.75 s | 3.65 s | 901 MiB |
| Fujifilm X-H2 RAF (X-Trans), 40 MP, flip 6 | 7872 x 5196 | 7752 x 5178 upright | 3.03 s | 31.4 s (3 passes); **15.6 s (1 pass)** | 4.1 s | | | 555 MiB |
| Phase One IQ4 IIQ, 151 MP | 14308 x 10760 | 14204 x 10652 | 3.58 s | 20.6 s | | | | 2,069 MiB |
| A7 III with DHT / AAHD | | | | 7.07 s / 8.96 s | | | | 585 / 1,187 MiB |
| A7R IV with DHT / AAHD | | | | 13.1 s / 20.2 s | | | | 1,485 / 3,000 MiB |

- **Peak is about 15 B per output pixel** for AHD on every Bayer file above: file + raw (2 B/px) + LibRaw's `image`
  (4 x u16 = 8 B/px) + the 8-bit output (3 B/px). The formula of §4.3 is built from those terms.
- **Throughput [P].** With 24 decode lanes (`OP_FRAME_ENGINE_LANES` defaults to physical cores), RAWs that need a
  full 24 MP Bayer decode come to about 6 photos/s, CPU-bound. Under the hybrid most RAWs ingest from their preview
  at JPEG speed (§3.6: 19 of 26 surveyed files). The full-decode share (Panasonic, phone DNGs with 2,560 px
  previews, Phase One, Canon R5 II) and the on-demand renders pay this cost.
- **GPU path (later phase, only on evidence) [P].** For a 24 MP Bayer frame:
  - the upload is 2 B/px, 48 MB, about 4 ms at 12 GB/s;
  - black level, white balance, demosaic, matrix and curve are one or two memory-bound kernels, well under 5 ms
    on an A6000 (about 200 MB of traffic at 768 GB/s);
  - `unpack` stays on the CPU (0.3 to 3.6 s, above).

  The gain is up to about 10x per RAW, but the output then differs from LibRaw's AHD and would need its own bars.
  NVIDIA NPP's `nppiCFAToRGB_16u_C1C3R` is bilinear only; NVIDIA's Holoscan `BayerDemosaicOp` wraps it. A better
  kernel would be Malvar-He-Cutler (a 5x5 linear filter). Trigger: the WG or release-acceptance run shows decode
  lanes saturated by RAW while the card idles. Then a plan of its own (phase 6 rule: adopt only on at least 3 %
  photos/s).

### 3.4 What other photo apps do (background only)

- **Immich**: the "Prefer embedded preview" setting (`image.extractEmbedded`) uses the RAW's preview. With it off,
  RAW files are decoded in full by libvips with LibRaw. Its CR3 C-RAW and Nikon HE issues show where previews fail.
- **PhotoPrism**: every RAW gets a JPEG sidecar developed by darktable-cli or RawTherapee. It falls back to the
  embedded preview when neither can read the camera.
- **darktable**: the lighttable has a setting "use raw file instead of embedded JPEG from size". Thumbnails come
  from the preview unless the user changes it.

So a full decode for ML is the choice of the more careful apps. The owner's rule puts OpenProcessor there.

### 3.5 Public sample sets

| Format | Source | Licence |
|---|---|---|
| RAW, all makes | raw.pixls.us (per-file CC0 or CC BY-NC-SA 4.0; the metadata test set records each) | CC0 files only in anything published |
| HEIC | `nokiatech/heif_conformance` (GitHub; the repository states no licence: use only if its README grants it), else encoded from a public photo by `heif-enc` (x265) | per file |
| AVIF | `AOMediaCodec/av1-avif` `testFiles/` (Apple, Microsoft, Netflix, Xiph, Link-U folders) | BSD-2-Clause |
| JPEG XL | `libjxl/conformance` | BSD-3-Clause; `libjxl/testdata` CC-BY-4.0 (already used by `scripts/codegen/frame_engine_formats_corpus.py`) |
| JPEG 2000 | `uclouvain/openjpeg-data` (no licence field: README checked by the lane), else encoded by `opj_compress` | per file |
| JPEG, PNG, TIFF, GIF, SVG | COCO val2017 (`coco_va_200`), Wikimedia Commons (`commons_hires_500`, real TIFF, GIF and SVG files) | per file, from the manifests |

### 3.6 How large the embedded previews are (the evidence for the hybrid)

Source: `artifacts_local/raw_decoder_survey_20261210/previews.md`.

- **What was measured:** 26 CC0 raw.pixls.us files, one or two models per make.
- **How:** rawpy 0.28.0 (LibRaw 0.22.2) `extract_thumb()`; the JPEG size was read from the SOF marker.
- **Caveat:** these are indications, not a guarantee for every camera or firmware.

| Class | Files |
|---|---|
| Near full size (ratio at least 0.95), **13** | Samsung NX1 SRW, 2 Samsung S23 Ultra DNG, Canon 5D IV CR2, 2 Sony A7 IV ARW, iPhone 12 Pro DNG, Leica Q2 DNG, 2 Nikon Z 7II NEF, 3 Pentax K-1 II (DNG, 2 PEF) |
| At least 3,000 px, reduced, **7** | 3 Fujifilm X-H2 RAF (4,416 px of 7,752), 2 Hasselblad X2D 3FR (3,888 of 11,664), 2 OM-1 ORF (3,200 of 5,220 and 8,170) |
| **Below 3,000 px or missing: full decode, 6** | 2 Panasonic DC-GH6 RW2 (1,920 x 1,440 of 5,792 and 11,544 px); Google Pixel 8 Pro DNG (2,560 of 8,160); Phase One IQ4 150MP IIQ (a 640 x 480 bitmap, no JPEG); 2 Canon EOS R5 Mark II CR3 (no JPEG rawpy could read: §3.7) |

The owner's three named fallback cases are the GH6, the Phase One and the R5 Mark II. The Pixel 8 Pro is a fourth
file that also falls below the bar.

What the product reads today is ExifTool's largest `JpgFromRaw`, `PreviewImage` or `OtherImage`
(`op_media::preview::pick`), not LibRaw's thumbnail. The two readers agree on JPEG previews. The Phase One file
gives ExifTool no JPEG: `pick` answers `NoJpeg` for `IIQ`, as the existing test
`a_tif_that_is_an_iiq_is_a_raw_by_content_and_a_raw_without_a_picture_says_so` holds. The three fixture cases of
§4.11 pin what ExifTool gives for each.

### 3.7 The Canon R5 Mark II "thumb type 4"

- rawpy's error `thumb type: 4` is the `type` of LibRaw's `libraw_processed_image_t`, and type 4 is
  `LIBRAW_IMAGE_H265` (`libraw/libraw_const.h`, `enum LibRaw_image_formats`). It is not the
  `LIBRAW_THUMBNAIL_LAYER` value 4 of `enum LibRaw_thumbnail_formats`.
- LibRaw sets `LIBRAW_THUMBNAIL_H265` for a CR3 when the thumbnail buffer starts `00 00 00 n` followed by `CISZ`
  (`src/decoders/unpack_thumb.cpp`, "Check if it is canon H.265 preview").
- Its data-structure page says the buffer "contains a H.265 data frame (read from RAW file as is)". It also says
  `LIBRAW_IMAGE_H265` "is not complete HEIC file but several MP4 boxes plus image data". The Changelog lists
  "Canon CR3 H265 (HEIF) preview limited support".
- **Our HEIF decoder cannot take it.** `host::heic::is_heif` needs an `ftyp` box with a HEIF brand at bytes 4 to
  12, and libheif reads only a complete HEIF file. Making one from the bare frame would mean writing a HEIF muxer
  (`ftyp`, `meta`, `hvcC`, `ispe`, `iloc`): hand-rolling what no maintained library offers for this input.
- **The route is the full decode.** For such a file, ExifTool's largest JPEG is at best a reduced `PreviewImage`, far
  below 3,000 px, or no JPEG at all. Either way the hybrid rule sends the RAW to LibRaw, which decodes the R5
  Mark II's sensor data (CR3 110 of 110 in §3.1; the 45 MP R5 II row of §3.3).

## 4. Part A: RAW on the host route

### 4.1 The sys crate (`engine/crates/libraw_sys`)

- `LibRaw/`: the 0.22.3 source tree, unmodified: `libraw/`, `src/`, `internal/`, `COPYRIGHT`, `LICENSE.LGPL`,
  `LICENSE.CDDL`, `Changelog.txt`. It is taken from the release tarball on libraw.org. `VERSION` records the tarball
  name and its SHA-256, computed by the lane and compared with the GitHub tag archive of `0.22.3`.
- `build.rs`: `cc` (C++) compiles `LibRaw/src/**/*.cpp`, leaving out the `*_ph.cpp` placeholders. Defines:
  `LIBRAW_NODLL`, `USE_X3FTOOLS`, `USE_6BY9RPI`, and `USE_ZLIB` when `libz-sys` is already in `engine/Cargo.lock`
  (deflate DNG). `USE_JPEG` (lossy DNG) only if it can link the libjpeg-turbo that `turbojpeg-sys` already builds;
  otherwise lossy DNG is refused and counted in §5.4. No OpenMP flag. No `LIBRAW_NOTHREADS`, so the library is
  reentrant, one `libraw_data_t` per decode. No DNG SDK and no GPR SDK.
- `src/bindings.rs`: bindgen output with layout tests, for the functions `libraw_init`, `libraw_open_buffer`,
  `libraw_open_file` (the front's size read of §4.7; a path-backed stream that reads only the headers),
  `libraw_adjust_sizes_info_only`, `libraw_unpack`, `libraw_dcraw_process`, `libraw_dcraw_make_mem_image`,
  `libraw_dcraw_clear_mem`, `libraw_recycle`, `libraw_close` and `libraw_strerror`, and the types `libraw_data_t`
  (with its member structs), `libraw_processed_image_t` and `LibRaw_errors`. `scripts/codegen/libraw_bindings.sh`
  regenerates it with a pinned `bindgen-cli`. It is run by hand on an upgrade, like the other codegen scripts.
- `src/lib.rs`: re-exports the bindings under `#![expect(non_camel_case_types, non_snake_case,
  non_upper_case_globals, reason = "bindgen keeps LibRaw's C names")]`, not `#[allow]` (lane rule 8). Every
  `unsafe` call into it lives in the frame engine's `host/raw.rs`, each with a `// SAFETY:` note.
- Wiring:
  - workspace member in `engine/Cargo.toml`, exact pins, `Cargo.lock` in the same commit;
  - `scripts/codegen/check_layering.py` `CRATE_DEPENDENCIES`: a `libraw_sys` row (no workspace dependencies), and
    `libraw_sys` added to `frame_engine`'s row;
  - `.pre-commit-config.yaml`: exclude `^engine/crates/libraw_sys/LibRaw/` from the text, naming-leak and size hooks
    that would scan vendored C++ (the lane lists each hook it excludes and why);
  - `docker/frame-engine/vendored-c-libraries.cdx.json`: a LibRaw component (version, `LGPL-2.1-only OR
    CDDL-1.0`, source URL, SHA-256);
  - `ATTRIBUTION.md`: a LibRaw section in the style of the libheif one, stating static linking and that the whole
    work's source is published under AGPL-3.0-or-later, which meets LGPL-2.1 §6;
  - `deny.toml`: a comment beside the libheif one (the crate is private, so cargo-deny does not check it);
  - `docs/design/v080_rust/03_upstream_ledger.md`: a row "LibRaw upgrade: watch releases after 0.22.3 for Nikon
    HE, Z5_2 and Z50_2, and the TALOS fixes".
- The engine Docker build stage already has `g++`. CI's `native` job runs on `ubuntu-latest`, which has a C++
  compiler. Expect one or two extra minutes of cold build; the cache keeps it after that.

### 4.2 Detection by content (`host/mod.rs` `container`)

New order:

1. `Jpeg`, `Heif`, `Png`, `Jxl`, `Jp2`, `Psd` and `Svg`, unchanged. A file that starts `FF D8 FF` stays a JPEG: a
   Raspberry Pi JPEG with raw data appended is decoded as the JPEG, as today.
2. `image::guess_format` returns GIF, BMP, WebP, ICO, PNM, QOI or TGA: `Image` (`formats` accepts the first three
   and refuses the rest, as today).
3. Anything else, meaning a TIFF signature or no known signature: `raw::identify(data)`, which runs
   `libraw_open_buffer` only (metadata, no unpack). Success means `Raw`; any refusal means `Image`. The `Image`
   container then decodes a TIFF or answers `decoder`.

Measured: LibRaw refuses every plain TIFF, PSD, JPEG 2000, AVIF and PNG of `tests/golden/host` and
`tests/golden/formats` with `LIBRAW_FILE_UNSUPPORTED` [E]. It opens all 20 RAW `.tif` files and the Sinar `.sti` of
the test set [E].

`container` is computed **once** per call chain and passed down. `admit` passes it to `probe`, `profile` and
`need_of`; `decode` does the same. So LibRaw identifies a file at most three times per photo: in `decoder_allowed`,
`admit` and `decode`. `Container::Raw` has the label `raw` and `decoders()` `["libraw"]`. The `ALL` list of the
module tests gains it.

### 4.3 Probe, admit, need (`host/raw.rs`)

- **`probe(data) -> (w, h, tag)`**:
  1. open, set `user_flip = 0`, set `half_size = 0`, then `libraw_adjust_sizes_info_only`;
  2. `w, h` = `sizes.iwidth`, `sizes.iheight` (the developed size before orientation; Fuji SuperCCD and non-square
     pixels included);
  3. `tag` = the EXIF orientation of LibRaw's `sizes.flip`. dcraw flip bits are 1 = mirror columns, 2 = mirror
     rows, 4 = transpose, which gives 0 -> 1, 3 -> 3, 5 -> 8, 6 -> 6. The table is complete for all eight values and
     is tested against LibRaw's own rotation (§4.8).
- **`profile`**: `None`. The frame is already sRGB.
- **`peak(data, source, scale) -> u64`**, the decode path's bytes beyond what `need::base` counts (file, frame,
  oriented copy):

  ```
  raw_samples  = raw_width * raw_height * (1 if idata.filters != 0 else idata.colors)   # u16 each
  decoded_px   = scale <= 1/2 ? (iwidth/2) * (iheight/2) : iwidth * iheight
  peak         = 2 * raw_samples            # rawdata.raw_alloc
               + 8 * decoded_px             # imgdata.image, 4 x u16
               + 3 * decoded_px             # dcraw_make_mem_image, 8-bit RGB
               + full_rgb                   # 3 * source px when the frame is shrunk afterwards (as for other containers)
  ```

  The A7 III check: 24.5 MiB file + 46 MiB raw + 185 MiB image + 69 MiB output + 3 MiB slack + the 69 MiB frame
  counted by `base` comes to about 397 MiB. Measured: 353 MiB with Python's baseline. The ratio is inside the test's
  1 to 1.5 bar [P, checked in §6].
- **Worst path.** `need::WORST_PEAK_BYTES_PER_PIXEL` is 24. RAW at full size is 2 + 8 + 3 = 13 B/px for a CFA, and
  8 + 8 + 3 = 19 for a 4-colour raw, so the floor holds. The test
  `no_path_peaks_above_the_worst_the_floor_assumes` gains RAW rows for both.
- **`admit`**: unchanged rules. `within_pixel_ceiling` gives `huge`; `scale::reduced` reduces a photo above
  `OP_FRAME_ENGINE_MAX_MEGAPIXELS` (default 100: a 102 MP GFX100 is decoded in full and shrunk to scale 0.99; the
  151 MP IIQ to 0.81).

### 4.4 Decode (`host/raw.rs` `decode(data, scale, memory)`)

One `Handle` value owns `libraw_data_t*` and calls `libraw_close` in `Drop`. A made image is freed with
`libraw_dcraw_clear_mem`, also in a guard. Steps:

1. `libraw_init(0)`, then `libraw_open_buffer`.
2. Set the parameters of §3.2 through the struct fields of the bindings. Set `rawparams.max_raw_memory_mb` to
   ceil(2 x `raw_samples` / MiB) + 1, a second bound behind the engine's own reserve (`memory`). This works the way
   libheif's reserve does: LibRaw has no total-allocation limit.
3. `libraw_unpack`, then `libraw_dcraw_process`.
4. `libraw_dcraw_make_mem_image`. Check `type == LIBRAW_IMAGE_BITMAP`, `colors == 3` and `bits == 8`.
5. `libraw_recycle`, which frees the raw and `image` buffers before the copy.
6. Copy into `Pixels`, then `dcraw_clear_mem`.
7. The caller (`host::decode`) shrinks when the scale is below one (`shrunk`) and orients through `orient_host` with
   the probe's tag. A size other than the admitted one is refused by `decode_checked`, as for every container.

LibRaw's documentation calls `dcraw_process` "intended solely for demonstration and testing purposes". It is the
same path rawpy, libvips and `dcraw_emul` use, and the C API offers no other developer. This plan records the
choice instead of reimplementing the development.

### 4.5 Orientation, colour, crop

- The `frame` the answer reports is the tag that was applied, as on the JPEG, PNG and TIFF routes. HEIF and JPEG XL
  report 1 because their containers rotate. `reorients(tag)` adds the oriented copy to the need, as for any
  container.
- Colour: sRGB out, so `Admitted.icc` is `None` and the colour step is a no-op. DNG profiles (`AsShotICCProfile`,
  `ProfileGainTableMap`) are not applied. That is LibRaw's behaviour; Immich's dark-DNG thread traces dark iPhone
  DNGs to it. The sweep's informational rows show it (§5.3).
- Crop: none (§3.2).

### 4.6 Refusals, route and metrics

- `host::decode` returns `Result<HostFrame, Refusal>` with `Refusal { status: &'static str, detail: String }`. Every
  existing decoder's `String` error converts to status `decoder`. `decode_checked` returns the refusal's status.
- LibRaw codes map as follows:
  - `LIBRAW_FILE_UNSUPPORTED`, `LIBRAW_REQUEST_FOR_NONEXISTENT_IMAGE` and `LIBRAW_OUT_OF_ORDER_CALL` -> `decoder`
    (reason `unsupported`);
  - `LIBRAW_DATA_ERROR`, `LIBRAW_IO_ERROR` and `LIBRAW_CANCELLED_BY_CALLBACK` -> `corrupt` (reason `corrupt`);
  - `LIBRAW_TOO_BIG` and `LIBRAW_UNSUFFICIENT_MEMORY` -> `huge` (reason `too_large`);
  - anything else -> `decoder` (reason `other`).
- `corrupt` and `huge` are existing statuses (`PREP_STATUSES`), so the wire is unchanged.
- **Route:** `photo/source.rs` `decide` sets `decode_route` to `cpu_raw` when `admitted.container == "raw"`. The
  JPEG route still says `not_jpeg` for these files, so the name comes from the container.
  - Add `raw` to `CPU_REASONS` in `src/domain/decode_route.py`, with its docstring: the reason now also comes from
    the host container.
  - Add `CpuReason::Raw` <-> `"cpu_raw"` in `engine/crates/op_engine_client/src/answer/branches.rs`.
  - `make contracts` regenerates `contracts/json/frame_engine_v1.json` `decode_routes`, committed in the same commit.
  - `photos.decode_route` has no check constraint, so no migration is needed.
- **Metric** (`frame_engine/src/metrics.rs`): `op_frame_engine_host_refusals_total{container, reason}`, a counter
  of host-route photos refused in `admit` or `decode`. `reason` is `unsupported`, `corrupt`, `too_large` or
  `other`; every container uses it. `tests/golden/metrics_families.json` is updated.
  - The decode time per container is already visible through `op_frame_engine_stage_seconds` and
    `op_frame_engine_images{status, decode_route}` with `cpu_raw`, so no other family is added.
  - The refusal detail is logged at `debug`, as today.
- **Python words the reason plainly.** `src/services/curation/ingest_gpu_decode.py` `_undecodable(original,
  status)` becomes:
  - for a RAW candidate (`src/domain/raw_formats.py` `RAW_SUFFIXES`) and `decoder`: "the RAW decoder (LibRaw
    0.22.3) does not support this camera or this compression";
  - for `corrupt`: "the file is damaged or cut short";
  - otherwise the current text.
  - The kind stays `undecodable_picture`. `huge` stays `too_large` through `_SIZE_REFUSALS`. The keyed read's own
    `too_large` (file above `OP_FRAME_ENGINE_MAX_MESSAGE_MIB`, default 256) is unchanged.

### 4.7 The hybrid: preview first, full decode when needed (lane R3)

Everything here lives in the existing path. `src/services/curation/raw_preview.py` `decode_input` is already the
one place that decides what the engine gets for a RAW candidate, for every caller:

- ingest (`ingest_gpu_decode.call_engine`);
- the inference routes (`src/services/engine_inference.py`);
- every on-demand derived file (`src/services/curation/derived_files.py` `_render`, which calls `call_engine`).

**The constant and the rule** (`src/domain/raw_formats.py`, pure, no I/O):

```python
RAW_PREVIEW_MIN_LONG_SIDE: Final = 3000
"""The shortest long side, in pixels, of an embedded JPEG that serves as a RAW's picture (owner, 10 Dec 2026).
Smaller or missing previews, and requests for more pixels than the preview has, decode the RAW in full."""

def preview_serves(preview: tuple[int, int], full: tuple[int, int], cuts: Sequence[CutSpec]) -> str | None:
    """None when the preview serves; else the reason the RAW is decoded in full."""
```

- `preview_small`: the preview's long side is below `RAW_PREVIEW_MIN_LONG_SIDE`.
- `preview_aspect`: the preview's aspect differs from the full frame's by more than 0.5 %. This is the same bar as
  `src/domain/photo_refresh.py` `ASPECT_TOLERANCE`, and it is imported, not copied. It guards against a preview
  cropped differently from the sensor frame, whose normalised boxes would not map onto a later full decode.
- `cut_too_large`: a cut of the call needs more pixels than the preview has. That is a cut with `max_side == 0`
  (source size, which for a RAW means full sensor resolution), or one whose padded box, measured in preview pixels,
  is shorter on its long side than `max_side`. Renditions (at most 1,600 px) never need more than a 3,000 px
  preview. The ingest's plain object crops (`derived.crops`) never force a full decode either: they are cut from
  whichever frame the photo is ingested from.
- `None`: the preview serves.

**`decode_input(photo, derived=None) -> DecodeInput`.** It returns the bytes or file the engine gets, the reason
when the RAW goes in full, and the preview size when one was used.

1. The front call `raw_preview` runs as today and keeps any JPEG it finds.
2. On a JPEG, Python reads the preview size from the kept bytes' SOF marker: a small `jpeg_size` built on
   `src/domain/jpeg_markers.py` `header_segments`, header only, no decode.
3. Python applies `preview_serves` with the full size from the front (below) and the call's `derived.cuts`.
4. The front's `no_embedded_jpeg` answer (ExifTool finds no `JpgFromRaw`, `PreviewImage` or `OtherImage`, or a
   picture that is not a JPEG of its stated size) **is no longer a failure**. Its reasons become `no_embedded_jpeg`
   and `not_a_jpeg`, and the RAW goes in full.
5. `not_a_raw` stays a refusal by name (ExifTool reads the file as no RAW and no picture), and so does a front that
   cannot answer (`unavailable`, `unreadable`). A TIFF that is no RAW is still handed over as itself.
6. Bytes a client sends to an inference route (`/detect`, `/analyze`) have no file for ExifTool to read. They go to
   the engine as they are, and a RAW among them is decoded in full by content (§4.2). v0.7.0 refused them as
   `decoder`.

**Retry on an unreadable preview** (`ingest_gpu_decode.call_engine`): when the engine answers `decoder` or `corrupt`
for a preview (the damaged Leaf `.MOS` previews of `docs/CURATION.md`), the same call is sent once more with the
RAW file, with reason `preview_unreadable`. Only when the full decode is refused as well is the photo
`undecodable_picture`, with the plain wording of §4.6.

**The full size of a preview-ingested RAW.** The photo row records the size of the picture the engine decoded. For a
preview that is the preview's size: 4,416 px for the X-H2 against 7,752 px in full. Zoom, print and export size
their requests from the photo's width and height, so the row must hold the full size:

- The front's `raw_preview` answer gains `full_width` and `full_height`: the developed, oriented size of the RAW.
- They come from a new `op_media::raw_size::developed_size(path)`. It uses `libraw_sys`:
  1. `libraw_open_file`, which reads headers through a file stream;
  2. `user_flip` left at -1, then `libraw_adjust_sizes_info_only`;
  3. `iwidth` and `iheight` (swapped by the flip as LibRaw does).

  This is the exact size a full decode yields, not ExifTool's nominal `ImageSize`.
- Layering: an `op_media` -> `libraw_sys` row in `CRATE_DEPENDENCIES`.
- Ingest normalises boxes with the size the engine answered, as today. Only `photos.width`, `photos.height` and the
  fields that report them take the full size. Normalised boxes are the same on both pictures within the 0.5 %
  aspect bar. The lane checks every reader of `photos.width` and `photos.height` that converts pixels and lists them
  in its report.

**On-demand full decode: the call sites** (no route changes; each passes its cuts to `call_engine` through
`derived`, so the rule sees them):

| Request | Code | What makes it full resolution |
|---|---|---|
| Editor zoom | `frontend/src/lib/components/editor/EditorCanvas.svelte` `LEVELS = [1280, 2560, 4096, 8192]` -> `GET /curation/projects/{project}/images/{image_id}/file?max_dim=` (`src/routers/curation/images.py` `image_file`) -> `whole_frame_store_key` -> whole-frame sides `_WHOLE_FRAME_SIDES = (2048, 4096, MAX_CUT_MAX_SIDE)` (`derived_files.py`) | a whole-frame cut of 2,048, 4,096 or 8,192 above the preview's long side |
| Share full picture | `src/routers/curation/sharing/_pictures.py` (`full`: `whole_frame_store_key(photo, MAX_CUT_MAX_SIDE)`, and the long-side variant at line 114 that reads the photo's width and height) | the same rule; with the full size recorded, the second variant asks for the full long side |
| Print | `src/services/library/prints/export_job.py` (each photo at its printed size at 300 ppi) -> `src/services/library/render/crops.py` `cut_files` -> `crop_store_keys`; the sides come from `src/domain/print_geometry.py`, up to `MAX_CUT_MAX_SIDE` | a print cut above the preview's pixels |
| Export | `src/services/curation/export_support.py` `_copy_photo` (`CropCut(..., max_side=max_side)`) | an export side above the preview's pixels, or a source-size cut |
| The original | `image_file` without `max_dim` (`send_stored_original`, `source_in_place_response`) | unchanged: sends the RAW file itself, as Download does |

The cut files are keyed by photo and cut variant (`derived_keys.variant`). A full-decode cut is written once and
served from the store afterwards, as every cut is. The first zoom to 8,192 on a 61 MP RAW costs one full decode
(about 7.5 s on one core, §3.3) inside the request's existing engine wait. `DerivedBusyError` and the 503
`share_picture_busy` answers stay as they are.

**Counted:** `op_raw_decode_source_total{source="preview"|"full", reason}`, in the Python API's metrics module
(`src/core/metrics.py`). Reasons are the six above plus `served` for a preview that serves. One `info` log line is
written per full decode, with the reason and the key. The engine's own `op_frame_engine_images{decode_route="cpu_raw"}`
counts the decodes.

**Ingest error kinds after this lane:**

- `no_embedded_jpeg` can no longer happen, so `ERROR_KIND_NO_EMBEDDED_JPEG` and its entries go: `ingest_models.py`,
  `bulk_ingest/source_queue.py`, `_RAW_REFUSAL_KINDS`, `scripts/bench/library_metadata_parity.py` and the tests that
  name it.
- `not_a_raw` and `undecodable_picture` stay.
- The front's `ErrorKind::NoEmbeddedJpeg` stays: it is the front's answer, which Python now reads as a reason.

### 4.8 Formats table, uploads, contracts, docs, settings

- **`examples/formats/accepted.tsv`**:
  - the 29 `raw` rows keep kind `raw`, which drives pairing (`bundles.py`) and the media pass. Their decoder becomes
    `libraw`: the engine's decoder for them, which `decoders_of` must keep switched on. The `.3fr` note reads
    "camera RAW by ExifTool FileType: the embedded JPEG when its long side is at least 3,000 px, else decoded in
    full by LibRaw on the engine"; the others keep "camera RAW suffix";
  - `.tif`, `.tiff` and `.sti` notes: "a TIFF whose content is a camera RAW is decoded as the RAW";
  - the header comment's kind description for `raw` changes to match.
- **`op_config::formats`** (Rust) and **`src/domain/accepted_formats.py`** (Python) move together:
  - `decoders_of` takes `Photo` **and** `Raw` rows;
  - `upload_extensions()` is photo + raw + video, so a RAW can be uploaded. The per-file cap is still
    `MAX_FILE_SIZE_MB` (default 50), which most RAW files exceed; the docs say so;
  - `narrowed_upload_extensions` accepts the RAW suffixes;
  - `src/config/curation.py` reads `upload_extensions()` and follows with no edit.
- **The host-route table test** `every_decoder_of_the_table_is_read_by_a_container_and_no_other_is_named` filters
  `Photo | Raw`.
- **Contracts:** `frame_engine_v1.json` (`cpu_raw`) through `make contracts`. `derived_key_cases.json` is unchanged:
  `raw_previews` stays. No OpenAPI route changes. The front's internal `raw_preview` answer gains `full_width` and
  `full_height` (§4.7). It is not in `contracts/`, and its client parser (`src/clients/photo_path_answers.py`
  `raw_preview_of`) is the contract, tested on both sides.
- **Docs:**
  - `docs/CURATION.md`: the RAW paragraphs under "Photos that are several files", and "Accepted file types";
  - `docs-site/docs/guides/library-memories.mdx` ("A camera RAW is shown by the JPEG inside it": now "by the JPEG
    inside it when that is at least 3,000 px, else decoded in full; zoom, print and export decode it in full");
  - `docs-site/docs/developer-guide/library-memories-dev.mdx` (the **RAW.** bullet: the rule, the constant, the
    fallback reasons; `no_embedded_jpeg` leaves the failure kinds);
  - `docs-site/docs/developer-guide/image-engine.mdx` (the `host/` list gains "camera RAW through LibRaw");
  - `docs-site/docs/guides/library-gallery.mdx` (line 19 stays true; checked);
  - the monitoring page that lists engine metrics, if one does;
  - `CHANGELOG.md` (Unreleased: Added: full RAW decode; Changed: RAW without a usable preview is no longer refused).
  - `docs/design/photo_library/90_owner_questions.md` row E1 stays as the record of its time.
- **Settings:** none. `env.template` is unchanged. The 3,000 px bar is the constant `RAW_PREVIEW_MIN_LONG_SIDE`
  (owner: a constant, not a setting). The development parameters are fixed in code; a setting would be a second
  look to maintain and test.
- **ExifTool metadata:** unchanged (§2).

### 4.9 Renditions, thumbnails, pairs

- Renditions, derivative JPEGs, crop JPEGs, signals and ThumbHash come from the frame the engine decoded: the
  preview when it serves, else the full decode.
- Larger pictures follow §4.7's on-demand rule. Download sends the RAW original (unchanged).
- A RAW beside a JPEG of its stem stays a member of that photo (`src/services/library/metadata/bundles.py`), and
  only the JPEG is decoded (owner, 10 Dec).

### 4.10 Photos already stored

Nothing is re-decoded and nothing is purged. No one runs this code yet (owner, 10 Dec), so no stored previews or
preview-derived results exist that the hybrid would have to replace. The earlier draft's lane R5 is dropped.

### 4.11 Tests that prove Part A (all CPU, all in lanes)

- `scripts/codegen/frame_engine_raw_corpus.py` writes `engine/crates/frame_engine/tests/golden/raw/`:
  - tiny DNGs of a few KB, written by the script's own TIFF/DNG writer (the encoder is not the decoder): RGGB,
    BGGR, 4-colour linear-raw, orientation 6 and 8, a truncated file and a file with a bad strip offset;
  - `cases.json`;
  - reference RGB from an independent run of **the same LibRaw version** with the same parameters. The source is
    rawpy if a rawpy release bundles 0.22.3 (the script asserts `rawpy.libraw_version`); otherwise LibRaw's own
    `samples/dcraw_emul` built from the vendored tree into `.claude/tmp/` with `-w -o 1 -g 2.4 12.92 -q 3 -H 0 -t 0`.
    The script refuses to write goldens on a version mismatch.
- `tests/golden_raw.rs`:
  - frames bit-identical to the references, after the engine's own orientation;
  - `probe` size equals the decoded size;
  - the orientation table: each flip decoded with `user_flip = -1` against `user_flip = 0` plus `orient_host`,
    pixel-identical;
  - the truncated file gives `corrupt` and the bad offset gives `corrupt` or `decoder`; never a panic, never a frame.
- `host/mod.rs` tests: every TIFF, PNG, PSD, JPEG 2000, AVIF of `tests/golden/host` and `tests/golden/formats` keeps
  its container (LibRaw refuses them, §4.2); a tiny DNG is `Raw`; `decoder_allowed` for a narrowed setting without
  RAW suffixes refuses the DNG.
- `tests/host_tiff_sinar.rs` still decodes its synthetic `.sti` as a TIFF, because it carries no sensor data.
- `host/need.rs`: the RAW rows of the floor test. `tests/host_need.rs` (committed fixtures): RAW need between 1 and
  1.5 times the peak.
- `photo/host_tests.rs`: `cpu_raw` route and `reduced` label `raw`.
- Python (lane R2): `tests/domain/` for `CPU_REASONS`, `upload_extensions` and `decoders_of` parity with Rust;
  `tests/curation/` for the `_undecodable` wording.
- **The hybrid (lane R3):**
  - `tests/domain/test_raw_formats.py`: `preview_serves` at 2,999, 3,000 and 3,001 px; aspect at 0.5 % and 0.6 %;
    a `max_side == 0` cut; a padded box that fits and one that does not; renditions only.
  - `tests/curation/test_raw_preview.py`, rewritten around `DecodeInput`, with a fake front and store:
    - a serving preview gives bytes and the reason `served`;
    - `no_embedded_jpeg` gives the RAW file (no error);
    - `not_a_raw` still raises;
    - a cut list asking for 8,192 px gives the RAW.
  - `tests/curation/` for `call_engine`: a preview answered `decoder` is retried once with the RAW; two refusals give
    `undecodable_picture`.
  - Wiring tests (with a recording fake engine) for the four call sites of §4.7's table: each passes its cuts, and an
    8,192 px request on a photo with a 4,416 px preview sends the RAW.
  - `tests/library/test_lone_raw_decision.py`: `no_embedded_jpeg` leaves `TERMINAL_ERROR_KINDS`; `not_a_raw` stays.
  - `engine/crates/op_media/tests/`: `developed_size` on the 16 x 16 DNG of R1's test (flip 0 and flip 6), and an
    error for a non-RAW.
  - `engine/crates/op_api/tests/front/photo_raw_preview.rs`: the answer carries `full_width` and `full_height`.
- **The three fallback cases of §3.6**, each with a committed fixture and a wave check on the real CC0 file. The real
  files enter `format_set_v1` (lane S1); the committed fixtures are small.

  | Case | Committed fixture (lane R3 unless named) | Real file and wave check |
  |---|---|---|
  | **Panasonic DC-GH6**, 1,920 x 1,440 JPEG preview | a header-only JPEG (SOI, SOF0 claiming 1920 x 1440, EOI; about 40 bytes) as the kept preview in the fake store: `decode_input` gives the RAW with reason `preview_small`, and `jpeg_size` reads 1920 x 1440 | `raw.pixls.us/data/Panasonic/DC-GH6/3-2.RW2`: ingest on C ends with `decode_route` `cpu_raw` and the photo width 5,792 |
  | **Phase One IQ4 150MP**, a 640 x 480 bitmap and no JPEG | `op_media::preview::pick` on the recorded ExifTool tags of the file gives `NoJpeg` (extends the existing IIQ test with the real tag set, `engine/crates/op_media/tests/fixtures/exiftool/phase_one_iq4_150mp.json`). Python: the front's `no_embedded_jpeg` answer gives the RAW with reason `no_embedded_jpeg` | `raw.pixls.us/data/Phase One/IQ4 150MP/IQ4_150MP_L_14.iiq`: ingest on C ends `cpu_raw`, the frame reduced to the 100 MP cap (scale 0.81), the photo row at the full size 14,204 x 10,652 |
  | **Canon EOS R5 Mark II CR3**, Canon H.265 (CISZ) preview | (a) R2: `host::container` of a buffer starting `00 00 00 18 'CISZ'` is not `Heif`, LibRaw does not open it, and it answers `decoder`, so a bare H.265 frame can never pass as a picture. (b) The ExifTool tags of the file, recorded as `engine/crates/op_media/tests/fixtures/exiftool/canon_r5m2_cr3.json` (tags only, CC0 source), pinned in `pick`: whatever ExifTool 13 names, the largest JPEG is below 3,000 px or absent. (c) Python: that answer gives the RAW with reason `preview_small` or `no_embedded_jpeg` | `raw.pixls.us/data/Canon/Canon EOS R5m2/RAW.CR3` and `CRAW.CR3`: ingest on C ends `cpu_raw` at 8,222 x 5,488 |

  The two tag fixtures are recorded by the coordinator before the wave, with `exiftool -j -G1 -FileType -JpgFromRaw
  -PreviewImage -OtherImage` (the tags `pick` reads, without `-b`). The lane writes the tests against the shape of
  the existing `pick` tests and fills in the recorded values. The Pixel 8 Pro DNG (a 2,560 px preview) is in the set
  too, with the same check as the GH6.
- `op-frame-engine host-decode` (new CPU subcommand in `engine/crates/frame_engine/src/main.rs`, using
  `host::admit` and `decode_checked` only, no GPU):
  - `--png OUT FILE` writes the upright frame as PNG with no colour profile;
  - `--sweep LIST --root DIR` prints one JSON line per file: status, container, size, need, seconds, refusal
    reason.
  - Used by §5 and §6, and by a person asking why a RAW was refused. Test: `tests/native/` gains a case for it under
    marker `native`.
- A **fuzz smoke** (lane R2): `cargo fuzz` is not in the toolchain gates. Instead, a test feeds 2,000 seeded
  mutations of the tiny DNGs (bit flips, truncations, IFD offset swaps; seed fixed) through `admit` and
  `decode_checked`, and requires an answer or a refusal for each, never an abort. It is marked `#[ignore]` with
  reason "wave: 2,000 decodes" and run in the wave.

## 5. Part B: the format sweep against v0.7.0

### 5.1 The set (`format_set_v1`)

`scripts/datasets/fetch_format_set.py` (lane S1) writes `artifacts_local/datasets/format_set_v1/` and the tracked
manifest `scripts/datasets/manifests/format_set_v1.json`. Each file has a row: path, format, source URL, licence,
licence URL, SHA-256, bytes, how it was made (fetched, or the encoder and its version and flags), why it was chosen.

- **Scene photo**: one COCO val2017 photo from `coco_va_200` with at least two `person` boxes of area at least 32²
  and legible text. Rule: the lowest image id that meets both, read from the COCO and COCO-Text annotations; the
  rule is recorded in the manifest. It is re-encoded losslessly or near-losslessly into the formats below, so B and
  C get the same scene in every container.
- **Real originals** where a licensed one exists, from §3.5.
- **Encoders** run once, in a throwaway `debian:trixie-slim` container pinned by digest, by the coordinator.
  Recipe: the script's `encode` subcommand prints the `docker run` argv; the lane never runs Docker.
  Encoders: `jpegtran -progressive` (lossless, so the progressive file has the baseline's pixels), ImageMagick for
  CMYK JPEG, BMP and PSD (as the corpus script does), `cwebp`, `heif-enc` (x265), `avifenc`, `cjxl` (lossy, and
  `--lossless_jpeg=1` from the scene JPEG), `opj_compress` (`.jp2` and `.j2k`).

| Format | Files |
|---|---|
| JPEG | scene baseline 4:2:0; scene progressive (`jpegtran`); scene CMYK (ImageMagick); one real progressive original from `commons_hires_500` (SOF2 checked) |
| PNG | scene 8-bit RGB; scene 16-bit RGB |
| WebP | scene lossy; scene lossless |
| TIFF | one real Commons TIFF photo; scene LZW |
| GIF, BMP | one real Commons GIF; scene BMP |
| HEIC | one real conformance file (if licensed); scene `heif-enc` |
| AVIF | one real `av1-avif` test file; scene `avifenc` |
| JPEG XL | one `libjxl/conformance` file; scene lossy; scene JPEG recompression |
| JPEG 2000 | one real `openjpeg-data` file (if licensed); scene `.jp2` and `.j2k` |
| PSD | scene (ImageMagick, layered) |
| SVG | one real Commons SVG with text |
| RAW | from the CC0 part of the metadata test set, among files LibRaw decoded in §3.1: up to 3 per extension for CR2, CR3, NEF, ARW, RAF (X-Trans), ORF, RW2, PEF, SRW, 3FR, IIQ, DNG (camera and phone), RWL; at least one with flip 5 or 6 and one 4-colour or linear DNG; chosen with seed 20261210, rule in the manifest. **Plus the 26 files of the preview survey (§3.6, URLs in `previews.md`)**, which carry both paths: 19 preview-path files and 7 full-decode files (the measured survey: the Leica Q2 DNG fails the preview aspect check, so it decodes in full), including the GH6, Phase One IQ4, R5 Mark II and Pixel 8 Pro cases. Each RAW row records its expected path (`preview` or `full`) and reason from `preview_serves`, computed by S1 from the survey sizes. |

### 5.2 How the two outputs are made

The three-stack bed of [plan 05 §5](05_video_and_detector_speed_plan.md) runs stacks **B** (published v0.7.0,
`davidamacey/openprocessor-*:0.7.0`, retagged `opbench-b/*:0.7.0` by `docker/bench/three_stacks/up.sh images b`)
and **C** (`int/v080` at the wave's merge commit). Projects are `opbench-b` and `opbench-c`; GPU 0. The rows are
untimed, so they run in the coordinator's test wave under the shared host lock, not in a quiet window. Stack A is
not used.

- **Models:** the bed's `BENCH_MODELS` is detector plus faces. The sweep needs every branch, so lane S2 adds a
  model-set option to `up.sh env` (for example `--models full`, with `BENCH_MODELS_FULL` in `config.env`). The full
  set is the detector, SCRFD, ArcFace, the core encoder `OP_CORE_ENCODER` and the OCR pair, by the names each tag's
  model repository uses. Lane S2 reads `up.sh` first. `v8-bench3-fix` owns `scripts/research/bench3/*` while it
  runs, so S2 starts after it merges.
- **Level 1, model outputs:** `format_sweep.py dump --stack B|C --api-url ... --set-dir ... --out ...` posts each file
  to `POST /analyze` with `include_embedding=true`, `include_face_embeddings=true`, `enable_ocr=true`,
  `confidence=0.25` and `face_confidence=0.5`. It keeps detections by class **name**, face boxes, scores and
  embeddings, the frame embedding, and OCR lines, plus the reported image size.
  - **RAW:** C gets the RAW bytes, which an inference route decodes in full (§4.7 step 6). B gets
    `op-frame-engine host-decode --png` of the same RAW, produced before the window from C's built binary (CPU).
    Both model stacks then see the same pixels: B through its PNG route, C through LibRaw.
- **Level 2, ingest outputs** (quality signals and renditions): `format_sweep.py ingest` ingests the set into one
  fresh library project per stack through the bed's L2 client (`scripts/research/bench3/clients/ingest.py`, which
  deletes the project after). For each photo it reads
  `GET /curation/projects/{project}/library/photos/{image_id}` (`width`, `height`, `signals`, `objects`, `faces`,
  `text`, `preview_url`) and fetches the preview picture. RAW files take the hybrid on C:
  - A **preview-path** RAW is ingested as the RAW by **both** stacks. v0.7.0's preview path and v0.8's hybrid
    then decode the same embedded JPEG, so the bars apply directly. C must also report reason `served`, a
    non-`cpu_raw` route, and the full developed size as `width` and `height` (B reports the preview's size, so F1's
    size check compares C against LibRaw's `developed_size`, not against B).
  - A **full-decode** RAW is ingested as the RAW by C, and B ingests C's PNG of it. v0.7.0 cannot take such a file
    whole: it refuses it `no_embedded_jpeg`, or decodes a sub-3,000 px preview.
- **Level 3, full resolution on demand** (C only, RAW only): for each preview-path RAW of level 2,
  `GET /curation/projects/{project}/images/{image_id}/file?max_dim=8192`. The answer's long side must equal
  min(8,192, the full developed long side), which is larger than the preview's. C's
  `op_frame_engine_images{decode_route="cpu_raw"}` must grow by one per photo on the first request and not on a
  repeat (the cut is kept).
- **Informational rows (no bar):**
  - For the preview-path RAWs, C's level-1 outputs (full decode of the bytes) against level 2 (preview): how far
    the preview-derived outputs are from the full decode (detection agreement, face count, frame-embedding cosine,
    OCR identity). It shows what the 3,000 px bar costs in model output. The owner can revisit the constant on it.
  - The engine's decode seconds per container, from C's `op_frame_engine_stage_seconds`.
- **Compatibility first**, as plan 05 §5.3 requires: one file through each stack's `/analyze` and the photo detail.
  A field a tag lacks is dropped from the comparison and named in the report. A stack is never changed.

### 5.3 Bars, fixed before any run (`format_sweep.py compare`)

The bars apply per file, B against C, using the §9.3 agreement bars of [00_plan.md](00_plan.md) at the level of
one photo. A file passes only if every bar that applies to it passes.

| Id | What | Bar |
|---|---|---|
| F1 | decode | C answers ok, with the same width, height and `frame` as B |
| F2 | detections | every box with score at least 0.30 (operating 0.25 + 0.05) pairs one to one with a box of the same class **name** at IoU at least 0.9, both ways; a box within 0.05 of 0.25 may stay unpaired (the pairing of `scripts/research/bench3/accuracy_equal.py`, imported, not copied) |
| F3 | faces | the same number of faces scoring at least 0.55; matched by IoU at least 0.9; ArcFace cosine at least 0.999 on every match |
| F4 | frame embedding | cosine at least 0.999 |
| F5 | OCR | the same multiset of line texts |
| F6 | quality signals | the same keys; numeric values within 0.01 absolute or 1 % relative, whichever is larger; text values identical |
| F7 | renditions | the preview picture has the same size; PSNR at least 40 dB against B's |
| F8 | RAW decode (C only, CPU, before the window) | the `host-decode --sweep` of every set RAW answers ok; its PNG equals the corpus generator's reference for the same file (bit-identical, §4.11 method) |
| F9 | hybrid path (C, level 2) | each RAW takes the path and reason its manifest row expects; a preview-path photo's `width` and `height` equal `developed_size`; a full-decode photo's route is `cpu_raw` |
| F10 | full resolution on demand (C, level 3) | the served long side is min(8,192, the full long side); exactly one full decode per photo, none on the repeat |

A failed file goes back to one lane as code work, named with its row. If the cause is a model-family difference
that the family gates (00_plan §9.3) already record for the same photo, the row cites that gate result instead of
passing silently. The report (`{"value": passed_files, "unit": "files", "raw": {...}}` as its last line, per the bed
rule) is kept under `artifacts_local/bench3/format_sweep/<date>/`. The summary goes into
[02_sources.md](02_sources.md) §E as "Format sweep".

### 5.4 The RAW coverage row (CPU)

`op-frame-engine host-decode --sweep` runs over all 1,950 RAW files of the metadata test set (CPU, 24 processes,
about 10 minutes [P]). The test set's local copy is restored from its NAS copy per
`artifacts_local/datasets/REGISTRY.md` if absent.

- Bar: at least 1,881 files decode (the LibRaw 0.22.2 count of §3.1).
- Every refusal falls in the known list of §3.1, plus lossy DNG if `USE_JPEG` is not wired. Any other refusal is
  red.
- The per-extension table goes into the report and into `docs/CURATION.md` as one sentence with the counts.

### 5.5 When it runs, and why it is not a duplicate

The sweep runs once in this plan's wave and once more in the **release acceptance run** on the release images.
The second run is the only check of the shipped binaries on every format. No other row sends non-JPEG formats
through both engines, so neither run repeats a family gate, which uses COCO JPEGs only.

## 6. Part C: memory formulas measured

- **Samples**, made by S1's script in the same container recipe (§5.1) and listed in
  `artifacts_local/datasets/format_set_v1/host_need_samples.json`:
  - RAW: the six files of §3.3, plus one 4-colour DNG, plus one half-size case (the 151 MP IIQ under a 25 MP cap);
  - HEIC (`heif-enc`) and AVIF (`avifenc`) at 24 MP and the largest each encoder writes up to 150 MP;
  - JPEG XL (`cjxl`) at 24 and 150 MP;
  - JPEG 2000 (`opj_compress`, 6 decomposition levels) at 24 and 150 MP, full and reduced (cap 25 MP).

  The 24 MP sources come from `commons_hires_500`. The 150 MP source is the public 9999 x 14999 JPEG of
  [large_photo_decode_plan.md](../large_photo_decode_plan.md).
- **Harness** (lane M1): `engine/crates/frame_engine/tests/host_need.rs` gains a mode driven by the variable
  `HOST_NEED_SAMPLES` (path to that JSON). Each listed file runs in its own child process, as the existing JPEG
  rows do, under the cap the list names. Bar, unchanged: `peak <= need <= 1.5 * peak`. When the variable is set,
  every listed file must exist and pass (never skip). When it is unset, the mode reports nothing and the committed
  rows run as today.
- **Formulas:** `raw::peak` as in §4.3; `heic::peak`, `jxl::peak` and `jp2::peak` as today until measured. A wave
  red goes to one lane (M2) that changes only the formula that failed, cites the measured row in its doc comment,
  and updates `need::WORST_PEAK_BYTES_PER_PIXEL` only if a measured path exceeds 24.
- **Outside this plan:** libheif's own memory cap (`max_total_memory`, libheif-rs features `v1_19` and `v1_20`). The
  development host links libheif 1.17, so it stays out; HEIF keeps relying on the engine's reserve.

## 7. Sequencing

```
R1 libraw_sys ──┬──> R2 raw host route ──────────┐
                └──> R3 hybrid (preview rule,    ├──> wave W8 (coordinator) ──> release acceptance (sweep again)
                     fallback, on-demand, size) ─┤
S1 format set ───────────────────────────────────┤
S2 format sweep tool ────────────────────────────┤
M1 host_need real mode ──────────────────────────┤
R4 docs (after R2 and R3 merge) ─────────────────┘
```

- **Now, in parallel:** R1, S1, M1, and S2 once `v8-bench3-fix` has merged.
- **R2 and R3** start when R1 merges. Their files are disjoint (§8). R3 needs `libraw_sys` for
  `op_media::raw_size`, and its Python tests use a fake engine, so it does not wait for R2. Merge R2 first.
- **R4** writes from the names of this plan and merges after R2 and R3.
- **Wave W8**, on the merged tree, in order:
  1. one engine image build, plus the main image for the front's `raw_preview` change;
  2. CPU rows: the RAW coverage row (§5.4), F8, the fuzz smoke, `host_need` with `HOST_NEED_SAMPLES` (§6);
  3. bed B and C up (untimed, GPU 0, shared host lock): F1 to F7, F9 (level 2), F10 (level 3);
  4. the offline suite, `-m native`, `cargo test --workspace`, `.venv/bin/pre-commit run --all-files` and
     pre-push, and `scripts/docs/check_docs_vs_code.py`.

  Before the wave, the coordinator records the two ExifTool tag fixtures of §4.11 and runs S1's `fetch` and
  `encode`. Reds go back to one lane each.

## 8. Part D: lane cards

Every lane follows [01_lane_cards.md](01_lane_cards.md) "Rules for every lane": worktree `.claude/worktrees/<lane>`,
the main checkout's `.venv` and `node_modules`, its own `CARGO_TARGET_DIR`, one commit per concern with hooks on,
red first, and light checks only. Every brief carries the corner-cut checklist:

- names come from the code;
- keep-lists;
- deviations are asked first;
- no dead code, no shim;
- contracts are regenerated in the same commit;
- docs are updated;
- cleanup is reported.

Every brief also cites the official pages it read: LibRaw API and data-structure pages, the cargo-deny and bindgen
docs, `image` and `libheif-rs` docs.rs at the pinned versions. Model: Sonnet (effort in each card).

| # | Lane | Files (disjoint) | Red first | Done when | Owed to the wave |
|---|---|---|---|---|---|
| R1 | **`v8-libraw-sys`**, Sonnet high | `engine/crates/libraw_sys/**` (new), `engine/Cargo.toml`, `engine/Cargo.lock`, `scripts/codegen/check_layering.py` (rows), `scripts/codegen/libraw_bindings.sh` (new), `.pre-commit-config.yaml` (excludes), `docker/frame-engine/vendored-c-libraries.cdx.json`, `ATTRIBUTION.md`, `engine/deny.toml` (comment), `docs/design/v080_rust/03_upstream_ledger.md` | a crate test that builds a 16 x 16 RGGB DNG in memory (as `host_tiff_sinar.rs` builds a TIFF), opens and unpacks it through the raw bindings, and fails before the build script exists; bindgen layout tests | `cargo test -p libraw_sys --locked`, clippy, doc and `cargo deny check licenses bans sources` green; the layering check passes with the new rows and fails on a planted edge | the engine image build (W8 step 1) |
| R2 | **`v8-raw-host`**, Sonnet high | `engine/crates/frame_engine/src/host/raw.rs` (new), `host/mod.rs`, `host/need.rs`, `photo/source.rs`, `photo/host_tests.rs`, `metrics.rs`, `src/main.rs` (`host-decode`), `engine/crates/frame_engine/Cargo.toml`, `tests/golden_raw.rs` (new), `tests/golden/raw/**` (new), `tests/host_need.rs` (committed RAW rows only), `tests/golden/metrics_families.json`; `engine/crates/op_config/src/formats.rs` (`decoders_of`, `upload_extensions`); `engine/crates/op_engine_client/src/answer/branches.rs`; `examples/formats/accepted.tsv`; `src/domain/accepted_formats.py`, `src/domain/decode_route.py`; `contracts/json/frame_engine_v1.json` (generated); `scripts/codegen/frame_engine_raw_corpus.py` (new); `tests/native/` (one `host-decode` case); Python tests in `tests/domain/` for the above | §4.11's engine list: goldens, orientation table, container order (including the bare CISZ H.265 buffer), refusal statuses, `cpu_raw`, the floor rows | every §4.11 test green; `make contracts-check` clean; hooks on touched files | F8, fuzz smoke, coverage row, F1 to F7 |
| R3 | **`v8-raw-hybrid`**, Sonnet high; after R1 merges, beside R2 | Python: `src/domain/raw_formats.py` (`RAW_PREVIEW_MIN_LONG_SIDE`, `preview_serves`), `src/domain/jpeg_markers.py` (`jpeg_size`), `src/services/curation/raw_preview.py` (`DecodeInput`, the rule, no-preview fallback), `src/services/curation/ingest_gpu_decode.py` (`call_engine` passes `derived` to `decode_input`, the one retry with the RAW, `_raw_failure`, `_RAW_REFUSAL_KINDS`, `_undecodable` wording of §4.6), `src/services/engine_inference.py` (the new `decode_input` result), `src/services/curation/ingest_models.py` and `bulk_ingest/source_queue.py` (`ERROR_KIND_NO_EMBEDDED_JPEG` out), `src/clients/photo_path_answers.py` (`full_width`, `full_height`), the ingest step that writes `photos.width` and `photos.height` (found from `src/services/curation/ingest_index.py`; normalisation untouched), `src/core/metrics.py` (`op_raw_decode_source_total`); Rust: `engine/crates/op_media/src/raw_size.rs` (new), `op_media/src/lib.rs`, `op_media/Cargo.toml`, `op_media/tests/fixtures/exiftool/*.json` and the `pick` tests, `engine/crates/op_api/src/photo_path/raw_preview.rs` (answer fields), `engine/crates/op_api/tests/front/photo_raw_preview.rs`, `scripts/codegen/check_layering.py` (the `op_media` row); scripts: `scripts/bench/library_metadata_parity.py`, `scripts/bench/library_picture_check.py` (a refusal now means both the preview and the RAW failed: the second decoder reads the RAW with `rawpy`), `requirements-test.txt` (`rawpy` pin; the coordinator installs it into the shared `.venv` first); tests of §4.11 "The hybrid" and the three fallback cases | `preview_serves` at the 3,000 px edge and the cut rules; `no_embedded_jpeg` -> RAW, not an error; the retry; an 8,192 px whole-frame request on a 4,416 px preview sends the RAW; `developed_size` of the tiny DNG; the GH6, Phase One and R5 Mark II fixtures | the touched Rust crates' tests, clippy and doc green; the touched Python tests, ruff and mypy green; hooks on touched files; the report lists every reader of `photos.width` and `photos.height` it checked | F9, F10, the three fallback rows on real files |
| R4 | **`v8-raw-docs`**, Sonnet medium (or Haiku for the mechanical part) | the docs of §4.8 and `CHANGELOG.md` | `scripts/docs/check_docs_vs_code.py` on each touched page | the docs checker and naming-leak scan green; every sentence names code that exists after R2 and R3 | docs check on the merged tree |
| S1 | **`v8-format-set`**, Sonnet medium | `scripts/datasets/fetch_format_set.py` (new), `scripts/datasets/manifests/format_set_v1.json` (new), its tests under `tests/scripts/` (fake downloads, licence refusal, selection rules) | a row without a licence is refused; the scene rule picks the same id from a fixture annotation file; the RAW pick is stable for the seed; the 26 survey files carry the expected path and reason `preview_serves` gives for their recorded sizes (imported from `src/domain/raw_formats.py` once R3 merges; until then the expectation column is written from the plan's §3.6 table) | tests green; `--list-only` prints the plan; the `encode` subcommand prints the container argv and runs nothing | the coordinator runs `fetch` and `encode` before W8 (network, Docker) |
| S2 | **`v8-format-sweep`**, Sonnet medium; after `v8-bench3-fix` merges | `scripts/research/bench3/format_sweep.py` (new), `docker/bench/three_stacks/up.sh` and `config.env` (model-set option), tests under `tests/scripts/` with canned `/analyze` and photo-detail answers | each bar F1 to F7, F9 and F10 fails on a planted difference (a box moved below IoU 0.9, a missing face, cosine 0.998, one OCR line changed, a signal off by 2 %, a preview at 39 dB, a RAW on the unexpected path, a 4,416 px answer to `max_dim=8192`, a second full decode on the repeat); class identity by name (a swapped class index with the same name passes) | tests green; `--dry-run` against canned answers prints the report shape | F1 to F7, F9, F10 in W8 |
| M1 | **`v8-host-need-real`**, Sonnet medium | `engine/crates/frame_engine/tests/host_need.rs` (the `HOST_NEED_SAMPLES` mode only; R2 owns its RAW committed rows: M1 merges after R2 or rebases its hunk) | with the variable set to a list naming a missing file, the test fails | the mode builds and is inert without the variable | §6 measurement in W8 |
| M2 | **`v8-need-fix`**, Sonnet medium; only if W8's §6 row is red | the formula module that failed (`host/heic.rs`, `host/jxl.rs`, `host/jp2.rs` or `host/raw.rs`), `host/need.rs` if the worst path moves | the measured row (cited in the doc comment) | the next wave's §6 row green | §6 rerun |
| W8 | **Wave** (coordinator) | §7 | | every row green; results into [02_sources.md](02_sources.md) §E and the report folder | |

## 9. Part E: risks and the owner's answers

### 9.1 Risks

1. **LibRaw is C++ and has a CVE history, and it runs in process** (owner answer Q4). A crafted file could crash
   the engine process, which takes every photo in flight with it. A retried ingest could then crash it again.
   Mitigations:
   - the newest release, 0.22.3;
   - the fuzz smoke of §4.11;
   - the ledger row that tracks upstream fixes.

   libheif (C++) and libjpeg-turbo (C) already carry the same exposure. Under the hybrid, LibRaw sees only the
   fallback files and the on-demand requests.
2. **CPU cost.** A full decode takes 4 to 8 s per Bayer RAW and about 16 s per X-Trans RAW on one core [E]. It is
   paid by the RAWs without a usable preview and by the first full-resolution request of a photo. That first zoom
   to 8,192 on a 61 MP RAW waits about 7.5 s inside the request's engine wait; the cut is kept afterwards. The GPU
   path (§3.3) waits for a measured run.
3. **Two looks in one library, and on one photo.** A preview-path photo shows the camera's picture style, while a
   full-decode photo, and the on-demand zoom, print and export of any RAW, show LibRaw's neutral development (owner
   answer Q2).
   - Zooming into a preview-ingested photo can change its colour and brightness at the 2,048 px level.
   - A printed or exported RAW is the neutral development, not the camera look the grid showed.
   - The model outputs of the two kinds also differ. The informational row of §5.2 measures by how much.
4. **Coverage gaps** (61 of 1,950 public files [E]): GoPro GPR, Nikon HE/HE*, the newest Nikon Z5_2 and Z50_2,
   some Samsung DNGs, lossy DNG if `USE_JPEG` is not wired, and DNG 1.7 with JPEG XL (needs the Adobe DNG SDK).
   A file whose preview serves still ingests. It fails only if it needs the full decode, with a plain reason
   counted by the new metric. Upgrades go through the upstream ledger.
5. **The recorded size is not the decoded size** for a preview-path photo (§4.7). Boxes are normalised on the
   decoded preview, and the 0.5 % aspect bar keeps them within that tolerance on the full decode. A reader of
   `photos.width` and `photos.height` that converts pixels against the preview's own pixels would be wrong. R3
   lists and checks every reader.
6. **Vendored source** adds about 5 MB and a manual upgrade step (§4.1).
7. **File sizes.** RAW files are 25 to 160 MB. The upload cap (`MAX_FILE_SIZE_MB`, 50) refuses most RAW uploads
   until raised; folder ingest is unaffected. Keyed reads stop at `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` (256), which an
   uncompressed 150 MP IIQ can pass: refused `too_large`, with the setting named in the docs.
8. **The 3,000 px bar rests on 26 files**, one or two models per make (`previews.md`). The share of each path
   across the 1,950-file set is not measured by this plan. The `raw_preview` front call and `jpeg_size` read it
   without decoding, if the owner wants the census before the release.

### 9.2 The owner's answers (10 Dec 2026)

| Question | Answer | Where it lands |
|---|---|---|
| Mode | Hybrid: the embedded JPEG when its long side is at least 3,000 px; the full LibRaw decode when it is smaller or missing, and on demand for full-resolution zoom, print and export. The bar is a named constant, not a setting. | §0, §4.7 |
| Q1, re-decode stored RAW photos | Not needed: no one runs this code yet. The re-decode lane and the purge of stored previews are dropped. | §4.10 |
| Q2, development | Neutral: camera white balance, sRGB, auto-brightness. | §3.2 |
| Q3, RAW beside its JPEG | The JPEG is the photo; the RAW is its member file. | §4.9 |
| Q4, isolation | LibRaw runs in process. | §9.1 risk 1 |

No question is open.

## 10. Sources (read 2026-12-10)

- LibRaw:
  - download page and releases: https://www.libraw.org/download
  - repository, licence (LGPL-2.1 or CDDL-1.0) and tags `0.22.3`, `0.22.2`: https://github.com/LibRaw/LibRaw
  - Changelog (0.22 of 2025-12-25: DNG 1.7 via the Adobe DNG SDK, new Canon, Sony, Fuji bodies; snapshot 202611:
    Nikon HE, TALOS-2026 fixes, CR3 limits): https://raw.githubusercontent.com/LibRaw/LibRaw/master/Changelog.txt
  - C++ API (`open_buffer`, `unpack`, `dcraw_process` "intended solely for demonstration and testing purposes",
    `dcraw_make_mem_image`, `adjust_sizes_info_only`, `adjust_to_raw_inset_crop` "SHOULD be used after
    LibRaw::unpack()", `copy_mem_image`): https://www.libraw.org/docs/API-CXX.html
  - C API (function list): https://www.libraw.org/docs/API-C.html
  - data structures and error codes (`max_raw_memory_mb`, `use_camera_wb`, `use_camera_matrix`, `highlight`,
    `output_color`, `output_bps`, `gamm`, `no_auto_bright`, `user_qual`, `half_size`, `user_flip`,
    `LIBRAW_FILE_UNSUPPORTED`, `LIBRAW_UNSUFFICIENT_MEMORY`, `LIBRAW_DATA_ERROR`, `LIBRAW_TOO_BIG`):
    https://www.libraw.org/docs/API-datastruct-eng.html
  - overview (one processor per thread): https://www.libraw.org/docs/API-overview.html
  - supported cameras: https://www.libraw.org/supported-cameras
- Debian trixie `libraw-dev` 0.21.4: https://packages.debian.org/trixie/libraw-dev
- Rust bindings:
  - crates.io API for `rsraw-sys`, `rsraw`, `libraw-rs-sys`, `rawler` (versions and dates above);
  - https://github.com/RyanBluth/rsraw (fork with LibRaw 0.22.3, `rsraw-sys/Cargo.toml` features `bindgen`, `openmp`);
  - https://github.com/hexilee/rsraw (crates.io 0.1.1, vendors 0.21.3);
  - https://github.com/paolobarbolini/libraw-rs (master vendors 0.21.4, crates.io 0.0.4 vendors 0.20.1).
- dnglab and rawler:
  - https://github.com/dnglab/dnglab (LGPL-2.1, releases, `SUPPORTED_CAMERAS.md`);
  - `rawler/Cargo.toml` (licence, `jxl-oxide`, `rayon`);
  - https://docs.rs/rawler/latest/rawler/imgop/develop/index.html and its source `develop.rs` (steps, PPG and
    bilinear demosaic, no highlight step, whole-image f32 clone).
- rawloader and imagepipe: https://github.com/pedrocr/rawloader, https://github.com/pedrocr/imagepipe.
- FSF licence list (LGPL-2.1 compatible with GPL-3.0 and so with AGPL-3.0): https://www.gnu.org/licenses/license-list.html
- cargo-deny licence configuration: https://embarkstudios.github.io/cargo-deny/checks/licenses/cfg.html
- NVIDIA NPP colour debayer (`nppiCFAToRGB_*`, bilinear):
  https://docs.nvidia.com/cuda/archive/11.5.1/npp/group__image__color__debayer.html
- NVIDIA Holoscan Bayer demosaic operator: https://docs.nvidia.com/holoscan/sdk-user-guide/modules/vision
- Immich:
  - system settings, "Prefer embedded preview": https://immich.app/docs/administration/system-settings/
  - CR3 C-RAW issue: https://github.com/immich-app/immich/issues/25229
  - Nikon HE discussion: https://github.com/immich-app/immich/discussions/7826
  - embedded preview discussion: https://github.com/immich-app/immich/discussions/5758
- PhotoPrism: https://docs.photoprism.app/getting-started/config-options/,
  https://docs.photoprism.app/getting-started/faq/, https://github.com/photoprism/photoprism/issues/5673
- darktable lighttable preferences:
  https://docs.darktable.org/usermanual/development/en/preferences-settings/lighttable/
- ExifTool supported formats: https://exiftool.org/#supported
- Sample sets:
  - https://raw.pixls.us/ (CC0 per upload, the non-CC0 view)
  - https://github.com/AOMediaCodec/av1-avif (BSD-2-Clause)
  - https://github.com/libjxl/conformance (BSD-3-Clause)
  - https://github.com/libjxl/testdata (CC-BY-4.0)
  - https://github.com/nokiatech/heif_conformance and https://github.com/uclouvain/openjpeg-data (no licence
    field; README checked per file)
- Preview sizes: `artifacts_local/raw_decoder_survey_20261210/previews.md` (26 CC0 files, rawpy 0.28.0 / LibRaw
  0.22.2 `extract_thumb`, source URLs listed there).
- LibRaw's H.265 preview:
  - `libraw/libraw_const.h` (`enum LibRaw_thumbnail_formats`: `LIBRAW_THUMBNAIL_H265 = 6`; `enum
    LibRaw_image_formats`: `LIBRAW_IMAGE_H265 = 4`):
    https://github.com/LibRaw/LibRaw/blob/master/libraw/libraw_const.h
  - `src/decoders/unpack_thumb.cpp` (the `CISZ` check):
    https://github.com/LibRaw/LibRaw/blob/master/src/decoders/unpack_thumb.cpp
  - `doc/API-datastruct.html` (`LIBRAW_IMAGE_H265` "is not complete HEIC file but several MP4 boxes plus image
    data"; `LIBRAW_THUMBNAIL_H265` "a H.265 data frame (read from RAW file as is)"):
    https://www.libraw.org/docs/API-datastruct-eng.html
- Measured here: `artifacts_local/raw_decoder_survey_20261210/` (coverage JSON lines). The §3.3 timings were taken
  with rawpy 0.28.0 in a throwaway venv that has been removed.

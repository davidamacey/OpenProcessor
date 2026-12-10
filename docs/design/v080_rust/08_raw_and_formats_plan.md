# v0.8.0 plan 08: full camera RAW decode, and every photo format proven end to end

Status: **plan only; nothing built.** Written 2026-12-10 on `int/v080` at `1c26b2a5ca`. Paths are relative to the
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

1. **A camera RAW file is always decoded in full.** The sensor data is demosaiced; the embedded preview is never
   used.
2. **Every supported format is proven end to end** on the v0.8 GPU engine, with the model outputs compared against
   the v0.7.0 engine.

## 1. The decisions of this plan, in one table

| Topic | Decision | Where |
|---|---|---|
| RAW decoder | **LibRaw 0.22.3**, the newest release (tag `0.22.3`), built from its unmodified source as a static library inside a new workspace crate `engine/crates/libraw_sys`. It runs on the CPU decode lanes of the host route. | §3.1, §4.1 |
| Why LibRaw | On the 1,950 public RAW files of the metadata test set, LibRaw decodes **1,881 (96.5 %)** and rawler 0.8.0 decodes **1,792 (91.9 %)** [E]. LibRaw also has a documented raw-memory limit, AHD and X-Trans demosaic, highlight modes, and 18 years of maintenance. | §3.1 |
| Development | Camera white balance; the camera matrix to sRGB; the sRGB tone curve; LibRaw's auto-brightness; highlights clipped; AHD for Bayer sensors and one-pass X-Trans; 8-bit output. The engine applies the orientation itself (`orient_host`). No inset crop. No setting. | §3.2, §4.4 |
| CPU or GPU | **CPU now.** Measured cost: 4 to 8 s per 24 to 61 MP photo on one core, and 16 s for a 40 MP X-Trans photo [E]. A GPU demosaic is a later phase, taken only if a measured run shows the CPU decode limiting ingest. | §3.3 |
| Detection | By content. The JPEG, HEIF, PNG, JPEG XL, JPEG 2000, PSD and SVG signatures are checked first. A file the `image` crate takes for GIF, BMP or WebP is `image`. Every other file (TIFF signature or unknown) is asked of LibRaw: if LibRaw opens it, it is `raw`; if not, it is `image`. | §4.2 |
| Route name | New decode route **`cpu_raw`** (contract `frame_engine_v1.json`, `CPU_REASONS`). | §4.6 |
| Refusals | No new status. LibRaw "unsupported" maps to `decoder`, a data or I/O error to `corrupt`, a size limit to `huge`. A new counter `op_frame_engine_host_refusals_total{container,reason}`. Python words the reason plainly. | §4.6 |
| Embedded-JPEG path | **Deleted**: the internal front call `raw_preview`, the `raw_previews` derived kind, `decode_input`, and the ingest kinds `not_a_raw` and `no_embedded_jpeg`. | §4.7 |
| RAW + JPEG pairs | Unchanged: the JPEG is the photo and the RAW is its member file (question Q3). | §4.9 |
| Photos already ingested from the preview | A periodic tick and a job re-decode them, and the old preview files are purged (question Q1). | §4.10 |
| Format sweep | One tool, `scripts/research/bench3/format_sweep.py`. It sends 40-odd public files to the published v0.7.0 stack (B) and to v0.8 (C) in the three-stack bed, on GPU 0, then applies bars fixed here. A RAW goes to C as the RAW, and to B as C's own developed frame saved as PNG. | §5 |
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
  (`host/jp2.rs`). This plan carries out E1's "full RAW decode later" and changes nothing about the other seven.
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
safety. That is answered by the newest release, a fuzz smoke, and question Q4.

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
| Brightness | `no_auto_bright` 0, `bright` 1.0, `auto_bright_thr` 0.01 (defaults) | brightens until 1 % of pixels clip | close to a camera JPEG's exposure; question Q2 |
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
- **Throughput [P].** With 24 decode lanes (`OP_FRAME_ENGINE_LANES` defaults to physical cores), 24 MP Bayer RAWs
  come to about 6 photos/s, CPU-bound. A 10,000-RAW library takes about 30 minutes; through the embedded JPEG it was
  GPU-bound and far faster. The owner's rule accepts this cost.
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

### 4.7 Deleted: the embedded-JPEG path (no shim)

Every one of these goes in the same lane (R3). Names are from the code; the lane re-checks them with `rg`.

| Side | Delete or change |
|---|---|
| Rust front | `engine/crates/op_api/src/photo_path/raw_preview.rs` (route `/internal/photo-path/v1/raw_preview`); its `.merge` in `photo_path/mod.rs`; `ErrorKind::NotARaw` and `ErrorKind::NoEmbeddedJpeg` in `photo_path/wire.rs`; `engine/crates/op_api/tests/front/photo_raw_preview.rs` and its `mod` in `tests/front/main.rs`; the RAW case in `tests/front/photo_bucket/files.rs`; `DerivedKind::RawPreviews` in `forward/store_file.rs` |
| ExifTool crate | `engine/crates/op_media/src/preview.rs` and its `mod`; `ExifToolPool::read_picture` in `op_media/src/exiftool/mod.rs` (its only caller is `preview.rs`); the preview cases of `op_media/tests/exiftool_real.rs` |
| Storage | `DerivedKind::RawPreviews` and `StorageKey::raw_preview` (`op_storage/src/keys.rs`), the `raw_previews` entry of `op_storage/src/derived.rs`, the case in `op_local_file/src/key.rs`; `scripts/codegen/derived_key_cases.py`, then regenerate `contracts/json/derived_key_cases.json` and `frame_engine/tests/derived_key_cases.rs` |
| Formats crate | `op_config::formats::raw_file_types` and `picture_file_types`, whose only callers are in `preview.rs`, and their tests |
| Python | `src/services/curation/raw_preview.py`; `PhotoPathClient.raw_preview` (`src/clients/photo_path.py`) and `RawPreview`, `raw_preview_of` (`src/clients/photo_path_answers.py`); `raw_preview_key` (`src/domain/storage_keys.py`); `RAW_PREVIEWS`, `raw_preview_path` (`src/domain/derived_keys.py`); `_raw_preview` and `RAW_PREVIEW` (`src/services/erasure/files.py`); `stale_raw_previews`, `forget_old_raw_previews` (`src/services/curation/ingest_refresh.py`) and their use in `ingest_index.py`; `decode_input`, `_raw_failure` and `_RAW_REFUSAL_KINDS` in `ingest_gpu_decode.py` and the `decode_input` call in `src/services/engine_inference.py`; `ERROR_KIND_NOT_A_RAW` and `ERROR_KIND_NO_EMBEDDED_JPEG` (`ingest_models.py`) and their entries in `bulk_ingest/source_queue.py`; `is_raw_candidate` if no caller remains (the suffix tuples stay: the media pass and bundles use them) |
| Scripts | `scripts/bench/library_metadata_parity.py` (the `no_embedded_jpeg` rows and its import of `raw_preview`); `scripts/bench/library_picture_check.py`, whose second decoder now has to read the RAW itself (`rawpy`, the version pinned in §4.8) |
| Tests | `tests/curation/test_raw_preview.py`, `tests/clients/test_engine_raw_input.py`, `tests/library/test_raw_preview_on_bucket.py`; the RAW-preview cases of `tests/clients/test_photo_path.py`, `tests/test_derived_keys.py`, `tests/erasure/test_erasure_runner.py`, `tests/library/test_video_erase_on_bucket.py`, `tests/live/test_live_bucket_media.py`, `tests/library/test_lone_raw_decision.py`, `tests/domain/test_raw_formats.py`, `tests/curation/test_reprocess_analysis.py`, `tests/scripts/test_library_parity_api.py`, `tests/scripts/test_metadata_parity_harness.py`, `tests/parity/ledger/fx-row1.tsv` |

### 4.8 Formats table, uploads, contracts, docs, settings

- **`examples/formats/accepted.tsv`**:
  - the 29 `raw` rows keep kind `raw`, which drives pairing (`bundles.py`) and the media pass. Their decoder becomes
    `libraw`. The `.3fr` note reads "camera RAW: decoded in full by LibRaw on the engine, by content"; the others
    keep "camera RAW suffix";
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
- **Contracts:** `frame_engine_v1.json` (`cpu_raw`) and `derived_key_cases.json` (no `raw_previews`), both through
  `make contracts` / the codegen scripts. No OpenAPI route changes: the only route deleted is internal to the front.
- **Docs:**
  - `docs/CURATION.md`: the RAW paragraphs under "Photos that are several files", and "Accepted file types";
  - `docs-site/docs/guides/library-memories.mdx` ("A camera RAW is shown by the JPEG inside it");
  - `docs-site/docs/developer-guide/library-memories-dev.mdx` (the **RAW.** bullet);
  - `docs-site/docs/developer-guide/image-engine.mdx` (the `host/` list gains "camera RAW through LibRaw");
  - `docs-site/docs/guides/library-gallery.mdx` (line 19 stays true; checked);
  - the monitoring page that lists engine metrics, if one does;
  - `CHANGELOG.md` (Unreleased: Changed, Removed).
  - `docs/design/photo_library/90_owner_questions.md` row E1 stays as the record of its time.
- **Settings:** none. `env.template` is unchanged. The development parameters are fixed in code; a setting would be
  a second look to maintain and test.
- **ExifTool metadata:** unchanged (§2).

### 4.9 Renditions, thumbnails, pairs

- Renditions, derivative JPEGs, crop JPEGs, signals and ThumbHash come from the developed frame on the GPU, as for
  every format.
- The library's full-size view serves the largest rendition, and Download sends the RAW original (unchanged).
- A RAW beside a JPEG of its stem stays a member of that photo (`src/services/library/metadata/bundles.py`), and
  only the JPEG is decoded. The camera's JPEG is the photo; question Q3 confirms.

### 4.10 Photos already ingested from the preview (lane R5; Q1)

On an upgraded install, every lone-RAW photo has detections, faces, vectors, text and renditions from the
embedded JPEG, and a `raw_previews` file. Once R3 merges nothing reads those files, and nothing erases them.
**R5 merges in the same wave as R3**, so no released build has the leak:

- A periodic tick `op.periodic.raw_redecode`, built like `src/services/periodic/staged_analysis.py`
  (`for_each_project` under a new advisory lock, libraries only, at most `PROJECTS_PER_TICK` per tick). It starts
  one job `library_raw_redecode` per library that still has work.
- The job first deletes the project's `projects/<key>/derived/raw_previews/` prefix through the store (one literal
  prefix, owned by this job). It then sends, in pages, every photo whose `storage_key` suffix is in
  `RAW_CANDIDATE_SUFFIXES` and whose `decode_route` is not `cpu_raw` through the same-photo refresh path
  (`src/services/curation/ingest_refresh.py`, `refresh_rows`). Plan:
  [changed_file_same_photo_plan.md](../changed_file_same_photo_plan.md). The refresh keeps `photo_key` and
  `image_id`, keeps human claims (lock rule, face rule) and computes the derived data again.
  - A TIFF that is no RAW is re-sent once and comes back `cpu_not_jpeg`. It is marked done by a per-photo ledger
    row (`analysis` ledger kind `raw_redecode`) so it is not picked again.
- **If the owner answers Q1 "no":** R5 keeps only the purge, and old RAW photos keep their preview-derived results
  until the user re-ingests.
- The tick and the job are upgrade code. They are deleted in the release after v0.8.0, as 0.6.0's upgrade code was
  deleted in 0.7.0.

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
- Python:
  - `tests/domain/` for `CPU_REASONS`, `upload_extensions` and `decoders_of` parity with Rust;
  - `tests/curation/` for `_undecodable` wording and for `call_engine` sending a RAW candidate as a keyed file with
    no preview call;
  - `tests/library/test_lone_raw_decision.py` updated (no `not_a_raw` or `no_embedded_jpeg` terminal kinds).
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
| RAW | from the CC0 part of the metadata test set, among files LibRaw decoded in §3.1: up to 3 per extension for CR2, CR3, NEF, ARW, RAF (X-Trans), ORF, RW2, PEF, SRW, 3FR, IIQ, DNG (camera and phone), RWL; at least one with flip 5 or 6 and one 4-colour or linear DNG; chosen with seed 20261210, rule in the manifest |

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
  - **RAW:** C gets the RAW file. B gets `op-frame-engine host-decode --png` of the same RAW, produced before the
    window from C's built binary (CPU). Both model stacks then see the same pixels: B through its PNG route, C
    through LibRaw.
- **Level 2, ingest outputs** (quality signals and renditions): `format_sweep.py ingest` ingests the set into one
  fresh library project per stack through the bed's L2 client (`scripts/research/bench3/clients/ingest.py`, which
  deletes the project after). For each photo it reads
  `GET /curation/projects/{project}/library/photos/{image_id}` (`width`, `height`, `signals`, `objects`, `faces`,
  `text`, `preview_url`) and fetches the preview picture. For a RAW, B ingests the PNG.
- **Informational rows (no bar):**
  - B also ingests the original RAW files, which takes v0.7.0's embedded-JPEG path. The report shows, per RAW, how
    far the preview-derived outputs are from the full decode: detection agreement, face count, frame-embedding
    cosine, OCR identity. That is the evidence for Q1 and Q2.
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
R1 libraw_sys ──> R2 raw host route ──> R3 delete preview path ─┐
                         │                                       ├──> wave W8 (coordinator) ──> release acceptance (sweep again)
S1 format set ───────────┤        R5 redecode + purge (Q1) ──────┤
S2 format sweep tool ────┤        R4 docs ───────────────────────┤
M1 host_need real mode ──┘                                       ┘
```

- **Now, in parallel:** R1, S1, M1, and S2 once `v8-bench3-fix` has merged.
- **R2** starts when R1 merges. It needs the crate. It can code against §4.1's bindings list while R1 runs, but
  merges after R1.
- **R3** branches from `int/v080` after R2 merges. R3 deletes `raw_file_types` and `picture_file_types` in
  `op_config/src/formats.rs`, a file R2 also edits.
- **R4** and **R5** start when R2 merges. R5 also needs the owner's answer to Q1.
- **R3, R4 and R5 merge before the wave.**
- **Wave W8**, on the merged tree, in order:
  1. one engine image build;
  2. CPU rows: the RAW coverage row (§5.4), F8, the fuzz smoke, `host_need` with `HOST_NEED_SAMPLES` (§6);
  3. bed B and C up (untimed, GPU 0, shared host lock): F1 to F7;
  4. the offline suite, `-m native`, `cargo test --workspace`, `.venv/bin/pre-commit run --all-files` and
     pre-push, and `scripts/docs/check_docs_vs_code.py`.

  Reds go back to one lane each.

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
| R2 | **`v8-raw-host`**, Sonnet high | `engine/crates/frame_engine/src/host/raw.rs` (new), `host/mod.rs`, `host/need.rs`, `photo/source.rs`, `photo/host_tests.rs`, `metrics.rs`, `src/main.rs` (`host-decode`), `engine/crates/frame_engine/Cargo.toml`, `tests/golden_raw.rs` (new), `tests/golden/raw/**` (new), `tests/host_need.rs` (committed RAW rows only), `tests/golden/metrics_families.json`; `engine/crates/op_config/src/formats.rs` (`decoders_of`, `upload_extensions`); `engine/crates/op_engine_client/src/answer/branches.rs`; `examples/formats/accepted.tsv`; `src/domain/accepted_formats.py`, `src/domain/decode_route.py`; `src/services/curation/ingest_gpu_decode.py` (`_undecodable` only); `contracts/json/frame_engine_v1.json` (generated); `scripts/codegen/frame_engine_raw_corpus.py` (new); `tests/native/` (one `host-decode` case); Python tests in `tests/domain/`, `tests/curation/` for the above | §4.11 list: goldens, orientation table, container order, refusal statuses, `cpu_raw`, the floor rows, the wording | every §4.11 test green; `make contracts-check` clean; hooks on touched files | F8, fuzz smoke, coverage row, F1 to F7 |
| R3 | **`v8-raw-preview-out`**, Sonnet medium; branches after R2 merges | every file of §4.7's table, `engine/crates/op_config/src/formats.rs` (the two functions), `contracts/json/derived_key_cases.json` (generated), `requirements-test.txt` (the `rawpy` pin for `library_picture_check.py`; the coordinator installs it into the shared `.venv` first) | a test that `rg`-style scans the tree for `raw_preview`, `raw_previews`, `not_a_raw`, `no_embedded_jpeg`, `read_embedded_jpeg` and fails while any remain (`tests/test_no_raw_preview_path.py`); then the deletions | the scan test passes; `cargo test --workspace` (touched crates) and the touched Python tests green | offline suite, `--all-files` |
| R4 | **`v8-raw-docs`**, Sonnet medium (or Haiku for the mechanical part) | the docs of §4.8 and `CHANGELOG.md` | `scripts/docs/check_docs_vs_code.py` on each touched page | the docs checker and naming-leak scan green; every sentence names code that exists after R2 and R3 | docs check on the merged tree |
| R5 | **`v8-raw-redecode`**, Sonnet high; after R2 merges **and** Q1 | `src/services/periodic/raw_redecode.py` (new), the task module and route for `library_raw_redecode` under `src/tasks/` and `src/config/task_routes/` (names per those folders' patterns), the beat schedule entry, `src/config/advisory_locks.py` (one lock), the analysis-ledger kind `raw_redecode` wherever kinds are listed, tests under `tests/library/` and `tests/periodic/` | the tick starts one job per library with pending RAW photos and none for a library without; the job purges the prefix first, refreshes a page, marks a TIFF that stays `cpu_not_jpeg` done, and keeps a human claim (fake engine, fake store) | unit tests green; no `revoke`, no `queue=` on the decorator, no I/O in `worker_process_init` | a live upgrade check in W8: a v0.7.0 library with three lone RAWs ends with `cpu_raw` routes and no `raw_previews` objects |
| S1 | **`v8-format-set`**, Sonnet medium | `scripts/datasets/fetch_format_set.py` (new), `scripts/datasets/manifests/format_set_v1.json` (new), its tests under `tests/scripts/` (fake downloads, licence refusal, selection rules) | a row without a licence is refused; the scene rule picks the same id from a fixture annotation file; the RAW pick is stable for the seed | tests green; `--list-only` prints the plan; the `encode` subcommand prints the container argv and runs nothing | the coordinator runs `fetch` and `encode` before W8 (network, Docker) |
| S2 | **`v8-format-sweep`**, Sonnet medium; after `v8-bench3-fix` merges | `scripts/research/bench3/format_sweep.py` (new), `docker/bench/three_stacks/up.sh` and `config.env` (model-set option), tests under `tests/scripts/` with canned `/analyze` and photo-detail answers | each bar F1 to F7 fails on a planted difference (a box moved below IoU 0.9, a missing face, cosine 0.998, one OCR line changed, a signal off by 2 %, a preview at 39 dB); class identity by name (a swapped class index with the same name passes) | tests green; `--dry-run` against canned answers prints the report shape | F1 to F7 in W8 |
| M1 | **`v8-host-need-real`**, Sonnet medium | `engine/crates/frame_engine/tests/host_need.rs` (the `HOST_NEED_SAMPLES` mode only; R2 owns its RAW committed rows: M1 merges after R2 or rebases its hunk) | with the variable set to a list naming a missing file, the test fails | the mode builds and is inert without the variable | §6 measurement in W8 |
| M2 | **`v8-need-fix`**, Sonnet medium; only if W8's §6 row is red | the formula module that failed (`host/heic.rs`, `host/jxl.rs`, `host/jp2.rs` or `host/raw.rs`), `host/need.rs` if the worst path moves | the measured row (cited in the doc comment) | the next wave's §6 row green | §6 rerun |
| W8 | **Wave** (coordinator) | §7 | | every row green; results into [02_sources.md](02_sources.md) §E and the report folder | |

## 9. Part E: risks and owner questions

### 9.1 Risks

1. **LibRaw is C++ and has a CVE history.** A crafted file could crash the engine process, which takes every photo
   in flight with it. A retried ingest could then crash it again. Mitigations:
   - the newest release, 0.22.3;
   - the fuzz smoke of §4.11;
   - the ledger row that tracks upstream fixes;
   - question Q4.

   libheif (C++) and libjpeg-turbo (C) already carry the same exposure.
2. **CPU cost.** 4 to 8 s per Bayer RAW and about 16 s per X-Trans RAW on one core [E]. A RAW-heavy first import is
   CPU-bound at about 6 photos/s on 24 lanes. The GPU path (§3.3) waits for a measured run.
3. **Look.** LibRaw's development is not the camera's picture style. Detector and encoder outputs move between the
   preview and the full decode. The informational rows of §5.2 measure by how much.
4. **Coverage gaps** (61 of 1,950 public files [E]): GoPro GPR, Nikon HE/HE*, the newest Nikon Z5_2 and Z50_2,
   some Samsung DNGs, lossy DNG if `USE_JPEG` is not wired, and DNG 1.7 with JPEG XL (needs the Adobe DNG SDK).
   They are refused with a plain reason and counted by the new metric. Upgrades go through the upstream ledger.
5. **Vendored source** adds about 5 MB and a manual upgrade step (§4.1).
6. **File sizes.** RAW files are 25 to 160 MB. The upload cap (`MAX_FILE_SIZE_MB`, 50) refuses most RAW uploads
   until raised; folder ingest is unaffected. Keyed reads stop at `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` (256), which an
   uncompressed 150 MP IIQ can pass: refused `too_large`, with the setting named in the docs.
7. **Re-decode changes results** of existing RAW photos (Q1). The refresh path keeps human claims; machine
   detections, vectors and clusters are recomputed.

### 9.2 Questions for the owner (recommendation first)

- **Q1. Re-decode the RAW photos already ingested from the preview?** Recommended: **yes**, by the R5 job on upgrade.
  The owner's rule is "always", and mixed sources in one library make clusters and search inconsistent. The cost is
  one CPU-bound pass over the RAW photos.
- **Q2. Development look: LibRaw neutral (camera white balance, sRGB, auto-brightness), with no attempt to imitate
  each camera's JPEG style?** Recommended: **yes**. Imitating picture styles needs per-camera tone curves that no
  maintained open library provides. The sweep's informational rows show what it changes.
- **Q3. A RAW beside its camera JPEG: keep the JPEG as the photo and the RAW as its member, not decoded?**
  Recommended: **yes**. The pair is one photo, and the JPEG is the camera's own render of the same exposure.
  Decoding both would double the cost for one photo.
- **Q4. Crash isolation:** run LibRaw in process (as libheif is) now, and move it to a separate decoder process only
  if a crash is ever seen? Recommended: **yes**. A child-process decoder adds a pipe copy of up to about 450 MB per
  150 MP photo and a new failure mode, against a risk the fuzz smoke and the newest release already reduce.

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
- Measured here: `artifacts_local/raw_decoder_survey_20261210/` (coverage JSON lines). The §3.3 timings were taken
  with rawpy 0.28.0 in a throwaway venv that has been removed.

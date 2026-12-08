# Decoders for the new photo formats, and resampling in linear light (RN9b, 28 Nov 2026)

Two questions of chapter 9. First: which maintained library decodes AVIF, JPEG XL, MPO, TIFF, PSD,
JPEG 2000 and SVG in the Rust engine, at which exact version, under which licence, with which system
library, at what cost in image size (rows A2). Second: how to resample the stored renditions in linear
light on the GPU in the engine's existing Lanczos path, as a flag only the rendition writer sets (row
P5), and how a CPU twin and a Python float reference prove it without a GPU.

Date 28 Nov 2026. Base `1a4dc4642` (`int/ch8`). Hardware: no GPU, no build. The measurements are
numpy on the host CPU, run with `nice -n 10` while other sessions kept the load average between 15 and 31
(`uptime` at the time), so the CPU timings below are indicative only and the real cost is a GPU row at the
gate. Python 3.12, numpy 2.5.5, Pillow 13.0.0 (the repository's `.venv`).

## Setup

Engine today (read at the base commit): `image =0.25.10` with `bmp gif ico png pnm qoi tga tiff webp`
(`engine/crates/frame_engine/Cargo.toml:26`), `libheif-rs =3.0.0` with feature `v1_17` (:33), `turbojpeg =1.5.1`
and `turbojpeg-sys =1.2.0`, `tiff =0.11.3` (`engine/Cargo.toml:72,86,87`). The host route decodes by content
and takes only `ACCEPTED` formats of the `image` crate (GIF, BMP, TIFF, WebP; `src/host/formats.rs:16`), JPEG
by libjpeg-turbo, and HEIC and HEIF by libheif brands (`src/host/heic.rs:20-23`; `avif` and `avis` are left
out of the brand list on purpose). Every decoder of the host route must give Pillow 13.0.0's pixels on the
corpus (`tests/golden_host.rs`), so a new decoder is accepted against that bar or its difference is stated.
The engine image is `debian:trixie-slim` with `libheif1` and `libheif-plugin-libde265` installed
(`docker/frame-engine/Dockerfile:112`); `engine/deny.toml` allows MIT, Apache-2.0, BSD-2/3, ISC, Zlib,
MPL-2.0 and others, and no GPL.

Pages read this session, each with the version or date shown:

| Page | Version or date |
|---|---|
| [crates.io API](https://crates.io/api/v1/crates/image) for each crate named below (version, date, licence, repository) | 28 Nov 2026 |
| [docs.rs, image 0.25.10](https://docs.rs/image/latest/image/codecs/index.html) and [its feature list](https://docs.rs/crate/image/latest) | 0.25.10, 10 Mar 2026 |
| [docs.rs, jxl-oxide 0.12.6](https://docs.rs/crate/jxl-oxide/latest), [JxlImage](https://docs.rs/jxl-oxide/0.12.6/jxl_oxide/struct.JxlImage.html), [repository](https://github.com/tirr-c/jxl-oxide), [its security page](https://github.com/tirr-c/jxl-oxide/security) | 0.12.6, 29 May 2026 |
| [docs.rs, jpeg2k 0.11.0](https://docs.rs/crate/jpeg2k/0.11.0), [hayro-jpeg2000 0.5.0](https://docs.rs/crate/hayro-jpeg2000/0.5.0) | 13 Nov 2026, 2 Nov 2026 |
| [docs.rs, psd 0.3.5](https://docs.rs/crate/psd/0.3.5), [Psd](https://docs.rs/psd/0.3.5/psd/struct.Psd.html), [ColorMode](https://docs.rs/psd/0.3.5/psd/enum.ColorMode.html), [PsdDepth](https://docs.rs/psd/0.3.5/psd/enum.PsdDepth.html), and the crate's own source from [static.crates.io](https://static.crates.io/crates/psd/psd-0.3.5.crate) | 0.3.5, 4 Jan 2024 |
| [docs.rs, resvg 0.50.0](https://docs.rs/crate/resvg/0.50.0), [usvg `Options`](https://docs.rs/usvg/0.50.0/usvg/struct.Options.html), [`ImageHrefResolver`](https://docs.rs/usvg/0.50.0/usvg/struct.ImageHrefResolver.html), [unsupported features](https://github.com/linebender/resvg/blob/main/docs/unsupported.md) | 0.50.0, 11 Nov 2026 |
| [docs.rs, libheif-rs 3.0.0](https://docs.rs/libheif-rs/3.0.0/libheif_rs/) and [libheif README](https://github.com/strukturag/libheif) | 3.0.0, 18 Aug 2026 |
| [Debian trixie package pages](https://packages.debian.org/trixie/libheif1) for `libheif1`, `libheif-plugin-dav1d`, `libheif-plugin-aomdec`, `libdav1d7`, `libaom3`, `libopenjp2-7`, `libjxl0.11`, `libde265-0` | 28 Nov 2026 |
| [Debian security tracker](https://security-tracker.debian.org/tracker/source-package/libheif) for `libheif`, `libde265`, `openjpeg2`, `dav1d`, `libjxl` | 28 Nov 2026 |
| [RustSec package pages](https://rustsec.org/packages/image.html) for the crates named | 28 Nov 2026 |
| [Pillow 13.0.0 file formats](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html) | 13.0.0 |
| [Adobe Photoshop file format specification](https://www.adobe.com/devnet-apps/photoshop/fileformatashtml/) (first 100,000 of 120,939 characters read) | undated |
| [NVIDIA nvJPEG2000 documentation](https://docs.nvidia.com/cuda/nvjpeg2000/index.html), [licence page](https://docs.nvidia.com/cuda/nvjpeg2000/license.html), [API reference](https://docs.nvidia.com/cuda/nvjpeg2000/userguide.html) | copyright 2020 to 2025 |
| [Immich supported formats](https://docs.immich.app/features/supported-formats) | 28 Nov 2026 |
| [IANA image media types](https://www.iana.org/assignments/media-types/image.csv) | 28 Nov 2026 |
| [ExifTool](https://exiftool.org/), [Insta360 file formats, Naruki Chigira](https://note.com/naru_jpn/n/n13a0973fb26e), [INSP notes](https://www.frankie.bz/blog/how-to-fix-insta360-metadata-for-360-vr-photos) (found by search; summaries only) | 28 Nov 2026 |
| [W3C, A Standard Default Color Space for the Internet (sRGB)](https://www.w3.org/Graphics/Color/srgb) | 1996 paper |

## Method

Question 1: for each format, list the maintained candidates, read each candidate's page at its latest
version, read the licence in the crate metadata and in `deny.toml`'s allow list, read the Debian package
sizes of the system library, read the security record (RustSec, the project's own page, Debian tracker), and
read the source of the one crate whose pages were too thin to decide (`psd`). Question 2: write the
Lanczos weights exactly as `geometry.rs` writes them (`weights_of`, `lanczos_filter_weights`), run the two
passes the way `kernels/prep.cu` does (a horizontal pass over the stored bytes into a float temporary, a
vertical pass, round-to-nearest-even, clamp), and compare four versions of the pass: the engine's today
(encoded values), a float64 linear-light reference, a float32 linear-light pipeline, and float32 with the
output encoded through a table of 256, 1,024 or 4,096 entries. Six public photos (a seeded pick of the
2,000 geotagged public photos) at two rendition sides, plus a generated stripe pattern.

## Results: question 1, decoders

### The table (rows for `examples/formats/accepted.tsv`)

"Exists" rows are there for completeness; the new rows are the work of lane L-FMT. Media types are the IANA
ones where IANA has one. The note on MPO and `.insp` is below the table.

| Extension | Media type | Kind | Decoder (crate and version) | Licence of crate and library | System library in the engine image | GPU or CPU | Sample source for EK9 |
|---|---|---|---|---|---|---|---|
| `.jpg` `.jpeg` `.jfif` `.jpe` | `image/jpeg` | photo | exists: `turbojpeg =1.5.1`, libjpeg-turbo 3.1.2 built static; nvJPEG | see ATTRIBUTION.md | none (static) | GPU nvJPEG and CPU | exists |
| `.png` | `image/png` | photo | exists: `png` | exists | none | CPU | exists |
| `.heic` `.heif` | `image/heic`, `image/heif` | photo | exists: `libheif-rs =3.0.0` | crate MIT; libheif and libde265 LGPL-3.0 | `libheif1`, `libheif-plugin-libde265` (1.23.6-2~deb13u1) | CPU | exists |
| `.gif` `.bmp` `.webp` `.tif` `.tiff` | `image/gif`, `image/bmp`, `image/webp`, `image/tiff` | photo | exists: `image =0.25.10` (TIFF through `tiff =0.11.3`) | MIT OR Apache-2.0; tiff MIT | none | CPU | exists |
| `.avif` | `image/avif` | photo | **libheif 1.23.6 through the existing `libheif-rs =3.0.0`**, AV1 decoder dav1d 1.5.1 as the libheif plugin | libheif LGPL-3.0 (already credited); dav1d BSD-2-Clause | add `libheif-plugin-dav1d` (1.23.6-2~deb13u1); it pulls `libdav1d7` 1.5.1-1 | CPU | `AOMediaCodec/av1-avif` files (BSD-2-Clause repository) or `avifenc` output of a CC0 image; see "Samples" |
| `.jxl` | `image/jxl` | photo | **`jxl-oxide =0.12.6`**, pure Rust, `moxcms` feature for ICC | MIT OR Apache-2.0; `moxcms` BSD-3-Clause OR Apache-2.0 | none | CPU | `libjxl/testdata`, CC-BY-4.0 |
| `.mpo` | none at IANA; stored as `image/jpeg` | photo | existing JPEG path, first frame (`turbojpeg =1.5.1`) | as JPEG | none | GPU nvJPEG and CPU | Wikimedia Commons stereo pairs, licence read per file at EK9 |
| `.insp` | stored as `image/jpeg` | photo | existing JPEG path | as JPEG | none | GPU nvJPEG and CPU | no public sample found; EK9 builds a JPEG with a trailer |
| `.psd` | `image/vnd.adobe.photoshop` | photo | **`psd =0.3.5`**, composite image only, 8-bit RGB and grey only (see below) | crates.io: MIT/Apache-2.0 (README: MIT; GitHub API for the repository: Apache-2.0) | none | CPU | generated by EK9 with a tool whose output is ours; or a CC0 file from Wikimedia Commons |
| `.jp2` `.j2k` | `image/jp2` (`.j2k` is the raw codestream, IANA `image/j2c`) | photo | **`jpeg2k =0.11.0`** over **`openjp2 =0.7.2`**, a pure-Rust port of OpenJPEG | MIT/Apache-2.0; openjp2 BSD-2-Clause | none | CPU (nvJPEG2000 not adopted, below) | OpenJPEG's own tools encode a CC0 image at EK9 (the `openjpeg-data` repository has no licence) |
| `.svg` | `image/svg+xml` | photo | **`resvg =0.50.0`** with `usvg =0.50.0`, image resolver replaced | Apache-2.0 OR MIT | none (no system fonts: text is not drawn) | CPU | Wikimedia Commons, CC0 or public-domain files |

Only `.avif` needs a change to the image: one Debian package of 22.8 kB (71 kB installed) plus `libdav1d7`
545.5 kB (1.73 MB installed), against `libheif1` 808.8 kB (2.71 MB installed) already there (Debian
trixie pages, 28 Nov 2026). Every Rust decoder is statically linked into the engine binary; their size
cost was **not measured** (a build was out of scope): L-FMT takes it with `cargo bloat` or the binary size
before and after and writes it in its report.

### Per format

**AVIF.** Two ways. (1) Through libheif, which the engine already links: the libheif README's codec table
lists AVIF decoding with libaom, dav1d or ffmpeg, each as a plugin, and the Debian package list has
`libheif-plugin-dav1d` and `libheif-plugin-aomdec`. One change in `heic.rs`: add the brands `avif` and
`avis` to `BRANDS` and the plugin to the image. The path then keeps what the HEIC route already does
(primary image only, the container's rotation and crop applied, 8-bit RGB, ICC profile read, the EXIF
orientation not applied twice). (2) The `image` crate's `avif-native` feature (dav1d `^0.11.0` and
`mp4parse`, docs.rs 0.25.10): a second container parser (`mp4parse` 0.17.0 is MPL-2.0 and was last released
29 May 2023), a second AVIF code path next to the HEIC one, and `image` documents AVIF encoding as the
`avif` feature and decoding only with `avif-native`. Choose (1): one library, one colour and orientation
path, no new crate. libheif's security limits (an image-size guard on by default; an environment switch named in its README
turns it off) stay on. Pillow reads AVIF as 8-bit RGB(A) (Pillow 13.0.0 page), so the bar "Pillow's
pixels" can only hold within the YUV-to-RGB rounding of two different libraries; EK9 measures the
difference on its corpus and L-FMT states the tolerance. Debian security tracker, 28 Nov 2026: `libheif`
has no open issue in trixie in the tables read (every row there shows "fixed"), `dav1d` none; `libde265`
has one open ("vulnerable (no DSA)", CVE-2026-88373), which concerns HEIC, not AVIF.

**JPEG XL.** Three candidates. `jxl-oxide 0.12.6`: pure Rust, MIT OR Apache-2.0, published 29 May 2026,
three published advisories dated that day (an out-of-bounds slice on overflow, 32-bit out-of-bounds writes,
a panic on a crafted file); whether 0.12.6 is the patched release was not read from the advisory pages and
must be checked by L-FMT; the project's policy treats panics as out of scope and tells users to add a panic
handler or sandbox the decoder. `jpegxl-rs 0.17.0` and `jpegxl-sys 0.14.0` (libjxl 0.13.0): GPL-3.0-or-later,
which `deny.toml` does not allow. Debian `libjxl0.11` (0.11.2-0.1~deb13u3, 1.11 MB, 3.64 MB installed,
BSD-3-Clause) with a hand-written binding: hand-rolling what a crate does, and a new C library in the image.
Choose `jxl-oxide`, with the decode run where a panic cannot take the engine down (the engine's existing
size gate first, then `std::panic::catch_unwind` around the decoder, or a thread boundary; the crate's own
policy page asks for exactly this). Two points to check at build time because the pages do not state them:
`JxlImage::width()` and `height()` are documented "with orientation applied" (the engine must then take the
orientation tag as 1, as HEIC does) and EXIF is delivered as a box through `aux_boxes()`. The `image`
crate 0.25.10 has no JPEG XL feature (its feature list read above). Pillow 13.0.0 has no JPEG XL support
(its file-format page does not mention it), so there is no Pillow corpus to compare to; the reference is
`djxl` of libjxl, or the conformance files of `libjxl/testdata`.

**MPO.** An MPO file is a JPEG whose first image is the primary one and which has the other images behind
the first end-of-image marker (CIPA DC-007, published as "CIPA DC-007-Translation-2026" on
[cipa.jp](https://www.cipa.jp/e/std/std-sec.html)). Pillow 13.0.0: "When first opened, it loads the primary
image." I could not read the standard's PDF (the page gave a download link only, and the PDF request
failed), so that the primary image is a plain baseline-JPEG-compatible file is **not verified from the
standard**; it rests on Pillow's statement and on Immich, which lists `.mpo` as supported next to JPEG.
The existing JPEG path decodes by the start-of-image marker (`host/mod.rs:72`), so it should read the first
frame unchanged; the strict decode (`TJPARAM_STOPONWARNING`) is the part to try on real files: bytes behind
the first end-of-image are not a marker error in libjpeg, but this was **not run**. EK9 decides on files. IANA
lists no MPO media type (checked), so the table stores `image/jpeg`.

**TIFF.** Already decoded by content through `image =0.25.10` and `tiff =0.11.3` (`formats.rs`), including
the CMYK path. Nothing to add; only `.tif` and `.tiff` go into the table. Pillow documents reading
compressed TIFF only with libtiff, so parity of unusual compressions is a corpus question for EK9.

**PSD.** Composite image only, as the card asks. The format keeps the merged image in its last section
and, per Adobe's specification, "if maximize compatibility is unchecked then the merged/composite is not
created": a PSD saved that way has no composite for any decoder, and the engine must refuse it with a named
error, not draw the layers. The `psd` crate 0.3.5 (last release 4 Jan 2024) was read at source: its `rgba()`
builds the picture from the file's red, green, blue and alpha channel bytes and makes no colour conversion
for any mode (`src/psd_channel.rs`, `src/lib.rs`); its 16-bit grey conversion function is present but its call
is commented out ("As we run into more cases we'll clean things like this up"), so 16-bit data is copied byte
for byte into 8-bit slots; it has no ICC handling and no PSB (the large format, version 2). So it is right
for 8-bit RGB (and 8-bit grey, which it copies to all three channels) and wrong for 16-bit files and for
CMYK, Lab, indexed and duotone files, which the crate parses (`ColorMode` has eight variants, `PsdDepth`
four) but does not convert. Rule for L-FMT: accept the composite when `color_mode()` is `Rgb` or
`Grayscale` and `depth()` is eight bits, refuse every other mode and depth with its name (fail closed);
never pass CMYK or 16-bit channels on as 8-bit RGB. This reads source, not a run: a PSD sample at EK9 confirms. The engine already has CMYK-to-RGB code for TIFF (`modes::cmyk_to_rgb`), so
CMYK is a later, separate decision. No other maintained Rust PSD reader was found in the crates searched;
the licence of `psd` is stated three ways (above) and L-FMT reads the repository's licence files before
writing the ATTRIBUTION line. Pillow lists PSD under read-only formats (its page does not say composite-only).

**JPEG 2000.** `jpeg2k 0.11.0` (13 Nov 2026) has been a thin wrapper over `openjp2 0.7.2`, "a pure-Rust
port of OpenJPEG", since 0.11; the C backend (`openjpeg-sys`) and the `file-io` and `strict-mode` features
were removed, strict decoding is `DecodeParameters::strict(true)` (docs.rs). Pillow's reader is OpenJPEG
(2.0.0 or higher; CMYK needs 2.5.1). Debian trixie's `openjpeg2` has 14 open entries in the tracker
(28 Nov 2026; for example CVE-2026-107080, "OpenJPEG 2.4.0 through 2.5.4"), none fixed in trixie, which is a
reason to prefer a pure-Rust decoder over linking `libopenjp2-7` (199.8 kB; 2.5.3-2.1~deb13u2). The pure
port is a port of the same algorithms, so it may share logic bugs; its own security record was **not
read** (RustSec has no page for `openjp2` or `jpeg2k`, which means no advisory is filed, not that none
exists). `hayro-jpeg2000 0.5.0` (2 Nov 2026, Apache-2.0 OR MIT) is a second pure-Rust decoder with
`unsafe` forbidden, tested on more than 20,000 images from PDFs, but it outputs 8-bit only, has no HTJ2K and
"some obscure features missing"; keep it as the fallback if `openjp2` fails the corpus. **nvJPEG2000**
(GPU path): documented for Pascal and newer, CUDA 12.0 or later, JP2 and J2K, up to 16 bits, HTJ2K, with
the Tier-2 stage on the CPU. Its licence is the NVIDIA SDK licence of 28 Jan 2020 with the nvJPEG2K
supplement of 14 Nov 2020: the runtime files may be distributed only inside an application that "must have
material additional functionality", and only for systems with NVIDIA GPUs (licence page). It is not in the
engine image's CUDA pins, its library version is not stated on the pages read, and JPEG 2000 photos are
rare in a photo library; not adopted. Revisit only when a measured corpus shows the CPU decode as the
bottleneck.

**SVG.** `resvg 0.50.0` over `usvg 0.50.0` (11 Nov 2026, Apache-2.0 OR MIT): pure Rust, "no non-Rust code in
the final binary". Not supported by design (resvg page and `docs/unsupported.md`): `a`, `script`, `view`,
`cursor` elements, events and animations, and `use` of an external SVG file. By default `usvg`'s string
resolver for `<image href>` opens local files relative to the SVG or `Options::resources_dir` (page on
`ImageHrefResolver`), so the engine must install its own `ImageHrefResolver` whose string resolver always
refuses, and leave `resources_dir` unset; data URLs (an embedded PNG, JPEG, GIF, WebP or SVG) stay allowed.
The only size limit `Options` documents is `max_depth` (nesting depth); there is no file-size or element
limit, so the engine bounds the input bytes itself before parsing (an `OP_`-style limit, a number for
L-FMT to choose and test) and renders to the rendition size, not the document's size. Fonts: with no
`fontdb` the text is not drawn, which is acceptable for a photo library and must be a stated limit. An SVG
is rasterised once, at the rendition size, so it never enters the full-resolution frame path; its "photo" is
the rendition. Whether an SVG belongs in a photo library at all (Immich accepts `.svg`) is the owner's
decision in `chapters/9_library_completeness.md`; this note only says how it is decoded safely.

**Insta360 `.insp`.** Immich lists `.insp` among its JPEG extensions (Immich supported formats). Search results
(exiftool.org, the Insta360 file-format write-ups cited in the search) say the file is a standard JPEG with
TIFF-format Exif that carries the make "Arashi Vision" and ends with extra data (gyro, accelerometer, GPS)
after the end of the JPEG data, marked by a fixed 32-character identifier at the end; ExifTool lists INSP as
a read and write Insta360 picture format and its Insta360 trailer as readable. The layout of the trailer is not
documented on any page read, and the single file can hold a pair of fisheye images. So: the JPEG path reads
the first picture unchanged (the trailer is bytes after the end of the JPEG, as with MPO), the stored
original keeps its trailer (the engine never rewrites originals), and the result is a distorted double
fisheye picture, not an equirectangular one. Stitching is not in scope. **Not verified on a real file.**

### Samples for EK9 (licence per source)

`libjxl/testdata`: CC-BY-4.0 (GitHub repository metadata, pushed 13 May 2025; attribution required).
`AOMediaCodec/av1-avif`: BSD-2-Clause (repository metadata); the test files inside were not listed here.
`uclouvain/openjpeg-data`: no licence in the repository metadata, so its files are not used. For the rest
EK9 encodes a CC0 or public-domain image from Wikimedia Commons with the format's own tool (libavif's
`avifenc`, libjxl's `cjxl`, OpenJPEG's `opj_compress`) and writes the source image's licence next to the
sample. I did not read the Wikimedia files themselves; their licences are read when EK9 picks them.

## Results: question 2, linear light

### Method proposed for the engine

Today `resample_h` reads the stored bytes, accumulates `wk * byte` in `float` and writes a float
temporary; `resample_v` accumulates again and writes `rintf(clamp(a, 0, 255))` (`kernels/prep.cu:1-50`). The
weights come from `geometry::lanczos_filter_weights` (`geometry.rs:284`), the same set for every user of
the Lanczos path.

- **Flag.** A boolean `linear_light` on `Resample` (`kernels.rs:95`), false for every constructor except the
  one the rendition writer calls (`derivatives::plan`, `derivatives.rs:77`). The `signals` branch calls the
  same path through `derivatives::render_one` and builds its `Resample` itself, so it keeps the encoded-value
  picture (`INTERFACE.md` fact 4): `photo_signals` (blur, exposure) and the colours chapter 9 counts keep one
  scale in a library. The flag is part of the weight-cache key only if the weights change; they do not, so
  no cache change.
- **Decode on read.** `resample_h` replaces `p[c]` by a 256-entry `float` table in constant memory, the sRGB
  decoding of IEC 61966-2-1 as `scripts/bench/icc_srgb.py` writes it (its inverse is at line 86-89:
  `12.92 * v` up to 0.0031308 and `1.055 * v^(1/2.4) - 0.055` above; the decoding is `v / 12.92` up to
  0.04045 and `((v + 0.055) / 1.055)^2.4` above; constants as in the W3C paper above, whose text I could
  not read as text, the PDF being compressed, so the constants are taken from the repository's own file and
  checked by the numbers below). The table is built once on the host, in `f64`, and rounded to `f32`.
- **Accumulate in float.** Both passes already accumulate in `float`; the temporary stays `float` (3 floats per
  pixel, as now). No change of memory.
- **Encode on write.** `resample_v` clamps the linear sum to [0, 1] (Lanczos has negative lobes, so the sum can
  leave the range; clamping before encoding is the equivalent of today's clamp to 0..255), encodes
  with the sRGB transfer function and rounds to nearest even, as today.
- **The ThumbHash placeholder** is one more resample of the same path (to 100 px); whether it takes the flag
  is for L-LL to decide, and this note measured nothing that bears on it.

Cost, expected, **not measured** (no GPU here): the horizontal pass replaces a byte-to-float conversion by a
constant-memory table read (the table is 1 KB), the same number of memory reads of the source; the
vertical pass adds three `powf` per output sample at the end of the pass. For a 1,024-pixel rendition
(0.70 million samples times three) that is about 2 million `powf` per rendition, small beside the
~`taps x pixels` multiply-adds of the passes (about 12 to 40 taps per output sample at the downscales seen
in the six test photos). The GPU row at the gate measures it; the bar this note proposes is "no more than 5
per cent added to the render time of the rendition set", a number to be confirmed by that row.

### CPU twin and golden proof

A pure-Rust `lanczos_host(rgb, w, h, ow, oh, linear: bool) -> Result<Vec<u8>, String>` in
`branches/derivatives.rs`, in the pattern of `host_sums` (`signals.rs:65`: the CPU function that the GPU's
numbers are checked against in `tests/golden_signals.rs`): the same `lanczos_filter_weights`, `f32`
accumulation in tap order, the same table and encode. A Rust test compares it with `golden/renditions.json`
cases and with the Python float64 reference below; the GPU row compares the kernel with the twin on the
gate's corpus within 1 level. The twin proves the method, the golden test proves the twin, and neither
needs a GPU.

Reference for the golden file: a float64 Python implementation with the same weights, in linear light. The
probe of this note is that reference (`.claude/tmp/c9-rn9/linlight.py`, not committed). L-LL turns it into a
script in `scripts/codegen/` beside the generator of the existing goldens (`golden/renditions.json` has the
keys `fit_size`, `generated_by`, `interleave`, `lanczos`, `need_bytes`, `sources`) and adds a `linear` key.

Test patterns: Eric Brasseur's "gamma error in picture scaling" page is the usual documentation of this
error; the page could not be read this session (one request failed on the certificate, the other was
refused), so its licence is **not read** and no image from it is used. The golden test generates its own
patterns, which carry no licence: alternating one-pixel black and white columns scaled by 2, a
checkerboard, a grey ramp, and a small natural-looking gradient with noise from a seeded generator.

### Measurements (this host, numpy; the reference is float64)

Generated stripes (1-pixel black and white columns, 2,048 by 1,024 down to 1,024 by 512): the middle sample
is **128** in encoded values (the engine today) and **188** in linear light, in both the float64 and the
float32 versions. Half of a linear 0 and a linear 1 is 0.5, which encodes to 187.5, so 188 is the right
value; 128 is the darkening that this row of the plan names.

Six public photos from the 2,000 (three picked at the start of the file list by name, `5S3YHJMPpB8`,
`HvSQ_TBr7Ms`, `6KQETG8J-zI`, and three at positions 100, 700 and 1,500 of the sorted file list), at 256 and
1,024 pixel long sides. "Today vs linear" is the
difference in 8-bit levels between the engine's present encoded-value result and the float64 linear-light
result; the next columns are the differences of float32 versions from the float64 linear reference.

| Photo (source, output) | Today vs linear: mean, p99, max | float32 vs ref: max, samples that differ | table 4,096: differ | table 1,024: differ | table 256: differ |
|---|---|---|---|---|---|
| 3800x2533 to 256x171 | 1.07, 17, 62 | 1, 0.002 % | 0.028 % | 0.29 % | 4.9 % |
| 3800x2533 to 1024x683 | 0.32, 7, 63 | 1, 0.0 % | 0.019 % | 0.30 % | 5.0 % |
| 5616x3744 to 256x171 | 1.89, 24, 49 | 1, 0.002 % | 0.008 % | 0.10 % | 1.6 % |
| 5616x3744 to 1024x683 | 0.96, 16, 68 | 1, 0.001 % | 0.008 % | 0.12 % | 1.8 % |
| 5397x3602 to 256x171 | 1.05, 4, 21 | 1, 0.001 % | 0.032 % | 0.36 % | 6.3 % |
| 5397x3602 to 1024x683 | 0.91, 3, 52 | 1, 0.0 % | 0.022 % | 0.38 % | 6.2 % |
| 3000x2000 to 256x171 | 0.35, 7, 49 | 1, 0.001 % | 0.021 % | 0.33 % | 4.6 % |
| 3000x2000 to 1024x683 | 0.09, 2, 38 | 1, 0.001 % | 0.019 % | 0.30 % | 4.3 % |
| 4000x6000 to 171x256 | 2.26, 20, 57 | 1, 0.002 % | 0.008 % | 0.12 % | 1.8 % |
| 4000x6000 to 683x1024 | 0.73, 11, 53 | 1, 0.001 % | 0.009 % | 0.14 % | 2.0 % |
| 5647x3765 to 256x171 | 0.62, 16, 57 | 1, 0.002 % | 0.014 % | 0.12 % | 1.7 % |
| 5647x3765 to 1024x683 | 0.14, 2, 46 | 1, 0.0 % | 0.008 % | 0.12 % | 1.6 % |

(Photos are from the 2,000 geotagged public photos kept on the scratch drive; all four
table variants differ from the float64 reference by at most 1 level, and the share given is the share of
samples that differ by that one level.) Reading: linear light moves a typical photograph by about 1 level on
average and by up to 68 levels at an edge between dark and bright, which is the visible effect; the
float32 pipeline is within one level of the float64 reference at all measured samples, on at most 0.002 % of
them; a 4,096-entry output table costs 0.01 to 0.03 % of samples one level; a 256-entry table is not good
enough (up to 6.3 %). CPU timings (numpy `einsum`, a loaded host, load average 15 to 31): today 0.33 to
1.15 s per photo, float32 linear 0.33 to 1.51 s; the ratio varies from 0.9 to 1.7 and is noise as much as
cost, so no cost figure is claimed from them.

Precision decision: tables of 8-bit decoded values in `f32` (exact to 24 bits, the smallest nonzero value
is 1/255 decoded, 3.04e-4, far above the `f32` step), `f32` accumulation as today, exact `powf` at the
output; fall back to the 4,096-entry table with linear interpolation only if the gate's GPU row shows the
`powf` costing more than the 5 per cent bar.

## Findings

1. One new system library is needed for the whole list: `libheif-plugin-dav1d` for AVIF. JPEG XL, JPEG 2000,
   PSD and SVG are pure-Rust crates, MPO and `.insp` go through the existing JPEG path, TIFF already works.
2. The licences all pass `deny.toml` today. The one candidate that does not is `jpegxl-rs` (GPL-3.0-or-later).
3. `psd` is the weakest link: unreleased since January 2024, 8-bit RGB and grey only, and it silently
   treats other colour modes as RGB. L-FMT must guard the mode before calling `rgba()`.
4. Two decoders carry security records that L-FMT must read before pinning: `jxl-oxide` (three advisories
   on 29 May 2026) and the OpenJPEG logic that `openjp2` ports (14 open Debian entries for the C original).
   Panics are out of scope for `jxl-oxide`: decode behind `catch_unwind`.
5. Linear light is a small kernel change behind a flag and a 256-entry table, proven by a CPU twin and a
   float64 reference without a GPU. Its visible effect is real (stripes 128 vs 188; up to 68 levels at an
   edge), its float32 error is at most one level.

## Open issues

- Binary and image size of each Rust decoder: not measured (no build here).
- Whether `jxl-oxide 0.12.6` contains the fixes of the three advisories; the patched versions were not read.
- The MPO strict-decode behaviour, the `.insp` trailer on a real file, the `psd` licence file, the
  `JxlImage` orientation and EXIF details, and the AVIF-versus-Pillow pixel tolerance: all need real files
  (EK9) and a build (L-FMT).
- The nvJPEG2000 library version and release notes were not on the pages read.
- Whether SVG should be accepted at all, and a limit on SVG input bytes: for the owner and L-FMT.
- The sRGB constants were not read from IEC 61966-2-1 (paid) or the W3C PDF text; they are the repository's
  own, used by `icc_srgb.py`, and the numbers above (188 for the stripes) agree with them.

## ATTRIBUTION.md lines to add (L-FMT, with the decoders it ships)

- libdav1d (AV1 decoder, the libheif plugin): BSD-2-Clause, Debian package `libdav1d7` 1.5.1-1, source
  https://code.videolan.org/videolan/dav1d. Shared library, unmodified.
- `jxl-oxide` 0.12.6: MIT OR Apache-2.0, https://github.com/tirr-c/jxl-oxide; `moxcms` 0.9.2: BSD-3-Clause OR
  Apache-2.0, https://github.com/awxkee/moxcms (only if the colour feature is turned on).
- `psd` 0.3.5: licence line after the repository's licence file is read, https://github.com/chinedufn/psd.
- `jpeg2k` 0.11.0 (MIT/Apache-2.0) and `openjp2` 0.7.2 (BSD-2-Clause, a port of OpenJPEG),
  https://github.com/Neopallium/jpeg2k and https://github.com/Neopallium/openjp2.
- `resvg` and `usvg` 0.50.0: Apache-2.0 OR MIT, https://github.com/linebender/resvg, with the crates they
  bring in (`cargo deny` lists them).
- Test samples of EK9 with their own licence lines (CC-BY-4.0 for `libjxl/testdata`).

## Reproduce

```bash
mkdir -p .claude/tmp/c9-rn9 && cd .claude/tmp/c9-rn9
# crate facts: crates.io API, one call per crate, e.g.
curl -s -A "op-research-note/1.0" https://crates.io/api/v1/crates/jxl-oxide | ../../../.venv/bin/python -I -c \
  "import json,sys;d=json.load(sys.stdin);print(d['crate']['newest_version'],d['versions'][0]['license'])"
# Debian package sizes: https://packages.debian.org/trixie/<package> (Download Size and Installed Size, amd64)
# linear light: the probe is a short numpy script (weights as geometry.rs, two passes, four variants);
# run it on photos of the public set (any list of files; six were used):
P=<folder of the 2,000 geotagged public photos>/photos
nice -n 10 timeout 900 ../../../.venv/bin/python -I linlight.py \
  $P/5S3YHJMPpB8.jpg $P/HvSQ_TBr7Ms.jpg $P/6KQETG8J-zI.jpg \
  $(ls $P | sort | sed -n '100p;700p;1500p' | sed "s#^#$P/#")
```

The probe script is not committed: lane L-LL commits the tested reference in `scripts/codegen/`. Raw output of
the run: `.claude/tmp/c9-rn9/linlight.json` (deleted when the lane ends; the table above is its content).

## Decision for lanes L-FMT and L-LL

L-FMT: AVIF through libheif plus `libheif-plugin-dav1d`; JPEG XL through `jxl-oxide =0.12.6` behind a panic
guard; MPO and `.insp` through the JPEG path; TIFF unchanged; PSD through `psd =0.3.5` for RGB and grey
composites only, refusing the rest by name; JPEG 2000 through `jpeg2k =0.11.0` with `openjp2`, no GPU path;
SVG through `resvg =0.50.0` with a refusing image resolver and an input size bound. L-LL: a `linear_light`
flag on `Resample`, set only by the rendition writer; a 256-entry decode table, float32 accumulation and an
exact `powf` encode; a CPU twin beside `host_sums`; a float64 Python reference and golden cases from
generated patterns; the GPU row at the gate compares the kernel with the twin within 1 level and the render
time with today's, bar 5 per cent.

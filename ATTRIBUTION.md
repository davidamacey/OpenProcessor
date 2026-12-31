# Third-Party Code Attribution

This document provides attribution for third-party code and reference architectures used in this project.

---

## Ultralytics YOLO

Detection models are loaded and exported with the official **ultralytics** package
(https://github.com/ultralytics/ultralytics, AGPL-3.0, pinned to one exact release in
`requirements.txt`). Its documented `nms` export argument puts non-maximum suppression into the
ONNX graph (the standard `NonMaxSuppression` operator, which TensorRT builds natively), so no
Ultralytics code is vendored or modified here.
The `yolors` crate (`engine/crates/yolors`) re-implements the YOLO26 modules in Rust from Ultralytics' public
source, read and not copied; its committed test fixtures are numbers those modules produce with random weights,
written by `tests/fixtures/make_fixtures.py`.

---

## Apple MobileCLIP

MobileCLIP2-S2 generates the image and text embeddings of the library side (the core routes and every library) only when `OP_CORE_ENCODER=mobileclip` is set, which the installer does for `--encoder mobileclip` or `--encoder both`; the default is PE-Core (Apache-2.0), so a default install downloads and uses no `apple-amlr` weights.

### Repository Information

- **Repository:** https://github.com/apple/ml-mobileclip
- **Paper:** "MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced Training"
- **Model:** MobileCLIP2-S2 (35.7M parameters, 77.2% ImageNet accuracy)
- **Code license:** MIT (`LICENSE` of the `ml-mobileclip` repository, Copyright 2024 Apple Inc.); the `mobileclip` package is installed in the export image from that repository at a pinned commit (`pip install` from git, as its README says), only to read the checkpoint

### Model-weight license note (separate from the code license)

The pretrained **weights** used by this project come from
`apple/MobileCLIP2-S2` on the HuggingFace Hub (`mobileclip2_s2.pt`, pinned by commit and SHA-256), downloaded from Apple and converted on your machine (this project republishes no weights), published under the
**Apple ML Research (`apple-amlr`) model license** — a research-only
term distinct from both the Apache-licensed code and the code-level
Apple Sample Code License above. **Not redistributable** for commercial
use. The installer downloads these weights only for a person who chose them
(`--encoder mobileclip` or `both`, or by typing `accept` when PE does not fit the card); that choice is
the acceptance, and the user is bound by `apple-amlr` directly. The weights can also be fetched with `make
export-mobileclip`. Verify current terms on the HuggingFace model card before any commercial
deployment.

### Usage in This Project

- Image and text towers converted on the install machine to verified safetensors weights the frame engine serves (`export/weights/mobileclip.py`)
- 512-dimensional L2-normalized embeddings for similarity search

### Integration

The MobileCLIP models are converted by the export scripts from Apple's own checkpoint; no OpenCLIP patch is involved.

---

## InsightFace SCRFD (Face Detection with Landmarks)

The SCRFD face detection model and post-processing pipeline are based on InsightFace's official implementation.

### Repository Information

- **Repository:** https://github.com/deepinsight/insightface
- **Paper:** "Sample and Computation Redistribution for Efficient Face Detection" (ICLR 2022)
- **Model:** SCRFD-10G with Batch Normalization and Keypoints (scrfd_10g_bnkps)
- **License:** MIT License (InsightFace)
- **Authors:** Jia Guo, Jiankang Deng, Xiang An, Zongguang Yu

### Code Adapted

- **Post-processing pipeline** (`engine/crates/frame_engine/src/branches/faces/scrfd.rs`): Anchor generation, `distance2bbox`, `distance2kps`, and NMS functions adapted from InsightFace's `insightface/model_zoo/scrfd.py` and `detection/scrfd/tools/scrfd.py`
- **Face alignment** (`engine/crates/frame_engine/src/branches/faces/align.rs`): Umeyama similarity transform and ArcFace reference template from `insightface/utils/face_align.py`
- **ArcFace model**: Pre-trained `w600k_r50` from InsightFace's buffalo_l model pack

### Model-weight license note (separate from the code license)

**The MIT License above covers InsightFace's code** (the SCRFD/ArcFace
model architectures and the `insightface` Python package). The
*pretrained weights* distributed through InsightFace's model zoo —
including the `buffalo_l` pack this project uses for `scrfd_10g_bnkps`
and `w600k_r50` — are published by the InsightFace project under a
separate, more restrictive term: **non-commercial research use only**,
per the model zoo's own license statement in the upstream repository
(`insightface/model_zoo/`). This project does not vendor that license
text, so **verify the current wording directly against
https://github.com/deepinsight/insightface before any commercial
deployment of these specific weights**, and swap in your own
commercially-licensed detector/embedding weights if that use case
applies to you.

### What This Enables

- 5-point facial landmark detection (left eye, right eye, nose, left mouth, right mouth)
- Umeyama similarity transform alignment for ArcFace (industry standard)
- 95.2% Easy / 93.9% Medium / 83.1% Hard on WiderFace benchmark

---

## PaddlePaddle PaddleOCR (PP-OCRv6)

The OCR subsystem (`docker/segmenter/` is unrelated; see
[`docs/OCR.md`](docs/OCR.md)) uses PP-OCRv6 detection and recognition
models exported to ONNX/TensorRT.

### Repository Information

- **Repository:** https://github.com/PaddlePaddle/PaddleOCR
- **License:** Apache License 2.0
- **Model:** PP-OCRv6 medium detection + recognition (`paddleocr_det_trt_uint8`, `paddleocr_rec_trt_uint8`)
- **Model source used by this project:** the official ONNX exports published by
  the PaddlePaddle organisation on Hugging Face (Apache-2.0),
  `PaddlePaddle/PP-OCRv6_medium_det_onnx` and `PaddlePaddle/PP-OCRv6_medium_rec_onnx`,
  pinned by commit and SHA-256 in `export/model_sources.py` and downloaded at install by `export/source_fetch.py`. The recognition dictionary
  (`models/paddleocr_rec_trt_uint8/ppocrv6_dict.txt`, 18708 characters) is the
  `character_dict` of that repo's `inference.yml`; the recognition export refuses to build when the two differ.

### Usage in This Project

- `export/weights/ppocr.py`: converts the detection/recognition ONNX models to the engine's verified weight pair
- `export/model_sources.py`, `export/source_fetch.py`: pin and download the ONNX source models
- No PaddleOCR source file is vendored into this repository; only the exported model weights are used, served by the frame engine
- The frame engine's `ocr` branch re-implements, in `engine/crates/frame_engine/src/branches/ocr/`, the algorithms of PaddleX release/3.3 (Apache-2.0, the code PaddleOCR 3.x runs): `DBPostProcess.boxes_from_bitmap`, `SortQuadBoxes`, `DetResizeForTest.resize_image_type0` (`db_boxes.py`, `det_input.py`), `get_rotate_crop_image` and `resize_norm_img` (`crop_geometry.py`, `kernels.py`), PaddleOCR's `predict_rec.py` batching (`batching.py`) and `CTCLabelDecode` (`ctc.py`). The offline tests compare against the reference's own outputs (`tests/frame_engine_tests/db_reference.npz`: synthetic maps and what the reference made of them)

---

## Meta Perception Encoder (PE-Core)

PE-Core powers the curation subsystem's semantic (text-to-image) search
(`src/clients/pe_encoder.py`, `export/weights/pe.py`,
`export/weights/pe_text.py`).

### Repository Information

- **Repository:** https://github.com/facebookresearch/perception_models
- **License:** Apache License 2.0
- **Model:** `facebook/PE-Core-L14-336` on the HuggingFace Hub (not gated); the opt-in light variants
  `facebook/PE-Core-B16-224`, `facebook/PE-Core-S16-384` and `facebook/PE-Core-T16-384` (same licence, not gated;
  `pe_b16_crop_encoder`, `pe_b16_text_encoder`, `pe_s16_crop_encoder`, `pe_t16_crop_encoder`), and the L14 weights
  again at smaller crop sizes (`pe_crop_encoder_168`, `pe_crop_encoder_112`)
- **Authors:** Meta AI (FAIR) Perception Encoder team

### Usage in This Project

- `export/download_pe_weights.py`: downloads and SHA-256-verifies the
  pinned `PE-Core-L14-336.pt` checkpoint (and the pinned B16, S16 and T16 files)
- `export/weights/pe.py` / `export/weights/pe_text.py`: convert the vision/text towers to the engine's verified weight pair
- `src/clients/pe_encoder.py`: runtime client (the frame engine, ONNX Runtime, or
  an in-process PyTorch fallback via the upstream `perception_models` package)
- No PE-Core source code is vendored into this repository; the
  `perception_models` package is a pip dependency

---

## Meta SAM 3 (Segment Anything Model 3)

The optional segmenter container (`docker/segmenter/`) serves Meta's SAM 3 to the curation detection cascade's segmenter leg, the open-vocabulary pass and the image engine's `SegmentPrompt` (other apps' masks, whose use the SAM License covers too), from Rust: the `op-segmenter` binary runs the weights with sam3rs.

### Repository Information

- **Runtime:** [sam3rs](https://github.com/avencera/sam3rs) 0.4.0 from crates.io (Copyright 2026 Praveen Perera), **Apache-2.0**. The segmenter image carries its licence text and NOTICE at `/usr/share/licenses/sam3rs/`. It is an independent implementation of SAM 3 and contains no weights.
- **Model repository:** https://github.com/facebookresearch/sam3
- **License (weights):** the **SAM License** (Meta's custom
  license, not OSI-approved, **not Apache-2.0**; last updated November 19,
  2025), pinned text: https://github.com/facebookresearch/sam3/blob/f1647e8d0c1d280991f4d1b7d974c2704537fe66/LICENSE.
  "SAM Materials" covers the model code, inference-enabling code and
  trained weights alike. Anyone who distributes them must provide a copy
  of the license with them (section 1(b)(i)); section 1(b)(iv) forbids
  reverse engineering and 1(b)(v) sets trade-control restrictions. The
  segmenter image carries the text at `/usr/share/licenses/sam3/LICENSE`.
  Weights are gated on HuggingFace (`facebook/sam3`); requires an
  accepted gate to download.
- **Model weights:** `model.safetensors`, `vocab.json` and `merges.txt` of `facebook/sam3` at revision `3c879f39826c281e95690f02c7821c4de09afae7` (`model.safetensors`: 3,439,938,512 bytes, Git LFS SHA-256 `6d06f0a5...cc14a`). They are not in the image: the installer fetches them and checks them against SHA-256 values pinned in the repository, and the service reads them from a read-only directory.
- **Derivative-work note:** whether sam3rs, written to reproduce SAM 3's published architecture, is a derivative of the SAM Materials is not settled. We do not rely on either answer: the SAM License text travels with the image and the service is operated under its terms (attribution, no reverse engineering, trade controls). Details in [`docker/segmenter/NOTICE`](docker/segmenter/NOTICE).

### Usage in This Project

- `engine/crates/op_segment` calls `sam3rs::Sam3` (default features off: no Hugging Face client) and `engine/crates/op_segmenter` serves it over HTTP and gRPC; no SAM 3 or sam3rs source is vendored into this repository
- the image (`docker/segmenter/Dockerfile`) also carries NVIDIA's cuBLAS 13 from the `nvidia-cublas` pip wheel, pinned by version and SHA-256 in `docker/segmenter/cuda-pins.txt` (NVIDIA's CUDA user-space licence applies to that library)
- Service-local attribution detail: [`docker/segmenter/NOTICE`](docker/segmenter/NOTICE)

---

## CLIP tokenizer file and ftfy's text fixes (the engine's text towers)

The frame engine turns a text into token numbers itself, so that its text vectors are the product's.

### Repository Information

- **Tokenizer:** `tokenizer.json` of https://huggingface.co/openai/clip-vit-base-patch32 at revision
  `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, unmodified, in `engine/crates/frame_engine/assets/clip/`.
  The Hugging Face repository states no licence; OpenAI's CLIP repository, https://github.com/openai/CLIP,
  is under the MIT License, Copyright (c) 2021 OpenAI
- **ftfy:** https://github.com/rspeer/python-ftfy 6.3.1, Apache License 2.0, Copyright 2023 Robyn Speer

### Usage in This Project

- `engine/crates/frame_engine/src/front/vision/words/mod.rs` compiles the tokenizer file into the engine
  and reads it with Hugging Face `tokenizers` (Apache-2.0)
- `engine/crates/frame_engine/src/front/vision/words/clean.rs` ports the steps and the character tables of
  `ftfy.fix_text` with its default settings from Python to Rust. Changed: the repair of broken encodings
  is left out
- The same file resolves HTML references as CPython's `html.unescape` does (PSF License), over the
  entity table of the `htmlize` crate (MIT or Apache-2.0)

---

## Lucide icons (Cropwright frontend)

Cropwright (`frontend/`) draws every icon as an SVG from the Lucide set through
`frontend/src/lib/components/ui/Icon.svelte`. No emoji or Unicode glyph is used as an icon.

### Repository Information

- **Package:** `@lucide/svelte` 1.83.0 (npm dependency, one deep import per icon)
- **Repository:** https://github.com/lucide-icons/lucide
- **License:** ISC. The icons Lucide derives from the Feather project are MIT (Copyright (c)
  2013-present Cole Bemis); the package's `LICENSE` file carries both texts.

### Usage in This Project

- `frontend/src/lib/components/ui/iconRegistry.ts` lists the icons in use; nothing is vendored
  or modified.

---

## SimpleWebAuthn browser package (Cropwright frontend)

Cropwright (`frontend/`) asks the browser for a passkey with the SimpleWebAuthn browser package, which
does the WebAuthn call and the base64url encoding; the server's options and the credential travel
through it unchanged.

### Repository Information

- **Package:** `@simplewebauthn/browser` 14.0.0 (npm dependency)
- **Repository:** https://github.com/MasterKale/SimpleWebAuthn
- **License:** MIT (the package `LICENSE.md`).

### Usage in This Project

- `frontend/src/lib/components/account/passkeyCeremony.ts` calls `startAuthentication`,
  `startRegistration` and `browserSupportsWebAuthn`; nothing is vendored or modified.

---

## Photo Sphere Viewer and three.js (Cropwright frontend)

Cropwright (`frontend/`) opens a 360 photo as a sphere with Photo Sphere Viewer, which draws it with
three.js (a dependency of the viewer, installed by npm).

### Repository Information

- **Packages:** `@photo-sphere-viewer/core` 5.15.1 and `three` (the version the viewer's lock entry pins)
- **Repositories:** https://github.com/mistic100/Photo-Sphere-Viewer and https://github.com/mrdoob/three.js
- **License:** MIT for both (the package `LICENSE` files).

### Usage in This Project

- `frontend/src/lib/components/library/viewer/PanoramaView.svelte` creates and destroys the viewer;
  nothing is vendored or modified.

---

## Inter and JetBrains Mono fonts (Cropwright frontend)

Cropwright (`frontend/`) bundles two variable fonts through Fontsource, so the static build serves
them itself and a LAN-only deployment needs no CDN. Inter is the interface face. JetBrains Mono is
used only for code, ids, hashes and paths.

### Repository Information

- **Packages:** `@fontsource-variable/inter` 5.3.0 and `@fontsource-variable/jetbrains-mono` 5.3.0
  (npm dependencies, exact pins)
- **Sources:** https://github.com/rsms/inter (The Inter Project Authors) and
  https://github.com/JetBrains/JetBrainsMono (The JetBrains Mono Project Authors); packaged by
  https://fontsource.org
- **License:** SIL Open Font License 1.1 (OFL-1.1), for both fonts. Each package's `LICENSE` file
  carries the text.

### Usage in This Project

- `frontend/src/routes/+layout.svelte` imports both packages; `frontend/src/app.css` names the
  families in `@theme` (`--font-sans`, `--font-mono`). The font files are not modified.

---

## Video.js and hls.js (Cropwright frontend)

Cropwright (`frontend/`) plays library videos in one shared player, `frontend/src/lib/components/ui/VideoPlayer.svelte`,
built from the Video.js 10 HTML custom elements. A video the browser cannot play directly is served as an HLS playlist
and played through `<hlsjs-video>`, which runs hls.js.

### Repository Information

- **Packages:** `@videojs/html` 10.7.0 and `@videojs/hlsjs-video` 10.7.0 (npm dependencies, exact pins); `hls.js` 1.7.4
  comes pinned exactly by `@videojs/hlsjs-video`
- **Sources:** https://github.com/videojs/video.js and https://github.com/video-dev/hls.js
- **License:** Apache License 2.0, for both. Each package's `LICENSE` file carries the text.

### Usage in This Project

- The player is themed through the skin's documented CSS custom properties; no Video.js or hls.js file is vendored or
  modified.

---

## GeoNames (place names of the photo library)

### Repository Information

- **Data:** https://download.geonames.org/export/dump/ (`cities500`, `admin1CodesASCII`, `admin2Codes`, `countryInfo`, the country boundaries `shapes_all_low`, and the alternate names `alternateNamesV2`)
- **Website:** https://www.geonames.org/
- **License:** Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/); the data is provided "as is" without warranty of accuracy, timeliness or completeness

### Usage in This Project

- `scripts/library/fetch_geonames.py` downloads the files; `src/services/library/places_load.py` loads them into `geo_places`; the place job names a photo's country, region and town from its position without any network call; a photo far from every town (Antarctica, Greenland's ice, the outback) is named by the country boundary it lies in (`geo_country_shapes`, the `shapes_all_low` file); the alternate names of the first-level regions (`geo_place_aliases`, the `alternateNamesV2` file, with `examples/place_aliases.json` for names it lacks) let a region be typed by the name people know. The English country names in `src/domain/country_names.py` come from `countryInfo.txt`.
- Credit: "Place data by GeoNames (https://www.geonames.org), licensed under CC BY 4.0." Shown with the places in the app when the data is used.

---

## Overture Maps places (landmarks of the photo library)

### Repository Information

- **Data:** the places theme of Overture Maps, release 2026-11-18.0, filtered to landmark classes with a confidence of at least 0.5, as a download the person chooses (never shipped in an image)
- **Website:** https://overturemaps.org; attribution page https://docs.overturemaps.org/attribution/
- **Licenses of the sources in the places theme:** CDLA Permissive 2.0 (Meta, Microsoft, PinMeTo, Krick, RenderSEO, DAC, BrightQuery, Birdeye, Uberall, OpenTravel Alliance; https://cdla.dev/permissive-2-0/), Apache 2.0 (Foursquare, with its NOTICE file, https://opensource.foursquare.com/places-notice-txt/) and CC0 1.0 (AllThePlaces); no ODbL data is part of it

### Usage in This Project

- `src/services/points_fetch.py` (command line `scripts/library/fetch_points.py`) downloads the file, its manifest and Foursquare's NOTICE.txt and refuses a manifest with any other licence; `src/services/library/points_load.py` loads it into `geo_points`; the place job names the nearest landmark within 100 metres of a photo, only under the location policy `store`, without any network call. Foursquare's rows were transformed to the Overture schema by Overture and are filtered here; the notice travels with the data (the `NOTICE.txt` of the download) as the Apache 2.0 licence asks.
- Credit: "Places of interest by the Overture Maps Foundation (https://overturemaps.org), from Meta, Microsoft, Foursquare and other sources." Served with the places in the app (`GET .../library/points`, `attribution_sentence`).

---

## Argon2 password hashing and the rate limiter (Python packages of accounts)

### Repository Information

- **Packages (exact pins, `requirements.txt` and `pyproject.toml`):** `argon2-cffi` 25.1.0 (https://github.com/hynek/argon2-cffi, with `argon2-cffi-bindings`, the reference Argon2 C code) and `limits` 5.8.0 (https://github.com/alisaifee/limits)
- **Licenses:** both MIT. The Argon2 reference code is CC0 1.0 or Apache 2.0.

### Usage in This Project

- `src/services/accounts/passwords.py` hashes and verifies passwords with `argon2.PasswordHasher` (Argon2id, its default RFC 9106 low-memory profile); `src/services/accounts/rate_limits.py` counts sign-in attempts with `limits` on the Valkey server. Neither is vendored or modified.

---

## ua-parser (the device label of a session)

### Repository Information

- **Packages (exact pins, `requirements.txt` and `pyproject.toml`):** `ua-parser` 1.0.2 (https://github.com/ua-parser/uap-python) and `ua-parser-builtins` 202610 (its precompiled rules, from https://github.com/ua-parser/uap-core)
- **Licenses:** both Apache-2.0.

### Usage in This Project

- `src/services/accounts/devices.py` turns the stored user agent of a session into "Firefox on Linux" at read time. Neither package is vendored or modified.

## py_webauthn (Python package of passkeys)

### Repository Information

- **Package (exact pin, `requirements.txt` and `pyproject.toml`):** `webauthn` 3.0.1, py_webauthn (https://github.com/duo-labs/py_webauthn)
- **License:** BSD-3-Clause

### Usage in This Project

- `src/services/accounts/passkeys.py` makes the options of a passkey registration, sign-in or confirmation and verifies the browser's answer with `generate_registration_options`, `verify_registration_response`, `generate_authentication_options` and `verify_authentication_response`. It is not vendored or modified. The browser side is the SimpleWebAuthn browser package above.

## Single sign-on libraries (Python packages of accounts)

### Repository Information

- **Packages (exact pins, `requirements.txt` and `pyproject.toml`):** `Authlib` 1.9.10 (https://github.com/authlib/authlib), `joserfc` 1.8.0 (https://github.com/authlib/joserfc), `httpx2` 2.13.1 with `httpcore2` 2.13.1 (https://github.com/pydantic/httpx2, the HTTP client Authlib 1.9.10 builds on), `truststore` 0.10.4 (https://github.com/sethmlarson/truststore) and `idna` 3.20 (https://github.com/kjd/idna)
- **Licenses:** Authlib, joserfc, httpx2, httpcore2 and idna are BSD-3-Clause; truststore is MIT.

### Usage in This Project

- `src/services/accounts/oidc_provider.py` makes the authorization URL and the code exchange with Authlib's `AsyncOAuth2Client` and checks the ID token with joserfc; `src/services/accounts/oidc.py` decides who is signed in. None is vendored or modified. A provider is called only when an administrator sets the issuer and the client id in the server settings (Sign-in) (listed as an opt-in destination in `src/domain/outbound.py`).

---

## Common-password list (accounts)

### Repository Information

- **Data:** the passwords of 15 to 256 characters of the SecLists common-password files, release 2026.2 (https://github.com/danielmiessler/SecLists, `Passwords/Common-Credentials`)
- **License:** MIT (SecLists)

### Usage in This Project

- `src/domain/common_passwords.txt`, when the operator supplies the file (it is not shipped), is read by `src/services/accounts/passwords.py` as an optional blocklist: a new password on that list is refused (NIST SP 800-63B-4 section 3.1.1.2). Shorter entries are left out because the length rule refuses them anyway.

---

## Calendar files and holidays (Python packages of the photo library)

### Repository Information

- **Packages (exact pins, `requirements.txt` and `pyproject.toml`):** `icalendar` 7.3.2 (https://github.com/collective/icalendar),
  `recurring-ical-events` 3.8.2 (https://github.com/niccokunzmann/python-recurring-ical-events), `x-wr-timezone` 2.0.1
  (https://github.com/niccokunzmann/x-wr-timezone), `holidays` 0.109 (https://github.com/vacanza/holidays), `pycountry` 26.2.16 (https://github.com/pycountry/pycountry), `tzdata` 2026.6
  (https://github.com/python/tzdata)
- **Licenses:** `icalendar` BSD-2-Clause; `recurring-ical-events` LGPL-3.0-or-later; `x-wr-timezone` LGPL-3.0; `holidays` MIT;
  `pycountry` LGPL-2.1-only; `tzdata` Apache-2.0. The three LGPL packages are installed as unmodified libraries and imported, not vendored or changed;
  a deployment can replace them with another version of the same package.

### Usage in This Project

- `src/services/library/calendar/ics.py` reads an ICS file or link with `icalendar` and lists the occurrences of its repeating
  entries with `recurring-ical-events`; `src/domain/holidays.py` asks `holidays` for the public holidays of the library's
  country and names its countries and regions with `pycountry` (ISO 3166-1 and 3166-2) for the settings picker. No holiday date or ICS parser is written in this repository.

---

## Community detection (Python package of the photo library)

### Repository Information

- **Package (exact pin, `requirements.txt` and `pyproject.toml`):** `graspologic-native` 1.3.1
  (https://github.com/graspologic-org/graspologic-native), the Rust implementation of the Leiden algorithm that graspologic
  (https://graspologic-org.github.io/graspologic/reference/reference/partition.html) uses for `hierarchical_leiden`. It needs
  only `numpy` and `scipy`, which are already pinned.
- **License:** MIT.

### Usage in This Project

- `src/services/library/graph/groups.py` finds the social groups of the memories knowledge graph with its seeded
  `hierarchical_leiden` (V. A. Traag, L. Waltman and N. J. van Eck, "From Louvain to Leiden: guaranteeing well-connected
  communities", Scientific Reports 9:5233, https://doi.org/10.1038/s41598-019-41695-z). No community detection is written in
  this repository.

---

## CalDAV client (Python package of the photo library)

### Repository Information

- **Package (exact pin, `requirements.txt` and `pyproject.toml`):** `caldav` 3.7.0a0 (https://github.com/python-caldav/caldav,
  https://caldav.readthedocs.io/). It is the alpha of release 3.7.0 that the project publishes without its `niquests`
  dependency, as its page on HTTP libraries (https://caldav.readthedocs.io/stable/http-libraries.html) describes for a virtual
  environment: the sync client then runs on `requests`, which is already pinned. Release 3.7.0 itself requires `niquests`,
  which requires `urllib3-future`, and that package's `.pth` file overwrites `urllib3` for the whole deployment (the
  `requests` and Docker clients use it); a test fails if either ever appears in the environment. Its other requirements are
  pinned too: `calendaring-config` 0.5.0, `dnspython` 2.9.2, `icalendar-searcher` 1.3.0, `lxml` 6.2.1.
- **License:** `caldav` is offered as "GPL-3.0-or-later OR Apache-2.0"; this project takes it under Apache-2.0.
  `lxml` BSD-3-Clause; `dnspython` ISC; `icalendar-searcher` and `calendaring-config` are the same authors' packages,
  distributed under the same two-licence offer (Apache-2.0 taken).

### Usage in This Project

- `src/services/library/calendar/caldav.py` connects to a CalDAV server by address, user name and app password, lists its
  calendars and reads their entries (an incremental `sync-collection` report where the server has one); the entries are
  read by the ICS reader described above. The protocol is not written in this repository. Every request of the client goes
  through the address check of the calendar-link fetch (https, public addresses only).

---

## FFmpeg in the render image (`render` target of the root `Dockerfile`)

### Repository Information

- **Package:** jellyfin-ffmpeg 8.1.3-2, the portable linux64 GPL build rebuilt from jellyfin's own builder with `builder/scripts.d/50-fdk-aac-stripped.sh` removed (no libfdk-aac), the same pinned image (`FFMPEG_BASE_IMAGE`) as the api image; source https://github.com/jellyfin/jellyfin-ffmpeg/tree/v8.1.3-2 (the build differs by that one removed script); https://ffmpeg.org/
- **License:** GPL-3.0-or-later, built with `--enable-gpl --enable-version3` and never `--enable-nonfree` (https://ffmpeg.org/legal.html). The licence text is shipped at `/usr/share/doc/media/COPYING.GPLv3`. `tests/docker/test_render_image_licence.py` fails when the built image
  reports `--enable-nonfree` or links `libfdk-aac` (incompatible with the GPL, https://ffmpeg.org/general.html), and records `--enable-gpl` and the linked libraries.

### Usage in This Project

- A separate program in the image, run as a child process (`src/services/library/video/ffmpeg.py`) and never linked into
  Python. It renders a memory's slideshow (`zoompan`, `xfade`, `overlay`; `libx264`, or `h264_nvenc` on a card) and decodes a
  music file for the beat analysis. The licence text is in the image under `/usr/share/doc/media/`.

---

## Starter music tracks (slideshow soundtracks, fetched on first use)

### Repository Information

- **Source page:** https://archive.org/details/musopen-chopin (Musopen, uploaded 2015-01-29; pianist Aaron Dunn)
- **License:** CC0 1.0 Universal (http://creativecommons.org/publicdomain/zero/1.0/), as the item page states; the
  compositions (Chopin) are public domain. Size and SHA-1 of every file are the ones of https://archive.org/metadata/musopen-chopin
  on 2026-11-24 and are pinned in `src/services/library/render/starter_tracks.json`.
- **Tracks and moods:** calm: Nocturne Op. 15 no. 1 in F major, Nocturne Op. 55 no. 1 in F minor; warm: Nocturne Op. 55 no. 2 in
  E flat major, Nocturne Op. 32 no. 2 in A flat major; upbeat: Grande Valse Brillante Op. 18 in E flat major, Mazurka Op. 24
  no. 2 in C major. The moods are this project's own judgement, not the source's.

### Usage in This Project

- Nothing is bundled in an image. The first analysis job of a starter track downloads the file, refuses it when its size or
  SHA-1 differ from the manifest, and stores it under the library's `music/` folder. CC0 asks for no credit, so the end card
  of a render names none for these tracks.

---

## Beat This! (beat and downbeat tracking, render image)

### Repository Information

- **Package:** `beat-this` 1.1.0 on PyPI; source https://github.com/CPJKU/beat_this (Foscarin, Schlüter and Widmer, ISMIR 2024)
- **License:** MIT for the code and for the published model weights (README, "License"). The README adds that some of the
  training files are fully copyrighted or under limited Creative Commons licences and that it is up to the user to assess
  whether this affects their use. The weights are the `final0` checkpoint (about 78 MB), fetched at image build time and
  checked against a pinned SHA-256; the worker never downloads at run time.

### Usage in This Project

- `src/services/library/render/beats.py` finds the beat and downbeat times of an uploaded or starter music track once
  (`library_music_analyse`); the render cuts to them. PyTorch (BSD-3-Clause) comes from the ML layer of the image; torchaudio 2.11.1 and Beat This! are pinned in `docker/library-render/requirements.txt`.

---

## Native frame engine (`engine/crates/gpu_frame`)

### nvJPEG bindings

- **File:** `engine/crates/gpu_frame/src/nvjpeg/ffi.rs`
- **Source:** the nvJPEG part of `src/decode/nvjpeg/ffi.rs` in ortloom, the owner's Rust
  serving project, at commit `59fbb42` (Copyright (c) 2026 David Macey)
- **License:** MIT OR Apache-2.0; used here under MIT, whose notice the file carries
- **Taken:** the run-time symbol table (`libloading`), the status names, the decoupled decode
  sequence, drop order. **Changed:** V2 counting allocators, per-state buffers, no CUDA runtime
  or NVRTC table (cudarc provides them). nvJPEG itself is NVIDIA's, under the CUDA EULA, loaded
  at run time and not redistributed here.

### libjpeg-turbo (crop JPEGs of `engine/crates/frame_engine`)

- **Source:** https://libjpeg-turbo.org, through the `turbojpeg` 1.5.1 and `turbojpeg-sys` 1.2.0
  crates (Unlicense OR MIT): built from the crate's bundled source, or from the release tarball
  the engine's image builds (`TURBOJPEG_SOURCE=explicit`), and linked statically
- **License:** IJG License, Modified (3-clause) BSD License and zlib License, as the library's
  `LICENSE.md` sets out; the binary carries the library unmodified

### libheif (HEIC and HEIF photos of `engine/crates/frame_engine`)

- **Source:** https://github.com/strukturag/libheif, version 1.23.6 (the version run R6 measured,
  `docs/research/colour_heic_eval.md`), the Debian trixie packages `libheif1` and
  `libheif-plugin-libde265` (the HEVC decoder is libde265, LGPL-3.0), through the `libheif-rs` 3.0.0
  and `libheif-sys` 5.3.2 crates (MIT)
- **License:** GNU Lesser General Public License v3.0 (libheif, libde265)
- **How it is linked:** as a shared library, never statically: the engine binary is dynamically linked
  to `libheif.so.1`, and the engine image (`docker/frame-engine/Dockerfile`) installs it from the Debian
  package, unmodified. Anyone may replace that library file with a modified build of libheif and the
  engine runs with it, which is what the LGPL asks of a program that links the library. The
  engine's own code stays under this repository's licence.
- **Usage:** decodes the primary image of a HEIC or HEIF photo to 8-bit RGB and reads its embedded
  ICC profile (`engine/crates/frame_engine/src/host/heic.rs`)

### LibRaw (camera RAW photos of `engine/crates/frame_engine`)

- **Source:** https://github.com/LibRaw/LibRaw, version 0.22.3, built from the release tarball
  (https://www.libraw.org/data/LibRaw-0.22.3.tar.gz, SHA-256
  `789f3c33466210a1a0907f747a97c715d21bbf4af712f257fcbbd90111b227e4`), unmodified, in
  `engine/crates/libraw_sys/LibRaw` (`engine/crates/libraw_sys/VERSION` records the pin). The crate's
  `build.rs` follows the one of `rsraw-sys` 0.1.1 (MIT, https://crates.io/crates/rsraw-sys)
- **License:** GNU Lesser General Public License v2.1 or Common Development and Distribution License
  v1.0, at the user's choice (`LICENSE.LGPL`, `LICENSE.CDDL` and `COPYRIGHT` in the source folder). We
  use it under the LGPL-2.1.
- **How it is linked:** statically, into the engine binary, with no change to its source. The whole
  work's source is published under AGPL-3.0-or-later, which meets LGPL-2.1 section 6: anyone may
  change `engine/crates/libraw_sys/LibRaw` and rebuild the engine from this repository. The engine's
  own code stays under this repository's licence.
- **Usage:** decodes the sensor data of a camera RAW photo to 8-bit sRGB when the embedded preview is
  too small, missing, or a full-resolution picture is asked for (plan
  `docs/design/v080_rust/08_raw_and_formats_plan.md`)

### AVIF decoding (AVIF photos of `engine/crates/frame_engine`)

- **Source:** the Debian trixie package `libheif-plugin-dav1d` (libheif 1.23.6) with `libdav1d7` (dav1d
  1.5.1, https://code.videolan.org/videolan/dav1d), loaded by libheif as its AV1 decoder plugin
- **License:** BSD-2-Clause (dav1d); LGPL-3.0 for libheif as above
- **How it is linked:** as shared libraries installed from Debian, unmodified, as libheif above
- **Usage:** `host/heic.rs` accepts the `avif` and `avis` brands and decodes the primary image as it does a HEIC

### Rust decoders of the photo formats (`engine/crates/frame_engine/src/host/`)

Statically linked crates, pinned exactly in `engine/crates/frame_engine/Cargo.toml`; `cargo deny` checks their
licences. Researched in `docs/research/decoders_and_linear_light.md`.

| Crate | Version | License | Reads |
|---|---|---|---|
| `jxl-oxide` (https://github.com/tirr-c/jxl-oxide) | 0.12.6 | MIT OR Apache-2.0 | JPEG XL (`jxl.rs`) |
| `jpeg2k` (https://github.com/Neopallium/jpeg2k) over `openjp2` (a Rust port of OpenJPEG) | 0.11.0, 0.7.2 | MIT/Apache-2.0; BSD-2-Clause | JPEG 2000 (`jp2.rs`) |
| `resvg` and `usvg` (https://github.com/linebender/resvg), `tiny-skia` | 0.50.0, 0.12.0 | Apache-2.0 OR MIT; BSD-3-Clause | SVG, drawn once, no text, no external references (`svg.rs`) |

### Rust crates of the native model engine (`engine/`)

Pinned exactly in `engine/Cargo.toml` (`[workspace.dependencies]`); `cargo deny` checks their licences.

| Crate | Version | License | Use |
|---|---|---|---|
| `half` (Rust) | 2.7.1 | MIT OR Apache-2.0 | FP16 and BF16 values of the weights and the kernel inputs (https://github.com/VoidStarKat/half-rs) |
| `safetensors` (Rust) | 0.8.0 | Apache-2.0 | reads the converted model weights (https://github.com/huggingface/safetensors) |
| `memmap2` (Rust) | 0.9.12 | MIT OR Apache-2.0 | maps a weight file without a copy (https://github.com/RazrFalcon/memmap2-rs) |
| `imageproc` (Rust) | 0.27.0 | MIT | contour tracing of a segment mask in `mask_outline` (https://github.com/image-rs/imageproc) |
| `prost-reflect` (Rust) | 0.16.5 | MIT OR Apache-2.0 | reads the model repository's text-format config by descriptor (https://github.com/andrewhickman/prost-reflect) |
| `sam3rs` (Rust) | 0.4.0 | Apache-2.0 | SAM 3 inference in Rust, in `op_segment` behind `op_segmenter` (https://github.com/avencera/sam3rs) |
| `cargo_metadata` (Rust) | 0.23.1 | MIT | the build tool reads the workspace graph (https://github.com/oli-obk/cargo_metadata) |
| `toml_edit` (Rust) | 0.25.21 | MIT OR Apache-2.0 | the build tool edits TOML files and keeps their comments (https://github.com/toml-rs/toml) |

### Little CMS (colour step of `engine/crates/frame_engine`)

- **Source:** https://www.littlecms.com, version 2.19 (the version Pillow 13.0.0 bundles), through
  the `lcms2` 6.2.0 and `lcms2-sys` 4.0.7 crates (MIT), built from the source `lcms2-sys` vendors
  and linked statically
- **License:** MIT
- **Usage:** classifies embedded ICC profiles and builds the profile-to-sRGB tables
  (`engine/crates/frame_engine/src/colour/`), equal to the byte to the Python engine's through Pillow

### OpenCV area resize (crop side cap of `engine/crates/frame_engine`)

- **File:** `engine/crates/frame_engine/src/branches/area.rs`
- **Source:** the 8-bit `INTER_AREA` paths of `modules/imgproc/src/resize.cpp` in OpenCV 5.0.0
  (https://github.com/opencv/opencv, tag `5.0.0`): `computeResizeAreaTab`, `resizeAreaFast_`,
  `ResizeAreaFastVec`, `ResizeArea_Invoker` and the `inter_area` helpers
- **License:** Apache License 2.0
- **Taken:** the arithmetic and its order, ported to Rust for 3-channel input and shrinking only,
  so a capped crop is byte-equal to the Python engine's `cv2.resize`

### OpenCV (text boxes of `engine/crates/frame_engine`)

- **Files:** `engine/crates/frame_engine/src/branches/ocr/contours.rs`, `min_rect.rs`, `fill.rs`
- **Source:** OpenCV 5.0.0 (https://github.com/opencv/opencv, tag `5.0.0`):
  `modules/imgproc/src/contours_new.cpp` and `contours_common.hpp` (`findContours`, Suzuki
  border following), `modules/geometry/src/convhull.cpp`, `rotcalipers.cpp`
  (`convexHull`, `minAreaRect`), `modules/core/src/types.cpp` (`RotatedRect::points`),
  `modules/imgproc/src/drawing.cpp` (`fillPoly`, `Line`, `clipLine`)
- **License:** Apache License 2.0
- **Changed:** ported to Rust for the cases the DB post-process calls (8-bit mask, `RETR_LIST`,
  `CHAIN_APPROX_SIMPLE`; integer points; line type 8, no shift), arithmetic type for type

### Clipper (text box unclip of `engine/crates/frame_engine`)

- **File:** `engine/crates/frame_engine/src/branches/ocr/offset.rs`
- **Source:** Clipper 6.4.2 by Angus Johnson, `clipper.cpp` as pyclipper 1.4.0 ships it
  (https://github.com/fonttools/pyclipper)
- **License:** Boost Software License 1.0
- **Changed:** `ClipperOffset` (`AddPath`, `FixOrientations`, `DoOffset`, `OffsetPoint`,
  `DoRound`) ported to Rust for one closed polygon with round joins; the union that ends
  `Execute` is reproduced for the simple outlines this input gives, not ported

---

## TensorRT runtime headers (`engine/crates/gpu_trt/include`)

- **Files:** `NvInferRuntime.h`, `NvInferRuntimeBase.h`, `NvInferRuntimeCommon.h`, `NvInferImpl.h`,
  `NvInferLegacyDims.h`, `NvInferRuntimePlugin.h`, `NvInferPluginBase.h`, `NvInferVersion.h`: the
  runtime headers' include chain
- **Source:** https://github.com/NVIDIA/TensorRT, tag `v11.5` (commit
  `7fe18f085276e1e1dd1f872c5b6568143b31b57d`), `include/` (Copyright (c) 1993-2026 NVIDIA
  CORPORATION & AFFILIATES)
- **License:** Apache License 2.0, as each file's SPDX header states
- **Changed:** nothing below one added header line naming the tag; `NvInferVersion.h` also gets a
  final newline. The shim of `engine/crates/gpu_trt` compiles against them. The TensorRT library
  itself (`libnvinfer.so.11`) is NVIDIA's, under the TensorRT Software License Agreement. It is
  opened at run time and is not part of this repository.

---

## ICC colour profiles (test fixtures)

Three small profiles in `tests/fixtures/icc/` test the conversion of tagged photos to sRGB
(`scripts/bench/icc_srgb.py`, `engine/crates/frame_engine/src/colour/`). They are not shipped in any image.

- `DisplayP3-v4.icc` and `AdobeCompat-v4.icc`: Compact ICC Profiles by Clinton Ingram,
  https://github.com/saucecontrol/Compact-ICC-Profiles, **CC0 1.0** (public domain dedication).
- `colord-sRGB.icc`: the sRGB profile of colord (`data/profiles/`),
  https://github.com/hughsie/colord, **CC0 1.0** per its Debian copyright file.

---

## PDF checking packages (test-only evaluation kit of the print outputs)

### Repository Information

- **Packages (exact pins, `requirements-test.txt` only, never in an image):** `pikepdf` 10.18.3
  (https://github.com/pikepdf/pikepdf, https://pikepdf.readthedocs.io/en/latest/), `pypdfium2` 5.15.2
  (https://github.com/pypdfium2-team/pypdfium2, https://pypdfium2.readthedocs.io/en/stable/)
- **Licenses:** `pikepdf` MPL-2.0 (it wraps qpdf, Apache-2.0); `pypdfium2` Apache-2.0 or BSD-3-Clause (it bundles PDFium,
  BSD-3-Clause and Apache-2.0). Both are installed as unmodified libraries and imported.

### Usage in This Project

- `scripts/bench/_print_rules.py` reads a print PDF's dictionaries and stream bytes with `pikepdf` (qpdf's check, the XMP
  packet, the output intent, the image placements) and extracts each page's text with `pypdfium2`; the evaluation kit
  `scripts/bench/library_eval_prints.py` renders the pages for the vision check with `pypdfium2`. No open-source tool certifies
  PDF/X-4, so the kit checks a written rule list and says "identified and checked by rule".

---

## Print PDF writer (`engine/crates/op_print`)

The program that writes the printed books, calendars and prints of the photo library. Libraries (exact pins in
`engine/Cargo.toml`): krilla 0.8.2 (MIT OR Apache-2.0, https://github.com/LaurenzV/krilla), lopdf 0.47.0 (MIT,
https://github.com/J-F-Liu/lopdf), xmp-writer 0.3.3 (MIT OR Apache-2.0, https://github.com/typst/xmp-writer),
rustybuzz 0.20.1 (MIT, https://github.com/harfbuzz/rustybuzz), img-parts 0.4.2 (MIT OR Apache-2.0,
https://github.com/paolobarbolini/img-parts; the sRGB profile and the density of a tagged print JPEG).

Files vendored under `engine/crates/op_print/assets/` (each with its licence file beside it):

- **Noto Sans** (Regular, Bold) and **Noto Serif** (Regular), version 2.015, Copyright 2022 The Noto Project Authors,
  **SIL Open Font License 1.1** (`assets/fonts/OFL.txt`), https://github.com/notofonts/latin-greek-cyrillic
  (the `unhinted/ttf` files of the releases `NotoSans-v2.015` and `NotoSerif-v2.015`, unchanged). The fonts are
  embedded as subsets in the PDFs; they are not sold on their own.
- **FOGRA39L Coated ICC profile** (`FOGRA39L_coated.icc`), from the colord project (Richard Hughes, version 1.4.7,
  https://github.com/hughsie/colord, `data/profiles/`), **CC0 1.0**, built from the FOGRA39L characterisation data
  published by Fogra (www.fogra.org, December 2006). The output intent "FOGRA39" of the PDF/X-4 files embeds it.
  Fogra's own terms for that data were not found on any page; the CC0 claim rests on the colord project and on
  Debian's review of it (`assets/profiles/LICENSE.txt`).
- **sRGB v2 compact ICC profile** (`sRGB-v2-magic.icc`, 736 bytes), from saucecontrol's Compact-ICC-Profiles
  (https://github.com/saucecontrol/Compact-ICC-Profiles), **CC0 1.0**, as krilla 0.8.2 ships it. `op-print tag-jpeg`
  writes it into print JPEGs (`assets/profiles/LICENSE-sRGB-v2-magic.txt`).

Test crops in `engine/crates/op_print/tests/fixtures/` are three public COCO photos (sources and licences in the `README.md`
beside them).

---

## GPU kernel toolchain (`engine/xtask`, `engine/kernels`, `docker/kernel-builder`)

- **cudakit and cudakit-build 0.3.0** (https://github.com/avencera/cudakit, Copyright Praveen Perera), **Apache-2.0**.
  `cargo xtask kernels` calls `cudakit-build` to build, hash and check the committed PTX and cubins; the source of
  every generated `engine/crates/gpu_kernels_ptx_*/src/lib.rs` is that crate's template. `gpu_nn` loads the kernels
  through `cudakit::Runtime`. Neither is vendored; `cudakit-build` 0.3.0 drives cuda-oxide v0.5.0 on stable Rust 1.99.1 through
  the pins `engine/xtask/src/kernels/projects.rs` hands it (its `cuda_oxide_nightly` field is only the `cargo +<toolchain>` string).
- **cuda-oxide** (https://github.com/NVIDIA/cuda-rust, `cuda-oxide/`, NVIDIA), **Apache-2.0**, at v0.5.0 (`32b93c1`): compiles the Rust kernels
  of `engine/kernels/op-nn-kernels` to PTX inside the builder image; its `cuda-device` crate is a dependency of the
  kernel crate. Not vendored.
- `docker/kernel-builder/Dockerfile` follows cudakit's `scripts/setup-gpu-box.sh` (Apache-2.0). The CUDA 13.0 base image
  and `ptxas` are NVIDIA's, under the CUDA EULA, used in the build container only and not redistributed.
- `engine/xtask/src/kernels/`, `docker/kernel-builder/` and `crates/gpu_nn/src/kernels.rs` start from the owner's sibling
  transcription project (AGPL-3.0-or-later, same owner); each file's header names its source path and commit.
- `engine/kernels/op-nn-kernels/src/{common,gelu}.rs`, `norm/{layernorm,select}.rs` and `crates/gpu_nn/src/kernels/launch.rs`
  start from the sibling's `ot-nn-kernels/src/common.rs`, `ot-whisper-kernels/src/{wgelu,wenc}.rs`,
  `ot-engine-kernels/src/topk.rs` and `ot-whisper/src/kernels/launch.rs` (Apache-2.0, commit `748d2d78e`); each file's
  header names its source and keeps its SPDX line. The host references and tolerance measurements are this repository's.
- `engine/kernels/op-nn-kernels/src/convmma/` (the FP16 tensor-core convolution, attention and value transpose) is a Rust
  port of kernels of **yolo.cu** (https://github.com/Soju06/yolo.cu, Copyright (c) 2026 Soju06), **MIT**, API commit
  `473b87da395e339ecaf31986c3aa779278e5b0f6` read on 8 Dec 2026: `k_conv_mma` (tile and warp layout, xor swizzle,
  incremental im2col coordinates, the three-stage `cp.async` pipeline, the epilogue), `k_vtrans` and the attention case of
  `runOp` (the stride trick). `convmma/attn_flash.rs` follows the sibling's `ot-nn-kernels/src/nattn/flash.rs`
  (Apache-2.0, commit `748d2d78e`) and keeps its SPDX line. `docker/bench/yolocu/Dockerfile` fetches yolo.cu unchanged at
  that commit into a scratch measurement image that is never pushed; no yolo.cu source is copied into the repository.
- **libm 0.2.16** (https://github.com/rust-lang/libm, MIT), the `erf` and `erff` of `gpu_nn::reference`.

## Datasets used for public sample fetching

### COCO 2017

- **Source:** https://cocodataset.org
- **Citation:** Lin, T.-Y. et al. (2014). "Microsoft COCO: Common
  Objects in Context." ECCV.
- **Annotations license:** CC BY 4.0 (COCO Consortium).
- **Image license:** Images are not owned by the COCO Consortium; each
  image is a separate Flickr upload with its own `license` id resolved
  from the annotation JSON's `licenses[]` array. `scripts/datasets/fetch_coco_subset.py`
  keeps only Attribution, Attribution-ShareAlike, "No known copyright
  restrictions", and "United States Government Work" images, and writes
  per-image author/license/URL to `data/samples/coco_va/ATTRIBUTION.csv`.
- **Used for:** the main 10-class vehicle+animal sample set (`make sample-coco`) and the README quick-start subset (`make sample-coco-readme`).

### COCO 2017 mask proof list

- **What:** `tests/live/vision_mask_objects.json`: for ten val2017 photos, the class name, box and true mask (run
  lengths) of one object each, made from the annotations by `scripts/validation/mask_objects.py`. No photo is copied.
- **Annotations:** CC BY 4.0 (COCO Consortium).
- **Images:** each Flickr upload keeps its own licence, stated with its object in the list, with its COCO URL.

### COCO 2017 converter check photos

- **What:** two val2017 photos (ids 206487 and 286553) committed unchanged in `export/weights/public_photos/` and copied into
  the export image, the inputs of the converters' numerical reference checks (`export/weights/public_images.py`).
  They are bundled so a promote or a conversion needs no network.
- **Images:** Flickr uploads, both CC BY 2.0 (COCO license id 4; uploader not recorded by COCO); kept unchanged. The per-image licence, Flickr
  URL and author are in the notice that travels with them, `export/weights/public_photos/README.md`.
- **Annotations:** CC BY 4.0 (COCO Consortium); none are used here.

### COCO 2017 engine calibration photos

- **What:** 64 val2017 photos (a seeded sample of the licence-4 pool, 857 photos), the input the FP16 TensorRT engine
  build observes for its mixed-precision bake (`export/trt/calibration.py`). The list, with file name, SHA-256, COCO id,
  licence id and Flickr URL of each photo, is `export/trt/calibration_photos.tsv`; the export image build fetches the
  photos from `images.cocodataset.org` and refuses a changed byte. They are not committed and are never shown to a user.
- **Images:** Flickr uploads, all CC BY 2.0 (COCO license id 4, http://creativecommons.org/licenses/by/2.0/); kept unchanged.
  COCO records no uploader: each photo's Flickr URL is in the list, and the uploader is named from Flickr when a photo is
  shown outside the image build.
- **Annotations:** CC BY 4.0 (COCO Consortium); none are used here.

### COCO 2017 car subset (wheel example)

- **What:** the pinned 60-image car subset behind the vehicle/wheel example
  (`make sample-coco-cars`, manifest `scripts/datasets/manifests/coco_car_60.json`).
- **Images:** CC BY 2.0 via Flickr, fetched with `--licenses by` only (attribution-only,
  so derived crops and exports shipped in docs carry no ShareAlike obligation).
  Per-image author / license / URL is written to `data/samples/coco_car/ATTRIBUTION.csv`.
- **Annotations:** CC BY 4.0 (COCO Consortium).
- **Note:** COCO has no wheel labels. Wheel boxes in the example come from the pipeline and
  human review; no COCO image is committed to this repository.

### COCO 2017 import fixture

- **What:** the pinned 88-image val2017 fixture (28 car, 20 truck, 28 bus, 12 negatives: that is all the CC BY trucks val2017 has) for dataset-import testing
  (`make sample-coco-import`, manifest `scripts/datasets/manifests/coco_import_88.json`):
  28 images each of car / truck / bus plus 12 images with no box of those classes.
- **Images:** CC BY 2.0 via Flickr (`--licenses by`, `--val-only`); per-image credit in
  `ATTRIBUTION.csv`, copied into every generated variant.
- **Annotations:** CC BY 4.0 (COCO Consortium) for the `yolo/` and `coco/` variants.
- **Synthetic geometry:** the `yolo_region/` and `yolo_region_only/` variants contain wheel
  boxes computed from COCO car boxes. They are not COCO annotations and not wheel ground truth.

### COCO val2017 smoke-test images

- **What:** two val2017 images (`000000001584.jpg`, `000000011051.jpg`) fetched on demand by
  `make download-test-images` (`scripts/datasets/fetch_test_images.py`) for the demo targets,
  the setup smoke test and `scripts/validation/validate_models.py`. Not committed.
- **License:** COCO images carry per-image Flickr licenses (the `license` field of the COCO
  annotations); annotations are CC BY 4.0 (COCO Consortium).

### Open Images V7

- **Source:** https://storage.googleapis.com/openimages/web/factsfigures_v7.html
- **Citation:** Kuznetsova, A. et al. (2020). "The Open Images Dataset
  V4: Unified image classification, object detection, and visual
  relationship detection at scale." IJCV.
- **Annotations license:** CC BY 4.0 (Google LLC).
- **Image license:** Images are listed as CC BY 2.0 per Google's
  factsfigures page, with the caveat to verify each image's metadata.
  `scripts/datasets/fetch_openimages_plates.py` keeps only images whose
  per-image `License` column is a CC BY 2.0 URL, and writes
  `data/samples/oi_plates/ATTRIBUTION.csv` (ImageID, OriginalURL,
  Author, License).
- **Used for:** the "Vehicle registration plate" region sample set (`make sample-plates`).
- **Also used for:** training the plate detector (`plate_detector`, see "Plate detector" below).
  `scripts/datasets/fetch_openimages_plate_detector.py` keeps the images listed CC BY 2.0 whose class a person
  verified, and writes an `ATTRIBUTION.csv` (author and original URL per image) that is released beside the
  weights.

---

## Plate detector (`plate_detector`, OpenProcessor's own model)

### Repository Information

- **Model:** YOLO26n with one class, trained by this project (`docs/research/plate_detector_eval.md`).
  Base weights `yolo26n.pt` from the Ultralytics assets release `v8.4.0` (AGPL-3.0); trained with Ultralytics
  8.4.220 (AGPL-3.0).
- **Training data:** Open Images V7, class "Vehicle registration plate": annotations CC BY 4.0 (Google LLC), images
  listed CC BY 2.0 and kept only when their own `License` column says so (section "Open Images V7" above). No
  other dataset was used.
- **License of the weights:** AGPL-3.0, with the attribution file of the training images released beside them
  if the weights are ever published. They are not published today: an install has the detector only when its
  user supplies one. Anyone wanting closed use of the weights needs Ultralytics' Enterprise licence. This file
  asserts nothing more about whether trained weights are an adaptation of their training images; the law
  differs by country.
- **Intended use:** reading plates in your own photos. Not for surveillance and not for finding the owner of a
  vehicle.

### Usage in This Project

- `export/install_weights.py` converts a detector the user supplies (it is not published); install group `plate_detector`, in the default install and unavailable without one.

---

## Unicode CLDR (first weekday and paper size by territory)

- **Source:** Unicode Common Locale Data Repository, release 49, `supplementalData.xml` (`weekData/firstDay` and
  `measurementData/paperSize`), https://cldr.unicode.org/
- **License:** Unicode License v3 (https://www.unicode.org/license.txt)
- **Used in:** `src/domain/print_defaults.py` (two territory lists copied from CLDR 49 for the printed calendar's first
  weekday and the default paper size; see `docs/research/print_pdf_stack.md`).

## Reference Architectures

The following repositories were used as **reference only** (no code directly copied):

### 1. levipereira/triton-server-yolo

- **URL:** https://github.com/levipereira/triton-server-yolo
- **Usage:** Reference architecture for deploying end2end YOLO models on Triton Inference Server
- **What We Learned:**
  - Ensemble model configuration patterns
  - Dynamic batching configuration for YOLO workloads
- **License:** Not specified in repository
- **Author:** Levi Pereira (@levipereira)

### 2. omarabid59/yolov8-triton

- **URL:** https://github.com/omarabid59/yolov8-triton
- **Usage:** Reference for Triton ensemble patterns and model repository structure
- **What We Learned:**
  - Triton model repository conventions
  - Ensemble preprocessing/inference/postprocessing patterns
- **License:** Not specified in repository

### 3. NVIDIA Triton Inference Server

- **URL:** https://github.com/triton-inference-server/server
- **Documentation:** https://docs.nvidia.com/deeplearning/triton-inference-server/
- **Usage:** Official Triton documentation and examples. `engine/crates/gpu_frame/proto/grpc_service.proto` and `model_config.proto` are Triton's (tag r26.11, from `triton-inference-server/common`), unchanged but for one header line naming the tag; the frame engine and its Rust clients generate their KServe v2 messages from them
- **License:** BSD 3-Clause License

### 4. hiennguyen9874/triton-face-recognition

- **URL:** https://github.com/hiennguyen9874/triton-face-recognition
- **Usage:** Reference architecture for deploying face detection + recognition on Triton with dynamic batching
- **What We Learned:**
  - Triton config patterns for face detection with landmarks (end2end and raw outputs)
  - TensorRT export with dynamic batch shapes for face models
  - Face alignment (norm_crop) integration with Triton client pipelines
- **License:** Not specified in repository
- **Author:** Hien Nguyen (@hiennguyen9874)

### 5. efwfe/Labely

- **URL:** https://github.com/efwfe/Labely
- **Usage:** Reference for the shape of the v0.7.0 Python SAM 3 inference service (`services/sam3_inference/main.py`); that service was a clean rewrite, not a copy, and is replaced in v0.8.0 by the Rust `op-segmenter` (`docker/segmenter/`)
- **What We Learned:**
  - Loading `Sam3Processor` once at process start and serving a single text-prompt segmentation endpoint
- **License:** README states MIT License (no LICENSE file in the repository as of 2026-05-09)

### 6. SthPhoenix/InsightFace-REST

- **URL:** https://github.com/SthPhoenix/InsightFace-REST
- **Usage:** Reference for SCRFD TensorRT deployment with dynamic batching at scale
- **What We Learned:**
  - SCRFD model export strategies for TensorRT (handling batch-1 reshape limitation)
  - Performance benchmarks for SCRFD on various GPU hardware (820 FPS on RTX 4090)
  - Production face recognition pipeline architecture
- **License:** MIT License

---

## Acknowledgments

Special thanks to:

- **Levi Pereira (@levipereira)** - For the triton-server-yolo reference architecture (and the ultralytics fork the first end2end export was based on)
- **Ultralytics Team** - For the YOLO models and official ultralytics library
- **NVIDIA Corporation** - For Triton Inference Server and TensorRT
- **Omar Abid (@omarabid59)** - For the yolov8-triton reference implementation
- **Apple Machine Learning Research** - For MobileCLIP efficient vision-language models
- **InsightFace Team (Jia Guo, Jiankang Deng et al.)** - For SCRFD face detection, ArcFace recognition, and face alignment algorithms
- **Hien Nguyen (@hiennguyen9874)** - For the triton-face-recognition reference implementation
- **OpenCLIP Contributors** - For the open-source CLIP implementation
- **PaddlePaddle / PaddleOCR Team** - For PP-OCRv6 text detection and recognition models
- **Meta AI (FAIR) Perception Encoder team** - For PE-Core, which powers curation semantic search
- **Meta AI (FAIR)** - For Segment Anything 3, which powers the optional segmenter container

---

## MapLibre GL JS and OpenStreetMap (the map of Cropwright)

The Map page (`frontend/`) draws a raster basemap with `maplibre-gl` 6.20.0 (BSD-3-Clause,
<https://github.com/maplibre/maplibre-gl-js>), bundled into the `cropwright` image unmodified.

The tiles come from the server named by `OP_MAP_TILE_URL`. Its default is the OpenStreetMap standard tile
server (`https://tile.openstreetmap.org/{z}/{x}/{y}.png`), with the credit "© OpenStreetMap contributors"
(`OP_MAP_TILE_ATTRIBUTION`) shown on the map. The map data is © OpenStreetMap contributors, available under the
Open Database License 1.0 (<https://www.openstreetmap.org/copyright>). The installer does not set
`OP_MAP_TILE_URL`, so a stock install uses that default: the browser asks the OpenStreetMap server for the tiles of
the area on screen, which tells it that area. The [tile usage policy](https://operations.osmfoundation.org/policies/tiles/)
allows light, interactive use only and no bulk download; an install with more than a few people, or one that wants to
keep locations on its network, sets `OP_MAP_TILE_URL` to its own tile server or a commercial provider
(`docs-site/docs/guides/privacy-and-location.mdx`).

---

## OpenSeadragon (the deep-zoom viewer of Cropwright)

The photo viewer and the compare view (`frontend/`) draw a photo as a picture pyramid with `openseadragon` 6.1.1
(BSD-3-Clause, <https://github.com/openseadragon/openseadragon>), bundled into the `cropwright` image unmodified.
The licence requires its notice in the shipped build; it is:

```text
Copyright (C) 2009 CodePlex Foundation
Copyright (C) 2010-2025 OpenSeadragon contributors

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

- Neither the name of CodePlex Foundation nor the names of its contributors
  may be used to endorse or promote products derived from this software
  without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

---

## License Compliance

### This Project

This project's original code is licensed under **AGPL-3.0-or-later**
(see [LICENSE](LICENSE)). It was previously MIT-badged and was re-badged
AGPL-3.0-or-later while it vendored an AGPL-3.0 Ultralytics fork; the fork is gone,
and the project stays AGPL-3.0-or-later and depends on the AGPL-3.0 `ultralytics` package.

### Third-Party Components

| Component | License | Attribution Required |
|-----------|---------|---------------------|
| Ultralytics YOLO | AGPL-3.0 | ✓ Yes (this file) |
| NVIDIA Triton | BSD 3-Clause | ✓ Yes |
| NVIDIA TensorRT | NVIDIA DSLA | ✓ Yes |
| Apple MobileCLIP (code) | Apple Sample Code | ✓ Yes (this file) |
| Apple MobileCLIP2-S2 (weights) | `apple-amlr` (research-only, **not redistributable**) | ✓ Yes (this file) — see the model-weight license note above |
| InsightFace (SCRFD, ArcFace) code | MIT | ✓ Yes (this file) |
| InsightFace `buffalo_l` pretrained weights | Non-commercial research use only (verify upstream) | ✓ Yes (this file) — see the model-weight license note above |
| PaddlePaddle PaddleOCR (PP-OCRv6) | Apache 2.0 | ✓ Yes (this file) |
| Meta Perception Encoder (PE-Core) | Apache 2.0 | ✓ Yes (this file) |
| OpenCLIP | MIT | ✓ Yes |
| cachetools (bounded per-process TTL and LRU caches) | MIT | ✓ Yes |
| Clipper 6.4.2 (polygon offset, OCR box unclip, ported to Rust) | Boost Software License 1.0 | ✓ Yes (this file) |
| PostgreSQL 18 (control-plane database, `postgres` image) | PostgreSQL License | ✓ Yes |
| pgvector 0.8.7 (vector type of the record's per-space tables, in the `pgvector/pgvector` base of the `openprocessor-postgres` image) | PostgreSQL License | ✓ Yes |
| VectorChord 1.5.0, the maintained fork pgsty/vchord (the `vchordrq` index of every vector table, in the `openprocessor-postgres` image built from `docker/postgres/Dockerfile`; unmodified; source <https://github.com/pgsty/vchord/tree/1.5.0>) | AGPL-3.0-only (the fork's [LICENSE](https://github.com/pgsty/vchord/blob/main/LICENSE)); TensorChord's upstream VectorChord offers AGPLv3 or the Elastic License 2.0 at the user's choice, and where its code applies we elect AGPLv3. It combines with this AGPL-3.0-or-later work under AGPL-3.0; the image conveys it with this source offer | ✓ Yes |
| gosu 1.20 (privilege drop of the postgres entrypoint, built from the release tag in `docker/postgres/Dockerfile` with a current Go toolchain; unmodified; source <https://github.com/tianon/gosu/tree/1.20>) | Apache 2.0 ([LICENSE](https://github.com/tianon/gosu/blob/master/LICENSE)) | ✓ Yes |
| Valkey 9 (task broker, `valkey` image) | BSD 3-Clause | ✓ Yes |
| SQLAlchemy 2.1.9 | MIT (installed wheel metadata) | ✓ Yes |
| Alembic 1.20.1 | MIT (installed wheel metadata) | ✓ Yes |
| psycopg 3.3.9 | LGPL-3.0-only (installed wheel metadata; used as an unmodified dynamically linked library) | ✓ Yes |
| Celery 5.7.0, kombu 5.7.0 | BSD 3-Clause (installed wheel metadata) | ✓ Yes |
| billiard 4.3.2 | BSD (installed wheel metadata) | ✓ Yes |
| redis-py 8.2.0 (the Valkey client) | MIT (installed wheel metadata) | ✓ Yes |
| Flower 2.2.0 (`flower` service, monitoring profile) | BSD 3-Clause (upstream licence; not installed in the offline test environment) | ✓ Yes |
| asgi-correlation-id 5.0.1 | MIT (installed wheel metadata) | ✓ Yes |
| py_webauthn (`webauthn`) 3.0.1 | BSD 3-Clause (installed wheel metadata) | ✓ Yes |
| testcontainers 4.15.0 (tests only) | Apache 2.0 (installed wheel metadata) | ✓ Yes |
| PgBouncer (`deploy/compose/docker-compose.pgbouncer.yml`, opt-in overlay) | ISC | ✓ Yes |
| ExifTool (the pinned upstream release in the API image) | Perl Artistic License or GPL (dual, upstream) | ✓ Yes |
| jellyfin-ffmpeg 8.1.3-2 (`ffmpeg` binary of the `openprocessor` and `openprocessor-library-render` images; source <https://github.com/jellyfin/jellyfin-ffmpeg/tree/v8.1.3-2>, build recipe in its `builder/` folder) | GPL-3.0-or-later (portable GPL build); a separate program run as a child process by the media workers, never linked: no ffmpeg binding (PyAV or similar) is in `src/` or the requirements; the licence text is in the image at `/usr/share/doc/media/` | ✓ Yes |
| PyExifTool 0.5.6 | GPL-3.0-or-later or BSD (dual; the BSD terms are used) | ✓ Yes |
| nvidia-ml-py (NVML GPU inventory in the export worker, `requirements-export.txt`) | BSD 3-Clause (NVIDIA) | ✓ Yes |
| sam3rs 0.4.0 (SAM 3 runtime of the segmenter, `engine/crates/op_segment`) | Apache-2.0 | ✓ Yes, licence text and NOTICE in the image (this file + `docker/segmenter/NOTICE`) |
| Meta SAM 3 (weights) | SAM License (custom; redistribution only with the license attached), gated on HuggingFace | ✓ Yes, with the licence text in the image (this file + `docker/segmenter/NOTICE`); the image holds no weights |
| Lucide icons (`@lucide/svelte` 1.83.0, Cropwright frontend) | ISC (Feather-derived icons: MIT) | ✓ Yes (this file) |
| MapLibre GL JS (`maplibre-gl` 6.20.0, the map of Cropwright's Map page) | BSD-3-Clause | ✓ Yes (this file) |
| OpenSeadragon (`openseadragon` 6.1.1, the deep-zoom viewer and compare view of Cropwright) | BSD-3-Clause | ✓ Yes, with its notice (this file) |
| Photo layout and UI helpers (`justified-layout` 4.1.0, `qrcode` 1.5.4, `svelte-dnd-action` 0.9.x, `thumbhash` 0.1.1, `virtua` 0.56.0; Cropwright frontend) | MIT | ✓ Yes (this file) |
| OpenStreetMap tiles (the default basemap of the Map page) | Data ODbL 1.0 (© OpenStreetMap contributors); the tile server's usage policy applies | ✓ Yes (this file) |
| Photo Sphere Viewer (`@photo-sphere-viewer/core` 5.15.1) and three.js, Cropwright frontend | MIT | ✓ Yes (this file) |
| SimpleWebAuthn browser package (`@simplewebauthn/browser` 14.0.0, Cropwright frontend) | MIT | ✓ Yes (this file) |
| Inter and JetBrains Mono (`@fontsource-variable/*` 5.3.0, Cropwright frontend) | OFL-1.1 | ✓ Yes (this file) |
| COCO 2017 (annotations) | CC BY 4.0 (COCO Consortium) | ✓ Yes (this file) |
| COCO 2017 (images) | Per-image Flickr license, filtered to BY/BY-SA/no-known/US-Gov | ✓ Yes (`ATTRIBUTION.csv` written alongside the fetched sample) |
| Open Images V7 (annotations) | CC BY 4.0 (Google LLC) | ✓ Yes (this file) |
| Open Images V7 (images) | Listed CC BY 2.0, verified per image | ✓ Yes (`ATTRIBUTION.csv` written alongside the fetched sample) |

### Other direct dependencies

Every other direct pin of `requirements.txt` and every entry of `engine/Cargo.toml` `[workspace.dependencies]`. All are used
unmodified, as installed packages or compiled crates, and all licences are compatible with AGPL-3.0-or-later. The versions are the
pins; `tests/release/test_attribution_covers_pins.py` fails when a row here differs from its pin.

| Package | Pin | License | Use |
|---|---|---|---|
| `aiohttp` (Python) | 3.14.5 | Apache-2.0 AND MIT | async HTTP client of the VLM and OpenTranscribe calls |
| `anyio` (Python) | 4.15.1 | MIT | async primitives under Starlette and httpx |
| `boto3` (Python) | 1.44.13 | Apache-2.0 | S3 storage and bucket sources |
| `botocore` (Python) | 1.44.13 | Apache-2.0 | boto3 core |
| `cryptography` (Python) | 50.0.2 | Apache-2.0 OR BSD-3-Clause | encryption of stored secrets, TLS and WebAuthn primitives |
| `dateparser` (Python) | 1.5.1 | BSD-3-Clause | dates typed in search words |
| `faiss-cpu` (Python) | 1.16.0 | MIT | in-memory nearest-neighbour search in research and bench tools |
| `fastapi` (Python) | 0.165.0 | MIT | the Python API framework |
| `ftfy` (Python) | 6.3.1 | Apache-2.0 | repair of broken text read from metadata |
| `google-auth` (Python) | 2.63.1 | Apache-2.0 | Google Calendar sign-in |
| `google-auth-oauthlib` (Python) | 1.5.0 | Apache-2.0 | Google Calendar OAuth flow |
| `googleapis-common-protos` (Python) | 1.76.0 | Apache-2.0 | `google.rpc` error details in the engine's Python client (`clients/python`); in no image |
| `gpxpy` (Python) | 1.6.2 | Apache-2.0 | GPS track files |
| `grpcio` (Python) | 1.84.0 | Apache-2.0 | the frame-engine and video-engine gRPC clients |
| `httpcore` (Python) | 1.0.9 | BSD-3-Clause | transport under httpx |
| `httpx` (Python) | 0.29.0 | BSD-3-Clause | HTTP client |
| `huggingface-hub` (Python) | 2.5.0 | Apache-2.0 | model downloads when a model is chosen |
| `imohash` (Python) | 1.1.0 | MIT | content keys of large files |
| `joblib` (Python) | 1.6.0 | BSD-3-Clause | parallel and cached numeric work |
| `lingua-language-detector` (Python) | 2.2.0 | Apache-2.0 | language of a search sentence |
| `oauthlib` (Python) | 4.0.1 | BSD-3-Clause | OAuth flows of single sign-on and Google Calendar |
| `prometheus-client` (Python) | 0.26.0 | Apache-2.0 AND BSD-2-Clause | metrics endpoint |
| `protobuf` (Python) | 6.33.6 | BSD-3-Clause | the frame-engine and video-engine messages |
| `psutil` (Python) | 7.2.2 | BSD-3-Clause | host memory and CPU readings for sizing |
| `pydantic-core` (Python) | 2.50.5 | MIT | the validation and JSON serializer core of Pydantic, used by the wire serializer |
| `pydantic-settings` (Python) | 2.16.3 | MIT | typed environment settings |
| `python-dotenv` (Python) | 1.2.4 | BSD-3-Clause | reads a 0.7.0 `.env` once during the settings import of an upgrade |
| `python-multipart` (Python) | 0.0.34 | Apache-2.0 | multipart upload parsing |
| `pytz` (Python) | 2026.6 | MIT | time zones |
| `pyyaml` (Python) | 6.0.4 | MIT | YAML configuration files |
| `rapidfuzz` (Python) | 3.14.6 | MIT | fuzzy text matching for plate and place text |
| `redis` (Python) | 8.2.0 | MIT | the Valkey client (Celery, leases, events) |
| `regex` (Python) | 2026.11.25 | Apache-2.0 AND CNRI-Python | text patterns beyond the standard library |
| `scikit-learn` (Python) | 1.9.1 | BSD-3-Clause | clustering and metrics |
| `starlette` (Python) | 1.10.0 | BSD-3-Clause | the ASGI toolkit under FastAPI |
| `structlog` (Python) | 26.1.0 | MIT OR Apache-2.0 | structured logs |
| `tenacity` (Python) | 9.2.1 | Apache-2.0 | retries |
| `tqdm` (Python) | 4.70.1 | MPL-2.0 AND MIT | progress bars of the command-line tools, used unmodified |
| `transformers` (Python) | 5.25.0 | Apache-2.0 | tokenizers and model loading in the ML image |
| `tritonclient` (Python) | 2.75.0 | BSD-3-Clause | the KServe v2 gRPC client of the frame engine |
| `tzlocal` (Python) | 5.4.5 | MIT | the host time zone |
| `umap-learn` (Python) | 0.6.0 | BSD-3-Clause | 2-D embedding maps of the workspace |
| `uvicorn` (Python) | 0.55.0 | BSD-3-Clause | the ASGI server |
| `axum` (Rust) | 0.8.9 | MIT | HTTP server of the Rust front |
| `base64` (Rust) | 0.23.1 | MIT OR Apache-2.0 | base64 text |
| `bytemuck` (Rust) | 1.25.2 | Zlib OR Apache-2.0 OR MIT | reading tensor bytes as numbers in place |
| `clap` (Rust) | 4.6.10 | MIT OR Apache-2.0 | command lines of the Rust tools |
| `crc32fast` (Rust) | 1.5.6 | MIT OR Apache-2.0 | checksums |
| `crossbeam-channel` (Rust) | 0.5.17 | MIT OR Apache-2.0 | channels between engine threads |
| `deadpool-postgres` (Rust) | 0.14.2 | MIT OR Apache-2.0 | the Rust front's database pool |
| `fastrand` (Rust) | 2.5.0 | Apache-2.0 OR MIT | jitter |
| `futures-util` (Rust) | 0.3.34 | MIT OR Apache-2.0 | async streams |
| `http-body-util` (Rust) | 0.1.5 | MIT | HTTP bodies |
| `hyper` (Rust) | 1.13.0 | MIT | HTTP implementation under axum and reqwest |
| `hyper-util` (Rust) | 0.1.21 | MIT | hyper helpers |
| `ipnet` (Rust) | 2.12.2 | MIT OR Apache-2.0 | trusted address ranges |
| `jni` (Rust) | 0.22.4 | MIT OR Apache-2.0 | Java calls of the Android core |
| `libtest-mimic` (Rust) | 0.8.2 | MIT/Apache-2.0 | test harness of the parity tests |
| `murmur3` (Rust) | 0.5.2 | MIT/Apache-2.0 | hash of the near-duplicate keys |
| `nvml-wrapper` (Rust) | 0.13.0 | MIT OR Apache-2.0 | GPU memory readings |
| `object-store` (Rust) | 0.14.2 | MIT/Apache-2.0 | S3 and local object storage |
| `png` (Rust) | 0.18.1 | MIT OR Apache-2.0 | PNG decode and encode |
| `proptest` (Rust) | 1.12.0 | MIT OR Apache-2.0 | property tests |
| `prost` (Rust) | 0.14.6 | Apache-2.0 | protobuf messages |
| `prost-types` (Rust) | 0.14.6 | Apache-2.0 | protobuf well-known types of the engine's contract |
| `protox` (Rust) | 0.10.0 | MIT OR Apache-2.0 | protobuf compiler for the build |
| `rcgen` (Rust) | 0.14.10 | MIT OR Apache-2.0 | test certificates |
| `reqwest` (Rust) | 0.13.5 | MIT OR Apache-2.0 | HTTP client |
| `rustix` (Rust) | 1.1.6 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | system calls |
| `schemars` (Rust) | 1.2.3 | MIT | JSON schemas of the wire contracts |
| `serde` (Rust) | 1.0.230 | MIT OR Apache-2.0 | serialisation |
| `serde-json` (Rust) | 1.0.157 | MIT OR Apache-2.0 | JSON |
| `sha2` (Rust) | 0.11.3 | MIT OR Apache-2.0 | SHA-256 digests |
| `subtle` (Rust) | 2.6.1 | BSD-3-Clause | constant-time comparison of the engine's client secrets |
| `tempfile` (Rust) | 3.27.0 | MIT OR Apache-2.0 | temporary files |
| `testcontainers-modules` (Rust) | 0.15.0 | MIT | database containers in tests only |
| `thiserror` (Rust) | 2.0.21 | MIT OR Apache-2.0 | error types |
| `thumbhash` (Rust) | 0.1.0 | MIT | the image placeholder hash |
| `tiff` (Rust) | 0.11.3 | MIT | TIFF decode |
| `tokio` (Rust) | 1.54.1 | MIT | async runtime |
| `tokio-postgres` (Rust) | 0.7.18 | MIT OR Apache-2.0 | PostgreSQL client |
| `tokio-postgres-rustls` (Rust) | 0.14.0 | MIT | TLS for the PostgreSQL client |
| `tokio-rustls` (Rust) | 0.26.6 | MIT OR Apache-2.0 | TLS streams |
| `tokio-stream` (Rust) | 0.1.19 | MIT | async streams |
| `tokio-util` (Rust) | 0.7.20 | MIT | async helpers |
| `tonic` (Rust) | 0.14.9 | MIT | gRPC |
| `tonic-prost` (Rust) | 0.14.9 | MIT | gRPC messages |
| `tonic-prost-build` (Rust) | 0.14.9 | MIT | gRPC code generation for the build |
| `tonic-types` (Rust) | 0.14.9 | MIT | the reason and retry details of a gRPC refusal |
| `tower` (Rust) | 0.5.3 | MIT | service layers |
| `tower-http` (Rust) | 0.7.1 | MIT | HTTP middleware |
| `tracing` (Rust) | 0.1.44 | MIT | structured logs |
| `tracing-subscriber` (Rust) | 0.3.23 | MIT | log output |
| `unicode-general-category` (Rust) | 1.1.0 | Apache-2.0 | character classes of text normalisation |
| `uuid` (Rust) | 1.29.3 | Apache-2.0 OR MIT | public ids |
| `x509-cert` (Rust) | 0.2.5 | Apache-2.0 OR MIT | certificate reading |
| `zune-jpeg` (Rust) | 0.5.15 | MIT OR Apache-2.0 OR Zlib | JPEG decode |

### Per-model weight-license summary (redistributable vs. user-fetched)

| Model (repository name) | Weights source | Weight license | Redistributable? |
|---|---|---|---|
| YOLO11s end2end (`yolov11_small_trt_end2end`) | Ultralytics release assets | AGPL-3.0 | Yes, under AGPL |
| YOLO26 (`yolo26_small_trt` / `yolo26_small_pose` from `yolo26s-pose.pt` / trainer base `yolo26s.pt`, `yolo26n.pt`) | Ultralytics | AGPL-3.0 | Yes, under AGPL |
| SCRFD-10G (`scrfd_10g_bnkps`), ArcFace w600k_r50 (`arcface_w600k_r50`) | InsightFace model zoo (`buffalo_l`) | Non-commercial research only | No — user downloads them |
| MobileCLIP2-S2 image/text | `apple/MobileCLIP2-S2` (HF) | `apple-amlr` | No — user downloads them |
| PE-Core-L14-336 (`pe_image_encoder`, text ONNX) | `facebook/PE-Core-L14-336` (HF, not gated) | Apache-2.0 | Yes |
| PE-Core-B16-224, S16-384, T16-384 (opt-in `pe_b16_crop_encoder`, `pe_b16_text_encoder`, `pe_s16_crop_encoder`, `pe_t16_crop_encoder`) | `facebook/PE-Core-B16-224`, `-S16-384`, `-T16-384` (HF, not gated) | Apache-2.0 | Yes |
| PP-OCRv6 det/rec (`paddleocr_det_trt_uint8`, `paddleocr_rec_trt_uint8`) | PaddleOCR (official PaddlePaddle ONNX exports) | Apache-2.0 | Yes |
| Plate detector (`plate_detector`, default install group `plate_detector`) | Trained by this project on Open Images V7 (images CC BY 2.0, annotations CC BY 4.0); base `yolo26n.pt` | AGPL-3.0, with the training images' `ATTRIBUTION.csv` and a model card released beside the weights if they are published | Not published; the user supplies it |
| Text reader for marked objects (`plate_reader`, default install group `plate_text`) | `cct-s-v2-global-model` of fast-plate-ocr 1.1.0 (https://github.com/ankandrew/fast-plate-ocr); weights from the release `arg-plates` of https://github.com/ankandrew/cnn-ocr-lp | Code MIT; the weights' licence and training data are not stated by the publisher (the release page credits a contributed dataset without terms) | Built by the default install from the publisher's weights, which the owner accepts as published (5 Dec 2026); their licence and training data remain unstated by the publisher. The cloud images carry it too |
| SAM 3 (segmenter) | `facebook/sam3` at a pinned revision (HF, gated; an unchanged ungated mirror exists); fetched by the installer against pinned SHA-256 values | SAM License | Yes, with the SAM License attached, but gated |
| VLM (labeling assist, BYO -- see `OP_VLM_URL`/`OP_VLM_MODEL`) | Whatever OpenAI-compatible model you configure | Depends on your chosen model/quant | Verify the model card you deploy |
| Local VLM catalog (`examples/vlm/catalog.tsv`, selected with `openprocessor vlm use`) | The catalog's `hf_repo` column | Each row's model card (the catalog marks which rows are tested) | Models are downloaded from their publisher at runtime, never redistributed here; check each model's license before use |

**Note:** The use of AGPL-3.0 licensed code (ultralytics fork) may impose obligations on derivative works. Consult the AGPL-3.0 license for details: https://www.gnu.org/licenses/agpl-3.0.en.html

---

## restic (backup engine)

### Repository Information

- **Repository:** https://github.com/restic/restic (release 0.20.0, https://restic.net/)
- **License:** BSD-2-Clause
- **Authors:** Alexander Neumann and the restic contributors

### Usage in This Project

- The `api` image carries restic built unmodified from the source tarball of the v0.20.0 tag (checked against a pinned SHA-256 when the image is built; the `restic-build` stage of the root `Dockerfile` uses a current Go toolchain and raises `golang.org/x/net` to v0.64.0 to clear published CVEs) at `/usr/local/bin/restic`. It is a separate program, started as a child process only by `src/clients/restic.py`; nothing links it and no restic source is copied into this repository.

---

## s6-overlay (process supervisor of the combined container)

### Repository Information

- **Repository:** https://github.com/just-containers/s6-overlay (release 3.2.3.2), which bundles skarnet.org's s6, s6-rc, s6-linux-init, execline and s6-portable-utils
- **License:** ISC (`COPYING` of the release; the bundled skarnet.org packages are ISC as well)
- **Authors:** Laurent Bercot (skarnet.org) and the just-containers contributors

### Usage in This Project

- The `api` image carries the unmodified release tarballs `s6-overlay-noarch.tar.xz` and `s6-overlay-x86_64.tar.xz` (each checked against its `.sha256` file of the release, pinned in the `Dockerfile`) under `/init`, `/command` and `/package`. They are used only when a compose file sets `entrypoint: ["/init"]` (the home layout's combined `api` container, which runs the Rust front, uvicorn, the Celery workers and the beat under it); a plain `docker run` of the image and every scale-layout container never start them. No s6 source is copied into this repository.

---

## Video set V (test data, not shipped in any image)

`scripts/datasets/video_set_v.py` builds the public video set used by the research runs and the gates of the video
chapter. Its manifest, `scripts/datasets/manifests/video_set_v.json`, lists the source, licence, author and SHA-256
of every file. No file of the set is in git or in any image. Only CC0, public-domain, CC BY and CC BY-SA files are
taken; non-commercial and no-derivatives files are refused by name.

| Source | Licence | Used for |
|---|---|---|
| Tears of Steel, Blender Foundation (https://mango.blender.org/), 1080p and English subtitles | CC BY 3.0 | people, speech and caption truth |
| Sintel, Blender Foundation (https://durian.blender.org/), 1080p and English subtitles | CC BY 3.0 | animation, caption truth |
| Netflix Open Content (https://opencontent.netflix.com/): Meridian, Chimera (Sparks when the bucket holds a video file) | CC BY 4.0, Netflix, Inc. | HDR10 excerpts |
| Jellyfin test videos (https://repo.jellyfin.org/test-videos/), courtesy of Gnattu | CC BY-SA 4.0 | codec matrix |
| GoPro gpmf-parser samples (https://github.com/gopro/gpmf-parser) | the repository's licence, Apache-2.0 or MIT; its page says nothing about the sample media | GPS tracks and decode rows only, never moment, people or text truth |
| Wikimedia Commons clips and stills (https://commons.wikimedia.org/) | per file: CC0, public domain, CC BY, CC BY-SA; the author and licence of each file are in the manifest | moments, people, text, motion and Live Photo files |
| LibriSpeech test-clean (https://www.openslr.org/12/), Panayotov et al. | CC BY 4.0 | clean speech with transcripts |

---

## Video engine (`engine/video_engine/`, `docker/video-engine/`)

The video engine is a separate program in its own container, reached over gRPC only. The image is
built on NVIDIA's DeepStream 9.2 container and is built locally and never pulled or pushed.

- **NVIDIA DeepStream SDK and container** (base image `ghcr.io/nvidia/deepstream:9.2-triton-multiarch`,
  pinned by digest in `docker/video-engine/Dockerfile`). Licences: the DeepStream container licence
  and the DeepStream SDK licence supplement, inside the image. Their terms bear on this tree: no
  benchmark or other competitive-analysis result about DeepStream is published here, and DeepStream
  may not be made subject to an open source licence. Code adapted from NVIDIA's DeepStream samples
  keeps NVIDIA's notice ("This software contains source code provided by NVIDIA Corporation.") or
  the header of the Apache-2.0 GitHub sources (https://github.com/NVIDIA/DeepStream).
- **NVIDIA multi-object tracker** (`libnvds_nvmultiobjecttracker.so` of the DeepStream 9.2 image, run by
  the `nvtracker` element): the video engine tracks faces and people with its NvDCF (without the ReID
  network) or NvSORT trackers, whichever the run note `docs/research/video_trackers.md` records. The
  library is part of the DeepStream SDK and falls under the same licences as the bullet above. The
  tracker configuration files are adapted from NVIDIA's sample files in the image (Apache-2.0, header
  kept). NVIDIA's ReIdentificationNet (NGC, its own model licence) is not used and not shipped; if a
  later decision adopts it, its licence is quoted here first.
- **gRPC C++ (grpc++ 1.51.1) and Protocol Buffers (3.21.12)**, from the Ubuntu 24.04 packages the base
  image carries: Apache-2.0 and BSD-3-Clause.
- **prometheus-cpp 1.0.2** (https://github.com/jupp0r/prometheus-cpp, MIT) and its web server
  **CivetWeb** (https://github.com/civetweb/civetweb, MIT), from the Ubuntu 24.04 packages
  `prometheus-cpp-dev` (build stage) and `libprometheus-cpp-core1.0` / `libprometheus-cpp-pull1.0`
  (runtime): the engine's `/metrics` endpoint.
- **GoogleTest 1.14.0** (https://github.com/google/googletest, BSD-3-Clause), from the Ubuntu 24.04
  package `libgtest-dev`: the build stage only, not in the runtime image.

---

## Tracker core (`engine/crates/gpu_track`)

The video engine's native tracker (plan `docs/design/v080_rust/00_plan.md` section 6.7) is written from published
documentation and papers; no DeepStream binary or source is read for it.

- **NVIDIA Gst-nvtracker documentation** (DeepStream 9.2 developer guide, https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html):
  the behaviour NvSORT and NvDCF are specified by (state estimator, cascaded data association, target management) and
  the configuration keys `crates/gpu_track/src/config/` reads. The shipped `tracker_nvdcf_perf.yml` is adapted from
  NVIDIA's sample file (Apache-2.0, header kept, see "Video engine" above). The tracker profiles' group files (`engine/crates/frame_engine/configs/tracker/{default,sort}_group.yml` and the research
  `groups_tuned_*.yml`) are copies of that file with the header kept; the sort copy sets `visualTrackerType: 0`, the research copies
  change the `StateEstimator` group only (DeepSORT's published noise weights 1/20 and 1/160, arXiv 1703.07402, as starting values).
- **SORT** (Bewley, Ge, Ott, Ramos and Upcroft, "Simple Online and Realtime Tracking", ICIP 2016, https://arxiv.org/abs/1602.00763)
  and **DeepSORT** (Wojke, Bewley and Paulus, "Simple Online and Realtime Tracking with a Deep Association Metric",
  ICIP 2017, https://arxiv.org/abs/1703.07402): the Kalman recursion and the cascade idea.
- **DeepSORT reference filter** (https://github.com/nwojke/deep_sort `deep_sort/kalman_filter.py` at commit
  `f08cf1dc470eeb1cd2add1cbf077d95ac6c48aab`, GPL-3.0, Copyright Nicolai Wojke): the height-proportional noise form and
  the aspect-ratio state of `crates/gpu_track/src/kalman.rs` follow the paper. The reference file is read, not copied; the
  oracle `crates/gpu_track/tests/fixtures/kalman_regular.json` holds numbers computed by `kalman_regular_gen.py`, a
  transcription of its equations, and no GPL code is in this tree.
- **trackforge 0.5.1** (https://github.com/onuralpszr/trackforge, MIT, Copyright Onuralp Sezer): the starting-point
  candidate of the plan. Its `utils/kalman.rs` and `utils/assignment.rs` were read as references (its state is
  DeepSORT's `{x, y, a, h}` and its matcher takes costs, where the documentation's state is `{x, y, w, h, dx, dy}` and
  its matcher takes scores); **no trackforge code is copied** into this tree.
- **ultralytics/inference trackers** (https://github.com/ultralytics/inference, AGPL-3.0): the other candidate of the
  plan. AGPL-3.0 is compatible with this repository's licence; they were not used and nothing from them is copied.
- **nalgebra 0.35.0** (https://nalgebra.org, Apache-2.0): fixed-size matrices of the Kalman filter; a dependency, not
  vendored.
- **NVIDIA Gst-nvtracker documentation, ReID** (the same page, DeepStream 9.2: "Object Re-ID", "Model Inference" and
  "Trajectory Management" key tables, the NvDeepSORT data-associator rows and the Re-ID Feature Output section): the
  `ReID` and `TrajectoryManagement` keys of `crates/gpu_track/src/config/reid.rs` and `trajectory.rs`, the maximum
  cosine similarity of a target's gallery, and the per-object feature output of `sort.rs`. The three files of
  `crates/gpu_track/tests/fixtures/nvidia/` list key names and values as the page shows them; they are written from the
  page, not copied from the SDK's sample files.
- **ByteTrack** (Zhang, Sun, Jiang, Yu, Weng, Yuan, Luo, Liu and Wang, "ByteTrack: Multi-Object Tracking by Associating
  Every Detection Box", ECCV 2022, https://arxiv.org/abs/2110.06864; https://github.com/ifzhang/ByteTrack, MIT, Copyright
  (c) 2021 Yifu Zhang, commit `d1bf0191adff59bc8fcfeaa0b33d3d1642552a99`): the two-pass association, the `fuse_score`
  cost, the cost limits and the lifecycle rules of `crates/gpu_track/src/modes/` (`bytetrack.rs`, `two_stage.rs`), ported
  with the changes stated in the module headers (filter, lifecycle and association on this crate's parts). The reference's
  MIT notice is kept here.
- **BoT-SORT** (Aharon, Orfaig and Bobrovsky, "BoT-SORT: Robust Associations Multi-Pedestrian Tracking",
  https://arxiv.org/abs/2206.14651; https://github.com/NirAharon/BoT-SORT, MIT, Copyright (c) 2022 Nir Aharon, commit
  `251985436d6712aaf682aaaf5f71edb4987224bd`): the fused overlap and appearance cost, its two gates and the moving-average
  feature of `crates/gpu_track/src/modes/botsort.rs`, ported with the changes stated in its header.
- **Gst-nvtracker NvDeepSORT** (documentation above) and the DeepSORT paper: the Mahalanobis gate and the appearance
  term of `crates/gpu_track/src/modes/deepsort.rs`, written from the published equations; the DeepSORT reference code
  (GPL-3.0) is not read or copied.
- **NVIDIA Gst-nvtracker documentation, target re-association** (the same page, DeepStream 9.2: "Target Re-Association"
  with its five steps, the Trajectory Management key table and the NvDCF accuracy sample's values, read 12 Dec 2026) and
  **OC-SORT** (Cao, Pang, Weng, Khirodkar and Kitani, "Observation-Centric SORT: Rethinking SORT for Robust
  Multi-Object Tracking", CVPR 2023, https://arxiv.org/abs/2203.14360; the idea of a projected path compared with later
  boxes only, no code read or copied): `crates/gpu_track/src/reassoc.rs`, written from the step and key meanings; the
  profiles under `scripts/research/video/tracker_profiles/` start from the sample's values.
- **pathfinding 4.17.0** (https://github.com/evenfurther/pathfinding, Apache-2.0 OR MIT, Copyright Samuel Tardieu):
  the Kuhn-Munkres solver behind `crates/gpu_track/src/lap.rs`, the linear assignment of the ByteTrack and BoT-SORT
  modes; a dependency, not vendored. Its own dependencies added to the build are `deprecate-until` (MIT OR Apache-2.0);
  `indexmap`, `num-traits`, `rustc-hash` and `thiserror` were already there.

### The visual tracker (`gpu_track::dcf`, area `track`)

Written from the published documentation and papers below; no code is copied and no DeepStream binary or source is read.

- **NVIDIA Gst-nvtracker documentation**, "NvDCF Visual Tracker" and "Visual Tracker Configuration Keys" (DeepStream 9.2):
  the search-region rule, the feature channel counts (10 colour, 18 gradient), the window focus offset, the
  learning-rate, channel-weight and desired-response keys, and the use of the response map as visual similarity.
- **MOSSE** (Bolme, Beveridge, Draper and Lui, "Visual Object Tracking using Adaptive Correlation Filters", CVPR 2010):
  the correlation filter learned in the Fourier domain as moving averages of `Y * conj(X)` and `X * conj(X)`.
- **Colour attributes** (Danelljan, Shahbaz Khan, Felsberg and van de Weijer, "Adaptive Color Attributes for Real-Time
  Visual Tracking", CVPR 2014) and **KCF** (Henriques, Caseiro, Martins and Batista, "High-Speed Tracking with Kernelized
  Correlation Filters", TPAMI 2015): multi-channel correlation filters on colour-name and HOG features. The colour-name
  lookup table of the first is not used (the tables NVIDIA's tracker uses are not published); ten soft colour
  memberships on fixed RGB prototypes stand in, and the gradient channels are half-wave rectified directional derivatives.
- **CSR-DCF** (Lukezic, Vojir, Cehovin Zajc, Matas and Kristan, "Discriminative Correlation Filter with Channel and
  Spatial Reliability", CVPR 2017): per-channel reliability weights, here the channel's response at the learned patch.

---

## JNA (Java Native Access)

The Android app loads the phone core's shared library through **JNA** (https://github.com/java-native-access/jna),
the library UniFFI's Kotlin bindings are built on. JNA is dual-licensed under LGPL-2.1-or-later and
Apache-2.0; this project uses it under Apache-2.0 as the unmodified `net.java.dev.jna:jna` AAR. Its
`jnidispatch` is 16 KB page aligned from release 5.17.0.

## rustls-platform-verifier

The phone core checks server certificates on Android with the system's trust manager through
**rustls-platform-verifier** (https://github.com/rustls/rustls-platform-verifier, Apache-2.0 or MIT):
the Rust crate, and the unmodified Kotlin component `org.rustls:rustls-platform-verifier` from the
project's Maven archive at the version of the crate in `engine/Cargo.lock`.

## tusd

The phone upload service runs **tusd 2.10.4** (https://github.com/tus/tusd, MIT), the tus project's reference
server, from the unmodified `tusproject/tusd` image pinned by digest in `docker-compose.yml`.

## UniFFI

The phone core's Swift and Kotlin bindings are generated by **UniFFI 0.33.0** (https://github.com/mozilla/uniffi-rs,
MPL-2.0), used unmodified as a Rust dependency of `engine/crates/op_phone_ffi`. The generated binding files are build
output and are not committed.

## rusqlite and SQLite

The phone core keeps its state in SQLite through **rusqlite 0.43.0** (https://github.com/rusqlite/rusqlite, MIT)
with the `bundled` feature, which compiles **SQLite** (https://sqlite.org, public domain) from the source in
`libsqlite3-sys` 0.40.0 (MIT). The phone core's resumable-upload client is **tus-uploader 0.1.0**
(https://crates.io/crates/tus-uploader, MIT OR Apache-2.0), used under MIT.

## fastlane

The phone apps are released with **fastlane 2.242.0** (https://github.com/fastlane/fastlane, MIT), pinned in
`phone/ios/Gemfile.lock` and `phone/android/Gemfile.lock`. It is a developer tool: it is not in any image or app.

---

## MP4 track reader (`engine/crates/op_media`, video)

### Repository Information

- **Crate (exact pin, `engine/Cargo.toml`):** `mp4-atom` 0.17.1 (https://github.com/kixelated/mp4-atom, https://docs.rs/mp4-atom/0.17.1/mp4_atom/)
- **License:** MIT OR Apache-2.0, used under MIT.

### Usage in This Project

- `engine/crates/op_media/src/tracks/` reads the boxes of an MP4 or MOV file's first video sample entry (the `avcC`, `hvcC` or `av1C` codec configuration and the `colr` boxes) and its start time, walking the top-level atoms by their headers so a large `mdat` is never loaded. The crate is not vendored or modified; decoding a frame is the video engine's (DeepStream), not this crate's.

---

## WebM and Matroska reader (`engine/crates/gpu_video`, video)

### Repository Information

- **Crate (exact pin, `engine/Cargo.toml`):** `matroska-demuxer` 0.8.1 (https://docs.rs/matroska-demuxer/0.8.1/matroska_demuxer/)
- **License:** Zlib OR MIT OR Apache-2.0, used under MIT.

### Usage in This Project

- `engine/crates/gpu_video/src/matroska.rs` reads the first video track of a WebM or Matroska file into decoder packets in decode order and seeks to the key frame at or before a time. The crate is not vendored or modified; the codec records (`avcC`, `hvcC`, `av1C`) and the packet framing are this project's.

---

## Caption files (Python package of video)

### Repository Information

- **Package (exact pin, `requirements.txt` and `pyproject.toml`):** `webvtt-py` 0.8.0 (https://github.com/glut23/webvtt-py, https://webvtt-py.readthedocs.io/en/latest/)
- **License:** MIT.

### Usage in This Project

- `src/domain/webvtt.py` reads an SRT or WebVTT caption file with `WebVTT.from_buffer` and writes WebVTT; this project adds only the size and cue bounds and the refusals. It is not vendored or modified.

---

## NVDEC bindings (`engine/crates/gpu_video`)

`crates/gpu_video/src/ffi.rs` declares the structs and entry points of `libnvcuvid`, the NVDEC decoder of the NVIDIA
driver, which the crate opens at run time (`libloading`) and never links or ships.

- **NVIDIA Video Codec SDK 12.1 headers** (`cuviddec.h`, `nvcuvid.h`; https://developer.nvidia.com/video-codec-sdk;
  copy read from the `nvidia-video-codec-sdk` 0.4.0 crate, MIT, Copyright 2023 Viliam Vadocz, which vendors them): the
  headers carry the MIT licence, "Copyright (c) 2010-2023 NVIDIA Corporation. Permission is hereby granted, free of
  charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish,
  distribute, sublicense, and/or sell copies of the Software ...". The struct layouts and signatures are written out
  by hand from them (a subset; the codec-specific picture parameters stay opaque); no header file is copied. The
  struct sizes are pinned by a unit test against the sizes bindgen derived in that crate.
- **mp4-atom 0.17.1** (https://github.com/kixelated/mp4-atom, MIT OR Apache-2.0): reads the MP4 and MOV sample tables;
  a dependency, not vendored.

---

## MediaPipe Face Landmarker (FaceMesh V2 and Blendshape V2, eyes closed and smile)

### Repository Information

- **Bundle (Google's own storage, never a mirror):** https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task (3,758,596 bytes, SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`, pinned in `export/weights/face_landmarker.py`)
- **Members read:** `face_landmarks_detector.tflite` (SHA-256 `c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5`) and `face_blendshapes.tflite` (SHA-256 `4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082`); the bundle's BlazeFace detector is not used
- **Model cards:** "MediaPipe Face Mesh V2", https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf (SHA-256 `c6add060f4ebfb37b2690136b6c711c7e5fcb7038baa2649ae3338b83979565a`), and "Blendshape V2", https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf (SHA-256 `c8e9cf60a39998f4b341740623917590e050d1c97004e2de4568d84e026445ae`)
- **License:** both cards state "LICENSED UNDER Apache License, Version 2.0" (Apache-2.0). The litert-community card (https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) cites the same PDFs.
- **Names and landmark subset:** the 52 blendshape names and the 146-point input subset are copied from MediaPipe's `mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc` at tag v1.3.0 (commit `dd1d0716a979cc3c94803df6c65c0cde3c53726e`, Apache-2.0)
- **Limits (model cards):** not for human life-critical decisions; the blendshapes provide no facial recognition or identification and store no unique face representation; faces turned more than 80 degrees away, less than half visible, or too small for the 256 x 256 crop are outside the model's range

### Usage in This Project

- `export/weights/face_landmarker.py` downloads the bundle at install time (it is not republished), checks the pins, and converts the two members to `facemesh_v2` and `blendshape_v2` (FP32 safetensors plus `model.json`), verified against the LiteRT interpreter. Only expression scores are used; face identity stays with ArcFace, under the same faces switch.

---

## LiteRT and FlatBuffers (Python packages of the export image)

### Repository Information

- **Packages (exact pins, `requirements-export.txt`, `requirements-test.txt` and the `export` extra of `pyproject.toml`):** `ai-edge-litert` 2.4.1 (https://pypi.org/project/ai-edge-litert/, https://github.com/google-ai-edge/LiteRT) and `flatbuffers` 25.12.19 (https://github.com/google/flatbuffers)
- **Licenses:** both Apache-2.0.

### Usage in This Project

- `export/weights/tflite_graph.py` reads a `.tflite` model through LiteRT's generated reader of the TFLite schema (`ai_edge_litert.schema_py_generated`); `export/weights/face_landmarker.py` uses `ai_edge_litert.interpreter.Interpreter` as the numeric reference of the conversion. Export image and tests only; neither package is vendored, modified or shipped in a serving image.

---

## Contact and Questions

For questions about attribution or licensing:

1. Consult the original repository licenses linked above
2. For fork-specific questions, contact the fork maintainer: https://github.com/levipereira

---

**Last Updated:** December 2026

---

## Immich (design references, no code copied)

**Immich** (https://github.com/immich-app/immich, AGPL-3.0) is read as a design reference in three places; none of its
code is copied or vendored:

- `frontend/src/lib/components/library/TimelineScrubber.svelte`: the spacing rules of the timeline scrubber marks
  (`web/src/lib/components/timeline/Scrubber.svelte`, read at commit a51a43856); the component is written here.
- `src/domain/vector_index.py`, `src/domain/embedding_spaces.py`, `src/services/periodic/embedding_backfill.py`: the list
  count, slack factor and probe share of the VectorChord index (`server/src/repositories/database.repository.ts`),
  adopted as the sizing rule (with the VectorChord documentation as the other reference).
- `src/services/phone/feed.py`, `src/services/phone/shared.py`, `src/services/models/idle_unload.py`: the sync-stream and
  model-idle-time ideas, implemented on this product's own event log and model residency.

The `immich` import kind (`scripts/library/import_immich.py`) reads an Immich library through its public API; it names
Immich because it states the data source.

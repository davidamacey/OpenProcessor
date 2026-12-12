# Phone on-device processing (after 0.8.0)

Status: **plan only, after 0.8.0.** The 0.8.0 scope is frozen; nothing here is built in 0.8.0 except the privacy fixes
of lane P0 (section 9), which correct a feature already shipped and may land as fixes. Written 12 Dec 2026 from a read
of the code on `int/v080` and Apple's and Google's official documentation (read the same day; links in section 3).
A fresh implementation agent runs it from this file plus the files it names. Find code by symbol; line numbers drift.

Marks: **[E]** read in the code, **[D]** read in official documentation (link given), **[P]** this plan's design,
**[unverified]** not confirmed in an official page; a lane confirms it before relying on it.

## 1. The user's job

A person backs up a phone to their own library. The library then finds the objects, reads text, groups faces and
embeds every photo so it can be searched and labelled cluster by cluster. Today all of that waits for the server's GPU
queue. The phone already holds the photo and Apple's on-device models, and it is plugged in and idle every night.

The goal: **the phone does the work it does well, in the background, like the Photos app does, and sends the results
with the backup; the server takes what is good enough and does the rest.** The person sees text, faces and labels as
soon as a photo lands, a small server (the `tiny` footprint, which already defers faces and text to a follow-up) gets
through a large phone library sooner, and nothing the phone sends can overrule a person's decision or a server result
the person relies on.

## 2. What exists today (built in chapter 17) [E]

Keep it; this plan extends it. Do not build a second path.

| Part | Where | What it does |
|---|---|---|
| Reader | `phone/ios/Cropwright/Hints/HintReader.swift` | Swift Vision API (iOS 18): `RecognizeTextRequest`, `ClassifyImageRequest`, `DetectFaceCaptureQualityRequest` (best face score only, no boxes), `CalculateImageAestheticsScoresRequest` on a 1280 px picture from `PHImageManager`, no iCloud fetch |
| Run | `phone/ios/Cropwright/Hints/HintRun.swift`, `HintTask.swift` | backed-up photos not yet read, oldest first, 100 per run, inside a `BGProcessingTask` that requires power and a network (`Backup/BackgroundTasks.swift`, identifier `.phone.read`) |
| Core queue | `engine/crates/op_phone_core/src/hints.rs`, `wire_hints.rs`, `store/hints` | checks bounds, keeps readings until the network allows, batches of 200 |
| Route | `POST /curation/projects/{project}/library/phone/hints` (`src/routers/curation/phone.py`, `src/services/phone/hints.py`) | keyed by the photo's `image_id` (content-derived; the phone has it from the upload answer); a photo outside the phone's view is dropped and counted; 409 `hints_off` while `OP_PHONE_HINTS` is false |
| Store | table `phone_hints` (`src/db/models/phone.py` `PhoneHint`, repo `src/db/repos/phone_hints.py`, migration `0048_phone_features`) | one row per photo and kind (`text`, `labels`, `quality`, `aesthetics`), JSON payload at most 32 KB, cascades with the photo, in the erase catalogue (`src/services/erasure/catalogue.py`) |
| Served | `phone_hints` in the photo detail (`src/services/library/photo_detail.py`) | shown after the server's values, never merged, never searched |
| Title drafts | `phone/ios/Cropwright/Titles/TitleDrafter.swift`, `src/services/phone/titles.py` | Foundation Models (iOS 26) drafts a memory title from facts as words; kept as `offered` until the person uses it; `OP_PHONE_TITLE_DRAFTS` (off by default) |
| Evaluation | `scripts/bench/_phone_rows_hints.py` (row `hints` of `scripts/bench/phone_eval.py`) | proves hints never change a server value |
| Android | `phone/android/` | no reader yet (ML Kit is used only for the QR code) |

**Findings in the shipped feature (fix in lane P0):**

1. `hints.store` keeps a `quality` hint (a face score) for a library with faces off; the photo detail serves it
   regardless (`served_hints` is called unconditionally).
2. The faces purge (`faces_all`, `src/db/repos/erasure_purges.py`) and the text purge (`text_all`) delete `faces` and
   `text_lines` rows but not the phone's `quality` and `text` hints of the same photos.
3. Phone text is served while the library's plate-text mode is `off` (`src/config/plate_text.py`), with no check for
   text inside a plate box.

## 3. Verified platform facts

Availability is the minimum OS on the page. The app's deployment target is iOS 18.0 (`phone/ios/project.yml`), so
everything at iOS 18 needs no check and anything later needs `#available`.

| Capability | API | Min OS | Source |
|---|---|---|---|
| Text lines with boxes, languages, language correction, minimum text height | `RecognizeTextRequest` | iOS 18 | [D](https://developer.apple.com/documentation/vision/recognizetextrequest) |
| Document structure (words, lines, paragraphs, tables, lists, barcodes) | `RecognizeDocumentsRequest` | iOS 26 | [D](https://developer.apple.com/documentation/vision/recognizedocumentsrequest) |
| Face boxes | `DetectFaceRectanglesRequest` | iOS 18 | [D](https://developer.apple.com/documentation/vision/detectfacerectanglesrequest) |
| Face landmarks (eyes, mouth, ...); **no eye-open or smile output** is documented | `DetectFaceLandmarksRequest` | iOS 18 | [D](https://developer.apple.com/documentation/vision/detectfacelandmarksrequest) |
| Face capture quality 0 to 1 per face | `DetectFaceCaptureQualityRequest` | iOS 18 | [D](https://developer.apple.com/documentation/vision/detectfacecapturequalityrequest) |
| Scene labels; label set in `supportedIdentifiers`, versioned by `revision` | `ClassifyImageRequest` | iOS 18 | [D](https://developer.apple.com/documentation/vision/classifyimagerequest) |
| Aesthetics `overallScore` and `isUtility` ("not necessarily of poor quality, but may not have memorable content") | `CalculateImageAestheticsScoresRequest` | iOS 18 | [D](https://developer.apple.com/documentation/vision/imageaestheticsscoresobservation); range -1 to 1 from WWDC24 session 10163 (the page gives none) |
| Lens smudge confidence 0 to 1 (A14 or M1 and later; motion blur can read as smudge) | `DetectLensSmudgeRequest` | iOS 26 | [D](https://developer.apple.com/documentation/vision/detectlenssmudgerequest) |
| People boxes, animal boxes | `DetectHumanRectanglesRequest`, `RecognizeAnimalsRequest` | iOS 18 | [D](https://developer.apple.com/documentation/vision/detecthumanrectanglesrequest), [D](https://developer.apple.com/documentation/vision/recognizeanimalsrequest) |
| Generic image feature print (not comparable with any server space) | `GenerateImageFeaturePrintRequest` | iOS 18 | [D](https://developer.apple.com/documentation/vision/generateimagefeatureprintrequest) |
| Asset facts: `mediaSubtypes` (incl. `photoScreenshot`, `photoDepthEffect`, `photoPanorama`), `burstIdentifier`, `isFavorite`, `isHidden`, `location`, dates, `playbackVariation` | `PHAsset`, `PHAssetMediaSubtype` | iOS 8 | [D](https://developer.apple.com/documentation/photos/phasset), [D](https://developer.apple.com/documentation/photos/phassetmediasubtype) |
| Extended facts: `caption`, `keywords`, `originalFilename`, `timeZone` (prefetch with `PHFetchOptions.prefetchAssetExtendedMetadata`) | `PHAssetExtendedMetadata` | iOS 27 | [D](https://developer.apple.com/documentation/photos/phassetextendedmetadata); whether `caption` is only the person's own text or can be system-made is **[unverified]** |
| The Photos app's own analysis (people, faces, scenes, memories) | none | | the `PHAsset` page lists no property for it [D]; treat it as not exposed |
| Change history with a token | `PHPersistentChange` | iOS 16 | [D](https://developer.apple.com/documentation/photos/phpersistentchange) (already used by the backup) |
| Deferred work, minutes long, with `requiresExternalPower` and `requiresNetworkConnectivity` | `BGProcessingTaskRequest` | iOS 13 | [D](https://developer.apple.com/documentation/backgroundtasks/bgprocessingtaskrequest) |
| Long work that **must start from a person's action** (Live Activity, cancellable; GPU needs an entitlement) | `BGContinuedProcessingTask` | iOS 26 | [D](https://developer.apple.com/documentation/backgroundtasks/performing-long-running-tasks-on-ios-and-ipados) |
| Thermal state | `ProcessInfo.thermalState` | iOS 11 | [D](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.property) |
| Core ML compute units (`cpuAndNeuralEngine`, `all`, ...) | `MLComputeUnits` | iOS 12 | [D](https://developer.apple.com/documentation/coreml/mlcomputeunits) |
| Download and compile a model on the device | `MLModel.compileModel(at:)` | | [D](https://developer.apple.com/documentation/coreml/downloading-and-compiling-a-model-on-the-user-s-device); the synchronous form is marked deprecated, the replacement name is **[unverified]** |
| Model conversion runs on Linux; `predict()` needs macOS | coremltools | | [D](https://apple.github.io/coremltools/docs-guides/source/model-prediction.html) |
| On-device LLM, text in, guided generation (`@Generable`); unavailable reasons `deviceNotEligible`, `appleIntelligenceNotEnabled`, `modelNotReady`; use cases `general`, `contentTagging` | `LanguageModelSession`, `SystemLanguageModel` | iOS 26 | [D](https://developer.apple.com/documentation/foundationmodels/systemlanguagemodel) |
| **Image input** to the on-device model | `Attachment` in a `Prompt` | iOS 27 | [D](https://developer.apple.com/documentation/foundationmodels/attachment), [D](https://developer.apple.com/documentation/foundationmodels/analyzing-images-with-multimodal-prompting), WWDC26 session 237 |
| Apple's server model (data leaves the device; managed entitlement) | `PrivateCloudComputeLanguageModel` | iOS 27 | [D](https://developer.apple.com/documentation/foundationmodels/privatecloudcomputelanguagemodel) |
| MobileCLIP2-S2 weights: Apple ML Research licence (`apple-amlr`), research only, not redistributable; no Core ML release of MobileCLIP2 (the Core ML repository holds MobileCLIP v1 S0 to B under `apple-ascl`) | | | [model card](https://huggingface.co/apple/MobileCLIP2-S2), [Core ML v1](https://huggingface.co/apple/coreml-mobileclip), `ATTRIBUTION.md` |

## 4. What runs on the phone, and when [P]

- **When.** The existing processing task (`.phone.read`): power and network required. Add: stop at
  `ProcessInfo.thermalState` `serious` or above, and skip a run in Low Power Mode. Honour the backup's "Wi-Fi only"
  switch for sending (the core already holds readings offline). "Back up now" stays an upload only: Apple's page says
  a continued processing task serves a person's action, and reading would slow the backup the person is waiting for.
- **What first.** Newest backed-up photos first (the person looks at those), then the rest oldest first. Today's run
  is oldest first: change the order of the core's `uploaded_assets` read
  (`engine/crates/op_phone_core/src/store/hint_assets.rs`) to a keyset on the backup time.
- **Budget.** Keep a per-run photo cap (100 today) and add a per-run time cap (the task's expiration handler already
  cancels). Lane P8 measures per-photo time and energy and sets both caps from the numbers.
- **The person's switch.** Settings, "Read photos on this iPhone" (on by default, as `OP_PHONE_HINTS` is on by
  default), with one line on what it does. Off means nothing is read and nothing is sent.
- **Picture size.** 1280 px long side today. Text and vectors need their own size (section 5); read the picture once
  per photo at the largest size a stage needs and let Vision scale.

## 5. Per-stage table [P]

"Hint" = stored in `phone_hints`, shown as "from your phone", never searched, replaced by the server. "Accept" = written
as a machine result in the server's own tables, so search, filters and memories use it, under the policy of section 7.2.
No stage is "accept" by default until its bar in section 8 has passed.

| Stage | Phone source | Server today | Policy | Why |
|---|---|---|---|---|
| Whole-photo text | `RecognizeTextRequest` (accurate level); `RecognizeDocumentsRequest` on iOS 26 for photos the aesthetics `isUtility` flag or a text-dense first pass marks as documents | PP-OCR (`text_reader` analyser, `text_lines`) | hint; **accept candidate** | The most likely gain: text is searchable before the server reads it, and a `tiny` library may keep it |
| Face boxes and quality | `DetectFaceRectanglesRequest` + `DetectFaceCaptureQualityRequest` (per face, not only the best) | SCRFD boxes, ArcFace vectors, `faces` | hint only | Orders the faces follow-up (photos with faces first). The server must still detect and align with its own landmarks for the identity vector; see section 7.5 |
| Eyes closed, smile | none: Vision documents no such output | plan 17 adds them on the server ([17_culling_and_photo_quality_plan.md](v080_rust/17_culling_and_photo_quality_plan.md)) | not sent | Nothing to send. Android's ML Kit has them (section 10) |
| Scene labels | `ClassifyImageRequest`, pinned `revision` | none of this kind (the detector labels objects; meanings come from the encoder) | hint only; owner question 2 | Apple's taxonomy is not the user's classes; showing it is fine, searching by it is a new feature |
| Aesthetics, utility | `CalculateImageAestheticsScoresRequest` | memories and stacks use their own signals | hint; **accept candidate for `isUtility`** as a fifth utility rule beside `src/domain/utility_metadata.py` | Keeps receipts and screenshots out of memories sooner |
| Lens smudge | `DetectLensSmudgeRequest` (iOS 26) | plan 17 sharpness | hint only | A culling clue; the server's own sharpness decides |
| People and animal boxes | Vision requests above | the library's detector | not sent | The detector the person chose finds the objects; a second detector's boxes would be a second, unasked class scheme |
| Frame vector | MobileCLIP2-S2 image tower in Core ML, served by the person's own server (section 7.4) | the library's encoder (`pe` or `mobileclip`, `src/services/core_encoder.py`) | **accept** only for an exact match (section 7.4), else dropped and counted | Embedding is the largest per-photo GPU cost the phone can take over; PE-Core L/14-336 is not offered on the phone (size), so a PE library gets no phone vectors |
| Box and face vectors | none | crop encoder, ArcFace | not sent | Needs the server's boxes; identity vectors stay on the server |
| Image caption | Foundation Models with `Attachment` (iOS 27), `@Generable` one line | none | hint only (alt text draft) | Only on eligible devices with Apple Intelligence on; same "suggestion until used" rule as title drafts |
| Asset facts | `mediaSubtypes` (screenshot, portrait, panorama), `burstIdentifier`, `PHAssetExtendedMetadata` (iOS 27: `keywords`, `timeZone`) | the describe step (`BackupController.describe`, `ImportItem` in `engine/crates/op_phone_core/src/wire.rs`) sends favourite, archived, caption, place, dates, albums | **accept as metadata** | These are facts the OS states, not model guesses. `photoScreenshot` becomes a utility rule; `burstIdentifier` feeds stacks; `timeZone` fills `offset_minutes` |
| Photos app's people, scenes, memories | not exposed (section 3) | | none | No API |
| Private Cloud Compute | | | **never used** | It sends the photo to Apple's servers; the product keeps photos on the person's own hardware |

## 6. How results travel [P]

- **Same route, more kinds.** Extend `POST {L}/phone/hints` (`{L}` = `/curation/projects/{project}/library`) with kinds
  `faces` (boxes and per-face quality, normalised top-left `x1, y1, x2, y2`), `utility` (`isUtility`, `overallScore`),
  `smudge`, `caption`. Rename nothing that exists. The key stays `image_id`: it is content-derived, the phone already
  holds it, and the photo's view check runs on it.
- **Version fields on every item.** `model` stays a display string. Add `reader` (a closed set: `apple_vision_text`,
  `apple_vision_faces`, ...), `revision` (the Vision request's revision number), `os` (`26.2`), `picture_px` (long
  side read). The server refuses an unknown `reader` value (422) and drops an item whose `revision` it has not
  registered for that reader (counted, `hint_reader_unknown`), so a new iOS that changes a model cannot slip in.
- **Vectors on their own route.** `POST {L}/phone/vectors`: items of `image_id`, `model_key`, `version`,
  `artifact_sha256`, `vector` (base64 of little-endian float16, 512 values). Answer: `stored`, and `dropped` per
  reason (`space_mismatch`, `artifact_mismatch`, `not_in_view`, `switch_running`, `vectors_off`). At most 200 items.
- **Facts.** New fields on `ImportItem` (`screenshot: bool`, `burst_id`, `keywords`, `time_zone`) through the existing
  describe step, not the hint route: they are metadata.
- **Contract.** Pydantic models in `src/schemas/curation/phone_hints.py` and `phone.py`; `make contracts`; the core's
  types in `wire_hints.rs` and `wire.rs` follow, and the existing contract test (`wire_contract.rs`) compares them
  with the generated contract. UniFFI records in `engine/crates/op_phone_ffi/src/records.rs`.
- **Config.** `GET {L}/phone/config` (`PhoneConfig`) gains `faces` (the library's effective switch), `plate_text`
  (the effective mode), `vector_model` (`model_key`, `version`, `artifact_sha256`, or null) and `phone_results` (the
  policy of section 7.2). The phone runs only what the config allows.

## 7. Server side [P]

### 7.1 Where results are stored

- **Hints** stay in `phone_hints`, one row per photo and kind (new kinds added to the `HINT_KINDS` check by a
  migration).
- **Accepted results** are machine results in the normal tables: text in `text_lines`, utility as a utility fact,
  vectors in the space's vector table. Each is written under an `analysers` row (kind `text_reader`, `score` or
  `encoder`; name the `reader`; version `revision` plus OS; `config_sha256` of the read settings), and the photo's
  `analysis_ledger` row is set `done` by that analyser. That is how the server already records "who computed this",
  so re-runs, the lock rule and the erase catalogue need no new concept.
- A phone vector has no provenance column to sit in (the vector table is insert and delete only,
  `src/db/repos/vectors.py`). Add a project-scoped table `phone_vector_marks (space_id, subject_key)` (primary key;
  RLS; cascades with the space) naming which vectors came from a phone, so a policy change can find and replace them.

### 7.2 Per-stage policy

A library setting `phone_results` in the library settings JSON (read only through `src/services/library/settings.py`,
revisioned with the row; no env var), one value per acceptable stage: `text`, `utility`, `vectors`, each `hint` or
`accept`. Default `hint` everywhere. The settings route refuses `accept` for a stage whose bar has not passed (a
constant `PASSED_BARS` beside the policy, set by the measurement lane with the result file named in a comment).

With `accept`, the staged follow-up (`src/services/curation/staged_followup.py`, `src/domain/staged_analysis.py`)
treats a ledger row `done` by the phone's analyser as done, so the server skips that stage for that photo. With
`hint`, the server runs every stage as today, and phone hints only order the follow-up: photos with a phone `text` hint
first in the `ocr` scope, with a phone `faces` hint first in the `faces` scope.

### 7.3 Precedence and the lock rule

Highest first: a person's claim; an import-validated value; a server machine result; an accepted phone result; a phone
hint. The fold already keeps claims above machine results (`src/domain/fold_locks.py`); an accepted phone result is a
machine result with its own analyser, so it can never overwrite a claim or a frozen test holdout item, and a later
server run of that stage replaces it (the ledger names the server analyser). A reprocess of that stage, started by the
person, runs it on the server and replaces the phone results.

### 7.4 Vectors: exact match or nothing

- The server holds, for each built encoder, a Core ML conversion of its image tower made **on the server** with
  coremltools (conversion runs on Linux) from the weights the person already downloaded. Its `artifact_sha256` is
  recorded beside the `embedding_model_versions` row. The phone downloads it with
  `GET {L}/phone/models/{model_key}` (only while paired, only for the library's encoder) and compiles it on the device.
  The app ships no weights: MobileCLIP2-S2 is `apple-amlr`, not redistributable (see `ATTRIBUTION.md`).
- The phone applies the catalogue's input rule for the version (`examples/embedding/catalog.tsv`: `mobileclip2_s2`
  version 2, 256 x 256, short-edge centre crop, bilinear, uint8 RGB, normalised in the graph, 512 values, cosine).
- The server stores a phone vector only when **all** hold: `model_key` and `version` equal the library's primary frame
  space's model version; that row's `input_spec_sha256` and `weights_sha256` are the ones the artefact was made from;
  `artifact_sha256` equals the served artefact; the length is that row's `native_dim`; every value is finite; no
  encoder switch is running for the library; the policy for `vectors` is `accept`. Anything else is dropped and
  counted by reason in the answer and in a metric. A switch to another encoder re-embeds every photo on the server
  (the existing switch) and deletes the `phone_vector_marks` rows of the old space with it.
- Bit-identical vectors are not possible (another resize and another chip), so "exact" means the identity above plus
  the parity bar in section 8.

### 7.5 Why face identity vectors stay on the server

The people screens group faces by one ArcFace space computed on crops aligned with the server detector's five
landmarks. Apple documents no face identity embedding for third-party apps (Vision gives boxes, landmarks and a
capture quality; the feature print is a generic image descriptor). A second identity space would split one person into
two groups, and face vectors are biometric data that must stay in the one place the faces switch, the faces purge and
erase all cover. Phone face boxes therefore only order the server's work.

### 7.6 Privacy on both sides

- **Faces.** The config tells the phone `faces: false` when the deployment (`OP_FACES_ENABLED`) or the library
  (`faces_enabled`) has faces off; the phone then runs no face request. The server also drops `faces` and `quality`
  items in that state (counted, `hint_faces_off`), the faces purge deletes them, and the photo detail does not serve
  them.
- **Plate text.** With the effective plate-text mode `off`, phone text is never accepted, and a phone text line whose
  box overlaps a plate box of the photo is not served; until the photo's plate boxes are known, phone text of that
  library is held but not served. The text purge deletes phone text hints.
- **Switches.** `OP_PHONE_HINTS` false stores nothing (as today); the person's switch on the phone sends nothing.
- **Erase.** `phone_hints` already cascades with the photo; `phone_vector_marks` cascades with the space and is
  deleted with its vectors. Add both to the erase catalogue checks (`tests` that enumerate catalogue entries).

### 7.7 Database rules

Every new query lives in a repository (`src/db/repos/phone_hints.py`, a new `phone_vectors.py`), runs inside
`project_tx` (RLS scope), reads by set (`= ANY(:keys)`), names its index in the module docstring and has a plan test
run as the application role (`tests/db/_app_plan.py`, pattern of `tests/db/test_phone2_plans.py`). The follow-up
ordering reads photos with a phone hint of a kind by keyset on `photo_key` (a partial index on
`phone_hints (project_id, kind, photo_key)` only if the plan test shows the primary key is not enough). No `OFFSET`.
One Alembic revision for the new kinds, the new table and any index, numbered at merge time.

## 8. Measurement before any "accept" [P]

Public data only: COCO val2017 (photos, captions for retrieval), COCO-Text v2 val (text), WIDER FACE val (faces).
Bars are written into the evaluation kit (new rows in `scripts/bench/phone_eval.py`'s `ROW_BARS`, or a sibling
`scripts/bench/phone_ondevice_eval.py`) **before** the first run, and never widened. Phone runs happen on a real iPhone
through the existing Mac build host recipe (`tools/mac_build.sh`, XCTest on the device; `docs/PHONE.md`), reading the
same files the server reads; the server side runs on the stack of the test wave.

| Row | Data | Measure | Bar to offer "accept" |
|---|---|---|---|
| text | COCO-Text v2 val, legible words | word F1 at IoU 0.5 with normalised exact text, phone vs server vs ground truth | phone F1 at least server F1 minus 0.02, and on the small-text third (by box height) at least server minus 0.05 |
| utility | 500 COCO photos plus 500 public screenshots and document photos (the set of `scripts/bench/library_eval_utility_metadata.py`) | `isUtility` precision and recall | precision at least 0.95 (a wrong flag hides a photo from memories) |
| vectors | COCO val2017, 5,000 photos | cosine of phone vs server vector per photo; text-to-image recall@10 on the captions with phone vectors vs server vectors; near-duplicate pair agreement | median cosine at least 0.995, 1st percentile at least 0.98, recall@10 within 0.5 point, near-duplicate agreement at least 0.99 |
| faces order | WIDER FACE val | share of photos with a server face that the phone also flags | at least 0.90 (ordering only; no accept) |
| cost | the same 5,000 photos on two device generations | per-photo time per stage, energy (Xcode energy report or MetricKit), thermal state | sets the per-run caps; no stage that drives the thermal state to `serious` in a 100-photo run |
| gain | a 2,000-photo phone backup to a `tiny` footprint library | time until text search and search by meaning answer for all photos, hint vs accept | report only; this is the number that justifies the feature |

## 9. Lanes [P]

One worktree per lane, light checks only in the lane (unit and contract tests, hooks on touched files); database,
device and live runs go to the coordinator's wave. Every brief starts from the user's job (section 1) and tells the
lane to read the official page of every API it touches (section 3) and cite it.

| Lane | Files | Work | Tests (lane) | Wave |
|---|---|---|---|---|
| P0 privacy fixes (may land as 0.8.x fixes) | `src/services/phone/hints.py`, `src/db/repos/phone_hints.py`, `src/db/repos/erasure_purges.py`, `src/services/library/photo_detail.py` | the three findings of section 2 | offline: faces-off drop and serve, plate-off serve; red first | purge deletes hints (db) |
| P1 wire and core types | `src/schemas/curation/phone_hints.py`, `phone.py`, `src/domain/phone_words.py`, `contracts/`, `engine/crates/op_phone_core/src/wire_hints.rs`, `wire.rs`, `hints.rs`, `op_phone_ffi/src/records.rs` | new kinds, version fields, vectors route models, config fields, facts fields | `tests/schemas/test_phone_wire.py`, core cargo tests, contract test | |
| P2 server store and policy | migration, `src/db/models/phone.py`, repos, `src/services/phone/hints.py`, new `src/services/phone/vectors.py`, `src/services/library/settings.py`, `staged_followup.py` | kinds check, `phone_vector_marks`, `phone_results` setting with `PASSED_BARS`, accept writes under analysers, follow-up order | `tests/phone/test_hints_offline.py` and new offline tests; plan tests written | plan tests as app role, store and accept against PostgreSQL |
| P3 iOS reader | `phone/ios/Cropwright/Hints/*`, `Backup/BackgroundTasks.swift`, settings screen | per-face boxes, utility, smudge, document text on iOS 26, caption on iOS 27, thermal and Low Power checks, newest first, the person's switch | `CropwrightTests/Hints/*` | on a device |
| P4 model delivery | `export/` (a coremltools conversion step in the export image), catalogue sidecar for `artifact_sha256`, route `GET {L}/phone/models/{model_key}`, iOS model cache | convert on the server, serve to paired phones, compile and keep on the phone (excluded from backup) | conversion unit test (shape, input rule, hash) | predict parity on the Mac build host |
| P5 vectors accept | `src/services/phone/vectors.py`, `src/db/repos/phone_vectors.py`, `src/db/repos/vectors.py` callers, switch cleanup | exact-match rule, drop reasons, metric | offline rule tests, one per drop reason | store against PostgreSQL |
| P6 asset facts | `phone/ios/Cropwright/Backup/LibraryScanner.swift`, `ImportItem`, `src/domain/utility_metadata.py`, stacks | screenshot, burst, keywords, time zone | offline | |
| P7 Android parity | `phone/android/` | section 10 | unit tests | emulator |
| P8 measurement | the evaluation kit | section 8 rows, bars first | bar table test | the runs |
| P9 docs | `docs/PHONE.md`, `docs-site/` phone pages, `env.template` if a variable is added | user and developer text | `scripts/docs/check_docs_vs_code.py` | |

Order: P0 first (fixes). P1, then P2, P3, P6 and P7 in parallel. P4 before P5. P8 needs P3 and P4. Policy `accept` is
offered per stage only after its P8 row passed. P9 last.

Done when: every lane merged; the wave's live run shows phone hints stored and served under every privacy switch, the
follow-up ordered by hints, a mismatched vector dropped with its reason, and an accepted stage skipped by the server;
the P8 result file is committed under `docs/benchmarks/`.

## 10. Android parity (short)

ML Kit on the device: text recognition v2, face detection (boxes, landmarks, contours, **smiling and eye-open
probabilities**, no recognition: [D](https://developers.google.com/ml-kit/vision/face-detection)), image labelling
(over 400 labels by default: [D](https://developers.google.com/ml-kit/vision/image-labeling)). Background work with
WorkManager constraints `setRequiresCharging`, `setRequiredNetworkType(UNMETERED)`, `setRequiresBatteryNotLow`,
`setRequiresDeviceIdle` ([D](https://developer.android.com/develop/background-work/background-tasks/persistent/getting-started/define-work)).
Same wire, same kinds, `reader` values `mlkit_text`, `mlkit_faces`, `mlkit_labels`; eye-open and smile go as hints only
(the server's plan 17 values decide). Vectors: Core ML is Apple-only; an Android vector reader (for example LiteRT) is
a separate question with its own parity bar and is not in this plan.

## 11. Risks

- A new iOS changes a Vision model under the same request: the `revision` field and the registered revisions keep
  unknown readings out; the measurement row is re-run per new major iOS before its revision is registered.
- Mixed phone and server vectors in one space shift clustering and near-duplicate floors: the vectors bar includes
  near-duplicate agreement, and `phone_vector_marks` lets a policy change replace them.
- The model download is large for a phone (MobileCLIP2-S2 image tower, tens of MB [unverified size after
  conversion]): only on Wi-Fi, once per artefact.
- Battery and heat complaints: power-only task, thermal stop, caps from measurement, the person's switch.
- Licence: serving converted `apple-amlr` weights from the person's server to that person's phone is not a
  redistribution by the project, but this is a reading of the terms, not legal advice (owner question 3).

## 12. Owner questions (with a recommendation each)

1. **Default of "Read photos on this iPhone".** Recommendation: on, as `OP_PHONE_HINTS` is; results stay hints until
   the person or the admin turns a stage to accept.
2. **Apple scene labels in search.** Recommendation: no for now; show them as hints only. Searching them is a new
   feature with its own plan after this one.
3. **Phone vectors under `apple-amlr`.** Recommendation: offer them only for libraries already on MobileCLIP (whose
   owner accepted the terms at install), never bundle weights in the app, and state the terms in the setting's help.

## GitHub issue text

**Title:** Phone on-device processing: Apple Vision and Core ML results with the backup

**Body:**

The iPhone app already reads text, labels and two scores with Apple's Vision framework and sends them as hints.
Extend it so the phone does real work in the background while charging: face boxes, utility and smudge flags,
document text, captions on iOS 27, asset facts (screenshot, burst, time zone), and MobileCLIP image vectors through a
Core ML model the person's own server converts and serves. The server stores hints as today and, per stage and only
after a registered bar on public data (COCO, COCO-Text, WIDER FACE) has passed, may accept a phone result as a machine
result so a small server skips that stage. Vectors are accepted only when model, version, input rule, weights and
artefact match the library's space exactly. Face identity vectors stay on the server. Privacy switches (faces, plate
text, hints) apply on both sides. Includes three privacy fixes to the shipped hints. Plan:
`docs/design/phone_on_device_hints_plan.md`. After 0.8.0.

# Mac desktop app with Apple on-device processing (separate later release)

Status: **plan only. Nothing here is built before its own release**, which comes after 0.8.0 and after the phone plan
([phone_on_device_hints_plan.md](phone_on_device_hints_plan.md)) has shipped its server side. The product stays built
for the NVIDIA backend; this plan adds an Apple silicon helper, it does not port the backend. Written 12 Dec 2026 from
a read of the code on `int/v080` and Apple's official documentation (read the same day; links in section 2). A fresh
implementation agent runs it from this file, the phone plan and the files they name.

Marks: **[E]** read in the code, **[D]** read in official documentation (link given), **[P]** this plan's design,
**[unverified]** not confirmed in an official page; a lane confirms it before relying on it.

## 1. The user's job

A person keeps their library on their own server: an existing detector finds the objects, the person labels them in
their own classes cluster by cluster, and trains a model; the library side holds photos, people, text and memories.
Many people who back up an iPhone also own a Mac with Apple silicon that sits idle at night. That Mac has a Neural
Engine, Apple's Vision framework and, on recent macOS, Apple's on-device language model.

The goal: **a Mac app that joins the person's library and takes part of the processing, using Apple's models where
they are good and our own models converted to Core ML where the result must match the server exactly**, so the server
(or a small server with no spare GPU time) gets through a large library sooner. Later, if measurement supports it, the
same app could hold a small library on its own.

## 2. Verified platform facts (macOS)

| Capability | API or tool | Min macOS | Source |
|---|---|---|---|
| Vision requests used by the phone plan (text, face boxes, landmarks, capture quality, classify, aesthetics, people, animals, feature print) | Vision (Swift API) | 15 | same pages as the phone plan, section 3 |
| Document structure, lens smudge (M1 or later) | `RecognizeDocumentsRequest`, `DetectLensSmudgeRequest` | 26 | [D](https://developer.apple.com/documentation/vision/recognizedocumentsrequest), [D](https://developer.apple.com/documentation/vision/detectlenssmudgerequest) |
| Choose Neural Engine, GPU or CPU per model | `MLComputeUnits` | 10.14 | [D](https://developer.apple.com/documentation/coreml/mlcomputeunits) |
| Convert PyTorch models to Core ML; conversion on Linux or macOS, `predict()` only on macOS | coremltools | | [D](https://apple.github.io/coremltools/docs-guides/source/model-prediction.html) |
| On-device LLM, text input, guided generation; unavailable reasons `deviceNotEligible`, `appleIntelligenceNotEnabled`, `modelNotReady` | `LanguageModelSession`, `SystemLanguageModel` | 26 | [D](https://developer.apple.com/documentation/foundationmodels/systemlanguagemodel) |
| Image input to the on-device model | `Attachment` | 27 | [D](https://developer.apple.com/documentation/foundationmodels/attachment), [D](https://developer.apple.com/documentation/foundationmodels/analyzing-images-with-multimodal-prompting) |
| Apple's server model (data leaves the Mac; managed entitlement) | `PrivateCloudComputeLanguageModel` | 27 | [D](https://developer.apple.com/documentation/foundationmodels/privatecloudcomputelanguagemodel) |
| Low-priority background work that defers on battery (`shouldDefer`) | `NSBackgroundActivityScheduler` | 10.10 | [D](https://developer.apple.com/documentation/foundation/nsbackgroundactivityscheduler) |
| Start at login, helper agents bundled in the app | `SMAppService` (`mainApp`, `agent(plistName:)`) | 13 | [D](https://developer.apple.com/documentation/servicemanagement/smappservice) |
| Thermal state | `ProcessInfo.thermalState` | 10.10.3 | [D](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.property) |
| Distribution outside the App Store: Developer ID signing, hardened runtime, secure timestamp, `notarytool`, `stapler` | notarisation | | [D](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution) |
| Apple's array framework for LLMs and VLMs; `mlx_vlm.server` serves an OpenAI-compatible `/v1/chat/completions` (MIT); `mlx_lm.server` is "not recommended for production" | MLX, mlx-vlm | | [mlx-vlm README](https://github.com/Blaizzy/mlx-vlm), [mlx-lm server notes](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md) |
| MobileCLIP2-S2 weights are `apple-amlr` (research only, not redistributable) | | | [model card](https://huggingface.co/apple/MobileCLIP2-S2), `ATTRIBUTION.md` |

## 3. Options

| | (a) Processing node joins a server | (b) Standalone app with a local server | (c) Both, in stages |
|---|---|---|---|
| What | The Mac pairs with an existing library like a phone, pulls work through the API, runs it on Apple silicon, posts results through the API | The whole product on the Mac: database, API, every stage on Core ML, Cropwright in a window | (a) first; (b) only after (a) has measured parity and the owner decides |
| Server changes | a work-lease route pair and the phone plan's result routes | none to the server; a second backend | (a)'s |
| Fits the architecture | yes: the server stays the record, writes go through the API, claims stay in PostgreSQL | no: the engine is CUDA (`engine/crates/gpu_*`, `frame_engine`), the API and workers assume Linux containers; every stage needs a Core ML twin with its own parity proof, a second "one engine" | yes |
| Size | medium | very large (a port) | medium, then a later decision |
| Risk | low: a node that fails or lies is a machine result that a server run replaces | high: two backends drift; the "no duplicate logic" standard | low |

**Recommendation: (c), and build only (a) in this release.** (b) is a separate decision after (a)'s measurement, with
its own plan.

## 4. Design of the processing node [P]

### 4.1 How it joins and gets work

- **Pairing.** The Mac pairs with the library through the existing approve-connect flow
  ([phone_approve_connect_plan.md](phone_approve_connect_plan.md)) as a device of platform `macos` and role
  `processing`. It holds a device key in the Keychain, never a password, and never connects to PostgreSQL or Valkey
  (they stay internal).
- **Work leases.** The cross-process claim stays the fenced claim of a row in PostgreSQL (the project rule;
  `src/db/repos/jobs.py`, advisory locks in `src/config/advisory_locks.py`). New routes:
  `POST {L}/nodes/leases` (body: stages the node can run, capacity; answer: up to N photos with their
  `image_id`, the preview or original URL, the wanted stages, a lease id and its expiry) and
  `POST {L}/nodes/leases/{lease_id}/results` (results per photo; answer: stored and dropped per reason; the lease is
  fenced: a result for an expired or taken-over lease is refused). `{L}` is `/curation/projects/{project}/library`. A
  lease is a row with a fencing token; the server reaps expired leases with the existing reaper (`src/tasks/`), so
  work a Mac abandoned goes back to the server's own follow-up. Idempotency key per result batch.
- **What it downloads.** The 1600 px preview for Vision stages (the phone routes already serve it); the original only
  for a stage whose server twin reads the original (vectors at the encoder's input size come from the preview when the
  parity row in section 7 passes on previews; otherwise the original).
- **Where results go.** The same stores and rules as the phone plan: hints in `phone_hints` (the table keeps its name; its
  device row says the reading came from a Mac), accepted results as machine results under an `analysers` row with the ledger row
  `done`, the per-stage policy `phone_results` (one policy for "results from your devices"), the precedence and lock
  rule of the phone plan section 7.3, the privacy switches of its section 7.6.
- **The shared core.** The node reuses `engine/crates/op_phone_core` (store, HTTP client, cancel, wire types,
  certificate pin) built for `aarch64-apple-darwin`, with Swift bindings from `op_phone_ffi` (UniFFI). Add the lease
  calls there, not in Swift. The CUDA crates are not built for the Mac.

### 4.2 Which stages run on the Mac, and with what

| Stage | Runs with | Server twin | Policy | Notes |
|---|---|---|---|---|
| Whole-photo text | Vision `RecognizeTextRequest`, `RecognizeDocumentsRequest` (macOS 26) | PP-OCR | as the phone: hint, accept after its bar | The Mac reads the full preview, so its row is measured separately |
| Frame vectors, MobileCLIP library | MobileCLIP2-S2 image tower, Core ML on the Neural Engine, artefact served by the server (phone plan section 7.4) | the library's encoder | accept on exact match | Same artefact and rule as the phone |
| Frame vectors, PE library | PE-Core L/14-336 image tower converted with coremltools (Apache-2.0 weights) | `pe_core_l14_336` v1 | accept on exact match after its own parity row | Feasible size on a Mac, not on a phone; speed on M-series is **[unverified]** until measured |
| Crop vectors | the library's crop encoder in Core ML (`pe_core_l14_crop224` or `crop336`) on the server's own boxes | crop encoder | accept on exact match | Needs the boxes first: a lease for this stage carries them |
| Detection | the library's detector converted to Core ML (YOLO26 or YOLO11 export; Ultralytics documents a Core ML export [unverified for our end-to-end graphs]) | the frame engine's detector | hint only in this release | Class identity is by name: the node sends class names, never indices. The detector is the person's choice, so a Core ML twin must prove box parity before it may be accepted (later release) |
| Faces | Vision boxes and capture quality | SCRFD and ArcFace | hint only | Identity vectors stay on the server, for the reasons in the phone plan section 7.5. Converting SCRFD and ArcFace to Core ML is possible but needs a parity proof of the identity space; not in this release |
| Culling clues | aesthetics, `isUtility`, lens smudge | plan 17 signals | hint; `isUtility` accept after its bar | |
| Captions and alt text | Foundation Models with `Attachment` (macOS 27), `@Generable` one line | none | suggestion until the person uses it | Device must be eligible with Apple Intelligence on |
| Memory titles | Foundation Models, text facts (macOS 26) | template titles | suggestion until used | The existing title-draft routes (`POST {L}/phone/title_drafts`) work unchanged for a Mac device |
| VLM labelling of mini-clusters | `mlx_vlm.server` on the Mac, registered as an OpenAI-compatible endpoint in the existing VLM endpoint registry (`src/services/labeling/vlm_endpoints.py`, client `vlm_labeler_core.py`) | vLLM on the GPU | the person picks the endpoint per project, as today | No new server code. The Mac app can start and stop the server; it binds to the LAN only with the person's consent and needs a key, because `mlx_lm.server` itself has only basic security checks |
| Class labelling by the on-device LLM | not offered | | | The user's classes are the user's; a small general model naming them is not measured. Revisit only with a bar |
| Training | not on the Mac | trainer on NVIDIA | | Out of scope |

MLX is used only for the VLM endpoint above, where it is the maintained path for running open VLMs on Apple silicon.
Vision and Core ML cover every other stage, on the Neural Engine.

### 4.3 When it runs

`NSBackgroundActivityScheduler` with the default background quality of service; stop when `shouldDefer` is true (for
example on battery) or the thermal state is `serious` or above. The app starts at login through
`SMAppService.mainApp` only when the person turns that on. A menu bar status shows what it did, what it is doing and
why it waits. Pausing returns every lease at once.

### 4.4 Packaging, signing, notarisation (high level)

- A Swift app (SwiftUI) with the Rust core as a static library, built by the same recipe the phone uses
  (`phone/ios/scripts/build_core.sh`), with a macOS target added.
- Developer ID signing, hardened runtime, secure timestamp, `notarytool` submit and `stapler` (Apple's notarisation
  page). Distributed as a notarised disk image from the project's releases; the Mac App Store is a later question
  (its sandbox would need a separate review of the network and file entitlements).
- No model weights in the app. Every model comes from the paired server (converted there with coremltools, hashed),
  which keeps `apple-amlr` weights inside the person's own install and keeps the app small.
- CI: a macOS job that builds and unit-tests the app; signing and notarisation run only in the owner's release lane,
  like the phone apps (`docs/PHONE.md`, "Releasing").

### 4.5 Privacy

Everything runs on the Mac. Private Cloud Compute is never used (it sends content to Apple's servers). The node follows
the library's switches from the config route: faces off means no face request and no face upload; plate text off means
its text is never accepted and is held until plate boxes are known; hints off means it sends nothing. Downloaded
previews live in a bounded cache, are deleted when the lease ends, and are excluded from Time Machine. "Forget" on the
library's device page ends the Mac's key at once and its leases expire.

## 5. How it fits the existing rules [E/P]

- **Per-library encoder.** A library's encoder (`pe` or `mobileclip`, [per_library_encoder_plan.md](per_library_encoder_plan.md))
  decides which artefact the Mac gets; a Mac never embeds into a space it does not match, and drops all vector work
  while an encoder switch runs.
- **Embedding identity.** `model_key`, `version`, `input_spec_sha256`, `weights_sha256` of `embedding_model_versions`
  plus the served artefact's hash, exactly as in the phone plan section 7.4.
- **Machine results, never claims.** Every write is a machine result under its own analyser; the fold keeps a person's
  decision above it (`src/domain/fold_locks.py`).
- **Fail closed.** An unknown reader revision, a stale lease, a mismatched space or an unbound project refuses the
  write.
- **Database.** Lease rows are project-scoped with RLS, read by keyset, with an index and a plan test as the
  application role; no `OFFSET`; one Alembic revision.
- **Contract.** The lease and result models are Pydantic, generated into `contracts/` by `make contracts`, and the
  core's Rust types are checked against it by the existing contract test.

## 6. What is not in this release

The standalone app (option b); detection, faces or OCR accepted from a Core ML twin; training on the Mac; a Windows or
Linux node; the Mac App Store.

## 7. Measurement against the NVIDIA path [P]

Public data only (COCO val2017 with captions, COCO-Text v2 val, WIDER FACE val). Bars written before the first run,
never widened, in the evaluation kit beside the phone rows.

| Row | Measure | Bar |
|---|---|---|
| vectors (each encoder, preview and original input) | per-photo cosine Mac vs server; text-to-image recall@10; near-duplicate agreement | as the phone plan: median at least 0.995, 1st percentile at least 0.98, recall@10 within 0.5 point, agreement at least 0.99 |
| text | word F1 vs server and ground truth | Mac F1 at least server F1 minus 0.02 |
| throughput | photos per second per stage on two Apple silicon generations vs one NVIDIA card of the test host, same 5,000 photos | report; decides which stages are worth leasing |
| energy and heat | energy per 1,000 photos, thermal state over a one-hour run | no `serious` thermal state on a desktop Mac |
| gain | time until a 20,000-photo library is fully searchable on a `tiny` server with and without one Mac node | report; the number that justifies the release |
| lease safety | kill the node mid-lease, expire a lease, replay a result batch | no lost photo, no double write, stale results refused |

## 8. Lanes [P]

Same wave rules as the phone plan: one worktree per lane, light checks in the lane, database and device runs in the
coordinator's wave. Every brief cites the official page of each API it touches.

| Lane | Files | Work | Lane tests | Wave |
|---|---|---|---|---|
| M1 leases (server) | migration, `src/db/models/`, a new repo and service under `src/services/nodes/`, router under `src/routers/curation/`, `src/tasks/` reaper hook, `contracts/` | lease rows with fencing, the two routes, reaping, idempotency | offline route and rule tests; plan tests written | leases against PostgreSQL, concurrency |
| M2 core for macOS | `engine/crates/op_phone_core` (lease client, store tables), `op_phone_ffi`, `phone/ios/scripts/build_core.sh` targets | macOS target, lease calls | cargo tests, contract test | |
| M3 Mac app shell | new `desktop/mac/` (XcodeGen project, as `phone/ios/`) | pairing, menu bar status, scheduler, cache, settings | XCTest | on the Mac build host |
| M4 Vision stages | `desktop/mac/` readers (share the phone's reader code through a Swift package where it is the same) | text, faces, utility, smudge, captions, titles | XCTest | |
| M5 Core ML encoders | `export/` conversion for PE frame and crop towers (MobileCLIP done by the phone plan's P4), artefact hashes | conversion and serving | conversion tests | predict parity on the Mac build host |
| M6 VLM endpoint | `desktop/mac/` (start/stop of `mlx_vlm.server`, key, LAN consent) | register through the existing endpoint routes | XCTest; endpoint probe | assist loop against it |
| M7 packaging | signing and notarisation lane (fastlane or `xcrun notarytool`), CI job | release recipe | dry run unsigned in CI | owner's release lane |
| M8 measurement | evaluation kit rows | section 7 | bar table test | the runs |
| M9 docs | `docs/` page for the Mac app, `docs-site/` | user and developer text | `scripts/docs/check_docs_vs_code.py` | |

Order: the phone plan's P1, P2, P4 and P5 first (stores, policy, artefacts). Then M1 and M2, then M3 to M6 in
parallel, M8, then M7 and M9.

## 9. Risks

- Two code paths for one stage drift: only stages with an exact-match or bar-backed policy are accepted; everything
  else stays a hint a server run replaces.
- A Mac on the LAN adds an attack surface: it holds only a device key, talks only to the API over TLS with the pinned
  certificate, and serves nothing unless the person turns the VLM endpoint on.
- Apple changes a Vision model or the language model in a macOS update: registered reader revisions, as on the phone.
- Lease storms from many nodes: capacity per lease and a per-library cap on live leases.

## 10. Owner questions (with a recommendation each)

1. **Release slot.** Recommendation: the release after the phone on-device plan's server side, so both share one store,
   one policy and one artefact route.
2. **Distribution.** Recommendation: notarised disk image from the project's releases first; the Mac App Store later,
   if at all.
3. **Standalone app (option b).** Recommendation: decide only after section 7's gain and throughput rows; do not plan it
   now.

## GitHub issue text

**Title:** Mac desktop app: Apple silicon processing node for a Cropwright library

**Body:**

A Mac app that pairs with an existing library like a phone and takes part of the processing on Apple silicon. It
leases work through the API (fenced lease rows in PostgreSQL, never a direct database connection), runs Apple's Vision
requests and our own encoders converted to Core ML on the Neural Engine, and posts results that the server stores as
hints or, per stage after a registered bar on public data, as machine results. Vectors are accepted only on an exact
match with the library's embedding space. It can also serve a local VLM (mlx-vlm, OpenAI-compatible) to the existing
endpoint registry and draft titles and captions with Apple's on-device model. No Private Cloud Compute, no weights in
the app, notarised Developer ID build. A standalone desktop library is a later decision. Plan:
`docs/design/mac_desktop_processing_plan.md`. Separate release after 0.8.0 and after the phone on-device plan.

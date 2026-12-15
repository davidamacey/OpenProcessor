# Plan 21: finishing 0.8.0 (master plan of the last round)

Status: **plan only; the owner answered every question (section 3) on 14 Dec 2026.** Written 14 Dec 2026 on `int/v080`
at `7df2d2306e`; revised the same day after an independent review (section 7), then from the owner's answers and his
direction on speed (maximum parallel lanes, tests in rounds only, coding through tag in about 2 to 3 days), names
re-read at `430cd60681`. Merged since: plans 21 to 24 and lanes Q1, Q2a, Q2b, Q2c, Q7, Q10 and Q11 of plan 24 (`int/v080` at `5155532537`).
Reviewed a second time the same day against the code at `978724f467` (section 8): names corrected, two cards split,
the DeepStream delete given a card (DS1), an end-to-end proof named for every user flow, and, on the owner's
direction, every example and measured row before the tag made a short proof with one named preliminary speed check
(S0). Audited on 15 Dec 2026 against the code at `8ebd5cdbe5` (section 9): the owner's decisions of that day
applied, plan 25 (the minimal env file) put into the waves, the layout lane (plan 26) placed before wave 1, and
the state of wave 0 brought up to date.

The round is planned in these files. Each stands alone for the lane that reads it:

| File | What it holds |
|---|---|
| this file (21) | the goal, the traceability of every open item, the owner questions, the waves, the test and close-out sequence, effort and critical path |
| [22_plugin_detectors_plan.md](22_plugin_detectors_plan.md) | your own YOLO detector as a pipeline stage (design and lanes PD0 to PD4) |
| [23_feature_lane_cards.md](23_feature_lane_cards.md) | the feature lanes F1 to F19, A0, A1 and DS1 (camera RAW, face filters in projects, tracker, sharing screens, issue tests, the auto-label review, the car-wheel example, the move to a bucket, captions, processing plans, the API cleanup) and the rules every lane follows |
| [24_repo_quality_plan.md](24_repo_quality_plan.md) | repo quality lanes Q1 to Q11b and the little-details lanes LD1 to LD6 (database queries, dead code and baselines, whole-repo hooks, docs, small leftovers, the old plans of OQ9, the real-VLM acceptance phase) |
| [25_env_minimal_plan.md](25_env_minimal_plan.md) | the minimal env file: a starter template of 24 names, a generated reference page, settings moved into the app, secrets as files, the upgrade that carries every value (cards E1a to E11) |
| plan 26 (`26_*.md` in this folder, written by its own lane on 15 Dec 2026) | the repo layout lane: compose overlays into `deploy/compose/`, requirements files into `requirements/`, `pytorch_models/` replaced by the model cache folder, `models/` pruned. It merges before wave 1 (section 5) |
| [15_plates_vehicles_privacy_plan.md](15_plates_vehicles_privacy_plan.md) section 14 | vehicle following, held until after 0.8.0 (the cards F10 and F11 kept whole) |

## 1. The user's job and the goal of this round

An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, and trains a
model. The same engine runs a self-hosted photo library (faces, places, memories, sharing, phones). 0.8.0 moves the
media path to native Rust and CUDA.

**Goal (owner, 14 Dec 2026, binding):** finish all known remaining work (current features, the relevant GitHub issues,
the plans in the repo, the local unfinished items, fixes to the current code) so the release works end to end, passes
every test tier, and is ready for end-to-end benchmarking. The repo is professional for users and developers. Order:
code, then clean, then one full test round (with the Mac and phone tiers), then one fix round, then the final build,
installs and the upgrade from 0.7.0, then benchmarks. Speed (owner, 14 Dec 2026, binding): as many lanes in parallel
as disjoint files allow, tests in rounds only, coding through tag in about 2 to 3 days. The API may break: no
unneeded routes, no legacy request flags (OQ1). Short proofs (owner, 14 Dec 2026, binding): every example, training
run and measured row before the tag is small and quick (a public COCO subset of tens to a few hundred photos, a
training run of minutes) and passes when the chain completes with sane non-zero numbers; no accuracy target, no soak
and no long benchmark before the tag; one short preliminary speed check (S0, section 5) gives early numbers. Nothing
is pushed or published without the owner's yes. Added by the owner on 15 Dec 2026 (binding): the env file is
minimal, with settings in the app (plan 25); the repo layout is tidied (plan 26); a person adds any compatible YOLO
detector on every install, the smallest home installs included; the `/v1` copies of the core routes are deleted;
the GPU clustering check that was never built is dropped with its schema.

**Not in this round** (owner, 12 and 14 Dec 2026): phone on-device processing, the Mac desktop app, a memory from a
selection, expressions in memories, the photo-app gaps (phone timeline, partner photos, year/month/day folders, the
phone's "free up space"), the training data feed, the cloud marketplace listing; vehicle following (held, OQ11);
training more model types (#514), a second segmenter (#367) and the four research issues (OQ7). The Mac Studio and the
cabled iPhone are available: the Mac tiers run in the round and the iPhone re-test in C6 (OQ15).

## 2. Traceability: every open item and where it lands

Sources, each read on 14 Dec 2026: the 21 open GitHub issues (and #511, closed today); the private audit of open items
(tables A to D); the private check of the old tracker, the docs follow-ups and the owner decision logs (its 35
deduplicated tasks); the coordinator's follow-up lists of 11 to 14 Dec; the owner's answers of 14 Dec; the unbuilt cards
of the public plans 07, 08, 13, 14, 15, 17, 18, 20; the stale plan headers; the owner's additions to this round (repo
quality, whole-repo hooks, split plan files). "Lands in" names a lane (F, PD, Q, LD cards), a step of section 5 (G0,
R, C1 to C8), a close with its comment, or an owner question (OQ, section 3). Nothing is dropped: an item that needs no
work says why.

### 2.1 GitHub issues

Comments are public: no private names, no lane codes, no product comparisons.

| Issue | State at `7df2d2306e` | Lands in | Comment (posted at the step named) |
|---|---|---|---|
| #511 0.7.0 release checklist | closed 14 Dec | nothing | already closed |
| #497 record who changed a config | done in code; a route-level test is missing | F13 test, then close at C6 | "Done in 0.8.0. A config revision records who saved it: the config store keeps the signed-in account with each revision and shows its public id in the revision list; automated writes show the system label. A route-level test covers it. Closing." |
| #490 model sharing names its consumers | partly: rows and checks exist; two tests missing | F13 tests, then close at C6 | "Done in 0.8.0. Sharing a promoted model names each consumer project; a project created later starts with no shares, and a person can share only with projects they own. Tests cover each rule. Closing." |
| #499 public baseline rows before speed changes | premise gone (the speed work landed) | close now (wave 0; owner gave a yes for not-applicable closes) | "Closing as superseded. The speed work this issue was meant to come before has landed on the 0.8.0 branch, so a 'before' baseline can no longer be taken on current code. The public rows it lists (per-model timing, /detect and /embed latency, recall) are part of the 0.8.0 benchmark run, and the larger ladders are tracked in #506." |
| #498 live check of a real catalog VLM | valid; today `OP_R3_VLM_ID` only switches the VLM and checks health (the labeling phase uses the `env` endpoint, the loop phase is a dry run) | LD6 adds an acceptance phase `vlm_live` (real labeling and a real budgeted loop on the switched catalog model); the `acceptance` tier runs it in R; close at C6 only from that evidence | "Done: the release acceptance run on the 0.8.0 images switched to a catalog VLM, labeled public COCO items with it and ran a budgeted assist loop to its end; the budget stop, the recorded states and the lock rule (an item a person labelled first stayed unchanged) held. Closing." |
| #513 OS-8, FE-6, T-6 | OS-8 obsolete; FE-6 and T-6 valid | comment now; LD4; close at C6 | now: "OS-8 is obsolete: it measured failure paths of a search service that no longer exists (all records are in PostgreSQL since 0.7.0). FE-6 and T-6 are being done for 0.8.0." At close: "FE-6 and T-6 are done in 0.8.0 (a memory bar on the long-scroll pager and a deterministic timing for the first-come-first-served test). Closing." |
| #510 small GPU profile on a 12 GB card | valid, test work | C2 row on GPU 1 (12 GB); close at C6 | "Verified on a 12 GB card with the 0.8.0 images: the live suite and the GPU tests pass with the small profile; the memory table is on the sizing page. Closing." |
| #509 processing plans P2 to P4 | P1 built; legacy flags remain | **in 0.8.0, breaking (OQ1)**: F19a, F19b, F19c; close at C6 | "Done in 0.8.0. `/analyze` and `/analyze/batch` take a processing plan (named branches, with optional `if_detected` conditions), and core `/ingest`, `/ingest/batch` and `/ingest/directory` take the same `stages` choice as the project upload routes. The legacy request flags (`include_embedding`, `include_face_embeddings`, `enable_ocr`, `enable_detection`, `enable_faces`, `enable_clip`, `detect_near_duplicates`, `defer_heavy_ops`) are removed with no compatibility period; the upgrade notes show the old and the new request for each route. The curation policy plan is each project's stored processing choice. Before and after speed rows are in the release benchmarks. Closing." |
| #512 assist-loop review queue, metrics, measured rate | loop built; no queue or metrics route; `assist_loop_reviews` has no writer | **in 0.8.0 (OQ2)**: F14, F15; the rate as a short row in C2; close at C6 | "Done in 0.8.0. A loop run has a review queue (verify, and a blind audit that never shows the machine's class); decisions are written as one label operation and never overwrite a locked item; a metrics route reports labels per hour, crops per label, the precision against the blind audit with its Wilson interval and the review minutes per 100 labels. Cropwright shows the queue and the metrics in the auto-label loop panel. The numbers of a small run on public COCO are in docs/research/assist_loop_rate.md. Closing." |
| #514 training family registry and single-class exporter | registry for serving exists; training is YOLO26 only | **later (OQ3)**: comment in wave 0 | "Moved to a later release. 0.8.0 serves your own YOLOv5, v8, 11 and 26 detectors; training stays on YOLO26. The later scope also covers training other model types, such as a face detector and a face recognition model, each with its own design." |
| #483 S3-compatible storage | backend built and tested; the move command and a two-host run missing | **in 0.8.0 (OQ6)**: F17a, F17b; the two-host run in C2; close at C6 | "Done in 0.8.0. The S3 backend ships and is tested in the live S3 tiers. `./openprocessor storage move --to s3://<bucket>` copies an install's local store into a bucket, verifies every object against its SHA-256, switches the install only after a clean verify and resumes after an interruption; no database row changes. A two-host run (API and database on one host, workers and training on the other, sharing only the bucket, the database and the broker) ingested, trained, exported and promoted. Closing." |
| #507 optional CUDA MPS overlay | conditional by its own rule | C8 (benchmark 1b decides) | at C8: close as not needed if the GPU is at least 80 % busy and queue time under 20 %; else keep with the numbers |
| #506 public benchmark ladders | valid | C8; publish on the owner's yes | no comment until published |
| #367 second segmenter backend | valid, new feature | **later (OQ4)**: comment in wave 0 | "Moved to a later release. SAM 3 stays the open-vocabulary segmenter in 0.8.0; the likely second backend is a model of the YOLO segmentation family." |
| #84 car-wheel teacher-student example | profile, pack, bake-off profile, 60-photo script to the export, offline walk exist; no train, promote or compare step, no results | **in 0.8.0 (OQ5)**: F16a, F16b; tier `example-wheel` in R (one small size, minutes); close at C6 | "Done in 0.8.0. The car-wheel example runs end to end from a clean project on a small public COCO subset: SAM 3 finds the wheels, the boxes are exported as a one-class dataset, a YOLO26n wheel detector is trained for a few minutes and promoted, it is compared with the SAM 3 labels on a held-out set and it answers a detection request (the small table is in the wheel guide; it is an example, not a benchmark). The release test round runs it every release. Closing." |
| #406 visual judge calibration | not done (2.1a) | **OQ7**: milestone removed, comment in wave 0 | table 2.1a |
| #400 attribute-signal layer | research, parked | **OQ7** | none |
| #398 detector-class roots, hold-back guard | not done (2.1a) | **OQ7**: milestone removed, comment in wave 0 | table 2.1a |
| #365 embedding swap with dual fields | not done, blocked on #347 (2.1a) | **OQ7**: milestone removed, comment in wave 0 | table 2.1a |
| #347 embedding model evaluation | not done (2.1a) | **OQ7**: milestone removed, comment in wave 0 | table 2.1a |
| #348 spatial scene discovery | research, parked | **OQ7** | none |
| #346 clustering research tracker | tracker | stays open | none |

### 2.1a The research issues checked against the code (OQ7)

Checked on 14 Dec 2026 at `430cd60681` with `gh issue view <n> --comments` (read only) against the code. **None is
done**, so none closes; each loses the v0.8.0 milestone and gets no milestone, like #400, #348 and #346 (there is no
research milestone; v0.10.0, where triage once put them, is closed). The coordinator posts the comments in wave 0.

| Issue | Asks | Verdict | Evidence | Comment to post |
|---|---|---|---|---|
| #406 visual judge calibration | fix the vacuous layout calibration; a blind human re-judge of about 150 sheets; a person-checked make and model label sample; local VLM rerun and a results note; the layout default | **not done** (tools built, calibration not) | `scripts/research/visual_judge.py` still draws `n_bad=rng.choice((0, 2, 3, 5, 8))` (a clean cluster 1 time in 5); `scripts/research/judge_agreement.py` `recommend_layout` has no guard for a one-way judge; no human re-judge tool (`rg judge_human` empty); `scripts/research/fine_grained/fg0_run.py` still names a machine reviewer; the only note is `docs/research/visual_judge_e0.md` | "Status check against the current code. What exists: the contact-sheet builder, the judge harness (cluster, pair and search layouts, agreement statistics) and the first agreement run in docs/research/visual_judge_e0.md, which found the small model reliable at make level only and chose no layout default. What remains: the calibration still draws a clean cluster only 1 time in 5 and the layout rule has no guard against a judge that always answers one way, so the layout comparison is still vacuous; there is no blind human re-judge tool or run; the person-checked make and model label sample is not done; the local-model rerun and its results note are not written. Moving this off the 0.8.0 milestone; it stays open as research." |
| #398 detector-class roots, hold-back guard | the open-set rerun (Z5) on an Open Images train split; only on adoption a detector-class partition behind the partition reader and the hold-back guard in the loop | **not done** (the experiment half exists) | `docs/research/cluster_program_outcome.md` ("the check that would allow adoption (Z5) is still to run"); Z4 in `docs/research/cluster_config_z4.md` and `scripts/research/cluster_diag/`; the guard only in the simulator (`scripts/research/cluster_diag/loop_sim.py` `held_back`); the seam `src/services/curation/assist_loop/partition.py` `PartitionReader`; no `DetectorClassPartition`; `scripts/datasets/fetch_openimages_plates.py` has no train split | "Status check against the current code. What exists: the Z4 comparison (docs/research/cluster_config_z4.md, with the loop simulator and its bars in scripts/research/cluster_diag/), which points to about 2.2 times fewer cut decisions per item than the current IVF partition with the hold-back guard on; the guard in the simulator; the partition-reader seam in the assist loop. What remains: the open-set precision rerun on the Open Images train split (the fetcher has no train split yet) and, only if it passes, the detector-class partition and the hold-back guard in the real loop. Adoption depends on that rerun, so this is research work. Moving it off the 0.8.0 milestone; it stays open as research. If the rerun is inconclusive, IVF stays and this closes." |
| #365 embedding swap with dual fields | swap the item embedding to a candidate with old and new fields side by side; waits on #347 and a candidate passing the registered gain | **not done**; the machinery exists, the swap is blocked | the space registry (`src/domain/embedding_spaces.py`, `MAX_LIVE_SPACES_PER_TARGET`), the routes in `src/routers/curation/embedding_spaces.py` (register, build, promote, retire, reindex), `src/tasks/embedding_reindex.py`; PE and MobileCLIP both built; `docs/research/wb2_standard_benchmarks.md` kept PE-Core-L; no swap code | "Status check against the current code. What exists: the embedding space registry (several live vector spaces per target, with register, build, promote and retire routes and a reindex job), and both the PE and MobileCLIP encoders built and selectable as spaces: the machinery a swap would use. What remains: the swap itself, which is blocked because no candidate has beaten the current encoder; the 0.7.0 encoder study kept it, and the evaluation in #347 has no numbers yet. Moving this off the 0.8.0 milestone; it stays open and is revisited when a candidate passes the registered gain." |
| #347 embedding model evaluation | scenarios S1 to S6 (speed, OCR text by meaning, caption embedding, cross-modal, clustering agreement, truncation), reference arms, an optional shipped text encoder | **not done** (plan only) | `docs/research/embedding_model_eval_plan.md` says no model was measured; no harness (`scripts/research/embedding_eval/` absent); no results note | "Status check against the current code. What exists: the evaluation plan in docs/research/embedding_model_eval_plan.md (model facts, licences, the scenarios for speed, OCR text, captions, cross-modal search, clustering and truncation, the metrics) and an execution plan for a tracked harness. What remains: every measurement; no harness is in the repo and no numbers exist, so the encoder question is still open. Moving this off the 0.8.0 milestone; it stays open as research, and its next step is the gated evaluation on the standard labelled sets and COCO and Open Images, stopping at the first stage that shows nothing." |

### 2.2 Coding not finished (audit table A) and unbuilt plan cards

| Item | Lands in |
|---|---|
| A1 camera RAW: R2 decode in the frame engine, R3 hybrid, R4 docs (plan 08) | F1, F2, F6 |
| plan 08 S1 format set, S2 format sweep, M1 memory formulas, M2 (only if its row is red), wave W8 rows | F3, F4, F5, M2 on evidence after C2, C2 rows |
| A2 face filters in labeling projects (plan 17 CQ15) | F7a, F7b |
| A3 tracker exporter rectangular buckets (TK8b) | F8 |
| A4 tracker adopted values (TK9), after the comparison run | C3, then F9 |
| A5 plug-in detectors, YOLO family (plan 13 VC10 re-scoped) | plan 22: PD0 to PD5, rows PD-W1 to PD-W5 and PD-W7 in C2, PD-W6 and the browser part of PD-W7 in C6 |
| plan 15 PV6 vehicle following, PV7's following redaction, PV9's Following screen, rows W1, W3, W4, W6, W7 | **held until after 0.8.0 (OQ11)**: the cards F10 and F11 are kept whole in plan 15 section 14; no row runs in this round |
| #509 processing plans, the API surface (OQ1) | F19a, F19b, F19c; A0, A1-1, A1-2 |
| #512 loop review and metrics (OQ2), #84 car-wheel example (OQ5), #483 the move to a bucket (OQ6), captions (OQ10) | F14, F15; F16a, F16b; F17a, F17b; F18a, F18b |
| plan 14 rows R2b, R3 (captures), R4, R5, R6, R8 (the NVIDIA sample loads), R9, R10, R11, the public truth sets and TrackEval, and the reference fixtures of the third-party trackers | C3; the fixture generator is an owner item (section 3, owner items) |
| plan 07 L6 (delete the DeepStream video services after the video gate), live rows E1 to E6 | C4, then card DS1 (plan 23) if it passed; C6 |
| plan 18 M1 and M2 at scale, fix lanes after measurement | C8 (Locust row 3); fix lanes only from that evidence |
| plan 20 the full round | step R |
| plan 13 VC10 card text stale | PD4 |
| the minimal env file, settings in the app, secrets as files (owner, 15 Dec 2026) | plan 25: E1a, E2 (wave 1); E1b, E3, E5, E6, E7, E8 (wave 2); E4b, E4a, E9a, E10, E11, E8b (wave 3); E9b in wave 3 only when DS1 runs there, else right after the tag |
| the repo layout (owner, 15 Dec 2026) | plan 26, one lane, merged before wave 1 |
| the GPU clustering agreement check and the other research schema nothing was built on (owner, 15 Dec 2026: dropped) | lane `v8-c2-schema`, wave 0: revision `0099_drop_unbuilt_research` drops `cluster_calibrations`, `cluster_backend_validations`, `embedding_evaluation_runs` and eight columns, and removes the promote gate and the embedding-space evaluations route. Checked on 15 Dec: no card of plans 21 to 25 reads any of them; F13 and F14 are adjusted for it (plan 23) |

### 2.3 Deferred by decision (audit table B)

| Item | Lands in |
|---|---|
| B1 scope freeze | lifted on 14 Dec for exactly the items of this plan; every other new idea stays out (issue plus plan file) |
| B2 vehicle following dropped | put back on 14 Dec, then held the same day (OQ11): plan 15 section 14 |
| B3 staged follow drive (W4) | after the release, with following (OQ11) |
| B4 burned-in blur in shares off | decided; nothing to do (the switch and its tests stay) |
| B5 videos not counted in album email and copy | done (merges `649028d853`, `307967bcc6`); DB rows in R |
| B6 video runner F2, NV12 ring F3, batch grouping: only on evidence | C4 and C8 evidence; otherwise after 0.8.0 |
| B7 per-image FP16 casts: only if over 2 % | C8 nsys evidence; otherwise after 0.8.0 |
| B8 rectangular video shapes 960x544, 1280x736: blocked | after 0.8.0 (no face shape set) |
| B9 SCRFD three-head fusion: needs per-channel activation | after 0.8.0 |
| B10 fusion beyond F1 to F6, K1 to K4: only on evidence | C8 evidence; otherwise after 0.8.0 |
| B11 tracker research order, no crop-encoder switch, INT8 PE not served | decided; TK9 adopts from C3 |
| B12 third-party tracker reference fixtures not generated | owner item (section 3) |
| B13 after-0.8.0 features | not in this round (section 1) |
| B14 photo-app gaps | not in this round |
| B15 Rust rewrite of the whole server: parked | not in this round |
| B16 DeepStream deletion after the video gate | C4, DS1 |
| B17 about 90 (counted now: 121) `tests/db` files with local plan helpers | Q2a, Q2b, Q2c, Q2d |
| B18 OCR precision rule | decided 14 Dec (FP16 allowed with the accuracy warning; `auto` stays FP32); measured comparison in C2 |
| B19 phone references, sharing screens, pip-audit | decided 14 Dec: LD3, F12, LD2 |

### 2.4 Still to test or measure (audit table C)

| Item | Lands in |
|---|---|
| C1 the full round, zero failures, zero unlisted skips, zero not-run | R (Mac tiers included) |
| C2 Mac tiers (iOS screens and planted red, SpaceScreenshotTests, OfflineReopen, Android device) | R (track `mac`) |
| C3 upgrade acceptance, differential, Rust DB and S3 tiers, device tier | R (tiers `acceptance-upgrade`, `py-differential`, `rust-db`, `rust-s3`, `rust-gpu-device`) |
| C4 image footprint test, print-only device tests turned benches | R (tier `release-checks`, `rust-gpu-device`); `device_print_only.txt` in Q3d |
| C5 CI on `int/**` unverified | owner item (a push needs the owner's yes) |
| C6 final images, Trivy, layouts, upgrade, TensorRT engines, browser rows, Dependabot | C6 |
| C7 owner's iPhone backup re-test | C6 |
| C8 op-r1-cmp upgrade on the final build, plan 07 E2 to E6 | C6 |
| C9 benchmark 1a on A6000 engines | C8 |
| C10 benchmarks 1b, 1c, 1d, v0.7 against v0.8 | C8 |
| C11 video against DeepStream, F1 arms, VC3 mixed row, corrupt-clip isolation | C4 (gate, beside waves 1 and 2), C2 (rows) |
| C12 C++ video engine build and its tests | R (tier `video-engine-ctest`) |
| C13 fusion rows | C2 |
| C14 MobileCLIP captured rows | C2 |
| C15 OCR FP16 badge look in 3 states | C6 browser rows |
| C16 pipeline-choice screenshots, Immich round 2 rows | C6 browser rows; C8 (Immich) |
| C17 tracker replay and comparison | C3 |
| C18 culling real-photo checks (smile weight, sweep rows) | C2 |
| C19 plates rows W5, W8 to W11, live looks | C2 (W8, W9), C6 (W5, W10, W11 browser) |
| C20 DB tier rows of earlier lanes | R (tier `py-db`) |
| C21 plan 18 M1 and M2 | C8 |
| C22 GPU memory rows (ArcFace byte equality, budget check, trims) | C2 |
| C23 phone async browser rows, phone hint config runs | C6 (browser and phone) |

### 2.5 Small follow-ups (audit table D)

| Item | Lands in |
|---|---|
| D1 `library_videos` asserts in `tests/db/test_video_highlight_plans.py` | done (the asserts are at the `facts_by_photo_keys` check); runs in R |
| D2 ledger scope: 64 unread groups, 24 removed e2e tests | LD4 |
| D3 two `importorskip` rows | done (`93410d4e35`); the other 29, including `tests/test_validate_pytorch_model_restricted.py`'s torch row, in Q3d |
| D4 face helpers in `scripts/validation/` | done (deleted); stale doc mentions in Q11 |
| D5 `tests/db` local plan helpers; `state.py`; `photo_reads` seed | Q2a to Q2d (the `state.py` and `photo_reads` parts merged in `db6b7bf212`) |
| D6 print-only device tests to benches | done in part; `device_print_only.txt` (2) in Q3d |
| D7 `npm ci` in the main checkout | G0 (coordinator) |
| D8 deleted test-script names | done |
| D9 `CLAUDE.md` path of the Rust workspace | done (`engine/`) |
| D10 `start` after `--no-start` clears the upgrade record | LD1 |
| D11 engine back-off under Kubernetes | LD1 |
| D12 freeze of migrations 0020, 0067, 0068 | done (`aa3da151c9`) |
| D13 segmenter still not resized; open-vocab worker restart | resize done (`open_vocab_run.py` `load_stored_frame`); worker restart is an operation of every deploy (R restarts all workers) |
| D14 identical still bytes, locked-folder video, ledger stage-off | F13 |
| D15 `op_frame_engine_in_flight` gauge | done (`front/mod.rs` `set_in_flight_source`) |
| D16 installer engine step for every installed model | done (`d4e9fcbd40`); proven by `install-trt` in R and C6 |
| D17 frame-engine flake under load | fixed in the rust2 lane; R runs it under the round's load; a recurrence goes to a fix lane |
| D18 CQ6 browser look and DB tests | R (`py-db`), C6 browser rows |
| D19 share picture cache and unblurred stored boxes | moot while outbound covering is off (owner 13 Dec); nothing to do |
| D20 owner delete list | owner item |
| D21 owner-only items | owner items (section 3) |

### 2.6 The old lists (tracker of 6 Dec, docs follow-ups, owner decision logs)

The private check grouped about 150 open-looking tracker rows, 16 docs follow-ups and about 21 logged decisions into 35
tasks. The docs follow-ups F1 to F16 are done (14) or not applicable (F3, F15: the cluster-refresh daemon is gone); the
decision log entries are done or superseded; the old ledger sections are superseded by 0.7.0. The 35 tasks:

| Task | Lands in |
|---|---|
| 1 camera RAW | F1 to F6 |
| 2 face filters in projects | F7a, F7b |
| 3 plug-in detectors | plan 22 |
| 4 tracker TK8b | F8 |
| 5 tracker TK9 | C3, F9 |
| 6 album email counts videos | done (`649028d853`) |
| 7 sharing screens linked | F12 |
| 8 pip-audit onnx and orjson | LD2 |
| 9 phone references out of git | LD3 |
| 10 small-fix lane (library_videos, importorskip, face helpers, segmenter resize) | done (see D1, D3, D4, D13) |
| 11 frame-engine flake | D17 |
| 12 OCR FP16 against FP32 comparison | C2 |
| 13 library scan fairness | LD1 (the bound is tested and documented; **no new cap**: a planner decision, since the exclusive groups already bound one library) |
| 14 portrait storyboard side bars | code makes tall tiles with no padding (`storyboard_files.py` `layout`); C6 browser row checks the screen; a red goes to a fix lane |
| 15 blur and sharpness calibration on real photos | **matches prior art, no card (OQ10)**: the measure is the variance of the Laplacian (`lap_sums` in `engine/crates/frame_engine/kernels/prep.cu`, `sharpness_from_sums` in `src/domain/quality_signals.py`) on a 1,024 px long edge, which also keeps film grain from scoring as detail (`engine/crates/frame_engine/tests/signals_grain.rs`); per-face sharpness (`face_sharpness`); a coarse focus grid with a subject-against-background rule (`src/domain/focus_grid.py`, `src/domain/blur_cause.py`, migration `0085_culling_faces_and_focus`), so a sharp subject on a soft background is not called blurry; a library-tunable limit (`DEFAULT_BLUR_MAX = 60`, `culling_profile`). Prior art: digiKam's Image Quality Sorter scores blur from a local Laplacian edge map with user-tuned thresholds (https://docs.digikam.org/en/maintenance_tools/maintenance_quality.html); PhotoPrism's quality score uses no sharpness measure (https://docs.photoprism.app/user-guide/organize/review/); Immich has no blur feature (open discussions such as https://github.com/immich-app/immich/discussions/10051); variance of the Laplacian is a standard focus measure, best at low noise (Pertuz, Puig and Garcia, Pattern Recognition 46(5), 2013). The one limit, a threshold fitted by share and not by judged severity (`docs/research/sharpness_thresholds.md`, no judged blur set under an allowed licence), is the limit prior art has too, and the tunable `blur_max` is its documented answer |
| 16 MobileCLIP utility keep-out below the album bar | **accepted as the model's limit (OQ10)**: 0.909 against the 0.95 bar (the old tracker's row; the measured MobileCLIP utility cuts are in `docs/research/event_meanings_thresholds.md`); Q8 writes it in the memories guide and that research note; no code |
| 17 idle-time captions decision | **made in the background (OQ10)**: F18a, F18b (no caption model or job exists today) |
| 18 sentence language from understand into search | **no special handling (OQ10)**: today `src/domain/query_language.py` detects the sentence language, `src/services/library/understand.py` returns it (`Understood.language`) and `search_text` in `src/services/library/search_language.py` takes it instead of detecting again; nothing to add |
| 19 VectorChord prefilter with row security test | F13 |
| 20 phone finish step on S3 for a 4 GiB file | C2 measurement row; a miss goes to a fix lane |
| 21 `FACE_RECOGNITION_IMPLEMENTATION.md` and finished plans | Q11 (merged); OQ9's per-plan verdict in plan 24 card Q11, executed by Q11b |
| 22 old issue rows in code (#512, #514, #509, #483, #497, #398) | section 2.1 |
| 23 vehicle-following schema kept until pickup | kept: following is held (OQ11); Q6 does not drop its tables |
| 24 the full round | R |
| 25 Mac tiers and iPhone | R (Mac tiers), C6 (iPhone re-test) |
| 26 owner iPhone re-test, upload row, resumable uploads, nothing hidden reaches a phone, feed conformance | C6 (phone), R (`py-live`, Mac tiers) |
| 27 final build and installs, Windows laptop, #510, library-only and standard from nothing, segmenter role, walk rows | C6, C2 (#510) |
| 28 account security rows (HSTS, restore keeps accounts, ZAP, proxy address, quota, passkeys and OIDC, guessing timing, audit log kinds, jobs carry the user, ASVS table) | R (`fe-passkeys`, `acceptance`) and C6 security rows on the https install |
| 29 MobileCLIP halves: saved search (9.1), sentences and grounding (10.1), live encoder switch PE to MobileCLIP (10.6), questions row (10.2, 10.3), Immich import and side-by-side rows (9.3, 9.7) | C6 live rows on the final install with MobileCLIP built (9.1, 10.1, 10.6, 10.2, 10.3); C8 (9.3, 9.7) |
| 30 video rows: objects (14.1), engine (14.2), rescan (14.6), locked-video leaks (14.9), highlight in an excluded span (14.10), moment recall and people join on real data (14.7, 14.8), clip memories (14.11), licences and images (14.14, 14.15), video screens audit (14.16) | C6 live rows (14.1, 14.2, 14.6, 14.9, 14.10, 14.11, 14.16 at desktop and 430 px); C2 rows on the owner's own videos, read only (14.7, 14.8); C6 Trivy and attribution checks (14.14, 14.15) |
| 31 video against DeepStream, tracker arms, F1 arms, VC3 row, C++ build | C4, C3, C2, R |
| 32 image speed (1a to 1d, fusion rows, 1M rows) | C8, C2 |
| 33 plates rows: privacy closure tests (18.5), info panel row and docs (18.6, 18.7), set read test (18.8), eyes-closed numbers (18.9), gate rows G-1 to G-16 (18.12), DB runs, Locust | R (`py-db`, `py-live`: 18.5); C6 live rows (18.6, 18.7); C2 (18.8, 18.9, G-1 to G-16 as the plates rows of plan 15 W1 to W11); C8 (Locust) |
| 32b VectorChord text search at 1M (R.2) | C8 |
| 34 workspace live walk, label-and-train walk, UX rounds, OCR badge look | C6 browser rows and `fe-ui-acceptance` in R |
| 35 changed-file repair on the owner library, `npm ci`, CI on `int/**`, Dependabot, image budget | owner item (repair on the owner's word after C6), G0, owner item, C6, done (budgets = measured sizes) |

### 2.7 Coordinator follow-ups of 11 to 14 Dec

| Item | Lands in |
|---|---|
| TensorRT Myelin teardown at process exit | fixed by the fix-gpu lane; R tier `rust-gpu-device` and `install-trt` confirm |
| frame-engine restart policy (refused state, no `on-failure:N`) | done (fix-gpu); C6 install rows confirm |
| installer gaps (single-group engines, `needed --all`, one TensorRT logger) | done (`d4e9fcbd40`) |
| `stage_cost.py` tags collide with retired slugs | LD5 |
| batched GEMM: pick the first split-K-free candidate | after 0.8.0 unless C8 evidence |
| MobileCLIP FP16 image tower graphs | done (`a0080915a6`); rows in C2 |
| Kubernetes back-off | LD1 |
| identical stills, locked folder, stage-off ledger | F13 |
| phone hint kinds served to the phone | LD3 |
| YOLO26 FP16 fault on planted overflow weights | done (`85f736d26f`) |
| clippy findings with features | done (`85f736d26f`) |
| OCR recogniser best-read split off the video path | after 0.8.0 unless measured |
| the old gate script installs in a worktree | done (gate script deleted, round runner replaces it) |
| v8-gaps leftovers (raw profile 500, CLI image, path lookup, failed OCR state) | done (`6d88c029ba`) |
| acceptance optional inputs `OP_R3_VIDEO_DIR`, `OP_R3_VLM_ID`, `OP_R3_METRICS_URL` | R (all three set) |
| `ACCEPTANCE_OMIT_FRESH` phases | C6 (the release acceptance on its own install) |
| `pyarrow` and `polars` in the test requirements | done (`requirements-test.txt`) |
| `.test_durations_db` from a cold DB run | Q1 makes `tier_py_db` write it into the round's folder; the coordinator commits it after G0 |
| Dependabot alerts triage | C6 |
| packer install (needs sudo) | owner item |
| iPhone cabled, UDID, team id | owner items (R's Mac track, C6) |

### 2.8 Owner additions of 14 Dec (this round)

| Item | Lands in |
|---|---|
| OCR FP16 allowed with the warning plus a measured FP16 against FP32 comparison | C2 (harness `scripts/bench/ocr_precision_accuracy.py`, device test `engine/crates/frame_engine/tests/ocr_accuracy_device.rs`, built by an earlier lane); docs reconciled in Q9 |
| phone references out of git with a checksum list | LD3 |
| sharing screens linked and tested | F12 |
| onnx and orjson upgraded or replaced | LD2 |
| old 0.7.0-milestone issues checked | section 2.1 (#511 closed, #499 close, #498 test, #509 in 0.8.0 as F19) |
| the 0.8.0-milestone issues checked | section 2.1 |
| shared albums count videos | done (B5) |
| repo quality: database queries | Q2a, Q2b (merged), Q2c, Q2d (helper gaps found by Q2b, helper modules, guard); plan 18 M1, M2 in C8; rule in plan 23 section 2 |
| repo quality: clean and dead code, baselines toward zero | Q1 (new ratchets), Q3a to Q3d (with the retired-settings cut and the `LEAKPROOF` rule decided from the standards), Q4, Q5, Q6 |
| repo quality: docs for users and developers, CLI help, status headers, CHANGELOG | Q7, Q10, Q11 (merged), Q8, Q9 (both changelogs, `VERSION`, the vision page, the final status pass); fresh-clone check in G0 |
| repo quality: the little details in a few lanes | LD1 to LD6 |
| hooks on the whole repo, pre-commit and pre-push, in CI, no silent skip, slow hooks fixed | Q1 (with the staged-diff hooks given whole-repo answers); wave-0 baseline run, G0 and the release preflight (`--all-files`, both stages) |
| split plan files, each standing alone | plans 21 to 24 |
| stale "plan only" headers | Q10, Q11 |
| the code items lane Q11 reported (five duplicate and dead-code items) | done: lane `v8-q11-dups` (`ebf4323ea0`) |
| the database test plan's open lanes (`docs/design/db_test_speed_plan.md` L9 the commit-tier measurement, L8 `make test-db-commit`, L10 indexes after load) | developer tooling, no product code, and L9 needs database runs no lane may make: the coordinator takes L9's numbers from G0's `py-db` run; L8 is one lane in the fix round C1 if that note is ready, else the first lane after the tag; L10 only on evidence. The round itself runs the whole tier once (G0) |
| the deployment plan's open lanes (`docs/design/deployment_profiles_plan.md` lane 11 the laptop run and its page, lane 12 the ONNX release assets, lane 16 a CPU tier) | lane 11: the laptop run as a C2 row and again on the final images in C6, the page `docs-site/docs/deployment/windows-wsl.mdx` written by Q9; lane 12: moot, no model weights are published since `2e34934ae5` (Q9 corrects the plan's status line); lane 16: only on the owner's yes, not in this round |

## 3. Owner answers (14 Dec 2026)

The owner answered every question of this section on 14 Dec 2026; the answers are binding and the plan below follows
them. The question texts are kept short here; the old recommendations are superseded where the answer differs.

| # | Question | Answer | Where it lands |
|---|---|---|---|
| OQ1 | #509: request-driven processing plans on `/analyze` and core `/ingest`, legacy request flags removed | **In 0.8.0; break the API** ("break the api, don't have unnecessary api endpoints, we need a clean project"): no deprecation period, no shim. Plus an audit of the whole API surface with the unneeded routes deleted | F19a, F19b, F19c (plan 23); A0 audit and A1 cleanup (plan 23); the breaking changes listed for users in Q9's upgrade notes |
| OQ2 | #512: assist-loop review queue, metrics, measured rate | **In 0.8.0**, with the Cropwright screen, so that the loop works and is shown properly | F14 (server), F15 (screen); the measured rate as a short row in C2; the owner's short blind audit (30 or more items, about ten minutes; owner item) |
| OQ3 | #514: training more model families, single-class exporter | **Later.** Later scope also covers training other model types (a face detector, a recognition model and the like) | comment in 2.1 |
| OQ4 | #367: a second segmenter backend | **Later.** SAM 3 stays the open-vocabulary segmenter; a later second backend is likely the YOLO segmentation family | comment in 2.1 |
| OQ5 | #84: the car-wheel example | **In 0.8.0**, in the codebase as the end-to-end example **and** a test script: auto-segment, label, train, on public COCO only | F16a, F16b; tier `example-wheel` in R (one small size: 200 train and 50 held-out photos, a training run of minutes); no larger run in this release |
| OQ6 | #483: the local-to-bucket move and a two-host run | **In 0.8.0** | F17a, F17b; the two-host run in C2 |
| OQ7 | research issues #406, #398, #365, #347 | **Check the code**: close what is done, move the rest off 0.8.0 | checked: none is done (table 2.1a); milestone removed, comments posted in wave 0 |
| OQ9 | the three old design plans | **Delete only if outdated; keep any whose techniques are still in the code or worth reviewing** | per-plan verdict in plan 24 card Q11: keep `gpu_decode_plan.md`, delete the other two after the listed repoints (lane Q11b, wave 1) |
| OQ10 | four library refinements | Follow industry practice and successful projects. MobileCLIP utility keep-out 0.909 against the 0.95 bar: **accepted as the model's limit**, documented, no work. Captions: **made as a background task** (not built today). Sentence language into search: **no special handling**. Blur and sharpness: **prior-art check**, a card only for a real gap | captions: F18a, F18b; keep-out sentence: Q8a; sentence language: nothing (section 2.6, task 18); blur: matches prior art, no card (section 2.6, task 15) |
| OQ11 | vehicle following without the staged drive | **Hold: not in 0.8.0.** Following ships with the owner's staged follow drive (W4), after the release | F10 and F11 moved to plan 15 section 14; nothing of following in this round |
| OQ12 | plan 22 PD-Q1, own plate detectors | People bring **any** compatible detector (plates, objects, ...), upload it, it converts, they detect with it **in the library and in projects**. The privacy stage itself stays fixed (PD-Q1 (a)) | plan 22: library use proven in PD2's tests and row PD-W7 |
| OQ13 | the fresh-clone check | **Yes** | G0 step 4 |
| OQ15 | the tag and the Mac and iPhone run | The Mac Studio is reachable on the same ssh and the owner plugs the phone in, so the Mac tiers and the iPhone re-test **run in the round**; the tag waits for them | Mac tiers in R (track `mac`), the iPhone re-test in C6; the Mac slot is booked with the peer session over relay |

**Owner direction after the answers (14 Dec 2026, binding):** the car-wheel example and every training example or
measured row are simple, clean and short: a small public COCO subset, a training run of minutes, pass when the chain
completes (auto-segment, label, export, train, promote, infer with the new model, results visible) with sane non-zero
metrics; no accuracy target, no long run. The same for the two-host S3 run, the assist-loop rate, the captions row
and the other C2 rows. No soak and no long benchmark before the tag (C8 stays after it), but one short preliminary
speed check from the start of the work (S0, section 5). The plans are developed fully so that many agents code in
parallel.

**Decided from the standards, not asked:** the retired-settings cut line of code_cleanup L8 (delete every name retired
before 0.7.0) and marking row-security helper functions `LEAKPROOF` where shown safe (plan 24 card Q3b). The library
scan bound gets a test and docs but no new cap (plan 24 LD1).

**Owner items (actions, not decisions):** the iPhone UDID, the Apple team id and the cabled phone (before R's Mac track
and C6); the third-party tracker reference generator (refused to agents; before C3, else C3 runs without those rows and
says so); a short blind-audit review in the F15 screen on the C2 loop run (30 or more items, about ten minutes:
#512's precision and review minutes);
approving any push (CI on `int/**`); installing packer (sudo); the delete list of scratch folders and the image
`op-local/openprocessor-postgres:fix`; the changed-file repair on the owner library (after C6); the staged follow
drive W4 (after the release, with following).

**Owner decisions of 15 Dec 2026 (binding; they close the short decisions the second review asked for):**

1. **The `/v1` copies of the core routes are deleted** (the API break is in 0.8.0, #509; no unneeded routes). A0
   lists the 47 twins, A1-1 deletes them and F19b the Rust front's two; nothing waits for a further yes.
2. **Any compatible YOLO detector, in the library and in projects, on every install, the smallest home installs
   included** (plan 22 PD-Q2 answered (b)). The converter worker starts on every install and every footprint (LD1
   item 4) and the footprint refusal leaves the code (PD1); proven by row PD-W8.
3. **The GPU clustering check that was never built is dropped** with its tables, the promote gate and the
   evaluations route (lane `v8-c2-schema`, revision 0099; section 2.2).
4. **The env file is minimal and settings live in the app** (plan 25; the coordinator accepted its
   recommendations: sign-in in the app with the escape command, secrets as files, the installer's values in
   `.install/managed.env`, the installer cards after F17b, the `/curation` prefix fixed, E9a in wave 3 and E9b
   conditional).
5. **The repo layout is tidied** (plan 26, before wave 1).

**Still the owner's, with the default the plan follows:** if the video gate (C4) passes late. Deleting the
DeepStream services (DS1) touches about a hundred files, and since plan 25 it also waits for the installer cards
(it starts about 10 hours later than first planned, section 6). Planned: it runs in wave 3 only if C4 passed
before wave 3 starts. If the verdict comes later, recommended: right after the tag, not in the fix round (it
would add reruns of the install and image tiers).

## 4. Principles of the order

- **Maximum parallel coding.** Each wave fires every lane whose files are free at once (15 to 22 lanes in a wave),
  Sonnet unless a card says Opus. A lane is sized so it finishes in about 4 to 6 hours; a bigger card is split (F16,
  F17, F19, A1, Q8 are split for this reason). A lane in a later wave starts as soon as the lanes it names have
  merged, not when the whole earlier wave is done.
- **Code once.** No lane writes code a later lane rewrites. Files are owned by one lane at a time; where two lanes need
  one file, the later lane starts after the earlier one merges (each card names it).
- **The repo is cleaned first** (owner, 14 Dec 2026, binding): dead code, lint, formatting and suppressions toward
  zero in wave 0 (Q2d, Q3a to Q3d, Q4, Q5, Q6, `v8-guard-reds` and a second round of `v8-c2-*` lanes; state in
  section 5). Feature
  lanes start on the cleaned tree; the ratchets Q1 merged keep it clean, and a new suppression needs a written reason. Two lanes may edit disjoint sections of one document only where a card says so; the
  coordinator merges those hunk by hunk.
- **Strict hooks on the whole repo are the standard** (owner, 14 Dec 2026, binding). Lane `v8-standards` adds
  `scripts/dev/lane_check.sh` (both hook stages over every file a lane changed since its base, plus the whole-repo
  ratchets), a `pre-merge-commit` hook stage so every merge into `int/v080` is checked, and the one agent-facing
  standard `docs/development/code_standards.md`. Every lane brief points at that standard; every card's light checks
  end with `lane_check.sh` green before hand-back. The coordinator runs `.venv/bin/pre-commit run --all-files` and
  `.venv/bin/pre-commit run --hook-stage pre-push --all-files` on `int/v080` after every merge batch and before any
  test round; a red whole-repo hook blocks the next wave until one fix lane clears it.
- **Every card stands alone** for a fresh agent: the files it owns, names read from the code, the red test first, the
  light checks, the done line. A card reads another lane's code only if that lane is in an earlier wave.
- **Short proofs before the tag, benchmarks after** (owner, 14 Dec 2026, binding). No card and no row of G0, R, C2
  or C6 is a long run: a training run is minutes, a measured row is minutes on one card on a small public set, and
  the only speed numbers before the tag are the preliminary check S0 (section 5). Anything longer is step C8.
- **Tests run in rounds, never per commit or per lane.** A lane runs light checks only: the unit and contract tests of
  the files it touches and `scripts/dev/lane_check.sh` (plan 23 section 2). The coordinator merges lanes in batches and
  runs the offline guard tests and both hook stages on all files after each batch (no stack). The full test work is **one gate (G0) and one full
  round (R) on the merged tree of all three waves, then one fix round** (C1 lanes, then the rerun rule RR, which reruns
  only the tiers whose paths changed). A red goes back to **one** fix lane; the next run covers that fix together with
  everything merged since. No lane runs a database, compose, GPU or full-suite tier.
- **Rust builds are the bottleneck** (CPU and disk). At most **three** lanes build Rust at once (wave 0's Q5 included), on the shared `sccache`,
  `-p <crate>` only, `df -h` on the data disk before each build, `cargo clean` of the lane's target at merge. The
  waves below name the Rust lanes and their order; every other lane of a wave is Python, frontend, shell or docs.
- **GPU work runs beside the coding.** The tracker comparison (C3) and the video gate (C4) measure code that no lane of
  waves 1 and 2 changes (the tracker values, the video engine, the DeepStream path), so they run on the GPUs while the
  lanes code, on images built once from the wave-0 head. A lane that does touch that code (F8 for arm A10) gets its
  rows run after it merges.
- Generated files (`contracts/`, the ratchet baselines, `head.sql`) are regenerated by the coordinator at merge, not
  hand-merged.
- Models: Opus for planning, review and the risky lanes the cards name (A0, Q6, and the reviews of PD0, F7a, F14,
  F17a, F17b, F19a, DS1, C7, and of plan 25's E2, E5, E7, E4b, E4a, E9a, E9b); Sonnet for implementation; Haiku for
  mechanical work.
- **Migrations and the schema dump.** A lane with a migration hands back with one known red
  (`tests/codegen/test_schema_dump_at_head.py`, plan 23 section 2), because the dump needs a migrated database. After
  each merge batch that brought a migration the coordinator chains the revisions, sets `HEAD` in
  `tests/db/_schema_head.py`, runs `scripts/codegen/dump_schema.py --compose-project <a migrated postgres-only stack>`
  once and commits the three in the merge. Revision numbers are reserved per lane, so no two lanes write the same
  file names (plan 23 section 2: `0101` F18a, `0102` E2, `0103` E8, `0104` F14 and `0105` F7a if they need one;
  the base head is `0099`). **Settled on 15 Dec 2026, with no code change:** a migration lane's
  `scripts/dev/lane_check.sh` ends `FAIL (stage pre-push red ...)`; that hand-back is accepted only when the one
  failing hook is `standards-guard-tests` and its pytest summary lists only tests of
  `tests/codegen/test_schema_dump_at_head.py`, both lines quoted (plan 23 section 2).

## 5. Waves, gate, round and close-out

Hours are agent wall time per lane; a wave's wall time is its longest lane plus the merge batch. Every lane card is in
plan 22, 23 or 24 as named.

### Wave 0 (the cleanup lanes, the layout lane and the open steps; state on 15 Dec 2026 at `8ebd5cdbe5`)

Wave 1 starts when every row marked **before wave 1** is done: the tree it starts on has the cleanup, revision
0099 and the new layout, so no feature lane meets a moved file or a second schema head.

| Step | Who | Needs | State |
|---|---|---|---|
| Plans 21 to 25, the owner's answers and this audit applied | planning lanes | | plans 21 to 25 merged; the audit merges with this lane |
| Q1 whole-repo hooks, Q2a to Q2c plan-test ports, Q7 developer docs, Q10 status headers, Q11 older plans | lanes | | merged |
| **Cleanup first:** Q2d plan helpers and guard, Q3a to Q3c Python baselines by directory, Q3d test ratchets, Q4 frontend suppressions (not the three sharing screens F12 links), Q6 unused schema (revision 0098), `v8-guard-reds`, `v8-standards` | lanes, cards in plan 24 | | merged. Q5 (Rust leftovers) shows no merge of its own in the history: its `op_api` item was done by `v8-q11-dups`; the coordinator confirms the `deny.toml` ignore and the cargo-shear names or fires the lane beside wave 1 (three manifests, no feature lane's files) |
| **Second cleanup round:** `v8-c2-config`, `v8-c2-frontend`, `v8-c2-tests-a`, `-b`, `-c`, `-db` (merged); `v8-c2-schema` (revision 0099, the research schema nothing was built on, the promote gate and the evaluations route) and `v8-c2-services` (type-ignores of services, routers and repos) | lanes | | the last two open: **before wave 1** (0099 is the base head of every migration lane; `v8-c2-services` touches files of `src/services` and `src/routers` that wave-1 lanes own) |
| **The repo layout lane** (plan 26): compose overlays into `deploy/compose/`, requirements into `requirements/`, `pytorch_models/` replaced by the model cache folder, `models/` pruned | one lane, card in plan 26 | plan 26 merged | **before wave 1**: it moves files that LD1, LD2, PD1, F17b, the installer cards of plan 25 and DS1 edit, so it runs alone on them. Plan 26 carries the table of old and new paths that every later card reads (plan 23 section 2). The rerun table of this section names today's paths; the coordinator reads it through that table |
| PD0 review of plan 22 | Opus lane, 1 to 2 h | nothing | done 14 Dec (56bc6627ba, merged 506ba574d0); PD1 and PD2 may start |
| Both hook stages on all files with durations, on the tree the cleanup and layout lanes leave (a red or a hook over 120 s goes to one fix lane) | coordinator | those lanes merged | open, **before wave 1** |
| GitHub: close #499; comment #513 (OS-8); the OQ3, OQ4 comments; the OQ7 comments and milestone removals of table 2.1a | coordinator with `gh` | | #499 closed and the #513 comment posted on 14 Dec; the others open |
| Copy the phone references to the host's test inputs folder (before LD3 merges) | coordinator | nothing | open |
| Build the images once from the head the cleanup lanes leave, for C3 and C4; fetch the tracker truth sets and TrackEval | coordinator | the cleanup lanes merged | open |
| **S0, first run:** the preliminary speed check (below) on those images, so the round has a "before" | coordinator, about 20 min, one card | the images | open |
| The one known red of a migration lane | coordinator | | settled without code (section 4): the hand-back rule of plan 23 section 2 |
| The owner's decisions of section 3 | owner | | decided 15 Dec (`/v1` copies deleted, the converter worker on every install and footprint, the env plan, the layout); DS1's timing if C4 is late keeps its default |

**S0, the preliminary speed check** (coordinator; about 20 minutes a run; one card; existing harness only; not a
gate). Two parts: (a) per-model time: the device test `engine/crates/frame_engine/tests/permodel_timing_device.rs`
with `OP_PERMODEL_BUDGET_MS=5000` (each model at batch 1 and 8, native and TensorRT where an engine for that card
exists), on GPU 1; (b) photo in to stored: `scripts/bench/ingest_sweep_suite.py --phases env,sweep` with one sweep
point (`32x4`) on the public `coco_bench_2000` set against one stack, on the same card each time. It runs three
times: on the wave-0 images (now), on the round's images after R's stack tiers end (the stack is still up), and on
the C6 install. It records images per second, p50 and p99, failed 0, the per-model milliseconds per image, the host
load and the commit, into `<round folder>/speed_prelim/` and one dated private table. The numbers are marked
preliminary (the host is not quiet) and never go into `docs/PERFORMANCE.md`; a drop of more than 20 % against the
first run is reported to the owner and read in C1. F19's "before" and "after" rows are these runs. The real
benchmarks are step C8, after the tag.

### Wave 1 (all at once, on the cleaned tree with the new layout; about 6 to 7 hours wall)

Rust slots: F1 and F2 build first; PD1 and F8 have small Rust tests and build in the third slot, after their Python
parts. LD2 merges first (the `rawpy` pin F2's tests need; the coordinator installs new pins into the shared `.venv`).
F1 merges before F2. PD1 and PD2 start at once (PD0's findings are applied). A0 commits the list of the `/v1`
twins and the routes F19 changes in its first hour. Lanes with a migration, each on its reserved number: F18a
(`0101`), E2 (`0102`), F14 (`0104`, only if a plan test asks for an index). E1a and E2 open plan 25: the catalog
that every later env card edits, and the settings store and import command that E5 to E8 build on. Plan 23
section 4 lists every file two lanes touch and the order.

| Lane | Card | Model, effort | Hours | Rust |
|---|---|---|---|---|
| A0 API surface audit (planning, writes the delete list into plan 23; the `/v1` twins are decided) | plan 23 | Opus high | 2 to 3 | |
| E1a env catalog, generator, reference page, guard | plan 25 | Sonnet high | 6 | |
| E2 server settings store, routes, import command (Opus review) | plan 25 | Sonnet high | 5 to 6 | |
| LD2 dependencies (onnx kept with its reason unless modelopt allows 1.22; orjson; rawpy) | plan 24 | Sonnet medium | 2 | |
| F1 RAW decode in the frame engine | plan 23 | Sonnet high | 5 to 6 | slot 1 |
| F2 RAW hybrid | plan 23 | Sonnet high | 5 to 6 | slot 2 |
| F4 format sweep tool | plan 23 | Sonnet medium | 3 | |
| F8 tracker exporter rectangular buckets | plan 23 | Sonnet medium | 3 | slot 3 (small) |
| F12 sharing screens linked | plan 23 | Sonnet medium | 3 | |
| F13 issue tests and DB details | plan 23 | Sonnet medium | 3 to 4 | |
| F14 assist-loop review queue and metrics, server (Opus review) | plan 23 | Sonnet high | 5 to 6 | |
| F16a car-wheel example script, manifests, dry run | plan 23 | Sonnet medium | 3 to 4 | |
| F17a storage move, the Python half | plan 23 | Sonnet high | 4 | |
| F18a captions in the background, the server | plan 23 | Sonnet high | 5 to 6 | |
| PD1 served family list, refusals, executor rule pinned, uploads on every footprint | plan 22 | Sonnet high | 5 to 6 | slot 3 (small) |
| PD2 detector catalogue, the leak closed, library use | plan 22 | Sonnet high | 4 | |
| Q11b old-plan repoints and two deletes (OQ9) | plan 24 | Sonnet low | 2 | |
| LD1 install, deploy and jobs details (item 4 decided: the export worker on every install and footprint) | plan 24 | Sonnet medium | 3 | |
| LD3 phone references and hint kinds | plan 24 | Sonnet medium | 3 | |
| LD4 test-integrity details, #513 | plan 24 | Sonnet medium | 3 to 4 | |
| LD6 real catalog VLM acceptance phase (#498) | plan 24 | Sonnet medium | 3 | |

Beside wave 1 on the GPUs (coordinator): **C3** tracker comparison (arms A0 to A9, A11 now; A10 after F8 merges) on
GPU 0, **C4** video gate on GPU 2 (timed part in a quiet window). Both need the owner's tracker reference generator run
first, else C3 runs without those rows and says so.

### Wave 2 (each lane starts when the lanes it names merged; about 6 hours wall)

Rust slots: F19b and F5 (two of the three; A1-1 has no Rust part, because F19b removes the Rust front's two `/v1`
routes). Lane with a migration: E8 (`0103`); F7a only if a plan test asks (`0105`).

| Lane | Starts after | Card | Model, effort | Hours | Rust |
|---|---|---|---|---|---|
| F3 format set | F2 | plan 23 | Sonnet medium | 3 | |
| F5 memory formulas real-sample mode | F1, a free slot | plan 23 | Sonnet medium | 2 | yes |
| F6 RAW docs | F1, F2 | plan 23 | Sonnet medium | 2 | |
| F7a face filters in projects, the server (Opus review) | F2 | plan 23 | Sonnet high | 5 | |
| F15 assist-loop review screen | F14 | plan 23 | Sonnet medium | 4 to 5 | |
| F18b captions in the info panel, the switch, docs | F18a | plan 23 | Sonnet medium | 2 to 3 | |
| F16b car-wheel tier and guide | F16a, LD6 | plan 23 | Sonnet medium | 2 | |
| F17b storage CLI, installer switch, two-host script, docs (Opus review) | F17a, LD1 | plan 23 | Sonnet high | 4 | |
| F19a `/analyze` plans (Opus review) | F2, A0 | plan 23 | Sonnet high | 4 to 5 | |
| F19b core ingest takes `stages`; the Rust front's two `/v1` twins deleted | A0 | plan 23 | Sonnet high | 4 to 5 | yes |
| F19c bench clients, both request shapes | A0 | plan 23 | Sonnet medium | 3 | |
| A1-1 API cleanup, part 1 (files no open lane owns) | A0, F14 | plan 23 | Sonnet high | 4 to 5 | |
| PD3 Add a detector screen | PD1, PD2, F12 | plan 22 | Sonnet medium | 4 to 5 | |
| PD5 engine video detector book forgets and refreshes models | PD2 | plan 22 | Sonnet high | 3 to 4 | one Rust slot |
| LD5 benchmark tooling | nothing | plan 24 | Sonnet low | 1 to 2 | |
| E1b the starter template (24 names) | E1a | plan 25 | Sonnet medium | 3 to 4 | |
| E3 dead and duplicate env names deleted | E1a | plan 25 | Sonnet medium | 3 to 4 | |
| E5 secrets out of env values (Opus review) | E1a, E2 | plan 25 | Sonnet high | 4 to 5 | |
| E6 email, phones, videos, exports into the app | E2, E3, LD3 | plan 25 | Sonnet high | 5 | |
| E7 sign-in settings into the app (Opus review) | E2, LD1 | plan 25 | Sonnet high | 5 to 6 | |
| E8 curation features per project | E2, A0 | plan 25 | Sonnet high | 5 to 6 | |

The code items lane Q11 reported are done (lane `v8-q11-dups`); the open plan lanes it found are traced in section
2.8.

### Wave 3 (last; about 15 hours wall after F17b merges, about 21 when DS1 runs)

Rust slots: F9 (a small test), A1-2 (only if A0's list deletes a Rust route outside `op_ingest`).

The wave is as long as **the installer chain**: E4b, then E4a, each with an Opus review, on the files LD1 and F17b
edited before them (plan 23 section 4); then DS1 when it runs; then the docs lanes, which are last because every
lane that retires a setting or a service rewrites its own sentences first. Every other lane of the wave is shorter
than the chain and starts as soon as the lanes it names have merged.

| Lane | Starts after | Card | Model, effort | Hours |
|---|---|---|---|---|
| A1-2 API cleanup, part 2 (routes in files wave-1 and wave-2 lanes owned) | those lanes | plan 23 | Sonnet high | 3 |
| F7b face and box filter controls | F7a | plan 23 | Sonnet medium | 3 |
| F9 tracker adopted values (not started without a C3 result; then it moves to C1) | C3 | plan 23 | Sonnet medium | 3 |
| PD4 detector docs | PD3, PD5, F19a, F19b, A1-1 | plan 22 | Sonnet medium | 2 to 3 |
| E4b the settings import run by the installer; a given token stored as a file (Opus review) | F17b, E2, E5 | plan 25 | Sonnet high | 4 |
| E4a the installer's values in `.install/managed.env`, the `.env` rewrite, the upgrade proof (Opus review) | E4b | plan 25 | Sonnet high | 5 to 6 |
| E11 the Server settings screen | E6, E7, PD3 | plan 25 | Sonnet medium | 4 to 5 |
| E8b the project Features screen | E8, PD3 | plan 25 | Sonnet medium | 3 |
| E9a region profile, item text and prompt pack defaults out of env (Opus review) | PD2, F7a, F19a | plan 25 | Sonnet high | 5 to 6 |
| E10 the `/curation` prefix and tag fixed | A1-2, F16a, F19c | plan 25 | Sonnet medium | 3 to 4 |
| E9b the ingest detector default out of env (Opus review), **only when DS1 runs in wave 3; else the first lane after the tag** | E9a, E4a | plan 25 | Sonnet high | 5 to 6 |
| DS1 delete the DeepStream video services (Opus review), **only if C4 passed before wave 3 starts** | C4 passed; F4, F16b, F17b, F19c, E4a | plan 23 | Sonnet high | 5 to 6 |
| Q8a, Q8b user docs, CLI help and errors (two lanes, the last) | F6, F16b, F17b, F18b, LD1; E6, E7, E8, E9a, E10, E11; E4a (Q8b); DS1 and E9b when they run | plan 24 | Sonnet medium | 4 each |

### Gate G0 on the merged tree (coordinator; about 3 hours)

1. `npm ci` in the main checkout's `frontend/` and `docs-site/`; new Python pins in the shared `.venv`.
2. The offline guard tests after the last merge (they are also the `standards-guard-tests` hook), one Alembic head,
   and `engine/crates/op_db/schema/head.sql` at that head (`scripts/codegen/dump_schema.py --check`; section 4);
   the generated env outputs match the catalog (`scripts/codegen/env_reference.py --check`, plan 25) and
   `env.template` holds the starter names only.
3. `scripts/test/round.sh --only precommit,release-checks,py-db --out <the round's folder> --expect-head <head>`:
   both hook stages on all files with each hook's duration, the release ancestry, the released revisions and the docs
   site build, and the database tier (the ported plan files and every new DB test of the waves). A hook over 120 s goes
   back to Q1; every red to one fix lane. The coordinator commits `.test_durations_db` from the `py-db` run.
4. The fresh-clone check (OQ13): a `git clone` of the head into `.claude/tmp/fresh-dev`; system packages checked
   (versions printed), never installed; `RUSTUP_HOME` and `CARGO_HOME` inside the folder; the Python, npm, hooks and
   offline-suite steps of `CONTRIBUTING.md` followed literally. A step the docs do not say is a red for a docs fix. The
   folder is deleted after.

When G0 is green and the head has not moved, its three tiers count for the round.

### Step R: the full test round (coordinator; about 10 to 12 hours)

- Book a quiet window with the other projects on this host, and the Mac Studio with the peer session over relay;
  check the host load.
- `scripts/test/round.sh --preflight` green, then the round from its own worktree
  (`artifacts_local/plan_hub/tools/lane_worktree.sh add v8-round4 int/v080`) with `--expect-head` at the G0 head and the
  same `--out`, so the G0 tiers are kept.
- **Tiers:** `tiers.toml` holds 40 with F16b's `example-wheel`. Not run here: `fe-mutation` (a trend, not a tier) and
  the three G0 tiers. Run here (36): `video-engine-ctest` (unless `v8-ds-delete` removed it), `py-offline`,
  `py-db-events`, `rust-db`, `db-scale`, `rust-host`, `rust-host-data`, `py-native`, `py-families`, `py-host-data`,
  `fe-unit`, `fe-e2e`, `rust-gpu-device`, `native-parity-real`, `py-gpu`, `rust-stack`, `py-export`, `py-live`,
  `py-live-serial`, `py-live-s3`, `rust-s3`, `py-image`, `py-differential`, `acceptance` (with LD6's `vlm_live`
  phase), `acceptance-upgrade`, `install-trt`, `fe-live`, `fe-live-writes`, `fe-passkeys`, `fe-ui-acceptance`,
  `example-wheel` (one small size, budget 30 minutes), and the five Mac tiers on the `mac` track (`ios-unit-ui`,
  `ios-screens`, `ios-device`, `android-unit-core-device`, `android-screens`, with LD3's reference inputs and the cabled
  iPhone).
- **GPUs:** GPU 0 (A6000) for the `gpu0` track (`rust-gpu-device`, `native-parity-real`); GPU 1 (3080 Ti, 12 GB) for the
  `stack-gpu` track; GPU 2 (A6000) for the installs (`inst`, including `example-wheel`). `CUDAKIT_REQUIRE_GPU=1`. No
  other stack on those cards in the window.
- **Inputs:** the host's `scripts/test/test_inputs.env` plus `OP_R3_VIDEO_DIR`, `OP_R3_VLM_ID`, `OP_R3_METRICS_URL`,
  `OP_UI_ACCEPTANCE_DATA_ROOT`, `OP_TRT_TEST_MODELS`, `OP_R1E_LIST`, `OP_EXAMPLE_COCO_CARS_DIR`, LD3's
  `OP_PHONE_REFS_IOS` and `OP_PHONE_REFS_ANDROID`, and the HuggingFace token file F16b's tier passes to the installer
  for the segmenter.
- **Bar:** zero failures, zero unlisted skips, zero not-run.
- **Beside R:** C7, the whole-app Opus review of the merged change set and of the test and CI pipeline as a whole (it
  reads code, it needs no stack); Q9 drafts the release notes from the lanes' hand-backs.
- **S0, second run:** after the stack tiers end and before their stack goes down, the preliminary speed check of
  wave 0 (about 20 minutes, one card). It is not a tier and cannot fail the round.

**Every user flow has an end-to-end proof.** Round R proves each flow on public data with automated tiers; the rows
of C2 and C6 add the short live checks a person looks at.

| User flow | Proven in R by | Short rows after R |
|---|---|---|
| Photo library: ingest, browse, search, faces, memories, sharing | `acceptance` (phases `library_ingest`, `exclusion_rule`, `send_to_project`, `video`), `py-live` and `py-live-serial` (ingest, search, served facts), `fe-live` (every route renders on the fresh install, the data agrees with the API), `fe-live-writes`, `fe-e2e` (the stubbed library, sharing and settings screens with F12's three), `py-db` (memories, sharing, albums) | C6: one walk on the final install with public photos (upload, timeline, a text search, a person in People, a memory opens, a share link opens in a private window), desktop and 430 px |
| Labeling workspace: project, detect, cluster, label, export, train, promote, infer | `acceptance` (phases `project_create`, `ingest`, `detect_embed`, `cluster`, `vlm_label`, `confirm_labels`, `label_ops`, `export`, `train`, `bakeoff`, `promote`, `infer`), `fe-ui-acceptance` (label and train through the real screens), `example-wheel` (auto-segment to a served model) | C6: the workspace walk rows |
| The auto-label loop with its review and metrics | `py-live` (`tests/live/test_live_assist_loop.py` with F14's review round), `acceptance` (phase `loop`, and LD6's `vlm_live` with a real catalog VLM), `fe-e2e` (F15's stubbed review screen), `py-db` (F14's plan tests) | C2: the short loop for the rate; C6: the review screen on the live stack |
| Your own detector: upload, convert, detect in a project and in the library, on every footprint | `py-live` (`tests/live/test_live_models_promote.py` with PD1's cases, PD2's `tests/live/test_live_detector_catalogue.py`), `py-export`, `fe-e2e` (PD3's stubbed page), `py-offline` (LD1's installer cases: the `export` profile on `standard`, `small` and `tiny`) | C2: PD-W1 to PD-W5 and PD-W7 on public checkpoints, PD-W8 on the round's `small` install; C6: PD-W6, the browser part of PD-W7, PD-W8 on the `tiny` row |
| Camera RAW | `rust-host`, `rust-host-data`, `py-native`, `py-offline` (F1, F2) | C2: the format rows of plan 08 on F3's set |
| Storage in a bucket | `py-live-s3` (with F17a's move test), `rust-s3` | C2: the two-host run (45 minutes) |
| Upgrade from 0.7.0 (it must just work; what truly changes is in the upgrade notes) | `acceptance-upgrade` (a 0.7.0 `tiny` install whose `.env` holds moved settings, a secret and a person's own value is upgraded to the round's build with no manual step: E4a's phase asserts every value arrived in the app or in a secret file and the `.env` is the short one; then the acceptance run), `py-differential` (0.7.0 and 0.8.0 asked side by side, each in its own request shape), `py-db` (the migrations from the released schema, through 0099 and the round's revisions), `py-offline` (the installer and retired-settings tests) | C6: the upgrade on its own install and the test install upgraded; Q9's upgrade notes checked against the lanes' hand-backs in C7 |
| Fresh install with the short env file; settings in the app | `install-trt` and `acceptance` (a fresh install from the 24-name template; computed values in `.install/managed.env`), `py-live` (password sign-in, phone hints, `/methods` per project), `fe-passkeys`, `fe-e2e` (the Server settings and Features screens, stubbed), `py-db` (the settings plan tests) | C2: the accounts kit's rows `passwords`, `oidc`, `oidc_claims`, `passkeys` and the sharing kit's email row, with the provider and the mail server set through the admin settings route (no tier of the round runs Dex or the mail catcher); C6: the same rows on the https install, Server settings and Features at desktop and 430 px, password sign-in turned off and back on with the CLI command, the monitoring profile started with its generated Grafana password |
| The clean API (F19, A1) | `py-offline` and `rust-host` (the refusals of removed fields and routes), `py-differential`, `fe-unit` (no frontend call to a deleted route) | Q9's upgrade notes checked against A0's list in C7 |
| Phones | the five Mac tiers | C6: the owner's iPhone re-test |

### Close-out, in this order

The release must pass every tier **on the commit that is tagged**, and the images tested must be the ones built from
that commit. So all code changes come first, then the version bump, then the reruns, then the final build.

| Step | What | Who | Wall time |
|---|---|---|---|
| C1 | one fix round: the reds of G0, R and C7, one fix lane per area, all at once | Sonnet lanes | 3 to 5 h |
| C2 | beside C1, on the GPUs R freed. **Every row is a short proof** (minutes, one card, a small public set; owner, 14 Dec 2026); a row that would need longer is cut down or moved to C8: RAW W8 rows (plan 08 F1 to F10 on the three-stack bed, on F3's format set, `HOST_NEED_SAMPLES`; a red opens plan 08's M2 card); PD-W1 to PD-W5 and PD-W7 (the library end to end) on public checkpoints; the workspace faces ingest row (about 50 photos); **OCR FP16 against FP32** with `scripts/bench/ocr_precision_accuracy.py` and `engine/crates/frame_engine/tests/ocr_accuracy_device.rs` on an A6000 for both executors, results under `docs/benchmarks/precision_accuracy/`; #510 small profile on GPU 1; PD-W8 (a detector added on the round's `small` library-only install); **sign-in and mail from the app's settings** (plan 25 E6, E7: the accounts kit `scripts/bench/accounts_eval.py` on its own harness project, rows `passwords`, `oidc`, `oidc_claims` and `passkeys`, and the email row of the sharing kit `scripts/bench/share_eval.py`; about 30 minutes); the Windows laptop run of the deployment plan's lane 11 (`--layout home --footprint tiny`, the round's images copied over ssh, one job at a time on that machine; Q9 writes its page from this run); the phone 4 GiB S3 finish row; **the two-host S3 run** (F17b's `scripts/test/two_host_s3.sh`, GPUs 0 and 2, about 40 photos and a training run of a few epochs, 45 minutes); **the assist-loop rate** (one loop with a small budget, about 300 VLM crops, with the catalog VLM on the 200-photo public COCO sample, `GET .../metrics` read at its end, numbers to `docs/research/assist_loop_rate.md` as a small sample; the owner's short blind audit in the F15 screen, 30 or more items, adds the precision and review minutes); **captions** (F18a, one bounded run on 50 public COCO photos, GPU 1); MobileCLIP captured, fusion, GPU memory and culling real-photo rows; plates W8, W9, 18.8, 18.9 and G-1 to G-16; video quality rows 14.7 and 14.8 on the owner's own videos (read only, a few clips). F19's speed rows are S0's runs, not a row here | coordinator | 4 to 5 h (parallel GPUs) |
| Q9 | release notes lane: both changelogs, upgrade notes with **every breaking API change for users** (F19's removed request flags with one old and one new request per route; A1's deleted routes and the `/v1` twins with what to call instead; the short `.env`, each moved or removed setting and each secret that became a file, from plan 25 section 8; the routes and schema the cleanup removed; the export worker on every install), `docs/releases/v0.8.0.md`, `VERSION` 0.8.0, the vision page, the laptop page, the final status headers; ends with `scripts/release/preflight.sh --version 0.8.0` green | Sonnet lane | 2 h after C1 (drafted during R) |
| RR | **rerun rule** (below) on the head after C1 and Q9 | coordinator | 2 to 6 h |
| C6 | final build on **exactly that head**: images once, Trivy with the reasoned allowlist; TensorRT engines for the A6000; both layouts (plan 07 E1-a to E1-h, E2, E3 to E5) and the Windows laptop (E6); `acceptance_run.sh --upgrade-from v0.7.0 --strict` on its own install; the test install upgraded; browser rows at desktop and 430 px, viewed (the library walk and the workspace walk of the flow table in step R; every new screen of this round: the Add a detector page (PD-W6) and the library use of an uploaded detector (PD-W7), the loop review screen and metrics, the captions in the info panel, the face filters in the review screen, the sharing screens, Server settings and the project Features page; PD-W8 on the `tiny` row; the OCR badge states; the plates screens; the model sharing consumer pick; a portrait video's storyboard; the old-list rows 9.1, 10.1, 10.6, 10.2, 10.3, 14.1, 14.2, 14.6, 14.9 to 14.11, 14.16, 18.6, 18.7); account security rows on the https install; Dependabot triage; **the owner's iPhone backup re-test** against this install (15 stills, 13 Live clips, the pass bar of the phone async ingest plan section 9.4.2; the Mac booked with the peer session over relay); **S0, third run** on this install; the GitHub closes of section 2.1 | coordinator with the owner for the phone | 6 to 8 h |
| T | local annotated tag `v0.8.0` on the C6 head, once every tier, the Mac tiers and the iPhone re-test passed (OQ15); no push without the owner | coordinator | |
| C8 | benchmarks on the C6 images (they need no tag), in the runbook's order: prep first (stack A's export image, TensorRT plans for stacks A and B, stack B images, the Immich install with MobileCLIP engines, Locust seeding of about 3 h); 1a native against TensorRT per family; 1c nsys on 200 COCO photos; 1b three stacks and v0.7 against v0.8 for the paper (F19c's two request shapes); 1d the Immich comparison (matched cells); 3 Locust with plan 18 M1 and M2 (fix lanes only from that evidence); VectorChord 1M text (R.2); #506 ladders; #507 by its rule. Every long run and every soak of the release is here, after the tag. Then stop and present the results. Soak last | coordinator, booked quiet windows | 35 to 45 h, after the tag |

C3 (tracker comparison; plan 14 rows R2b, R3 captures, R4, R5, R6, R8 NVIDIA sample loads, R9 to R11; the public truth
sets UA-DETRAC, CityFlowV2, MOT17, MOT20, DanceTrack with licences checked, evaluation only, and TrackEval) and C4 (the
video gate: our video engine against the DeepStream engine, G-track, G-detect, G-speed, G-vram, the timed part on an
A6000 in a quiet window; **pass before wave 3 starts:** lane `v8-ds-delete` (card DS1 in plan 23) deletes
`video-engine-0` and `video-engine-1`, the C++ engine and its image, the installer's licence prompt, points
`OP_VIDEO_ENGINE_URLS` at the frame engine, deletes the DeepStream quantize path `export/video_quantize.py` and adds a
compose test that none is left. `nvidia-modelopt` and the `onnx` pin stay: the TensorRT engine builds use modelopt
(plan 24, LD2). **Pass after wave 3 started:** the owner decides between the fix round C1 and after the tag
(section 3; recommended: after the tag). **Fail:** keep both, record the rows, the owner decides) run beside waves 1
and 2, as section 4 says. The timed part of C4 is the one measured run before the tag that needs a quiet window; it
is the gate's own short comparison on public clips, not a benchmark ladder.

**Rerun rule (step RR).** After the last code change (C1, Q9), list the changed paths with `git diff --name-only <R
head>..HEAD` and rerun with `round.sh --only` every tier the table maps them to; a tier whose area did not change keeps
its R result. (The `paths` key of `tiers.toml` lists test folders, not the code they cover, so it cannot drive this.)
A red in RR goes to one fix lane and RR repeats for that lane's paths only.

| Changed path | Tiers to rerun |
|---|---|
| `src/`, `tests/` (Python), `requirements*.txt` | `py-offline`, `py-db`, `py-db-events`, `py-native`, `py-families`, `py-host-data`, `py-live`, `py-live-serial`, `py-live-s3`, `py-differential` |
| `engine/crates/**` | `rust-host`, `rust-host-data`, `rust-db`, `rust-s3`, `rust-gpu-device`, `native-parity-real`, `rust-stack`, `py-native`; `video-engine-ctest` if `engine/video_engine/**` |
| `src/db/migrations/**` | add `db-scale`, `acceptance-upgrade` |
| `frontend/**` | `fe-unit`, `fe-e2e`, `fe-live`, `fe-live-writes`, `fe-passkeys`, `fe-ui-acceptance` |
| `docker/**`, `Dockerfile`, `docker-compose*.yml`, `setup-openprocessor.sh`, `openprocessor`, `scripts/lib/**`, `scripts/release/**`, `deploy/**`, `env.template`, `release-manifest.txt` | `py-image`, `acceptance`, `acceptance-upgrade`, `install-trt`, `py-export`, `example-wheel`; `py-offline` (the installer and compose tests) |
| `src/config/env_catalog.toml`, `src/config/retired_env.py`, `scripts/codegen/env_reference.py` | `py-offline`, `rust-host` (the retired-settings contract), `install-trt`, `acceptance-upgrade` |
| `export/**`, `models/**` | `py-export`, `py-gpu`, `install-trt` |
| `scripts/examples/**`, `examples/**`, `scripts/datasets/**` | `example-wheel` |
| `scripts/storage/**` | `py-offline`, `py-live-s3`, `py-image` |
| `scripts/test/**`, `scripts/dev/**` | `precommit`, `py-offline`, and the tier whose function changed |
| `contracts/**` | `py-offline`, `fe-unit`, `rust-host` (the contract readers on each side) |
| `phone/**` | the five Mac tiers |
| anything | `precommit`, `release-checks` (via `preflight.sh`, which Q9 runs) |

The paths above are today's; after the layout lane the compose overlays are under `deploy/compose/` (already in
the `deploy/**` row) and the requirements files under `requirements/` (read the `requirements*.txt` row as that
folder).

## 6. Effort and critical path (wall clock, lanes in parallel)

| Part | Wall time |
|---|---|
| Wave 0, what is left (the last two cleanup lanes, the layout lane, the whole-repo hook run, the images and S0) | 4 to 6 h |
| Wave 1 (21 lanes; longest F1, F2, E1a at 5 to 6 h; merges in batches as lanes finish) | 6 to 7 h |
| Wave 2 (21 lanes, each starting as its predecessors merge; longest F7a, F19a, F19b, F15, E7, E8 at 5 to 6 h) | about 6 h after the first wave-1 merges, so it overlaps wave 1's tail |
| Wave 3 (12 lanes, 14 with DS1 and E9b). Its length is the installer chain: F17b merges about 10 h after wave 1 starts, then E4b (4 h), E4a (5 to 6 h), each with an Opus review, then Q8b (4 h); DS1 (5 to 6 h) sits between E4a and the docs lanes when it runs | ends about 25 h after wave 1 starts, about 31 h with DS1 |
| Coding window, waves 0 to 3 end to end | **about 29 to 31 h** (35 to 37 h with DS1 and E9b). Plan 25 added about 8 of these hours: before it the window was 20 to 23 h |
| Coordinator merge work | about 65 merges in batches, each with a Sonnet card review run as a parallel agent, the guard tests per batch, the schema dump after a batch with a migration, and the Opus reviews (PD0, F7a, F14, F17a, F17b, F19a, DS1, Q6, C7, and plan 25's E2, E5, E7, E4b, E4a, E9a, E9b): inside the wave times above when the reviews run in parallel, except E4b's and E4a's, which are on the chain |
| C3 and C4 on the GPUs | inside the coding window |
| G0 | 3 h |
| R (with the Mac tiers; C7 and Q9's draft beside it) | 10 to 12 h |
| C1 fix round with C2's short rows beside it, then Q9 | 5 to 7 h |
| S0, three runs of about 20 minutes | inside wave 0, R and C6 |
| RR | 2 to 6 h |
| C6 (with the iPhone re-test) | 6 to 8 h |
| **Coding through tag** | **about 55 to 67 h: 2.3 to 2.8 days around the clock** (6 h more when DS1 runs in wave 3) |
| C8 benchmarks | 35 to 45 h in booked quiet windows, after the tag |

**Critical path:** what is left of wave 0 (the layout lane) → LD1 and F17a → F17b → E4b → E4a → Q8b → G0 → R → C1 →
Q9 → RR → C6 → tag: the installer chain, one lane at a time on `setup-openprocessor.sh` and `openprocessor`. A
second path is about two hours shorter: F1 and F2 (RAW) → F7a → E9a → Q8a. The GPU work (C3 → F9, C4 → DS1) runs
beside both and joins at wave 3; DS1, when it runs, is on the path (it follows E4a, and Q8a and Q8b follow it).
**The one lever that shortens the window** is the exception plan 25 named and the coordinator declined: E4b's few
call lines merged hunk by hunk beside F17b in wave 2 (about 4 hours saved, for a three-way merge in the
installer). The plan keeps one lane at a time on those files.

**What would make it longer, said plainly:** a second fix round (each adds 6 to 10 h: fix lanes, RR, and C6 again if
the fix lands after the build); many reds across new lanes in R; the Rust build queue or the data disk (below 250 GB
free no new build starts); a slow `py-db` tier; the tracker truth sets or the owner's reference generator not ready
(C3 and F9 then trail and F9 moves into C1); the Mac or the phone not free when R or C6 needs them (the tag waits); merge
conflicts in shared files; an Opus review that sends a plan 25 lane back (sign-in E7 and the installer cards E4b and
E4a are the riskiest late changes of the round: a blocking finding on E4a moves Q8b and the gate by its fix time);
the owner's items (phone plugged in, the short blind audit, the tracker generator). If the
owner wants a date, the items that can move after the tag without breaking a tier are C8's #506 ladders and 1M rows,
the Immich rows and the paper rows (all of C8 is already after the tag).

## 7. Review responses (independent review of 14 Dec 2026)

Every BLOCKING and SHOULD-FIX finding was checked against the code and applied, except where this table says otherwise.

Read with the owner's answers of section 3: the rows below that name F10 and F11 describe cards now held (plan 15
section 14), and the F14 and F15 of rows B3 and B6 were withdrawn drafts for #509 and #512; those codes now name the
new cards of plan 23 (F14 to F19, A0, A1). C5 is folded into R (the Mac tiers) and C6 (the iPhone re-test).

| Finding | Response |
|---|---|
| B1 #498 not covered | applied: lane LD6 adds a real `vlm_live` acceptance phase; the close text says what ran |
| B2 close-out order | applied: code changes, then Q9 (with `VERSION`), then the rerun rule, then C6 on that exact head, then the tag. **Changed:** the rerun rule maps changed paths to tiers by area, not by the `paths` key of `tiers.toml`, because that key lists test folders (`tests/`, `engine/video_engine/tests`), which a code change does not touch |
| B3 F14 and F15 | applied: OQ1 and OQ2 now recommend "later"; plan 23 keeps the known file sets so a yes leads to a short planning pass, not guessed cards |
| B4 executor rule | applied: the fail-closed `tensorrt` refusal stays; only `auto` runs an upload on `rust`, loudly; plan 22 §4.3, §4.6 and PD1 changed |
| B5 onnx and the export image | applied: LD2 keeps the allowlist lines with the reason unless a modelopt release allows onnx 1.22; C4's pass branch removes modelopt and bumps onnx |
| B6 shared files | applied: waves 3 and 4, explicit exclusions (Q3b, Q3d, Q8), named pages for F6 and PD4, Q6 owns the writers it deletes; F15 is gone |
| S1 F10 facts | applied: `ix_video_object_tracks_seen` exists; only `ix_video_still_boxes_parent` is missing; queue `jobs`; SciPy `DisjointSet`; `VEHICLE_CLASSES` location |
| S2 frontend types | applied: F10 owns `export_api_contracts.py`; PD3 pins hand-written model types; F7 extends its two pin tests |
| S3 Q1 vacuous hooks | applied: the staged-diff hooks get whole-repo answers; `covers_hooks`; `tests/test_tooling_config.py` extended; the checklist line; a wave-0 baseline run |
| S4 duplicate checks | applied: G0 runs `precommit`, `release-checks` and `py-db` through `round.sh`, and those results count for R |
| S5 hidden wave, stale headers, effort | applied: waves 3 and 4; the final status pass is Q9's; coordinator time and C8 prep budgeted; 7 to 10 days |
| S6 disk | applied (plan 23 section 2, section 4 here) |
| S7 helper modules | applied: Q2d owns the helper modules, the three other helpers and Q2b's gaps; `py-db` in G0 |
| S8 Q5 premise | applied: Q5 shrunk to its real leftovers |
| S9 LD5, LD2 done items | applied |
| S10 C3 rows | applied: R3, R8 and the truth-set preparation added |
| S11 old-list rows | applied: each row now names its step (C2, C6 or C8). Not done: naming an existing test id per row; each lands in a named live or browser row instead |
| S12 second changelog, vision page | applied: Q9 owns both |
| S13 plan 22 | applied: class tests in PD2; the vocabulary leak named and made PD2's security test; the export worker tier; PD1's readers; a generated family list |
| S14 F13 red rule | applied: planted mutations; each config route of #497; the 0.7.0 evidence for #490; the sharing pick in C6 |
| S15 F3, F7 | applied: both in wave 2 after F2 |
| S16 `.test_durations_db` | applied: Q1 owns the tier change; the coordinator commits the file after G0 |
| S17 fresh clone | applied (G0 step 4, OQ13) |
| S18 owner questions | applied: OQ15 added; OQ1 to (b); OQ8 and OQ14 decided from the standards |
| S19 names | applied (F11, plan 22 §4.7) |
| S20 citations | applied on F13, Q3a to Q3c, Q6, LD4 |
| S21 Q6 reader rule | applied |
| S22 LD3 Android path | applied (fallback copy) |
| N1 to N13 | applied, except N8: the private test-round runbook is not linked from a public plan; the private round list links it. N9 is moot (Q10 merged; Q9's final pass covers `06a`) |

## 8. Second review (14 Dec 2026, against the code at `978724f467`)

An independent review read every card of waves 1 to 3 and the close-out against the code and applied its fixes in
plans 21 to 24. What changed, by kind:

| Kind | What was fixed |
|---|---|
| Facts that were wrong | `nvidia-modelopt` does not leave with DeepStream (the TensorRT engine builds import it), so nothing removes it and `onnx` stays as LD2 leaves it; the ingest stage choice is named `stages` on the wire, not `processing` (F19, #509's comment); `SHIPPED_PROFILES` is in `video/test_support.rs` (F9); `s3_client_for` is in `storage/s3.py` (F17) |
| Things an install would have lacked | F17's new script folder was in no image and its CLI library in no release manifest; PD1's served list was a `contracts/` file read at run time, which the Python images do not hold; F18's new table had no model, schema plan, leak seed or refresh rule; a library-only install cannot run the converter worker (owner item) |
| Parallel work that would have collided | `processing_plan.py` (F7a and F19a), the Rust front's `/v1` routes (F19b and A1-1), the DeepStream delete against five wave-2 lanes (now DS1 in wave 3 with a card), F9's docs page against Q8a; plan 23 section 4 now lists every shared file and its order |
| Lanes that could not have handed back green | a lane with a migration cannot regenerate the schema dump: one named red, settled with `lane_check.sh` (section 4) |
| Cards too large or too vague | F7 and F18 split in two; DS1 written; F16b's install tiers named; unknowns resolved from the code in F7, F8, F9, F12, F13, F15, F16, LD1, LD3, LD5, PD2, PD3 |
| Tests | each card names the tier of every pending test; PD1 and PD2 add live tests so round R proves the plug-in detector flow; the flow table of step R names an end-to-end proof for every user flow |
| The owner's direction on short proofs | the car-wheel example is one small size with no accuracy bar; the two-host run, the loop rate, the captions row and every C2 row are short; the full-size runs left the round; S0 is the one named preliminary speed check |

## 9. Plan audit (15 Dec 2026, against the code at `8ebd5cdbe5`)

An independent second audit read plans 21 to 25 against the current tree (after the cleanup: the retired names
removed, the exception renames, revision 0098, the typed test fakes, the one plan helper) and against the two
lanes still open (`v8-c2-schema` with revision 0099, `v8-c2-services`). Plan 25 had not been reviewed before. Names
were checked by script (every backticked path of the five plans against the tree, about 900 identifiers against
the code) and the suspect ones by hand. **15 blocking and 22 should-fix findings, all applied in plans 21 to 25.**

| Kind | What was fixed |
|---|---|
| Blocking: plan 25 was in no wave and no shared-file table | its 15 cards are in the wave tables of section 5 and in plan 23 section 4; the installer chain is LD1, F17b, E4b, E4a, then DS1 and Q8b; the compose files, `cli_*.sh`, `config.sh`, the retired-settings lists and `curation.py` have an order |
| Blocking: work already done or impossible as written | plan 25's E3 owned the `CROPWRIGHT_*` removal that lane `v8-c2-config` had merged (names, a test file and a function that no longer exist); E9b's start condition could never be true (it waited for a wave-3 lane to be merged when wave 3 starts): it now runs in wave 3 only when DS1 does, else after the tag |
| Blocking: lanes that would have collided | the docs lanes Q8a and Q8b ran beside the cards that rewrite the same pages and CLI files: they are now the last lanes; the layout lane had no place: before wave 1; `docs-site/sidebars.ts` still named a page E1b deletes (the docs build would fail) |
| Blocking: lanes that could not have handed back green | five lanes would each have written "the next" revision: numbers are reserved (`0101` to `0105`, base `0100`, the calendar index of the red-fix lane); `lane_check.sh` does not accept a migration lane's one red, and the open step to settle it had no owner: settled as a hand-back rule, no code; F14 starts using a table the table-use guard lists as unused: it owns that line |
| Blocking: owner decisions not yet in the cards | the `/v1` twins were still "if the owner says yes"; plans 22 and 24 kept the upload refusal on the `tiny` and `small` footprints (now gap 9 of plan 22, code in PD1, the installer in LD1, row PD-W8) |
| Blocking: no proof | no tier of the round runs the mail catcher or the OIDC provider, so plan 25's sign-in and email cards named a tier that would not test them: the accounts and sharing kits run as C2 and C6 rows and the cards own what the kits need; the upgrade proof of plan 25 had no owner: E4a extends the upgrade acceptance phase |
| Blocking: an install would have lacked files | the two new installer libraries of plan 25 were in no release manifest |
| Blocking: a design gap a lane would have filled by guessing | settings that leave the environment are read today by synchronous helpers with no session, and the revision cache is async: plan 25 section 4.5 now fixes how code reads a setting (the entry point reads once and passes the section down) |
| Should-fix: facts | wave 0's state; the Q11 code items (done) and the open lanes of two older plans, now traced in section 2.8; names in plan 25 (`RevisionConflictError`, the retired-settings lists, the reader count of the prefix); the effort table and the critical path, which is now the installer chain |
| Should-fix: file lists | plan 25's cards own every reader of their names (harness overlays, helm, bench and release scripts, docs sentences), the router import line, the key pin test, the leak tables; DS1 edits the env catalog, not the generated template; A0 knows plan 25's lanes and routes |
| Should-fix: tests and notes | the flow table has rows for the fresh install with the short env file and for settings in the app, and the upgrade row says what it asserts; the rerun table knows the new files; Q9 has the upgrade-note items of plan 25, of the two schema drops and of the export worker; G0 checks the generated env outputs |

**Not resolved, and why:**

1. **Plan 26 (the layout) was not written when this audit ran.** The cards name today's paths and a rule says
   plan 26's table of old and new paths wins. When plan 26 lands the coordinator checks it against plan 23
   section 4, in particular where the root `docker-compose.yml` and the overlays' `env_file` lists end up (E4a) and
   that the layout lane really merges before LD1 and LD2 start.
2. **Two cleanup lanes were still open** (`v8-c2-schema`, `v8-c2-services`). The cards assume revision 0099 as the
   base head; if `v8-c2-schema` does not merge, the reserved numbers stay valid and F13's note about the dropped
   column is moot. Q5's merge could not be confirmed from the history.
3. **Plan 25's appendix (515 rows with file and line) was not re-read row by row.** E1a's first step rebuilds it
   from the code and reports every difference, which is the cheaper check.
4. **The idle cost of the export worker on a `tiny` install** is not known; row PD-W8 measures it.

**For the owner (each with the recommendation the plan follows):**

- **DS1 when the video gate passes in time.** Since plan 25 it starts after the installer cards and adds about 6
  hours to the coding window. Recommended: keep the rule of section 3 (wave 3 only if C4 passed before wave 3
  starts), and say now if you would rather have it after the tag in every case.
- **The database commit tier** (`make test-db-commit`, the open lanes of the database test plan). It changes no
  product code and its measurement needs database runs. Recommended: after the tag, using the numbers of this
  round's database tier; say if it must be in the release.
- **Sign-in settings move into the app late in the round** (plan 25 E7, accepted). It is the riskiest change of
  the env work; its proof is the accounts kit in C2 and C6 and the escape command. Recommended: keep it, and
  hold it back to right after the tag only if its Opus review finds a blocking problem.

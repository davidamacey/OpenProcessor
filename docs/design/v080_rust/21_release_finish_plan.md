# Plan 21: finishing 0.8.0 (master plan of the last round)

Status: **plan only; the owner answered every question (section 3) on 14 Dec 2026.** Written 14 Dec 2026 on `int/v080`
at `7df2d2306e`; revised the same day after an independent review (section 7), then from the owner's answers and his
direction on speed (maximum parallel lanes, tests in rounds only, coding through tag in about 2 to 3 days), names
re-read at `430cd60681`. Merged since: plans 21 to 24 and lanes Q1, Q2a, Q2b, Q2c, Q7, Q10 and Q11 of plan 24 (`int/v080` at `5155532537`).

The round is planned in four files. Each stands alone for the lane that reads it:

| File | What it holds |
|---|---|
| this file (21) | the goal, the traceability of every open item, the owner questions, the waves, the test and close-out sequence, effort and critical path |
| [22_plugin_detectors_plan.md](22_plugin_detectors_plan.md) | your own YOLO detector as a pipeline stage (design and lanes PD0 to PD4) |
| [23_feature_lane_cards.md](23_feature_lane_cards.md) | the feature lanes F1 to F19 and A0, A1 (camera RAW, face filters in projects, tracker, sharing screens, issue tests, the auto-label review, the car-wheel example, the move to a bucket, captions, processing plans, the API cleanup) and the rules every lane follows |
| [24_repo_quality_plan.md](24_repo_quality_plan.md) | repo quality lanes Q1 to Q11b and the little-details lanes LD1 to LD6 (database queries, dead code and baselines, whole-repo hooks, docs, small leftovers, the old plans of OQ9, the real-VLM acceptance phase) |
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
unneeded routes, no legacy request flags (OQ1). Nothing is pushed or published without the owner's yes.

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
| #509 processing plans P2 to P4 | P1 built; legacy flags remain | **in 0.8.0, breaking (OQ1)**: F19a, F19b, F19c; close at C6 | "Done in 0.8.0. `/analyze` and `/analyze/batch` take a processing plan (named branches, with optional `if_detected` conditions), and core `/ingest`, `/ingest/batch` and `/ingest/directory` take the same `processing` stage choice as the project upload routes. The legacy request flags (`include_embedding`, `include_face_embeddings`, `enable_ocr`, `enable_detection`, `enable_faces`, `enable_clip`, `detect_near_duplicates`, `defer_heavy_ops`) are removed with no compatibility period; the upgrade notes show the old and the new request for each route. The curation policy plan is each project's stored processing choice. Before and after speed rows are in the release benchmarks. Closing." |
| #512 assist-loop review queue, metrics, measured rate | loop built; no queue or metrics route; `assist_loop_reviews` has no writer | **in 0.8.0 (OQ2)**: F14, F15; the rate in C2; close at C6 | "Done in 0.8.0. A loop run has a review queue (verify, and a blind audit that never shows the machine's class); decisions are written as one label operation and never overwrite a locked item; a metrics route reports labels per hour, crops per label, the precision against the blind audit with its Wilson interval and the review minutes per 100 labels. Cropwright shows the queue and the metrics in the auto-label loop panel. The numbers measured on public COCO are in docs/research/assist_loop_rate.md. Closing." |
| #514 training family registry and single-class exporter | registry for serving exists; training is YOLO26 only | **later (OQ3)**: comment in wave 0 | "Moved to a later release. 0.8.0 serves your own YOLOv5, v8, 11 and 26 detectors; training stays on YOLO26. The later scope also covers training other model types, such as a face detector and a face recognition model, each with its own design." |
| #483 S3-compatible storage | backend built and tested; the move command and a two-host run missing | **in 0.8.0 (OQ6)**: F17a, F17b; the two-host run in C2; close at C6 | "Done in 0.8.0. The S3 backend ships and is tested in the live S3 tiers. `./openprocessor storage move --to s3://<bucket>` copies an install's local store into a bucket, verifies every object against its SHA-256, switches the install only after a clean verify and resumes after an interruption; no database row changes. A two-host run (API and database on one host, workers and training on the other, sharing only the bucket, the database and the broker) ingested, trained, exported and promoted. Closing." |
| #507 optional CUDA MPS overlay | conditional by its own rule | C8 (benchmark 1b decides) | at C8: close as not needed if the GPU is at least 80 % busy and queue time under 20 %; else keep with the numbers |
| #506 public benchmark ladders | valid | C8; publish on the owner's yes | no comment until published |
| #367 second segmenter backend | valid, new feature | **later (OQ4)**: comment in wave 0 | "Moved to a later release. SAM 3 stays the open-vocabulary segmenter in 0.8.0; the likely second backend is a model of the YOLO segmentation family." |
| #84 car-wheel teacher-student example | profile, pack, bake-off profile, 60-photo script to the export, offline walk exist; no train, promote or compare step, no results | **in 0.8.0 (OQ5)**: F16a, F16b; tier `example-wheel` in R; the full size in C8; close after C8 | "Done in 0.8.0. The car-wheel example runs end to end from a clean project on public COCO: SAM 3 finds the wheels, the boxes are exported as a one-class dataset, a YOLO26n wheel detector is trained and promoted, and it is compared with the SAM 3 labels on a held-out set (the table is in docs/PERFORMANCE.md and the wheel guide). The release test round runs a small version of it every release. Closing." |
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
| A2 face filters in labeling projects (plan 17 CQ15) | F7 |
| A3 tracker exporter rectangular buckets (TK8b) | F8 |
| A4 tracker adopted values (TK9), after the comparison run | C3, then F9 |
| A5 plug-in detectors, YOLO family (plan 13 VC10 re-scoped) | plan 22: PD0 to PD4, rows PD-W1 to PD-W6 in C2 |
| plan 15 PV6 vehicle following, PV7's following redaction, PV9's Following screen, rows W1, W3, W4, W6, W7 | **held until after 0.8.0 (OQ11)**: the cards F10 and F11 are kept whole in plan 15 section 14; no row runs in this round |
| #509 processing plans, the API surface (OQ1) | F19a, F19b, F19c; A0, A1-1, A1-2 |
| #512 loop review and metrics (OQ2), #84 car-wheel example (OQ5), #483 the move to a bucket (OQ6), captions (OQ10) | F14, F15; F16a, F16b; F17a, F17b; F18 |
| plan 14 rows R2b, R3 (captures), R4, R5, R6, R8 (the NVIDIA sample loads), R9, R10, R11, the public truth sets and TrackEval, and the reference fixtures of the third-party trackers | C3; the fixture generator is an owner item (section 3, owner items) |
| plan 07 L6 (delete the DeepStream video services after the video gate), live rows E1 to E6 | C4, C6 |
| plan 18 M1 and M2 at scale, fix lanes after measurement | C8 (Locust row 3); fix lanes only from that evidence |
| plan 20 the full round | step R |
| plan 13 VC10 card text stale | PD4 |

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
| B16 DeepStream deletion after the video gate | C4 |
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
| 2 face filters in projects | F7 |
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
| 17 idle-time captions decision | **made in the background (OQ10)**: F18 (no caption model or job exists today) |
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

## 3. Owner answers (14 Dec 2026)

The owner answered every question of this section on 14 Dec 2026; the answers are binding and the plan below follows
them. The question texts are kept short here; the old recommendations are superseded where the answer differs.

| # | Question | Answer | Where it lands |
|---|---|---|---|
| OQ1 | #509: request-driven processing plans on `/analyze` and core `/ingest`, legacy request flags removed | **In 0.8.0; break the API** ("break the api, don't have unnecessary api endpoints, we need a clean project"): no deprecation period, no shim. Plus an audit of the whole API surface with the unneeded routes deleted | F19a, F19b, F19c (plan 23); A0 audit and A1 cleanup (plan 23); the breaking changes listed for users in Q9's upgrade notes |
| OQ2 | #512: assist-loop review queue, metrics, measured rate | **In 0.8.0**, with the Cropwright screen, so that the loop works and is shown properly | F14 (server), F15 (screen); the measured rate in C2; the owner's one-hour blind audit (owner item) |
| OQ3 | #514: training more model families, single-class exporter | **Later.** Later scope also covers training other model types (a face detector, a recognition model and the like) | comment in 2.1 |
| OQ4 | #367: a second segmenter backend | **Later.** SAM 3 stays the open-vocabulary segmenter; a later second backend is likely the YOLO segmentation family | comment in 2.1 |
| OQ5 | #84: the car-wheel example | **In 0.8.0**, in the codebase as the end-to-end example **and** a test script: auto-segment, label, train, on public COCO only | F16a, F16b; tier `example-wheel` in R (small size); the full size in C8 |
| OQ6 | #483: the local-to-bucket move and a two-host run | **In 0.8.0** | F17a, F17b; the two-host run in C2 |
| OQ7 | research issues #406, #398, #365, #347 | **Check the code**: close what is done, move the rest off 0.8.0 | checked: none is done (table 2.1a); milestone removed, comments posted in wave 0 |
| OQ9 | the three old design plans | **Delete only if outdated; keep any whose techniques are still in the code or worth reviewing** | per-plan verdict in plan 24 card Q11: keep `gpu_decode_plan.md`, delete the other two after the listed repoints (lane Q11b, wave 1) |
| OQ10 | four library refinements | Follow industry practice and successful projects. MobileCLIP utility keep-out 0.909 against the 0.95 bar: **accepted as the model's limit**, documented, no work. Captions: **made as a background task** (not built today). Sentence language into search: **no special handling**. Blur and sharpness: **prior-art check**, a card only for a real gap | captions: F18; keep-out sentence: Q8; sentence language: nothing (section 2.6, task 18); blur: matches prior art, no card (section 2.6, task 15) |
| OQ11 | vehicle following without the staged drive | **Hold: not in 0.8.0.** Following ships with the owner's staged follow drive (W4), after the release | F10 and F11 moved to plan 15 section 14; nothing of following in this round |
| OQ12 | plan 22 PD-Q1, own plate detectors | People bring **any** compatible detector (plates, objects, ...), upload it, it converts, they detect with it **in the library and in projects**. The privacy stage itself stays fixed (PD-Q1 (a)) | plan 22: library use proven in PD2's tests and row PD-W7 |
| OQ13 | the fresh-clone check | **Yes** | G0 step 4 |
| OQ15 | the tag and the Mac and iPhone run | The Mac Studio is reachable on the same ssh and the owner plugs the phone in, so the Mac tiers and the iPhone re-test **run in the round**; the tag waits for them | Mac tiers in R (track `mac`), the iPhone re-test in C6; the Mac slot is booked with the peer session over relay |

**Decided from the standards, not asked:** the retired-settings cut line of code_cleanup L8 (delete every name retired
before 0.7.0) and marking row-security helper functions `LEAKPROOF` where shown safe (plan 24 card Q3b). The library
scan bound gets a test and docs but no new cap (plan 24 LD1).

**Owner items (actions, not decisions):** the iPhone UDID, the Apple team id and the cabled phone (before R's Mac track
and C6); the third-party tracker reference generator (refused to agents; before C3, else C3 runs without those rows and
says so); one hour of blind-audit review in the F15 screen on the C2 loop run (#512's precision and review minutes);
approving any push (CI on `int/**`); installing packer (sudo); the delete list of scratch folders and the image
`op-local/openprocessor-postgres:fix`; the changed-file repair on the owner library (after C6); the staged follow
drive W4 (after the release, with following).

## 4. Principles of the order

- **Maximum parallel coding.** Each wave fires every lane whose files are free at once (15 to 22 lanes in a wave),
  Sonnet unless a card says Opus. A lane is sized so it finishes in about 4 to 6 hours; a bigger card is split (F16,
  F17, F19, A1, Q8 are split for this reason). A lane in a later wave starts as soon as the lanes it names have
  merged, not when the whole earlier wave is done.
- **Code once.** No lane writes code a later lane rewrites. Files are owned by one lane at a time; where two lanes need
  one file, the later lane starts after the earlier one merges (each card names it).
- **The repo is cleaned first** (owner, 14 Dec 2026, binding): dead code, lint, formatting and suppressions toward
  zero in wave 0 (Q2d, Q3a to Q3d, Q4, Q5, Q6 and `v8-guard-reds`, running now on `int/v080` at `5155532537`). Feature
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
- Models: Opus for planning, review and the risky lanes the cards name (A0, Q6, and the reviews of PD0, F7, F14, F17a,
  F17b, F19a, C7); Sonnet for implementation; Haiku for mechanical work.

## 5. Waves, gate, round and close-out

Hours are agent wall time per lane; a wave's wall time is its longest lane plus the merge batch. Every lane card is in
plan 22, 23 or 24 as named.

### Wave 0 (now: the cleanup lanes and the open steps; about 4 to 6 hours)

| Step | Who | Needs | State |
|---|---|---|---|
| Plans 21 to 24, the owner's answers applied | planning lanes | | merged when this lane merges |
| Q1 whole-repo hooks, Q2a to Q2c plan-test ports, Q7 developer docs, Q10 status headers, Q11 older plans | lanes | | merged |
| **Cleanup first:** Q2d plan helpers and guard, Q3a to Q3c Python baselines by directory, Q3d test ratchets, Q4 frontend suppressions (not the three sharing screens F12 links), Q5 Rust leftovers, Q6 unused schema (keeps following's held schema and what F7 and plan 22 need), `v8-guard-reds` (the seed-recipe and helper-import guard failures) | lanes, cards in plan 24 | | running on `5155532537`; wave 1 starts on the tree they leave |
| PD0 review of plan 22 | Opus lane, 1 to 2 h | nothing | open; PD1 and PD2 start when it is applied |
| Both hook stages on all files with durations, on the tree the cleanup lanes leave (Q1 is merged; a red or a hook over 120 s goes to one fix lane) | coordinator | the cleanup lanes merged | open |
| GitHub: close #499; comment #513 (OS-8); the OQ3, OQ4 comments; the OQ7 comments and milestone removals of table 2.1a | coordinator with `gh` | | open |
| Copy the phone references to the host's test inputs folder (before LD3 merges) | coordinator | nothing | open |
| Build the images once from the head the cleanup lanes leave, for C3 and C4; fetch the tracker truth sets and TrackEval | coordinator | the cleanup lanes merged | open |

### Wave 1 (all at once, on the cleaned tree; about 6 to 7 hours wall)

Rust slots: F1 and F2 build first; PD1 and F8 have small Rust tests and build in the third slot, after their Python
parts. LD2 merges first (the `rawpy` pin F2's tests need; the coordinator installs new pins into the shared `.venv`).
F1 merges before F2. PD1 and PD2 start when PD0's findings are applied (the first hour or two).

| Lane | Card | Model, effort | Hours | Rust |
|---|---|---|---|---|
| A0 API surface audit (planning, writes the delete list into plan 23) | plan 23 | Opus high | 2 to 3 | |
| LD2 dependencies (onnx kept with its reason unless modelopt allows 1.22; orjson; rawpy) | plan 24 | Sonnet medium | 2 | |
| F1 RAW decode in the frame engine | plan 23 | Sonnet high | 5 to 6 | slot 1 |
| F2 RAW hybrid | plan 23 | Sonnet high | 5 to 6 | slot 2 |
| F4 format sweep tool | plan 23 | Sonnet medium | 3 | |
| F8 tracker exporter rectangular buckets | plan 23 | Sonnet medium | 3 | slot 3 (small) |
| F12 sharing screens linked | plan 23 | Sonnet medium | 3 | |
| F13 issue tests and DB details | plan 23 | Sonnet medium | 3 to 4 | |
| F14 assist-loop review queue and metrics, server (Opus review) | plan 23 | Sonnet high | 5 | |
| F16a car-wheel example script, manifests, dry run | plan 23 | Sonnet medium | 3 to 4 | |
| F17a storage move, the Python half | plan 23 | Sonnet high | 4 | |
| F18 captions in the background | plan 23 | Sonnet medium | 5 | |
| PD1 served family list, refusals, executor rule pinned | plan 22 | Sonnet high | 4 | slot 3 (small) |
| PD2 detector catalogue, the leak closed, library use | plan 22 | Sonnet high | 4 | |
| Q11b old-plan repoints and two deletes (OQ9) | plan 24 | Sonnet low | 2 | |
| LD1 install, deploy and jobs details | plan 24 | Sonnet medium | 3 | |
| LD3 phone references and hint kinds | plan 24 | Sonnet medium | 3 | |
| LD4 test-integrity details, #513 | plan 24 | Sonnet medium | 3 to 4 | |
| LD6 real catalog VLM acceptance phase (#498) | plan 24 | Sonnet medium | 3 | |

Beside wave 1 on the GPUs (coordinator): **C3** tracker comparison (arms A0 to A9, A11 now; A10 after F8 merges) on
GPU 0, **C4** video gate on GPU 2 (timed part in a quiet window). Both need the owner's tracker reference generator run
first, else C3 runs without those rows and says so.

### Wave 2 (each lane starts when the lanes it names merged; about 6 hours wall)

Rust slots: F19b, A1-1 and F5; `v8-ds-delete` (only if C4 passed) when one of them merges.

| Lane | Starts after | Card | Model, effort | Hours | Rust |
|---|---|---|---|---|---|
| F3 format set | F2 | plan 23 | Sonnet medium | 3 | |
| F5 memory formulas real-sample mode | F1, a free slot | plan 23 | Sonnet medium | 2 | yes |
| F6 RAW docs | F1, F2 | plan 23 | Sonnet medium | 2 | |
| F7 face filters in projects (Opus review) | F2 | plan 23 | Sonnet high | 5 to 6 | |
| F15 assist-loop review screen | F14 | plan 23 | Sonnet medium | 4 to 5 | |
| F16b car-wheel tier and guide | F16a, LD6 | plan 23 | Sonnet medium | 2 | |
| F17b storage CLI, installer switch, two-host script, docs (Opus review) | F17a, LD1 | plan 23 | Sonnet high | 4 | |
| F19a `/analyze` plans (Opus review) | F2, A0 | plan 23 | Sonnet high | 4 to 5 | |
| F19b core ingest takes `processing` | A0 | plan 23 | Sonnet high | 4 to 5 | yes |
| F19c bench clients, both request shapes | A0 | plan 23 | Sonnet medium | 3 | |
| A1-1 API cleanup, part 1 (files no open lane owns) | A0, F14 | plan 23 | Sonnet high | 4 to 5 | yes |
| PD3 Add a detector screen | PD1, PD2, F12 | plan 22 | Sonnet medium | 4 to 5 | |
| LD5 benchmark tooling | nothing | plan 24 | Sonnet low | 1 to 2 | |
| `v8-ds-delete` (plan 07 L6 and LD2's follow-up) | C4 passed | plan 21 C4 | Sonnet medium | 3 to 4 | yes |
| code items Q11 reported | per item | plan 24 | Sonnet medium | 1 to 2 each | |

### Wave 3 (last; about 4 hours wall)

| Lane | Starts after | Card | Model, effort | Hours |
|---|---|---|---|---|
| A1-2 API cleanup, part 2 (routes in files wave-1 and wave-2 lanes owned) | those lanes | plan 23 | Sonnet high | 3 |
| F9 tracker adopted values | C3 | plan 23 | Sonnet medium | 3 |
| PD4 detector docs | PD3, F19a, F19b, A1-1 | plan 22 | Sonnet medium | 2 to 3 |
| Q8a, Q8b user docs, CLI help and errors (two lanes) | F6, F16b, F17b, F18, LD1 | plan 24 | Sonnet medium | 4 each |

### Gate G0 on the merged tree (coordinator; about 3 hours)

1. `npm ci` in the main checkout's `frontend/` and `docs-site/`; new Python pins in the shared `.venv`.
2. The offline guard tests after the last merge (they are also the `standards-guard-tests` hook), one Alembic head.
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
  `example-wheel` (small size, budget 60 minutes), and the five Mac tiers on the `mac` track (`ios-unit-ui`,
  `ios-screens`, `ios-device`, `android-unit-core-device`, `android-screens`, with LD3's reference inputs and the cabled
  iPhone).
- **GPUs:** GPU 0 (A6000) for the `gpu0` track (`rust-gpu-device`, `native-parity-real`); GPU 1 (3080 Ti, 12 GB) for the
  `stack-gpu` track; GPU 2 (A6000) for the installs (`inst`, including `example-wheel`). `CUDAKIT_REQUIRE_GPU=1`. No
  other stack on those cards in the window.
- **Inputs:** the host's `scripts/test/test_inputs.env` plus `OP_R3_VIDEO_DIR`, `OP_R3_VLM_ID`, `OP_R3_METRICS_URL`,
  `OP_UI_ACCEPTANCE_DATA_ROOT`, `OP_TRT_TEST_MODELS`, `OP_R1E_LIST`, `OP_EXAMPLE_COCO_CARS_DIR`.
- **Bar:** zero failures, zero unlisted skips, zero not-run.
- **Beside R:** C7, the whole-app Opus review of the merged change set and of the test and CI pipeline as a whole (it
  reads code, it needs no stack); Q9 drafts the release notes from the lanes' hand-backs.

### Close-out, in this order

The release must pass every tier **on the commit that is tagged**, and the images tested must be the ones built from
that commit. So all code changes come first, then the version bump, then the reruns, then the final build.

| Step | What | Who | Wall time |
|---|---|---|---|
| C1 | one fix round: the reds of G0, R and C7, one fix lane per area, all at once | Sonnet lanes | 3 to 5 h |
| C2 | beside C1, on the GPUs R freed: RAW W8 rows (plan 08 F1 to F10 on the three-stack bed, `HOST_NEED_SAMPLES`; a red opens plan 08's M2 card); PD-W1 to PD-W5 and PD-W7 (the library end to end); the workspace faces ingest row; **OCR FP16 against FP32** with `scripts/bench/ocr_precision_accuracy.py` and `engine/crates/frame_engine/tests/ocr_accuracy_device.rs` on an A6000 for both executors, results under `docs/benchmarks/precision_accuracy/`; #510 small profile on GPU 1; the phone 4 GiB S3 finish row; **the two-host S3 run** (F17b's `scripts/test/two_host_s3.sh`, GPUs 0 and 2, 2 to 3 h); **the assist-loop rate** (a budgeted loop with the catalog VLM on public COCO, `GET .../metrics` read at its end, numbers to `docs/research/assist_loop_rate.md`; the owner's one-hour blind audit in the F15 screen adds the precision and review minutes); **captions per minute** (F18, 500 public COCO photos, GPU 1); F19's "after" speed rows; MobileCLIP captured, fusion, GPU memory and culling real-photo rows; plates W8, W9, 18.8, 18.9 and G-1 to G-16; video quality rows 14.7 and 14.8 on the owner's own videos (read only) | coordinator | 6 h (parallel GPUs) |
| Q9 | release notes lane: both changelogs, upgrade notes with **every breaking API change for users** (F19's removed request flags with one old and one new request per route; A1's deleted routes and the `/v1` twins with what to call instead), `docs/releases/v0.8.0.md`, `VERSION` 0.8.0, the vision page, the final status headers; ends with `scripts/release/preflight.sh --version 0.8.0` green | Sonnet lane | 2 h after C1 (drafted during R) |
| RR | **rerun rule** (below) on the head after C1 and Q9 | coordinator | 2 to 6 h |
| C6 | final build on **exactly that head**: images once, Trivy with the reasoned allowlist; TensorRT engines for the A6000; both layouts (plan 07 E1-a to E1-h, E2, E3 to E5) and the Windows laptop (E6); `acceptance_run.sh --upgrade-from v0.7.0 --strict` on its own install; the test install upgraded; browser rows at desktop and 430 px, viewed (every new screen of this round: the Add a detector page, the loop review screen and metrics, the captions in the info panel, the sharing screens; the OCR badge states; the plates screens; the model sharing consumer pick; a portrait video's storyboard; the old-list rows 9.1, 10.1, 10.6, 10.2, 10.3, 14.1, 14.2, 14.6, 14.9 to 14.11, 14.16, 18.6, 18.7); account security rows on the https install; Dependabot triage; **the owner's iPhone backup re-test** against this install (15 stills, 13 Live clips, the pass bar of the phone async ingest plan section 9.4.2; the Mac booked with the peer session over relay); the GitHub closes of section 2.1 | coordinator with the owner for the phone | 6 to 8 h |
| T | local annotated tag `v0.8.0` on the C6 head, once every tier, the Mac tiers and the iPhone re-test passed (OQ15); no push without the owner | coordinator | |
| C8 | benchmarks on the C6 images (they need no tag), in the runbook's order: prep first (stack A's export image, TensorRT plans for stacks A and B, stack B images, the Immich install with MobileCLIP engines, Locust seeding of about 3 h); 1a native against TensorRT per family; 1c nsys on 200 COCO photos; 1b three stacks and v0.7 against v0.8 for the paper (F19c's two request shapes); 1d the Immich comparison (matched cells); 3 Locust with plan 18 M1 and M2 (fix lanes only from that evidence); VectorChord 1M text (R.2); #506 ladders; #507 by its rule; **the car-wheel example at full size** (3,000 and 500, budget 4 h; its table into `docs/PERFORMANCE.md` and the guide). Then stop and present the results. Soak last | coordinator, booked quiet windows | 35 to 45 h, after the tag |

C3 (tracker comparison; plan 14 rows R2b, R3 captures, R4, R5, R6, R8 NVIDIA sample loads, R9 to R11; the public truth
sets UA-DETRAC, CityFlowV2, MOT17, MOT20, DanceTrack with licences checked, evaluation only, and TrackEval) and C4 (the
video gate: our video engine against the DeepStream engine, G-track, G-detect, G-speed, G-vram, the timed part on an
A6000 in a quiet window; **pass:** lane `v8-ds-delete` deletes `video-engine-0` and `video-engine-1`, the installer's
video tier prompt, points `OP_VIDEO_ENGINE_URLS` at the frame engine, updates the docs and adds a compose test that none
is left, and does LD2's follow-up: remove `nvidia-modelopt` and the DeepStream quantize path, onnx to 1.22 in every
requirements file, the six onnx allowlist lines and the dependabot cap deleted; **fail:** keep both, record the rows,
the owner decides) run beside waves 1 and 2, as section 4 says.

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
| `docker/**`, `Dockerfile`, `docker-compose*.yml`, `setup-openprocessor.sh`, `openprocessor`, `scripts/lib/**`, `scripts/release/**`, `deploy/**` | `py-image`, `acceptance`, `acceptance-upgrade`, `install-trt`, `py-export` |
| `export/**`, `models/**` | `py-export`, `py-gpu`, `install-trt` |
| `scripts/examples/**`, `examples/**`, `scripts/datasets/**` | `example-wheel` |
| `phone/**` | the five Mac tiers |
| anything | `precommit`, `release-checks` (via `preflight.sh`, which Q9 runs) |

## 6. Effort and critical path (wall clock, lanes in parallel)

| Part | Wall time |
|---|---|
| Wave 0 (the cleanup lanes, running now; PD0, A0's start and the open steps beside them) | 4 to 6 h |
| Wave 1 (19 lanes; longest F1, F2 at 5 to 6 h; merges in batches as lanes finish) | 6 to 7 h |
| Wave 2 (15 lanes, each starting as its predecessors merge; longest F7 at 5 to 6 h) | about 6 h after the first wave-1 merges, so it overlaps wave 1's tail |
| Wave 3 (5 lanes; longest Q8a, Q8b at 4 h) | about 4 h |
| Coding window, waves 0 to 3 end to end | **about 20 to 23 h** |
| Coordinator merge work | about 50 merges in batches, each with a Sonnet card review run as a parallel agent, the guard tests per batch, and the Opus reviews (PD0, F7, F14, F17a, F17b, F19a, Q6, C7): inside the wave times above when the reviews run in parallel |
| C3 and C4 on the GPUs | inside the coding window |
| G0 | 3 h |
| R (with the Mac tiers; C7 and Q9's draft beside it) | 10 to 12 h |
| C1 fix round with C2 rows beside it, then Q9 | 5 to 7 h |
| RR | 2 to 6 h |
| C6 (with the iPhone re-test) | 6 to 8 h |
| **Coding through tag** | **about 46 to 59 h: 2 to 2.5 days around the clock** |
| C8 benchmarks | 35 to 45 h in booked quiet windows, after the tag |

**Critical path:** the wave-0 cleanup → F1 and F2 (RAW) → F7 and F6 → Q8a → G0 → R → C1 → Q9 → RR → C6 → tag. The GPU work
(C3 → F9, C4 → `v8-ds-delete`) runs beside it and joins at wave 3.

**What would make it longer, said plainly:** a second fix round (each adds 6 to 10 h: fix lanes, RR, and C6 again if
the fix lands after the build); many reds across new lanes in R; the Rust build queue or the data disk (below 250 GB
free no new build starts); a slow `py-db` tier; the tracker truth sets or the owner's reference generator not ready
(C3 and F9 then trail and F9 moves into C1); the Mac or the phone not free when R or C6 needs them (the tag waits); merge
conflicts in shared files; the owner's items (phone plugged in, the one-hour blind audit, the tracker generator). If the
owner wants a date, the items that can move after the tag without breaking a tier are C8's #506 ladders and 1M rows,
the Immich rows, the paper rows, and the full-size car-wheel table.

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

# Plan 21: finishing 0.8.0 (master plan of the last round)

Status: **plan only; waiting for the owner's approval.** Written 14 Dec 2026 on `int/v080` at `7df2d2306e`. No lane starts
before the owner approves this plan and answers the questions of section 3 that are due first.

The round is planned in four files. Each stands alone for the lane that reads it:

| File | What it holds |
|---|---|
| this file (21) | the goal, the traceability of every open item, the owner questions, the waves, the test and close-out sequence, effort and critical path |
| [22_plugin_detectors_plan.md](22_plugin_detectors_plan.md) | your own YOLO detector as a pipeline stage (design and lanes PD0 to PD4) |
| [23_feature_lane_cards.md](23_feature_lane_cards.md) | the feature lanes F1 to F15 (camera RAW, face filters in projects, tracker, vehicle following, sharing screens, issue work) and the rules every lane follows |
| [24_repo_quality_plan.md](24_repo_quality_plan.md) | repo quality lanes Q1 to Q11 and the little-details lanes LD1 to LD5 (database queries, dead code and baselines, whole-repo hooks, docs, small leftovers) |

## 1. The user's job and the goal of this round

An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, and trains a
model. The same engine runs a self-hosted photo library (faces, places, memories, sharing, phones). 0.8.0 moves the
media path to native Rust and CUDA.

**Goal (owner, 14 Dec 2026, binding):** finish all known remaining work (current features, the relevant GitHub issues,
the plans in the repo, the local unfinished items, fixes to the current code) so the release works end to end, passes
every test tier, and is ready for end-to-end benchmarking. The repo is professional for users and developers. Order:
code, then clean, then one full test round, then fixes, then the Mac and phone tiers, then the final build, installs
and the upgrade from 0.7.0, then benchmarks. Nothing is pushed or published without the owner's yes.

**Not in this round** (owner, 12 and 14 Dec 2026): phone on-device processing, the Mac desktop app, a memory from a
selection, expressions in memories, the photo-app gaps (phone timeline, partner photos, year/month/day folders, the
phone's "free up space"), the training data feed, the cloud marketplace listing. Today the Mac and the phone are not
available, so the Mac and iOS tiers run later in their own slot (step C5).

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
| #498 live check of a real catalog VLM | valid, test work | round tier `acceptance` with `OP_R3_VLM_ID` set (step R); close at C6 if green | "Done: the release acceptance run on the 0.8.0 images activated a catalog VLM on public COCO photos and ran labeling and the assist loop; states, budgets and the lock rule held. Closing." |
| #513 OS-8, FE-6, T-6 | OS-8 obsolete; FE-6 and T-6 valid | comment now; LD4; close at C6 | now: "OS-8 is obsolete: it measured failure paths of a search service that no longer exists (all records are in PostgreSQL since 0.7.0). FE-6 and T-6 are being done for 0.8.0." At close: "FE-6 and T-6 are done in 0.8.0 (a memory bar on the long-scroll pager and a deterministic timing for the first-come-first-served test). Closing." |
| #510 small GPU profile on a 12 GB card | valid, test work | C2 row on GPU 1 (12 GB); close at C6 | "Verified on a 12 GB card with the 0.8.0 images: the live suite and the GPU tests pass with the small profile; the memory table is on the sizing page. Closing." |
| #509 processing plans P2 to P4 | P1 built; legacy flags remain | **OQ1**; if yes F14 | if later: "Moved to a later release. P1 (the plan model) is built; P2 to P4 remove the legacy request flags, which is a breaking API change." |
| #512 assist-loop review queue, metrics, measured rate | loop built; no queue or metrics route | **OQ2**; if yes F15 and a benchmark row | if later: "Moved to a later release; the loop itself (create, pause, resume, rollback) is built." |
| #514 training family registry and single-class exporter | registry for serving exists; training is YOLO26 only | **OQ3** | if later: "Moved to a later release. 0.8.0 serves your own YOLOv5, v8, 11 and 26 detectors; training stays on YOLO26." |
| #483 S3-compatible storage | backend built and tested; migrate command and two-host run missing | S3 tiers in R; **OQ6** for the rest | progress comment at C6: "The S3 backend ships in 0.8.0 and is tested in the live S3 tier. The local-to-bucket migration command and a two-host acceptance run remain." |
| #507 optional CUDA MPS overlay | conditional by its own rule | C8 (benchmark 1b decides) | at C8: close as not needed if the GPU is at least 80 % busy and queue time under 20 %; else keep with the numbers |
| #506 public benchmark ladders | valid | C8; publish on the owner's yes | no comment until published |
| #367 second segmenter backend | valid, new feature | **OQ4** | if later: "Moved to a later release." |
| #84 car-wheel teacher-student example | valid, needs a training run | **OQ5** | if later: "Moved to a later release." |
| #406 visual judge calibration | research | **OQ7** | milestone change only |
| #400 attribute-signal layer | research, parked | **OQ7** | none |
| #398 detector-class roots, hold-back guard | research | **OQ7** | milestone change only |
| #365 embedding swap with dual fields | research, waits on #347 | **OQ7** | milestone change only |
| #347 embedding model evaluation | research | **OQ7** | milestone change only |
| #348 spatial scene discovery | research, parked | **OQ7** | none |
| #346 clustering research tracker | tracker | stays open | none |

### 2.2 Coding not finished (audit table A) and unbuilt plan cards

| Item | Lands in |
|---|---|
| A1 camera RAW: R2 decode in the frame engine, R3 hybrid, R4 docs (plan 08) | F1, F2, F6 |
| plan 08 S1 format set, S2 format sweep, M1 memory formulas, M2 (only if its row is red), wave W8 rows | F3, F4, F5, M2 on evidence after C2, C2 rows |
| A2 face filters in labeling projects (plan 17 CQ15) | F7 |
| A3 tracker exporter rectangular buckets (TK8b) | F8 |
| A4 tracker adopted values (TK9), after the comparison run | C3, then F9 |
| A5 plug-in detectors, YOLO family (plan 13 VC10 re-scoped) | plan 22: PD0 to PD4, rows PD-W1 to PD-W6 in C2 |
| plan 15 PV6 vehicle following (now in), PV7's following redaction, PV9's Following screen, rows W1, W3, W4, W6, W7 | F10, F11; W1, W3, W7 in C2; W6 in C6 browser rows; W4 **OQ11** |
| plan 14 rows R2b, R4, R5, R6, R9, R10, R11 and the reference fixtures of the third-party trackers | C3; the fixture generator is an owner item (section 3, owner items) |
| plan 07 L6 (delete the DeepStream video services after the video gate), live rows E1 to E6 | C4, C6 |
| plan 18 M1 and M2 at scale, fix lanes after measurement | C8 (Locust row 3); fix lanes only from that evidence |
| plan 20 the full round | step R |
| plan 13 VC10 card text stale | PD4 |

### 2.3 Deferred by decision (audit table B)

| Item | Lands in |
|---|---|
| B1 scope freeze | lifted on 14 Dec for exactly the items of this plan; every other new idea stays out (issue plus plan file) |
| B2 vehicle following dropped | reversed on 14 Dec: F10, F11 |
| B3 staged follow drive (W4) | **OQ11** |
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
| C1 the full round, zero failures, zero unlisted skips, zero not-run | R (Mac tiers in C5) |
| C2 Mac tiers (iOS screens and planted red, SpaceScreenshotTests, OfflineReopen, Android device) | C5 |
| C3 upgrade acceptance, differential, Rust DB and S3 tiers, device tier | R (tiers `acceptance-upgrade`, `py-differential`, `rust-db`, `rust-s3`, `rust-gpu-device`) |
| C4 image footprint test, print-only device tests turned benches | R (tier `release-checks`, `rust-gpu-device`); `device_print_only.txt` in Q3d |
| C5 CI on `int/**` unverified | owner item (a push needs the owner's yes) |
| C6 final images, Trivy, layouts, upgrade, TensorRT engines, browser rows, Dependabot | C6 |
| C7 owner's iPhone backup re-test | C5 |
| C8 op-r1-cmp upgrade on the final build, plan 07 E2 to E6 | C6 |
| C9 benchmark 1a on A6000 engines | C8 |
| C10 benchmarks 1b, 1c, 1d, v0.7 against v0.8 | C8 |
| C11 video against DeepStream, F1 arms, VC3 mixed row, corrupt-clip isolation | C4 (gate), C2 (rows) |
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
| C23 phone async browser rows, phone hint config runs | C6 (browser), C5 (phone) |

### 2.5 Small follow-ups (audit table D)

| Item | Lands in |
|---|---|
| D1 `library_videos` asserts in `tests/db/test_video_highlight_plans.py` | done (the asserts are at the `facts_by_photo_keys` check); runs in R |
| D2 ledger scope: 64 unread groups, 24 removed e2e tests | LD4 |
| D3 two `importorskip` rows | done (`93410d4e35`); the other 29 in Q3d |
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
| 13 library scan fairness | LD1 (the bound is tested and documented; no new cap) |
| 14 portrait storyboard side bars | code makes tall tiles with no padding (`storyboard_files.py` `layout`); C6 browser row checks the screen; a red goes to a fix lane |
| 15 blur and sharpness calibration on real photos | **OQ10** |
| 16 MobileCLIP utility keep-out below the album bar | **OQ10** |
| 17 idle-time captions decision | **OQ10** |
| 18 sentence language from understand into search | **OQ10** |
| 19 VectorChord prefilter with row security test | F13 |
| 20 phone finish step on S3 for a 4 GiB file | C2 measurement row; a miss goes to a fix lane |
| 21 `FACE_RECOGNITION_IMPLEMENTATION.md` and finished plans | Q11 (**OQ9** for the four named plans) |
| 22 old issue rows in code (#512, #514, #509, #483, #497, #398) | section 2.1 |
| 23 vehicle-following schema kept until pickup | used by F10 |
| 24 the full round | R |
| 25 Mac tiers and iPhone | C5 |
| 26 owner iPhone re-test, upload row, resumable uploads, nothing hidden reaches a phone, feed conformance | C5 (phone), R (`py-live`) |
| 27 final build and installs, Windows laptop, #510, library-only and standard from nothing, segmenter role, walk rows | C6, C2 (#510) |
| 28 account security rows (HSTS, restore keeps accounts, ZAP, proxy address, quota, passkeys and OIDC, guessing timing, audit log kinds, jobs carry the user, ASVS table) | R (`fe-passkeys`, `acceptance`) and C6 security rows on the https install |
| 29 MobileCLIP halves (saved search, sentences, encoder switch, questions row, Immich rows) | R (`py-live`), C6 browser, C8 (Immich) |
| 30 video rows (objects, engine, rescan, locked video, highlights, moments, clip memories, licences, screens) | R (`py-live`), C2, C6 browser |
| 31 video against DeepStream, tracker arms, F1 arms, VC3 row, C++ build | C4, C3, C2, R |
| 32 image speed (1a to 1d, fusion rows, 1M rows) | C8, C2 |
| 33 plates rows (privacy closure, info panel, set read test, eyes-closed numbers, gate rows, DB runs, Locust) | R, C2, C6, C8 |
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
| `pyarrow` and `polars` in the test requirements | LD2 |
| `.test_durations_db` from a cold DB run | R (`--store-durations` in the DB tier) |
| Dependabot alerts triage | C6 |
| packer install (needs sudo) | owner item |
| iPhone cabled, UDID, team id | owner items (C5) |

### 2.8 Owner additions of 14 Dec (this round)

| Item | Lands in |
|---|---|
| OCR FP16 allowed with the warning plus a measured FP16 against FP32 comparison | C2 (harness `scripts/bench/ocr_precision_accuracy.py`, device test `engine/crates/frame_engine/tests/ocr_accuracy_device.rs`, built by an earlier lane); docs reconciled in Q9 |
| phone references out of git with a checksum list | LD3 |
| sharing screens linked and tested | F12 |
| onnx and orjson upgraded or replaced | LD2 |
| old 0.7.0-milestone issues checked | section 2.1 (#511 closed, #499 close, #498 test, #509 OQ1) |
| the 0.8.0-milestone issues checked | section 2.1 |
| shared albums count videos | done (B5) |
| repo quality: database queries | Q2a to Q2d; plan 18 M1, M2 in C8; rule in plan 23 section 2 |
| repo quality: clean and dead code, baselines toward zero | Q1 (new ratchets), Q3a to Q3d, Q4, Q5, Q6 |
| repo quality: docs for users and developers, CLI help, status headers, CHANGELOG | Q7, Q8, Q9, Q10, Q11; fresh-clone check in G0 |
| repo quality: the little details in a few lanes | LD1 to LD5 |
| hooks on the whole repo, pre-commit and pre-push, in CI, no silent skip, slow hooks fixed | Q1; G0 and C6 (`--all-files`, both stages) |
| split plan files, each standing alone | plans 21 to 24 |
| stale "plan only" headers | Q10, Q11 |

## 3. Owner questions

Only decisions that are the owner's. Each has a recommendation; the plan proceeds on it if the owner does not object
by the point named.

| # | Question | Options | Recommendation | Needed by |
|---|---|---|---|---|
| OQ1 | #509: request-driven processing plans on `/analyze` and core `/ingest` (removes legacy request flags: a breaking API change) in 0.8.0? | (a) yes, lane F14; (b) later | **(a)**: a breaking change is cheapest in a release that already carries upgrade notes, and P1 exists | before wave 1 |
| OQ2 | #512: assist-loop review queue and metrics routes in 0.8.0? | (a) yes, F15 plus a measured row in C8; (b) later | **(a)**: it serves the core labeling loop; the measurement rides the benchmark phase | before wave 1 |
| OQ3 | #514: training families beyond YOLO26 and a single-class model exporter | (a) 0.8.0; (b) later | **(b)**: serving of YOLOv5 to 26 lands now (plan 22); training more families is a new feature with its own design | wave 0 |
| OQ4 | #367: a second segmenter backend | (a) 0.8.0; (b) later | **(b)** | wave 0 |
| OQ5 | #84: car-wheel example on COCO (labels, training, comparison) | (a) 0.8.0; (b) later | **(b)**: it needs hours of training and is an example, not a defect | wave 0 |
| OQ6 | #483: local-to-bucket migration command and a two-host acceptance run | (a) 0.8.0; (b) later, issue stays open with a progress comment | **(b)** | wave 0 |
| OQ7 | research issues #406, #398, #365, #347 off the v0.8.0 milestone (to a research milestone; #400, #348, #346 have none) | yes / no | **yes**: none is release work | wave 0 |
| OQ8 | retired-setting names: cut line for deleting old entries from the retired-env guard (code_cleanup plan L8) | (a) delete every name retired before 0.7.0; (b) keep all | **(a)**: upgrades start from 0.7.0, so older names cannot reach a running install | before wave 2 |
| OQ9 | delete the partly-open design plans that code_cleanup plan L7 says to ask about, once lane Q11 shows their open steps are built or traced (`cluster_search_makemodel_plan`, `gpu_decode_plan`, `sp_gpu_prep_concurrency`, `triton_pipeline_optimization_plan`; the fifth it named, `processing_plans_plan`, is already gone) | yes / no / per plan | **yes, except `cluster_search_makemodel_plan`** (parked research tracked by #346 cites it) | end of wave 0 |
| OQ10 | four library refinements from the old list: blur and sharpness calibration on real photos; MobileCLIP utility keep-out (0.909 against the 0.95 bar); idle-time captions decision; carrying the sentence language into search | (a) all in 0.8.0; (b) later, idle captions recorded as "not in 0.8.0" | **(b)**: each is a measured quality change with its own data, not a defect of shipped behaviour | before wave 2 |
| OQ11 | vehicle following ships with the look-similarity calibration (W3) but without your staged follow drive (W4)? | (a) yes, W4 after the release; (b) hold following until W4 | **(a)**: the rule is tested on synthetic drives; W3 sets the one measured default | before F10 merges |
| OQ12 | plan 22 PD-Q1: let a person replace the plate stage's detector | (a) no (own plate detectors run as ordinary detectors); (b) a setting | **(a)** | before PD1 |
| OQ13 | the fresh-clone check of the developer docs creates one CPU `.venv` and `node_modules` inside `.claude/tmp/fresh-dev` (deleted after) | yes / no | **yes**: it is the only proof that the docs work from nothing | before G0 |
| OQ14 | mark the row-security helper functions that only read their arguments as `LEAKPROOF` in a migration (Q3b) | yes / no | **yes, per function the lane shows is safe**; the rest keep their reasons | before wave 2 |

**Owner items (actions, not decisions):** the iPhone UDID and Apple team id and the cabled phone (C5); the Mac slot
(C5); running the third-party tracker reference generator (refused to agents; before C3, else C3 runs without those
reference rows and says so); approving any push (CI on `int/**`); installing packer (sudo); the delete list of scratch
folders and the image `op-local/openprocessor-postgres:fix`; the changed-file repair on your own library (after C6).

## 4. Principles of the order

- Code once: no lane writes code that a later lane rewrites. Files are owned by one lane at a time; where two lanes need
  one file, the later lane starts after the earlier one merges (named in each card).
- Generated files (`contracts/`, baseline files of the ratchets, `head.sql`) are regenerated by the coordinator at
  merge, not hand-merged.
- Lanes run light checks; the coordinator runs one gate (G0) and one full round (R) on the merged tree.
- Every red goes back to one lane as code work; the next run covers it with everything else merged since.
- Models: Opus for planning, review and the schema-drop audit; Sonnet for implementation; Haiku for mechanical work.

## 5. Waves, gate, round and close-out

### Wave 0 (now, about 2 to 3 hours; no product code)

| Step | Who | Needs |
|---|---|---|
| PD0 independent review of plan 22 | Opus lane | nothing |
| Q10 plan status headers | Haiku lane | nothing |
| Q11 older design plans, lifecycle, stale references | Sonnet lane | OQ9 to delete |
| GitHub: close #499, comment #513 (OS-8), milestone moves per OQ3 to OQ7 | coordinator with `gh` | owner answers OQ3 to OQ7 |
| copy the phone references to the host's test inputs folder (before LD3 merges) | coordinator | nothing |

### Wave 1 (parallel, disjoint files; about 6 to 10 hours)

Merge LD2 first (it carries the `rawpy` pin F2's tests need; the coordinator installs the new pins into the shared
`.venv`). Then merge in any order the card allows (F1 before F2).

| Lane | Model, effort | Card |
|---|---|---|
| F1 RAW decode in the frame engine | Sonnet high | plan 23 |
| F2 RAW hybrid | Sonnet high | plan 23 |
| F3 format set | Sonnet medium | plan 23 |
| F4 format sweep tool | Sonnet medium | plan 23 |
| F7 face filters in projects (Opus review) | Sonnet high | plan 23 (its one call in `ingest_gpu_decode.py` lands after F2 merges) |
| F8 tracker exporter rectangular buckets | Sonnet medium | plan 23 |
| F10 vehicle following backend (Opus review) | Sonnet high | plan 23 |
| F12 sharing screens linked | Sonnet medium | plan 23 |
| F13 issue tests and DB details | Sonnet medium | plan 23 |
| F14 processing plans API (only on OQ1 yes; Opus review) | Sonnet high | plan 23 |
| F15 assist-loop review queue (only on OQ2 yes) | Sonnet high | plan 23 |
| PD1 one family list, refusals, executor rule | Sonnet high | plan 22 |
| PD2 one detector catalogue | Sonnet high | plan 22 |
| Q1 whole-repo hooks and suppression ratchets | Sonnet high | plan 24 |
| Q2a, Q2b, Q2c plan tests onto the one helper | Sonnet medium | plan 24 |
| Q7 developer docs | Sonnet medium | plan 24 |
| LD1 install, deploy and jobs details | Sonnet medium | plan 24 |
| LD2 dependencies | Sonnet medium | plan 24 |
| LD3 phone references and hint kinds | Sonnet medium | plan 24 |
| LD4 test-integrity details, #513 | Sonnet medium | plan 24 |

### Wave 2 (after wave 1 merges; about 5 to 8 hours)

| Lane | Starts after | Model, effort |
|---|---|---|
| F5 memory formulas real-sample mode | F1 | Sonnet medium |
| F6 RAW docs | F1, F2 | Sonnet medium |
| F11 vehicle following screen | F10 | Sonnet medium |
| PD3 Add a detector screen | PD1, PD2, F12 | Sonnet medium |
| PD4 detector docs | PD3 | Sonnet medium |
| Q2d plan-helper guard | Q2a to Q2c | Haiku low |
| Q3a, Q3b, Q3c Python baselines by directory | the feature lanes | Sonnet medium |
| Q3d test ratchets | the feature lanes | Sonnet medium |
| Q4 frontend suppressions | F11, F12, PD3 | Sonnet medium |
| Q5 Rust suppressions and trims | F1, F2, PD1 | Sonnet medium |
| Q6 unused schema and code paths | F7, F10, PD2 (and Q3b excludes `src/db/models/**` and `src/db/table_use.py`) | Opus high |
| Q8 user docs, CLI help and errors | the feature lanes, LD1 | Sonnet medium |
| LD5 benchmark tooling | F2, F4 | Sonnet medium |
| any code item lane Q11 reported | per item | Sonnet medium |

### Gate G0 on the merged tree (coordinator; about 2 to 3 hours plus fixes)

1. `npm ci` in the main checkout's `frontend/` and `docs-site/` (lock files changed); install new Python pins into the
   shared `.venv`.
2. The offline guard tests after the last merge; one Alembic head; `make contracts-check`.
3. `.venv/bin/pre-commit run --all-files --verbose` and `.venv/bin/pre-commit run --all-files --hook-stage pre-push
   --verbose`, each hook's duration recorded; any hook over 120 s back to Q1; any red back to its lane.
4. `scripts/docs/check_docs_vs_code.py` on the whole tree.
5. The fresh-clone check (OQ13): a `git clone` of the merged head into `.claude/tmp/fresh-dev`, set up by following
   `CONTRIBUTING.md` literally (no knowledge from the main checkout), then the offline suite command from the docs;
   every step that the docs do not say is a red for Q7; the folder is deleted after.

### Step R: the full test round (coordinator; about 10 to 14 hours)

- Book a quiet window with the other projects on this host first; check the host load.
- `scripts/test/round.sh --preflight` green, then the round from its own worktree
  (`artifacts_local/plan_hub/tools/lane_worktree.sh add v8-round4 int/v080`) with `--expect-head` at the merged head.
- **Tiers:** every tier of `scripts/test/tiers.toml` except the five Mac tiers (`ios-unit-ui`, `ios-screens`,
  `ios-device`, `android-unit-core-device`, `android-screens`, run in C5) and `fe-mutation` (a trend, not a tier):
  `video-engine-ctest`, `py-offline`, `py-db`, `py-db-events`, `rust-db`, `db-scale`, `precommit`, `rust-host`,
  `rust-host-data`, `py-native`, `py-families`, `py-host-data`, `release-checks`, `fe-unit`, `fe-e2e`,
  `rust-gpu-device`, `native-parity-real`, `py-gpu`, `rust-stack`, `py-export`, `py-live`, `py-live-serial`,
  `py-live-s3`, `rust-s3`, `py-image`, `py-differential`, `acceptance`, `acceptance-upgrade`, `install-trt`, `fe-live`,
  `fe-live-writes`, `fe-passkeys`, `fe-ui-acceptance` (34 tiers; `fe-ui-acceptance` with its prepare and apply stages).
- **GPUs:** GPU 0 (A6000) for the `gpu0` track (`rust-gpu-device`, `native-parity-real`) as `tiers.toml` pins; GPU 1
  (3080 Ti, 12 GB) for the `stack-gpu` track as pinned; GPU 2 (A6000) for the installs. `CUDAKIT_REQUIRE_GPU=1`.
  No other stack on those cards during the window.
- **Inputs:** the host's `scripts/test/test_inputs.env` plus `OP_R3_VIDEO_DIR` (public clips), `OP_R3_VLM_ID` (a catalog
  model, covers #498), `OP_R3_METRICS_URL` (the monitoring profile), `OP_UI_ACCEPTANCE_DATA_ROOT`,
  `OP_TRT_TEST_MODELS`, `OP_R1E_LIST`. The DB tier stores `.test_durations_db`.
- **Bar:** zero failures, zero unlisted skips, zero not-run (Mac tiers recorded as "run in C5", the only exception).

### Close-out

| Step | What | Who, where | About |
|---|---|---|---|
| C1 | fix lanes for the round's reds, one lane per area; then `round.sh --only <touched tiers>` (never a retry into green) | Sonnet lanes; coordinator | 4 to 8 h |
| C2 | extra rows on the cards, untimed: RAW W8 rows (plan 08 F1 to F10 on the three-stack bed, `HOST_NEED_SAMPLES`); PD-W1 to PD-W5; following W1, W3, W7; the workspace faces ingest row; **OCR FP16 against FP32** with the existing harness on an A6000 for both executors, results under `docs/benchmarks/precision_accuracy/` and the contract regenerated; #510 on GPU 1; the phone 4 GiB S3 finish row; MobileCLIP captured rows, fusion rows, GPU memory rows, culling real-photo rows, plates W8 and W9 | coordinator, GPU 0 or 2 (GPU 1 for #510) | 6 to 8 h |
| C3 | tracker comparison: plan 14 section 7 (R2b, R4, R5, R6 on the public sets with their truths; R9 to R11), then lane F9 (TK9) and the video tier with the adopted default | coordinator, then Sonnet lane | 5 to 7 h |
| C4 | video gate: our video engine against the DeepStream engine (G-track, G-detect, G-speed, G-vram; timed part in a quiet window on an A6000). Pass: lane `v8-ds-delete` (plan 07 L6: delete `video-engine-0` and `video-engine-1` and the installer's video tier prompt, `OP_VIDEO_ENGINE_URLS` to the frame engine, docs, a compose test that none is left), then the video phases of E1-a and E2. Fail: keep both, record the rows, owner decides | coordinator, Sonnet lane | 4 to 6 h |
| C5 | Mac and phone run in its own slot: `round.sh --only ios-unit-ui,ios-screens,ios-device,android-unit-core-device,android-screens` with the reference inputs of LD3; the owner's iPhone backup re-test (15 stills, 13 Live clips, pass bar of the phone async ingest plan section 9.4.2) | coordinator with the owner | 4 to 6 h |
| C6 | final build at the final commit: images once, Trivy with reasoned allowlist; `pre-commit` both stages `--all-files` again; TensorRT engines for the A6000; both layouts (plan 07 E1-a to E1-h, E2, E3 to E5) and the Windows laptop (E6); `acceptance_run.sh --upgrade-from v0.7.0 --strict` on its own install; the test install upgraded; browser rows at desktop and 430 px, viewed (every new screen of this round, the OCR badge states, the plates and following screens, the storyboard of a portrait video); account security rows on the https install; Dependabot triage; GitHub closes of section 2.1 | coordinator | 6 to 8 h |
| C7 | whole-app review (Opus, effort high): the merged change set against the standards, plus the test and CI pipeline as a whole (duplicate runs, rebuilds, waits instead of signals); findings to fix lanes; then lane Q9 (release notes); then a local annotated tag `v0.8.0` (no push without the owner) | Opus lane, Sonnet lane, coordinator | 3 to 5 h |
| C8 | benchmarks in the runbook's order: TensorRT engines for the A6000 first; 1a native against TensorRT per family; 1c nsys on 200 COCO photos; 1b three stacks and v0.7 against v0.8 for the paper; 1d the Immich comparison (matched cells); 3 Locust with plan 18 M1 and M2; #506 ladders; #507 by its rule; #512's measured row if OQ2 is yes. Then stop and present the results. Soak last | coordinator | 25 to 30 h |

## 6. Effort and critical path

| Part | Agent wall time |
|---|---|
| Wave 0 | 2 to 3 h |
| Wave 1 | 6 to 10 h (longest: F1, F2, F10) |
| Wave 2 | 5 to 8 h |
| G0 | 2 to 3 h plus fixes |
| R | 10 to 14 h |
| C1 to C4 | 19 to 29 h (C2, C3, C4 overlap where cards allow) |
| C6, C7 | 9 to 13 h |
| C8 | 25 to 30 h |
| C5 | 4 to 6 h, whenever the Mac slot and the phone are available |

**Critical path:** F1 and F2 (RAW) → F5, F6 → G0 → R → C1 → C3 (tracker comparison) → F9 → C4 (video gate) → L6 if it
passes → C6 → C7 → tag → C8. About four to five days of wall time if the host is free. Honest risks: the round will find
reds across many new lanes (plan for one or two fix cycles); the last video gate failed, so L6 may not happen and the
DeepStream services then stay; the tracker comparison needs its public truth sets prepared; the Mac slot is outside our
control, so C5 may land after the tag (the tag then waits, or the owner accepts the tag with C5 owed, which breaks the
"zero not-run" bar and is his call).

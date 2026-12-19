# Plan 32: finishing 0.8.0 with the items the owner moved into the release

Status: **plan only, nothing built.** Written 19 Dec 2026 against `int/v080` at `13e6cfa793`, the round folders
`artifacts_local/rounds/v080-RR11` to `-RR13` and the running RR14 (head `5f7b6cb60f`, still in phase 0 when read).
No code, test, Docker, GPU or install was run for it; `scripts/docs/check_docs_vs_code.py` was run once (read-only,
all checks 0 problems).

Companion documents: plan [31](31_round_and_install_speed_plan.md) (round and install speed, owner decisions D1-D4
in its section 9), plan [19](19_library_gpu_memory_plan.md) (card memory, built), plan
[20](20_test_integrity_plan.md) (the round), [RELEASE_CHECKLIST.md](../../releases/RELEASE_CHECKLIST.md),
[v0.8.0 release notes](../../releases/v0.8.0.md), the [upgrade ledger](../../releases/upgrade_0.7.0_to_0.8.0.md).
The coordinator's private notes (`.claude/work/release_finish_plan_2026-12-19.md`,
`.claude/work/lane_briefs_2026-12-19.md`) hold the lane c38 brief and the P1/P2 speed steps; this plan supersedes
their schedule and their "parked" list.

Marks: **[M]** measured (file named), **[E]** read in the code (file:line at `13e6cfa793`), **[I]** inferred, to be
replaced by the step that measures it.

## 0. The user's job, and what this plan adds

An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, then trains
and promotes a model; the photo library sits beside it. 0.8.0 replaced the model server underneath with the native
frame engine. On 19 Dec the owner moved these items from "after 0.8.0" into the release:

| # | Item | Decision in this plan | Lanes |
|---|---|---|---|
| 1 | Docs site, READMEs, screenshots, an inviting README with a correct hero | Rewrite README top and docs landing; re-shoot every screenshot from the final install at 1440 and 430 px; fix the box overlay (or prove it right) and make the hero from `/detect` with an automated box check | H0, D1, D2, D3 |
| 2 | Preliminary speed numbers + a leak check | P1/P2 kept, moved to the final install; leak check L added to the same quiet window | L0 (tool), P (run) |
| 3 | Round down to about 2 h, judged against RR14 (section 8a); the rehearsal only from committed scripts | S1, S3, S2 before the combined round; A9 and the scripted speed/owner-stack/docs tiers before it; A7 built during it | S1, S2, S3, A9, A7, `v8-s-round-tiers`, `v8-c39-rr14-reds` |
| 4 | 12 GB card profile | Measure first (M0), then eviction-on-refusal (always), caps by free VRAM (if M0 says so), shared OCR scratch (only if still short); a 12 GB install track in the round | M0, G1, G2 (conditional), S2 (track) |
| 5 | Faces WBF | **Not needed for correctness; not in 0.8.0.** Evidence in section 5 | none |
| 6 | Triton names in wire, code, DB, docs | Full rename, no shims, one Alembic revision with a data migration, a ratchet guard | T1, T2, T3 (+ D1 for docs) |
| 7 | RTX 40/50 kernel runs | After 0.8.0: needs hardware this host does not have | none |
| 8 | NVIDIA letter | After end-to-end validation; outside this plan | none |
| 9 | Standards kit items | They belong to the shared engineering-standards repository, not to OpenProcessor | none |
| 10 | Real leak checks | Bounded RSS + VRAM check over repeated ingests and model loads/unloads, with pass bars | L0, P |
| 11 | Phone/iOS | Paused until everything above works end to end | none |
| 12 | CHANGELOG and release notes | Restructured, user-facing first, upgrade notes for every break | D4 |

**Result:** one combined round (RR15) on a tree that carries every product change, then screenshots, then the speed
and leak runs, then hand-off. About 18 hours of wall time from the GO (section 13).

---

## 1. Docs site, READMEs, screenshots, the README as the front door

### 1.1 Evidence

- The README hero (`README.md:18`) is `docs-site/static/img/screenshots/cropwright/review-regions-multibox-1600.png`,
  last regenerated 28 Oct (`d3bac95dc6`, 0.6/0.7 development) by `frontend/scripts/capture_docs_screenshots.py`
  state `review-regions-multibox` (`frontend/scripts/docs_screenshots/registry.py:93`). The wheel boxes come from
  the segmenter run on the car crop and a fake VLM (the screenshot shows "Segmenter (sam3)" and "VLM (fake-vlm)").
  Looking at the image: in the source pane the wheel boxes of the front car sit low and wide of the wheels; in the
  crop pane boxes 1 and 2 are wider than the wheels and shifted right. **[M: viewed]**
- Hypotheses, to be decided by lane H0 (not guessed here):
  - **H-a, crop frame mismatch.** A region box is normalized to one frame (the tight crop, a padded context crop,
    or the segmenter's letterboxed square input) and drawn in another. The context preview gets its box from the
    server (`GET /crops/{id}/preview_box`, `frontend/src/lib/components/review/CropPreviewOutline.svelte:1-5`), the
    source pane maps boxes itself (`frontend/src/lib/components/SourceImageOverlay.svelte:134-135` uses the stored
    `image.width/height`, falling back to the natural size), and the wheel boxes go through
    `frontend/src/lib/components/boxes/BoxLayer.svelte`.
  - **H-b, stored size differs from the served picture.** The overlay scales by the stored width and height while
    the `<img>` shows a resized or EXIF-rotated derivative.
  - **H-c, segmenter mapping.** The segmenter's boxes are mapped back from its letterboxed input without removing
    the padding (`engine/crates/op_segment` / `op_segmenter`).
  - **H-d, already fixed.** The capture is seven weeks older than the 0.8.0 UI and engine; the bug may be gone.
- The docs-site landing animation `docs-site/static/img/openprocessor-workflow.gif` dates from 26 Sep; its alt text
  (`docs-site/site.config.ts:41-44`) lists "Triton model status" and "OpenSearch Dashboards", both gone in 0.8.0.
  It is built by `scripts/docs/create-workflow-gif.sh` (frame 3 "Triton model status") from
  `scripts/docs/capture_hero_frames.py` and `scripts/docs/capture_backend_screens.py`. **[E]**
- The tagline (`docs-site/site.config.ts:22-23`) does not say what the user gets. **[E]**
- 162 tracked images under `docs-site/static/img/` (55 in `screenshots/app`, 70 in `screenshots/cropwright`, 34 in
  `screenshots`), 159 image references in `docs-site/docs`; the newest image commit is 12 Nov, before the library,
  workspace filters, settings-in-the-app and models pages of 0.8.0. `backend-grafana-triton.png` names a removed
  service. **[M: git log]**
- `check_docs_vs_code.py` is clean (routes, env, compose, cli, make, screenshots, links: 0 problems) **[M]**, so the
  staleness is in what pages *say*, not in names they cite. 20 docs-site pages still say Triton (list in T-docs,
  section 6.6).
- `docs/research/cluster_types.md:24,68` describe clustering as the auto-label job's `train_clusters` step, a
  `scripts/curation/cluster_refresh_daemon.py` and a `curation-cluster-refresh` service; none exist. Clustering is
  `POST clusters/runs` queueing a `cluster_run` job (`src/routers/curation/cluster_partitions.py:50`) and the beat
  entry `op.periodic.cluster_refresh` (`src/tasks/beat_schedule.py:161`). **[E]**
- `docs/PERFORMANCE.md` opens "Complete guide for optimizing FastAPI and Triton Inference Server performance" and
  uses `train_clusters` at lines 549 and 610 in present tense. It is a 4,286-line measurement log; most of it is
  history. **[E]**
- `docs-site/docs/deployment/gpu-sizing.mdx:267`: "The peak VRAM of the small profile on a 12 GB card has not been
  measured yet". M0/M1 measure it (section 4). **[E]**
- 40 README files in the tree outside `docs/` (crate, docker, deploy, frontend, scripts READMEs). **[M: git ls-files]**

### 1.2 What the README becomes (owner emphasis, a release requirement)

Order, top to bottom, under about 200 lines; the reference material that is there today moves to the docs site
(each moved block gets a one-line link):

1. Title and **one-line value statement**, then two sentences. Draft for the lane (the lane may improve it, the
   coordinator approves): "Turn an existing detector into your own model: OpenProcessor finds the objects, you
   name them in your own classes cluster by cluster, and it trains and serves the model you need, on your own GPU.
   It is also a self-hosted photo library."
2. **Hero:** an animated GIF (GitHub renders a repo-relative GIF in a README; it does not play a repo-relative
   WebM in `<video>`) of 4 to 6 public COCO val2017 photos with the boxes and class names `/detect` returned,
   generated by the tool of section 1.4 and checked by it. Under 3 MB.
3. **What it does for you**, four bullets, user words: find the objects; label by cluster, not one by one; train,
   compare, promote; the photo library (timeline, people, places, search by meaning).
4. **Three screenshots** from the final install (section 1.5): workspace cluster review, library timeline,
   training/promote. Each image is followed by one sentence. One phone-width (430 px) shot.
5. **Quick start:** the one-line installer, the first `/detect` call, where Cropwright opens.
6. **Speed, honestly:** the P1 table (photos/s and the per-stage line for both executors, the card, the date, the
   set, "preliminary, one host"), linked to `docs/PERFORMANCE.md`. No number that P1 did not measure.
7. Links: docs site, installation, architecture, vision, contributing, license.

The docs-site landing page gets the same treatment: `docs-site/site.config.ts` tagline (the value statement),
`heroDemo` becomes a WebM (VP9, with the GIF as poster/fallback) of the product walkthrough of section 1.5, the
`FeatureGrid` and `ScreenshotShowcase` lists name 0.8.0 features and the re-shot images.

### 1.3 Box overlay: diagnose and prove (lane H0)

1. Reproduce on code, not on the old PNG. Unit level first: a `BoxLayer`/`SourceImageOverlay` test with a picture
   of known natural size shown `object-contain` in a container of another aspect, a box of known `bbox_norm`, and
   the drawn rectangle compared with the expected pixels (±0.5 px). Same for `CropPreviewOutline` with a
   `preview_box`. If these pass, the frontend math is right and H-a/H-c (server or segmenter frame) are tested
   next: a Python test of the region-box frame (`src/domain/region_boxes.py` writer and the preview-box route's
   service) with a crop of known padding, and the segmenter mapping test in its crate (`cargo test -p op_segment`).
2. Fix the frame that is wrong, with the red test seen first. If every test passes (H-d), say so in the report.
3. **The live proof** (pending wave run, tier `fe-live`): a new Playwright test
   `frontend/e2e/live/test_overlay_matches_api.py` (name per the tier's folder convention; the lane checks with
   `rg`) on the seeded workspace: for the source pane and the crop pane, read each overlay rectangle's
   `getBoundingClientRect()`, the `<img>` element's rendered rect and natural size, and the item's boxes from the
   API (`GET` of the item and `preview_box`); assert every box lands within 1 CSS px. It runs at 1440 and at 430 px.
   This is the check that keeps every future screenshot honest.

### 1.4 The README hero from `/detect` (lane H0)

New script `scripts/docs/render_detect_hero.py` (header, `--help`, test):

- Inputs: `--api`, `--api-key-file`, `--images` (default: 6 ids from `scripts/datasets/manifests/coco_va_200.json`,
  COCO val2017, Flickr licenses already used by `capture_hero_frames.py`), `--annotations` (COCO
  `instances_val2017.json` path), `--out`.
- For each image: `POST /detect` (the product route, API key auth via `scripts/lib/api_auth`), draw each box with
  Pillow at `round(x * W), round(y * H)` of the *original* file's size (COCO has no EXIF rotation; the script
  refuses a file whose EXIF orientation is not 1), the class name and score, no letterbox involved. Writes
  `frame_NN.png`, `hero.gif` (Pillow `save_all`, palette ≤ 96 colours, under 3 MB) and `hero_boxes.json`
  (per image: the API response verbatim and the drawn pixel rectangles).
- `--check DIR` (also run by the generator before it writes the GIF): (1) every drawn rectangle equals the
  rectangle recomputed from the stored API response (exact integers); (2) **ground truth**: each drawn box with
  score ≥ 0.5 matches a COCO ground-truth box of the same class name at IoU ≥ 0.5, precision ≥ 0.9 per image. (2)
  proves the boxes are on the objects independently of our own arithmetic. Exit 1 with the image and box on any
  miss.
- Test: `tests/test_render_detect_hero.py` (beside `tests/test_docs_vs_code.py`) with a fake API (httpx `MockTransport`) and a 3-image fixture:
  a correct response passes; a response shifted by 5 % of the width fails (2); a drawing done at the letterboxed
  640 size fails (1). Red first: the test exists before the script.
- `scripts/docs/create-workflow-gif.sh` and `capture_backend_screens.py`: drop the Triton and OpenSearch frames
  (frame 3 becomes `GET /models/` as served by the frame engine); the WebM for the docs landing is made from the
  same frames with `ffmpeg -c:v libvpx-vp9` (ffmpeg docs, "VP9 encoding").

### 1.5 Screenshots: capture, review, who looks

- **Source of data:** the combined round's kept fresh install after the seed (`installs-fresh-seed`, lane c34
  seeds every browser screen with public data through the product's routes). Public data only (COCO, Open
  Images), never a private set (rule of `frontend/scripts/capture_docs_screenshots.py` header).
- **Tools, all existing:** `frontend/scripts/capture_docs_screenshots.py` (workspace pages and the `STATES` of
  `frontend/scripts/docs_screenshots/registry.py`), `frontend/scripts/capture_user_screenshots.py` (library pages,
  demo account, `phone: true` shots at 430), `scripts/docs/capture_backend_screens.py` (API docs, models; Grafana,
  Prometheus, MLflow only if their tiers are up), `scripts/docs/render_detect_hero.py` (new).
- **Widths:** desktop 1440 and phone 430 for every slot (the round's browser checks use the same two). Lane D3
  changes the capture width of `capture_docs_screenshots.py` from 1600/800 to 1440/430 and renames the files and
  every reference in one scripted commit (`-1600.png` → `-1440.png`, `-800.png` → `-430.png`);
  `check_docs_vs_code.py`'s screenshot check proves no reference dangles. Images whose page or feature is gone are
  deleted with their references (`backend-grafana-triton.png`, OpenSearch frames).
- **Review:** a Sonnet vision-review agent opens every new image with the Read tool against this checklist and
  writes one line per image: boxes on the objects (where boxes are shown), no error toast or spinner, no private
  name or path, US spelling, text readable at 430, the image shows what the page's caption says. Reds go back to
  D3 (re-shoot) or to a fix lane (a UI bug). The coordinator (Opus) reviews the README and landing copy; the owner
  sees the README, the landing page and the hero at hand-off.

### 1.6 Docs text (lane D1)

1. **Audit table first** (in the lane's first commit message body, not a new file): for every `### Changed` and
   `### Removed` bullet of `CHANGELOG.md` `[0.8.0]`, `rg` its keywords over `docs-site/docs`, `README.md`,
   `INSTALLATION.md`, `docs/ARCHITECTURE.md`, `docs/CURATION.md`, `docs/VISION_AND_GOALS.md`,
   `docs/design/curation_api_contract.md` and the 40 READMEs; list page, stale claim, code truth (file:line), fix.
2. Fix every row. Present tense describes 0.8.0 only. Triton wording per section 6.6.
3. `docs/research/cluster_types.md`: rewrite the trigger column and the paragraph at line 68 to `POST clusters/runs`
   / `cluster_run` / beat `op.periodic.cluster_refresh` and the active partition; delete the nonexistent daemon,
   service and env names.
4. `docs/PERFORMANCE.md`: new title and status block ("measurements of 0.4 to 0.7 are history; 0.8.0 numbers are
   in the first section"), the P1 section at the top (filled in section 12 step F), and the two `train_clusters`
   lines marked as how the 0.7.0 measurement was run.
5. `gpu-sizing.mdx`: the 12 GB section filled from M0/M1 (peak, idle, per-model table, what loads on demand).
6. Checks: `check_docs_vs_code.py`, `cd docs-site && npm run build` with the linked `node_modules` (never `npm ci`
   in a worktree; Docusaurus fails the build on a broken link or anchor), pre-commit on touched files.

Risk: low (docs). Size: D1 about 4 h; D2 (README + landing copy) about 2 h; D3 (capture + rename + review) about
2.5 h; H0 about 3.5 h.

---

## 2. Preliminary speed numbers (P1, P2) and where they run

Kept as written in the coordinator's finish plan, with two changes:

- **Stack:** the combined round's kept fresh install (the final images), not RR14's. Arms `auto` and `rust`
  (frame engine restarted with `OP_FRAME_ENGINE_EXECUTOR=rust`); cells S1 500 COCO photos, presets `full` x2 and
  `photo_library` x2 (`scripts/bench/immich_compare/op_cmp.py run --set s1 --preset ... --label ... --run-tag ...`);
  one per-stage pass per arm (`scripts/bench/stage_cost.py run --pass attribution` with
  `OP_FRAME_ENGINE_STAGE_SYNC=1`, then `--pass throughput`, `table`). Compared with the 11 Dec rows of the same host
  and set, labelled "measured 11 Dec", with the unmatched caveats beside each number.
- **P2 video:** our pipeline only, enabled by a round-local, untracked compose override setting
  `OP_VIDEO_ENGINE_PORT`; client `scripts/research/bench3/clients/video.py --clips video_capture12.json --slots
  1|6|16`, 3 passes. The comparison rows of the other video stack stay in the private report, never in a tracked
  file.
- Both run inside one QUIET START/END window agreed with the other sessions of the host over the relay, load, GPU
  clocks and top processes recorded per cell. Output `artifacts_local/reports/speed_prelim_<date>/`.
- The leak check (section 10) runs in the same window, right after P1, on the same install.

Soak tests stay after 0.8.0.

---

## 3. The round down to about 2 hours

Plan 31's lanes, with the owner's D1-D4. Briefs: section 11.

| Lane | Plan 31 items | When | Gain on an RR13-like round [E from M, plan 31 section 5]; judged against RR14 (section 8a) |
|---|---|---|---|
| S1 `v8-s-round-quick` | A1 (scan only when inputs change, D1), A2, A3, A4, A5 | at GO | 72.5 → 43.5 min phase 0; seed check fails at once |
| S3 `v8-s-installer-timing` | B1 timings, B5 health waits stop on a dead container | at GO | 0 to 20 min on a red install; timings for every install |
| S2 `v8-s-round-inst` | A6 two install tracks, A8 frozen 0.7.0 snapshot, D3 caches, **plus** the 12 GB install track (section 4.5) | after S1 merges | phase 3 172 → about 107 min; 0.7.0 chain 54 → about 5 min |
| A9 `v8-s-round-reuse` | rebuild only what a re-run's tiers read | after S1 merges, beside S2 | 15 to 45 min per fix re-run |
| A7 `v8-s-round-sched` | dependency scheduler (`wait -n -p`) | Opus card at GO; Sonnet builds during RR15 | about 40 to 55 min more |

Honest estimate for RR15 (section 8's tier list, longer than RR14's): with S1+S2+S3 about 3.5 to 4 h; with A7 about
2.5 to 3 h; **about 2 h needs A7 plus A13** (CI on the exact head as the proof of the CPU tiers, which needs
`int/v080` pushed: owner question Q4) or A10 (ONNX cache, product, after 0.8.0). The plan does not wait for A7
before RR15 (it would delay the finish by about 3 h for about 55 min saved once); A7 merges after RR15 is green
and is proven by its fake-track tests and the next round (the publish-time run).

A8's first snapshot comes from **RR14's** 0.7.0 install if RR14's `installs-v070` and its key pass: the round
keeps `inst/v070` under `.keep-installs`; S2's restore path is then exercised by RR15 for real.

---

## 4. The 12 GB card (RTX 3080 Ti) profile

### 4.1 Evidence

- RR13 `rust-stack` on the 12 GB card (GPU 1, `footprint small: GPU 1 has 12206 MiB free`, `stack-gpu-up.log:3`)
  failed loading `pe_crop_encoder`: "workspace: 756285440 bytes requested but the device reports 1636237312 free,
  of which 0 are leased to allocations still being made and 1073741824 must stay free"
  (`v080-RR13/rust-stack.log:13`). So after the small preload and the py-gpu tier the card had 1.52 GiB free.
  **[M]**
- Two causes already fixed on `int/v080`: `98936cca9d` (the rust executor leased the FP32 activation plan, 756 MB,
  for an FP16 session that allocates 378 MB) and `a4c0275a93` (the GPU harness ran the `rust` executor while an
  install runs `auto`, so the TensorRT engines built for card 1 went unused; the PE crop TensorRT scratch is about
  178 MiB). **[E]**
- What a 12 GB install loads: `small` footprint, `OP_MODEL_ON_DEMAND=true`, `OP_MODEL_IDLE_UNLOAD_S=300`
  (`scripts/lib/footprint.sh:71-72`), preload = detector, SCRFD, ArcFace, PE image, PE text, and from 12 GB the two
  OCR networks (`footprint_preload`, `footprint.sh:170-184`); profile `small` caps 16 with a `vram_budget_mib`
  of 10,752 that has never been measured (`config_templates/profiles/small.json`). **[E]**
- **The engine never evicts.** "the engine never evicts by itself (the policy lives in Python and calls load and
  unload)" (`engine/crates/gpu_runtime/src/governor.rs:3-6`, `frame_engine/src/repository/native.rs:4-5`). The
  Python on-demand path loads a missing model and, when the engine refuses it with `RESOURCE_EXHAUSTED`
  (`src/clients/engine_control.py:50-55` counts it as a refusal), the call fails (`ensure_loaded`,
  `src/clients/model_residency.py:150-175`). Idle unload runs every pass after 300 s idle only. So on a full card a
  model needed now (a promoted detector, the crop encoder of a `full` preset ingest after a text search loaded the
  text tower, the pose model, the plate models) is refused although idle models occupy the card. **[E]**
- Card growth during a run, measured on the A6000 (plan 19 section 1.2): 11.5 → 14.0 GiB own over a stack's life,
  1.67 GiB in no gauge (CUDA context, the frame pool high-water, graphs), the OCR detector's lazy shapes up to 64
  held at about 25 MiB each (`engine/crates/ppocr_rs/src/buckets.rs:76-82`). Plan 19's L1 added the pool and ledger
  gauges and the 30 s idle trim (`frame_engine/src/engine/idle_trim.rs`), the FP16-only lane removed the FP32
  copies (`77ae746748`), L3 lowered committed batches (`55a978c587`). The 12 GB fit with all of that has not been
  measured. **[E]**
- The RR11-RR13 folders hold no other `engine_stale`, out-of-memory or `RESOURCE_EXHAUSTED` line outside test-id
  lists (searched). The "batch caps" and "OCR shared scratch" notes are proposals without a measurement. **[M]**
- Issue #510 (open): "verify the small GPU profile on a 12 GB card"; plan 19 section 9.6 named "a runtime cap ...
  needs an eviction policy, which is new behaviour" as not done. **[E]**

### 4.2 Decision

A 12 GB install must load and run every default model of the `full` preset and switch between workloads (ingest,
text search, a promoted detector, plates, pose) without a refusal. Three measures, in order, each only as far as
the measurement needs it:

1. **G1a, eviction on refusal (always, the missing half of on-demand residency).** When an on-demand load is
   refused with `RESOURCE_EXHAUSTED`, unload the least recently used *idle* allow-list models that the current
   call does not need, one at a time, and retry the load; fail closed with the engine's figures and the list of
   what was unloaded when nothing more can go.
2. **G1b, caps by free VRAM (if M0 says the `full` set does not fit).** A per-model max-batch table by free-VRAM
   band in the footprint table, written into the model configs by the existing profile writer, so the TensorRT
   engines and the rust arenas are sized for the card.
3. **G2, shared OCR scratch (only if G1b still leaves the `full` set short by more than the OCR saving).** The OCR
   detector and recogniser TensorRT contexts share one device-memory block, used one at a time.

### 4.3 M0: measure before G1b and G2 (coordinator, about 45 min of GPU 1)

GPU 1 belongs to another session and the owner is testing on it now: first ask the owner whether his running 12 GB
install may be scraped read-only (`scripts/bench/gpu_memory_budget.py --container <its frame-engine> --metrics-url
... --profile-json config_templates/profiles/small.json`, read-only), else book a 45-minute window over the relay
and install RR14's images on GPU 1 under a fresh compose project (`-p op-m0-12g`, `OP_SECRETS_DIR` set, local
images and model cache, `--footprint auto`). Record with `gpu_memory_budget.py` at each point:

1. engine ready (preload only); 2. after loading every model of the `full` preset plan
(`scripts/bench/frame_engine_client_answers.py`'s `load_plan_models`); 3. peak during an S1 500 COCO `full` preset
ingest; 4. after a text search; 5. after a promoted-detector load (RR14's wheel model, if present); 6. 360 s idle.

Per point: own MiB, card MiB, `op_frame_engine_model_device_bytes` per model, `ledger_bytes`,
`frame_pool_reserved_bytes` and peak, nvJPEG and slab bytes, loaded models and executor. Written into this plan's
section 4.6 (status line) and `gpu-sizing.mdx`.

**Decision rule (written now, applied to M0):** let `need` = point 3 own MiB + 1,024 reserve
(`OP_FRAME_ENGINE_VRAM_RESERVE_MIB`, `engine/crates/frame_engine/src/models/config.rs:27`) + 512 margin.
- `need` ≤ card total (12,288) minus other processes: G1a only; `small.json` `vram_budget_mib` = point 3 rounded up
  to 128.
- else G1b with caps lowered in this order until `need` fits, each step's saving taken from M0's per-model bytes
  (planner figures: arenas are linear in max batch, plan 19 section 2.2): PE image and crop 32 → 16, ArcFace 32 →
  16, OCR recogniser 16 → 8, detector 16 → 8.
- else G2, then measure again; if still short, the `full` preset on 12 GB loads in two groups (an ingest plan is
  split by stage group) is a feature, and the owner is asked (Q2).

### 4.4 Change list

**G1a (lane `v8-12gb-evict`, Sonnet high, Opus review; about 4 h):**
- `src/clients/model_residency.py`: `ensure_loaded(model_name, *, keep: Collection[str] = ())`; on an
  `EngineControlError` whose status is `RESOURCE_EXHAUSTED` (carry the gRPC status on the error in
  `src/clients/engine_control.py`, not a text match), call `make_room(control, model_name, keep)` and retry once per
  unloaded model. `load_unloaded` and `call_reloading` pass the plan's models as `keep`
  (`src/services/engine_inference.py` `plan_models` / `process_reloading`).
- `make_room` (new, in `src/services/models/idle_unload.py` beside `run_pass`, which already reads the engine's
  statistics and the markers): candidates = `BASE_MODELS` (`idle_unload.py:57`) that are READY, not in `keep`, not
  of an active region profile (`run_pass(protected=...)`'s rule), idle ≥ 30 s by `max(last_inference,
  loaded_since)` and quiet (`inference_count` unchanged since the marker); least recently used first; unload
  through the existing unload path (drain, then free); stop when the retried load succeeds. Preloaded models are
  candidates too on `tiny`/`small`/`library` (on-demand installs): the home sequencer already takes them off for a
  GPU job (`serve_claims`, `idle_unload.py:252`), and the next call loads them back.
- Cross-process: hold a Postgres advisory lock (new key in `src/config/advisory_locks.py`, `model_make_room`) for
  the eviction and the retried load, so two API workers or workers do not evict each other's models (project rule:
  multi-user, never an in-process lock).
- Fail closed: no candidate left → raise `EngineControlError` with the engine's text plus "unloaded: a, b; still
  short". Never on `standard` (`OP_MODEL_ON_DEMAND=false` keeps today's behaviour: everything preloaded).
- Metrics: `op_model_evictions_total{model}` on the API's `/metrics` (Prometheus client, the existing registry).
- Tests (red first, offline, fake `EngineControl` and fake statistics): a refused load unloads the LRU idle model
  and succeeds; a model in `keep` or busy in the last 30 s is never unloaded; two concurrent callers serialize on
  the lock (fake lock); nothing to unload → the error names the figures; `standard` never evicts. Pending wave:
  `tests/live/` row on the 12 GB track: load a promoted detector while the `full` set is resident.

**G1b (same lane, second commit, only if M0's rule says so):**
- `scripts/lib/footprint.sh`: `footprint_model_caps FOOTPRINT FREE_GB` → `model=batch` lines; twin
  `src/config/footprint.py`; `tests/test_footprint_tables.py` keeps them equal.
- `scripts/lib/config.sh` `update_config_profile_settings` and `scripts/lib/config_models.sh`
  `generate_uint8_engine_config` read the caps (today the uint8 face pair, OCR and PE keep their committed max).
- TensorRT: L6 (`dd1c143170`) makes an engine current only at the config's exact max, so the installer rebuilds
  the capped engines once; the D3 engine cache key (card + model + TensorRT version) must include max batch (S2
  checks its key).
- Tests: installer tests that a 12 GB card writes the caps and a 24 GB card writes none; a photo with 40 faces still
  gets 40 vectors at ArcFace max 16 (the split by `engine_inference.model_max_batch`).

**G2 (lane `v8-12gb-ocr-scratch`, Sonnet high, Opus review; about 4 h; only if M0 says so):**
- TensorRT documents the pattern: a context created without device memory
  (`createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED)`) gets its scratch through
  `setDeviceMemoryV2`, and two contexts may share one block when they never run at the same time (TensorRT
  Developer Guide, "Memory Management" / "Execution context memory"). Files:
  `engine/crates/frame_engine/src/models/trt/device.rs` (already supplies scratch at the 512-byte alignment,
  `b6db3d591d`), `frame_engine/src/models/ocr.rs`, the OCR branch's stream order
  (`frame_engine/src/branches/ocr/`). One lease of `max(det, rec)` scratch instead of the sum; det and rec run on
  one stream under one guard. The rust executor keeps its own arenas (plan 24b deleted the shared arena for
  concurrency).
- Tests: host test that the OCR family leases `max` not `sum`; device leg (pending wave): OCR lines byte-equal on S6
  before and after, `op_frame_engine_model_device_bytes` of the two drops by `min(det, rec)`.

### 4.5 Proof in the round: a 12 GB install track

S2 adds a third install track `inst-small` (GPU 1, after the `stack-gpu` track frees it; booked over the relay):
`installs-small` (fresh 0.8.0 install, `--footprint auto`, `auto` executor, local caches per D3) and
`acceptance-small` (the `acceptance` phases `layout`, `library_ingest`, `dataset_import` with the `full` preset,
plus one promote of RR's wheel model), then `gpu_memory_budget.py --profile-json small.json` at the ingest peak
(exit 3 over budget fails the tier). `tiers.toml` rows with `round = "inst-small"`, `needs =
["install:op-r3-small", "gpu:1"]`. About 35 min, off the critical path. `rust-stack` and `py-gpu` already run on GPU
1 with the residency an install picks (`scripts/test/lib/card_residency.sh`).

### 4.6 Risk and size

Risk: medium. G1a changes when models unload on small installs; a wrong `keep` thrashes (load, evict, load). The
30 s idle floor, the lock and the `keep` set bound it; the leak check (section 10) counts loads and unloads per
cycle and fails on a model loaded more than once per cycle. Size: G1a 4 h, G1b 1.5 h, G2 4 h (conditional), M0 1 h.

---

## 5. Faces: weighted box fusion (WBF) for the tile merge

### 5.1 Evidence

- The tiled face plan runs the whole frame, an optional coarse square and tiles
  (`engine/crates/frame_engine/src/branches/faces/passes.rs:1-20`), then one greedy NMS over all passes, kept
  bit-identical to the reference's `SCRFD.nms` (`branches/faces/scrfd.rs:352-353`;
  `engine/crates/frame_engine/tests/golden_faces.rs:153` pins ties and the threshold itself).
- Lane c32 measured the RR12/RR13 "misses" on GPU 0 (`fd67aaaec6`, `e7f85f3d27`): on WIDER FACE
  `12_Group_Group_12_Group_Group_12_179.jpg` the reference scores a face 0.500488, the engine 0.499512 (rust) and
  0.500000 (TensorRT): one FP16 step (2^-11) either side of `SCORE_MIN` 0.5, the boxes within 0.03 px. Over 444
  faces of 40 photos the score gap is 0.00049 median, 0.0059 p99, 0.0115 max. On `_253` two passes score one face
  0.887207 / 0.888184 (reference) and 0.887695 / 0.887207 (engine): NMS keeps the other pass's box, 7.25 px apart,
  both correct. The engine's answer is **to the bit** the reference NMS over the engine's own candidates. **[M]**
- So the sensitivity is a property of any score threshold and any keep-the-best rule at an FP16 tie, not an error
  in the merge.

### 5.2 Literature

- WBF (Solovyev, Wang, Gabruseva, "Weighted boxes fusion: Ensembling boxes from different object detection
  models", Image and Vision Computing 107, 2021; arXiv:1910.13302; implementation `ensemble-boxes`, whose README
  documents `weighted_boxes_fusion(boxes, scores, labels, weights, iou_thr, skip_box_thr)`) averages the
  coordinates of a cluster of boxes weighted by score. It was designed for ensembles of different models. It keeps
  two thresholds of its own (`iou_thr`, `skip_box_thr`), so a face at `skip_box_thr` flips the same way; it does
  not fuse landmarks, which the ArcFace alignment needs (fusing them is custom code); and it changes every face box
  of every photo (new reference, new parity bars, stored boxes differ from 0.7.0's).
- Slicing inference (Akyon, Altinuc, Temizel, "Slicing Aided Hyper Inference and Fine-tuning for Small Object
  Detection", ICIP 2022, arXiv:2202.06934; the `sahi` library's postprocess options NMS, NMM, GREEDYNMM, LSNMS)
  merges slice predictions with NMS or non-maximum merging by default, not WBF.

### 5.3 Decision

**WBF is not needed for correctness and is not in 0.8.0.** The current merge is correct and deterministic per
engine build; the tests now compare candidates and the merge (c32). A possible accuracy gain is a study after
0.8.0, recorded as a local feature note (owner rule: future features stay local): WIDER FACE val, official
evaluation (easy/medium/hard AP), the engine's candidates dumped with `nms 1.0` (the test path that exists), merged
by today's NMS and by WBF on CPU; adopt only at ≥ +1.0 AP on hard with no loss on easy and medium and with a
landmark fusion designed. No lane in this plan.

---

## 6. Triton names: the full rename

### 6.1 Evidence

- Wire: `contracts/openapi/curation.json` and `core.json` carry `triton_name` (16), `triton_model` (4),
  `triton_status` (3), `triton_loaded`, `triton_unloaded`, `unloaded_from_triton`, `triton_unreachable`,
  `triton_model_name`, `suggested_triton_name`, a `triton` key, and "Triton" in 60 descriptions;
  `library_models.json` 2 descriptions; `contracts/json/frame_engine_v1.json` `triton_call_errors`. **[M: rg]**
- Code: `src` 1,164 hits in 197 files, `tests` 2,237 in 365, `scripts` 244 in 64, `frontend/src` 136 in 49,
  `engine` 86 in 43, `docker` 46 in 12, `models` 13 in 11 (comments), `docs-site/docs` 34 in 20, `docs` 6,681 in 410
  (mostly history). **[M: rg]**
- Database (`src/db/models`): `promotions.triton_model_name`, `promotions.triton_version`,
  `model_engines.triton_model_name` (in `uq_model_engines_build_key`), `embedding_model_versions.triton_image_model`
  and `triton_text_model` (in the checks `image_model`, `text_model`), the `deployment_settings` key
  `triton_model_residency` (closed list `ck_deployment_settings_key`, revision 0060). JSON documents that may store
  the old keys: `jobs.params` / `jobs.result` (promote jobs: `triton_name`; bake-off specs: `triton_model`),
  bake-off run rows, config documents that store a model kind or source (`'triton'`). **[E]**
- Stored string values used as vocabulary: model kind `'triton'` (`src/routers/curation/models.py:76,150`,
  `_models_class_mapping.py:145`, `src/services/curation/model_status_words.py:27,63`, frontend `ModelKind`
  `frontend/src/lib/types_models.ts:107`), detector source `'triton'`
  (`src/routers/curation/config_vocabulary.py:347`), analysis `backend: 'triton'`
  (`src/services/engine_inference.py:692`), health key `'triton'` (`src/routers/health.py:143,291`), system status
  component `'triton'` (`src/services/system_status.py:20`), PE text backend name `'triton'`
  (`src/clients/pe_text_backends.py:57`), job-pool client key `'triton'` (`src/services/models/job_pool.py:22`).
- Already done: every `TRITON_*` / `OP_TRITON_*` / `OP_FRAME_ENGINE_TRITON_*` environment variable is retired
  (`contracts/json/retired_env.json`, `src/config/retired_env.py`, `scripts/lib/retired_env.sh`). **[E]**
- Legitimate remaining uses (kept): the `tritonclient` package (the KServe v2 gRPC client the API uses to talk to
  the frame engine) and its `np_to_triton_dtype`; the protocol files `engine/crates/gpu_frame/proto/grpc_service.proto`
  and `model_config.proto` (upstream protocol, `package inference`); the `config.pbtxt` text format of
  `models/*/`; the retired-variable lists and their tests; the 0.7.0 upgrade path (`scripts/release/
  acceptance_phases_upgrade.sh`, `scripts/lib/retired_env.sh`, `tests/installer/test_env_upgrade*.py`); every
  Alembic revision file up to 0106 and its `schema_*` helpers (history; released ones are frozen by
  `src/db/migrations/released_revisions.txt`); `tests/db/released_schemas/v0.7.0.sql`; history in `CHANGELOG.md`
  sections before `[0.8.0]`, `docs/releases/v0.[1-7]*`, `docs/design/**` and dated measurement sections; a WIDER
  FACE file name containing "Tritons".

### 6.2 Naming rule

The server is the **frame engine** (the compose service `frame-engine`, the user docs' word). A model's name as
served is its **served name**. "engine" alone is not used for the server, because `model_engines` and "engine" in
this code mean TensorRT engines.

### 6.3 Mapping (wire and DB: exact; code: exact for public names, the lane applies the rule to the rest)

| Old | New | Where |
|---|---|---|
| `triton_name` | `served_name` | promote request, result and job status (`src/schemas/train_promote.py`), model lists (`src/schemas/models.py`), export upload form field (`src/routers/models_export.py:92`), curation model rows (`src/routers/curation/models.py:267`) |
| `triton_model` | `served_model` | bake-off model, job spec, run (`src/schemas/bakeoff/models.py`, `job_spec.py`, `run.py`), `examples/bakeoff/*/profile.json`, CLI flag `--triton-model` → `--served-model` |
| `suggested_triton_name` | `suggested_served_name` | `src/services/training/job_models.py:340` |
| `triton_status` | `frame_engine_status` | `src/schemas/model_admin.py`, `src/schemas/models.py:111` |
| `triton_loaded` | `frame_engine_loaded` | `src/schemas/train_promote.py:56`, `src/schemas/models.py:61` |
| `triton_unloaded` | `frame_engine_unloaded` | curation model unload result |
| `unloaded_from_triton` | `unloaded_from_frame_engine` | `src/schemas/models.py:141` |
| `triton_unreachable` | `frame_engine_unreachable` | `src/schemas/curation/config_common.py:439` vocabulary |
| health key `triton` | `frame_engine` | `src/routers/health.py`, `src/routers/curation/health.py` |
| model kind `'triton'` | `'frame_engine'` | curation models, class mapping, status words, frontend `ModelKind` |
| detector source `'triton'` | `'frame_engine'` | `config_vocabulary.py:347` |
| analysis `backend: 'triton'` | `'frame_engine'` | `engine_inference.py:692` |
| status component `'triton'` | `'frame_engine'` | `system_status.py:20` |
| error codes `triton_name_invalid`, `triton_name_reserved_separator`, `triton_deadline_exceeded`, `triton_unavailable` | `served_name_invalid`, `served_name_reserved_separator`, `frame_engine_deadline_exceeded`, and **`engine_unavailable`** if the semantics equal the ingest code of that name (the lane reads both sites; else `frame_engine_unavailable`) | `src/core/error_handlers.py`, routers |
| DB `promotions.triton_model_name`, `triton_version` | `served_name`, `served_version` | revision 0107 |
| DB `model_engines.triton_model_name` | `served_name` | revision 0107 (constraint name unchanged) |
| DB `embedding_model_versions.triton_image_model`, `triton_text_model` | `image_model`, `text_model` | revision 0107; `examples/embedding/catalog.tsv` header too |
| settings key `triton_model_residency` | `model_residency` | revision 0107 (row key + `ck_deployment_settings_key` list) |
| metric `op_frame_engine_triton_call_errors_total` | `op_frame_engine_model_call_errors_total` | `engine/crates/frame_engine/src/metrics.rs`, golden `metrics_families.json`, `contracts/json/frame_engine_v1.json`, `monitoring/dashboards/ingest-pipeline.json` |
| `TritonModelConfig` | `ServedModels` | `src/config/settings.py:32`, 129 uses |
| `TritonClientFactory`, `AsyncTritonDep`, `get_async_triton`, `_triton_async_client`, `_make_triton_client` | `FrameEngineClientFactory`, `AsyncFrameEngineDep`, `get_async_frame_engine`, ... | `src/core/dependencies.py` |
| `async_triton_pool`, `get_async_triton_pool`, `triton_pool`, `job_triton_pool`, `open_triton_pool`, `triton_pool_for_job`, `TRITON_CLIENT` | `async_model_pool`, `get_async_model_pool`, `model_pool`, `job_model_pool`, `open_model_pool`, `model_pool_for_job`, `MODEL_POOL_CLIENT` (`'model_pool'`) | `src/app/resources.py`, `src/services/models/job_pool.py`, tasks |
| `TritonDeadlineError`, `TritonLoadError`, `TritonUnloadError` | `FrameEngineDeadlineError`, `ModelLoadError`, `ModelUnloadError` | `src/utils/retry.py`, model lifecycle |
| `TRITON_CALL_ERRORS`, `TRITON_SYNC_CLIENT_TIMEOUT_S`, `TRITON_UNAVAILABLE_RETRY_AFTER_SECONDS`, `TRITON_INFLIGHT_TOTAL`, `TRITON_CHANNELS_TOTAL` | `MODEL_CALL_ERRORS`, `FRAME_ENGINE_SYNC_TIMEOUT_S`, `FRAME_ENGINE_UNAVAILABLE_RETRY_AFTER_SECONDS`, `FRAME_ENGINE_INFLIGHT_TOTAL`, `FRAME_ENGINE_CHANNELS_TOTAL` | constants |
| `triton_models_dir`, `TRITON_MODELS_DIR` | `model_repo_dir`, `MODEL_REPO_DIR` | training, promote |
| `check_triton_name`, `generate_triton_name`, `TRITON_NAME_RE`, `TRITON_NAME_MAX` | `check_served_name`, `generate_served_name`, `SERVED_NAME_RE`, `SERVED_NAME_MAX` | export, promote |
| `triton_on_demand` | `model_on_demand` | `src/config/footprint.py` |
| `ResidencyTriton`, `SequencedTriton` | `ResidencyServer`, `SequencedServer` | `idle_unload.py:152,228` |
| `TritonTextBackend` (`name = 'triton'`) | `FrameEngineTextBackend` (`'frame_engine'`) | `src/clients/pe_text_backends.py` |
| `format_detections_from_triton`, `_build_triton_entry`, `dedupe_triton_rows`, `triton_url`, `triton_reachable`, `triton_ok`, `triton_detail`, `_probe_triton`, log events `triton_*` | `format_detections`, `_build_frame_engine_entry`, `dedupe_serving_rows`, `frame_engine_url` (exists: reuse), `frame_engine_reachable`, ... `frame_engine_*` | everywhere; log event renames checked against `monitoring/` queries |

Any old name the table and the rule do not cover: the lane decides by the rule of 6.2 and lists it in its report.

### 6.4 Database revision `0107_served_names`

- `op.alter_column(table, old, new_column_name=new)` for the five columns (Alembic "Operation Reference";
  PostgreSQL ALTER TABLE ... RENAME COLUMN keeps indexes, unique constraints and the check expressions, which are
  stored parsed).
- `deployment_settings`: `UPDATE ... SET key = 'model_residency' WHERE key = 'triton_model_residency'`, then drop and
  create `ck_deployment_settings_key` with the new list under the naming convention (`op.f`; the migration-safety
  rules: freeze the value list inside the revision, never import it from the app).
- JSON keys: `jobs.params` and `jobs.result` rows whose kind is a promote or bake-off kind: move `triton_name` →
  `served_name`, `triton_model` → `served_model`, `triton_loaded` → `frame_engine_loaded`
  (`jsonb - old || jsonb_build_object(new, value->old)` where `? old`); the bake-off tables likewise. The lane
  first lists every JSON column whose writer used an old key (`rg` the writers) and covers each; event rows that
  are history and never parsed back stay.
- `downgrade()` reverses all of it (the round-trip test runs it).
- Tests (red first): `tests/db/test_migration_0107_served_names.py`: seed 0106 rows of each kind (a live promotion,
  an engine row, an embedding version, the settings row, a finished promote job and a bake-off spec with old
  keys), upgrade, read through the repositories (served name resolves, job status serializes), downgrade, equal to
  the seed. `tests/db/test_upgrade_from_release.py` keeps passing from `v0.7.0.sql`; `tests/db/test_migrations.py`
  one head. **DB tier: pending wave.**

### 6.5 Requests carrying an old key

No shim: a request model with `extra='forbid'` refuses an old key with 422. Use the mechanism the ingest flags
already use ("An old flag answers 422 and names its replacement", release notes) so the refusal names the new key
(the lane finds it with `rg "names its replacement" src`). One test per renamed request field.

### 6.6 Guard, contracts, frontend, docs

- **Guard (ratchet):** `scripts/codegen/check_backend_names.py` with `scripts/codegen/backend_names_allowlist.txt`
  (path glob, line regex, reason; entries only removed, never added without review), wired into
  `.pre-commit-config.yaml` like `check_naming_leaks.py` (always run, whole tracked tree). It fails on
  `(?i)triton` outside the allowlist of 6.1's kept uses. Test `tests/codegen/test_check_backend_names.py`: a fixture
  tree with one hit fails, an allowlisted `tritonclient` import passes. **Red first:** the guard on today's tree fails
  with thousands of hits; after T1-T3 and D1 it passes. The guard is what makes the rename complete after later
  merges.
- `make contracts` and commit `contracts/` in the same commit as the schema change (pre-commit rejects stale
  contracts).
- Frontend (T2): `types_models.ts`, `types_train.ts`, `types_bakeoff.ts`, `types_health.ts`, `api*.ts`,
  `promote.ts`, `modelStatus.ts`, `modelUnload.ts`, components (`PromoteModal`, `PastRunsTable`, `ModelPicker`,
  `AddDetectorPage`, models page, `SystemStatus`), stores (`health.svelte.ts`), tests and fixtures; user-visible text
  "Triton" becomes "model server" or "frame engine" (US English). The contract tests
  (`frontend/src/lib/contract/*Contract.test.ts`, `wireKeys.test.ts`) prove the types match the new contract.
  `frontend/CHANGELOG.md` entry.
- Engine and ops (T3): the metric rename (Rust + golden + `frame_engine_v1.json` + Grafana JSON); comments in
  `engine/crates/**` that call the frame engine "Triton" say "the frame engine" (comments about protocol
  compatibility keep "the KServe v2 protocol tritonclient speaks"); `models/*/config.pbtxt` comments; `docker/**`
  comments and READMEs.
- Docs (D1): every current-behaviour page; history stays history.
- Upgrade ledger and notes (D4): a class C row per renamed wire field and error code (table of 6.3, "change the
  call"), a class A row for revision 0107 (the upgrade moves the data), the metric rename for dashboard owners.

### 6.7 Risk and size

Risk: high by breadth (about 4,000 lines in code and tests), low per line. Mitigations: the mapping table, one
codemod the lane keeps in `.claude/tmp/` and re-runs after each merge conflict, the guard, contract tests on both
sides, the migration round trip, and an Opus review of T1 (schemas, migration, error codes) before merge. Phone
apps read none of these keys (`rg` over `phone/`: no hit). Size: T1 about 6 h, T2 about 2.5 h, T3 about 1.5 h.

---

## 7. Items 7, 8, 9, 11

- **7, RTX 40/50 kernel runs:** after 0.8.0; this host has only sm_86 cards. The release notes say which cards were
  tested.
- **8, NVIDIA letter:** after the end-to-end validation; outside this plan.
- **9, standards kit items (#249 in the private list):** they belong to the shared engineering-standards
  repository; nothing in OpenProcessor.
- **11, phone/iOS:** paused until everything here works end to end; the `mac` tiers stay out of RR15.

---

## 8. Which RR14 results stay valid, and RR15's tier list

RR14 (head `5f7b6cb60f`) keeps running; nothing is restarted. After this plan's merges:

| RR14 result | Valid after the changes? | Use |
|---|---|---|
| Images built and Trivy-clean | **No** as the final images (every image's `src`, `frontend` or `engine` changes). The Trivy *inputs* (requirements, locks, Dockerfiles, bases) do not change in this plan | RR15 runs `--scan always` (D1: the dated scan of the final images) |
| Every tier result | **No** as release evidence: the rename touches every Python, frontend and engine path | Its reds are fixed in the same coding wave (owner rule 3) |
| `installs-v070` + key | **Yes** (0.7.0 is frozen) | A8's first snapshot |
| Install and acceptance timings | Yes, as the "before" of S1-S3 | plan 31's status line |
| `example-wheel` red expected (c38-1) | fixed by c38 | not re-run on RR14 |

So the steps R3, R4, P1, P2 and O1 of the coordinator's finish plan are **not** run on RR14; they move to RR15's
install (P1/P2) and the final bundle (O1). RR14 is harvested for reds only.

**RR15 tier list** (every tier whose code changed; `round.sh --plan` prints it): `py-offline`, `py-db`,
`py-db-events`, `precommit`, `release-checks`, `rust-host`, `py-native`, `fe-unit`, `fe-e2e`, `rust-gpu-device`,
`native-parity-real`, `py-gpu`, `rust-stack`, `py-export`, `py-live`, `py-live-serial`, `py-differential`,
`py-image`, `py-live-s3`, `rust-s3`, `acceptance`, `acceptance-upgrade`, `example-wheel`, `install-trt`,
`py-install-cli`, `fe-live`, `fe-live-writes`, `fe-passkeys`, `fe-ui-acceptance` (prepare, judge, apply),
`installs-small` + `acceptance-small` (new). Out, with reason: `ios-*`, `android-*` (paused, item 11), `db-scale`
(no query of the scale set changes; the renamed columns are not on its paths: the lane confirms with `rg` over
`tests/db/scale*`), `fe-mutation` (a trend), `py-live-burn` (outbound covers off), `video-engine-ctest` (only
comments change in `engine/video_engine`; if T3 changes code there, it is in), `py-host-data`, `rust-host-data`,
`py-families` (their inputs and code paths are not touched; the coordinator confirms with the tier matrix).
RR15's list is committed as a named tier set (section 8a.3), never kept in an untracked file.

---

## 8a. RR14 baseline and after-round fixes

Owner decision (19 Dec): **RR14 is the before-measurement of this plan.** Lanes S1, S2, S3 (and A7, A9 later) are
judged against RR14's numbers, not RR13's. RR14 is the targeted 18-tier round on `5f7b6cb60f`; its tier list is
`py-offline, py-db, precommit, release-checks, rust-host, rust-gpu-device, py-gpu, rust-stack, py-live,
py-live-serial, py-export, acceptance, acceptance-upgrade, example-wheel, fe-live, fe-live-writes, fe-passkeys,
fe-ui-acceptance`. Sources: `artifacts_local/rounds/v080-RR14/status.tsv`, `load.tsv` (one row a minute: load,
RAM, GPU 0/1/2 MiB), the `== <step> <utc>` lines and `rc=` of each `build-*.log` and tier log.

### 8a.1 The before-measurement

Phase 0 was read at 15:08 UTC, while phase 1 ran; every later cell is filled by the coordinator when the round
ends (about 18:30 UTC) and written into this table and plan 31's status line in the same commit.

| Phase or step | UTC start | UTC end | Minutes | Serial or parallel | Note |
|---|---|---|---|---|---|
| preflight | about 13:48 | 13:58:19 | about 10 | | to be read from the console log |
| images: build + audit + size budgets | 13:58:19 | about 14:25:14 | about 27 | serial, 10 images one after the other | [M] `build-images.log` |
| images: Trivy gate + report | 14:25:14 | 14:38:36 | 13.4 | serial, after the build | [M]; the trivy-db download at 14:25:14 opens the window |
| test images | 14:38:36 | 14:39:16 | 0.7 | serial | [M] |
| engines card 0, then card 1 | 14:39:16 | 14:42:43 | 1.7 + 1.75 | **serial on two cards** (A3) | [M]; current already |
| archive cpu, then gpu | 14:42:43 | 14:58:12 | 3.5 + 12.0 | **serial, after the images** although independent (A3) | [M] |
| archive postgres image | 14:58:12 | 14:58:12 | < 0.1 | | [M] |
| **phase 0 total** | about 13:48 | 14:58:12 | **about 70** (60 from the first build line) | everything serial | RR13: 72.5 |
| phase 1 (CPU tracks + GPU 0) | 14:58 | (fill) | (fill) | parallel tracks; `py-db` expected to bound it | |
| phase 2 (stacks: `stack-gpu` on GPU 1, `stack-live`) | (fill) | (fill) | (fill) | waits for all of phase 1 (barrier, A7) | `py-live-serial` serial by design |
| phase 3 (installs and their tiers) | (fill) | (fill) | (fill) | **one track: 0.7.0 install, then fresh install, then every tier** (A6) | |
| phase 4 (verdict, cleanup) | (fill) | (fill) | (fill) | | |
| **round total** | | | (fill) | | RR13: 328 |

Host idle share [M, `load.tsv`, 48 cores]: phase 0 (60 samples) mean load 30.1, so about 37 % of the host idle;
GPU 0 and GPU 1 idle the whole phase, GPU 2 above 1 GiB in 35 % of samples (another process). Phase 1 (first 11
samples) mean load 48.6, GPU 0 busy 72 %, GPU 1 and 2 idle. The coordinator adds the phase 2, 3 and whole-round
rows (mean load, share of samples under load 24, share of minutes each card is idle) after the round, with the
same awk over `load.tsv` (epoch boundaries from `status.tsv`).

What S1-S3 must show against these numbers in RR15 (the verdicts of plan 31's lanes): phase 0 without the Trivy
window when its inputs are unchanged (but RR15 is the final build and scans once, D1, so the A1 saving is proven
on the next round instead), archives inside the image window, the two engine sets side by side; phase 3 as two
tracks with overlapping `installs-v070` and `installs-fresh` times; the 0.7.0 chain under 6 minutes from the
snapshot; every install printing its `timings.tsv`; a red seed check under 1 minute.

### 8a.2 RR14 tier results and the fix lane

One row per RR14 tier; the coordinator fills **Result** (pass / red / NOT RUN with its reason) and **Root cause**
from the tier log when the round ends. **Every red goes into ONE fix lane, `v8-c39-rr14-reds` (Sonnet, high),
together with what c38 has not already fixed, before RR15.** That lane is merged in wave W4 like the others; the
fix is proven by RR15, and a red that needs proof before RR15 (it blocks a merge decision) re-runs as one tier
with A9 on RR14's kept stacks.

| Tier | Track | Minutes | Result | Root cause (file:line) | Fixed by |
|---|---|---|---|---|---|
| py-offline | cpu-a | | | | |
| py-db | cpu-b | | | | |
| precommit | cpu-c | | | | |
| rust-host | cpu-c | | | | |
| release-checks | cpu-c | | | | |
| rust-gpu-device | gpu0 | | | | |
| py-gpu | stack-gpu (GPU 1) | | | | |
| rust-stack | stack-gpu (GPU 1) | | | | |
| py-export | stack-gpu | | | | |
| py-live | stack-live | | | | |
| py-live-serial | stack-live | | | | |
| acceptance | inst (fresh, GPU 2) | | | | |
| acceptance-upgrade | inst (0.7.0, GPU 0) | | | | |
| example-wheel | inst | | expected red (c38-1, served name) | `scripts/examples/wheel_example_live.py` `step_promote` | c38 |
| fe-live | inst | | | | |
| fe-live-writes | inst | | | | |
| fe-passkeys | inst | | | | |
| fe-ui-acceptance | inst (prepare, judge, apply) | | | | |

Plus the stage rows the verdict reads (`installs-prepare`, `installs-v070`, `installs-fresh`, their keys,
`installs-fresh-seed`): a red there hides every tier behind it, so it is root-caused first.

### 8a.3 Durable scripts: the rehearsal runs only from committed scripts

The release rehearsal (RR15 and everything after it up to the hand-off) runs entirely from committed scripts:
`scripts/test/round.sh` and its tier list `scripts/test/tiers.toml`. No step is an ad-hoc shell command, an
untracked file or a hand-edited override. What is still manual today, and what replaces it:

| Manual today | Committed replacement | Lane |
|---|---|---|
| The `--only` tier list kept in the untracked `artifacts_local/rounds/RR14.tiers` | Named tier sets in `scripts/test/tiers.toml` (`[sets]` table: `release-0.8.0` = section 8's list, `rr14` for the record); `round.sh --set NAME`; `scripts/test/check_tier_matrix.py` refuses a set naming an unknown tier; the round writes the set name and its expansion into `head.txt` | S2 |
| Moving a 0.7.0 install folder into a new round by hand (the handoff's "move `inst/v070`" step) | A8's snapshot functions in a committed `scripts/test/lib/v070_snapshot.sh` (`key`, `save`, `restore`) called by `round_install.sh`, and `round.sh --snapshot-from <round dir>` to adopt RR14's passing 0.7.0 install once (validated by the same key) | S2 |
| Re-running one tier's command by hand against a kept install (the finish plan's R3) | `round.sh --only <tier> --reuse <round dir>`: reuses that round's kept stacks and installs and A9's image reuse | A9 |
| The speed runs P1 and P2 (hand-typed `op_cmp`, `stage_cost`, video client calls, an untracked compose override for `OP_VIDEO_ENGINE_PORT`) | Round tiers `speed-image` (both arms, cells of section 2), `speed-video` and `leak-check` / `leak-check-small` in a `speed` track run with `round.sh --phase speed --reuse <RR15 dir>`, implemented in a committed `scripts/test/lib/round_speed.sh`; the video service through a committed overlay `docker/test/compose.video-service.yml` (or the installer's own setting, if one exists: the lane checks first); `needs = ["install:op-r3-inst", "input:OP_R3_QUIET_ACK"]`: the tier refuses to start unless the input names the relay message in which the other sessions agreed to the quiet window (no wait loop, owner rule: holds end on a peer message), and op_cmp's foreign-load gate marks every cell | `v8-s-round-tiers` |
| The owner-stack install (O1, typed installer arguments) | `scripts/release/owner_stack.sh --bundle <dir> --gpu N --project-name NAME [--dry-run]`: the bundle's installer with the local images and model cache, prints URL and where the owner key is; a tier-like row `owner-stack` in `tiers.toml` with `round = "release"` run by `round.sh --phase release` after the verdict; installer dry-run test under `tests/scripts/` | `v8-s-round-tiers` |
| Docs screenshots and the hero (D3, H0 tools run by hand) | Tier `docs-shots` (`round = "inst"`, after the seed, `needs = ["install:op-r3-inst"]`): runs the three capture scripts and `render_detect_hero.py --check` into the round folder; the commit of the images and the vision review stay review steps on its output | `v8-s-round-tiers` |
| The 12 GB measurement M0 (when it cannot read the owner's install) | Tier `vram-budget-small` on the `inst-small` track: `gpu_memory_budget.py` at the points of section 4.3, exit 3 over budget | S2 (with the track) |

Deliberately not scripts (judgement, not steps): the UI-acceptance judge reading the prepared sheets (the round's
`--ui-stage prepare` and `apply` are the scripted ends), the vision review of screenshots, and the relay agreement
for a quiet window (its message id is the scripted input). Each is a named stage boundary in the round, never a
wait loop.

New lane **`v8-s-round-tiers`** (Sonnet, high, about 4 h; after S1 merges, beside S2 and A9; conflicts with them only
in `tiers.toml` rows): `scripts/test/lib/round_speed.sh`, `scripts/release/owner_stack.sh`,
`docker/test/compose.video-service.yml`, the `speed`, `release` and `docs-shots` rows of `tiers.toml`,
`scripts/test/check_tier_matrix.py` (new track names), `scripts/test/test_inputs.env.example`
(`OP_R3_QUIET_ACK`), tests in `tests/scripts/` (dry-run of `--phase speed` lists each tool once; a missing quiet
input refuses the tier; owner-stack dry run prints the installer line), `docs/releases/RELEASE_CHECKLIST.md`
steps rewritten to name the round commands. Merged in W4, so RR15 and the P window run through it.

---

## 9. CHANGELOG, release notes, upgrade notes (lane D4)

- `CHANGELOG.md` `[0.8.0]` (today 288 lines dated 2026-12-17; the date becomes the tag date): order
  **Highlights** (user-facing, 8 to 10 bullets: native engine and the executor choice, your detectors on TensorRT,
  12 GB cards, processing choice, add your own detector, settings in the app, culling filters, storage move, the
  installer's timings and fail-fast, the photo library additions), **Breaking changes** (the release notes' list
  plus the served-name/frame-engine renames with the table, the metric rename), **Upgrade notes**, then Keep a
  Changelog 1.1.0's Added, Changed, Removed, Fixed, Security grouped by area (engine, API, curation, library,
  installer, frontend, docs). Each big item once, clearly; small fixes grouped ("about 40 fixes from the release
  rounds; see the round reports"), not every nit.
- `frontend/CHANGELOG.md`: fold `[Unreleased]` into `[0.8.0]`; same order; the frontend's own breaks (model kind,
  field names).
- `docs/releases/v0.8.0.md`: the highlights mirror the changelog; breaking changes gain the rename; known limitations
  gain "RTX 40/50 kernels not tested on hardware"; quick start unchanged.
- `docs/releases/upgrade_0.7.0_to_0.8.0.md`: rows per 6.6; the installer's new timings file; the 12 GB residency
  behaviour (models unload on refusal on small cards).
- Checks: the changelog CI rules (`.github/workflows/frontend.yml` `changelog` job), `check_docs_vs_code.py`,
  `scripts/release/preflight.sh --version 0.8.0` (its changelog checks) in dry form.

Risk: low. Size: about 3 h, drafted during RR15, finalised after P1.

---

## 10. Leak check (lane L0 builds the tool; the run is in the P window)

### 10.1 What exists

- Frame engine: the 30 s idle trim of the frame pool (`engine/crates/frame_engine/src/engine/idle_trim.rs`,
  `cuMemPoolTrimTo`), gauges `op_frame_engine_frame_pool_reserved_bytes` and `_peak_bytes`, `ledger_bytes`,
  `model_device_bytes{model}`, `weight_store_bytes`, `nvjpeg_in_use_bytes`, `slab_in_use_bytes`,
  `host_decode_bytes_in_use`, counters `model_loads`, `model_unloads`, `frame_pool_trims`
  (`frame_engine/tests/golden/metrics_families.json`); the video ring's deliberate "leaked, not freed" path for a
  slot whose fences cannot be ordered (`frame_engine/src/video/ring.rs:246`), `op_frame_engine_video_slots_busy`.
- The other video engine: `slots_held` vs `slots_busy` ("a value that stays above slots_busy with the GPU idle is a
  leak") and `idle_releases` (`engine/video_engine/src/server/metrics.hpp:24-28`).
- Python: idle unload (300 s on on-demand installs, off on `standard`), Celery `max_memory_per_child` on the home
  layout (`OP_HOME_MAX_MEMORY_PER_CHILD_KB`), which recycles a child and so can hide a slow leak.
- `scripts/bench/gpu_memory_budget.py` reads the engine's own MiB (nvidia-smi by PID), every gauge and the loaded
  models.

### 10.2 The tool

`scripts/bench/leak_check.py` (header, `--help`, tests; reuses `gpu_memory_budget.py`'s parsers by import):

- Cycle (N = 8, default; 4 on the 12 GB run): create a throwaway project, ingest S1 500 COCO photos (`full`
  preset) through the bulk ingest route, wait for its job through the job event stream (bounded by
  `--cycle-timeout`), delete the project; then unload and load every on-demand model of the plan through the model
  routes; then one text search and one `/detect` on a promoted model if `--promoted NAME` is given; then wait for
  the idle trim (`POOL_IDLE_TRIM` 30 s + 5 s, one sleep, bounded) and sample.
- Samples per cycle: engine own MiB (nvidia-smi by PID), every memory gauge above, `model_loads`/`model_unloads`
  deltas; engine host RSS; per-process RSS of `api-py` and every worker container (`docker top <c> -eo
  pid,rss,args`, no exec), and the Celery recycle count in the window (a recycle is reported, because it hides a
  leak).
- **Pass bars** (cycles 1-2 are warm-up: caches, lazy OCR shapes up to their caps, pools):
  1. Engine VRAM own MiB at the quiet point of cycles 3..N: max − min ≤ 64 MiB and the least-squares slope
     (`statistics.linear_regression`, Python stdlib) ≤ 8 MiB per cycle.
  2. After the unload of every on-demand model: `ledger_bytes` equals cycle 2's value exactly, own MiB within 64 MiB
     of it, `frame_pool_reserved_bytes` 0 after the trim.
  3. Engine host RSS slope ≤ 16 MiB per cycle and growth ≤ 2 % over cycles 3..N.
  4. Each API and worker process: RSS slope ≤ 8 MiB per cycle; no Celery recycle in the window (else the bar is
     read on the per-child RSS before the recycle and the recycle is named).
  5. Per cycle, each model loads at most once (the G1a thrash check).
  6. Video (P2 window): after each pass `op_frame_engine_video_slots_busy` 0, no "the memory is leaked" log line.
- Output: JSON lines per cycle, a verdict table; exit 1 on any failed bar with the bar and the numbers.
- Tests (red first, offline): synthetic series: flat passes; +20 MiB per cycle fails bar 1; a ledger 1 byte off
  fails bar 2; a recycle is reported; a thrash fails bar 5.
- Runs: on RR15's kept install (GPU 2) right after P1 (about 20 min) and on the 12 GB track's install (GPU 1, N=4,
  200 photos, about 10 min). Results into `docs/PERFORMANCE.md` 0.8.0 section and the release notes' test list.

Risk: low (a tool). Size: about 3 h.

---

## 11. Lanes and briefs

### 11.1 Rules for every lane (paste into each brief)

Own worktree `.claude/worktrees/<lane>` on branch `lane/<lane>` from the head named at spawn; link `.venv` to the
main checkout's (`ln -s` the main `.venv`), link `frontend/node_modules` and `docs-site/node_modules` to the main
checkout's; Rust lanes use the shared `sccache` and a per-lane `CARGO_TARGET_DIR` under `.claude/tmp/<lane>/target`
that is `cargo clean`ed when the lane merges. Never `npm ci`/`npm install`, `pip install` or a toolchain download in
a worktree. **Light checks only:** the touched tests (red seen before green, both reported), `.venv/bin/pre-commit
run --files <touched>`, `cargo test -p <crate>` for touched crates, `scripts/test/round.sh --dry-run` where the round
changes, `npm run check` and touched vitest files for frontend. No Docker, compose, GPU, DB tier, live tier, full
suite or `--all-files`: write those tests and list them as **pending wave run**. One commit per concern,
conventional message, hooks on, never `--no-verify`, no new `# type: ignore` or `noqa` without a reason the hook
accepts, no `git stash`, never wrap `git commit` in `timeout`. No wait loops, no `pgrep -f`; every wait bounded.
Never push, never merge. No compatibility shims; delete what a change supersedes in the same commit. Class identity
by name. Read the official docs of each library or tool touched (pinned version) and cite them in the commit body.
Report: commits (hash, subject), red/green lines, pending wave tests, what the live check must show, any name or
rule decided outside the brief.

### 11.2 Briefs

**c38** (Sonnet, high, about 45 min): as written in `.claude/work/lane_briefs_2026-12-19.md` (wheel example served
name, cluster 409 follow, promote timeout 1800 s, waiter spin, `completed_with_errors` decision). Note for T1:
c38 reads the promote job's served name; it uses today's field `triton_name`, which T1's codemod renames.

**S1, S3, S2** (Sonnet; medium, medium, high): as in that file and plan 31 section 6, with these additions:
- S1 A1: RR15 is the final build, so its call passes `--scan always`; the hash cache is still written.
- S3: also writes per-model rows so M1 and the 12 GB install print where their time goes.
- S2: add the `inst-small` track of section 4.5 (GPU 1 after `stack-gpu`), and the D3 engine-cache key includes
  the config's max batch (G1b).

**A9 `v8-s-round-reuse`** (Sonnet, high, about 3 h, after S1 merges): plan 31 A9. Files:
`scripts/test/lib/round_build.sh` (`needed_items`), `scripts/test/tiers.toml` (`needs` may name images),
`scripts/release/build_and_publish.sh` (`--only` exists), the image context list from
`scripts/release/audit_image_files.py` `_final_stage_copies`, tests under `tests/scripts/` (path list per
Dockerfile; dry run of `--only py-gpu` shows `--only api,server,frame_engine,postgres`). Also: a doc-only commit
after RR15 rebuilds an image only if that image copies the changed path.

**A7 `v8-s-round-sched`** (Opus card at GO, about 30 min, written into plan 31 as section 3 A7a: edges from RR14's
`load.tsv` and `status.tsv`; then Sonnet, high, about 4 h, codes during RR15 from the S2 head): plan 31 A7.
Files: `scripts/test/round.sh` (`run_phases` → one event loop with `wait -n -p`), `scripts/test/lib/round_core.sh`
(`TRACK_CORES`, edges), `tests/scripts/test_round_sh.py`, `tests/scripts/test_round_real.py` (fake tracks of known
length: start order, no start before an edge, interrupt tears down). Merges after RR15 is green.

**M0** (coordinator, not a lane): section 4.3.

**G1 `v8-12gb-evict`** (Sonnet, high, Opus review, about 4 h + 1.5 h for G1b): section 4.4. Files:
`src/clients/model_residency.py`, `src/clients/engine_control.py`, `src/services/models/idle_unload.py`,
`src/services/engine_inference.py` (pass `keep`), `src/config/advisory_locks.py`, the API metrics module, tests under
`tests/clients/` and `tests/periodic/`; G1b: `scripts/lib/footprint.sh`, `src/config/footprint.py`,
`scripts/lib/config.sh`, `scripts/lib/config_models.sh`, `config_templates/profiles/small.json`,
`tests/test_footprint_tables.py`, `tests/installer/`. Docs: `gpu-sizing.mdx` 12 GB section (numbers from M0). Does
not touch names T1 renames except through the codemod after merge (G1 merges before T1).

**G2 `v8-12gb-ocr-scratch`** (Sonnet, high, Opus review, about 4 h; only if M0's rule says so): section 4.4.

**T1 `v8-rename-backend`** (Sonnet, high, Opus review, about 6 h; starts after c38 merges): section 6, Python side.
Order of commits: (1) the guard and its allowlist and test (red: it fails on the tree; commit with the allowlist
also listing today's hits under a temporary `pending: T1/T2/T3/D1` reason, so hooks pass, and each later commit
removes the entries it fixes; the final commit of D1 leaves only the kept uses of 6.1); (2) schemas + routers +
error codes + `make contracts` + their tests (this commit is T2's base); (3) revision 0107 and its tests; (4)
services, clients, config, tasks, scripts, examples, tests (codemod, then by hand where the rule needs judgement);
(5) the CLI flag and `examples/` profiles. Files: `src/**`, `tests/**` (Python), `scripts/**` (except the kept upgrade
uses), `examples/**`, `contracts/**`, `Makefile`, `pyproject.toml` comments, `openprocessor`,
`setup-openprocessor.sh` (comments and messages only). Keep list: section 6.1.

**T2 `v8-rename-frontend`** (Sonnet, medium, about 2.5 h; from T1's commit 2): section 6.6 frontend. Checks: `npm
run check`, touched vitest files, the contract tests; Playwright specs touched are pending wave.

**T3 `v8-rename-engine`** (Sonnet, medium, about 1.5 h; at GO): metric rename and comments in `engine/**`, `models/**`
comments, `docker/**`, `monitoring/**`. Checks: `cargo test -p frame_engine` (golden metrics), clippy on the crate,
pre-commit on touched files.

**L0 `v8-leak-check`** (Sonnet, medium, about 3 h; at GO): section 10.2. Files: `scripts/bench/leak_check.py`,
`tests/bench/test_leak_check.py`.

**H0 `v8-hero-boxes`** (Sonnet, high, about 3.5 h; at GO): sections 1.3 and 1.4. Files: the overlay components and
their tests, a server-side fix if the frame is wrong there, `frontend/e2e/...` live test (pending wave),
`scripts/docs/render_detect_hero.py`, `tests/test_render_detect_hero.py` (beside `tests/test_docs_vs_code.py`), `scripts/docs/create-workflow-gif.sh`,
`scripts/docs/capture_backend_screens.py`. `frontend/CHANGELOG.md` entry if the UI changes.

**D1 `v8-docs-text`** (Sonnet, medium, about 4 h; starts when T1 has merged so the text matches the code; codes
during RR15): section 1.6 and the docs part of 6.6. Files: `docs-site/docs/**`, `README` files other than the root,
`INSTALLATION.md`, `docs/*.md` current-behaviour docs, `docs/research/cluster_types.md`, `docs/PERFORMANCE.md`
header. Last commit empties the guard allowlist's `pending` entries.

**D2 `v8-readme-landing`** (Sonnet, high, about 2 h; during RR15): section 1.2. Files: `README.md`,
`docs-site/site.config.ts`, `docs-site/src/components/{Hero,FeatureGrid,ScreenshotShowcase}`, `docs-site/src/pages/
index.tsx`. Placeholders for the hero, the screenshots and the speed table are named paths filled in step S and F.
Coordinator (Opus) reviews the copy.

**D3 `v8-docs-shots`** (Sonnet, medium, about 2.5 h; after RR15 green, on the kept install): section 1.5, plus the
vision-review agent (Sonnet).

**D4 `v8-changelog`** (Sonnet, medium, about 3 h; drafted during RR15, final after P1): section 9.

**`v8-c39-rr14-reds`** (Sonnet, high; starts with RR14's first red, one lane for all of them): section 8a.2. Each
red: root cause from the tier log, red-then-green test at the lowest level that shows it, the live proof listed
as pending RR15.

**`v8-s-round-tiers`** (Sonnet, high, about 4 h; after S1 merges): section 8a.3.

### 11.3 Who touches what (merge conflicts)

| Lane | Files | Conflicts with |
|---|---|---|
| c38 | `scripts/examples/wheel_example_live.py`, `scripts/release/acceptance_phases.sh`, `scripts/test/lib/round_install.sh` (one line), `round_seed.py`, tests | S1 (`round_seed.py`), S2 (`round_install.sh`): merge c38 first |
| S1 | `scripts/test/lib/round_{build,stacks,preflight}.sh`, `round_seed.py`, inputs example, tests | c38, A9 |
| S3 | `setup-openprocessor.sh`, `scripts/lib/{api_ready,model_setup}.sh`, installer tests | T1 (messages only), G1b (none in the same functions) |
| S2 | `round_install.sh`, `round.sh`, `round_core.sh`, `tiers.toml`, `check_tier_matrix.py` | A9 (`tiers.toml`), A7 |
| A9 | `round_build.sh`, `tiers.toml`, `build_and_publish.sh` | S1, S2 |
| `v8-s-round-tiers` | `round_speed.sh`, `owner_stack.sh`, video overlay, `tiers.toml` rows, `check_tier_matrix.py`, checklist | S2, A9 (`tiers.toml` rows only) |
| `v8-c39-rr14-reds` | wherever RR14's reds are | decided per red; merges before T1 |
| A7 | `round.sh`, `round_core.sh` | S2 (A7 starts from S2's head) |
| G1 | residency, idle unload, footprint | T1 (renames in the same files: G1 merges first, T1 re-runs its codemod) |
| G2 | `engine/crates/frame_engine/src/models/{trt/device.rs,ocr.rs}`, OCR branch | T3 (comments only) |
| T1 | `src/**`, `tests/**`, `scripts/**`, `examples/**`, `contracts/**` | everyone: merges after the product lanes, codemod re-run on conflict |
| T2 | `frontend/src/**` | H0 (overlay files): H0 merges first |
| T3 | `engine/**` comments + metric, `models/**`, `docker/**`, `monitoring/**` | G2 |
| L0 | new files | none |
| H0 | overlay components, `scripts/docs/*` | T2, D3 |
| D1-D4 | docs | each other: D1 → D2 → D3 → D4 |

---

## 12. Order of work (one schedule, one full round)

T0 = the owner's GO. Times are estimates [I]; the coordinator writes actual times into this file's status line.

| Step | What | Start | Ends about | Machine |
|---|---|---|---|---|
| W0 | Spawn c38, S1, S3, T3, L0, H0, G1 (G1a part); A7 Opus card; M0 asked/booked | T0 | | CPU light |
| W0' | RR14 continues; its reds go to small fix lanes at once (briefed like c38) | running | ~T0+4 h | GPU 0/1/2 |
| M0 | 12 GB measurement, decision rule of 4.3 applied; G1b/G2 go or no-go | T0+0.5 h | T0+1.5 h | GPU 1 (booked) or read-only |
| W1 | Merge c38 (guards after); T1 starts | T0+1 h | | |
| W2 | Merge S3, T3, S1; S2, A9 and `v8-s-round-tiers` start; G2 starts if M0 says so; RR14 reds (section 8a.2) go to `v8-c39-rr14-reds` as they appear | T0+3 h | | |
| W3 | Merge L0, H0, G1 (+G1b); T1 commit 2 lands → T2 starts | T0+4.5 h | | |
| W4 | Opus review of T1; merge (G2), `v8-c39-rr14-reds`, A9, `v8-s-round-tiers`, T1, T2, S2; D1 starts; RR14's section 8a tables filled | T0+6.5 h | T0+7.5 h | |
| W5 | Merged-tree light gate: offline guard tests, `round.sh --plan` and `--dry-run`, contracts check | T0+7.5 h | T0+8 h | CPU |
| R | **RR15** on the merged head: `round.sh --set release-0.8.0 --scan always` (section 8a.3); GPUs 0/1/2 booked over the relay | T0+8 h | T0+12 h (est. 3.5-4 h) | all |
| R' | During R: A7 codes; D1, D2, D4 code; reds go to one fix lane each and re-run with A9 (only the red tiers, on the kept stacks and installs) | T0+8 h | | CPU |
| S | Tier `docs-shots` has captured on RR15's kept fresh install (seeded); D3 reviews (vision agent), renames and commits | T0+12.5 h | T0+14.5 h | CPU, browser |
| P | QUIET window: `round.sh --phase speed --reuse <RR15>`: P1 (75 min), leak check (20 min), P2 (30 min), 12 GB leak/peak M1 (15 min) | T0+14.5 h | T0+17 h | GPU 2, GPU 1 |
| F | README speed table, PERFORMANCE 0.8.0 section, gpu-sizing numbers, CHANGELOG/notes final; docs checks (`check_docs_vs_code.py`, docs-site build, pre-commit on touched files); merge A7 (tests green); any image that copies a changed doc path rebuilt by A9's rule | T0+17 h | T0+18 h | CPU |
| O | Owner stack: `round.sh --phase release` runs `scripts/release/owner_stack.sh` with the final bundle on the card the owner picks (Q1), local images and cache, kept running; RR15's installs come down (`--phase 4`) | T0+17 h | T0+18 h | GPU per Q1 |
| H | Hand-off report: verdict, owner stack URL and login, speed tables, leak verdict, 12 GB table, what remains (publish-time from-scratch install, dated scan already done in RR15), tag/publish steps. Stop before any tag or push | T0+18 h | | |

**Full rounds: one (RR15).** Fix re-runs are single tiers on the kept stacks (A9). The from-scratch install exactly
as a new user, from the registry, runs once at publish (D3), after the owner's GO; it is not a test round.

Cleanup at each merge (standing rule): `git worktree remove`, branch delete, `cargo clean` of the lane's target,
`.claude/tmp/<lane>` removed; `df -h` of the data disk after each round step.

---

## 13. Effort summary

| Block | Hours of wall time |
|---|---|
| Coding wave W0-W5 (parallel lanes, reviews, merges) | about 8 |
| RR15 | about 4 (3.5 with S1-S3; target 2 needs A7 + A13) |
| Screenshots and review | about 2 |
| Speed, leak, 12 GB runs | about 2.5 |
| Docs final, owner stack, hand-off | about 1.5 |
| **Total from GO** | **about 18** |

Agent cost guide: Sonnet for c38, S1-S3, A9, A7 build, G1, G2, T1-T3, L0, H0, D1-D4, the vision review; Opus for the
A7 card, the T1 and G1/G2 reviews, the README copy review. No Opus lane.

---

## 14. Open questions for the owner (each with a recommendation)

| Id | Question | Recommendation |
|---|---|---|
| Q1 | Which card for your hand-off stack: the 12 GB RTX 3080 Ti (GPU 1, which you are testing on) or an A6000 (GPU 0)? | GPU 1 if the other session of that card agrees: it is the card you are testing and the 12 GB path then gets daily use; else GPU 0 |
| Q2 | If the `full` preset does not fit 12 GB even after caps and shared OCR scratch (section 4.3, last branch): ship "12 GB runs the `full` preset in two model groups" as a feature in 0.8.0, or ship 12 GB with the `photo_library` preset as the default and `full` documented as needing 16 GB? | decide after M0; recommend the second (no new feature during the freeze) unless M0 shows the gap is under 1 GB |
| Q3 | May M0 read your running 12 GB install's metrics read-only, or should we book GPU 1 for 45 minutes? | read-only scrape first; it disturbs nothing |
| Q4 | A13: may CI on the exact head stand for the CPU tiers (needs `int/v080` pushed for each round head)? | yes after 0.8.0; it is what takes the round from about 2.5 h to about 2 h |
| Q5 | Wire names: `served_name` for a model's name and `frame_engine_*` for the server's state (section 6.3)? | yes: "engine" alone already means TensorRT engines in the code |
| Q6 | WBF: not in 0.8.0, a study after (section 5.3)? | yes |
| Q7 | README length: move the long reference sections to the docs site and keep the README under about 200 lines? | yes |
| Q8 | Screenshot widths 1440 and 430 (renaming every `-1600` image)? | yes: the same widths the browser checks use |
| Q9 | RR14: harvest its reds only, no P1/O1 on it (they move to RR15)? An interim stack for you from RR14 meanwhile? | harvest only; an interim stack only if you want to keep testing before RR15 |
| Q10 | A7 lands after RR15 (finish about 3 h sooner) rather than before? | yes |

---

## 15. Docs consulted

- Alembic "Operation Reference" (`alter_column(new_column_name=...)`), PostgreSQL 18 "ALTER TABLE" (RENAME COLUMN
  keeps dependent indexes and constraints).
- TensorRT Developer Guide: execution context memory (`kUSER_MANAGED`, `setDeviceMemoryV2`, sharing a block between
  contexts that do not run concurrently).
- CUDA Driver API "Stream Ordered Memory Allocator" (`cuMemPoolTrimTo`), as used by the idle trim.
- Solovyev et al., WBF (arXiv:1910.13302) and the `ensemble-boxes` README; Akyon et al., SAHI (arXiv:2202.06934)
  and the `sahi` postprocess options.
- Python `statistics.linear_regression` (3.10+); Docker `docker top` (ps options); Docker Compose merge rules (cited by
  `a4c0275a93`).
- Pillow `Image.save(save_all=True)` for GIF; ffmpeg VP9 encoding guide; GitHub Docs on images and video in Markdown
  (a repo-relative video does not render in a README).
- Docusaurus `onBrokenLinks` (the build fails on a broken link); Keep a Changelog 1.1.0.

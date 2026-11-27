# Near-duplicate detection: short-run prototypes nd:P0, nd:P1, nd:P2

| Field | Value |
|---|---|
| Status | Registered 2026-11-05 before any score was read (commit `4481b0998`); tier-1 results of nd:P0, P1 and P2 recorded in sections 2 to 6 |
| Plan | [09d_research_near_duplicates.md](../design/v070_rebuild/09d_research_near_duplicates.md) section 6, capped by [08_research_prototype_track.md](../design/v070_rebuild/08_research_prototype_track.md) section 2.1 (short-run protocol: tier 0 CPU smoke, tier 1 short seeded run, today's approach as control, early stop, at most 3 arms plus the control, no tier 2 without the coordinator) |
| Code | `scripts/research/near_dup/` (exact pins in `requirements.txt`, resolved set in `requirements.lock`), tests in `tests/research_scripts/` |
| Raw outputs | `artifacts_local/near_dup/` (gitignored); small backing JSON in `docs/benchmarks/near_duplicate_detection/` with `SHA256SUMS` |
| Budgets (tier 1) | nd:P0 0.2 GPU h + 2 CPU h; nd:P1 0.5 GPU h + 2 CPU h; nd:P2 0.2 GPU h + 1 CPU h. The SSCD copy-model arm of P2 is cut (no copy-model tier in v0.7.0) |

This note is append-only: a result is added under Results; the registration above the line is never edited after the first score.

## 1. Registration

### 1.1 Decision each prototype feeds

- P0: trust in every nd row (is the venv the product's space).
- P1: seed defaults of `near_dup_profile` (`image.dedup_cosine`, linkage, `max_group_size`) read before the W2.3a cut. If no cut meets every bar, today's cosine 0.98 stays.
- P2: whether the exact tier key is SHA-256 (RD-43, cost per MB) and whether a perceptual-hash tier (PDQ) earns a place (RD-46).

### 1.2 Control (today's approach)

Whole-frame embedding, unit norm, cosine edge at 0.98, connected components (single linkage), no guard:
`src/services/detection/frame_dedup.py::near_dup_groups` (PE-Core-L14-336, the images index `pe_embedding`)
and, for the core path, an OpenSearch `cosinesimil` score `(1 + cos) / 2` at 0.99, which is cosine 0.98.
The control is run through the product function itself on the same vectors (`group.py` imports it), so
the baseline rows are the product's numbers. The commit the product modules were imported from is stamped in every results JSON.

### 1.3 Spaces (arms by space)

| Arm | Space |
|---|---|
| `pe_frame` | PE-Core-L14-336 whole frame, product preprocessing (`scripts/bench/pe_preprocess.py`), the images-index space |
| `mobileclip_frame` | MobileCLIP2-S2 whole frame, 256 px, the core-path space |

Not run in this window: `PE crop` (crop level). Crop-level copies need detector boxes mapped through every
transform and belong to nd:P4 (post-tag, RG-5). P1's crop-level cut therefore stays at today's 0.98 and this is said wherever the defaults are quoted.

### 1.4 Arms by grouping rule (within a space)

| Arm | Rule |
|---|---|
| control `single` | single linkage (connected components), today's rule |
| `single_guard` | single linkage; a component larger than `G = 50` is re-split by complete linkage at the same cut (`G` is 50 because one constructed family is 11 members; the profile's 1,000 default would never trigger here) |
| `complete` | complete linkage at the cut on each connected component |

Three arms plus the control is the limit (section 2.1 of the track): the three arms above are exactly that, in each of the two spaces.

### 1.5 Sample, seed, split

- Originals: 2,000 images, 1,000 COCO val2017 plus 1,000 Open Images V7 validation (seeded, disjoint by SHA-256 from every SHA-256 listed in `scripts/datasets/manifests/*.json`). The Open Images images are the validation images already present locally (the vehicles and faces sets, 2,246 images); a fresh Open Images download was not needed. Seed `20261104` for the sample; the manifest (image ids and SHA-256) is `artifacts_local/near_dup/p1/near_dup_2000.json`, its SHA-256 is recorded in the results JSON.
- Transforms (factor-isolated, Pillow, seeded, hashed; the decode applies EXIF orientation; non-JPEG-source factors are saved as PNG): `T-q60`, `T-q30` (JPEG quality), `T-half`, `T-quarter` (Lanczos downscale, PNG), `T-crop90`, `T-crop80` (centre crop keeping that share of each side, PNG), `T-bright` (brightness x1.15, PNG), `T-rot` (3 degrees, border cropped, PNG), compounds `C-social` (half then JPEG q75) and the four `make_variant` outputs of `scripts/bench/retrieval_eval_data.py` (JPEG q60, half size, 90 % crop, brightness x1.15, each also saved as JPEG q90), reported as four separate transforms `CB-q60`, `CB-half`, `CB-crop90`, `CB-bright`, for continuity with `dedupe_r1.json`.
- Pool for a half: its originals plus every transform output of those originals (about 11 to 14 items per original). A copy is recovered when it lands in the same group as its original.
- Split: 50/50 by original, three split seeds (`1`, `2`, `3`). The cut is chosen on the calibration half; the test half is read **once**, at the chosen cut and at the control cut 0.98. Calibration curves (all cuts) are published for the calibration half only.
- Copydays (INRIA; the full local set: 157 originals and the strong-edit copies, plus the JPEG and crop sets when the INRIA mirror serves them): never used to choose a cut; reported as recall of the original-to-copy pairs and the false-group rate at the cut chosen on the constructed set and at 0.98.
- Hard negatives: all distinct-original pairs of the pool above the lowest swept cut are counted. COCO and Open Images contain their own near-duplicates (claim C7 of the plan), so the false-group rate is reported twice: raw, and after a visual check of the largest (at most 20) distinct-original pairs above 0.98 and above the chosen cut (sheets written to `artifacts_local/near_dup/p1/sheets/`, viewed by the coding agent; this is an agent read, not a blind human or hosted-judge read, and is labelled that way). The registered bar is on the raw rate with the checked-true duplicates listed.
- Cost cap: a run that would pass its row's GPU budget stops at the budget; an arm stops early when its 95 % Wilson interval lies below the control or cannot reach the margin with the remaining sample.

### 1.6 Grid

Cosine 0.900 to 0.995 step 0.005 (20 cuts). Candidate edges: exact, all pairs with cosine >= 0.85 (blocked matmul, FAISS `IndexFlatIP` range search on CPU is the reference for a cross-check).

### 1.7 Metrics

Per transform: copy recall (copy grouped with its original) with a Wilson 95 % interval. Per pool: false-group rate (share of groups containing more than one distinct original), BCubed purity and completeness, group-size distribution and largest group, share of components split by the guard, edge counts. Spread over the three split seeds is reported next to each tier-1 number.

### 1.8 Bars (per space and grouping rule, on the test half at the chosen cut)

Carried from #416 and 09d section 6.5:

1. false-group rate <= 0.5 % (raw);
2. copy recall >= 0.90 on `T-q60` and on `T-half`;
3. copy recall >= 0.80 on `T-crop90`;
4. no transform's recall below the control's recall at cosine 0.98 on the same half.

Choice rule when several cuts pass: the highest cosine that passes; single linkage over complete or guarded at equal bars; between the two spaces the chosen space is the one the plan names (the images-index space, `pe_frame`, for `image.dedup_cosine`); `mobileclip_frame` yields the core-path cut. A win at tier 1 means: the arm passes every bar at a cut the control (single, 0.98) fails at, or passes at a higher cut than 0.98 with strictly higher recall; the default cut changes only after the coordinator's tier-2 confirmation. Stop rule from the plan: no cut meets every bar, keep 0.98 and publish the curve.

### 1.9 P0 (harness and parity)

- Builders and unit tests, red then green, in `tests/research_scripts/`.
- Tier 0: the whole harness on 50 originals on CPU (no GPU), before any GPU use.
- Encoder parity (the plan's gate: 200 images encoded by the venv and by the product, median cosine >= 0.999) needs product vectors, i.e. a running product stack. This lane may not start a compose stack or build images and no stack is running, so the product-vector comparison is **not run** and is recorded as such. Substitutes, labelled as substitutes: (a) the product preprocessing function itself is imported, not re-implemented; (b) the venv's fp16 and fp32 encodings of the same 200 images (median cosine reported, on GPU 0, within the 0.2 GPU h parity budget); (c) the already-committed product-engine measurement `docs/benchmarks/v060_fp16_pe_engine.json` (FP16 TensorRT engine against the FP32 plan, 200 images: mean cosine 0.99967, minimum 0.99762) is cited as the engine-versus-reference noise level. The stop rule "median below 0.999 means the venv vectors are not used" is read as: it triggers on a measured value; with no measurement the P1 conclusions are stated as research-space conclusions, and the coordinator decides about confirming them against product vectors in tier 2.

### 1.10 P2 (tiers)

- (a) `imohash` against SHA-256 on every file of every local set used here (COCO val2017, the Open Images images, Copydays, every constructed output): count of pairs with equal `imohash` and different SHA-256 (collisions), by file size; SHA-256 cost in ms per file and MB/s, on files read after a warm-up, 3 repetitions, median and range with the load average; the cost for a 5 MB high-resolution file is extrapolated from the measured MB/s and labelled as an extrapolation unless the Commons high-resolution files are present.
- (b) PDQ (`pdqhash`, 256-bit, Hamming 0 to 64), pHash and dHash (`ImageHash`, 64-bit) alone and as an extra edge over the embedding edges at the P1 chosen cut, on the P1 test halves. Stop rule of the plan: PDQ adds less than 2 percentage points of pooled copy recall at equal false-group rate over the P1 cut, or costs more than 5 % of the per-image ingest time at high resolution: no hash tier. The per-image ingest time is 1 / 35.8 s, the mid of the measured 35.0 to 36.6 img/s on set P (`docs/research/v070_measurement_log.md` E2), i.e. 27.9 ms; 5 % of it is 1.4 ms. PDQ cost is timed on a 512 px tile (the form ingest could feed it) and on the full decode of the largest local images.
- (c) SSCD arm: cut by the owner, not run.
- GPU: P2 needs no GPU except re-using the P1 vectors; its 0.2 GPU h is not planned to be spent.

### 1.11 Environment and etiquette

Venv `$SCRATCH/venvs/op-near-dup` (python 3.12, torch 2.15.0, outside the repo); GPU 0 only with `CUDA_VISIBLE_DEVICES=0` under `flock gpu0.lock`; `nice -n 19`, at most 8 CPU threads; host load recorded next to every row; a 1-minute load above 35 holds heavy runs.

### 1.12 Dataset terms as read at download

- COCO 2017: annotations CC BY 4.0, images under their Flickr licences (as stated at cocodataset.org); local copy only.
- Open Images V7: annotations CC BY 4.0; the local images are listed CC BY 2.0 in their attribution CSVs; local copy only.
- INRIA Copydays (`https://thoth.inrialpes.fr/~jegou/data.php.html`, read 2026-11-05): "INRIA is the copyright holder of all the images included in the dataset"; free download for evaluation with a citation to Jegou, Douze, Schmid (ECCV 2008). Local copy only, never committed or redistributed; only aggregates are published. The original and strong sets came from the mirror `dl.fbaipublicfiles.com/vissl/datasets/` because the INRIA host did not answer; the JPEG and crop sets were not served by that mirror.

---

## 2. Results

Measured 2026-11-05 (host clock 22:00 to 23:20), registration commit `4481b0998`, P1 code commit `a9f0647d7` (the P2 and report steps ran from later commits of the same branch `research/near-dup-proto`). Hardware: one RTX A6000 (GPU 0, driver 620.70.06, CUDA 13.5 runtime), 48 CPU threads shared with other sessions. Venv: python 3.12, torch 2.15.0, exact set in `scripts/research/near_dup/requirements.lock`. Host load average at the runs: 16 to 110 (peers); every run was `nice -n 19` with at most 8 threads; the timing rows quoted below ran at a 1-minute load of 22 to 29, and a first SHA-256 timing taken at load 74 was discarded and re-run. Raw outputs: `artifacts_local/near_dup/{p0,p1,p2}/` (the manifest SHA-256 is in `p1/near_dup_2000.json.sha256`); backing JSON: `docs/benchmarks/near_duplicate_detection/`.

### 2.1 nd:P0 harness and encoder parity

| Check | PE-Core-L14-336 (`pe_frame`) | MobileCLIP2-S2 (`mobileclip_frame`) |
|---|---|---|
| Venv vectors against the **product TensorRT plans** (`models/pe_image_encoder`, `models/mobileclip2_s2_image_encoder`), 200 COCO val2017 images, product preprocessing, plans run directly through the TensorRT Python API (`trt_vectors.py`), row cosine median / min | 0.99992 / 0.99955 | 0.99999 / 0.99975 |
| Venv fp16 autocast against venv fp32, same 200 images, median / min | 0.999998 / 0.99993 | 0.99999 / 0.99972 |
| Gate (plan: median >= 0.999) | passes | passes |

- Tier 0 (CPU, 8 originals and 40 copies, 48 items) ran the whole harness end to end before any GPU use; the research `single` partition equals the product `near_dup_groups` partition at cosine 0.98 and 0.95 (checked again on every P1 half: all true).
- Tests: 13 tests in `tests/research_scripts/test_near_dup_*.py`. The first run of the group tests failed twice, both my test arithmetic (complete linkage correctly keeps two pairs, not four singletons; a Wilson upper bound is 0.9999999999999999, not exactly 1.0); fixed in the test, not by relaxing the harness.
- **What this parity does and does not cover.** It is the product engine plus the product's CPU preprocessing function (`scripts/bench/pe_preprocess.py`, `src/utils/cpu_preprocess.py`), run without Triton. The live ingest path decodes on the GPU and resizes in the Python backend `gpu_image_prep`; that path was not run (no stack may be started in this lane), so a live-path parity is open. See finding 4.
- Sanity of the harness on 40 COCO images (not a result row): a PNG copy gives cosine 1.0000 in both spaces; re-saving as JPEG q95 gives a PE median of 0.981 and MobileCLIP 0.996; Gaussian noise of sigma 2/255 gives PE 0.988 and MobileCLIP 0.9998.

GPU time used (flock-held wall time): about 0.07 h (parity runs). CPU: about 0.5 CPU h (builders, tier 0, tests, venv install excluded).

### 2.2 nd:P1 copy-level cuts

Sample: 2,000 originals (1,000 COCO val2017, 1,000 Open Images), 13 transforms each = 26,000 copies, 28,000 items; three split seeds (1, 2, 3) share the same 2,000 originals, so their spread understates sampling variance and the Wilson intervals are the honest uncertainty. `CB-q60` writes the same bytes as `T-q60` (both JPEG q60), so the pooled recall counts that transform twice. Test-half numbers, mean over the three splits with [min-max]; each transform has 1,000 copies per half.

Chosen cut (highest cosine meeting every registered bar on the calibration half, every split): **PE single linkage 0.925; MobileCLIP single linkage 0.965** (MobileCLIP complete linkage 0.905). No cut meets the bars for PE with complete linkage. The guard arm (`G = 50`) is identical to single linkage in both spaces because no component reached 50 (largest group 28 in PE at 0.925, 14 in MobileCLIP): that arm was not exercised.

PE frame (the images-index space), single linkage, control cosine 0.98 against 0.925:

| Transform | Control 0.98 | 0.925 | 95 % Wilson (split 1) |
|---|---|---|---|
| T-q60 | 0.015 [0.014-0.017] | 0.921 [0.920-0.924] | 0.902-0.935 |
| T-q30 | 0.006 | 0.915 | 0.896-0.931 |
| T-half | 0.488 [0.472-0.507] | 0.998 | 0.993-0.999 |
| T-quarter | 0.043 | 0.931 | 0.915-0.946 |
| T-crop90 | 0.741 [0.734-0.746] | 0.997 | 0.991-0.999 |
| T-crop80 | 0.567 | 0.991 | 0.983-0.995 |
| T-bright | 0.988 | 1.000 | 0.996-1.000 |
| T-rot | 0.617 | 0.996 | 0.988-0.998 |
| C-social | 0.000 | 0.545 | 0.512-0.574 |
| CB-q60 / CB-half / CB-crop90 / CB-bright | 0.015 / 0.002 / 0.094 / 0.202 | 0.921 / 0.857 / 0.921 / 0.925 | |
| pooled copy recall | 0.291 [0.290-0.292] | 0.917 [0.915-0.919] | |
| false groups / groups | 0 / about 2,410 | 2 / about 1,110 (0.18 %, Wilson 0.05-0.66 %) | |
| largest group | 11 | 28 | |
| BCubed precision / recall | 0.998 / 0.886 | | |

MobileCLIP frame (the core-path space), single linkage, control 0.98 against 0.965 (core score `(1 + cos) / 2`: 0.99 against 0.9825):

| Transform | Control 0.98 | 0.965 | 95 % Wilson (split 1) |
|---|---|---|---|
| T-q60 | 0.814 [0.801-0.825] | 0.981 [0.978-0.983] | 0.972-0.989 |
| T-q30 | 0.778 | 0.976 | 0.963-0.983 |
| T-half | 0.677 [0.666-0.696] | 0.947 [0.942-0.951] | 0.936-0.963 |
| T-quarter | 0.198 | 0.673 | 0.636-0.695 |
| T-crop90 | 0.795 | 0.966 | 0.960-0.981 |
| T-crop80 | 0.578 | 0.868 | 0.858-0.899 |
| T-bright | 0.993 | 0.999 | 0.996-1.000 |
| T-rot | 0.808 | 0.967 | 0.961-0.981 |
| C-social | 0.584 | 0.932 | 0.917-0.948 |
| pooled copy recall | 0.723 [0.720-0.727] | 0.938 [0.936-0.940] | |
| false groups / groups | 0 / about 1,710 | 0 / about 1,110 (Wilson upper 0.34 %) | |
| largest group | 14 | 14 | |

Stability (cut chosen on COCO originals only / Open Images only, single linkage): PE 0.92 (two splits; none in one) / 0.93; MobileCLIP 0.96 to 0.965 / 0.98. The two sources differ by up to 0.015 (PE) and 0.02 (MobileCLIP): the cut does not transfer exactly between datasets (feeds J10).

Bars at the chosen cut on the test half: PE 0.925 passes bar 1 on the point estimate (0.18 %, but its Wilson upper bound 0.66 % is above 0.5 %), q60 0.92 and half 1.00 (>= 0.90), crop90 1.00 (>= 0.80), no transform below the control: PASS in all three splits. MobileCLIP 0.965 passes with room: q60 0.98, half 0.95, crop90 0.97, false-group rate 0.

Visual check (agent read, labelled as such): the two mixed groups of PE at 0.925 (test half, split 1) are two different photographs each of one scene: two frames of the same tennis match with different poses, and two frames of one room with a cat in different positions. They are same-scene siblings (burst level), not copies. MobileCLIP 0.965 and PE 0.98 produce no mixed group on that half. Because COCO and Open Images hold such siblings (claim C7), the raw false-group rate is an upper bound on the copy-level error and a lower bound on the burst-level merge risk: see the Copydays row.

Copydays (INRIA; local originals 157, strong-edit copies 229; never used to choose a cut): single linkage, recall of the strong-edit copies and the share of groups holding more than one original.

| Cut | PE recall (95 % Wilson) | PE mixed groups | MobileCLIP recall | MobileCLIP mixed groups |
|---|---|---|---|---|
| 0.90 | 0.166 (0.12-0.22) | 9 / 41 | 0.218 (0.17-0.28) | 8 / 47 |
| 0.925 | 0.096 (0.06-0.14) | 6 / 24 | 0.083 (0.05-0.13) | 5 / 22 |
| 0.965 | 0.026 (0.01-0.06) | 0 / 6 | 0.026 (0.01-0.06) | 0 / 5 |
| 0.98 | 0.013 (0.00-0.04) | 0 / 3 | 0.013 (0.00-0.04) | 0 / 3 |

Copydays strong edits (blur, print-and-scan, paint, strong colour) are not recovered at any cut that keeps groups pure; and at 0.925 a quarter of PE's groups on this set of holiday-photo series merge distinct photographs of the same trip. The chosen PE cut is therefore a **copy-and-recompression cut that sits on the burst boundary**.

Not run in P1: the crop level (PE crop: belongs to `nd:P4`), the DISC21 sample (after the tag), the Copydays JPEG and crop sets (the INRIA host did not answer and the mirror did not serve them), the three-seed repetition of independent samples (tier 2 is the coordinator's).

GPU time used: about 0.17 h (PE 422 s, MobileCLIP 126 s over 28,000 items, Copydays 55 s). CPU: about 1.3 CPU h (set build, sweeps, vectors' decode).

### 2.3 nd:P2 tiers

**(a) `imohash` against SHA-256**, every file of every local set (33,644 files: COCO val2017 5,000, Open Images 2,246, Copydays 386, the constructed outputs 26,000, Commons high-resolution 12; 31,626 distinct contents): **0 `imohash` collisions** (no pair with an equal `imohash` and a different SHA-256, at any file size). 2,018 files are byte copies of another file (about 2,000 by construction, `CB-q60` equals `T-q60`; the rest are duplicates inside the public sets). Stop rule P2a: zero collisions, so SHA-256 stays recommended on principle (C11: `imohash` samples 16 KiB blocks and its own README advises against file verification), not because a collision was seen.

**SHA-256 cost (RD-43)**, warm page cache, `hashlib` in a Python read loop, single thread, 3 repetitions over 2,000 files (COCO, Copydays, Commons), load 28.5: **319 MB/s median (range 288-319)**; per file: under 128 KiB 0.35 ms, 128 KiB to 1 MiB 0.61 ms, 1 to 4 MiB 3.4 ms, 4 MiB and over 14.3 ms (mean 6.2 MB). Extrapolation to a 5 MB high-resolution file: about 16 ms at this rate (labelled as extrapolation; the measured 6.2 MB files took 14.3 ms). Against the measured set-P ingest rate of about 36 images per second (28 ms per image, `v070_measurement_log.md` E2) that is a visible but bounded cost of the order of half the per-image time for a 5 MB file if hashed serially, so the lane should hash while the upload streams (the bytes pass through anyway) or in the worker. A thread's rate is machine-dependent; the first timing at load 74 gave 115 MB/s and was discarded.

**(b) Perceptual hashes** (PDQ 256-bit, pHash and dHash 64-bit; the 28,000-item pools of the three P1 test halves; embedding base: PE single linkage at 0.925). Hash alone, pooled copy recall with the number of groups that mix originals:

| Hash, Hamming <= t | Pooled recall (split 1) | Mixed groups / groups |
|---|---|---|
| PDQ t = 0 / 8 / 16 / 32 / 64 | 0.146 / 0.548 / 0.653 / 0.693 / 0.790 | 0 / 3,298 to 0 / 1,661 (none) |
| pHash t = 0 / 4 / 8 / 10 / 12 | 0.574 / 0.716 / 0.842 / 0.917 / 0.961 | 0 / 0 / 1 / 2 / 26 |
| dHash t = 0 / 4 / 8 / 10 / 12 | 0.502 / 0.724 / 0.862 / 0.929 / 0.970 | 0 / 1 / 4 / 13 / 47 |

Hash plus the embedding edge at 0.925 (PE base: pooled 0.9155, 2 mixed groups of 1,113): PDQ adds **+7.8 percentage points at t = 4 (0.993) and +8.3 at t = 64 (0.999)** with **no additional mixed group** (2 of about 1,000 at every t from 0 to 64), the same in all three splits (+8.3, +8.3, +8.0 at t = 64). The gain sits where PE is weak: `C-social` 0.55 to 1.00, `CB-half` 0.86 to 1.00. pHash and dHash as an extra edge add the same recall but begin to add mixed groups at t = 8 (pHash) and t = 4 (dHash), and collapse the set into one group by t = 20. Note the base is PE at 0.925; against the MobileCLIP 0.965 base (pooled 0.938) the headroom is smaller and was not measured.

**PDQ cost (the registered stop rule, per-image ingest 27.9 ms, 5 % = 1.4 ms), `pdqhash` 0.2.8, single thread, 5 repetitions, load 22**:

| Input | Decode | PDQ from the 512 px tile after a full decode | PDQ on a JPEG draft decode (decode included) | PDQ on the full array (decode included) | pHash / dHash after decode |
|---|---|---|---|---|---|
| COCO, 0.27 MP, 30 images | 3.5 ms | 12.8 ms | 12.8 ms | 11.4 ms | 2.2 / 1.6 ms |
| Commons, 15 MP median, 12 images | 191 ms | 223 ms | 113 ms | 1,112 ms | 86 / 70 ms |

PDQ costs 8 to 9 times the 1.4 ms allowance on a 640 px image, even before the decode, and 33 ms (tile) beyond a 191 ms decode at 15 MP. **Verdict P2b (RD-46): no hash tier.** The recall gain is real and free of new false groups in this set, but the registered cost rule fails by a wide margin; it would need a PDQ computed from the tile the pipeline already holds in GPU memory (a custom kernel, justified only after a re-registration), and the cheaper fix for the same recall gap is the embedding cut itself (finding 1: MobileCLIP at 0.965 reaches 0.938 without a hash). dHash alone at 1.6 ms is at the allowance but adds false groups.

P2c: SSCD arm cut by the owner (not run). GPU time used: 0. CPU: about 1.5 CPU h (hash of 28,000 files at 6 processes, timings).

## 3. Findings

1. **Today's PE cut of 0.98 recovers 29 % of constructed copies and 1.5 % of JPEG q60 re-encodes.** PE-Core embeddings move a lot under re-compression: median cosine to the original is 0.931 for q60, 0.912 for q30, 0.978 for half size, 0.985 for a 90 % crop, 0.997 for brightness (and 0.981 for a q95 re-save, 0.988 for sigma 2/255 noise, in the 40-image sanity run); MobileCLIP is much steadier (0.984, 0.970, 0.988, 0.985, 0.999). The control row is the product's own function on these vectors. The old baseline's "half size" and "crop" rows were also JPEG q90 re-encodes (C3), which is why `CB-half` and `CB-crop90` are so low (0.002 and 0.094): in PE a q90 re-save alone costs most of the recall.
2. **Registered tier-1 outcome: both spaces pass the bars at a lower cut than today's.** PE image level `dedup_cosine` 0.925 (pooled copy recall 0.29 to 0.92, 2 same-scene merges in 1,110 groups); core path (MobileCLIP) cosine 0.965 = score 0.9825 (0.72 to 0.94, no merge). Single linkage wins over complete and guarded at equal bars (the guard never triggered). Under the protocol (section 2.1 of the track) a tier-2 confirmation on a second seeded sample of the same size is required before any default changes: **none was run, so today's 0.98 stays unless the coordinator runs tier 2** (about 10 GPU minutes).
3. **The PE cut is a burst-boundary cut.** At 0.925 PE merges different photographs of the same scene (2 of about 1,110 groups on constructed data, 6 of 24 on Copydays) while 0.965 does not. A collapsing "dedup" at 0.925 would drop legitimate near-scene photos in a personal collection, and the burst level (`nd:P3`, California-ND, set P) was not measured. Recommended seed hypothesis if tier 2 confirms: core 0.965 (strong), PE 0.925 flagged as "copy and recompression", with the level split (`dedup` versus `leak` versus burst) kept as the plan has it; the Copydays and Open Images stability spread (0.01 to 0.02) argues for a per-project profile rather than one constant.
4. **Open, unexplained: the harness recovers far more at cosine 0.98 than the live baseline did.** With MobileCLIP at cosine 0.98 (score 0.99) the harness recovers 81 % of q60 copies, 68 % of half-size, 80 % of crops and 99 % of brightness; `dedupe_r1.json` (live ingest, 2026-10-29) grouped 24 %, 9 %, 21 % and 87 % with the original. The P0 parity (venv against the product plan on CPU-preprocessed inputs) is exact, so the gap is elsewhere: the live GPU-decode and resize path (`gpu_image_prep`), the embedding that route used, an approximate search, or the `(1 + cos) / 2` score mapping. The P1 numbers describe the research path; **the coordinator should have tier 2 run through the live ingest route before ND-A seeds any default**.
5. **PDQ is not worth its cost** (finding in 2.3); **SHA-256 is cheap enough and imohash showed no collision** (RD-43 stands on principle).
6. The cut does not transfer exactly between datasets (COCO 0.92 / 0.96, Open Images 0.93 / 0.98).

## 4. Recommended `near_dup_profile` seed defaults (for ND-A, subject to tier 2)

| Field | Today | P1 evidence (tier 1) | Recommendation |
|---|---|---|---|
| core path dedup cosine (MobileCLIP, score = (1 + cos) / 2) | 0.98 (score 0.99) | 0.965 (score 0.9825); pooled recall 0.938 [0.936-0.940] against 0.723; 0 mixed groups, Wilson upper 0.34 %; every split chose 0.965 | seed 0.965 only after a tier-2 pass on the live route; else keep 0.98 |
| image `dedup_cosine` (PE) | 0.98 | 0.925; pooled 0.917 [0.915-0.919] against 0.291; q60 0.921 (0.902-0.935); 0.18 % mixed groups (0.05-0.66 %), both same-scene; Copydays mixed groups 6 of 24 at this cut | seed 0.925 as "copy and recompression" only after tier 2 and a set-P burst check; else keep 0.98 |
| linkage | single | single wins; complete: PE no passing cut, MobileCLIP 0.905 passes at lower recall | single |
| `max_group_size` | 1000 | guard at 50 never triggered (largest group 28) | keep the plan default; no evidence either way |
| item (crop) `dedup_cosine`, `leak_cosine`, `k` | 0.98, 0.98, 64 | not run | keep 0.98, 0.98, 64 |

## 5. Open issues

- Tier 2 (second sample, through the live ingest route) is needed for any change; the live-versus-harness gap (finding 4) must be explained first.
- The crop level, the burst level, the leak cut and the DISC21 sample were not run (nd:P3..P7, after the tag).
- The Copydays JPEG and crop sets could not be downloaded (INRIA host unreachable); the sample is originals plus strong edits.
- The false-group visual check was an agent read of two sheets, not a blind human or hosted-judge read.
- `pdqhash` is the only PDQ implementation timed; a GPU-resident PDQ was not built (it would be custom code against the plan's rule).

## 6. Reproduce

```bash
# venv outside the repo (exact pins in scripts/research/near_dup/requirements.txt, resolved set in requirements.lock)
python3.12 -m venv $SCRATCH/venvs/op-near-dup
$SCRATCH/venvs/op-near-dup/bin/pip install torch==2.15.0 torchvision==0.29.2
$SCRATCH/venvs/op-near-dup/bin/pip install -r requirements-test.txt -r scripts/research/near_dup/requirements.txt
export PYTHONPATH=. HF_HUB_OFFLINE=1 FG_MOBILECLIP_CKPT=<MobileCLIP2-S2 checkpoint>
PY=$SCRATCH/venvs/op-near-dup/bin/python
# set: COCO val2017 + local Open Images images, seed 20261104
$PY scripts/research/near_dup/build_sets.py --coco-dir <val2017> --oi-dir <oi images> --manifest-dir scripts/datasets/manifests \
    --out-dir <copies dir> --manifest <manifest.json> --per-source 1000
$PY scripts/research/near_dup/sweep.py paths --manifest <manifest.json> --out paths.txt
# vectors, GPU 0 under the lock
CUDA_VISIBLE_DEVICES=0 flock $SCRATCH/gpu-locks/gpu0.lock $PY scripts/research/near_dup/encode.py --paths paths.txt --space pe_frame --out vec_pe_frame
$PY scripts/research/near_dup/sweep.py run --manifest <manifest.json> --vectors vec_pe_frame --space pe_frame --out p1_pe_frame.json \
    --registration-commit 4481b0998 --code-commit $(git rev-parse HEAD)
# parity against the product plan (venv with tensorrt-cu13==11.1.0.106 and torch)
$TRT_PY scripts/research/near_dup/trt_vectors.py --paths paths200.txt --space pe_frame --plan models/pe_image_encoder/1/model.plan --out product_pe.npy
$PY scripts/research/near_dup/parity.py compare --a venv_pe.npy --b product_pe.npy --out parity.json
# P2
$PY scripts/research/near_dup/tiers.py exact --root <name>=<dir> ... --out exact.json
$PY scripts/research/near_dup/tiers.py perceptual --manifest <manifest.json> --vectors vec_pe_frame --p1 p1_pe_frame.json --hash-cache hashes.npz --out perceptual.json
$PY scripts/research/near_dup/tiers.py cost --images <large images dir> --out cost.json
$PY scripts/research/near_dup/report.py --raw artifacts_local/near_dup --out docs/benchmarks/near_duplicate_detection
```

---

## 7. Tier 2 registration (written 2026-11-06, before any tier-2 score)

Requested by the coordinator after the tier-1 note: confirm the tier-1 cuts on a second seeded sample of the same size, through the live ingest route, and explain the harness-versus-live gap (finding 4).

- Sample: 2,000 originals (1,000 COCO val2017 + 1,000 Open Images, the same local sources), seed `20261106`, **disjoint by SHA-256 from every tier-1 original and copy** and from every pin; the same 13 transforms, so 28,000 items; manifest `artifacts_local/near_dup/t2/near_dup_2000_t2.json`.
- Stack: the compose files of the repository under project name `op-nd-t2` only, local images `openprocessor-local/*:main-5a155215`, Triton, API and OpenSearch only, GPU 0 only (`TRITON_GPU_ID=0`, `API_GPU_ID=0`), ports in a 146xx band, models copied to scratch (no write into the live checkout). Engines are the existing built plans; none is built. `docker compose -p op-nd-t2 down -v` at the end.
- Routes: MobileCLIP (core space) through `POST /ingest/batch` (the route of `dedupe_r1.json`), vector read back from the stored `global_embedding`, and the route's own `duplicate_group_id` read back; PE through the live GPU-decode model `gpu_image_prep` (`whole_embedding`, the vector the curation ingest stores as `pe_embedding`) called on the same Triton, L2-normalised by the script. Both on the same files, in family order.
- Budget: at most 15 GPU minutes with the lock held and 90 minutes of wall clock. Families are submitted in order so that a stop at the budget leaves complete families; the verdict is computed on the completed families only and the count is stated.
- Verdict rule: cuts fixed from tier 1, nothing re-chosen. PE single linkage 0.925 and core (MobileCLIP) single linkage 0.965 are each **confirmed** when, on the tier-2 sample, they meet the four registered bars of section 1.8 against the control cosine 0.98 on the same vectors (false-group-rate point estimate <= 0.5 %; recall >= 0.90 on `T-q60` and `T-half`; >= 0.80 on `T-crop90`; no transform below the control). A cut that meets the point estimates but whose false-group Wilson upper bound exceeds 0.5 % is "confirmed on the point estimate, interval open".
- Gap explanation: cosine of each live vector to the harness vector of the same file (median, minimum, per transform), then exact grouping on the live vectors at cosine 0.98 against the route's stored groups. Equal vectors with different groups point at the route (assignment, approximate search, refresh); different vectors point at decode, resize or the embedding.
- Public data only; no set P.

## 8. Tier 2 results (2026-11-06)

Run as registered in section 7, with these deviations, all forced and stated:

- **Sample size.** Only 1,493 originals could be drawn disjoint from tier 1 (1,000 COCO + 493 Open Images: the local Open Images pool had no more), 20,902 items; manifest SHA-256 in `artifacts_local/near_dup/t2/near_dup_2000_t2.json.sha256`.
- **Live ingest stopped at the time cap, not at the sample.** The core route took 352 s for 4,200 items (about 12 images per second with 2 API workers and detection on every image), so the verdict set is the first **298 complete families, 4,172 items** (families ingested in order; a stop at the budget leaves complete families). Intervals are wider than tier 1 because of it.
- **Stack.** Project `op-nd-t2`, local images `openprocessor-local/openprocessor{,-triton}:main-5a155215`, OpenSearch `opensearchproject/opensearch:3.4.0` (the only OpenSearch image present locally; 3.6.0 would have needed a pull), Triton + API (2 workers) + OpenSearch only, `TRITON_GPU_ID=API_GPU_ID=0`, ports 146xx, models copied to scratch, existing engines (none built). Up to healthy in 87 s. Torn down with `docker compose -p op-nd-t2 down -v --remove-orphans` (project and volumes gone; `docker compose ls` no longer lists it).
- **PE through the live GPU-decode model was not run.** My `live_ingest.py pe` passed a positionally named gRPC stream callback and the first response raised; I stopped the process at the budget instead of restarting the stack. The PE tier-2 vectors are therefore the **harness vectors** (the product's CPU preprocessing and plan, parity 0.9999 in P0) of the same 298 families. For PNG copies the live route would take that CPU path anyway (`gpu_image_prep` takes JPEG), but the JPEG items' live GPU-decode path remains unmeasured.
- **GPU time with the lock held:** 653 s (stack up to down) + 79 s (harness vectors of the 4,176 ingested files, both spaces) = **732 s, 12.2 minutes** of the 15. Wall clock about 1 h 15 m including the build of the sample.

### 8.1 Verdict per cut (single linkage, nothing re-chosen)

| Cut | Vectors | Pooled copy recall: cut vs control 0.98 | T-q60 (95 % Wilson) | T-half | T-crop90 | Mixed groups / groups (Wilson upper) | Bars | Verdict |
|---|---|---|---|---|---|---|---|---|
| Core, MobileCLIP 0.965 (score 0.9825) | **live**, stored `global_embedding` | 0.905 vs 0.563 | 0.953 (0.923-0.972) | 0.909 (0.871-0.937) | 0.953 (0.923-0.972) | 0 / 357 (1.06 %) | all four met | **confirmed on the point estimate; interval open** (298 families: the false-group upper bound is above 0.5 %) |
| PE 0.925 | harness (= product CPU path) | 0.906 vs 0.226 | **0.896 (0.856-0.926)** | 1.000 (0.987-1.000) | 1.000 (0.987-1.000) | 1 / 340 (0.29 %; 0.05-1.65 %) | bar 2 missed: T-q60 0.896 < 0.90 | **not confirmed** (misses the q60 bar by 0.4 points; the interval spans it; every other transform is far above the control) |

PE at 0.925 on this sample: `T-q30` 0.883, `C-social` 0.634, `CB-half` 0.812; control 0.98 recovers 0 of the q60 re-encodes. So the direction of tier 1 holds (0.98 recovers almost no recompressed copies in PE) but the exact cut 0.925 sits on the q60 bar and does not clear it twice. A cut of 0.92 would be the next grid value to register and test (tier-1 calibration put it at q60 0.95 with mixed groups 2 to 3 of about 1,060). Not re-chosen here.

Same families, MobileCLIP **harness** vectors: pooled 0.904 vs 0.564, q60 0.953, mixed groups 0 / 358: the live and harness verdicts agree.

### 8.2 The harness-versus-live gap (finding 4)

- **The vectors are the same.** Live stored `global_embedding` against the harness MobileCLIP vector of the same file, 4,176 files: cosine median 0.999989, minimum 0.99865, and every transform's median is 0.99998 or higher. So decode, resize and the embedding are not the cause for the core route (and the P0 plan parity already showed the harness equals the engine).
- **The gap is the route's grouping.** On the same live vectors, exact grouping at cosine 0.98 (score 0.99, the route's default) recovers the original for T-q60 61 %, T-half 38 %, T-crop90 76 %, T-bright 99 %. The route's own stored `duplicate_group_id` ties the copy to its original for only T-q60 3.3 % (10 of 299), T-half 9.1 %, T-crop90 9.4 %, T-bright 31 %, T-rot 18 %, and 0 % for T-quarter and `C-social`. `dedupe_r1.json` measured 24 %, 9 %, 21 % and 87 % on its sample, so this run is of the same order or lower: the route, not the vectors, loses most pairs. The assignment is an approximate k-nearest-neighbour search (`max_results` 10, matches are hits with score at least the threshold in reply order, `queries.py`) over a batch indexed with `refresh=False`, with each family contributing up to 13 near-identical items; this run cannot separate approximate search, refresh timing and the join rule from each other (that needs the stack with per-step probes). The expected consequence: the stored groups of the core route under-group relative to what the vectors support, and a regroup job over the stored vectors (the plan's design, 09d section 5) recovers the difference.
- Raw outputs: `artifacts_local/near_dup/t2/`; backing JSON: `docs/benchmarks/near_duplicate_detection/tier2_*.json`.

### 8.3 What this changes in section 4

- Core path seed 0.965: **tier 2 confirms on the point estimate** (live vectors, 298 families); the interval is open (upper bound 1.06 %) and the family count is below the registered size, so ND-A may seed it as a hypothesis in a revisioned profile, labelled "tier 2: point estimate only".
- PE `image.dedup_cosine` 0.925: **not confirmed**; keep 0.98 as the shipped seed, or register 0.92 and run it. The gap between 0.98 and a recompression-robust cut in PE is real in both samples.
- The live GPU-decode PE path and the full-size tier-2 sample remain open (restart the stack with the corrected callback: about 5 minutes of lock time for the JPEG items).

## 9. Run R4: the next near-copy cuts and the burst rule

Decision: no near-copy cut closes every bar on both samples and no burst rule reaches purity 0.95, so by the registered rules today's near-copy cut (0.98) stays and no burst tier is built; stacks are exact copy and near-copy only. The best near-copy cut is 0.9225 (misses one bar on the second sample by one group, section 9.4); the best burst rule is a 10 s chain with no vector cut (purity 0.933, section 9.5). Both shortfalls and what is not proven are in sections 9.4 to 9.6.

Status: registered 2026-11-20 before any score of this section was read. Code: `scripts/research/near_dup/` (`sweep.py` extended, `bursts.py` and `window_counts.py` new), tests in `tests/research_scripts/`. Raw outputs and the private vectors: `artifacts_local/research/R4/` (gitignored). Published sources: [SSCD](https://arxiv.org/abs/2202.10261) and the [Image Similarity Challenge 2021](https://arxiv.org/abs/2106.09672) (copy detection with one descriptor and a similarity cut).

### 9.1 Question

Which cut closes the last bar of the near-copy tier (section 8: PE 0.925 missed the `T-q60` bar by 0.4 points), and does a capture-time chain with a looser cut inside it find bursts?

### 9.2 Near-copy cuts (public data only)

- Space `pe_frame` (the images-index space). Cuts: 0.915, 0.9175, 0.92, 0.9225, 0.925 (single linkage, today's rule), against the control 0.98 on the same vectors.
- Data and cache: `nd_copies` (2,000 originals, 26,000 copies; seed 20261104; vectors already on disk from nd:P1, no new encoding) with the section 1.5 split (50/50 by original, split seeds 1, 2, 3; the cut is chosen on the calibration half, the test half is read once). Confirmation: `nd_copies_t2` (the second seeded sample; harness vectors on disk from section 8; the families complete in the vector set) with every cut fixed and nothing re-chosen, and `copydays` (388; recall and mixed groups only, never used to choose).
- Bars: the four of section 1.8, unchanged; a cut closes the last bar when it passes all four on `nd_copies` (every split) and on `nd_copies_t2`.
- Choice: the highest cut that passes both. No cut passes: today's cut stays and the best cut and its shortfall are recorded.

### 9.3 Burst rule (the personal library, machine-only)

Truth: the Apple burst id of the files (metadata, private map `privlib_bursts`, 645 groups, 622 of 3 or more); no one views a picture. Time: `DateTimeOriginal` of the raw tag table (whole seconds). Cameras: the pair Make and Model; a chain never crosses cameras. A photo with no capture time joins no chain (counted as unplaced). Items encoded (machine only): the photos of the burst groups plus every photo of the same camera that a chain of window 10 s joins to one of them; HEIC photos cannot be decoded by the pinned harness, so they take part in the time-only arm and are counted but have no vector in the vector arms (stated as a limit).

- Chain: sorted by capture time; a photo joins the chain when its gap to the previous photo is at most the window. Windows: 2, 5, 10 seconds.
- Burst group: inside a chain, photos joined by single linkage above a looser cut. Cuts: 0.80, 0.85, 0.88, 0.90, 0.92 in `pe_frame` and the same grid in `mobileclip_frame`; the arm "time only" (the whole chain is the group) is reported beside them.
- Metrics: a group's purity is the share of its photos of its most common burst id, photos with no burst id counting as wrong; completeness of a burst is the share of its photos in its largest group. Groups of 2 or more only. Reported with the group count, the mean, a 95 % percentile bootstrap interval (10,000 resamples over groups, seed 20261120), and the photo-weighted purity. Gaps: the share of burst photos within 2, 5 and 10 seconds of the photo before (in the camera's timeline and inside the burst), numbers only.
- Bar: mean group purity at least 0.95. The cut is chosen as the loosest cut (lowest cosine) of the grid whose purity bar holds, by highest mean completeness at equal purity; there is no held-out half because the choice is one of five grid values per window and the numbers of all are published.
- If the bar is missed for every window and cut: no burst tier (stacks are exact copy and near-copy only). The bar is never moved.
- The Apple picked photo is not in the files; no "best shot" measure is made.

### 9.4 Results: near-copy cuts (`pe_frame`, single linkage, public data)

Scored on 2026-11-20 with code commit `364f722fc`; control cosine 0.98 on the same vectors. The control recovers 0.29 of the copies pooled on `nd_copies` (T-q60 recall 0.014 to 0.017) and 0.226 on `nd_copies_t2` (T-q60 0.000, T-half 0.074).

`nd_copies` (28,000 items, 2,000 originals, 3 split seeds, calibration half). Every cut passes all four bars in every split (no transform below the control); the highest cut of the grid, 0.925, is chosen in all three splits:

| Cut | False groups (seeds 1, 2, 3) | Upper Wilson bound (max over seeds) | T-q60 (seeds 1, 2, 3) | T-half | T-crop90 | Pooled copy recall (seeds 1, 2, 3) | Largest group |
|---|---|---|---|---|---|---|---|
| 0.915 | 4, 4, 5 of about 1,035 | 1.13 % | 0.977, 0.981, 0.975 | 0.999 | 0.998 to 0.999 | 0.960, 0.963, 0.960 | 42 |
| 0.9175 | 3, 2, 3 | 0.84 % | 0.971, 0.970, 0.965 | 0.998 | 0.998 to 0.999 | 0.954, 0.953, 0.951 | 42 |
| 0.92 | 3, 2, 3 | 0.83 % | 0.955, 0.956, 0.951 | 0.998 | 0.997 to 0.998 | 0.943, 0.942, 0.940 | 41 |
| 0.9225 | 3, 2, 3 | 0.81 % | 0.939, 0.941, 0.935 | 0.998 | 0.996 to 0.997 | 0.931, 0.931, 0.928 | 41 |
| 0.925 | 3, 2, 3 | 0.80 % | 0.919, 0.919, 0.915 | 0.997 | 0.996 to 0.997 | 0.917, 0.917, 0.914 | 29 |

Test half at 0.925 (read once per seed): false-group rate 0.18 % (2 groups of about 1,110; Wilson upper bound 0.65 to 0.66 %), T-q60 0.920, 0.920, 0.924, T-half 0.998, T-crop90 0.997 or 0.998, pooled recall 0.915 to 0.919: all four bars pass in all three seeds. The upper bound exceeds 0.5 %, as in section 2.2.

`nd_copies_t2` (4,172 items, 298 families; every cut fixed, nothing re-chosen). No cut passes all four bars:

| Cut | False groups | False-group rate (Wilson 95 %) | T-q60 | T-half | T-crop90 | Pooled recall | Bar missed |
|---|---|---|---|---|---|---|---|
| 0.915 | 2 of 306 | 0.65 % (0.18 to 2.35 %) | 0.980 | 1.000 | 1.000 | 0.966 | bar 1 (point estimate) |
| 0.9175 | 2 of 309 | 0.65 % (up to 2.33 %) | 0.970 | 1.000 | 1.000 | 0.958 | bar 1 |
| 0.92 | 2 of 317 | 0.63 % (up to 2.27 %) | 0.953 | 1.000 | 1.000 | 0.945 | bar 1 |
| 0.9225 | 2 of 329 | 0.61 % (up to 2.19 %) | 0.919 | 1.000 | 1.000 | 0.924 | bar 1 |
| 0.925 | 1 of 340 | 0.29 % (0.05 to 1.65 %) | 0.896 | 1.000 | 1.000 | 0.906 | bar 2 (T-q60 below 0.90) |

No transform falls below the control at any cut. Every cut up to 0.9225 fails only on the false-group point estimate: two false groups where the bar of 0.5 % allows 1.5 of about 300 (one group is 0.3 points at this sample size, so the bar can only be met with at most one false group). At 0.925 the false groups drop to one but T-q60 is 0.896, the same 0.4-point miss as section 8 (it did not move with the grid). The two false groups of 0.915 to 0.9225 and the one of 0.925 were not examined (no picture viewed in this lane), so whether they are two different originals that really look alike (section 1.5 notes COCO and Open Images hold their own near-duplicates) is not known.

`copydays` (388 items; recall and mixed groups only, never used to choose): pooled recall 0.135, 0.122, 0.109, 0.100, 0.096 at 0.915, 0.9175, 0.92, 0.9225, 0.925 (control not rerun); mixed groups 9 of 35, 9 of 32, 7 of 27, 6 of 24, 6 of 24. Its bar-free numbers show the grid does not recover strong Copydays edits (most of the 229 strong copies are not grouped), and its mixed groups (about a quarter) are far above 0.5 %. Copydays has 388 images, so it is read as a warning, not a bar.

Outcome of the registered choice rule: no cut passes both samples, so today's 0.98 stays. Best cut and shortfall for the record: 0.9225 (T-q60 0.939 on `nd_copies`, 0.919 on `nd_copies_t2`; the one missed bar is 2 false groups of 329 on `nd_copies_t2`, 0.61 % against 0.5 %). The curve is published above; none of the alternatives was re-chosen after reading the second sample.

### 9.5 Results: bursts (the personal library, machine-only; numbers only)

Truth: 645 burst-id groups, 7,178 photos (622 groups of 3 or more); no photo lacks a capture time (0 unplaced). Items scored: 7,730 (the burst photos plus 552 same-camera photos a 10 s chain joins to them); 55 items (HEIC) cannot be decoded by the pinned harness: they take part in the time-only arm and are singletons in the vector arms. Vectors: `pe_frame` (1,024 values, 7,675 photos) and `mobileclip_frame` (512 values, 7,675 photos), encoded on GPU 2 by the machine pipeline only.

Time gaps (CPU, whole seconds): the share of the 7,178 burst photos within 2, 5, 10 s of the photo before it in the same camera's timeline is 6,563 (91.4 %), 6,582 (91.7 %), 6,615 (92.2 %); inside the burst, 6,533 of 6,533 photos that have a previous burst photo are within 2 s (every in-burst gap is at most 2 s; 645 photos are first in their burst). Chains of window 2, 5, 10 s that hold a burst: 633, 622, 600; of these, chains that also hold photos of no burst: 39, 53, 71; the largest chain holding a burst is 207 photos at every window.

Mean group purity (groups of 2 or more; 95 % bootstrap interval; bar 0.95), `pe_frame` and `mobileclip_frame` by the looser cut inside the chain:

| Window | Arm | Groups pe / mc | Purity pe | Purity mc | Photo-weighted purity pe / mc | Completeness pe / mc |
|---|---|---|---|---|---|---|
| 2 s | time only | 711 | 0.869 (0.844 to 0.892) | same | 0.914 | 1.000 |
| 2 s | cut 0.80 | 715 / 724 | 0.881 | 0.881 | 0.920 / 0.920 | 0.992 / 0.987 |
| 2 s | cut 0.85 | 721 / 727 | 0.881 | 0.883 | 0.927 / 0.927 | 0.987 / 0.984 |
| 2 s | cut 0.88 | 725 / 724 | 0.881 | 0.883 | 0.926 / 0.927 | 0.985 / 0.980 |
| 2 s | cut 0.90 | 730 / 723 | 0.878 | 0.885 | 0.927 / 0.927 | 0.983 / 0.978 |
| 2 s | cut 0.92 | 729 / 729 | 0.880 | 0.879 | 0.928 / 0.927 | 0.980 / 0.975 |
| 5 s | time only | 655 | 0.912 (0.892 to 0.931) | same | 0.899 | 1.000 |
| 5 s | cut 0.80 | 664 / 672 | 0.922 | 0.923 | 0.907 / 0.907 | 0.992 / 0.987 |
| 5 s | cut 0.85 | 670 / 677 | 0.922 | 0.923 | 0.913 / 0.914 | 0.987 / 0.984 |
| 5 s | cut 0.88 | 675 / 673 | 0.921 | 0.924 | 0.914 / 0.914 | 0.985 / 0.980 |
| 5 s | cut 0.90 | 677 / 675 | 0.921 | 0.923 | 0.915 / 0.914 | 0.983 / 0.978 |
| 5 s | cut 0.92 | 678 / 681 | 0.921 | 0.917 | 0.915 / 0.915 | 0.980 / 0.975 |
| 10 s | time only | 600 | 0.933 (0.918 to 0.947) | same | 0.870 | 1.000 |
| 10 s | cut 0.80 | 619 / 626 | 0.932 | 0.934 (0.919 to 0.948) | 0.880 / 0.879 | 0.992 / 0.987 |
| 10 s | cut 0.85 | 628 / 635 | 0.929 | 0.931 | 0.887 / 0.887 | 0.987 / 0.984 |
| 10 s | cut 0.88 | 633 / 633 | 0.929 | 0.930 | 0.888 / 0.888 | 0.985 / 0.980 |
| 10 s | cut 0.90 | 636 / 637 | 0.928 | 0.926 | 0.888 / 0.888 | 0.983 / 0.978 |
| 10 s | cut 0.92 | 642 / 646 | 0.920 | 0.919 | 0.889 / 0.891 | 0.980 / 0.975 |

Result against the bar: purity 0.95 is missed in every window, cut and space. The best value is 0.934 (10 s, `mobileclip_frame`, cut 0.80, interval 0.919 to 0.948); no interval reaches 0.95 (the highest upper end is 0.948). The vector cut changes mean purity by at most 0.013 within a window and at 10 s a tighter cut lowers purity (0.932 to 0.920 in `pe_frame`); a tighter cut mainly lowers completeness (0.992 to 0.980 in `pe_frame`, 0.987 to 0.975 in `mobileclip_frame`): complete bursts fall from 625 to 601 and from 618 to 593 of 645. A wider window raises mean purity (0.869, 0.912, 0.933 time only) because fewer in-burst groups are split off as pairs, but lowers photo-weighted purity (0.914, 0.899, 0.870) because more non-burst photos join large chains. The two spaces are within 0.01 of each other at every point.

### 9.6 Findings and what is not proven

1. Near-copy: lowering the cut from 0.98 to 0.92 to 0.925 raises pooled copy recall from 0.29 to 0.91 to 0.96 on `nd_copies` and from 0.226 to 0.906 to 0.966 on `nd_copies_t2`, with no transform below the control. The registered bar is missed by one false group at 0.915 to 0.9225 and by 0.4 points of T-q60 at 0.925 on the second sample, so the rule keeps 0.98. This is a statement about the registered rule, not about the cut: the false groups are not examined, and the second sample has about 300 groups, where one false group is 0.3 points.
2. The false-group count does not fall with the cut from 0.915 to 0.9225 (two groups at every cut of the second sample, three on the calibration halves): this is consistent with a few fixed pairs (possibly real near-duplicate originals of the public sets, section 1.5) rather than a drift with the cut. Not verified: the pairs were not identified and no picture was viewed.
3. Bursts: the capture-time chain alone already finds the bursts (completeness 1.000, 645 of 645 complete) but its groups also hold photos of no Apple burst id (purity 0.869 at 2 s to 0.933 at 10 s). A visual cut inside the chain does not remove them: the same purity within 0.013 and a lower completeness. A photo with no burst id is counted wrong by the card, but a photo shot within seconds of a burst on the same camera may itself be a burst the camera did not tag: so the purity here is a lower bound for "a group of one visual burst" and an upper bound on the share of tagged-only truth. Whether the mixed groups are real mixed scenes was not looked at (no picture viewed), so the bar is not met and also not shown to be unreachable.
4. Not measured: which shot of a burst is best (the Apple picked mark is not in the files); HEIC photos in the vector arms (55 of 7,730 are singletons there); groups made by a rule other than single linkage inside the chain; bursts of other cameras or of other photographers' libraries (one library, one owner); video frames.

### 9.7 Hand-off to lane L-B3, licences and reproduction

- L-B3 builds stacks by exact copy (content hash) and near-copy only with today's 0.98 near-copy cut (`src/domain/near_dup.py`) as the registered rule leaves it; the best cut and its shortfall (0.9225; 0.61 % false groups against 0.5 %, 2 groups of 329) are recorded above for the owner to weigh against the 0.98 control's recall of 0.226 to 0.29. No burst tier and no burst window are handed over (purity 0.95 not reached at 2, 5 or 10 s, either space).
- Licences: no new data or model is added by this run: `nd_copies`, `nd_copies_t2` and `copydays` are the registered sets of section 1.12; PE and MobileCLIP are the product models. The personal-library photos were read by the machine pipeline only; the vectors, paths and burst map stay private under `artifacts_local/research/R4/` and the committed text holds counts and scores only.
- Reproduce: `scripts/research/near_dup/sweep.py` (cuts), `window_counts.py` (time gaps), `bursts.py` (chains and scoring; run as a module so the repo is on the path, since `python -I` cannot import `scripts`), at code commit `364f722fc`.

## 10. Run RW-4: PE cuts 0.98 to 0.92 on a fresh sample (2026-11-27)

Question: on PE, the shipped image cut 0.98 stacks almost no JPEG re-save with its original (0 of 300 `T-q60` in the G4 stacks gate). Sections 8 and 9 named a lower cut (0.92) as the next step but could not confirm it on the sample that chose it. This run measures 0.98, 0.95, 0.93 and 0.92 on families drawn after those sections were read, so none of them informs a cut.

Registered before any score was read (in the lane brief): cuts 0.98, 0.95, 0.93, 0.92 (0.925 and 0.9225 were added to the curve for context and are not choices); a cut passes when `T-q60` recall is at least 0.90 (the section 1.8 bar; the Wilson half-width margin of the stacks tool is shown beside it) and the number of mixed stacks is 0; if no cut passes, the shipped cut stays.

### 10.1 Setup

| Field | Value |
|---|---|
| Sample | 400 originals from COCO val2017, seed `20261127`, disjoint by SHA-256 from every original and copy of tier 1 and tier 2 and from every pin (0 overlaps checked); the same 13 `build_sets.py` transforms (5,200 copies, 5,600 items). Open Images is not used: its local pool was exhausted by tiers 1 and 2 |
| Vectors | `pe_frame` through the harness (`encode.py`, product preprocessing, CPU fp32, torch 2.15.0+cpu, timm 1.0.31, PE-Core-L14-336 from the local Hugging Face cache). Not the live GPU-decode path: the lane may not run GPU or the stack. Harness against live product vectors on the G4 library: median cosine 0.9994 |
| Rule | single linkage, the product's grouping (`sweep.py confirm`), control 0.98 on the same vectors |
| Host | 48 threads (E5-2680 v3), load 35 to 55 from peers during the encode; about 11 minutes per 700 images |
| Raw outputs | `artifacts_local/near_dup/fresh_rw4/` (manifest, copies, vectors); backing JSON `docs/benchmarks/near_duplicate_detection/rw4_fresh_pe.json` |

### 10.2 Results (400 families, 5,600 items; `T-q60` n = 400; `CB-q60` writes the same bytes as `T-q60`)

| Cut | `T-q60` recall (Wilson 95 %) | `T-q30` | `C-social` | `CB-half` | `T-half` | `T-crop90` | Pooled | Mixed stacks / stacks (Wilson upper) | Four bars of section 1.8 |
|---|---|---|---|---|---|---|---|---|---|
| 0.98 (control) | 0.000 (0.000-0.010) | 0.000 | 0.000 | 0.000 | 0.092 | 0.650 | 0.221 | 0 / 980 (0.39 %) | n/a |
| 0.95 | 0.223 (0.184-0.266) | 0.210 | 0.035 | 0.095 | 0.930 | 0.983 | 0.513 | 0 / 814 (0.47 %) | fail (`T-q60`) |
| 0.93 | 0.820 (0.779-0.855) | 0.815 | 0.502 | 0.695 | 0.998 | 0.990 | 0.852 | 0 / 512 (0.74 %) | fail (`T-q60`) |
| 0.925 | 0.877 (0.842-0.906) | 0.873 | 0.620 | 0.790 | 0.998 | 0.990 | 0.893 | 0 / 479 (0.80 %) | fail on the point estimate (0.877 < 0.90); passes with the Wilson margin |
| 0.9225 | 0.895 (0.861-0.921) | 0.890 | 0.655 | 0.818 | 0.998 | 0.995 | 0.907 | 0 / 464 (0.82 %) | fail on the point estimate (0.895); passes with the margin |
| **0.92** | **0.930 (0.901-0.951)** | 0.922 | 0.698 | 0.855 | 0.998 | 0.995 | 0.928 | **0 / 446 (0.85 %)** | **pass** |

No transform falls below the control at any cut. The largest stack is 7 at 0.98 and 14 at every cut from 0.95 to 0.92.

### 10.3 Findings

1. **The G4 result reproduces on fresh data.** At 0.98 PE stacks 0 of 400 `T-q60` copies and 0 of 400 `T-q30`, `C-social` and `CB-q60` copies, as on the 300 families of tier 2 (0 of 300).
2. **0.92 meets both bars on this sample**: `T-q60` 0.930 with a lower Wilson bound of 0.901, and 0 mixed stacks of 446. It is the highest grid cut whose point estimate clears 0.90; 0.9225 and 0.925 clear it only with the margin. Recall falls steeply between 0.92 and 0.95 (0.930 to 0.223), so the cut sits on the steep part of the curve: a 0.005 move changes `T-q60` by 0.03 to 0.05.
3. **What is not shown.** The false-group count is 0, but its Wilson upper bound is 0.85 % (the bar is 0.5 % on a point estimate, which a sample this size cannot close). The earlier samples at 0.92 held 2 of 317 mixed stacks (tier 2, section 9.4) and 3 of about 1,035 (`nd_copies`); the two examined in section 2.2 were same-scene siblings. Copydays (holiday-photo series) holds 7 of 27 mixed groups at 0.92. A cut at 0.92 is a copy-and-recompression cut on the burst boundary: it can stack two frames of one scene. The burst level on a real library (set P) was not measured here. `C-social` (half size, then JPEG q75) stays at 0.70 and `CB-half` at 0.86: a re-save that also shrinks the photo is still often missed.
4. **The harness is not the live path.** The vectors are the harness's CPU fp32 PE vectors, not the live GPU-decode ones; the product-against-harness cosine is 0.9994 median with a minimum of 0.958 on the G4 library, so a few live vectors differ more. The live check is the G4 stacks row on a library seeded at 0.92 (`scripts/bench/library_eval_stacks.py`, PE arm).
5. **Decision.** The PE seed of the image-level cut moves from 0.98 to 0.92 (dedup and leak, both, since leak may not exceed dedup), for new projects whose frame encoder is PE. An encoder the research did not measure (MobileCLIP) keeps 0.98: this run says nothing about it. Existing projects keep their active profile revision.

### 10.4 Reproduce

```bash
PY=.venv/bin/python   # torch 2.15.0+cpu; timm 1.0.31 on PYTHONPATH (pip install --no-deps --target <dir> timm==1.0.31)
export PYTHONPATH=.:<timm dir> HF_HUB_OFFLINE=1 OMP_NUM_THREADS=24
# seed 20261127; the manifest dir holds scripts/datasets/manifests/*.json plus the tier-1 and tier-2 manifests (their hashes are excluded)
$PY scripts/research/near_dup/build_sets.py --coco-dir <val2017> --oi-dir <empty dir> --manifest-dir <manifests> \
    --out-dir <copies> --manifest fresh.json --per-source 400 --seed 20261127 --workers 8
$PY -m scripts.research.near_dup.sweep paths --manifest fresh.json --out paths.txt
$PY -m scripts.research.near_dup.encode --paths paths.txt --space pe_frame --out fresh_pe_frame --device cpu --batch 8 --threads 6
$PY -m scripts.research.near_dup.sweep confirm --manifest fresh.json --vectors fresh_pe_frame \
    --cuts 0.98 0.95 0.93 0.925 0.9225 0.92 --out rw4_fresh_pe.json
```

## 11. Run MC-4: the MobileCLIP cut on three samples through the product route (2026-11-27)

Trigger: the ch6 gate's G4 stacks row on a live MobileCLIP install failed. `T-q60` recall was 186 of 300 (0.62; Wilson 0.564 to 0.673) against the registered bar 0.81 minus the margin, with 0 mixed stacks of 648. This run asks whether the model or the bar is wrong, and where the MobileCLIP cut should sit.

### 11.1 Model identity

`mobileclip_frame` of every table above is MobileCLIP2-S2 at 256 px (section 1.3), the same model the product ships as `mobileclip2_s2` (catalog version 2, engine `mobileclip2_s2_image_encoder`). Its parity with the product plan is 0.99999 median (section 2.1) and the live stored vectors equal the harness vectors at 0.999989 median (section 8.2). The model did not change. The bar did not transfer for another reason: **0.81 is the control (cut 0.98) on one sample** (tier 1, `T-q60` 0.814, pooled 0.723). The same control on tier 2 recalls 0.61 (pooled 0.563) and on the fresh sample 0.618 (pooled 0.561). The gate's 186 of 300 is that control on the same 300 families, not a regression.

### 11.2 Method

Vectors come from the running product: `POST /embed/batch` (`use_cache=false`, 16 files per request, read-only) on a minimal stack serving `mobileclip2_s2`, L2-normalised; grouping is the harness single linkage (`scripts/research/near_dup/sweep.py`, `Pool.evaluate`), equal to the product partition (section 2.1). Samples: the first 300 families of tier 2 (4,200 files, the G4 sample), the fresh RW-4 sample of section 10 (400 families, 5,600 files, seed 20261127) and Copydays (157 originals, 229 strong-edit copies). At 0.98 the harness on tier 2 gives `T-q60` 183 of 300 (0.610), three fewer than the gate's 186: the gate's stored vectors come from the live decode path, which differs slightly from the route used here.

### 11.3 Results (single linkage; `T-q60` n = 300 and 400; 95 % Wilson)

Tier 2, 300 families:

| Cut | T-q60 | T-half | T-crop90 | Pooled copy recall | Mixed stacks / groups |
|---|---|---|---|---|---|
| 0.98 | 183/300 0.610 (0.554-0.663) | 0.363 | 0.770 | 0.563 | 0 / 667 |
| 0.975 | 232/300 0.773 (0.723-0.817) | 0.617 | 0.860 | 0.707 | 0 / 552 |
| 0.97 | 261/300 0.870 (0.827-0.903) | 0.810 | 0.923 | 0.828 | 0 / 435 |
| **0.965** | **287/300 0.957 (0.927-0.975)** | 0.907 | 0.960 | 0.908 | **0 / 357** |
| 0.96 | 296/300 0.987 (0.966-0.995) | 0.953 | 0.980 | 0.946 | 0 / 323 |
| 0.955 | 299/300 0.997 (0.981-0.999) | 0.977 | 0.990 | 0.967 | 0 / 311 |
| 0.95 | 300/300 1.000 (0.987-1.000) | 0.987 | 0.993 | 0.979 | 0 / 306 |

Fresh RW-4 sample, 400 families:

| Cut | T-q60 | T-half | T-crop90 | Pooled copy recall | Mixed stacks / groups |
|---|---|---|---|---|---|
| 0.98 | 247/400 0.618 (0.569-0.664) | 0.388 | 0.708 | 0.561 | 0 / 885 |
| 0.975 | 313/400 0.782 (0.739-0.820) | 0.608 | 0.823 | 0.696 | 0 / 743 |
| 0.97 | 364/400 0.910 (0.878-0.934) | 0.792 | 0.905 | 0.819 | 0 / 581 |
| **0.965** | **386/400 0.965 (0.942-0.979)** | 0.887 | 0.950 | 0.896 | **0 / 486** |
| 0.96 | 389/400 0.973 (0.951-0.985) | 0.950 | 0.973 | 0.937 | 0 / 447 |
| 0.955 | 394/400 0.985 (0.968-0.993) | 0.980 | 0.978 | 0.962 | 0 / 424 |
| 0.95 | 398/400 0.995 (0.982-0.999) | 0.995 | 0.988 | 0.978 | 0 / 410 |

Copydays (strong edits, recall of the 229 copies; the set holds series of one trip, the burst-boundary probe):

| Cut | Recall (95 % Wilson) | Mixed stacks / groups |
|---|---|---|
| 0.98 | 3/229 0.013 (0.004-0.038) | 0 / 3 |
| 0.975 | 4/229 0.017 (0.007-0.044) | 0 / 4 |
| 0.97 | 6/229 0.026 (0.012-0.056) | 0 / 5 |
| 0.965 | 6/229 0.026 (0.012-0.056) | 0 / 5 |
| 0.96 | 7/229 0.031 (0.015-0.062) | 0 / 6 |
| 0.955 | 8/229 0.035 (0.018-0.067) | 0 / 7 |
| 0.95 | 10/229 0.044 (0.024-0.079) | 0 / 9 |

### 11.4 Findings

1. **The cut is the problem, not the model.** At 0.98 MobileCLIP stacks 0.61 to 0.62 of JPEG q60 re-saves on both fresh samples, and 0.36 to 0.39 of half-size copies.
2. **0.965 passes both gate bars on all three samples**: `T-q60` 0.957 and 0.965 (lower Wilson bounds 0.927 and 0.942, above the 0.90 bar) and 0 mixed stacks in 357, 486 and 5 groups. 0.97 clears 0.90 on the fresh sample only (tier 2: 0.870, passing just with the margin). 0.96 and below also pass; 0.965 is the highest cut that passes the `T-q60` bar with its whole interval on every sample, and it is the cut tier 1 chose (section 2.2) and tier 2 confirmed (section 8.1). It meets the other registered recall bars too except `T-half` on the fresh sample (0.887 against 0.90, interval 0.86 to 0.91); 0.96 meets every registered bar on every sample (`T-half` 0.953 and 0.950) if the owner prefers it.
3. **Zero mixed stacks held at every cut down to 0.95 on all three samples**, including Copydays: unlike PE at 0.92 (section 10.3), MobileCLIP does not merge same-scene siblings in these sets in this range. The burst level of a real library was not measured here (section 9); the headroom between 0.965 and the first mixed stack is at least 0.015 on these samples.
4. **Gate bar for MobileCLIP2-S2.** The 0.81 bar is withdrawn: it was one sample's control. The bar is the section 1.8 bar, `T-q60` recall at least 0.90 minus the Wilson margin, with 0 mixed stacks, judged at a run cut of 0.965 or lower; a run at 0.98 (an existing project that keeps its profile revision) reports INFO. Seed: a project whose frame encoder is `mobileclip2_s2` gets 0.965 for dedup and leak; PE keeps 0.98 (section 10.3 on its mixed stacks and the hash tier planned for chapter 7); existing projects keep their active revision.

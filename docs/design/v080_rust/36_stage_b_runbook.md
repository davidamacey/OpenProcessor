# Plan 36: the stage B runbook (the heavy wave as one ordered list)

> **Status:** runbook, written 26 Dec 2026 on the branch `int/engine-speed` at `fa2c0d18cf`. Nothing in it has
> been run. It was corrected on 26 Dec after an independent review (dry runs of its commands, no card). It gathers the stage B work of [plan 33](33_engine_speed_plan.md) section 6,
> [plan 34](34_engine_families_and_kernels_plan.md) (measurements M1 to M9, steps E0a to E17) and
> [plan 35](35_shared_engine_service_plan.md) section L into one list. A fresh agent runs it from top to bottom
> on the day the host is free. Where this file and an older text disagree, this file is right; section 9 lists
> each such place and what was corrected.

**The user's job.** A detector finds the objects in each photo. The user labels them in his own classes, cluster
by cluster, then trains a model. The engine decodes each photo once on the card and runs every model from that
frame. **What counts in this wave is wall time from a media file going in to its rows being in the database**,
with the same answers. A faster row that answers differently is not a result.

**What the wave is for.** Everything merged since 24 Dec was compiled and tested on the host only. No line of it
has run on a card and no speed is measured. The wave proves the code on a card, measures it on a quiet host, and
produces the rows that every open decision is waiting for (section 8).

## 1. Standing rules

| Rule | What it means here |
|---|---|
| **No paired figure in a tracked file** | No figure that pairs TensorRT with our own kernels goes into any tracked file until the owner approves it (licence record BL-1: plan 34 section A, plan 35 section J, plan 05 section 5.6). Tracked files hold our own times and the words "ahead", "behind" or "within spread" |
| **Private results** | Rows that may not be tracked go to the git-ignored folder `artifacts_local/engine_speed/private_rows/`. The runbook calls it `$PRIV` |
| **No disassembly of vendor binaries** | We read our own PTX, our own traces and the vendor's documents. Nothing of a vendor library is disassembled or decompiled |
| **Model cache frozen** | No file under `export/` and no engine-build setting changes between release rounds. This wave changes none. Export changes go in one cold batch (section 2.4), at a time the owner picks |
| **An install's engines are never changed** | Other engines are built into a private copy of the model folders and mounted with `--overlay` (kit README, "Rules") |
| **Red stops the wave** | A red step goes back to one lane. The wave does not go on past it, except where a step says it may |
| **Timing never decides a test** | A device test judges order, counts and bytes. A speed claim comes from legs in the order A B B A |
| **No row on changing code** | A benchmark row is run only on a committed tree, and names its commit |
| **Public data only** | Photos and clips are public sets. A private list may be added with `--extra-list` and never enters the repository |
| **Nothing is published** | No result, log or figure goes to a public issue, pull request or forum |

## 1a. Before the wave: tools to write or fix

None of these needs a card. Each has an owner lane. A step that depends on one names it. Nobody should find a
missing tool on the day. "Planned" names are proposals; the lane may choose another and corrects this table.

| # | Tool | What is missing or wrong | Owner lane, size | Needed by |
|---|---|---|---|---|
| T1 | `scripts/bench/nsys_photo.py` | **Done 28 Dec.** `build()` starts the engine with `--pipeline gpu`, tested on the built command line, and `--gpu-index` has no default | `kit-bench`, done | S7.1, S7.2 |
| T2 | `scripts/bench/engine_speed/trace_split.py` | `pair_replays` splits only calls our executor replays. The TensorRT split needs the records of a real export, so it is written inside S7.1 | `fam-trace` follow-up, S, Python | S7.1, S7.2 |
| T3 | `photo_rows.sh`, `settings_ab.sh` | **Done 28 Dec.** `--row LIST:PLAN:N` (repeatable; only those rows run) and `--dry-run` in both. Both, and `video_rows.sh`, now exit 1 and name the rows that failed | `kit-bench`, done | S6.2, S6.4, S6.5, S6.7, S7.3, S7.5, S7.9, S9.2 |
| T4 | `scripts/validation/detector_cut_unchanged.py`, outside `export/` | **Written.** Cuts each shipped detector with `sources.yolo.prepare` into a scratch folder and compares the SHA-256 with `onnx_sha256` of the installed `engine.json`. It is not under `export/`, which would change the cache key | lane `kit-validate`, Python | S4.4 |
| T5 | `engine/crates/frame_engine/tests/trt_reload_device.rs` | **Written, not compiled.** The second case of card J3: a dropped `PinnedBuf` beside a capture. Not in `gpu_nn`, which may not depend on `gpu_frame` (`scripts/codegen/check_layering.py`) | `fam-followup`, Rust, step S1.4 | S5.1 |
| T6 | `engine/crates/gpu_nn/benches/`, target `argmax_speed` | **Written, not compiled.** Times the narrow arg-max against the block-per-row entry at 80 and 256 classes | `fam-k-norm`, Rust, step S2.2 | S7.7 |
| T7 | `engine/crates/frame_engine/tests/permodel_timing_device.rs` | **Written, not compiled.** `OP_PERMODEL_BATCHES` (a comma list) and `OP_PERMODEL_EXECUTORS` (`both` or `rust`) choose what is timed; a batch above the model's limit is left out with a `NOTE` line; `yolo26_detector_both_executors` is new | `fam-followup`, Rust, step S1.5 | S7.8, S7.9 |
| T8 | `scripts/bench/pose_precision_compare.py` | **Written.** `capture` saves one arm's key points from a running engine; `compare` scores two arms with pycocotools' key-point `COCOeval` and holds FP16 to 0.99 of FP32 | lane `kit-validate`, Python | S7.3 |
| T9 | `scripts/test/build_test_engines.sh` | **Written.** `--fp32-yolo MODEL` (repeatable) adds a third request at `OP_FRAME_ENGINE_YOLO_PRECISION=fp32` and keeps the named models' lines; `--print-needed` shows them without a build | lane `kit-validate`, shell | S4.5, S7.3 |
| T10 | the prepared-input reading list | **Written:** the table in S5.4. Most families have no host-against-card test of the prepared input. Each such test is Rust and is not written | lane `kit-validate`; the tests: a Rust lane, compiled in block 1 | S5.4 |
| T11 | `scripts/bench/engine_speed/tasks_row.sh` (with `tasks_row.py`) | **Done 28 Dec**, not run on a card. It needs the `config.pbtxt` of both task models (S4.3) | `kit-bench`, done | S7.10 |
| T12 | `scripts/bench/engine_speed/restart_time.sh` | **Done 28 Dec**, not run on a card. Row 7a of plan 37; row 7b stays by hand | `kit-bench`, done | S9.3 |
| T13 | `scripts/bench/engine_speed/report.py` | **Done 28 Dec.** `compare` reads video rows: video hours per wall hour, frames per second and streams served. Nothing records the latency of a still, so it is not judged | `kit-bench`, done | S6.1, S6.3 |

T5, T6 and T7 change Rust: they are in the compile passes of blocks 1 and 2, before the host gates, so no row
is run on changing code.

## 1b. Preflight, no GPU: can run today under load

Cheap checks that catch what a dry read found. None takes the lock, a card or a build. Run them from the
worktree after `source` of the environment file of section 2.5. "Run" in the last column means the reviewer of
this runbook already ran the line on 26 Dec and what it showed.

| # | Line | Pass | Run on 26 Dec |
|---|---|---|---|
| P1 | `df -h <build disk>` | under 85 % used and 250 GB free; else cleanup first (section 2.3) | yes: 85 % used, about 273 GB free. **Cleanup comes first** |
| P2 | `find -L $M/artifacts_local/test_inputs/parity_models $M/artifacts_local/test_inputs/parity_sources -maxdepth 1 -type l` | prints nothing | yes: **seven dangling links** (six sources, the pose model folder). Their old target folder is gone. S4.2 makes the wave's own input folders with links that resolve; the release's inputs are not touched |
| P3 | the same `find -L` on `$SB/parity_models $SB/parity_sources`, after S4.2 | prints nothing | no (the folders do not exist yet) |
| P4 | `for v in OP_PARITY_SOURCES OP_PARITY_MODELS OP_TRT_TEST_MODELS OP_TRT_TEST_CACHE OP_TRT_TEST_PHOTOS OP_CLS_TEST_MODEL_DIR OP_OBB_TEST_MODEL_DIR OP_OBB_TEST_PHOTOS; do (set -a; . $ENVF; [[ -d ${!v} && ${!v} == /* ]] \|\| echo "bad $v"); done` | prints nothing: each is **one** absolute folder that exists, never a list | no |
| P5 | `.venv/bin/python scripts/bench/nsys_photo.py <the arguments of S7.1> --dry-run` | exit 0, and the printed engine command holds `--pipeline gpu` | yes, 28 Dec: exit 0, the command ends `--pipeline gpu` |
| P6 | `git merge-tree --write-tree int/engine-speed lane/fam-route-obb`, and the same for `lane/fam-followup` | no conflict | yes: both committed parts merge clean |
| P7 | in a scratch clone: revert `132fb5aba7`; then revert `b5a5bfab37` on top | both clean | yes: `b5a5bfab37` alone conflicts in the batcher and its test; `132fb5aba7` alone is clean. The pair in that order: not run |
| P8 | `scripts/test/gpu_device_tests.sh --print-filter` | prints the filter | no |
| P9 | `.venv/bin/python scripts/native_parity/run_real.py --list --archive x --junit x` | lists the rows, `yolo26s-obb` and `yolo26s-cls` among them | no |
| P10 | `--help` of `photo_rows.sh`, `settings_ab.sh`, `engine_up.sh`, `report.py`, `tasks_row.sh`, `restart_time.sh`, `baseline_suite.py`, `model_vram_table.sh`, `build_test_engines.sh`, `db_tier.sh`, `ocr_precision_run.py`, `ocr_precision_rows.py`, `build_and_publish.sh` | each option this runbook uses is listed | partly: the options of the kit, the trace tool, the suite and the release builder were read in the source |
| P11 | `docker image inspect op-kernel-builder:oxide-v0.5.0 op-local/openprocessor-frame-engine:latest-r3-83582a63 op-local/openprocessor:latest-r3-83582a63 op-local/openprocessor-postgres:latest-r3-83582a63` | all exist | yes: all on the host |
| P12 | `git -C <each worktree of section 3> status --short` and `git log --oneline -3` | as section 3 says | yes, for the release fix: five modified files |
| P13 | `.venv/bin/python -m pytest tests/ -q --no-cov -k 'engine_speed or nsys or trace_split'` | green: the kit's own tests | no |

## 2. Before the wave starts

### 2.1 The host

1. The other project on the host says it is done, or sends its start message for a window it gives us. Read the
   messages first. Do not start on a guess.
2. Take the host lock for every heavy step with the wrapper, never with a plain `flock`:
   `$LOCK shared|exclusive <max-wait-s> <command...>`. `shared` is for builds and tests. `exclusive` is for
   every timed row. **Every command below that needs the lock prints it** (`$S1`, `$X`, `$X1` of section 2.5).
   A return code of 75 is a lock timeout, not a failure of the step.
   **Long holds.** A single row (`photo_rows.sh --row`, tool T3) holds the lock for about a minute, its warm
   row included (worked out from the script's seconds, not timed). A full
   photo pass and an A B B A run are single scripts of 20 to 40 minutes and cannot be split: before each, the
   other sessions on the host are told the length of the hold and agree. Without that agreement the pass is run
   row by row with `--row`.
3. `uptime`: a timed row starts only with a load average under 4. A higher load is written beside the row and the
   row is not used for a verdict.

### 2.2 The cards

| Card | Used for |
|---|---|
| Card 1 (RTX 3080 Ti, 12 GB) | The device test tier by default (`scripts/test/gpu_device_tests.sh` uses card 1). The second card model of M5 and E14 |
| Card 2 (RTX A6000, 48 GB) | Every benchmark row of the baseline, so the rows compare with 24 Dec. Engine builds for the benchmark engines |
| Card 0 (RTX A6000) | **Never by this runbook.** It belongs to another session. No command here names it |

**Every command that touches a card names its card**, through `$S1`, `$X`, `$X1`, `--gpu`, `--card` or
`BENCH_GPU`. A tool that defaults to card 0 is never run bare. `nvidia-smi` must show the card empty before a
step uses it. Cards are named by PCI bus order
(`CUDA_DEVICE_ORDER=PCI_BUS_ID`). TensorRT engines are tied to the card they were built on, so each card has its
own engines.

### 2.3 Disk

- **Cleanup comes first.** On 26 Dec the build disk stood at 85 % used with about 273 GB free: inside the
  250 GB rule, at the "clean up at once" line. Run the project's cleanup script before block 1.
- At least 250 GB free on the build disk before the wave. Under 150 GB free: no new build.
- The private model copies of S4.2 are measured with `du -sh` before they are made.
- The shared build folder is cleaned (`cargo clean`) when it passes 60 GB, and at the end.
- Clean up at once when the build disk passes 85 % used.
- Docker images of this wave carry local-only tags (`op-local/...:latest-speed-b`). They are never pushed.

### 2.4 The cold batch: what is NOT in this wave

The model cache key digests the text of every `export/*.py` file (`_recipe_digest` in `export/onnx_cache.py`), of
every file under `export/trt/` and the `uint8` prefix writer (`tool_digest` in `export/trt/build_engines.py`), the
files under `export/weights/`, and the library versions of the export image. Any change there makes every install
build its engines again. So these land together, once, on this branch before one engine-build sitting, and enter
a release branch in one merge **at a time the owner picks, never during a release round**:

| Item | Where it is described |
|---|---|
| The export half of `fam-roles` (pose cut). Already merged on this branch, so this branch's cache is cold now | plan 34, section I |
| The export halves of the three `fam-roles-tasks` cards (oriented boxes, classify, segment) | plan 34, group 4, "TensorRT forms of the other tasks" |
| The three recipes of the routes in `export/model_sources.py`, as one commit | plan 34, section D |
| The comment at `export/trt/engine_key.py` lines 172 to 174 that names only `box` and `cls` | plan 34, card `fam-roles-tasks`, oriented boxes |
| "A failed build of an engine our own executor can replace is a warning" (pose today fails the install's engine step) | `export/trt/build_engines.py`; owner's call |
| The shapes per model, the text detector's profile, the tuning batch: wave 4 of plan 33 | plan 33, wave 4 |

Steps of this runbook that **build engines** use the export code as it is merged. They change no export file.
**They write only into the wave's own copies** (`$SB/models_card1`, `$SB/models_card2`, `$SB/cache`, made in
S4.2). The model repository, the cache and the inputs file the release rounds use are frozen: no step writes
into them, and no step edits the release's inputs file. The steps that belong to the cold batch are marked **[cold batch]** and are not
run in this wave: they are listed so nobody runs them by accident.

### 2.5 The environment file every command sources

Shell variables do not survive between one call and the next. So the words below live in **one file**,
`<main checkout>/artifacts_local/engine_speed/stage_b/env.sh` (git-ignored), written once before block 1. Every
command of this runbook is run as `source <that file> && <command>`. Every path in it is absolute and hangs off
the main checkout, so results outlive the worktree. No relative result path is used anywhere: a relative path
would land in the worktree, which has no such folder, is ignored by git and is removed at the end.

```bash
M=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")   # the main checkout, from any worktree
W=$M/.claude/worktrees/engine-speed                    # commands run from here unless a step names another worktree
T=<the one shared cargo build folder>                  # the same folder for every compile of the wave
E="nice -n 19 env RUSTC_WRAPPER= CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8 CARGO_TARGET_DIR=$T"
C="$E scripts/dev/native_cargo.sh"                     # cargo
LOCK=$M/artifacts_local/speed_1113/tools/oplock.sh
CARD=2                                                 # the benchmark card
TEST_CARD=1                                            # the device-test card and the second card model
S1="$LOCK shared 3600 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$TEST_CARD CUDAKIT_REQUIRE_GPU=1"
X="$LOCK exclusive 3600 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD"
X1="$LOCK exclusive 3600 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$TEST_CARD"
SB=$M/artifacts_local/engine_speed/stage_b             # the wave's own folders
MODELS1=$SB/models_card1  MODELS2=$SB/models_card2     # private model repositories, one per card (S4.2)
CACHE=$SB/cache                                        # private build cache (S4.2)
ENVF=$SB/test_inputs.env                               # the wave's own inputs file (S4.2); the release's is not edited
TASKS=$SB/task_models                                  # converted classify, segment and oriented-box models (S4.3)
RESULTS=$M/artifacts_local/reports/engine_stage_b_<start date, typed once as a literal>
PRIV=$M/artifacts_local/engine_speed/private_rows      # rows that may not be tracked
TAG=latest-speed-b                                     # the tag the release builder gives with --local-tag-suffix speed-b
REL=latest-r3-83582a63                                 # the release images of the 24 Dec baseline, already on the host
BIN=$T/release/op-fe-loadgen
TRT_LIB=<the TensorRT library folder, as OP_TRT_LIB_DIR in $ENVF>
export BENCH_GPU=$CARD BENCH_MODELS=$MODELS2 BENCH_PHOTO_DATA=<photo data> BENCH_VIDEO_DATA=<video data>
```

- `$E` goes before **every command that can compile**: cargo through `$C`, and also `git commit`, `git merge`,
  `pre-commit`, `make` and the archive build, because the hooks under `engine/` compile. Without it they build
  with every core into another build folder.
- `CARGO_BUILD_JOBS=8` is the stage A share. On the free host of stage B it may be raised to the core count, in
  `$E` only.
- Every pass in a worktree **touches the files that differ from the tree built last** before its first build
  (`git diff --name-only <last built commit>` plus the untracked files): worktrees share `$T`, and cargo judges
  freshness by file time.
- **Every kit step** (`photo_rows.sh`, `settings_ab.sh`) passes `--lists $RESULTS/lists --plans $RESULTS/plans`
  and has one more pass condition: **exit code 0, so no `rows failed` line in its output.** `settings_ab.sh`
  finishes its other legs and restores the base engine first, then exits 1 and names the legs.
  `--dry-run` of `photo_rows.sh`, `settings_ab.sh`, `tasks_row.sh` and `restart_time.sh` checks a step's files
  and prints what it would run, with no card.

## 3. The state the wave starts from

Read in git on 26 Dec at `fa2c0d18cf`. **Check it again first**: `git -C <worktree> status --short` and
`git log --oneline -3` in each worktree below.

**Merged into `int/engine-speed`, host tests only, never on a card:** wave 1 of plan 33 (`speed-runtime` parts 1
and 2, `speed-crops`, `speed-admit`, `speed-ocr`, `speed-video`), the kit lanes (`speed-benchkit`,
`speed-benchkit2`, `fam-loadgen`, `fam-kitplans`, `fam-trace`), `fam-ptx-lint`, `fam-tiles` with
`fam-tiles-engine`, `fam-task-fp16`, `fam-text-fp16` parts A and B, `fam-classify` with `fam-obb`, `fam-waits`
with `fam-idle-batch`, `fam-seg-fp16`, the classify route (`fam-routes`, card J5), `fam-masks-ref`, `fam-roles`
(export half and Rust half).

**Not merged:**

| Worktree, branch | Holds | Why it is not merged |
|---|---|---|
| `fam-route-obb`, `lane/fam-route-obb` | The oriented-box route (card J7): 21 Python commits, and the engine half as 45 uncommitted paths | Its one compile pass was paused in the middle. Format, check and clippy were clean, the host tests green, 2 of 12 planted faults seen red. No Rust commit exists |
| `fam-followup`, `lane/fam-followup` | Four commits (plan text, the `H-seg-*` gates, changelog, a docs page) and 16 uncommitted Rust files: three lints, a host test for the wait counter, a tile-row count, a doc comment, the exact-arithmetic PTX rule | Written, never compiled |
| `fam-k-norm`, `lane/fam-k-norm` | The narrow arg-max kernel `norm_argmax_small_f32` and the one-class skip: 17 changed files and one new | A kernel lane. It cannot be committed before the kernel builder has built its area: the commit hook requires the entry in the committed PTX |
| `fam-masks-kernel`, `lane/fam-masks-kernel` | The mask grid kernel `yolo_mask_grid_u8`: 10 changed files and one new | The same. It also waits for `fam-k-norm`, because both edit the one kernel crate and the kernel manifest |
| the release-branch fix worktree `fix-release-engine-stop` | The fix "report only the branches a plan asks for" for the release branch | Written: five modified files on the release head (`CHANGELOG.md` and four files under `engine/crates/frame_engine/src/photo/`), uncommitted, never compiled. It is not for `int/engine-speed`, which has the fix already (`7a16963fab`). Its merge into the release branch is the owner's |

**Not written yet, so not in this wave:** `fam-segment` (needs the built mask kernel, step 4.3), the segment
route (card J6), `fam-trt-inflight`, `fam-one-canvas`, `fam-gate`, `fam-tile-rule`, `fam-sizing`, the three
`fam-roles-tasks` cards. Plan 34's E2 names the device files `trunk_launch_streams` and `shared_canvas_device`:
they do not exist and are not run. E11 (the mask accuracy against PyTorch) needs `fam-segment` and its script
`scripts/bench/mask_grid_accuracy.py` (planned, not in the tree): it belongs to the sitting after this one.

## 4. The steps

Each step has: the command, what it proves, its pass condition, where the result is recorded, and what to do on
red. A time is given only where a plan or a lane measured or worked one out. Steps are numbered `S<block>.<n>`;
the older names (E0a, M3, ...) stand beside them.

### Block 1: finish the compile passes

Order by file overlap. The oriented-box route goes first: its pass is half done and the build folder holds its
build. The follow-up lane shares no uncommitted file with it. The two kernel lanes share no file with either, but
they need the kernel builder, so they are block 2. The release fix compiles another base branch and goes last,
so it does not push the speed branch's build out of `$T` in the middle.

**S1.1 The oriented-box route: finish the pass.** Worktree `fam-route-obb`.

```bash
cd <worktrees>/fam-route-obb && git status --short | wc -l        # 45 paths, nothing staged
git diff --name-only HEAD | xargs touch; git ls-files -o --exclude-standard | xargs touch
$C cargo fmt --all -- --check
$C cargo clippy --workspace --all-targets --locked -- -D warnings
$C cargo clippy -p frame_engine --all-targets --features gpu-tests -- -D warnings
$C cargo nextest run --locked -p frame_engine -p op_engine_client -p frame_engine_loadgen
```

Then the ten planted faults still owed. **Use the lane's own planting script**, kept in the lane's scratch
folder under the main checkout's `.claude/tmp/` (`plant.py`): it plants, runs the named tests, expects red,
restores and compares the file with its saved copy. Do not plant by hand. The ten: rounding guard removed, square not reduced, pad not subtracted, angle changed, corner
order, empty box kept, sliver kept, non-finite kept, equal boxes merged, a stopped plan reports branches nobody
asked for. Then **clippy once more** (the first two clippy lines above), so no plant is left behind. Then five
commits with the hooks on, each as `$E git commit ...`: the client's read; the branch with wire and clock stage; the
stub and the load client; the device test with its rigs; the docs. New files of a later commit (the device test
`engine/crates/frame_engine/tests/obb_device.rs` and the rig folders) are moved aside while an earlier commit's
hooks run, or the device-test check compiles them against stashed sources.

- **Proves:** the route compiles, its host tests are green, and each rule of the canonical rotated box has a test
  that fails when the rule is broken.
- **Pass:** every command exits 0. Each plant turned at least one test red. `git status --short` is empty.
- **Then:** `.venv/bin/python -m pytest tests/ -q --no-cov -m 'not live and not families and not db and not
  native and not differential'` restricted to the route's files, and `make contracts-check`.
- **On red:** fix in this worktree. A fix that needs a file outside the route's list stops and reports.

**S1.2 Merge the route.** One merge, never part by part (plan 34 section J, "one route is one landing").

```bash
cd $W && $E git merge --no-ff lane/fam-route-obb          # in the background, never under `timeout`
```

- **Pass:** the pre-merge-commit hooks pass. One Alembic head (`tests/db/test_migrations.py`). Then remove the
  worktree, its reference copy `fam-route-obb-engine` and both branches in the same step.
- **Record:** plan 34 section D, state block.

**S1.3 The follow-up lane: its one compile pass.** Worktree `fam-followup`. First
`git merge --ff-only int/engine-speed` is not possible with uncommitted files: carry them as the earlier lanes
did (`git add -N .; git diff HEAD --binary > <patch>`, a fresh worktree from the merged branch, `git apply
--3way`).

```bash
$C cargo fmt --all
$C cargo clippy --workspace --all-targets --locked --keep-going -- -D warnings
$C cargo clippy -p gpu_nn -p vit_rs --all-targets --features kernels --keep-going -- -D warnings
$C cargo nextest run --locked -p gpu_nn -p xtask -p frame_engine
$C cargo xtask kernels check
```

- **Proves:** the three lints are gone; a wait for the card is counted once (`a_wait_for_the_card_is_counted_once_before_it_is_made`);
  a load counts the tile rows it took (`a_load_counts_each_table_row_its_lowering_takes_once`); the
  exact-arithmetic rule reads the committed PTX.
- **Pass:** all exit 0 (both crates of the second clippy line have the feature `kernels`). The exact rule passes with its one
  row carrying `planned_in`, because the mask kernel is not in the manifest yet.
- **Then:** commit by concern (`$E git commit`, hooks on), and merge with `--no-ff` as in S1.2. Remove worktree
  and branch.
- **On red:** the lane's own least-sure list is the place to look: pedantic lints in
  `engine/xtask/src/kernels/exact.rs`, the count of exactly 2 in the `dual.rs` test.

**S1.4 The second pinned case of card J3 (tool T5).** Written in the follow-up lane's worktree:
`a_pinned_buf_dropped_while_another_thread_captures_does_not_break_it` in
`engine/crates/frame_engine/tests/trt_reload_device.rs`. It is compiled here.

```bash
$C cargo clippy -p frame_engine --all-targets --features gpu-tests -- -D warnings
$E git commit ...                                      # hooks on
```

- **Proves:** nothing yet: the test runs on a card in S5.1. Here it compiles.
- **Pass:** clippy clean; the test is `#[ignore]`d like its neighbours, so the device tier selects it.

**S1.5 The timing test takes its batches and executors from the environment (tool T7).** Written in the same
worktree: `OP_PERMODEL_BATCHES`, `OP_PERMODEL_EXECUTORS`, and `yolo26_detector_both_executors`. One commit, before
the host gates, so the timing sitting edits no source. No tier runs its four host tests, so they run here.

```bash
$C cargo clippy -p frame_engine --all-targets --features gpu-tests -- -D warnings
$C cargo test -p frame_engine --features gpu-tests --test permodel_timing_device      # without --ignored
$E git commit ...
```

- **Pass:** clippy clean; with no variable set the test prints the rows it printed before.

**S1.6 The release-branch engine fix.** In its own worktree, on its own base. Not merged into the speed branch.
**It is compiled last in this block**, because it fills `$T` with the build of another base: the next build of
the speed branch rebuilds what differs.

```bash
cd $M/.claude/worktrees/fix-release-engine-stop && git status --short      # five modified files
git diff --name-only HEAD | xargs touch
$C cargo fmt --all -- --check
$C cargo clippy --workspace --all-targets --locked -- -D warnings
$C cargo nextest run --locked -p frame_engine -p op_engine_client
$E git commit ...                                      # one commit, hooks on
```

- **Proves:** a plan without `face_embed` no longer gets `face_embed: dependency_failed` when the face model call
  fails, so ingest keeps the photo as it is meant to.
- **Pass:** the tests of the fix were seen red on the old code and are green.
- **Record:** nothing tracked on this branch. The merge into the release branch waits for the owner.

### Block 2: the kernel builder, both kernel lanes

One lane at a time. The builder image `op-kernel-builder:oxide-v0.5.0` must exist
(`docker image inspect op-kernel-builder:oxide-v0.5.0`); if not, build it as `docker/kernel-builder/README.md`
says. `fetch` is the only step with network.

**S2.1 Narrow arg-max: build.** Worktree `fam-k-norm`, first carried onto the merged branch as in S1.3.

```bash
cd <worktrees>/fam-k-norm
docker/kernel-builder/run.sh fetch                 # once per worktree: it has no .claude/tmp/kernel-builder-cargo
docker/kernel-builder/run.sh build norm
docker/kernel-builder/run.sh check --rebuild
```

- **Proves:** cuda-oxide compiles `norm_argmax_small_f32`; the committed PTX, cubins, the manifest of the area
  and the embed module match the source.
- **Pass:** `check --rebuild` exits 0, the stack lint included (no new stack row is expected).
- **On red:** one fix pass in the builder is budgeted (plan 34 group 6). The first doubt is bounds checks on
  `x[base + i]` in `engine/kernels/op-nn-kernels/src/norm/select.rs`. A second failure stops the lane; the rest
  of the wave goes on without it, and S2.4 to S2.7 wait.

**S2.2 Narrow arg-max: compile, card test, planted faults, and its bench target (tool T6).** The `[[test]]`
entry of `argmax_narrow_gpu` and the bench target of T6 with its `[[bench]]` entry are in the worktree. The bench
times the narrow entry and the block-per-row entry for a detector's anchor count at 80 and at 256 classes. It is compiled
here and run in S7.7.

```bash
$C cargo fmt --all && $C cargo clippy --workspace --all-targets --locked -- -D warnings
$C cargo nextest run --locked -p gpu_nn
$C cargo bench -p gpu_nn --features kernels --bench argmax_speed --no-run
$S1 $C cargo test -p gpu_nn --features kernels --test argmax_narrow_gpu -- --ignored --nocapture --test-threads=1
$S1 $C cargo test -p gpu_nn --features kernels --test gpu -- norm --ignored --nocapture --test-threads=1
```

- **Proves:** on the card the narrow entry writes the bytes of the block-per-row entry for 1, 2, 7, 80, 255, 256
  and 257 classes (`the_narrow_arg_max_writes_the_bytes_of_the_block_per_row_entry`), and a one-class decode
  gives the host rows (`a_one_class_decode_on_the_card_gives_the_host_rows`).
- **Pass:** green. Then the test is seen red once per planted fault with the compiler cache off: the scan compares
  the scores alone with `>=` (the last of equal scores wins), and the NaN key dropped. `>=` for `>` on the whole key
  is no fault: a key holds the index, so no two are equal.
- **Record:** the lane's hand-back; plan 34 section D.

**S2.3 Narrow arg-max: one commit, one merge.** One commit holds the kernel source, the PTX, the cubins, the
manifest hashes, the launcher, the callers and the tests. Hooks on (`$E git commit`). Merge with `--no-ff`
(`$E git merge`). Then, in a small
follow-up commit on the merged tree, line 143 of `engine/crates/gpu_nn/src/net/cuda/run/best_read.rs` uses
`wait_for_card` of S1.3 in place of its own count and wait.

**S2.4 Mask grid: build.** Worktree `fam-masks-kernel`, carried onto the tree of S2.3 (both lanes edit
`engine/kernels/manifest.toml`, `engine/kernels/tolerances.toml` and `engine/kernels/README.md`; the hunks do not
touch, but the area hashes must be made on the merged kernel crate).

```bash
cd <worktrees>/fam-masks-kernel
docker/kernel-builder/run.sh fetch
docker/kernel-builder/run.sh build yolo
docker/kernel-builder/run.sh check --rebuild
```

- **Pass and on red:** as S2.1. The first doubt is `DisjointSlice<u8>` as an output in
  `engine/kernels/op-nn-kernels/src/yolo/masks.rs`.

**S2.5 Mask grid: read the PTX.** Exactness of this kernel rests on the form of the source. The toolchain does
fuse a multiply and an add by itself, so the built text is read once by hand, then by the rule of S1.3.

```bash
sed -n '/\.entry yolo_mask_grid_u8(/,/^}/p' engine/crates/gpu_kernels_ptx_sm75/ptx/yolo.sm75.ptx | rg 'f32'
```

- **Pass:** `fma.rn.f32` for every sum step. `div.rn.f32` for the divisions (two steps, two scales). No
  `rcp.approx`, `div.approx`, `div.full` and no `.ftz`. A `mul.f32` result (a tap weight) is read only as a
  multiplicand of an `fma.rn.f32`, never by an `add.f32` or `sub.f32`. No `.local` line.
- **Then, in the same change:** delete the `planned_in` line of the row `yolo_mask_grid_u8` in
  `engine/xtask/src/kernels/exact_entries.toml`. The rule fails a row that still carries it once the manifest
  lists the kernel. Run `docker/kernel-builder/run.sh check --rebuild` again: the exact rule now judges the
  entry and every device function it names.
- **On red:** a product that reaches an add is a source defect. Rewrite that expression as one `mul_add`, build
  again. Do not add the entry to any allow list.

**S2.6 Mask grid: compile, card test, planted faults.**

```bash
$C cargo fmt --all && $C cargo clippy --workspace --all-targets --locked -- -D warnings
$C cargo nextest run --locked -p gpu_nn
$S1 $C cargo test -p gpu_nn --features kernels --test gpu -- segpose --ignored --nocapture --test-threads=1
```

- **Proves:** `the_mask_grid_is_the_reference_byte_for_byte` (seven synthetic cases, both fixtures, random maps,
  padded strides, 600 rows, boxes outside the image) and
  `the_mask_grid_queues_nothing_for_no_pair_and_refuses_what_does_not_fit`.
- **Pass:** green, then red once for each planted fault with the cache off: the `l01` and `l10` taps exchanged,
  the channel sum descending, the clamp dropped, `>=` for `>`.

**S2.7 Mask grid: one commit, one merge.** As S2.3, with `$E` before the commit and the merge. After it `fam-segment` may be coded (not blind, plan 34 group
4). It is not part of this wave.

### Block 3: the merged tree, host only

**S3.1 The host gates** (plan 33 section 6, step 1).

```bash
cd $W
$C cargo fmt --all -- --check
$C cargo clippy --workspace --all-targets --locked -- -D warnings
$C cargo test --workspace --locked
$C cargo xtask kernels check
.venv/bin/python -m pytest tests/ -q --no-cov -m 'not live and not families and not db and not native and not differential'
$E .venv/bin/python -m pytest tests/native/ -q --no-cov -m native
$E make contracts-check
.venv/bin/python scripts/docs/build_roadmap.py
$E .venv/bin/pre-commit run --all-files
$E .venv/bin/pre-commit run --all-files --hook-stage pre-push
```

- **Proves:** the merged tree is whole: every lane together, contracts in step, one Alembic head, docs in step.
- **Pass:** all exit 0. **On red:** back to the lane that owns the file. Nothing below runs on a red tree.
- **Record:** the head commit of the green tree is written at the top of the results folder. Every later row
  names it.

**S3.2 The release binaries and the device archive.**

```bash
$C cargo build --release -p frame_engine_loadgen
$C cargo build --release -p frame_engine --features kernels     # without the feature the GPU pipeline refuses to start
$C cargo build --release -p yolors --features kernels          # `yolors bench` and `sweep` need the kernels
$E scripts/test/gpu_device_tests.sh --build-archive --archive $T/gpu-device.tar.zst
```

- **Proves:** the load client (`op-fe-loadgen/2`) and the host engine binary exist for the kit and for the
  traced runs; every device test compiles once, with every device feature.
- **Pass:** exit 0, `$BIN engine --help` lists `--answers-out`, and `$T/release/op-frame-engine --pipeline gpu
  --help` does not say the pipeline is compiled out. The engine binary is built in a separate cargo call
  because the feature belongs to one package. The image builds with the same feature.

### Block 4: images, private folders, models and engines

**S4.1 The images of the branch.** The release builder in local mode, as the test rounds use it. It builds
from a committed revision, never the working tree, and tags `op-local/<image>:latest-speed-b` (`$TAG`).

```bash
$E scripts/release/build_and_publish.sh --dry-run --allow-dirty --no-scan --no-sizes --namespace op-local \
    --local-tag-suffix speed-b --only api,server,export,frame_engine,cropwright
docker tag op-local/openprocessor-postgres:$REL op-local/openprocessor-postgres:$TAG
```

- **Which rebuilds are avoidable.** Nothing under `docker/` changed since the release head, so the **postgres**
  image is the release's, retagged (second line): no build. The `ml`, `segmenter`, `trainer` and
  `library_render` images are not used by any step and are not built. `api`, `server`, `export`,
  `frame_engine` and `cropwright` have changed inputs (`src/`, `engine/`, `export/trt/`, `frontend/`) and are
  built; Docker's layer cache keeps their unchanged layers. The release arms of S6.1 and S9.1 use the `$REL`
  images already on the host: no build.
- **Two more frame-engine images, for the with-and-without rows of S6.4.** The batcher change `b5a5bfab37`
  cannot be reverted alone: the idle launch `132fb5aba7` sits on top of it and the revert conflicts in the
  batcher and its test. So, each in a throwaway worktree with a branch of its own:

```bash
# tree A: git revert --no-edit 132fb5aba7                      -> suffix speed-b-noidle
# tree B: tree A, then git revert --no-edit b5a5bfab37         -> suffix speed-b-nobatcher
$E scripts/release/build_and_publish.sh --dry-run --allow-dirty --no-scan --no-sizes --namespace op-local \
    --local-tag-suffix speed-b-noidle --rev <branch of tree A> --only frame_engine
$E scripts/release/build_and_publish.sh --dry-run --allow-dirty --no-scan --no-sizes --namespace op-local \
    --local-tag-suffix speed-b-nobatcher --rev <branch of tree B> --only frame_engine
```

  The reverts are committed with `$E git commit` semantics (the revert commit runs the hooks). **Not
  verified:** that the second revert is clean on top of the first; if it conflicts, the conflict is only the
  idle-launch lines already removed, and it is resolved by hand toward the pre-batcher file.
- **Proves:** the branch builds into the images the kit, the engine builds and the test stack run.
- **Pass:** exit 0; `docker image inspect` finds `op-local/openprocessor{,-server,-export,-frame-engine,-postgres}:$TAG`,
  the cropwright image, and the two extra frame-engine tags.
- **Record:** each image id beside the head commit in `$RESULTS`.

**S4.2 The wave's own folders: nothing of the release is written.** The model repository, the build cache and
the inputs file that the release rounds use are frozen. The wave copies them and works on the copies.

```bash
mkdir -p $SB $TASKS $RESULTS $PRIV
du -sh <release test model repository> <release build cache>          # know the size first (section 2.3)
cp -a --reflink=auto <release test model repository> $MODELS1
cp -a --reflink=auto <release test model repository> $MODELS2
cp -a --reflink=auto <release build cache> $CACHE
cp $M/scripts/test/test_inputs.env $ENVF
mkdir -p $SB/parity_sources $SB/parity_models
```

Then, in `$ENVF` only (literal absolute paths; a test runs from its crate's folder, so a relative path fails):
`OP_TRT_TEST_MODELS=$MODELS1`, `OP_TRT_TEST_CACHE=$CACHE`, `OP_PARITY_SOURCES=$SB/parity_sources`,
`OP_PARITY_MODELS=$SB/parity_models`. **Each of the two parity settings is one folder, not a list**: the rows
read `{sources}/<file>` and `{models}/<name>/1`.

The two parity folders are filled with links, one per entry of the release's two folders, **each pointing at a
target that exists**. Seven of the release's links dangle today (preflight P2). Their files are on the host:
the six sources (`yolo26s.pt`, `yolo11s.pt`, `yolo26s-pose.pt`, `arcface_w600k_r50.onnx`, `scrfd_10g_bnkps.onnx`,
`cct_s_v2_global.onnx`) in the checkpoint folder of the build cache, the pose model in the test model
repository. Link those from `$CACHE/pytorch_models/` and `$MODELS1/yolo26_small_pose`.

- **Proves:** nothing about the code. It makes the frozen rule hold by construction.
- **Pass:** preflight P3 and P4 print nothing. `git -C $M status --short` shows no change. The release's
  folders have the same file count and newest file time as before the copy.
- **How the inputs are restored if a copy is damaged:** delete the copy and copy again. The release's own
  dangling links are the owner's or the release session's to repair; this wave does not need them.

**S4.3 The three task models, converted by hand (E0e).** Their recipes are cold batch and are not merged. The
three public checkpoints are downloaded once from the publisher into `$CACHE/pytorch_models/`. The converter
runs in the export image of S4.1; host folders are mounted, and the paths in the command are the container's.

```bash
for t in cls seg obb; do
docker run --rm --user "$(id -u):$(id -g)" --memory 96g \
    --mount type=bind,src=$TASKS,dst=/tasks \
    --mount type=bind,src=$CACHE/pytorch_models,dst=/checkpoints,readonly \
    -w /app/export op-local/openprocessor-export:$TAG \
    python -m weights.yolo convert /checkpoints/yolo26s-$t.pt --out /tasks/yolo26_small_$t/1 \
    --name yolo26_small_$t --source-url <publisher URL>
done
```

- **Proves:** the converter writes and verifies each folder (`model.json`, `model.safetensors`) against its
  source. No card is used.
- **Pass:** three folders exist and each run exited 0. **Not verified:** that the image's working folder for
  `python -m weights.yolo` is `/app/export`; `build_test_engines.sh` calls scripts under `/app/export`.
- **Then, by hand, for the two models block 10 serves** (their recipes and model groups are cold batch):
  the classifier gets a `labels.txt` in the class order of `model.json` and a `config.pbtxt`; the oriented
  model gets a `config.pbtxt` (`output0` `[300, 7]`, input 1024) and a `labels.txt`. The API refuses the stage
  without them.
- **Then, in `$ENVF`:** `OP_CLS_TEST_MODEL_DIR=$TASKS/yolo26_small_cls/1` and
  `OP_OBB_TEST_MODEL_DIR=$TASKS/yolo26_small_obb/1`, as literal absolute paths, and `OP_OBB_TEST_PHOTOS` naming a
  folder of at least 16 public aerial photos (DOTA val).
- **Then, the engines of these two folders,** FP16 and FP32, built on `$TEST_CARD`: the request lines of
  `engines needed --all` over them, into `export/trt/build_engines.py --needed -`. Not `build_test_engines.sh`,
  which first puts every install model into the folder it is given. `yolo_tasks_device` compares both models on
  TensorRT with our own kernels and fails without them.
- **Then, for the parity rows:** link the `cls` and `obb` checkpoints into `$SB/parity_sources` and the folders
  `yolo26_small_cls` and `yolo26_small_obb` into `$SB/parity_models`. The `seg` entries are there already.
  Nothing is appended to a setting.

**S4.4 The detection cut is unchanged (E0e, second half; tool T4).**

```bash
docker run --rm --user "$(id -u):$(id -g)" --memory 96g \
    --mount type=bind,src=$MODELS2,dst=/app/models,readonly \
    --mount type=bind,src=$CACHE/pytorch_models,dst=/app/pytorch_models,readonly \
    --mount type=bind,src=$W/scripts/validation,dst=/tools,readonly --tmpfs /scratch \
    op-local/openprocessor-export:$TAG python /tools/detector_cut_unchanged.py --models-dir /app/models --work /scratch
```

- **Proves:** the pose change of the export left every shipped detector's cut byte-identical (the SHA-256 of
  the cut file equals `onnx_sha256` in the installed `engine.json`), so no installed detect engine goes stale.
- **Output:** one line per detector version, `equal`, `different`, `not installed` or `error`, then
  `N of M equal`. A supplied detector (no built-in checkpoint) is counted only when the repository holds it.
- **Pass:** exit 0, which is `equal` for every line. **On red:** the export half of `fam-roles` is not fit for a
  release branch; report, do not edit `export/` here.
- **Also here, the export tests that need the export image and were never run:**

```bash
docker run --rm --user "$(id -u):$(id -g)" --mount type=bind,src=$W,dst=/repo,readonly -w /repo \
    op-local/openprocessor-export:$TAG python -m pytest -q --no-cov -p no:cacheprovider -m export \
    tests/export/test_onnx_cut.py tests/export/test_build_engines.py tests/export/test_engine_model_cache.py \
    tests/export/test_yolo_converter.py
```

  **Not verified:** that the export image carries pytest; if not, the tests run in the test image of the
  project's live harness with the export requirements.

**S4.5 The test engines, per card, pose included.** Into the private copies only.

```bash
$LOCK shared 7200 scripts/test/build_test_engines.sh --card $TEST_CARD --tag $TAG --models $MODELS1 --cache $CACHE
$LOCK shared 7200 scripts/test/build_test_engines.sh --card $CARD --tag $TAG --models $MODELS2 --cache $CACHE \
    --fp32-yolo yolo26_small_pose --fp32-yolo yolo26_small_trt
for c in "$TEST_CARD $MODELS1" "$CARD $MODELS2"; do set -- $c
docker run --rm --gpus "device=$1" --mount type=bind,src=$2,dst=/models,readonly \
    op-local/openprocessor-frame-engine:$TAG engines check --all --model-dir /models; done
```

- **Proves:** an install's engine step works on this branch for every family, and now builds
  `yolo26_small_pose` (the Rust half of `fam-roles` asks for it).
- **Pass:** exit 0 on an idle card; `engines check` reports every engine current. The pose engine exists at
  640 x 640, 384 x 640 and 640 x 384. **A failed pose build fails this step, as it fails an install:** that is
  the gate before the branch may enter a release.
- **The FP16 text engines** are part of the same run: the script asks a second time with the text networks at
  FP16. So both private copies hold them, for both cards, and S8.3 needs no other folder. (The copies made on
  24 Dec under the main checkout's `artifacts_local/engine_speed/ocr_fp16` are for card 2 and are not needed.)
- **FP32 pose engines (tool T9):** the card 2 build's `--fp32-yolo` asks for them as well. They go into the
  same private copy, beside the FP16 ones, so S7.3 mounts no overlay. The detector is named too because
  `detect_pose` at FP32 loads both.
- **Time:** an install's notes give about an hour for the full set on a first build
  (`docs/releases/v0.8.0.md`). Not measured for this branch. New cache entries get new keys, in `$CACHE`.
- **Record:** build time and disk size of the pose engines, and of the two FP16 text engines, for the upgrade
  notes draft (plan 34, E14).

### Block 5: the card, correctness before any speed

**S5.1 The capture tests under real loads (E0a).** Several runs, before any speed row of wave 1 is believed.

```bash
for i in 1 2 3 4 5; do
  $S1 $C cargo test -p gpu_nn --features kernels --test gpu -- trunk_captures --ignored --nocapture --test-threads=1
done
$S1 $C cargo test -p gpu_nn --features kernels --test gpu -- capture_isolation --nocapture --test-threads=1
$S1 $C cargo test -p frame_engine --features gpu-tests --test trt_reload_device -- a_pinned_buf --ignored \
  --nocapture --test-threads=1
```

- **Proves:** a graph capture is not broken by another model that serves and loads beside it
  (`a_one_batch_session_captures_while_another_model_serves_and_loads`), nor by a pinned block freed on another
  thread (`a_pinned_block_freed_while_another_thread_captures_does_not_break_it`). The three tests of
  `capture_isolation.rs` are not `#[ignore]`d, so the device tier never selects them: they are run here by name.
- **The second case of plan 34 card J3** (a dropped `PinnedBuf` beside a capture) is the last command. It sees a broken
  capture only: `PinnedBuf` drops the result of its free, so a refused free would not turn it red.
- **Pass:** green in all five runs. The tests compare the answers inside each run; they print no digest, so
  nothing is compared between runs.
- **On red of a pinned case:** card J3 (`fam-pinned-free-gate`) is coded; E15 then measures its cost. On red of
  the first test: stop. Wave 1's capture-while-serving is wrong and no speed row may be believed.

**S5.2 The whole device tier (plan 33 step 2, plan 34 E2).**

```bash
$LOCK shared 3600 $E scripts/test/gpu_device_tests.sh --gpu $TEST_CARD --env-file $ENVF --archive $T/gpu-device.tar.zst
```

- **Proves:** every golden, parity and device test on the merged tree, on one card with nothing else on it. New
  or changed in this wave, and never run before:

| Lane | Device test | What else to look at |
|---|---|---|
| `speed-runtime` | `frame_engine` `wait_mode_device` (the driver takes every wait mode) | goldens and parity tests with the batcher change in |
| `speed-crops` | `gpu_frame` `frame_pool_device` (an ordered upload keeps its bytes) | crop goldens; the lifetime of the upload's source |
| `speed-admit` | none new | that no branch writes more scratch after the decode than the charge. Its real check, refusals on a 20 MP row at 32 and 64 in flight, is not in this tier: it is S6.7 |
| `speed-ocr` | first-pass and best-class tests of the TensorRT trunk; five capture tests of the review; `gpu_nn` `trunk_counts.rs`; `frame_engine` `trt_ocr_range_device.rs` | text goldens unchanged. The last two run in the tier too and are in the planted-fault pass |
| `speed-video` | the event-order and sink tests of `gpu_frame` and `gpu_video` | tracker goldens |
| `fam-tiles`, `fam-tiles-engine` | `yolors` `device_tile_table_gpu`; `frame_engine` `tile_table_device` | the second proves equal bytes, not that the table reached the launches: the tile-row count of S1.3 does |
| `fam-task-fp16` | `yolors` `device_tasks_fp16_gpu` (pose, oriented, classify at FP16; segment and pose of YOLO11 at FP32) | the box tolerance of the widened YOLO11 fixtures may be tight |
| `fam-seg-fp16` | `gpu_nn` `convt2_fp16_gpu` (two groups; the four one-group launches give the same bytes); the segment case in `device_tasks_fp16_gpu` | if the two-group launch fails on the card, the fallback is four launches |
| `fam-waits` | `wait_mode_device` `a_detector_call_on_the_rust_executor_waits_for_the_card_once`; `gpu_nn` `a_call_waits_for_the_card_once_whichever_read_ends_it` | |
| `fam-classify`, `fam-obb` | `frame_engine` `yolo_tasks_device` (needs `OP_CLS_TEST_MODEL_DIR`, `OP_OBB_TEST_MODEL_DIR`, `OP_OBB_TEST_PHOTOS` and the engines of S4.3) | the FP16 angle bar of the oriented test is a proposal |
| classify route | `frame_engine` `classify_crops_device` | |
| oriented-box route | `frame_engine` `obb_device` (FP32 only) | its canonical checks have loose tolerances (0.01 px, 0.01 rad) |
| `fam-text-fp16` B | `trt_rows_fp16_device`, `rust_rows_fp16_device` | both text networks stay FP32 under `auto` at the merged table |
| `fam-roles` Rust | none new on the card: the pose engine itself is S7.2 | |

- **Pass:** `gpu_device_verdict.py` (run by the script) reports no failed test, no missing input, no skipped
  test, and finds every feature-gated target. The JUnit file is `.claude/tmp/gpu_device_tests.junit.xml`.
- **On red:** one lane per red. A missing input is a red of S4.3 or of `$ENVF`, not of the code.
- **Then:** each new device test of the table is seen red once with a planted fault (plan 34 E2). The plants
  the lanes named: the wrong tap for the mask reference, the old behaviour for each wait-count test, a forced
  wrong tile for the tile table. One rebuild per plant; they may be batched per crate.

**S5.3 The real-weight rows with the FP16 judges (E3, E13).**

```bash
.venv/bin/python scripts/native_parity/run_real.py --archive $T/gpu-device.tar.zst \
    --junit $RESULTS/native-parity-real.xml --gpu $TEST_CARD --env-file $ENVF --fresh
```

- **Proves:** each real model on our kernels against its frozen reference, at FP32 and, for the task rows, at
  FP16 (the second judge reads `<out>.fp16`): detect, pose, segment, oriented boxes, classify.
- **Pass:** every case inside the bars of the `native` profile of `scripts/bench/parity_gates.json`, the
  `fp16_checks` among them (the `H-seg-*` rows come with S1.3's lane). The two mask figures print "no bar": that
  is expected, see S8.2.
- **Before it:** preflight P3 and P4 are clean. A row whose source link dangles is marked NOT RUN, which is a
  red of S4.2, not of the code.
- **Known risks:** the public oriented-box checkpoint is trained on aerial photos and the pinned comparison
  photos are ground scenes, so its judge may find nothing to compare. Then the row is marked NOT RUN, a public
  aerial sample is added to the row's inputs, and the row is run again. The segment row at score 0.05 was just
  over two FP32 bars before (plan 34, `fam-segment`, "known open miss"): report it, widen nothing.
- **Record:** the JUnit file; one line per row in section "After each wave" of
  [`33_engine_speed_baseline.md`](33_engine_speed_baseline.md) (pass or the missed bar, our own figures only).

**S5.4 Each model's prepared input, host against card, bit for bit (E0b).**

- **What exists:** no tool walks every model's preprocessing and compares the prepared tensor itself. The
  table below is what the tree's tests hold (tool T10, read on 28 Dec). Paths are under `engine/crates/frame_engine/`, except `gpu_nn/`
  (under `engine/crates/`) and `tests/export/` (repository root); "exact" is byte equality.

| Prepared input (code) | Host against card on the tensor | Tolerance | What there is instead |
|---|---|---|---|
| YOLO detect and pose letterbox (`src/branches/detect.rs:85`, `pose.rs:33`) | in two steps: `tests/video_letterbox_device.rs:217` (two-pass `prep.cu` against `vprep_letterbox_u8`), then `gpu_nn/tests/gpu/vprep_letterbox.rs:115` (`vprep_letterbox_u8` against its host form) | exact, exact | the two steps use different frames; no one test starts from a decoded photo |
| SCRFD whole frame, top-left of a zero fill (`src/branches/faces/mod.rs:88`) | the same two steps, `video_letterbox_device.rs:246` and `:269` | exact, exact | only windows at the origin; the photo path's coarse square and tiles are not run |
| SCRFD pass over a drawn region (`src/branches/faces/region.rs:38`) | **none** | | host geometry `src/branches/faces/tests.rs:506` |
| Region detector letterbox of a given box (`src/branches/region.rs:71`) | **none** | | host geometry `src/branches/region_tests.rs:76` |
| ArcFace warp and face landmarker crop (`kernels/faces_warp.cu`) | **none** | | launch arguments `src/branches/faces/tests.rs:475`; the similarity, not pixels, `tests/golden_faces.rs:178` |
| PP-OCR detector resize, BGR planes (`src/branches/ocr/mod.rs:69`) | **none** | | host sizes `tests/golden_ocr.rs:189`, `src/branches/ocr/tests.rs:54` |
| PP-OCR recogniser line warp (`kernels/ocr_warp.cu`) | **none** | | launch arguments `src/branches/ocr/warp_tests.rs:29`; maps and taps `tests/golden_ocr.rs:205` |
| Plate line reader, frame stretched (`src/branches/ocr/slots.rs`) | **none** | | host geometry `src/branches/ocr/tests.rs:274` |
| PE-Core frame and crop squares (`src/branches/embed.rs`) | **none** | | geometry and weights equal Python, `tests/golden_geometry.rs:41` and `:142` |
| MobileCLIP image squares (`src/branches/embed.rs`) | **none** | | host weights within 1 level of OpenCV, `tests/golden_mobileclip_squares.rs:158` |
| Classifier crop of a box (`center_crop_antialias`) | **none** | | torchvision's cut, host, `src/branches/classify_tests.rs:38`; `tests/classify_crops_device.rs:128` compares scores (1e-4) of a box that needs no resample |
| ReID crops of a video track (`src/video/encoders.rs`) | **none** | | |

- **Nothing to compare:** a classify, segment or oriented-box model on the tensor route takes the caller's
  tensor; the text towers take token ids; the blendshape model takes landmarks.
- **Not the same file:** the `golden_linear_renditions.rs:188` card test holds the same `prep.cu` resample to
  its host twin within 1 level (mean 0.25), on the signals picture, not on a model's input.
- **Normalisation:** our executor's first layer has a byte test (`gpu_nn/tests/gpu/first_golden.rs:156`); the
  TensorRT detector cut's `uint8` prefix is compared on host ONNX Runtime only
  (`tests/export/test_onnx_cut.py:223`). The other families' normalisation is checked only through answers.
- **Before any family's crop:** video conversion matches the host exactly
  (`tests/video_convert_device.rs:130`). The photo orientation and colour kernels (`orient.cu`,
  `colour.cu`) have no card test.
- **What each missing device test must check:** on one card, from the same RGB bytes on both sides (a
  fixed-seed noise frame, so no decoder differs), read back the whole input tensor and compare it with a host
  computation of the same geometry, weights, plane order and fill. Every byte counts, padding included. Use
  odd sizes, upscales and downscales, and rectangles that touch each frame edge. Bar: exact; if the card fuses
  a multiply-add and differs, at most 1 level and 0.25 on average (`golden_linear_renditions.rs:31`), printed
  with the test's counts and written here with that reason. Per row: each pass window and tile for SCRFD; both
  filters for the resizes; for the warps, five-point sets and line maps that leave the frame, more than one tap,
  and the recogniser's pad value 128; for BGR and RGB inputs, the plane order.
- **Verdict:** only the first two rows count as compared today, the first by its two steps, the second only for
  its whole-frame pass. A family with **none** gets no speed verdict until its test exists and passed in
  S5.2.
- **Pass:** equal, or a stated tolerance per model with its reason. **Record:** a table in the baseline file.

**S5.5 Real memory against the charge (E0c).**

```bash
$LOCK exclusive 3600 scripts/bench/model_vram_table.sh --card $CARD --tag $TAG --models $MODELS2 --cache $CACHE \
    --profile full --out $RESULTS/vram_a6000
$LOCK exclusive 3600 scripts/bench/model_vram_table.sh --card $TEST_CARD --tag $TAG --models $MODELS1 --cache $CACHE \
    --profile small --out $RESULTS/vram_3080ti
```

The profile is one of `full`, `standard`, `small`, `minimal`, `micro` (`config_templates/profiles`). `full`
for the 48 GB card and `small` for the 12 GB card are a reading of their names: **not verified**; use the
profile the installer picks for each card (`./openprocessor gpu plan`). The script needs the API image
`op-local/openprocessor:$TAG` beside the engine and export images (S4.1), and writes its profile view beside
the model folder, so it gets the private copies.

- **Proves:** what each model really holds on an empty card (weights, contexts, the largest shape, the pool
  after the first calls) against the charge the engine makes for it. The text recogniser is read first: it makes
  a context per shape.
- **Pass:** the charge covers the measured memory for every model. **On red:** the charge is corrected to the
  measurement before any row is believed. A correction that would refuse a plan that runs today goes to the
  owner first (plan 34 decision 11).
- **Also read here (plan 35 section L, row 5):** the memory of one idle engine process with nothing loaded,
  on each card:

```bash
BENCH_IMAGE=op-local/openprocessor-frame-engine:$TAG $X scripts/bench/engine_speed/engine_up.sh up --env OP_FRAME_ENGINE_PRELOAD=
nvidia-smi -i $CARD --query-compute-apps=pid,used_memory --format=csv
scripts/bench/engine_speed/engine_up.sh down
```

  and the same with `BENCH_GPU=$TEST_CARD` under `$X1`. **Not verified:** that the engine starts with an empty
  preload list; if it refuses, the smallest model is preloaded and its charge subtracted.
- **Record:** `vram_table.md` of each card, copied into the baseline file (our own figures).

### Block 6: the baseline again, and wave 1's own rows

Every row of this block and of the later ones runs under the exclusive lock, on card 2 (`BENCH_GPU=$CARD`), on
the private model copy `$MODELS2` (it holds the card 2 engines, pose included), with the lists and plans of
the 24 Dec pass copied to `$RESULTS/lists` and `$RESULTS/plans` (kit README, steps 2 to 4), `--thread-time`,
and an answers file per row. Every step has the extra pass condition "no `rows failed` line". A step that
needs one chosen row uses `--row LIST:PLAN:N` of tool T3. Kit:
[`scripts/bench/engine_speed/README.md`](../../../scripts/bench/engine_speed/README.md).

**The decision rule of every timed comparison in this runbook** (the rule of S7.9): legs in the order A B B A;
a side is `faster` or `slower` only when the difference is larger than **twice the spread of the A legs**;
anything inside that is a tie; A legs that spread by more than **3 %** give no verdict and the pass is run
again. "Wins", "falls" and "not slower" below all mean this.

**S6.1 The baseline rows on a quiet host with the new load client (E0d; plan 35 section L, row 1).** Two
passes: the release image of the 24 Dec baseline, `op-local/openprocessor-frame-engine:$REL` (the release head
`83582a63d1`; on the host already), so the old code has quiet rows with the new client; then the branch image.
Each pass is one long hold (section 2.1).

```bash
for tag in $REL $TAG; do
export BENCH_IMAGE=op-local/openprocessor-frame-engine:$tag
$X scripts/bench/engine_speed/engine_up.sh up
$X scripts/bench/engine_speed/photo_rows.sh --tag quiet_$tag --loadgen $BIN --results $RESULTS \
    --lists $RESULTS/lists --plans $RESULTS/plans --thread-time --extra-list NAME=PATH
$X scripts/bench/engine_speed/video_rows.sh --tag quiet_$tag --results $RESULTS
scripts/bench/engine_speed/engine_up.sh down
done
.venv/bin/python scripts/bench/engine_speed/report.py compare \
    $RESULTS/rows/photos_quiet_$REL.jsonl $RESULTS/rows/photos_quiet_$TAG.jsonl
```

- **Proves:** where the release code stands on a quiet host, and where the merged branch stands against it.
  Hashing in the new client uses client CPU, so a rate of the old client is never compared with one of the new.
- **A note on the release arm:** the release image has no pose engine request, so its `only_pose` and
  `detect_pose` rows run pose on our kernels, and the branch's run it on TensorRT. Those two rows are read in
  S7.3, not here.
- **Pass (acceptance of wave 1, plan 33 section 6):** no row slower, the rows the wave aimed at faster, no
  failed photo, by the decision rule. One run a side gives no verdict: a row that looks slower or a gain under
  10 % is run again as legs A B B A (swap `BENCH_IMAGE` per leg, `--row`, `report.py compare -a ... -b ...`).
- **Video rows.** The video pass is run twice a side in the order A B B A, each run with its own `--tag`
  (`video_rows.sh` skips a row already in the file), then judged per row: video hours per wall hour, frames per
  second and streams served. A figure moved only when it is outside twice the spread of the two A runs, and A
  runs that spread by more than 3 % give no verdict. A row missing from a leg is a failed run: it is named and
  the command exits 1. **Still latency p50 is not judged:** neither the video client nor the engine's metrics
  record it.

```bash
.venv/bin/python scripts/bench/engine_speed/report.py compare \
    -a $RESULTS/video/video_<A tag 1>.jsonl $RESULTS/video/video_<A tag 2>.jsonl \
    -b $RESULTS/video/video_<B tag 1>.jsonl $RESULTS/video/video_<B tag 2>.jsonl
```
- **Time:** a full photo pass is about 30 rows of 28 s each plus engine starts (worked out, not timed).
- **Record:** the tables of `report.py markdown` under "Quiet host" and "After each wave" of the baseline file.
  Every later row is judged against this rerun.
- **On red:** a slower row is traced to one merge by building that merge's parent (the merges are one per lane
  for this reason).

**S6.2 Two runs of one arm answer the same** (`fam-loadgen`, "proof in stage B").

```bash
export BENCH_IMAGE=op-local/openprocessor-frame-engine:$TAG; $X scripts/bench/engine_speed/engine_up.sh up
for r in 1 2; do $X scripts/bench/engine_speed/photo_rows.sh --tag same_$r --loadgen $BIN --results $RESULTS \
    --lists $RESULTS/lists --plans $RESULTS/plans --row coco_0.3mp:library_full:32; done
.venv/bin/python scripts/bench/engine_speed/report.py compare -a $RESULTS/rows/photos_same_1.jsonl -b $RESULTS/rows/photos_same_2.jsonl
```

- **Pass:** the answers line says `same answers`, or the only photos that differ are marked unstable. A shared
  count under a tenth of the list gives no verdict: make the window longer.
- **On red:** no later "same answers" claim can be trusted. Find the unstable output first.

**S6.3 The settings of wave 0 again, on the quiet host.**

```bash
$X scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen $BIN --results $RESULTS --lists $RESULTS/lists \
    --plans $RESULTS/plans --thread-time "conn32=--env CUDA_DEVICE_MAX_CONNECTIONS=32" \
    "admit32=--env OP_FRAME_ENGINE_WORKERS=32 --env OP_FRAME_ENGINE_INPUT_MIB=2048 --env OP_FRAME_ENGINE_BUDGET_MIB=6144 --env OP_FRAME_ENGINE_POOL_MIB=10240"
```

- **Proves:** which settings win when the host is not the limit. The loaded-host rows decided nothing.
- **Pass:** a verdict per variant by the decision rule. A setting that is `faster` on the full plan and not
  `slower` on any row becomes a default in a later change (compose file and installer), not in this wave.
- **`OP_VIDEO_DECODE_AHEAD` on the video rows:** `settings_ab.sh` runs photos only. The video rows are run by
  hand, two runs a side in the order A B B A with `engine_up.sh up --env OP_VIDEO_DECODE_AHEAD=<value>` for the
  B legs, and read by the video rule of S6.1.
- **Time:** one variant with two rounds is about 40 minutes (kit README): one long hold each.

**S6.4 The two batching changes, each judged alone.** Three images of S4.1: `$TAG` (both changes),
`latest-speed-b-noidle` (the batcher change only), `latest-speed-b-nobatcher` (neither).

- **The idle launch:** A = `latest-speed-b-noidle`, B = `$TAG`.
- **The batcher change:** A = `latest-speed-b-nobatcher`, B = `latest-speed-b-noidle`.
- **Rows, each pair as legs A B B A** (the engine is restarted with the leg's `BENCH_IMAGE`):

```bash
$X scripts/bench/engine_speed/photo_rows.sh --tag <pair>_<leg> --loadgen $BIN --results $RESULTS \
    --lists $RESULTS/lists --plans $RESULTS/plans --thread-time \
    --row coco_0.3mp:library_full:32 --row coco_0.3mp:library_full:128 \
    --row coco_0.3mp:only_pose:1 --row coco_0.3mp:only_detect:1
```

- **Proves:** the batcher change of `speed-runtime` and the idle launch of `fam-idle-batch`, each alone.
- **Pass:** with the idle launch, p50 of `only_pose` and `only_detect` at 1 in flight is `faster`, by about the
  queue delay. For either change, photos per second at 32 and 128 are not `slower`.
- **On red:** the losing change is reverted on the branch, not tuned (plan 34 risk 5). **The batcher change
  cannot be reverted alone:** if it loses, the idle launch is reverted first, then the batcher change, and the
  idle launch is written again on the old batcher only if its own pair won.

**S6.5 The wait mode (M2).**

```bash
$X scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen $BIN --results $RESULTS --lists $RESULTS/lists \
    --plans $RESULTS/plans --thread-time \
    "block=--env OP_FRAME_ENGINE_WAIT=block" "spin=--env OP_FRAME_ENGINE_WAIT=spin"
```

Then the same pair at 1 and at 128 in flight: per leg, `engine_up.sh up` with the leg's `--env`, and
`photo_rows.sh --row coco_0.3mp:library_full:1 --row coco_0.3mp:library_full:128` (the short set runs at 32
only).

- **Proves:** whether threads that wait for the card spin, and what blocking costs at one photo in flight.
- **Pass and decision:** `block` becomes the default when CPU per photo is lower and no row is `slower` at 1,
  32 and 128. `spin` does not reach the launched batches of our own executor (their events are made with the
  blocking flag in every mode).
- **Record:** baseline file; plan 34 decision 10.

**S6.6 A video thread-time split under `block` (E17).**

```bash
export BENCH_IMAGE=op-local/openprocessor-frame-engine:$TAG
$X scripts/bench/engine_speed/engine_up.sh up --env OP_FRAME_ENGINE_WAIT=block
$X scripts/bench/engine_speed/video_rows.sh --tag video_block --results $RESULTS
```

`video_rows.sh` has no `--thread-time` option, so `scripts/bench/engine_speed/thread_time.py --container
<engine container>` is started by hand beside the run and stopped after it.

- **Decides:** card J4. **The number:** the video card threads' CPU time over the window, as a share of the
  window. J4 is coded when that share is above 25 % of one core per thread while the card is not the limit (the
  threads run inside the two waits of `engine/crates/frame_engine/src/video/card.rs`). Under it, J4 is not
  coded. The 25 % is a working line; write the measured share beside the decision.

**S6.7 Admission under large photos (`speed-admit`'s real check).**

```bash
$X scripts/bench/engine_speed/photo_rows.sh --tag admit --loadgen $BIN --results $RESULTS --lists $RESULTS/lists \
    --plans $RESULTS/plans --row <the 20 MP list>:library_full:32 --row <the 20 MP list>:library_full:64
```

- **Proves:** the smaller permit of `speed-admit` still covers what a photo really holds on the card.
- **Pass:** no refusal and no failed photo at 32 and at 64 in flight; the card memory in the row's card file
  stays under the charge the engine reports. The 20 MP list is the large-photo set of the baseline (a public
  set, or the private list through `--extra-list`).
- **On red:** back to `speed-admit`; the charge of S5.5 is read first.

### Block 7: where the time goes, and what our kernels do

**S7.1 The first traced export of a TensorRT model, then the tool's TensorRT split.** The trace tool splits a call
only where our executor replays a graph. The full plan runs mostly on TensorRT. Tool T1 is done: the tool
starts the engine with `--pipeline gpu`.

The tool passes its own environment on to the engine, so the engine's settings are set on the command:

```bash
TRACE="env OP_FRAME_ENGINE_TRT_LIB_DIR=$TRT_LIB LD_LIBRARY_PATH=$TRT_LIB:$LD_LIBRARY_PATH"
$X $TRACE OP_FRAME_ENGINE_PRELOAD=<the models of the plan only_detect> \
    .venv/bin/python scripts/bench/nsys_photo.py --engine-binary $T/release/op-frame-engine \
    --loadgen-binary $BIN --plan-file $RESULTS/plans/only_detect.json --list $RESULTS/lists/coco_0.3mp.txt \
    --model-dir $MODELS2 --out-dir $RESULTS/trace_first --in-flight 8 --photos 500 \
    --duration 120 --window-s 15 --gpu-index $CARD --name only_detect_trt
.venv/bin/python scripts/bench/engine_speed/trace_split.py $RESULTS/trace_first/only_detect_trt.nsys-rep --table
```

- **The times:** `--warmup-s` plus `--window-s` must fit inside `--duration`, and the duration counts from the
  engine's start, model loads included. `--duration 30` with the default window is refused. `OP_FRAME_ENGINE_TRT_LIB_DIR`
  is the engine's variable (`OP_TRT_LIB_DIR` is the tests' only).
- **First, one short trial** with `--dry-run` (preflight P5), then with `--photos 50`: the engine starts,
  answers, and the export file exists.
- **The card:** the tool sets `CUDA_VISIBLE_DEVICES` itself from `--gpu-index`, so the index is the host's
  (`$CARD`), and `$X` supplies the PCI bus order. The option has no default: the tool refuses to run without it.
- **Proves:** the tool reads a real export at all (it has read none). Check its last line, "replays without a
  wait", before any number is believed.
- **Then, a Python change (no compile; tool T2):** in `pair_replays` of
  `scripts/bench/engine_speed/trace_split.py`, the kernels on a runner's stream between a TensorRT enqueue and
  the wait that ends it are taken as one call, grouped by launch correlation. Its test
  `test_a_kernel_outside_a_graph_is_reported_apart` changes with it. Which records a TensorRT enqueue leaves is
  read from this export: that is why the change could not be written before. Committed before S7.2.
- **Pass:** the tool's tests green; the detector's call on TensorRT shows card work, gaps and a host share.

**S7.2 M1: the three traced runs (E4).**

```bash
for plan in library_full only_ocr library_full_no_ocr; do
  $X $TRACE OP_FRAME_ENGINE_PRELOAD=<the models of the plan> \
      .venv/bin/python scripts/bench/nsys_photo.py --engine-binary $T/release/op-frame-engine \
      --loadgen-binary $BIN --plan-file $RESULTS/plans/$plan.json --list $RESULTS/lists/coco_0.3mp.txt \
      --model-dir $MODELS2 --out-dir $RESULTS/trace_full --in-flight 32 --photos 2000 \
      --duration 180 --gpu-index $CARD --name ${plan}_32
  .venv/bin/python scripts/bench/engine_speed/trace_split.py $RESULTS/trace_full/${plan}_32.nsys-rep --table
done
```

- **The duration is 180 s**: 60 parses, but leaves 25 s for loading the full plan's models.
- **Proves:** for the paced model (the text detector in the full plan) how wall time splits into card work, gaps
  between its kernels and host time. Node-level tracing adds time to every node: the **shares** are used, never
  the totals.
- **Decides `fam-trt-inflight`:** (a) card time near wall time: the card is full, the lane drops behind the
  kernel lanes. (b) gaps between nodes: other streams took turns, `fam-trt-inflight` goes first. (c) time after
  the last node: the host, the read path goes first. (d) each kernel's share ranks the kernel lanes of plan 34
  group 6 and says whether `fam-matmul-tune` runs or `PlanStore` is deleted. The arg-max share is read before
  and after S2.3 (trace the parent image's binary once for it).
- **Pass:** a split table exists for each run. **Record:** its reading, in words and our own shares, in the
  baseline file; the order in plan 34 section D is rewritten from it.

**S7.3 Pose on TensorRT (plan 34 E12, brought forward: the engine exists since S4.5).**

- **The engine:** `BENCH_MODELS` is `$MODELS2`, which holds the card 2 pose engine of S4.5. With any other
  folder `auto` serves pose on our kernels and both legs are the same. Read `op_frame_engine_model_executor`
  first in every leg: the A legs must say TensorRT for pose.
- **Commands:** `permodel_timing_device` has no pose test, so the kit is used. Legs A B B A; per leg
  `engine_up.sh up` (the B legs with `--env OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust`), then

```bash
$X scripts/bench/engine_speed/photo_rows.sh --tag pose_<leg> --loadgen $BIN --results $PRIV/pose \
    --lists $RESULTS/lists --plans $RESULTS/plans --thread-time \
    --row coco_0.3mp:only_pose:8 --row coco_0.3mp:only_pose:32 --row coco_0.3mp:detect_pose:32
```

  Then the same at FP32: every leg with `--env OP_FRAME_ENGINE_YOLO_PRECISION=fp32` (the FP32 engines are in
  `$MODELS2` since S4.5).
- **Proves:** the pose engine at three shapes serves, and how pose on TensorRT stands against our executor.
- **"Inside the precision bar" is measured by two things, not by this timing:** the answers of the A and B
  legs through `report.py compare -a ... -b ...` (boxes and key points of the shared photos inside the bars of
  the `native` profile; the compare prints the photos that differ), and the key-point evidence row below.
- **The key-point evidence row (tool T8):** COCO val2017 key-point accuracy of `yolo26_small_pose` at FP16
  against FP32, on the executor that serves it. One engine per arm, then the compare (gRPC 6901 and metrics
  6902 are the kit's ports):

```bash
for p in fp32 fp16; do
  $X scripts/bench/engine_speed/engine_up.sh up --env OP_FRAME_ENGINE_YOLO_PRECISION=$p
  $X .venv/bin/python scripts/bench/pose_precision_compare.py capture --root <COCO val2017 folder> \
      --annotations <person_keypoints_val2017.json> --url 127.0.0.1:6901 \
      --metrics-url http://127.0.0.1:6902/metrics --plan $RESULTS/plans/only_pose.json \
      --out $RESULTS/pose_ap/$p.jsonl
  scripts/bench/engine_speed/engine_up.sh down
done
.venv/bin/python scripts/bench/pose_precision_compare.py compare --annotations <person_keypoints_val2017.json> \
    --fp32 $RESULTS/pose_ap/fp32.jsonl --fp16 $RESULTS/pose_ap/fp16.jsonl --out $RESULTS/pose_ap/result.json
```

  Pass: exit 0 (FP16 keeps 0.99 of FP32's AP). Exit 1 is below the bar; exit 2 refuses arms that cannot be
  judged. **No code gate stops `auto` from serving an FP16 pose engine**, so this row is a condition for the
  branch entering a release.
- **Not yet possible: the row in `contracts/json/precision_accuracy.json`.** That contract knows the OCR
  networks only (`scripts/codegen/_precision_rows.py` `METRICS`;
  `engine/crates/frame_engine/src/models/accuracy.rs`, `enum Network` and `enum Metric`). A pose row needs a
  change of both, in Python and in Rust. Until then the result file of the compare is the evidence.
- **Record:** timing rows are paired (TensorRT against ours): `$PRIV` only, words in the tracked table.

**S7.4 M3: the gate test (E5).** The table path is the one inside the container: put the files in the model
folder and pass `/models/<file>.json`. `--card-name` must equal the CUDA driver's device name exactly.
`yolors tune --write` with no `--rule` reads no model, so the text detector's folder works.

```bash
$X $T/release/yolors tune $MODELS2/paddleocr_det_trt_uint8/1 --write $MODELS2/rule.json \
    --card-name "<name>" --compute-capability <major.minor>
$X $T/release/yolors tune $MODELS2/paddleocr_det_trt_uint8/1 --write $MODELS2/gate_apart.json --arm gate_apart \
    --card-name "<name>" --compute-capability <major.minor>
$X scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen $BIN --results $RESULTS \
    --lists $RESULTS/lists --plans $RESULTS/plans --thread-time \
    --common "--env OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=rust --env OP_FRAME_ENGINE_OCR_PRECISION=fp16 --env OP_FRAME_ENGINE_TILE_TABLE=/models/rule.json" \
    "gate_apart=--env OP_FRAME_ENGINE_TILE_TABLE=/models/gate_apart.json"
.venv/bin/python scripts/bench/engine_speed/report.py compare \
    -a $RESULTS/rows/photos_ab_gate_apart_r*a.jsonl -b $RESULTS/rows/photos_ab_gate_apart_r*b.jsonl
```

The two table files are written into the private model copy, never into an install's folder.

- **Proves:** whether the joined squeeze-excite gate cost the text detector its speed on our kernels.
- **Pass:** a verdict on `only_ocr`, and "same answers" over the shared photos.
- **Decides:** `faster` with the gate apart: card `fam-gate` is written and run. Otherwise the arm is deleted in
  one commit (`joined_gate`, the arm word, `--arm`).

**S7.5 M4: the tile test (E5).** First without a server, legs A B B A in one sitting, batches 2 and 4 included
because they share a bucket with 8. `yolors` defaults to device 0: **every line carries `$X`**, which shows the
process only the benchmark card.

```bash
PYTHONPATH=. .venv/bin/python scripts/research/detector_speed/input_pin.py --photos <COCO val2017 folder> \
    --count 16 --size 640 --out $SB/pin_640                       # writes pin_640.f32 and pin_640.npz; no card
$X $T/release/yolors tune $MODELS2/<model>/1 --rule narrow --write $SB/narrow_<model>.json \
    --card-name "<name>" --compute-capability <major.minor>
$X $T/release/yolors bench $MODELS2/<model>/1 --precision fp16 --batches 1,2,4,8,16 --inputs $SB/pin_640.f32
$X $T/release/yolors bench $MODELS2/<model>/1 --precision fp16 --batches 1,2,4,8,16 --inputs $SB/pin_640.f32 \
    --tiles $SB/narrow_<model>.json
```

Models: `yolo26_small_trt`, `yolov11_small_trt_end2end`, `yolo26_small_pose`. **The SCRFD leg of plan 34
cannot run as built:** `permodel_timing_device` takes no table and `tune` writes YOLO rows only. One table
covers one model at its manifest input size; a layer with no row falls back to the rule silently, so read the
tile-row count of the load (S1.3) in each leg. Then through the engine: the table files copied into
`$MODELS2` (the engine reads `/models/<file>.json`), and per leg `engine_up.sh up --env
OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust` (B legs add `--env OP_FRAME_ENGINE_TILE_TABLE=/models/<file>.json`),
then `$X ... photo_rows.sh --row coco_0.3mp:only_detect:8 --row coco_0.3mp:only_detect:32 --row
coco_0.3mp:only_pose:8 --row coco_0.3mp:only_pose:32`.

- **Decides, by the decision rule of block 6:** narrow is `faster` at batch 8 **and** at batch 16 on at least
  one model, and `slower` at no batch of any model (2 and 4 included): card `fam-tile-rule` runs. Narrow
  `faster` at only one of the two sizes, or `faster` at one and `slower` at another: no rule change; the case
  goes to the per-layer table of S7.6. Otherwise: the rule stays, and `--rule narrow` is deleted.

**S7.6 M5: the sweep, on each card model (E6).** Idle card.

```bash
$X  $T/release/yolors sweep $MODELS2/<model>/1 --out $SB/tiles_card2_<model>.json
$X1 $T/release/yolors sweep $MODELS1/<model>/1 --out $SB/tiles_card1_<model>.json
```

- **Proves:** the measured tile per layer and batch bucket. This is the first real run of `sweep`: it has never
  loaded on a card, and no device test covers it.
- **Pass:** the swept table is no slower than the rule on every model and batch beyond the spread
  (`yolors bench ... --tiles`), and the tool printed no warning for batch 2 or 4.
- **Decides:** plan 34 decision 8 (who writes the table on an install). Run each card's bench with the
  **other** card's table: if it is not `slower` than the card's own table on any model and batch, one table
  serves both and is shipped per compute capability. If it is `slower` anywhere, a table per card model is
  shipped, or the sweep runs at install: the owner chooses.

**S7.7 The narrow arg-max threshold, at 80 and at 256 classes.** The launcher takes the narrow entry up to
`ARGMAX_NARROW_MAX` (256), a starting value nobody measured.

- **Command (tool T6, compiled in S2.2):**
  `$X $C cargo bench -p gpu_nn --features kernels --bench argmax_speed`, then the same under `$X1`. It times the
  narrow entry and the block-per-row entry (`argmax_by_blocks`) for a detector's anchor count at 80 classes and
  at 256. The card test compares bytes, not time.
- **Proves:** at which class count the narrow entry stops winning.
- **Pass and decision:** the constant is set to the largest measured width where the narrow entry is faster
  beyond the spread at a detector's anchor count; if it loses at 80, the kernel is not used for detectors and
  the lane is reverted. The text recogniser (18,712 classes) must not move: `only_ocr` in M1 before and after.
- **Also:** A B B A between an image of the parent of S2.3 (built as the extra images of S4.1, suffix
  `speed-b-noargmax`) and `$TAG`, rows `--row coco_0.3mp:only_detect:32 --row coco_0.3mp:library_full:32`.

**S7.8 M6: each engine at batch 1, 2, 4, 8 (E7).**

```bash
$X OP_TRT_TEST_MODELS=$MODELS2 OP_TRT_TEST_PHOTOS=<folder of jpgs> OP_TRT_LIB_DIR=$TRT_LIB \
  OP_PERMODEL_BATCHES=1,2,4,8,16 $C cargo test --release -p frame_engine --features gpu-tests \
  --test permodel_timing_device -- --ignored --nocapture --test-threads=1 <test name>
```

Tests: `yolo_detector` (the YOLO11 detector), `yolo26_detector_both_executors`, `plate_detector`,
`scrfd`, `arcface`, `pe_image_336`, `pe_crop_224`, `plate_reader`, `ocr_detector`, `ocr_recogniser`. The batch
list is the environment choice of tool T7 (`OP_PERMODEL_BATCHES`): **no source is edited in the timing
sitting.** A model that does not allow 16 skips it. Also read `op_frame_engine_model_batch_rows` from the
full-plan row of S6.1.

- **Proves:** what batching gives each model. **Record:** a table of our own times per row and the preferred
  sizes it implies (the `ROW` lines of our executor are ours; the `CMP` lines and TensorRT `ROW` lines go to
  `$PRIV`). **Then:** the card of `fam-sizing` is written.

**S7.9 M7 and the executor rule: each family on each executor (E8; plan 35 section L, row 3).** Private rows.

Per family (`yolo`, `faces`, `pe`, `clip`, `plate`, `ocr`), the full plan with that family on our executor against
the full plan as `auto` serves it:

```bash
$X scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen $BIN --results $PRIV/exec \
    --lists $RESULTS/lists --plans $RESULTS/plans --thread-time \
    "yolo_rust=--env OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust"        # then faces, pe, clip, plate, ocr
.venv/bin/python scripts/bench/engine_speed/report.py compare \
    -a $PRIV/exec/rows/photos_ab_yolo_rust_r*a.jsonl -b $PRIV/exec/rows/photos_ab_yolo_rust_r*b.jsonl
```

`--lists` and `--plans` are required here: with `--results $PRIV/exec` alone the kit looks for its lists under
the private folder, finds none, prints `rows failed` and goes on. **Pass includes: no `rows failed` line, and
the row files exist and are not empty.**

The one-photo condition, per family, legs A B B A (per leg `engine_up.sh up`, the B legs with the family's
`--env`):

```bash
$X scripts/bench/engine_speed/photo_rows.sh --tag one_<family>_<leg> --loadgen $BIN --results $PRIV/exec \
    --lists $RESULTS/lists --plans $RESULTS/plans --row coco_0.3mp:library_full:1 --row coco_0.3mp:<the family's single plan>:1
```

and, per model, the timing test with both executors chosen by the environment (tool T7, no source edit):

```bash
$X OP_TRT_TEST_MODELS=$MODELS2 OP_TRT_TEST_PHOTOS=<folder of jpgs> OP_TRT_LIB_DIR=$TRT_LIB \
  OP_PERMODEL_BATCHES=1,8,16 OP_PERMODEL_EXECUTORS=both $C cargo test --release -p frame_engine --features gpu-tests \
  --test permodel_timing_device -- --ignored --nocapture --test-threads=1 <test name> > $PRIV/executor_rows_<test>.txt
```

- **The working rule (plan 35 section J, decision Q5):** there is **no fixed tolerance**. The faster executor
  serves a family, judged by the **full plan's wall time** (the `library_full` row). A tie, which is a
  difference inside twice the spread of the A legs, **goes to our kernels**. A pass whose A legs spread by more
  than 3 % gives **no verdict** and is run again. One photo with a person waiting (1 in flight) must not be
  slower beyond the spread on the chosen executor, or TensorRT stays. The family's accuracy bars hold on both,
  or nothing switches.
- **Not before:** S7.4 and S7.5 are judged. A comparison before them would understate our side.
- **Record:** `$PRIV` for every figure. The tracked table carries, per family and card: "TensorRT ahead", "ours
  ahead" or "within spread", and the batch range. `VERDICTS` in
  `engine/crates/frame_engine/src/models/executor.rs` changes only by a later commit with the owner's approval of
  the wording, never in this wave.

**S7.10 M8: the single-task plans and the several-tasks row (E9).** `photo_rows.sh` runs every single-task plan
(`only_pose`, `detect_pose`, `only_detect_yolo11`, `two_detectors`, `only_plate_reader`) in its full pass; they
came with S6.1. Added here: one engine with a detector, pose, the oriented model and the classifier of S4.3
loaded at once (the last two as tensor models from `$TASKS`, mounted with `--overlay`), reporting card memory
per model and photos per second of `detect_pose` beside them. No plan file exists for the two tensor models:
the row is run by the kit script of tool T11. The two folders of `$TASKS` need the `config.pbtxt` of S4.3.

```bash
export BENCH_IMAGE=op-local/openprocessor-frame-engine:$TAG
$X scripts/bench/engine_speed/tasks_row.sh --gpu $CARD --models $MODELS2 --tasks $TASKS --loadgen $BIN \
    --results $RESULTS --lists $RESULTS/lists --plan-file $RESULTS/plans/detect_pose.json
```

- **What it starts:** the plan's detector and pose model and the two task models, at 32 in flight, with one
  tensor call in flight on each task model (inputs of zeros; those answers are not judged). It removes its
  engine at the end.
- **Pass:** exit 0. It fails on a model that cannot be served or holds no card memory, a failed photo or call,
  or a task model with no call inside the window. The figures are in `$RESULTS/tasks/tasks/tasks_row.md`.

- **Decides, with numbers:** `fam-one-canvas` runs when `detect_pose` at 32 in flight is `slower` than
  `only_detect` at 32 by more than 10 % in photos per second **and** the resample stage timer accounts for at
  least half of that difference; otherwise it does not run. `fam-k-yolo11-tail` starts when the tail is above
  5 % of a batch in a trace of `only_detect_yolo11` (one more traced run as S7.2). The 10 % and the half are
  working lines: write the measured figures beside the decision.

### Block 8: half precision by measured rows

**S8.1 The mask branch at FP16 (E13).** Covered by S5.2 (`convt2_fp16_gpu`, the segment case of
`device_tasks_fp16_gpu`) and S5.3 (the real segment row at FP16).

- **Pass:** bit-exact against the host on integer data; inside the derived bound on real data; one image alone
  equals the same image in a batch bit for bit; the row inside the `fp16_checks` bars.

**S8.2 The two mask figures with no bar.** The FP16 segment judge measures `fp16.mask_iou_min` (the lowest mask
overlap of FP16 against FP32 over matched objects) and `fp16.mask_pixels_differing_max` and prints "no bar".

How the bar is set from the first rows (a working decision, open to the owner):

1. Run the real segment row twice on each card model. The two runs of one card must give equal figures; if not,
   the spread is written down and the looser value is used.
2. `mask_iou_min` becomes the lowest measured value, rounded down to two decimals. It may not be set under
   0.95, the box-overlap bar of the same profile: a measured value under 0.95 sets no bar and is reported as a
   finding.
3. `mask_pixels_differing_max` becomes the highest measured value, rounded up to two significant digits.
4. Both are entered in the `fp16_checks` of `scripts/bench/parity_gates.json` in one commit that names the
   rows, the cards and the photos. They are **regression floors**: they sit at what was measured, as the floors
   for large photos do in card J2. They do not claim accuracy. The accuracy bar of masks is E11 (the grid keeps
   0.99 of the PyTorch model's mask AP), which needs `fam-segment`.

**S8.3 FP16 text on TensorRT, by the product's path, on each card model (E14).** For each card (A6000, 3080 Ti):

```bash
.venv/bin/python scripts/bench/engine_speed/make_plans.py $RESULTS/plans                 # writes only_ocr.json
# per card: BENCH_GPU=$CARD BENCH_MODELS=$MODELS2 under $X; then BENCH_GPU=$TEST_CARD BENCH_MODELS=$MODELS1 under $X1
# $X scripts/bench/engine_speed/engine_up.sh up --env OP_FRAME_ENGINE_OCR_PRECISION=fp32
#     arms fp32_run1, fp32_run2, fp32_run3_reversed
# $X scripts/bench/engine_speed/engine_up.sh up --env OP_FRAME_ENGINE_OCR_PRECISION=fp16   (the FP16 text engines of S4.5)
#     arms fp16_run1, fp16_run2_reversed
.venv/bin/python scripts/bench/ocr_precision_run.py --root <photos> --url <host:port> --plan $RESULTS/plans/only_ocr.json \
    --list <set>.txt --out <run>/answers/<arm>/<set>.jsonl [--reverse]
.venv/bin/python scripts/bench/ocr_precision_compare.py --run <run> --coco-text COCO_Text.json --textocr TextOCR_0.1_val.json
.venv/bin/python scripts/bench/ocr_precision_rows.py --summary <run>/results/summary.json --det-model <det folder> \
    --rec-model <rec folder> --executor tensorrt --card '<card name>' --card-class sm86 \
    --metrics-before <file> --metrics-after <file> --dataset-file cocotext400=<f> --dataset-file textocr400=<f> \
    --dataset-file coco200=<f> --dataset-file large=<f> --tool-commit <sha> --measured-on <date> --out rows.json
```

Sets: `cocotext400` and `textocr400` (true text), `coco200` and `large` (agreement). The FP16 engine's metrics
page is saved before and after its arms. The old `summary.json` of 24 Dec is refused by the new tool (a field
is missing), so the comparison is run again.

- **Pass (the bars of card J2, all of them, on every card):** each of the four scores at least 0.99 of FP32 on
  both truth sets; lines found at least 0.99 pooled and 0.985 per set; on the large photos identical text at
  least 0.95 of sure lines and 0.90 of all; at most 1 false line per 100 photos; FP16 overflow 0.
- **Then, one commit:** each `rows.json` alone in a folder under `docs/benchmarks/precision_accuracy/`, the
  folder added to `MEASUREMENTS` in `scripts/codegen/precision_accuracy_contract.py`, the contract regenerated,
  and the `tensorrt` values of both text networks set to `evidence` in `engine/kernels/precision_bars.toml` and
  in `AUTO_TABLE` (`engine/crates/frame_engine/src/models/rows_precision.rs`). Both networks were measured
  together: switch both or neither. The tests that assert today's state change in the same commit (the lane
  listed them: the auto-table tests on both sides, the entry count 8, the committed-table half of the `needed`
  test, the two `..._served_from_its_fp32_engine_under_auto` device tests).
- **A miss on any card** leaves the value `fp32`. The rows are still recorded as measured.
- **These rows are our own FP16 against our own FP32 on one executor.** They pair no executors and may be
  tracked.

**S8.4 FP16 text on our own executor (M9, E10).** The same commands with
`--env OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=rust` on the engine and `--executor rust` in the rows tool.

- **Pass and decision:** as S8.3, for the `rust` values of the table. Only if every bar holds.

### Block 9: the shared-engine rows of plan 35, and file in to rows out

**S9.1 File in to rows in the database.** The measure the owner named. A test stack under its own compose
project name (`docker/test/compose.built.yml`, `OP_TEST_IMAGE_TAG=$TAG`, then `$REL` for the release arm), its
engine on card 2. Two commands per arm: the full plan, and the detection-only plan made by skipping stages.

```bash
SUITE="$X .venv/bin/python scripts/bench/baseline_suite.py --phases env,ingest --manifest <public manifest> \
    --images <images> --project <compose project name> --api-url <test stack API> \
    --engine-metrics-url <test stack engine metrics> --source-map <host dir>=<container dir> \
    --gpu $CARD --reps 3 <the API key option of the suite>"
$SUITE --out $RESULTS/suite_full_<arm>.json
$SUITE --out $RESULTS/suite_detect_<arm>.json --skip <stage> --skip <stage> ...
```

- **The options, read in the source:** `--gpu` defaults to 0 and must be given. `--project` is the compose
  project name. `--reps` makes the fresh projects. `--skip STAGE` (repeatable) turns a stage off: the
  detection-only plan is the second run with every stage but detection skipped. **Not verified:** the stage
  names that equal the detection-only plan of plan 35 section I; read `--help` (preflight P10) and write the
  list here.
- **Proves:** wall time through the API and the database for both plans, on the release images and on the
  branch images.
- **Pass:** the branch arm is not `slower` than the release arm: with three repetitions a side, the difference
  is outside twice the spread of the release arm's repetitions, or it is a tie. The stage timers say where the
  time is.
- **Record:** baseline file, "After each wave".

**S9.2 One idle engine, two busy engines and one interactive call, and one image per call (plan 35 section L,
rows 5 and 6; the row "forty calls").** The steps are written once, in
[plan 37](37_shared_service_phase0_cards.md) section I, and are run from there exactly as written: row 5 (the
memory of one idle engine process with no model), row 6 (this engine busy beside another busy engine, with one
interactive call meanwhile, including its step with the real neighbour) and the row "forty calls" (one image
per call against a client-side batch). Each row runs on both kinds of card. Every GPU command there takes the
card prefix of section 2 of this file, and its results go under `$RESULTS/rows/`.

- **Proves:** what a second engine process costs on a card, what a person's single call costs while two
  engines are busy, and whether one image per call loses against a client-side batch.
- **Pass:** each row's own pass line in plan 37 section I. A row with no limit to meet passes when its figures
  exist and two runs of it agree within the spread that section states.
- **Record:** the baseline file, in the rows plan 35 section L names. The card lease design of plan 37 is not
  frozen until these rows are there, and for row 6 not before its step with the real neighbour has run.
- **On red:** a finding for plan 35 phase 1 (queue classes) or phase 4 (the lease); it stops nothing in this
  wave.

**S9.3 From a forced exit to the first answer, and the real path after a device fault (plan 35 section L, row 7;
tool T12).** Run rows 7a and 7b of [plan 37](37_shared_service_phase0_cards.md) section I as written there,
per executor setting (`auto`, and every family on `rust`).

Row 7a is the kit script, once per setting, each with its own `--tag`; the results are paired, so they go to
`$PRIV`:

```bash
export BENCH_IMAGE=op-local/openprocessor-frame-engine:$TAG
$X scripts/bench/engine_speed/restart_time.sh --tag auto --gpu $CARD --loadgen $BIN --results $PRIV/restart \
    --list $RESULTS/lists/coco_0.3mp.txt --plan-file $RESULTS/plans/library_full.json
$X scripts/bench/engine_speed/restart_time.sh --tag rust --env OP_FRAME_ENGINE_EXECUTOR=rust \
    <the same other options>
```

- **What it does:** five repeats of kill, `docker start` and one photo after another until one is answered, with
  the bulk load at 32 in flight. Each line brackets the first answer (`last_miss_s`, `first_answer_s`), about the
  probe's one second apart. It exits 1 and names a repeat with no answer in time, a bulk load
  that ended before the first answer (`--bulk-s`) or a bulk call that hung.
- **A model off the start list:** `--on-demand MODEL=PLAN.json` (with `--env OP_FRAME_ENGINE_PRELOAD=...` to
  leave it off) times it to its answer and asks `ready`. With the kit's start list there is none, and full
  residency is the first answer.
- **Two points row 7a left open, read in `commands.rs` of the load client:** it does exit non-zero when nothing
  is answered and `--allow-failures` is not given, and it refuses `--warmup-s 0`, so the probe uses 0.001.

- **Pass:** the runs of each setting exist and agree within the spread plan 37 states; a setting whose runs
  spread more is run again. There is no limit to meet: this row is an input to the verdict, not a gate.
- **How it is used:** for a family that is a tie in S7.9, the executor that reaches full residency sooner by
  more than twice the spread of its runs is noted beside the verdict. It can reverse the tie rule only by the
  owner's word.
- **Record:** a row that pairs the two executors goes to `$PRIV`.

### Block 10: the routes on a test stack (E16)

Order: classify (J5, merged), oriented boxes (J7, merged in S1.2). Segment (J6) is not written. The stack runs
under its own compose project name with `OP_SECRETS_DIR` set to the main checkout's folder and
`OP_TEST_IMAGE_TAG=$TAG`. The task models come from `$TASKS`, **each with the `config.pbtxt` and `labels.txt`
made by hand in S4.3**, copied into the stack's model folder: the API refuses the stage without them.

**Before the stack, the database tests the lanes never ran:**

```bash
printf '%s\n' tests/db/test_classify_stage_migration.py tests/db/test_classify_opinion_write.py \
    tests/db/test_rerun_plans.py tests/db/test_rerun_reads_site_plans.py tests/db/test_absent_analysis_plans.py \
    tests/db/test_obb_stage_migration.py tests/db/test_attach.py tests/db/test_import_record.py \
    tests/db/test_combine_record.py tests/db/test_migrations.py > $SB/db_files.txt
$LOCK shared 3600 scripts/test/db_tier.sh --files $SB/db_files.txt
```

- **Pass:** green; one Alembic head. `test_obb_stage_migration.py` arrives with the merge of S1.2 (its
  `VALIDATE` in autocommit has run on no database); the combine test covers a held item.
- **Pass of the stack:** each route's "proof with the stack running" of its card: a COCO sample for classify
  (suggestions shown, a detector's class kept, the reprocess scope, one photo whose detector was refused), a
  public aerial sample for oriented boxes (the model's answer inside the `native` bars, the crop page draws
  the rotated box). Stored processing choices are read after the upgrade. The pages are opened in a browser at
  desktop width and at 430 px. Detect rows are not `slower` with the stage off.

### Block 11: close the wave

1. Every result table is written into `33_engine_speed_baseline.md` ("Quiet host", "After each wave"), each with
   its commit, card and load average. Paired figures stay in `$PRIV`.
2. Section 8 of this file is walked: each row gets its verdict, and each decision its next step. Plan 34 section D
   is rewritten as the new order.
3. `CHANGELOG.md` gets the entries of the wave that are still missing.
4. Cleanup in the same turn: benchmark containers and volumes of this wave, the throwaway worktrees and their
   branches, `cargo clean` of `$T`, scratch under `.claude/tmp/`. Local images stay until the owner says.
5. One line: what was removed and the free space after.

## 5. If the window is short

The blocks are ordered so that a cut at any block boundary leaves a true state. The smallest useful sitting is
blocks 1 to 5 (everything compiled, merged and proven on a card, no speed). The next is block 6 (the baseline).
Blocks 7 to 9 can each be run alone after block 6. Block 10 needs only blocks 1, 3, 4 and 5.

## 6. What a red means, in one table

| Red | Goes back to | The wave |
|---|---|---|
| S1.x, S2.x compile or host test | that lane | stops for that lane; kernel lanes may fail without stopping blocks 3 to 10 |
| S3.1 host gates | the lane that owns the file | stops |
| S5.1 first capture test | `speed-ocr` | stops: no speed row is believed |
| S5.1 a pinned case | card J3 | goes on; J3 is coded and E15 follows |
| S5.2 a golden or parity test moved | the lane whose merge moved it | stops |
| S5.3 a bar missed | the lane of that model | goes on for other families; that family gets no speed verdict |
| S5.5 charge under the measurement | the charge table | rows of that model wait for the correction |
| S6.1 a row slower beyond the spread | the merge that caused it | goes on, the merge is named |
| S6.4 a batching change loses | that change is reverted; the batcher change only after the idle launch | goes on with the new image |
| A kit step prints `rows failed` | the step is not done, whatever its exit code | that step is run again |
| A pass spreads over 3 % | nobody | that pass gives no verdict and is run again |

## 7. Steps of the older plans, and where they are here

| Older name | Here |
|---|---|
| Plan 33 section 6, step 1 (host gates) | S3.1 |
| Plan 33 section 6, step 2 (the card) | S5.2 |
| Plan 33 section 6, step 3 (image, baseline rows, with and without the batcher) | S4.1, S6.1, S6.4, S6.7 |
| Plan 33 wave 0 (settings), on a quiet host | S6.3 |
| E0a, E15 | S5.1 |
| E0b | S5.4 |
| E0c; plan 35 L rows 2 and 5 | S5.5 |
| E0d; plan 35 L row 1 | S6.1 |
| E0e | S4.3, S4.4 |
| E1 | S2.1 to S2.7 |
| E2 | S5.2 |
| E3 | S5.3 |
| E4, M1 | S7.1, S7.2 |
| E5, M3, M4 | S7.4, S7.5 |
| E6, M5 | S7.6 |
| E7, M6 | S7.8 |
| E8, M7; plan 35 L row 3 | S7.9 |
| E9, M8 | S6.1, S6.4, S7.10 |
| E10, M2, M9 | S6.5, S8.4 |
| E11 | not in this wave (needs `fam-segment`) |
| E12 | S4.5, S7.3 for pose; the other wave 4 engines are cold batch |
| E13 | S8.1, S8.2 |
| E14 | S8.3 |
| E16 | block 10 |
| E17 | S6.6 |
| Plan 35 L row 4 | S5.1 |
| Plan 35 L rows 5, 6 and 7, and the row "forty calls" of plan 37 | S9.2, S9.3 |

## 8. What is waiting on a stage B row

| Waiting | The step that makes the row | What is decided or coded next |
|---|---|---|
| Whether anything of wave 1 is right on a card | S5.1, S5.2 | Every later row. A red goes back to one lane |
| Whether wave 1 made anything faster | S6.1 | The order of plan 33 wave 2 |
| The batcher change, the idle launch | S6.4 | Each stays or is reverted |
| `OP_FRAME_ENGINE_WAIT` default (plan 34 decision 10) | S6.5 | `block` becomes the default, or `auto` stays |
| Card J4, the event line for video | S6.6 | Coded only if the video threads run inside the two waits |
| Card J3, pinned frees behind the gate | S5.1 | Coded only if a pinned case fails; then its cost row |
| `fam-trt-inflight`: first of wave 2, or behind the kernel lanes | S7.2 | Its four parts are coded in that place |
| `fam-matmul-tune`, or deleting `PlanStore` | S7.2 | One of the two |
| The kernel lanes `fam-k-epilogue`, `fam-k-staged` | S7.2 | Each gets its card when its share is above the line of plan 34 group 6 |
| `fam-gate` | S7.4 | Card written and run, or the arm deleted |
| `fam-tile-rule` | S7.5 | Runs, or `--rule narrow` is deleted |
| Who writes the tile table on an install (decision 8) | S7.6 | One table per card model shipped, or a sweep at install |
| `ARGMAX_NARROW_MAX` | S7.7 | The constant is set, or the kernel is not used for detectors |
| Preferred batch sizes, `fam-sizing`, `speed-contexts` | S7.8 | The card of `fam-sizing` is written |
| The verdict per family (decision 7, plan 35 Q5) | S7.9, S9.3 | A later commit changes `VERDICTS`, with the owner's approval of the wording |
| `fam-one-canvas`, `fam-k-yolo11-tail` | S7.10 | Each runs only if its row shows the cost |
| Pose on TensorRT may enter a release | S4.5, S7.3 | `pose_precision_compare.py compare` exits 0 (the contract cannot hold the row yet); a failed build is fixed or the cold batch makes it a warning |
| The memory charge per model (decision 11) | S5.5 | The charge is corrected; a refusal of a plan that runs today goes to the owner |
| The two mask bars at FP16 | S8.2 | Entered in `parity_gates.json` |
| FP16 text on TensorRT | S8.3 | The `tensorrt` values become `evidence`, or stay `fp32` |
| FP16 text on our executor | S8.4 | The `rust` values become `evidence`, or stay `fp32` |
| `fam-gelu` and the text kernels | S7.4, S8.4, S7.9 | Only if our executor stays in play for text |
| The text detector's input size, box vectors, a second card (plan 33 section 2) | S7.2 | The owner's levers, if the card is full of model work |
| Whether the detection cut is unchanged, so the pose export may enter a release | S4.4 | The cold batch may be scheduled |
| `fam-segment`, the segment route J6, E11 | S2.7 | `fam-segment` is coded on the built kernel; E11 in the next sitting |
| The TensorRT forms of oriented boxes, classify, segment (`fam-roles-tasks`) | S4.3, the cold batch | Their engines are built in the engine-build sitting of the cold batch |
| The video memory charge left out of `speed-video` | S5.5, the video rows of S6.1 | A larger cap, fewer default slots, or the documented under-count: the owner |
| Plan 35 phases 1 and later | S5.5, S6.1, S7.9, S9.1 to S9.3 | No lane of plan 35 starts before these rows |
| Whether the smaller permit of `speed-admit` holds under 20 MP photos at 32 and 64 in flight | S6.7 | The permit stays, or the charge is corrected |
| The interactive p99 limit of plan 35 section L, row 6 | S9.2 | The measured ratio sets the number in plan 35 |
| The routes enter a release | block 10 | The owner |

## 9. Where this file corrects an older text

| Older text | What is right | Corrected |
|---|---|---|
| Plan 34 section A and M7: paired rows go to a folder under the private notes | They go to `artifacts_local/engine_speed/private_rows/`, which git ignores | plan 34, both places |
| Plan 34 E1: the kernel lanes run after the host gates of the merged tree | They are built and merged first (block 2), so the host gates (S3.1) run once on the tree that holds them | plan 34, E1 |
| Plan 34 E2: lists `trunk_launch_streams` and `shared_canvas_device` | Those lanes are not written; the files do not exist | plan 34, E2 |
| Plan 34 M4: SCRFD through `permodel_timing_device` | That leg cannot run as built | plan 34, M4 |
| Plan 34 M3, M4: `settings_ab.sh` for `only_detect` and `only_pose` | The short set holds neither plan: `engine_up.sh` and `photo_rows.sh` per leg | here, S7.3 and S7.5 |
| Plan 34 E11: the mask bar in this wave | It needs `fam-segment` and a script that is not written | here, section 3 |
| Plan 33 section 6: "the kit ... steps 5 to 8" with a tag `wave1` | The same steps, with the tags and the two extra images of S4.1 | plan 33, one line |
| Plan 33 section 6: "the batcher commit reverted in a second image", and section 5 "each can be reverted alone" | The batcher change cannot be reverted alone: the idle launch sits on it. Revert the idle launch, then the batcher change (S4.1, S6.4) | plan 33, both places |
| Plan 34 M7 and `12` section B: edit `yolo26_detector_native_only` in the timing sitting | The choice is an environment setting made before the host gates (S1.5) | here |
| Plan 34 E12: the pose engine waits for wave 4 | The Rust half is merged and installs ask for the engine now: it is built in S4.5 | plan 34, E12 |

# Plan 36: the stage B runbook (the heavy wave as one ordered list)

> **Status:** runbook, written 26 Dec 2026 on the branch `int/engine-speed` at `fa2c0d18cf`. Nothing in it has
> been run. It gathers the stage B work of [plan 33](33_engine_speed_plan.md) section 6,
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

## 2. Before the wave starts

### 2.1 The host

1. The other project on the host says it is done, or sends its start message for a window it gives us. Read the
   messages first. Do not start on a guess.
2. Take the host lock for every heavy step with the wrapper, never with a plain `flock`:
   `artifacts_local/speed_1113/tools/oplock.sh shared|exclusive <max-wait-s> <command...>` (from the main
   checkout). `shared` is for builds and tests. `exclusive` is for every timed row. One hold stays under about
   10 minutes where the step allows it, so a long pass is run row by row. A return code of 75 is a lock timeout,
   not a failure of the step.
3. `uptime`: a timed row starts only with a load average under 4. A higher load is written beside the row and the
   row is not used for a verdict.

### 2.2 The cards

| Card | Used for |
|---|---|
| Card 1 (RTX 3080 Ti, 12 GB) | The device test tier by default (`scripts/test/gpu_device_tests.sh` uses card 1). The second card model of M5 and E14 |
| Card 2 (RTX A6000, 48 GB) | Every benchmark row of the baseline, so the rows compare with 24 Dec. Engine builds for the benchmark engines |
| Card 0 (RTX A6000) | Only with the agreement of the session that owns it |

`nvidia-smi` must show the card empty before a step uses it. Cards are named by PCI bus order
(`CUDA_DEVICE_ORDER=PCI_BUS_ID`). TensorRT engines are tied to the card they were built on, so each card has its
own engines.

### 2.3 Disk

- At least 250 GB free on the build disk before the wave. Under 150 GB free: no new build.
- The shared build folder is cleaned (`cargo clean`) when it passes 60 GB, and at the end.
- Clean up at once when the build disk passes 85 % used.
- Docker images of this wave carry local-only tags (`op-local/...:speed-b`). They are never pushed.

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

Steps of this runbook that **build engines** use the export code as it is merged, into folders of this branch's
own. They change no export file. The steps that belong to the cold batch are marked **[cold batch]** and are not
run in this wave: they are listed so nobody runs them by accident.

### 2.5 Words used in the commands

```bash
W=<the worktree of int/engine-speed>          # every command runs from here unless a step names another worktree
T=<the one shared cargo build folder>         # the same folder for every compile of the wave
C="nice -n 19 env RUSTC_WRAPPER= CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8 CARGO_TARGET_DIR=$T scripts/dev/native_cargo.sh"
LOCK="<main checkout>/artifacts_local/speed_1113/tools/oplock.sh"
ENVF=<main checkout>/scripts/test/test_inputs.env      # git-ignored; scripts/test/test_inputs.env.example names each key
CARD=2                                                 # the benchmark card
RESULTS=artifacts_local/reports/engine_stage_b_$(date +%F)
PRIV=artifacts_local/engine_speed/private_rows
TASKS=artifacts_local/engine_speed/task_models          # converted classify, segment and oriented-box models
BIN=$T/release/op-fe-loadgen
```

`CARGO_BUILD_JOBS=8` is the stage A share. On the free host of stage B it may be raised to the core count, in
`$C` only. Every pass in a worktree **touches the files that differ from the tree built last** before its first
build (`git diff --name-only <last built commit>` plus the untracked files): worktrees share `$T`, and cargo
judges freshness by file time.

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
| the release-branch fix worktree `fix-release-engine-stop` | The fix "report only the branches a plan asks for" for the release branch | Rust, to be compiled in one pass. It is not for `int/engine-speed`, which has the fix already (`7a16963fab`). Its merge into the release branch is the owner's |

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

Then the ten planted faults still owed (each: plant, run the named tests, see red, restore, compare the file
with its saved copy): rounding guard removed, square not reduced, pad not subtracted, angle changed, corner
order, empty box kept, sliver kept, non-finite kept, equal boxes merged, a stopped plan reports branches nobody
asked for. Then five commits with the hooks on: the client's read; the branch with wire and clock stage; the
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
cd $W && nice -n 19 env RUSTC_WRAPPER= CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8 CARGO_TARGET_DIR=$T \
    git merge --no-ff lane/fam-route-obb          # in the background, never under `timeout`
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
- **Pass:** all exit 0. The feature list of the second clippy line is the one the three lint sites need; if a
  crate has another device feature name, use it (not verified for `vit_rs`). The exact rule passes with its one
  row carrying `planned_in`, because the mask kernel is not in the manifest yet.
- **Then:** commit by concern, hooks on, and merge with `--no-ff` as in S1.2. Remove worktree and branch.
- **On red:** the lane's own least-sure list is the place to look: pedantic lints in
  `engine/xtask/src/kernels/exact.rs`, the count of exactly 2 in the `dual.rs` test.

**S1.4 The release-branch engine fix.** In its own worktree, on its own base. Not merged into the speed branch.

```bash
cd <worktrees>/fix-release-engine-stop && git status --short      # if empty, the fix is not written yet: skip
$C cargo fmt --all -- --check
$C cargo clippy --workspace --all-targets --locked -- -D warnings
$C cargo nextest run --locked -p frame_engine -p op_engine_client
```

- **Proves:** a plan without `face_embed` no longer gets `face_embed: dependency_failed` when the face model call
  fails, so ingest keeps the photo as it is meant to.
- **Pass:** the three tests of the fix were seen red on the old code and are green. One commit, hooks on.
- **Record:** nothing tracked on this branch. The merge into the release branch waits for the owner.
- **Note:** this compiles another base in `$T`. The next build of the speed branch rebuilds what differs.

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

**S2.2 Narrow arg-max: compile, card test, planted faults.** The coordinator adds to
`engine/crates/gpu_nn/Cargo.toml`: `[[test]] name = "argmax_narrow_gpu"`, `required-features = ["kernels"]`.

```bash
$C cargo fmt --all && $C cargo clippy --workspace --all-targets --locked -- -D warnings
$C cargo nextest run --locked -p gpu_nn
$LOCK shared 3600 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 \
    $C cargo test -p gpu_nn --features kernels --test argmax_narrow_gpu -- --ignored --nocapture --test-threads=1
$LOCK shared 3600 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 \
    $C cargo test -p gpu_nn --features kernels --test gpu -- norm --ignored --nocapture --test-threads=1
```

- **Proves:** on the card the narrow entry writes the bytes of the block-per-row entry for 1, 2, 7, 80, 255, 256
  and 257 classes (`the_narrow_arg_max_writes_the_bytes_of_the_block_per_row_entry`), and a one-class decode
  gives the host rows (`a_one_class_decode_on_the_card_gives_the_host_rows`).
- **Pass:** green. Then each test is seen red once with a planted fault and the compiler cache off: `>=` for `>`
  in the scan (ties), the NaN key dropped.
- **Record:** the lane's hand-back; plan 34 section D.

**S2.3 Narrow arg-max: one commit, one merge.** One commit holds the kernel source, the PTX, the cubins, the
manifest hashes, the launcher, the callers and the tests. Hooks on. Merge with `--no-ff`. Then, in a small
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
$LOCK shared 3600 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 \
    $C cargo test -p gpu_nn --features kernels --test gpu -- segpose --ignored --nocapture --test-threads=1
```

- **Proves:** `the_mask_grid_is_the_reference_byte_for_byte` (seven synthetic cases, both fixtures, random maps,
  padded strides, 600 rows, boxes outside the image) and
  `the_mask_grid_queues_nothing_for_no_pair_and_refuses_what_does_not_fit`.
- **Pass:** green, then red once for each planted fault with the cache off: the `l01` and `l10` taps exchanged,
  the channel sum descending, the clamp dropped, `>=` for `>`.

**S2.7 Mask grid: one commit, one merge.** As S2.3. After it `fam-segment` may be coded (not blind, plan 34 group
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
.venv/bin/python -m pytest tests/native/ -q --no-cov -m native
make contracts-check
.venv/bin/python scripts/docs/build_roadmap.py
.venv/bin/pre-commit run --all-files
.venv/bin/pre-commit run --all-files --hook-stage pre-push
```

- **Proves:** the merged tree is whole: every lane together, contracts in step, one Alembic head, docs in step.
- **Pass:** all exit 0. **On red:** back to the lane that owns the file. Nothing below runs on a red tree.
- **Record:** the head commit of the green tree is written at the top of the results folder. Every later row
  names it.

**S3.2 The release binaries and the device archive.**

```bash
$C cargo build --release -p frame_engine_loadgen -p frame_engine
$C cargo build --release -p yolors --features kernels          # `yolors bench` and `sweep` need the kernels
scripts/test/gpu_device_tests.sh --build-archive --archive $T/gpu-device.tar.zst
```

- **Proves:** the load client (`op-fe-loadgen/2`) and the host engine binary exist for the kit and for the
  traced runs; every device test compiles once, with every device feature.
- **Pass:** exit 0, `$BIN engine --help` lists `--answers-out`.

### Block 4: models and engines the wave needs

**S4.1 The three task models, converted by hand (E0e).** Their recipes are cold batch and are not merged. The
three public checkpoints (`yolo26s-cls.pt`, `yolo26s-seg.pt`, `yolo26s-obb.pt`) are downloaded once from the
publisher into the cache folder of the export image's checkpoints.

```bash
# in the export image, from export/ (the image `scripts/test/build_test_engines.sh` uses)
python -m weights.yolo convert yolo26s-cls.pt --out $TASKS/yolo26_small_cls/1 --name yolo26_small_cls --source-url <publisher URL>
python -m weights.yolo convert yolo26s-seg.pt --out $TASKS/yolo26_small_seg/1 --name yolo26_small_seg --source-url <publisher URL>
python -m weights.yolo convert yolo26s-obb.pt --out $TASKS/yolo26_small_obb/1 --name yolo26_small_obb --source-url <publisher URL>
```

- **Proves:** the converter writes and verifies each folder (`model.json`, `model.safetensors`) against its
  source.
- **Pass:** three folders exist and `convert` exited 0. The classifier folder gets a `labels.txt` in the class
  order of `model.json`.
- **Then, in `$ENVF`:** `OP_CLS_TEST_MODEL_DIR=$TASKS/yolo26_small_cls/1`,
  `OP_OBB_TEST_MODEL_DIR=$TASKS/yolo26_small_obb/1`; the three checkpoints added to the list of
  `OP_PARITY_SOURCES` and the three folders to `OP_PARITY_MODELS`.
- **Nothing in the release's model cache is touched.**

**S4.2 The detection cut is unchanged (E0e, second half).** Each shipped detector is exported once with the
merged export code into a scratch folder, and the SHA-256 of its cut graph is compared with `onnx_sha256` in the
installed `engine.json` of the same model.

- **Proves:** the pose change of the export left every detector's cut byte-identical, so no installed detect
  engine goes stale.
- **Pass:** equal for every shipped detector. **On red:** the export half of `fam-roles` is not fit for a
  release branch; report, do not edit `export/` here.
- **Also run here:** the export tests that need the export image and were never run,
  `tests/export/test_onnx_cut.py` (with `-m export -k pose_export` for the pose case),
  `tests/export/test_build_engines.py`, `tests/export/test_engine_model_cache.py`,
  `tests/export/test_yolo_converter.py`.

**S4.3 The local images of the branch.**

```bash
docker build -f docker/frame-engine/Dockerfile --build-context contracts_json=contracts/json \
    -t op-local/openprocessor-frame-engine:speed-b .
```

The export image is built with the same tag the way `scripts/test/build_test_engines.sh` expects it (its header
names both images).

- **Proves:** the branch builds into the image the kit and the engine builds run.
- **Pass:** exit 0. **Record:** the image id beside the head commit in the results folder.
- **Two more images, for the with-and-without rows of S6.4:** the same build on a tree with the batcher change
  `b5a5bfab37` reverted (tag `speed-b-nobatcher`), and on a tree with the idle-launch change `132fb5aba7`
  reverted (tag `speed-b-noidle`). Each is a throwaway worktree, removed after its build.

**S4.4 The test engines, per card, pose included.**

```bash
scripts/test/build_test_engines.sh --card 1 --tag speed-b --models <test model repository> --cache <cache>
scripts/test/build_test_engines.sh --card 2 --tag speed-b --models <test model repository> --cache <cache>
```

- **Proves:** an install's engine step works on this branch for every family, and now builds
  `yolo26_small_pose` (the Rust half of `fam-roles` asks for it).
- **Pass:** exit 0 on an idle card; `op-frame-engine engines check` reports every engine current. The pose engine
  exists at 640 x 640, 384 x 640 and 640 x 384. **A failed pose build fails this step, as it fails an install:**
  that is the gate before the branch may enter a release.
- **FP32 pose engines:** the script asks twice (default settings, and the text networks at FP16). The FP32 pose
  engine of S7.2 needs a third request with `OP_FRAME_ENGINE_YOLO_PRECISION=fp32`. The script has no option for
  it: run its own `needed` and build lines by hand with that setting, into a private copy of the pose folder.
- **Time:** an install's notes give about an hour for the full set on a first build
  (`docs/releases/v0.8.0.md`). Not measured for this branch.
- **Record:** build time and disk size of the pose engines, and of the two FP16 text engines, for the upgrade
  notes draft (plan 34, E14).

**S4.5 Private FP16 text engines.** The copies made on 24 Dec are kept under
`artifacts_local/engine_speed/ocr_fp16` (card 2 only). For card 1 the same two engines are built into a second
private copy. No install folder is changed.

### Block 5: the card, correctness before any speed

**S5.1 The capture tests under real loads (E0a).** Several runs, before any speed row of wave 1 is believed.

```bash
for i in 1 2 3 4 5; do
  $LOCK shared 3600 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 \
    $C cargo test -p gpu_nn --features kernels --test gpu -- trunk_captures --ignored --nocapture --test-threads=1
done
$LOCK shared 3600 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 \
    $C cargo test -p gpu_nn --features kernels --test gpu -- capture_isolation --nocapture --test-threads=1
```

- **Proves:** a graph capture is not broken by another model that serves and loads beside it
  (`a_one_batch_session_captures_while_another_model_serves_and_loads`), nor by a pinned block freed on another
  thread (`a_pinned_block_freed_while_another_thread_captures_does_not_break_it`). The three tests of
  `capture_isolation.rs` are not `#[ignore]`d, so the device tier never selects them: they are run here by name.
- **Before the run (small, written in block 1 if not there):** the second case of plan 34 card J3, a dropped
  `PinnedBuf` beside a capture. Not written yet on 26 Dec.
- **Pass:** green in every run, and equal answer digests between runs.
- **On red of a pinned case:** card J3 (`fam-pinned-free-gate`) is coded; E15 then measures its cost. On red of
  the first test: stop. Wave 1's capture-while-serving is wrong and no speed row may be believed.

**S5.2 The whole device tier (plan 33 step 2, plan 34 E2).**

```bash
$LOCK shared 3600 scripts/test/gpu_device_tests.sh --gpu 1 --env-file $ENVF --archive $T/gpu-device.tar.zst
```

- **Proves:** every golden, parity and device test on the merged tree, on one card with nothing else on it. New
  or changed in this wave, and never run before:

| Lane | Device test | What else to look at |
|---|---|---|
| `speed-runtime` | `frame_engine` `wait_mode_device` (the driver takes every wait mode) | goldens and parity tests with the batcher change in |
| `speed-crops` | `gpu_frame` `frame_pool_device` (an ordered upload keeps its bytes) | crop goldens; the lifetime of the upload's source |
| `speed-admit` | none new | that no branch writes more scratch after the decode than the charge; refusals on a 20 MP row at 32 and 64 in flight |
| `speed-ocr` | first-pass and best-class tests of the TensorRT trunk; five capture tests of the review | text goldens unchanged |
| `speed-video` | the event-order and sink tests of `gpu_frame` and `gpu_video` | tracker goldens |
| `fam-tiles`, `fam-tiles-engine` | `yolors` `device_tile_table_gpu`; `frame_engine` `tile_table_device` | the second proves equal bytes, not that the table reached the launches: the tile-row count of S1.3 does |
| `fam-task-fp16` | `yolors` `device_tasks_fp16_gpu` (pose, oriented, classify at FP16; segment and pose of YOLO11 at FP32) | the box tolerance of the widened YOLO11 fixtures may be tight |
| `fam-seg-fp16` | `gpu_nn` `convt2_fp16_gpu` (two groups; the four one-group launches give the same bytes); the segment case in `device_tasks_fp16_gpu` | if the two-group launch fails on the card, the fallback is four launches |
| `fam-waits` | `wait_mode_device` `a_detector_call_on_the_rust_executor_waits_for_the_card_once`; `gpu_nn` `a_call_waits_for_the_card_once_whichever_read_ends_it` | |
| `fam-classify`, `fam-obb` | `frame_engine` `yolo_tasks_device` (needs `OP_CLS_TEST_MODEL_DIR`, `OP_OBB_TEST_MODEL_DIR` of S4.1) | the FP16 angle bar of the oriented test is a proposal |
| classify route | `frame_engine` `classify_crops_device` | |
| oriented-box route | `frame_engine` `obb_device` (FP32 only) | its canonical checks have loose tolerances (0.01 px, 0.01 rad) |
| `fam-text-fp16` B | `trt_rows_fp16_device`, `rust_rows_fp16_device` | both text networks stay FP32 under `auto` at the merged table |
| `fam-roles` Rust | none new on the card: the pose engine itself is S7.2 | |

- **Pass:** `gpu_device_verdict.py` (run by the script) reports no failed test, no missing input, no skipped
  test, and finds every feature-gated target. The JUnit file is `.claude/tmp/gpu_device_tests.junit.xml`.
- **On red:** one lane per red. A missing input is a red of S4.1 or of `$ENVF`, not of the code.
- **Then:** each new device test of the table is seen red once with a planted fault (plan 34 E2). The plants
  the lanes named: the wrong tap for the mask reference, the old behaviour for each wait-count test, a forced
  wrong tile for the tile table. One rebuild per plant; they may be batched per crate.

**S5.3 The real-weight rows with the FP16 judges (E3, E13).**

```bash
.venv/bin/python scripts/native_parity/run_real.py --archive $T/gpu-device.tar.zst \
    --junit .claude/tmp/native-parity-real.xml --gpu 1 --env-file $ENVF --fresh
```

- **Proves:** each real model on our kernels against its frozen reference, at FP32 and, for the task rows, at
  FP16 (the second judge reads `<out>.fp16`): detect, pose, segment, oriented boxes, classify.
- **Pass:** every case inside the bars of the `native` profile of `scripts/bench/parity_gates.json`, the
  `fp16_checks` among them (the `H-seg-*` rows come with S1.3's lane). The two mask figures print "no bar": that
  is expected, see S8.2.
- **Known risks:** the public oriented-box checkpoint is trained on aerial photos and the pinned comparison
  photos are ground scenes, so its judge may find nothing to compare. Then the row is marked NOT RUN, a public
  aerial sample is added to the row's inputs, and the row is run again. The segment row at score 0.05 was just
  over two FP32 bars before (plan 34, `fam-segment`, "known open miss"): report it, widen nothing.
- **Record:** the JUnit file; one line per row in section "After each wave" of
  [`33_engine_speed_baseline.md`](33_engine_speed_baseline.md) (pass or the missed bar, our own figures only).

**S5.4 Each model's prepared input, host against card, bit for bit (E0b).**

- **What exists:** the `golden_*` device tests compare decoded and resampled bytes; the classify route's crop
  square is compared with the reference transform to within 1 level (a difference of 1 was left unverified by
  the lane).
- **What does not exist:** one tool that walks every model's preprocessing (resize, letterbox, normalisation,
  the crop warps) and compares the prepared tensor itself. **Not verified:** whether the goldens cover every
  model's prepared input. So this step is a reading list first: for each model family, name the test that
  compares its prepared input and its tolerance. A family without one gets a device test before its speed rows
  are believed.
- **Pass:** equal, or a stated tolerance per model with its reason. **Record:** a table in the baseline file.

**S5.5 Real memory against the charge (E0c).**

```bash
scripts/bench/model_vram_table.sh --card 2 --tag speed-b --models <test model repository> --cache <cache> \
    --profile <the card's GPU profile> --out $RESULTS/vram_a6000
scripts/bench/model_vram_table.sh --card 1 --tag speed-b --models <test model repository> --cache <cache> \
    --profile <the card's GPU profile> --out $RESULTS/vram_3080ti
```

- **Proves:** what each model really holds on an empty card (weights, contexts, the largest shape, the pool
  after the first calls) against the charge the engine makes for it. The text recogniser is read first: it makes
  a context per shape.
- **Pass:** the charge covers the measured memory for every model. **On red:** the charge is corrected to the
  measurement before any row is believed. A correction that would refuse a plan that runs today goes to the
  owner first (plan 34 decision 11).
- **Also read here (plan 35 section L, row 5):** the memory of one idle engine process with nothing loaded, on
  each card, from `nvidia-smi` with the engine started with an empty preload list.
- **Record:** `vram_table.md` of each card, copied into the baseline file (our own figures).

### Block 6: the image, the baseline again, and wave 1's own rows

Every row of this block and of the later ones runs under `$LOCK exclusive`, on card 2, with the image of S4.3,
the lists and plans of the 24 Dec pass (kit README, steps 2 to 4), `--thread-time`, and an answers file per
row. Kit: [`scripts/bench/engine_speed/README.md`](../../../scripts/bench/engine_speed/README.md).

**S6.1 The baseline rows on a quiet host with the new load client (E0d; plan 35 section L, row 1).** Two
passes: the release image of the 24 Dec baseline (so the old code has quiet rows with the new client), then the
image of S4.3.

```bash
export BENCH_IMAGE=<image> BENCH_GPU=2 BENCH_MODELS=<benchmark model folder> BENCH_PHOTO_DATA=<photo data> BENCH_VIDEO_DATA=<video data>
scripts/bench/engine_speed/engine_up.sh up
scripts/bench/engine_speed/photo_rows.sh --tag quiet_<image name> --loadgen $BIN --results $RESULTS --thread-time --extra-list NAME=PATH
scripts/bench/engine_speed/video_rows.sh --tag quiet_<image name> --results $RESULTS
scripts/bench/engine_speed/engine_up.sh down
.venv/bin/python scripts/bench/engine_speed/report.py compare \
    $RESULTS/rows/photos_quiet_<old>.jsonl $RESULTS/rows/photos_quiet_<new>.jsonl
```

- **Proves:** where the release code stands on a quiet host, and where the merged branch stands against it.
  Hashing in the new client uses client CPU, so a rate of the old client is never compared with one of the new.
- **Pass (acceptance of wave 1, plan 33 section 6):** no row slower beyond the run-to-run spread, the rows the
  wave aimed at faster, no failed photo. One run a side gives no verdict: a row that looks slower or a gain
  under 10 % is run again as legs A B B A (swap `BENCH_IMAGE` per leg, `report.py compare -a ... -b ...`).
- **Time:** a full photo pass is about 30 rows of 28 s each plus engine starts (worked out, not timed).
- **Record:** the tables of `report.py markdown` under "Quiet host" and "After each wave" of the baseline file.
  Every later row is judged against this rerun.
- **On red:** a slower row is traced to one merge by building that merge's parent (the merges are one per lane
  for this reason).

**S6.2 Two runs of one arm answer the same** (`fam-loadgen`, "proof in stage B").

- **Command:** `library_full` on `coco_0.3mp` at 32 in flight, twice, same image;
  `report.py compare -a RUN1.jsonl -b RUN2.jsonl`.
- **Pass:** the answers line says `same answers`, or the only photos that differ are marked unstable. A shared
  count under a tenth of the list gives no verdict: make the window longer.
- **On red:** no later "same answers" claim can be trusted. Find the unstable output first.

**S6.3 The settings of wave 0 again, on the quiet host.** `settings_ab.sh --abba 2` for
`conn32` (`CUDA_DEVICE_MAX_CONNECTIONS=32`), `admit32`, and `OP_VIDEO_DECODE_AHEAD` on the video rows (commands:
kit README step 7 and "A B B A").

- **Proves:** which settings win when the host is not the limit. The loaded-host rows decided nothing.
- **Pass:** a verdict per variant. A setting that is `faster` on the full plan and not `slower` on any row
  becomes a default in a later change (compose file and installer), not in this wave.
- **Time:** one variant with two rounds is about 40 minutes (kit README).

**S6.4 The two batching changes, each with and without.**

- **Commands:** legs A B B A by swapping `BENCH_IMAGE` between `speed-b` and `speed-b-nobatcher`, then between
  `speed-b` and `speed-b-noidle`, on `library_full` at 32 and 128, and on `only_pose` and `only_detect` at 1 in
  flight.
- **Proves:** the batcher change of `speed-runtime` and the idle launch of `fam-idle-batch`, each judged alone.
- **Pass:** p50 of `only_pose` and `only_detect` at 1 in flight falls by about the queue delay with the idle
  launch. Photos per second at 32 and 128 are not slower beyond the spread for either change.
- **On red:** the losing change is reverted on the branch, not tuned (plan 34 risk 5).

**S6.5 The wait mode (M2).**

```bash
scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen $BIN --results $RESULTS --thread-time \
    "block=--env OP_FRAME_ENGINE_WAIT=block" "spin=--env OP_FRAME_ENGINE_WAIT=spin"
```

Then the same pair at 1 and at 128 photos in flight on `library_full` (direct `photo_rows.sh` legs: the short set
runs at 32 only).

- **Proves:** whether threads that wait for the card spin, and what blocking costs at one photo in flight.
- **Pass and decision:** `block` becomes the default when CPU per photo falls and no row is slower beyond the
  spread at 1 and at 128. `spin` does not reach the launched batches of our own executor (their events are made
  with the blocking flag in every mode).
- **Record:** baseline file; plan 34 decision 10.

**S6.6 A video thread-time split under `block` (E17).** One video row set with `OP_FRAME_ENGINE_WAIT=block` and
`thread_time.py --container <engine>` over the run.

- **Decides:** card J4. It is coded only if the video card threads are seen running inside the two waits of
  `engine/crates/frame_engine/src/video/card.rs`.

### Block 7: where the time goes, and what our kernels do

**S7.1 The first traced export of a TensorRT model, then the tool's TensorRT split.** The trace tool splits a call
only where our executor replays a graph. The full plan runs mostly on TensorRT.

```bash
.venv/bin/python scripts/bench/nsys_photo.py --engine-binary $T/release/op-frame-engine \
    --loadgen-binary $BIN --plan-file $RESULTS/plans/only_detect.json --list $RESULTS/lists/coco_0.3mp.txt \
    --model-dir <benchmark model folder> --out-dir $RESULTS/trace_first --in-flight 8 --photos 500 \
    --duration 30 --gpu-index 2 --name only_detect_trt
.venv/bin/python scripts/bench/engine_speed/trace_split.py $RESULTS/trace_first/only_detect_trt.nsys-rep --table
```

- **Proves:** the tool reads a real export at all (it has read none). Check its last line, "replays without a
  wait", before any number is believed.
- **Then, a Python change (no compile):** in `pair_replays` of `scripts/bench/engine_speed/trace_split.py`, the
  kernels on a runner's stream between a TensorRT enqueue and the wait that ends it are taken as one call,
  grouped by launch correlation. Its test `test_a_kernel_outside_a_graph_is_reported_apart` changes with it.
  Which records a TensorRT enqueue leaves is read from this export: that is why the change could not be written
  before.
- **Pass:** the tool's tests green; the detector's call on TensorRT shows card work, gaps and a host share.

**S7.2 M1: the three traced runs (E4).**

```bash
for plan in library_full only_ocr library_full_no_ocr; do
  .venv/bin/python scripts/bench/nsys_photo.py --engine-binary $T/release/op-frame-engine \
      --loadgen-binary $BIN --plan-file $RESULTS/plans/$plan.json --list $RESULTS/lists/coco_0.3mp.txt \
      --model-dir <benchmark model folder> --out-dir $RESULTS/trace_full --in-flight 32 --photos 2000 \
      --duration 60 --gpu-index 2 --name ${plan}_32
  .venv/bin/python scripts/bench/engine_speed/trace_split.py $RESULTS/trace_full/${plan}_32.nsys-rep --table
done
```

- **Proves:** for the paced model (the text detector in the full plan) how wall time splits into card work, gaps
  between its kernels and host time. Node-level tracing adds time to every node: the **shares** are used, never
  the totals.
- **Decides `fam-trt-inflight`:** (a) card time near wall time: the card is full, the lane drops behind the
  kernel lanes. (b) gaps between nodes: other streams took turns, `fam-trt-inflight` goes first. (c) time after
  the last node: the host, the read path goes first. (d) each kernel's share ranks the kernel lanes of plan 34
  group 6 and says whether `fam-matmul-tune` runs or `PlanStore` is deleted. The arg-max share is read before
  and after S2.3 (trace the parent image once for it).
- **Pass:** a split table exists for each run. **Record:** its reading, in words and our own shares, in the
  baseline file; the order in plan 34 section D is rewritten from it.

**S7.3 Pose on TensorRT (plan 34 E12, brought forward: the engine exists since S4.4).**

- **Commands:** `permodel_timing_device` cannot time pose (it has no pose test). Use the kit: plans `only_pose`
  and `detect_pose`, legs A B B A with `settings_ab.sh --abba 2 --common "..."` is not enough (the short set
  holds neither plan), so run `engine_up.sh` and `photo_rows.sh` per leg, the B legs with
  `--env OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust`. Read `op_frame_engine_model_executor` first in every leg.
  Then the same at FP32 with the private FP32 pose engine of S4.4.
- **Proves:** pose rows on TensorRT against our executor inside the precision bar; the pose engine at three
  shapes serves.
- **The key-point evidence row:** COCO val2017 key-point accuracy of `yolo26_small_pose` at FP16 against FP32,
  on the executor that serves it. Bar: FP16 keeps 0.99 of FP32. **No code gate stops `auto` from serving an FP16
  pose engine**, so this row is a condition for the branch entering a release, and it is entered in
  `contracts/json/precision_accuracy.json` through a measurement folder under
  `docs/benchmarks/precision_accuracy/` and `scripts/codegen/precision_accuracy_contract.py`. **Not verified:**
  which tool computes key-point accuracy from the engine's answers; the text tools of `scripts/bench/` do not.
  If none exists, the row is made with the public COCO key-point evaluation on answers captured through the
  engine, and the script is committed beside the text tools.
- **Record:** timing rows are paired (TensorRT against ours): `$PRIV` only, words in the tracked table.

**S7.4 M3: the gate test (E5).** The table path is the one inside the container: put the files in the model
folder and pass `/models/<file>.json`. `--card-name` must equal the CUDA driver's device name exactly.
`yolors tune --write` with no `--rule` reads no model, so the text detector's folder works.

```bash
$T/release/yolors tune <models>/paddleocr_det_trt_uint8/1 --write <models>/rule.json \
    --card-name "<name>" --compute-capability <major.minor>
$T/release/yolors tune <models>/paddleocr_det_trt_uint8/1 --write <models>/gate_apart.json --arm gate_apart \
    --card-name "<name>" --compute-capability <major.minor>
scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen $BIN --results $RESULTS \
    --common "--env OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=rust --env OP_FRAME_ENGINE_OCR_PRECISION=fp16 --env OP_FRAME_ENGINE_TILE_TABLE=/models/rule.json" \
    "gate_apart=--env OP_FRAME_ENGINE_TILE_TABLE=/models/gate_apart.json"
.venv/bin/python scripts/bench/engine_speed/report.py compare \
    -a $RESULTS/rows/photos_ab_gate_apart_r*a.jsonl -b $RESULTS/rows/photos_ab_gate_apart_r*b.jsonl
```

- **Proves:** whether the joined squeeze-excite gate cost the text detector its speed on our kernels.
- **Pass:** a verdict on `only_ocr`, and "same answers" over the shared photos.
- **Decides:** `faster` with the gate apart: card `fam-gate` is written and run. Otherwise the arm is deleted in
  one commit (`joined_gate`, the arm word, `--arm`).

**S7.5 M4: the tile test (E5).** First without a server, legs A B B A in one sitting, batches 2 and 4 included
because they share a bucket with 8:

```bash
$T/release/yolors tune <model>/1 --rule narrow --write <out>/narrow.json --card-name "<name>" --compute-capability <major.minor>
$T/release/yolors bench <model>/1 --precision fp16 --batches 1,2,4,8,16 --inputs <pinned inputs>
$T/release/yolors bench <model>/1 --precision fp16 --batches 1,2,4,8,16 --inputs <pinned inputs> --tiles <out>/narrow.json
```

Models: `yolo26_small_trt`, `yolov11_small_trt_end2end`, `yolo26_small_pose`. `--inputs` comes from
`scripts/research/detector_speed/input_pin.py`.
**The SCRFD leg of plan 34 cannot run as built:** `permodel_timing_device` takes no table and `tune` writes YOLO
rows only. One table covers one model at its manifest input size; a layer with no row falls back to the rule
silently, so read the tile-row count of the load (S1.3) in each leg. Then through the engine: `only_detect` and
`only_pose` at 8 and 32 in flight with `OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust` and the table setting,
`engine_up.sh` and `photo_rows.sh` per leg.

- **Decides:** narrow wins at batch 8 and 16: card `fam-tile-rule` runs. Wide wins: the rule stays, and `--rule
  narrow` is deleted.

**S7.6 M5: the sweep, on each card model (E6).** Idle card.

```bash
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<card> $T/release/yolors sweep <model>/1 --out <tables>/<card>_<model>.json
```

- **Proves:** the measured tile per layer and batch bucket. This is the first real run of `sweep`: it has never
  loaded on a card, and no device test covers it.
- **Pass:** the swept table is no slower than the rule on every model and batch beyond the spread
  (`yolors bench ... --tiles`), and the tool printed no warning for batch 2 or 4.
- **Decides:** plan 34 decision 8 (who writes the table on an install): ship one table per card model, unless
  the tables of the two cards differ much.

**S7.7 The narrow arg-max threshold, at 80 and at 256 classes.** The launcher takes the narrow entry up to
`ARGMAX_NARROW_MAX` (256), a starting value nobody measured.

- **What is missing:** a timing harness for the arg-max alone. The card test compares bytes, not time. **Before
  the wave:** a bench target in `engine/crates/gpu_nn/benches/` beside `conv_speed`, which times the narrow entry
  and the block-per-row entry (`argmax_by_blocks`) for a detector's anchor count at 80 classes and at 256. It is
  written with the lane and compiled in S2.2.
- **Proves:** at which class count the narrow entry stops winning.
- **Pass and decision:** the constant is set to the largest measured width where the narrow entry is faster
  beyond the spread at a detector's anchor count; if it loses at 80, the kernel is not used for detectors and
  the lane is reverted. The text recogniser (18,712 classes) must not move: `only_ocr` in M1 before and after.
- **Also:** A B B A between the image before S2.3 and after it on `only_detect` and `library_full` at 32.

**S7.8 M6: each engine at batch 1, 2, 4, 8 (E7).**

```bash
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 OP_TRT_TEST_MODELS=<repository> OP_TRT_TEST_PHOTOS=<folder of jpgs> \
  OP_TRT_LIB_DIR=<libnvinfer dir> $C cargo test --release -p frame_engine --features gpu-tests \
  --test permodel_timing_device -- --ignored --nocapture --test-threads=1 <test name>
```

Tests: `yolo_detector`, `plate_detector`, `scrfd`, `arcface`, `pe_image_336`, `pe_crop_224`, `plate_reader`,
`ocr_detector`, `ocr_recogniser`, with the batch plan changed to 1, 2, 4, 8 (and 16 where the model allows).
Also read `op_frame_engine_model_batch_rows` from the full-plan row of S6.1.

- **Proves:** what batching gives each model. **Record:** a table of our own times per row and the preferred
  sizes it implies (the `ROW` lines of our executor are ours; the `CMP` lines and TensorRT `ROW` lines go to
  `$PRIV`). **Then:** the card of `fam-sizing` is written.

**S7.9 M7 and the executor rule: each family on each executor (E8; plan 35 section L, row 3).** Private rows.

Per family (`yolo`, `faces`, `pe`, `clip`, `plate`, `ocr`), the full plan with that family on our executor against
the full plan as `auto` serves it:

```bash
scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen $BIN --results $PRIV/exec \
    "yolo_rust=--env OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust"        # then faces, pe, clip, plate, ocr
.venv/bin/python scripts/bench/engine_speed/report.py compare \
    -a $PRIV/exec/rows/photos_ab_yolo_rust_r*a.jsonl -b $PRIV/exec/rows/photos_ab_yolo_rust_r*b.jsonl
```

and, per model, `permodel_timing_device` with `yolo26_detector_native_only` changed to call `table` in place of
`table_native`, batches 1, 8, 16, rows to `$PRIV/executor_rows.jsonl`.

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
came with S6.1. Added here: one engine with a detector, pose, the oriented model and the classifier of S4.1
loaded at once (the last two as tensor models from `$TASKS`, mounted with `--overlay`), reporting card memory
per model and photos per second of `detect_pose` beside them. No plan file exists for the two tensor models:
they are called with direct client calls.

- **Decides:** whether `fam-one-canvas` is worth its size (the cost of pose beside the detector), whether
  `fam-k-yolo11-tail` starts (the tail above 5 % of a batch in a trace of `only_detect_yolo11`).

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
# engine at OP_FRAME_ENGINE_OCR_PRECISION=fp32: arms fp32_run1, fp32_run2, fp32_run3_reversed
# engine at OP_FRAME_ENGINE_OCR_PRECISION=fp16 (private engines of S4.5): arms fp16_run1, fp16_run2_reversed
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
project name, the images of S4.3, a fresh project per repetition:

```bash
.venv/bin/python scripts/bench/baseline_suite.py --phases env,ingest --manifest <public manifest> --images <images> \
    --out $RESULTS/suite_quiet.json --project <name> --api-url <test stack API> \
    --engine-metrics-url <test stack engine metrics> --source-map <host dir>=<container dir>
```

- **Proves:** wall time through the API and the database for the detection-only plan and the full plan (plan 35
  section I), on the release image and on the branch image.
- **Pass:** not slower than the release row beyond the spread; the stage timers say where the time is.
- **Record:** baseline file, "After each wave". **Not verified:** that the suite's options select the two plans
  of plan 35 section I as written; read its `--help` first.

**S9.2 Two busy engines on one card and one interactive call (plan 35 section L, row 6).** Start from the kit's
two-engine test:

```bash
scripts/bench/engine_speed/settings_ab.sh --loadgen $BIN --results $RESULTS two-engines coco_0.3mp library_full 16
```

and add a second load client at 1 in flight on `only_detect` against the first engine while both run. The kit
has no row for the interactive client: it is a direct client call, and its p50 and p99 are read from its row.

**S9.3 From a forced exit to the first answer and to full residency (plan 35 section L, row 7).** Per executor
setting (`auto`, and every family on `rust`): kill the engine container, start it, time the first answered photo
of `only_detect` and the moment every preloaded model reports loaded.

- **Record:** a row that pairs the two executors goes to `$PRIV`. It can reverse the tie rule of S7.9 for a
  family.

### Block 10: the routes on a test stack (E16)

Order: classify (J5, merged), oriented boxes (J7, merged in S1.2). Segment (J6) is not written. Before each: the
database tier for the route's migration (`scripts/test/db_tier.sh`), one Alembic head, stored processing
choices read after the upgrade. The stack runs under its own compose project name with `OP_SECRETS_DIR` set to
the main checkout's folder. The task models come from `$TASKS`; the classifier needs its `config.pbtxt` and
`labels.txt` in the stack's model folder by hand, because its recipe and model group are cold batch.

- **Pass:** each route's "proof with the stack running" of its card: a COCO sample for classify (suggestions
  shown, a detector's class kept, the reprocess scope, one photo whose detector was refused), a public aerial
  sample for oriented boxes (the model's answer inside the `native` bars, the crop page draws the rotated box).
  The pages are opened in a browser at desktop width and at 430 px. Detect rows are no slower beyond the spread
  with the stage off.
- **Database tests never run by the lanes:** the classify migration and opinion-write tests, the oriented-box
  migration (its `VALIDATE` in autocommit has run on no database) and the combine test for a held item.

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
| S6.4 a batching change loses | that change is reverted | goes on with the new image |
| A pass spreads over 3 % | nobody | that pass gives no verdict and is run again |

## 7. Steps of the older plans, and where they are here

| Older name | Here |
|---|---|
| Plan 33 section 6, step 1 (host gates) | S3.1 |
| Plan 33 section 6, step 2 (the card) | S5.2 |
| Plan 33 section 6, step 3 (image, baseline rows, with and without the batcher) | S4.3, S6.1, S6.4 |
| Plan 33 wave 0 (settings), on a quiet host | S6.3 |
| E0a, E15 | S5.1 |
| E0b | S5.4 |
| E0c; plan 35 L rows 2 and 5 | S5.5 |
| E0d; plan 35 L row 1 | S6.1 |
| E0e | S4.1, S4.2 |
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
| E12 | S4.4, S7.3 for pose; the other wave 4 engines are cold batch |
| E13 | S8.1, S8.2 |
| E14 | S8.3 |
| E16 | block 10 |
| E17 | S6.6 |
| Plan 35 L row 4 | S5.1 |
| Plan 35 L rows 6 and 7 | S9.2, S9.3 |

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
| Pose on TensorRT may enter a release | S4.4, S7.3 | The key-point row is entered; a failed build is fixed or the cold batch makes it a warning |
| The memory charge per model (decision 11) | S5.5 | The charge is corrected; a refusal of a plan that runs today goes to the owner |
| The two mask bars at FP16 | S8.2 | Entered in `parity_gates.json` |
| FP16 text on TensorRT | S8.3 | The `tensorrt` values become `evidence`, or stay `fp32` |
| FP16 text on our executor | S8.4 | The `rust` values become `evidence`, or stay `fp32` |
| `fam-gelu` and the text kernels | S7.4, S8.4, S7.9 | Only if our executor stays in play for text |
| The text detector's input size, box vectors, a second card (plan 33 section 2) | S7.2 | The owner's levers, if the card is full of model work |
| Whether the detection cut is unchanged, so the pose export may enter a release | S4.2 | The cold batch may be scheduled |
| `fam-segment`, the segment route J6, E11 | S2.7 | `fam-segment` is coded on the built kernel; E11 in the next sitting |
| The TensorRT forms of oriented boxes, classify, segment (`fam-roles-tasks`) | S4.1, the cold batch | Their engines are built in the engine-build sitting of the cold batch |
| The video memory charge left out of `speed-video` | S5.5, the video rows of S6.1 | A larger cap, fewer default slots, or the documented under-count: the owner |
| Plan 35 phases 1 and later | S5.5, S6.1, S7.9, S9.1 to S9.3 | No lane of plan 35 starts before these rows |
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
| Plan 33 section 6: "the kit ... steps 5 to 8" with a tag `wave1` | The same steps, with the tags and the two extra images of S4.3 | plan 33, one line |
| Plan 34 E12: the pose engine waits for wave 4 | The Rust half is merged and installs ask for the engine now: it is built in S4.4 | plan 34, E12 |

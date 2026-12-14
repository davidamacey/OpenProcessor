# Storage layout and cleanup plan (dev machine, Dec 2026)

Status: **open, a dev-machine plan, not product code** (checked 14 Dec 2026, `int/v080` at `b426208575`). Step 1 (cargo
scratch and the model cache variable) is merged (lane c-cargohome; `scripts/dev/check_cargo_targets.py`). The other steps
change the owner's machine (moves, hard links, image tags, the quiet-window move of the shared install) and are run
outside the repository, so the repository cannot show their state; the owner closes them. Planned 5 Dec 2026 from a
read-only inventory.

**Who this is for.** The fresh agent (or person) who runs the cleanup. Run the steps in order. Each
step says what it changes, how to check it, and how to undo it. Steps marked **OWNER** need the owner's
decision first. Steps marked **QUIET WINDOW** need the peer session's explicit all-clear message. Never
start them because a file or a script says the host is quiet.

**What the owner asked for (5 Dec).** No duplicate copies on the same NVMe drive. Dev, every worktree
and the deployment on this machine each use ONE place for each kind of thing: models, datasets, caches and
environments. The files we need are kept. The code keeps working. Rust build output is always cleaned up
and never left behind.

**Placeholders.** The naming-leak scan (`scripts/codegen/check_naming_leaks.py`, scan A) bans this
machine's mount paths in the tracked tree. So this plan writes placeholders. The private companion
`artifacts_local/storage_layout/MACHINE.md` (not tracked) gives each value, lists the peer session's
folders and the private set names, and keeps the duplicate evidence files.

| Placeholder | Meaning |
|---|---|
| `<repo>` | the main checkout, on `main` (`git rev-parse --path-format=absolute --git-common-dir`, minus `/.git`) |
| `<nvme>` | the NVMe filesystem `<repo>` lives on (ext4: no reflinks, so the dedupe below uses hard links) |
| `<scratch>` | `<nvme>/scratch`, the one folder outside the repo; after this plan it holds caches only |
| `<nas>` | the RAID array. Docker's data root is on it, so removing Docker images frees no NVMe space |
| `<nas-datasets>` | the durable public dataset copies on `<nas>` (with `_manifests/`) |
| `<lan-url>` | the LAN address of the shared install `op-combined` |
| `<live-tag>`, `<prev-tag>` | the image tag the shared install runs, and the one before it (rollback) |

Standards that apply (from `~/.claude/rules/` and [VISION_AND_GOALS.md](../VISION_AND_GOALS.md)):
- No dead code: superseded paths, settings and script branches go in the same change.
- Fail closed: every script refuses when a guard does not hold. It never guesses.
- Deletes on `<nvme>` go into a guarded script under `artifacts_local/`. The owner runs it, or asks for it
  by name.
- Hooks stay on, with no `--no-verify`.
- Tracked tooling that gates something gets `--help` and a test that fails on a wrong answer.

## 1. Inventory (5 Dec 2026, measured read-only)

`<nvme>` is 1.8 TB with 358 GB free (80 % used). Under it, `<repo>` holds 275 GB and `<scratch>` 131 GB.
`du -x` counts each hard-linked file once.

| What | Where | Size | Finding |
|---|---|---|---|
| Shared install `op-combined` (live, both sessions use it) | `<repo>/.claude/tmp/op-combined/` | 111 GB | A deployment inside a TEMP folder. Parts: `install/` 6.3 GB (engines 2.6 GB, `library-backup` 3.4 GB), `data/` 49 GB (the store, Postgres, Valkey), `source/` 57 GB (test photo sets), `inputs/` 0.4 GB, plus loose operator scripts and logs |
| Model cache of that install | `<repo>/.claude/tmp/ch6-gate/model-cache/` | 24 GB | Also in temp. Holds the `huggingface` hub cache (2.6 GB, one PE blob), `vllm` (15 GB), `pytorch_models` (6.1 GB) |
| Old model snapshot | `<repo>/artifacts_local/stack_assets/` | 11 GB | Saved from the `gpu-stack` worktree on 17-18 Nov; that worktree is gone. 6.3 GB are byte-identical copies of the live model cache. 5.3 GB are only here: TensorRT engines built for an older image, and older ONNX exports |
| Rust hook builds | `<repo>/.git/native-target/{consolidate,c14-motion}` | 17 + 12 GB | Build output INSIDE `.git`. Cause: `scripts/dev/native_cargo.sh` defaults there when `CARGO_TARGET_DIR` and `NATIVE_CARGO_SCRATCH` are unset, and lane shells leave both unset. The per-lane folders `<scratch>/op-cargo/<lane>` that `lane_worktree.sh add` makes stay empty (8 KB each) |
| Plain-cargo builds inside worktrees | `consolidate/native/target` 3.8 GB, `c14-motion/native/target` 1.5 GB | 5.3 GB | From bare `cargo` or rust-analyzer. They are removed with the worktree, and the hourly timer removes them after 3 idle days |
| Datasets, home 1 | `<scratch>/op-data/` | 131 GB | 57 sets. Registered in `artifacts_local/datasets/registry.json` as the "canonical NVMe path". 23 entries are not registered (section 6) |
| Datasets, home 2 | `<repo>/artifacts_local/datasets/` | 17 GB | The registry and its tools, plus 5 sets: `video_set_v` 15 GB, `coco_bench_10k`, `coco_bench_2000`, `cache`, and one more small public set |
| Trivy DB caches | `<repo>/.claude/tmp/bake-w2/trivy-cache-{1,2,3}` | 5.7 GB | Three identical 1.9 GB vulnerability DBs, one for each parallel scan |
| Python env | `<repo>/.venv` | 3.5 GB | One, linked into every worktree (good) |
| e2e Python env | `<repo>/frontend/e2e/.venv` | 0.2 GB | One, linked (good) |
| Frontend packages | `<repo>/frontend/node_modules` (0.24 GB, ch7p/ch8 lock) and `<repo>/.claude/worktrees/int-combined/frontend/node_modules` (1.3 GB, ch9+ lock) | 1.5 GB | Two installs, because the two lines have different locks. They become one when `int/combined` reaches `main` |
| Dev source weights | `<repo>/pytorch_models/video/` | 0.11 GB | Copies of model-cache files. The live-test harness mounts `../../pytorch_models/video`, which is empty in every worktree |
| Docker | data root on `<nas>` | 760 GB images, 561 GB build cache | 673 `op-local/*` tags (402 image ids). No NVMe effect |
| Home-folder caches (root disk, shared by all projects) | `~/.cache/{huggingface 30 GB, pip 9.7, sccache 11, uv 4.8, pre-commit 4.6, ms-playwright 6.4, trivy 1.9}`, `~/.npm` 2.5, `~/.rustup` 6.7 | | Out of scope: they are per-user tool caches on another disk, not NVMe duplicates. sccache caps itself (`SCCACHE_CACHE_SIZE`, default 10 GiB, [sccache configuration](https://github.com/mozilla/sccache/blob/main/docs/Configuration.md)) |

### 1.1 Duplicate copies on `<nvme>` (content-verified)

Method:
- List every file over 16 KiB with `find -xdev -printf '%s %i %n %p'` across the model, dataset, install
  and scratch folders.
- Group by size, keeping one path per inode. Hard links count as one copy.
- Run `sha256sum` on every same-size candidate: 180,235 files, about 115 GB read.
- Re-check five groups byte for byte with `cmp`.

The evidence is the full group list with every path:
`artifacts_local/storage_layout/dup_groups_2026-12-05.tsv` (36,899 groups). Total duplicate bytes:
49.3 GB. Without the product's own store: 42.6 GB.

| Copies (folder sets) | Reclaimable | Canonical copy | Action |
|---|---|---|---|
| `op-combined/source/{understand, understand_w2, _w8, _w12, _w13, prints_pe, prints_v2}` and `<scratch>/op-data/gate_c10_work` (one per wave, same photos) | 11.3 GB | the first-built folder (`hardlink -O` keeps the oldest) | hard links (step 7). `gate_c10_work` is a mutable work folder: **OWNER/peer** decides delete or keep, and it is never linked |
| `op-combined/source/ch9r2c` and `source/ek15` | 6.2 GB | `ch9r2c` (older) | hard links |
| `bake-w2/trivy-cache-{1,2,3}/db` | 3.8 GB | the documented default `~/.cache/trivy` | delete all three after the scan scripts change (step 5) |
| `artifacts_local/stack_assets/pytorch_models` and model-cache `pytorch_models` (16 files) | 3.6 GB | the model cache | delete the `stack_assets` copy (step 6) |
| `artifacts_local/stack_assets/cache` and model-cache `huggingface` (PE blob) | 2.7 GB | the model cache | delete the `stack_assets` copy (step 6) |
| `op-combined/source/ch9c` and `<scratch>/op-data/coco_train2017_100k` | 1.8 GB | `coco_train2017_100k` | hard links |
| `artifacts_local/datasets/coco_bench_10k` and `<scratch>/op-data/coco_train2017_100k` | 1.0 GB | `coco_train2017_100k` | hard links |
| `<scratch>/op-data/cluster_eval` and `encoder_eval` (same parquet), `artifacts_local/datasets/cache` and `cluster_eval` | 1.9 GB | `encoder_eval`, `cache` | hard links |
| `op-combined/inputs/geotagged`, the `understand*` folders, `source/ux_w15`, `<scratch>/op-data/metadata_testset` | 2.5 GB | `metadata_testset` | hard links |
| Many smaller groups among `source/*`, `op-bench-v1`, `coco_val2017`, `coco_bench_2000`, `video_set_v`, `video_testset` | about 4 GB | oldest | hard links |
| `op-combined/data/store` and `source/*` (originals the product copied into its store) | 6.9 GB | | **not touched**: the product owns the store and may rewrite or delete its files |
| `op-combined/install/data` (0.2 GB) | 0.2 GB | | not touched (app data) |
| `<repo>/pytorch_models/video/*` and model-cache `pytorch_models/video/*` | 0.11 GB | the model cache | delete the dev copy after step 1c |

The read-only data sets can safely become hard links: 29.1 GB. That counts only `source/`, `inputs/` and
the dataset folders, and excludes `*_work` and `gate_geotag*` folders, the store and app data.

## 2. Target layout: one home for each kind of thing

Every home is inside `<repo>`, except the Rust build cache, which is a cache and lives under `<scratch>`.
Everything is on the same filesystem, so every move below is a `rename(2)`. It is instant, keeps inodes and
hard links, and copies no data ([rename(2)](https://man7.org/linux/man-pages/man2/rename.2.html)).

| Kind | The one home | How dev, worktrees and the deployment reach it |
|---|---|---|
| Deployment (the shared install) | `<repo>/artifacts_local/deploy/op-combined/{install,data,source,inputs}` plus its operator scripts (**OWNER** picks the parent, see 2.1) | The installer flags `--dir`, `--data-dir`, `--source-root` (already supported; `setup-openprocessor.sh --help`) |
| Downloaded model files (HF hub cache, vLLM cache, source weights and ONNX) | `<repo>/artifacts_local/models/model-cache/{huggingface,vllm,pytorch_models}` | Deployment: `--model-cache` (`OP_MODEL_CACHE_DIR`; the installer documents that installs naming one folder share one copy). Dev stack: `OP_MODEL_CACHE_DIR` in `<repo>/.env` (`docker-compose.yml` already reads `${OP_MODEL_CACHE_DIR:-.}/pytorch_models` and `${OP_MODEL_CACHE_DIR:-./cache}/huggingface`). Live-test harness: the same variable, after step 1c |
| TensorRT engines (`models/*/1/model.plan`) | stay inside each install (`install/models`) | By design they depend on the TensorRT version and the GPU, and the installer builds them for each install. They are not a duplicate |
| Datasets | `<repo>/artifacts_local/datasets/<set>` (hot, on NVMe) and `<nas-datasets>/<set>` (cold copy on another drive). **OWNER** confirms the move (2.2) | Tools take a data root argument; the private tools and lists point at the registry path. `registry.json` is the index (section 6) |
| Python env | `<repo>/.venv` | Worktrees link to it (`lane_worktree.sh add`). A venv cannot be moved, so it stays where it is ([venv docs](https://docs.python.org/3/library/venv.html): "not designed to be relocatable") |
| e2e env | `<repo>/frontend/e2e/.venv` | linked |
| Frontend packages | one `node_modules` per distinct `package-lock.json`. Today two (2.3). Target: `<repo>/frontend/node_modules` only | linked. Installs only run `npm ci` in the owning checkout ([npm ci](https://docs.npmjs.com/cli/commands/npm-ci)) |
| Rust build output | `<scratch>/op-cargo/<checkout folder name>`, one per live checkout, removed with it. Nothing in `.git` | `scripts/dev/native_cargo.sh` reads the parent from `git config op.cargoScratch` (step 1a). Cargo's own setting is `CARGO_TARGET_DIR` / `build.target-dir` ([Cargo config](https://doc.rust-lang.org/cargo/reference/config.html#buildtarget-dir), [environment variables](https://doc.rust-lang.org/cargo/reference/environment-variables.html)). One folder per worktree, never shared: sharing gave false test reds on 26 Nov |
| Vulnerability DB (Trivy) | `~/.cache/trivy`, Trivy's default cache | Parallel scans share it through client/server mode ([Trivy cache](https://trivy.dev/latest/docs/configuration/cache/), [client/server](https://trivy.dev/latest/docs/references/modes/client-server/)) |
| Scratch of one task | `<repo>/.claude/tmp/<task>` | deleted at task end (`op_cleanup.sh`) |

How each mechanism is used:
- **Hard links** are for byte-identical, read-only files that more than one path must keep: the gate source
  sets whose paths are stored in the live install's database. Use `hardlink(1)` from util-linux 2.39
  (installed), not a hand-written script ([hardlink(1)](https://man7.org/linux/man-pages/man1/hardlink.1.html)).
- **Folder links** (`ln -s`, [symlink(7)](https://man7.org/linux/man-pages/man7/symlink.7.html)) are for
  shared environments in worktrees (already in use). They also serve as one time-boxed bridge in step 8.
- **Bind mounts** are how containers see a home. Docker resolves the host path when it creates the
  container. A bind-type named volume stores its `device` path when the volume is created
  ([volume create, driver options](https://docs.docker.com/reference/cli/docker/volume/create/#driver-specific-options)).
  That is why step 8 re-creates the store volume.
- **Env and installer flags** carry each home into compose.

### 2.1 OWNER decision: where the shared install lives

| Option | Path | For | Against |
|---|---|---|---|
| **A (recommended)** | `<repo>/artifacts_local/deploy/op-combined` | Durable. Already ignored by git (`.gitignore`) and by Docker builds (`.dockerignore`). No cleanup script touches `artifacts_local`. Same filesystem, so the move is a rename. Follows the rule "everything in the repo folder" | `git clean -x` in the main checkout would delete it (the same risk already holds for all of `artifacts_local`; never run `git clean -x` there) |
| B | `<repo>/.claude/work/op-combined` | Inside the repo, private, excluded | `.claude/work` is meant for notes and reports, not a 110 GB deployment |
| C | a new deploy root on `<nvme>`, outside the repo | Looks like production; immune to `git clean` | A new top-level folder needs the owner's explicit yes (global rule) |

The model cache goes to `<repo>/artifacts_local/models/model-cache` in every option. It is shared with dev,
so it is not part of the install.

### 2.2 OWNER decision: the one dataset home

- **A (recommended, matches "scratch only for caches"):** move every set from `<scratch>/op-data/` into
  `<repo>/artifacts_local/datasets/` (step 8c).
  - Cost: rewriting the private references, about 60 files under `artifacts_local/`, plus the peer
    session's scripts.
  - The four engine lists (`engine_lists/engine_*.txt`) hold absolute paths, and their registry identity
    is the sha256 of the list file. So the lists are rewritten to paths relative to `op-bench-v1`, and the
    registry records old identity = new identity.
  - The photo-set identity does not change: it is the `op-bench-v1` `SHA256SUMS` hash.
- **B (less churn):** declare `<scratch>/op-data` the one dataset home and move the five sets out of
  `artifacts_local/datasets/` into it. `artifacts_local/datasets/` then keeps only the registry, tools,
  manifests and lists. This contradicts "scratch only for caches".

### 2.3 Frontend packages (no action now)

Two `node_modules` folders exist because `main` (ch7p/ch8 lock) and `int/combined` (ch9+ lock) differ. Once
`int/combined` merges into `main`:
1. run `npm ci` in `<repo>/frontend`;
2. re-link the worktrees (`ln -sfn <repo>/frontend/node_modules <wt>/frontend/node_modules`);
3. change `lane_worktree.sh add` to link only `<repo>/frontend/node_modules`;
4. remove the `int-combined` install together with that worktree.

## 3. Sequence at a glance

| Step | What | Needs | NVMe freed |
|---|---|---|---|
| 0 | Baseline snapshot | none | 0 |
| 1 | Code: cargo target from git config, `check_cargo_targets.py` + test, harness model cache from `OP_MODEL_CACHE_DIR`, docs (int/consolidate lane) | review + merge | 0 |
| 2 | Machine: set `op.cargoScratch`, update the private gc, lane and cleanup tools, timer runs the check | step 1 merged into consolidate | 0 |
| 3 | Rust cleanup: delete `.git/native-target/consolidate`, idle worktree `engine/target` | step 2, 2 h idle | 17-21 GB now; 12 GB more when `c14-motion` goes |
| 4 | Docker: remove old local tags | none (no container churn) | 0 (NAS) |
| 5 | Trivy: one cache | bake scripts updated | 3.8-5.7 GB |
| 6 | Models: remove `stack_assets` duplicates; **OWNER** on the unique 5.3 GB | none | 6.3 GB (+5.3) |
| 7 | Hard-link the read-only data sets | host load check | about 29 GB |
| 8 | **QUIET WINDOW**: move the install, model cache and datasets; re-point; verify | peer all-clear | 0 (renames) |
| 9 | Dataset index (`INDEX.md`), registry rows, NAS copies of NAS-less public sets | step 8 | 0 |
| 10 | Remove the step-8 bridge, final storage report, cleanup pass | peer confirms | 0.1 GB |

Expected total: 56-65 GB of NVMe now (3 + 5 + 6 + 7), plus 12 GB when the `c14-motion` lane is removed, plus
5.3 GB if the owner drops the old snapshot. The rest of the gain is that each kind of thing has one place.

## 4. Steps

Everywhere below: `R=<repo>`, `S=<scratch>`, and `GC=$R/artifacts_local/plan_hub/tools`. Heavy file passes
run as `$R/artifacts_local/speed_1113/tools/oplock.sh shared <wait> nice -n 19 ionice -c3 timeout <N> <cmd>`.
Check `uptime` first. Never use GPU 1. Never use the default compose project name.

### Step 0: baseline snapshot (read-only)

Write `$R/artifacts_local/storage_layout/before_<date>.txt` with:
- `df -h <nvme>`;
- `du -xsh` of `$R/.claude/tmp/*`, `$R/.claude/worktrees/*`, `$R/.git/native-target/*`,
  `$R/artifacts_local/*`, `$S/*`, `$S/op-data/*`;
- `git -C $R worktree list`;
- `docker system df` (run once, `timeout 600`);
- `docker ps -a --format '{{.Names}} {{.Image}} {{.Status}}'`.

Check: the file exists and `df` matches the inventory to within a few GB.

### Step 1: code changes (one lane on `int/consolidate`; light checks only)

Before coding, read the Cargo config and environment pages cited in section 2 and
[git-config](https://git-scm.com/docs/git-config), including `GIT_CONFIG_COUNT`. Cite them in the commits.
Make one commit per concern. Hooks stay on.

**1a. `scripts/dev/native_cargo.sh`: build output never in `.git`.**
- Order of precedence:
  1. `CARGO_TARGET_DIR` if set;
  2. else `$NATIVE_CARGO_SCRATCH/<checkout folder name>`;
  3. else `$(git config --get op.cargoScratch)/<checkout folder name>`;
  4. else nothing is exported, so cargo uses its default `engine/target` inside the checkout. That folder
     is ignored by git and is deleted by `git worktree remove` together with the worktree
     ([git-worktree](https://git-scm.com/docs/git-worktree)).
- Delete the `<git common dir>/native-target` default: no fallback, no shim.
- Update the header comment and `--help`.
- Tests in `tests/native/test_native_cargo_wrapper.py`:
  - Replace `test_without_a_scratch_folder_the_build_goes_beside_the_git_common_dir` with three tests.
    Each copies the wrapper into a fresh `git init` repo under `tmp_path` (with `engine/` made), so the
    developer's own git config cannot leak in:
    1. `op.cargoScratch` set (through `git -C tmp config`) gives `CARGO_TARGET_DIR=<value>/<tmp folder name>`;
    2. nothing set: no `CARGO_TARGET_DIR` line, and no path under the git common dir;
    3. `NATIVE_CARGO_SCRATCH` wins over `op.cargoScratch`.
  - Keep the existing pinned-toolchain and debug-info tests.
  - Red first: run the new tests against the old wrapper and see test 2 fail.
- Update the `CONTRIBUTING.md` paragraph "The native engine (Rust)" (it names the old default).

**1b. New gate script `scripts/dev/check_cargo_targets.py` (Python, stdlib only).**
- `--help` says what it checks.
- Arguments: `--repo PATH` (default: the git common dir's checkout), `--scratch PATH` (default:
  `git config --get op.cargoScratch`; when unset, only checks 1 and 3 run).
- It fails (exit 1, one line per finding) when:
  1. `<git common dir>/native-target` exists;
  2. a folder `<scratch>/<name>` exists and `<name>` is not the folder name of a checkout in
     `git worktree list --porcelain`. These are ignored: plain files such as `gc.log`, and names listed with
     `--ignore NAME` (repeatable; default `sccache`);
  3. a live worktree has a `engine/target` folder that has not changed for more than `--max-idle-days`
     (default 3). This is a warning, not a failure, unless `--strict` is given.
- Exit 2 on a usage error or when git fails (fail closed).
- It reads only. It never deletes.
- Test `tests/scripts/test_check_cargo_targets.py` (offline, under 2 s):
  - builds a temp repo with `git worktree add` of two worktrees;
  - makes scratch folders for both plus one orphan, and a `native-target` folder;
  - asserts exit 1 and the exact findings;
  - removes the orphan and the `native-target` folder, then asserts exit 0;
  - asserts exit 2 for a non-repo path.
- Red first: write the test before the script.
- The script must contain no machine paths (the leak scan blocks them anyway).
- It is not a git hook: it checks machine state, not repository state. The timer, the lane-removal script
  and `op_cleanup.sh` run it (step 2).

**1c. Live-test harness reads the one model cache.**
- In `docker/test/compose.yml`, the `pytorch_models/video` bind source (`../../pytorch_models/video`)
  becomes `${OP_MODEL_CACHE_DIR:-../..}/pytorch_models/video`, the same pattern as `docker-compose.yml`.
- Update the comment above it and `docker/test/README.md`.
- No other harness change. `../../models` stays per checkout: the configs are tracked and the engines are
  per install.
- Check: `docker compose -f docker/test/compose.yml config` with `OP_MODEL_CACHE_DIR` set and unset shows the
  right source. `config` only renders, it starts nothing, so it is allowed in a lane.

**1d. Docs.** Update `docs/design/README.md` (this plan's row). CONTRIBUTING was updated in 1a.

Lane checks:
- `.venv/bin/python -m pytest tests/native/test_native_cargo_wrapper.py tests/scripts/test_check_cargo_targets.py -v`
- `.venv/bin/pre-commit run --files <touched files>`
- `.venv/bin/python scripts/docs/check_docs_vs_code.py --only CONTRIBUTING.md docs/design/storage_layout_plan.md docker/test/README.md`

Rollback: revert the commits. The old behaviour returns at once.

### Step 2: machine configuration and the private tools (after step 1 is in `int/consolidate`)

1. `git -C $R config op.cargoScratch $S/op-cargo`
   - This is local config in the common dir, so every worktree sees it.
   - Check: `git -C $R/.claude/worktrees/consolidate config --get op.cargoScratch` prints the value.
   - Check: `scripts/dev/native_cargo.sh env | rg CARGO_TARGET_DIR` in consolidate prints
     `$S/op-cargo/consolidate`.
2. `$GC/cargo_cache_gc.sh`:
   - Section 1 (lane folders): replace the `.worktree`-marker rule with "folder name is not the folder name
     of a live checkout", the same rule as `check_cargo_targets.py`. Keep the `CACHEDIR.TAG`/idle guards.
     Cargo writes `CACHEDIR.TAG` into its target folders ([Cache Directory Tagging](https://bford.info/cachedir/)).
   - Keep section 3 (`.git/native-target`) only until step 10 confirms the folder is gone everywhere, then
     delete that section.
   - Delete `KEEP_WORKTREE` (it names `int-native`, which no longer exists) and the `sccache` lines (no
     `$S/op-cargo/sccache` exists; sccache uses `~/.cache/sccache` and caps itself).
   - Keep the 100 GB cap.
3. `$GC/lane_worktree.sh`:
   - `add` stops writing `$CARGO_PARENT/<lane>/.worktree`. The folder is created by the first build.
   - `add` prints `cargo: $(git config --get op.cargoScratch)/<lane>`.
   - `remove` runs `check_cargo_targets.py --repo $REPO` at the end and prints its findings.
4. `$GC/op_cleanup.sh`:
   - Run `check_cargo_targets.py` after step 1 of the script.
   - Delete the `FINISHED` entries under `$TMP/op-combined/` (dead after step 8).
5. `~/.config/systemd/user/op-cargo-cache-gc.service`:
   - Add `ExecStartPost=<consolidate checkout>/.venv/bin/python <consolidate checkout>/scripts/dev/check_cargo_targets.py --repo <repo>`.
     Its output goes to the same `gc.log`; a finding makes the unit show failed in
     `systemctl --user status` ([systemd.service](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html)).
   - Then `systemctl --user daemon-reload`.
   - After step 1 reaches `main`, point it at `<repo>/scripts/dev/...`.
6. Lane briefs (`artifacts_local/plan_hub/chapters/COORDINATOR.md` and the brief templates): replace
   "export CARGO_TARGET_DIR=... before every commit" with "nothing to do: the hook wrapper reads
   `op.cargoScratch`; for manual cargo use `scripts/dev/native_cargo.sh cargo ...`".

Note on worktrees on older commits: a worktree runs its own checkout's wrapper. Lanes based before step 1
keep building into `.git/native-target/<name>` until they are rebased or removed. `lane_worktree.sh remove`
and the timer already delete those. Step 10 checks that none is left.

Check:
- `bash -n` and `shellcheck` on the three scripts;
- `$GC/cargo_cache_gc.sh` (dry run) lists the expected folders only;
- `systemctl --user start op-cargo-cache-gc.service`, then `tail gc.log` shows the check output.

Rollback: `git config --unset op.cargoScratch`. The private scripts are kept as `*.bak-<date>` beside them
until step 10.

### Step 3: Rust cleanup (guarded script)

Add mode `rust` to a new guarded script `$R/artifacts_local/cleanup/storage_layout_2026-12.sh`. The default
is a dry run; `--apply` deletes. The owner runs it or asks for it by name. Guards on every target:
- a real directory, not a link;
- `CACHEDIR.TAG` with the standard signature, or `.rustc_info.json` plus `debug/`;
- nothing changed in the last 120 minutes (`find -mmin -120`);
- path prefix check.

Targets:
- `$R/.git/native-target/consolidate` (17 GB): only after consolidate's wrapper has the step 1 commit;
- `$R/.claude/worktrees/consolidate/native/target` (3.8 GB) and `$R/.claude/worktrees/c14-motion/native/target`
  (1.5 GB), if idle;
- **not** `.git/native-target/c14-motion`: a live lane; it goes with `lane_worktree.sh remove c14-motion`.

Check: `check_cargo_targets.py --repo $R` lists only the `c14-motion` folder (or nothing).

Rollback: none needed. Build folders rebuild on the next commit; sccache makes that faster.

### Step 4: Docker image tags (no NVMe gain; any time, no container starts or stops)

`docker image rm` only removes tags. It refuses an image that a container uses unless forced, and this plan
never forces ([docker image rm](https://docs.docker.com/reference/cli/docker/image/rm/)).

Keep:
- `<live-tag>` (`w26b-6340630c1`, all repos) and `<prev-tag>` (`w26-daf874695`, rollback);
- `fin-e5f88dc58` (the default image of `docker/frame-engine/compose.n0.yml`, and the Python baseline
  return point);
- every image some container (running or stopped) uses;
- every non-`op-local` image.

**OWNER**: the tags `ffmpeg-base:8.1.3-2-nofdk`, `s-trial-triton:w0`, `s-trial-triton:w0-composed` and
`s-w2-triton-fixed:libxml2` are not named by any tracked file. Keep or remove?

Remove: every other `op-local/*` tag. On 5 Dec that was about 639 tags: `w2`..`w25`, `w22`/`w23` ctest,
`combined-*`, `gate-*`, `0.6.0-*`, `latest-*` and the other `fin-*`.

Procedure (a mode `docker` in the same guarded script):
1. `docker images --format '{{.Repository}}:{{.Tag}}' | rg '^op-local/'` minus the keep list gives the
   candidates.
2. For each candidate, `docker ps -a -q --filter ancestor=<tag>` must be empty
   ([filter ancestor](https://docs.docker.com/reference/cli/docker/container/ls/#ancestor)).
3. Then `docker image rm <tag>`, never `-f`.
4. No `docker system prune -a` and no `--volumes`.

Check:
- `docker compose -p op-combined ps` is unchanged;
- `docker images 'op-local/*:<live-tag>'` still lists 13 images;
- `docker system df` before and after go into the step 0 file.

Rollback: images rebuild from git (`.claude/tmp/bake-*` scripts) for the same commit.

### Step 5: one Trivy cache

1. Change the scan scripts (`$R/.claude/tmp/bake-*/scan_*.sh` and the bake step in the release scripts, if
   any) to Trivy's default cache: drop `--cache-dir`.
2. For parallel scans, start one `trivy server` and scan with `trivy image --server <url>`.
3. Run one scan to prove it works.
4. Mode `trivy` deletes `$R/.claude/tmp/bake-w2/trivy-cache-{1,2,3}` and `trivy-tmp-*` (5.7 GB). The guard:
   no running `trivy` process, checked with `pgrep -x trivy`. Do not use `pgrep -f`.

Memory rule: scans run only when dependencies change, so the cache is cold rarely.

Rollback: the DB downloads again on the next scan.

### Step 6: models, one copy

1. Mode `models`:
   - for each `stack_assets` file whose sha256 equals the model-cache copy (the 17 files in the evidence
     file: 16 under `pytorch_models`, and the 2.68 GB hub blob), re-hash both right before deleting, then
     delete the `stack_assets` copy;
   - also delete `$R/pytorch_models/video/{yolo26_small,scrfd_10g}` files equal to the model cache. Only after
     1c is merged, and with `OP_MODEL_CACHE_DIR` set for harness runs.
2. **OWNER**: the 5.3 GB only in `stack_assets`:
   - TensorRT engines for the 17 Nov image (useless with today's TensorRT);
   - older ONNX exports of `pe_text_encoder`, `arcface_*_dynamic*`.

   Recommendation: archive to `<nas>` under the AI models folder, then delete. All of it can be rebuilt
   with `export/` and the installer's `models install`.
3. Then retire `artifacts_local/plan_hub/tools/stack_assets.py`. Its `gpu-stack` worktree is gone; its
   README and COORDINATOR lines go too.
4. Move `artifacts_local/stack_assets/MANIFEST` to `artifacts_local/storage_layout/` as history.

Check:
- the live install is untouched (it mounts only the model cache): `./openprocessor models` all READY;
- `du -xsh $R/artifacts_local/stack_assets`.

Rollback: the deleted copies equal the model cache byte for byte.

### Step 7: hard-link the read-only data sets

Scope: only files that no process writes:
- `op-combined/source/*` (mounted read-only into every container) and `op-combined/inputs/*`;
- the registered sets in `<scratch>/op-data` and `artifacts_local/datasets`. Registry rule: "read-only;
  never edit".

Never link: `*/data/store/`, `*/install/data/`, Postgres or Valkey data, `*_work/`, `gate_geotag*`, model
caches (handled in step 6) or Trivy caches.

```bash
R=<repo>; S=<scratch>; SRC=$R/.claude/tmp/op-combined
DIRS=("$SRC/source" "$SRC/inputs" "$R/artifacts_local/datasets" "$S/op-data")
EXCL='(/data/store/|/install/data/|_work/|/gate_geotag|/postgres/|/valkey/)'
# dry run: prints each pair and "Would link N files, would save X bytes"
hardlink --dry-run --ignore-time --keep-oldest --minimum-size 16K --exclude "$EXCL" -v "${DIRS[@]}" \
  > "$R/artifacts_local/storage_layout/hardlink_dryrun_$(date +%F).txt"
```

Flags:
- `--ignore-time`: copies made with `cp` have new mtimes.
- `--keep-oldest`: the canonical inode is the oldest file.
- Mode and owner must match (the default). A file with another mode is left alone. That is safer than `-c`.

Check the dry run before applying:
- the summary is 25-32 GB;
- no path matches `$EXCL` (`rg -c '/data/store/|_work/' <file>` prints 0);
- spot-check 5 pairs with `cmp`.

Apply: the same command without `--dry-run`, through `oplock.sh shared`, under `nice -n 19 ionice -c3`.
hardlink links to a temporary name and renames it over the duplicate, so a reader never sees a missing file.

After applying:
- In the linked set folders only (never the store), make the linked files read-only:
  `find <set dirs> -xdev -type f -links +1 -print0 | xargs -0 chmod a-w`. An accidental in-place write then
  fails loudly instead of changing every copy. Directories stay writable, so the owner can still delete.
- Re-run the step 0 `du` of those folders: the total drop equals the summary.
- `df` gains the same amount.
- The live install still serves: `login_check.py` passes, and a source thumbnail and an image route return
  200 (step 8 W8 commands).

Rollback: not needed for correctness, because the bytes are identical. To split one file again:
`cp --remove-destination <f> <f>.tmp && mv <f>.tmp <f>`.

### Step 8: QUIET WINDOW: move the install, model cache and datasets

Preconditions, all of them:
- the peer session's explicit all-clear, relayed by the coordinator;
- no gate row or job is running on `op-combined`;
- `uptime` shows normal load;
- the owner's choices from 2.1 and 2.2.

Plan 60 to 90 minutes. Most of it is the installer's re-run and its health wait.

Names used below:

```bash
OLD=<repo>/.claude/tmp/op-combined
NEW=<repo>/artifacts_local/deploy/op-combined          # 2.1 option A
MC_OLD=<repo>/.claude/tmp/ch6-gate/model-cache
MC_NEW=<repo>/artifacts_local/models/model-cache
echo "$OLD $NEW $MC_OLD $MC_NEW"
```

**W1. Backup and record.**
- Run `./openprocessor backup now` in `$OLD/install`, then `./openprocessor backup verify`.
- Save `docker compose -p op-combined ps --format json` to `$OLD/logs/pre_move_ps.json`.
- Save the project count printed by `python3 $OLD/login_check.py <lan-url>`.
- Save `docker volume inspect op-combined_openprocessor-store` to `$OLD/logs/pre_move_store_volume.json`.

**W2. Prove the volume-removal behaviour on a throwaway volume** (Docker's local driver with
`type=none,o=bind`):
1. make a folder in `.claude/tmp` with one file;
2. `docker volume create --driver local -o type=none -o o=bind -o device=<that folder> op-move-probe`;
3. `docker run --rm -v op-move-probe:/d alpine ls /d`;
4. `docker volume rm op-move-probe`;
5. the file must still exist.

If it does not, STOP: the store volume cannot be re-pointed this way. Report back.

**W3. Stop.**
1. In `$OLD/install`: `./openprocessor stop`.
2. Then `docker compose -p op-combined down --remove-orphans`, never `-v`
   ([compose down](https://docs.docker.com/reference/cli/docker/compose/down/)).
3. Check: `docker ps -a -q --filter label=com.docker.compose.project=op-combined` is empty.
4. Check: no container mounts anything under `$OLD` or `$MC_OLD`. Use the mount scan `op_cleanup.sh` uses:
   `docker inspect -f '{{range .Mounts}}{{.Source}}{{"\n"}}{{end}}'` over `docker ps -aq`.

**W4. Move** (both renames on one filesystem):
1. `[[ $(stat -c %d "$OLD") == $(stat -c %d "$(dirname "$NEW")") ]]`
2. `mkdir -p "$(dirname "$NEW")" "$(dirname "$MC_NEW")"`
3. `mv "$OLD" "$NEW"` and `mv "$MC_OLD" "$MC_NEW"`
4. `rmdir <repo>/.claude/tmp/ch6-gate`

**W5. Re-point.**
1. `docker volume rm op-combined_openprocessor-store`. W2 proved this leaves the folder. Its device names
   the old path, and Docker keeps a volume's options for its whole life.
2. Back up and update `$NEW/install/.install/state.json`:
   `jq --arg d "$NEW/install" '.install_dir=$d'`, written to a temp file, then `mv`. The installer
   refuses a dir whose state names another dir (`classify_install_dir`).
3. Back up and update `$NEW/install/.install/managed.env`: in the three keys `OP_DATA_DIR`,
   `OP_SOURCE_ROOT_HOST` and `OP_MODEL_CACHE_DIR`, replace the old prefix with `$NEW` (and `$MC_NEW`).
4. In the operator scripts, replace `$OLD` with `$NEW` and the model-cache path with `$MC_NEW`:
   - `$NEW/install_w26.sh` (its `T=` and `--model-cache`);
   - `api.sh`, `login_check.py`, `wait_job.sh`, `graph_then_memories.sh`, `requeue_refused.py`;
   - the live runbooks `artifacts_local/reports/gates/combined/INSTANCE.md` and
     `artifacts_local/plan_hub/COMBINED_GATE_RUN.md`.

   Leave older logs and wave scripts as history.
5. `.env` (agents must not read it): the installer re-run in W6 rewrites `OP_DATA_DIR`,
   `OP_SOURCE_ROOT_HOST` and `OP_MODEL_CACHE_DIR` from its flags. **OWNER** runs
   `! rg -c '\.claude/tmp/' <NEW>/install/.env`. Any count above 0 names another key that holds the old
   path; the owner edits those lines.

**W6. Bring up through the installer** (the documented way to change these paths: an explicit flag wins over
`.env`):
- Run `bash $NEW/install_w26.sh <live-tag> $NEW/bundle_w26b_6340630c1` in the background. Wait for the
  completion notification.
- Its flags now carry `--dir $NEW/install --data-dir $NEW/data --source-root $NEW/source --model-cache $MC_NEW`.
  The other flags are unchanged: tiers, GPU plan on GPU 2 and 0, never 1, `--extra-source-root`, LAN.

**W7. If the installer refuses**, start with the CLI instead: `./openprocessor start` in `$NEW/install`.
This needs the `.env` keys from W5.5 to hold the new paths (the owner edits them), then run the W8
checks.

**W8. Verify**, all of these:
- `./openprocessor status` shows everything healthy;
- `./openprocessor health` passes;
- `./openprocessor models` shows every model READY;
- the mount scan shows no source under `.claude/tmp`. Every bind source is under `$NEW` or `$MC_NEW`, or is
  the NAS photo root;
- `docker volume inspect op-combined_openprocessor-store` shows the device `$NEW/data/store`;
- `python3 $NEW/login_check.py <lan-url>` prints `login 200`, `session 200`, `projects 200 <same count as W1>`
  and `page 200`;
- one `/data/source` photo, one store original and one thumbnail return 200 through `$NEW/api.sh GET ...`.
  Use paths taken from W1, from a project's item list;
- a small ingest of 10 photos from a public set completes;
- `df` is unchanged, give or take a few MB (renames only).

**W9. Rollback** (if any W8 check fails and the fix is not obvious within 15 minutes):
1. `docker compose -p op-combined down --remove-orphans` (no `-v`).
2. `docker volume rm op-combined_openprocessor-store`.
3. Restore `state.json` and `managed.env` from their backups.
4. `mv "$NEW" "$OLD"` and `mv "$MC_NEW" "$MC_OLD"`.
5. Re-run the original `install_w26.sh` with the old paths. Its flags write the old values back into `.env`.
6. Run the W8 checks.

**W10. Datasets (2.2 option A), same window, after W8 is green.**
1. Name check: `comm -12 <(ls <scratch>/op-data) <(ls <repo>/artifacts_local/datasets)` must be empty.
2. Move each entry: `mv <scratch>/op-data/<name> <repo>/artifacts_local/datasets/<name>`.
   `README_KEEP.txt` becomes a section of `REGISTRY.md`.
3. `rmdir <scratch>/op-data`.
4. Bridge for the peer session: `ln -s <repo>/artifacts_local/datasets <scratch>/op-data`. Step 10 removes it.
5. Rewrite references with `sed` on the files from
   `rg -l --no-ignore '<scratch>/op-data' <repo>/artifacts_local <repo>/.claude/tmp`. Skip `*.log`, `*.jsonl`
   and the evidence TSVs.
6. Rewrite `engine_lists/engine_*.txt` to paths relative to `op-bench-v1`, and update their `.json`
   `list_sha256` values.
7. In `registry.json`, record `"identity_previous"` for the four rows, then render `REGISTRY.md` with
   `tools/render_md.py`.
8. Check: `tools/verify_pins.py` and the `op-bench-v1` `SHA256SUMS` check (`sha256sum -c --quiet` in
   `op-bench-v1`) pass; and every registry `nvme` path exists.

**W11. All-clear back to the peer**, with the new paths:
- install `$NEW`;
- model cache `$MC_NEW`;
- datasets `<repo>/artifacts_local/datasets` (the bridge link stays until the peer confirms).

### Step 9: dataset index and durable copies

`registry.json` stays the one source. `INDEX.md` is a short view rendered from it, so the two cannot drift.

1. Extend `artifacts_local/datasets/tools/build_registry.py` and `render_md.py`:
   - add the fields `used_by` (scripts or tests and the gate that read the set) and `rebuild` (`restore.sh
     <set>` from `<nas-datasets>`, a fetch script with its pin, or "derived: <script>");
   - render `artifacts_local/datasets/INDEX.md` with one row per kept set: name, path, size, public or
     private, used by, how to rebuild or re-download;
   - `REGISTRY.md` keeps the full evidence table.
2. Add rows for the 23 unregistered entries found on 5 Dec:
   - work folders: `c9-ek9`, `c9-rn9`, `commons_events_work`, `commons_faces_cache`, `commons_faces_grow`,
     `gate_c10_work`, `gate_geotag`, `gate_geotag3`, `gate_geotag_photos`, `lookup_sets_work`,
     `utility_kinds_work`, `vecdb`;
   - sets: `coco_heic_400`, `coco_train2017_100k` (16 GB; derived from the COCO train zip on `<nas-datasets>`
     by `scripts/bench/final/distinct_sets.py`), `openimages`, `r6_pairs`, `unsplash_lite`,
     `video_testset_public`, `video_set_v` (15 GB);
   - the private ones (see the companion file).

   Each row gets a role: `standard`, `reference` or `work`. **OWNER/peer**: a `work` row is deleted once its
   gate is closed and its evidence is in `artifacts_local/reports/`.
3. Durability ("the files we need are kept"): every public set marked `standard` or `reference` with no
   `<nas-datasets>` copy is copied there and verified by manifest, using the existing `copy_to_nas.sh`
   and `verify_nas.sh`. On 5 Dec these had none: `metadata_testset` (47 GB), `library_base_500k`,
   `commons_faces`, `video_testset`, `video_set_v`, `coco_train2017_100k`.
   - This copy is on another drive, so it is not an NVMe duplicate.
   - Private sets go to a NAS private folder only on the owner's word.
4. **OWNER**, cold-storage candidates: NVMe copies that could be deleted once their NAS copy is verified.
   Examples: `metadata_testset` (47 GB) if no current test reads it; `coco_train2017_100k` (rebuildable).
   No deletion without the owner's yes; deletions go through the guarded script.

Check: `INDEX.md` lists every folder in the dataset home (a test in `build_registry.py --check` that fails
on an unlisted folder or a missing path).

### Step 10: close-out

1. After the peer confirms its scripts use the new paths:
   - `rm <scratch>/op-data` (the link only; check `[[ -L ]]` first);
   - `rg -l --no-ignore '<scratch>/op-data|\.claude/tmp/op-combined|ch6-gate/model-cache'` over `<repo>`
     (outside logs and history) prints nothing.
2. When `check_cargo_targets.py` reports no `.git/native-target`:
   - delete that section from `cargo_cache_gc.sh`;
   - delete the `*.bak-<date>` copies.
3. Final storage report: write `artifacts_local/storage_layout/after_<date>.txt` with the step 0 commands,
   plus a before/after table per step. Put the summary in the hand-back.
4. Cleanup pass:
   - `git worktree list` shows only live worktrees;
   - no `.claude/tmp` scratch of this task is left;
   - remove the finished modes from the guarded script, as the owner's delete rule asks.
5. Delete this plan file once its steps are done (plan lifecycle, `docs/design/README.md`). Move what must
   last into `CONTRIBUTING.md` (cargo target) and `docs/design/engineering_standards.md` (storage homes).

## 5. Follow-ups this plan does not do

- **Installer support for a moved install.** The installer has no supported move:
  - `state.json` pins the install dir;
  - the store volume keeps the old data-dir path.

  A product change would let `setup-openprocessor.sh` adopt a moved install dir whose old path no longer
  exists, and re-create a bind store volume whose device differs while no container uses it (in
  `scripts/lib/data_dir.sh`). It needs tests and an `INSTALLATION.md` section. W5.1 and W5.2 do this by
  hand once. File it as a tracked issue.
- **Local backup on the same drive.** `install/library-backup` (3.4 GB restic repository) sits on the same
  NVMe as the data it protects. **OWNER**: add a `<nas>` target
  (`./openprocessor backup target add nas --repository <nas path> --create`) and decide whether to keep
  the local one.
- **Docker volumes on `<nas>`:** 2,649 local volumes, 111 GB reclaimable, mostly anonymous test volumes.
  Clean them with a filtered, listed removal only: no `prune --volumes`. A separate owner decision.
- **Home-folder caches** (root disk, shared with other projects): unchanged.

## 6. Owner decisions (answered 5 Dec 2026)

1. **Where the shared install lives (2.1): option A**, `<repo>/artifacts_local/deploy/op-combined`. The move
   happens in the w27 install window (step 8), with the installer flags pointing at the new paths.
2. **The one dataset home (2.2): option A**, `<repo>/artifacts_local/datasets`. The engine lists are made
   relative.
3. **NAS archive approved** under `<nas>/ai/` (its existing `datasets`, `models` and `cache` folders).
   - What goes there: cold sets, finished research captures (for example the raw steps of
     `artifacts_local/native_engine/n1`), old screen-review screenshot rounds and older baselines.
   - Each archived item is documented so it can be used later, in two places:
     - an index on the NAS side;
     - a row in `artifacts_local/datasets/INDEX.md` with the NAS path and how to bring it back.
   - The NVMe copy is removed only after both of these:
     - the NAS copy is verified: size, plus sha256 of a sample or a full manifest;
     - the results and evidence are saved.
   - Hot test sets that every wave or benchmark uses stay on the NVMe.
   - NAS copies of the NAS-less public sets (step 9) are approved.
4. **The owner's private photos never go to `<nas>/ai`.** `private_lib_sample_v1` stays where it is.
   The other private sets stay on the NVMe too, so no NAS private folder is made.
5. **The 5.3 GB only in `stack_assets` (step 6):** copy to the NAS model archive, verify, then delete.
6. **Docker tags (step 4):** keep `ffmpeg-base:8.1.3-2-nofdk`. Remove the `s-trial-triton:*` tags.
   `s-w2-triton-fixed:libxml2` was not named in the answer, so keep it until the owner says.
7. **Work folders** (`gate_c10_work` and the other `*_work` and `gate_*` sets): delete each one once its
   chapter is tagged (step 9).
8. **NAS backup target for the install (section 5): yes.**
9. **Still open:** `OP_MODEL_CACHE_DIR=<repo>/artifacts_local/models/model-cache` in `<repo>/.env` for the
   dev stack. Agents do not edit `.env`, so the owner adds this line himself.

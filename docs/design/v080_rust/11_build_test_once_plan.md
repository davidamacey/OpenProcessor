# Plan 11: build once, test once (v0.8 finish)

Status: **built.** Built: the round runner and the test tiers, merged. Open: none.

Owner, 11 Dec: the work is slow because the same builds and tests run again and again; find a way to code,
build and test without repeating them, so the image pipeline (FP16, native kernels, TensorRT) reaches the
deployment comparisons quickly. No shortcuts: every check still runs, once, on the tree it proves.

## 1. Where the time went (10-11 Dec, measured from the session)

| Cost | Cause | Times |
|---|---|---|
| Full kernel rebuild after a merge, 20-30 min | two lanes edited the kernel crate (`engine/crates/op-nn-kernels`, generated PTX, cubins, manifests); a text merge of generated files is never trusted, so every area is rebuilt | 4 |
| Merge-commit hooks, about 20 min | the `cargo test (engine/)` hook runs the whole workspace on every merge commit, also when the merge touched one crate | about 12 |
| Install attempts, 1 h or more each | each attempt found one bug (TensorRT scratch alignment, AutoCast memory, interrupted upgrade, AutoCast subgraph); the next only after a full image build and install | 4 |
| Re-runs of tests already green | lanes and the coordinator ran the same suites on unchanged code | many |

## 2. The rules

### 2.1 One kernel writer per wave
- Only one lane per wave may change `engine/crates/op-nn-kernels/` and `engine/kernels/` (sources and generated
  files). It is named in the wave's lane table. Its kernel build runs once, in that lane, after its last source
  change; the generated files it commits are the ones every later lane uses.
- Other lanes consume kernels read-only. A lane that needs a kernel change asks the kernel lane (one queue).
- Check: `scripts/codegen/check_kernel_writer.py` fails a merge into the integration branch when the lane
  changed kernel paths and is not the wave's kernel lane, or when kernel paths changed on the integration branch
  since the lane's base (then the lane rebases on the new kernels instead of text-merging generated files).
  The repo has no merge script, so the coordinator runs it before each `git merge --no-ff`:
  `scripts/codegen/check_kernel_writer.py --lane lane/NAME --integration int/v080 --kernel-lane KERNELLANE`
  (or `OP_KERNEL_LANE=KERNELLANE` in the environment; the wave's lane table is the one place the name is
  written). Exit 0 passes, 1 refuses with the next step in the message, 2 is a git error. Kernel paths:
  `engine/kernels/` (the `op-nn-kernels` crate, manifests, tolerances), `engine/crates/gpu_kernels_ptx_*`,
  `engine/crates/frame_engine_cubins`, `engine/crates/frame_engine/kernels` and
  `engine/crates/gpu_nn/src/kernels/embedded.rs`.

### 2.2 Hooks prove what the commit changed; the wave proves the whole
- The Rust test hook runs the tests of the crates the commit changes and the crates that depend on them
  (reverse dependencies from `cargo metadata`), not the whole workspace. Clippy and doc hooks get the same scope.
  A dev-dependency is not passed on to a crate's dependents
  (https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#development-dependencies), so a
  dev-dependency edge selects the crate that declares it and the walk stops there. A file one crate reads from
  another with no dependency between them (the model server's protos, golden files) is listed in
  `scripts/codegen/cargo_affected.py`, and a test scans the sources for an unlisted read.
  The test hook uses `cargo nextest run` (https://nexte.st/docs/running/) and then `cargo test --doc`, which
  nextest does not run (https://nexte.st/).
  The full workspace run stays: once per wave, on the merged tree (and in CI).
- Python lanes run their targeted tests; the wave runs the offline suite once. Evaluate `pytest-testmon`
  (selects the tests whose covered code changed) for lane runs only; the wave keeps the full run.
- This narrows what a hook runs; no hook is skipped or bypassed (`--no-verify` stays forbidden).
- Built: `scripts/dev/native_cargo_scoped.sh test|clippy|doc FILES` (the hooks `cargo-test`, `cargo-clippy`,
  `cargo-doc`, now `pass_filenames: true`) asks `scripts/codegen/cargo_affected.py`, which reads
  `cargo metadata --no-deps` and prints `-p a -p b ...` or `--workspace`. The whole workspace runs for
  `engine/Cargo.lock`, the workspace `Cargo.toml`, a toolchain file, `engine/.cargo/`, `clippy.toml`, an engine
  file no crate owns, a merge in progress whose diff cannot be read, and when `OP_CARGO_SCOPE=workspace` is set
  (the wave runner sets it). pre-commit hands a merge commit only its conflicted files, so the script adds the
  merge diff itself. CI keeps its full `native` job; `cargo-fmt`, `cargo-deny`, `cargo-shear`,
  `cargo-check-device-tests` and `engine-kernels` are unchanged.

### 2.3 A green result is not re-run on unchanged inputs
- A ledger (`.claude/work/test_ledger.json`, private) records each suite's last green run with the inputs that
  decide it: the tree hash of the crate or test folder and its dependencies, `Cargo.lock`, the kernel manifest
  digest, the image digest for image checks, and the GPU model for device rows.
- The wave runner skips a suite whose inputs match a green entry and says so in its report; a red always re-runs
  after a fix. Device rows are keyed on the kernel manifest and the crate tree, so a Python-only change never
  re-runs a GPU leg.
- Built: `scripts/codegen/test_ledger.py run SUITE [--input PATH]... [--crate NAME]... [--value KEY=VAL]... -- CMD...`
  (also `check`, `record`, `list`; its docstring has the three typical rows). `--crate` takes the crate directory,
  its dependencies and `engine/Cargo.lock`. The wave runner is not wired to it yet: owed to the wave runner's owner.

### 2.4 The install path is tested in steps before a full install
- `scripts/release/install_steps_check.sh` (new) runs the installer's model steps in the product images, without
  compose and without touching any stack: weights install, `engines needed`, the engine build per model, and an
  engine preload. It uses a scratch models folder, a named spare GPU and a container memory cap (default 96 GB),
  and records wall time and peak memory per model.
- Built: `scripts/release/install_steps_check.sh --models-dir DIR --image-tag TAG --gpu N [--memory 96g]
  [--group yolo]... [--report FILE]`; the report is JSON, one row per step with `seconds` and `peak_mib`. It calls
  `_ms_install_weights`, `_ms_engines_needed` and `_ms_engines_build_from` of `scripts/lib/model_setup.sh` through a
  `dc` that turns their compose `run` into `docker run`.
- It runs once per image build, minutes per model, before any full install. A full install then proves the
  installer flow itself (consent, backup, resume, health), not model building.

### 2.5 Images and bundles once per wave
- Images are built once per wave from the merged commit and tagged with it; the bundle comes from the same
  commit. Every check of that wave (install steps, full install, benchmarks) uses those images. A fix found in
  the wave goes into the next wave's build, not a rebuild per fix.

## 3. The comparisons this pipeline serves

| Id | Stack | Notes |
|---|---|---|
| A | Python engine + Triton (tag `baseline-python-before-rust`) | plan 05 section 5 |
| B | Rust front, Python API, Triton/TensorRT (published v0.7.0) | the "Rust to NVIDIA stack" |
| C1 | v0.8, native kernels (cuda-oxide), FP32 / TF32 / FP16 | `OP_FRAME_ENGINE_EXECUTOR=rust` |
| C2 | v0.8, in-process TensorRT executor, FP32 / FP16 | `OP_FRAME_ENGINE_EXECUTOR=tensorrt` |
| I | Immich v3.4.2 (headline) and v4.0.0-rc.1 (informational) against C1 / C2 | default, stage-matched (`photo_library`), model-matched cells; RUNBOOK |

Also worth a row, each a column of the same tables, not a new bed:
- precision per stack (FP32 / FP16), already in C1 and C2;
- layout `home` against `scale` (plan 07) on the same images;
- video: DeepStream (B) against our video service (C), after the video gate;
- per-model microbenchmarks (native kernel against TensorRT, same weights, same card), the table that explains
  the pipeline numbers;
- another card generation (RTX 40 / 50) when one is available (plan 05).

## 4. Order of work

1. Now: the hook scope (2.2), the kernel-writer check (2.1) and the install steps check (2.4), in one lane,
   tests red first; the ledger (2.3) in the same lane if it stays small, else the next wave.
2. The next wave uses them: one image build, the install steps check, one full install, one test sweep.
3. The comparisons in section 3 run on that wave's images.

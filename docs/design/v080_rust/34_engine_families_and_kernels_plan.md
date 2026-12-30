# Plan 34: every YOLO26 task in the Rust engine, and our kernels against TensorRT's list

> **Status:** plan, 25 Dec 2026, second version after the independent review
> ([`34_plan_review.md`](34_plan_review.md), problems C1 to C28, answered one by one in section H). Side branch
> `int/engine-speed`, worktree `.claude/worktrees/engine-speed`. It continues [plan 33](33_engine_speed_plan.md) and
> does not replace it. Nothing here is in a release. The release scope is frozen, so every item marked **product**
> stays on this branch until the owner says otherwise. Nothing was built, run or measured for this plan. Names were
> read in the code at `2bbcddec37`.

Short paths: `FE/` = `engine/crates/frame_engine/src/`, `Y/` = `engine/crates/yolors/src/`,
`GN/` = `engine/crates/gpu_nn/src/`, `NC/` = `GN/net/cuda/`, `K/` = `engine/kernels/op-nn-kernels/src/`,
`RT/` = `engine/crates/gpu_runtime/src/`, `KIT/` = `scripts/bench/engine_speed/`.
Findings are cited as in plan 33: `12:Y1`, `13:N0`, `04:K1`, `03:R3`, `11 row 4` (file 11, table row 4).

## A. Purpose and rules

**The user's job.** The frame engine decodes each photo once on the card and runs every model on it at ingest. A
detector finds the objects. The user later labels them in his own classes and trains a model. The engine should be
as fast and as complete as the cards allow.

**The owner's four points (25 Dec 2026).**

1. The whole YOLO26 family works in the Rust image engine: detect, segment, pose, oriented boxes, classify. It
   stands next to faces, the CLIP and PE encoders and PaddleOCR.
2. Everything TensorRT does that is documented is applied in our own kernels where it can be. TensorRT stays the
   choice wherever it still measures faster. The `auto` executor setting already works that way
   (`FE/models/executor.rs`, `VERDICTS` and `resolve`).
3. Batching, automatic batching, sizing and asynchronous requests are part of the same work.
4. The other project on this host compiles and tests first. Here we code, document and prepare. Only light checks run
   now.

**Two stages** (plan 33 section 6). Stage A: one compile at a time, 8 jobs, niced, on the one shared build folder.
Stage B: the heavy wave, when the host and one card are free. A lane of this plan writes code and tests without
compiling and **stays uncommitted in its worktree until its compile slot**, because the commit hooks under
`engine/` compile and test (plan 33 section 3). Its hand-back lists every file touched and every test as "pending
compile" or "owed to stage B".

**A lane without a card is not started.** Several lanes below are one row of a table because they wait for a
measurement or for the owner. Their card is written when that is in, and reviewed like this plan was.

**Figures.** No tracked file carries a paired figure of TensorRT against our kernels until licence record BL-1 is
closed and the owner approves (plan 05 section 5.6). Tracked files hold our own times, our own arithmetic and the
words "ahead" or "behind". Paired rows go to `artifacts_local/engine_speed/private_rows/` (git-ignored).

**Answers.** A card changes no answer unless it says so and names its accuracy bar. "Exact" means bytes, compared on
a card (plan 12 section 7, checklist item 3). No bar in `engine/kernels/tolerances.toml`,
`scripts/bench/parity_gates.json` or `contracts/json/precision_accuracy.json` is widened.

**Standards per kind of change.**

| Kind | Gates and rules |
|---|---|
| Rust | `cargo fmt`, clippy pedantic with `-D warnings`, `cargo doc`, `cargo test`, `cargo deny`, `cargo shear`. No `unwrap` or `expect` outside tests. Typed errors. `// SAFETY:` on every `unsafe`. `#[expect(.., reason)]`, never `#[allow]`. Crate edges follow `CRATE_DEPENDENCIES` in `scripts/codegen/check_layering.py`. A `pub` item named only by tests fails `check_rust_unused_pub.py`, so a function is added in the card of its first caller |
| Device tests | A test that needs a card goes in a NEW file under the crate's `tests/` folder. Every test there is `#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]` (hook `check-device-tests`). Hook `check-test-skips` counts `#[ignore` in all other files against a baseline that only shrinks. `yolors` and `gpu_nn` list their gated targets as `[[test]]` entries with `required-features`. `frame_engine` lists none, so cargo finds a new file there by itself |
| `[[test]]` entries | A lane does **not** edit `engine/crates/yolors/Cargo.toml` or `engine/crates/gpu_nn/Cargo.toml`. It gives its four lines in the hand-back and the coordinator adds them at the lane's compile slot, in the same commit as the test file (cargo refuses an entry whose file is missing) |
| No dead code | A replaced path is deleted in the same commit. A setting or a test arm does not outlive its test: the card names the commit that deletes it |
| Contracts | `make contracts` output is committed with the change. Hooks `api-contracts-drift`, the plan-build-cases check and `yolo-architectures-contract-drift` reject drift |
| Settings | A new `OP_*` variable is read once, has a row in `src/config/env_catalog.toml`, a case in `engine/crates/frame_engine/tests/golden/settings_cases.json`, a docs line and a test for a malformed value (plan 33 section 3) |
| Class identity | The wire carries the head's class number. The name is joined from that model's own list. A number never crosses a model boundary (`12`, correctness note 1) |
| Fail closed | A stale table, a wrong card, an unknown task or an ambiguous state refuses the load. It never falls back in silence |
| File size | 1000 lines for code, 1500 for tests (`scripts/codegen/check_file_size.py`). Near the cap: `FE/models/families.rs` 897, `NC/trunk/session.rs` 897, `FE/wire/plan.rs` 859, `src/domain/frame_engine_wire.py` 863. New YOLO code in the engine goes into files under `FE/models/yolo/`, not into `families.rs` |
| Kernels | See "How a kernel lane works" in group 6 |

## B. Part 1: measurements that decide the order (stage B steps)

**The ordered commands of every step here are in [the stage B runbook](36_stage_b_runbook.md); where they differ, the runbook is right.**

Each step is cheap. Each names what it decides. All use the kit as it is merged at `7546a9ca86`: thread times
(`KIT/thread_time.py`), card power and temperature in every photo row, and the judged compare. The A B B A form is

```bash
scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen BIN --results $RESULTS "name=--env KEY=VALUE"
.venv/bin/python scripts/bench/engine_speed/report.py compare \
    -a $RESULTS/rows/photos_ab_name_r*a.jsonl -b $RESULTS/rows/photos_ab_name_r*b.jsonl
```

The base leg is the engine with no options. A verdict of `faster` or `slower` needs a difference above twice the
spread of the A legs. Where both legs of a test need common options (M3, M4), lane `fam-kitplans` adds a
`--common "<options>"` argument to `settings_ab.sh`, applied to every leg.

**"No answer change" between two arms** is judged per photo, not over a time window: see lane `fam-loadgen`. The
load client runs for a time window and walks its list round robin, so two arms answer different photos. The compare
therefore looks at the photos both arms saw.

**M1. The traced run: card work, gaps and host time for one call** (`11` row 3, `03` section E2).

- What exists: `scripts/bench/nsys_photo.py` runs the host binary `op-frame-engine` under `nsys profile` with
  `--trace=cuda,nvtx --cuda-graph-trace=node`, with `op-fe-loadgen` as the client. It writes three summary tables.
  It needs host binaries, because the engine image carries no `nsys`. `nsys` is in the host's CUDA toolkit. The
  engine is always started as the profiler's child. A profiler is never attached to a live engine.
- What is missing: the split per model stream. Lane `fam-trace` writes `KIT/trace_split.py`. It groups by thread
  id, so it does not wait for the new thread names.
- Commands, after the host build of stage B step 1:

```bash
.venv/bin/python scripts/bench/nsys_photo.py --engine-binary <build>/release/op-frame-engine \
    --loadgen-binary <build>/release/op-fe-loadgen --plan-file <plans>/library_full.json \
    --list <lists>/coco_0.3mp.txt --model-dir <models> --out-dir <out>/trace_full --in-flight 32 \
    --photos 2000 --duration 60 --name library_full_32
.venv/bin/python scripts/bench/engine_speed/trace_split.py <out>/trace_full/library_full_32.nsys-rep --table
```

  Three runs: `library_full` at 32 in flight, `only_ocr` at 32, `library_full_no_ocr` at 32 (a plan of `fam-kitplans`).
- Node-level graph tracing adds time to every node. So the **shares** of this run are used and its totals are not.
- It decides: (a) card time near wall time for the text detector means the card is full, and `fam-trt-inflight`
  drops behind the kernel work. (b) Gaps between nodes mean other streams took turns: `fam-trt-inflight` and
  `fam-idle-batch` go first. (c) Time after the last node means the host: `fam-waits` and the read path go first.
  (d) The share of each kernel in a batch ranks the kernel lanes of group 6 (step S0 of plan 12 and item `13:N2`,
  still owed).

**M2. Per-thread time.** `KIT/thread_time.py` splits each thread into running, waiting for a CPU and blocked. It
decides `OP_FRAME_ENGINE_WAIT`: `block` becomes the default when CPU per photo falls and no row is slower beyond the
spread, at 1 and at 128 photos in flight. Note for the reading: `spin` does not reach the launched batches of our
own executor. Their events are made with the blocking flag in every mode (`NC/graph/launch.rs:64`). If a true spin
leg is wanted there, that line is the place.

**M3. The gate test** (`13:N0`). One image, legs A B B A. The arm is a word in the tile table file.

```bash
yolors tune <models>/paddleocr_det_trt_uint8/1 --write <out>/rule.json \
    --card-name "<name>" --compute-capability <major.minor>
yolors tune <models>/paddleocr_det_trt_uint8/1 --write <out>/gate_apart.json --arm gate_apart \
    --card-name "<name>" --compute-capability <major.minor>
scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen BIN --results $RESULTS \
    --common "--env OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=rust --env OP_FRAME_ENGINE_OCR_PRECISION=fp16 --env OP_FRAME_ENGINE_TILE_TABLE=<rule.json>" \
    "gate_apart=--env OP_FRAME_ENGINE_TILE_TABLE=<gate_apart.json>"
```

  `--write` with no `--rule` writes an empty list of rows, which means "the rule". `yolors tune` reads a YOLO
  manifest today. Whether it accepts the text detector's folder for an empty table was not determined. If not, the
  two files are written from any YOLO model: an empty table and an arm word do not depend on the model. Read
  `op_frame_engine_model_executor` first, to be sure our executor ran. It decides: text detector time per call falls
  beyond the spread with the gate apart: lane `fam-gate` runs. No change: the joined gate stays and the arm is
  deleted. The per-photo compare must show no changed photo beyond those that also differ between the two A legs.

**M4. The tile test** (`12:Y1`, `13:N1`). No server needed for the first pass.

```bash
yolors tune <model>/1 --rule narrow --write <out>/narrow.json --card-name "<name>" --compute-capability <major.minor>
yolors bench <model>/1 --precision fp16 --batches 1,2,4,8,16 --inputs <pinned inputs> [--tiles <out>/narrow.json]
```

  Models: `yolo26_small_trt`, `yolov11_small_trt_end2end`, `yolo26_small_pose`. (The SCRFD leg cannot run as built:
  `permodel_timing_device.rs` takes no table and `tune` writes YOLO rows only.) `--inputs` comes from `scripts/research/detector_speed/input_pin.py`. Legs
  A B B A in one sitting. A narrow table also decides batches 2 to 7, because batch 8 shares the bucket "2 to 8".
  That is why batches 2 and 4 are in the run: they must not move. Then the same through the engine with the table
  setting and `OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust`, plans `only_detect` and `only_pose` at 8 and 32 in
  flight. It decides: narrow wins at batch 8 and 16: lane `fam-tile-rule` runs and the sweep table becomes the
  product input. Wide wins: the rule stays and only the sweep table is added.

**M5. The sweep.** `yolors sweep <model>/1 --out <table>` for the three models of M4, on each card model we serve
(RTX A6000, RTX 3080 Ti). The card must be idle. Acceptance: the swept table is no slower than the rule on every
model and batch, beyond the spread, and the tool printed no warning for batch 2 or 4.

**M6. Each engine at batch 1, 2, 4, 8** (`11` row 8). On an idle card: the ignored tests of
`engine/crates/frame_engine/tests/permodel_timing_device.rs` (`yolo_detector`, `plate_detector`, `scrfd`,
`arcface`, `pe_image_336`, `pe_crop_224`, `plate_reader`, `ocr_detector`, `ocr_recogniser`), with the batch plan
changed to 1, 2, 4, 8 (and 16 where the model's limit allows). `scripts/test/gpu_device_tests.sh --print-filter`
prints the filter the script would use. Also read `op_frame_engine_model_batch_rows` from the full-plan row. It
decides: the preferred sizes per model, the sizes `speed-contexts` of plan 33 keeps, and whether batching is worth
more code for that model at all.

**M7. Executors compared per model. Private rows only.** The same test file, with `yolo26_detector_native_only`
changed as `12` section B says: call `table` in place of `table_native`, batches 1, 8, 16. Rows go to
`artifacts_local/engine_speed/private_rows/executor_rows.jsonl`. The tracked result table carries, per family, only "TensorRT
ahead", "ours ahead" or "within spread" and the batch range. No figure. It decides the verdicts of section F.

**M8. The single-task plans of file 12** (its section "The plans to measure", from line 353): `only_pose`,
`detect_pose`, `only_detect_yolo11`, `two_detectors`, `only_plate_reader`. They decide: the cost of pose beside the
detector (and so whether `fam-one-canvas` is worth its size), the worth of `04:K2`, and the base row for every YOLO
lane. **Added for the owner's point 1:** one run with a detector, pose, an oriented model and a classifier loaded in
one engine at once (the last two as folders with weights in the repository, called as tensor models), which reports
card memory per model and photos per second of `detect_pose` beside them.

**M9. FP16 for the text networks on OUR executor** (`13:N4`). Repeat the method of file 10 with
`OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=rust` and `OP_FRAME_ENGINE_OCR_PRECISION=fp16`. It decides whether
`auto_fp32_reason` (`FE/models/rows_precision.rs`) may change. That is an owner decision (section F).

## C. Part 2: the lanes

Card format: plan 12 section 7 and `01_lane_cards.md`, with the eight-line checklist of plan 12. Every lane follows
plan 33 section 3. Sizes: S is under a day of one lane, M a few days, L more. Model for every lane: Sonnet, high
effort, unless the card says otherwise. "Kind" says engine work, tooling or product. "Blind" says how safe it is to
write without a compiler: safe, risky (expect a real compile pass), or not blind (do not write before the named
thing exists).

### Group 1: arms for the two suspected regressions

#### Tile table, sweep and the gate arm (`fam-tiles`)

- **Goal.** Our own detectors and pose stop losing time to a tile rule nobody measured.
- **Kind.** Engine work. **Base.** `int/engine-speed` now. **Size.** M. **Blind.** Safe for the format, `narrow` and
  the arm. Risky for the sweep, which is new device code.
- **Files.** `GN/net/tune.rs` (with the tests inside it that build a bare array), `NC/lower16.rs`,
  `Y/bin/yolors.rs`, `Y/exec/mod.rs` (the module line), `Y/exec/bench.rs`, `Y/exec/bench/card.rs`, a new
  `Y/exec/sweep.rs`, `engine/crates/yolors/tests/tune_layers.rs`, `engine/crates/yolors/tests/bench_cli.rs` (it
  builds `Request`), `engine/crates/gpu_nn/tests/fuse16_lowering.rs`, a new device test file
  `engine/crates/yolors/tests/device_tile_table_gpu.rs`. Its `[[test]]` lines go in the hand-back (section A).
- **Not.** `FE/` (lane `fam-tiles-engine`), `engine/kernels/`, `fn wide_tile` and its two constants (lane
  `fam-tile-rule`), `BatchBucket` (buckets are not changed in this lane).
- **Change.**
  1. *File format with a card.* Today `TuneTable::to_json` writes a bare array with no card, and nothing writes one.
     The new form is one object: `format` (2), `card` (device name and compute capability), `entries` (the same
     `{key, batch, tile}` rows), `test_arms` (a list of words, empty in a product file). The card type is a small
     new struct `TableCard` in `tune.rs`. `RT/tune.rs` `TuneKey` cannot serve: it also holds the cuBLASLt version
     and is compared whole. `TuneTable` gains the card, `pub fn card(&self)` and
     `pub fn check_card(&self, card: &TableCard) -> Result<(), TuneFileError>`, a pure function that `bench` calls
     here and the engine calls in `fam-tiles-engine`. `from_json` refuses an unknown `format`, an unknown tile name
     and an unknown arm. The bare-array reader is deleted (no shim).
  2. *The narrow rule as a named function.* Split `choose` into `fn narrow(key, batch) -> Tile` (today's body after
     the wide check, unchanged) and `choose` (wide, else narrow). No behaviour change.
  3. *`yolors tune`.* New options: `--write <file>`, `--card-name <name>` and `--compute-capability <major.minor>`
     (both required with `--write`), `--arm <word>` (repeatable), `--rule narrow`. `--write` alone writes an empty
     `entries` list. With `--rule narrow` it writes the tile of `narrow` for every `layer_keys` entry and every
     `BatchBucket`, chosen at the bucket's representative batch: 1, 8 and 16. Host only. `--rule` and `--arm` are
     temporary: `--rule` is deleted when M4 is judged, `--arm` when M3 is judged.
  4. *`yolors bench --tiles <file>`.* `card.rs:154` passes `TuneTable::new()` today. With the flag it passes the
     table read by `from_json`, after `check_card` against the running card.
  5. *`yolors sweep <model> --out <file> [--merge <file>]`* (card only, feature `kernels`). For each `ConvKey` of
     the model and each bucket, at the bucket's representative batch (1, 8, 16): build a one-convolution program of
     that key, lower it once per `Tile` in `Tile::ALL` that the layer can take, replay it `--samples` times after
     `--warmup`, take the median, record the fastest with `TuneTable::record`. The route for a forced tile is the
     one of `engine/crates/gpu_nn/tests/gpu/values.rs`: an `impl TileChoice` that answers one fixed tile, given to
     `launches_fp16`, run by a `Runner`. A tie inside the spread of two repeats keeps the rule's tile. For the
     middle bucket the tool also times the picked tile at batch 2 and 4, and prints a warning when the rule's tile
     is faster there beyond the spread. The doc comment of `record` says that one row serves its whole bucket. The
     tool prints timings and writes only tiles to the file.
  6. *The gate arm.* `TileChoice` (`NC/lower16.rs:32`) gains `fn joined_gate(&self) -> bool` with the default
     `true`. `Tiles<'a>` answers `false` when its table carries the arm word `gate_apart`. In `launches_fp16`
     (`lower16.rs:121`) the variable `fused` itself becomes `None` when it is `Some(Fused::SeGate)` and
     `joined_gate()` is false, before the `match` and before the loop adds `Fused::steps` to the index. Otherwise
     the loop would skip two steps. This arm is deleted by `fam-gate`, or, when M3 shows no gain, by the
     coordinator in one commit that removes `joined_gate`, the arm word and `--arm`.
- **Tests.** Host, red first: a table round trip with its card. A bare array is refused. `check_card` refuses a
  table of another card. `narrow` equals today's `choose` below batch 8 for every fixture key. In
  `fuse16_lowering.rs`, with its `gate_program`: the lowering with the arm has **two** launches more than the joined
  one (the joined gate is one launch for three steps). Device (new file): tiny YOLO rows are byte-identical with the
  rule, with the narrow table and with a table that forces each tile, at batch 1 and 8.
- **Proof in stage B.** M3, M4, M5. The byte test of the gate
  (`the_squeeze_excite_gate_is_the_pool_and_the_two_convolutions_bit_for_bit`) stays green.
- **Answers.** Same bytes (`tune.rs` header: the sum order is the same for every tile).

#### The engine reads the tile table (`fam-tiles-engine`)

- **Goal.** An install serves with the tiles measured on its card.
- **Kind.** Engine work, one new setting. **Base.** After wave 1 is merged and `fam-tiles`. **Size.** S. **Blind.** Safe.
- **Files.** `FE/models/config.rs`, `FE/models/device.rs` (`CudaSessions::new`, the field `tiles`),
  `FE/settings.rs` only if the key list of the settings test lives there, `src/config/env_catalog.toml`,
  `engine/crates/frame_engine/tests/golden/settings_cases.json`, the generated
  `docs-site/docs/configuration/environment-reference.mdx`, a new device test
  `engine/crates/frame_engine/tests/tile_table_device.rs`.
- **Change.** `OP_FRAME_ENGINE_TILE_TABLE` names a file. Empty means the rule. It is read once in
  `FE/models/config.rs` beside `OP_FRAME_ENGINE_EXECUTOR`. `CudaSessions::new` takes the table in place of
  `TuneTable::new()` (`device.rs:77`). A file that does not parse, or that `check_card` refuses for the running
  card, refuses the start with the reason. The start log names the row count, the arms and the families that read
  the table: YOLO, faces and text. `vit_rs` makes its own empty table
  (`engine/crates/vit_rs/src/exec/device/captured.rs:106`), so the plate reader and MobileCLIP keep the rule. That
  is enough for M3 and M4 and is said in the setting's doc line.
- **Tests.** Host: a malformed file refuses the start. A table of another card refuses. Device: one detector call
  answers the same bytes with and without a table.
- **Answers.** Same bytes. **Not decided here:** who writes the table on an install (section F).

#### After M3: the gate apart (`fam-gate`), only if M3 confirms. Not blind: a kernel lane

- **Goal.** The text detector on our executor gets back the time it lost on 12 Dec.
- **Change, in ONE kernel build**, so that no unused kernel entry is left behind. New entry in `K/convmma/se_gate.rs`
  that joins only the two small products and the sigmoid, after the separate average (`ocr16_gpool_f16`, one block
  per 32 channels). The old entry `convmma_se_gate_f16` leaves the source, `engine/kernels/manifest.toml`, the
  tolerance row and the host entry list in the same change. Then several values per turn in the average (`11` row 9).
- **Files besides the kernel area.** `NC/fuse16.rs`, `NC/lower16.rs` (the arm of `fam-tiles` goes),
  `NC/fused_ops.rs` (`gate_op`), `NC/run16.rs:204`, `NC/run.rs:776`, `NC/op_info.rs` (87, 173), `NC/lower.rs` (20,
  458), `NC/mod.rs:80`, `GN/kernels/convmma.rs` (the launcher at 541 and the entry list at 167, 185, 291, 420, which
  `kernel_abi.rs:59` compares with the manifest), `GN/reference/convmma.rs` (390 to 410), and the tests
  `fuse16_lowering.rs`, `numerics_fusions.rs`, `kernel_abi.rs`, `tests/gpu/fusions.rs`.
- **Answers.** Same bytes. The device test compares the new joined pair with its two launches.
- Its full card is written when M3 is in.

#### After M4: the tile rule (`fam-tile-rule`), only if M4 says the wide tiles lose

- **Goal.** A card with no measured row still gets a tile that keeps its tensor cores fed.
- **Kind.** Engine work. **Base.** After M4 and `fam-tiles`. **Size.** S. **Blind.** Safe.
- **Change.** In `GN/net/tune.rs`: a key is offered its 128-row tile only when two blocks of that tile fit into one
  SM's shared memory. **A key whose own wide tile does not fit twice takes the narrow rule. It does not take a
  narrower wide tile.** The bytes come from `Tile::shared_bytes()` (`GN/kernels/convmma.rs:100`). No second formula
  is added. The limit comes from the table's card: 164 KB for compute capability 8.0, 100 KB for 8.6 and 8.9, and
  100 KB for any capability not in the list and for a table with no card (`13` section 5.2, source C3). On our
  cards 128 x 64 (48 KB) stays and 128 x 128 (64 KB) and 128 x 256 (96 KB) leave the rule. A measured row still
  wins over the rule. The comment "unmeasured" is replaced by the date and the row of the measurement. `--rule
  narrow` of `yolors tune` is deleted.
- **Tests.** Host: blocks per SM for each tile at 100 KB and 164 KB equal the table of `13` section 5.2. A key that
  picked 128 x 128 picks the tile of `narrow` at 100 KB. A key that picked 128 x 64 keeps it.
- **Answers.** Same bytes.

### Group 2: waits and names

#### Thread names and the wait counter (`fam-waits`)

The review cut this card (C13). Two of the three events the first version named are never waited for by host code
while photos are served: the pinned pool block of `RT/cuda.rs:231` belongs to the weight upload at load, and the
video session's event (`gpu_video/src/session.rs:548`) is waited for by other streams on the card. They are left
alone.

- **Goal.** Every runner thread can be told apart in the sampler, and a test can count the waits of one call.
- **Kind.** Engine work. **Base.** After wave 1 is merged. **Size.** S to M. **Blind.** Safe for the names. Risky
  for the counter and the event line.
- **Files.** `RT/runner.rs`, `RT/staging.rs`, `NC/run/rows_read.rs`, `NC/run/readback.rs`, `NC/graph/launch.rs`,
  `engine/crates/gpu_frame/src/cuda/wait_mode.rs`, `engine/crates/gpu_frame/src/cuda/event.rs`,
  `engine/crates/frame_engine/tests/wait_mode_device.rs`, `tests/bench/test_engine_speed_thread_time.py` (lines 58
  and 66 show the old name), `KIT/README.md` where it shows `gpu-model-`.
- **Change.**
  1. *Thread names* (`11` row 2). `RT/runner.rs:274` names a thread `gpu-model-<model>`. Linux keeps 15 bytes, so
     the two text networks share a name. New form: `m<NN>-<first 11 bytes of the model>`, cut on a character
     boundary. `NN` comes from a process-wide counter in `runner.rs`, modulo 100, because `ModelRunner::spawn` knows
     no load order and a long-lived engine reloads models. The name builder is a pure function. The mapping is
     logged once per spawn.
  2. *A wait counter* (`11` row 6). `TransferSink` (`RT/staging.rs:48`) gains `fn stream_wait(&self)` with an empty
     default body, so only a test sink implements it. It is called at every host wait of a model call:
     `NC/run/readback.rs:150`, `NC/run/rows_read.rs:202`, and both `synchronize` calls of `NC/graph/launch.rs` (the
     waits of a launched batch on our executor, about lines 344 and 368). The doc comment says the counter has no
     reader besides tests and why.
  3. *One event follows the mode* (`11` row 5, reduced). `Context::set_wait_mode` stores the mode on the context.
     `Event::record_raw` (`gpu_frame/src/cuda/event.rs:59`) adds `CU_EVENT_BLOCKING_SYNC` when the mode is `block`.
     Its one waiting caller is the fence of a video slot (`FE/video/card.rs:171`). NVIDIA, "Event Management": a
     wait blocks only on an event made with that flag
     (`https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html`).
- **Tests.** Host, red first: the name of a 30-byte model is 15 bytes, two models differ, a multi-byte name is cut
  on a boundary. Device (`wait_mode_device.rs`, extended): a detector call on our executor counts exactly one wait.
  In `block` mode a fence wait returns after its writer (order, not time), with the held-back writer of
  `engine/crates/gpu_nn/tests/session_streams.rs` (`hold_back`).
- **Proof in stage B.** M2. **Answers.** None change.

### Group 3: two TensorRT batches in flight

#### Two TensorRT batches in flight (`fam-trt-inflight`), in four parts

This is `speed-trt-inflight` of plan 33 wave 2. It keeps its place as the first lane of wave 2 **unless** M1 shows
card time near wall time for the paced model. Then it moves behind the kernel lanes. **Not blind as one card:**
each part is compiled before the next starts. Opus reviews (b) and (d) before merge. Base: after wave 1 and
`fam-waits`. One stream, depth two, no second context (`11` row 4). `gpu_trt` needs no change, because the engine
is enqueued inside a captured graph.

| Part | Change | Files |
|---|---|---|
| (a) S | A pure move: `Block`, `Blocks` and `Launched` out of `NC/graph/launch.rs` into a new `NC/launched.rs`, used by `CapturedSession` only. No behaviour change, every test unchanged | `NC/graph/launch.rs`, `NC/launched.rs`, `NC/mod.rs` |
| (b) M | `TrunkSession::launch_from_device` and `wait_read` in a new `NC/trunk/launch.rs`. A launch queues the input copy, the graph and the pinned copy out, guard flags included, on the one stream, records an event and returns. The copy out is queued before the next replay, since a replayed graph writes to fixed addresses. The block pool lives in `TrunkBuffers` (`session.rs:138-186`), because the sessions of one engine share one pinned block today, and `SharedSizes.read` counts two blocks. `TrunkRun` (`FE/models/trt/detect.rs:211`) gains `launch` and `finish` with defaults that answer `Launch::Done`, so its nine implementers, most of them test doubles, stay as they are. Then `DetectRun::launch` and `finish` for the TensorRT detector | `NC/trunk/launch.rs`, `NC/trunk/session.rs`, `FE/models/trt/detect.rs`, new device test `engine/crates/gpu_nn/tests/trunk_launch_streams.rs` |
| (c) M | The compact read (an image over the cap follows the re-stage rule of `launch.rs`), then faces and the embedders: `RowsRun::launch_rows`, `finish_rows`, `launch_compact`, `finish_compact` | `NC/trunk/launch.rs`, `FE/models/trt/faces.rs`, `FE/models/trt/embed.rs` |
| (d) M | The text networks, after `speed-ocr` is merged. `range.rs` makes sessions on demand and gives them up again (`ShapeSlots`, `ContextPool`). It lands every batch in flight before it makes, switches or drops a session | `FE/models/trt/range.rs`, `FE/models/trt/ocr.rs` |

- **Tests** (device, with the held-back writer, in the new file): two launched batches with different inputs and
  different suppression rows answer what **two separate blocking runs of a fresh session** answer. A flagged image
  in the first batch only. An over-cap image in the first batch. A failed launch leaves the stream idle before the
  slot is released. Exactly one wait per call (the counter of `fam-waits`). A pinned block is freed only after the
  copy that reads it. No test asserts a duration.
- **Proof in stage B.** The goldens unchanged. Rows `only_detect`, `only_faces`, `library_full` at 32 and 128.
- **Answers.** Same bytes.

### Group 4: the YOLO26 family, engine work

What is true today: the heads, the kernels and the host references of all five tasks exist in `yolors` and
`gpu_nn`. The engine refuses segment, oriented boxes and classify in `RowKind::of` (`FE/models/yolo.rs:83`). Pose
serves on our executor only. A model's answer leaves the model layer as the tensor `output0`, FP32,
`[n, 300, width]` (`YoloForward::answer`).

**How an engine-side task is reached without a plan branch.** The front serves any model folder in the repository
as a plain tensor model (`ModelInfer`). A model the contract does not list is served from its own `config.pbtxt`
(`Table::Held`, `FE/front/tensor.rs:316-361`, `FE/repository/native.rs:473-494`), as a promoted detector is. So a
folder with weights, a `model.json` and a `config.pbtxt` is enough. **No file under `models/` is added by group 4,
no name joins `USER_SUPPLIED`, and the contract does not change.** The `Held` route has no end-to-end test today.
`fam-classify` adds it, and each later task adds its case.

**What this gives a user today, honestly.** `export/weights/yolo.py` converts all five tasks. No page says how a
user puts such a model into the repository, and an upload answers `task_not_served`
(`src/domain/model_families.py:52`). Until group 5, the tasks of group 4 are reachable only by an operator who
copies a folder. Classify on detection crops, the use the owner named, needs `fam-route-classify`.

**The answer tensors, designed once.**

| Task | Model answer (`ModelInfer`) | Bytes per image | Why |
|---|---|---|---|
| Classify | `output0` FP32 `[n, classes]`: the probability of each class, in the head's order, without the padding to a multiple of four | 4 x classes (4 KB for 1,000) | The head already gives probabilities (`Classification::from_padded`). The top-k is a caller's choice |
| Oriented boxes | `output0` FP32 `[n, 300, 7]`: `cx, cy, w, h, score, class, angle`, in letterboxed input pixels, zero padded, **as the head made them** | 8.4 KB | Ultralytics' predictions are not put into a canonical form either (see `fam-obb`) |
| Segment | `output0` FP32 `[n, 300, 6]` as a detector, and `masks` UINT8 `[n, 300, 3200]`: one 160 x 160 grid of bits per row, laid over the row's own box, zero for rows not kept | 7.2 KB plus 3,200 per kept row computed (960 KB as the padded tensor) | "The mask form" below |
| Pose | unchanged: `output0` FP32 `[n, 300, 57]` | 68.4 KB | |

**The mask form** (`12:Y3`). Today each of 300 rows carries a mask at input size, a byte a pixel, packed four to a
word: 409,600 bytes a row and 122.9 MB an image. The new form:

- **A grid over the box, not over the image.** Each kept row gets 160 x 160 bits. Grid point `(i, j)` is the
  continuous input coordinate `x = x1 + (j + 0.5) * (x2 - x1) / 160`, `y = y1 + (i + 0.5) * (y2 - y1) / 160` of the
  row's box. The prototype coordinate is `x * mask_w / input_w - 0.5`, clamped to the map. The existing `taps(o)`
  of `K/yolo/masks.rs` adds the half pixel for a pixel **index**, so it must not be applied to this coordinate a
  second time. The value is the bilinear sample of the mask logits there, compared with zero. Bits are packed
  least significant first, row by row: 3,200 bytes.
- **Why 160.** The prototype map is a quarter of the input, so 160 x 160 for a 640 input. Up to that input size a
  grid of 160 over any box is never coarser than the prototypes. A small object gets the refinement Ultralytics
  gets from its upsample. For inputs above 640 the claim does not hold for the largest boxes, and the card says so.
- **Why over the box.** The letterbox is one scale and one offset, so a position inside the box is the same
  fraction of the box in photo pixels. The undo for a mask is then the undo of its box, which exists (`12`,
  correctness note 2).
- **Kept rows only, in a second pass.** YOLO26's rows are all real candidates and the host thins them. Part one is
  the captured graph up to rows with coefficients, `[300][6 + nm]`, read to the host (45.6 KB at `nm` 32). The
  host narrows. Part two is one launch outside the graph for the kept `(image, rank)` pairs. The pairs reach the
  card as `set_suppression` values do: a host write queued on the session's stream before the launch.
- **No logits buffer.** One thread per output byte computes its eight grid points from the coefficients and four
  prototype texels each. The 30.7 MB of logits per image go away.
- **Answers change:** yes against Ultralytics' full-size mask. **Bar:** COCO val2017 mask AP of the grid form keeps
  0.99 of the AP of the **Ultralytics model run in PyTorch** with the same weights (the 0.99 rule of
  `contracts/json/precision_accuracy.json`). The mean overlap per object is reported with its worst decile.
- Polygons are made by the caller from the grid. The engine may not depend on `op_segment` (layering), so that
  step belongs to the product route.

#### FP16 proof for the four tasks (`fam-task-fp16`)

- **Goal.** Pose, which serves at FP16 today, and the three tasks to come are proven at the precision they run at (`12:Y4`).
- **Kind.** Engine work, tests and test tools. **Base.** Now. **Size.** M. **Blind.** Safe.
- **Files.** New `engine/crates/yolors/tests/device_tasks_fp16_gpu.rs` (its `[[test]]` lines in the hand-back),
  `engine/crates/yolors/tests/real_model_gpu.rs` (the writer's `flat()` panics for oriented and classify answers
  today), `scripts/native_parity/real_models.toml`, `real_inputs.py`, `real_oracle.py`, `oracle_yolo_task.py`
  (line 86 refuses other tasks), `real_compare.py` (line 366 accepts `detect`, `segment`, `pose` only),
  `tests/native/test_real_weights_tools.py`.
- **Change.**
  1. For the eight tiny fixtures (`tiny_pose26`, `tiny_pose11`, `tiny_seg26`, `tiny_seg11`, `tiny_obb26`,
     `tiny_obb11`, `tiny_cls26`, `tiny_cls11`): the FP16 device answer equals the host FP16 answer and is the same
     for an image alone and in a batch. Copy the form of
     `the_fp16_device_rows_are_the_host_fp16_rows_and_batch_invariant` (`device_gpu.rs:212`). `tiny_seg11` and
     `tiny_pose11` have no FP32 device comparison yet: add it in the same file.
  2. The reference and the judge for oriented boxes and classify: both are missing today. `oracle_yolo_task.py`
     and `real_compare.py yolo --task` gain `obb` and `classify`. The writer `flat()` writes their rows.
  3. Real-weight rows `yolo26s-obb` and `yolo26s-cls`. Their inputs are not the 640 letterbox of the other rows:
     an oriented model takes 1024, and a classifier takes a 224 centre crop, both made by `real_inputs.py`.
  4. Today `OP_REAL_FP16 = "1"` proves only "it loads and is finite", because every judge reads `{out}.fp32`. Each
     task row gets a second judge that reads `{out}.fp16`, with the FP16 bars of the `native` profile. A bar that
     does not exist is proposed in the hand-back, not invented.
  5. The source weights are public Ultralytics files. They are named in the rows and fetched by the coordinator.
- **Tests.** The two new judges and the oracle change are Python and have red-first tests in
  `test_real_weights_tools.py`. For the device file red first is not possible without a card: the coordinator sees
  each test fail once in stage B with a planted fault.
- **Proof in stage B.** The device step and tier `native-parity-real`. COCO key-point accuracy at FP16 against
  FP32 for `yolo26_small_pose` keeps 0.99, entered as a new row of `contracts/json/precision_accuracy.json` by the
  coordinator.
- **Answers.** None change.
- **Order.** `fam-masks-ref` and `fam-segment` edit `real_model_gpu.rs` and `real_compare.py` after this lane.

#### Classify at load (`fam-classify`)

- **Goal.** A classifier, the task the owner named a use for, can be loaded and called.
- **Kind.** Engine work. Reached through the tensor route. **Base.** Now, rebased on merged wave 1 before its
  compile slot. **Size.** M. **Blind.** Safe.
- **Files.** `FE/models/yolo.rs`, `FE/models/yolo_tests.rs` (lines 396 to 407 assert that segment, oriented and
  classify are refused: the classify case changes here), new files under `FE/models/yolo/`, `FE/models/families.rs`
  (`Job::yolo`, about line 483), `FE/models/executor.rs` (171, 187), `FE/models/executor/sessions.rs` (`place_yolo`,
  364), `FE/models/executor/sessions/tests/no_tensorrt_form.rs` (23 to 25), `FE/models/trt/needed.rs`,
  `engine/crates/frame_engine/tests/golden/metrics_families.json` (the help text), `docs-site/` page
  `model-export.mdx` (line 92), `CHANGELOG.md`, `Y/lib.rs` (lines 9 and 10 are stale: YOLO11's one-to-many heads
  are built), a new device test `engine/crates/frame_engine/tests/yolo_tasks_device.rs`, a new host test
  `engine/crates/frame_engine/tests/held_tensor_route.rs`.
- **Not.** `FE/models/{device,tests,stub,metrics}.rs` and `FE/branches/` (wave 1). Two one-line edits are left to
  the coordinator after the wave 1 merges and are listed in the hand-back: the comment at `FE/models/metrics.rs:51`,
  and line 76 of `docs-site/docs/architecture/frame-engine-and-ingest.mdx`, which `speed-video` holds.
- **Change.**
  1. `RowKind` gains `Classes { classes: usize }`. `RowKind::of` accepts `Task::Classify`. `YoloForward::answer`
     emits `fp32("output0", [n, classes])` from `Answer::classes()`.
  2. A call that sets any suppression field on a classifier is refused in `YoloForward::setting()`
     (`yolo.rs:416-440`), which already refuses `iou` and `agnostic` with `Fault::Refused`. Text: "a classifier has
     no boxes to suppress". `narrowed` loses its `_ => {}` arm (`12:Y13`) and is written over every `Answer`
     variant: a classifier passes through unchanged.
  3. `has_tensorrt_form(task)` becomes true only for `Task::Detect` (`12:Y13`: it is true for segment, oriented
     and classify today, which would request an engine the export refuses).
  4. `Reason::PoseHead` (label `pose_head`) is renamed once to `Reason::TaskHead`, label `task_head`: a task whose
     head has no TensorRT form yet. The label is a value of `op_frame_engine_model_executor`, which dashboards may
     read, so `CHANGELOG.md` gets a line. No later lane renames it again.
  5. `Job::yolo` gives every model the rectangular shapes when that video setting is on (`detector_shapes`). A
     square classifier would be built at three shapes. Rule: rectangular shapes apply to `Task::Detect` only. Pose
     keeps what it does today.
  6. *The end-to-end test of the tensor route.* The device test writes a temporary repository: the weights and
     `model.json` of `tiny_cls26`, and a `config.pbtxt` with input `images` UINT8 and output `output0` FP32
     `[classes]`. It loads the model through the repository service, sends a `ModelInfer` through the front and
     compares with the host reference, FP32 and FP16. The host test does the same with the stub family (read
     `engine/crates/frame_engine/tests/stub_mode.rs` for the rig), so the `Held` route is covered without a card.
- **Tests.** Host, red first: a classify manifest builds a `YoloBuilder`. A call with `conf` set is refused, and a
  call with nothing set is answered. The answer has `classes` values per row. `has_tensorrt_form` is false for the
  four tasks. A classifier is planned at one shape with the rectangle setting on. The `Held` host test.
- **Proof in stage B.** The device file.
- **Answers.** New answers only. The tensor is in the head's order. The caller joins names from this model's
  manifest `class_names`.

#### Oriented boxes at load (`fam-obb`)

- **Goal.** A rotated-box model can be loaded and called.
- **Kind.** Engine work. Reached through the tensor route. **Base.** After `fam-classify`, in the same worktree
  (same files). **Size.** S to M. **Blind.** Safe.
- **Files.** `FE/models/yolo.rs`, `FE/models/yolo_tests.rs` (the oriented case of the refusal test), files under
  `FE/models/yolo/`, the two test files of `fam-classify`.
- **Change.**
  1. `RowKind::Oriented`, `row_width` 7. `pack_kind` writes `cx, cy, w, h, score, class, angle` per row, zero
     padded, **the head's own values**.
  2. No angle rule and no letterbox undo in this card. The Ultralytics page "Oriented Bounding Boxes Object
     Detection" (`https://docs.ultralytics.com/tasks/obb/`) says: a box and its half turn are the same box. Labels
     use the long-edge form, `w >= h` with the angle in `[-pi/4, 3pi/4)` radians, clockwise from the x axis to the
     `w` edge. Predictions are not put into that form and may report `w < h`. Our head already serves the angle as
     the head made it (`Y/heads/obb.rs:15`, `Y/detections.rs:63`), and the doc comment of the tensor says so. The
     canonical form and the undo belong to `fam-route-obb`, their first caller (group 5).
  3. `narrowed` for `Answer::Oriented`: `conf` and `max_det` apply, through a small function of its own, because
     `keep_asked` works on `Detection` and runs the repeat pass. The repeat pass is not applied: it measures the
     overlap of upright boxes. The doc comment says so.
- **Tests.** Host, red first: `pack_kind` writes seven values in this order, zero padded. `narrowed` applies `conf`
  and `max_det` and nothing else. Device: `tiny_obb26` and `tiny_obb11` through a temporary repository and the
  front answer the host reference.
- **Answers.** New answers only.
- **Known limit.** The rotated NMS of YOLO11 compares every anchor with every other (`12:Y10`), 21,504 anchors at
  1024. It is correct and slow, and is fixed only if a YOLO11 oriented model is served.

#### General map roles, pose first (`fam-roles`)

- **Goal.** Pose, and after it the other tasks, can run their networks on TensorRT (`12:Y2`).
- **Kind.** Engine work. The engine build is wave 4 of plan 33. **Size.** S for the export half, M for Rust.
  **Base and blind.** The export half: now, safe. The Rust half: after `fam-obb` (same files), risky.
- **Files, export.** `export/trt/sources/yolo.py` (`DETECT_HEADS` at 41, `SIGMOID_ROLES`, `cut_map` with its
  refusal at 100, the task refusal in `prepare` at about 144, `prove_identity` at about 199),
  `export/weights/yolo_numpy.py`, tests under `tests/export/`.
- **Files, Rust.** `FE/models/trt/detect.rs` (`roles_of`, `DetectorTails::of`, `check_levels`), the place `Plan::of`
  lives, `FE/models/yolo.rs` (`has_tensorrt_form`), `FE/models/trt/needed.rs`,
  `FE/models/executor/sessions/tests/no_tensorrt_form.rs`, `engine/crates/yolors/tests/tail.rs`. No type change in
  `FE/models/trt/trunk.rs`: `RoleMaps` is already a list of `(role, buffer)`. `Y/arch/tail.rs` already sorts key
  points into the head, so no edit is expected there.
- **Change, export.**
  1. `cut_map` cuts per head type: `Detect` gives `box` and `cls`, `Pose` and `Pose26` add `kpt`. `prepare`
     accepts the task `pose` beside `detect`.
  2. `prove_identity` compares every map that is not the box map with class scores today. Key points would be
     compared with scores. It compares per role, and the numpy forward of `export/weights/yolo_numpy.py` gives the
     key-point map.
  3. **`RECIPE_VERSION` in `export/trt/engine_key.py` stays 3.** The detect plan does not change. Raising it would
     make every installed engine stale. The key digests the ONNX, the weights, the source, TensorRT, the card and
     the build options. Role names are not in it.
- **Change, Rust.**
  1. `roles_of` returns one `(role, buffer)` per map the tail is fed, named by the step that reads it: `box`
     (`Dfl.src`, `BoxDecode.dist`, `Decode.boxes`), `cls` (`Decode.cls`, `Nms.cls`), `kpt` (the source of
     `Step::Keypoints`). A fed map that no rule names is an error that prints the buffer. The check "exactly two
     maps" becomes "exactly the roles of this task". `engine.json` already carries a `role` per output.
  2. An engine that lacks a role is refused today only at layout, as `LayoutError::MapCount`, which names counts.
     `Plan::of` names the missing role before the layout is made.
  3. `DetectorTails::of` accepts `Task::Pose`. `has_tensorrt_form` becomes true for pose. A pose model without an
     engine then reports the reason `engine_missing`, so `no_tensorrt_form.rs` changes again.
- **Tests.** Python, red first: on a synthetic model the cut list of a detector and the bytes of its cut file are
  equal between the old rule, written out in the test, and the new one. (A pinned ONNX hash would break on the next
  torch or onnx upgrade.) `cut_map` of a pose spec has three roles. `prove_identity` fails when the key-point map
  is wrong. Rust, red first: `roles_of` on the pose tail names three roles, and on a tail with an unnamed fed map
  it errors. The host runner on trunk steps plus the lowered pose tail equals the full program bit for bit (plan 09
  section 3.2).
- **Proof in stage B.** Wave 4: the pose engine builds. Pose rows on TensorRT against our executor inside the bar
  of the precision. The key-point row of `fam-task-fp16` before `auto` may pick it.
- **Answers.** Last digits for pose when TensorRT serves it.

#### The mask form, in three cards

**`fam-masks-ref`: the grid as a host reference.** Engine work. Base: now, after `fam-task-fp16` hands back (shared
fixture tool). Size S. Blind: safe.

- **Files.** `GN/reference/segpose.rs`, `engine/crates/yolors/tests/fixtures/make_task_fixtures.py`, the fixture
  bytes it writes for `tiny_seg26` and `tiny_seg11`, a host test beside `engine/crates/gpu_nn/tests/numerics_segpose.rs`.
- **Change.** The grid of "the mask form" as a pure host function. **Its expected bytes do not come from our
  code:** the fixture tool computes them with PyTorch's `grid_sample` (bilinear, `align_corners=False`, border
  padding) over coefficients times prototypes, and commits them. The function is called by the host test now and by
  the host session of `fam-segment` later. If the unused-pub check refuses a function with only a test caller, the
  lane keeps it `pub(crate)` with the test inside the module.
- **Tests.** Host, red first: a synthetic prototype (a disc) gives the disc's bits. A box at the image edge. An
  empty mask. The planted-fault rule: the test fails by a clear margin when one tap weight is wrong.

**`fam-masks-kernel`: the kernel.** A kernel lane (group 6, second in order). Not blind. It adds the entry
`yolo_mask_grid_u8` in `K/yolo/masks.rs`, its manifest and tolerance rows (class `exact`), its launcher in
`GN/kernels/yolo/task.rs` and a device test in `engine/crates/gpu_nn/tests/gpu/segpose.rs` that compares with the
reference bytes. It adds and deletes nothing else. Sums run over the prototype channel ascending, then the four
taps in a fixed order.

**`fam-segment`: segment at load.** Engine work. Base: after `fam-obb`, and after `fam-masks-kernel` is **built**
(stage B step E1). Size L. Not blind.

- **Change.**
  1. *The prototypes stay alive.* `Program` has one `output`. Once the masks step leaves the program, no step reads
     the prototypes after the head, so the arena planner may reuse their bytes, and in an FP16 program they may
     stay FP16. `Program` gains `kept: Vec<BufferId>`: buffers the planner keeps live to the end, in FP32. The
     segment head lists its prototypes there.
  2. *The second pass has a caller.* `DetectRun` gains
     `fn masks(&mut self, pairs: &[(usize, usize)]) -> Result<Vec<u8>, Fault>` with a default that refuses.
     `YoloForward::answer` takes `&mut self`, narrows, then asks for the masks of the kept pairs.
  3. *One batch at a time.* `YoloDevice` overrides `launch` and `finish` for every task today
     (`FE/models/device.rs`, from about line 325). For a segment model `launch` answers `Launch::Done`, because a
     second batch in flight would overwrite the prototypes before the second pass reads them.
  4. *Deleted here, in the same change:* `Step::Masks`, `Masks`, `Masks::words`, the kernels
     `yolo_mask_logits_f32` and `yolo_masks_f32`, the `logits` buffer and `unpack`. Files: `GN/net/program.rs`
     (310, 602, 957), `GN/net/segpose.rs`, `GN/net/host.rs:362`, `GN/net/host/segpose.rs`, `NC/lower.rs` (27, 430,
     733), `NC/run.rs:759`, `NC/segpose.rs`, `NC/op_info.rs:162`, `NC/mod.rs:98`, `GN/kernels/yolo.rs` (33, 97),
     `GN/kernels/yolo/task.rs` (71, 338, 392), `K/yolo/masks.rs` with its manifest rows (so this card is also a
     kernel build of the area `yolo`), `Y/heads/segment.rs`, `Y/detections.rs`, `Y/arch/tail.rs:110`,
     `Y/reference/tasks.rs`, `Y/bin/yolors.rs:273`, `Y/exec/{mod,device}.rs`, the tests `numerics_segpose.rs`,
     `net_segpose.rs`, `tests/gpu/segpose.rs`, `device_gpu.rs`, `real_model_gpu.rs`, `segpose_heads.rs`, and
     `scripts/native_parity/real_compare.py`, which judges masks at input size today.
  5. `RowKind::Segmented`. The answer is `output0` `[n, 300, 6]` and `masks` UINT8 `[n, 300, 3200]`. The last case
     of the refusal test in `FE/models/yolo_tests.rs` goes. After this card no task is refused, so
     `YoloError::Task` and its arm in `RowKind::of` are deleted here.
  6. *The accuracy script.* `scripts/bench/mask_grid_accuracy.py`: COCO val2017 mask AP of the grid form against
     the Ultralytics model in PyTorch, with the per-object overlap. This lane writes it.
- **Tests.** Host: the kept-buffer rule in the planner (a kept buffer is never reused, red first). `masks` is
  refused by a detector session. Device: `tiny_seg26` through a temporary repository and the front, masks equal to
  the reference bytes, two batches in a row answer their own masks.
- **Proof in stage B.** The bar of "the mask form". Arena bytes of a segment session at batch 8 are reported.
- **Known open miss** carried over: at score 0.05 the segment boxes and scores of the real model were just over
  the FP32 bars (`02_sources.md`, cited in `12` section A). The lane does not widen a bar. It reports the row.

#### One canvas per distinct input (`fam-one-canvas`): moved, and only if M8 asks for it

This takes the first item of `speed-small` of plan 33 wave 2 (`12:Y5` = `05:F15` = `01:P12`). The review showed it
is not a small change (C3). The gain is one resample per photo, and only on plans with pose or with two detectors
of equal input. **It runs only if the `detect_pose` row of M8 shows the cost.**

- **Kind.** Engine work. **Base.** After wave 1 is merged (`speed-admit` and `speed-ocr` hold most of its files).
  **Size.** M. **Blind.** Not blind: an ownership change across the device trait.
- **Files.** `NC/run/handoff.rs`, `FE/models/job.rs`, `FE/photo/{device,calls,rounds,late,fake}.rs`,
  `FE/engine/{gpu,slots}.rs`, a new device test `engine/crates/frame_engine/tests/shared_canvas_device.rs`.
- **Change.**
  1. *Two readers of one slot.* `Consumed` holds one event and `queued` overwrites it (`NC/run/handoff.rs:55-67`).
     With two models reading on two streams the second report would replace the first, and the slot could go back
     while the first model still copies from it. `Consumed` keeps a list. `queued` pushes. `completion` answers
     complete only when every pushed event is complete.
  2. *A shared slice.* A call owns its slice today: `ModelCall.slice` is a `D::Input` by value, `Device::infer`
     returns it, and `Input` gives its slot back on drop (`FE/engine/slots.rs:100-120`). The shared slice becomes
     an `Arc<D::Input>` in `ModelCall`, in `PhotoCalls::send` and in the return of `Device::infer`. The slot goes
     back when the last holder drops it.
  3. `PhotoCalls` counts the bytes once and releases them with the last call (`FE/photo/calls.rs:313-396`).
  4. A canvas is shared only between calls that leave in the same round, keyed by `(input_size, letterbox_fill)`
     in `stage_round1` (`FE/photo/rounds.rs`, lines 113, 120, 130). A late branch keeps its own.
- **Tests.** Host, red first: `Consumed` with two flags is complete only when both are. A plan with a detector and
  pose of equal size makes one resample, unequal fill makes two. Device: the bytes both models receive equal the
  bytes of two separate canvases (review problem B22 of plan 33).
- **Answers.** Same bytes.

#### TensorRT forms of the other tasks (`fam-roles-tasks`): three cards

Written 26 Dec, after `fam-roles` (pose) merged and showed the pattern. **What the user gets:** a model of his own
of one of these tasks runs its network on a TensorRT engine when one is built, with the same rows as today. Until
then it runs on our kernels, as now. No route, wire field or setting changes.

The rows the cards were written from (the classify row is corrected by card 2: the cut is at the pool today):

| Task | Rust | Export |
|---|---|---|
| Oriented | `DetectorTails::of` accepts `Task::Obb` with role `angle` | `OBB`, `OBB26` add `angle` |
| Classify | The cut moves behind the linear layer: role `logits`, the tail is the softmax | `Classify` cut after its linear layer |
| Segment | Roles `coef` and `proto`. The graph ends at rows with coefficients, and the second pass is the same kernel | `Segment`, `Segment26` add `coef` and `proto` |

**Rules of all three cards.**

- **Two halves, kept apart.** The Rust half is written with no compile and no commit (the commit hooks under
  `engine/` compile); it is compiled in one pass of [the stage B runbook](36_stage_b_runbook.md). The export half
  is **cold batch**: the model cache key digests every `export/*.py` file (`_recipe_digest` in
  `export/onnx_cache.py`; `tool_digest` in `export/trt/build_engines.py`), so its files land together with the
  other export changes, once, at a time the owner picks. Each card lists its export files exactly. A lane may
  write and commit the export half on its own branch today; it is merged only with the batch.
- **`RECIPE_VERSION` in `export/trt/engine_key.py` stays 3.** No detect or pose graph changes. Each card's first
  Python test proves that: the cut list and the cut file's bytes of a detector and of a pose model are equal
  under the old rule, written out in the test, and the new one.
- **The pattern is pose.** Files `fam-roles` touched: `FE/models/trt/detect.rs` and its tests, `FE/models/yolo.rs`
  (`has_tensorrt_form`), `FE/models/trt/needed.rs` and its tests, `FE/models/executor/sessions/tests/`
  (`no_tensorrt_form.rs`, `pose.rs`), `FE/models/tests/engine_parity.rs`, `FE/models/yolo/classify_tests.rs`,
  `engine/crates/yolors/tests/tail.rs`; `export/trt/sources/yolo.py`, `tests/export/test_onnx_cut.py`,
  `tests/export/test_trt_yolo_roles.py`.
- **Standards.** No dead code: each card deletes the refusal it replaces and the test case that asserted it, in
  the same change (checked by the unused-code ratchet and by review). Class identity by name: no card touches
  class order. Fail closed: an engine that lacks a role, or carries one the task does not have, is refused by
  name at load (a test per card). Format, clippy with `-D warnings` and the host tests run in the compile pass;
  ruff and mypy run as commit hooks on the export half.
- **Documents read.** TensorRT's developer guide on dynamic shapes and optimization profiles (every output keeps
  a batch dimension and a fixed rest) and on FP16 (values beyond the FP16 range overflow to infinity, which is
  why no padding may be infinite). Ultralytics' head modules `OBB`, `OBB26`, `Classify`, `Segment`, `Segment26`
  (`ultralytics/nn/modules/head.py`) for what each head computes after its last convolution. PyTorch's ONNX
  exporter notes on `Flatten` and `Linear` (a `Gemm` node).
- **Order between the three.** All edit `roles_of`, `wanted`, `check_levels` in `FE/models/trt/detect.rs`,
  `has_tensorrt_form`, and `cut_map` in `export/trt/sources/yolo.py`. One lane writes them one after the other:
  oriented boxes, then classify, then segment's export half. Never three lanes at once.
- **Files other lanes hold uncommitted on 26 Dec.** None of the Rust files of these cards. The oriented-box route
  holds the rigs a device test would use (`engine/crates/frame_engine/tests/oriented_rig/`, `classifier_rig/`)
  and `scripts/test/test_inputs.env.example`: a device test of these cards is written after that route is merged
  (runbook step S1.2). That route also holds `yolo_tasks_device.rs`, `yolo_card/` and `photo_rig/` under
  `engine/crates/frame_engine/tests/`. The two kernel lanes hold files under `GN/` and `K/`; the follow-up lane
  also holds `FE/settings.rs`, a `vit_rs` test and `engine/xtask/`. No file of these cards is among them.

**Card 1. Oriented boxes (role `angle`).**

- **Goal.** An oriented-box model (`OBB`, `OBB26`) runs its trunk on TensorRT.
- **Kind.** Engine work. **Base.** `int/engine-speed` as it is; no wait. **Size.** S for export, S for Rust.
  **Blind.** The Rust half can be written blind: it is the pose change with another role name. **A Sonnet lane can
  start today**, both halves.
- **Files, Rust.** `FE/models/trt/detect.rs`: `roles_of`, the `wanted` list in `DetectorTails::of`.
  `FE/models/yolo.rs`: `has_tensorrt_form`. `FE/models/trt/needed.rs`: `served_shapes`. Tests:
  `FE/models/trt/detect/tests/` (a new `oriented.rs` beside
  `pose.rs`), `FE/models/executor/sessions/tests/no_tensorrt_form.rs`
  (`a_classifier_a_segmentation_and_an_oriented_box_network_run_on_rust_under_every_setting` loses its oriented
  case), a new `sessions/tests/oriented.rs` beside `pose.rs`, `FE/models/yolo/classify_tests.rs`
  (`only_box_detectors_and_pose_models_have_a_tensorrt_form`, renamed with its lists),
  `FE/models/trt/needed/tests.rs`, `FE/models/tests/engine_parity.rs`, `engine/crates/yolors/tests/tail.rs`.
- **Files, export [cold batch].** `export/trt/sources/yolo.py` (`CUT_TASKS`, a new `OBB_HEADS`, `NUMPY_MAPS` gains
  `'angle': 'head.angle_branch'`, `_head_maps`, `cut_map`), `export/weights/yolo_numpy.py` (one recorded map,
  `head.angle_branch`; `export/weights/` is in the prepared-model key too), `export/trt/engine_key.py` (only the comment at lines 172 to
  174 that names `box` and `cls`), `tests/export/test_onnx_cut.py`, `tests/export/test_trt_yolo_roles.py`.
- **Not.** No route file, no `FE/branches/`, no `Y/heads/obb.rs`, no `trunk.rs`, no recipe in
  `export/model_sources.py` (that is the route's cold-batch commit).
- **Change, Rust.**
  1. `roles_of` gains two arms. `Step::ObbDecode { dist, angle, levels, .. }`: `box` is `dist` when no
     `Step::Dfl` named it (the same rule as `BoxDecode`), `angle` is the angle buffer, and the strides come from
     `levels` when no earlier step set them. `Step::ObbNms { cls, .. }`: `cls`. The end-to-end form already names
     `cls` through `Step::Decode`.
  2. `wanted` is `["box", "cls", "angle"]` for `Task::Obb`.
  3. `has_tensorrt_form` is true for `Task::Obb`. An oriented model with no engine then reports `engine_missing`
     under `auto` and is refused under `tensorrt`, as pose does.
  4. `served_shapes` in `FE/models/trt/needed.rs` asks for `detector_shapes(own, true)` today: the three video
     shapes for any YOLO task with a TensorRT form. The server plans an oriented model at its one shape
     (`planned_shapes` in `FE/models/yolo/tasks.rs`). So `served_shapes` calls `planned_shapes(task, own, true)`,
     or an oriented engine is built with two unused profiles at 1024. This settles the classifier's shape too.
  5. **The angle map is cut raw.** `ObbDecode` applies its own form (`(sigmoid - 0.25) * pi` for `OBB`, the raw
     value for `OBB26`). The engine must hand over the value before that form, or it is applied twice.
- **Change, export.** `cut_map` for an `OBB` or `OBB26` head gives `box`, `cls` and `angle`: per level the output
  of the angle branch's last convolution (`angle_branch` in `export/weights/yolo_spec.py`), before any sigmoid.
  `angle` is not in `SIGMOID_ROLES`. `outputs_to_rows` flattens it to `[B, rows, 1]` like the others.
  `prove_identity` compares it with the angle branch's output **before the shift**. The numpy forward records
  only `head.angle`, which `_angle_raw` has already shifted for `OBB` (its name misleads). So
  `export/weights/yolo_numpy.py` records one more map, `head.angle_branch`, the branch output itself, and
  `NUMPY_MAPS` names that one. For `OBB26` the two are equal.
- **Tests.** Python, red first (the new role absent): the cut of a detector and of a pose model is unchanged
  (bytes). `cut_map` of an oriented spec has three roles and `angle` has one channel. `prove_identity` fails when
  the angle map is shifted once too often (plant: compare with the shifted map). Rust, red first: `roles_of` on
  `tiny_obb26` and `tiny_obb11` names `box`, `cls`, `angle` (plant: drop the `ObbDecode` arm, the test reports an
  unnamed fed map). The host runner on trunk steps plus the lowered tail equals the full program bit for bit, for
  both fixtures. A session for an oriented model with an engine is placed on TensorRT; without one it reports
  `engine_missing`. An engine with no `angle` output is refused by that name. The engines needed for an
  oriented model are its one shape (plant: `detector_shapes`, the test sees three).
- **Proof in stage B.** The engine builds from the converted public model (runbook S4.3) in the engine-build
  sitting of the cold batch. Rows on TensorRT against our executor inside the `native` bars, angle included. The
  FP16 angle bar is a proposal until that row exists.
- **Answers.** Last digits when TensorRT serves the model.

**Card 2. Classify (role `logits`, the tail is the softmax).**

- **Goal.** A classifier runs everything up to its logits on TensorRT. Our tail is one softmax.
- **Kind.** Engine work. **Base.** After card 1 (same functions). **Size.** M for Rust, S for export. **Blind.**
  The Rust half is **not** blind: it changes where the tail is cut, which every classify fixture's lowering test
  sees. **A Sonnet lane can start the export half today, and the Rust half today with the five decisions below
  taken as written**; its compile pass is likely to need a second round.
- **What the code says today, against the row this card replaces.** (a) `lower_tail` cuts a classifier at
  `GlobalPool`: `role()` in `Y/arch/tail.rs` classes `GlobalPool` and `Softmax` as head steps and `Linear` as
  `AfterHead`. (b) `weightless` in `FE/models/trt/detect.rs` refuses a tail with `Step::Linear`. (c) The logits
  map has `padded_classes(nc)` channels and its padding bias is minus infinity (`Y/heads/classify.rs`). (d)
  `levels` of an output must hold at least one item in both readers (`whole_list(v, &p, 1, 1)` in
  `FE/models/trt/engine_json.rs`; `Field(min_length=1)` in `export/trt/engine_key.py`), and `check_levels`
  compares every output's levels with the detector strides. A classifier has no levels.
- **The five decisions.**
  1. *The cut.* `GlobalPool` and `Linear` become network steps for the cut. The tail is `Softmax` alone. The
     `AfterHead` class is deleted: `Step::Linear` is its only member and `Y/arch/tail.rs` its only user (read in
     the tree). The `Linear` arm of `weights_of` goes with it.
  2. *The shape.* The engine's `logits` output is `[B, 1, padded]`: `Plan::output_bytes` in
     `FE/models/trt/trunk.rs` needs `[batch, rows, C]`, and the layout needs the bytes of the tail's buffer, which
     is the padded width. So the export unsqueezes to one row and pads to `padded_classes(nc)`.
  3. *The padding value is finite.* The lowest finite FP16 value, minus 65504. The softmax kernel computes
     `exp(x - max) / sum` in FP32 (`K/norm/softmax.rs`), so a padding logit that far below the maximum gives
     exactly zero, as minus infinity does today, and the FP16 guard of the engine sees no infinity. A classifier
     whose real logits approach that value is not expected; the test below pins the zero.
  4. *Levels.* A `logits` output carries `levels: [1]` (one row, one cell). `check_levels` compares the levels
     per role: `box`, `cls`, `kpt`, `angle`, `coef` with the tail's strides; `logits` with `[1]`. This keeps both
     readers' "at least one" rule and changes no parser. It is not new: `export/trt/sources/single.py` writes
     `levels: [1]` for the one-row families. `_profile_outputs` in `export/trt/build_engines.py` takes its rows
     from the family's `output_rows`, which sums cells by stride and would answer H x W for `[1]`: so
     `output_rows` in `export/trt/sources/yolo.py` answers 1 for the role `logits`. `_profile_outputs` is not
     edited.
  5. *The identity proof leaves the padding out.* `prove_identity` ends in `compare_final_outputs`
     (`export/weights/reference.py`), which divides the error by the largest expected value of the tensor. With
     the padding at minus 65504 inside the compared tensor and a relative tolerance of 1e-4, an error of 6.5 in
     a real logit would pass. So for the role `logits` the proof compares `rows[:, 0, :nc]` with `head.logits`
     of the numpy forward, and asserts on their own that the padding columns equal minus 65504 exactly.
     `prove_identity` also transposes every map `(0, 2, 1)` today, which fails on `[B, nc]`: it gets a layout
     rule per role. The public classifier has 1000 classes, a multiple of 4, so stage B never sees the padding:
     only this test does.
- **Files, Rust.** `Y/arch/tail.rs` (`role`, `weights_of`, and the module text at lines 5 to 9, which describes
  the old cut), the first lines of `FE/models/trt/detect.rs` (the same), `engine/crates/yolors/tests/tail.rs` (the cut of
  `tiny_cls26` and `tiny_cls11`), `FE/models/trt/detect.rs` (`roles_of`: `Step::Softmax` names `logits`;
  `wanted`; `weightless`; `check_levels`), `FE/models/yolo.rs` (`has_tensorrt_form`), `FE/models/trt/needed.rs`
  (`served_shapes`: settled by card 1, item 4), and the tests of card 1's list, with a new `sessions/tests/classify.rs`.
- **Files, export [cold batch].** `export/trt/sources/yolo.py` (`CUT_TASKS`, `NUMPY_MAPS` gains
  `'logits': 'head.logits'`, `cut_map` for the `Classify` head, `output_rows` (1 row for `logits`), `prepare`,
  `prove_identity` (decision 5)), `export/trt/onnx_cut.py` (`outputs_to_rows` takes 4-dimension maps only: a
  `[B, nc]` output gets its own branch, unsqueeze and pad), `tests/export/test_onnx_cut.py`,
  `tests/export/test_trt_yolo_roles.py`, `tests/export/test_build_engines.py`. `export/trt/build_engines.py`
  is not edited.
- **Not.** No change to `Y/heads/classify.rs` (the host and device programs keep minus infinity: the tail never
  sees the bias once the linear layer is in the engine). No softmax in the engine. No class-name file.
- **Change, export.** `cut_map` of a `Classify` head cuts after the linear layer and before the softmax
  (Ultralytics applies the softmax only outside training, after `linear`). `SIGMOID_ROLES` does not hold
  `logits`. Calibration and the input prefix are those of a detector of the same input size: **not verified**
  that a classifier's 224 input and its crop recipe pass `calibration_input` unchanged; the lane reads it first.
- **Tests.** Python, red first: detector and pose cuts unchanged (bytes). The classify cut ends in one output
  `[B, 1, padded]`, its padding equals minus 65504, its real columns equal `head.logits` of the numpy forward
  (plant: pad with 0, the probabilities test fails). **The proof fails when one real logit is off by 1.0, on a
  synthetic model whose class count is not a multiple of 4** (plant: compare the padded tensor whole, the test
  passes wrongly, which is the defect decision 5 closes). Rust, red first: `lower_tail` of both classify fixtures
  gives a tail of one `Softmax` (plant: leave `GlobalPool` in the head, the tail has three steps). The host
  runner on trunk steps plus the tail equals the full program **bit for bit, with the padding columns exactly
  zero**. That test runs the program's own linear layer, whose padding bias is minus infinity, so it does not pin
  the finite value. **One more test does:** the lowered tail alone is fed logits with minus 65504 in the padding
  columns, and gives exactly zero there and the real columns bit-equal to the run with minus infinity (plant:
  pad with minus 100, a padding column is not zero in FP32). `roles_of` names `logits`. An engine whose `logits` levels are not `[1]` is refused. A detector's
  levels check still refuses a wrong stride (the per-role rule must not loosen it).
- **Proof in stage B.** The engine builds from the converted public classifier. `classify_crops_device` and the
  parity row hold on TensorRT. Top-1 agreement with our executor on a public sample is 1.0 or the row is
  reported.
- **Answers.** Last digits of the probabilities when TensorRT serves the model.

**Card 3. Segment (roles `coef` and `proto`).**

- **Goal.** A segment model runs its trunk and its prototype branch on TensorRT. Rows with coefficients are
  decoded by our tail, and the masks of the kept rows come from the mask grid kernel.
- **Kind.** Engine work. **Base.** Export half: after card 2. Rust half: **after `fam-segment`**, which needs the
  mask grid kernel built (runbook S2.4 to S2.7). **Size.** S for export, M for Rust. **Blind.** Not blind.
- **What can be written today, and what cannot.**
  - *Can, export half (cold batch):* the cut and its proof, below. A Sonnet lane can start it today.
  - *Can, tests:* the Python tests, and the Rust test that the lowered segment tail of today reads two extra
    maps, as a record of the starting point.
  - *Cannot, Rust half:* today's segment tail ends in `Step::Masks { protos, rows, logits, out }`, which
    `fam-segment` deletes; it adds `Program.kept` and the second pass `DetectRun::masks`. `RowKind::of` refuses
    `Task::Segment` (`YoloError::Task`), so `frame_engine` serves no segment model on any executor. Code written
    against `Step::Masks` would be rewritten. The Rust half is written after `fam-segment` is merged.
- **Files, export [cold batch].** `export/trt/sources/yolo.py` (`CUT_TASKS`, a new `SEGMENT_HEADS`, `NUMPY_MAPS`
  gains `'coef': 'head.coeffs'` and `'proto': 'head.protos'`, `cut_map`,
  `prove_identity`: the layout rule per role of card 2 covers `head.protos`, which is 4-dimension), the tests of
  card 2's list. `export/trt/onnx_cut.py` and `export/trt/build_engines.py` are **not** edited:
  `outputs_to_rows` already flattens one map of one level to `[B, cells, nm]`, and `_profile_outputs` takes the
  rows from `output_rows`, which sums cells by stride, so `proto` with `levels: [4]` needs neither.
- **Files, Rust (after `fam-segment`).** `FE/models/trt/detect.rs` (`roles_of`: `RowsExtra.extra` names `coef`,
  the kept prototype buffer names `proto`; `wanted`; `check_levels`: `proto` has the one level of stride 4 for a
  640 input, read from the lowering, not a constant), `FE/models/trt/trunk.rs` only if a kept buffer needs a
  binding rule the roles do not give, `FE/models/yolo.rs`, and the tests of card 1's list. Deleting
  `has_tensorrt_form` also touches its callers `FE/models/executor/sessions.rs` (`place_yolo`) and
  `FE/models/trt/needed.rs`, and leaves `Reason::TaskHead` in `FE/models/executor.rs` without a user: it is
  deleted with its label `task_head` (`place_yolo` is its only user, read in the tree).
- **Not.** No mask kernel change. No change to the grid's size or the answer tensors (`fam-segment` and card J6
  own them).
- **Change, export.** `cut_map` of a `Segment` or `Segment26` head gives `box`, `cls`, `coef` (per level, the
  output of the mask-coefficient branch's last convolution, `nm` channels) and `proto` (the output of the
  prototype module, `nm` channels, after its last activation; `npr` is only the module's hidden width).
  `Segment26` has a second prototype output used
  only in training: it is not cut. **Not verified:** the exact node the YOLO26 prototype module ends in on the
  pinned Ultralytics version; the lane reads `head.py` and the spec walker (`mask_branch`, `proto` in
  `export/weights/yolo_spec.py`) first.
- **Change, Rust.** The role list for `Task::Segment` is `["box", "cls", "coef", "proto"]`. The trunk session
  writes `proto` into the buffer `Program.kept` holds, so the second pass reads the engine's prototypes. Because
  the second pass reads them after the rows are narrowed, **one batch at a time** holds here too (the rule of
  `fam-segment`, item 3): the TensorRT session of a segment model does not launch a second batch before the
  masks of the first are read. `has_tensorrt_form` is true for `Task::Segment`; with it `matches!` covers every
  task, so the function and its callers' branches are deleted in this card (no dead code).
- **Tests.** Python, red first: detector and pose cuts unchanged (bytes). The segment cut has four roles;
  `coef` has `nm` channels and the rows of the box map; `proto` has `nm` channels and the cells of its one
  level (plant: declare `npr`, the shape check refuses the cut).
  `prove_identity` fails when the prototype map is taken before its activation (plant). Rust, after
  `fam-segment`: `roles_of` on `tiny_seg26` and `tiny_seg11` names four roles. The host runner on trunk steps
  plus the tail, then the mask grid reference, equals the full program's rows bit for bit and its masks byte
  for byte. Two batches in a row answer their own masks (plant: allow the second launch, the first batch's
  masks change).
- **Proof in stage B.** The engine builds. Rows inside the `native` bars. Masks against our executor: the two
  FP16 mask floors of runbook S8.2, and E11's accuracy bar.
- **Answers.** Last digits of rows; mask bytes may differ in a few cells at the 0.5 edge, counted by the floor.

### Group 5: the YOLO26 family, product routes (wait for the owner, no cards yet)

**Superseded on 25 Dec:** the owner asked for the three routes. Their cards are J5, J6 and J7 in section J, and
where they differ from the table below (the segment route answers polygons, the oriented route answers corners)
section J holds.

Every item here is **new product behaviour**. It enters no release without the owner's word. Each route gets its
own reviewed card when the owner has chosen it. The table is the scope, not a brief.

**What exists already.** Storage: `mask_polygon` on items (`src/db/models/items.py:95`), `keypoints` beside it.
Screens: Cropwright draws mask polygons (`frontend/src/lib/components/cropMeta/CropSourceContext.svelte`) and
skeletons (`frontend/src/lib/pose/skeleton.ts`). Nothing stores or draws a rotated box: no `angle` column or wire
field exists, and the dataset importers reduce a rotated box to its upright box. No crop-classifier result has a
place. `MODEL_TASKS` in `src/domain/model_families.py:51` lacks `pose` and `obb`, and `SERVED_TASKS` is `detect` only.

| Step | Files | Classify (`fam-route-classify`) | Segment (`fam-route-segment`) | Oriented (`fam-route-obb`) |
|---|---|---|---|---|
| Engine branch | new `FE/branches/<task>.rs`, `FE/branches/mod.rs` (`BUILT`), `FE/wire/plan.rs`, `FE/wire/plan/detectors.rs`, `FE/photo/rounds.rs` | `classify`: on the frame or on each detected box's crop | `segment`: as `pose` | `obb`: as `pose` |
| Input | | **A new crop recipe is needed.** Ultralytics 8.4.220 resizes the shorter side with an antialiased bilinear filter, takes the centre square, scales to 0 to 1, mean 0 and deviation 1. `whole_frame` and `whole_frame_bilinear` do not crop. `center_crop_bilinear` does not place the cut there: the parity target is Ultralytics `classify_transforms` (torchvision `Resize` and `CenterCrop`), which cuts the longer side to a whole number and halves the offset half to even, where the encoder's square rounds the longer side and halves the offset down. The third recipe is "centre crop, antialiased": torchvision's placement (`classifier_square_geometry`) with the filter `whole_frame` uses | a letterbox | a letterbox |
| Plan field | same | `classifier: {model, input_size, on, top_k}` | `segment: {model, input_size, letterbox_fill, suppression}` | `obb: {...}` the same four |
| Answer tensors | `scripts/codegen/frame_engine_contract.py` (`SHAPES`), `src/domain/frame_engine_outputs.py` | `cls_top_classes` INT32 `[m, k]`, `cls_top_scores` FP32 `[m, k]` | `seg_boxes` FP32 `[n, 4]`, `seg_scores`, `seg_classes`, `seg_mask_rects` FP32 `[n, 4]` (the box before clamping, which the grid lies over), `seg_masks` UINT8 `[n, 3200]` | `obb_boxes` FP32 `[n, 5]` in photo pixels with the canonical angle, `obb_scores`, `obb_classes` |
| Rules that land here | | | polygons from the grid into `mask_polygon` | **The canonical form**, Ultralytics' documented label form: `w >= h`, angle in `[-pi/4, 3pi/4)`. For `w == h` the angle is reduced to `[-pi/4, pi/4)`, so a square has one form. Reduce with `rem_euclid` and map a result equal to the modulus to the lower end. **The letterbox undo:** centre minus the pad, divided by the scale. Width and height divided by the scale. Angle unchanged. No clamp. Pixels, since a rotated box cannot be normalised per axis without changing its angle. Read the angle note of the Ultralytics page once more in its pinned form before coding |
| Clients | `engine/crates/op_engine_client/src/plan/mod.rs`, `answer/outputs.rs`, `answer/mod.rs`. `src/domain/frame_engine_wire.py`, `frame_engine_detectors.py`, `processing_plan.py`, `src/services/engine_inference.py`, `src/clients/frame_engine.py` | | | |
| Model | `export/model_sources.py` (`Recipe`), `models/<name>/config.pbtxt`, the contract's `tensor_models`. A UINT8 output also needs `every_tabled_model_round_trips_its_bytes_through_the_stub` (`FE/front/tensor/families_tests.rs`) to learn that datatype | `yolo26s-cls.pt` | `yolo26s-seg.pt` | `yolo26s-obb.pt` |
| Storage, screen, training | new work | a result place for crop classes, training from the user's labels (`12` item 11: large) | exists | a migration and a drawing (`12` item 13: large) |

### Group 6: kernel work left after plan 12

**The documented list, technique by technique** (file `13` sections 2 to 4, the owner's point 2).

| TensorRT technique | Ours today | Lane, or why it is not copied |
|---|---|---|
| Fold batch normalization and constants | done | none |
| Activation, bias, shortcut inside the convolution | done, PReLU included | exact GELU for the text detector: `fam-k-gelu`, gated |
| Join small pointwise chains | mostly. The gate fusion may have lost parallel work | M3, `fam-gate` |
| Sibling convolutions in one launch | YOLO and two of three SCRFD heads | `fam-k-epilogue` (an activation per channel range) |
| One matrix product for the whole batch | done | none |
| Fused attention on tensor cores | done | none |
| Replay as one recorded graph | done for image models | text towers: `fam-text-graphs`, waits for the owner |
| Memory plan, channels-last layout padded to 8 | done | none |
| Kernel chosen for the batch served | a rule, never measured | M4, `fam-tile-rule` |
| Kernel chosen by timing on the card | the table exists and is empty | `fam-tiles`, `fam-tiles-engine`, M5 |
| Matrix algorithm chosen by timing | no | `fam-matmul-tune`, after M1 |
| Tensor cores for FP32 models (TF32) | no | not copied: our FP32 is the exact reference (plan 12, owner question 1) |
| FP16 sums on gaming cards | no | not copied: sums stay FP32 for accuracy (`13` section 2.4) |
| Opportunistic batching | missing | `fam-idle-batch` |
| Two batches in flight | ours only | `fam-trt-inflight` |
| Build on a quiet card | unknown for today's engines | wave 4 builds on an idle card |
| cuDNN, Winograd, INT8 | no | not copied: `13` section 5.5 and plan 12 section 9 |

**How a kernel lane works** (review C1). A kernel area's `state` belongs to the whole area
(`engine/kernels/manifest.toml`). The areas `norm`, `yolo` and `convmma` are built. In a built area
`cargo xtask kernels check` requires every listed entry in the committed PTX and a matching source hash, and it is
a commit hook. Flipping the area to `source-only` would drop it from the embed module and refuse every default
build. So:

- **An area that is already built stays `built`.**
- **Written before the build:** the kernel source, the entry name in `entry_points`, the tolerance row, the
  launcher, the host reference, the host tests, the callers. **Where it lives:** uncommitted in the lane's
  worktree, the same pattern as wave 1. The hook `engine-kernels` stays red there until the build.
- **What waits for stage B:** the build by the coordinator (`docker/kernel-builder/run.sh build <area>`, then
  `run.sh check --rebuild`), the device tests, and the commit. One commit holds the source, the PTX, the cubins,
  the manifest hashes and the callers together.
- **No other lane is merged on top of an unbuilt kernel lane,** and a lane that depends on a new kernel is not
  compiled in stage A.
- **Written blind, honestly:** cuda-oxide may refuse or miscompile it. Each kernel lane budgets one fix pass in
  the builder. Registers, stack and speed are unknown until then.
- One kernel lane at a time, in the order below, because a shared file changes every kernel's hash.
- Reference bytes are committed before the kernel is built, from a source that is not the code under test.
- Each kernel test fails by a clear margin on a planted fault, checked once with the compiler cache off.
- Briefs carry the traps of file 11: never pass a written buffer as a plain slice, `max` and `min` differ on
  signed zero, a grid is limited to 65,535 per axis, load 16 bytes at once where aligned.

#### Stack lint (`fam-ptx-lint`)

- **Goal.** A kernel that puts work on stack memory is seen at the gate, not in a trace. **Kind.** Tooling.
  **Base.** Now. **Size.** S. **Blind.** Safe.
- **Files.** `engine/xtask/src/kernels/ptx_lint.rs`, `engine/xtask/src/kernels/check.rs`, a new
  `engine/xtask/src/kernels/stack_allowed.toml`. Nothing under `engine/kernels/`, which belongs to the kernel lane.
- **Change.** A second function beside `problems` (which keeps its signature), called at `check.rs:197`. It counts
  **declarations** of local stack memory per entry (`.local ... __local_depot`), not every line that names the
  depot. An entry with a depot fails unless the list has a row `file entry reason` for it. A row that no longer
  matches a depot fails as stale, so the list only shrinks. The lane seeds the list from a text scan of the
  committed PTX. A depot is not always a spill: an array indexed at run time also makes one, and the reason says
  which.
- **Tests.** Host, red first: a PTX fixture with a depot and no row fails. A stale row fails.
- **Dropped after review:** the host bank test. It would check a copy of the kernel's index rule, and stay green
  if the kernel were wrong.

- **What the lane found (25 Dec, by reading the committed kernel text, not yet compiled).** 25 declarations of
  stack memory in the built kernels, and the seeded list has one row for each. Eight are in inner loops: the
  seven `conv_mma` bodies (64 to 584 bytes each) store the accumulator at each step over K, and the fused
  attention body (128 bytes) loads and stores its output accumulator for every key tile (the arrays indexed
  inside the loops of `engine/kernels/op-nn-kernels/src/convmma/attn_flash.rs`). Of the other 17, six are level
  tables or scratch for trigonometry, and eleven only pass an output handle to a body that was not inlined.
  The eight are a lead for the kernel lanes, the same kind as row 9 of file 11: an accumulator kept in registers
  instead of on the stack. Whether it costs measurable time is not known. M1's trace of the PE encoder and of a
  detector says so before a kernel lane is cut for it. The rows name device functions as well as entries, and a
  device function's name carries a crate hash, so a toolchain bump renames those rows.

#### Narrow arg-max (`fam-k-norm`): the first kernel lane, starts after wave 1 is merged

- **Goal.** The class arg-max stops giving a 256-thread block to every anchor when a row has 1 to 80 classes
  (`04:K1`, `12:Y6`).
- **Kind.** Kernel lane, area `norm`. **Size.** M. **Blind.** Not blind for the kernel. The host part is safe.
- **Files.** `K/norm/select.rs`, `engine/kernels/manifest.toml`, `engine/kernels/tolerances.toml`,
  `GN/kernels/norm.rs` (entry list at 24, the launcher `argmax` at 325), `GN/reference/select.rs`,
  `NC/run_heads.rs` (29, 178, 263), `NC/run/best_read.rs`, `NC/op_info.rs` (118 to 155), `NC/lower.rs`, and the
  tests `exact_kernels.rs`, `net_nms.rs:389`, `net_cuda_lower.rs:201`, `net_heads.rs:403`, `tests/gpu/norm.rs`,
  `reference_hand_values.rs`.
- **Part 1, the kernel.** New entry `norm_argmax_small_f32(x, index, value, d)`: thread `t` owns row `t` and scans
  its `d` classes with the same `sort_key` and `>` as today, the same `NO_INDEX` and `-inf` answer, the value read
  again from `x`. `argmax` in `GN/kernels/norm.rs` picks the entry by `d` (start at `d <= 256`, set by
  measurement). The text recogniser (18,712 classes) keeps the block-per-row form. The arg-max has five call
  sites: the lane lists each and which entry it gets.
- **Part 2, the one-class skip.** For one class the arg-max is the score itself. The review holds this needs no
  kernel, and file 12 doubts it ("a tail that can read scores without the arg-max output"). The lane reads
  `NC/run_heads.rs` `decode` first and says which is true. If it is Rust only, it is split off as its own small
  lane and need not wait for a build.
- **Not in this card.** Folding the finite guard into the arg-max (`04:K4`). It changes the captured pass in
  `NC/trunk/session.rs:285-300`, which `speed-ocr` holds, and it must stay limited to the class scores, because
  the box maps would lose a guard they have today. It gets its own card after `speed-ocr` is merged.
- **Tests.** Host, red first, against the reference: byte equality of `index` and `value` with the old entry on
  random rows, ties, `-0.0` and `+0.0`, all-NaN rows and `-inf` rows. Device: the same on the card. The detector
  parity tests do not move.
- **Proof in stage B.** The kernel's share in M1 before and after. **Answers.** Exact.

#### The other kernel lanes: rows, each with its card when its measurement is in

| Order | Lane | What | Sources | Starts when | Answers |
|---|---|---|---|---|---|
| 2 | `fam-masks-kernel` | The mask grid, area `yolo` | `12:Y3`, `04:R7` | after `fam-masks-ref` and `fam-k-norm` | exact |
| 3 | `fam-gate` | See group 1 | `13:N0` | M3 confirms | exact |
| 4 | `fam-k-epilogue` | Unroll the convolution's last loop. An activation per channel range, then all three SCRFD heads in one launch | `13:N7` = `04:R5`, `13:N8` | after M1, and after `fam-ptx-lint` shows the local-memory loads | exact |
| 5 | `fam-k-yolo11-tail` | Score first, decode late, suppress over a compact list. Late key-point decode | `04:K2`, `12:Y7`, `12:Y9` | M8's `only_detect_yolo11` trace puts the tail above 5 % of a batch | same rows, ties included |
| 6 | `fam-k-staged` | Staged layer norm, depthwise and pooling | `13:N6`, `04:R3`, `04:R4` | M1 shows them above 2 % | exact where the sum order is kept |
| 7 | `fam-k-gelu` | Exact GELU inside the convolution for the text detector, layer norm joined with rotary (card K3 of plan 12, which is not built) | `13:N5`, `04:R6` | M3, M9 and the verdict keep our executor in play for text | slight change, the box bar of plan 12 |

Plan 33 wave 3 also lists `04:K5` (video letterbox) and the CUDA C items. They stay there. A 128 x 128 tile with 8
warps joins lane 4 only if `fam-tile-rule` leaves a gap.

**Rust only, no kernel build. Rows, no cards yet.**

| Lane | What | Starts when |
|---|---|---|
| `fam-matmul-tune` | Time the first 8 cuBLASLt suggestions per product and keep the winner (`13:N3`, `04:R2`), with the split-K 1 rule of `fold_refusal` and one choice for all batch sizes. `RT/plans.rs` (`PlanStore`) holds the store and has **no caller today: it is dead code**. Either this lane wires it into `GN/kernels/linear.rs:179`, or, if M1 does not ask for the lane, the coordinator deletes `PlanStore` | M1 shows the products' share in the PE encoders |
| `fam-text-graphs` | Record the text towers as graphs (`13:N9`), `engine/crates/vit_rs/src/clip/device.rs` | the owner asks for faster search queries |

Plan 12's status line says "F1 to F6 and K1 to K4, merged". Card K3 is not built (`13` section 4.1). The
coordinator corrects that line when this plan is merged.

### Group 7: batching and sizing

**What the batcher does today** (`engine/crates/gpu_sched/src/batcher.rs`). One batcher per model. A group of equal
shape leaves when its rows reach the largest preferred size that fits, or when its oldest call is due
(`max_queue_delay`). The config comes from the model's `config.pbtxt` through `FE/repository/config.rs`
(`batcher()`). No `OP_*` setting changes it. The installer rewrites `max_batch_size` in each `config.pbtxt` from the
profile in `config_templates/profiles/*.json` (`scripts/lib/config.sh:159`), and leaves the PaddleOCR models alone.
The file sizes the batcher. The contract sizes a call. The runner keeps at most `MAX_IN_FLIGHT = 2` batches
launched (`RT/runner.rs:51`). After an out-of-memory error the batch cap falls (`RT/unit.rs:158`, `shrink_below`).

**After wave 1** (`lane/speed-runtime`). A group leaves early at its smallest preferred size (`leaves_early`), the
batch that leaves takes whole calls up to `max_batch`, and a finished batch is answered inside its launch.

**What is still missing, by the list of file 13 section 7.**

| Point | State | Where it is planned |
|---|---|---|
| 14. Batch what is waiting, zero wait on an idle card | Missing: a single call waits the full delay (5 ms for pose and plates, `12:Y11`) | `fam-idle-batch` |
| 15. Measure what batching gives first | Missing | M6 |
| 16. Group by size, limit by padded size, report the padding | Text recogniser only | `speed-ocr-widths` of plan 33 wave 2 (`08` D1, D2). Add to its brief: report the share of padded cells per batch |
| 17. One graph per served batch size | Every size up to the limit is captured at load, which costs memory and load time (`03:R5`) | `speed-contexts` of plan 33 wave 2, sized from M6 |
| Two batches in flight | Our executor only | `fam-trt-inflight` |
| Asynchronous requests | The front is asynchronous. Each photo moves on its own, and a tensor call takes no photo slot | plan 33 `speed-branch-chains`, `speed-client` |
| A batch size from the card's memory at load | Only the fall after an out-of-memory error | left to `fam-sizing`, with the memory plan of plan 32 |

#### Zero wait on an idle runner (`fam-idle-batch`)

- **Goal.** A single photo or query is never held back for company that is not coming.
- **Kind.** Engine work. **Base.** After wave 1 and after `fam-waits` (both edit `RT/runner.rs`). **Size.** M.
  **Blind.** Safe for the rule. The test rewrites are the work.
- **Files.** `engine/crates/gpu_sched/src/batcher.rs`, `engine/crates/gpu_sched/tests/batcher.rs` (30 calls of
  `poll`), `engine/crates/gpu_sched/tests/rows.rs` (18 calls), `RT/runner.rs`,
  `engine/crates/gpu_runtime/tests/runner.rs` (line 216: a 600 s delay released by a zero-delay call),
  `engine/crates/gpu_runtime/tests/registry.rs` (the full queue, the call that expires while queued, the cut after
  a shrink), `FE/models/tests.rs` (from 719, 802, 837, after `speed-ocr` is merged).
- **Change.** `BatcherCore::poll(&mut self, now)` gains the runner's state: `poll(now, idle: bool)`. With `idle`
  true (nothing in flight for this model) every non-empty group is ready at once and takes whole calls up to
  `max_batch`. With a batch in flight the rule of wave 1 applies, so calls gather while the card works. That is
  opportunistic batching as NVIDIA describes it (`13` section 7, point 14). The runner passes
  `exec.in_flight() == 0`. A TensorRT launch that runs to its end leaves nothing in flight, so it is "idle" between
  batches and calls gather during the run. No setting and no self-tuning (`11`, dead ends).
- **Rule for the tests.** The 48 existing calls go through a small test helper `poll_busy(now)`, so their meaning
  does not change. A test that needs calls to wait keeps the runner busy with a held batch, as
  `FakeStream.hold_first` does. **No test is loosened.**
- **Tests.** Host, red first: one call on an idle runner leaves at once with a 5 ms delay set. With one batch in
  flight the same call waits for its due time or a preferred size. Calls that arrive during a batch leave as one
  batch when it completes.
- **Proof in stage B.** p50 latency of `only_pose` and `only_detect` at 1 in flight falls by about the delay.
  Photos per second at 32 and 128 in flight are not slower beyond the spread. It is its own commit and is benched
  with and without, as plan 33 does for the batcher change.
- **Answers.** As the batcher change of wave 1: a vector can move in its last bits when its batch size changes.

**Settings an install gets by card size (`fam-sizing`, a row: its card is written after M6).** Nothing is tuned by
itself at run time.

| Setting | Rule | Decided by |
|---|---|---|
| Preferred sizes per model | The sizes whose time per row beats the next smaller size beyond the spread. A model that gains nothing gets none | M6 |
| `max_batch_size` in the profile files | The largest size that gains and that the card's memory plan holds. YOLO11's limit of 64 falls to 16 if M6 shows no gain above 16 (`12:Y9`) | M6, plan 32 |
| `max_queue_delay` | Stays, as the upper bound under load | M2, latency rows |
| In flight per model | 2, fixed | `fam-trt-inflight` |
| Photos in flight, workers, lanes | Plan 33 wave 0 sweep | plan 33 |

`speed-ocr` is changing the call limit now (`FE/models/tests/call_limit.rs`). `fam-sizing` reads that merge first.

### Group 8: the load client and the kit

#### Answers per photo (`fam-loadgen`)

- **Goal.** A benchmark can say "these two arms gave the same answers", photo by photo.
- **Kind.** Tooling. **Base.** Now. **Size.** M. **Blind.** Safe.
- **Files.** `engine/crates/frame_engine_loadgen/src/client.rs`, `exchange.rs`, `measure.rs` (it builds the row at
  204 to 265), `commands.rs` (the option), `row.rs`, `list.rs` if the index needs a name, a new `answers.rs`, the
  crate's `tests/`, and the two readers that refuse another schema:
  `scripts/research/bench3/clients/loadgen.py:24` and `tests/research_scripts/test_bench3_clients.py:24`.
- **Why the first design was wrong.** The client runs for a time window and walks the list round robin
  (`exchange.rs:100-170`). A faster arm answers more photos. A digest over "the photos of the window" then differs
  between two arms with equal answers.
- **Change.**
  1. *One digest per list index*, kept over the warm-up and the window. A photo's digest is over each output
     tensor's name, datatype, shape and raw bytes, outputs sorted by name. Two digests per photo. `discrete`
     covers, by name: `det_classes`, `det_source`, `region_classes`, `region_counts`, `pose_classes`,
     `face_overflow`, `ocr_overflow`, `ocr_texts`, `size`, `status` and the BOOL outputs (`crop_embedded`,
     `face_embedded`, `face_expressed`). `all` covers every output except `decode_route`, which can differ with
     load and belongs in neither. INT64 sums and JPEG bytes (`blur_sums`, `box_exposure`, `face_blur_sums`,
     `crop_jpegs`) follow float boxes, so they are in `all` only.
  2. *Unstable photos.* A photo answered twice in one run with different `discrete` digests is counted in
     `answers.unstable`.
  3. *The row.* `answers.photos` (distinct photos seen), `answers.list_photos`, `answers.unstable`, and one
     combined digest of each kind, which is set only when every photo of the list was seen and is null otherwise.
     `SCHEMA` becomes `op-fe-loadgen/2`.
  4. *`--answers-out FILE`* writes one line per photo seen: list index, `discrete`, `all`. The compare of two arms
     is done over the photos both saw (`fam-kitplans`).
  5. `sha2` is a dependency already.
- **Dropped after review:** power and temperature in the load client. The kit records both since `7546a9ca86`.
- **Tests.** Host, red first: two responses with the same outputs in another order give the same digest. One
  changed byte in `det_classes` changes `discrete`. One changed byte in an FP32 output changes only `all`. A
  changed `decode_route` changes neither. A run that saw 3 of 5 photos has null combined digests and three lines
  in the answers file. A photo answered twice differently counts as unstable.
- **Proof in stage B.** Two runs of one arm on `library_full`: the per-photo compare shows no changed photo, or
  only photos named unstable.

#### Trace split (`fam-trace`)

- **Goal.** One command says where a model call's wall time goes. **Kind.** Tooling. **Base.** Now. **Size.** S.
  **Blind.** Safe for the arithmetic, risky for the table names.
- **Files.** New `KIT/trace_split.py`, new `tests/bench/test_engine_speed_trace_split.py`, one line in
  `KIT/README.md` (or `check_unreferenced_files.py` refuses the new script).
- **Change.** Read the `.nsys-rep` through `nsys export --type sqlite`. The lane reads the table names of the
  export in the Nsight Systems user guide and names the version it read. A missing table is an error that names
  it. Per stream and per graph replay: the wall time from the launch call to the return of the wait that follows
  it, the summed kernel time on that stream inside it, the gaps between its nodes, and the time after its last
  node. **Group by thread id.** The thread name is a label only. `--thread-prefix` defaults to `gpu-model-` and
  takes the new form when `fam-waits` is merged. The tables hold our own times only.
- **Tests.** Host, red first: a small synthetic database with two streams and known gaps gives the known split. A
  database without the kernel table fails with the table's name.

#### Kit plans and the answers compare (`fam-kitplans`)

- **Goal.** The single-task rows run with the kit, and the compare can refuse a false "no answer change".
- **Kind.** Tooling. **Base.** After `fam-loadgen` and `fam-trace` (shared `KIT/README.md`). **Size.** S.
- **Files.** `KIT/make_plans.py` (`one_branch_plans`), `KIT/photo_rows.sh` (`singles`, and `--answers-out` per
  row), `KIT/settings_ab.sh` (`--common`), `KIT/engine_up.sh` (the default preload), `KIT/report.py`,
  `KIT/README.md`, `tests/bench/test_engine_speed_report.py`.
- **Change.** Plans `only_pose`, `detect_pose`, `only_detect_yolo11`, `two_detectors`, `only_plate_reader` with the
  JSON of `12_yolo_family.md` from line 353, and `library_full_no_ocr`. The preload gains `yolo26_small_pose`,
  `yolov11_small_trt_end2end`, `plate_reader`. `settings_ab.sh --common "<options>"` gives every leg, base
  included, the same options. `report.py compare` gains the answers verdict: it reads the answers files of the A
  and B legs, takes the photos both sides saw, and reports "same answers" when no shared photo has a different
  `discrete` digest **beyond the photos that also differ between the two A legs**. It prints the counts: shared,
  different, different inside A.
- **Tests.** Host, red first: the new plan names are written. Two answers files with one differing shared photo
  give "answers differ". The same photo differing inside the A legs gives "same answers" and is counted.

## D. Order and dependencies

### State on 25 Dec after the owner's answers, and what comes next

Read in git at `cb19311d9e`, corrected after the second review. This block is the current order. The tables
under "The first order" below are kept for their file lists and are no longer the state.

**Merged into `int/engine-speed`:** the whole first wave of plan 33 (runtime, crops, admit, ocr, video),
`fam-trace`, `fam-roles` export half, `fam-loadgen`, `fam-kitplans`, `fam-ptx-lint` (at `fa1d14f84e`).

**Written, uncommitted, not compiled** (each in its worktree under `.claude/worktrees/`):

| Worktree | Holds | Stacked on top, same worktree |
|---|---|---|
| `fam-tiles` | `fam-tiles` | `fam-tiles-engine` |
| `fam-classify` | `fam-classify` | `fam-obb`, then the `fam-roles` Rust half |
| `fam-task-fp16` | `fam-task-fp16` (Python part committed on its lane) | `fam-masks-ref` |
| `fam-waits` | `fam-waits` parts 1 and 2 | `fam-idle-batch` |

**Rules of the compile pass.**

1. **One compile at a time** on the shared build folder, 8 jobs, niced. The other project on the host goes first.
2. **Touch before the first build** (file 11, last section, lesson 4). Cargo judges a crate fresh by file time,
   and worktrees share the build folder. Before the first build of a pass in a worktree, touch every file that
   differs from the tree that was built last (`git diff --name-only <last built commit>` plus the untracked
   files). A merge or a checkout writes new file times and needs no touch.
3. A stacked lane is compiled and committed in the order it was written, lower lane first, then the worktree is
   merged once with `--no-ff`.
4. A kernel lane is not compiled in stage A. Nothing is merged on top of it before its build (group 6).
5. **A route lands in one merge** (section J). Its lane is never merged part by part.

**Every card of section J against the open worktrees** (files shared, so the order).

| Card | Shares with | Order |
|---|---|---|
| J1 | `fam-tiles` (`NC/lower16.rs`, `GN/net/tune.rs`), `fam-task-fp16` (`device_tasks_fp16_gpu.rs`) | after both are merged |
| J2 part A | none | now |
| J2 part B | `fam-tiles` (`env_catalog.toml`, `operations/frame-engine.mdx`, the generated page), `fam-classify` (`executor/sessions.rs`, `trt/needed.rs`, `CHANGELOG.md`) | after both are merged, and after part A |
| J3 | `fam-waits` only if `gpu_runtime/src/staging.rs` is touched | after E0a, after `fam-waits` |
| J4 | `fam-waits` (`wait_mode_device.rs`) | after `fam-waits`, after E17 |
| J5 part 1 | none | now |
| J5 part 3 | `fam-tiles` (`env_catalog.toml`, the generated page), `fam-classify` (`CHANGELOG.md`) | offline code now. The settings line and the changelog line after those merges |
| J5 part 2 | builds on `fam-classify` and `fam-obb` | after both are merged |
| J7 | `fam-obb` as input. Shares almost every file with J5 | after J5 has landed |
| J6 | `fam-segment` and the mask kernel. Shares almost every file with J5 and J7 | after J7 has landed and E1 is done |

**Can be written now, without compiling.**

| Item | Size, blind mark | Worktree and base | Stacked on |
|---|---|---|---|
| J5 part 1 (contract) | S, safe | new worktree `fam-routes`, branch `lane/fam-routes` from `int/engine-speed`. Committed there, not merged | nothing |
| J5 part 3 (caller, storage, migration `0113`, screen), offline | L, safe | the same worktree | J5 part 1. Leaves out the settings line, the changelog line and the recipe |
| J2 part A (the evidence file's key and fields, the three tools) | S to M, safe | new worktree `fam-text-fp16` from `int/engine-speed` | nothing. May merge alone: it changes no answer |
| `fam-k-norm` | M, kernel lane | its own worktree, uncommitted until E1 | nothing (group 6) |

**Next, each when its base is merged.**

| Item | Size, blind mark | Worktree and base | Waits for |
|---|---|---|---|
| J5 part 2 (engine, client) | M, risky | `fam-routes`, rebased on `int/engine-speed` | `fam-classify` with `fam-obb` merged. Then the lane's last lines, then one merge |
| J2 part B (the rule) | M, safe | `fam-text-fp16`, rebased | `fam-tiles` and `fam-classify` merged |
| J1 | M, risky | new worktree | `fam-tiles` and `fam-task-fp16` merged |
| J7, all parts | L | a fresh route lane | J5 landed |
| J6, all parts | L, part 2 not blind | a fresh route lane | J7 landed, `fam-segment` merged, the mask kernel built |
| J3 | S to M, safe | new worktree | E0a fails. `fam-waits` merged |
| J4 | S, safe | new worktree | E17 asks. `fam-waits` merged |

**Merge order from here.** `fam-tiles` (with `fam-tiles-engine`), `fam-task-fp16` (with `fam-masks-ref`),
`fam-classify` (with `fam-obb` and the `fam-roles` Rust half), `fam-waits` (with `fam-idle-batch`), J2 part A,
then `lane/fam-routes` (J5 whole), J2 part B, J1, the J7 lane, and the J6 lane after E1. After each merge: the
offline guard tests, `make contracts-check`, and one Alembic head.

**The cache goes cold once.** The prepared-graph and engine cache keys go through `build_key` in
`export/onnx_cache.py`, which hashes the text of **every** `export/*.py` file (`_recipe_digest`), and through
`tool_digest`, which covers `export/trt/` and the `uint8` prefix writer. Files under `export/weights/` and the
versions of the libraries in the export image are in the key as well. So the cold batch is every change to any
of these, landed together:

- the `fam-roles` export half (merged on this branch already, so this branch's cache is cold now),
- `fam-roles-tasks` (the cuts of oriented, classify and segment),
- the shapes per model of plan 33 wave 4,
- **the three recipes of J5, J6 and J7 in `export/model_sources.py`, as one commit**,
- any change to a text model's export source, and any library change in the export image.

They land on this branch before the single engine-build session of wave 4, which uses a cache folder of this
branch's own. They enter a release branch in one merge, at a time the owner picks, never during a release round
(the cache is frozen then). The routes' other commits do not need the recipes to be tested offline, and stage B
converts the three task models by hand before that (E0e). Outside the batch: J2 (the precision is not in the
prepared-graph key and no export file changes) and new model folders. Engines already in a model's `trt/` folder
stay current through all of this. J2 adds two FP16 text engine builds to an install once its switch is set.

### The first order (written before the first wave was merged)

**Files the wave 1 lanes hold** (read again in git on 25 Dec. `speed-ocr` and `speed-video` are still moving, so a
lane reads `git status` of those worktrees before it starts).

- `speed-runtime` (committed): `RT/{runner,unit}.rs`, `gpu_sched` batcher and its test, `gpu_frame/src/{cuda,lib}.rs`
  and `cuda/wait_mode.rs`, `FE/engine/mod.rs`, `FE/settings.rs`, `settings_cases.json`, `wait_mode_device.rs`,
  `src/config/env_catalog.toml`, the pages `environment-reference.mdx` and `operations/frame-engine.mdx`.
- `speed-crops` (committed): `FE/engine/mod.rs`, `FE/kernels.rs`, `FE/photo/{phases,quality,quality_tests}.rs`,
  `gpu_frame/src/frame_pool.rs`, `gpu_frame/tests/frame_pool_device.rs`.
- `speed-admit` (committed): `FE/admission.rs`, `FE/engine/{gpu,slots}.rs`,
  `FE/photo/{budget,device,fake,mod,tests,tests_admit}.rs`, `gpu_frame/src/budget.rs`.
- `speed-ocr` (one commit, more staged): `engine/Cargo.toml`, `engine/Cargo.lock`, `frame_engine/Cargo.toml`,
  `ATTRIBUTION.md`, `FE/branches/mod.rs`, `FE/branches/ocr/{contours,db,mod}.rs`,
  `FE/models/{in_process,job,rows,stub,tests,wired}.rs`, `FE/models/tests/call_limit.rs`, `FE/models/wired/tests.rs`,
  `FE/models/trt/{ocr,range}.rs`, `gpu_frame/src/model_calls.rs`, `NC/trunk.rs`, `NC/trunk/{pass,session}.rs`,
  `gpu_nn/tests/gpu/{main,trunk,trunk_counts}.rs`, `golden_ocr.rs`, `env_catalog.toml` and the two pages of
  `speed-runtime`. Plan 33 also reserves `FE/models/{device,metrics}.rs`, `FE/models/trt/device.rs`, `NC/run.rs`
  and `NC/run/best_read.rs` for it. It has not touched them yet. They count as held until it is merged.
- `speed-video` (uncommitted): `FE/video/`, `gpu_video/`, `gpu_frame/src/cuda/{event,tests}.rs`,
  `GN/kernels/{track,vprep}.rs`, `gpu_track/src/dcf/device.rs`, `video_letterbox_device.rs`, and the page
  `architecture/frame-engine-and-ingest.mdx`.
- `speed-benchkit2`: merged at `7546a9ca86`.

**Shared files, settled.**

| File | Lanes | Rule |
|---|---|---|
| `engine/crates/yolors/Cargo.toml` | `fam-tiles`, `fam-task-fp16` | Neither edits it. The coordinator adds each `[[test]]` entry at that lane's compile slot |
| `engine/crates/gpu_nn/Cargo.toml` | `fam-trt-inflight` (b) | The same rule |
| `architecture/frame-engine-and-ingest.mdx`, line 76 | `fam-classify`, `speed-video` | The coordinator edits the one line after `speed-video` is merged |
| `FE/models/metrics.rs`, line 51 | `fam-classify`, `speed-ocr` | The coordinator edits the one comment line after `speed-ocr` is merged |
| `real_model_gpu.rs`, `real_compare.py` | `fam-task-fp16`, then `fam-masks-ref`, then `fam-segment` | In that order |
| `FE/models/{yolo,yolo_tests,families}.rs`, `executor.rs`, `trt/needed.rs` | `fam-classify`, `fam-obb`, `fam-roles` Rust, `fam-segment` | In that order, one worktree after another |
| `NC/{lower,op_info,run_heads}.rs`, `GN/net/program.rs` | `fam-k-norm`, `fam-segment`, `fam-gate` | One at a time, in the order of group 6 |
| `RT/runner.rs` | `fam-waits`, then `fam-idle-batch` | In that order |
| `NC/graph/launch.rs`, `NC/run/readback.rs` | `fam-waits`, then `fam-trt-inflight` | In that order |
| `KIT/README.md`, `KIT/report.py` | `fam-trace` (one line), then `fam-kitplans` | In that order |
| `env_catalog.toml`, `settings_cases.json` | wave 1, then `fam-tiles-engine` | The generated page is made again after each merge |

**The table.**

| Lane | Kind | Size | Starts | Waits for | Sent forward or dropped by |
|---|---|---|---|---|---|
| `fam-tiles` | engine | M | **now** | | |
| `fam-task-fp16` | engine tests | M | **now** | | |
| `fam-classify` | engine | M | **now** | rebase on wave 1 before compile | |
| `fam-loadgen` | tooling | M | **now** | | |
| `fam-trace` | tooling | S | **now** | | |
| `fam-ptx-lint` (the lint) | tooling | S | **now** | | |
| `fam-roles`, export half | engine | S | **now** | | |
| `fam-masks-ref` | engine | S | after `fam-task-fp16` hands back | | |
| `fam-obb` | engine | S to M | after `fam-classify` | | |
| `fam-roles`, Rust half | engine | M | after `fam-obb` | engine build in wave 4 | |
| `fam-kitplans` | tooling | S | after `fam-loadgen`, `fam-trace` | | |
| `fam-tiles-engine` | engine | S | after wave 1 merges, `fam-tiles` | | |
| `fam-waits` | engine | S to M | after wave 1 merges | | |
| `fam-idle-batch` | engine | M | after `fam-waits` | | |
| `fam-k-norm` | kernel | M | after wave 1 merges, as the one kernel lane | built in E1 | |
| `fam-masks-kernel` | kernel | M | after `fam-k-norm`, `fam-masks-ref` | built in E1 | |
| `fam-segment` | engine + kernel area | L | after `fam-obb` and the built mask kernel | | |
| `fam-trt-inflight` (a) to (d) | engine | S, M, M, M | after `fam-waits`, each part after the last compiles | M1 | M1 (a): behind the kernel lanes. M1 (b): first |
| `fam-one-canvas` | engine | M | after wave 1 merges | M8 | only if `detect_pose` shows the cost |
| `fam-gate` | kernel | S to M | | M3 | confirmed: card written, run. Not: delete the arm |
| `fam-tile-rule` | engine | S | | M4 | wide loses: run. Wide wins: delete `--rule narrow` only |
| `fam-k-epilogue`, `fam-k-staged`, `fam-k-yolo11-tail`, `fam-k-gelu` | kernel | no card yet | | M1, M8, M9 | the shares named in group 6 |
| `fam-matmul-tune` | engine | no card yet | | M1 | or `PlanStore` is deleted |
| `fam-text-graphs` | engine | no card yet | | the owner | |
| `fam-roles-tasks` | engine | no card yet | after `fam-roles` | wave 4 | |
| `fam-sizing` | settings | no card yet | | M6 | |
| `fam-route-classify`, `-segment`, `-obb` | **product** | L each | cards J5, J6, J7 | answered 25 Dec | section J |
| `fam-seg-fp16`, `fam-text-fp16`, `fam-pinned-free-gate`, `fam-waits-events` | engine | M, M, S, S | cards J1 to J4 | J3 and J4 are conditional | section J |

**Seven lanes can be coded right now in parallel**, each in its own worktree cut from `int/engine-speed`, each
uncommitted until its compile slot:

| Lane | Size | May touch |
|---|---|---|
| `fam-tiles` | M | `GN/net/tune.rs`, `NC/lower16.rs`, `Y/bin/yolors.rs`, `Y/exec/{mod,bench,sweep}.rs`, `Y/exec/bench/card.rs`, yolors tests `tune_layers.rs`, `bench_cli.rs`, `device_tile_table_gpu.rs`, gpu_nn test `fuse16_lowering.rs` |
| `fam-task-fp16` | M | yolors tests `device_tasks_fp16_gpu.rs`, `real_model_gpu.rs`, `scripts/native_parity/{real_models.toml,real_inputs.py,real_oracle.py,oracle_yolo_task.py,real_compare.py}`, `tests/native/test_real_weights_tools.py` |
| `fam-classify` | M | `FE/models/{yolo,yolo_tests,families,executor}.rs`, `FE/models/yolo/`, `FE/models/executor/sessions.rs` and its test `no_tensorrt_form.rs`, `FE/models/trt/needed.rs`, `metrics_families.json`, `model-export.mdx`, `CHANGELOG.md`, `Y/lib.rs`, frame_engine tests `yolo_tasks_device.rs`, `held_tensor_route.rs` |
| `fam-loadgen` | M | `engine/crates/frame_engine_loadgen/` (`client`, `exchange`, `measure`, `commands`, `row`, `list`, new `answers`, tests), `scripts/research/bench3/clients/loadgen.py`, `tests/research_scripts/test_bench3_clients.py` |
| `fam-trace` | S | `KIT/trace_split.py`, `tests/bench/test_engine_speed_trace_split.py`, one line of `KIT/README.md` |
| `fam-ptx-lint` | S | `engine/xtask/src/kernels/{ptx_lint.rs,check.rs,stack_allowed.toml}` |
| `fam-roles`, export half | S | `export/trt/sources/yolo.py`, `export/weights/yolo_numpy.py`, tests under `tests/export/` |

They are disjoint by file from each other and from wave 1, with the two coordinator-owned lines named above.

**Compiling and merging.** Stage A compiles one worktree at a time on the shared build folder (plan 33 section 6).
The wave 1 lanes come first. Then, in this merge order: `fam-loadgen`, `fam-trace`, `fam-ptx-lint`, `fam-roles`
export, `fam-tiles`, `fam-task-fp16`, `fam-classify`, `fam-obb`, `fam-waits`, `fam-idle-batch`. A kernel lane is
not compiled in stage A and nothing is merged on top of it.

## E. What stage B gains from this plan

Plan 33 section 6 stage B keeps its three steps. These are added. **The order, the commands and the pass conditions are in [the stage B runbook](36_stage_b_runbook.md); where they differ, the runbook is right.**

| # | Step | Acceptance |
|---|---|---|
| E1 | Before step 1, so the host gates run once on the tree that holds them (runbook block 2): the kernel lanes, one area at a time in the order of group 6. For each: build, `run.sh check --rebuild`, its device test, then the one commit of source, PTX, cubins, manifest and callers | `cargo xtask kernels check` green. Each planted-fault test seen red once with the cache off. Then `fam-segment` may be compiled |
| E2 | In step 2 (the card): the new device files `device_tile_table_gpu`, `device_tasks_fp16_gpu` (yolors), `tile_table_device`, `yolo_tasks_device`, the extended `wait_mode_device` (frame_engine). `trunk_launch_streams` (gpu_nn) and `shared_canvas_device` belong to lanes that are not written, and are not run | All green. `gpu_device_verdict.py` finds every gated target. Each new device test seen red once with a planted fault |
| E3 | Tier `native-parity-real` with the rows `yolo26s-obb`, `yolo26s-cls` and the FP16 judges on the task rows | The bars of the `native` profile. The key-point row at FP16 keeps 0.99 of FP32 |
| E4 | M1, the three traced runs | The split table exists for each. Its reading is written into `33_engine_speed_baseline.md` and settles the order of section D |
| E5 | M3 (gate) and M4 (tiles), each A B B A | A verdict of the judged compare. The answers verdict says "same answers" over the shared photos |
| E6 | M5, the sweep on each card model, idle card | No slower than the rule beyond the spread on every model and batch. No warning for batch 2 or 4 |
| E7 | M6, each engine at batch 1, 2, 4, 8 | A table of our own times per row and the preferred sizes it implies. Then the card of `fam-sizing` is written |
| E8 | M7, executors per model | Private rows written. The tracked table carries words only |
| E9 | Step 3 of plan 33 (the image and the baseline rows) plus the rows of M8, the several-tasks row included, with thread times, power and an answers file per row | No golden moved. No row slower beyond the spread. `only_pose` and `only_detect` at 1 in flight faster by about the queue delay (`fam-idle-batch`, with and without) |
| E10 | M2 and M9 | `block` against `spin`. Text FP16 on our executor by the method of file 10: the rows first, and only if every bar of J2 holds does one commit add them and set the `rust` value of the `[auto]` table to `evidence` |
| E11 | The mask bar: `scripts/bench/mask_grid_accuracy.py` on COCO val2017 | Grid AP keeps 0.99 of the PyTorch model's AP |
| E12 | The pose engine of `fam-roles`, on an idle card. Its Rust half is merged, so installs ask for it now: it is built in runbook step S4.5, not with wave 4 | Pose on TensorRT inside its bars. Detect engines of every install stay current (no key changed) |

**Added on 25 Dec** (sections I and J). E0 runs before every other step.

| # | Step | Acceptance |
|---|---|---|
| E0a | The capture tests with real model families loading and unloading beside a capture, several runs: `a_one_batch_session_captures_while_another_model_serves_and_loads` and `a_pinned_block_freed_while_another_thread_captures_does_not_break_it` | Green every run and equal answer digests. A failure of the second starts J3 |
| E0b | Each model's prepared input, host reference against the card, bit for bit | Equal, or a stated tolerance per model with its reason |
| E0c | Each model alone on an empty card: real memory against the charge the engine makes for it, the text recogniser first | The charge covers the measured memory, or the charge is corrected before any row is believed |
| E0d | The baseline rows again with the new load client (`op-fe-loadgen/2`) | Every later row is judged against this rerun |
| E0e | The three task models converted by hand with `export/weights/yolo.py convert` (their recipes are not merged yet) into a folder of this branch's own. The shipped detectors exported once and the cut's SHA-256 compared with `onnx_sha256` in the installed `engine.json` | Three model folders exist. Every detector's cut is byte-identical |
| E13 | J1: the direct two-group test, the device test of the mask branch at FP16 and the real segment row | Bit-exact against the host on integer data. Inside the derived bound on real data. One image alone equals the same image in a batch bit for bit. The row inside the `fp16_checks` bars |
| E14 | J2, TensorRT: the rows first. The method of file 10 through the product's path on each card model (A6000, 3080 Ti), all four sets, with the agreement fields | Every bar of J2's table holds on every card. Then one commit adds the rows and sets the `tensorrt` value of the `[auto]` table to `evidence` for the network. A miss leaves the value `fp32`. The build time and disk size of the two FP16 text engines go into the upgrade notes draft |
| E15 | J3, from E0a with **both** cases (the library's pinned block and a dropped `PinnedBuf`). Only if one fails: the gated frees, then blocked time of decode workers and runners with and without | Both cases green over several runs. The cost row is written down |
| E16 | The routes, on a test stack under its own compose project name: J5, then J7, then J6. A COCO sample for classify and segment, a public aerial sample for oriented boxes. Before each: the database tier for the route's migration | Each route's "proof with the stack running". The pages viewed in a browser. One Alembic head. Stored processing choices read after the upgrade. Detect rows no slower beyond the spread with the stage off |
| E17 | A video thread-time split under `block` | Decides J4 |

## F. Owner decisions

| # | Decision | Recommendation |
|---|---|---|
| 1 | **Classify on detection crops as a product route**, before anything else of group 5. It is the use the owner named, and the engine half alone gives him nothing he can use | Yes, first. It needs one new crop recipe (centre crop, antialiased), a result place and a screen. Its card is written on his word |
| 2 | The order of the other routes | Segment second: storage and screens for polygons exist. Oriented boxes last: storage, drawing and label export are all new. Pose has its route |
| 3 | Whether the engine-side tasks of group 4 may enter a release before their routes | They add no behaviour to a plan, but they are reachable only by an operator who copies a model folder, and no page documents that. Recommend: keep them on this branch until the first route exists |
| 4 | The mask form: a 160 x 160 bit grid over the box, bar "0.99 of the PyTorch model's mask AP" | Take it. A finer grid or full-size bits can be asked for if a use needs them |
| 5 | FP16 for the two text networks on TensorRT | Unchanged from plan 33: accuracy no longer speaks against it (file 10), speed on the full plan does not yet speak for it. Decide after M1 |
| 6 | FP16 for the text networks on our own executor | Only if M9 passes the same checks as file 10 |
| 7 | The verdict per family (`VERDICTS`), once M7 has rows | Keep TensorRT for every family until a row shows ours ahead beyond the spread at the batch sizes ingest really sends. A batch limit beside a verdict only if a row asks for it (`13` section 6) |
| 8 | Who writes the tile table on an install | Ship one measured table per card model we test, as a data file with tiles only. A card with no table uses the rule. A sweep at install time only if M5 shows tables differ much between cards |
| 9 | Publishing any figure of ours against TensorRT | Not before BL-1 is closed. The owner approves each publication |
| 10 | `OP_FRAME_ENGINE_WAIT` default | `block` if M2 shows less CPU and no slower row |
| 11 | The memory charge of the video decoder and of each model, once E0c has measured real memory against the charge | Correct the charge to the measurement. A charge that would refuse a plan that runs today goes to the owner first |

**Answered on 25 Dec 2026.**

| # | Answer | What follows |
|---|---|---|
| 1 | Yes: classify is wanted, first | Card J5. With a public model the classifier suggests, and it names an object only with one of the project's classes |
| 2 | Yes to the whole family. Order kept: classify, segment, oriented boxes | Cards J6 and J7 |
| 4 | Taken with the family: a measured tolerance is the bar, not bit equality | The mask form and its 0.99 bar stand (E11) |
| 5 | Yes: FP16 for the text networks where accuracy is measured to hold | Card J2. Nothing switches at merge. The TensorRT value is set in E14, after its rows |
| 6 | Yes, the same rule | Card J2. The value for our executor is set after M9, with its rows |

**Working decision of 25 Dec 2026 on 7** ([plan 35](35_shared_engine_service_plan.md), section J and decision
Q5, taken under the owner's rule of that day, open to change): the faster executor serves a family, judged by the
full plan's wall time, and **a tie inside the spread goes to our kernels**, not to TensorRT as the row above
recommends. No family switches without a measured row.

**Still open:** 3 (when any of this enters a release: the 0.8.0 scope stays frozen), 7 (the verdict per family,
after rows), 8 (the tile table on installs), 9 (publishing), 10 (the wait default), 11 (the memory charge).

## G. Risks, what would make this plan wrong, and what is not planned

**Risks.**

1. **Blind code.** Nothing compiles while a lane writes. The compile pass is real work, most of all for
   `fam-trt-inflight`, `fam-segment` and `fam-one-canvas`, which is why they are marked not blind.
2. **Blind kernels.** cuda-oxide may refuse or miscompile a kernel written without the builder. A kernel lane's
   worktree stays red and uncommitted until stage B, and blocks what depends on it.
3. **The two regressions are hypotheses.** M3 and M4 may show nothing. Then the arms are deleted and only the
   table loader and the sweep stay.
4. **The mask grid may miss its bar.** Then the grid grows or the form becomes bits at input size (51,200 bytes a
   kept row), which changes the tensor width and nothing else.
5. **`fam-idle-batch` could lower throughput** on a model that gains much from large batches and whose runner
   goes idle between them. The with-and-without row decides. If it loses, the lane is reverted, not tuned.
6. **The label rename `pose_head` to `task_head`** changes a metric label value. It is in the changelog.
7. **Wave 1 is still moving.** `speed-ocr` and `speed-video` change their file sets. Each lane reads them again
   before it starts, and the two coordinator-owned lines may become more.
8. **The answers compare depends on overlap.** A short window on a long list leaves few shared photos. A row whose
   shared count is under a tenth of the list gives no answers verdict, and the window is made longer.

**This plan is wrong if** M1 shows the card full of model work on the paced path with no gaps and no host tail.
Then no runtime lane of groups 2, 3 and 7 moves photos per second, and the levers are the model-work items of plan
33 section 2 (input size of the text detector, box vectors, a second card), which are the owner's. Its order is
also wrong if M6 shows that batching gains nothing for most models: then `fam-trt-inflight` and `speed-contexts`
shrink to the box-vector encoder.

**Not planned here.**

- The semantic-segmentation and depth checkpoints of YOLO26 (`12`, the map). Outside the five tasks.
- Video per-frame pose, segment or oriented boxes. Video runs box detectors only.
- A shared backbone for several tasks. The published models have separate weights (`12`, "Shared backbone").
- The rotated NMS rewrite (`12:Y10`), the compact pose read (`12:Y8`), shapes per model in the engine build
  (`12:Y12`, wave 4 of plan 33).
- Grouping all boxes of a photo into one `region` call (`12:Y11`), and `boxes` in the load client. No install has
  plate weights to test with.
- A tile table for the plate reader and MobileCLIP (`vit_rs` keeps the rule), and a sweep for faces and text
  models of their own. Their layer keys are covered only where they equal a YOLO key.
- A host-side bank test for shared-memory layouts (`11` row 9). No form was found that tests the kernel and not a
  copy of its rule. The swizzle of `convmma` is documented in `K/convmma/conv_mma.rs`, lines 20 to 24.
- The events of the weight-upload pool and of the video session following the wait mode (C13).
- Power and temperature in the load client. The kit has them.
- cuDNN, Winograd, INT8, TF32 for our FP32 path.
- Upload, training and promotion of pose, segment, oriented and classify models, and a user page for installing
  such a model by hand.
- The CPU-binding row of file 11 and everything plan 33 lists under "Not planned here".

**Still not determined by reading.**

| Question | Who finds out | How |
|---|---|---|
| Whether the one-class skip of the arg-max needs a kernel | `fam-k-norm` | `NC/run_heads.rs`, `decode` |
| Whether `yolors tune --write` can be run on a non-YOLO model folder | `fam-tiles` | `Y/bin/yolors.rs`, `fn tune`. If not, M3's files come from a YOLO model |
| The table names of the Nsight Systems SQLite export at the host's version | `fam-trace` | the Nsight Systems user guide, and one export in stage B |
| The FP16 bars of the `native` profile for oriented boxes and classify | `fam-task-fp16` | `scripts/bench/parity_gates.json`. A missing bar is proposed, not invented |
| Whether the unused-pub check accepts the reference grid before `fam-segment` calls it | `fam-masks-ref` | `scripts/codegen/check_rust_unused_pub.py` |
| Where `Plan::of` of the TensorRT trunk lives | `fam-roles` | `rg "fn of" engine/crates/gpu_nn/src/net/cuda/trunk` |
| Whether today's TensorRT engines were built on a busy card (`11`) | coordinator | cannot be read. Wave 4 builds on an idle card |
| The Ultralytics angle note in the pinned version's own page | `fam-route-obb` | read once more before coding, the review read the live page through a summarising tool |

## H. Review of 25 Dec: what was applied

The review is [`34_plan_review.md`](34_plan_review.md). Its evidence was checked in the code where one look
sufficed: the area state in `manifest.toml` and `check.rs`, `Consumed` in `handoff.rs`, `Table::Held` in
`tensor.rs`, `Tile::shared_bytes`, the empty table in `vit_rs`, `RECIPE_VERSION`, `open_on` in `gpu_native.rs`, the
kit's `--abba` and power lines, and the lane file sets in git. All held.

| # | Outcome | Where |
|---|---|---|
| C1 | applied | Group 6, "How a kernel lane works". Section A no longer has a kernel row of its own. Kernel lanes are uncommitted until E1 |
| C2 | applied differently | `fam-k-norm` has a card with the reviewer's file list and is moved to "after wave 1". Part 2 is not declared Rust only: file 12 doubts it, so the lane reads and says. Part 3 is its own later card |
| C3 | applied | `fam-one-canvas`: after wave 1, size M, the list in `Consumed`, the `Arc` slice, same-round sharing only, gated on M8 |
| C4 | applied | Three cards: `fam-masks-ref`, `fam-masks-kernel`, `fam-segment` with `Program.kept`, `DetectRun::masks`, `Launch::Done`, the full deletion list, the PyTorch side of the bar and the accuracy script. The 640 limit of the "never coarser" claim is stated |
| C5 | applied | `fam-obb` serves the head's own values and cites the page. The canonical form `[-pi/4, 3pi/4)` and the undo moved to `fam-route-obb` in group 5. `oriented.rs` is dropped |
| C6 | applied | `fam-tiles` change 3 (`--card-name`, `--compute-capability`, `--arm`, empty `entries`), M3 and M4 commands |
| C7 | applied | `fam-tiles` changes 3 and 5, M4 runs batches 2 and 4, M5's acceptance |
| C8 | applied | `fam-tiles`: two launches, `fused` set to `None`, the added files, `check_card`, the route of `values.rs` |
| C9 | applied | Section A row "`[[test]]` entries" and section D "Shared files" |
| C10 | applied | `fam-tiles-engine`: the plate reader and MobileCLIP keep the rule, the log says who reads the table, the added files |
| C11 | applied | `fam-gate`: one kernel build, no leftover entry, the full file list |
| C12 | applied | `fam-tile-rule`: narrow rule on a miss, `Tile::shared_bytes`, 100 KB for unlisted capabilities, the corrected test |
| C13 | applied | `fam-waits`: the pool and the video session are dropped, one line in `record_raw`, the note in M2 |
| C14 | applied | `fam-waits`: `NC/graph/launch.rs`, default body of `stream_wait`, the counter-based name, the kit files |
| C15 | applied | `fam-trt-inflight` in four parts, the block pool in `TrunkBuffers`, defaults on `TrunkRun`, the fresh-session comparison |
| C16 | applied | `fam-task-fp16`: oracle, judge, writer, inputs, FP16 judges, Python red-first tests |
| C17 | applied | `fam-classify`: refusal in `setting()`, `yolo_tests.rs`, the rename's files, rectangles for detect only. `YoloError::Task` goes in `fam-segment` |
| C18 | applied | Group 4 intro and the three cards: no tracked config, a temporary repository through the front, the `Held` host test |
| C19 | applied | Change 5 of `fam-classify` is gone. The recipe answer is in group 5 |
| C20 | applied | `fam-roles` export: `RECIPE_VERSION` stays, the old-rule-against-new test, `prove_identity` per role, the `prepare` line |
| C21 | applied | `fam-roles` Rust: no change in `trunk.rs`, `Plan::of` names the role, `engine_missing` |
| C22 | applied | Section A ("a lane without a card is not started"), groups 4 to 7 and section D mark the rows. `PlanStore` is named dead code with its two exits |
| C23 | applied | `fam-ptx-lint`: lint only, the list under `engine/xtask/`, stale rows fail, declarations counted. The bank test is under "Not planned here" with the reason |
| C24 | applied | `fam-idle-batch`: `BatcherCore::poll`, the added test files, `poll_busy`, the held-batch rule |
| C25 | applied | `fam-loadgen` redesigned per photo, the discrete list by name, `decode_route` in neither, `--answers-out`, the files. Power is dropped. The compare is in `fam-kitplans`. Section B and M3 say how arms are compared. Risk 8 names the overlap limit |
| C26 | applied | `fam-trace` groups by thread id, README line, the note on node tracing in M1. `fam-kitplans` waits for `fam-loadgen` only and adds `library_full_no_ocr` |
| C27 | applied | (1) group 4 intro and decision F3. (2) M8's several-tasks row. (3) the technique table in group 6. (4) the memory row in group 7, left to `fam-sizing`. (5) decision F1 |
| C28 | applied | Section D lists read again. New YOLO code under `FE/models/yolo/`. `Y/lib.rs` in `fam-classify`. The changelog line |

One addition the review did not ask for: `settings_ab.sh --common`, in `fam-kitplans`, because the base leg of the
kit has no options and M3 and M4 need both legs on our executor.

## I. What the coding lanes found (25 Dec)

Facts from the hand-backs of the first coding lanes that change a step of this plan. Each was checked against
the lane's worktree. None of the Rust below has been compiled yet.

| Lane | State | What changes in this plan |
|---|---|---|
| `fam-ptx-lint` (lint half) | Written, not compiled | The finding under its card in group 6: eight kernel bodies keep an accumulator on stack memory in an inner loop |
| `fam-loadgen` | Written, Rust not compiled, Python tests green | The row is now `op-fe-loadgen/2`. Hashing uses client CPU, so a rate of the old client and a rate of the new one are not compared. **Stage B reruns the baseline rows with the new client first**, and every later row is judged against that rerun. Power stays in the kit, as section H has it |
| `fam-roles` (export half) | Committed on its lane, 20 tests green | **The model cache goes cold when this merges.** The cache key digests the text of every file under `export/trt/` (`tool_digest` in `export/trt/build_engines.py`, `prepared_key` in `export/trt/engine_cache.py`). A built engine in a model's `trt/` folder stays current, because its key leaves that digest out. But a missing engine, or a new install, builds again for every family instead of reusing the cache. So this lane does not enter a release branch while the cache is frozen for release rounds, and the owner decides when it does. The byte identity of the detection cut is pinned on synthetic graphs only: stage B exports each shipped detector and compares the cut's SHA-256 with `onnx_sha256` in the installed `engine.json` |
| `fam-classify` | Written, not compiled | The device test cannot use the tiny classify fixture: the engine refuses its scale (`UnknownScale` in `engine/crates/yolors/src/arch/spec.rs`). It reads a real converted classify model from a new test input, `OP_CLS_TEST_MODEL_DIR`. The host has no converted classify, segment or oriented-box model today (only pose). The metric label `pose_head` becomes `task_head` |

**Segmentation has no FP16 form on the card (found by `fam-task-fp16`, checked by reading, not run).** The
mask prototype branch upsamples with a transposed convolution (`convt2` in `engine/crates/yolors/src/heads/proto.rs`).
That step is not an FP16 step (`is_fp16` in `engine/crates/gpu_nn/src/net/fp16.rs` does not list it), so it runs
in FP32 as an island. The next convolution is an FP16 step and reads what the island wrote. The lowering has no
cast in that direction and answers `Fp16Error::Interleaved`. The host emulation does not check this, so no host
test saw it. Until it is fixed a segment model runs in FP32 on our kernels, and it has no TensorRT form either.
This is new work for group 6, ordered before `fam-segment` is worth timing. Two ways, to be chosen by the lane
that reads the code:

1. Make the step an FP16 step without a new convolution kernel. A 2 x 2 transposed convolution with stride 2 is
   a 1 x 1 convolution to four times the channels followed by a fixed rearrangement of channels into a 2 x 2
   block of pixels. The 1 x 1 convolution is the tensor-core kernel we have. The rearrangement is a small copy
   kernel, or is folded into the layout the next step reads. Weights are rearranged once at load. This is the
   documented way an optimiser treats such a layer: express it in the primitive it already has tuned.
2. Add the missing cast, FP32 to FP16, after an island step. Smaller, but the step itself stays FP32 and slow
   at the prototype's size (160 x 160 at input 640).

**The tiny task fixtures have no FP16 form either** (their convolutions read 2 or 4 channels, and an FP16 step
needs whole rows of 8). The lane's device tests widen each architecture with synthetic weights instead. Segment
is left out of them for the reason above.

**At the merge of `fam-task-fp16`:** a `[[test]]` entry `device_tasks_fp16_gpu` (required feature `kernels`)
in `engine/crates/yolors/Cargo.toml`. A new key `fp16_checks` in the `native` profile of
`scripts/bench/parity_gates.json` with the bars the lane proposes (taken from the precision profile: no
unmatched confident row, scores within 0.02 (segment and oriented boxes: for 0.98 of the matched rows and none past
0.10, because PyTorch's own FP16 moves 0.8 % and 0.5 % of its rows further than 0.02), box overlap at least 0.95, at
least 0.98 of images fully matched.
Classify: the same top class on at least 0.99 of images, probabilities within 0.02). Until the key exists every
FP16 judge exits with "no bar", by design. **A risk for the oriented-box row:** the public oriented-box
checkpoint is trained on aerial photos, and the pinned comparison photos are ground scenes, so the judge may
find nothing to compare. The row then needs a public aerial set.

**A limit of the trace split, for M1.** `fam-trace` is merged (`scripts/bench/engine_speed/trace_split.py`,
table and column names taken from NVIDIA's Analysis Guide, export schema 3.31.4, none guessed). It splits a call
only where our own executor replays a CUDA graph. A TensorRT model launches no graph of ours, so its kernels
appear as a count and a time under "outside graphs", with no gap and no host share. The full plan runs mostly
on TensorRT. So M1 as written answers the question for our kernels and for the pose model, and only part of it
for the text detector on TensorRT. What M1 still needs for a TensorRT model: the kernels on the runner's stream
between the enqueue call and the wait that ends it, taken as one call. That is a small addition to the same
tool, written after the first real export shows which records a TensorRT enqueue leaves. The tool has read no
real export yet: its first run checks the last line of its output ("replays without a wait") before any number
is believed. `fam-roles` (export half) is merged on this branch too.

**Three checks stage B gains from the sibling engine's lessons of 25 Dec** (file 11, last section). First,
before any speed row of wave 1 is believed: the capture tests with real model families loading and unloading
beside a capture, run several times, with answer digests compared. Second: each model's prepared input compared
bit for bit between the host reference and the card. Third: each model's real memory on an empty card against
the admission table.

**A step before E2 and E3: the task models.** Stage B converts one classify, one segment and one oriented-box
model of the YOLO26 family into a folder of this branch's own (under the ignored local artifacts folder), with
the converter the repository has. The release's model cache is not touched: nothing in it is changed or
deleted. `OP_CLS_TEST_MODEL_DIR` and the real-weight rows of `fam-task-fp16` read from that folder. This needs
the three checkpoints downloaded once from the publisher.


## J. After the owner's answers of 25 Dec: the cards that follow

> Second version, after the independent review [`34_plan_review_2.md`](34_plan_review_2.md) (problems D1 to D20,
> answered one by one in section K).

**The answers.** (1) Yes to the whole YOLO26 family in the image engine: detect, pose, segment, oriented boxes,
classify. (2) Yes to FP16 wherever a model is **measured** to stay inside its accuracy tolerance, the text models
included. The bar is a measured tolerance against the FP32 form, not bit equality. What did not change: the 0.8.0
scope is frozen, so all of this is built on this side branch and its entry into a release is a later call of
his. No paired figure of TensorRT against our kernels enters a tracked file.

**How to read this section.** It supersedes the table of group 5 and the row `fam-route-*` of the first order in
section D. Names were read in the code at `cb19311d9e`. Nothing here was compiled or run. Short paths as in the
header, plus `OC/` = `engine/crates/op_engine_client/`.

**Rules every card here follows.**

- Contracts: `make contracts` output is committed with the change (`contracts/json/frame_engine_v1.json`,
  `frame_engine_plan_cases.json`, `frame_engine_plan_build_cases.json`, and the API contract when the list of
  stages or `ItemDoc` changes). Hooks `api-contracts-drift` and `frame-engine-plan-build-cases-drift` hold it.
- Migrations: one Alembic head at every merge (`tests/db/_schema_head.py`, `tests/db/test_migrations.py`), expand
  only, released revisions untouched. The head today is `0111_person_successor`. A number is taken at merge.
- SQL only in `src/db/repos/`. Handlers stay thin.
- Class identity is the name. The engine answers the head's class number. The Python caller joins the name from
  that model's own list before anything is stored.
- A machine result never overwrites a person's decision (`src/domain/fold_locks.py`).
- **One route is one landing.** The contract lists (`BUILT`, `Branch::ALL`, `BUILT_BRANCHES`, `BRANCHES` of
  `src/domain/processing_plan.py`) are held equal by host tests on both sides
  (`every_branch_the_contract_builds_is_built_here`, `the_branches_and_their_outputs_are_the_contracts`,
  `tests/test_frame_engine_wire.py`). So a route's contract, engine, client, caller and migration are commits of
  one lane and reach `int/engine-speed` in one merge. No part merges alone.
- **A new stage needs its data migration.** A stored processing choice must hold every stage key, or it is
  refused as `stored_malformed` (`stored_on` in `src/domain/stage_choice.py`). Revision
  `0078_pose_and_prompt_stages` is the pattern (`src/db/migrations/schema_0078/changes.py`): it adds the key,
  off, to every stored `processing` document that is an object, and moves the row's revision number.

### J1. Half precision for the mask branch without a new kernel (`fam-seg-fp16`)

- **Goal.** A segment model runs at FP16 on our kernels. Today the lowering answers `Fp16Error::Interleaved`
  (section I).
- **The choice.** Way 1 of section I, with **no new kernel, no weight rearrangement and no change to the bias**.
  Way 2 (a cast back to FP16 after an island step) is not taken: the step would stay FP32 at the prototype's size.
- **Why it works.** The transposed convolution writes output pixel `(2y + a, 2x + b)` from input pixel `(y, x)`
  alone (`K/yolo/convt.rs`). Its weights are `[a * 2 + b][oc][wc]` (`ConvT2` in `GN/net/segpose.rs`). The
  tensor-core convolution's launch carries the pixel and image strides of both views and a group count with
  group strides (`Geometry`, `ConvArgs` in `GN/kernels/convmma.rs`, `Layout {pix, img}` in `GN/shape.rs`). **Two
  launches, one per `a`, each with two groups over `b`:**
  - `batch` = images times `H`, `h` = 1, `w` = `W`, `k` = 1, `c_out` = `C`. An input row is treated as an image,
    which is legal because a dense buffer's image stride is its rows times its pixel stride.
  - source layout: `pix` = the source buffer's channels, `img` = `W` times that. `src_z` = 0.
  - destination layout: `pix` = `2C`, `img` = `4 * W * C`. `dst_z` = `C`. Launch `a` starts at output offset
    `a * 2 * W * C`.
  - weights: `w_stride` = `wc`, `w_z` = `C * wc`. Launch `a` starts at weight offset `a * 2C * wc`. That is the
    order the checkpoint weights are laid in already.
  - The kernel reads the bias by channel alone, so both groups and both launches share the `C` values. The
    review checked the index rule on a hand case and found it equal to the FP32 kernel's.
  The first version of this card used one launch with `2C` output channels and a bias declared twice. Four places
  want exactly `C` bias values (`check_weight` in `GN/net/program.rs`, the FP32 launcher's length check in
  `GN/kernels/yolo/task.rs`, `relayout` in `Y/weights/layout.rs`, `expected_tensors`), and loosening them would
  weaken a check that protects every model.
- **Kind.** Engine work. **Base.** After `fam-tiles` **and** `fam-task-fp16` are merged (it shares
  `NC/lower16.rs` and `GN/net/tune.rs` with the first and the device test file with the second). Before
  `fam-segment` is timed. **Size.** M. **Blind.** Risky.
- **Files.** `GN/net/fp16.rs` (`is_fp16`, `operands`, `assign_weights`, the dense check), `GN/net/host/fp16.rs`
  (`is_fp16_step`, the second step list), `GN/net/host.rs` (the FP16 arm at lines 320 to 331), `NC/lower16.rs`,
  `NC/lower.rs` (the `Op` enum), `NC/run.rs` (the dispatch), `NC/run16.rs`, `NC/op_info.rs` (both tables:
  `needs_convmma` and the entry list), `GN/net/tune.rs` (`TileChoice::conv` takes a whole `Conv`: the lane builds
  one for the step or adds a method), tests `numerics_segpose.rs`, `tests/gpu/segpose.rs` and
  `tests/gpu/convmma.rs` of `gpu_nn`, and `engine/crates/yolors/tests/device_tasks_fp16_gpu.rs`. Not touched:
  `Y/arch/graph.rs`, the loader, the FP32 path.
- **Change.**
  1. `Step::ConvT2` joins both step lists. Its weight joins the FP16 weights in `assign_weights`. Its bias
     stays FP32.
  2. `wc` and `C` must be multiples of 8. The destination must be a whole buffer of exactly `C` channels and the
     source dense. Anything else is a typed `Fp16Error` that names the step. `proto.rs` gives both today.
  3. `NC/lower16.rs` lowers the step to a new op with the geometry above and a tile from the tile choice.
     `NC/run16.rs` launches it twice through the `ConvMma` launcher. No activation, no residual, no slope.
  4. **A silent trap, closed here.** The FP16 arm of the host runner ends in `_ => {}`. A step in the FP16 list
     with no arm is skipped without an error. The lane replaces that arm with an error that names the step, and
     adds the arm for this step.
  5. The host emulation is not a new dot product. `conv_into` in `GN/reference/convmma.rs` already takes groups
     and strides. It is called with the same two geometries as the device.
- **Bit rule.** Bit-exact against the host on integer data. On real data inside the derived bound of
  `gpu_nn/tests/common/fp16_bound.rs`, because the order of the additions inside the card's matrix unit is not
  documented (the reference says so). One image alone equals the same image in a batch, bit for bit. Against
  the FP32 form: the `fp16_checks` bars of the `native` profile (section I).
- **Tests.** Host, red first: a program with the mask branch lowers at FP16 (today `Interleaved`). A destination
  that is a channel range of a wider buffer is refused with the step named. A step in the FP16 list without a
  host arm is an error, not a skip. Device: **a direct test in `tests/gpu/convmma.rs` with `groups` = 2 and
  `src_z` = 0 on integer data**, because no test has ever launched this kernel with two groups and a
  whole-model test can fail for many reasons. Then the widened segment architecture of
  `device_tasks_fp16_gpu.rs` at batch 1 and 4.
- **Proof in stage B.** E13. **Answers.** New at FP16. FP32 unchanged.
- **Found while building it (25 Dec).**
  - There is no fall back to FP32. A shape that cannot run at FP16 is refused and the load fails
    (`with_precision`, `engine/crates/yolors/src/exec/device.rs`), for this and every family.
  - The two mask figures of an FP16 run against FP32, `fp16.mask_iou_min` and
    `fp16.mask_pixels_differing_max`, have no bar yet. The judge prints them as having no bar, and the bar is set
    from the first measured rows in stage B.
- **Not determined.** Whether the kernel's group path works on the card for this shape. If the direct test
  fails, the fallback is four launches of one group each, with the same bytes.

### J2. FP16 for the two text networks, switched on by measured rows (`fam-text-fp16`)

- **Goal.** The text detector and the text recogniser run at FP16 under `auto` on an executor and a card class
  **after** a measured accuracy row set for exactly that case is committed. **Merging this card changes no
  answer.**
- **What the repository has.** `RowsNet::auto_fp32_reason` (`FE/models/rows_precision.rs`) keeps both networks
  FP32 under `auto` on both executors, because of two agreement bars in `engine/kernels/precision_bars.toml`
  (map overlap 0.95, identical readings 0.99) that the FP16 forms miss. The `[auto]` table says `ocr_det =
  "fp32"` and `ocr_rec = "fp32"`, held to the code by `auto_follows_the_auto_table_of_the_precision_bars`.
  Accuracy evidence is `contracts/json/precision_accuracy.json` (bar 0.99 of the FP32 score), read by
  `FE/models/accuracy.rs`. **It already holds eight passing rows** for the two networks on both executors, FP16,
  class `sm86`, measured with a test harness on one card. So a rule that only read that file would switch both
  networks the moment it merged. This card does not do that.
- **The switch and the condition are two things.**
  - *The switch* is the `[auto]` table, per executor: `ocr_det = { tensorrt = "fp32", rust = "fp32" }`, the same
    for `ocr_rec`. The lane merges with all four values `fp32`. A value becomes `evidence` only in the stage B
    commit that adds the rows for it: E14 for `tensorrt`, M9 (E10) for `rust`.
  - *The condition*, checked at load when the value is `evidence`: the evidence holds, for this network, **these
    weights** (the row's SHA-256), this executor, FP16 and this card class, at least one full row set, and
    **every** row for that case passes. A full row set is every metric of the network on both sets with true
    text, plus the agreement rows below. No row set: FP32, and the reason says "no accuracy row for this card
    class". Another recogniser's weights never borrow the shipped one's row.
- **Which rows are the evidence.** Executor `tensorrt`, card class `sm86`, data sets COCO-Text 400 and TextOCR
  400 (true text), COCO 200 and the large set (agreement), measured by the method of review file 10 through the
  product's path, **rerun in stage B on each card model we serve** (RTX A6000 and RTX 3080 Ti, both `sm86`).
  Each row names its card model and its data set. The rows of file 10 itself are one such run on the A6000. They
  are entered only together with the rerun. For `rust`: the same sets and method with
  `OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=rust` (M9). The eight harness rows stay in the file as what they are,
  and their source field says so. They are not a full row set under the new key, so they switch nothing.
- **The bars, as numbers.**

  | What | Bar | Measured in file 10 (TensorRT, A6000) | Role |
  |---|---|---|---|
  | Accuracy kept against FP32, each of four scores, COCO-Text 400 | at least 0.99 | 99.85 % to 100.00 % | decides |
  | The same, TextOCR 400 | at least 0.99 | 99.85 % to 99.99 % | decides |
  | FP32 lines also found at FP16, pooled over the four sets | at least 0.99 | about 99.7 % | stops the switch |
  | The same, on each set alone | at least 0.985 | lowest 99.09 % (large photos) | stops the switch |
  | Matched lines with identical text, large photos, lines both arms score 0.5 or more | at least 0.95 | 96.96 % | stops the switch |
  | Matched lines with identical text, large photos, all lines | at least 0.90 | 93.68 % | stops the switch |
  | False lines on photos where FP32 finds none | at most 1 per 100 photos | 1 in 175 | stops the switch |
  | FP16 overflow counter over the run | 0 | 0 | stops the switch |

  **What the owner should know in one sentence:** on the two public sets with true text, FP16 keeps more than
  99.8 % of the accuracy, and on large photos there is no true text to measure against, so accuracy there is
  **not known**: only agreement is, and about 1 matched line in 16 reads differently (1 in 33 among sure lines),
  with the differences found even when read by eye. That is what "most accuracy is maintained" covers here. The
  floors for large photos sit a little under the measured values, so they catch a regression. They do not claim
  accuracy. A labelled set of large photos full of text would turn them into an accuracy bar.
- **Kind.** Engine work and evidence. **Size.** M, in two parts. **Blind.** Safe.
- **Part A, the evidence file (can be written now, own worktree, no file of an open lane).**
  - `Evidence::parse` refuses two rows with the same weights, executor, precision, card class and metric
    (`FE/models/accuracy.rs`, "is listed twice"). A second card of the same class or a second data set collides.
    The key gains the data set name and the card model. The schema number rises in `accuracy.rs` and in
    `scripts/codegen/precision_accuracy_contract.py`. The gauges `op_frame_engine_model_accuracy_*` gain the two
    labels, and `src/services/models/precision_accuracy.py` reads them.
  - A row gains the agreement fields (lines found, identical text for sure lines and all lines, false lines per
    100 photos, overflow count), and the contract script checks them against the floors above. So the guard
    rails are enforced by a hook, not only by a tool.
  - The runner, the compare script and the TextOCR reader of file 10 move from the ignored reports folder into
    `scripts/bench/`, beside `ocr_precision_accuracy.py` and `_ocr_precision_metrics.py`, with a README line.
    Without them E14 cannot be repeated.
  - Files: `FE/models/accuracy.rs`, `FE/models/accuracy/tests.rs`, `scripts/codegen/precision_accuracy_contract.py`,
    `contracts/json/precision_accuracy.json`, `src/services/models/precision_accuracy.py` and its tests,
    `scripts/bench/` (the three tools), the page `guides/model-accuracy.mdx`.
  - Tests, red first: two rows that differ only in data set parse. Two that are equal in the whole key are
    refused. A row whose agreement field is under its floor fails the contract check.
- **Part B, the rule (after `fam-tiles` and `fam-classify` are merged: it shares `executor/sessions.rs`,
  `trt/needed.rs`, `CHANGELOG.md` with the second and `env_catalog.toml`, `operations/frame-engine.mdx` with the
  first).**
  - `auto_fp32_reason` takes the executor, the card class, the weights' SHA-256 **and the evidence as an
    argument**. Only then can a test hand it a broken evidence file. Its callers: `FE/models/executor/sessions.rs`
    (about line 288), `FE/models/trt/embed.rs` (about line 60), `FE/models/trt/needed.rs`.
  - The `[auto]` table's type in `engine/crates/gpu_parity/src/bars.rs` changes to the per-executor form.
  - `judge_fp16_gate` in `scripts/native_parity/real_compare.py` fails for any value that is not `fp32` when the
    agreement bar is missed. It learns the value `evidence`: the miss is reported, and the judge fails only when
    the evidence rows are missing or fail.
  - `precisions` in `needed.rs` asks for a text network's FP16 engine under `auto` **only when the `tensorrt`
    value of that network is `evidence`** (section D: "once its switch is set"); a named `fp16` asks for it
    always. With the value `fp32` an FP16 text engine is never served, so building it would cost every install
    about an hour and make `engines check` report missing engines on every existing install at merge
    (coordinator's decision, part B compile pass). It does not know the card. Test: at the merged table no FP16
    text engine is asked for, and flipping one value asks for exactly that one.
  - Files besides those: `FE/models/rows_precision.rs` and its tests, `FE/models/trt/needed/tests.rs`,
    `FE/models/executor/sessions/tests/rows_precision.rs`, `engine/kernels/precision_bars.toml`, the device tests
    `trt_rows_fp16_device.rs` and `rust_rows_fp16_device.rs`, `src/config/env_catalog.toml` (the docs line of
    `OP_FRAME_ENGINE_OCR_PRECISION`), the pages `operations/frame-engine.mdx` and
    `developer-guide/image-engine.mdx`, `CHANGELOG.md`.
  - Tests, host, red first: with the table value `evidence` and an evidence argument that lacks the
    recogniser's rows, `auto` answers FP32 with the reason. The same with one ratio of 0.989. The same with full
    rows for other weights. With full passing rows it answers FP16. With the table value `fp32` it answers FP32
    whatever the evidence says. Every network the committed table marks `evidence` has a full passing row set
    in the committed file. And one for installs: FP16 allowed and only an FP32 engine present, FP32 serves.
- **Installs that hold FP32 text engines.** Read in `find_rows_engine` (`FE/models/executor/sessions.rs`, lines
  278 to 307): under `auto`, when FP16 is wanted and no FP16 engine is current, the FP32 engine serves and a
  warning is logged. With neither engine our own executor serves. Only a setting that pins TensorRT refuses. So
  an install never loses its text reader under `auto`. This depends on the FP32 engine staying on disk, which
  `auto` secures by asking for it whatever the switch says (`prune` in `export/trt/build_engines.py` removes
  engines nobody asks for). The engines step of the first upgrade after a switch is set then builds that
  network's FP16 engine. The notes give "about an hour for the full set on
  first upgrade" (`docs/releases/v0.8.0.md`). The time and the disk size of the two text engines alone are read
  from the build log in E14 and go into the upgrade notes draft. An operator who wants FP32 sets
  `OP_FRAME_ENGINE_OCR_PRECISION=fp32`.
- **Cache.** No export file changes and the precision is not in the prepared-graph key. This card is outside
  the cold batch of section D.
- **Answers.** None change at merge. After E14, and after M9, text answers change inside the bars above for
  that executor. Stored text of photos ingested before is not recomputed.

### J3. Frees of pinned host memory behind the capture gate (`fam-pinned-free-gate`). Conditional, nothing coded yet

- **The trigger, corrected.** The card test `a_pinned_block_freed_while_another_thread_captures_does_not_break_it`
  (`engine/crates/gpu_nn/tests/gpu/trunk_captures.rs`) frees a block of the CUDA library's own pinned type
  (`alloc_pinned_with_flags`). The two frees the first version of this card gated are a different kind: raw
  frees in `gpu_frame`. So the test could not show what that change did. The product has three kinds of pinned
  free outside the gate:
  1. the library's pinned slices dropped by product code: the staging blocks (`CudaPinned`,
     `engine/crates/gpu_runtime/src/cuda.rs`, lines 103 to 114, freed when a model unloads) and the tracker's
     blocks (`engine/crates/gpu_track/src/dcf/device.rs`, lines 207 to 291). This is the kind the test frees.
  2. `PinnedBuf` in `engine/crates/gpu_frame/src/cuda.rs` (line 688), a raw free.
  3. nvJPEG's `pinned_free` in `engine/crates/gpu_frame/src/nvjpeg/alloc.rs` (line 189), a raw free.
  The read-back pool never frees.
- **Before anything is coded (E0a):** the test gets a second case that drops a `PinnedBuf` beside a capture.
  Both cases run several times with real model families loading and unloading, and answer digests are compared.
  That second case is the only code written now, and only as part of E0a.
- **Runs only if** either case fails. Then the card gates **all three kinds**. If both pass, the card is dropped
  and the reason is written into file 11's last section.
- **Kind.** Engine work. **Size.** S to M. **Blind.** Safe. **Base.** After `fam-waits` is merged if the staging
  file is touched.
- **Change.** `Drop for CudaPinned` and the tracker's holders release their buffer inside
  `gpu_ctx_gate::context_wide`. The gate can be nested, so a drop inside a gated region is safe. One function on
  the context type in `gpu_frame/src/cuda.rs` frees raw pinned memory inside the gate, and `PinnedBuf` and
  `pinned_free` both call it. `RAW_CALLS` in `engine/crates/gpu_ctx_gate/tests/call_sites.rs` gains
  `result::free_host(`. A text check cannot see a drop, so the reason text of the list names the drop types it
  cannot see and where they are gated.
- **Tests.** The source test fails with the new entry and `alloc.rs` unchanged. The two card cases are the proof.
- **Cost.** A free waits while another thread captures, and since wave 1 a capture also happens while serving.
  A free that holds the gate waits for all streams, so it also delays a capture that wants to start.
  `pinned_free` already waits for the same gate one line earlier. How long a capture holds the gate was not
  measured here: E15 reads the decode workers' and the runners' blocked time with and without the change.
- **Answers.** None change.

### J4. The event line `fam-waits` left out (`fam-waits-events`). Dropped for the photo path, conditional for video

Unchanged: the review found it right as written.

- **What was found.** The safe wrapper cannot make an event with both "no timing" and "blocking wait"
  (hand-back of `fam-waits`, cudarc 0.19.10). The only waits on this event type outside tests are the two in
  `FE/video/card.rs` (`ConvertDone::wait`, `Fence::wait_host`). No photo path waits on such an event.
- **Decision.** M2 compares `block` and `spin` on photo rows. This line cannot move them, so it is not built.
- **The card, only if** E17 (a thread-time split of a video run under `OP_FRAME_ENGINE_WAIT=block`) shows the
  video card threads running inside these two waits. Size S, safe, after `fam-waits` is merged (shared
  `wait_mode_device.rs`). Files: `engine/crates/gpu_frame/src/cuda/event.rs`, `cuda/wait_mode.rs`,
  `engine/crates/frame_engine/tests/wait_mode_device.rs`. Change: in `block` mode `Event::record_raw` makes its
  event with the blocking flag alone, through the safe wrapper. Such an event records timing. The default mode
  is unchanged. Test, device: in `block` mode a fence wait returns after its held-back writer.

### J5. Classify on detected boxes (`fam-route-classify`). Product

- **Goal.** A classifier names each detected object at ingest, and the name shows on the crop.
- **The rule a user would read:** *the classifier's name becomes an object's class only when it is one of your
  project's classes. Otherwise it is shown beside the object as the classifier's suggestion, and the class the
  detector or a person gave stays.*
- **Kind.** Product, on this branch. **Size.** L. **Lane.** `lane/fam-routes`, one merge (see "one route is one
  landing"). **Depends on.** `fam-classify`, `fam-obb` (same engine files), `fam-task-fp16`, and `fam-tiles` for
  the one settings line.
- **Design.**
  - Branch `classify_crops`, a round 2 branch beside `embed_crops`, on the same crop list, needing `detect` or
    `pose` or given boxes.
  - Plan field `crop_classify`: `{model, size, batch, crop_recipe, top_k}` (`top_k` 1 to 5, the product sends 1).
  - A third crop recipe, `center_crop_antialias`: torchvision's placement of `Resize` then `CenterCrop`
    (`classifier_square_geometry`, `FE/geometry.rs`) with `Filter::Antialias` (`FE/kernels.rs`), because the parity
    target is Ultralytics `classify_transforms`. It is not the cut of `BoxCut::CenterCrop`, which rounds the longer
    side and the offset another way. The prepared input is checked bit for bit (E0b), not assumed.
  - Answer fields: `crop_class_ids` INT32 `[-1, -1]`, `crop_class_scores` FP32 `[-1, -1]`, `crop_classified`
    BOOL `[-1]`.
  - **Storage and the class rule.** A detected object is an item, and an item has class opinions
    (`class_opinions`, key `(item_key, source)`). The source `classifier` exists, the database check allows it,
    and nothing writes it at ingest today. In `DEFAULT_PRECEDENCE` (`src/domain/results.py`) it stands **above**
    `adopted_detector`, and `machine_class` in `src/domain/fold_class.py` returns "no class" for an opinion whose
    name the registry does not know, without going on. So the writer must never store an unknown name as the
    class:
    - The caller resolves the model's name through the registry index ingest uses for a detector's name
      (`registry_name_index` in `src/services/curation/ingest_policy.py`).
    - Name known: the opinion has the registry's `class_name`, its `class_id_hint`, outcome `model`.
    - Name not known: `class_name` is NULL, `raw_class` holds the model's name, outcome `model`. The fold skips
      such a row, so the next source decides. **The fold is not changed.**
    - `raw_class` and `confidence` are filled in both cases.
  - **Read and screen.** `ItemDoc` (`src/routers/curation/_item_models.py`) gains `classifier_class_name` and
    `classifier_confidence`, read from the classifier opinion's `raw_class` and `confidence`. The crop panel
    gains one line that shows them. So the suggestion is visible even when it is not a project class.
  - **Review lists.** `classifier_class_sources()` in `src/domain/ingest_class_sources.py` lists only the ingest
    profile's detectors. It adds `<OP_CLASSIFY_MODEL>_model`. Five consumers use that list (bulk accept, the item
    filter, the low-confidence review tab, the auto-label selection, the dataset figures). What follows, stated:
    an object whose class came from the classifier leaves the pool for clustering, as with a detector that
    assigns classes.
  - **A second run.** `_opinion_guard` in `src/db/repos/results.py` keeps an old opinion with a class when the
    new one has none. So a re-run deletes the stage's own rows first.
  - **Photos stored before.** The route has a reprocess scope, as pose has (`reprocess_pose.py`): the owner's
    photos are already ingested. The ledger kind is `classifier`, which `LEDGER_KINDS` in
    `projects/combine/item_copy.py` already copies.
  - Open-vocabulary items take the other arm of `found_objects` and are **not** classified in this card.
  - Model: `yolo26s-cls.pt` as `yolo26_small_cls`, input 224, opt-in group `classify`. Its classes are the 1,000
    public ImageNet names, so on most projects it only makes suggestions. The value for the owner comes with a
    classifier trained on his labels, which needs upload and training of classify models. Not in this card.
  - The stage `classify` is in no preset. Revision `0113` adds its key, off, to every stored choice.
- **Part 1, the contract (Python. Written now on `lane/fam-routes`. Committed there, not merged).**
  Files: `src/domain/frame_engine_detectors.py` (a `CropClassifySpec` and its parser, because
  `frame_engine_wire.py` has 863 lines), `src/domain/frame_engine_wire.py` (`_TOP_FIELDS`, `EnginePlan`,
  `to_json`, `parse_plan`, `_check_dependencies`, `_check_settings`), `src/domain/processing_plan.py` (`Branch`,
  `REQUIRES_ANY`, `ALLOWED`: `ENGINE_BRANCHES` comes from here), `src/domain/frame_engine_outputs.py`,
  `scripts/codegen/frame_engine_contract.py` (`SHAPES`, `STAGES`, `STAGE_BRANCH`, the crop recipes),
  `scripts/codegen/frame_engine_plan_cases.py`, `scripts/codegen/frame_engine_plan_build_cases.py`, the three
  generated JSON files, `tests/test_frame_engine_contract.py`, `tests/test_frame_engine_wire.py`,
  `tests/library/test_library_engine_plan.py`.
  Tests, red first: a plan with `crop_classify` and no rects is refused. An unknown recipe is refused. The
  expected outputs of the branch are the three names.
- **Part 3, the caller, storage and screen (Python and Svelte. Written on the lane after part 1, offline tests
  now. The settings line waits for `fam-tiles`. The migration test needs the database, the proof the stack).**
  Files: `src/config/settings.py` and `src/config/env_catalog.toml` (`OP_CLASSIFY_MODEL`),
  `src/domain/processing_choice.py`, `src/domain/processing_words.py`, `src/domain/staged_analysis.py`,
  `src/domain/ingest_class_sources.py`, `src/schemas/curation/processing.py`,
  `src/services/curation/processing_backfill.py`, `src/services/engine_inference.py` (`engine_plan`,
  `plan_models`, a `classify_spec` beside `pose_spec`), a new `src/services/curation/ingest_classify_items.py`
  (the one reader of the three outputs), `src/services/curation/ingest_objects.py` (`found_objects` at line 283
  hands `class_opinions` rows to `attach` with the items: the classifier row is added there. All rows of one
  table in one call need the same columns, so the row carries `raw_class` and `op_id: None`, and the two
  existing builders gain `raw_class: None`), `ingest_gpu_decode.py`, `ingest_stage.py`, `ingest_index.py` and
  `ingest_group_rows.py` (the ledger), `ingest_service_factory.py` and a model check beside `pose_model.py`, a
  reprocess module beside `reprocess_pose.py`, `src/routers/curation/_item_models.py`,
  `src/services/curation/wire_record.py`, the new revision (`0113_classify_stage`) under
  `src/db/migrations/versions/`, `tests/db/_schema_head.py`, `make contracts` for the API contract,
  `models/yolo26_small_cls/config.pbtxt` and `labels.txt`, `scripts/lib/model_groups.sh`,
  `src/domain/model_sets.py`, `src/domain/display_names.py`, `scripts/bench/model_vram_table.py`,
  `src/services/training/builtin_engines.py`. Frontend: `frontend/src/lib/types.ts`, `lib/api_cropMap.ts`, the
  crop panel under `lib/components/cropMeta/`, `processing/skipStages.ts`,
  `processing/processingController.svelte.ts`, the served fixture and the `itemFilter` entry where pose has one.
  **Not in this lane's commits:** the `SourceFile` and `Recipe` in `export/model_sources.py`. They go into the
  one cold batch of section D. If a test ties a model folder to a recipe, the model folder goes with them, and
  the lane says so.
  Tests, red first, offline: an object with a detector's class keeps it when the classifier's name is unknown.
  With a known name the object takes the classifier's class. The crop record carries the classifier's name and
  confidence in both cases. An item with a person's class keeps it. A crop with `crop_classified` false gives no
  opinion. A second run with an unknown name removes the first run's known name. One of the five consumers of
  `classifier_class_sources` sees the new source. Database tier: the migration upgrades every stored choice, the
  round trip holds, and a stored choice reads without `stored_malformed`. Frontend: `npm run check`.
- **Part 2, the engine and the Rust client (Rust, no compile. Written on the lane after `fam-classify` and
  `fam-obb` are merged and the lane is rebased).**
  Files: new `FE/branches/classify.rs` and `classify_tests.rs`, `FE/branches/mod.rs` (`BUILT`),
  `FE/branches/embed.rs` (the recipe match, `crop_plan` taking the filter), `FE/wire/plan.rs` (`EnginePlan`,
  `TOP_FIELDS`, `check_dependencies`, the fault names) with the parser in a new `FE/wire/plan/classify.rs`,
  `FE/wire/contract.rs`, `FE/photo/mod.rs` (`Runs`, `Runs::written`, `mark_built`), `FE/photo/rounds.rs`
  (`round2`), `FE/photo/clock.rs`, `FE/photo/photo_pixels.rs`, `FE/photo/fake.rs`, new
  `FE/photo/tests_classify.rs`, `FE/photo/tests.rs`, `FE/stub.rs`, `FE/stub_detectors.rs`, `FE/stub_tests.rs`,
  `engine/crates/frame_engine/tests/plan_cases.rs`, `tests/repository_configs.rs`. Client: `OC/src/plan/mod.rs`
  (`Branch`, `Branch::ALL`, `EnginePlan`), `OC/src/plan/spec.rs` (`CropRecipe`, a `CropClassifySpec`),
  `OC/src/plan/build.rs`, `OC/src/answer/outputs.rs`, `OC/src/answer/mod.rs`,
  `OC/tests/engine/{plans,answers,stub_engine,contract_answer}.rs`.
  **The answer goldens are frozen.** `OC/tests/goldens/answers.json` was made by a script that was deleted with
  the Python engine (`f57ec37315`). It is not edited. The new branch gets its cases in
  `OC/tests/engine/answers.rs` with values written in the test, and the stale header of that file is corrected.
  Tests, host, red first: top `k` of a known probability row, ties to the lower class number. A crop not sent is
  `false` with a zero row. The stub answers the three outputs. The plan cases parse.
- **Proof with the stack running (E16).** A COCO sample with the stage on, in a project with the class `car`:
  detected cars keep `car`, the crop page shows the classifier's suggestion. A class set by hand stays.
  Reprocess of photos ingested before gives the same. Cost rows at 8 and 32 in flight.
- **Answers.** New fields only. FP16 bar: the proposed `fp16_checks` of section I.
- **Not determined.** The checkpoint's SHA-256 and size. The exact crop panel component.

### J6. Instance segmentation as a plan branch (`fam-route-segment`). Product

- **Goal.** A segment model's objects reach the library with their outlines, and the crop page draws them.
- **Kind.** Product. **Size.** L. **Lane.** A fresh route lane, one merge, **started only when the mask kernel is
  built** (E1) and `fam-segment` is merged. All three parts are written then, the contract included. Third in
  order, after J5 and J7.
- **Design.**
  - Branch `segment`, a round 1 branch like `pose`. Plan field `segment`: `{model, input_size, letterbox_fill,
    suppression}`.
  - The engine answers polygons, not bit grids: `seg_boxes` FP32 `[-1, 4]`, `seg_scores` FP32 `[-1]`,
    `seg_classes` INT32 `[-1]`, `seg_polygons` FP32 `[-1, 512]` (x, y pairs normalized to the displayed photo,
    zero padded: the 256 points of the function fit), `seg_polygon_points` INT32 `[-1]`.
  - **Card `msk-crate` of [plan 39](39_ai_masks_plan.md) creates the crate `mask_outline` and moves the function.** If
    it is merged, this card only adds the crate to the row of `frame_engine` and skips the move below.
  - The polygon function `mask_polygon` (`engine/crates/op_segment/src/polygon.rs`) moves unchanged into a new
    leaf crate, here called `mask_outline`. `check_layering.py --crates` gets one row for it (no dependencies)
    and its name in the rows of `op_segment` and `frame_engine`. `imageproc` is a new library for the engine:
    `cargo deny` runs and the lock file changes. The function itself is not changed, because the segmenter's
    golden files hold its values.
  - **The half-cell shift.** The function divides grid coordinates by the grid's size, so a full grid gives a
    far corner of 0.99375, and every outline would be up to one cell short on the right and bottom. The branch
    treats grid points as cell centres and widens the outline by half a cell before it maps it through the
    row's unclamped box, the letterbox undo and the unit clamp (`geometry::undo_letterbox`, `unit`).
  - Storage exists: `detections.mask_polygon`. The only migration is the stage key, revision `0115`.
  - **Read by presence, not by analyser.** `wire_record.py:387` takes the polygon from the detection that has a
    prompt. One line below, pose takes the first detection that has key points. The polygon uses the same rule,
    with the prompt's outline winning when an item has two. In `detection_row` (`ingest_objects.py:206`) the
    condition on the source is dropped: only a source that sets `mask_polygon` in `extra_fields` has one. No
    code learns "the segment analyser".
  - Screen exists (`CropSourceContext.svelte`).
  - Segment objects become items through the pose path and follow the rules the detector's items follow in the
    project, with no rule of their own, as the items of every box-model stage do: the ingest policy's `detect`
    filter, one item per box (the best score), and its `class_resolution`. Under `by_name` (the default) a model
    name that no project class has becomes a new class (`resolve_classes` creates it before
    `assign_classes_by_name`); under `proposal` it stays an unlabelled proposal with its name shown. One code path
    (`filter_detections`) decides this for every box-model stage.
  - With the detector on as well, an object is found twice: new objects are matched to claims only, not to each
    other. Known, not solved here.
  - Model: `yolo26s-seg.pt` as `yolo26_small_seg`, opt-in group `segment`. Its config declares a UINT8 output,
    so `tensor_answer` in `FE/stub.rs` and `every_tabled_model_round_trips_its_bytes_through_the_stub` learn
    that datatype here. The recipe goes into the cold batch.
- **Files.** Part 1 as J5 part 1 with a `SegmentSpec` and five outputs. Part 2: the new crate
  `engine/crates/mask_outline/`, `engine/Cargo.toml`, `engine/Cargo.lock`, `engine/crates/op_segment/`,
  `engine/crates/frame_engine/Cargo.toml`, `scripts/codegen/check_layering.py`, `ATTRIBUTION.md` if the check
  asks, new `FE/branches/segment.rs` and tests, `FE/branches/mod.rs`, `FE/wire/plan.rs`,
  `FE/wire/plan/detectors.rs`, `FE/photo/mod.rs` (`Runs`, `ROUND_1`), `FE/photo/rounds.rs` (`stage_round1`,
  `send_round1`, a `settle_segment`), `FE/photo/phases.rs`, `FE/photo/cut.rs`, `FE/photo/clock.rs`,
  `FE/photo/photo_pixels.rs`, `FE/photo/calls.rs`, the stub files and the client files of J5 with a `Segments`
  type. Part 3 as J5 part 3 with `OP_SEGMENT_MODEL`, a new `ingest_segment_items.py`, the two edits above, and
  the revision.
- **Tests, red first.** Host: a filled disc of radius 40 in the grid gives a polygon with at least 95 % of the
  disc's area (the review measured 95.3 % to 97.2 % for the method). A full grid's far corner lands on the box
  corner within one grid cell in photo coordinates. An empty grid gives a row with zero points that keeps its
  box. The moved crate's own tests pass unchanged. Offline Python: a canned answer gives items with the polygon
  stored flat and the class as a name. The item record returns the polygon for an item that has one, whatever
  made it. Database tier: the stage migration.
- **Proof with the stack running (E16).** The crop page draws the outline (viewed in a browser, desktop and
  narrow). E11 on the model answer. The polygon's overlap with its grid, mean and worst decile, reported.
- **Answers.** New fields only.

### J7. Oriented boxes as a plan branch (`fam-route-obb`). Product

- **Goal.** A rotated-box model's objects reach the library with their rotated outline.
- **Kind.** Product. **Size.** L. **Lane.** A fresh route lane after J5 has landed, one merge. Second in order.
  **Depends on.** `fam-obb`.
- **Design. This card owns the canonical form and the letterbox undo.**
  - Branch `obb`, a round 1 branch like `pose`. Plan field `obb`: `{model, input_size, letterbox_fill,
    suppression}`.
  - **The canonical form** (Ultralytics' documented label form, `https://docs.ultralytics.com/tasks/obb/`, which
    the review read again: `w` the longer side, angle in `[-pi/4, 3pi/4)`, predictions not put into it). If
    `w < h`, swap them and add a quarter turn. Bring the angle into `[-pi/4, 3pi/4)` with `rem_euclid` over `pi`,
    mapping a result equal to the upper end to the lower end. For `w == h` reduce further into `[-pi/4, pi/4)`.
  - **The letterbox undo.** Centre minus the pad, divided by the scale. Width and height divided by the scale.
    Angle unchanged. No clamp of the rotated box.
  - **The answer is corners:** `obb_corners` FP32 `[-1, 8]` (four x, y pairs normalized to the displayed photo,
    from the corner the canonical form puts first, in the order of Ultralytics' corner form), `obb_boxes` FP32
    `[-1, 4]` (the upright bounds, clamped), `obb_scores`, `obb_classes`. Four normalized corners are also the
    row format of Ultralytics' oriented-box label files. The lane reads the pinned Ultralytics version for the
    corner order and cites the function.
  - **A row whose clamped upright bounds have no area is dropped** (a box with its centre in the letterbox
    border). It could not be a crop.
  - Storage: revision `0114` adds the stage key to every stored choice **and** `detections.obb`, a nullable REAL
    array with a check that its length is 8. `detections` can be large, so the check is added `NOT VALID` and
    validated outside the transaction, as revision 0078 did. Row-level security needs nothing new.
  - **List pages.** `src/db/repos/item_records.py:498` skips `mask_polygon` and `keypoints` by name. `obb` joins
    that list, or every list page loads it.
  - Read and screen: `ItemDoc` gains `obb_corners`, null in list responses. The crop page draws it as a polygon
    shape, which exists.
  - Items take the pose path and follow the rules the detector's items follow in the project, with no rule of their
    own: the ingest policy's `detect` filter, one item per box (the best score), and its `class_resolution`. Under
    `by_name` (the default) a model name that no project class has becomes a new class (`resolve_classes` creates it
    before `assign_classes_by_name`); under `proposal` it stays an unlabelled proposal with its name shown. One code
    path (`filter_detections`) decides this for detect, pose and obb, so a project keeps the aerial names out with
    `exclude_classes` or `classes`. (Decided at the code review of this card: one consistent rule.)
  - The model's row in `src/domain/model_sets.py` comes with its export recipe: until then `stages_without` does not
    know that the stage needs a model.
  - Model: `yolo26s-obb.pt` as `yolo26_small_obb`, input 1024, opt-in group `obb`. Its classes are aerial photo
    classes: it proves the route. The recipe goes into the cold batch.
  - Not in this card: training or exporting rotated labels, and the importers that reduce a rotated row.
- **Files.** Part 1 as J5 part 1 with an `ObbSpec` and four outputs. Part 2: new `FE/branches/obb.rs` and tests
  (`canvas`, `canonical`, `corners`, `settle`, `outputs`), and the engine and client files of J6 part 2 without
  the crate move, with an `OrientedBoxes` type. Part 3 as J5 part 3 with `OP_OBB_MODEL`, a new
  `ingest_obb_items.py`, `src/db/models/items.py`, the revision and its schema package, `tests/db/_schema_head.py`,
  `ingest_objects.py`, `src/db/repos/item_records.py`, `wire_record.py`, `_item_models.py`,
  `frontend/src/lib/types.ts`, `lib/api_cropMap.ts`, `lib/components/cropMeta/CropSourceContext.svelte`.
- **Tests, red first.** Host: the canonical form of a row with `w < h`. An angle of exactly `3pi/4` maps to
  `-pi/4`. A square at `pi/3` maps into `[-pi/4, pi/4)`. A row and its half turn give the same corners in the
  same order **within a tolerance** (`pi` is not exact). The corners of an axis-aligned row equal its upright
  box. The undo from a letterboxed 1024 input lands on known photo coordinates with the angle unchanged. A box
  across the photo edge keeps corners outside 0 to 1 and a clamped `obb_boxes` row. A box with empty clamped
  bounds is dropped. Offline Python: a canned answer gives items whose stored `obb` has 8 values and whose class
  is a name. A list read does not select `obb`. Database tier: the migration, the round trip, a 7-value array
  refused. Frontend: `npm run check`, and an item with `obb_corners` yields one polygon shape.
- **Proof with the stack running (E16).** A public aerial sample with the stage on: the crop page draws the
  rotated outline. The model answer inside the `native` bars on that sample.
- **Answers.** New fields only.

## K. Review of section J: what was applied

The review is [`34_plan_review_2.md`](34_plan_review_2.md). Its evidence was checked where one look did it: the
head in `tests/db/_schema_head.py`, `DEFAULT_PRECEDENCE`, `_recipe_digest` in `export/onnx_cache.py`,
`stored_malformed` in `stage_choice.py`, the exact length check in `GN/net/program.rs`, "is listed twice" in
`accuracy.rs`, the block type the capture test frees, `Drop for CudaPinned`, `conv_into`, and the merge of
`fam-ptx-lint` in git. All held.

| # | Outcome | Where |
|---|---|---|
| D1 | applied | J5: the writer rule (known name is the class, unknown name goes to `raw_class` with a NULL class, the fold unchanged), the two wire fields, one line in the crop panel, the re-run rule, and the one-sentence rule for a user |
| D2 | applied | The rule in J's header. Revisions `0113` (J5), `0114` (J7, key and column), `0115` (J6), each taken at merge; the release's `0112_class_former_names` took the number after `0111_person_successor` |
| D3 | applied | "One route is one landing" in J's header. J5 on `lane/fam-routes`, J7 and J6 each on a fresh lane. `processing_plan.py` and `test_frame_engine_wire.py` moved into part 1. Section D rewritten |
| D4 | applied | J2: the `[auto]` table per executor is the switch, merged as `fp32`. E14 and M9 set it to `evidence` in the commit that adds their rows |
| D5 | applied | J2 part A: data set and card model join the key, schema raised, gauges labelled, every row of the class must pass |
| D6 | applied | Section D "The cache goes cold once": every `export/*.py` is in the key. The three recipes are in the cold batch, as one commit |
| D7 | applied | J1: two launches, two groups over `b`, the bias untouched |
| D8 | applied | J1 bit rule and E13: exact on integer data, the derived bound on real data, batch invariance bit for bit. `conv_into` as the emulation |
| D9 | applied | J1: both step lists, the `_ => {}` arm closed, the missing files, base after `fam-tiles` and `fam-task-fp16`, the direct two-group test |
| D10 | applied | J2 part B: the missing files, the evidence as an argument, the weights in the key, the base after `fam-tiles` and `fam-classify` |
| D11 | applied differently | J2: under `auto` the FP16 engine of a text network is asked for only once its `tensorrt` value is `evidence` (section D); the upgrade paragraph from `find_rows_engine`, the host test |
| D12 | applied differently | J2: the bars table. Lines found are judged pooled at 0.99 **and** per set at 0.985, both stop the switch. Identical text on large photos gets floors (0.95 sure lines, 0.90 all lines) instead of staying unjudged, with the sentence for the owner that accuracy on large photos is not known. The floors are fields the contract script checks, and the three tools move into `scripts/bench/` |
| D13 | applied | J3: the three kinds of free, the second test case, nothing coded before E0a, the cost on a capture |
| D14 | applied | J5: `classifier_class_sources`, the five consumers, what follows for clustering, the test |
| D15 | applied | J5 part 3: the write in `found_objects`, the column rule, the missing files, the reprocess scope (size L), ledger kind `classifier`, open-vocabulary items not classified |
| D16 | applied | J6: the disc test at 95 %, the half-cell widening, the corner test within one cell, the crate rows, `cargo deny` |
| D17 | applied | J6: read by presence, the prompt's outline wins, the source condition dropped |
| D18 | applied | J7: `NOT VALID` then validate, the list `skip`, the empty box dropped, the tolerance, the names sentence (also in J6) |
| D19 | applied | J5 part 2: the golden file is not edited, cases in `answers.rs`, the header corrected |
| D20 | applied | Sections D and E: `fam-ptx-lint` merged, the landing rule, the recipes, the waits on `fam-tiles`, E13, E14, E15, E0e |

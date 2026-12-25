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
words "ahead" or "behind". Paired rows go to `.claude/work/engine_speed_private/` (git-excluded).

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

  Models: `yolo26_small_trt`, `yolov11_small_trt_end2end`, `yolo26_small_pose`, and SCRFD through
  `permodel_timing_device.rs` (`scrfd`). `--inputs` comes from `scripts/research/detector_speed/input_pin.py`. Legs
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
`.claude/work/engine_speed_private/executor_rows.jsonl`. The tracked result table carries, per family, only "TensorRT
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

#### TensorRT forms of the other tasks (`fam-roles-tasks`): rows, no cards yet

After `fam-roles`, in the wave 4 batch. Each gets its card then.

| Task | Rust | Export |
|---|---|---|
| Oriented | `DetectorTails::of` accepts `Task::Obb` with role `angle` | `OBB`, `OBB26` add `angle` |
| Classify | The cut moves behind the linear layer: role `logits`, the tail is the softmax | `Classify` cut after its linear layer |
| Segment | Roles `coef` and `proto`. The graph ends at rows with coefficients, and the second pass is the same kernel | `Segment`, `Segment26` add `coef` and `proto` |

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
| Input | | **A new crop recipe is needed.** Ultralytics 8.4.220 resizes the shorter side with an antialiased bilinear filter, takes the centre square, scales to 0 to 1, mean 0 and deviation 1. `whole_frame` and `whole_frame_bilinear` do not crop. `center_crop_bilinear` has the geometry with plain bilinear. The third recipe is "centre crop, antialiased", built from the filter `whole_frame` uses | a letterbox | a letterbox |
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

Read in git at `fde2e2763e`. This block is the current order. The tables under "The first order" below are kept
for their file lists and are no longer the state.

**Merged into `int/engine-speed`:** the whole first wave of plan 33 (runtime, crops, admit, ocr, video),
`fam-trace`, `fam-roles` export half, `fam-loadgen`, `fam-kitplans`.

**Written, uncommitted, not compiled** (each in its worktree under `.claude/worktrees/`):

| Worktree | Holds | Stacked on top, same worktree |
|---|---|---|
| `fam-tiles` | `fam-tiles` | `fam-tiles-engine` (being written) |
| `fam-classify` | `fam-classify` | `fam-obb`, then part 2 of J5, then part 2 of J7 |
| `fam-task-fp16` | `fam-task-fp16` (Python part committed on its lane) | `fam-masks-ref` |
| `fam-ptx-lint` | the lint (compiling) | |
| `fam-waits` | `fam-waits` parts 1 and 2 | `fam-idle-batch` |

**Rules of the compile pass.**

1. **One compile at a time** on the shared build folder, 8 jobs, niced. The other project on the host goes first.
2. **Touch before the first build** (file 11, last section, lesson 4). Cargo judges a crate fresh by file time,
   and worktrees share the build folder. Before the first build of a pass in a worktree, touch every file that
   differs from the tree that was built last (`git diff --name-only <last built commit>` plus the untracked
   files). A merge or a checkout writes new file times and needs no touch.
3. A stacked lane is compiled and committed in the order it was written, lower lane first, each as its own
   commit or commits, then the worktree is merged once with `--no-ff`.
4. A kernel lane is not compiled in stage A. Nothing is merged on top of it before its build (group 6).

**Can be written now, without compiling.**

| Card | Size, blind mark | Where | Touches |
|---|---|---|---|
| J5 part 1, J6 part 1, J7 part 1 (contracts) | S each, safe | one new worktree from `int/engine-speed`, one after the other (same Python files and generated JSON) | `src/domain/frame_engine_{detectors,wire,outputs}.py`, `scripts/codegen/frame_engine_*.py`, `contracts/json/frame_engine_*.json`, two test files |
| J5 part 3, then J6 part 3, then J7 part 3 (caller, storage, model) | M each, safe offline | the same worktree, after the part 1 of the same route | `src/services/`, `src/domain/processing_*.py`, `src/config/`, `export/model_sources.py`, `models/<name>/`, `scripts/lib/model_groups.sh`. J7 adds the migration and the frontend files |
| J2 `fam-text-fp16` | M, safe | a new worktree from `int/engine-speed` | `FE/models/{rows_precision,accuracy}.rs`, `FE/models/trt/needed.rs`, `precision_bars.toml`, two device test files |
| J3 `fam-pinned-free-gate` | S, safe | a new worktree. Merged only if its condition holds | `gpu_frame/src/cuda.rs`, `gpu_frame/src/nvjpeg/alloc.rs`, `gpu_ctx_gate/tests/call_sites.rs` |
| J1 `fam-seg-fp16` | M, risky | a new worktree, cut after `fam-task-fp16` is merged | `GN/net/fp16.rs`, `GN/net/host/fp16.rs`, `NC/{lower16,run16,op_info}.rs`, `Y/arch/graph.rs`, three test files |
| J5 part 2 | M, risky | the `fam-classify` worktree, after `fam-obb` hands back and part 1's JSON is merged | `FE/branches/`, `FE/wire/`, `FE/photo/`, `FE/stub*.rs`, `OC/` |
| J7 part 2 | M, risky | the same worktree, after J5 part 2 (same engine files) | the same, with `FE/branches/obb.rs` |
| `fam-roles` Rust half | M, risky | the same worktree line, after `fam-obb`. Before or after the route parts, not beside them | group 4 |

J2 and J5 part 2 both edit files under `FE/models/` only in different files (`rows_precision`, `accuracy`,
`trt/needed` against `yolo*`), with one overlap: `fam-classify` edits `FE/models/trt/needed.rs`. J2 is therefore
compiled and merged after the `fam-classify` worktree, and rebases its one function onto it.

**Waits.** J6 parts 2 and 3 wait for `fam-segment`, which waits for the mask kernel build (E1). J4 waits for a
video thread-time row. `fam-k-norm` is still the first kernel lane and starts now that wave 1 is merged.

**Merge order from here.** `fam-ptx-lint`, `fam-tiles` (with `fam-tiles-engine`), `fam-task-fp16` (with
`fam-masks-ref`), `fam-classify` (with `fam-obb`, then the route parts as they are finished), `fam-waits` (with
`fam-idle-batch`), the route contract worktree, J2, J1, J3 if its condition holds. After each merge: the offline
guard tests, and `make contracts-check`.

**The cache goes cold once.** The model cache key digests the text of every file under `export/trt/` (section I).
So every change under that folder is one batch: the `fam-roles` export half (merged on this branch),
`fam-roles-tasks` (the cuts of oriented, classify and segment), the shapes per model of plan 33 wave 4, and any
change to a text model's export source. They land on this branch before the single engine-build session of wave
4, which uses a cache folder of this branch's own. They enter a release branch together, in one merge, at a
time the owner picks, never during a release round (the cache is frozen then). Three kinds of change do **not**
touch the key and are free to merge at any time: J2 (the precision comes from the request line, not from an
export file), the new recipes in `export/model_sources.py` (outside `export/trt/`), and new model folders. J2
and the routes still add engine builds to an install: two FP16 text engines, and none for the three task models
until `fam-roles-tasks` gives them a TensorRT form.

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

Plan 33 section 6 stage B keeps its three steps. These are added, in this order.

| # | Step | Acceptance |
|---|---|---|
| E1 | After step 1 (host gates): the kernel lanes, one area at a time in the order of group 6. For each: build, `run.sh check --rebuild`, its device test, then the one commit of source, PTX, cubins, manifest and callers | `cargo xtask kernels check` green. Each planted-fault test seen red once with the cache off. Then `fam-segment` may be compiled |
| E2 | In step 2 (the card): the new device files `device_tile_table_gpu`, `device_tasks_fp16_gpu` (yolors), `tile_table_device`, `yolo_tasks_device`, the extended `wait_mode_device` (frame_engine), `trunk_launch_streams` (gpu_nn), and `shared_canvas_device` if that lane ran | All green. `gpu_device_verdict.py` finds every gated target. Each new device test seen red once with a planted fault |
| E3 | Tier `native-parity-real` with the rows `yolo26s-obb`, `yolo26s-cls` and the FP16 judges on the task rows | The bars of the `native` profile. The key-point row at FP16 keeps 0.99 of FP32 |
| E4 | M1, the three traced runs | The split table exists for each. Its reading is written into `33_engine_speed_baseline.md` and settles the order of section D |
| E5 | M3 (gate) and M4 (tiles), each A B B A | A verdict of the judged compare. The answers verdict says "same answers" over the shared photos |
| E6 | M5, the sweep on each card model, idle card | No slower than the rule beyond the spread on every model and batch. No warning for batch 2 or 4 |
| E7 | M6, each engine at batch 1, 2, 4, 8 | A table of our own times per row and the preferred sizes it implies. Then the card of `fam-sizing` is written |
| E8 | M7, executors per model | Private rows written. The tracked table carries words only |
| E9 | Step 3 of plan 33 (the image and the baseline rows) plus the rows of M8, the several-tasks row included, with thread times, power and an answers file per row | No golden moved. No row slower beyond the spread. `only_pose` and `only_detect` at 1 in flight faster by about the queue delay (`fam-idle-batch`, with and without) |
| E10 | M2 and M9 | `block` against `spin`. Text FP16 on our executor by the method of file 10 |
| E11 | The mask bar: `scripts/bench/mask_grid_accuracy.py` on COCO val2017 | Grid AP keeps 0.99 of the PyTorch model's AP |
| E12 | Wave 4 of plan 33, when its batch is built: the pose engine of `fam-roles`, on an idle card | Pose on TensorRT inside its bars. Detect engines of every install stay current (no key changed) |

**Added on 25 Dec** (sections I and J). E0 runs before every other step.

| # | Step | Acceptance |
|---|---|---|
| E0a | The capture tests with real model families loading and unloading beside a capture, several runs: `a_one_batch_session_captures_while_another_model_serves_and_loads` and `a_pinned_block_freed_while_another_thread_captures_does_not_break_it` | Green every run and equal answer digests. A failure of the second starts J3 |
| E0b | Each model's prepared input, host reference against the card, bit for bit | Equal, or a stated tolerance per model with its reason |
| E0c | Each model alone on an empty card: real memory against the charge the engine makes for it, the text recogniser first | The charge covers the measured memory, or the charge is corrected before any row is believed |
| E0d | The baseline rows again with the new load client (`op-fe-loadgen/2`) | Every later row is judged against this rerun |
| E0e | The three task models converted into a folder of this branch's own. The shipped detectors exported once and the cut's SHA-256 compared with `onnx_sha256` in the installed `engine.json` | Three model folders exist. Every detector's cut is byte-identical |
| E13 | J1: the device test of the mask branch at FP16 and the real segment row | Device bytes equal the FP16 host emulation. The row inside the `fp16_checks` bars |
| E14 | J2: the text accuracy rows by the method of file 10, both executors, both card models, with the guard rails | Every accuracy score keeps 0.99 on both sets with true text. 0.99 of FP32 lines found on every set. The overflow counter stays 0. Then `MEASUREMENTS` gains the set and `auto` serves FP16. The build time of the two FP16 text engines is read from the log and written into the upgrade notes draft |
| E15 | J3, only if E0a asks: the decode workers' blocked time with and without the gated free | The card test green over several runs. The cost row is written down |
| E16 | The routes, on a test stack under its own compose project name: J5, then J7, then J6 when the mask kernel is built. A COCO sample for classify and segment, a public aerial sample for oriented boxes | Each route's "proof with the stack running". The pages viewed in a browser. Detect rows no slower beyond the spread with the stage off |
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
| 1 | Yes: classify is wanted, first | Card J5 |
| 2 | Yes to the whole family. Order kept: classify, segment, oriented boxes | Cards J6 and J7 |
| 4 | Taken with the family: a measured tolerance is the bar, not bit equality | The mask form and its 0.99 bar stand (E11) |
| 5 | Yes: FP16 for the text networks where the accuracy row passes | Card J2, TensorRT |
| 6 | Yes, the same rule | Card J2, our executor, after M9 |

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
unmatched confident row, scores within 0.02, box overlap at least 0.95, at least 0.98 of images fully matched.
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

**The answers.** (1) Yes to the whole YOLO26 family in the image engine: detect, pose, segment, oriented boxes,
classify. (2) Yes to FP16 wherever a model stays inside its accuracy tolerance, the text models included. The bar
is a measured tolerance against the FP32 form, not bit equality. What did not change: the 0.8.0 scope is frozen,
so all of this is built on this side branch and its entry into a release is a later call of his. No paired
figure of TensorRT against our kernels enters a tracked file.

**How to read this section.** It supersedes the table of group 5 and the row `fam-route-*` of section D where
they differ. Names were read in the code at `fde2e2763e`. Nothing here was compiled or run. Short paths as in the
header, plus `OC/` = `engine/crates/op_engine_client/`.

**Rules every card here follows.** Contracts: `make contracts` output is committed with the change
(`contracts/json/frame_engine_v1.json`, `frame_engine_plan_cases.json`, `frame_engine_plan_build_cases.json`),
hooks `api-contracts-drift` and `frame-engine-plan-build-cases-drift` hold it. Migrations: one Alembic head
(`tests/db/_schema_head.py`, `tests/db/test_migrations.py`), expand only, released revisions untouched. SQL only in
`src/db/repos/`. Handlers stay thin: a route adds no router code unless its card says so. Class identity is the
name: the engine answers the head's class number, and the Python caller joins the name from that model's own
list (`resolve_class_name(model, class_id)`) before anything is stored. A machine result never overwrites a
person's decision (`src/domain/fold_locks.py`).

### J1. Half precision for the mask branch without a new kernel (`fam-seg-fp16`)

- **Goal.** A segment model runs at FP16 on our kernels. Today the lowering answers `Fp16Error::Interleaved`
  (section I).
- **The choice.** Way 1 of section I, and it needs **no new kernel and no weight rearrangement**. Way 2 (a cast
  back to FP16 after an island step) is not taken: the step would stay FP32 at the prototype's size.
- **Why it works, read in the code.** The transposed convolution writes output pixel `(2y + a, 2x + b)` from input
  pixel `(y, x)` alone (`K/yolo/convt.rs`). Its weights are `[a * 2 + b][oc][wc]` (`ConvT2` in `GN/net/segpose.rs`).
  In a dense output map of `C` channels, output row `2y + a` is one run of `W` cells of `2C` values, ordered
  `[x][b][o]`. So for a fixed `a` the step is a 1 x 1 convolution to `2C` channels whose output cell stride is
  `2C`. The tensor-core convolution takes exactly that: its launch geometry carries the pixel and image strides
  of both views and a group count with group strides (`Geometry` and `ConvArgs` in `GN/kernels/convmma.rs`,
  `Layout {pix, img}` in `GN/shape.rs`). One launch does the whole step:
  - `batch` = images times `H`, `h` = 1, `w` = `W`, `k` = 1, `c_out` = `2C`. An input row is treated as an image.
    This is legal because a dense buffer's image stride is its rows times its pixel stride.
  - source layout: `pix` = the source buffer's channels, `img` = `W` times that.
  - destination layout: `pix` = `2C`, `img` = `4 * W * C` (two output rows).
  - `groups` = 2, one per `a`. `src_z` = 0 (both groups read the same input), `dst_z` = `2 * W * C` (the next
    output row), `w_z` = `2C * wc`, `w_stride` = `wc`.
  - weight row `a * 2C + b * C + o` equals `(a * 2 + b) * C + o`, which is the order the checkpoint weights are
    already laid in. They are only cast to FP16.
  - The kernel reads one bias per output channel, so the launch needs the `C` bias values twice.
- **Kind.** Engine work. **Base.** After `fam-task-fp16` is merged (its device test file gains the segment case),
  in its own worktree. Before `fam-segment` is timed. **Size.** M. **Blind.** Risky: geometry written without a
  compiler, and the check `the input group stride` with value 0 was read as passing (`aligned` accepts a multiple
  of 8) but not run.
- **Files.** `GN/net/fp16.rs` (`is_fp16`, `operands`, `assign_weights`, the dense check), `GN/net/host/fp16.rs`
  and `GN/net/host.rs:359`, `NC/lower16.rs` (a new op beside `ConvMmaOp`), `NC/run16.rs`, `NC/op_info.rs`,
  `GN/net/tune.rs` only if a `ConvKey` cannot be built from outside, `Y/arch/graph.rs` (`convt2`, the bias),
  `GN/net/host/segpose.rs` and `NC/segpose.rs` only for the bias length, the tests `numerics_segpose.rs` and `tests/gpu/segpose.rs` of `gpu_nn`, and
  `engine/crates/yolors/tests/device_tasks_fp16_gpu.rs`.
- **Change.**
  1. `Step::ConvT2` joins `is_fp16`. Its weight joins the FP16 weights in `assign_weights`. Its bias stays FP32.
  2. The check that an FP16 product reads and writes whole rows of 8 applies: `wc` and `2C` multiples of 8. The
     destination must be a whole buffer of exactly `C` channels and the source dense. Anything else is a typed
     `Fp16Error` that names the step, never a wrong launch. `proto.rs` gives both today (`lw.new_map`).
  3. The bias: `Y/arch/graph.rs` `convt2` declares the bias with `2 * c_out` values, the `C` values twice. The
     FP32 kernel reads the first `C`. Whether the FP32 launcher and the host reference accept a longer bias, or
     check an exact length, was not determined: the lane reads `NC/segpose.rs` `run_convt2` and
     `GN/reference/segpose.rs`. If they check an exact length, the check becomes "at least".
  4. `NC/lower16.rs`: `Step::ConvT2` lowers to a new op that holds the geometry above and a tile from the tile
     choice (a key of `k` 1, `c_in`, `c_out` `2C`). `NC/run16.rs` launches it through the same `ConvMma` launcher
     the convolutions use. No activation, no residual, no slope.
  5. `GN/net/host/fp16.rs`: the FP16 emulation of the step. It uses the same dot product as `convolve` there (16
     products at a time into an FP32 sum, in channel order, then the bias, then one rounding to FP16), so the
     host values are what the kernel stores.
- **Bit rule.** Exact: the device bytes equal the FP16 host emulation, and an image alone equals the same image
  in a batch. Against the FP32 form the bar is the tolerance of the `native` profile key `fp16_checks`
  (section I).
- **Tests.** Host, red first: a program with the mask branch lowers at FP16 (today it fails with `Interleaved`).
  A destination that is a channel range of a wider buffer is refused with the step named. The emulation of the
  step equals a plain 1 x 1 convolution per tap written out in the test. Device: the widened segment
  architecture of `device_tasks_fp16_gpu.rs` (left out today) answers the host FP16 bytes at batch 1 and 4.
- **Proof in stage B.** The device test. The real `yolo26s-seg` row of `native-parity-real` at FP16 inside the
  bars. The arena bytes of a segment session.
- **Answers.** New at FP16. FP32 unchanged.
- **Not determined.** Whether the group path of the kernel has been launched with two groups since the grouped
  attention was retired (`K/convmma/conv_mma.rs` says a convolution is the only caller). If the device test
  fails there, the fallback is two launches of one group each, with the same bytes.

### J2. FP16 for the two text networks under `auto`, gated by accuracy rows (`fam-text-fp16`)

- **Goal.** The text detector and the text recogniser run at FP16 by default wherever a committed accuracy row
  says they keep their accuracy, on TensorRT and on our executor.
- **What the repository has.** `RowsNet::auto_fp32_reason` (`FE/models/rows_precision.rs`) keeps both networks
  FP32 under `auto`, on both executors. The reason is two **agreement** bars in
  `engine/kernels/precision_bars.toml`: the binarised map's overlap with the FP32 map (0.95, measured 0.889 at
  worst) and the share of identical readings (0.99, measured 0.9688 as an engine). The `[auto]` table of that file
  says `ocr_det = "fp32"` and `ocr_rec = "fp32"`, and the test `auto_follows_the_auto_table_of_the_precision_bars`
  holds the code to it. `precisions` in `FE/models/trt/needed.rs` then asks for no FP16 engine of these two.
  Accuracy evidence lives elsewhere: `contracts/json/precision_accuracy.json` (bar 0.99 of the FP32 score on a
  pinned public set, rows for both text networks, both executors, FP16, card class `sm86`), read by
  `FE/models/accuracy.rs` (`Evidence::builtin`, `Entry::warns`, `card_class_of`).
- **What changes in principle.** The owner's answer makes the **accuracy** row the deciding bar for these two
  networks. The agreement bars stay in the file as measures that are reported, and they no longer decide `auto`
  for them. This is a decision of 25 Dec and is written as such in the comment of the `[auto]` table, as the PE
  crop encoder's is.
- **The bars**, from file 10 (through the product's path, TensorRT executor, one RTX A6000).

  | Set | Accuracy kept against FP32 (deciding, bar 0.99) | FP32 lines also found at FP16 | Matched lines with identical text |
  |---|---|---|---|
  | COCO-Text 400 (true text) | 99.85 % to 100.00 % over four scores | 99.71 % | 97.37 % |
  | TextOCR 400 (true text) | 99.85 % to 99.99 % over four scores | 99.89 % | 96.90 % |
  | COCO 200 | no true text | 99.42 % | 95.59 % |
  | Large photos, 373 with text | no true text | 99.09 % | 93.68 % (96.96 % where both arms score 0.5 or more) |

  Deciding: every accuracy score on every set with true text keeps at least 0.99. Guard rails, new and checked by
  the same tool: at least 0.99 of FP32 lines found on every set, and no more than one false line per 100 photos
  on the photos where FP32 finds none (measured: 1 in 175). The identical-text share is reported, not gated: it
  falls on weak lines, and file 10 found the disagreements even.
- **Kind.** Engine work and evidence. **Size.** M. **Blind.** Safe for the code. The rows need the card.
  **Base.** Now for the code, in its own worktree (no file of another open lane).
- **Files.** `FE/models/rows_precision.rs`, `FE/models/accuracy.rs`, `FE/models/trt/needed.rs`,
  `engine/kernels/precision_bars.toml`, `engine/crates/gpu_parity/src/bars.rs` only if the table's type changes,
  `engine/crates/frame_engine/tests/trt_rows_fp16_device.rs` (the two tests
  `the_ocr_recogniser_is_served_from_its_fp32_engine_under_auto` and `the_ocr_detector_...` change),
  `engine/crates/frame_engine/tests/rust_rows_fp16_device.rs`, `scripts/codegen/precision_accuracy_contract.py`
  (`MEASUREMENTS`), `scripts/bench/ocr_precision_accuracy.py` (the guard rails), the docs line of
  `OP_FRAME_ENGINE_OCR_PRECISION` in `src/config/env_catalog.toml`, `CHANGELOG.md`.
- **Change.**
  1. `auto_fp32_reason` takes the executor and the card class. For the two text networks it answers `None` only
     when `Evidence::builtin()` holds, for that network, that executor, FP16 and that card class, a row for every
     metric of the network and none of them warns. Otherwise the reason names what is missing: "no accuracy row
     for this card class", or the metric and its ratio. So a card class nobody measured keeps FP32. Fail closed.
  2. The `[auto]` table says `ocr_det = "evidence"` and `ocr_rec = "evidence"`, a third word beside `fp16` and
     `fp32`, and the table test follows.
  3. `precisions` in `needed.rs` asks for the FP16 engine of a text network under `auto` when step 1 allows it on
     the card the request is written for. Whether it then also asks for the FP32 engine was not settled by
     reading: the function's comment says `auto` asks for both "so the engine of either resolution is built",
     and the owner's rule is one precision per model. The lane reads the callers and keeps one engine if the
     rule allows.
  4. No file under `export/trt/` changes. The FP16 engines of file 10 were built with the tooling as it is, from
     a request line that names `fp16`.
  5. New rows. Stage B measures the 3080 Ti as well and repeats the A6000 rows through the product's path, and
     `MEASUREMENTS` gains that set. Both cards are compute capability 8.6. If `card_class_of` maps them to the
     one class `sm86`, one row set serves both, and the lane says which card each row came from.
- **The test that fails if a text engine is FP16 without a passing row.** Host, red first, in
  `rows_precision.rs`: for every executor and every card class, `auto` serves a text network FP16 only if the
  evidence has a full, passing row set for it. The red case is an evidence file with the recogniser's rows
  removed, and one with a ratio of 0.989. A second host test: every network that the `[auto]` table marks
  `evidence` has at least one passing row set in the committed file, so the table cannot promise what no row
  backs.
- **Our own executor** (`13:N4`, M9). The same rule and the same test, executor `rust`. Rows for it exist in the
  committed file for `sm86` (measured with a test harness). M9 repeats them through the product's path with
  `OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=rust` before `auto` may use them. The FP16 overflow guard counter
  (`op_frame_engine_model_fp16_non_finite_total`) must stay 0 over the run, as in file 10.
- **Installs that hold FP32 text engines.** Under `auto` the engine then asks for an FP16 engine that the install
  does not have. The upgrade's engines step builds it, as it builds any missing engine. The repository's notes
  give "about an hour for the full set on first upgrade" (`docs/releases/v0.8.0.md`). The time of the two text
  engines alone is not in the notes: stage B reads it from the build log. Until the engine exists the model
  reports `engine_missing`. Whether the FP32 engine folder is then removed or left was not determined
  (`export/trt/engine_folders.py` has `remove`, its callers were not read). The upgrade notes get a line when
  this enters a release, which is the owner's call. An operator who wants FP32 sets
  `OP_FRAME_ENGINE_OCR_PRECISION=fp32`.
- **Sequencing with the model cache.** This card changes no export file, so it does not make the cache cold. It
  does add two engine builds per install. See "The cache goes cold once" in section D.
- **Proof in stage B.** The rows above measured again by the method of file 10, both executors. Speed is a
  separate question (plan 33 decision, M1): this card makes FP16 allowed, and the full-plan row says what it
  gives.
- **Answers.** They change for text, inside the bars above. Stored text of photos ingested before is not
  recomputed.

### J3. The free of pinned host memory behind the capture gate (`fam-pinned-free-gate`). Conditional

- **Runs only if** the card test `a_pinned_block_freed_while_another_thread_captures_does_not_break_it`
  (`engine/crates/gpu_nn/tests/gpu/trunk_captures.rs`) fails in stage B, or its answer digests differ. If it
  passes several runs, this card is dropped and the reason is written into file 11's section.
- **Kind.** Engine work. **Size.** S. **Blind.** Safe. **Base.** Now, in its own worktree.
- **Files.** `engine/crates/gpu_frame/src/cuda.rs`, `engine/crates/gpu_frame/src/nvjpeg/alloc.rs`,
  `engine/crates/gpu_ctx_gate/tests/call_sites.rs`.
- **Change.**
  1. One function on the context type in `gpu_frame/src/cuda.rs` frees pinned host memory inside
     `gpu_ctx_gate::context_wide`, the gate `Ctx::synchronize` already takes there (line 148).
  2. Both call sites use it: `Drop for PinnedBuf` (`cuda.rs:688`) and nvJPEG's `pinned_free`
     (`nvjpeg/alloc.rs:189`). After this only `cuda.rs` names the raw call.
  3. `RAW_CALLS` in `call_sites.rs` gains `result::free_host(`. `cuda.rs` is on `GATED_FILES` already. Its reason
     text gains the free.
- **Tests.** The source test is the red-first test: with the new entry in `RAW_CALLS` and `alloc.rs` unchanged it
  fails and names the file. The card test above is the proof.
- **Cost.** A free waits while another thread captures. Since wave 1 a capture also happens while serving (the
  first pass of a new text shape). `pinned_free` already waits for the same gate one line earlier, in
  `synchronize`, so it gains almost nothing. A dropped `PinnedBuf` gains the wait. How long a capture holds the
  gate was not measured here (the sibling engine saw 130 to 330 ms per model load): stage B reads it from the
  thread-time split, and the decode workers' blocked time with and without the change is the cost row.
- **Answers.** None change.

### J4. The event line `fam-waits` left out (`fam-waits-events`). Dropped for the photo path, conditional for video

- **What was found.** The safe wrapper cannot make an event with both "no timing" and "blocking wait": its flag
  type is an enum with no union, and the create call takes the enum (hand-back of `fam-waits`, cudarc 0.19.10).
  The two waiting callers are both in the video card code (`FE/video/card.rs`, `ConvertDone::wait` and
  `Fence::wait_host`). No photo path waits on such an event.
- **Decision.** M2 compares `block` and `spin` on photo rows. This line cannot move those rows, so it is not
  built for M2. A raw driver call would add new `unsafe` for no measured gain.
- **The card, only if** a thread-time split of a video run under `OP_FRAME_ENGINE_WAIT=block` shows the video
  card threads running (not blocked) inside these two waits. Size S, safe. Files:
  `engine/crates/gpu_frame/src/cuda/event.rs`, `engine/crates/gpu_frame/src/cuda/wait_mode.rs`,
  `engine/crates/frame_engine/tests/wait_mode_device.rs`. Change: in `block` mode `Event::record_raw` makes its
  event with the blocking flag alone, through the safe wrapper. Such an event records timing, which NVIDIA's
  event page describes as the slower form. The default mode is unchanged. Test, device: in `block` mode a fence
  wait returns after its held-back writer. Proof: the video row's CPU per frame with and without.

### J5. Classify on detected boxes (`fam-route-classify`). Product

- **Goal.** A classifier names each detected object at ingest, and the name shows on the crop. This is the use
  the owner named first.
- **Kind.** Product, on this branch. **Size.** L, in three parts. **Depends on.** `fam-classify` (the model
  loads) and `fam-task-fp16` (it is proven at FP16).
- **Design, settled here.**
  - Branch name `classify_crops`, a round 2 branch beside `embed_crops`. It runs on the same crop list (detector
    boxes, then pose boxes) and needs `detect` or `pose` or given boxes, as `embed_crops` does.
  - Plan field `crop_classify`: `{model, size, batch, crop_recipe, top_k}`, the shape of `crop_embed` plus
    `top_k` (1 to 5, the product sends 1).
  - A third crop recipe, `center_crop_antialias`: the box is resized on its shorter side with the antialiased
    filter and its centre square is taken. That is Ultralytics' classify transform. The engine has the cut
    (`BoxCut::CenterCrop` in `FE/branches/embed.rs`) and the filter (`Filter::Antialias` in `FE/kernels.rs`). Only
    the pairing is new.
  - Answer fields: `crop_class_ids` INT32 `[-1, -1]`, `crop_class_scores` FP32 `[-1, -1]` (one row per crop, `k`
    columns, best first), `crop_classified` BOOL `[-1]` (false for a crop that was not sent, as `crop_embedded`).
    The model answers every class probability. The branch takes the top `k` on the host.
  - Storage: **no new table.** A detected object is an item, and an item has class opinions
    (`class_opinions`, key `(item_key, source)`). `OpinionSource` in `src/domain/results.py` has the value
    `classifier`, `src/domain/fold_class.py` reads it, and nothing writes it today. The route writes one opinion
    per classified item: `class_name` (the model's own name for the class number), `confidence`, `analyser_id`
    of an analyser of kind `classifier` named after the model. A person's class stays on top through the fold.
  - Screen: none is added. The folded class and its source reach the crop list and the crop page through the
    existing wire (`class_source` of the form `<analyser>_model`).
  - Model: `yolo26s-cls.pt` as `yolo26_small_cls`, input 224, an opt-in group `classify` like `pose`. **Its
    classes are the 1,000 public ImageNet names.** It proves the route. The value for the owner comes with a
    classifier trained on his own labels, which needs upload and training of classify models (`SERVED_TASKS` is
    `detect` only). That is not in this card.
  - The stage `classify` is in no preset, as pose is. A person turns it on.
- **Part 1, the contract (Python, can be written and tested now, no compile, no stack).**
  Files: `src/domain/frame_engine_detectors.py` (a `CropClassifySpec` beside `PoseSpec`),
  `src/domain/frame_engine_wire.py` (`EngineBranch`, `BUILT_BRANCHES`, `_TOP_FIELDS`, `EnginePlan`, `to_json`,
  `parse_plan`, `_check_dependencies`, `_check_settings`. The file has 863 lines: the new field parser goes into
  `frame_engine_detectors.py`), `src/domain/frame_engine_outputs.py` (three constants, `OUTPUT_DATATYPES`,
  `BRANCH_OUTPUTS`), `scripts/codegen/frame_engine_contract.py` (`SHAPES`, `STAGES`, `STAGE_BRANCH`, the crop
  recipes), `scripts/codegen/frame_engine_plan_cases.py`, `scripts/codegen/frame_engine_plan_build_cases.py`,
  the three generated JSON files, `tests/test_frame_engine_contract.py`, `tests/library/test_library_engine_plan.py`.
  Tests, red first: a plan with `crop_classify` and no rects is refused with the fault `embed_crops` gets. A
  plan with an unknown recipe is refused. The expected outputs of the branch are the three names.
- **Part 2, the engine and the Rust client (Rust, no compile now. Written in the `fam-classify` worktree after
  `fam-obb` hands back, because it needs that lane's row kind. Part 1's JSON must be in the tree first).**
  Files: new `FE/branches/classify.rs` and `classify_tests.rs`, `FE/branches/mod.rs` (`BUILT`, 11 to 12),
  `FE/branches/embed.rs` (the recipe match at lines 33 to 59, and `crop_plan` taking the filter),
  `FE/wire/plan.rs` (`EnginePlan`, `TOP_FIELDS`, `check_dependencies`, the fault names. It has 859 lines: the
  parser goes into a new `FE/wire/plan/classify.rs`), `FE/wire/contract.rs`, `FE/photo/mod.rs` (`Runs`,
  `Runs::written`, `mark_built`), `FE/photo/rounds.rs` (`round2`, beside the `embed_crops` call and its
  `finish_embed_crops`), `FE/photo/clock.rs` (`STAGE_BRANCH`), `FE/photo/photo_pixels.rs` (`UNIT_FREE`),
  `FE/photo/fake.rs`, new `FE/photo/tests_classify.rs`, `FE/photo/tests.rs`
  (`every_branch_the_contract_builds_is_built_here`), `FE/stub.rs` (`tensor`) and `FE/stub_detectors.rs` (a
  stub answer), `FE/stub_tests.rs`, `engine/crates/frame_engine/tests/plan_cases.rs`,
  `engine/crates/frame_engine/tests/repository_configs.rs` (a row for the model). Client:
  `OC/src/plan/mod.rs` (`Branch`, `Branch::ALL`, `EnginePlan`), `OC/src/plan/spec.rs` (`CropRecipe`, a
  `CropClassifySpec` beside `CropEmbedSpec`), `OC/src/plan/build.rs`, `OC/src/answer/outputs.rs` (a `CropClasses`
  type, its name constants, `expected_outputs`, a reader beside `read_poses`), `OC/src/answer/mod.rs`,
  `OC/tests/engine/{plans,answers,stub_engine}.rs`, `OC/tests/goldens/answers.json`.
  Change: the branch builds its chunks with `embed::crop_plan` and the new recipe, sends them as `embed_crops`
  sends its own, reads `output0` `[n, classes]`, and writes the top `k` per crop. A classifier with no model
  loaded answers `model_error` for the branch, as pose does.
  Tests, host, red first: top `k` of a known probability row, ties broken by the lower class number. A crop not
  sent is `false` and its row is zero. The stub answers the three outputs. The plan cases of part 1 parse.
  Not determined: how `OC/tests/goldens/answers.json` is made. Its header names
  `scripts/codegen/frame_engine_answer_goldens.py`, which is not in the tree. The lane finds the generator or
  edits the golden by hand and says so.
- **Part 3, the caller, storage and the model (Python and shell. Written now. Its live proof needs the stack).**
  Files: `src/config/settings.py` and `src/config/env_catalog.toml` (`OP_CLASSIFY_MODEL`, as `OP_POSE_MODEL`),
  `src/domain/processing_plan.py` (`Branch`, `REQUIRES_ANY`, `ALLOWED` for the two ingest routes),
  `src/domain/processing_choice.py` (`ProcessingStage`, `KIND_ALLOWED`, `STAGE_REQUIRES_ANY`, `_STAGE_BRANCHES`,
  `FEATURE_NEEDS`), `src/domain/processing_words.py`, `src/services/engine_inference.py` (`engine_plan`,
  `plan_models`, a `classify_spec` beside `pose_spec`), a new `src/services/curation/ingest_classify_items.py`
  (the one reader of the three outputs, as `ingest_pose_items.py` is for pose), its call beside the pose call in
  `ingest_gpu_decode.py` and `ingest_stage.py`, the ledger kind beside `pose_ledger` in `ingest_group_rows.py`,
  the opinion write through the repository that writes class opinions today (the lane names it:
  `label_ops/adopt_merge.py` and `assist_loop/propagate.py` use it with analyser kind `classifier`),
  `export/model_sources.py` (a `SourceFile` and a `Recipe(('yolo26_small_cls',), ...)`),
  `models/yolo26_small_cls/config.pbtxt` and `labels.txt`, `scripts/lib/model_groups.sh`
  (`MODEL_SETUP_ALL_GROUPS`, `model_setup_group_models`, the opt-in list), `src/domain/model_sets.py`,
  `src/domain/display_names.py`, `scripts/bench/model_vram_table.py`, `src/services/training/builtin_engines.py`,
  tests beside the pose tests.
  Tests, red first, offline: `ingest_classify_items` on a canned answer gives one opinion per classified item
  with the name from the model's list and never a number. A crop with `crop_classified` false gives none. An
  item with a person's class keeps it after the fold. With the stage off the ledger says skipped.
  Migration: none expected. If `class_opinions.source` has a database check that lacks `classifier`, the lane
  adds revision `0112` (expand only) and says so.
  Not determined: the checkpoint's SHA-256 and size (pinned from the publisher's release when it is fetched).
  How the fold treats an opinion whose name is not a class of the project (`src/domain/fold_class.py`). The
  lane reads it and writes the rule into the card's hand-back before part 3 is merged.
- **Proof with the stack running.** A COCO sample ingested with the stage on: every detected object has a
  classifier opinion with an ImageNet name, the crop page shows it, a class set by hand stays. Rows
  `only_detect` against detect plus classify at 8 and 32 in flight for the cost.
- **Answers.** New fields only. FP16 bar: the same top class on at least 0.99 of images and probabilities
  within 0.02 (the proposed `fp16_checks` of section I).

### J6. Instance segmentation as a plan branch (`fam-route-segment`). Product

- **Goal.** A segment model's objects reach the library with their outlines, and the crop page draws them.
- **Kind.** Product. **Size.** L, three parts as J5. **Depends on.** `fam-masks-ref`, `fam-masks-kernel`,
  `fam-segment`, and J1 for FP16. So parts 2 and 3 cannot be proven before the mask kernel is built (E1).
- **Design, settled here.**
  - Branch `segment`, a round 1 branch like `pose` (`ROUND_1` in `FE/photo/mod.rs`). Plan field `segment`:
    `{model, input_size, letterbox_fill, suppression}`, the fields of `pose`.
  - **The engine answers polygons, not bit grids.** The model's answer keeps the grid form of group 4. The
    branch turns each kept row's 160 x 160 grid into one polygon and answers `seg_boxes` FP32 `[-1, 4]`,
    `seg_scores` FP32 `[-1]`, `seg_classes` INT32 `[-1]`, `seg_polygons` FP32 `[-1, 512]` (x, y pairs normalized
    to the displayed photo, zero padded) and `seg_polygon_points` INT32 `[-1]`. Reasons: the API side stays thin,
    3,200 bytes a row do not cross the wire, and the storage column holds a polygon.
  - The polygon function exists: `mask_polygon` in `engine/crates/op_segment/src/polygon.rs` (largest outer
    contour, simplified to at most 256 points, on `imageproc`). The engine may not depend on `op_segment`
    (`CRATE_DEPENDENCIES` in `scripts/codegen/check_layering.py`), which also pulls the SAM crates. So the file
    moves into a small new crate, here called `mask_outline`, that `op_segment` and `frame_engine` both depend
    on. No second copy. The contour code of the text branch (`FE/branches/ocr/contours.rs`) is a different,
    OpenCV-exact port and is not reused.
  - Polygon points are in the grid's frame. The branch maps them through the row's unclamped box, then through
    the letterbox undo and the unit clamp that pose key points take (`geometry::undo_letterbox`, `unit`).
  - Storage exists: `detections.mask_polygon` (`src/db/models/items.py:95`, flat x, y). No migration.
  - Screen exists: `CropSourceContext.svelte` draws `crop.mask_polygon`.
  - Segment objects become items of their own analyser, as pose objects do. With the detector on as well, the
    same object is found twice. That is known and not solved here. The stage is in no preset.
  - Model: `yolo26s-seg.pt` as `yolo26_small_seg`, opt-in group `segment`. Its `config.pbtxt` declares a UINT8
    output, so the stub of the tensor route (`FE/stub.rs`, `tensor_answer`) and the test
    `every_tabled_model_round_trips_its_bytes_through_the_stub` learn that datatype in this card.
- **Part 1, the contract (Python, now).** The files of J5 part 1, with a `SegmentSpec` and five outputs.
- **Part 2, the engine and the client (Rust, no compile now. Written after `fam-segment`, in the same
  worktree line).** New crate `engine/crates/mask_outline/` (the moved `polygon.rs`, its tests, `Cargo.toml`),
  `engine/Cargo.toml`, `engine/crates/op_segment/` (uses the crate), `engine/crates/frame_engine/Cargo.toml`,
  `scripts/codegen/check_layering.py`, new `FE/branches/segment.rs` and tests (`canvas`, `settle`, `outputs`, as
  `pose.rs` has), `FE/branches/mod.rs`, `FE/wire/plan.rs` and `FE/wire/plan/detectors.rs`, `FE/photo/mod.rs`
  (`Runs`, `ROUND_1`), `FE/photo/rounds.rs` (`stage_round1`, `send_round1`, a `settle_segment` beside
  `settle_pose`), `FE/photo/phases.rs`, `FE/photo/cut.rs` (`Cut::detected` gains the segment boxes after pose),
  `FE/photo/clock.rs`, `FE/photo/photo_pixels.rs`, `FE/photo/calls.rs` (suppression per branch), the stub files
  and tests of J5, and the client files of J5 with a `Segments` type beside `Poses`.
  Tests, host, red first: a grid that is a filled disc gives a polygon whose area is the disc's within 2 %. A
  polygon point at the grid's corner lands on the box corner in photo coordinates. An empty grid gives a row
  with zero points and the row keeps its box. The moved crate's own tests pass unchanged.
- **Part 3, the caller and storage (Python, now. Live proof needs the stack).** Files as J5 part 3 with
  `OP_SEGMENT_MODEL`, a new `src/services/curation/ingest_segment_items.py` that makes a `DetectedItem` per row
  with `extra_fields={'mask_polygon': ...}`, and two edits where the polygon is limited to other sources today:
  `src/services/curation/ingest_objects.py` (`detection_row`, lines 206 and 228, writes the polygon only for
  open-vocabulary and video-still items) and `src/services/curation/wire_record.py` (lines 387 and 449, reads
  it only from the detection that has a prompt). Both learn the segment analyser.
  Tests, red first, offline: a canned answer gives items with the polygon stored flat and the class as a name.
  The item record with masks returns the polygon for a segment item. A row with zero points stores no polygon.
- **Proof with the stack running.** A COCO sample with the stage on: the crop page draws the outline on the
  object (viewed in a browser, desktop and narrow). The mask bar E11 on the model answer. A second check on the
  route: the polygon's overlap with the grid it came from, mean and worst decile, reported.
- **Answers.** New fields only. Bars: E11 for the grid, the `fp16_checks` for FP16.

### J7. Oriented boxes as a plan branch (`fam-route-obb`). Product

- **Goal.** A rotated-box model's objects reach the library with their rotated outline.
- **Kind.** Product. **Size.** L, three parts. **Depends on.** `fam-obb`.
- **Design, settled here. This card owns the canonical form and the letterbox undo that `fam-obb` left to its
  first caller.**
  - Branch `obb`, a round 1 branch like `pose`. Plan field `obb`: `{model, input_size, letterbox_fill,
    suppression}`.
  - **The canonical form.** The model answers `cx, cy, w, h, angle` as the head made them. The branch reduces
    each row to Ultralytics' documented label form (`https://docs.ultralytics.com/tasks/obb/`): if `w < h`, swap
    them and add a quarter turn. Then bring the angle into `[-pi/4, 3pi/4)` with `rem_euclid` over `pi`, and map
    a result equal to the upper end to the lower end. For `w == h` the angle is reduced further into
    `[-pi/4, pi/4)`, so a square has one form.
  - **The letterbox undo.** Centre minus the pad, divided by the scale. Width and height divided by the scale.
    The angle is unchanged, because a letterbox is one scale and one offset. No clamp: a box that crosses the
    photo edge keeps its shape.
  - **The answer is corners.** A rotated box cannot be normalized per axis as centre, size and angle without
    changing its angle. Its four corners can. So the branch answers `obb_corners` FP32 `[-1, 8]` (four x, y
    pairs normalized to the displayed photo, starting at the corner the canonical form puts first, in the order
    of Ultralytics' corner form), `obb_boxes` FP32 `[-1, 4]` (the upright bounds, clamped, for the crop list),
    `obb_scores` FP32 `[-1]`, `obb_classes` INT32 `[-1]`. Four normalized corners are also the row format of
    Ultralytics' oriented-box label files, so a later label export needs no conversion. The lane reads the
    pinned Ultralytics version for the corner order before coding and cites the function it read.
  - Storage: **one new column.** No table holds a rotated box today. Revision `0112` (the number is taken at
    merge, after the head `0111_person_successor`) adds `detections.obb`, a nullable REAL array with a check
    that its length is 8, expand only. The upright bounds go into `detections.bbox` as for every item.
  - Read and screen: `ItemDoc` in `src/routers/curation/_item_models.py` gains `obb_corners` beside
    `mask_polygon`, null in list responses, served by the same two routes that serve the polygon. The crop page
    draws it as a polygon shape, which exists (`OverlayShape` kind `polygon`). No rotated-rectangle drawing is
    written.
  - Model: `yolo26s-obb.pt` as `yolo26_small_obb`, input 1024, opt-in group `obb`. **Its classes are aerial
    photo classes.** On ground photos it finds little. It proves the route.
  - Not in this card: training or exporting rotated labels (`export_writers.py` writes upright rows only), and
    the importers that reduce a rotated row to its box.
- **Part 1, the contract (Python, now).** As J5 part 1, with an `ObbSpec` and four outputs.
- **Part 2, the engine and the client (Rust, no compile now. Written after `fam-obb`, same worktree line).**
  New `FE/branches/obb.rs` and tests (`canvas`, `canonical`, `corners`, `settle`, `outputs`), and the same list
  of engine and client files as J6 part 2 without the crate move, with an `OrientedBoxes` type in
  `OC/src/answer/outputs.rs`.
  Tests, host, red first: the canonical form of a row with `w < h`. An angle of exactly `3pi/4` maps to
  `-pi/4`. A square at `pi/3` maps into `[-pi/4, pi/4)`. A row and its half turn give the same four corners in
  the same order. The corners of an axis-aligned row equal its upright box. The undo of a row from a letterboxed
  1024 input lands on known photo coordinates, with the angle unchanged. A box across the photo edge keeps
  corners outside 0 to 1 and its `obb_boxes` row is clamped.
- **Part 3, the caller, storage and screen (Python and Svelte. Written now. The migration test and the live
  proof need the database and the stack).** Files as J5 part 3 with `OP_OBB_MODEL`, a new
  `src/services/curation/ingest_obb_items.py`, `src/db/models/items.py`, the new revision under
  `src/db/migrations/versions/`, `tests/db/_schema_head.py`, the detection row in `ingest_objects.py`, the read
  in `src/db/repos/item_records.py` under the same `with_masks` gate, `wire_record.py`, `_item_models.py`,
  `make contracts` for the API contract, `frontend/src/lib/types.ts`, `frontend/src/lib/api_cropMap.ts`,
  `frontend/src/lib/components/cropMeta/CropSourceContext.svelte`.
  Tests, red first: offline, a canned answer gives items whose stored `obb` has 8 values and whose class is a
  name. Database tier: the migration upgrades from the head and the round trip holds, and a 7-value array is
  refused by the check. Frontend: `npm run check`, and a unit test that an item with `obb_corners` yields one
  polygon shape.
- **Proof with the stack running.** A public aerial sample with the stage on: the crop page draws the rotated
  outline (viewed in a browser). The model answer inside the `native` bars on that sample (section I says the
  pinned ground photos may give nothing to compare).
- **Answers.** New fields only.

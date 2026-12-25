# Plan 34: every YOLO26 task in the Rust engine, and our kernels against TensorRT's list

> **Status:** plan, 25 Dec 2026, on the side branch `int/engine-speed` (worktree `.claude/worktrees/engine-speed`).
> It continues [plan 33](33_engine_speed_plan.md) and does not replace it. Nothing here is in a release. The release
> scope is frozen, so every item marked **product** stays on this branch until the owner says otherwise.
> Nothing was built, run or measured for this plan. Every name below was read in the code at `343e0b9a7c`.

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
compiling and without committing (plan 33 section 3). Its hand-back lists every file touched and every test as
"pending compile" or "owed to stage B".

**Figures.** No tracked file carries a paired figure of TensorRT against our kernels until licence record BL-1 is
closed and the owner approves (plan 05 section 5.6). Tracked files hold our own times, our own arithmetic and the
words "ahead" or "behind". Paired rows go to `.claude/work/engine_speed_private/` (git-excluded).

**Answers.** A card changes no answer unless it says so and names its accuracy bar. "Exact" means bytes, compared on
a card (plan 12 section 7, checklist item 3). No bar in `engine/kernels/tolerances.toml`,
`scripts/bench/parity_gates.json` or `contracts/json/precision_accuracy.json` is widened.

**Standards per kind of change.**

| Kind | Gates and rules |
|---|---|
| Rust | `cargo fmt`, clippy pedantic with `-D warnings`, `cargo doc`, `cargo test`, `cargo deny`, `cargo shear`. No `unwrap` or `expect` outside tests. Typed errors. `// SAFETY:` on every `unsafe`. `#[expect(.., reason)]`, never `#[allow]`. Crate edges follow `CRATE_DEPENDENCIES` in `scripts/codegen/check_layering.py`. A `pub` item named only by tests fails `check_rust_unused_pub.py` |
| Device tests | A test that needs a card goes in a NEW file under the crate's `tests/` folder. Every test there is `#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]`. Hook `check-device-tests` enforces this. Hook `check-test-skips` counts `#[ignore` in all other files against a baseline that only shrinks. A target that needs the `kernels` feature gets a `[[test]]` entry with `required-features` in the crate's `Cargo.toml` |
| No dead code | A replaced path is deleted in the same commit. A setting or a test arm does not outlive its test: the card names the commit that deletes it |
| Contracts | `make contracts` output is committed with the change. Hooks `api-contracts-drift`, the plan-build-cases check and `yolo-architectures-contract-drift` reject drift |
| Settings | A new `OP_*` variable is read once, has a row in `src/config/env_catalog.toml`, a docs line and a test for a malformed value (plan 33 section 3) |
| Class identity | The wire carries the head's class number. The name is joined from that model's own list. A number never crosses a model boundary (`12`, correctness note 1) |
| Fail closed | A stale table, a wrong card, an unknown task or an ambiguous state refuses the load. It never falls back in silence |
| File size | 1000 lines for code, 1500 for tests (`scripts/codegen/check_file_size.py`). Files near the cap that this plan touches: `FE/models/families.rs` 897, `NC/trunk/session.rs` 897, `FE/wire/plan.rs` 859, `src/domain/frame_engine_wire.py` 863. A lane that would pass the cap splits by concern first, as its own change |
| Kernels | One kernel lane at a time. Only that lane touches `engine/kernels/`, `engine/crates/gpu_kernels_ptx_*` and `GN/kernels/embedded.rs`. A lane commits source with `state = "source-only"`. The coordinator builds |

**Where wave 1 stands today.** `lane/speed-runtime`, `lane/speed-crops` and `lane/speed-admit` are committed on
their branches. `speed-ocr` and `speed-video` are uncommitted in their worktrees. `lane/speed-benchkit2` adds the
per-thread sampler and the judged compare to the kit. Section D lists the files they hold.

## B. Part 1: measurements that decide the order (stage B steps)

Each step is cheap. Each names what it decides. All use the judged compare of the kit (`report.py compare -a .. -b ..`,
from `lane/speed-benchkit2`): a gain counts only above twice the spread of the A legs. Order of legs is A, B, B, A.

**M1. The traced run: card work, gaps and host time for one call** (`11` row 3, `03` section E2).

- What exists: `scripts/bench/nsys_photo.py` runs the host binary `op-frame-engine` under `nsys profile` with
  `--trace=cuda,nvtx --cuda-graph-trace=node`, with `op-fe-loadgen` as the client. It writes three summary tables.
  It needs host binaries, because the engine image carries no `nsys`. `nsys` is on the host under the CUDA toolkit.
  The engine is always started as the profiler's child. A profiler is never attached to a live engine.
- What is missing: the split per model stream. Lane `fam-trace` (section C) writes `KIT/trace_split.py`.
- Commands, after the host build of stage B step 1:

```bash
.venv/bin/python scripts/bench/nsys_photo.py --engine-binary <build>/release/op-frame-engine \
    --loadgen-binary <build>/release/op-fe-loadgen --plan-file <plans>/library_full.json \
    --list <lists>/coco_0.3mp.txt --model-dir <models> --out-dir <out>/trace_full --in-flight 32 \
    --photos 2000 --duration 60 --name library_full_32
.venv/bin/python scripts/bench/engine_speed/trace_split.py <out>/trace_full/library_full_32.nsys-rep \
    --thread-prefix m --table
```

  Run it three times: `library_full` at 32 in flight, `only_ocr` at 32, `library_full` with the text branch removed.
- It decides: (a) card time near wall time for the text detector means the card is full, and `fam-trt-inflight`
  drops behind the kernel work. (b) Gaps between nodes mean other streams took turns: `fam-trt-inflight` and
  `fam-idle-batch` go first. (c) Time after the last node means the host: `fam-waits` and the read path go first.
  (d) The share of each kernel in a batch ranks the kernel lanes of section C group 6 (this is step S0 of plan 12
  and item `13:N2`, still owed).

**M2. Per-thread time.** `KIT/thread_time.py` of `lane/speed-benchkit2` already splits each thread into running,
waiting for a CPU and blocked. Use it in every row. It needs the thread names of lane `fam-waits`. It decides
`OP_FRAME_ENGINE_WAIT`: `block` becomes the default when CPU per photo falls and no row is slower beyond the spread,
at 1 and at 128 photos in flight.

**M3. The gate test** (`13:N0`). One image, two legs. The arm is the `test_arms` field of the tile table file (lane
`fam-tiles`).

```bash
scripts/bench/engine_speed/engine_up.sh up --env OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=rust \
    --env OP_FRAME_ENGINE_OCR_PRECISION=fp16 --env OP_FRAME_ENGINE_TILE_TABLE=<table with or without the arm>
# then the kit's only_ocr row at 1 and at 8 in flight on the 20 MP list of the baseline, legs A B B A
```

  Read `op_frame_engine_model_executor` first, to be sure our executor ran. It decides: text detector time per call
  falls beyond the spread with the gate apart: lane `fam-gate-apart` runs. No change: the joined gate stays and the
  arm is deleted. Bytes must be equal in both legs (the answers hash of `fam-loadgen`).

**M4. The tile test** (`12:Y1`, `13:N1`). No server needed for the first pass.

```bash
yolors tune <models>/yolo26_small_trt/1 --rule narrow --write <out>/narrow.json    # host only, no card
yolors bench <models>/yolo26_small_trt/1 --precision fp16 --batches 1,8,16 --inputs <pinned inputs> [--tiles <out>/narrow.json]
```

  Models: `yolo26_small_trt`, `yolov11_small_trt_end2end`, `yolo26_small_pose`, and SCRFD through
  `permodel_timing_device.rs` (`scrfd`). `--inputs` comes from `scripts/research/detector_speed/input_pin.py`. Legs
  A B B A in one sitting. Then the same through the engine with `OP_FRAME_ENGINE_TILE_TABLE` and
  `OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust`, plans `only_detect` and `only_pose` at 8 and 32 in flight.
  It decides: narrow wins at batch 8 and 16: lane `fam-tile-rule` runs and the sweep table becomes the product
  input. Wide wins: the rule stays and only the sweep table is added.

**M5. The sweep.** `yolors sweep <model>/1 --batches 1,8,16 --out <table>` (lane `fam-tiles`) for the three models
of M4, on each card model we serve (RTX A6000, RTX 3080 Ti). The card must be idle. It decides the table's rows.
Its acceptance: the swept table is no slower than the rule on every model and batch, beyond the spread.

**M6. Each engine at batch 1, 2, 4, 8** (`11` row 8). On an idle card: the ignored tests of
`engine/crates/frame_engine/tests/permodel_timing_device.rs` (`yolo_detector`, `plate_detector`, `scrfd`,
`arcface`, `pe_image_336`, `pe_crop_224`, `plate_reader`, `ocr_detector`, `ocr_recogniser`), with the batch plan
changed to 1, 2, 4, 8 (and 16 where the model's limit allows). Run them with the header command of that file. Also
read `op_frame_engine_model_batch_rows` from the full-plan row. It decides: the preferred sizes per model (a size
is kept when its time per row beats the next smaller one by more than the spread), the sizes `speed-contexts` of
plan 33 keeps, and whether batching is worth more code for that model at all.

**M7. Executors compared per model. Private rows only.** The same test file, with `yolo26_detector_native_only`
changed as `12` section B says: call `table` in place of `table_native`, batches 1, 8, 16. The rows are written to
`.claude/work/engine_speed_private/executor_rows.jsonl`. The tracked result table carries, per family, only the word
"TensorRT ahead", "ours ahead" or "within spread" and the batch range. No figure. It decides the verdicts of section F.

**M8. The single-task plans of file 12** ("The plans to measure", M1 to M5 there): `only_pose`, `detect_pose`,
`only_detect_yolo11`, `two_detectors`, `only_plate_reader`. Lane `fam-kitplans` adds them to `KIT/make_plans.py`.
Preload as file 12 gives it. They decide: the cost of pose beside the detector (and so the worth of `fam-one-canvas`),
the worth of `04:K2` (the YOLO11 tail), and the base row for every YOLO lane.

**M9. FP16 for the text networks on OUR executor** (`13:N4`). Repeat the method of file 10 with
`OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=rust` and `OP_FRAME_ENGINE_OCR_PRECISION=fp16`. It decides whether
`auto_fp32_reason` (`FE/models/rows_precision.rs`) may change. That is an owner decision (section F).

## C. Part 2: lanes that can be coded now, without compiling

Card format: plan 12 section 7 and `01_lane_cards.md`, with the eight-line checklist of plan 12. Every lane follows
plan 33 section 3. Sizes: S is under a day of one lane, M a few days, L more. Model for every lane: Sonnet, high
effort, unless the card says otherwise. "Kind" says engine work or product.

### Group 1: arms for the two suspected regressions

#### Tile table, sweep and the gate arm (`fam-tiles`)

- **Goal.** Our own detectors and pose stop losing time to a tile rule nobody measured.
- **Kind.** Engine work. **Base.** `int/engine-speed` now. **Size.** M.
- **Files.** `GN/net/tune.rs`, `NC/lower16.rs`, `Y/bin/yolors.rs`, `Y/exec/bench.rs`, `Y/exec/bench/card.rs`, a
  new `Y/exec/sweep.rs`, `engine/crates/yolors/tests/tune_layers.rs`, a new device test file
  `engine/crates/yolors/tests/device_tile_table_gpu.rs` with its `[[test]]` entry in `engine/crates/yolors/Cargo.toml`.
- **Not.** `FE/` (lane `fam-tiles-engine`), `engine/kernels/`, `fn wide_tile` and its two constants (lane `fam-tile-rule`).
- **Change.**
  1. *File format with a card.* Today `TuneTable::to_json` writes a bare array with no card, and nothing writes one.
     The new form is one object: `format` (2), `card` (device name and compute capability), `entries` (the same
     `{key, batch, tile}` rows), `test_arms` (a list of words, empty in a product file). `TuneTable` gains the card
     and `pub fn card(&self)`. `from_json` refuses an unknown `format`, an unknown tile name and an unknown arm with
     `TuneFileError`. The bare-array reader is deleted (no shim). Before adding a card type, read
     `RT/tune.rs` (`TuneKey`): reuse its device part if it can be used without the cuBLASLt version. If not, say so
     in the hand-back and add the small type in `tune.rs`.
  2. *The narrow rule as a named function.* Split `choose` into `fn narrow(key, batch) -> Tile` (today's body after
     the wide check, unchanged) and `choose` (wide, else narrow). No behaviour change.
  3. *`yolors tune`.* Add `--rule narrow` and `--write <file>`: the table of `narrow` for every `layer_keys` entry
     of the model and every `BatchBucket`. Host only. This option is temporary: lane `fam-tile-rule` or the
     coordinator deletes it when M4 is judged.
  4. *`yolors bench --tiles <file>`.* `card.rs:154` passes `TuneTable::new()` today. With the flag it passes the
     table read by `from_json`. A table whose card is not the running card refuses the run.
  5. *`yolors sweep <model> --batches <list> --out <file> [--merge <file>]`* (card only, feature `kernels`). For
     each `ConvKey` of the model and each `BatchBucket` named by `--batches`: build a one-convolution program of
     that key, capture it once per `Tile` in `Tile::ALL` that the layer can take, replay it `--samples` times after
     `--warmup`, take the median, record the fastest with `TuneTable::record`. The tests of
     `engine/crates/gpu_nn/tests/gpu/fusions.rs` already run one convolution on every tile: read how they build the
     program and force the tile, and use the same route. A tie inside the spread of two repeats keeps the rule's
     tile. The tool writes its timings to stdout and only tiles to the file.
  6. *The gate arm.* `TileChoice` (`NC/lower16.rs:32`) gains `fn joined_gate(&self) -> bool` with the default
     `true`. `Tiles<'a>` answers `false` when its table carries the arm word `gate_apart`. In `launches_fp16`'s loop
     (`lower16.rs:121`) a `Some(Fused::SeGate)` is treated as no fusion when `joined_gate()` is false, so
     `lower_step16` emits the three launches that still exist. This arm is temporary. It is deleted by
     `fam-gate-apart` or, when M3 shows no gain, by the coordinator in one commit that removes `joined_gate`, the
     arm word and `test_arms` handling of that word.
- **Tests.** Host, red first: a table round trip with its card. A bare array is refused. A table of another card is
  refused by `bench`. `narrow` equals today's `choose` below batch 8 for every fixture key. A lowering of a program
  with a squeeze-excite group has one launch fewer with the joined gate than with the arm (count of ops). Device
  (new file): YOLO tiny model rows are byte-identical with the rule, with the narrow table and with a table that
  forces each tile, at batch 1 and 8.
- **Proof in stage B.** M3, M4, M5. The existing byte test of the gate
  (`the_squeeze_excite_gate_is_the_pool_and_the_two_convolutions_bit_for_bit`) stays green.
- **Answers.** Same bytes (`tune.rs` header: the sum order is the same for every tile).

#### The engine reads the tile table (`fam-tiles-engine`)

- **Goal.** An install serves with the tiles measured on its card.
- **Kind.** Engine work, one new setting. **Base.** After wave 1 is merged (`speed-ocr` edits `FE/models/device.rs`).
  **Size.** S.
- **Files.** `FE/models/config.rs`, `FE/models/device.rs` (`CudaSessions::new`, the field `tiles`),
  `src/config/env_catalog.toml` and its generated pages, a new device test
  `engine/crates/frame_engine/tests/tile_table_device.rs`.
- **Change.** `OP_FRAME_ENGINE_TILE_TABLE` names a file. Empty means the rule. It is read once in
  `FE/models/config.rs` beside `OP_FRAME_ENGINE_EXECUTOR`. `CudaSessions::new` takes the table in place of
  `TuneTable::new()` (`device.rs:77`). A file that does not parse, or whose card is not the card the engine runs
  on, refuses the start with the reason. The engine logs the number of rows and the arms at start. `faces_rs`,
  `vit_rs` and `ppocr_rs` already receive the engine's table by reference, so they need no change.
- **Tests.** Host: a malformed path or file refuses the start. A table of another card refuses. Device: one detector
  call answers the same bytes with and without a table.
- **Proof in stage B.** M3 and M4 through the engine.
- **Answers.** Same bytes.
- **Not decided here.** Who writes the table on an install. Recommendation in section F.

#### After M3: the gate apart (`fam-gate-apart`), only if M3 confirms

- **Goal.** The text detector on our executor gets back the time it lost on 12 Dec.
- **Kind.** Engine work. **Base.** After M3. **Size.** S, then a kernel build in the kernel lane.
- **Change, step 1 (Rust only).** Delete `Fused::SeGate`, its arm in `launches_fp16`, `gate_op` (`NC/fused_ops.rs:73`),
  `Op::SeGate16`, the launcher `se_gate` (`GN/kernels/convmma.rs:541`), the arm of `fam-tiles` and the device test
  of the joined gate. The lowering then always emits the average (`ocr16_gpool_f16`, one block per 32 channels), the
  two convolutions and the scale. The kernel entry `convmma_se_gate_f16` stays in the PTX until step 2, because only
  the kernel lane may change a kernel area. This is the one leftover this plan tolerates, and step 2 removes it.
- **Change, step 2 (kernel lane `fam-k-gate`, section C group 6).** A new entry that joins only the two small
  products and the sigmoid after the separate average. The old entry is removed from `K/convmma/se_gate.rs` and
  `engine/kernels/manifest.toml` in the same build. Then load several values per turn in the average (`11` row 9).
- **Answers.** Same bytes. The device test compares the new joined pair with the two launches.

#### After M4: the tile rule (`fam-tile-rule`), only if M4 says the wide tiles lose

- **Goal.** A card with no measured row still gets a tile that keeps its tensor cores fed.
- **Kind.** Engine work. **Base.** After M4 and `fam-tiles`. **Size.** S.
- **Change.** In `GN/net/tune.rs`: `wide_tile` offers a 128-row tile only when at least two of its blocks fit into
  one SM's shared memory. The bytes of a tile are `stages * (bm + bn) * 32 * 2` (`tile_shared_bytes` in
  `K/convmma/mod.rs`, mirrored from `Tile::stages()`). The limit comes from the table's card: 100 KB for compute
  capability 8.6 and 8.9, 164 KB for 8.0 (`13` section 5.2, source C3). A table with no card (tests) uses 100 KB.
  On our cards this leaves 128 x 64 and removes 128 x 128 and 128 x 256 from the rule. A measured row still wins
  over the rule. `WIDE_FROM_BATCH` keeps its value unless M4 shows another start. The comment "unmeasured" is
  replaced by the date and the row of the measurement. Delete `--rule narrow` of `yolors tune`.
- **Tests.** Host: for each tile the count per SM at 100 KB and 164 KB equals the table of `13` section 5.2. A key
  that picked 128 x 128 now picks a 64-row tile at 100 KB.
- **Answers.** Same bytes.
- **Only if large tiles still lose after this:** a 128 x 128 tile with 8 warps and 3 stages (48 KB), in the kernel lane.

### Group 2: waits and names

#### Waits and thread names (`fam-waits`)

- **Goal.** A thread that waits for the card sleeps when asked to, and every runner thread can be told apart.
- **Kind.** Engine work. **Base.** After wave 1 is merged (it builds on `speed-runtime` and touches files of
  `speed-video`). **Size.** M.
- **Files.** `engine/crates/gpu_frame/src/cuda/wait_mode.rs`, `engine/crates/gpu_frame/src/cuda/event.rs`,
  `RT/cuda.rs`, `RT/runner.rs`, `RT/staging.rs`, `engine/crates/gpu_video/src/session.rs`,
  `NC/run/rows_read.rs`, `NC/run/readback.rs`, `engine/crates/frame_engine/tests/wait_mode_device.rs`.
- **Change.**
  1. *Three events follow the setting* (`11` row 5). `OP_FRAME_ENGINE_WAIT=block` sets only the context flag today.
     The events made at `RT/cuda.rs:231` (`new_event(None)`), `gpu_frame/src/cuda/event.rs:59`
     (`CU_EVENT_DISABLE_TIMING`) and `gpu_video/src/session.rs:548` add `CU_EVENT_BLOCKING_SYNC` when the mode is
     `block`. `auto` and `spin` keep today's flags. `gpu_runtime` may not depend on `gpu_frame`
     (`CRATE_DEPENDENCIES`), so the mode reaches `RT/cuda.rs` as a value given to `CudaDevice` when it is built. The
     lane reads how `CudaDevice` is built in `FE/engine/mod.rs` and passes the mode there. If the type must be
     shared, it moves to `gpu_ctx_gate`, which both crates already depend on, and `gpu_frame` re-exports it.
  2. *Thread names* (`11` row 2). `RT/runner.rs:274` names a thread `gpu-model-<model>`. Linux keeps 15 characters,
     so the two text networks share a name. New form: `m<NN>-<first 11 characters of the model>`, `NN` the load
     order. The mapping is logged once per model at load.
  3. *A wait counter per call* (`11` row 6). `TransferSink` (`RT/staging.rs:48`) gains `fn stream_wait(&self)`.
     Every `stream.synchronize()` and event wait in `NC/run/rows_read.rs` and `NC/run/readback.rs` calls it. No
     new metric family: the count is read by tests through the sink.
- **Tests.** Host: the name of a 30-character model is 15 characters and two models differ. Device
  (`wait_mode_device.rs`, extended): in `block` mode an event wait returns after its writer (order, not time), with
  the held-back writer of `engine/crates/gpu_nn/tests/session_streams.rs` (`hold_back`). A detector call on the
  `rust` executor counts exactly one wait.
- **Proof in stage B.** M2: CPU per photo and the blocked share of the runner threads, `block` against `spin`.
- **Answers.** None change.

### Group 3: two TensorRT batches in flight

#### Two TensorRT batches in flight (`fam-trt-inflight`)

This is `speed-trt-inflight` of plan 33 wave 2, carded here. It keeps its place as the first lane of wave 2
**unless** M1 shows card time near wall time for the paced model, in which case it moves behind the kernel lanes.

- **Goal.** On the default executor the card has the next batch queued while the host reads the last one.
- **Kind.** Engine work. **Base.** After wave 1 and `fam-waits`. **Size.** L. Opus reviews before merge.
- **Files.** `NC/graph/launch.rs`, a new `NC/trunk/launch.rs` (`session.rs` is at 897 lines), `NC/trunk/session.rs`
  (only the fields the new file needs), `FE/models/trt/detect.rs`, `FE/models/trt/faces.rs`,
  `FE/models/trt/embed.rs`, `FE/models/trt/range.rs`, a new device test file
  `engine/crates/gpu_nn/tests/trunk_launch_streams.rs` with its `[[test]]` entry.
- **Change.** Follow `04:K9` and `03:R3`. One stream, depth two, no second context (`11` row 4).
  1. Move the pinned blocks and `Launched` of `NC/graph/launch.rs` behind both session kinds.
  2. `TrunkSession` gains `launch_from_device`, `launch_compact_from_device` and their `wait_*` twins. A launch
     queues the input copy, the graph and the pinned copy out on the one stream, records an event and returns.
  3. A replayed graph writes to fixed addresses. So the copy out, the guard flags included, is queued on the same
     stream before the next replay (`11` row 4). An image over the compact cap follows the re-stage rule of
     `launch.rs` (`restage`).
  4. `DetectRun::launch` and `finish` for the TensorRT detector, `RowsRun::launch_rows`, `finish_rows`,
     `launch_compact`, `finish_compact` for faces and rows, then the embedders. The text networks come last and
     only after `speed-ocr` is merged.
  5. Free a pinned block only after the copy that reads it.
- **Tests.** Device, in the new file, with the held-back writer: two batches with different inputs and different
  suppression rows answer as two separate runs. A flagged image in the first batch only. An over-cap image in the
  first batch. A failed launch leaves the stream idle before the slot is released. Exactly one wait per call
  (the counter of `fam-waits`). No test asserts a duration.
- **Proof in stage B.** Bytes equal to the blocking path on the goldens. Rows `only_detect`, `only_faces`,
  `library_full` at 32 and 128 in flight.
- **Answers.** Same bytes.

### Group 4: the YOLO26 family, engine work

What is true today: the heads, the kernels and the host references of all five tasks exist in `yolors` and
`gpu_nn`. The engine refuses segment, oriented boxes and classify in `RowKind::of` (`FE/models/yolo.rs:83`). Pose
serves on our executor only. A model's answer leaves the model layer as the tensor `output0`, FP32,
`[n, 300, width]` (`YoloForward::answer`).

**How an engine-side task is reachable without a plan branch.** The engine serves every model with a
`models/<name>/config.pbtxt` as a plain tensor model (`ModelInfer`, `FE/front/tensor.rs`). The table is
`tensor_models` of `contracts/json/frame_engine_v1.json`, generated from those configs. So each "at load" card
below adds the model's serving config and a tensor-route test. That is its smallest caller. The config ships no
weights: the name joins `USER_SUPPLIED` (`FE/models/trt/needed.rs:252`) until a recipe exists (group 5).

**The answer tensors, designed once.**

| Task | Model answer (`ModelInfer`) | Bytes per image | Why |
|---|---|---|---|
| Classify | `output0` FP32 `[n, classes]`: the probability of each class, in the head's order, without the padding to a multiple of four | 4 x classes (4 KB for 1,000) | The head already gives probabilities (`Classification::from_padded`). The top-k is a caller's choice, so the model answers all of them |
| Oriented boxes | `output0` FP32 `[n, 300, 7]`: `cx, cy, w, h, score, class, angle`, in letterboxed input pixels, zero padded | 8.4 KB | The width the head and `OrientedDetections::from_rows` already use. No new kernel |
| Segment | `output0` FP32 `[n, 300, 6]` as a detector, and `masks` UINT8 `[n, 300, 3200]`: one 160 x 160 grid of bits per row, laid over the row's own box, zero for padding rows | 7.2 KB plus 3,200 per kept row computed (960 KB as the padded tensor) | See "the mask form" below |
| Pose | unchanged: `output0` FP32 `[n, 300, 57]` | 68.4 KB | |

**The mask form** (`12:Y3`). Today each of 300 rows carries a mask at input size, a byte a pixel, packed four to a
word: 409,600 bytes a row and 122.9 MB an image. The new form:

- **A grid over the box, not over the image.** Each kept row gets `MASK_GRID x MASK_GRID` bits, `MASK_GRID = 160`.
  Cell `(i, j)` is sampled at the point `x = x1 + (j + 0.5) * (x2 - x1) / 160`, `y = y1 + (i + 0.5) * (y2 - y1) / 160`
  of the row's box in input pixels. The value is the bilinear sample of the mask logits at that point, with
  Ultralytics' half-pixel rule (`K/yolo/masks.rs` header), compared with zero. Bits are packed least significant
  first, row by row: 3,200 bytes.
- **Why 160.** The prototypes of a 640 input are 160 x 160. A grid of 160 over any box is never coarser than the
  prototypes themselves. A small object gets the refinement that Ultralytics gets from its upsample to input size.
- **Why over the box.** The letterbox is one scale and one offset, so a position inside the box is the same fraction
  of the box in photo pixels. The undo for a mask is then the undo of its box, which exists. No half-pixel rule is
  left to the caller (`12`, correctness note 2).
- **Kept rows only.** YOLO26's rows are all real candidates and the host thins them (`narrowed`, `one_per_object`).
  So the pass has two parts. Part one is the captured graph up to rows with coefficients, `[300][6 + nm]`, read to
  the host (45.6 KB at `nm` 32). The host narrows. Part two is one launch outside the graph for the kept
  `(image, rank)` pairs only. A segment session therefore runs each batch to its end (`DetectRun::launch` keeps its
  default), because the prototypes live in the arena and a second batch would overwrite them.
- **No logits buffer.** One thread per output byte computes its eight cells straight from the coefficients and four
  prototype texels each. The 30.7 MB of logits per image go away.
- **Answers change:** yes against Ultralytics' full-size mask. **Bar:** COCO val2017 mask AP of the grid form keeps
  0.99 of the AP of the full-size form from the same weights (the 0.99 rule of `contracts/json/precision_accuracy.json`),
  and the mean overlap per object is reported with its worst decile.
- Polygons are made by the caller from the grid. The engine may not depend on `op_segment` (layering), so the
  polygon step is part of the product route (group 5).

#### FP16 proof for the four tasks (`fam-task-fp16`)

- **Goal.** Pose, which serves at FP16 today, and the three tasks to come are proven at the precision they run at (`12:Y4`).
- **Kind.** Engine work, tests only. **Base.** Now. **Size.** S to M.
- **Files.** New `engine/crates/yolors/tests/device_tasks_fp16_gpu.rs` and its `[[test]]` entry in
  `engine/crates/yolors/Cargo.toml`, `scripts/native_parity/real_models.toml`, and the judge
  `scripts/native_parity/real_compare.py` only if it lacks the two tasks.
- **Change.** (1) For the eight tiny fixtures (`tiny_pose26`, `tiny_pose11`, `tiny_seg26`, `tiny_seg11`,
  `tiny_obb26`, `tiny_obb11`, `tiny_cls26`, `tiny_cls11`): the FP16 device answer equals the host FP16 answer and
  is the same for an image alone and in a batch. Copy the form of
  `the_fp16_device_rows_are_the_host_fp16_rows_and_batch_invariant` (`device_gpu.rs:212`). (2) Real-weight rows
  `yolo26s-obb` and `yolo26s-cls` beside `yolo26s-pose`, with `OP_REAL_FP16=1` on all four task rows. Whether
  `real_compare.py yolo --task` knows `obb` and `classify` was not determined: the lane reads it and adds the two
  judges with the bars of the `native` profile if they are missing. The source weights are public Ultralytics
  files. They are named in the row and fetched by the coordinator, not by the lane.
- **Tests.** The file is the test. Red first is not possible without a card: the lane states that in its hand-back
  and the coordinator sees each test fail once in stage B with a planted fault (one wrong bit in the host reference).
- **Proof in stage B.** The device step and tier `native-parity-real`. COCO key-point accuracy at FP16 against FP32
  for `yolo26_small_pose`: the bar is 0.99 of the FP32 score, entered as a new row of
  `contracts/json/precision_accuracy.json` by the coordinator.
- **Answers.** None change.

#### One canvas per distinct input (`fam-one-canvas`)

This takes the first item of `speed-small` of plan 33 wave 2 (`12:Y5` = `05:F15` = `01:P12`). `speed-small` keeps its
other items.

- **Goal.** A photo with a detector and pose makes one letterbox, not two.
- **Kind.** Engine work. **Base.** Now (`FE/photo/rounds.rs` is in no wave 1 lane). **Size.** S.
- **Files.** `FE/photo/rounds.rs`, its tests, a new device test `engine/crates/frame_engine/tests/shared_canvas_device.rs`.
- **Change.** In `stage_round1` the canvases of the detector (`:113`), each later detector (`:120`) and pose
  (`:130`) are made by `detect::canvas` and `pose::canvas` with the same four inputs. Key each by
  `(input_size, letterbox_fill)`. Make the first of a key and let the later calls of that key take a clone of its
  input range. The handoff of a shared range to two model calls must keep the range alive until both have
  consumed it: read `Handoff` and `Consumed` in `FE/models/job.rs` before coding, and stop and report if one range
  cannot have two readers.
- **Tests.** Host (fake device): a plan with a detector and pose of equal size makes one resample. Unequal fill
  makes two. Device: the bytes both models receive equal the bytes of two separate canvases (review problem B22).
- **Proof in stage B.** Row `detect_pose` against `only_detect` plus `only_pose`.
- **Answers.** Same bytes.

#### Classify at load (`fam-classify`)

- **Goal.** A classifier, the task the owner named a use for, can be loaded and called.
- **Kind.** Engine work. Reachable through the tensor route. **Base.** Now, rebased on merged wave 1 before its
  compile. **Size.** M.
- **Files.** `FE/models/yolo.rs`, `FE/models/families.rs` (`fn yolo`, `:483`), `FE/models/executor.rs`,
  `FE/models/executor/sessions.rs` (`place_yolo`), `FE/models/trt/needed.rs`, `FE/video/models.rs` (text only),
  `models/yolo26_small_cls/config.pbtxt` (new), `engine/crates/frame_engine/tests/repository_configs.rs`, a new
  `FE/models/yolo/tests_tasks.rs`, a new device test `engine/crates/frame_engine/tests/yolo_tasks_device.rs`,
  `Y/lib.rs` (the stale doc line that says some heads are refused), `contracts/` regenerated.
- **Not.** `FE/models/device.rs`, `FE/models/tests.rs`, `FE/branches/` (wave 1 and group 5).
- **Change.**
  1. `RowKind` gains `Classes { classes: usize }`. `RowKind::of` accepts `Task::Classify`. `row_width` is not used
     for it: `YoloForward::answer` emits `fp32("output0", [n, classes])` from `Answer::classes()`.
  2. `narrowed` loses its `_ => {}` arm (`12:Y13`). For a classifier a call that sets any suppression field is
     refused with `Fault::Refused` and the text "a classifier has no boxes to suppress". Write the `match` over
     every `Answer` variant.
  3. `has_tensorrt_form(task)` becomes true only for `Task::Detect` (`12:Y13`: it is true for segment, oriented and
     classify today, which would request an engine the export refuses). `FE/models/trt/needed.rs:140` and
     `place_yolo` read it as before.
  4. `Reason::PoseHead` (label `pose_head`) is renamed once to `Reason::TaskHead`, label `task_head`: a task whose
     head has no TensorRT form yet. The metric label golden and the docs page that list the label change in the
     same commit. Lane `fam-roles` shrinks the set of tasks behind it. No later lane renames it again.
  5. Input: Ultralytics classifies a centre crop of the resized photo, not a letterbox. The engine's tensor route
     takes the caller's planar UINT8 tensor as it is, so the model layer needs nothing. Which frame or crop recipe
     of the contract (`frame_recipes`, `crop_recipes`) equals Ultralytics' `classify_transforms` at the pinned
     version 8.4.220 was not determined. The lane reads both and writes the answer into its hand-back. It is needed
     by the product route, not by this card.
  6. `models/yolo26_small_cls/config.pbtxt`: input `images` UINT8 `[3, 224, 224]`, output `output0` FP32 `[1000]`,
     `max_batch_size` 32, preferred size 8, delay 5000 microseconds. The name joins `USER_SUPPLIED`.
- **Tests.** Host, red first: a classify manifest (fixture `tiny_cls26`) builds a `YoloBuilder`. A call with `conf`
  set is refused. The answer has `classes` values per row. `has_tensorrt_form` is false for the four tasks. The
  repository test reads the new config. Device: `tiny_cls26` and `tiny_cls11` through the engine's model layer
  answer the host reference, FP32 and FP16.
- **Proof in stage B.** The device file. `make contracts-check`.
- **Answers.** New answers only. Class identity: the tensor is in the head's order, and the caller joins names from
  this model's manifest `class_names`.

#### Oriented boxes at load (`fam-obb`)

- **Goal.** A rotated-box model can be loaded and called.
- **Kind.** Engine work. Reachable through the tensor route. **Base.** After `fam-classify`, in the same worktree
  (same files). **Size.** M.
- **Files.** As `fam-classify`, plus `models/yolo26_small_obb/config.pbtxt` (input `[3, 1024, 1024]`, the size the
  published models use, output `[300, 7]`, `max_batch_size` 4) and a new `FE/models/yolo/oriented.rs`.
- **Change.**
  1. `RowKind::Oriented`, `row_width` 7. `pack_kind` writes `cx, cy, w, h, score, class, angle` per row, zero padded.
  2. `narrowed` for `Answer::Oriented`: `conf` and `max_det` apply. The repeat pass (`one_per_object`) is **not**
     applied: it measures the overlap of upright boxes. A rotated repeat rule waits for a measured need. The doc
     comment says so.
  3. *The angle rule*, in `oriented.rs`, applied when the row is packed: the box is canonical when `w >= h` and
     `0 <= angle < pi`. If `h > w`, swap them and add `pi / 2`. Then reduce the angle modulo `pi`. YOLO11 gives
     -45 to 135 degrees and YOLO26 gives a raw number (`12`, correctness note 3), so both families answer one form.
     A box and its half turn are the same box, so nothing is lost.
  4. *The letterbox undo for a rotated box*, as a pure function in `oriented.rs` for the product route and tested
     here: centre minus the pad, divided by the scale. Width and height divided by the scale. Angle unchanged,
     because the letterbox scales both axes equally. No clamp: a clamped rotated box is no longer a box. The answer
     stays in pixels, since a rotated box cannot be normalised per axis without changing its angle.
- **Tests.** Host, red first: the angle rule on boxes at 0, 89, 91, 179, 181 and -30 degrees, and with `h > w`. The
  corners of a box are the same set before and after the rule. The undo of a box in a letterboxed 640 x 480 photo.
  Device: `tiny_obb26` and `tiny_obb11` answer the host reference up to the rule.
- **Proof in stage B.** The device file and the real-weight row of `fam-task-fp16`.
- **Answers.** New answers only.
- **Known limit.** The rotated NMS of YOLO11 compares every anchor with every other (`12:Y10`), 21,504 anchors at
  1024. It is correct and slow. It is fixed only if a YOLO11 oriented model is served.

#### General map roles, pose first (`fam-roles`)

- **Goal.** Pose, and after it the other tasks, can run their networks on TensorRT (`12:Y2`).
- **Kind.** Engine work. The engine build is wave 4 of plan 33. **Base.** After `fam-obb` (same files in
  `FE/models/`). The export half is file-disjoint and can be written now. **Size.** M.
- **Files, Rust.** `FE/models/trt/detect.rs` (`roles_of`, `weightless`, `DetectorTails::of`, `check_levels`),
  `FE/models/trt/trunk.rs` only if `RoleMaps` needs it, `FE/models/yolo.rs` (`has_tensorrt_form`),
  `FE/models/trt/needed.rs`, `Y/arch/tail.rs`, `engine/crates/yolors/tests/tail.rs`.
- **Files, export.** `export/trt/sources/yolo.py` (`DETECT_HEADS`, `SIGMOID_ROLES`, `cut_map`, `prepare`,
  `prove_identity`), its tests under `tests/export/`.
- **Change.**
  1. *Roles as a table.* `roles_of` returns one `(role, buffer)` per map the tail is fed, named by the step that
     reads it: `box` (`Dfl.src`, `BoxDecode.dist`, `Decode.boxes`), `cls` (`Decode.cls`, `Nms.cls`), `kpt` (the
     source of `Step::Keypoints`), `angle` (the angle source of `Step::ObbDecode`), `coef` (`RowsExtra.extra` of a
     segment head), `proto` (`Masks.protos`). A fed map that no rule names is an error that prints the buffer. The
     check "exactly two maps" is replaced by "exactly the roles of this task". `engine.json` already carries a
     `role` string per output (`OutputRecord`), so the file format does not change.
  2. `DetectorTails::of` accepts `Task::Pose`. `has_tensorrt_form` becomes true for pose.
  3. *Export.* `cut_map` cuts per head type: `Detect` gives `box` and `cls`, `Pose` and `Pose26` add `kpt`. The
     cut of a detector must stay byte-identical: the engine key digests `onnx_sha256` (`export/trt/engine_key.py`),
     so an equal ONNX means no rebuild on any install. A test pins the ONNX hash of the detect fixture before and
     after.
  4. *Not in this card:* `angle`, `coef`, `proto` and `logits` in the export. They are the card "TensorRT forms of
     the other tasks" below. `weightless` keeps refusing `Step::Linear`.
- **Tests.** Host, red first: `roles_of` on the pose tail names three roles. On a tail with an unnamed fed map it
  errors. The host runner on trunk steps plus the lowered pose tail equals the full program bit for bit (the rule
  of plan 09 section 3.2, test file `tail.rs`). Python: `cut_map` of a pose spec has three roles. The detect
  fixture's ONNX hash is unchanged.
- **Proof in stage B.** Wave 4: the pose engine builds. Device: pose rows on TensorRT against our executor inside
  the bar of the precision. Key-point accuracy at FP16 (the row of `fam-task-fp16`) before `auto` may pick it.
- **Answers.** Last digits for pose when TensorRT serves it. Bar: the key-point row above.

#### The mask grid and segment at load (`fam-masks`, then `fam-segment`)

- **Goal.** A segmentation model answers kilobytes, not 123 MB, and can be loaded.
- **Kind.** Engine work with one kernel. **Base.** `fam-masks` is the kernel lane's second job (group 6).
  `fam-segment` follows `fam-obb` and `fam-masks`. **Size.** L together.
- **Files, `fam-masks`.** `K/yolo/masks.rs`, `engine/kernels/manifest.toml`, `engine/kernels/tolerances.toml`,
  `GN/reference/segpose.rs`, `GN/net/segpose.rs` (`Masks`), `GN/kernels/yolo/` (the launcher),
  `NC/segpose.rs` (`run_masks`), `Y/heads/segment.rs`, `Y/detections.rs`, `engine/crates/yolors/tests/segpose_heads.rs`.
- **Change, `fam-masks`.**
  1. New kernel entry `yolo_mask_grid_u8(protos, rows, pairs, out, ...)`: one thread per output byte of a kept
     `(image, rank)` pair, as "the mask form" above. Sums run over the prototype channel ascending, then the four
     taps in a fixed order, so the host reference can be exact.
  2. The host reference in `GN/reference/segpose.rs` is written first and its bytes for the two tiny fixtures are
     committed before the kernel is built (`11`, "reference bytes committed first").
  3. `Step::Masks` leaves the captured program. The segment head's program ends at the rows with coefficients.
     `Masks::words`, `yolo_mask_logits_f32`, `yolo_masks_f32`, the `logits` buffer and `unpack` are deleted in the
     same change. `SegmentedDetection.mask` becomes the 3,200 packed bytes, and `Segmentations.mask_hw` becomes the
     grid size.
  4. The device session gains the second part: `masks_for(pairs)`, which returns one 3,200-byte mask per pair from one launch and one read.
- **Change, `fam-segment`.** `RowKind::Segmented`. `YoloForward::answer` emits `output0` `[n, 300, 6]` and `masks`
  UINT8 `[n, 300, 3200]`. `narrowed` applies `keep_asked` to segment rows before part two runs, so masks are made
  for kept rows only. `models/yolo26_small_seg/config.pbtxt` with both outputs, `max_batch_size` 8. The existing
  real-weight row `yolo26s-segment` is re-judged with the new form.
- **Tests.** Host, red first: the reference grid of a synthetic prototype (a disc) has the disc's bits. A box at the
  image edge. An empty mask. The planted-fault rule: the test must fail by a clear margin when one tap weight is
  wrong, run with the compiler cache off. Device: the kernel's bytes equal the reference bytes (class `exact`).
- **Proof in stage B.** The bar of "the mask form". Arena bytes of a segment session at batch 8 are reported.
- **Answers.** Change against the old parity form, which no request could reach. Bar as stated.
- **Known open miss** carried over: at score 0.05 the segment boxes and scores of the real model were just over the
  FP32 bars (`02_sources.md`, cited in `12` section A). The lane does not widen a bar. It reports the row.

#### TensorRT forms of the other tasks (`fam-roles-tasks`)

After `fam-roles`, in the wave 4 batch. Small each, segment excepted.

| Task | Rust | Export | Note |
|---|---|---|---|
| Oriented | `DetectorTails::of` accepts `Task::Obb` with role `angle` | `OBB`, `OBB26` add `angle` | Our decode is ready (`13` section 6) |
| Classify | The cut moves behind the linear layer: role `logits`, tail is the softmax. `weightless` then never sees `Step::Linear` for this task | `Classify` head cut after its linear layer | `13` section 6 says start on ours, since it needs no engine |
| Segment | Roles `coef` and `proto`. The graph ends at rows with coefficients, as on our executor, and the mask launch is the same kernel | `Segment`, `Segment26` add `coef` and `proto` | Only after `fam-segment` is proven |

### Group 5: the YOLO26 family, product routes (wait for the owner)

Every item here is **new product behaviour**. It may be coded on this branch. It enters no release without the
owner's word. None is needed for reachability of group 4, which uses the tensor route.

**What exists already.** Storage: `mask_polygon` on items (`src/db/models/items.py:95`), `keypoints` beside it.
Screens: Cropwright draws mask polygons (`frontend/src/lib/components/cropMeta/CropSourceContext.svelte`) and
skeletons (`frontend/src/lib/pose/skeleton.ts`). Nothing stores or draws a rotated box: no `angle` column or wire
field exists, and the dataset importers reduce a rotated box to its upright box. No crop-classifier result has a
place. `MODEL_TASKS` in `src/domain/model_families.py:51` lacks `pose` and `obb`, and `SERVED_TASKS` is `detect`
only (uploads of other tasks answer `task_not_served`).

One card per task, same shape. Order recommended: classify, segment, oriented (section F).

| Step | Files | Classify (`fam-route-classify`) | Segment (`fam-route-segment`) | Oriented (`fam-route-obb`) |
|---|---|---|---|---|
| Engine branch | new `FE/branches/<task>.rs`, `FE/branches/mod.rs` (`BUILT`), `FE/wire/plan.rs` (`EnginePlan`, `TOP_FIELDS`, `check_dependencies`), `FE/wire/plan/detectors.rs`, `FE/photo/rounds.rs` | `classify`: runs the classifier on the frame or on each detected box's crop | `segment`: as `pose`, a canvas and one call | `obb`: as `pose` |
| Plan field | same | `classifier: {model, input_size, on: "frame" or "crops", top_k}` | `segment: {model, input_size, letterbox_fill, suppression}` | `obb: {...}` the same four |
| Answer tensors | `scripts/codegen/frame_engine_contract.py` (`SHAPES`), `src/domain/frame_engine_outputs.py` | `cls_top_classes` INT32 `[m, k]`, `cls_top_scores` FP32 `[m, k]`, `m` = 1 or the box count | `seg_boxes` FP32 `[n, 4]` normalised, `seg_scores`, `seg_classes`, `seg_mask_rects` FP32 `[n, 4]` (the box before clamping, which the grid lies over), `seg_masks` UINT8 `[n, 3200]` | `obb_boxes` FP32 `[n, 5]` in photo pixels with the canonical angle, `obb_scores`, `obb_classes` |
| Rust client | `engine/crates/op_engine_client/src/plan/mod.rs` (`Branch`, `EnginePlan`), `answer/outputs.rs`, `answer/mod.rs` | `Classes` | `Segments` | `Oriented` |
| Python | `src/domain/frame_engine_wire.py`, `frame_engine_detectors.py`, `frame_engine_outputs.py`, `src/domain/processing_plan.py`, `src/services/engine_inference.py` (a `*_spec` beside `pose_spec`), `src/clients/frame_engine.py` | | polygons from the grid into `mask_polygon` | |
| Contract | `make contracts`, the plan-case files, `FE/wire/contract.rs` test (output and branch counts) | | | |
| Model recipe | `export/model_sources.py` (`Recipe`), remove the name from `USER_SUPPLIED` | `yolo26s-cls.pt` | `yolo26s-seg.pt` | `yolo26s-obb.pt` |
| Storage and screen | new work | a result place for crop classes, and training from the user's labels (`12` item 11: large) | exists | a migration and a drawing (`12` item 13: large) |
| Upload and train | `SERVED_TASKS`, `MODEL_TASKS`, trainer promotion | | | |

Size per task: M for branch, wire and clients. Storage, screens and training are separate plans.

### Group 6: kernel work left after plan 12

**What can be written blind, honestly.** The Rust source of a kernel, its launcher, its host reference in
`GN/reference/`, its host tests, its `manifest.toml` row with `state = "source-only"` and its `tolerances.toml` row
can be written now. What cannot: whether cuda-oxide compiles it, its PTX, its registers and stack, and its speed.
A kernel written blind often needs a fix pass in the builder (`11`, kernel traps). So each kernel card budgets one.

**Rules for every kernel lane** (`11` and plan 12 section 7).

- One kernel lane at a time, in the order below, because a shared file changes every kernel's hash.
- Reference bytes are committed before the kernel is built.
- Each kernel test fails by a clear margin on a planted fault, checked once with the compiler cache off.
- Build: `docker/kernel-builder/run.sh build <area>`, then `docker/kernel-builder/run.sh check --rebuild`, by the
  coordinator in stage B.
- Briefs carry the traps of file 11: never pass a written buffer as a plain slice, `max` and `min` differ on
  signed zero, a grid is limited to 65,535 per axis, load 16 bytes at once where aligned.

#### Stack lint and bank test (`fam-ptx-lint`)

- **Goal.** A kernel that spills to stack memory or clashes on shared-memory banks is caught at the gate, not in a
  trace. **Kind.** Engine tooling. **Base.** Now. **Size.** S.
- **Files.** `engine/xtask/src/kernels/ptx_lint.rs`, `engine/xtask/src/kernels/check.rs`, a new allow-list file
  `engine/kernels/stack_allowed.toml`, a new host test `engine/crates/gpu_nn/tests/shared_banks.rs`.
- **Change.** (1) `problems(file, ptx)` gains a rule: an entry whose PTX declares local stack memory (the
  `__local_depot` declaration) fails unless its name is in the allow-list with a reason. The lane seeds the list
  from a text scan of the committed PTX (`rg -c __local_depot engine/crates/gpu_kernels_ptx_*`), so the first run is
  green and the list only shrinks. (2) The bank test: for each kernel with a shared array, a host function mirrors
  its index rule and asserts that the 32 reads of one warp in one step fall in 32 different banks (index modulo 32
  words). Start with the tile layout of `K/convmma/conv_mma.rs`. Where its swizzle lives was not determined: the
  lane reads the file and mirrors it in the test.
- **Tests.** Host, red first: a PTX fixture with a depot fails. A layout with two reads in one bank fails.
- **Answers.** None.

#### The kernel lanes, in order

| Order | Lane | What | Sources | Starts when | Answers | Size |
|---|---|---|---|---|---|---|
| 1 | `fam-k-norm` | Arg-max with one thread per row for few classes, the one-class skip, and the class-score part of the finite guard folded in. Area `norm` | `04:K1`, `04:K4`, `12:Y6` | Source now. This is plan 33 wave 3's first item | Exact: byte equality of `index` and `value` with the old entry on ties, signed zeros, NaN rows | M |
| 2 | `fam-masks` | The mask grid. Area `yolo` | `12:Y3`, `04:R7` | Source now | See its card | M |
| 3 | `fam-k-gate` | The two small products joined after a separate average, several values per turn in the average. Area `convmma`, `ocr16` | `13:N0`, `11` row 9 | Only if M3 confirms | Exact | S |
| 4 | `fam-k-epilogue` | Unroll the convolution's last loop. An activation per channel range, then all three SCRFD heads in one launch. Area `convmma` | `13:N7` = `04:R5`, `13:N8` | After M1. Count local-memory loads first (`fam-ptx-lint` shows them) | Exact | S to M |
| 5 | `fam-k-yolo11-tail` | Score first, decode late, suppress over a compact list. Late key-point decode. Area `yolo` | `04:K2`, `12:Y7`, `12:Y9` | Only if M8's `only_detect_yolo11` trace puts the tail above 5 % of a batch | Same rows by design, ties included | L |
| 6 | `fam-k-staged` | Staged layer norm, depthwise and pooling. Area `norm`, `common` | `13:N6`, `04:R3`, `04:R4` | Only if M1 shows them above 2 % | Exact where the sum order is kept | M |
| 7 | `fam-k-gelu` | Exact GELU inside the convolution for the text detector, layer norm joined with rotary (card K3 of plan 12, which is not built) | `13:N5`, `04:R6` | Only if M3, M9 and the verdict keep our executor in play for text | Slight change. Bar: the box bar of plan 12 | M |

Plan 33 wave 3 also lists `04:K5` (video letterbox) and the CUDA C items. They stay there. The 128 x 128 tile with
8 warps joins lane 4 only if `fam-tile-rule` leaves a gap.

**Rust only, no kernel build.**

| Lane | What | Starts when | Note |
|---|---|---|---|
| `fam-matmul-tune` | Time the first 8 cuBLASLt suggestions per product and keep the winner (`13:N3`, `04:R2`). `RT/plans.rs` (`PlanStore`) and `RT/tune.rs` already hold the store and the file format, and nothing calls `PlanStore`. This lane wires it into `GN/kernels/linear.rs:179` in place of `MatmulCache::new(None)`, keeps the split-K 1 rule of `fold_refusal` and one choice for all batch sizes. If the lane finds the store cannot be used, it deletes it | After M1 shows the products' share in the PE encoders | Last digits may differ between cards. Bar: the embedding parity rows of the `native` profile |
| `fam-text-graphs` | Record the text towers as graphs (`13:N9`). `engine/crates/vit_rs/src/clip/device.rs` | After the owner asks for faster search queries | One query at a time. Not ingest |

Plan 12's status line says "F1 to F6 and K1 to K4, merged". Card K3 is not built (`13` section 4.1). The
coordinator corrects that line when this plan is merged.

### Group 7: batching and sizing

**What the batcher does today** (`engine/crates/gpu_sched/src/batcher.rs`). One batcher per model. A group of equal
shape leaves when its rows reach the largest preferred size that fits, or when its oldest call is due
(`max_queue_delay`). The config comes from the model's `config.pbtxt` through `FE/repository/config.rs` (`batcher()`):
`max_batch_size`, `preferred_batch_size`, `max_queue_delay_microseconds`, the queue size. No `OP_*` setting changes
them. The runner keeps at most `MAX_IN_FLIGHT = 2` batches launched (`RT/runner.rs:51`). On TensorRT the second slot
is unused until `fam-trt-inflight`.

**After wave 1** (`lane/speed-runtime`). A group leaves early at its smallest preferred size (`leaves_early`), the
batch that leaves takes whole calls up to `max_batch`, and a finished batch is answered inside its launch.

**What is still missing, by the list of file 13 section 7.**

| Point | State | Where it is planned |
|---|---|---|
| 14. Batch what is waiting, zero wait on an idle card | Missing: the batcher does not know whether the runner is free, so a single call waits the full delay (5 ms for pose and plates, `12:Y11`) | Card `fam-idle-batch` below |
| 15. Measure what batching gives first | Missing | M6 |
| 16. Group by size, limit by padded size, report the padding | Text recogniser only | `speed-ocr-widths` of plan 33 wave 2 (`08` D1 and D2). Add to its brief: report the share of padded cells per batch |
| 17. One graph per served batch size, no padding of a half-full batch | Fixed-shape models capture every size up to the limit at load. That costs memory and load time (`03:R5`) | `speed-contexts` of plan 33 wave 2, sized from M6 |
| Two batches in flight | Our executor only | `fam-trt-inflight` |
| Asynchronous requests | The front is asynchronous today. Each photo moves on its own, and a tensor call takes no photo slot | Plan 33 `speed-branch-chains` and `speed-client` stay as they are |

#### Zero wait on an idle runner (`fam-idle-batch`)

- **Goal.** A single photo or query is never held back for company that is not coming.
- **Kind.** Engine work. **Base.** After wave 1 (both files are `speed-runtime`'s). **Size.** S to M.
- **Files.** `engine/crates/gpu_sched/src/batcher.rs`, `engine/crates/gpu_sched/tests/batcher.rs`, `RT/runner.rs`.
- **Change.** `Batcher::poll` gains the runner's state: `poll(now, idle: bool)`. With `idle` true (nothing in
  flight for this model) every non-empty group is ready at once and takes whole calls up to `max_batch`. With a
  batch in flight the rule of wave 1 applies, so calls gather while the card works. That is opportunistic batching
  as NVIDIA describes it (`13` section 7, point 14). The runner passes `exec.in_flight() == 0`. No setting: fixed
  rules, no self-tuning control (`11`, dead ends).
- **Tests.** Host, red first: one call on an idle runner leaves at once with a 5 ms delay set. With one batch in
  flight the same call waits for its due time or a preferred size. Calls that arrive during a batch leave as one
  batch when it completes.
- **Proof in stage B.** p50 latency of `only_pose` and `only_detect` at 1 in flight falls by about the delay.
  Photos per second at 32 and 128 in flight are not slower beyond the spread. It is merged as its own commit and
  benched with and without, as plan 33 does for the batcher change.
- **Answers.** As the batcher change of wave 1: a vector can move in its last bits when its batch size changes.

**Settings an install gets by card size.** Today every install gets the same `config.pbtxt` values. The table below
is the rule. Its figures are filled from M6 and from the memory plan of plan 32, and written as a later small card
(`fam-sizing`, after stage B). Nothing is tuned by itself at run time.

| Setting | Rule | Decided by |
|---|---|---|
| Preferred sizes per model | The sizes whose time per row beats the next smaller size beyond the spread. A model that gains nothing gets none | M6 |
| `max_batch_size` | The largest size that gains and that the card's memory plan holds. YOLO11's limit of 64 falls to 16 if M6 shows no gain above 16 (`12:Y9`) | M6, plan 32 |
| `max_queue_delay` | Stays, as the upper bound under load. With `fam-idle-batch` it no longer delays a single call | M2, latency rows |
| In flight per model | 2, fixed | `fam-trt-inflight` |
| Photos in flight, workers, lanes | Plan 33 wave 0 sweep | Plan 33 |

How the installer writes a `max_batch_size` per card was not determined. `FE/front/repository.rs:81` overrides it at
serve time. The `fam-sizing` lane reads that and the installer's model step first.

### Group 8: the load client and the kit

#### Load client evidence (`fam-loadgen`)

- **Goal.** Every benchmark row proves its answers did not change and says what the card drew.
- **Kind.** Tooling. **Base.** Now. **Size.** M.
- **Files.** `engine/crates/frame_engine_loadgen/src/client.rs`, `exchange.rs`, `gpu.rs`, `row.rs`, a new
  `answers.rs`, the crate's `tests/`.
- **Change.**
  1. *Answers hash* (`11` row 10). Today `outcome_of` reads status and sizes only. Per photo, hash every output
     tensor of the response: name, datatype, shape and raw bytes, outputs sorted by name. Combine the photos by
     hashing the per-photo digests sorted by photo key, so completion order does not matter. Two digests go into
     the row: `answers.discrete` over INT32, INT64 and BYTES outputs (classes, counts, text), and `answers.all`
     over every output. `discrete` must be equal between two arms that claim "no answer change". `all` may differ
     in float last bits when batch sizes differ, and is information. Outputs that are not answers (timings, if the
     response carries any) are excluded by name from a list in `answers.rs`: the lane reads `outputs` of
     `contracts/json/frame_engine_v1.json` and lists what it excludes in its hand-back.
  2. *Power and temperature.* `NvmlSource::read` adds the board's power draw and temperature (the `nvml-wrapper`
     calls for power usage and the GPU temperature sensor, read their docs at the pinned version). `GpuWindow`
     gains `power_w_mean`, `power_w_max`, `temp_c_max`. A card at its power limit explains a slow row (`12:Y1`, limits).
  3. `SCHEMA` becomes `op-fe-loadgen/2`.
- **Tests.** Host, red first: two responses with the same outputs in another order give the same digest. One
  changed byte in an INT32 output changes `discrete`. One changed byte in an FP32 output changes only `all`.
- **Proof in stage B.** Two runs of one arm give equal `discrete` digests on `library_full`.
- **Not in this card.** Sending `boxes` for a `region` plan. It waits for plate weights (section G).

#### Trace split (`fam-trace`)

- **Goal.** One command says where a model call's wall time goes. **Kind.** Tooling. **Base.** Now. **Size.** S.
- **Files.** New `KIT/trace_split.py`, new `tests/bench/test_engine_speed_trace_split.py`.
- **Change.** Read the `.nsys-rep` through `nsys export --type sqlite` (Nsight Systems user guide, "Exporting").
  Per stream and per graph replay: the wall time from the launch call to the return of the wait that follows it,
  the summed kernel time on that stream inside it, the gaps between its nodes, and the time after its last node.
  Print one table per runner thread, matched by the thread names of `fam-waits`. The tables hold our own times only.
- **Tests.** Host: a small synthetic database with two streams and known gaps gives the known split.

#### Kit plans and columns (`fam-kitplans`)

- **Goal.** The single-task rows of file 12 run with the kit. **Kind.** Tooling. **Base.** After
  `lane/speed-benchkit2` is merged. **Size.** S.
- **Files.** `KIT/make_plans.py` (`one_branch_plans`), `KIT/photo_rows.sh` (`singles`), `KIT/engine_up.sh` (the
  default preload), `KIT/report.py`, `KIT/README.md`, `tests/bench/test_engine_speed_report.py`.
- **Change.** Plans `only_pose`, `detect_pose`, `only_detect_yolo11`, `two_detectors`, `only_plate_reader`, with the
  JSON of file 12 ("The plans to measure"). The preload gains `yolo26_small_pose`, `yolov11_small_trt_end2end`,
  `plate_reader`. `report.py` shows the answers digests, power and temperature of schema 2, and `compare` refuses a
  verdict "no answer change" when the `discrete` digests differ.

## D. Order and dependencies

**Files the wave 1 lanes hold** (do not edit before their merge). `speed-runtime`: `RT/{runner,unit}.rs`,
`gpu_sched` batcher and its test, `gpu_frame/src/cuda.rs` and `cuda/wait_mode.rs`, `FE/engine/mod.rs`,
`FE/settings.rs`. `speed-crops`: `FE/kernels.rs`, `FE/photo/{phases,quality}.rs`, `gpu_frame/src/frame_pool.rs`.
`speed-admit`: `FE/admission.rs`, `FE/engine/{gpu,slots}.rs`, `FE/photo/{mod,budget,device,fake,tests}.rs`.
`speed-ocr`: `FE/branches/mod.rs`, `FE/branches/ocr/`, `FE/models/{device,in_process,job,metrics,rows,stub,tests,wired}.rs`,
`FE/models/trt/{device,ocr,range}.rs`, `NC/{run,trunk}.rs`, `NC/run/best_read.rs`, `NC/trunk/session.rs`.
`speed-video`: `FE/video/`, `gpu_video`, `gpu_frame/src/cuda/event.rs`, `GN/kernels/{track,vprep}.rs`.
`speed-benchkit2`: `KIT/{README.md,photo_rows.sh,report.py,settings_ab.sh,thread_time.py,video_rows.sh}`.

| Lane | Kind | Size | Starts | Waits for | Sent forward or dropped by |
|---|---|---|---|---|---|
| `fam-tiles` | engine | M | **now** | | |
| `fam-task-fp16` | engine tests | S to M | **now** | | |
| `fam-one-canvas` | engine | S | **now** | | |
| `fam-classify` | engine | M | **now** | rebase on wave 1 before compile | |
| `fam-loadgen` | tooling | M | **now** | | |
| `fam-trace` | tooling | S | **now** | | |
| `fam-ptx-lint` | tooling | S | **now** | | |
| `fam-k-norm` (source) | kernel | M | **now**, as the one kernel lane | | |
| `fam-roles`, export half | engine | S | **now** | | |
| `fam-obb` | engine | M | after `fam-classify` (same files) | | |
| `fam-roles`, Rust half | engine | M | after `fam-obb` | engine build in wave 4 | |
| `fam-masks` (source) | kernel | M | after `fam-k-norm` hands back | | |
| `fam-segment` | engine | M | after `fam-obb` and `fam-masks` | | |
| `fam-kitplans` | tooling | S | after `speed-benchkit2` merges, and `fam-loadgen` | | |
| `fam-tiles-engine` | engine | S | after wave 1 merges, and `fam-tiles` | | |
| `fam-waits` | engine | M | after wave 1 merges | | |
| `fam-idle-batch` | engine | S to M | after wave 1 merges | | |
| `fam-trt-inflight` | engine | L | after `fam-waits` | M1 | M1 (a): behind the kernel lanes. M1 (b): first |
| `fam-gate-apart`, `fam-k-gate` | engine, kernel | S | | M3 | confirmed: run. Not confirmed: delete the arm |
| `fam-tile-rule` | engine | S | | M4 | wide loses: run. Wide wins: delete `--rule narrow` only |
| `fam-k-epilogue`, `fam-k-staged`, `fam-k-yolo11-tail`, `fam-k-gelu` | kernel | S to L | | M1, M8, M9 | the shares named in group 6 |
| `fam-matmul-tune` | engine | S | | M1 | products' share in PE |
| `fam-roles-tasks` | engine | S each | after `fam-roles` | wave 4 | |
| `fam-sizing` | settings | S | | M6 | |
| `fam-route-classify`, `-segment`, `-obb` | **product** | M each | | the owner | section F |

**Nine lanes can be coded right now in parallel**, each in its own worktree cut from `int/engine-speed`. They are
disjoint by file from each other and from wave 1. `fam-classify` and `fam-one-canvas` both sit in `FE/` and touch
different files.

**Compiling.** Stage A compiles one worktree at a time on the shared build folder (plan 33 section 6). Order: the
wave 1 lanes first, as plan 33 has it. Then the tooling lanes of this plan, which touch one crate each. Then the
engine lanes. A kernel lane's source compiles on the host only as far as its launcher and reference: the kernel
itself is built in stage B.

## E. What stage B gains from this plan

Plan 33 section 6 stage B keeps its three steps. These are added, in this order.

| # | Step | Acceptance |
|---|---|---|
| E1 | After step 1 (host gates): the kernel builds, one area at a time in the order of group 6, each followed by `run.sh check --rebuild` | `cargo xtask kernels check` green. Each planted-fault test seen red once with the cache off |
| E2 | In step 2 (the card): the new device files `device_tile_table_gpu`, `device_tasks_fp16_gpu` (yolors), `tile_table_device`, `yolo_tasks_device`, `shared_canvas_device`, `wait_mode_device` (frame_engine), `trunk_launch_streams` (gpu_nn) | All green. `gpu_device_verdict.py` finds every gated target |
| E3 | Tier `native-parity-real` with the new rows `yolo26s-obb`, `yolo26s-cls` and FP16 on the task rows | The bars of the `native` profile. The key-point row at FP16 keeps 0.99 of FP32 |
| E4 | M1, the traced runs | The split table exists for the three runs. Its reading is written into `33_engine_speed_baseline.md` and decides the order of section D |
| E5 | M3 (gate) and M4 (tiles), each A B B A | A verdict of the judged compare. Equal `discrete` digests in every leg |
| E6 | M5, the sweep on each card model, idle card | The swept table is no slower than the rule beyond the spread on every model and batch |
| E7 | M6, each engine at batch 1, 2, 4, 8 | A table of our own times per row and the preferred sizes it implies |
| E8 | M7, executors per model | Private rows written. The tracked table carries words only |
| E9 | Step 3 of plan 33 (the image and the baseline rows) plus the rows of M8, with thread times, digests and power in every row | No golden moved. No row slower beyond the spread. `only_pose` and `only_detect` at 1 in flight faster by about the queue delay (`fam-idle-batch`) |
| E10 | M2 and M9 | `block` against `spin`. Text FP16 on our executor against the method of file 10 |
| E11 | Wave 4 of plan 33, when its batch is built: the pose engine of `fam-roles` | Pose on TensorRT inside its bars |

## F. Owner decisions

| # | Decision | Recommendation |
|---|---|---|
| 1 | Which YOLO26 tasks get product routes, and in what order | Classify first: it is the simplest, needs no engine, and is the task with a named use (classifiers on detection crops). Segment second: storage and screens for polygons exist. Oriented boxes last: storage, drawing and label export are all new. Pose has its route already |
| 2 | Whether the engine-side tasks of group 4 (tensor route only) may enter a release before their product routes | Yes for classify and oriented boxes once their device tests and real-weight rows are green: they add no behaviour to a plan. Segment only after its accuracy bar |
| 3 | The mask form: a 160 x 160 bit grid over the box, with the bar "0.99 of full-size mask AP" | Take it. A finer grid or full-size bits can be asked for if a use needs them |
| 4 | FP16 for the two text networks on TensorRT | Unchanged from plan 33: accuracy no longer speaks against it (file 10), speed on the full plan does not yet speak for it. Decide after M1 says what paces the detector |
| 5 | FP16 for the text networks on our own executor | Only if M9 passes the same checks as file 10. Then change `auto_fp32_reason` |
| 6 | The verdict per family (`VERDICTS`), once M7 has rows | Keep TensorRT for every family until a row shows ours ahead beyond the spread at the batch sizes ingest really sends. Add a batch limit beside a verdict only if a row asks for it (`13` section 6) |
| 7 | Who writes the tile table on an install | Ship one measured table per card model we test, as a data file with tiles only. A card with no table uses the rule. A sweep at install time only if M5 shows tables differ much between cards |
| 8 | Publishing any figure of ours against TensorRT | Not before BL-1 is closed. The owner approves each publication |
| 9 | `OP_FRAME_ENGINE_WAIT` default | `block` if M2 shows less CPU and no slower row |

## G. Risks, what would make this plan wrong, and what is not planned

**Risks.**

1. **Blind code.** Nothing compiles while a lane writes. Each card names its signatures from the code, but a borrow
   or a trait bound will fail somewhere. The compile pass is real work, most of all for `fam-trt-inflight` and
   `fam-masks`.
2. **Blind kernels.** cuda-oxide may refuse or miscompile a kernel written without the builder. Budget a fix pass
   per kernel lane.
3. **The two regressions are hypotheses.** M3 and M4 may show nothing. Then the arms are deleted and only the
   table loader and the sweep stay.
4. **The mask grid may miss its bar.** Then the grid grows or the form becomes bits at input size (51,200 bytes a
   kept row), which changes `fam-segment`'s tensor width and nothing else.
5. **A shared canvas needs two readers of one device range.** If the handoff cannot do that, `fam-one-canvas`
   stops and reports.
6. **`fam-idle-batch` could lower throughput** on a model that gains much from large batches and whose runner
   goes idle between them. The with-and-without row decides. If it loses, the lane is reverted, not tuned.
7. **The label rename `pose_head` to `task_head`** touches a metric label that dashboards may read.
8. **Serving configs in `models/`** for classify, oriented and segment appear in an install's model list with no
   weights, as `plate_detector` does today.

**This plan is wrong if** M1 shows the card full of model work on the paced path with no gaps and no host tail.
Then no runtime lane of groups 2, 3 and 7 moves photos per second, and the levers are the model-work items of plan
33 section 2 (input size of the text detector, box vectors, a second card), which are the owner's. It is also wrong
in its order if M6 shows that batching gains nothing for most models: then `fam-trt-inflight` and `speed-contexts`
shrink to the box-vector encoder.

**Not planned here.**

- The semantic-segmentation and depth checkpoints of YOLO26 (`12`, the map). Outside the five tasks.
- Video per-frame pose, segment or oriented boxes. Video runs box detectors only.
- A shared backbone for several tasks. The published models have separate weights (`12`, "Shared backbone").
- The rotated NMS rewrite (`12:Y10`), the compact pose read (`12:Y8`), shapes per model in the engine build
  (`12:Y12`, wave 4 of plan 33).
- Grouping all boxes of a photo into one `region` call (`12:Y11`), and `boxes` in the load client. No install has
  plate weights to test with.
- A tile sweep for faces, text and encoder models of their own. Their layer keys are covered only where they equal
  a YOLO key. They run on TensorRT by default.
- cuDNN, Winograd, INT8, TF32 for our FP32 path (`13` section 5.5, plan 12 section 9).
- Upload, training and promotion of pose, segment, oriented and classify models.
- The CPU-binding row of file 11 and everything plan 33 already lists under "Not planned here".

**Could not be determined by reading. The lane named finds out.**

| Question | Lane | How |
|---|---|---|
| Whether `RT/tune.rs` `TuneKey` can serve as the tile table's card identity | `fam-tiles` | read the type |
| How the fusion tests build a one-convolution program and force a tile | `fam-tiles` | `engine/crates/gpu_nn/tests/gpu/fusions.rs` |
| Whether `real_compare.py` judges `obb` and `classify` | `fam-task-fp16` | read the judge |
| Which contract recipe equals Ultralytics' classify transform | `fam-classify` | `crop_recipes`, `frame_recipes`, Ultralytics 8.4.220 `classify_transforms` |
| Whether one device range can have two readers | `fam-one-canvas` | `Handoff`, `Consumed` in `FE/models/job.rs` |
| Where `convmma`'s shared-memory swizzle lives | `fam-ptx-lint` | `K/convmma/conv_mma.rs` |
| How an end-to-end session gets per-call values to a launch outside its graph | `fam-masks` | `set_suppression` and `NC/nms.rs` |
| Which response outputs are not answers | `fam-loadgen` | `outputs` of the contract |
| The exact name filter of `scripts/test/gpu_device_tests.sh` for one test | coordinator | `--print-filter` |
| How the installer sets `max_batch_size` per card | `fam-sizing` | `FE/front/repository.rs:81` and the installer's model step |
| Whether today's TensorRT engines were built on a busy card (`11`) | coordinator | rebuild one on an idle card in wave 4 and compare |

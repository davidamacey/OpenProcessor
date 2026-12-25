# 34. Second review: section J and what changed with it

Read against `int/engine-speed` at `cb19311d9e` on 25 Dec 2026, by reading only. Nothing was compiled, no test of the
repository was run and no card was used. One small OpenCV calculation was run on the host for D16. The open worktrees
were read, not touched.

Scope: section J, the state block of section D, the rows E0a to E0e and E13 to E17, and the changes in section F.

Paths are shortened as in the plan: `FE` = `engine/crates/frame_engine/src`, `GN` = `engine/crates/gpu_nn/src`, `NC` =
`GN/net/cuda`, `Y` = `engine/crates/yolors/src`, `OC` = `engine/crates/op_engine_client`.

**Overall.** The designs are mostly sound and the names in the cards are real. The trick of J1 holds. No product route
is ready as written. Three things would do harm if coded today: the classify stage would take the class away from
objects that have one (D1), each new stage would make every stored processing choice unreadable (D2), and J2 would
switch text reading to FP16 at merge instead of after its proof (D4). The plan is also wrong about the model cache:
`export/model_sources.py` is part of the key (D6).

## 1. Verdict per card

Blind mark as in the first review: **safe**, **risky** (needs a real compile pass), **not blind**.

| Card | Verdict | Blind mark | Problems |
|---|---|---|---|
| J1 `fam-seg-fp16` | Ready after fixes. Use two launches, not one with a doubled bias. After `fam-task-fp16` **and** `fam-tiles` | Risky | D7, D8, D9 |
| J2 `fam-text-fp16`, the rule | Ready after fixes | Safe | D4, D10, D11 |
| J2, the evidence rows and guard rails | Not ready: the file format refuses a second measurement | Safe for the format, the rows need the card | D5, D12 |
| J3 `fam-pinned-free-gate` | Not ready: its trigger test frees a different kind of block than the change gates | Safe | D13 |
| J4 `fam-waits-events` | Right as written. Dropped for photos, conditional for video | Safe | none |
| J5 part 1, contract | Ready after fixes. Must not merge alone | Safe | D3 |
| J5 part 2, engine and client | Ready after fixes | Risky | D3, D19 |
| J5 part 3, caller and storage | Not ready: the class rule and the migration are missing | Safe after the fixes | D1, D2, D14, D15 |
| J6 part 1, contract | Move: write it with J6 part 2 | Safe | D3 |
| J6 part 2, engine and client | Waits for the mask kernel, as the plan says. Two tests are wrong | Not blind | D16 |
| J6 part 3, caller and storage | Not ready: needs a migration, and is unreachable until part 2 | Safe after the fixes | D2, D3, D17 |
| J7 part 1, contract | Ready after fixes. Must not merge alone | Safe | D3 |
| J7 part 2, engine and client | Ready after fixes | Risky | D3, D18 |
| J7 part 3, caller, storage, screen | Ready after fixes | Safe. The migration needs the database | D2, D18 |
| Section D, state block | Fix five statements | | D6, D20 |
| Section E, new rows | Fix E13, E14 and E15 | | D20 |
| Section F, answers | Consistent with the cards. Decision 5 needs the merge rule of D4 | | D4 |

## 2. Problems

The first six matter most.

### D1. The classify stage would remove the class of objects that have one (J5 part 3)

**Evidence.** `machine_class` in `src/domain/fold_class.py` walks the sources in the order of `DEFAULT_PRECEDENCE`
(`src/domain/results.py:35`). `classifier` stands **above** `adopted_detector`. When an opinion has a `class_name` that
the project's registry does not know, `registry.resolve` gives `None`, and the function still returns: no class, source
`<model>_model`. It does not go on to the next source. The class a detector gives by name at ingest is an
`adopted_detector` opinion (`_detector_opinions` in `src/services/curation/ingest_objects.py`).

**Why it matters.** The card writes the ImageNet name as `class_name`. A project has the class `car`. The detector says
`car`, the classifier says `sports car`. The project has no class `sports car`. Result: the object loses `car` and goes
back to "to label". That happens to almost every object once the stage is on. The goal also fails, because the raw name
is shown nowhere: the wire serves `vlm_raw_class` for the VLM only (`src/services/curation/wire_record.py:370`).

**Fix.** Replace the "not determined" text of part 3 with this rule:

> The caller resolves the model's name through the same registry index ingest uses for a detector's name
> (`registry_name_index` in `src/services/curation/ingest_policy.py`). Name known: the opinion has the registry's
> `class_name`, its `class_id_hint`, outcome `model`. Name not known: `class_name` is NULL, `raw_class` holds the
> model's name, outcome `model`. The fold skips such a row (`op.class_name is None` with an outcome other than
> `unmatched` and `new_class_pending`), so the next source decides. The fold is not changed.

Add two wire fields to `ItemDoc`, for example `classifier_class_name` and `classifier_confidence`, read from the
classifier opinion's `raw_class` (always filled) and `confidence`, and one line in the crop panel. "Screen: none is
added" is then no longer true. Tests, red first: an object with a detector's class keeps it when the classifier's name
is unknown. The crop record carries the classifier's name in both cases. Also say what a second run does: `_opinion_guard`
in `src/db/repos/results.py:111` keeps an old opinion with a class when the new one has none, so a re-run deletes the
stage's own rows first.

### D2. Every new stage needs a data migration (J5, J6, J7)

**Evidence.** A stored choice must hold **every** stage key. `stored_on` in `src/domain/stage_choice.py:321-343` raises
`stored_malformed` when `set(stages)` differs from the family's keys, and the docstring of `stored_stages` says "never
repaired". Adding `pose` therefore needed revision `0078_pose_and_prompt_stages`, which adds the keys to every stored
document (`src/db/migrations/schema_0078/changes.py`).

**Why it matters.** J5 says "Migration: none expected". J6 says "No migration". Without one, every project with a
stored choice stops ingesting after the upgrade.

**Fix.** Each route's part 3 gets a revision that adds its one key, off, to every stored `processing` document that is
an object, and moves the row's revision number, with the downgrade of 0078. The number is taken at merge. The real head
on this branch is `0111_person_successor` (`tests/db/_schema_head.py`), and no revision follows it. In the order of
section F the numbers are: J5 `0112`, then J7 `0113` (key and `detections.obb` in one revision), then J6 `0114`. J7's
text says `0112` and must not. Each card lists `tests/db/_schema_head.py` and the migration tests. The other condition
in J5 is settled: the check on `class_opinions.source` already allows `classifier`, and ledger kinds have no check.

### D3. Part 1 cannot merge without part 2, and part 3 cannot merge before it (J5, J6, J7)

**Evidence.** `every_branch_the_contract_builds_is_built_here` (`FE/photo/tests.rs:838`) compares `BUILT` with
`built_branches` of the contract JSON. `the_branches_and_their_outputs_are_the_contracts`
(`OC/tests/engine/contract_answer.rs:57`) compares `Branch::ALL` with `branches`. Python forces both lists to move
together: `ENGINE_BRANCHES` is `BRANCHES` of `src/domain/processing_plan.py`, and `tests/test_frame_engine_wire.py:172`
says it equals `BUILT_BRANCHES`. So a merged part 1 turns two Rust host tests red. The plan writes all three part 1s
into one worktree and merges it before the engine parts. J6's part 2 waits for a kernel, so the tree would stay red for
days. The other way round, part 3 without part 2 lets a person switch on a stage whose plan the engine refuses with
`unknown_branch`.

**Fix.** One route is one landing. The parts may be separate commits, and they reach `int/engine-speed` in one merge:

1. J5 part 1 is committed in the contract worktree on `lane/fam-routes`. That lane is not merged to
   `int/engine-speed`.
2. After `fam-classify` and `fam-obb` are merged, J5 part 2 is written on `lane/fam-routes` itself. Part 3 is the last
   commit. Then the lane is merged once. This replaces "in the `fam-classify` worktree".
3. J7 follows on a fresh lane in the same way. J6 starts only when the mask kernel is built.

Part 1 must list `src/domain/processing_plan.py` (`Branch`, `REQUIRES_ANY`, `ALLOWED`) and `tests/test_frame_engine_wire.py`.
The card lists the first under part 3 and the second nowhere.

### D4. J2 switches text reading to FP16 at merge, before its own proof

**Evidence.** `contracts/json/precision_accuracy.json` already has eight rows: two metrics for each text network on
each executor, FP16, card class `sm86`. All pass 0.99. The test `the_committed_ocr_rows_pass_the_bar_as_measured`
holds that. With step 1 of the card, `auto` answers FP16 on both executors as soon as the code is merged.

**Why it matters.** The card says M9 comes "before `auto` may use them", and E14 says "Then `auto` serves FP16". The
code would not wait for either. The rows for `rust` come from a test harness, and the recogniser's character-error row
there passes with little margin (0.0112 against 0.0113, a ratio of about 0.991).

**Fix.** Make the `[auto]` table say it per executor, for example `ocr_rec = { tensorrt = "fp32", rust = "fp32" }`. The
lane merges the rule with both values `fp32`, so no answer changes. E14 changes the TensorRT value to `evidence`, and
M9 changes the `rust` value, each in the commit that adds its rows. The `[auto]` value is the switch and the evidence
is the condition.

### D5. The new accuracy rows cannot be added to the evidence file (J2)

**Evidence.** `Evidence::parse` in `FE/models/accuracy.rs:200` refuses two rows with the same weights, executor,
precision, card class and metric. The RTX A6000 and the RTX 3080 Ti are both `sm86`, because `card_class_of` uses only
the compute capability. TextOCR repeats the same key with another dataset.

**Why it matters.** Step 5 adds a second card and a second set. The compiled file would then be defective, and a
defective file reads as "nothing measured".

**Fix.** Before any row is measured: put the dataset and the card model into the key, raise the schema version in
`accuracy.rs` and in `scripts/codegen/precision_accuracy_contract.py`, and give the metrics gauge the same labels. The
rule becomes: at least one full row set for the card class exists, and **every** row for that class passes.

### D6. The recipes in `export/model_sources.py` do make the model cache cold

**Evidence.** `prepared_key` and `baked_graph` in `export/trt/engine_cache.py` both go through `_cache_key`, which calls
`onnx_cache.build_key`. That hashes `_recipe_digest()`, the text of **every** `export/*.py` file
(`export/onnx_cache.py:51-61`). `model_sources.py` is one of them. `tool_digest` covers only `export/trt/**/*.py` and the
`uint8` prefix writer. The planner read that one and missed the other.

**Why it matters.** Section D says the three recipes "are free to merge at any time". Each would make every prepared
graph and every cached engine of every model miss, three times in a row.

**Fix.** Move the three recipes into the one cold batch, as one commit, together with the `export/trt/` changes. The
rest of part 3 does not need them to be tested offline. Add to the text: files under `export/weights/`, any other
`export/*.py`, and any change of an installed library in the export image also change the key. What the plan says about
J2 is right: the precision is not in `prepared_key`, and no export file changes. Engines already installed in a model's
`trt/` folder stay current.

### D7. J1: the arithmetic holds, the doubled bias does not fit the code

**The hand case.** Two channels, a 2 x 2 input, `wc` = 8, one image, one launch as the card writes it. The kernel writes
output value `n` of pixel `x`, row `y`, group `a` at `a * dst_z + y * dst_img + x * dst_pix + n`. With the card's
numbers: `dst_z` 8, `dst_img` 16, `dst_pix` 4, `n = 2b + o`. That gives `8a + 16y + 4x + 2b + o`. The FP32 kernel writes
output row `2y + a`, column `2x + b`, channel `o` at `((2y + a) * 4 + 2x + b) * 2 + o`, which is the same number. The
weight row is `(a * 4 + n) * 8` in one and `((2a + b) * 2 + o) * 8` in the other: the same. So the values land where the
next step reads them. The launcher's checks accept the shape: `src_z` = 0 is a multiple of 8. (On the card the channel
counts must be multiples of 8, so this small case is for paper only.)

**The problem.** The card's open point on the bias length is now answered, and the answer is bad for one launch. Four
places want exactly `C` values:

| Place | What it does |
|---|---|
| `check_weight`, `GN/net/program.rs:544` | refuses `have != want`, called with `C` for this step |
| `check_len(context, c_out, bias.len())`, `GN/kernels/yolo/task.rs:107` | exact length in the FP32 launcher |
| `relayout`, `Y/weights/layout.rs` | the loader returns `C` values for a bias |
| `expected_tensors` | would see the same tensor twice |

"At least" in two checks is not enough, and it weakens a check that protects every model.

**Fix.** Two launches, one per `a`, each with `groups` = 2 over `b`: `c_out` = `C`, `dst_pix` = `2C`, `dst_img` = `4WC`,
`dst_z` = `C`, `w_z` = `C * wc`, `src_z` = 0. Launch `a` starts at output offset `a * 2WC` and at weight offset
`a * 2C * wc`. The kernel reads the bias by channel alone, so both groups share the `C` values. Nothing changes in the
graph builder, the loader, the program check or the FP32 path. Remove `Y/arch/graph.rs` and the two `segpose.rs` bias
edits from the file list.

### D8. J1: "exact against the host" is not a bar this kernel can be held to

**Evidence.** The order of the additions inside the card's matrix unit is not documented, and the host reference says
so (`GN/reference/convmma.rs`). The existing device tests hold it bit for bit **only on integer data**
(`on_integer_data_every_tile_matches_the_oracle_bit_for_bit_on_the_device`). On real data they use the derived bound
in `gpu_nn/tests/common/fp16_bound.rs`. The new file `device_tasks_fp16_gpu.rs` in the `fam-task-fp16` worktree
compares the card with the host within one FP16 step per value, not bit for bit.

**Fix.** The bit rule becomes: bit-exact on integer data, inside the derived bound on real data, and one image alone
equals the same image in a batch bit for bit. Change E13 in the same way. The host emulation of this step does not
exist today (the host runs the FP32 step). It must not be a new dot product: `conv_into` in `GN/reference/convmma.rs`
already takes groups and strides, so it is called with the same geometry as the device.

### D9. J1: files, order and one silent trap

- The FP16 arm of the host is `GN/net/host.rs:320-331`, not line 359. Its match ends in `_ => {}`. A step added to
  `is_fp16_step` without an arm there is **skipped without an error**. The lane replaces `_ => {}` with a panic or an
  error that names the step, and adds the arm.
- There are two step lists: `is_fp16` in `GN/net/fp16.rs` and `is_fp16_step` in `GN/net/host/fp16.rs`. Both change.
- Missing files: `NC/lower.rs` (the `Op` enum), `NC/run.rs` (the dispatch), both tables in `NC/op_info.rs`
  (`needs_convmma` and the entry list).
- `TileChoice::conv` takes a whole `Conv`. The lane builds one for the step or adds a method. So `GN/net/tune.rs` is
  touched, not "only if".
- `NC/lower16.rs` and `GN/net/tune.rs` are held by the `fam-tiles` worktree. J1 starts after `fam-tiles` **and**
  `fam-task-fp16` are merged. Section D names only the second.
- No device test launches this kernel with two groups. Every caller and test uses 1. Add a direct test with
  `groups` = 2 and `src_z` = 0 to `gpu_nn/tests/gpu/convmma.rs`, on integer data. It fails for one reason only, while a
  whole-model test can fail for many.

### D10. J2: missing files, and a test that cannot fail

- **Missing files.** `FE/models/executor/sessions.rs:288` and `FE/models/trt/embed.rs:60` call the rule. The `[auto]`
  type in `gpu_parity/src/bars.rs` must change, not "only if". `judge_fp16_gate` in `scripts/native_parity/real_compare.py`
  returns a failure for any value that is not `fp32` when the agreement bar is missed, and it is missed, so the native
  parity tier goes red. Also the tests in `rows_precision.rs`, `accuracy/tests.rs`, `trt/needed/tests.rs`,
  `executor/sessions/tests/rows_precision.rs`, and the pages `operations/frame-engine.mdx`,
  `developer-guide/image-engine.mdx` and `guides/model-accuracy.mdx`.
- **"No file of another open lane" is false.** `sessions.rs`, `trt/needed.rs` and `CHANGELOG.md` are held by
  `fam-classify`. `env_catalog.toml` and `operations/frame-engine.mdx` are held by `fam-tiles`. Section D knows the
  first overlap, the card does not. Cut J2 after both are merged.
- **The test.** "`auto` serves FP16 only if the evidence has a full, passing row set" compares the rule with itself if
  the rule reads the built-in file. The rule must take the evidence as an argument. Only then can the red cases (rows
  removed, a ratio of 0.989) reach it.
- **Fail closed has a gap.** Rows carry the SHA-256 of the weights, and the rule in the card does not use it. Another
  recogniser would borrow the row of the shipped one. The key of the rule is network, **weights**, executor, precision
  and card class.

### D11. J2: what an install with FP32 text engines does at upgrade

**Evidence.** `find_rows_engine` in `FE/models/executor/sessions.rs:278-307`: under `auto`, when FP16 is wanted and no
FP16 engine is current, the FP32 engine serves and a warning is logged. With neither engine, the `rust` executor serves.
Only a setting that pins TensorRT refuses.

So the card's sentence "Until the engine exists the model reports `engine_missing`" is wrong for this install, and a
card cannot end up without a text reader under `auto`. That is good, and it depends on one thing: the FP32 engine must
stay. `prune` in `export/trt/build_engines.py` removes engines nobody asks for.

**Fix.** Step 3 says: `precisions` asks for **both** engines of a text network under `auto`, as it does for every other
network. `needed_for` does not know the card, so it cannot ask per card class. The owner's rule of one precision is
about the loaded model, not the files. Rewrite the paragraph on installs with the behaviour above, and add a host test
for it (FP16 allowed, only an FP32 engine present: FP32 serves). The disk cost of two more engines goes into the notes.

### D12. J2: the bar is right, the guard rails are thin

0.99 of the FP32 accuracy on sets with true text is the right deciding bar. It is what the owner answered, and the
card's table does say which figure is judged per set. Two honest limits belong in the card:

- Large photos have no true text, so accuracy there is **not known**. They show the lowest agreement (93.68 % identical
  text), and they are what a library holds. The card should say this to the owner in one sentence.
- The guard rail "0.99 of FP32 lines found" passes on large photos by 0.09 points, 19 lost lines of 2,077. Two more
  lost lines fail it. Judge it on the pooled sets, or state that a miss there stops the switch.

The guard rails live only in a tool, so nothing in the product or in a hook enforces them. Write their figures into the
evidence rows as fields the contract script checks. The runner, the compare script and the TextOCR reader of file 10 sit
in an ignored folder. File 10 says they join `scripts/bench/` with this change. The card lists only
`ocr_precision_accuracy.py`. Without them E14 cannot be repeated.

### D13. J3: the test that starts the card does not exercise what the card changes

**Evidence.** The card test frees a block made with `alloc_pinned_with_flags`, a `PinnedHostSlice` of the CUDA library
(`gpu_nn/tests/gpu/trunk_captures.rs:321`). The card gates `PinnedBuf` and nvJPEG's `pinned_free`, both in `gpu_frame`,
which free by a raw call. After J3 the test would fail exactly as before. The product also frees blocks of the tested
kind outside the gate: the staging blocks (`CudaPinned`, `gpu_runtime/src/cuda.rs:103-114`), freed when a model is
unloaded, and the tracker's blocks (`gpu_track/src/dcf/device.rs:207-291`). The read-back pool never frees. A text check
cannot see these, because a drop has no call to search for.

**Fix.** Keep the condition. If it holds, the card gates all three kinds. `CudaPinned` holds its buffer in a way that
lets its `Drop` release it inside `context_wide`, and the tracker does the same. The gate can be nested, so this is safe.
The test gets a second case that drops a `PinnedBuf`. The source test's reason text names the drop types it cannot see.
Until E0a has run, nothing is coded: the change is small and may never be needed. Mention in the cost that a free waits
for all streams while it holds the gate, so it also delays a capture.

### D14. J5: review lists and bulk accept do not know the new source

**Evidence.** `classifier_class_sources()` in `src/domain/ingest_class_sources.py:71` lists only the names of the ingest
profile's detectors. Bulk accept (`label_ops/accept_merge.py:42`), the item filter (`item_filter/core.py:216`), the
review tab for low confidence (`item_filter/review.py:61`), the auto-label selection (`autolabel/selection.py:148`) and
the dataset figures (`stats_dataset.py:73`) all use that list. `yolo26_small_cls_model` is in none of them. The wire,
by contrast, checks only the suffix (`wire_record.py:96`).

**Fix.** The function adds `<OP_CLASSIFY_MODEL>_model`. The card says what follows: `confident_class_sources` includes
this set, so an object whose class came from the classifier leaves the pool for clustering, as with a detector that
assigns classes. A test holds one of the five consumers to it.

### D15. J5 part 3: the write path and the missing files

- **The write path exists and is simpler than the card says.** `found_objects` in
  `src/services/curation/ingest_objects.py:283` hands `class_opinions` rows to `attach`, with the items. The classifier
  row is added there, not through `adopt_merge.py`. All rows of one table in one call must have the same columns, so
  the row carries `raw_class` and `op_id: None`, and the two existing builders gain `raw_class: None`. Open-vocabulary
  items take the other arm of that function, so the card must say whether they are classified.
- **Files pose needed and the card leaves out:** `src/services/curation/ingest_service_factory.py`, `pose_model.py` (the
  check that the model is installed), `ingest_index.py` (the ledger call), `src/schemas/curation/processing.py`,
  `src/services/curation/processing_backfill.py`, `src/domain/staged_analysis.py`, and `make contracts` for the API
  contract, because the list of stages is in it. In the frontend: `processing/skipStages.ts`,
  `processing/processingController.svelte.ts`, the served fixture and `itemFilter` where pose has an entry.
- **Photos stored before.** Pose has a reprocess scope. The card has none, and its ledger row says `skipped` with a
  reason that promises a later run. Either the card adds the scope, or it says that old photos are not classified and
  the row is not written. The first is the useful one: the owner's photos are already ingested. Then part 3 is size L.
- **Combine.** Use the ledger kind `classifier`. `LEDGER_KINDS` in `projects/combine/item_copy.py` already copies it.

### D16. J6: two tests of the polygon fail as written

**Evidence.** I ran the method `mask_polygon` documents (OpenCV contour, 0.5 % of the perimeter as tolerance) on discs
in a 160 x 160 grid. The polygon has 95.3 % of the disc's area at radius 20, 96.8 % at 40 and 97.2 % at 75. The card's
test allows 2 %. A full grid gives corners 0 and 159, which the function divides by 160: the far corner is 0.99375, not
the box corner.

**Why it matters.** The outline would also be up to one grid cell too small on the right and bottom, for every object.

**Fix.** The disc test allows 5 %. The branch maps grid points as pixel centres and widens by half a cell, or it
accepts the shift and says so. The corner test allows one grid cell. The moved function is not changed, because the
segmenter's golden files hold its values. The rest of the crate move is sound: `check_layering.py --crates` needs one
row for `mask_outline` (no dependencies) and the name in the rows of `op_segment` and `frame_engine`. `op_segment` is
not in the engine's row today, and its comment forbids the SAM crates, so a new leaf crate is right. `imageproc` is a
new library for the engine: run `cargo deny` and expect a lock file change. The 256 points fit in the 512 values.

### D17. J6: read the outline by presence, not by analyser

`wire_record.py:387` takes the polygon from the detection that has a prompt. Pose already shows the better pattern one
line below: take the first detection that has key points. Use the same rule for the polygon. Then no code learns "the
segment analyser". In `detection_row` (`ingest_objects.py:206`) the condition on the source is dropped, because only a
source that sets `mask_polygon` in `extra_fields` has one. State which wins when an item has two outlines: the prompt's.
The column, the item record, the two detail routes and the screen exist, as the card says. The note that a detector and
the segment model give two items is right: new objects are matched to claims only, not to each other.

### D18. J7: small gaps

- **The check on a large table.** `detections` can be large. Revision 0078 added its check `NOT VALID` and validated it
  outside the transaction, so reads and writes go on. The card says only "expand only". Name 0078 as the pattern.
- **List pages.** `src/db/repos/item_records.py:498` skips `mask_polygon` and `keypoints` by name. `obb` must join that
  `skip` list, or every list page loads it.
- **An empty upright box.** A rotated box with its centre in the letterbox border can have clamped bounds of zero area.
  Say that the row is dropped, and test it.
- **Same corners after a half turn** holds only within rounding, because `pi` is not exact. The test compares with a
  tolerance.
- **Names.** Aerial names need no new rule if the items take the pose path: a name that is no project class stays an
  unlabelled proposal with its name shown (`assign_classes_by_name`). Write this sentence into J6 and J7.
- The canonical form is right. The Ultralytics page read today states the long-edge form, `w` the longer side, angle in
  `[-pi/4, 3pi/4)`, for labels, and says predictions are not put into it.
- Row-level security needs nothing new: the column joins a table that has its policy.

### D19. The answer goldens have no generator any more (J5 part 2)

`scripts/codegen/frame_engine_answer_goldens.py` was deleted in `f57ec37315` with the Python engine that it ran. The
file is frozen. **Fix.** Do not edit it. New branches get their cases in `OC/tests/engine/answers.rs` with values
written in the test, or from the engine's stub. Remove `OC/tests/goldens/answers.json` from the file lists, and correct
the header of `answers.rs` that still names the script.

### D20. Sections D and E: statements to correct

- `fam-ptx-lint` is listed as uncommitted and first in the merge order. It is merged at `fa1d14f84e`.
- "J5 part 2 in the `fam-classify` worktree" is replaced by the landing rule of D3.
- "The new recipes are free to merge at any time" is wrong (D6).
- The routes' part 3 edits `src/config/env_catalog.toml`, held by `fam-tiles`. Part 3 starts after `fam-tiles` merges.
- J2 and J1 wait for `fam-tiles` too (D9, D10).
- E13: replace "Device bytes equal" with the bar of D8.
- E14: rows first, then the `[auto]` value. Name M9 (E10) as the step for the `rust` value.
- E15: starts from E0a with **both** cases of D13.
- E0e needs a converted copy of the three task models before their recipes exist. Say that it calls
  `export/weights/yolo.py convert` by hand.

## 3. File overlap with the open worktrees

Read with `git status` on 25 Dec. `fam-obb` sits in `fam-classify`, `fam-tiles-engine` in `fam-tiles`, `fam-idle-batch`
in `fam-waits`.

| Card | `fam-tiles` | `fam-classify` | `fam-task-fp16` | `fam-waits` | Order |
|---|---|---|---|---|---|
| J1 | `NC/lower16.rs`, `GN/net/tune.rs`, maybe `fuse16_lowering.rs` | none | `device_tasks_fp16_gpu.rs` | none | after `fam-tiles` and `fam-task-fp16` |
| J2 | `env_catalog.toml`, `operations/frame-engine.mdx`, `environment-reference.mdx` | `executor/sessions.rs`, `trt/needed.rs`, `CHANGELOG.md` | none | none | after `fam-tiles` and `fam-classify` |
| J3 | none | none | none | none for the card's files. `gpu_runtime/src/staging.rs` if the pool changes | after `fam-waits` if the pool changes |
| J4 | none | none | none | `wait_mode_device.rs` | after `fam-waits` |
| J5, J6, J7 part 1 | none | none | none | none | now, on one route lane |
| J5 part 2 | none | builds on its row kinds. `model-export.mdx` if the page changes | none | none | after `fam-classify` |
| J6 part 2 | none | `FE/models` row kinds through `fam-segment` | none | none | after `fam-segment` |
| J7 part 2 | none | `yolo/obb.rs` as input | none | none | after `fam-obb` |
| J5, J6, J7 part 3 | `env_catalog.toml`, `environment-reference.mdx` | `CHANGELOG.md` | none | none | after `fam-tiles`, with part 2 |

J5, J6 and J7 share almost every file with each other. They are written one after another, never side by side.

## 4. What was open and is now resolved

| Question | Answer |
|---|---|
| J1: do the FP32 checks accept a longer bias | No, four places are exact (D7). Two launches avoid the question |
| J1: does the group path work for the shape | The index rule and the launcher checks allow it. It has never been launched with two groups (D9) |
| J2: one engine or two under `auto` | Two (D11) |
| J2: do both cards map to one class | Yes, `sm86`. That is why the rows collide (D5) |
| J2: can an install lose its text reader | Not under `auto` (D11) |
| J3: do any pinned frees exist besides the two named | Yes, the staging blocks and the tracker's (D13) |
| J4: does a photo path wait on such an event | None found. The only waits on this event type outside tests are the two in `FE/video/card.rs`. The staging copies wait on another event type. Dropping the line for photos is right |
| J5: does the source check allow `classifier` | Yes. Nothing writes it at ingest today |
| J5: an unknown class name in the fold | It hides lower sources and leaves no class (D1) |
| J5: how the goldens are made | By a script that was deleted (D19) |
| J6: may the function move to a shared crate | Yes, with one new row and two changed rows (D16) |
| J7: the revision number | The head is `0111_person_successor`. Three routes need three numbers (D2) |
| Cache: what is in the key | `export/*.py`, `export/trt/`, `export/weights/`, the `uint8` writer, the libraries, the manifest and the source file. Not the precision (D6) |

## 5. What was not checked

- Nothing was compiled and no repository test was run. D3's red tests follow from reading.
- The device behaviour of two groups, of a pinned free beside a capture and of FP16 on real text.
- The size and SHA-256 of the three published checkpoints.
- Whether the centre crop rounds the resized side exactly as Ultralytics' classify transform does. The lane compares
  the prepared input bit for bit, as E0b asks for the other models.
- The corner order in the pinned Ultralytics version. The card already asks for it.
- Whether `imageproc` passes `cargo deny` for the engine's features, and what it adds to the binary.
- The frontend files of a new stage were found by searching for the pose stage, not by building the page.
- The figures of file 10 were taken from the file and not measured again.

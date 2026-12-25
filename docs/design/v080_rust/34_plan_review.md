# 34. Review of plan 34 before any lane is coded

Read against `int/engine-speed` at `2bbcddec37` on 25 Dec 2026, by reading only. Nothing was compiled, run or
measured. The wave 1 lanes were read in git and in their worktrees, and nothing was touched there.

Paths are shortened as in the plan: `FE` = `engine/crates/frame_engine/src`, `NC` =
`engine/crates/gpu_nn/src/net/cuda`, `GN` = `engine/crates/gpu_nn/src`, `RT` = `engine/crates/gpu_runtime/src`, `Y` =
`engine/crates/yolors/src`, `K` = `engine/kernels/op-nn-kernels/src`, `KIT` = `scripts/bench/engine_speed`.

**Overall.** The direction is right and the evidence behind it is real. No card is ready exactly as written. Of 32
lanes, 13 are ready after the fixes below, 4 must be split and 15 must move. None is dropped whole, but parts of six
cards should be dropped. Seven lanes can start now in parallel once their cards are fixed.

## 1. Verdict per lane

Blind mark: **safe** = can be coded without compiling. **Risky** = will need a real compile pass. **Not blind** = do
not code before something else has been built or decided.

| Lane | Verdict | Blind mark | Problems |
|---|---|---|---|
| `fam-tiles` | Ready after fixes | Risky: the sweep is new device code. The file format, `narrow` and the arm are safe | C6, C7, C8, C9 |
| `fam-tiles-engine` | Ready after fixes, after wave 1 | Safe | C10 |
| `fam-gate-apart` | Ready after fixes, after M3 | Risky: a deletion across many files | C11 |
| `fam-tile-rule` | Ready after fixes, after M4 | Safe | C12 |
| `fam-waits` | Split: keep names and counter, cut the event part | Safe for the names. Risky for the rest | C13, C14 |
| `fam-trt-inflight` | Split in four | Not blind as one card | C15 |
| `fam-task-fp16` | Ready after fixes | Safe | C16, C9 |
| `fam-one-canvas` | Move: after wave 1, size M | Not blind: ownership change across the device trait | C3 |
| `fam-classify` | Ready after fixes | Safe | C17, C18, C19 |
| `fam-obb` | Ready after fixes | Safe | C5, C18 |
| `fam-roles`, export half | Ready after fixes | Safe | C20 |
| `fam-roles`, Rust half | Ready after fixes | Risky | C21 |
| `fam-masks` | Split in three | Not blind for the kernel and the second pass. Safe for the reference | C1, C4 |
| `fam-segment` | Move: after the mask kernel is built | Not blind | C4 |
| `fam-roles-tasks` | Move: a table row, not a card | Not blind | C22 |
| `fam-route-classify`, `fam-route-segment`, `fam-route-obb` | Move: the owner decides, and each needs its own card | Not blind | C22, C27 |
| `fam-ptx-lint` | Split: keep the lint, drop the bank test | Safe | C23 |
| `fam-k-norm` | Move: it has no card | Not blind | C1, C2 |
| `fam-k-gate`, `fam-k-epilogue`, `fam-k-yolo11-tail`, `fam-k-staged`, `fam-k-gelu` | Move: table rows, and each waits for a measurement | Not blind | C1, C22 |
| `fam-matmul-tune` | Move: after M1, needs a card | Risky | C22 |
| `fam-text-graphs` | Move: waits for the owner | Risky | C22 |
| `fam-idle-batch` | Ready after fixes, after wave 1 | Safe for the rule. The test rewrites are the work | C24 |
| `fam-sizing` | Move: needs M6 and a card | Safe later | C22, section 4 |
| `fam-loadgen` | Ready after fixes | Safe | C25 |
| `fam-trace` | Ready after fixes | Safe for the arithmetic, risky for the table names | C26 |
| `fam-kitplans` | Ready after fixes, after `fam-loadgen` | Safe | C26 |

## 2. Problems

The first five matter most. After them the order follows the plan.

### C1. A kernel lane cannot do what the plan tells it to do (`fam-k-norm`, `fam-masks`, every `fam-k-*`)

**Evidence.** The plan says a kernel lane adds a `manifest.toml` row with `state = "source-only"`. The state belongs
to an **area**, not to an entry (`engine/kernels/manifest.toml:3-9`). The areas `norm`, `yolo` and `convmma` are
`built` today. In a built area `cargo xtask kernels check` requires every listed entry to be in the committed PTX
(`engine/xtask/src/kernels/check.rs:189-197`) and the source hash to match the manifest. If the lane flips the area to
`source-only`, the area drops out of the embed module (`check.rs:49-62`) and any default build with kernels on is
refused (`check.rs:206`). The check is a commit hook (`.pre-commit-config.yaml:684-690`).

**Why it matters.** The source of a new kernel in an existing area can be neither committed nor merged before the
kernel is built in stage B. A lane that depends on it cannot be compiled in stage A.

**Fix.** Replace the sentence in section A (row "Kernels") and the first paragraph of group 6 with:

> An area that is already built stays `built`. A kernel lane writes the source, the entry name in `entry_points`, the
> tolerance row, the launcher, the host reference and the host tests, and leaves its worktree uncommitted. The hook
> `engine-kernels` stays red until the coordinator has built the area in stage B. The commit holds the source, the
> PTX, the cubins, the manifest hashes and the callers together. No other lane is merged on top of an unbuilt kernel
> lane.

### C2. `fam-k-norm` is marked "now" and has no card

**Evidence.** It is one table row in group 6: no file list, no entry signature, no caller list, no test, no proof. Its
third part, the finite guard folded into the arg-max, changes the captured pass in `NC/trunk/session.rs:285-300`. The
plan itself gives that file to `speed-ocr`. The review `04` limits the idea to the class scores, because the box maps
would lose a guard they have today (`04_rust_kernels.md:226`).

**Why it matters.** A mid-size model would invent the interface. The arg-max is called from five places.

**Fix.** Do not start it. Write the card with these facts:

> Files: `K/norm/select.rs`, `engine/kernels/manifest.toml`, `engine/kernels/tolerances.toml`, `GN/kernels/norm.rs`
> (entry list at 24, the launcher `argmax` at 325), `GN/reference/select.rs`, `NC/run_heads.rs` (29, 178, 263),
> `NC/run/best_read.rs`, `NC/op_info.rs` (118 to 155), `NC/lower.rs`, tests `exact_kernels.rs`, `net_nms.rs:389`,
> `net_cuda_lower.rs:201`, `net_heads.rs:403`, `tests/gpu/norm.rs`, `reference_hand_values.rs`. Part 1: the narrow
> arg-max. Part 2: the one-class skip, Rust only. Part 3, the guard, is its own card after `speed-ocr` is merged.

Part 2 needs no kernel build. It may become the first Rust-only item.

### C3. One canvas for two calls is not a small change, and it needs files wave 1 holds (`fam-one-canvas`)

**Evidence.**

- The place a reader leaves its event holds **one** event: `Consumed(Mutex<Option<Arc<dyn Completion>>>)`, and
  `queued` overwrites it (`NC/run/handoff.rs:58-73`). Two models read on two streams. The second report replaces the
  first. The slot could then be given back while the first model still copies from it. The job counter of `Handoff`
  does count two jobs (`FE/models/job.rs:110-190`), so only the event is wrong.
- A call **owns** its slice. `ModelCall.slice` is a `D::Input` by value, `Device::infer` returns it, and `PhotoCalls`
  frees its bytes per call (`FE/photo/device.rs:230-244`, `FE/photo/calls.rs:313-396`). `Input` has no `Clone` and
  gives the slot back on drop (`FE/engine/slots.rs:100-120`). There is no "clone of its input range" to take.
- `FE/photo/device.rs`, `FE/photo/fake.rs`, `FE/engine/gpu.rs` and `FE/engine/slots.rs` are `speed-admit`'s, and
  `FE/models/job.rs` is `speed-ocr`'s. A late branch waits for its condition, so a shared canvas must also survive
  `late.rs`.

**Why it matters.** As written it either stops at once or frees device memory that is still being read.

**Fix.** Set "Base: after wave 1", "Size: M", and replace the change text with:

> 1. `Consumed` keeps a list. `queued` pushes, and `completion` answers complete only when every pushed event is
>    complete. A host test with two flags covers it. 2. The shared slice is an `Arc<D::Input>` in `ModelCall`,
>    `PhotoCalls::send` and the return of `Device::infer`. The slot goes back when the last holder drops it. 3.
>    `PhotoCalls` counts the bytes once and releases them with the last call. 4. A shared canvas is made only between
>    calls that leave in the same round. A late branch keeps its own. 5. Files: `NC/run/handoff.rs`,
>    `FE/models/job.rs`, `FE/photo/{device,calls,rounds,late,fake}.rs`, `FE/engine/{gpu,slots}.rs`.

The gain is one resample per photo, and only on plans with two detectors of equal input or with pose. Run it only if
the `detect_pose` row of M8 shows the cost.

### C4. The mask cards lack the second pass, its files and a live prototype buffer (`fam-masks`, `fam-segment`)

**Evidence.**

- **Nothing keeps the prototypes.** `Program` has one `output`. Once `Step::Masks` leaves the program, no step reads
  the prototypes after the head, so the arena planner may give their bytes to another buffer. In an FP16 program the
  cast to FP32 stood in front of the masks step, so the prototypes may stay FP16.
- **The caller cannot reach `masks_for`.** The engine calls `DetectRun::detect` and then `YoloForward::answer(&self)`,
  which narrows. The kept pairs exist only after `detect` returned. The trait has no method for a second pass.
- **"`DetectRun::launch` keeps its default" is false.** `YoloDevice` overrides `launch` and `finish` for every task
  (`FE/models/device.rs`, from about line 325).
- **Many files are missing.** `Step::Masks` and `Masks` are also named in `GN/net/program.rs` (310, 602, 957),
  `GN/net/host.rs:362`, `GN/net/host/segpose.rs`, `NC/lower.rs` (27, 430, 733), `NC/run.rs:759`, `NC/op_info.rs:162`,
  `NC/mod.rs:98`, `GN/kernels/yolo.rs` (33, 97), `GN/kernels/yolo/task.rs` (71, 338, 392), `Y/arch/tail.rs:110`,
  `Y/reference/tasks.rs`, `Y/bin/yolors.rs:273`, `Y/exec/{mod,device}.rs`, the tests `numerics_segpose.rs`,
  `net_segpose.rs`, `tests/gpu/segpose.rs`, `device_gpu.rs`, `real_model_gpu.rs`, and
  `scripts/native_parity/real_compare.py`, which judges masks at input size.
- **The bar compares with something the card deletes.** The full-size kernels go in the same change.

**The arithmetic is right.** 160 x 160 bits are 3,200 bytes. 300 rows are 960 KB. Rows with 32 coefficients are 45.6
KB. Today's form is 409,600 bytes a row. The claim "never coarser than the prototypes" holds up to a 640 input only,
because the prototype map is a quarter of the input. A grid over the box does make the letterbox undo the undo of the
box.

**Fix.** Split into three cards and order `fam-segment` after the build (E1).

> `fam-masks-ref` (safe now, after `fam-task-fp16`): the grid as a pure host function in `GN/reference/segpose.rs` and
> its fixture bytes. The oracle is PyTorch's `grid_sample` (bilinear, `align_corners=False`, border padding) over
> coefficients times prototypes, written by `make_task_fixtures.py`, so the expected bytes do not come from our code.
> Rule: a grid point is a continuous input coordinate. The prototype coordinate is `x * mask_w / input_w - 0.5`,
> clamped to the map. The existing `taps(o)` adds the half pixel for a pixel index, so it must not be applied twice.
>
> `fam-masks-kernel` (kernel lane): the entry, the launcher and the device test. It adds and deletes nothing else.
>
> `fam-segment`: `Program` gains `kept: Vec<BufferId>`, buffers the planner keeps live to the end, in FP32. The
> segment head lists its prototypes there. `DetectRun` gains `fn masks(&mut self, pairs: &[(usize, usize)]) ->
> Result<Vec<u8>, Fault>` with a default that refuses, and `YoloForward::answer` takes `&mut self`.
> `YoloDevice::launch` answers `Launch::Done` for a segment model. The old masks step and both old kernels are deleted
> here, with every file of the list above. The full-size side of the accuracy bar is the Ultralytics model in PyTorch,
> not our deleted kernel.

### C5. The angle rule is not the reference's, and the undo function has no caller (`fam-obb`)

**Evidence.** The Ultralytics page "Oriented Bounding Boxes Object Detection"
(`https://docs.ultralytics.com/tasks/obb/`) says: a box and its half turn are the same box. **Labels** use the
long-edge form: `w >= h`, radians in `[-pi/4, 3pi/4)`, measured clockwise from the x axis to the `w` edge.
**Predictions are not canonicalised** and may report `w < h`. It says the `[0, 90)` degree form is not applied at
training or inference. The dataset page (`https://docs.ultralytics.com/datasets/obb/`) states no angle range. Our head
follows this and serves the angle as the head made it (`Y/heads/obb.rs:15`, `Y/detections.rs:63`). The card's range
`[0, pi)` is a third form. The card also puts a letterbox undo in `oriented.rs` "for the product route and tested
here". Only a test would call it, so rustc or `check_rust_unused_pub.py` refuses it.

**Fix.** Replace changes 3 and 4 and drop the file `oriented.rs`:

> The tensor answer carries the head's own `cx, cy, w, h, score, class, angle`, as Ultralytics' predictions do. The
> doc comment says so. No rule is applied in this card. The canonical form and the letterbox undo belong to
> `fam-route-obb`, their first caller. There the form is the documented one: `w >= h`, angle in `[-pi/4, 3pi/4)`. For
> `w == h` the angle is reduced to `[-pi/4, pi/4)`, so a square has one form. Reduce with `rem_euclid` and map a
> result equal to the modulus to the lower end.

Replace the angle tests with: `pack_kind` writes seven values in this order, zero padded, and `narrowed` applies
`conf` and `max_det` and nothing else. `OrientedDetections::from_rows` already drops rows with score 0. The helper
`keep_asked` works on `Detection` and runs the repeat pass, so oriented rows need their own small function.

### C6. The narrow table cannot be written as described, and nothing writes the arm (`fam-tiles`)

**Evidence.** M4 calls `yolors tune --rule narrow --write` "host only, no card". The new file needs a `card`, and
`bench --tiles` refuses a table of another card. M3 needs a file with `test_arms: ["gate_apart"]`, and no command
writes one.

**Fix.**

> `yolors tune` gains `--card-name <name> --compute-capability <major.minor>` (both required with `--write`) and
> `--arm <word>`, repeatable. `--write` without `--rule` writes an empty `entries` list, which means "the rule". So
> M3's two files are `tune --write` with and without `--arm gate_apart`.

`--arm` and `--rule` are deleted in the commits the card already names.

### C7. The buckets do not separate batch 8 from batch 2 (`fam-tiles`, M4, M5)

**Evidence.** `BatchBucket` is 0 to 1, 2 to 8 and 9 and more (`GN/net/tune.rs:115-126`). The wide rule starts at 8
(`tune.rs:131`), inside the middle bucket. A narrow table therefore also decides batches 2 to 7, and a sweep at 8 pins
its tile on batch 2.

**Fix.** Add to changes 3 and 5:

> A row's tile is chosen at the bucket's representative batch: 1, 8 and 16. The doc comment of `record` says that one
> row serves the whole bucket. The sweep also times the picked tile at batch 2 and 4 and prints a warning when the
> rule's tile is faster there beyond the spread. Buckets are not changed in this lane.

### C8. Wrong counts, a missing file and an unwritable test (`fam-tiles`)

- `Fused::SeGate.steps()` is 3 (`NC/fuse16.rs:34`). The joined gate is one launch and the arm gives three, so the arm
  has **two** launches more, not one. Put the test in `engine/crates/gpu_nn/tests/fuse16_lowering.rs`, which already
  has `gate_program` and `gates`. Add that file to the list.
- When `joined_gate()` is false the variable `fused` itself must become `None` before the loop advances. The loop adds
  `Fused::steps` to the index (`NC/lower16.rs`, about line 140) and would skip two steps otherwise.
- Add `Y/exec/mod.rs` (the module line of `sweep`), `engine/crates/yolors/tests/bench_cli.rs` (builds `Request`) and
  the tests inside `GN/net/tune.rs` that build a bare array.
- "A table of another card is refused by `bench`" can be a host test only if the comparison is a pure function. Add
  `fn check_card(&self, card: &TableCard) -> Result<(), TuneFileError>` to `TuneTable`, called by `bench` and by
  `fam-tiles-engine`.
- The program route for a forced tile is `impl TileChoice for Fixed` with `launches_fp16` and a `Runner` in
  `engine/crates/gpu_nn/tests/gpu/values.rs`. The file the card names, `fusions.rs`, builds no program. It calls
  `ConvMma::conv` with a tile.

### C9. Two "now" lanes edit the same file (`fam-tiles`, `fam-task-fp16`)

**Evidence.** Both add a `[[test]]` entry to `engine/crates/yolors/Cargo.toml`. The plan says the nine lanes are
disjoint.

**Fix.** The coordinator adds both entries when it merges. Each lane gives its four lines in its hand-back and does
not edit the file. A `[[test]]` entry cannot be added early, because cargo refuses an entry whose file does not exist.

### C10. One crate does not read the engine's tile table (`fam-tiles-engine`)

**Evidence.** The card says `vit_rs` receives the table by reference.
`engine/crates/vit_rs/src/exec/device/captured.rs:106` makes its own `TuneTable::new()`. That covers the plate reader
and MobileCLIP. `faces_rs` and `ppocr_rs` do take it.

**Fix.** Either add that file and its callers to the list, or write: "The plate reader and MobileCLIP keep the rule.
The start log says which families read the table." The second is enough for M3 and M4. Also add to the files:
`engine/crates/frame_engine/tests/golden/settings_cases.json`, `FE/settings.rs` if the key list stays there, and the
generated `environment-reference.mdx`. A malformed file must refuse the start through `check_card` of C8.

### C11. The deletion list is about half complete (`fam-gate-apart`)

**Fix.** Add: `NC/run16.rs:204`, `NC/run.rs:776`, `NC/op_info.rs` (87, 173), `NC/lower.rs` (20, 458), `NC/mod.rs:80`,
`NC/fuse16.rs`, `GN/reference/convmma.rs:390-410`, and the tests `fuse16_lowering.rs`, `numerics_fusions.rs`,
`kernel_abi.rs` and `tests/gpu/fusions.rs`. The entry list in `GN/kernels/convmma.rs` (167, 185, 291, 420) is compared
with the manifest by `kernel_abi.rs:59`. So the entry **name** stays in the host list in step 1 and leaves with the
kernel in step 2. If M3 confirms the loss, prefer doing both steps in one kernel build. Then no leftover exists.

### C12. The tile rule contradicts its own test and knows three card classes only (`fam-tile-rule`)

**Evidence.** The arithmetic is right: 48 KB for 128 x 64, 64 KB for 128 x 128 and 96 KB for 128 x 256, with four
stages. At 100 KB only 128 x 64 fits twice. The text says 128 x 64 stays in the rule. The test says a key that picked
128 x 128 now picks a **64-row** tile. Both cannot hold if `wide_tile` just walks on to the next tile. The limit is
given for 8.0, 8.6 and 8.9 only, and the engine also serves 9.0 and 12.0.

**Fix.**

> A key whose own wide tile does not fit twice takes the narrow rule. It does not take a narrower wide tile. The bytes
> come from `Tile::shared_bytes()` (`GN/kernels/convmma.rs:100`), which exists. Add no second formula. A compute
> capability that is not in the list uses 100 KB.

### C13. Two of the three events are not waited for while photos are served (`fam-waits`, change 1)

**Evidence.**

- `RT/cuda.rs:231` is the event of a pinned pool block. The only pool the engine builds is the **upload** pool of the
  weight store (`RT/weights.rs:190`). Its waits happen at load.
- `gpu_video/src/session.rs:548` is recorded and waited for by other streams on the card. No host code synchronises on
  it.
- `gpu_frame`'s `Event::synchronize` has one caller, the fence of a video slot (`FE/video/card.rs:171`).
- The waits of the photo path are `stream.synchronize()` in `NC/run/readback.rs:150` and `NC/run/rows_read.rs:202`,
  which follow the context flag wave 1 sets, and the block events of `NC/graph/launch.rs:64`, which already block in
  **every** mode.

NVIDIA's page "Event Management" confirms the rule itself: a wait blocks only on an event made with
`CU_EVENT_BLOCKING_SYNC` and otherwise spins (`https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html`).

**Why it matters.** The change costs a constructor change through four crates and would show nothing in M2. The
construction site named is wrong as well: `CudaDevice::open_on` is called in `FE/engine/gpu_native.rs:59`, not in
`FE/engine/mod.rs`. `WaitMode` cannot move to `gpu_ctx_gate` as it is, because that crate must stay free of CUDA
(`check_layering.py:373`) and the type names driver flags.

**Fix.** Drop the pinned pool and the video session. Keep one line: `gpu_frame`'s `Event::record_raw` adds the flag
when the context's mode is `block`, with the mode stored on `Context` by `set_wait_mode`. Then write into M2: "`spin`
does not reach the launched batches of our own executor. Their events always block." If M2 needs a true spin leg,
`NC/graph/launch.rs:64` is the place.

### C14. The wait counter misses the wait it is meant to count, and names need a source for the number (`fam-waits`, changes 2 and 3)

**Evidence.** A detector call on our executor goes through `launch` and `finish`. It waits at `NC/graph/launch.rs` 344
or 368, which is not in the file list. The test "exactly one wait" would count zero. The TensorRT session waits
through `Bound::read` in `readback.rs`, so that side is covered.

`ModelRunner::spawn(model, core, clock, setup_timeout, setup)` does not know a load order (`RT/runner.rs:251`). `m`,
two digits, a dash and 11 characters are 15, so three digits do not fit, and a long-lived engine reloads models.

**Fix.**

> Add `NC/graph/launch.rs` to the files and count at both `synchronize` calls there. `TransferSink::stream_wait` has a
> default empty body, so only the test sink implements it. Thread name: `m<NN>-<first 11 bytes of the model>`, `NN`
> from a process-wide counter in `runner.rs`, modulo 100, cut on a character boundary. The name builder is a pure
> function with the host test. Update `tests/bench/test_engine_speed_thread_time.py` (58, 66) and `KIT/README.md`
> where they show `gpu-model-`.

If the counter has no reader besides tests, say so in its doc comment and why (`check_rust_unused_pub.py` accepts the
call sites).

### C15. Two TensorRT batches in flight is four changes, and the shared buffers are missing (`fam-trt-inflight`)

**Evidence.** The design is sound for one session. All commands go on one stream, the copy out is queued before the
next replay, and each batch has its own pinned block (`NC/graph/launch.rs:1-33`). `gpu_trt` needs no change: the
engine is enqueued inside a captured graph (`NC/trunk/session.rs:1-14`). But:

- Sessions of one text engine **share** the arena, the input and **one** pinned block (`TrunkBuffers`,
  `session.rs:138-186`). With two batches in flight the second would overwrite the first one's answer. The block pool
  must live in `TrunkBuffers`, and `SharedSizes.read` must count two blocks.
- `range.rs` makes sessions on demand and gives them up again (`ShapeSlots`, and `ContextPool`, which switches a
  context's profile). Doing that while a batch of that context is on the stream is not allowed. The card does not say
  who waits.
- `TrunkRun` (`FE/models/trt/detect.rs:211`) needs the launch methods too. It has nine implementers, most of them test
  doubles. Defaults that answer `Launch::Done` keep them.
- The waits of `launch.rs` are methods of `CapturedSession`. "Move behind both session kinds" is a refactor of a
  tested file.

**Fix.** Split, each compiled before the next starts:

> (a) A pure move: `Block`, `Blocks` and `Launched` into `NC/launched.rs`, used by `CapturedSession` only. No
> behaviour change. (b) `TrunkSession::launch_from_device` and `wait_read` with a block pool in `TrunkBuffers`, and
> the detector. (c) The compact read, faces and embedders. (d) The text networks, after `speed-ocr`: `range.rs` lands
> every batch in flight before it makes, switches or drops a session.

The device test compares two launched batches with two **separate blocking runs of a fresh session**, not with values
the launch path made.

### C16. The FP16 proof proves less than it says (`fam-task-fp16`)

**Evidence.**

- `real_compare.py:366` accepts `detect`, `segment` and `pose` only. `oracle_yolo_task.py:86` refuses other tasks too.
  Both the reference and the judge are missing for oriented boxes and classify.
- The judges read `{out}.fp32` only (`real_models.toml:118-122`). `OP_REAL_FP16 = "1"` today proves "it loads and is
  finite". No judge reads the FP16 rows.
- The writer panics for these answers: `flat()` in `engine/crates/yolors/tests/real_model_gpu.rs`. The card does not
  list the file.
- `real_models.toml` has 640 letterbox inputs. Oriented models need 1024 and classify needs a 224 centre crop from
  `real_inputs.py`.

**Fix.** Add to the files: `real_model_gpu.rs`, `real_inputs.py`, `real_oracle.py`, `oracle_yolo_task.py`,
`real_compare.py` and `tests/native/test_real_weights_tools.py`. Add to the change: "Each task row gets a second judge
that reads `{out}.fp16`, with the FP16 bars of the `native` profile. A bar that does not exist is proposed in the
hand-back, not invented." The FP32 comparison on tiny fixtures exists for six of the eight. `tiny_seg11` and
`tiny_pose11` are new. "Red first is not possible" is fair for the device file. The two new judges are Python and must
have a red-first test.

### C17. Classify: the refusal goes in another function, and an existing test must change (`fam-classify`)

**Evidence and fix.**

- `narrowed` returns an `Answer` and also runs for a call that asks for nothing. The refusal belongs in
  `YoloForward::setting()` (`FE/models/yolo.rs:416-440`), which already refuses `iou` and `agnostic` with
  `Fault::Refused`. In `narrowed` a classifier passes through.
- `FE/models/yolo_tests.rs:396-407` asserts that segment, oriented and classify are refused with `YoloError::Task`. It
  is not in the list and fails after this card. Edit it here, in `fam-obb` and in `fam-segment`. After `fam-segment`
  no task is refused, so `YoloError::Task` and its arm are deleted there. Say so in that card.
- The rename of `pose_head` also touches `FE/models/executor.rs` (171, 187), `executor/sessions.rs:364`,
  `executor/sessions/tests/no_tensorrt_form.rs:23-25`, `FE/models/metrics.rs:51`,
  `engine/crates/frame_engine/tests/golden/metrics_families.json` (the help text), and the pages `model-export.mdx:92`
  and `frame-engine-and-ingest.mdx:76`. `speed-video` holds the last page. The lane leaves that line to the
  coordinator.
- `Job::yolo` gives every model the rectangular shapes when that setting is on (`FE/models/families.rs`, about line
  488, `detector_shapes`). A square classifier would be built at three shapes. Add: "Rectangular shapes apply to
  `Task::Detect` only. Pose keeps what it does today."

### C18. The three tracked model configs should not be added (`fam-classify`, `fam-obb`, `fam-segment`)

**Evidence.** The plan says a config in `models/` plus a `tensor_models` entry is what makes a task reachable. It is
not. The front serves a model the contract does not pin from the repository's own `config.pbtxt` (`Table::Held`,
`FE/front/tensor.rs:316-361`, `FE/repository/native.rs:473-494`). So a folder with weights is enough, as for a
promoted detector. A tracked config without weights costs: a contract entry, the table in `repository_configs.rs`, the
install seed, a model in every list that never loads, and a refusal text that speaks of plates
(`FE/models/trt/needed.rs:257-290`, tests in `trt/needed/tests.rs:554-571`). The UINT8 `masks` output would also break
`every_tabled_model_round_trips_its_bytes_through_the_stub` (`FE/front/tensor/families_tests.rs`), which knows FP32
and INT32 outputs only.

No test sends a real tensor call through `Table::Held`. So the route is real and is **not** a tested path today.

**Fix.** In all three cards replace the config step with:

> No file under `models/` and no name in `USER_SUPPLIED`. The device test `yolo_tasks_device.rs` writes a temporary
> repository (the tiny fixture's weights, its `model.json` and a `config.pbtxt`), loads it through the repository
> service and sends a `ModelInfer` through the front. A host test does the same with the stub family, so the `Held`
> route is covered without a card.

Then the contract does not change in these cards. The configs come with the recipe in group 5.

### C19. The classify preprocessing question can be answered now (`fam-classify`, change 5)

See section 4. Neither frame recipe fits. `center_crop_bilinear` is close and not equal. The lane needs no research.
Delete change 5 and move the sentence into `fam-route-classify`.

### C20. The export half needs four more statements (`fam-roles`, export)

- **Do not raise `RECIPE_VERSION`** in `export/trt/engine_key.py`. Its comment says it changes when a source changes
  what a plan is. Raising it makes every installed engine stale. State: "The detect plan does not change, so the
  version stays."
- A pinned ONNX hash breaks on the next torch or onnx upgrade. Test instead that the cut list of a detector and the
  cut file's bytes are equal between the old rule, written out in the test, and the new one, on a synthetic model.
- `prove_identity` in `export/trt/sources/yolo.py` compares every map that is not the box map with class scores. Key
  points would be compared with scores. The numpy forward in `export/weights/yolo_numpy.py` must give the key-point
  map.
- `prepare` refuses every task but `detect`. Name the line in the change.

Existing engines stay valid. The key digests the ONNX, the weights, the source, TensorRT, the card and the build
options. The role names are not in it.

### C21. The Rust half checks roles at the wrong place (`fam-roles`, Rust)

`FE/models/trt/trunk.rs` needs no type change. `RoleMaps` is a list of `(role, buffer)`. An engine that lacks a role
the tail needs is already refused at layout, as `LayoutError::MapCount` (`NC/trunk/layout.rs`, `check_shape`). The
message names counts, not the role. Add: "`Plan::of` names the missing role before the layout is made."
`Y/arch/tail.rs` already sorts key points into the head, so expect no edit there. The metric reason of a pose model
without an engine becomes `engine_missing`, so `no_tensorrt_form.rs` changes again.

### C22. Twelve more lanes are rows in a table, not cards

`fam-roles-tasks`, the three routes, the five conditional kernel lanes, `fam-matmul-tune`, `fam-text-graphs` and
`fam-sizing` have no file list a lane could follow. That is fine for work that waits. Add one line under group 6 and
section D: "A lane without a card is not started. Its card is written when its measurement or decision is in, and
reviewed like this one."

`fam-matmul-tune` note: `PlanStore` (`RT/plans.rs`) is dead code today. `rg` finds no user outside its own file. If M1
does not ask for it, delete it instead of leaving it for this lane.

### C23. The bank test checks a copy of the rule, and the allow-list sits in the kernel lane's folder (`fam-ptx-lint`)

**Evidence.** The host test would mirror the kernel's index rule in `gpu_nn/tests` and check the mirror. If the kernel
is wrong, the test stays green. The kernel crate has no host tests to call. The rule is also stated wrongly for
tensor-core loads: one `ldmatrix` reads eight rows of 16 bytes, four words each, not 32 separate words.

`engine/kernels/` belongs to the one kernel lane at that time.

**Fix.** Drop the bank test. Put the allow-list at `engine/xtask/src/kernels/stack_allowed.toml`. Add:

> The list holds one `file entry reason` row per entry. A row that no longer matches a depot fails as stale, so the
> list can only shrink. `problems` keeps its signature, and the new rule is a second function beside it, called at
> `check.rs:197`. Count declarations (`.local ... __local_depot`), not every line that names the depot.

The committed PTX has 50 lines with the word: 34 in `convmma.sm80`, 6 in `yolo.sm75`, 4 in `obb.sm75`, 4 in
`vit16.sm80`, 2 in `anchor.sm75`. That is about half as many entries. A depot is not always a spill. An array indexed
at run time also makes one. The reason in the list says which it is.

### C24. The idle rule breaks more tests than the card names (`fam-idle-batch`)

**Evidence.** The function is `BatcherCore::poll(&mut self, now)`. It has 48 calls in
`engine/crates/gpu_sched/tests/batcher.rs` (30) and `tests/rows.rs` (18). The second file is not listed. Four tests
rely on a call that waits on an idle runner:

- `engine/crates/gpu_runtime/tests/runner.rs:216`, a 600 s delay released by a zero-delay call.
- `engine/crates/gpu_runtime/tests/registry.rs`: the full queue (60 s delay), the call that expires while queued (200
  ms), and the cut after a shrink (2 s).

`FE/models/tests.rs` (from 719, 802 and 837) uses delays the same way, and `speed-ocr` has that file open.

**Fix.** Add these files. Add the rule for rewriting them: "A test that needs calls to wait keeps the runner busy with
a held batch, as `FakeStream.hold_first` does. No test is loosened." Say also that the 48 calls go through a small
helper `poll_busy(now)` in the tests, so their meaning does not change.

The design is sound. The runner answers a batch in flight before it sleeps, so "idle" follows at once, and calls
gather while the card works. A TensorRT launch that runs to its end leaves nothing in flight, so it is always "idle"
between batches, and calls gather during the run. The video caller already passes a zero delay.

### C25. The answers hash would differ between two equal arms (`fam-loadgen`)

**Evidence.** The client runs for a **time window** and walks the list round robin (`exchange.rs:100-170`). A faster
arm answers more photos, so the set of photos differs, and a digest over "the photos" differs with it. Two kinds of
output are also handled wrongly. BOOL outputs (`crop_embedded`, `face_embedded`, `face_expressed`) are missing
from the discrete list. INT64 sums and JPEG bytes (`blur_sums`, `box_exposure`, `face_blur_sums`, `crop_jpegs`) follow float
boxes, so they can move with the last digit of a box.

**Why it matters.** M3, M4 and the refusal in `report.py` rest on this digest. They would refuse correct arms.

**Fix.**

> Keep one digest per list index, over the warm-up and the window. A photo answered twice with different discrete
> digests is counted in `answers.unstable`. The row carries `answers.photos` (distinct photos seen) and
> `answers.list_photos`. The combined digest is set only when every photo of the list was seen, and is null otherwise.
> `--answers-out FILE` writes one line per photo, and `report.py compare` compares the photos both arms saw.
> `discrete` covers `det_classes`, `det_source`, `region_classes`, `region_counts`, `pose_classes`, `face_overflow`,
> `ocr_overflow`, `ocr_texts`, `size`, `status` and the BOOL outputs, by name. Every other output is in `all`. "No
> answer change" needs equal discrete digests for all shared photos **beyond the photos that also differ between the
> two A legs**.

Files missing from the card: `measure.rs` (builds the row at 204 to 265), `commands.rs` (the option), `list.rs` if the
index needs a name, and the two readers that refuse another schema: `scripts/research/bench3/clients/loadgen.py:24`
and `tests/research_scripts/test_bench3_clients.py:24`. `sha2` is a dependency already. The kit records the card's
power and temperature since `7546a9ca86` (`photo_rows.sh`, `report.py mean_power`). So change 2 is a duplicate. Drop
it, or replace the kit's sampler with it in one lane. Dropping is cheaper.

### C26. M1 waits for a lane that M1 is supposed to order (`fam-trace`, `fam-kitplans`)

**Evidence.** `trace_split.py` matches threads by the names of `fam-waits`. M1 also decides whether `fam-waits` goes
first. M1 needs a plan "`library_full` without the text branch", which no lane writes. `plan` files exist for
`only_ocr`.

**Fix.** `fam-trace`: "Group by thread id. The name is a label only. `--thread-prefix` defaults to `gpu-model-` and
takes the new form later. The lane reads the table names of the export from the Nsight Systems guide and names the
version. A missing table is an error that names it." Add a line in `KIT/README.md`, or `check_unreferenced_files.py`
refuses the new script. Note in M1 that node-level graph tracing adds time to each node, so its shares are used and
its totals are not.

`fam-kitplans`: `speed-benchkit2` is merged, so it waits for `fam-loadgen` only. Add the plan `library_full_no_ocr`.
The other plans' JSON is in `12_yolo_family.md` from line 353.

### C27. What is missing for the owner's four points

1. **No way to install the three new tasks.** `export/weights/yolo.py` converts all five tasks
   (`export/README.md:38`). No page says how a user puts such a model in the repository, and an upload answers
   `task_not_served` (`src/domain/model_families.py:52`). Until group 5 the work of group 4 is reachable only by an
   operator who copies a folder. Say this in section F, decision 2.
2. **Point 1, "works next to the others".** No row runs several YOLO26 tasks in one engine at once and reports card
   memory. Add to M8: load detect, pose, oriented and classify together, report memory and photos per second.
3. **Point 2, the documented list.** The plan has no table "TensorRT technique, our state, lane". File `13` has the
   parts. Add one table to group 6, with a row and a reason for each technique that will not be copied.
4. **Point 3, sizing.** Group 7 sizes batches by time only. The batch cap falls after an out-of-memory error
   (`RT/unit.rs:158`, `shrink_below`). State whether a memory-based size at load is wanted or is left to `fam-sizing`.
5. **Classify is the named use**, on detection crops. The engine half without `fam-route-classify` gives the owner
   nothing he can use. Offer that route as the first question to him, before segment.

### C28. Smaller rule breaks

- Section D's list of wave 1 files is out of date. See section 3.
- `fam-obb` and `fam-segment` say "`YoloForward::answer` emits". Each adds a match arm to a file at 660 lines, which
  is fine. `FE/models/families.rs` is at 897, so new code goes into `FE/models/yolo/`.
- `Y/lib.rs:9-10` is indeed stale: YOLO11's one-to-many heads are built. Fix it in `fam-classify`, as the card says.
- No paired TensorRT figure was found in the plan. No card carries a class index across a boundary. No test is judged
  by wall-clock time. No compatibility shim is planned.
- `op_frame_engine_model_executor` changes a label value. The card must add a `CHANGELOG.md` line, since dashboards
  may read it.

## 3. File overlaps

Wave 1's real file sets, from git and the worktrees, where they differ from the plan's section D:

- `speed-runtime` also holds `src/config/env_catalog.toml`, `settings_cases.json`, `environment-reference.mdx`,
  `operations/frame-engine.mdx` and `gpu_frame/src/lib.rs`.
- `speed-crops` also holds `FE/engine/mod.rs`, which `speed-runtime` holds too, and `photo/quality_tests.rs`.
- `speed-admit` also holds `gpu_frame/src/budget.rs` and `photo/tests_admit.rs`.
- `speed-ocr` has one commit and more staged work. It holds `engine/Cargo.toml`, `engine/Cargo.lock`,
  `frame_engine/Cargo.toml`, `ATTRIBUTION.md`, `FE/models/{in_process,job,rows,stub,tests,wired}.rs`,
  `models/tests/call_limit.rs`, `models/trt/ocr.rs`, `gpu_frame/src/model_calls.rs`, `env_catalog.toml` and the two
  docs pages of `speed-runtime`. It has not touched `models/{device,metrics}.rs`, `trt/{device,range}.rs`, `NC/run.rs`
  or `NC/trunk/session.rs`, which the plan reserves for it.
- `speed-video` also holds `architecture/frame-engine-and-ingest.mdx`, `gpu_track/src/dcf/device.rs` and
  `gpu_frame/src/cuda/tests.rs`.

| File | Lanes | Ordered today | Action |
|---|---|---|---|
| `engine/crates/yolors/Cargo.toml` | `fam-tiles`, `fam-task-fp16` | **no** | C9 |
| `engine/kernels/` | `fam-k-norm`, `fam-ptx-lint` | **no** | C23, move the allow-list |
| `architecture/frame-engine-and-ingest.mdx` | `fam-classify`, `speed-video` | **no** | The coordinator edits the line after the merge |
| `FE/models/metrics.rs` | `fam-classify`, `speed-ocr` (reserved) | **no** | One comment line. Edit after the merge |
| `FE/photo/{device,fake}.rs`, `FE/engine/{gpu,slots}.rs`, `FE/models/job.rs` | `fam-one-canvas`, `speed-admit`, `speed-ocr` | **no** | C3, after wave 1 |
| `engine/crates/yolors/tests/real_model_gpu.rs`, `scripts/native_parity/real_compare.py` | `fam-task-fp16`, `fam-masks`, `fam-segment` | **no** | `fam-task-fp16` first |
| `engine/crates/gpu_nn/tests/fuse16_lowering.rs` | `fam-tiles`, `fam-gate-apart` | yes, by M3 | none |
| `NC/graph/launch.rs` | `fam-waits`, `fam-trt-inflight` | yes | Add it to `fam-waits` |
| `NC/run/readback.rs` | `fam-waits`, `fam-trt-inflight` | yes | none |
| `NC/trunk/session.rs` | `speed-ocr` (reserved), `fam-k-norm` part 3, `fam-trt-inflight` | **no** for `fam-k-norm` | C2 |
| `NC/{lower,op_info,run_heads}.rs`, `GN/net/program.rs` | `fam-k-norm`, `fam-masks`, `fam-segment`, `fam-gate-apart` | partly | One at a time, in the order of group 6 |
| `FE/models/{yolo,yolo_tests,families}.rs`, `executor.rs`, `trt/needed.rs` | `fam-classify`, `fam-obb`, `fam-roles` Rust, `fam-segment` | yes | none |
| `RT/runner.rs` | `speed-runtime`, `fam-waits`, `fam-idle-batch` | **no** between the last two | `fam-waits` first |
| `KIT/{report.py,README.md}` | `fam-trace` (one line), `fam-kitplans` | yes, `fam-trace` starts now | none |
| `src/config/env_catalog.toml`, `settings_cases.json` | `speed-runtime`, `speed-ocr`, `fam-tiles-engine` | yes | Regenerate the page after each merge |

`frame_engine/Cargo.toml` has no `[[test]]` entries. New device files there are found by cargo, so they collide with
nobody. `yolors` and `gpu_nn` list theirs.

**Compile order.** Hooks run clippy and tests on every commit under `engine/`. A blind lane therefore stays
uncommitted until its compile slot. That is what plan 33 does. Merge order after wave 1: `fam-loadgen`, `fam-trace`,
`fam-ptx-lint`, `fam-roles` export, `fam-tiles`, `fam-task-fp16`, `fam-classify`, `fam-obb`, `fam-waits`,
`fam-idle-batch`.

## 4. "Not determined" items, resolved

| Question | Answer |
|---|---|
| Can `TuneKey` be the table's card identity | No. It holds the cuBLASLt version, the device name and the compute capability in one flat struct, compared whole (`RT/tune.rs`). Add a small type with the last two fields in `GN/net/tune.rs` |
| How the fusion tests force a tile | They pass it to `ConvMma::conv`. No program is built. Use the route of `engine/crates/gpu_nn/tests/gpu/values.rs` (C8) |
| Does `real_compare.py` judge oriented boxes and classify | No, and the oracle does not serve them either (C16) |
| Which recipe equals Ultralytics' classify transform | None. Version 8.4.220 resizes the shorter side with an antialiased bilinear filter, takes the centre square, scales to 0 to 1 and applies mean 0 and deviation 1. The frame recipes `whole_frame` and `whole_frame_bilinear` do not crop. The crop recipe `center_crop_bilinear` has the same geometry with plain bilinear, no antialias. The product route needs a third recipe, "centre crop, antialiased", built from the filter `whole_frame` uses already |
| Can one device range have two readers | Not today. The job count allows it. The single event of `Consumed` and the owned slice do not (C3) |
| Where the shared-memory swizzle lives | In `K/convmma/conv_mma.rs`: rows of four 16-byte segments, the segment index xor-ed with `row & 3`, as its header says (lines 20 to 24). The epilogue's stage uses rows of `BN + 8` halves (line 284) |
| How a session gets per-call values to a launch outside its graph | As `set_suppression` does: a host write queued on the session's stream before the launch. The mask pairs go the same way. The open part is the live prototype buffer (C4) |
| Which outputs are not answers | None is a timing. All 47 are answers or their status. `decode_route` can differ with load and belongs in neither digest |
| How the installer sets `max_batch_size` | `scripts/lib/config.sh:159` rewrites the line in each `config.pbtxt` from the profile's value in `config_templates/profiles/*.json`, and leaves the PaddleOCR models alone (190). At serve time a shipped model's **calls** are held to the contract's limit, and `FE/front/repository.rs:78-83` reports that number. So the file sizes the batcher and the contract sizes the call. `speed-ocr` is changing the call limit now (`models/tests/call_limit.rs`), so read that merge first |
| Name filter of `gpu_device_tests.sh` | `--print-filter` prints the nextest filter and stops (line 22). Not run here |
| Do existing detect engines stay valid after `fam-roles` | Yes, if the cut ONNX is byte-equal and `RECIPE_VERSION` stays 3 (C20) |
| Is the tensor route a real path for engine-side tasks | Yes for any folder in the repository. It has no end-to-end test today (C18) |
| Were today's engines built on a busy card | Not answerable by reading |

## 5. Tests and proofs, in short

- **Red-first host test present and real:** `fam-tiles` (after C8), `fam-tiles-engine`, `fam-tile-rule`,
  `fam-classify`, `fam-obb` (after C5), `fam-roles`, `fam-masks-ref`, `fam-ptx-lint` (the fixture), `fam-idle-batch`,
  `fam-loadgen`, `fam-trace`, `fam-waits` (the name only).
- **No red-first host test:** `fam-task-fp16` (stated, except the judges), `fam-trt-inflight` (needs a card),
  `fam-gate-apart` (a deletion, the byte test stays), `fam-kitplans` (add one: the new plan names are written).
- **Reference taken from the code under test:** the mask fixtures as written (C4) and the bank test (C23). The tile
  test compares tiles with each other. That is right for "same bytes", since the FP16 host reference already pins the
  values.
- **Stage B proofs exist:** the A B B A verdict (`report.py compare -a -b`), thread times, card power, the device
  script and the real-weights tier. **Missing:** the answers digest (C25), the split table (C26), the FP16 judges
  (C16), and a script for the mask accuracy bar. No card says who writes that last one. Add it to `fam-segment`.

## 6. What was not checked

- Nothing was compiled. Lifetimes, trait bounds and clippy findings are not covered.
- The Python and frontend file lists of group 5 were checked for existence only. The files and names I looked up
  exist.
- The kernels' numerics were not reviewed beyond the mask arithmetic and the tile sizes.
- `nvml-wrapper`, the Nsight SQLite tables and PyTorch's `grid_sample` page were not looked up. The statements on them
  are from memory.
- The Ultralytics and NVIDIA pages were read through a tool that summarises them, in their live form and not that of
  the pinned version. Read the angle note once more before `fam-route-obb` is coded. The classify
  transform and the oriented code were read in the pinned version's source.
- `speed-ocr` and `speed-video` are still changing. Their file lists are as of 25 Dec and must be read again before a
  lane starts.
- Whether M1 to M9 will decide what the plan says they decide was judged by reading, not by a trial.

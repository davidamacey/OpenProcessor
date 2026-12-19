# Plan 29: the OCR networks back on TensorRT, one range profile per network

Status: **planned, not built.** Written 17 Dec 2026 by lane `v8-c9-ocrrange` against `int/v080` at `4438ffe87c`.
No product code and no test was changed by this lane: the work below is more than a day across the engine record
schema (Python writer, Rust reader, shared goldens), the trunk session of `gpu_nn`, a new TensorRT shim call and the
executor, so it is carded here instead of being half built (the lane brief's stop rule). Parent plan: section 3b and
4.4 of [09_tensorrt_executor_plan.md](09_tensorrt_executor_plan.md). The fix it follows up: `5603990ee1` ("auto
serves the OCR networks on rust, whose engines miss the shapes asked").

Marks: **[E]** read in the code at `4438ffe87c`; **[D]** official documentation, cited; **[P]** this plan's design;
**[U]** unknown until a card measures it.

## 1. The user's job, what was asked, the target

An existing detector finds the objects; the user labels them in their own classes and trains a model. Text in a
photo is part of what the library makes searchable, so every ingested photo and every region cut goes through the
PP-OCR detector and, for each line found, the recogniser. The owner asked (17 Dec) for "the fastest model processing
possible, FP16 where possible, for all models".

Today [E] under `auto` both OCR networks run on the `rust` executor (`VERDICTS` in
`engine/crates/frame_engine/src/models/executor.rs`), because the TensorRT engines hold one fixed profile per shape
(`min = opt = max`, 15 detector shapes and the recogniser at width 320, from `default_ocr_shapes()` through
`needed.rs served_shapes` and `embed::serving`), while the preprocess asks for the shape each input makes:
`branches/ocr/lines.rs det_size` (PaddleX `DetResizeForTest`: each side a multiple of 32, 32 to 1920) and
`plan_batches` (a batch is `48 x int(48 * widest ratio)`, any width up to the plan's maximum). Padding onto a built
shape is ruled out (`ppocr_rs::buckets`; the detector's five squeeze-excite blocks average the whole map).

**Target [P]:** under `auto`, both OCR networks run on TensorRT at **every** shape the `rust` executor accepts
(detector: each side a multiple of 32 in `32..=1920`; recogniser: height 48, width `16..=2048`, the bounds of
`ppocr_rs::graph`), from one engine per network whose one optimisation profile is a range; a shape outside the range
is refused by name; precision stays FP32 for both (section 6).

## 2. What the documentation says [D]

- TensorRT developer guide, "Working with Dynamic Shapes" and "Optimization Profiles": an input dimension built as
  `-1` takes any runtime extent inside the profile's `min..=max`; the kernels are tuned for `opt`; several profiles
  may cover sub-ranges when one range is too wide to be fast everywhere. `IExecutionContext::setInputShape` sets the
  concrete shape before `enqueueV3`, after `setOptimizationProfileAsync`.
- `IExecutionContext::getTensorShape` (TensorRT 11.5 `NvInferRuntime.h`): an output's dimensions are resolved once
  every input shape is set; this is how a session learns the rows of the output at the shape asked.
- `ICudaEngine::getDeviceMemorySizeForProfileV2`: the scratch a context of the profile needs at the profile's
  largest shapes; one scratch range serves every context of the profile that does not run concurrently.
- "Optimizing TensorRT Performance", CUDA Graphs: a graph is valid only for the shapes and addresses it was
  captured with; call `enqueueV3` once after a shape change before capturing; one execution context per captured
  graph. Hence one context and one graph per `(shape, batch)`, made on first use, kept in a bounded cache.
- One profile also removes the per-profile weight memory TensorRT may add (`extra_memory_target` in
  `export/trt/backend.py`: the detector's 15 profiles came to 6.1 GB of weights on an RTX 3080 Ti).

The lanes re-read these pages for TensorRT 11.5 and cite them in their commit bodies.

## 3. Design [P]

### 3.1 One profile shape for every family: a range

A profile in the request line, the build and `engine.json` becomes a range of `(height, width)`: `shape_min`,
`shape_opt`, `shape_max` plus the batch `min`, `opt`, `max` it has today. A fixed shape is the range with the three
equal (every detector, face, encoder and plate engine, unchanged in behaviour); the OCR networks get one true range.
One schema, no second code path, no reader of the old form.

- `engine.json`: `schema_version` 2; `profiles[]` holds `shape_min`, `shape_opt`, `shape_max` instead of `shape`;
  `device_memory_bytes` is `getDeviceMemorySizeForProfileV2` (the range's largest); `outputs` are resolved at
  `shape_max` and the largest batch (what the lease needs). The key (`engine_key.keyed`) takes the three shapes.
- Upgrade cost: none for a released install. `engine.json` first ships in 0.8.0 (`export/trt/engine_key.py` and
  `models/trt/engine_json.rs` are not in `v0.7.0`), so an upgrade from 0.7.0 builds every engine anyway. A dev or
  test stack with version 1 engines sees them refused `stale` (`schema_version`): under `auto` the family runs on
  `rust`, loudly (section 4.4 of plan 09, unchanged), and the next `models engines` or installer run rebuilds them.

### 3.2 The request: `needed.rs` is the one source of the range

`Needed.shapes` becomes `Needed.profiles: Vec<ShapeRange>`; the request line writes
`"profiles": [{"min": [h, w], "opt": [h, w], "max": [h, w]}, ...]` in place of `"shapes"`. `served_shapes` keeps
its fixed lists for every family but OCR, emitted as equal triples; for OCR:

| Network | `min` | `opt` | `max` | batch (`config.pbtxt`) |
|---|---|---|---|---|
| detector `paddleocr_det_trt_uint8` | `[32, 32]` | `[736, 992]` (a 4032 x 3024 photo after `det_size`, the plurality of `WARM_PHOTOS`) | `[1920, 1920]` | `max_batch_size: 1` |
| recogniser `paddleocr_rec_trt_uint8` | `[48, 16]` | `[48, 320]` | `[48, 2048]` | `max_batch_size: 16` |

The bounds are `ppocr_rs::graph::{MIN_SIDE, MAX_SIDE, MIN_WIDTH, MAX_WIDTH}`, read, never retyped. The detector's
sides must also be multiples of 32: that is the session's check (3.5), not TensorRT's (a range has no step).

### 3.3 The build: `export/trt/build_engines.py`, `backend.py`, `engine_key.py`

- `Request` parses `profiles` (each side positive, `min <= opt <= max` per axis, no duplicate range) instead of
  `shapes`; `Profile` carries the three shapes; `backend.build` calls `profile.set_shape(name, (b_min, 3, *min),
  (b_opt, 3, *opt), (b_max, 3, *max))`. The PP-OCR ONNX input already has dynamic `H` and `W` (one engine
  serves 15 detector shapes today [E]); the build refuses a graph whose `H`/`W` are fixed when the range is not.
- `_resolve_profiles` resolves each output at `shape_max` and the largest batch (recorded) and also at `shape_min`
  and `shape_opt` (checked, not recorded): at each point the rows must be the family's `output_rows` (the
  detector's `h * w`, the recogniser's steps read from the cut graph), so the engine is held to the graph's own
  arithmetic across the range.
- `engine_key._covers`: an engine covers a wanted range when a profile has the same three shapes, `min <= 1` and
  `max == max_batch`. `_profiles_text` prints `HxW..HxW (opt HxW) batch 1..=N`.
- The goldens (`scripts/codegen/frame_engine_trt_goldens.py`, both JSON files under
  `engine/crates/frame_engine/tests/golden/`) are regenerated: an FP32 range case, a fixed case, and one refusal
  case per new field (a range that is not ordered, a missing `shape_opt`, `schema_version` 1 as `stale`).

### 3.4 The reader and the checks: `engine_json.rs`, `engine_dir.rs`, `trunk.rs`

- `ProfileRecord { shape_min, shape_opt, shape_max, min, opt, max, device_memory_bytes, outputs }`, parsed as
  strictly as today, with the golden's refusal texts.
- `engine_dir::covers` and `profiles_text` as the Python twins.
- `trunk::check_profiles`: the engine's `getProfileShape` min/opt/max equal `[b, 3, h, w]` of the record's triple.
- `trunk::Plan` stops looking a shape up by equality: a shape is served by the first profile whose range contains it
  (equal triples make this today's rule for the fixed engines).

### 3.5 The session: one engine, contexts and graphs made per shape on first use

New type `RangeRows` in `frame_engine/src/models/trt/range.rs` (the `RowsRun` of a range engine), mirroring the
`rust` executor's `ppocr_rs::exec::device::captured::ShapeSessions`:

- **One allocation set, sized once at load for the range's largest shape and batch:** one arena (the output at
  `shape_max` x `max_batch`, the guard flags, the engine scratch of the profile), one input buffer, one pinned
  read-back block. The lease (`RangePlan::lease`) is computed from `engine.json` alone at the ceiling, plus every
  execution context the caps let the engine hold with its graph (`RangePlan::max_contexts` x `CONTEXT_BYTES`, 4 MiB
  measured on an A6000: no API reports a context's or a graph's own device memory), so the governor refuses before
  the card fills.
- **Per `(shape, batch)`, on first use (a warm shape at every batch at load, any other shape at the one batch the call
  asks):** a `gpu_trt::Context` (user-managed memory, the profile set on the session stream when it is created,
  `setInputShape`, addresses bound to the shared arena) taken from the engine's `ContextPool` and created only when
  the pool is empty: creating a context is the slow step (170 to 330 ms each for the recogniser, measured; the first
  answer made all 16 batches of a new width, 3 to 5.5 s and 58 to 94 MiB per width), rebinding one is not. A session
  gives its contexts back when it is dropped, after its graphs. The output's rows read with
  `getTensorShape` and checked (rank 3, the asked batch, the record's channels, `rows * C * 4 * batch` inside the
  output range of the arena), one eager `enqueueV3`, then the captured graph `[enqueue] + [non-finite guard]`. The
  OCR tails are empty programs (the detector's map and the recogniser's probabilities are the engine's rows), so the
  "tail" is only the map buffer.
- **Bounded cache:** at most `ppocr_rs::buckets::MAX_LAZY_DET` (64) detector and `MAX_LAZY` (32) recogniser
  `(shape, batch)` keys held (`ShapeSlots` keyed by `(Shape, usize)`), least recently used dropped first, its
  context back to the pool for the next key; the warm shapes are made at load at every batch and never dropped (the
  same warm set and caps as `ShapeSlots`, reused, not copied).
- **Refusal, fail closed:** a shape outside the range, a detector side that is not a multiple of 32, a batch past
  `max_batch`, or an output that does not resolve as above fails the call naming the shape and the range.
- **Reads:** the recogniser's product read is `run_best` (arg-max on the card, two words per row), so the pinned
  block is sized for the best read and the flags, not for 18,712 probabilities per step (at width 2048 and batch 16
  the full rows are about 306 MB); the full read used by the parity tools copies through pageable memory, as the
  `rust` executor's FP32 recogniser does (`ReadMode::Pageable`).

`gpu_nn` change: `TrunkSession::load` gains the shared-buffers form that `PrecisionSessions::load_in_with` already
has (arena, input and read-back passed in, the session binding into them), and `TrunkLoad::only_batch` binds and
captures one batch size alone, so `RangeRows` holds one `TrunkSession` per warm shape and per lazy `(shape, batch)`
key sharing them, all on the runtime's one stream (`Runner::load` takes
`runtime.stream()`), so they never overlap. `gpu_trt` change: one shim call, `IExecutionContext::getTensorShape`
(header, `op_trt_shim.cpp`, `ffi.rs`, the fake, `Context::tensor_shape`). Fixed-profile engines keep today's path
(every shape warm at load); only an engine whose profile is a true range gets `RangeRows`.

### 3.6 The executor and `auto`

- `VERDICTS`: `Ocr` back to `TensorRt`, the RR5 citation replaced by this plan's rows (section 7).
- `needed_for` under `auto` then asks for the two OCR engines again (FP32 only, `Rows::auto_stays_fp32`), so the
  installer's `engines` group and `./openprocessor models engines` build them, and `upgrade` (which runs the same
  installer) builds them on an install that has none.
- An install whose OCR engines are missing or stale (version 1, or fixed profiles) is not current: under `auto` the
  family runs on `rust` with the reason in the log and the gauge `op_frame_engine_model_executor` (plan 09 section
  4.4, unchanged); under `OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=tensorrt` the load is refused naming the stale field.
  No new fallback code.
- `scripts/test/build_test_engines.sh` drops the `ocr=tensorrt` request lines that `5603990ee1` added: the default
  settings ask for the OCR engines again.

## 4. Cards (lanes, one worktree each)

| Card | What | After | Model |
|---|---|---|---|
| R1 | Python: `engine_key.py` schema 2 and covers, `build_engines.py` request and profiles, `backend.py` range profile and the three-point output check, goldens regenerated; `tests/export/test_build_engines.py`, `tests/export/test_trt_engine_key.py` red then green | none | Sonnet, high |
| R2 | `gpu_trt`: `getTensorShape` through the shim and the fake, with a host test over the fake | none | Sonnet, medium |
| R3 | `gpu_nn`: `TrunkSession` over shared arena, input and read-back; host tests in `gpu_nn/tests/trunk.rs` over the fake trunk (two sessions in one arena, a layout larger than the shared arena refused) | none | Sonnet, high |
| R4 | `frame_engine` record side: `engine_json.rs`, `engine_dir.rs`, `trunk.rs` (range lookup, `check_profiles`), `needed.rs` (`ShapeRange`, OCR ranges, request line); replays R1's goldens | R1 | Sonnet, high |
| R5 | `frame_engine` session side: `trt/range.rs` `RangeRows`, its placement in `device.rs` and `embed.rs`, `VERDICTS`, `build_test_engines.sh`; host tests below | R2, R3, R4 | Opus, high |
| R6 | Docs: plan 09 row 3b, `docs-site/docs/getting-started/model-export.mdx`, CHANGELOG 0.8.0 (or the next release), release notes if the release already shipped version 1 engines | R5 | Sonnet, low |

### Host tests (red then green in the lane, no card)

- `engine_json`: a range record round-trips; each refusal of the goldens (unordered range, missing `shape_opt`,
  version 1 `stale`).
- `engine_dir::covers`: a range covers only the same triple and batch; a fixed engine does not cover the OCR range.
- `needed`: under `auto` the OCR models ask for one FP32 range engine each, with the table of 3.2; a fixed family's
  line has equal triples; the request line is the golden's byte for byte.
- `RangeRows` over a fake trunk: a shape inside the range is made on first use and reused (one context per
  `(shape, batch)`), a shape outside or a detector side not a multiple of 32 is refused by name, the 65th detector
  shape drops the least recently used lazy one and never a warm one.
- `executor`: `verdict(Family::Ocr) == TensorRt`; the test `5603990ee1` added
  (`auto_serves_the_ocr_networks_on_rust_whose_engines_miss_the_shapes_the_preprocess_asks_for`) becomes "every
  shape `det_size` and `plan_batches` produce for the warm photos and the region-cut minimum lies in the range
  `needed` asks for".

### Device tests (coordinator's GPU wave; `--features gpu-tests`)

- New `frame_engine/tests/trt_ocr_range_device.rs`:
  `any_detector_shape_in_the_range_runs_on_tensorrt_and_matches_rust` (shapes `64x128`, `96x192`, `736x992`,
  `736x1792`, `1152x1568`, `1856x1920`, `640x1920`, `1920x480`; the mask IoU bar of `[ocr_det]`, against the `rust`
  executor at FP32), `recogniser_widths_in_the_range_run_on_tensorrt_and_match_rust` (widths 16, 320, 437, 1024,
  2048 at batch 1 and 16; the identical-text share of `[ocr_rec]`), `a_shape_outside_the_range_is_refused_by_name`.
- Existing, re-run: `trt_rows_fp16_device` (the two `..._served_from_its_fp32_engine_under_auto` tests and
  `the_ocr_detectors_fp16_map_binarises_to_the_fp32_mask`), `ocr_accuracy_device`, `permodel_timing_device`, and the
  py-gpu rows `tests/gpu/test_gpu_ocr.py`, `tests/gpu/test_gpu_line_reader.py` that failed in RR5.
- Commands (one card, after the engines are built for it):

```bash
scripts/test/build_test_engines.sh --card N --tag TAG --models DIR --cache DIR
cargo test --release -p frame_engine --features gpu-tests --test trt_ocr_range_device --test trt_rows_fp16_device --test ocr_accuracy_device
```

## 5. Risks

- **Speed across a wide range [U].** TensorRT tunes the kernels for `opt`; a 32 x 32 or a 1920 x 1920 input may run
  slower than on the `rust` executor. The measurement in section 7 decides; if the extremes lose, the detector gets
  two or three range profiles split by area (the design takes several ranges, the first containing a shape serves
  it) instead of a return to `rust`.
- **First-use cost.** A new `(shape, batch)` costs a context, an eager pass and a capture [U, expected tens of
  milliseconds against about 0.7 s for a lowering on the `rust` executor]. Region cuts produce many distinct small
  detector shapes; the cap of 64 bounds memory, the churn is measured on the ingest of S1.
- **Scratch at the ceiling.** The detector's scratch is sized for 1920 x 1920; it is leased once per session, as the
  `rust` executor's arena is today [U: the number comes from the first build].
- **Release timing.** 0.8.0 is in its release round with the scope frozen; this plan changes the engine record of
  every family. Landing it before the tag avoids any schema change after release; landing it after needs the
  version 1 reader to be refused as `stale` only (no compatibility reader), which section 3.1 already does.

## 6. Precision

Both networks stay **FP32** under `auto`: the FP16 detector engine misses its mask bar (0.889 against 0.95) and the
FP16 recogniser its reading bar (0.9688 as an engine, 0.9785 on the `rust` executor, against 0.99)
(`engine/kernels/precision_bars.toml`, `[auto]`). No bar is widened. A named
`OP_FRAME_ENGINE_OCR_PRECISION=fp16` still builds and runs FP16 range engines with the guard.

## 7. Measured rows owed before the verdict is final

On an A6000, FP32, per network: latency per call on TensorRT (range engine), on the `rust` executor and, for the
shapes it has, on the old fixed engine; detector shapes as in section 4, recogniser widths 320, 1024, 2048 at
batch 1 and 16; plus the ingest of S1 end to end (photos per second, first-use captures counted). `VERDICTS` cites
these rows; a shape class where `rust` wins by more than the noise gets its own range profile (section 5).

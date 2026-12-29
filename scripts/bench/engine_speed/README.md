# Engine speed benchmark kit

The kit measures the frame engine alone, for photos and for video: one engine container on one card, no API
and no database. The figures compare one build or setting with another. They are not whole-ingest figures and
not product claims. The first pass (24 Dec 2026) is written up in
[`33_engine_speed_baseline.md`](../../../docs/design/v080_rust/33_engine_speed_baseline.md).

| File | What it does |
|---|---|
| `engine_up.sh` | starts and removes the benchmark engine |
| `photo_rows.sh` | the photo rows, full or `--short` |
| `video_rows.sh` | the video rows |
| `settings_ab.sh` | the short rows once per settings variant, and the two-engine test |
| `fairness_row.sh`, `fairness_row.py` | the shared service: ingest with and without another app in bulk, a person's wait in both, a call beside `ModelInfer`, the reverse row |
| `tasks_row.sh`, `tasks_row.py` | the several-tasks row: a plan run while two tensor models are called, card memory per model |
| `restart_time.sh` | from a forced exit to the first answer and to full residency |
| `make_plans.py` | the plan files, from the API's own plan builder |
| `make_clips.py` | the video clip lists |
| `thread_time.py` | per thread: seconds on a CPU, waiting for one, blocked |
| `report.py` | tables, per-model figures and the comparison of two passes, photo or video |
| `trace_split.py` | from a traced run (`../nsys_photo.py`): per model stream, card work, gaps between kernels and host time |
| `lib.sh` | shared by the shell scripts |

## Rules

- One engine container on one card. The only exception is the two-engine test.
- Every call signs in. `engine_up.sh` writes a clients file with `bench-bulk`, `bench-person` and `bench-app` and their
  throw-away secrets under `artifacts_local/bench_clients/` (`BENCH_CLIENT_DIR`), and the scripts sign as
  `bench-bulk`. A load client binary built before the door has no sign-in flags and is run without them; it
  belongs with an engine image of that time, which ignores the clients file.
- Every command names its card (`--gpu` or `BENCH_GPU`, `--gpu-index` for `../nsys_photo.py`). None has a
  default card.
- Photos are public sets (COCO val2017, Wikimedia Commons). A private list is optional, given with
  `--extra-list NAME=PATH`, and never enters the repository.
- The model folder is mounted read-only. Never change the engines of an install. To test other engines, build
  them into a private copy of the model folders and mount the copy with `--overlay`.
- Results go to `artifacts_local/reports/engine_baseline_<date>/`, which git ignores.
- Note the host load with every result. A loaded host moves the CPU-bound rows most.

## Run a pass

All commands run from the repository root.

1. Build the load client (`op-fe-loadgen`). The binary is `release/op-fe-loadgen` in the cargo target folder,
   which the header of `native_cargo.sh` names. `BIN` below is its path.

   ```bash
   scripts/dev/native_cargo.sh cargo build --release -p frame_engine_loadgen
   ```

2. Name the results folder and write the plans.

   ```bash
   RESULTS=artifacts_local/reports/engine_baseline_$(date +%F)
   .venv/bin/python scripts/bench/engine_speed/make_plans.py $RESULTS/plans
   ```

3. Make the photo lists in `$RESULTS/lists`: `coco_0.3mp.txt`, `commons_3mp.txt` and `commons_12mp.txt`, one
   absolute path a line. To compare with an older pass, copy that pass's `lists` folder. A new list of other
   photos gives rows that cannot be compared with older ones.

   ```bash
   mkdir -p $RESULTS/lists
   cp artifacts_local/reports/engine_baseline_2026-12-24/lists/*.txt $RESULTS/lists/
   ```

4. Make the video clip lists (needs `ffprobe`).

   ```bash
   .venv/bin/python scripts/bench/engine_speed/make_clips.py VIDEO_DATA $RESULTS/video/clips
   ```

5. Start the engine. Check first that the card has room and that nobody else is using it. The model folder
   must hold every model of the preload list in `engine_up.sh`, the pose, YOLO11 and plate reader ones of the
   single-task plans included. `--env OP_FRAME_ENGINE_PRELOAD=...` replaces the list.

   ```bash
   export BENCH_IMAGE=... BENCH_GPU=... BENCH_MODELS=... BENCH_PHOTO_DATA=... BENCH_VIDEO_DATA=...
   scripts/bench/engine_speed/engine_up.sh up
   ```

6. Run the photo rows, then the video rows. The large-photo rows run once per `--extra-list`. To compare with
   the 24 Dec pass, use as `NAME` the set name that the baseline table has for its 20 MP set.

   ```bash
   scripts/bench/engine_speed/photo_rows.sh --tag loaded --loadgen BIN --results $RESULTS --extra-list NAME=PATH
   scripts/bench/engine_speed/video_rows.sh --tag loaded --results $RESULTS
   ```

7. Run the settings tests. The 24 Dec variants were these. `FP16_DET` and `FP16_REC` are private copies of the
   two text model folders with FP16 engines built in.

   ```bash
   scripts/bench/engine_speed/settings_ab.sh --loadgen BIN --results $RESULTS --extra-list NAME=PATH \
       base \
       "conn32=--env CUDA_DEVICE_MAX_CONNECTIONS=32" \
       "admit32=--env OP_FRAME_ENGINE_WORKERS=32 --env OP_FRAME_ENGINE_INPUT_MIB=2048 --env OP_FRAME_ENGINE_BUDGET_MIB=6144 --env OP_FRAME_ENGINE_POOL_MIB=10240" \
       "ocrfp16=--env OP_FRAME_ENGINE_OCR_PRECISION=fp16 --overlay paddleocr_det_trt_uint8=FP16_DET --overlay paddleocr_rec_trt_uint8=FP16_REC"
   scripts/bench/engine_speed/settings_ab.sh --loadgen BIN --results $RESULTS two-engines coco_0.3mp library_full 16
   ```

   With `--abba N` each variant is repeated against the base, see [A B B A](#a-b-b-a) below.

8. Report, then remove the engine.

   ```bash
   .venv/bin/python scripts/bench/engine_speed/report.py rows $RESULTS/rows/photos_loaded.jsonl
   scripts/bench/engine_speed/engine_up.sh down
   ```

## Chosen rows, dry runs and failed rows

`--row LIST:PLAN:N` of `photo_rows.sh` and `settings_ab.sh` runs one row instead of a whole set: photo list
`LIST`, plan `PLAN`, `N` photos in flight. It can be repeated, and the rows run in the order given. The warm row
still runs first. Only the lists and plans of the chosen rows are needed, and `coco_0.3mp` for the warm row.

```bash
scripts/bench/engine_speed/photo_rows.sh --tag one --loadgen BIN --results $RESULTS --row coco_0.3mp:library_full:32
scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen BIN --results $RESULTS \
    --row coco_0.3mp:only_pose:8 "conn32=--env CUDA_DEVICE_MAX_CONNECTIONS=32"
```

`--dry-run` of `photo_rows.sh`, `settings_ab.sh`, `tasks_row.sh`, `fairness_row.sh` and `restart_time.sh` checks the files, prints
what would run and touches no card, container or load client.

A failed row makes the script exit 1 and name it, after the other rows have run:

| Script | A row fails when | It says |
|---|---|---|
| `photo_rows.sh` | the load client fails, writes no row, answers no photo or counts a failed one; a row of that kind already in the file | `rows failed: LABEL, ...` |
| `settings_ab.sh` | a leg's engine does not start or a row of a leg fails; the base engine is restored first | `rows failed in: TAG ...` |
| `video_rows.sh` | the video client fails | `rows failed: LABEL, ...` |

A row with failed photos stays in its row file: take its line out before the row is run again.

## The photo rows

A row is `set|plan|photos in flight`. The load client keeps that many photos in flight, warms up for 8 s and
measures 20 s. CPU is the engine container's cgroup, GPU busy is sampled from the card. A row already in the
file is skipped.

| Plan | What runs |
|---|---|
| `frame` | detector and frame vector |
| `workspace_full` | `frame` plus a vector per detected box |
| `library_full` | `workspace_full` plus faces, face vectors, expressions, text and photo signals |
| `library_photo_library` | the library plan without box vectors |
| `only_detect` | detector |
| `only_embed_frame` | frame vector |
| `only_faces` | face detector and face vectors |
| `only_faces_expressions` | the same plus expressions |
| `only_ocr` | text detection and recognition |
| `only_signals` | no model: decode and photo signals |
| `only_detect_crops` | detector and box vectors |
| `only_pose` | the pose model |
| `detect_pose` | detector and pose model |
| `only_detect_yolo11` | the YOLO11 detector (the head with NMS) |
| `two_detectors` | the detector and the YOLO11 detector |
| `only_plate_reader` | the plate reader on the whole photo as one line: it measures time, not reading |
| `library_full_no_ocr` | `library_full` without text (no row list has it; it is for a traced run) |

The single-task plans are the `only_*` plans, `detect_pose` and `two_detectors`.

The full pass runs these rows, in this order:

| Set | Plans | In flight |
|---|---|---|
| `coco_0.3mp` | `frame`, `workspace_full`, `library_full` | 1, 8, 32 |
| `commons_3mp`, `commons_12mp` | `frame`, `library_full` | 8 |
| each extra list | `frame`, `library_full` | 1, 8, 32 |
| each extra list | `workspace_full`, `library_photo_library` | 8 |
| `coco_0.3mp` | `library_photo_library` | 8 |
| `coco_0.3mp` | every single-task plan | 32 |
| each extra list | every single-task plan | 8 |
| each extra list | `only_signals`, `only_detect`, `only_ocr`, `only_faces` | 32 |

The short set (`--short`, 32 in flight) is `frame`, `library_full`, `only_embed_frame`, `only_detect_crops` and
`only_ocr` on `coco_0.3mp`, then `frame`, `library_full` and `only_ocr` on each extra list.

## The video rows

A row is `clip set|videos at once|options`. The value is video hours per wall hour. The detector and tracker
run on every video, and faces run only with `--want-faces`.

| Clip set | What it is | Videos at once |
|---|---|---|
| `h264_1080p30_phone16`, `hevc_1080p30_phone16` | 16 phone-style 1080p30 clips | 1, 4, 16 |
| `hevc10_1080p_2` | two 10-bit HEVC clips | 2 |
| `h264_1080p60_10` | ten 1080p60 clips | 4 |
| `h264_1080p30_phone16` with `--want-faces` | the cost of faces | 4 |
| `h264_720p24_film`, `h264_1080p24_film`, `h264_4k24_film`, `h264_4k60_film` | one open film each | 1 |
| `h264_720p24_film_x4` | the 720p film four times | 4 |

## A B B A

One run a variant cannot show a gain of a few percent: the host and the card drift during a pass. `--abba N`
runs, for each variant with options, N rounds of base, variant, variant, base. A slow drift then falls on both
sides alike. The base is the engine with no options, so a name alone gets no legs.

`--common "OPTIONS"` gives the same `engine_up.sh` options to every leg, the base included, for a test where
both sides need them (for example the same executor and another tile table). The variant's own options come
after them, so they win.

```bash
scripts/bench/engine_speed/settings_ab.sh --abba 2 --loadgen BIN --results $RESULTS \
    "conn32=--env CUDA_DEVICE_MAX_CONNECTIONS=32"
.venv/bin/python scripts/bench/engine_speed/report.py compare \
    -a $RESULTS/rows/photos_ab_conn32_r*a.jsonl -b $RESULTS/rows/photos_ab_conn32_r*b.jsonl
```

Each leg restarts the engine and runs the whole short row set, with its warm row. The row windows alone are
about 3 minutes a leg without an extra list and about 4.5 minutes with one, plus the engine start. That is
worked out from the warm-up and window seconds, not timed. So one round of one variant is four legs, about 20
minutes, and two rounds are about 40. Row files are `photos_ab_NAME_rROUND_1a.jsonl`, `_2b`, `_3b` and `_4a`
(`a` is the base). A stopped pass can be run again: rows that are in their file are skipped.

## Several tasks on one engine

`tasks_row.sh` starts one engine with the detector and pose model of the plan (`detect_pose`) and the two
converted task models, mounted from `--tasks` (`NAME/config.pbtxt` and `NAME/1/`). It runs the plan at 32 in
flight while each task model is called as a tensor model, one call in flight each, with inputs of zeros in the
shape its `config.pbtxt` declares. Those answers are not judged.

```bash
scripts/bench/engine_speed/tasks_row.sh --gpu N --loadgen BIN --tasks TASK_MODELS --results $RESULTS
```

`$RESULTS/tasks/TAG/tasks_row.md` holds photos per second, the engine process's MiB, the card memory leased per
model and the calls of each task model inside the row's window. The script exits 1 and names the row when a
model cannot be served or holds no card memory, a photo or a call failed, or a task model had no call inside
the window.

## Fairness row

`fairness_row.sh` measures what a second app and a person see of the shared service. The ingest is the load
client (`ModelInfer`, client `bench-bulk`, the `library_full` plan); the other app and the person call
`Analyze` through `clients/python` (`bench-app` in `bulk`, `bench-person` in `interactive`).

```bash
scripts/bench/engine_speed/fairness_row.sh --gpu N --loadgen BIN --results $RESULTS
```

It first measures the idle engine (a person's photo, one bulk photo, `Detect` beside `ModelInfer`), then the
ingest alone and beside the other app in A B B A order with a person's 200 photos in each, then the reverse row
(the person without a pause at 4 in flight, every ingest photo inside 60 s). `$RESULTS/fairness/TAG/fairness_row.md`
holds the figures and the script exits 1 naming each bar that is not met: the person's p95 beside the ingest is at
most the idle p95 plus twice the p95 of one bulk photo alone.

## Restart time

`restart_time.sh` starts the engine, loads it with `library_full` at 32 in flight, kills it with
`docker kill -s KILL`, starts it again with `docker start` and sends one photo after another until one is
answered. Five repeats; `--tag` names the executor setting.

```bash
scripts/bench/engine_speed/restart_time.sh --tag auto --gpu N --loadgen BIN --results PRIVATE_RESULTS
```

A line of `rows/restart_TAG.jsonl` holds `last_miss_s` (when the last probe with no answer began),
`first_answer_s` (when the first answered probe ended), both from the kill, `full_residency_s` and what the bulk
load saw. The first answer lies between the two, about the probe's one second apart. The engine loads its start
list before it answers; a model off the list is timed with `--on-demand MODEL=PLAN.json`, and `full_residency_s`
is then its answer. A repeat fails with no answer in time, a model not ready, a bulk load that ended before the first
answer (`--bulk-s`), or a bulk call that hung. A figure
that pairs TensorRT with our own kernels is private and goes to a private results folder.

## Card and thread figures of a row

Every photo row keeps `NAME.card.csv` beside its `/metrics` snapshots: once a second the card's power draw,
temperature, graphics clock and utilisation from `nvidia-smi`, each line with the time it arrived. With
`--thread-time` (of `photo_rows.sh` and `settings_ab.sh`, off by default) it also keeps `NAME.threads.json`: the
engine's threads over the row's measured window (see [Thread times](#thread-times)). `--thread-time` runs
`docker inspect` once a row to find the engine's process. The sampler reads `/proc` on the host twice a second,
so compare rows with it against rows with it.

`report.py rows` and `report.py markdown` add `power W` (mean over the measured window) and `CPU wait %` (the
waiting share) for passes that have these files. One row's busiest threads:

```bash
.venv/bin/python scripts/bench/engine_speed/report.py threads $RESULTS/rows/photos_loaded.jsonl coco_0.3mp_library_full_32
```

## Compare two passes

```bash
.venv/bin/python scripts/bench/engine_speed/report.py compare OLD/rows/photos_loaded.jsonl NEW/rows/photos_loaded.jsonl
.venv/bin/python scripts/bench/engine_speed/report.py compare -a BASE1.jsonl BASE2.jsonl -b NEW1.jsonl NEW2.jsonl
```

The first form takes one run a side. It prints every row both files hold: photos per second in A and B, the
ratio B/A, p50 and failed photos, and then `one run a side: no verdict`. The 24 Dec rows differed by up to about
3 % between runs of the same settings, and the 20 MP rows by more, so one run a side cannot show a small gain.

The second form takes several legs a side and judges them. Per row it prints:

- The median photos per second of each side, and the ratio of the medians (B/A).
- `A spread%` is the largest relative difference between the A legs, which is the noise of this pass.
- `verdict` is `faster` or `slower` only if the medians differ by more than twice that spread, else
  `within spread`. `no verdict` means that a side has fewer than two good legs.

A leg with failed photos is left out of the medians and counted under `failed A/B`. A legs that spread by more
than 3 % give `no verdict`: the pass is run again.

The same command reads the row files of `video_rows.sh`:

```bash
.venv/bin/python scripts/bench/engine_speed/report.py compare \
    -a $RESULTS/video/video_base1.jsonl $RESULTS/video/video_base2.jsonl \
    -b $RESULTS/video/video_new1.jsonl $RESULTS/video/video_new2.jsonl
```

Per video row it judges video hours per wall hour (`hours/h`) and decoded frames per second (`frames/s`) by the
same rule, and prints the streams served. It gives no verdict when a leg has no such row, which also makes the
exit code 1, or when the legs served different numbers of streams. The latency of a still is not recorded by
the video client, so it is not judged.

### Same answers

A faster row counts only if it answers the same. Each photo row keeps `NAME.answers.jsonl` beside its
`/metrics` snapshots: one line per photo the load client saw, with its index in the list, the `discrete`
digest (classes, counts, texts, size, status), the `all` digest (every output) and whether the photo was
answered two ways in that run (`unstable`). Both forms of `compare` then print one line per row:

```text
coco_0.3mp|library_full|32   shared 5000, different 2, different inside A 2: same answers
```

Only the `discrete` digests are compared, over the photos both sides saw. A photo is different when two legs
gave it other digests or a leg marked it unstable. It is `different inside A` when the A legs already disagree
on it, which is noise: `same answers` means that no other photo differs. One run a side knows only the
unstable photos of A as noise. `no answers verdict` says why the rows cannot be compared: a missing or cut
answers file, other photo lists, or no photo in common. It is not a pass.

`report.py markdown ROWS.jsonl ROW_NAME ...` prints the tables of the baseline document. A `ROW_NAME` such as
`coco_0.3mp_library_full_32` adds the per-model figures of that row from its snapshots.

## Thread times

`thread_time.py` reads `/proc` twice (or every `--interval` seconds) and says, per thread name, how long the
threads ran on a CPU, waited for a CPU (ready to run, but not running) and were blocked or asleep. It needs no
root and attaches to nothing. It reads the process and the processes it started, because an engine container's
main process is only an init.

```bash
.venv/bin/python scripts/bench/engine_speed/thread_time.py --pid PID --seconds 10 --table
```

`--container NAME` takes the main process of a container instead of `--pid` (it runs `docker inspect`). Without
`--table` it prints one JSON object. Threads of one name are summed and `n` counts them. Linux cuts a name to
15 bytes, so two threads with a long common prefix share a line. A model's runner thread is named
`m<NN>-<first 11 bytes of the model>`, `NN` a number of its own (modulo 100), so each has its line; the engine
logs which model each name is.

How to read the table:

- **High `wait %`**, or a high waiting share in the last line: the host has too few free CPUs. Do not trust
  the row.
- **High `run %` on a runner thread** (`m<NN>-*`): it spins while it waits for the card, or it copies
  data. The kernel cannot tell these apart from useful work.
- **High `blocked %`**: the thread waits for the card, for a lock or for work.

The percentages are of the time the thread was watched. The waiting share of the last line is waiting divided
by running plus waiting: how much of the CPU time that was wanted had to be waited for.

## Before you trust a row

- Same lists and plans as the row you compare with.
- For a small gain, legs in [A B B A](#a-b-b-a) order and a verdict, not one ratio.
- The waiting share is low. A high one says that the host was too busy for this row.
- The card's power is not at its limit, and its clock did not drop (`NAME.card.csv`). A card at its limit
  slows down by itself.
- A row with failed photos is not a result.

## Traps we hit

- A plan with no confidence floor for the detector makes about 135 boxes a photo and ruins every row.
  `make_plans.py` sends the floor the product sends.
- The box encoder (`pe_crop_encoder`) must be in the preload list, or every photo fails. `engine_up.sh` has it.
- The engine refuses an empty plan, so decode alone is measured with `only_signals`.
- `--cpu-stat` needs the container's cgroup file. The default is the path of Docker's cgroupfs driver. Another
  cgroup driver puts it elsewhere: pass `--cpu-stat PATH` to `photo_rows.sh`.
- GPU busy says a kernel was running, not that the card was full.

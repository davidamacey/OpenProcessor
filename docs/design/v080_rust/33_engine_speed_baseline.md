# Plan 33 baseline: engine speed before any change

> **Status:** measurements of the release branch at `83582a63d1`, taken on 24 Dec 2026 for
> [plan 33](33_engine_speed_plan.md). One card, one engine process, no API, no database: these are the engine's own
> rows, not whole-ingest figures, and not product claims.

## Method

- **Engine.** The frame-engine image built from `83582a63d1`, one container on one RTX A6000 (48 GB) that it does
  not own alone (another idle engine process holds 13 GB on the card). TensorRT executor, the settings of the example install:
  16 lanes, 16 workers, budget 2048 MiB, pool 4096 MiB, input region 1024 MiB, in-flight cap 128.
- **Client.** `op-fe-loadgen engine` (closed loop): a fixed number of photos in flight, the photo's bytes in the
  request, 8 s warm-up, 20 s window. CPU is the engine container's own cgroup; GPU busy is `nvidia-smi` utilization
  of the card, sampled every 50 ms (it says a kernel was running, not that the card was full).
- **Plans.** The plans the API sends (`ingest_engine_plan`), with the detector's confidence floor the product uses
  (0.25): `frame` = detector and frame vector; `workspace_full` = that plus a vector per detected box;
  `library_full` = that plus faces, face vectors, expressions, text and photo signals; `library_photo_library` =
  the library plan with no box vectors. `only_*` plans run one branch: `only_detect`, `only_embed_frame`,
  `only_faces` (detector and face vectors), `only_faces_expressions`, `only_ocr`, `only_signals` (no model: decode
  and signals), `only_detect_crops` (detector and box vectors).
- **Photos.** COCO val2017 (435 photos, about 0.3 MP), Wikimedia Commons (12 photos at 3 MP, 12 at 12 MP), and a
  private set of 200 camera JPEGs of 20 MP ("set P"; the files are not in the repository).
- **Host.** 24 cores, 48 threads. The first pass ran **under load** from another project's compile and GPU tests
  (1-minute load 95 to 185, last column); the quiet pass is still to run. Expect the CPU-bound rows (decode of
  20 MP photos) to move most.
- **Files.** Rows, the engine's `/metrics` before and after each row, plans and lists:
  `artifacts_local/reports/engine_baseline_2026-12-24/` (git-ignored). The scripts are kept as a kit (see "How to run these rows
  again"); the load command is `op-fe-loadgen engine --url ... --list ... --plan-file ... --in-flight N
  --warmup-s 8 --window-s 20`.

## Photos, loaded host

| Photos | Plan | In flight | Photos/s | p50 ms | p99 ms | CPU ms/photo | Cores busy | GPU busy % | Host load |
|---|---|---|---|---|---|---|---|---|---|
| coco_0.3mp | `frame` | 1 | 50.8 | 19 | 39 | 18 | 0.9 | 50 | 104 |
| coco_0.3mp | `workspace_full` | 1 | 25.2 | 34 | 98 | 39 | 1.0 | 67 | 112 |
| coco_0.3mp | `library_full` | 1 | 18.3 | 51 | 120 | 74 | 1.3 | 72 | 124 |
| coco_0.3mp | `frame` | 8 | 129.0 | 60 | 96 | 15 | 1.9 | 95 | 122 |
| coco_0.3mp | `workspace_full` | 8 | 42.7 | 188 | 315 | 64 | 2.7 | 99 | 108 |
| coco_0.3mp | `library_full` | 8 | 27.4 | 291 | 458 | 136 | 3.7 | 97 | 117 |
| coco_0.3mp | `frame` | 32 | 158.6 | 199 | 282 | 16 | 2.6 | 100 | 104 |
| coco_0.3mp | `workspace_full` | 32 | 44.7 | 709 | 1035 | 77 | 3.4 | 99 | 110 |
| coco_0.3mp | `library_full` | 32 | 28.3 | 1112 | 1471 | 129 | 3.7 | 99 | 118 |
| commons_3mp | `frame` | 8 | 118.8 | 68 | 105 | 18 | 2.1 | 87 | 141 |
| commons_3mp | `library_full` | 8 | 21.3 | 375 | 482 | 154 | 3.3 | 98 | 147 |
| commons_12mp | `frame` | 8 | 83.8 | 93 | 179 | 35 | 2.9 | 75 | 131 |
| commons_12mp | `library_full` | 8 | 21.9 | 366 | 472 | 137 | 3.0 | 95 | 166 |
| setp_20mp | `frame` | 1 | 7.8 | 121 | 270 | 81 | 0.6 | 10 | 160 |
| setp_20mp | `library_full` | 1 | 4.0 | 239 | 417 | 227 | 0.9 | 20 | 141 |
| setp_20mp | `frame` | 8 | 40.1 | 193 | 367 | 78 | 3.1 | 50 | 128 |
| setp_20mp | `library_full` | 8 | 16.4 | 482 | 796 | 247 | 4.1 | 85 | 131 |
| setp_20mp | `frame` | 32 | 70.0 | 441 | 860 | 77 | 5.4 | 76 | 142 |
| setp_20mp | `library_full` | 32 | 18.1 | 1760 | 2043 | 249 | 4.5 | 93 | 149 |
| setp_20mp | `workspace_full` | 8 | 30.6 | 247 | 509 | 151 | 4.6 | 62 | 142 |
| setp_20mp | `library_photo_library` | 8 | 23.3 | 338 | 495 | 148 | 3.4 | 93 | 159 |
| coco_0.3mp | `library_photo_library` | 8 | 51.1 | 153 | 257 | 52 | 2.7 | 96 | 175 |
| coco_0.3mp | `only_detect` | 32 | 498.2 | 63 | 115 | 5 | 2.5 | 48 | 183 |
| coco_0.3mp | `only_embed_frame` | 32 | 168.0 | 189 | 260 | 10 | 1.7 | 97 | 175 |
| coco_0.3mp | `only_faces` | 32 | 493.7 | 62 | 127 | 5 | 2.6 | 52 | 170 |
| coco_0.3mp | `only_faces_expressions` | 32 | 461.0 | 66 | 144 | 5 | 2.5 | 51 | 171 |
| coco_0.3mp | `only_ocr` | 32 | 69.7 | 457 | 566 | 27 | 1.9 | 83 | 167 |
| coco_0.3mp | `only_signals` | 32 | 834.9 | 35 | 96 | 4 | 3.6 | 26 | 153 |
| coco_0.3mp | `only_detect_crops` | 32 | 59.5 | 536 | 818 | 36 | 2.2 | 99 | 159 |
| setp_20mp | `only_detect` | 8 | 41.7 | 187 | 356 | 70 | 2.9 | 24 | 149 |
| setp_20mp | `only_embed_frame` | 8 | 42.3 | 180 | 365 | 72 | 3.0 | 44 | 161 |
| setp_20mp | `only_faces` | 8 | 40.8 | 186 | 471 | 69 | 2.8 | 16 | 155 |
| setp_20mp | `only_faces_expressions` | 8 | 45.6 | 170 | 326 | 70 | 3.2 | 19 | 152 |
| setp_20mp | `only_ocr` | 8 | 16.3 | 371 | 1678 | 116 | 1.9 | 60 | 136 |
| setp_20mp | `only_signals` | 8 | 48.4 | 161 | 306 | 68 | 3.3 | 16 | 136 |
| setp_20mp | `only_detect_crops` | 8 | 26.5 | 291 | 540 | 142 | 3.8 | 38 | 133 |
| setp_20mp | `only_signals` | 32 | 84.5 | 361 | 781 | 68 | 5.7 | 29 | 138 |
| setp_20mp | `only_detect` | 32 | 76.2 | 390 | 891 | 69 | 5.3 | 40 | 123 |
| setp_20mp | `only_ocr` | 32 | 25.3 | 1243 | 1529 | 121 | 3.1 | 84 | 114 |
| setp_20mp | `only_faces` | 32 | 78.2 | 380 | 877 | 68 | 5.3 | 30 | 105 |

### What the rows say

1. **The full plan sits near one figure whatever is tried on this image:** about 28 photos/s on small photos
   and 18 on 20 MP photos, at 8 and at 32 in flight, with more stream connections, with twice the workers and
   three times the budget, with FP16 text networks, and with a second engine process on the same card (the
   sections below).
2. **Two readings fit most of it, and the rows do not yet separate them.**
   - *The card is full of model work.* The one-model rows add up: detector with box vectors 16.8 ms a photo,
     text 14.3, frame vector 6.0, faces with expressions 2.2, less three shared decodes of 1.2 = 35.7 ms, which
     is 28.0 photos/s against 28.3 measured (15 to 16 against 18.1 on 20 MP). A second process adds nothing.
   - *The text detector's one thread is the pace.* It runs one photo per batch, and the photos per second equal
     1000 / its wall milliseconds per call in every row: 34.9 ms and 28.3/s, 53.9 ms and 18.1/s in the full plan;
     14.0 ms and 69.7/s, 38.7 ms and 25.3/s alone. A photo waits about 440 ms in its queue, its runner is busy
     all the time, and the other models' runners are busy 40 to 75 % of the time on batches of 1.2 to 1.5 rows.
   - *What speaks against the first alone:* FP16 made the text networks 1.3x faster alone and changed nothing in
     the full plan, where the detector's call still took 57 ms of wall time against 28 ms alone. So in the mix
     its call is not paced by its own arithmetic; what it waits for there (other streams' kernels on the card,
     or its own host-side waits and copies) is not measured.
   - What separates them: the quiet-host pass, and the first change that lets two text-detector calls run at
     once or takes host work off that thread (plan 33, `speed-ocr` and `speed-trt-inflight`).
   Where the cost of the models is, from the one-model rows: on small photos box vectors 41 % (6.4 boxes a photo
   at 2.6 ms each), text 40 %, frame vector 17 %; on 20 MP photos the text detector's call is 38.7 ms at
   1440 x 1920 in FP32.
3. **One model at a time, small photos, 32 in flight:** photo signals with no model 835 photos/s; detector 498;
   faces 494 (461 with expressions); frame vector 168; text 70; detector with box vectors 60.
4. **At 20 MP the decode sets the pace of the cheap plans.** With no model at all the engine does 48 photos/s at
   8 in flight and 85 at 32, at 68 CPU-ms per photo and about 117 ms inside the decode stage, on a host whose
   cores were all taken. Detector, faces and frame vector alone all sit at that same rate.
5. **The full plan at one photo in flight:** 18 photos/s on small photos (51 ms), 4 photos/s on 20 MP (239 ms).

### Per-model figures of chosen rows

"ms per batch" is wall time on the model's runner thread, so it includes waiting for the card.
**`coco_0.3mp_frame_1`** (1414 photos in the snapshot interval)

| Model | Rows per photo | Rows per batch | ms per batch | ms per row | Queue ms per call |
|---|---|---|---|---|---|
| `pe_image_encoder` | 1.00 | 1.00 | 9.9 | 9.9 | 3 |
| `yolo26_small_trt` | 1.00 | 1.00 | 3.0 | 3.0 | 5 |

Stage ms per photo (wall time inside the stage, waits included): `detect` 9, `decode` 4, `embed_pe_frame` 4.

**`coco_0.3mp_library_full_1`** (516 photos in the snapshot interval)

| Model | Rows per photo | Rows per batch | ms per batch | ms per row | Queue ms per call |
|---|---|---|---|---|---|
| `arcface_w600k_r50_uint8` | 1.30 | 3.20 | 8.8 | 2.7 | 6 |
| `blendshape_v2` | 0.06 | 1.15 | 0.6 | 0.5 | 2 |
| `facemesh_v2` | 0.08 | 1.11 | 5.8 | 5.2 | 2 |
| `paddleocr_det_trt_uint8` | 1.00 | 1.00 | 14.7 | 14.7 | 0 |
| `paddleocr_rec_trt_uint8` | 2.81 | 4.03 | 13.1 | 3.3 | 2 |
| `pe_crop_encoder` | 6.33 | 6.42 | 19.8 | 3.1 | 2 |
| `pe_image_encoder` | 1.00 | 1.00 | 15.8 | 15.8 | 2 |
| `scrfd_10g_bnkps_uint8` | 1.00 | 1.00 | 6.5 | 6.5 | 6 |
| `yolo26_small_trt` | 1.00 | 1.00 | 7.9 | 7.9 | 6 |

Stage ms per photo (wall time inside the stage, waits included): `detect` 14, `embed_pe_crops` 9, `ocr_rec` 6, `face_embed` 5, `decode` 4, `ocr_boxes` 3.

**`coco_0.3mp_library_full_32`** (827 photos in the snapshot interval)

| Model | Rows per photo | Rows per batch | ms per batch | ms per row | Queue ms per call |
|---|---|---|---|---|---|
| `arcface_w600k_r50_uint8` | 1.43 | 3.64 | 27.4 | 7.5 | 10 |
| `blendshape_v2` | 0.06 | 1.21 | 19.1 | 15.8 | 2 |
| `facemesh_v2` | 0.08 | 1.12 | 25.0 | 22.3 | 3 |
| `paddleocr_det_trt_uint8` | 1.00 | 1.00 | 34.9 | 34.9 | 445 |
| `paddleocr_rec_trt_uint8` | 2.78 | 4.39 | 36.3 | 8.3 | 25 |
| `pe_crop_encoder` | 6.39 | 9.04 | 48.5 | 5.4 | 55 |
| `pe_image_encoder` | 1.00 | 1.48 | 48.0 | 32.4 | 25 |
| `scrfd_10g_bnkps_uint8` | 1.00 | 1.29 | 24.8 | 19.2 | 12 |
| `yolo26_small_trt` | 1.00 | 1.31 | 32.6 | 24.8 | 16 |

Stage ms per photo (wall time inside the stage, waits included): `ocr_detect` 447, `budget` 398, `embed_pe_crops` 93, `detect` 66, `ocr_rec` 40, `crop_copy` 16.

**`setp_20mp_library_full_32`** (538 photos in the snapshot interval)

| Model | Rows per photo | Rows per batch | ms per batch | ms per row | Queue ms per call |
|---|---|---|---|---|---|
| `arcface_w600k_r50_uint8` | 0.57 | 1.26 | 30.3 | 24.1 | 8 |
| `blendshape_v2` | 0.29 | 1.22 | 12.3 | 10.0 | 4 |
| `facemesh_v2` | 0.57 | 1.26 | 27.9 | 22.1 | 5 |
| `paddleocr_det_trt_uint8` | 1.00 | 1.00 | 53.9 | 53.9 | 438 |
| `paddleocr_rec_trt_uint8` | 3.56 | 3.80 | 28.1 | 7.4 | 5 |
| `pe_crop_encoder` | 2.48 | 2.53 | 40.8 | 16.1 | 12 |
| `pe_image_encoder` | 1.00 | 1.22 | 45.5 | 37.4 | 16 |
| `scrfd_10g_bnkps_uint8` | 1.00 | 1.14 | 23.6 | 20.7 | 9 |
| `yolo26_small_trt` | 1.00 | 1.16 | 29.1 | 25.0 | 11 |

Stage ms per photo (wall time inside the stage, waits included): `budget` 776, `ocr_detect` 489, `decode` 128, `crop_jpeg` 126, `detect` 53, `embed_pe_crops` 25.

**`coco_0.3mp_only_ocr_32`** (2001 photos in the snapshot interval)

| Model | Rows per photo | Rows per batch | ms per batch | ms per row | Queue ms per call |
|---|---|---|---|---|---|
| `paddleocr_det_trt_uint8` | 1.00 | 1.00 | 14.0 | 14.0 | 187 |
| `paddleocr_rec_trt_uint8` | 2.73 | 4.10 | 11.9 | 2.9 | 5 |

Stage ms per photo (wall time inside the stage, waits included): `ocr_detect` 216, `budget` 182, `ocr_rec` 14, `decode` 6, `ocr_boxes` 3.

**`setp_20mp_only_ocr_32`** (747 photos in the snapshot interval)

| Model | Rows per photo | Rows per batch | ms per batch | ms per row | Queue ms per call |
|---|---|---|---|---|---|
| `paddleocr_det_trt_uint8` | 1.00 | 1.00 | 38.7 | 38.7 | 349 |
| `paddleocr_rec_trt_uint8` | 3.56 | 3.74 | 17.6 | 4.7 | 1 |

Stage ms per photo (wall time inside the stage, waits included): `budget` 578, `ocr_detect` 428, `decode` 86, `ocr_rec` 19, `ocr_boxes` 12, `ocr_prep` 5.

**`coco_0.3mp_only_detect_crops_32`** (1694 photos in the snapshot interval)

| Model | Rows per photo | Rows per batch | ms per batch | ms per row | Queue ms per call |
|---|---|---|---|---|---|
| `pe_crop_encoder` | 6.42 | 27.00 | 70.8 | 2.6 | 316 |
| `yolo26_small_trt` | 1.00 | 2.52 | 27.4 | 10.9 | 12 |

Stage ms per photo (wall time inside the stage, waits included): `embed_pe_crops` 456, `detect` 56, `decode` 10, `embed_crops` 4, `crop_jpeg` 2, `crop_copy` 2.

**`coco_0.3mp_only_embed_frame_32`** (4771 photos in the snapshot interval)

| Model | Rows per photo | Rows per batch | ms per batch | ms per row | Queue ms per call |
|---|---|---|---|---|---|
| `pe_image_encoder` | 1.00 | 10.35 | 60.3 | 5.8 | 37 |

Stage ms per photo (wall time inside the stage, waits included): `embed_pe_frame` 165, `decode` 13.

**`setp_20mp_only_signals_32`** (2380 photos in the snapshot interval)

| Model | Rows per photo | Rows per batch | ms per batch | ms per row | Queue ms per call |
|---|---|---|---|---|---|

Stage ms per photo (wall time inside the stage, waits included): `decode` 117, `signals` 5, `budget` 3.

## Video, loaded host

The engine's video service, one gRPC stream per video, from `scripts/research/bench3/clients/video.py`: the
detector and tracker on every video, stills cut, faces off unless the row says so. "Videos at once" is the
client's slot count. The clips are public: 16 phone-style 1080p30 clips in H.264 (686 s in all) and 16 in HEVC (870 s), two
10-bit HEVC clips (120 s), ten 1080p60 clips (492 s), and open films at 720p, 1080p and 4K.

| Clips | Videos at once | Options | Video hours per wall hour | Frames decoded per s | Clips | Video s | Wall s | Host load |
|---|---|---|---|---|---|---|---|---|
| h264_1080p30_phone16 | 1 | default | 24.4 | 731 | 16 | 686 | 28.2 | 113 |
| h264_1080p30_phone16 | 4 | default | 36.4 | 1092 | 16 | 686 | 18.9 | 105 |
| h264_1080p30_phone16 | 16 | default | 40.1 | 1203 | 16 | 686 | 17.1 | 99 |
| hevc_1080p30_phone16 | 1 | default | 28.5 | 855 | 16 | 870 | 30.5 | 116 |
| hevc_1080p30_phone16 | 4 | default | 35.6 | 1069 | 16 | 870 | 24.4 | 170 |
| hevc_1080p30_phone16 | 16 | default | 40.8 | 1225 | 16 | 870 | 21.3 | 203 |
| hevc10_1080p_2 | 2 | default | 22.3 | 935 | 2 | 120 | 5.4 | 192 |
| h264_1080p60_10 | 4 | default | 18.7 | 1125 | 10 | 492 | 26.2 | 186 |
| h264_1080p30_phone16 | 4 | --want-faces | 27.3 | 818 | 16 | 686 | 25.2 | 195 |
| h264_720p24_film | 1 | default | 37.9 | 909 | 1 | 734 | 19.4 | 198 |
| h264_1080p24_film | 1 | default | 26.5 | 635 | 1 | 888 | 33.6 | 196 |
| h264_4k24_film | 1 | default | 6.8 | 163 | 1 | 372 | 54.9 | 181 |
| h264_4k60_film | 1 | default | 3.4 | 205 | 1 | 719 | 210.6 | 169 |
| h264_720p24_film_x4 | 4 | default | 48.0 | 1152 | 4 | 2937 | 61.2 | 115 |

### What the rows say

1. **1080p tops out near 1,200 decoded frames per second** (40 video hours per wall hour at 30 fps), with 4 videos
   at once already at 1,070 to 1,090. One video alone runs at 730 to 910 frames per second.
2. **4K is the weak row:** one 4K video decodes 163 to 205 frames per second, 6.8 hours per hour at 24 fps and
   3.4 at 60 fps. A 4K picture is four 1080p pictures, so this is about the 1080p single-video rate per pixel.
3. **60 fps halves the hours per hour** (18.7 against 36.4 at 4 videos): the work follows decoded frames, not
   media time (06:V2).
4. **Faces cost a quarter** at 4 videos (27.3 against 36.4).
5. Over the whole pass the decode thread spent 823 s inside decode and 548 s inside the colour convert for
   234,028 pictures (3.5 and 2.3 ms a picture), and the track thread 670 s waiting for detector answers on
   117,034 detector frames (5.7 ms each): the convert wait is the host wait of 06:V4.

## Settings only, on the same image (loaded host)

Seven rows at 32 photos in flight, the engine restarted for each variant. `base` repeats the first pass and
shows the spread: within 3 % of it on every row.

| Row | `base` | `CUDA_DEVICE_MAX_CONNECTIONS=32` | 32 workers, input 2048, budget 6144, pool 10240 MiB |
|---|---|---|---|
| coco_0.3mp `frame` | 152.1 | 153.0 | 157.4 |
| coco_0.3mp `library_full` | 27.6 | 27.9 | 27.3 |
| coco_0.3mp `only_embed_frame` | 166.5 | 166.6 | 165.5 |
| coco_0.3mp `only_detect_crops` | 58.3 | 59.1 | 58.0 |
| coco_0.3mp `only_ocr` | 73.3 | 74.9 | 69.9 |
| setp_20mp `frame` | 82.6 | 91.5 | 74.0 |
| setp_20mp `library_full` | 17.9 | 19.4 | 18.4 |

Photos per second. Neither setting moves a row beyond the spread on small photos; the 20 MP rows move with the
host's load (their decode is CPU-bound) and need the quiet pass. More stream connections and a larger admission
are not what holds these rows; admission can still matter for a mix with HEIC and RAW photos, which these JPEG
rows do not hold.

## Video decode-ahead, on the same image (loaded host, 25 Dec)

`OP_VIDEO_DECODE_AHEAD` 0 (the default) against 2 and 4, one pass each, video hours per wall hour. This was also
the first full run of the kit's `engine_up.sh` and `video_rows.sh` against an engine: both worked as written.

| Row (clips, slots) | 24 Dec pass | 0 | 2 | 4 | 2 against 0 | 4 against 0 |
|---|---|---|---|---|---|---|
| h264 1080p30, 1 | 24.4 | 22.4 | 28.1 | 26.6 | 1.25 | 1.19 |
| h264 1080p30, 4 | 36.4 | 37.6 | 35.8 | 34.9 | 0.95 | 0.93 |
| h264 1080p30, 16 | 40.1 | 46.8 | 39.4 | 38.5 | 0.84 | 0.82 |
| hevc 1080p30, 1 | 28.5 | 35.3 | 29.8 | 30.7 | 0.85 | 0.87 |
| hevc 1080p30, 4 | 35.6 | 40.7 | 42.1 | 38.0 | 1.03 | 0.93 |
| hevc 1080p30, 16 | 40.8 | 40.4 | 49.2 | 41.1 | 1.22 | 1.02 |
| hevc 10-bit 1080p, 2 | 22.3 | 21.8 | 24.7 | 20.7 | 1.13 | 0.95 |
| h264 1080p60, 4 | 18.7 | 20.6 | 19.2 | 18.3 | 0.93 | 0.88 |
| h264 1080p30 with faces, 4 | 27.3 | 33.5 | 33.6 | 28.0 | 1.00 | 0.83 |
| h264 720p24 film, 1 | 37.9 | 51.5 | 51.5 | 42.1 | 1.00 | 0.82 |
| h264 1080p24 film, 1 | 26.5 | 29.9 | 32.2 | 32.3 | 1.08 | 1.08 |
| h264 4K24 film, 1 | 6.8 | 6.9 | 6.9 | 6.8 | 1.00 | 1.00 |
| h264 4K60 film, 1 | 3.4 | 3.5 | 3.5 | 3.5 | 1.01 | 1.01 |
| h264 720p24 film x4, 4 | 48.0 | 53.1 | 54.6 | 47.4 | 1.03 | 0.89 |

What it says:

- **No decision on decode-ahead.** The ratios go both ways, from 0.82 to 1.25, with no pattern by codec or slots.
- **The video rows do not repeat on a loaded host.** The same setting (0) differs from the 24 Dec pass by up to
  36 % (720p film: 37.9 and 51.5). The host's load was between 53 and 165 during these rows. So the 3 % spread
  of the photo rows does not hold for video here, and a single pass cannot judge a video change.
- **The 4K rows are the exception:** they repeat within 2 % on every pass and do not move with decode-ahead.
  They are bound by the decoder on the card, not by the host, and decode-ahead gives them nothing.
- So this setting, and every video item of plan 33, is judged only on a quiet host, in A B B A order.

## FP16 text networks (measured on a private copy; the install's engines are unchanged)

`OP_FRAME_ENGINE_OCR_PRECISION=fp16` with FP16 engines of the text detector and recogniser built into a scratch
copy of the two models; photos per second at 32 in flight, loaded host, `base` from the settings table.

| Row | `base` (FP32) | FP16 | Ratio |
|---|---|---|---|
| coco_0.3mp `only_ocr` | 73.3 | 96.6 | 1.32 |
| setp_20mp `only_ocr` | 27.2 | 34.7 | 1.27 |
| coco_0.3mp `library_full` | 27.6 | 28.0 | 1.01 |
| setp_20mp `library_full` | 17.9 | 18.0 | 1.00 |

Text detector, wall ms per call: alone 14.0 to 10.2 (small) and 38.7 to 28.2 (20 MP); in the full plan on 20 MP
53.9 (FP32) and 57.4 (FP16). Recogniser alone: 2.9 to 2.3 ms a row (small). No non-finite output was counted. So
FP16 is worth about 1.3x where text is the only work, and nothing on the full plan as it runs today.

### The answers at FP16

Measured the same day through two engines with the text-only plan, 1,548 public photos, each arm run more than
once ([`10_fp16_ocr_accuracy.md`](33_engine_speed_review/10_fp16_ocr_accuracy.md)).

| Set | Photos | FP32 lines also found by FP16 | Matched lines with the same text | The same, both scores 0.5 or more | Score kept against true text |
|---|---|---|---|---|---|
| Large public photos with text (8 to 51 MP) | 373 | 99.1 % of 2,077 | 93.7 % | 97.0 % | no true text |
| COCO-Text 400 | 400 | 99.7 % of 3,053 | 97.4 % | 98.2 % | 99.87 % (finding lines), 100.00 % (words read) |
| TextOCR 400 | 400 | 99.9 % of 7,044 | 96.9 % | 97.6 % | 99.95 %, 99.98 % |
| COCO 200 | 200 | 99.4 % of 342 | 95.6 % | 97.3 % | no true text |

On 175 large photos where FP32 finds no text, FP16 adds one line. FP32 run three times and FP16 run twice gave
the same boxes and text every time. No photo failed and the non-finite counter stayed 0. On large photos this is
agreement with FP32, not accuracy: no public set here has true text for them.

## Two engine processes on one card

`library_full` on small photos, 16 in flight each, both at once: 18.1 and 6.6 photos/s (24.7 together); one
process alone right after: 22.4 (and 30.6 in the short warm row before). A second process on the card does not
raise the total. Without MPS two processes take turns on the card, so this does not show what two text-detector
calls inside one process would do.

## Engine check: fused attention

TensorRT's engine inspector on the served engines (11.5.0.63, built for this card): `pe_image_encoder` FP16 has
259 layers with 25 `mha` nodes, `pe_crop_encoder` FP16 262 layers with 25. The FP32 builds of the same two models
that sit beside them on disk (not served) have 1 `mha` node, 149 separate `MatMul` and 25 `Erf` nodes: attention
is fused only in the FP16 builds. Layer timings are not in the engines (built without detailed profiling).

## How to run these rows again

The kit is [`scripts/bench/engine_speed/`](../../../scripts/bench/engine_speed/README.md). Its README has the
commands, the rows and how to compare a new pass with this one. The result files of this pass, under
`artifacts_local/reports/engine_baseline_2026-12-24/`, hold these sections:

| Section of this document | Result file |
|---|---|
| Photos, loaded host | `rows/photos_loaded.jsonl` |
| Per-model figures of chosen rows | `rows/photos_loaded.metrics/` |
| Video, loaded host | `video/video_loaded.jsonl` |
| Settings only, on the same image | `rows/photos_ab_base.jsonl`, `rows/photos_ab_conn32.jsonl`, `rows/photos_ab_admit32.jsonl` |
| Video decode-ahead | `video/video_ab_base.jsonl`, `video/video_ab_ahead2.jsonl`, `video/video_ab_ahead4.jsonl` |
| FP16 text networks | `rows/photos_ab_ocrfp16.jsonl` against `rows/photos_ab_base.jsonl` |
| The answers at FP16 | `fp16_ocr/results/summary.json`, `fp16_ocr/answers/` |
| Two engine processes on one card | `rows/photos_two_engines.jsonl` |

## Quiet host

Pending: the same photo and video rows on a quiet host.

## After each wave

The same rows, in the same order, appended here with the commit they ran on.

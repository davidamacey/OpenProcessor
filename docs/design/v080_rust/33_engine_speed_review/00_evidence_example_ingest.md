# Evidence: the engine's own counters after one real bulk ingest (24 Dec 2026)

Not a controlled benchmark: one bulk ingest of 978 files of a private library sample (photos about 12 to 24 MP,
many HEIC, some RAW) through the full product on the example install, engine image built from `83582a63d1`,
one RTX A6000 (shared with nothing else heavy on that card), host under load from another project. End to end
978 photos took 153 s (about 6.4 photos/s). Engine settings: lanes 16, workers 16, max in flight 128,
budget 2048 MiB, pool 4096 MiB, executor auto (TensorRT for all but the landmark models and the text tower).
Read from `/metrics` of the frame engine after the run (process lifetime counters; the run above is nearly all
of the load; 424 further "none"-plan requests are thumbnails and the like).

Plan `detect+embed_frame+embed_crops+faces+face_embed+expressions+ocr+signals`: 978 photos, 6,826 s summed
arrival-to-answer (7.0 s per photo with up to 128 in flight). Decode routes: gpu 687, cpu_not_jpeg 679,
cpu_raw 36. Overload answers: in_flight 3,239, budget 483 (budget waits: 1,458 admitted, 483 timed out).
Process CPU 1,800 s. `paddleocr_rec_trt_uint8` deadline errors: 56.

## Models (compute seconds are wall seconds a model's runner ran batches)

| model | calls | batches | rows | rows/batch | compute s | ms/batch | ms/row | queue wait s (sum over calls) |
|---|---|---|---|---|---|---|---|---|
| paddleocr_det_trt_uint8 | 1034 | 1034 | 1034 | 1.00 | 77.7 | 75.2 | 75.2 | 336.1 |
| paddleocr_rec_trt_uint8 | 987 | 777 | 5985 | 7.70 | 73.7 | 94.9 | 12.3 | 2484.7 |
| pe_crop_encoder | 829 | 816 | 3996 | 4.90 | 42.3 | 51.8 | 10.6 | 13.8 |
| pe_image_encoder | 1034 | 818 | 1034 | 1.26 | 41.2 | 50.4 | 39.9 | 22.2 |
| yolo26_small_trt | 1034 | 836 | 1034 | 1.24 | 32.0 | 38.3 | 30.9 | 19.9 |
| scrfd_10g_bnkps_uint8 | 1034 | 863 | 1034 | 1.20 | 28.1 | 32.5 | 27.2 | 16.0 |
| arcface_w600k_r50_uint8 | 499 | 483 | 1113 | 2.30 | 18.9 | 39.2 | 17.0 | 4.9 |
| facemesh_v2 (rust) | 482 | 468 | 919 | 1.96 | 18.4 | 39.3 | 20.0 | 4.4 |
| blendshape_v2 (rust) | 427 | 390 | 762 | 1.95 | 6.1 | 15.7 | 8.0 | 1.9 |
| pe_text_encoder (rust) | 243 | 243 | 243 | 1.00 | 1.3 | 5.4 | 5.4 | 0.0 |

Sum of compute seconds: about 340 s in a 153 s run.

What stands out (to be explained by reading the code, not assumed):
- Batches are almost always one call: 1.2 to 1.3 rows per batch for the detector, the face detector and the frame
  encoder while up to 128 photos were in flight and thousands of overload answers were sent.
- A batch of about one row takes 30 to 50 ms of wall time on models whose TensorRT FP16 engines run a single row
  in a few milliseconds alone. Either the card is shared so finely between ten models' streams that each batch
  waits on the others, or something per batch is slow (synchronisation, copies, shape changes).
- The text recogniser is the queue: 2.5 s of batcher wait per call, 95 ms per batch of 7.7 rows, and calls
  still do not merge into larger batches. The text detector always runs batch 1 at 75 ms.

## Stages (wall seconds of a worker thread in the stage; a model call counts while the worker waits)

| stage | seconds | images | ms/image |
|---|---|---|---|
| budget (wait for admission) | 4456.1 | 1941 | 2295.8 |
| ocr_rec | 2671.1 | 859 | 3109.5 |
| decode | 783.2 | 1941 | 403.5 |
| ocr_detect | 400.7 | 1034 | 387.5 |
| crop_jpeg | 80.7 | 1402 | 57.6 |
| detect | 75.7 | 1034 | 73.2 |
| ocr_boxes | 22.9 | 1034 | 22.1 |
| signals | 20.7 | 1034 | 20.0 |
| crop_copy | 17.4 | 1402 | 12.4 |
| derivative_jpeg | 16.1 | 1010 | 15.9 |
| face_embed | 16.0 | 498 | 32.2 |
| derivative_render | 15.2 | 1402 | 10.9 |
| expression_scores | 11.4 | 427 | 26.8 |
| expression_landmarks | 10.0 | 481 | 20.8 |
| blur | 9.8 | 1034 | 9.4 |
| face_detect | 9.7 | 1034 | 9.4 |
| embed_crops | 4.7 | 829 | 5.7 |
| ocr_crops | 2.8 | 1034 | 2.7 |
| face_align | 2.4 | 498 | 4.8 |
| face_blur | 2.1 | 498 | 4.2 |

Memory at rest after the run: ledger workspace 9.5 GB, weights 3.0 GB; frame pool reserved 4.1 GB (peak 4.9);
nvJPEG lane buffers 2.3 GB (peak 2.9, grow-only); colour tables 96 MB; process RSS 12.4 GB; the card showed
12.8 GB for the engine. Device bytes per model: paddleocr_det 1.58 GB, pe_text 1.44, pe_image 1.43,
paddleocr_rec 1.24, pe_crop 1.06, yolo26_small 0.49, scrfd 0.41, arcface 0.28, facemesh 0.17, blendshape 0.09.

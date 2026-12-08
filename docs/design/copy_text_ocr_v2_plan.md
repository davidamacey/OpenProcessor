# Copy text (OCR) v2: plan

Status: built and merged on `int/consolidate` (PP-OCRv6 copy text); written 2026-12-03. The code is on `int/consolidate`, read at `5901b9631`
(worktree `.claude/worktrees/consolidate`). The OCR code there is unchanged from the w11 build (`936b9d86f`).
This file was saved in the main checkout. Commit it on the integration branch together with the first lane.

## 0. The user's job and the gap

A person opens a photo of a sign, a menu or a document. They pick a line of text, copy it and paste it
somewhere else. The library also finds the photo when they search for that text.

The ch9 gate row "Copy text" is in `artifacts_local/plan_hub/chapters/9_library_completeness.md` §5, line 180.
Its wording: "a served line box overlaps a labelled box holding the same text for at least 0.90 of the
labelled lines". The kit implements it as follows: a served line must contain the whole text of the labelled
line, and its box must cover at least half of the labelled line's box (§4).

| Run | Set | Lines found | Words found |
|---|---|---|---|
| w11 (`936b9d86f`) | 100 TextOCR val photos (`.claude/tmp/op-combined/source/ch9/text`) | 660 / 1,344 = **0.491** | (in the row as `words_found`) |
| w8 | same set, word rule | | 0.648 |

The result of this plan has three parts: a measured choice of models and settings (§5), the product change for
that choice (§6), and one question for the owner about the bar (§7).

---

## 1. Today's pipeline (facts, file:line on `int/consolidate`)

The text path is the Rust frame engine's `ocr` branch, which calls two TensorRT models in Triton. Photos for
the library call it through `ocr_spec()`. No Python OCR runs in the product path.

| Step | What runs | Where |
|---|---|---|
| Plan values | `ocr_spec()`: detector `paddleocr_det_trt_uint8`, recogniser `paddleocr_rec_trt_uint8`, `batch=16`, `max_lines=128`, `det_side=736`, `det_limit='min'`, `det_max_side=1920`, no antialias, `thresh=0.2`, `box_thresh=0.45`, `unclip_ratio=1.4`, `taps=1` | `src/services/engine_inference.py:81-82` (`OCR_MAX_LINES`, `OCR_DET_SIDE`), `:215-230` (`ocr_spec`); model names `src/config/settings.py:55-56`; wire bounds `src/domain/frame_engine_wire.py:751-752` (`OCR_MAX_BATCH=16`, `OCR_MAX_DET_SIDE=1920`) |
| Library caller | `photo_text_analyser(session, ocr_spec())`; results kept with no score filter (`min_det_score=0.0, min_rec_score=0.0`) | `src/services/curation/ingest_library.py:347`, `:118`; rows written by `_text_rows` `:228` |
| Detector input | PaddleX `DetResizeForTest` type 0: `min` raises the short side to 736 (never shrinks), the long side is capped at 1920, then each axis is rounded to a multiple of 32. Written as uint8 BGR by the GPU resampler | `engine/crates/frame_engine/src/branches/ocr/lines.rs:21` (`det_size`), `engine/crates/frame_engine/src/branches/ocr/mod.rs:69` (`det_canvas`) |
| Detector model | **PP-OCRv6 small det** (PPLCNetV4 + RepLKFPN, 2.48 M params), ONNX from `PaddlePaddle/PP-OCRv6_small_det_onnx@28fe589`. TensorRT 11, FP16 baked in (`fp16=True`), uint8 input with ImageNet mean/std in the graph, profile 1x3x32x32 / opt 736x736 / max 1x3x1920x1920, `max_batch_size: 1`, 2 instances | `export/download_paddleocr.py:42-47`; `export/export_paddleocr_det.py:29,36,39,40,117`; `models/paddleocr_det_trt_uint8/config.pbtxt:14,34` |
| Boxes | DB post-process `box_type=quad`: binarise at 0.2, mean map score inside the box ≥ 0.45, unclip 1.4 (Clipper port), `MIN_SIZE=3`, `MAX_CANDIDATES=3000`, no dilation. Above `max_lines` the lowest detector scores are dropped and counted in `ocr_overflow` | `engine/crates/frame_engine/src/branches/ocr/db.rs:11,13,38`; `mod.rs:116-150` (`settle`) |
| Reading order | sort by the first corner `(y, x)`, then swap neighbours less than 10 px apart in y into x order (`SortQuadBoxes`) | `db.rs:85-100` |
| Line crops | each quad is warped from the full-resolution frame to 48 px high. A box with h/w ≥ 1.5 gets a quarter turn. **There is no 0/180° text-line orientation classifier** | `lines.rs:50` (`is_tall`), `lines.rs:179` (`line_map`), `kernels/ocr_warp.cu` |
| Recogniser model | **PP-OCRv6 small rec** (LCNetV4 + EncoderWithLightSVTR, CTC head, 18,708-character dict + blank + space), ONNX `PaddlePaddle/PP-OCRv6_small_rec_onnx@b8f84f0`. TensorRT FP32/TF32 (ONNX not baked to FP16), arg-max in the graph, profile `1x3x48x48` to `16x3x48x2048`, opt 32x48x320, 2 instances. Batches sorted by width/height, padded to the widest, at least 320 px | `export/download_paddleocr.py:60-65`; `export/export_paddleocr_rec.py:40-69,286-288`; `models/paddleocr_rec_trt_uint8/config.pbtxt:13,38`; `lines.rs:17,242` |
| Text | CTC collapse | `engine/crates/frame_engine/src/branches/ocr/ctc.rs` |
| **Line grouping** | **None.** A served "line" is one detector box. Nothing merges boxes that sit on the same text line, and nothing splits a box | (no code) |
| Served | `GET /curation/projects/{project}/library/photos/{image_id}/text`: the stored rows in reading order, at most `OCR_MAX_LINES`. Each row carries text, an axis-aligned `box` clamped to the photo, a 4-point `polygon` and `score`. Lines on marked region boxes are hidden when text on objects is off | `src/routers/curation/library_photos.py:104`; `src/services/library/photo_text.py:34` (`text_line_wire`), `:63` (cap), `:74` (`photo_text_lines`); contract `contracts/openapi/curation.json` (`get_photo_text_lines_…_text_get`) |

Other facts:

- The text photos are Open Images photos: median long side 1024 px, median short side 759 px, all with EXIF
  orientation 1. For most of them `min 736` therefore reads at about native resolution. A larger detector side
  only helps by upsampling.
- `docs/OCR.md` ("The frame engine's `ocr` branch") measured the effect of size on synthetic 12-22 MP photos.
  Text 12 px high is found 79 % of the time at 1920 px, and text 16 px or higher 98 % of the time. Tiling
  (about 9 detector calls) finds 100 % of the 12 px text. Tiling is not part of the branch.
- In the 100 text photos, 14.4 % of labelled lines are under 12 px high and 35.5 % are under 16 px (§4).
- `max_lines=128` matters on this set. 12 of the 100 photos hold more than 128 TextOCR words, and those
  12 photos carry **527 of the 1,344 labelled lines (39 %)**. Lines past the cap are dropped before they are
  read (`mod.rs:139-148`).

## 2. Documentation read

| Topic | Source | What it says |
|---|---|---|
| PaddleOCR 3.x OCR pipeline, models and parameters | https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html ; https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/OCR.en.md | Det Hmean: PP-OCRv6 medium 86.2 (59.4 MB), small 84.1 (9.6 MB), tiny 80.6 (1.9 MB). PP-OCRv5 server_det 83.8 (84.3 MB, GPU 89.6 ms) and mobile_det 79.0 (4.7 MB, GPU 10.7 ms). Rec avg acc: PP-OCRv6 medium 83.2 (73.3 MB), small 81.3 (20.4 MB), tiny 73.5. PP-OCRv5 server_rec 86.38 (81 MB, GPU 8.5 ms), mobile_rec 81.29 (16 MB, 5.4 ms). **The PP-OCRv6 numbers are on an internal multi-scenario set and the v5 numbers on a general set, so the page says they are not directly comparable.** Defaults: `text_det_limit_side_len` 64, `text_det_limit_type` `min`, `text_det_thresh` 0.3, `text_det_box_thresh` 0.6, `text_det_unclip_ratio` (page text says 2.0; the pipeline YAML below says 1.5), `text_rec_score_thresh` 0.0 (no filter), `use_textline_orientation` True |
| Pipeline default config (source of truth for defaults) | https://raw.githubusercontent.com/PaddlePaddle/PaddleX/develop/paddlex/configs/pipelines/OCR.yaml (and `release/3.3`, which the engine ports) | develop: `PP-OCRv6_medium_det` with `limit_side_len: 64`, `limit_type: min`, `max_side_limit: 4000`, `thresh: 0.3`, `box_thresh: 0.6`, `unclip_ratio: 1.5`; `PP-LCNet_x1_0_textline_ori`; `PP-OCRv6_medium_rec`, `score_thresh: 0.0`; doc orientation and UVDoc unwarping on. release/3.3 is the same with PP-OCRv5 server models |
| Model-level post-process (what the engine uses) | `inference.yml` of `PaddlePaddle/PP-OCRv6_small_det_onnx` and `PP-OCRv6_medium_det_onnx` (Hugging Face) | Both: `DBPostProcess thresh 0.2, box_thresh 0.45, unclip_ratio 1.4, max_candidates 3000`; TRT dynamic shapes 32 / 736 / 4000; BGR, ImageNet mean/std |
| PP-OCRv6 | https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html ; https://huggingface.co/blog/PaddlePaddle/pp-ocrv6 ; arXiv 2606.13108 | Tiers tiny/small/medium (no tier named server or mobile; medium is the server tier). Medium is 34.5 M params in total (det 15.5 M). Det Hmean for Print-EN 93.7/93.6/92.3, Rotated 93.8/93.7/91.0, General 82.8/78.2/73.8, Artistic 69.0/65.3/60.1 (medium/small/tiny). Rec for Print-EN 94.1/93.3/88.4, General 87.5/85.7/78.0, Artistic 71.2/68.4/54.7. Pipeline latency, A100 Paddle: 0.29/0.25/0.13 s per image (I/O included). PaddleOCR 3.7+ uses PP-OCRv6 medium by default |
| PP-OCRv6 licence and files | https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors ; HF API for `PaddlePaddle/PP-OCRv6_{small,medium}_{det,rec}_onnx` | **Apache-2.0.** ONNX repos exist. `PP-OCRv6_medium_det_onnx@61323801669c338b7891481ec7bac61ce31b576a` (inference.onnx 62,032,837 bytes); `PP-OCRv6_medium_rec_onnx@50c7eacafc52fa7bcf4194e8cd08e46f8558504b` (76,554,979 bytes). **The medium rec `character_dict` (18,708 entries) is identical to the small rec dict** (checked offline from both `inference.yml` files), so `models/paddleocr_rec_trt_uint8/ppocrv6_dict.txt` stays as it is. Medium rec input is 48 x W like small (`RecResizeImg [48, 320]`, TRT max 8x48x3200) |
| Text-line orientation | OCR pipeline page above; `PaddlePaddle/PP-LCNet_x1_0_textline_ori_onnx@7fdcf3cf7061163eda7183b224aa334bd33068f7` `inference.yml` | Two classes, `0_degree` and `180_degree`. Input resized to 160 x 80 (w x h), ImageNet mean/std. Top-1 99.42 % (x1_0, 6.5 MB) and 98.85 % (x0_25, 0.96 MB, GPU 2.16 ms). Apache-2.0. It fixes upside-down lines only; quarter turns are already handled by `is_tall` |
| PaddlePaddle GPU install | https://www.paddlepaddle.org.cn/documentation/docs/en/install/pip/linux-pip_en.html (and the GitHub copy `PaddlePaddle/docs/docs/install/pip/linux-pip_en.md`) | GPU wheels for 3.x are not on PyPI. Use `python -m pip install paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu130/`. Python 3.9-3.13. PyPI: `paddleocr` 3.8.0 and `paddlex` 3.8.0 (Apache-2.0, Python ≥ 3.9) |
| TextOCR | https://textvqa.org/textocr/ ; Singh et al., CVPR 2021, https://openaccess.thecvf.com/content/CVPR2021/papers/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.pdf | Annotations CC BY 4.0 (the kit's sources already record this); the photos are Open Images CC BY 2.0. Word-level polygons; illegible words are labelled `.`. No line grouping. Table 4 gives end-to-end F-measure on the **TextOCR test** set at input short side 1000, ICDAR2015 protocol: Mask TextSpotter v3 official weights **34.9**, trained on TextOCR **45.8**, fine-tuned on TextOCR **50.8**; ABCNet official **30.5** |
| UNITS | Kil et al., CVPR 2023, https://arxiv.org/html/2304.03435 Table A6 | TextOCR **val**: detection R 67.1 / P 84.8 / F 74.9, end-to-end **63.6** (UNITS fine-tuned). UNITS_Shared: 63.1 / 83.2 / 71.8, e2e 61.4. The task-list note "0.671 recall" is UNITS's **detection** recall, not end-to-end |
| Second-set licences | Total-Text https://github.com/cs-chan/Total-Text-Dataset ; COCO-Text pin `<scratch>/op-data/ocr_text/PIN.md` | Total-Text: images are not under the BSD-3 code licence, and commercial use, including "internal commercial benchmarking", needs written permission. **Excluded.** ICDAR2015 needs RRC registration and also breaks the owner's rule that tests and docs use COCO and Open Images only. **Excluded.** COCO-Text v1.3: annotations CC BY 4.0, MS-COCO images under per-image Flickr CC licences. Already a STANDARD local set (`ocr_text`, 400 photos, `artifacts_local/datasets/REGISTRY.md:76`). **Used** |

## 3. Where 0.90 sits against published results

- The published scores are end-to-end word scores on TextOCR. They match every word exactly, include short
  words and count false positives:
  - 30.5 to 50.8 F on the test set (TextOCR paper);
  - 63.6 on the validation set (UNITS, a 2023 transformer spotter fine-tuned on TextOCR).

  No published method reaches 0.90 at word level on TextOCR, and none publishes a line-level number.
- Our word share (0.648 at w8) counts recall only. It also uses a looser match: the normalised word only has
  to appear inside a served line, words of 1-2 characters are not labelled, and illegible words are left out.
  It is therefore **not** comparable to those F scores, but it sits in the same range.
- A labelled line is found only if all its words are found and they were served as one box. With 1.0 to 5+
  words per line (§4), the line share is always below the word share. 0.491 against 0.648 is what that
  compounding predicts.
- §4 measures the ceiling of the kit itself: a **perfect reader** scores between 0.84 and 0.935 lines,
  depending on how it splits lines. Under any realistic split, 0.90 is at or above what a perfect OCR
  can score on this kit.

## 4. Does the kit measure the user's job? (offline evidence)

How this was measured: `.claude/tmp/ocr-plan/kit_fairness.py` and `rotated_lines.py` (scratch; promote them
in step R0). They run with `.venv/bin/python` on the w11 manifest and `TextOCR_0.1_val.json`
(`<scratch>/op-data/c9-ek9/textocr/`, all 100 photos are TextOCR val). They import the kit's own
`group_lines` and `found` (`scripts/bench/_eval_rows_intake.py:122,144`), so there is one copy of the rule.
The "perfect reader" reads every TextOCR word exactly, keeps the short ones and skips only the illegible `.`.
It serves lines grouped by the kit's own rule at a join gap of *g* word heights. No product output is used.

| Perfect reader serves lines joined at gap g | Kit lines found |
|---|---|
| g = 0 (one served line per word) | 914 / 1344 = **0.680** |
| g = 0.3 | 1127 / 1344 = 0.839 |
| g = 0.5 | 1184 / 1344 = 0.881 |
| g = 0.75 | 1224 / 1344 = 0.911 |
| g = 1.0 (exactly the kit's own join rule) | 1256 / 1344 = **0.935** |

What breaks, with examples from the 100 photos:

1. **The label drops words that sit inside a line.** The set maker keeps only words of 3 or more characters
   (`scripts/bench/_eval_sets_people_text.py:28-30,148`) and then joins the survivors into lines. The
   labelled line then reads something the photo does not say, so a perfect transcription can never contain
   it as a substring. In the 100 photos, 2,982 TextOCR words were dropped (1,894 of them illegible `.`).
   157 labelled lines (11.7 %) have a dropped word inside their span; 69 of those are illegible words.
   - `13e088e305f53117.jpg`: labelled `Abrir por lado opuesto.`, the photo says `Abrir por el lado opuesto.`
   - `1598ac1613e25ed4.jpg`: labelled `born UTC helping`, the photo says `born UTC is helping`.
   - `16b21fa99bab05e5.jpg`: labelled `WILL TOU`, the photo says `WILL BE TOU`.
2. **The kit's join gap is wider than the gaps a reader splits at.** The kit joins words up to 1.0 word height
   apart (`SAME_LINE_GAP`, `_eval_rows_intake.py:31`). A reader that splits at half a height loses the line
   even when every word is right.
   - `190d115c6f68ca26.jpg`: labelled `MAD KIDS #13 DECEMBER 2008` is one line; served as `MAD KIDS #13` and
     `DECEMBER 2008`, it counts as missed.
   - `01d8880f4597da40.jpg`: `GPRS vodafone` is labelled as one line, but on the phone's status bar these
     are two separate items.
3. **Rotated and vertical text is grouped by axis-aligned boxes.** 25.4 % of the labelled words are rotated
   more than 10° and 16 % more than 30°. 166 labelled lines hold a word rotated more than 30°, and 87 of
   them join several words. For vertical text, word boxes overlap in y, so whole columns are glued together.
   - `05f55cb516868623.jpg` (a shelf of CD spines): one labelled "line" of about 50 words across many spines
     (`AMORPHIS BLACKFIELD … THE PAIN. DANCING …`). No reader would serve that, and a user would not want
     to copy it.

   29 labelled lines have 8 or more words.
4. **The rule penalises splits but does not see over-merges.** `found` checks that the labelled text is a
   substring and that the served box covers at least half of the labelled box. A served line that glues two
   columns, or a whole sign, together still passes for every labelled line inside it. For copy-text, that
   over-merge is the worse error: a split line can still be copied in two picks, a merged one cannot be
   copied cleanly. Any change to line grouping (arm E) must therefore be checked with a separate over-merge
   measure (§5.4).
5. **12 dense photos make up 39 % of the score** (527 of 1,344 lines; book shelves, packaging, newspapers).
   With the cap of 128 lines per photo, part of their text is never read. The score mostly measures these
   few photos.
6. Other details: 35.5 % of labelled lines are under 16 px high and 14.4 % under 12 px. Normalisation
   (`normalised`, `_eval_rows_intake.py:118`) removes case and punctuation, which is fair for copy-and-search.

**Finding.** The word share roughly measures "is the text there for search". The line share is meant to
measure line-by-line copy, but it has four distortions:

- labels that the photo does not say (11.7 % of lines);
- a join gap wider than a reader's split;
- column gluing on rotated text;
- blindness to over-merging.

Even a perfect OCR scores 0.84-0.935 on it. Gains in this plan are reported on the kit as it is. **This plan
does not loosen the bar or change the kit.** Whether to change the measure is the owner's question (§7).

---

## 5. Experiment: a short, bounded GPU research run on public data

### 5.1 Where and how

- **Harness:** a new folder `scripts/research/copy_text_ocr/`, following the pattern of
  `scripts/research/identity_text/` (its own `requirements.txt`, a venv outside the repo, and it loads the
  repo's scoring code by path). It runs the official PaddleOCR 3.8 pipeline on PaddlePaddle GPU. No Docker,
  no product stack.
- **Venv:** `.claude/tmp/venv-ocr-research` (inside the repo, untracked;
  delete it at the end).
  ```bash
  /usr/bin/python3.12 -m venv .claude/tmp/venv-ocr-research
  .claude/tmp/venv-ocr-research/bin/python -m pip install paddlepaddle-gpu==3.3.1 \
      -i https://www.paddlepaddle.org.cn/packages/stable/cu130/
  .claude/tmp/venv-ocr-research/bin/python -m pip install -r scripts/research/copy_text_ocr/requirements.txt
  .claude/tmp/venv-ocr-research/bin/python -m pip freeze > scripts/research/copy_text_ocr/requirements.lock.txt
  ```
  `requirements.txt` pins `paddleocr==3.8.0`, `paddlex==3.8.0`, `numpy`, `opencv-python-headless`,
  `PyYAML` and `pytest` at the versions pip resolves (write the resolved pins back, as identity_text does).
  If cu130 has no 3.3.1 wheel, use the newest 3.3.x on that index and record it.
- **GPU:** `CUDA_VISIBLE_DEVICES=0` or `2` (A6000), **never 1**, which belongs to another project. Both cards
  carried 36-41 GB of 48 GB at planning time. Check that at least 8 GB is free (`nvidia-smi`) and coordinate
  with the session that owns the card before starting.
- **Host lock:** each arm is a separate command of 10 minutes or less, run under
  `artifacts_local/speed_1113/tools/oplock.sh shared 1800 <cmd>`. The timing pass (5.5) runs under
  `exclusive`.
- **Run style:** each command is started with `run_in_background: true` and you wait for its notification.
  No sleep or poll loops, and no `pgrep -f` waiters.
- **Model mapping:** the official pipeline takes model names. Set
  `text_detection_model_name`/`text_recognition_model_name` and
  `use_doc_orientation_classify=False, use_doc_unwarping=False` (the product has neither).
  - **Threshold and size arguments:** pass `text_det_limit_side_len`, `text_det_limit_type`,
    `text_det_thresh`, `text_det_box_thresh`, `text_det_unclip_ratio`, `text_rec_score_thresh=0.0` and
    `use_textline_orientation`.
  - **max side and line cap:** `max_side_limit` (the product's `det_max_side`) and `max_candidates` are set
    through a pipeline YAML passed as `paddlex_config=` (check `PaddleOCR.__init__` in 3.8 for a direct
    argument first). The YAML is a copy of the PaddleX `OCR.yaml` with `SubModules.TextDetection` edited.
  - **The cap of 128 lines** is applied after detection by the harness, as `settle` does: keep the highest
    det scores, then restore reading order.
- **Output to served lines:** each pipeline result row (`rec_texts`, `rec_polys`, `rec_scores`) becomes one
  served line `{text, box}`. The box is the polygon's axis-aligned box normalised to the photo and clamped
  to [0, 1], exactly as `text_line_wire` (`photo_text.py:34`) does. Lines with no area are dropped. The
  served lines are scored with the kit's own `group_lines` and `found` (loaded by path, never copied).

### 5.2 Data

| Set | Photos | Truth | How to get it |
|---|---|---|---|
| **T100** | the 100 w11 photos | the manifest's `truth.photos` | `.claude/tmp/op-combined/source/ch9/text/{photos,manifest.json}` (local). If that scratch is gone, rebuild it with `library_eval_completeness.py --prepare --set text` from `<scratch>/op-data/c9-ek9/_fetch` |
| **T300** | 300 more TextOCR val photos, disjoint from T100 | the same picker rule | `_eval_fetch_ch9.fetch_text(fet, annotations, images_csv, seed=DEFAULT_SEED, count=400)` (`scripts/bench/_eval_fetch_ch9.py:266`). The picker shuffles with the seed and takes the first `count`, so the first 100 are T100; T300 is the remaining 300. It needs the Open Images V7 **train** image list (`oidv6-train-images-with-labels-with-rotation.csv` from https://storage.googleapis.com/openimages/web/download_v7.html), saved to `<scratch>/op-data/c9-ek9/`, and the CC BY 2.0 filter in `fetch_text`. Photos go under `<scratch>/op-data/c9-ek9/_fetch/text400/` |
| **C400** | 400 COCO-Text photos | COCO-Text v1.3 legible English words of 3 or more characters, as fractions; lines formed with `group_lines` | `<scratch>/op-data/ocr_text/` (pin `PIN.md`, annotations in `raw/COCO_Text.zip`). This also guards against overfitting to TextOCR |

`sets.py` in the harness writes each set as `{photo file: [{text, box}]}`, the same format as the kit's truth.

### 5.3 Arms

All arms start from **A** and change one thing each, unless a combination is named.

| Arm | Det | Rec | Det size (`limit_type`, `side`, `max_side`) | Other | Why |
|---|---|---|---|---|---|
| **A** | PP-OCRv6_small_det | PP-OCRv6_small_rec | min, 736, 1920 | 0.2 / 0.45 / 1.4, no textline ori, cap 128 | today's product |
| **B** | PP-OCRv6_medium_det | PP-OCRv6_medium_rec | min, 736, 1920 | as A | the server tier of PP-OCRv6 (drop-in, same dictionary) |
| B-d | medium det | small rec | as A | as A | how much comes from the detector |
| B-r | small det | medium rec | as A | as A | how much comes from the recogniser |
| B5 | PP-OCRv5_server_det | PP-OCRv5_server_rec | as A | as A | the task's "v5 server" option. Its dictionary differs from PP-OCRv6, so adopting it means a dictionary change |
| **C** | best of A/B | best of A/B | as A | `use_textline_orientation=True` (PP-LCNet_x1_0_textline_ori) | upside-down lines |
| **D** | best det | best rec | min 1024; min 1280; max 1920 (long side to 1920); max 2560 | as A | small text. min 1600/1920 are capped at 1920 on these photos, the same as max 1920. 2560 tests whether a larger engine profile is worth it |
| D-t | best det | best rec | best D size | thresholds 0.3 / 0.6 / 1.5 (pipeline defaults); and 0.2 / 0.3 / 1.4 | the two published threshold sets, and recall at a lower box score |
| **E** | every arm above | | | **line merge** after OCR (5.4), at k ∈ {0.5, 1.0, 1.5} word heights | split lines. Post-processing only: CPU, no GPU run |
| **F** | best | best | best | cap 512 lines instead of 128 | the dense photos |

That is about 14 GPU runs (A, B, B-d, B-r, B5, C, 4 x D, 2 x D-t, F). E reuses the saved outputs of every run.

### 5.4 The line merge rule for arm E (a pure function, also the product candidate)

`merge_lines(lines, k) -> lines`. Two served lines are joined when all of these hold:

- their angles differ by at most 10°;
- they share at least half of the shorter height, measured along the normal of the line;
- their heights are within a factor of 1.5;
- the gap along the line direction is at most k x height.

Joining is transitive, left to right along the line direction:

- text: joined with one space;
- polygon: the minimum-area rectangle of the union;
- score: the character-weighted mean.

Report next to the kit score:

- **Over-merge rate:** the share of served lines whose text contains whole labelled lines from two
  different labelled lines that do not overlap in y (or, for rotated text, along the normal).
- **Served lines per photo.**

E only counts if its over-merge rate is no more than A's + 0.02.

### 5.5 Measurements

For every arm and set, write one JSON row to `scripts/research/copy_text_ocr/results/<arm>_<set>.json`.
Commit the results; they are evidence.

- **Kit scores:** `lines_found/lines_total` and `words_found/words_total`.
- **Per-photo macro line share:** a diagnostic, because of the 12 dense photos.
- **Over-merge rate, served lines per photo, overflow count** (lines over the cap).
- **Bootstrap 95 % CI** of the line-share difference against A on T400 (T100 + T300): 1,000 resamples over
  photos, seed 0.
- **Latency:** a separate timing pass on T100 only, under the `exclusive` lock, after 10 warm-up photos.
  Report per-photo p50/p95 wall time with the stage split from PaddleX's per-stage timing (`det`,
  `textline_ori`, `rec`), and peak VRAM from `paddle.device.cuda.max_memory_allocated()`, reset per arm.
  Run single-stream at batch 1.
- **Time per 100,000 photos on one A6000:** two numbers.
  1. Single-stream research estimate = mean wall time x 100,000. Use it to rank arms only; this is Paddle
     inference, not the product's TensorRT.
  2. Product estimate = the product's measured OCR branch time for A x (arm / A ratio from the research
     run). Step I-7 replaces it with a real loadgen measurement.

### 5.6 Calibration check (before any arm counts)

On T100, arm A in the harness must reproduce the product within ±0.03 lines (w11: 0.491). If the w11 row
JSON holds `words_found`, the words must also match within ±0.03.

If the lines differ by more than 0.03, find out why before running other arms. Likely causes:

- the detector is FP16 in TensorRT but FP32 in Paddle;
- the crops use bicubic interpolation in Paddle and bilinear in the kernel (`docs/OCR.md` measured no effect
  on COCO-Text);
- the hide-marked-lines rule;
- the cap of 128.

Record the result. A harness that does not reproduce the product only ranks arms. It cannot predict the gate
number.

### 5.7 Commands (a fresh agent runs these from the repo root)

```bash
# R0: promote the offline kit analysis (no GPU)
.venv/bin/python scripts/research/copy_text_ocr/kit_ceiling.py          # prints the §4 table
# R1: data (network, no GPU)
.claude/tmp/venv-ocr-research/bin/python -I scripts/research/copy_text_ocr/sets.py \
    --textocr <scratch>/op-data/c9-ek9/textocr/TextOCR_0.1_val.json \
    --oi-images-csv <scratch>/op-data/c9-ek9/oidv6-train-images-with-labels-with-rotation.csv \
    --coco-text <scratch>/op-data/ocr_text --out <scratch>/op-data/copy_text_ocr_sets
# R2: one arm per command (repeat per arm; each ≤ 10 min)
CUDA_VISIBLE_DEVICES=2 artifacts_local/speed_1113/tools/oplock.sh shared 1800 \
  .claude/tmp/venv-ocr-research/bin/python -I scripts/research/copy_text_ocr/run_arm.py \
    --arm A --sets <scratch>/op-data/copy_text_ocr_sets --out scripts/research/copy_text_ocr/results
# R3: line merge over saved outputs (CPU)
.venv/bin/python scripts/research/copy_text_ocr/merge_eval.py --results scripts/research/copy_text_ocr/results
# R4: timing pass for A and the finalists
CUDA_VISIBLE_DEVICES=2 artifacts_local/speed_1113/tools/oplock.sh exclusive 3600 \
  .claude/tmp/venv-ocr-research/bin/python -I scripts/research/copy_text_ocr/time_arms.py --arms A,B,<winner>
# R5: summary table
.venv/bin/python scripts/research/copy_text_ocr/summarise.py > docs/research/copy_text_ocr_results.md
```

Harness files:

- `requirements.txt`, `sets.py`;
- `run_arm.py` (arm table as data; pipeline built per arm; saves raw rows per photo to
  `results/raw/<arm>/<set>.jsonl`);
- `score.py` (loads `scripts/bench/_eval_rows_intake.py` by path; served-line conversion; bootstrap);
- `merge_eval.py`;
- `time_arms.py`;
- `summarise.py`;
- `kit_ceiling.py`;
- `tests/` (offline: served-line conversion matches `text_line_wire` on fixtures; `merge_lines` cases;
  arm table parses).

Run `ruff`, `mypy` and pre-commit on the touched files.

### 5.8 Budget

| Item | Budget |
|---|---|
| Venv install, T300 fetch (≈ 300 x 300 KB), C400 adapter | 1 h wall, no GPU |
| GPU runs | 14 runs x 800 photos at ≈ 0.3 s/photo ≈ 4-5 min each. **About 70 min of GPU, cap 2 h**, each command ≤ 10 min |
| Timing pass | ≤ 15 min exclusive |
| Total | **half a day** wall time. Stop and report if the cap is reached |

### 5.9 Decision rule

1. Rank arms by T400 line share (kit as it is). An arm is **better** than another when the T400 difference is
   at least **+0.02** and the bootstrap 95 % CI lower bound is above 0. C400 word share must not fall by more
   than 0.01, and the over-merge rate must stay within A + 0.02.
2. Adopt each change (model tier, orientation, size, thresholds, cap, merge) only if it is better by that
   rule on its own, on top of the changes adopted before it. Use this order: models, size, thresholds, cap,
   orientation, merge.
3. **Cost guard:** if the whole OCR stage of the adopted set costs more than 2x A's research latency or more
   than 1.5 GB extra peak VRAM, report it to the coordinator before implementing it. The 100k-photo time and
   VRAM go into that report.
4. Write the result table and the choice to `docs/research/copy_text_ocr_results.md`, with numbers only and
   no private data. This plan's §6 is then updated to the measured winner.
5. If no set of arms reaches 0.90 on T100 (expected, given §3 and §4), report the best measured number next
   to the perfect-reader ceiling (§4) for the owner's question (§7).

---

## 6. Implementation for the likely winner

**Working hypothesis, which the run must confirm:**

- PP-OCRv6 **medium** det + rec;
- a larger detector side (`min 1280`, inside today's 1920 profile);
- the **line merge** at the k the run picks;
- a higher **line cap**.

Orientation (6.6) is built only if arm C passes the rule.

Lanes follow `~/.claude/CLAUDE.md`: one worktree per lane under `.claude/worktrees/`, light checks only, the
coordinator merges `--no-ff` and runs one wave. Sonnet lanes, Opus review.

| Step | Files | Change | Checks in the lane |
|---|---|---|---|
| I-1 model pins | `export/download_paddleocr.py:35-77`, `export/hub_pins.py` | Replace the two small pins with `ppocrv6_det_medium` (`PaddlePaddle/PP-OCRv6_medium_det_onnx@61323801669c338b7891481ec7bac61ce31b576a`, 62,032,837 bytes) and `ppocrv6_rec_medium` (`PaddlePaddle/PP-OCRv6_medium_rec_onnx@50c7eacafc52fa7bcf4194e8cd08e46f8558504b`, 76,554,979 bytes). Pin each sha256 computed from the download. Delete the small entries (no shims). Update the docstring | existing download/pin unit tests; ruff, mypy |
| I-2 exporters | `export/export_paddleocr_det.py:44` (`ONNX_PATH`), `export/export_paddleocr_rec.py:56-58`; `scripts/export_paddleocr.sh`, `scripts/lib/paddleocr_*.sh` | Point to the medium files. Keep the model names `paddleocr_det_trt_uint8`/`paddleocr_rec_trt_uint8`; they carry no tier. The rec exporter checks at build time that the ONNX repo's `inference.yml` dictionary equals `models/paddleocr_rec_trt_uint8/ppocrv6_dict.txt` and refuses to build otherwise. Keep det FP16 only if the I-7 parity check passes | exporter unit tests; shellcheck |
| I-3 Triton configs | `models/paddleocr_det_trt_uint8/config.pbtxt`, `models/paddleocr_rec_trt_uint8/config.pbtxt` | Header comments say medium. Set instance counts from the measured VRAM (the installer GPU profiles set them; check `scripts/setup.sh` and the profile templates for `paddleocr`). If D picks a side above 1920, raise `UINT8_MAX_RESOLUTION` (`export_paddleocr_det.py:36`) and `OCR_MAX_DET_SIDE` (`src/domain/frame_engine_wire.py:752`) together | config parse test |
| I-4 plan values | `src/services/engine_inference.py:81-82,215-230` | `OCR_DET_SIDE` (and `det_limit` if D picks `max`), `OCR_MAX_LINES` (512 if F wins; the wire allows 10,000, `plan.rs:653-657`), thresholds if D-t wins. `photo_text.py:63` caps reads with the same constant | unit tests of `ocr_spec`; `make contracts` and commit `contracts/` if a wire bound changed (`contracts/json/frame_engine_v1.json`); `cargo test -p frame_engine` contract tests |
| I-5 line merge | new `src/domain/text_line_merge.py` (pure: imports only `config`/`utils`, per the layering ratchet); used in `src/services/library/photo_text.py` `_visible_rows` → merge → `text_line_wire`, so the route and `info_text` stay consistent | Merge **at read**: no schema change, no re-ingest, the stored rows stay the engine's truth, and search (which tokenises the same text) is unchanged. A merged line takes the first row's `seq`, the union rectangle as polygon and the character-weighted score | `tests/domain/test_text_line_merge.py` (watch it fail first: two boxes on one line → one line; two columns → two lines; rotated 30° line; a gap over k → split); update `tests/library/test_photo_text_lines.py` (`-m db`, **pending wave run**) |
| I-6 orientation (only if C wins) | new `export/export_paddleocr_textline_ori.py` (uint8 input via `export/uint8_input.py` `add_uint8_input_reusing`, ImageNet mean/std, 1x3x80x160 to 16x3x80x160); new `models/paddleocr_textline_ori_trt_uint8/config.pbtxt`; download pin `PaddlePaddle/PP-LCNet_x1_0_textline_ori_onnx@7fdcf3cf7061163eda7183b224aa334bd33068f7`; engine: an optional `orienter` field in `OcrSpec` (`engine/crates/frame_engine/src/wire/plan.rs:189-216`, the `OCR_FIELDS` list `:614-623`, `src/domain/frame_engine_wire.py`), a round between `settle` and `line_batches` that warps each quad to 160 x 80 with the existing `ocr_warp.cu` path, calls the model, and rotates the quad's corner order by two for lines read as `180_degree` (the 180° warp then comes from the same kernel) | All engine-side. Contract regenerated in the same commit | `cargo fmt`, `cargo clippy -D warnings`, `cargo test -p frame_engine` (new unit test: corner rotation; golden of the plan parse); `make contracts-check` |
| I-7 build and parity | `model-export` container, `docker compose -p <name>` (never the default name from a worktree) | `./scripts/export_paddleocr.sh all`, reload in Triton. **Coordinator wave**, not a lane: (1) det FP16 vs FP32 kit lines on T100 within 0.005, otherwise build det FP32; (2) `op-fe-loadgen` (`engine/crates/frame_engine_loadgen`, see `--help`) with an OCR-only plan (`{"version": 1, "branches": ["ocr"], …}`) on T100 → photos/s and 100k-photo time on one A6000, plus Triton process VRAM for the pair at the configured instances | |
| I-8 docs | `docs/OCR.md` (model table, sizes, the device memory paragraph, the "differences" table, version history row), `ATTRIBUTION.md` (PP-OCRv6 medium and, if used, PP-LCNet textline ori: Apache-2.0), `CHANGELOG.md` (Keep a Changelog), `docs-site` OCR page if present | `.venv/bin/python scripts/docs/check_docs_vs_code.py` |
| I-9 gate rerun | | **Coordinator wave:** fresh libraries (PE and MobileCLIP projects) ingest the text set at the new engine; `.venv/bin/python scripts/bench/library_eval_completeness.py --work <dir> --project <pe> --project <mc> --row text`; plus the C400 strict end-to-end F1 check from `docs/OCR.md` (must not fall below today's); plus the copy-text e2e `frontend/e2e/stubbed/library/test_copy_text.py`, and open the viewer on two sign photos in a browser (`DISPLAY=:11`) to see that merged lines select and copy as single lines | |

Existing libraries keep their old text until their photos are processed again. Per the owner's standing rule
(re-ingest over migrations), the coordinator re-ingests the libraries it gates on. Check whether the library
has a "re-read text" job before planning a full re-ingest for the owner's libraries, and ask the owner first.

**Standards that apply, and how they are checked:**

- Python rules: ruff, mypy, bandit through `.venv/bin/pre-commit` on the touched files in lanes, and
  `--all-files` in the wave.
- Rust rules: fmt, clippy, tests.
- API rules: the contract is generated (`make contracts`) whenever a wire field or bound changes; the route
  stays a thin handler, and the merge lives in `src/domain`.
- Database rules: no SQL change. The merge runs on rows already capped at `OCR_MAX_LINES`, and no new query
  is added.
- Docker rules: the image builds are unchanged; only the model files change.
- Docs vs code: checked by `check_docs_vs_code.py`.
- Review question for every lane: "Is there a documented PaddleOCR or PaddleX behaviour for this?" The engine
  ports PaddleX; any departure (for example the merge, which PaddleOCR does not do) is written down in
  `docs/OCR.md`.

---

## 7. Owner question: the bar

**What is measured:**

| | Value |
|---|---|
| Published, TextOCR test, end-to-end word F | 30.5 (ABCNet) to 50.8 (Mask TextSpotter v3 fine-tuned on TextOCR) |
| Published, TextOCR val, UNITS | detection recall 67.1, end-to-end 63.6 |
| Ours, kit words (recall, looser match) | 0.648 (w8) |
| Ours, kit lines | 0.491 (w11) |
| **A perfect OCR on the same kit** | **0.84-0.935** depending on how it splits lines; 0.680 if it serves words |
| The bar | 0.90 lines |

0.90 lines is at or above what a perfect reader scores on this kit, under any split that is realistic for
copy-text (§4).

**Why that is (§4):**

- 11.7 % of labelled lines say something the photo does not, because short words were removed before lines
  were built.
- Vertical and rotated text is glued into columns.
- Over-merged lines are not penalised.
- 12 photos carry 39 % of the lines.

**The question.** Which of these should the "Copy text" row be? The planner does not choose; the bar is the
owner's.

1. **Keep the row and kit as they are (0.90).** This plan then aims at the best measured line share and
   reports it against 0.90 and against the perfect-reader ceiling. The row stays red unless the kit changes.
2. **Keep 0.90, but measure the user's job.**
   - Build truth lines from every legible TextOCR word, including short ones.
   - Group them along each word's orientation, not by axis-aligned boxes.
   - Count an over-merged served line as a miss.
   - Optionally hand-check the 1,344 lines on the 100 photos once.

   The number stays the same; the measure changes. The perfect-reader ceiling must first be checked to be
   about 1.0 on the new truth.
3. **Tie the bar to a reference on the same photos**, for example a fixed share of the perfect-reader
   ceiling, or at least the best published spotter's recall run on the same set.
4. **A word bar for search plus a line bar for copy**, for example words found at a fixed level and lines
   split at most once. Numbers to be set by the owner after the research run gives the measured values.

**Recommended moment to answer:** after the research run (§5) reports the best measured line and word shares
for the adopted arms, so the choice is made against real numbers.

---

## 8. Cleanup when this plan is done

Remove the following:

- `.claude/tmp/venv-ocr-research`;
- `.claude/tmp/ocr-plan/` (the scratch analysis), after `kit_ceiling.py` is committed;
- the lane worktrees.

Keep the following:

- the T300 photos and the Open Images CSV under `<scratch>/op-data/` (public data, registered in
  `artifacts_local/datasets/REGISTRY.md` as a new `textocr_400` row);
- `scripts/research/copy_text_ocr/results/`.

Delete this plan file when its last lane has merged and the results doc holds the numbers.

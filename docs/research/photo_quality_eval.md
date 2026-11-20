# Photo quality score (run R5)

Decision: not yet run (the coordinator fills this one line after the full run: "tiers and head: ...; prompt pairs: ...; eyes and smile: lanes Q2a and Q2b run or not run, and the graph-conversion warning").

Run card: chapter 3, run R5. Status: registered 20 November 2026, nothing scored yet. Scripts: `scripts/research/photo_quality/`. Tests: `tests/research_scripts/test_photo_quality.py`.

## Registered before any scoring

### Questions

1. Does a tiered score pick the photo people prefer in a series more often than sharpness alone?
2. Does a small open face model (MediaPipe Face Landmarker) tell closed eyes and smiles well enough to rank the faces of a burst (arm E)?
3. Does a text-phrase pair on the PE vector we already store give an aesthetic tie-break (arm P)?

Published sources: Chang and others, "Automatic Triage for a Photo Series" (SIGGRAPH 2016; the tier idea); NIMA (arXiv 1709.05424); CLIP-IQA (arXiv 2207.12396, AAAI 2023, section 2.1, equations 2 and 3).

### Data

| Use | Set | Count | Notes |
|---|---|---|---|
| Series and best-shot truth | `setp_bursts` (private list, set P source tree) | 21,008 groups of 3 or more photos, neighbours at most 10 s apart | each group cut to its first 6 consecutive photos; 300 groups drawn with seed 20261120; numbers only in this file |
| Eyes (arm E) | `cew` | 2,423 faces (1,192 closed, 1,231 open), 100 x 100 | one person may be on both halves (no identity labels; the open faces come from LFW) |
| Smile (arm E) | `genki4k` | 4,000 faces, smile label, yaw in radians | faces with at most 0.35 rad of yaw only |

Truth for "which shot is best": a Haiku agent, started by the coordinator, views a contact sheet of one group and names the best shot, twice with the photo order shuffled. A group where the two passes name different photos is dropped; the number kept and the number of agreed passes are written in the results. It stands in for a person (owner, 17 and 18 November). The personal library is not used.

Split: by group id. For split seed s in 0..4 the sorted group ids are shuffled with `random.Random(s)`; the first half is the fit half and the second the scoring half. Fitted: the sharpness band (below). Scored: pick accuracy on the scoring half. `cew` and `genki4k` are halved the same way by face (seed 0 is the primary split of the arm E bars; seeds 1 to 4 are reported as spread).

### Metric

Pick accuracy: the share of kept groups in which the score's top photo is the judge's best photo, with a Wilson 95% interval and the chance level (the mean of 1 over group size). A difference between two arms: the mean over the 5 scoring halves, with a paired bootstrap (10,000 resamples of groups, 95% interval) on the pooled picks. Seed spread: the sample standard deviation over the 5 scoring halves of an arm's accuracy; for a difference the larger of the two arms' spreads.

### Arms (every arm picks one photo of a group; later tiers only break ties left by earlier ones)

| Arm | What it does |
|---|---|
| S | sharpness alone: the largest Laplacian variance |
| T1 | sharpness and exposure |
| T2 | T1, then faces (count of frontal faces of at least 64 px, then the largest face size) |
| T2+H | T2, then the LAION improved aesthetic predictor as the last tie-break |
| T2+P | T2, then the prompt-pair score (arm P) as the last tie-break |
| T2+E | T2 with the face tier led by the eyes: fewest closed faces, then most smiling faces |

Tiers in order: (0) a flagged utility photo or duplicate loser is last; (1) sharpness and exposure; (2) faces; (3) a head. Sharpness is the Laplacian variance of the grey image (the engine kernel's grey weights and 4-neighbour Laplacian, `native/frame_engine/kernels/prep.cu` `lap_sums`) at a long edge of 2048 px. Exposure: a photo is "exposure bad" when more than 25% of its grey values are 250 or above, or more than 25% are 5 or below. Sharpness band: a photo stays in tier 1 when its log(1 + variance) is within tau of the best photo's among the exposure-good photos; tau is chosen on the fit half from {0, 0.05, 0.1, 0.2, 0.3, 0.5} (best fit accuracy; the smaller tau on a tie). Utility and duplicate flags: the judge groups are same-camera series, so the flag is not measurable on them; tier 0 is covered by a unit test only.

Face signals come from the MediaPipe Face Landmarker itself (detector and landmarks), not from the product's SCRFD, so the run needs no product stack. Deviation from the card text "today's face detector", reported to the coordinator. A face counts as frontal when the nose tip lies within 0.25 of the inter-ocular distance of the midpoint of the two eyes, horizontally.

### Arm P: the phrase pairs (written before scoring)

1. "a beautiful photo" / "an ugly photo"
2. "a high quality photo" / "a low quality photo"
3. "a sharp photo" / "a blurry photo"
4. "a well exposed photo" / "a badly exposed photo"
5. "a well composed photo" / "a badly composed photo"

Score of a pair: the softmax of the two cosines times a scale (CLIP-IQA section 2.1, equations 2 and 3: the paper's equation 3 has no scale; its softmax is over the plain cosines). We use the PE model's own learned logit scale, read from the checkpoint at run time and written in the results, because a softmax over plain cosines is within 0.01 of 0.5 for every photo. A photo's score is the mean over the 5 pairs. Image vectors: the product's `pe_frame` space (PE-Core-L14-336, `scripts/research/near_dup/encode.py`). Text vectors: the same checkpoint's text tower through open_clip (`PEEncoder.encode_text` needs the Triton text model; `PEEncoder` has no `encode_images`, the image encoder runs in the frame engine). The run checks, on 20 photos, that the open_clip image tower and the `pe_frame` vector agree (cosine at least 0.99) before the text tower is trusted. No code of IQA-PyTorch (PolyForm Noncommercial) is read or copied.

### Arm H: the aesthetic head

LAION improved aesthetic predictor, `sac+logos+ava1-l14-linearMSE.pth` (repository licence Apache-2.0, read on 20 November 2026): a 5-layer MLP on the L2-normalised CLIP ViT-L/14 (OpenAI weights through open_clip) image embedding. NIMA and MUSIQ have no PyTorch weights in a form this run may load without IQA-PyTorch (PolyForm Noncommercial) or a TensorFlow stack; they are listed as not measured and the reason is written with the results. Q-Align is an offline re-ranker, not a head.

### Arm E: the landmarker

Model: `face_landmarker.task` (BlazeFace short-range detector, FaceMesh V2, Blendshape V2), mediapipe 1.2.3, Python IMAGE mode, default CPU delegate (no delegate is set). Closed score of a face: the lower of the two eye-blink scores. Smile score: the mean of the two mouth-smile scores. The 52 score names and the four used are read from the model's own output at the dry run and written below. Faces: at least 64 px on the short side of the detected box (in pixels of the photo as given) and roughly frontal.

Thresholds: closed eyes, the threshold with the highest recall at precision at least 0.90 on the fit half (a tie goes to the higher threshold); smile, the threshold with the best accuracy on the fit half. Fit on half A and score on half B, then swap.

### Bars (registered; never moved)

| Line | Bar |
|---|---|
| Tiers against sharpness alone (T2 against S) | better by more than the seed spread |
| Head (T2+H against T2) | better by more than the seed spread |
| Prompt pairs (T2+P against T2) | better by more than the seed spread |
| Closed eyes on `cew` (faces found, at least 64 px) | precision at least 0.90 and recall at least 0.80 on the scoring half, in both directions; share of faces not found at most 0.10 |
| Smile on `genki4k` (at least 64 px, yaw at most 0.35 rad) | agreement at least 0.85 on the scoring half, in both directions, with its Wilson interval |
| Tiers with eyes (and smile) against tiers without (T2+E against T2) | better by more than the seed spread |

If the judge's two passes agree on fewer than 150 groups the truth is too thin and the run stops and reports.

### Candidates and licences (as stated on 17 and 20 November 2026)

| Candidate | Licence line |
|---|---|
| MediaPipe Face Landmarker bundle and the `mediapipe` 1.2.3 package | both model cards: "Apache License, Version 2.0"; package: "Apache 2.0" |
| PE-Core-L14-336 | "License: Apache-2.0" |
| LAION improved aesthetic predictor | repository: Apache-2.0 |
| CLIP ViT-L/14 (OpenAI weights) | read on the day by the run and written in the results |

Evaluation sets are research data: used for measurement only, never published. The landmarker's intended use is AR on selfie video; its cards say its outputs "do not provide facial recognition or identification". The bundle holds TFLite graphs; the product serves ONNX and TensorRT, so lane Q2a must prove a conversion or stop.

## Run log: CPU steps (20 November 2026, numbers only)

Draw: 300 judge groups from `setp_bursts` (seed 20261120, cut to at most 6, byte-identical copies dropped), 600 sheets (two passes of 300), call budget 600 calls reserved. Output under `artifacts_local/research/R5/judge/` (private).

Arm E on the full sets, landmarker on the CPU (no delegate), score names `eyeBlinkLeft`, `eyeBlinkRight` (closed = lower of the two) and `mouthSmileLeft`, `mouthSmileRight` (smile = mean):

| Set | Faces | Found | Usable | Median ms per image | Result (5 split seeds, both directions) |
|---|---|---|---|---|---|
| `cew` | 2,423 | 98.5% (not found 1.5%) | 2,386 | 35.4 | precision 0.880 to 0.919, recall 0.965 to 0.977; seed 0: 0.897 / 0.969 and 0.909 / 0.969 |
| `genki4k` | 4,000 | 99.2% | 3,122 (64 px and yaw at most 0.35 rad) | 27.1 | agreement 0.937 to 0.949 on 1,561 per half; seed 0: 0.946 and 0.948 |

Against the registered bars: recall and not-found share pass; closed-eyes precision is under 0.90 in 3 of 10 half-directions (0.897 on seed 0 direction 1; 0.890, 0.880 elsewhere), so the CEW line is not met in both directions on seed 0. Smile passes (all above 0.85). Wilson intervals and the verdict are computed at the write-up.

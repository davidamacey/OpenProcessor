# Photo quality score (run R5)

Decision: tiers and head: the tiers (sharpness, exposure, faces) are not better than sharpness alone (0.223 against 0.223, identical picks) and sharpness is barely above chance (0.196); the LAION head clears the registered bar by 0.0005 (gain 0.0419 against spread 0.0414) with a bootstrap interval of -0.022 to +0.118, so it is not recommended on this evidence and lane L-B3 picks the sharpest photo and a person's pick wins; prompt pairs: missed (T2+P is 0.0117 below T2), no prompt-pair head, lane L-B3 computes none; eyes and smile: the closed-eyes line is missed (precision under 0.90 in 3 of 10 half-directions) and the judge groups cannot test the eyes line (1 group with faces), so lanes Q2a and Q2b are not run, `eyes_open` stays empty and nothing ranks "more smiling faces" (smile alone passes its bar at 0.937 to 0.949, but the card closes both lanes on any missed line), and if they are ever reopened the bundle holds TFLite graphs so Q2a must prove a conversion to ONNX or TensorRT or stop.

Decision (R5b, 6 December 2026, section "R5b"): no arm clears the closed-eyes line on CEW (precision at least 0.90 and recall at least 0.80 in all 10 half-directions; the best, E0, E1 and E2, pass 7 of 10, the best eye-crop classifier 6); the burst set HUST-LEBW could not be obtained, so the burst line is not measured. Lanes Q2a and Q2b stay closed, and the `eyes_open` deletion (lane R5B-DEL) is held: the plate plan (section 5.2) closes the question only on a measured burst line or a finding that the burst annotations cannot be scored, and the data is not in hand (it is sent by its authors on request).

Run card: chapter 3, run R5. Status: run finished 20 November 2026; results and decision below. Scripts: `scripts/research/photo_quality/`. Tests: `tests/research_scripts/test_photo_quality.py`.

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

Tiers in order: (0) a flagged utility photo or duplicate loser is last; (1) sharpness and exposure; (2) faces; (3) a head. Sharpness is the Laplacian variance of the grey image (the engine kernel's grey weights and 4-neighbour Laplacian, `engine/crates/frame_engine/kernels/prep.cu` `lap_sums`) at a long edge of 2048 px (the evaluation ran at 2048 px; the engine now measures at 1024 px so film grain and sensor noise do not score as sharpness, see `engine/crates/frame_engine/tests/signals_grain.rs`, and the numbers here are of the old scale). Exposure: a photo is "exposure bad" when more than 25% of its grey values are 250 or above, or more than 25% are 5 or below. Sharpness band: a photo stays in tier 1 when its log(1 + variance) is within tau of the best photo's among the exposure-good photos; tau is chosen on the fit half from {0, 0.05, 0.1, 0.2, 0.3, 0.5} (best fit accuracy; the smaller tau on a tie). Utility and duplicate flags: the judge groups are same-camera series, so the flag is not measurable on them; tier 0 is covered by a unit test only.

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

## Results (20 November 2026, numbers only)

Inputs: 1,625 photos had signals extracted and PE vectors computed (PE logit scale 99.886, the scale used for the phrase pairs). Judge truth: 300 groups drawn, both passes answered all 300, the two passes agreed on 172 (57%); the 128 disagreements were dropped. 172 is above the registered floor of 150, so the truth is thin but usable. Five splits by group id (seeds 0 to 4), about 86 groups per scoring half. The pooled bootstrap in the comparison table ran over 165 groups; the log does not say why 7 of the 172 are absent from it. Chance level (mean of 1 over group size): 0.196.

### Pick accuracy per arm (mean over the 5 scoring halves)

| Arm | Per split (seed 0 to 4) | Mean | Seed spread (sd) |
|---|---|---|---|
| S, sharpness alone | 0.186, 0.221, 0.244, 0.209, 0.256 | 0.223 | 0.0278 |
| T1, plus exposure | identical to S | 0.223 | 0.0278 |
| T2, plus faces | identical to S | 0.223 | 0.0278 |
| T2+E, eyes and smile led | identical to S | 0.223 | 0.0278 |
| T2+H, plus LAION head | 0.291, 0.302, 0.256, 0.198, 0.279 | 0.265 | 0.0414 |
| T2+P, plus prompt pairs | 0.186, 0.186, 0.186, 0.174, 0.209 | 0.188 | 0.0127 |

### Bars, arm by arm

| Line | Registered bar | Result | Verdict |
|---|---|---|---|
| T2 against S | better by more than the spread | gain 0.000, bootstrap 95% interval 0.000 to 0.000, spread 0.0278 | missed |
| T2+H against T2 | better by more than the spread | split gain 0.0419 against spread 0.0414; pooled difference +0.0475, bootstrap 95% interval -0.0217 to +0.1177 | bar met by 0.0005; interval spans zero; not recommended |
| T2+P against T2 | better by more than the spread | split gain -0.0349 against spread 0.0278; pooled difference -0.0117, interval -0.0582 to +0.0338 | missed (worse than the tiers alone, below chance) |
| T2+E against T2 | better by more than the spread | gain 0.000 | missed; not testable (see the faces problem) |
| Closed eyes on `cew` | precision at least 0.90 and recall at least 0.80, both directions; not found at most 0.10 | precision 0.880 to 0.919 over 5 seeds and both directions, under 0.90 in 3 of 10 half-directions (0.880, 0.890, 0.897); recall 0.965 to 0.977; not found 1.49% (found 98.5%, 2,386 usable of 2,423); full-set cut 0.2568 | MISSED on precision. Seed 0 is 0.897 and 0.909, so the registered primary split also misses in direction 1. Recall and found share pass. |
| Smile on `genki4k` | agreement at least 0.85, both directions | 0.937 to 0.949 over 5 seeds and both directions, 1,561 faces per half; lowest half Wilson 95% interval 0.923 to 0.948, highest 0.937 to 0.959; found 99.2%, 3,122 usable; full-set cut 0.3236 | met |
| Tiers with eyes and smile on the judge groups | better by more than the spread | not testable | not measured |

The CEW miss is a miss. The closed-eyes precision bar is 0.90 in both directions on the scoring half; it held in 7 of 10 half-directions and failed in 3, and the lowest value (0.880) has a Wilson interval of 0.861 to 0.898 on 1,193 faces, wholly under the bar. Recall of 0.97 does not offset it: the bar is on both numbers. The card's rule for a missed line applies as written.

### The faces problem

The judge groups are same-camera bursts and almost none hold a face of 64 px or more: the "faces" subset has 1 group. With one group the face tier can neither help nor hurt, which is why T2 and T2+E return exactly the picks of S on every split. So the eyes tier and the smile tier were not tested on the judge groups at all; the third line of arm E is "not measured", not "no gain". The only evidence for arm E is the two public face sets, which measure whether the landmarker can tell closed eyes and smiles apart (smile: yes; eyes: not at the registered precision), not whether ranking a burst by them picks the photo a person prefers. Testing that needs a set of face bursts, which this run does not have.

Why T1 and T2 equal S: on every split the fit chose a sharpness band of tau 0 (only exact ties go to the next tier), and exposure and the face tier break no exact ties among these photos. The tiers as registered therefore reduce to sharpness alone on this truth.

### Arm H and arm P in detail

- Head (LAION improved aesthetic predictor, MLP on the CLIP ViT-L/14 image embedding). The fit chose tau 0.2 or 0.3, letting the head choose among photos whose sharpness is within that band. Accuracy 0.265 against 0.223, but the seed spread of the head arm is 0.0414 and the gain of 0.0419 clears it by 0.0005, with a pooled bootstrap interval of -0.022 to +0.118. By the letter of the bar it passes; by the evidence it is not distinguishable from no gain. Not recommended; a head with a restrictive licence is not at issue because this one does not ship on this result. Parity check on 12 photos: head cosine 1.0000 against the reference. NIMA and MUSIQ were not measured: no weights this run may load without the PolyForm Noncommercial IQA-PyTorch or a TensorFlow stack. Q-Align is an offline re-ranker, not a head.
- Prompt pairs (arm P). Five pairs written before scoring (see above), scale 99.886 (the PE model's own learned logit scale; CLIP-IQA equation 3 has no scale). T2+P is 0.188, below chance and below T2; no head from this arm. `pair_score` is not computed by lane L-B3.

### Licences (as stated)

| Candidate | Licence line | Used here |
|---|---|---|
| MediaPipe Face Landmarker bundle and the `mediapipe` 1.2.3 package | both model cards "Apache License, Version 2.0"; package "Apache 2.0" | measured; Linux x86-64 CPU, default XNNPACK CPU delegate; median 35.4 ms per `cew` image, 27.1 ms per `genki4k` image (images, not faces: one face each) |
| PE-Core-L14-336 | "License: Apache-2.0" | vectors and the phrase pairs |
| LAION improved aesthetic predictor | repository Apache-2.0 | measured; not recommended |
| CLIP ViT-L/14 (OpenAI weights) | not recorded in the run logs; read it from the model page before any use | image encoder of the head |

The landmarker's intended use is AR on selfie video; its cards say its outputs "do not provide facial recognition or identification".

### Eyes and smile (table read by lanes Q2a, Q2b and B0c)

| Item | Value |
|---|---|
| Score names used (read from the model's output at the dry run) | `eyeBlinkLeft`, `eyeBlinkRight` (closed = the lower of the two); `mouthSmileLeft`, `mouthSmileRight` (smile = their mean) |
| Closed-eyes cut (full `cew`, highest recall at precision 0.90) | 0.2568 (per-half cuts 0.243 to 0.275); the line is missed, so this cut is not adopted |
| Smile cut (full `genki4k`, best accuracy) | 0.3236 (per-half cuts 0.221 to 0.358) |
| Smallest face side | 64 px |
| Yaw limit | 0.35 rad (smile line only) |
| Lanes Q2a, Q2b | not run |

### What is not proven

- The truth is one hosted model (Haiku) standing in for a person. It was shuffled twice and the two passes disagreed on 43% of groups, which says the "best shot" of a burst is often not clear even to the judge; the 172 kept groups are the easy ones and the true pick accuracy of any arm on all bursts is unknown. A person's choice may differ from the judge's.
- 172 groups, about 86 per scoring half, give wide intervals: one group is 1.2 points of accuracy, and the seed spread alone is 2.8 to 4.1 points. Small real gains cannot be seen, and a gain of the size the head shows cannot be told from noise.
- One image set (set P), one kind of scene (same-camera bursts at most 10 s apart, cut to 6 photos). Nothing here says how a score behaves on other cameras, video frames or portrait bursts.
- Eyes and smile were never tested on bursts (1 face group), only on two public face sets of small, near-frontal crops (`cew` 100 x 100, with possible shared identities across halves, as the card warned).
- Sharpness is barely above chance on this truth (0.223 against 0.196): either the judge does not choose by sharpness in these bursts, or this sharpness measure is a poor stand-in for it. This run cannot say which.
- Set P is a private set; only counts and rates appear here.

### Reproduce

Measured at commit 6214008e8's parent line on branch `lane/c3-r5`, 20 November 2026; landmarker and splits on the CPU, vectors on one GPU. Raw outputs stay private under `artifacts_local/research/R5/` (`splits.log`, `cew_full.json`, `genki_full.json`, `judge/results.json`). From the repo root with the shared venv:

```bash
.venv/bin/python scripts/research/photo_quality/run.py extract --work DIR --tree TREE --model face_landmarker.task
.venv/bin/python scripts/research/photo_quality/run.py vectors --work DIR --tree TREE --laion-weights WEIGHTS.pth
.venv/bin/python scripts/research/photo_quality/run.py splits  --work DIR --cew CEW.json --genki GENKI.json
```

`DIR` holds the judge groups and truth written by `judge_groups.py`; the face-set results come from `scripts/research/photo_quality/eyes.py`. Host load average was not recorded for this run.

## R5b: eyes closed, second run (6 December 2026, numbers only)

Registered in the chapter 18 plan, section 5.2, before the run: arms E0 (the
MediaPipe blendshape rule), E1 (the eye aspect ratio of Soukupova and Cech, CVWW 2016, from the same Face
Landmarker landmarks) and E2 (both agree), plus the open eye-state models the owner asked to survey (5 December);
data CEW and the face bursts of HUST-LEBW; bars unchanged from R5 (closed-eyes precision at least 0.90 and recall
at least 0.80 in each direction, on CEW and on HUST-LEBW). Raw outputs stay under the chapter 18 research
evidence folder (not tracked).

**HUST-LEBW: not obtainable here, not measured.** No copy on the local disks or the NAS, and no fetch script yet.
The project page ([Hu et al.](https://thorhu.github.io/Eyeblink-in-the-wild/)) offers BaiduYun (needs an account)
and a Mega folder that holds 4 empty folders and no files; nothing was downloaded. Its terms: research use by a
researcher only, no redistribution, commercial use through the authors. Measuring it needs a request to the
authors.

**Models surveyed (licences as stated on 6 December 2026).**

| Model | Source | Licence | Run |
|---|---|---|---|
| E0, MediaPipe Face Landmarker blendshapes | [Google AI Edge](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) | Apache-2.0 | yes |
| E1, eye aspect ratio | Soukupova and Cech, CVWW 2016 (formula) | n/a | yes |
| OCEC P, N, S, C, M, L (24x40 eye crops) | [PINTO0309/OCEC](https://github.com/PINTO0309/OCEC) | MIT (code and models); its dataset ODC-By 1.0 | yes |
| open-closed-eye-0001 (32x32) | [OpenVINO Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/public/open-closed-eye-0001/model.yml) | Apache-2.0 | yes |
| dima806/closed_eyes_image_detection (ViT-B/16) | [Hugging Face](https://huggingface.co/dima806/closed_eyes_image_detection) | Apache-2.0 (training data not stated on the card) | yes |
| MichalMlodawski/open-closed-eye-classification-mobilev2 | [Hugging Face](https://huggingface.co/MichalMlodawski/open-closed-eye-classification-mobilev2) | CC-BY-NC-ND-4.0 | no: licence not usable |
| RT-BENE blink models | [Cortacero et al., ICCVW 2019](https://openaccess.thecvf.com/content_ICCVW_2019/html/GAZE/Cortacero_RT-BENE_A_Dataset_and_Baselines_for_Real-Time_Blink_Estimation_in_ICCVW_2019_paper.html) | CC BY-NC-SA 4.0 | no: licence not usable |
| HUST-LEBW authors' model | [arXiv 1902.07891](https://arxiv.org/abs/1902.07891) | no code or weights found | no |

**Protocol (the R5 protocol on CEW).** 2,386 faces (1,160 closed, 1,226 open: the landmarker's largest face of
64 px or more). Eye crops for the classifiers are cut from the landmarker's lid points; a face is closed only when
both eyes look closed; closed is the positive class. The 10 registered half-directions (5 seeds): the threshold is
fitted on one half for the highest recall at precision 0.90 and scored on the other. MediaPipe 1.3.0 (R5 used
1.2.3); the R5 E0 numbers are reproduced.

| Arm | AUC | Precision min / mean | Recall min / mean | Directions passing (of 10) |
|---|---|---|---|---|
| E0 blendshape | 0.987 | 0.880 / 0.903 | 0.965 / 0.970 | 7 |
| E1 eye aspect ratio | 0.987 | 0.878 / 0.905 | 0.962 / 0.972 | 7 |
| E2 both agree | n/a | 0.879 / 0.904 | 0.955 / 0.971 | 7 |
| OCEC P | 0.944 | 0.868 / 0.901 | 0.773 / 0.803 | 1 |
| OCEC N | 0.934 | 0.866 / 0.902 | 0.765 / 0.779 | 0 |
| OCEC S | 0.943 | 0.864 / 0.898 | 0.794 / 0.810 | 4 |
| OCEC C | 0.953 | 0.864 / 0.899 | 0.835 / 0.854 | 5 |
| OCEC M | 0.950 | 0.865 / 0.901 | 0.820 / 0.834 | 5 |
| OCEC L | 0.954 | 0.877 / 0.901 | 0.855 / 0.870 | 5 |
| open-closed-eye-0001 | 0.881 | 0.865 / 0.899 | 0.559 / 0.609 | 0 |
| ViT-B/16 (dima806) | 0.955 | 0.881 / 0.899 | 0.821 / 0.848 | 6 |

Reading: no arm clears the bar on every direction; the landmark rules (E0, E1) reach recall 0.96 to 0.97 but their
precision dips to 0.878 to 0.880 in 3 of 10 directions, as in R5, and they beat every eye-crop classifier at the
registered point. E2 adds nothing over E0 or E1 on CEW. Speeds were measured on a loaded host and are not
reported as results. The burst question (which frame people prefer) stays open until HUST-LEBW is in hand. No model reaches the bar in all 10 directions: E0, E1 and E2 pass 7 of 10 at best and the best eye-crop model (ViT-B/16) 6 of 10; the `eyes_open` deletion (lane R5B-DEL) is held.

Raw outputs: archived privately, outside the repository (the R5 and R5b runs).

## R5c: closed eyes, a re-fit of the operating point (12 December 2026, numbers only)

A re-fit on the same data; second look.

Registered before any scoring in the culling and photo-quality plan (`docs/design/v080_rust/17_culling_and_photo_quality_plan.md`, section 3.1, 12 December 2026); the table is copied word for word:

| Item | Value |
|---|---|
| Data | CEW, the R5b protocol: 2,386 usable faces (1,160 closed, 1,226 open). The landmarker's largest face of 64 px or more. A face is closed only when both eyes are closed; closed is the positive class |
| Scores | The archived per-face E0 scores from R5b: closed score = the lower of `eyeBlinkLeft` and `eyeBlinkRight`. If the archive lacks per-face scores, they are re-extracted with `scripts/research/photo_quality/eyes.py` (MediaPipe 1.3.0, as R5b), CPU only |
| Arm | **E0 only.** E1 (eye aspect ratio) is reported beside it and decides nothing. Choosing between arms after scoring would be a second test |
| Threshold rule | On the fit half: the threshold with the highest recall at precision **at least 0.95** (on a tie, the higher threshold). Scored on the other half. 5 split seeds, both directions, 10 half-directions, splits exactly as R5 |
| Bar (unchanged from R5, never widened) | Precision at least 0.90 **and** recall at least 0.80 on the scoring half, in **all 10** half-directions. Share of faces not found at most 0.10 |
| Reported | Per direction: precision, recall, Wilson 95% intervals. The recall this costs against R5b's mean of 0.970. The full-set cut at precision 0.95, which becomes `EYES_CLOSED_CUT` |
| Smile | Not refitted. Cut 0.3236 (R5, full `genki4k`, best accuracy; the line passed at 0.937 to 0.949). Re-checked on the product path in Q3 |

Scores: the archive held no per-face scores, so they were re-extracted by `scripts/research/photo_quality/eyes_refit.py extract`, which runs the `eyes.py` landmarker and CEW loop (`eyes.cew_rows`, the code of the R5 run): MediaPipe 1.3.0, the R5 `face_landmarker.task`, CPU, CEW read from its copy on the NAS. 2,423 images, not found 1.49%, 2,386 usable faces (1,160 closed, 1,226 open), the counts of R5b. Arm E0 decides; E1 is reported beside it.

### E0 per half-direction (threshold fitted on one half at precision at least 0.95, scored on the other; 1,193 faces per scoring half)

| Seed | Fit half, scoring half | Threshold | Precision (Wilson 95%) | Recall (Wilson 95%) | Meets the bar |
|---|---|---|---|---|---|
| 0 | A, B | 0.3379 | 0.945 (0.923 to 0.961) | 0.945 (0.923 to 0.961) | yes |
| 0 | B, A | 0.3576 | 0.957 (0.937 to 0.971) | 0.934 (0.911 to 0.952) | yes |
| 1 | A, B | 0.3300 | 0.939 (0.917 to 0.956) | 0.955 (0.935 to 0.969) | yes |
| 1 | B, A | 0.3607 | 0.961 (0.941 to 0.974) | 0.933 (0.909 to 0.950) | yes |
| 2 | A, B | 0.3402 | 0.947 (0.926 to 0.963) | 0.930 (0.906 to 0.948) | yes |
| 2 | B, A | 0.3506 | 0.953 (0.933 to 0.968) | 0.950 (0.929 to 0.965) | yes |
| 3 | A, B | 0.3286 | 0.935 (0.912 to 0.952) | 0.949 (0.928 to 0.964) | yes |
| 3 | B, A | 0.3671 | 0.966 (0.948 to 0.978) | 0.920 (0.895 to 0.939) | yes |
| 4 | A, B | 0.3395 | 0.944 (0.922 to 0.960) | 0.942 (0.920 to 0.959) | yes |
| 4 | B, A | 0.3576 | 0.958 (0.939 to 0.972) | 0.935 (0.913 to 0.953) | yes |

### Summary

| Item | Value |
|---|---|
| E0 half-directions meeting the bar | 10 of 10 |
| E0 precision, lowest on a scoring half | 0.935 |
| E0 recall, mean / lowest | 0.939 / 0.920 |
| Recall cost against R5b's mean of 0.970 | 0.031 (0.970 to 0.939) |
| Share of faces not found | 1.49% (bar at most 10%) |
| E0 full-set cut at precision 0.95 (`EYES_CLOSED_CUT`) | 0.3456573486328125: precision 0.951 (0.937 to 0.962), recall 0.941 (0.925 to 0.953), 1,091 of 1,147 predicted closed faces are closed, on all 2,386 faces |

### E1 beside it (decides nothing)

Score: minus the larger of the two eyes' aspect ratios (Soukupova and Cech, CVWW 2016) from the same landmarks; the R5b code for E1 was not archived, so this is a re-implementation.

| Seed | Fit half, scoring half | Threshold | Precision (Wilson 95%) | Recall (Wilson 95%) | Meets the bar |
|---|---|---|---|---|---|
| 0 | A, B | -0.1469 | 0.961 (0.941 to 0.974) | 0.926 (0.902 to 0.945) | yes |
| 0 | B, A | -0.1546 | 0.945 (0.923 to 0.961) | 0.948 (0.927 to 0.963) | yes |
| 1 | A, B | -0.1518 | 0.947 (0.925 to 0.962) | 0.947 (0.925 to 0.962) | yes |
| 1 | B, A | -0.1493 | 0.955 (0.935 to 0.970) | 0.926 (0.901 to 0.944) | yes |
| 2 | A, B | -0.1539 | 0.942 (0.919 to 0.958) | 0.942 (0.919 to 0.958) | yes |
| 2 | B, A | -0.1453 | 0.964 (0.946 to 0.977) | 0.938 (0.915 to 0.955) | yes |
| 3 | A, B | -0.1607 | 0.934 (0.911 to 0.952) | 0.948 (0.926 to 0.963) | yes |
| 3 | B, A | -0.1469 | 0.963 (0.944 to 0.976) | 0.930 (0.907 to 0.948) | yes |
| 4 | A, B | -0.1597 | 0.938 (0.916 to 0.955) | 0.956 (0.936 to 0.970) | yes |
| 4 | B, A | -0.1486 | 0.958 (0.938 to 0.971) | 0.927 (0.903 to 0.945) | yes |

E1: 10 of 10 half-directions meet the bar; lowest precision 0.934; mean recall 0.939; full-set cut -0.15177529470662188 (precision 0.950, recall 0.941).

Verdict (wording rule of plan section 3.1): **passes the R5 bar after a re-fit**. All 10 E0 half-directions meet precision at least 0.90 and recall at least 0.80, and the not-found share is under 0.10. This is not written "passes the registered bar": the fitted precision of 0.95 was chosen after the R5b shortfall was seen, and the 10 half-directions are 5 splits of the same faces.

Reproduce (from the repo root; the research venv holds mediapipe 1.3.0 and numpy 2.5.5):

```bash
python -m scripts.research.photo_quality.eyes_refit extract --model face_landmarker.task --root CEW_DIR --out ROWS.json
python -m scripts.research.photo_quality.eyes_refit refit --rows ROWS.json
```

### Q3 and QB: the product path and the blink bursts (registered 12 December 2026, numbers pending)

Registered before any scoring in the culling and photo-quality plan (`docs/design/v080_rust/17_culling_and_photo_quality_plan.md`, section 3.3, 12 December 2026); the rows are copied word for word. Q3 checks **pipeline equivalence** (SCRFD, our crop and our runtime, with the cut frozen at `EYES_CLOSED_CUT` 0.3456573486328125 and `SMILE_CUT` 0.3236); it is not a test of the cut on new data. QB is the new data.

| Row | Compared | Bar |
|---|---|---|
| A-R3 (rung 3) | native FP32 against the LiteRT FP32 reference, captured uint8 crops | landmarks max abs at most 1e-3 crop px; blendshape scores max abs at most 1e-4; BI-1 (two runs, batch 1 against 8, bit-identical) |
| A-R4 (rung 4) | native FP16 against native FP32 on CEW and `genki4k` faces | `eyes_closed`, `smile` max abs at most 0.01; the decision at each cut identical on at least 0.995 of judged faces |
| A-C1 crop parity | on every CEW image both find: MediaPipe's own Face Landmarker (`mediapipe` 1.3.0, CPU, its own detector and crop) against our path (SCRFD, `landmark_crop`, native FP32 models); the 478 landmarks mapped back into image coordinates | landmark error normalised by the inter-ocular distance: median at most 0.02 and 95th percentile at most 0.05 [P]; the `eyes_closed` decision at the frozen cut identical on at least 0.98 of faces [P] |
| Q3 eyes, pipeline equivalence | each CEW image centred at native size on a 320 x 320 mid-grey canvas, then SCRFD, our crop, the native models and the frozen `EYES_CLOSED_CUT` | SCRFD not-found at most 0.10, counted separately; precision at least 0.90 and recall at least 0.80 over the faces found, on each of the 10 scoring halves of Q0's splits (no fitting; the halves hold fewer faces than Q0's when SCRFD misses some, and the counts are reported) |
| Q3 eyes, face-size sweep | the same path with each CEW face resized to a side of 64, 128 and 256 px, centred on a mid-grey canvas of 320, 320 and 640 px | the Q3 eyes bar at each size, unchanged |
| Q3 smile | the same path on `genki4k`, faces of at least 64 px and yaw at most 0.35 rad (`src/domain/face_geometry.py` `yaw_deg`) | agreement at least 0.85 on each scoring half with the frozen `SMILE_CUT` |
| QB frames (Eyeblink8) | every annotated frame of the 8 Eyeblink8 videos through the product path, sampled at every 3rd frame (10 frames/s, a burst rate); truth: **closed** when both eyes' fully-closed flags are `C`, **open** when the frame is in no blink (blink id `-1`); half-closed blink frames and frames with an eye not visible are left out | precision at least 0.90 and recall at least 0.80 over the pooled frames, with Wilson intervals; per video reported. SCRFD not-found at most 0.10 |
| QB bursts (Eyeblink8) | each annotated blink as a burst: its frames plus 0.5 s before and after, at 10 frames/s; the `eyes_open` tier then `face_sharpness` pick a top frame | the top frame is truly open (blink id `-1`) in at least 0.95 of bursts [P] |

Results, first sweep (13 December 2026, morning): the native landmarker (`facemesh_v2`) did not load on the card at
FP16 or FP32 ("step 181: a product's operand, row stride or image stride is not 16-byte aligned"; its two heads
wrote a 1,435-value FP32 row), so no row that needs it was measured. Lane v8-cq-mesh-align put each head on 16
bytes of its output row (merged at `c4c18c4937`); the numbers below are the **one allowed re-run** of plan section
3.3 on that merge (13 December 2026; one RTX 3080 Ti, untimed; the frame engine built from the merge, faces at FP16
as the product runs them, FP32 only for A-C1's engine side). Numbers only; no bar, cut, `min_side_px`, canvas or
precision was changed.

| Row | Result | Meets the bar |
|---|---|---|
| A-R3 | Landmarks, native FP32 against LiteRT FP32: max abs 4.12e-4 crop px, batch 8 equal to alone, two runs bit-equal (measured on GPU 1 by lane v8-cq-mesh-align with this harness). Blendshape scores against LiteRT on the same points: max abs 3.5e-6, BI-1 batch and repeat bit-identical (first sweep) | PASS |
| A-R4 | not measured in the re-run (the GPU window closed before the harness chain ran) | not measured |
| A-C1 crop parity | not measured in the re-run (needs the native landmarker's points through the harness; the GPU window closed) | not measured |
| Q3 eyes, pipeline equivalence | 10 of 10 scoring halves: precision 0.930 to 0.952 (lowest Wilson 95% 0.907 to 0.948), recall 0.943 to 0.971 (lowest 0.921 to 0.959); 1,191 to 1,192 judged faces of 1,193 per half, 1 to 2 found and not judged; SCRFD not-found 0.04% (1 of 2,423) | PASS |
| Q3 eyes, face-size sweep 64 px | SCRFD finds 2,421 of 2,423 (not-found 0.08%), but its boxes on a 64 px image are under `min_side_px` (median side 51.7 px, largest 64.1): 1 face judged in all. Per scoring half 0 or 1 judged face; 5 of 10 halves have none (precision and recall 0) | MISS |
| Q3 eyes, face-size sweep 128 px | 10 of 10: precision 0.935 to 0.956 (lowest Wilson 0.913 to 0.953), recall 0.953 to 0.967; 1,193 judged per half; not-found 0 | PASS |
| Q3 eyes, face-size sweep 256 px | 10 of 10: precision 0.945 to 0.961 (lowest Wilson 0.923 to 0.961), recall 0.946 to 0.960; 1,193 judged per half; not-found 0 | PASS |
| Q3 smile | 2,493 usable faces (judged, at least 64 px, yaw at most 0.35 rad); agreement 0.931 to 0.945 on the 10 halves of 1,246 to 1,247 faces (lowest Wilson 95% 0.916 to 0.944) | PASS |
| QB frames (Eyeblink8) | 23,006 labelled frames of 23,665 sampled (every 3rd frame), all judged, not-found 0: pooled precision 0.742 (Wilson 95% 0.709 to 0.772), recall 0.972 (0.955 to 0.983), 552 true closed frames. Per video precision / recall: 1: 0.458 / 0.974; 2: 0.990 / 0.975; 3: 0.785 / 0.911; 4: 0.617 / 0.974; 8: 0.377 / 0.952; 9: 0.962 / 0.974; 10: 0.946 / 1.000; 11: 0.568 / 1.000 | MISS (precision) |
| QB bursts (Eyeblink8) | 408 bursts, every one with a judged frame: the top frame is open in 364, share 0.892 (Wilson 95% 0.858 to 0.919) | MISS |

QB is the new data the eyes decision rests on, and it misses: on video frames of 4 people at about 140 px, the
frozen cut calls many open frames closed (precision 0.742 pooled, 0.377 to 0.990 by video), and the burst pick keeps
an open frame on top in 0.892 of blinks, under 0.95. The 64 px size misses because the sweep's 64 px image holds
a face box smaller than the branch's 64 px floor, so the branch judges almost nothing; the floor was not moved.

Q0's rows were re-extracted for Q3's halves (`eyes_refit extract`, MediaPipe 1.3.0 CPU) and reproduce R5c exactly:
2,423 images, 2,386 usable faces, 10 of 10 half-directions, full-set cut 0.3456573486328125.

**The eyes decision (plan section 3.3).** The "Eyes closed" culling reason and the `eyes` filter are built only when
Q0, every Q3 eyes row, A-C1 and QB frames pass: QB frames and the 64 px sweep miss, so **neither is built** (lane
CQ9's `eyes` filter comes out). The `eyes_open` tier keeps a default weight of 1 only when QB bursts passes: it
misses, so **`eyes_open` defaults to 0** (a person may turn it on). The scores are still computed and stored with
faces on. This was the one allowed re-run; the plan's fail branch applies and no bar moves. Smile passes Q3 on the
product path; its ranking weights stay 0 as section 3.5 sets them.

Reproduce: `scripts/research/photo_quality/product_path.py` collects each set through the frame engine (`collect cew|genki|eyeblink8|mesh`, with `--side 64|128|256` for the sweep) and scores Q3 and QB against the bars above (`score q3-eyes|q3-sweep|q3-smile|qb-frames|qb-bursts ROWS.json --eyes-cut 0.3456573486328125 --smile-cut 0.3236`, with `--q0-rows` for Q3 eyes). `scripts/research/photo_quality/mesh_parity.py` scores A-R3, A-R4 and A-C1 against the `expressions` profile of `scripts/bench/parity_gates.json`: `mediapipe` adds MediaPipe's own side to the `mesh` rows, `crops` cuts the branch's landmarker crops from the engine's boxes and points, `litert` runs the LiteRT FP32 reference, `points` makes the blendshape input of a native mesh, and `r3`, `r4`, `c1` judge the files the harness `engine/crates/faces_rs/tests/real_model_gpu.rs` (kinds `facemesh` and `blendshape`) writes.

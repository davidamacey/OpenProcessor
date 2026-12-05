# Face identity evaluation (run R1, chapter 3)

Status: scored 2026-11-20 (parts A and B on 12 CPU threads, run log `artifacts_local/research/R1/logs/run_ab_1120_1603.log`;
part C on the product stack, GPU 0, 07:14-07:32 the same day). Code base: branch `lane/c3-r1`. No new run was made for this write-up.

Decision: keep today's face model (`arcface_w600k_r50`) with the registered 0.45 / 0.30 thresholds for lane L-P1; neither permissive candidate meets the bar at the registered pair (AuraFace precision 0.9808, lower bound 0.9761; SFace precision 0.9168), and both only reach it after a refit that costs 10 to 12 times more review questions.

## Question

Do the chosen grouping rule and its two thresholds hold on identities they were not fitted on, on photos with several people,
and with a permissively licensed face model?

## Registered before any scoring

**Method (fixed).** Merge-only average-linkage grouping: groups merge best-first while their average pair cosine is at least the
floor; an existing group is never split. Automatic assignment at cosine 0.45 or above; a "same person?" question from 0.30 up to
0.45; below 0.30 the face stays unassigned. At most L reference faces per person (L = 10 and 20, plus "all" as information).
Two faces of one photo are never one person (cannot-link). Sources: [ArcFace](https://arxiv.org/abs/1801.07698),
[Clustering Millions of Faces by Identity](https://arxiv.org/abs/1604.00989),
[Apple, Recognizing People in Photos](https://machinelearning.apple.com/research/recognizing-people-photos). Without the
cannot-link the merge gives the same partition as `scipy.cluster.hierarchy.linkage(method='average')` cut with `fcluster` at the
same cosine; a unit test checks this.

**Data (names from `artifacts_local/datasets/REGISTRY.md`).**

- `eval_faces`: LFW, CALFW, CPLFW, 37,059 photos, identity labels. One face per photo (the detection nearest the image centre),
  36,926 faces with a detection (`face_grouping_core__results.md`). Today's vectors (`arcface_w600k_r50`, 512 wide) are the cached
  `<set>.npz` files of `extract_embeddings.py`. CALFW and CPLFW are derived from LFW photographs: identities, not photos, are split.
- `widerface`: WIDER FACE val, 3,226 photos with many people, no identities. Faces and vectors come from `extract_embeddings.py`
  against the product stack (no cached vectors exist for this set).
- `private_lib_sample_v1`: counts only (step 5), never a name, path, picture or face.

**Split.** The identity names of the pooled `eval_faces` faces are sorted, permuted with `numpy.random.default_rng(0)`, and the
first half is the fit half, the second the test half. No identity is on both sides. Seed 0 everywhere.

**Assignment protocol (run on each half).** Faces of the half are permuted (seed 0); the first 50% are the library, the other 50%
the new faces. Library persons are the merge-only average-linkage groups (floor 0.45) with at least 3 faces (the minimum of
lane L-P1). Reference faces of a person: at most L, chosen by farthest-first traversal starting at the face nearest the group
mean. A new face scores each person by the best cosine to that person's reference faces. Best person at 0.45 or above is an
automatic assignment; from 0.30 up to 0.45 a question; below 0.30 unassigned. A person's identity is the majority identity of its
group; an assignment is correct when the face's identity equals it. An oracle reviewer answers every question (yes when correct).

**Metrics.**

- Precision = correct automatic assignments / automatic assignments, with a Wilson 95% interval and the count.
- Recall (bar) = share of new faces that have a matching person in the library (their identity is the majority identity of some
  library person) and end in the right person after automatic assignment or an oracle-answered question. Recall of automatic
  assignments alone is reported beside it.
- Questions asked, and the share answered yes.
- Batch grouping of the whole half in one shot at 0.45: BCubed precision and recall (`scripts/research/face_grouping/scores.py`).

**Thresholds fitted on one half.** On the fit half the automatic cosine is chosen from the grid 0.30, 0.35, ... 0.60 as the lowest
value whose automatic-assignment precision is at least 0.99 with Wilson lower bound at least 0.985, scored with the reference-face
limit 20 and the review cosine 0.30 (clarified before any scoring; the grouping floor moves with the grid value). The registered pair
(0.45 / 0.30) and the fitted value are both scored on the test half; the bar below applies to the registered pair.

**Several people (`widerface`).** Faces as detected, and again with the product's quality gate for prototypes
(detector score at least 0.7, longest box side at least 40 px). Counted: face pairs of one photo whose cosine is at least 0.45
and at least 0.30 (raw), and same-photo pairs that end in one group of the merge at floor 0.45 and 0.30 with the cannot-link off
and on. Pairs whose boxes overlap with IoU above 0.5 (one face detected twice) are counted separately.

**Candidate models (step 4).** Each candidate runs through the same protocol and split on the faces and five landmarks that the
stack's detector already stored, aligned and embedded by the candidate by itself (ONNX Runtime / OpenCV), whatever its licence.

**Bar.** Precision at least 0.99 (Wilson lower bound at least 0.985) and recall at least 0.90 on the held-out identities, for the
reference-face limits 10 and 20; same-photo merges 0 with the rule on. A candidate model is recommended only if it meets the
same bar; the owner chooses what ships, whatever the licence. A missed bar is recorded as missed and today's model and the
thresholds and limit that came closest stay.

**Stop if** the held-out split has fewer than 2,000 automatic assignments.

## Candidates (step 1, read from the pages on 2026-11-19)

Today's model, the baseline: `arcface_w600k_r50` (InsightFace buffalo_l), 512 wide, 112x112 input, weights non-commercial research.

| Candidate | Source page | Weights licence as the page states it | Training data terms | Input | Width | Decision |
|---|---|---|---|---|---|---|
| AuraFace v1, `glintr100.onnx` (ResNet100, ArcFace loss) | [huggingface.co/fal/AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) | tag `license: apache-2.0`; the card does not say whether it covers weights, code or both | "a commercial dataset comprising face images from various sources"; no name, size or licence of the data is given; the card says it was trained "to enable its usage in commercial setting" | 112x112, five-point aligned | 512 (read from the ONNX output) | run |
| SFace 2021dec, `face_recognition_sface_2021dec.onnx` (MobileFaceNet, SFace loss) | [opencv_zoo, face_recognition_sface](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | "All files in this directory are licensed under Apache 2.0 License" | not stated by the zoo page; the [SFace paper code](https://github.com/zhongyy/SFace) lists CASIA-WebFace, VGGFace2 and MS-Celeb-1M as its training sets, whose own terms are research use | 112x112, five-point aligned | 128 (read from the ONNX output) | run |

Looked at and not run:

- `finanfa-tech/finanfa-face-recognition-v1` ([page](https://huggingface.co/finanfa-tech/finanfa-face-recognition-v1)) states Apache-2.0
  and gives no training data. Its `model.onnx` is byte-identical (same sha256) to today's `arcface_w600k_r50.onnx`, so the label does not
  change the licence of the weights under it. Not a distinct model.
- EdgeFace ([Idiap on Hugging Face](https://huggingface.co/Idiap/EdgeFace-S-GAMMA)): weights `cc-by-nc-sa-4.0`. Not permissive.
- InsightFace buffalo_l / antelopev2 and every ArcFace-family file found trained on WebFace or MS-Celeb-1M lineage: non-commercial.

## Results

All numbers are on the held-out half of `eval_faces`: 18,719 faces, 2,886 identities (the fit half has 18,207 faces, 2,885
identities; seed 0, no identity on both sides). The library of each half is its first 50% of faces, the new faces the other
9,360. Precision is correct automatic assignments over automatic assignments, with Wilson 95% bounds. Recall is the registered
"reviewed" recall (automatic plus oracle-answered questions, over new faces whose person is in the library: 5,562 eligible for
today's model at 0.45); recall of automatic assignments alone is shown beside it. The stop rule (fewer than 2,000 automatic
assignments) was not hit: the smallest count is 3,346.

### Baseline: today's model, `arcface_w600k_r50` (512 wide)

At the registered pair 0.45 / 0.30, held-out half:

| Reference faces | Automatic | Correct | Precision (Wilson 95%) | Recall automatic | Recall reviewed | Questions (yes) |
|---|---|---|---|---|---|---|
| 10 | 5,298 | 5,272 | 0.9951 (0.9928 to 0.9966) | 0.9479 | 0.9844 (0.9807 to 0.9873) | 434 (203) |
| 20 | 5,298 | 5,272 | 0.9951 (0.9928 to 0.9966) | 0.9479 | 0.9844 (0.9807 to 0.9873) | 442 (203) |
| all | 5,299 | 5,273 | 0.9951 (0.9928 to 0.9966) | 0.9480 | 0.9844 (0.9807 to 0.9873) | 447 (202) |

Bar met for 10, 20 and all. The limit makes no measurable difference here (10 and 20 give identical automatic counts). Thresholds
fitted on the fit half (lowest grid cosine with precision at least 0.99 and Wilson lower bound at least 0.985): 0.40. Scored on
the held-out half at 0.40: 5,675 automatic, precision 0.9952 (0.9931 to 0.9967), recall automatic 0.9666, reviewed 0.9839,
340 to 354 questions. So 0.45 is not the fitted value and 0.40 also holds; 0.45 is the more cautious of the two.
One-shot batch grouping of the whole half at 0.45: pair precision 0.9968, pair recall 0.9498, BCubed precision 0.9964, BCubed
recall 0.8382; 4,563 groups, 7 groups that mix identities.

### Candidates beside it (same split, same protocol, vectors from the stored detections)

Held-out half at the registered pair 0.45 / 0.30. Compare verdicts are the paired bootstrap of `heldout.py compare` (10,000
resamples over 9,360 new faces, difference = candidate minus baseline); in every row the interval excludes 0, so each
difference is real.

| Model (width) | Limit | Automatic | Precision (Wilson 95%) | Recall automatic | Recall reviewed | Questions (yes) | Bar | Compare: precision diff (95%) | Compare: recall diff (95%) |
|---|---|---|---|---|---|---|---|---|---|
| AuraFace v1 (512) | 10 | 4,109 | 0.9808 (0.9761 to 0.9845) | 0.8826 | 0.9520 (0.9454 to 0.9579) | 3,887 (317) | missed | -0.0143 (-0.0185 to -0.0104) | -0.0323 (-0.0381 to -0.0267) |
| AuraFace v1 (512) | 20 | 4,113 | 0.9805 (0.9759 to 0.9843) | 0.8833 | 0.9520 (0.9454 to 0.9579) | 3,907 (314) | missed | -0.0145 (-0.0187 to -0.0106) | -0.0323 (-0.0381 to -0.0267) |
| AuraFace v1 (512) | all | 4,115 | 0.9803 (0.9756 to 0.9841) | 0.8835 | 0.9520 (0.9454 to 0.9579) | 3,923 (313) | missed | -0.0148 (-0.0189 to -0.0108) | -0.0323 (-0.0381 to -0.0267) |
| SFace 2021dec (128) | 10 | 5,772 | 0.9168 (0.9094 to 0.9237) | 0.9460 | 0.9660 (0.9610 to 0.9705) | 3,579 (112) | missed | -0.0783 (-0.0851 to -0.0714) | -0.0183 (-0.0224 to -0.0146) |
| SFace 2021dec (128) | 20 | 5,794 | 0.9135 (0.9060 to 0.9205) | 0.9462 | 0.9659 (0.9608 to 0.9703) | 3,557 (110) | missed | -0.0816 (-0.0887 to -0.0745) | -0.0185 (-0.0226 to -0.0147) |
| SFace 2021dec (128) | all | 5,811 | 0.9109 (0.9033 to 0.9179) | 0.9462 | 0.9659 (0.9608 to 0.9703) | 3,541 (110) | missed | -0.0842 (-0.0913 to -0.0771) | -0.0185 (-0.0226 to -0.0147) |

At the registered pair neither candidate meets the precision bar (0.99 with lower bound 0.985); their recall (reviewed) is above
0.90 but they ask 3,500 to 3,900 questions where today's model asks about 440, because their cosines sit lower for the same pair
of photos. The cosine scale is model-specific, so the fixed 0.45 / 0.30 do not transfer. Refitting on the fit half (same rule as
the baseline), scored on the held-out half:

| Model | Fitted automatic cosine | Automatic | Precision (Wilson 95%) | Recall automatic | Recall reviewed | Questions (limit 10) | Bar |
|---|---|---|---|---|---|---|---|
| AuraFace v1 | 0.50 | 3,346 (limit 10) | 0.9955 (0.9926 to 0.9973) | 0.8418 | 0.9545 (0.9476 to 0.9606) | 4,171 | met |
| SFace 2021dec | 0.55 | 4,177 (limit 10) | 0.9940 (0.9912 to 0.9959) | 0.8902 | 0.9715 (0.9663 to 0.9759) | 5,158 | met |
| arcface_w600k_r50 (baseline) | 0.40 | 5,675 | 0.9952 (0.9931 to 0.9967) | 0.9666 | 0.9839 (0.9804 to 0.9868) | 340 | met |

Limit 20 and "all" give the same figures within 0.001 (AuraFace limit 20: 3,351 automatic, precision 0.9955, questions 4,190).
One-shot batch grouping at 0.45 (registered, as run): AuraFace pair recall 0.8755, BCubed recall 0.6661, 6,553 groups; SFace pair
precision 0.9963, BCubed precision 0.9907 (the lowest of the three), pair recall 0.9509.

The refit rows are a different threshold from the registered one, chosen on the fit half only, and the bar as registered names
0.45 / 0.30. They show that both candidates can reach the precision bar with a higher automatic cosine, at the price of a much
larger review load (4,171 and 5,158 questions per 9,360 new faces, against 340 to 434) and, for AuraFace, 0.84 automatic recall.

### Weights licences (read from the pages on 2026-11-19, see the candidate table above)

- `arcface_w600k_r50` (baseline): non-commercial research weights (InsightFace buffalo_l).
- AuraFace v1: tag `apache-2.0` on the model page; the card does not say whether it covers the weights, and the training data
  ("a commercial dataset") is unnamed and unlicensed in the card. Treat the licence as stated but unverified.
- SFace 2021dec: Apache-2.0 (opencv_zoo directory); the training sets named by the paper code (CASIA-WebFace, VGGFace2,
  MS-Celeb-1M) carry research-use terms, so the data terms are unresolved.
Neither is a clean permissive model with documented data terms.

### Several people (`widerface`, step 3), today's detector and model

3,226 WIDER FACE val photos, 20,269 faces as detected, 3,149 photos with a face, 2,028 with two or more.

| Face set | Faces | Photos with 2+ faces | Same-photo pairs with cosine >= 0.45 | >= 0.30 | Merged at 0.45, rule off | rule on | Merged at 0.30, rule off | rule on |
|---|---|---|---|---|---|---|---|---|
| as detected | 20,269 | 2,028 | 4,653 | 20,465 | 2,841 | 0 | 8,071 | 0 |
| quality gate (score >= 0.7, side >= 40 px) | 8,012 | 1,396 | 207 | 542 | 204 | 0 | 444 | 0 |

Without the same-photo rule the thresholds alone would merge 2,841 pairs of faces from one photo (204 after the quality gate) at
0.45: each a certain error. With the rule on the count is 0, which meets the bar. Pairs with overlapping boxes (one face detected
twice, IoU above 0.5) number 0 in both sets, so the raw pairs are different faces. The rule is a constraint of the grouping,
independent of the model, so the 0 holds by construction for the candidates; the candidates' raw pair counts were not computed
(not run, not needed for the decision).

### Part C: the owner's library sample (`private_lib_sample_v1`), counts only

643 faces; 395 groups at the automatic cosine (19 groups of three or more faces); 303 groups at the review cosine; 366 faces sit
in groups that exist only in the question band, from 92 question merges. Today's model only. Nothing identifies a person or a
photo.

## Decision (against the bar)

Bar: precision at least 0.99 (lower bound 0.985), recall at least 0.90 on held-out identities, same-photo merges 0 with the rule on.

- Today's model at 0.45 / 0.30 meets it for limits 10 and 20 (precision 0.9951, lower bound 0.9928; recall 0.9844; same-photo
  merges 0). Lane L-P1 keeps `arcface_w600k_r50`, 0.45 / 0.30, and a reference-face limit of 10 (20 gives identical results, so the
  smaller list is enough).
- AuraFace v1 and SFace 2021dec do not meet the bar at the registered pair. Each meets it only at a refit automatic cosine (0.50,
  0.55), with 10 to 12 times the questions. Neither is recommended for adoption on this evidence. A permissive model remains
  possible: the owner may choose AuraFace at 0.50 / 0.30 accepting the review load and the unverified data terms; the owner
  chooses what ships, whatever the licence.

## Not proven

- Held-out identities are public celebrity photographs (LFW family) with one detection per photo; CALFW and CPLFW derive from LFW
  photographs, and the split is by identity, not by photo source. This is not the owner's library: its faces, ages and capture
  conditions differ, and part C is counts only, with no ground truth, so precision on that library is not measured.
- Recall is an oracle-reviewed recall: it assumes the reviewer answers every question correctly and cheaply, and the review load
  of the candidates (4,000 to 5,000 questions) would cost real review time.
- WIDER FACE has no identities: the same-photo counts say nothing about precision across photos, and the rule's zero is true by
  construction. The candidates' same-photo counts were not computed.
- Only two candidates were run; the card allowed three, and the third page (finanfa) holds the baseline's weights under another
  label. Weights licences are as the pages state them; no legal review, and the training-data terms of both candidates are unresolved.
- One seed (0) for the split; the fitted cosine could move with another split. The paired bootstrap covers new-face sampling only.

## Follow-up: a centroid pass over the persons (2026-12-05)

Measured at commit 839c59540 on CPU only (48 threads, load average 40 to 61 from other sessions on the host); every step is
deterministic, so each number is one run. Raw outputs: `artifacts_local/research/R1/centroid_pass_20261205/`.

The one-shot batch grouping above keeps BCubed precision at 0.9964 but splits identities (BCubed recall 0.8382). On live public
libraries the splits are one person in two or more persons whose faces differ by pose or light (a profile group and a frontal
group of one actor): the average pair cosine between the two groups stays under the 0.45 floor (0.432 for the clearest case)
while the cosine of their mean vectors is 0.677. Within-group spread lowers the average pair cosine of two groups by the norms
of their means; the cosine of the means does not carry it. So the persons of the first pass (groups of three faces or more, or
anchored) go through a second, merge-only pass with centroid linkage under the same three rules (same photo, two anchors, a
refusal), as Apple's people pipeline grows its first-pass clusters with a second hierarchical pass
([Recognizing People in Photos](https://machinelearning.apple.com/research/recognizing-people-photos), "second pass"; centroid
linkage as in [`scipy.cluster.hierarchy.linkage`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html),
`method='centroid'`, on unit-normalised means).

Measured with today's vectors, first pass as shipped (floor 0.45, three faces), centroid floor on a grid:

| Data (public) | Labels | First pass | Centroid 0.45 | Centroid 0.50 | Centroid 0.55 |
|---|---|---|---|---|---|
| `commons_faces`, 18,568 gated faces, 856 persons; labels from the 1,837 gated faces alone in their photo | wrong pairs / correct pairs | 8 / 10,291 | 10 / 11,004 | 8 / 11,004 | 8 / 10,941 |
| Commons events library (live, 5,941 gated faces, 284 persons; 1,034 labelled faces, 112 identities) | pair precision, pair recall, identities split | 1.0000, 0.9488, 6 | 1.0000, 0.9704, 0 | 1.0000, 0.9704, 0 | 1.0000, 0.9607, 2 |
| Commons people library (live, 248 faces, 30 persons) | persons changed | - | 0 | 0 | 0 |
| Public video set (live, 2,153 gated faces, 110 persons) | merges, each checked by eye | - | 12, all one person | 11, all one person | 9, all one person |

Person pairs whose majority identity differs, both persons at least 90 % one identity (157,672 pairs of 565 persons of
`commons_faces`): the highest centroid cosine is 0.395 (99.99th percentile 0.279). The floor is 0.50: the lowest grid value that
adds no wrong pair on `commons_faces`, 0.105 above the highest impostor pair, and it keeps every merge the 0.45 grid value makes
on the labelled live library. The live rows are read-only replays of the stored faces and vectors through the same functions
(no write, no job); the video merges were checked on the frames, one by one.

Reproduce the `commons_faces` row and the impostor tail (no stack, no GPU):

```bash
.venv/bin/python -I scripts/research/face_grouping/centroid_pass.py <data root>/commons_faces/commons_faces.npz out.json
```

## Reproduce

Setup: the venv of `scripts/research/face_grouping/requirements_candidate.txt` (`V`), the `eval_faces` set with its cached `<set>.npz`
vectors (`E`), the three weights files in one folder each under `W` (sha256 of `glintr100.onnx` is
`a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60`, of the SFace file
`0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`), and an output folder `R`. Run from the repository root with
`$V/bin/python -I`, each command under `oplock.sh shared <wait> nice -n 19 timeout <N>`. No GPU is needed for scoring or for the
candidate vectors (ONNX Runtime on the CPU); only the two stack steps use the product stack's GPU.

```bash
# 1. Today's model: held-out scores from the cached vectors
$V/bin/python -I scripts/research/face_grouping/run_eval.py $E $R/heldout_baseline --heldout
# 2. Candidates: vectors from the stored detections, then the same protocol
for m in "auraface arcface $W/auraface/glintr100.onnx" "sface sface $W/sface/face_recognition_sface_2021dec.onnx"; do
  set -- $m
  $V/bin/python -I scripts/research/face_grouping/candidate_model.py $E $R/vectors_$1 --model $2 --weights $3 \
      --aligner $W/sface/face_recognition_sface_2021dec.onnx --threads 24
  $V/bin/python -I scripts/research/face_grouping/run_eval.py $R/vectors_$1 $R/heldout_$1 --heldout
  $V/bin/python -I scripts/research/face_grouping/heldout.py compare $R/heldout_baseline $R/heldout_$1
done
# 3. Several people (needs the stack): list the images, send them, count
$V/bin/python -I scripts/research/face_grouping/same_photo.py prepare <widerface dir> $R/sets/widerface --pattern 'WIDER_val/images/*/*.jpg'
$V/bin/python -I scripts/research/face_grouping/extract_embeddings.py $R/sets/widerface $R/sets/widerface.npz --url <stack url>
$V/bin/python -I scripts/research/face_grouping/same_photo.py count $R/sets/widerface.npz $R/same_photo_baseline.json
# candidates on the same detections: candidate_model.py $R/sets $R/vectors_<name>_wider --sets widerface ..., then same_photo.py count
# 4. The owner's library, counts only (needs the stack)
$V/bin/python -I scripts/research/face_grouping/same_photo.py prepare <library photo dir> $R/sets/library --pattern '*.jpg' --pattern '*.jpeg' --pattern '*.png'
$V/bin/python -I scripts/research/face_grouping/extract_embeddings.py $R/sets/library $R/sets/library.npz --url <stack url>
$V/bin/python -I scripts/research/face_grouping/heldout.py library $R/sets/library.npz $R/library_counts.json
```

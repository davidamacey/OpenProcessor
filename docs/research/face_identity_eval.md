# Face identity evaluation (run R1, chapter 3)

Status: REGISTERED 2026-11-19, nothing scored yet. Results, intervals and the decision are added after the full run.
Code base: branch `lane/c3-r1` from `16183937f`. Hardware and load average are filled in with the results.

Decision: pending until the full run is scored.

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

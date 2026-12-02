# Pet re-identification evaluation (run RQ3, chapter 10)

Status: registered 2026-11-29 on lane `lane/c10-rq3`, before any scoring. **Partial run (2026-11-29): only DogFaceNet (an
aligned-face set, numbers only) was scored. The two whole-animal sets, Dogs-World and Cat Individual Images, need the
owner's Kaggle login and are not on disk, so the dog bar and the cat bar are not decided.**

Decision: none. Every clause of the registered bar reads on held-out whole-animal identities (pairwise precision at least
0.95 at recall at least 0.70; at most 1 stranger per 100 crops of the pet) and waits on those sets: the dog clause on
Dogs-World, the cat clause on Cat Individual Images, and arm C's contamination judgement (below) on both. No lane L-PET
decision is taken; "If the bar is missed" does not apply yet. DogFaceNet numbers are secondary and never decide a bar.

## Question

On whole-animal crops like the ones the product's detector cuts from a photo (class `cat` or `dog`), does a model with
permissive weights group photos of the same individual animal well enough to offer "name this pet"?

## Registered before any scoring

**Method (fixed).** The face method of chapter 3, run R1 (`docs/research/face_identity_eval.md`), applied to animals: one
embedding per crop, cosine similarity, merge-only average-linkage grouping with one cut fitted on tune identities and scored on
held-out identities; pairwise precision and recall over all pairs. The grouping is `scripts/research/face_grouping/grouping.py`
(`linkage_tree` and `cut_tree`, scipy average linkage on cosine distance, the same partition as the product's merge without a
cannot-link; R1 has the test). Sources: [scikit-learn AgglomerativeClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html),
[WildlifeDatasets and MegaDescriptor](https://arxiv.org/abs/2311.09118) (WACV 2024), [PetFace](https://arxiv.org/abs/2407.13555)
(ECCV 2024) for the protocol of unseen identities. Prior art, cited only (AGPL, never copied):
[rtp4jc/immich-animals](https://github.com/rtp4jc/immich-animals).

**Crops.** The detector boxes for COCO class `cat` (15) or `dog` (16), confidence at least 0.25, the largest box of the
photo's species. The detector is ultralytics YOLO11s on the research venv (the product's detector family and confidence
default, `yolov11_small_trt_end2end` at the stack; the stack is not used, so the boxes can differ a little from the product's
TensorRT engine). Each box is cut at its integer pixel rectangle (`src/domain/image_geometry.crop_rect`) and letterboxed to
the model's input with pad 128, the rule of the product's crop encoder. A photo with no detected animal is dropped and counted.
The aligned-face set (DogFaceNet) is already a face crop: it is embedded whole, no detector.

**Arms.** Every arm is scored on the same identities (the split is made from the identity names before any detection, so a
dropped photo cannot change who is in the test half).

| Arm | Model | Weights licence | Pinned source | Input and normalisation (the page cited) |
|---|---|---|---|---|
| A, crop | PE-Core L14 336 crop space (`pe_core_l14_crop336`), the product's crop vectors | Apache-2.0 | `examples/embedding/catalog.tsv` | letterbox 336, pad 128, normalised in graph (mean 0.5, std 0.5) |
| A, frame | PE-Core L14 336 frame space and MobileCLIP2-S2 (`mobileclip2_s2@2`) frame space, each applied to the crop as to a whole photo | Apache-2.0 (PE); Apple research licence (MobileCLIP) | `examples/embedding/catalog.tsv` | PE: short edge to 336, centre square; MobileCLIP: short edge to 256, centre square, scale 1/255 |
| B | DINOv2-L frozen, CLS token (`pooler_output`) | Apache-2.0 | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large) at `47b73eef` | 224 square, ImageNet mean and std |
| C | pet-recognition-large (DINOv2-L, trained projection to 512, ONNX) | Apache-2.0 (card) | [open-noodle/pet-recognition-large](https://huggingface.co/open-noodle/pet-recognition-large) at `cff7cf15`, file `recognition/model.onnx` (1.22 GB) | 224 square, RGB, ImageNet mean and std, output unit norm (card I/O table) |
| D, reference | MegaDescriptor-L-384 (Swin-L) | CC BY-NC 4.0: numbers only | [BVRA/MegaDescriptor-L-384](https://huggingface.co/BVRA/MegaDescriptor-L-384) at `33b3c6f4` | 384 square, mean and std 0.5 (the card's usage example; its `config.json` says ImageNet statistics, the example is followed and the disagreement recorded) |

Two input rules are run for every arm B, C and D, registered now:

- `letterbox` (**the bar's row**): the crop letterboxed to the model's square, as the product would feed it.
- `card`: the crop resized the way the model's page does it (B: short edge 256 then centre square 224, bicubic; C: squash to
  224, bicubic; D: squash to 384, bilinear). Information only. If an arm meets the bar only on this row the note says so; a
  product lane could then choose that input rule, but the bar and the cut are not moved.

Not measured: MiewID (its site restricts use to the maker's hosted applications).

**Data (RQ0, `docs/research/public_sets_ch10.md`).**

| Set | Kind | Species | Present when this note was registered | Use |
|---|---|---|---|---|
| Dogs-World sample (Kaggle `lextoumbourou/dogs-world`, CC0) | whole animal | dog | no: 73.8 GB, needs the owner's Kaggle login | fit and numbers; arm C trained on it |
| Cat Individual Images (Kaggle `timost1234/cat-individuals`, CC BY 4.0) | whole animal | cat | no: 11.2 GB, needs the owner's Kaggle login | fit and numbers; arm C trained on it |
| DogFaceNet (Zenodo 12578449, 8,363 aligned faces of 1,393 dogs) | aligned face | dog | yes (pinned, `scripts/datasets/manifests/dogfacenet.json`) | numbers only, a secondary face number, never the dog bar |

A set that is not on disk is reported as missing in the dry run and in the results, never replaced by another set. The run
works on the sets present (today DogFaceNet only); the dog and cat bars below need the two Kaggle sets.

**Which identities are test identities.** Arm C's card says it evaluates on "individuals never seen in training" but does not
list them; its repository at `cff7cf15` holds four files (`README.md`, `metrics.json`, `recognition/model.onnx`, `.gitattributes`)
and none names an identity or a split. So the training split cannot be read, and two things follow, both registered:

1. For the two whole-animal sets arm C trained on, arm C's row is flagged **contaminated** and is not a valid test of arm C.
   The arms that did not train on the set (A, B, D) are judged on the same held-out identities.
2. A species bar for arm C is "cannot be decided" unless a whole-animal set none of the arms trained on exists (for example
   the cat and dog identities of [PetFace](https://arxiv.org/abs/2407.13555) if its terms allow research use; RQ0 did not
   register it). DogFaceNet is unseen by arm C (the card: evaluation only) but is a face set, so it never decides the dog bar.
   `score.py` finds a split file mechanically (`find_training_split`) so a later card revision is picked up.

**Split and seeds.** Identity names of one set are sorted, permuted with `numpy.random.default_rng(seed)`, and the first half
is the tune half, the second the held-out half (`scripts/research/face_grouping/heldout.fit_mask`). No identity is on both
sides. Seeds 0, 1, 2, 3, 4 (five splits); every split reported, pooled counts summed over seeds.

**Fitting the cut.** The cut is a cosine floor on a grid 0.05, 0.10, ..., 0.95 (step 0.05, applied to the average-linkage tree).
On the tune half it is the **highest floor whose pairwise recall is at least 0.70** (the highest floor is the one with the best
precision at that recall). That floor is then applied unchanged to the held-out half. If no floor reaches recall 0.70 on the tune
half the arm has no cut and misses the bar.

**Metrics.** Pairwise precision and recall over all pairs of held-out crops (pair counts; Wilson 95% interval on the pooled counts,
read as optimistic because pairs are not independent; the spread over the five seeds is printed beside it). Information: rank-1
and mean average precision of leave-one-out retrieval (every crop with another crop of its identity is a query; the gallery is
every other crop), with a bootstrap interval over queries (2,000 resamples). A contact sheet of the 20 worst merges (different
identities in one group, highest cosine first) is written for the eye only.

**Stranger test (the shape of a real library).** For each seed and each of 20 draws: 5 held-out pets with at least 4 crops, all
their crops, among up to 500 other held-out animals with 1 to 3 crops each (all the others if fewer than 500 exist, the count
printed). The pool is grouped at the cut fitted for that seed. A pet's group is the group that holds most of its crops. Strangers
that joined = crops of other animals in that group. **Rate = strangers joined per 100 crops of the pet, pooled over the 5 pets,
draws and seeds** (the stricter of two readings; strangers per 100 crops of the group are printed as information).

**Bar (registered before scoring; the same for every arm, separately for dogs and for cats).** On held-out whole-animal
identities, pairwise precision at least 0.95 at pairwise recall at least 0.70; in the stranger test at most 1 stranger per 100
crops of the pet.

**If the bar is missed.** No lane L-PET; cats and dogs stay browsable as things (chapter 5); the note names the best arm and
its gap. The bar is never moved.

**Stop and report if** no whole-animal test identities exist that no arm trained on, for either species (that species is then
"cannot be decided", with the arms that did not train on the set still judged and the contamination stated); the GPU run passes
40 minutes.

## Results

Run 2026-11-29 on the sets present: DogFaceNet only (8,363 aligned dog faces, 1,393 identities, all 224 by 224 pixels).
Dogs-World and Cat Individual Images are reported as missing, as registered, and no other set stands in for them. Raw
output: `artifacts_local/research/ch10_RQ3/` (`items.jsonl`, `crops.jsonl`, `vectors/`, `results/results.json`, the worst-merge
sheets). Every number below was recomputed with `score.py run` from the stored crops and vectors; the new
`results.json` has the same content as the stored one. No photo was dropped (`dropped.json` is empty): a face set
has no detector box and each image is embedded whole.

DogFaceNet is a face set, so by the registration it is "numbers only" and no row below is a test of the bar
(`bar_applies` is false for every row). It is a valid test of arm C (the card says DogFaceNet is evaluation only; arm C's
repository holds no split file, `arm_c_training_split_file` is empty), so the rows are read as measured numbers for
every arm.

### DogFaceNet held-out identities (five splits pooled; the registered cut fitted on the tune half)

Pairwise precision and recall pool pair counts over seeds 0 to 4 (Wilson 95 percent in brackets, optimistic because
pairs are not independent; the spread over seeds is the range of the five per-seed precisions). Strangers are per 100
crops of the pet, pooled over 3,212 pet crops. Rank-1 and mAP are the leave-one-out retrieval numbers (information).

| Arm and input rule | Cut (per seed) | Precision (Wilson) | Precision by seed | Recall (Wilson) | Strangers per 100 pet crops | Rank-1 | mAP |
|---|---|---|---|---|---|---|---|
| C pet-recognition-large, letterbox (the bar's row) | 0.45 all five | 0.712 (0.709 to 0.715) | 0.59 to 0.79 | 0.776 (0.773 to 0.779) | 9.3 | 0.968 | 0.894 |
| C pet-recognition-large, card | 0.45 all five | 0.712 (0.709 to 0.715) | 0.59 to 0.79 | 0.776 (0.773 to 0.779) | 9.3 | 0.968 | 0.894 |
| B DINOv2-L frozen, letterbox (the bar's row) | 0.60 to 0.65 | 0.437 (0.434 to 0.440) | 0.34 to 0.63 | 0.758 (0.755 to 0.761) | 32.8 | 0.944 | 0.822 |
| B DINOv2-L frozen, card | 0.60 to 0.65 | 0.446 (0.444 to 0.449) | 0.35 to 0.63 | 0.761 (0.758 to 0.764) | 32.7 | 0.943 | 0.821 |
| A PE-Core L14 336, crop space, letterbox | 0.75 to 0.80 | 0.009 (0.009 to 0.009) | 0.003 to 0.026 | 0.755 (0.752 to 0.758) | 2,560 | 0.844 | 0.613 |
| A PE-Core L14 336, frame space | 0.75 to 0.80 | 0.009 (0.009 to 0.009) | 0.003 to 0.026 | 0.755 (0.752 to 0.758) | 2,560 | 0.844 | 0.613 |
| A MobileCLIP2-S2, frame space | 0.80 all five | 0.030 (0.030 to 0.030) | 0.029 to 0.031 | 0.737 (0.733 to 0.740) | 775 | 0.819 | 0.582 |
| D MegaDescriptor-L-384 (numbers only, CC BY-NC), letterbox | 0.05 to 0.10 | 0.004 (0.004 to 0.004) | 0.002 to 0.008 | 0.785 (0.782 to 0.788) | 5,281 | 0.680 | 0.427 |
| D MegaDescriptor-L-384, card | 0.05 to 0.10 | 0.004 (0.004 to 0.004) | 0.002 to 0.008 | 0.785 (0.782 to 0.788) | 5,281 | 0.680 | 0.427 |

Every arm found a cut with recall at least 0.70 on every tune half (no seed without a cut). Strangers per 100 crops of
the group (information): C 9.4, B 27.0, PE 96.6, MobileCLIP 89.7, MegaDescriptor 98.3.

What it shows:

* Only arm C is near the shape of the bar on this set: precision 0.71 at recall 0.78 and 9.3 strangers per 100 pet crops,
  against the bar's 0.95, 0.70 and 1. Its precision varies by seed from 0.59 to 0.79. DINOv2-L frozen is far behind
  (0.44, 33 strangers). The PE, MobileCLIP and MegaDescriptor rows are at 0.004 to 0.03 precision: the cut that keeps
  recall 0.70 joins almost everything (90 to 98 of every 100 crops in a pet's group are strangers).
* This does not decide the dog bar: DogFaceNet is an aligned face set, not whole animals, and arm C's numbers there say
  nothing about whole-animal crops. They are not evidence that the bar is met or missed.
* Arm B's `card` and `letterbox` rows differ by about 0.01 in precision (0.446 against 0.437): not a decision
  either way, the bar's row is `letterbox`.

### Why the two input-rule pairs gave the same numbers

Arm A's crop space and frame space, and the `card` and `letterbox` rows of arms C and D, are bit-identical (vectors
compared, maximum difference 0.0), not merely close; arm B's two rules differ (maximum vector difference 0.12). This is
not a bug, it follows from the data: every DogFaceNet image is a square 224 by 224 face with no detector box (all 8,363
rows of `crops.jsonl` have `box` null, kind `face`), so

* PE crop space (letterbox to 336) and frame space (short edge to 336, centre square) both reduce to one bilinear
  resize of a square image: the same pixels.
* Arm C's letterbox to 224 of a 224 image is an identity (no padding, no resize), and its card rule (squash to 224,
  bicubic) is also an identity: the same pixels.
* Arm D's letterbox to 384 and its card rule (squash to 384, bilinear) are both one bilinear resize of a square image.
* Arm B's card rule is short edge to 256 then a centre 224 crop, which cuts the border of a square image, while
  letterbox is the identity: so B alone differs.

The two rules separate only on a non-square crop (the whole-animal detector boxes), so this set cannot say which rule is
better; the whole-animal sets will. No code path ignored a rule.

### What waits on the missing sets

| Registered clause | Needs | State |
|---|---|---|
| Dog bar: precision at least 0.95 at recall at least 0.70, at most 1 stranger per 100 crops, held-out whole-animal identities | Dogs-World sample (Kaggle, owner's login) | not run |
| Cat bar, the same | Cat Individual Images (Kaggle, owner's login) | not run |
| Arm C contaminated on the two whole-animal sets (it trained on them; the card lists no split) | the two sets and, to decide a species bar for arm C, a whole-animal set no arm trained on | not decidable yet; registered "stop and report" if none exists |
| Detector crops, the `card` against `letterbox` rule on non-square crops, the 20 worst merges of a whole-animal set | the two sets | not run |

Nothing here moves the bar. The best arm and its gap are named in the note once the whole-animal sets are scored.

## Reproduce

Scripts: `scripts/research/pet_reid/` (`crops.py`, `embed.py`, `score.py`; pins in `requirements.txt`). Tests:
`tests/research_scripts/test_pet_reid.py`. Raw output goes under `artifacts_local/research/ch10_RQ3/` (never deleted).

```bash
# 1. dry run, CPU, no weights: counts per set and the split per seed (a set not on disk is reported as missing)
.venv/bin/python -I scripts/research/pet_reid/crops.py plan --set dogfacenet=<dogfacenet dir> [--set cats=<dir>] [--set dogs_world=<dir>] --out <work>/items.jsonl
# 2. detector boxes (whole-animal sets only), one GPU, PET_DETECTOR = YOLO11s weights
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PET_DETECTOR=<yolo11s.pt> <venv>/bin/python -I scripts/research/pet_reid/crops.py detect --items <work>/items.jsonl --out <work>/crops.jsonl
# 3. vectors per arm and input rule, one GPU, under the shared host lock
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 FG_MOBILECLIP_CKPT=<ckpt> <venv>/bin/python -I scripts/research/pet_reid/embed.py --crops <work>/crops.jsonl --out <work>/vectors
# 4. scoring, CPU
.venv/bin/python -I scripts/research/pet_reid/score.py run --crops <work>/crops.jsonl --vectors <work>/vectors --out <work>/results
```

Arm C's repository file list is read from the Hub at the pinned revision by step 3 (`embed_meta.json`,
`arm_c_training_split_file`); a non-empty value means a split file appeared and the held-out identities must be re-chosen
from it before scoring.

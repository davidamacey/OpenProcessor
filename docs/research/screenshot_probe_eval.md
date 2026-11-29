# Screenshot probe: does a linear probe keep the screenshots out that the phrases miss? (run RQ10, chapter 10)

| Field | Value |
|---|---|
| Status | Registered 2026-11-29 before any score was read; code written, GPU run pending |
| Decision | none yet (written after the results below, against the bar in section 1.5) |
| Feeds | chapter 10 lane L-MF (the screenshot keep-out); run RQ8 reuses the script |
| Code | `scripts/research/utility_probe/` (`fit.py`, `replay.py`, exact pins in `requirements.txt`), tests in `tests/research_scripts/test_utility_probe.py` |
| Raw outputs | `artifacts_local/research/ch10_RQ10/` (private; never tracked; probe weights stay there) |

## 1. Registration

### 1.1 Question

Chapter 7's memories placed screenshots of video games, a social-media post and a desktop that score under
every utility phrase (recall of the shipped screenshot meaning: 109 of 144). Does a linear probe on the frozen
frame vectors keep such photos out at a high recall while keeping ordinary photos (TV studios, monitors in a
room, arcade machines, posters) in?

### 1.2 Method

A linear probe on frozen image vectors, the evaluation CLIP reports to beat zero-shot
([Radford and others, 2021](https://arxiv.org/abs/2103.00020), section 3.2), fitted with scikit-learn
[`LogisticRegressionCV`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegressionCV.html)
(L2, `C` from a fixed grid by stratified 5-fold cross-validation on the tune half, scored by log loss, balanced
class weights) and refitted as
[`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
at the chosen `C`. The vectors are unit length.

The cut is chosen on the tune half for recall 0.95, the constrained operating point of scikit-learn's guide
[Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html), by the repo's
own rule `scripts/bench/utility_rule.fit_recall_threshold` (a `precision_recall_curve` read-off). The probe's
tune scores are out-of-fold (`cross_val_predict`, 5 folds, same splitter) so the cut is not read off scores the
probe was fitted on. The cut is applied once to the held-out half.

Arms, per encoder (`pe_core_l14_336@1` and `mobileclip2_s2@2`, INTERFACE section 8):

| Arm | Score | Cut |
|---|---|---|
| `today` | best cosine to the shipped `screenshot` phrases (`examples/meanings/default.json`) | the shipped `keep_out` of that model key, where one is shipped |
| `phrases` | the same shipped phrases | fitted on the tune half for recall 0.95 (the same tool) |
| `phrases_plus` | the shipped phrases and the five phrases the leak note proposed ("a screenshot of a video game with a HUD", "a video game scene", "a screenshot of a social media post with likes and comments", "a phone screenshot with a status bar", "a computer desktop with application windows") | fitted as `phrases` |
| `probe` | the probe's decision value | fitted on the tune half for recall 0.95 |

The matched-cost comparison: the bar's third clause ("recall above the phrase arm at the same ordinary-photo
cost") is read as follows. Each phrase arm is also cut at the highest recall whose tune-half ordinary-photo
keep-out share does not exceed the probe's tune-half share at its own cut; the held-out recall of the arms is
compared by a paired bootstrap over the held-out screenshots (10,000 resamples, `scipy.stats.bootstrap`,
`paired=True`, percentile interval).

The phrase arm on MobileCLIP: RQ7's Part P cut when RQ7's note is written (`--phrase-cut` of `fit.py`), otherwise
this run fits the phrase cut on its tune half with the same tool (`scripts/bench/utility_rule.py`, the rule of
`scripts/bench/library_eval_utility.py`), and the results say which.

Phrase vectors come from the text tower that pairs with each image tower (PE: `core.vision_encoder` `pe.CLIP`
at the pinned checkpoint; MobileCLIP2-S2: `open_clip`), checked before scoring against the cosines the product serves
(the parity row of the results).

### 1.3 Data

| Role | Source | Notes |
|---|---|---|
| Positives | Open Images `Screenshot` (human-verified, 1,500 photos, pin `utility_kinds_openimages`; picture CC BY 2.0, labels CC BY 4.0; may train a shipped weight) | split by photo |
| Positives | the chapter 7 judged truth (`artifacts_local/research/utility/truth_mean_judged_2026-11-27.json`), photos whose class is `screenshot` | held-out half only (stack-window libraries) |
| Hard negatives | Open Images `Television`, `Computer monitor`, `Poster`, `Arcade game` photos that carry no `Screenshot` label and that a judge confirms are ordinary photos | only judged photos count; the coordinator starts two judges per photo |
| Negatives | 3,000 COCO photos (seeded sample of `coco_train2017_100k`, a set disjoint from the chapter 7 library photos) | split by photo |
| Negatives | the 5,000 COCO photos of the chapter 7 judged truth | held-out half only |
| Second positive test | RICO phone screens (1,000, pin `utility_kinds_rico`) | numbers only; never in training (D7); recall reported separately |

Cleaning rule (set before any score was read): the Open Images `Screenshot` label is noisy. On a judged sheet of 16
such photos only 2 were real screenshots; the rest were postcards, posters, magazine covers and camera photos. A pin
photo the two judges settle as `not_screenshot` (RQ10 `merge` writes `excluded.json`) is dropped from the rows:
neither a positive nor a negative; `fit.py rows --excluded excluded.json` reports the count. Unsettled photos stay
positives as before, and the chapter 7 judged truth is already human-judged and is not touched.

Split: by photo, seeded, 50/50 (`scripts/bench/eval_split.split_groups`, each stratum of source set and role
halved, the odd photo to held-out), seed 20261129. Rows that may not train a shipped weight (RICO) and rows that
are in the stack window's libraries (the chapter 7 judged truth photos) go to the held-out half only, and the
fit refuses a training half that holds one.

### 1.4 Metrics

Per encoder and arm, on the held-out half: recall on screenshots (Open Images and judged truth together) with
a Wilson 95% interval; the share of ordinary photos kept out (hard negatives and COCO) with a Wilson 95%
interval and its upper bound; recall per screenshot kind (game, social, desktop, chat, web, phone; kind labels
from the judges, `unlabelled` where none); the paired difference of recall against each phrase arm at the matched
cost; the probe's weight vector size (dimension, `C`). The replay (section 1.5) counts, per arm, the photos of
the stack window's two libraries the arm keeps out that today keeps in, and how many of those a judge calls
ordinary.

### 1.5 Bar (registered before scoring; never moved)

Per encoder, held-out: recall at least 0.95 on screenshots (Open Images and judged truth together); at most
1.0 percent of ordinary photos kept out (Wilson upper bound reported); recall above the phrase arm at the same
ordinary-photo cost. The replay must not raise the false keep-out on the stack window's libraries above
1.0 percent. Point estimates are held against the bar; intervals are reported beside them.

If the bar is missed: the note says whether the `phrases_plus` arm alone passes; if it does, L-MF ships the
phrases only; if neither does, nothing changes.

Stop and report if: the training half holds fewer than 300 positives that may train a shipped weight; the run
passes 20 GPU minutes.

## 2. Results

**Stopped by the registered stop rule (29 Nov 2026, before any vector was computed).** The judged training half holds
132 positives that may train a shipped weight, fewer than the 300 the card requires (section "Stop and report if").
No GPU step ran and no score was read.

How the count came about. Two judges (Haiku) answered every cell of 101 contact sheets of the Open Images
"Screenshot" photos and the chapter 7 truth screenshots (agreement 0.95, Cohen's kappa 0.88), and 100 of 286 sheets
of the hard negatives (agreement 0.99); a stronger reader (Sonnet) settled all 108 disagreements. Of the 1,616
"Screenshot" photos judged, 1,221 are not screenshots (postcards, posters, magazine covers, camera photos); the
cleaning rule of section 1.3 drops them. The rows after cleaning: tune half 2,421 rows with 132 trainable positives;
held-out half 8,598 rows with 1,262 positives (RICO 1,000 numbers only, chapter 7 truth 130, Open Images 132).
Hard negatives judged ordinary: 1,584; judged screenshot: 11.

Outcome: the shipped screenshot phrases and cuts stay as they are. The run can resume only with a permissively
licensed public screenshot set that adds at least 168 trainable positives to the tune half. Raw judge files, the
settlements and the merged truth are in `artifacts_local/research/ch10_judges/rq10/` (merged/, settled.json); the
rows file is `artifacts_local/research/ch10_RQ10/rows.json`.

Reproduce the count (CPU):

```
export UTILITY_PROBE_DATA=<data root> UTILITY_PROBE_TRUTH=<truth root>
python scripts/research/utility_probe/judge_utility.py merge --run rq10 --key <J>/rq10/key.json \
  --judge-a <J>/rq10/judge_a --judge-b <J>/rq10/judge_b --settled <J>/rq10/settled.json --out <J>/rq10/merged
python -I scripts/research/utility_probe/fit.py rows --kind screenshot --out rows.json \
  --verdicts <J>/rq10/merged/verdicts.json --kinds <J>/rq10/merged/kinds.json --excluded <J>/rq10/merged/excluded.json
python -I scripts/research/utility_probe/fit.py dry-run --rows rows.json --kind screenshot
```

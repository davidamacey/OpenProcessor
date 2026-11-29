# Whiteboard and slide probes: does a linear probe tell a photo of a board or slide from a photo with one in it? (run RQ8, chapter 10)

| Field | Value |
|---|---|
| Status | Registered 2026-11-29 before any score was read; code written, GPU run pending |
| Decision | none yet (written after the results below, against the bar in section 1.5) |
| Feeds | chapter 10 lane L-MF (the `whiteboard` and `slide` kinds) |
| Code | `scripts/research/utility_probe/kinds_whiteboard_slide.py` (the data of the two kinds) on the shared `scripts/research/utility_probe/fit.py` of run RQ10; tests in `tests/research_scripts/test_utility_probe_kinds.py` |
| Method note | [`screenshot_probe_eval.md`](screenshot_probe_eval.md) (run RQ10): the probe, the cut rule, the arms, the intervals are the same code, not a copy |
| Raw outputs | `artifacts_local/research/ch10_RQ8/` (private; never tracked; probe weights stay there) |

## 1. Registration

### 1.1 Question

Whiteboards are their own kind (owner, 26 November). Today the meanings `whiteboard` and `slide` are utility
meanings with a PE threshold only, and chapter 7 found 33 whiteboard placements in memories, most of them ordinary
photos whose Open Images label only means a board is somewhere in the room. Does a probe per kind tell a photo
**of** a whiteboard or a slide from a photo with one **in** it, on both encoders?

### 1.2 Method

One linear probe per kind (`whiteboard`, `slide`) on frozen image vectors, by the method and the script of run RQ10
([Radford and others, 2021](https://arxiv.org/abs/2103.00020), section 3.2;
[`LogisticRegressionCV`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegressionCV.html),
L2, `C` from a fixed grid by stratified 5-fold cross-validation on the tune half, log loss, balanced class weights;
refitted as `LogisticRegression` at the chosen `C`; unit-length vectors). The cut is chosen on the tune half for
recall 0.95 on the probe's out-of-fold scores by `scripts/bench/utility_rule.fit_recall_threshold`
([scikit-learn, tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html))
and applied once to the held-out half. Encoders: `pe_core_l14_336@1` and `mobileclip2_s2@2` (INTERFACE section 8).
Intervals: Wilson 95% for a rate, a paired bootstrap (10,000 resamples) for a difference, as RQ10.

Arms, per kind and encoder: `today` (best cosine to the shipped phrases of the meaning in
`examples/meanings/default.json`, at the shipped `keep_out` of that model key where one exists), `phrases` (the same
score, cut fitted on the tune half for recall 0.95 by the same tool), `probe`. The card names no extra phrases, so the
`phrases_plus` arm of the shared script equals `phrases` here and is not reported separately.

**The phrase arm on MobileCLIP.** MobileCLIP has no `keep_out` for either kind today (`whiteboard` has only a `photo`
cut, `slide` none), so "the phrases" are nothing to compare against there. The phrase arm on MobileCLIP uses RQ7's
Part P cut (`--phrase-cut` of `fit.py`) when RQ7's note is written when this run is scored; otherwise this run fits
the phrase cut on its tune half with the same tool (`scripts/bench/utility_rule.py`, the rule of
`scripts/bench/library_eval_utility.py`), and the results say which.

The bar's third clause (better recall than the phrases at the same cost) is read as in RQ10: the phrase arm is also cut
at the highest recall whose tune-half share of ordinary photos kept out does not exceed the probe's, and the held-out
recalls are compared by a paired bootstrap over the held-out positives.

### 1.3 Data

The question the chapter 7 note asked decides every label: "is this photo itself a whiteboard or a slide". Two judges
per photo (Haiku agents on contact sheets, the pattern of `scripts/research/judge_run.py`; the coordinator settles
disagreements) answer with one word, and only judged photos enter:

| Verdict | Meaning | Role |
|---|---|---|
| `whiteboard` | the photo is a photo of a whiteboard (the board fills the subject) | positive for `whiteboard` |
| `slide` | the photo is a photo of a presentation slide or a screen showing one | positive for `slide` |
| `contains` | a board, slide or screen is somewhere in the picture (a classroom, an office, a meeting room) but the photo is of something else | negative for both kinds (`contains a board`) |
| `neither` | no board or slide at all | negative for both kinds (judged ordinary) |

| Role | Source | Notes |
|---|---|---|
| Candidates to judge | Open Images `Whiteboard` (1,500) and `Presentation` (403) photos, pin `utility_kinds_openimages` (human-verified labels CC BY 4.0, pictures CC BY 2.0; may train a shipped weight) | a photo carrying both labels is judged once; unjudged photos and photos the judges could not settle are left out |
| Positives (numbers only) | LPM slide frames, `slide` only | RQ0 refused the set (slide images are not distributed), so the folder is empty unless the owner supplies frames; if present they are held out whole and never trained on (decision D7) |
| Negatives | the `contains` and `neither` photos above, plus 3,000 COCO photos | COCO: the seeded sample of `coco_train2017_100k` that run RQ10 draws (same seed, so the vector cache is shared) |

For each kind the other kind's positives are left out of its negatives (a slide is not a "ordinary photo" for the
whiteboard probe); the card lists none. Split: by photo, seeded, 50/50 (`scripts/bench/eval_split.split_groups`,
each stratum of set, role and label halved, the odd photo to held-out), seed 20261129, the same function as RQ10. A
photo that may not train a weight goes to the held-out half whole and the fit refuses a training half that holds one.
No stack-window replay is part of this run, so no photo is held out for that.

### 1.4 Metrics

Per kind and encoder, held-out: recall on positives with a Wilson 95% interval; the share of ordinary photos kept out
(the `contains` photos, the `neither` photos and COCO together) with a Wilson 95% interval; the same for the
`contains` photos alone (the point of the question); the paired recall difference against the phrases at matched
cost; the probe's weight vector size and `C`; LPM recall as numbers only, when frames exist.

### 1.5 Bar (registered before scoring; never moved)

Per kind and encoder, held-out: recall at least 0.95; at most 1.0 percent of ordinary photos (including the
"contains one" negatives) kept out; better recall than the phrases at the same cost. Point estimates are held against
the bar; intervals are reported beside them.

If the bar is missed: the kind keeps its phrases; the note says which kind and encoder missed.

Stop and report if: fewer than 100 judged positives per kind remain after the judges (the held-out half would be too
small); the run passes 20 GPU minutes.

### 1.6 Seeds and floors

Split seed 20261129 (the `fit.py` constant); COCO sample seed the same; the Open Images pin was drawn with seed 10 by
RQ0. The shared script refuses a training half with fewer than 300 trainable positives (the screenshot card's floor).
This card's own stop rule is 100 judged positives per kind, so the fit here runs with a floor of 50 trainable
positives in the tune half (half of 100); the 100 rule is checked when the rows are written.

## 2. Results

**Judged truth (29 Nov 2026).** Two judges (Haiku) answered every cell of the 118 contact sheets of the 1,882
candidates (agreement 0.88, Cohen's kappa 0.80); a stronger reader (Sonnet) settled the 93 disagreements that named
whiteboard or slide; the 134 "contains" against "neither" disagreements stay unsettled and are left out of the rows.
Settled verdicts: whiteboard 386, slide 36, contains 962, neither 364.

**Slide: stopped by the registered stop rule** (36 judged positives, fewer than 100); no GPU step runs for slide and
the shipped slide phrases stay as they are. **Whiteboard: proceeds** (386 judged positives, 193 per half); the
vectors step on GPU 0 or 2 under `oplock.sh shared`, then the fit (CPU), are pending the GPU window.

Raw judge files, settlements and merged verdicts: `artifacts_local/research/ch10_judges/rq8/`; rows:
`artifacts_local/research/ch10_RQ8/rows_{whiteboard,slide}.json` (`rows --kind slide` exits 3 with the STOP line).

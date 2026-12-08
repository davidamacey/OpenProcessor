# Whiteboard and slide probes: does a linear probe tell a photo of a board or slide from a photo with one in it? (run RQ8, chapter 10)

| Field | Value |
|---|---|
| Status | Registered 2026-11-29 before any score was read. Slide stopped by its stop rule (36 judged positives); whiteboard scored 2026-11-30 on both encoders after a fix to the probe's cut (Deviation, section 2.5) |
| Decision | The bar is missed. **Whiteboard keeps its phrases on both encoders** (the probe keeps 3.3 percent of ordinary photos out on PE and 3.0 percent on MobileCLIP against the 1.0 percent bar). **Slide keeps its phrases** (stopped, not measured) |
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

**Slide: stopped by the registered stop rule** (36 judged positives, fewer than 100); no GPU step ran for slide and
the shipped slide phrases stay as they are. No LPM slide frames exist (RQ0 refused the set), so there are no
numbers-only results either. **Whiteboard: scored** (386 judged positives, 193 per half).

Raw judge files, settlements and merged verdicts: `artifacts_local/research/ch10_judges/rq8/`; rows:
`artifacts_local/research/ch10_RQ8/rows_{whiteboard,slide}.json` (`rows --kind slide` exits 3 with the STOP line);
vectors, probe weights and `fit_whiteboard/report_whiteboard.json` in the same folder (private).

### 2.1 Whiteboard: what was scored

4,712 rows: 386 positives; negatives are 962 `contains`, 364 `neither` and 3,000 COCO photos. Halves of 2,356: tune
193 positives, held-out 193 positives and 2,163 negatives (481 `contains`, 182 `neither`, 1,500 COCO). Split seed
20261129. The fit ran on the CPU in 33 seconds (`nice -n 10`). The probe is fitted on
the tune half only and the cut chosen for recall 0.95 on its out-of-fold scores, as registered.

The probe's size and `C` (cross-validated on the tune half):

| Encoder | Weights | `C` | Cut (decision value) |
|---|---:|---:|---:|
| pe_core_l14_336@1 | 1,024 | 100 (the top of the grid) | -2.011 |
| mobileclip2_s2@2 | 512 | 31.6 | -0.765 |

The PE `C` sits at the grid's top edge: a larger `C` was not tried (the grid is registered).

### 2.2 Whiteboard: held-out results

Recall on the 193 held-out whiteboards, and the share kept out of the 2,163 held-out ordinary photos (all negatives,
including `contains`) and of the 481 `contains` photos alone. Wilson 95% intervals in brackets.

| Encoder | Arm | Cut | Recall | Ordinary kept out (bar at most 1.0%) | `contains` kept out |
|---|---|---:|---|---|---|
| PE | today (shipped keep-out) | 0.1374 | 0.995 (192/193) [0.971, 0.999] | 8.9% (192/2163) [7.7, 10.1] | 32.2% (155/481) [28.2, 36.5] |
| PE | phrases, cut fitted on tune | 0.1560 | 0.979 (189/193) [0.948, 0.992] | 5.7% (124/2163) [4.8, 6.8] | 21.6% (104/481) [18.2, 25.5] |
| PE | **probe** | -2.011 | 0.969 (187/193) [0.934, 0.986] | **3.3%** (71/2163) [2.6, 4.1] | 8.3% (40/481) [6.2, 11.1] |
| MobileCLIP | today | none shipped | not run | not run | not run |
| MobileCLIP | phrases, cut fitted on tune | 0.2405 | 0.990 (191/193) [0.963, 0.997] | 6.7% (144/2163) [5.7, 7.8] | 27.9% (134/481) [24.0, 32.0] |
| MobileCLIP | **probe** | -0.765 | 0.974 (188/193) [0.941, 0.989] | **3.0%** (65/2163) [2.4, 3.8] | 9.8% (47/481) [7.4, 12.8] |

The phrase arm on MobileCLIP uses a cut fitted here on the tune half: RQ7's Part P cut does not exist yet. The extra
phrase arm of the shared script equals `phrases` (the card names none), so it is not shown.

### 2.3 Whiteboard: the probe against the phrases at the same cost

The phrases are cut at the highest recall whose tune-half keep-out does not exceed the probe's; the held-out
recalls are then compared by a paired bootstrap over the 193 positives (10,000 resamples).

| Encoder | Phrases at matched cost: cut | Phrases recall | Probe recall | Difference (probe minus phrases) | Interval |
|---|---:|---|---|---:|---|
| PE | 0.1718 | 0.938 (181/193) | 0.969 (187/193) | +0.031 | [-0.0001, +0.067] |
| MobileCLIP | 0.2758 | 0.922 (178/193) | 0.974 (188/193) | +0.052 | [+0.010, +0.093] |

At matched cost the phrases keep out 3.5% (PE) and 3.3% (MobileCLIP) of ordinary photos and 13.5% and 14.1% of the
`contains` photos, against the probe's 8.3% and 9.8% of `contains` photos.

### 2.4 Decision

Against section 1.5, per kind and encoder:

| Kind | Encoder | Recall at least 0.95 | At most 1.0% ordinary kept out | Better recall than the phrases at the same cost | Result |
|---|---|---|---|---|---|
| whiteboard | pe_core_l14_336@1 | yes (0.969) | **no (3.3%)** | yes on the point estimate (+0.031; the interval reaches zero) | missed: keeps its phrases |
| whiteboard | mobileclip2_s2@2 | yes (0.974) | **no (3.0%)** | yes (+0.052, interval above zero) | missed: keeps its phrases |
| slide | both | not measured | not measured | not measured | stopped (36 positives): keeps its phrases |

What the numbers say, without moving the bar: on both encoders the probe cuts the ordinary-photo keep-out roughly in
half against the phrases cut for recall 0.95 on the tune half (5.7 to 3.3 on PE, 6.7 to 3.0 on MobileCLIP) and cuts the `contains`
share by about a factor of two to three, but it stays three times above the 1.0 percent bar. The recall of any arm at 1.0 percent keep-out was not
measured; this run does not show whether recall 0.95 and keep-out 1.0 percent can both be
met by any arm on this data.

### 2.5 Deviation (30 Nov 2026): the first PE probe cut was null, a code defect

The first fit left the PE probe arm without a cut, so it had no numbers. Cause: `fit.py` took the cut from
`utility_rule.fit_recall_threshold`, which returns `None` for a cut at or under its cosine floor (`UNSERVED`, -2.0).
The probe's out-of-fold scores are decision values, not cosines, and the PE 95 percent recall cut is -2.011, just
under that floor. The data was not the cause. Fix: `fit_recall_threshold` takes a keyword `floor` (default unchanged
for cosines; `None` for decision values), which the probe path passes, with a test where the cut lies under -2.0. The
MobileCLIP arm and every phrase arm were unchanged by the fix. The first PE probe cut and any numbers from that run
are void and are not reported. The same fit was also given the `contains`-only keep-out that section 1.4 registers
(it was missing from the first report), with a test.

**Run RQ10.** It was stopped by its stop rule before any vector was computed, so no RQ10 number depended on the null
cut.

### 2.6 Reproduce

The rows come from the settled judge verdicts (`kinds_whiteboard_slide.py rows`, written when the judges finished);
the vectors are computed by the shared `fit.py vectors` and `phrases` commands on the GPU. The fit (CPU):

```bash
python -I scripts/research/utility_probe/kinds_whiteboard_slide.py fit --kind whiteboard \
  --rows $R/rows_whiteboard.json --vectors-dir $R/vectors_whiteboard --out-dir $R/fit_whiteboard
```

`R` is `artifacts_local/research/ch10_RQ8`. The driver adds `--min-positives 50` itself. Exact pins are in
`scripts/research/utility_probe/requirements.txt`. Tests: `tests/research_scripts/test_utility_probe.py`,
`tests/research_scripts/test_utility_probe_kinds.py`, `tests/scripts/test_utility_rule.py`.

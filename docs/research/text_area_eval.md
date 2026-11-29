# Text area: does the area of read text, beside the meanings, keep more utility photos out? (run RQ9, chapter 10)

| Field | Value |
|---|---|
| Status | Registered 2026-11-29 before any score was read; code written, stack window pending |
| Feeds | chapter 10 lane L-MF (the keep-out of created outputs) |
| Code | `scripts/research/text_area/` (`score.py`, exact pins in `requirements.txt`), tests in `tests/research_scripts/test_text_area.py` |
| Raw outputs | `artifacts_local/research/ch10_RQ9/` (private; never tracked) |

## 1. Registration

### 1.1 Question

The owner asked (26 November) that utility detection use the text read in a photo beside its meaning and its
metadata. The product sums the area of a photo's whole-photo text lines today, but only as a guard that narrows a
meaning (`text_area_min`, `_GUARD_TEXT` in `src/db/repos/meaning_reads.py`; `data_guards` in
`src/schemas/curation/meaning_set.py`). Used the other way, as one more reason to keep a photo out of created
outputs, does it raise utility recall without keeping ordinary photos out?

### 1.2 Method (fixed)

A rule, no model. A photo is kept out, beyond what the library keeps out today, when its text area is at least
`a` and its best utility phrase score is at least `s_low` (a looser cut than the product's `keep_out`). The text
area is the product's own sum over the photo's whole-photo lines (`item_key` null), read through
`guard_facts` (`src/db/repos/meaning_reads.py`) as the application role. A photo with no such line has area 0 and
is never kept out by the rule. The phrase score is the best cosine of the utility phrases against the stored frame
vector (`scripts/research/utility_probe/fit.py: phrase_scores`).

Arms, each added to today's keep-out: text area alone (`a` only); text area with the looser phrase cut
(`a` and `s_low`); today alone. On MobileCLIP, today keeps nothing out by its picture; the phrase cut there is
RQ7's Part P cut when given (`--phrase-cut`), otherwise fitted here on the tune half. The score output says
which was used.

`a` and `s_low` are fitted on the tune half for the highest recall whose extra ordinary keep-outs stay within
0.5 percent of the ordinary photos kept in today, and applied unchanged to the held-out half. Prior art: text
density as a feature of document-image classification (RVL-CDIP baselines, [arXiv 1502.07058](https://arxiv.org/abs/1502.07058));
the owner's multi-signal ruling. Intervals: Wilson 95 percent (`scripts/bench/_eval_stats.wilson`). Documentation
read: [psycopg 3 / SQLAlchemy asyncio session use](https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html)
(the read reuses RQ10's `replay.py` connection and project binding).

### 1.3 Data

The stack window's two libraries (one per encoder: `pe_core_l14_336@1`, `mobileclip2_s2@2`), the judged utility
truth (`truth_mean_judged_2026-11-27.json`: 5,000 COCO photos and 419 utility photos of four kinds), and the
text lines of `text_lines` (whole-photo rows). Split: `scripts/bench/utility_rule.split_photos` (seeded, each
stratum halved by photo, odd photo to held-out). A photo with a utility class in the truth is utility; every
other photo is ordinary, so signs, menus and book covers the judges call ordinary count as ordinary.

### 1.4 Bar (registered before scoring)

Per encoder, held-out: utility recall up by at least 0.05 over today's keep-out, at no more than 0.5 percent
extra ordinary photos kept out (Wilson upper bound reported).

### 1.5 If the bar is missed

Nothing changes; this note gives the recall and cost curve.

### 1.6 Reproduce the phrase input

RQ9's `--phrases` file holds the phrase vectors of all four utility meanings as `shipped`, one file per encoder
(GPU, under the shared lock, GPU 0 or 2):

```bash
python -I scripts/research/utility_probe/fit.py phrases --meanings document,screenshot,whiteboard,receipt \
  --out-dir $R/phrases --device cuda:0    # writes $R/phrases/phrases_union_<model key>.npz
```

## 2. Results

Pending stack window.

# Event and photo meaning thresholds on both encoders (run RQ7, chapter 10)

| Field | Value |
|---|---|
| Status | Registered 2026-11-29 before any score was read; code written, GPU run and stack window pending |
| Decision | none yet (written after the results below, against the bar in section 1.5) |
| Feeds | chapter 10 lane L-MF (the threshold rows of `examples/meanings/default.json`) |
| Code | `scripts/research/event_meanings/` (`vectors.py`, `score_groups.py`, `judge_sheets.py`, exact pins in `requirements.txt`), tests in `tests/research_scripts/test_event_meanings.py` |
| Raw outputs | `artifacts_local/research/ch10_RQ7/` (private; never tracked) |

## 1. Registration

### 1.1 Question

Which meanings have no measured threshold today, and what threshold, applied the way the product applies it, does
each reach on each encoder (`pe_core_l14_336@1` and `mobileclip2_s2@2`, INTERFACE section 8)?

A meaning with no entry for a model is not off: `limits_for` (`src/services/library/meanings/document.py`) falls
back to the encoder's phrase floor (`src/domain/search_floor.py`: 0.1795 for PE, 0.2447 for MobileCLIP) for both
the photo and the group number (`resolve_limits`, `src/domain/meanings.py`). That is the baseline of every row and
the behaviour that stays for every meaning this run cannot measure.

### 1.2 Method

The repo's rule, `scripts/bench/utility_rule.py` and `scripts/research/title_model/score.py:pick_threshold`: the
lowest cosine whose hits reach precision 0.90 on a seeded tune half, reported on the held-out half with a Wilson 95%
interval (`scripts/bench/_eval_stats.wilson`). Two parts, two kinds of truth.

**Part P, photo meanings (stack window).** The existing tools, run unchanged against the stack window's two
libraries (one per encoder): `scripts/bench/library_eval_meaning_threshold.py score` on COCO caption truth
(`scripts/bench/meaning_truth.py`) for themes and settings, and `scripts/bench/library_eval_utility.py score` on
the judged utility truth of chapter 7 (`truth_mean_judged_2026-11-27.json`) for the utility photo numbers and the
`keep_out` cut (fitted for recall 0.98 on the tune half, the tool's rule). Meanings and encoders (the card's list):

| Group | Meanings | Encoders |
|---|---|---|
| utility, photo and `keep_out` | screenshot, receipt, document, whiteboard, slide | MobileCLIP |
| themes | sunset, forest, water | MobileCLIP |
| theme and settings | food, city, nature, indoor | both |

The card says none of these has an entry for that model. `examples/meanings/default.json` on this branch already
holds MobileCLIP entries for screenshot (0.25, keep_out 0.178), receipt (0.2447, 0.229), document (0.29, 0.167) and
whiteboard (0.33, no keep_out); slide has none on MobileCLIP. The run measures the card's list as written; where an
entry exists the result is a re-measurement and L-MF decides whether to replace it. Floor baseline: each
`score` call passes `--at <meaning>=<phrase floor>`, which measures the same held-out photos at the floor.
`library_eval_utility.py score` takes the same `--at <meaning>=<floor>` option; each meaning's `at` block holds the
tuning, held-out and all-photo measure at that floor.

**Part E, event meanings (new scorer).** The 12 event meanings with no entry on either encoder: beach_day,
winter_sport, dinner, graduation, christmas, fireworks, festival, picnic, swimming, party, sports_match,
sightseeing. They are group meanings (`mode: group`, `min_share` 0.5 in the shipped file). The scorer
`scripts/research/event_meanings/score_groups.py` calls the product's `group_matches`
(`src/domain/meanings.py`) with `matches` and `score_photos` for the photos that "match alone"; it does not copy the
rule. The unit is the **event**: precision and recall are counted per event, never per photo. The sweep fits one
number `t` used for both the photo and the group number (the shipped entries have `photo == group`); an event
matches at `t` when `t` is at most the event's ceiling (the smaller of its mean-vector cosine and the cosine of its
`ceil(min_share * n)`-th best photo that beats its contrast), which a test proves equal to `group_matches`. Events
are RQ0's Commons groups (one uploader, one day, 6 to 12 photos); the product's own event builder is not run, and
the product skips events under 5 photos (`MIN_PHOTOS`), which no group here is.

- Truth: the Commons category names the kind; two Haiku judges look at a contact sheet of each group and answer "is
  this an event of kind K?" and which kind of the 18 names it best; the coordinator settles disagreements. A group
  both judges reject is a negative for K and is listed as a candidate for the kind they name (never used as a
  positive here). For meaning K the positives are K-confirmed groups, the negatives are K-rejected groups and the
  confirmed groups of every other kind; a group still unsettled, or rejected for another kind, is left out of K's
  pool. A group of one kind that is also an event of another kind (a graduation party) counts against the other
  meaning: the truth names one kind per group, a stated limit.
- Split: by uploader (all of an uploader's groups, on every day and kind, fall in one half), seeded, 50/50 by
  group count: the seeded hash order of `scripts/bench/eval_split.py`, uploaders taken largest first and each sent
  to the half that is behind on its kinds, seed 20261129. `eval_split.split_groups` halves a list of units by
  count; an uploader holds 1 to 10 groups, and halving uploaders that way left a kind with 8 tune and 22 held
  groups on the real pin, so the balanced order replaces it (changed before any score was read; the dry run on the
  pin gives 438 tune and 436 held groups, every kind within one group of half and half).
- Vectors: image vectors with the product's two encoders in the research venv (`scripts/research/near_dup/encode.py`
  through `scripts/research/utility_probe/fit.py:extract_vectors`), phrase vectors with their text towers
  (`fit.py:encode_phrases`). Checked first against the stack window's stored vectors on 50 shared COCO photos
  (cosine at least 0.999 each), else the run stops (`vectors.py check`).
- PEC (numbers only): after the threshold is fitted on Commons, its precision per event is also reported on PEC
  albums of the mapped classes (christmas to Christmas, graduation to Graduation, winter_sport to Skiing, party to
  Birthday and Children's Birthday), and today's values of concert, birthday, wedding and hiking as a check (the
  card says six measured meanings and names four; the four are what is scored). PEC never fits a value. **The
  PEC licence request is still with the owner**: the step is written to run when the data exists and prints
  "pending" without it; its numbers are not part of the bar.
- Baseline: every meaning of both parts is also scored at its phrase floor on the same held-out data.

### 1.3 Data

| Set | Use | Counts (from the pin `scripts/datasets/manifests/commons_events.json`) |
|---|---|---|
| Commons event groups (RQ0 rows 10 and 12) | Part E truth and fit | 874 groups, 8,478 files, 472 uploaders, 18 kinds |
| COCO val2017 captions | Part P themes and settings | the stack window's meanings-bench library |
| Judged utility truth of chapter 7 | Part P utility rows | the stack window's memories library |
| PEC albums | Part E numbers only | none yet (licence request with the owner) |
| COCO val2017 sample | the vector check | 50 shared photos |

Groups per kind in the pin: beach_day 60, birthday 30, camping 21, christmas 60, concert 42, dinner 60, festival 60,
fireworks 60, graduation 60, hiking 55, parade 60, party 60, picnic 27, sightseeing 35, sports_match 36, swimming 58,
wedding 60, winter_sport 30. A kind with fewer than 40 groups (20 per half) is **parked**: picnic, sightseeing,
sports_match and winter_sport. Eight of the 12 event kinds have at least 40 groups, so the card's stop rule (fewer
than 6) does not apply.

### 1.4 Metrics

Part E, per meaning and encoder, tune and held-out halves and the floor baseline: events matched, true and false
matches, precision per event and recall per event, each with a Wilson 95% interval. Part P: the tool's
`heldout_at_tuning_threshold` block (threshold fitted on the tune half, scored once on the held-out half).

### 1.5 Bar (registered before scoring; never moved)

Per meaning and encoder:

- photo meanings: a threshold is adopted when its held-out precision is at least 0.90 (Wilson lower bound
  reported) on at least 20 held-out positive photos; utility `keep_out` cuts follow the tool's recall rule (fitted
  on the tune half for recall 0.98; the held-out recall and the share of negatives kept out are reported);
- event meanings: a group threshold is adopted when its held-out precision per event is at least 0.90 (Wilson lower
  bound reported) on at least 20 held-out positive events (confirmed events of that kind in the held-out half).
  Point estimates are held against the bar; the Wilson bounds are reported beside them.

If the bar is missed: the meaning keeps today's behaviour, the phrase floor (D8), and L-MF writes nothing for it.
The note gives, per missed meaning and encoder, the floor's held-out precision. A meaning whose floor precision is
under 0.50 is listed for the coordinator (switching it off would need a new optional field of `MeaningThreshold`, a
wire change recorded in INTERFACE section 16 before L-MF starts; this run only reports it). A parked kind is
written as "not measurable on public data", floor kept, listed for a later chapter.

Stop and report if: the research venv's vectors differ from the stack's (the check above); fewer than 6 event kinds
have 40 groups; the run passes 40 GPU minutes.

## 2. Results

**Judged truth (29 Nov 2026).** The 478 groups of the eight measurable kinds were sheeted (parked kinds were not
judged). Two judges (Haiku) answered each group (agreement 380 of 478, 79.5 percent); a stronger reader (Sonnet)
settled 127 of the 173 open groups and left 46 open. Confirmed / rejected / open per kind:

| Kind | Confirmed | Rejected | Open |
|---|---:|---:|---:|
| beach_day | 16 | 43 | 1 |
| christmas | 48 | 4 | 8 |
| dinner | 29 | 28 | 3 |
| festival | 42 | 5 | 13 |
| fireworks | 55 | 3 | 2 |
| graduation | 40 | 15 | 5 |
| party | 23 | 28 | 9 |
| swimming | 30 | 23 | 5 |

The Commons category names are loose (beach_day: 43 of 60 groups rejected), so only confirmed groups are positives.
Truth file: `artifacts_local/research/ch10_RQ7/event_truth.json` (with `key.json`, `judge_a/`, `judge_b/`,
`settled.json`). Pending the GPU window: the vectors step on GPU 0 or 2 under `oplock.sh shared`, then the sweep;
the stack window runs the Part P commands and the vector check.

## 3. Reproduce

Setup: a venv outside the repo (`python3.12 -m venv`, pins in `scripts/research/event_meanings/requirements.txt`),
called by its binaries; `EVENT_MEANINGS_DATA` is the folder of the fetched Commons event photos (the pin
`commons_events` of RQ0), `R` the raw-output folder. Scripts are run with `python -I`.

```bash
# CPU, no model: the groups file and the counts (recorded in section 2)
python -I scripts/research/event_meanings/vectors.py groups --out $R/groups.json
python -I scripts/research/event_meanings/score_groups.py dry-run --groups $R/groups.json

# GPU 0 or 2 only, under the shared lock, never GPU 1: about 20 minutes in all
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
oplock.sh shared 3600 nice -n 19 timeout 2400 python -I scripts/research/event_meanings/vectors.py \
  images --groups $R/groups.json --out-dir $R/vectors --device cuda:0
oplock.sh shared 600 nice -n 19 timeout 600 python -I scripts/research/event_meanings/vectors.py \
  phrases --out-dir $R/vectors --device cuda:0

# judges: sheets for the coordinator's two Haiku judges (the key stays with the coordinator), then the merge
python -I scripts/research/event_meanings/judge_sheets.py sheets --groups $R/groups.json --out $R/judge --key $R/key.json
python -I scripts/research/event_meanings/judge_sheets.py merge --groups $R/groups.json --key $R/key.json \
  --judge-a $R/judge_a.json --judge-b $R/judge_b.json [--settled $R/settled.json] --out $R/event_truth.json

# Part E, then the table of the note
python -I scripts/research/event_meanings/score_groups.py sweep --groups $R/groups.json --vectors-dir $R/vectors \
  --truth $R/event_truth.json --out $R/report.json [--pec-groups PEC.json --pec-vectors-dir $R/vectors_pec]
```

Stack window (the coordinator's stack under its own compose project name, one library per encoder; Part P and the
vector check). The vector check needs `stored_<model>.npz` (`ids` and `vectors`) for 50 COCO photos of each library
(`scripts/research/fetch_project_vectors.py --project <slug>` exports a project's vectors; an `--id-map` file maps
item ids to photo names):

```bash
python -I scripts/research/event_meanings/vectors.py check --stored-dir $R/stored --coco-dir <coco val2017 photos> \
  --id-map $R/id_map.json --out-dir $R/vectors_check --device cuda:0 --report $R/vector_check.json
python -I scripts/bench/library_eval_meaning_threshold.py score --api <api> --project <slug> --truth <truth.json> \
  --profile now=examples/meanings/default.json --model-key <model key> --meaning food --meaning city \
  --meaning nature --meaning indoor [--meaning sunset --meaning forest --meaning water on MobileCLIP] \
  --at <meaning>=<phrase floor of the model> --out $R/part_p_themes_<encoder>.json
python -I scripts/bench/library_eval_utility.py score --api <api> --project <slug> --truth <utility truth.json> \
  --profile now=examples/meanings/default.json --at <utility meaning>=<phrase floor of the model> \
  --out $R/part_p_utility_mobileclip.json
python -I scripts/research/event_meanings/score_groups.py table --report $R/report.json --part-p $R/part_p_*.json
```

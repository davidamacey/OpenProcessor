# Event and photo meaning thresholds on both encoders (run RQ7, chapter 10)

| Field | Value |
|---|---|
| Status | Registered 2026-11-29 before any score was read. Part E scored 2026-11-30; Part P and the vector check scored in the stack window; decided 2026-12-01 (see Decision) |
| Decision | Part E: **withdrawn by the vector check**. Fireworks was adopted on 30 Nov (cut 0.1740 on PE, 0.2045 on MobileCLIP), but the registered vector check failed on both encoders (section 2.6), so by the stop rule of section 1.5 no event cut ships: every event meaning keeps the phrase floor, and the commit that wrote the fireworks cut is reverted. Follow-up: refit the event cuts on the product-stored vectors (kept in `artifacts_local/research/ch10_RQ7/stored/`) before any event cut ships. Part P: **adopted for three rows, replacing the existing MobileCLIP entries**: receipt photo 0.2447 becomes 0.3144, document 0.29 becomes 0.2888 and whiteboard 0.33 becomes 0.2991 (each the lowest cosine reaching precision 0.90 on the tune half; held out 9 of 9, 23 of 23 and 19 of 21 on 29, 72 and 31 positives); keep-out numbers unchanged. The vector check does not gate them: it guards cuts fitted on research (PyTorch) vectors against product vectors that differ, and Part P was measured on the product's own stored vectors through the API. Not adopted: screenshot (precision 0.884 under 0.90), the union `keep_out` (3.7 percent of ordinary photos kept out against 1.0 percent), the themes (sunset 15 positives, forest no threshold, water on the sweep floor), and slide, food, city, nature and indoor (not measurable); they keep the phrase floor or today's entries (section 2.7) |
| Feeds | chapter 10 lane L-MF (the threshold rows of `examples/meanings/default.json`) |
| Code | `scripts/research/event_meanings/` (`vectors.py`, `score_groups.py`, `judge_sheets.py`, exact pins in `requirements.txt`), tests in `tests/research_scripts/test_event_meanings.py` |
| Raw outputs | `artifacts_local/research/ch10_RQ7/` (private; never tracked) |

**Accepted limit (owner, 14 Dec 2026):** MobileCLIP keeps fewer utility photos (screenshots, receipts, documents) out of memories than PE, 0.909 against the 0.95 bar; this is accepted as the model's limit.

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
`settled.json`).

**What ran (30 Nov 2026).** The vectors step (images and phrases, both encoders, research venv, on the GPU as
the Reproduce section registers) and `score_groups.py sweep` on the judged truth. Every one of the 874 groups had vectors on both
encoders (`groups_without_vectors` 0). The split is the registered one: 438 tune and 436 held-out groups. Host load
average at the time of writing: 27 (shared host). Raw output: `artifacts_local/research/ch10_RQ7/report.json`. The
table below is the output of `score_groups.py table --report report.json`, unedited.

**What did not run on 30 Nov.** Part P, the vector check and the PEC numbers; the first two ran in the stack window on
1 Dec (sections 2.5 to 2.7). The vector check is a stop rule of the registration (section 1.5) and it failed, so the
Part E numbers below hold only for the research venv's vectors, not for the product's. The GPU minutes of the vectors
step were not read back from the raw outputs, so the 40-minute stop rule is not confirmed (the vector files are dated
00:26 to 00:28).

### 2.1 Part E: what the sweep decided

Output of `score_groups.py table`:

| Meaning | pe_core_l14_336@1 | mobileclip2_s2@2 |
|---|---|---|
| beach_day | floor kept; floor held-out precision 0.35 (6/17, Wilson 0.17-0.59) [under 0.50] | floor kept; floor held-out precision 0.14 (1/7, Wilson 0.03-0.51) [under 0.50] |
| christmas | floor kept; floor held-out precision 0.91 (10/11, Wilson 0.62-0.98) | floor kept; floor held-out precision 1.00 (5/5, Wilson 0.57-1.00) |
| dinner | floor kept; floor held-out precision 0.28 (5/18, Wilson 0.12-0.51) [under 0.50] | floor kept; floor held-out precision 0.00 (0/2, Wilson 0.00-0.66) [under 0.50] |
| festival | floor kept; floor held-out precision 0.36 (9/25, Wilson 0.20-0.55) [under 0.50] | floor kept; floor held-out precision 0.89 (8/9, Wilson 0.57-0.98) |
| fireworks | 0.1740, held-out precision 1.00 (28/28, Wilson 0.88-1.00) | 0.2045, held-out precision 1.00 (28/28, Wilson 0.88-1.00) |
| graduation | floor kept; floor held-out precision 1.00 (11/11, Wilson 0.74-1.00) | floor kept; floor held-out precision 1.00 (9/9, Wilson 0.70-1.00) |
| party | floor kept; floor held-out precision 0.67 (4/6, Wilson 0.30-0.90) | floor kept; floor held-out precision 1.00 (3/3, Wilson 0.44-1.00) |
| picnic | parked (not measurable on public data); floor held-out no event matches | parked (not measurable on public data); floor held-out no event matches |
| sightseeing | parked (not measurable on public data); floor held-out precision 0.00 (0/5, Wilson 0.00-0.43) | parked (not measurable on public data); floor held-out no event matches |
| sports_match | parked (not measurable on public data); floor held-out precision 0.00 (0/1, Wilson 0.00-0.79) | parked (not measurable on public data); floor held-out precision 0.00 (0/2, Wilson 0.00-0.66) |
| swimming | floor kept; floor held-out precision 0.77 (17/22, Wilson 0.57-0.90) | floor kept; floor held-out precision 0.85 (17/20, Wilson 0.64-0.95) |
| winter_sport | parked (not measurable on public data); floor held-out no event matches | parked (not measurable on public data); floor held-out no event matches |

No meaning has an entry today on either encoder, so the baseline of every row is the phrase floor (0.1795 on PE,
0.2447 on MobileCLIP). The parked rows' "floor precision" is not a measurement: no group of a parked kind was judged,
so none can count as a true match.

### 2.2 Part E: the numbers behind the table

Held-out events, one cut per meaning fitted on the tune half (lowest cut reaching precision 0.90 there), applied once.
Precision and recall are per event; Wilson 95% beside each precision. "Floor" is the same held-out events at the
phrase floor. The bar needs precision at least 0.90 **and** at least 20 held-out positive events.

pe_core_l14_336@1

| Meaning | Held positives | Fitted cut | Held precision at the cut | Held recall at the cut | Floor held precision | Floor held recall | Result |
|---|---:|---:|---|---|---|---|---|
| beach_day | 8 | 0.2254 | 0.00 (0/1, 0.00-0.79) | 0.00 (0/8) | 0.35 (6/17, 0.17-0.59) | 0.75 (6/8) | floor kept |
| christmas | 24 | 0.1596 | 0.88 (15/17, 0.66-0.97) | 0.62 (15/24) | 0.91 (10/11, 0.62-0.98) | 0.42 (10/24) | floor kept |
| dinner | 8 | 0.2351 | no matches | 0.00 (0/8) | 0.28 (5/18, 0.12-0.51) | 0.62 (5/8) | floor kept |
| festival | 19 | 0.2207 | 1.00 (1/1, 0.21-1.00) | 0.05 (1/19) | 0.36 (9/25, 0.20-0.55) | 0.47 (9/19) | floor kept |
| fireworks | 28 | 0.1740 | 1.00 (28/28, 0.88-1.00) | 1.00 (28/28) | 1.00 (28/28, 0.88-1.00) | 1.00 (28/28) | adopted |
| graduation | 13 | 0.1512 | 0.68 (13/19, 0.46-0.85) | 1.00 (13/13) | 1.00 (11/11, 0.74-1.00) | 0.85 (11/13) | floor kept |
| party | 13 | 0.1775 | 0.67 (4/6, 0.30-0.90) | 0.31 (4/13) | 0.67 (4/6, 0.30-0.90) | 0.31 (4/13) | floor kept |
| swimming | 17 | 0.2221 | 0.83 (5/6, 0.44-0.97) | 0.29 (5/17) | 0.77 (17/22, 0.57-0.90) | 1.00 (17/17) | floor kept |

mobileclip2_s2@2

| Meaning | Held positives | Fitted cut | Held precision at the cut | Held recall at the cut | Floor held precision | Floor held recall | Result |
|---|---:|---:|---|---|---|---|---|
| beach_day | 8 | 0.2762 | 0.50 (1/2, 0.09-0.91) | 0.12 (1/8) | 0.14 (1/7, 0.03-0.51) | 0.12 (1/8) | floor kept |
| christmas | 24 | 0.1897 | 0.81 (13/16, 0.57-0.93) | 0.54 (13/24) | 1.00 (5/5, 0.57-1.00) | 0.21 (5/24) | floor kept |
| dinner | 8 | 0.2609 | no matches | 0.00 (0/8) | 0.00 (0/2, 0.00-0.66) | 0.00 (0/8) | floor kept |
| festival | 19 | 0.2554 | 1.00 (5/5, 0.57-1.00) | 0.26 (5/19) | 0.89 (8/9, 0.57-0.98) | 0.42 (8/19) | floor kept |
| fireworks | 28 | 0.2045 | 1.00 (28/28, 0.88-1.00) | 1.00 (28/28) | 1.00 (26/26, 0.87-1.00) | 0.93 (26/28) | adopted |
| graduation | 13 | 0.1746 | 0.48 (12/25, 0.30-0.67) | 0.92 (12/13) | 1.00 (9/9, 0.70-1.00) | 0.69 (9/13) | floor kept |
| party | 13 | 0.2288 | 1.00 (3/3, 0.44-1.00) | 0.23 (3/13) | 1.00 (3/3, 0.44-1.00) | 0.23 (3/13) | floor kept |
| swimming | 17 | 0.2488 | 0.85 (17/20, 0.64-0.95) | 1.00 (17/17) | 0.85 (17/20, 0.64-0.95) | 1.00 (17/17) | floor kept |

Held-out positives for the parked kinds: 0 (not judged; the pin has 27 to 36 groups of picnic, sightseeing and
sports_match and 30 of winter_sport, under the 40-group floor).

### 2.3 Findings

- **Only fireworks passes the bar**, on both encoders: held precision 1.00 at 28 events, Wilson lower bound 0.88.
  The gain over the floor is small. On PE the fitted cut (0.1740) is just under the floor (0.1795) and the held-out
  result is identical (28 of 28 both ways). On MobileCLIP the cut (0.2045) is under the floor (0.2447) and recovers
  2 more of the 28 events (recall 1.00 against 0.93) at the same precision.
- **Seven measurable meanings miss on both encoders.** Two reasons, and they differ:
  - Too few held-out positives (the bar wants 20): beach_day 8, dinner 8, graduation 13, party 13, swimming 17,
    festival 19. Their precision is read on a handful of matched events (see the denominators above), so a pass or fail
    on precision alone would be weak; the sample is the reason they cannot pass.
  - Precision under 0.90 with enough positives: christmas (24 positives) reaches 0.88 on PE (Wilson 0.66-0.97) and
    0.81 on MobileCLIP (0.57-0.93). It misses by 2 percentage points on PE; the interval holds 0.90.
- **A fitted cut that is worse than the floor on held-out data.** graduation: the cut fitted for tune precision 0.90
  lands under the floor and holds 13 of 19 events on PE (0.68) and 12 of 25 on MobileCLIP (0.48), while the floor
  holds 1.00 at lower recall. The tune half has 27 positives and the held-out half 13; the cut does not carry over.
- **Floor under 0.50 precision (listed for the coordinator, section 1.5):** beach_day on both encoders, dinner on both,
  festival on PE. These keep the floor under the registered rule; switching one off would need the optional field
  of `MeaningThreshold` the registration describes (a wire change). The MobileCLIP floor matches only 7 beach_day
  and 2 dinner events, so those two rows are the thinnest.
- The loose Commons names matter: beach_day is 16 confirmed groups of 60 and its floor matches 17 PE events, 11 of
  them not confirmed beach days. A larger pool of confirmed groups, not another threshold, is what these kinds need.

### 2.4 Decision (30 Nov; Part E fireworks withdrawn 1 Dec, see 2.6)

Against section 1.5, Part E:

| Meaning | PE | MobileCLIP |
|---|---|---|
| fireworks | passed the bar on the research vectors, then withdrawn by the vector check (2.6): floor kept | passed the bar on the research vectors, then withdrawn by the vector check (2.6): floor kept |
| beach_day, christmas, dinner, festival, graduation, party, swimming | missed: floor kept, L-MF writes nothing | missed: floor kept, L-MF writes nothing |
| picnic, sightseeing, sports_match, winter_sport | not measurable on public data: floor kept, listed for a later chapter | same |

### 2.5 What ran in the stack window (1 Dec 2026)

Raw outputs: `artifacts_local/research/ch10_RQ7/part_p/` (`part_p_themes_pe.json`, `part_p_themes_mobileclip.json`,
`part_p_utility_mobileclip.json`), `vector_check.json` and `vector_check_summary.json`. The PEC numbers did not run
(no album on disk, licence request with the owner; not part of the bar).

### 2.6 The vector check failed: Part E is withdrawn

The registered check: the product-stored vectors of 50 shared COCO photos against the PyTorch vectors the cuts were
fitted on, cosine at least 0.999 for each photo, else the run stops (section 1.5).

| Encoder | Minimum | Median | Photos below 0.999 | Result |
|---|---:|---:|---:|---|
| `pe_core_l14_336@1` | 0.9924 | 0.99930 | 19 of 50 | failed |
| `mobileclip2_s2@2` | 0.9984 | 0.99997 | 1 of 50 | failed (one photo below the bar) |

Nothing is below 0.99 on either encoder, but the registration has no tolerance: each photo must reach 0.999. The
fireworks cuts were fitted on the research vectors, so they do not carry to the product's vectors as registered.
Decision for Part E: **withdrawn by the vector check**. Every event meaning keeps the phrase floor.
Follow-up: refit the event cuts on the product-stored vectors (in `artifacts_local/research/ch10_RQ7/stored/`)
before any event cut ships.

### 2.7 Part P results and the adoption rule

The rules applied, quoted from the registration (section 1.5) and the lane card (step P of
`chapters/10_lanes/L-MF_meanings_followups.md`):

- Photo meanings: adopted when held-out precision is at least 0.90 on at least 20 held-out positive photos.
  Utility `keep_out` cuts follow the tool's recall rule (fitted on the tune half for recall 0.98; held-out recall and
  the share of negatives kept out reported). The L-MF card holds the union of the four cuts to at most 1.0 percent
  extra ordinary photos kept out (the `keep_out_union` row).
- Step P runs only if both hold: this note's Decision adopts at least one Part P row, **and the registered vector
  check passed** (the coordinator ruled on 1 Dec that the check does not gate Part P, whose numbers are on the
  product's own vectors; see below). A row marked "floor kept" gets nothing; an existing entry is replaced only where the note says
  "replace". Data rows only, no code.

Utility photo numbers on MobileCLIP, fitted on the tune half at precision 0.90 and read on the held-out half:

| Meaning | Fitted cut | Held-out precision at the cut | Held-out positives | Against the bar |
|---|---:|---|---:|---|
| screenshot | 0.2571 | 0.884 (38 of 43) | 64 | misses the 0.90 precision bar |
| receipt | 0.3144 | 1.000 (9 of 9) | 29 | meets it, on 9 hits |
| document | 0.2888 | 1.000 (23 of 23) | 72 | meets it |
| whiteboard | 0.2991 | 0.905 (19 of 21) | 31 | meets it, narrowly |
| slide | | | | not measurable: no judged slide class in the truth |

The phrase floor's held-out precision is 0.77 (screenshot), 0.64 (receipt), 0.68 (document) and 0.68 (whiteboard).
The union `keep_out` cut of 0.1971 holds held-out recall at 184 of 189 and keeps out 93 of 2,521 ordinary photos (3.7
percent), against the 1.0 percent bar of the card: **not adopted**.

Themes and settings on COCO caption truth: sunset on MobileCLIP has 15 held-out positives (under 20, not adoptable);
forest has no threshold reaching the precision bar; water on MobileCLIP reaches 0.1452 at precision 0.907 (98 of 108,
208 positives) but that is the sweep's floor value, not a fitted cut, so it is no gain over the floor; food, city,
nature and indoor are not measurable (`scripts/bench/meaning_truth.py` has no caption-truth definition for them).

Outcome per meaning:

| Meaning (MobileCLIP) | Outcome |
|---|---|
| screenshot photo | not adopted: precision 0.884 under 0.90; the existing 0.25 stays |
| receipt photo | adopted, replaces 0.2447 (the phrase floor) with 0.3144; held out 9 of 9 on 29 positives |
| document photo | adopted, replaces 0.29 with 0.2888; held out 23 of 23 on 72 positives |
| whiteboard photo | adopted, replaces 0.33 with 0.2991; held out 19 of 21 on 31 positives |
| union `keep_out` | not adopted: 3.7 percent against 1.0 percent; the keep-out numbers of the three meanings stay |
| slide, food, city, nature, indoor | not measurable: phrase floor kept |
| sunset, forest, water | not adopted: too few positives, no threshold, floor value |

Why the vector check does not gate Part P (coordinator ruling, 1 Dec 2026): the check exists so that a cut measured on
research vectors is not shipped onto product vectors that differ. The Part P numbers were measured on the product's
own stored vectors through the API (`library_eval_utility.py score`), so that risk does not apply. This replaces the
reading of step P's gate in the earlier draft of this section. Part E stays withdrawn: its cuts were fitted on research
vectors.

Decision for Part P: **receipt, document and whiteboard replace their existing MobileCLIP photo numbers** in
`examples/meanings/default.json` (data only); everything else keeps today's behaviour.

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

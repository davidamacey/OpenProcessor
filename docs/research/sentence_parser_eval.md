# Sentence parser evaluation (chapter 10, run RQ1)

Decision: arm A (rules plus dateparser beside them) meets the bar on the held-out set, 100 of 100 sentences fully right (Wilson 95 percent 0.963 to 1.0) and 0 sentences with a word in neither a chip nor the words; L-Q1 builds every kind of INTERFACE section 3 as the set brief states it, takes dateparser only through the confidence rule below (phrases our own rules do not cover; day, week, month or year span; no time of day), and the two cases below (5-word names, product tie order) are its to settle. Arm B (the catalogue default model on the product's rule path) is reference only and reads 2 of 100 fully right on the held-out set against arm A's 100 of 100, so a model adds nothing to the sentence parser and the question of widening lane L-Q2 to sentences is not raised.

Registered 2026-11-29, before anything was scored. Base commit: `ee4f5e7c9` (int/ch10). Hardware: CPU only, no GPU,
no database, no container.

## Question

Given the vocabulary of one library (its named people, places, cameras, albums, keywords, the detector classes and
the meanings), does a parser made of rules split a sentence people write to find photos into the right chips and
leftover words, without a model?

## Registered header

| Item | Value |
|---|---|
| Method, arm A | rules of `chapters/10_lanes/INTERFACE.md` section 3: longest run of 1 to 4 words first over the vocabulary; own rules for years, months, seasons and relative phrases; [`dateparser.search.search_dates`](https://dateparser.readthedocs.io/en/latest/usage.html) 1.5.1 (BSD-3-Clause) for phrases beyond them, with `languages=['en']`, `RELATIVE_BASE`, `PREFER_DATES_FROM='past'` |
| Method, arm B | reference only, **pending**: the `rule_system` path with the catalogue model, scored when RQ2's model server is up |
| Vocabulary | `sets/vocabulary.json` (seed 10): 158 people (150 public identities of the Commons people kit and 8 invented first names the card's examples need), 58 places (20 countries, 14 first-level regions, 24 towns, GeoNames-style keys), 39 cameras as (make, model) (36 read with exiftool from public Commons geotagged JPEGs, 3 added: two FUJIFILM, one Canon EOS R5), 10 albums, 20 keywords, the 80 COCO classes, 33 meanings of `examples/meanings/default.json`. Library day 2026-07-15, northern home |
| Sets | `sets/sentences_tune.jsonl` and `sets/sentences_heldout.jsonl`: 100 sentences each, written from a seeded plan (seeds 101 and 102; slots: 15 percent a word that names two things, 10 percent words in no vocabulary, 10 percent "or", "not" or "without", the rest a seeded mix of place, time, person, camera, thing, plain description) by one Haiku agent per set that had seen neither the parser nor the vocabulary. The outline's two examples are sentences 1 and 2 of the tune set. `sets/questions_tune.jsonl`, `sets/questions_heldout.jsonl`: 100 questions each for run RQ2 (seeds 103 and 104), no expected parse here (RQ2 writes it) |
| Expected parses | two independent Haiku readers each labelled all 200 sentences from `sets/brief.md` and the vocabulary; the coordinator-side settlement took reader 1 where they differed. Agreement: 99 of 100 identical on the tune set, 100 of 100 on the held-out set (1 of 200 disagreements; the stop limit is 15 of 200). The one difference (S008, "Wedding" as an album or a meaning) settled by the brief's kind order, album first. Both readers' files are kept under `artifacts_local/research/ch10_RQ1/readers/` |
| Split | rules are tuned on the tune set only; the held-out set is scored once with the frozen rules (and its failures listed with causes) |
| Metric | per-kind precision and recall (camera make and camera model apart; `rule` readings of "or" and "not"/"without" apart; `person_any`); fully-right rate with its Wilson 95 percent interval; sentences where a word is in neither a chip nor the words; sentences where a word the expected parse keeps as a word was lost |
| Bar | held-out: at least 0.90 of sentences fully right (every chip of the right kind and value, the leftover words the expected ones, word order aside); 0 sentences where a word is in neither a chip nor the words |
| If missed | lane L-Q1 ships the kinds whose held-out per-kind precision is at least 0.95 and leaves the others' words to the plain search; the note names them |
| Seed | 10 for the vocabulary; plan seeds 101 to 104 |
| Environment | a run-local venv outside the repository (`python3.12 -m venv`), Python 3.12, `dateparser==1.5.1` and its pins in `scripts/research/sentence_parser/requirements.txt` |

Deviations from the card, stated now: the cameras come from the public Commons geotagged JPEGs on disk (their
EXIF), because the geotagged pin carries no camera field; the three added cameras are marked `source: added` in
the vocabulary. The sentences are written by Haiku agents started by this run (the card says the coordinator starts
them).

## Results

Run at parser commit `6bfaaafc8` (rules frozen before the held-out set was scored once). CPU only; load average
15 to 25 on the shared host; no timing here depends on it.

### Held-out set (100 sentences, scored after the rules were frozen)

| Variant | Fully right | Wilson 95 percent | Sentences with a word in neither chip nor words | Sentences with a lost expected word |
|---|---|---|---|---|
| A: own rules + dateparser, kind order (the registered arm) | 100 of 100 | 0.963 to 1.0 | 0 | 0 |
| A without dateparser | 100 of 100 | 0.963 to 1.0 | 0 | 0 |
| A with dateparser, ties by more photos (the product rule of INTERFACE section 3) | 96 of 100 | 0.902 to 0.984 | 0 | 0 |

The bar (at least 0.90 fully right, 0 silent drops) is met by the registered arm. A rerun gave byte-identical
parses. The 4 sentences of the photos-order variant are the "word that names two things" cases the kit's
brief settles by kind order: H002 and H026 (the keyword "garden" against the album "Garden", the album has no
photo count), H005 and H065 (the person "Paris", 380 photos, against the town, 540 photos).

Per kind on the held-out set (precision and recall were 1.0 for every kind; counts are the expected chips):

| Kind | Held-out chips | Tune chips (100 sentences, also 1.0) |
|---|---|---|
| date | 41 | 50 |
| place | 37 | 31 |
| person | 33 | 33 |
| class | 18 | 18 |
| meaning | 17 | 16 |
| camera make | 16 | 12 |
| camera model | 9 | 7 |
| keyword | 12 | 17 |
| album | 6 | 9 |
| `person_any` (a "or" b) | 2 | 1 |
| `rule` any (other "or") | 2 | 7 |
| `rule` none ("not", "without") | 3 | 0 |

Failures on the held-out set: none, so there is no failure list. The tune set was 100 of 100 on the first
scoring (with and without dateparser), so no parser rule was changed because of a tune-set failure.

### What the sets do and do not prove (read before relying on 100)

* The set brief, the expected parses and the parser are written from one rule text. 100 of 100 shows the parser
  implements the brief and that two independent readers apply it the same way (199 of 200 identical); it does not
  show the brief matches what people expect. The sets were written from a seeded plan that puts vocabulary words
  into the sentence, so most sentences hold something to find.
* Counts for the rarer readings are small: 2 `person_any`, 2 `rule` any and 3 `rule` none chips on the held-out
  set (9 `rule` any and 3 `person_any` over both sets). A lower interval bound for 3 of 3 is 0.44; the
  per-kind 0.95 precision bar for those readings is met by the point estimate only.
* A first name that is a part of a longer public name ("Tina" for "Tina Fey") never matches; only the 8 invented
  first-name people and single-name people match by one word. A name of more than 4 words never matches (2 of the
  150 public names: "Princess Margaret, Countess of Snowdon" and "Victoria, Crown Princess of Sweden"); the two
  tune and held-out sentences that hold one (S026, H061) are labelled that way by both readers, so they pass.
  L-Q1 decides whether the 4-word cap stays (INTERFACE section 3 says 1 to 4 words) or a person name is also
  matched by its first and last word.
* An accent-free or misspelt name, a nickname, a plural place and "America" for "United States" are words, never
  chips.

### dateparser 1.5.1: what L-Q1 should take

Docs read: [usage](https://dateparser.readthedocs.io/en/latest/usage.html) (`search_dates`, the `languages`
argument, `DateDataParser`), [settings](https://dateparser.readthedocs.io/en/latest/settings.html)
(`RELATIVE_BASE`, `PREFER_DATES_FROM`). Measured with `score.py probe` (30 probe phrases, the tune sentences and
the tune questions; the held-out sentences' 37 hits were all accepted by the rule and agree with our own rules):

| Finding | Number or example |
|---|---|
| Own rules (years, months, seasons, relative phrases) cover every date phrase of both sentence sets | dateparser added no date that the own rules did not find, on the tune and held-out sets |
| Hits on the tune sentences and questions that the confidence rule refuses | 2 of 76 (`night in 2021`, refused for the word `night`, its year is taken by our own rule; and a bare `14`, not a date) |
| Phrases it returns beyond our own rules (examples) | `next tuesday`, `last friday`, `dec 25`, `in 2 weeks`, `last night`, `today`, `tomorrow` |
| It returns one day, not a span | `search_dates` returns a datetime; the span comes from `DateDataParser.get_date_data(phrase)['period']` (`day`, `week`, `month`, `year`): "two weeks ago" is the week 2026-06-29 to 2026-07-05, "march 2019" the month, "2 years ago" the year. The research code maps the period to a span |
| It returns the words around the date | `from 2021, the`, `5 june 2018 at the`: little words are trimmed before the span is taken |
| It reads a time of day as a date | `at 5pm` returns yesterday: refused |
| Single words it treats as dates | `now`, `may`, `sat`, `sun`, `noon`, `mar`, `this morning`, `on monday`: refused by the rule |
| It parses numbers as a date part | `new year 2020` gives `year 2020` (the 15th of July 2020, period year): own rules take the year first |
| Future phrases | `next tuesday` and `in 2 weeks` return dates after the library day although `PREFER_DATES_FROM='past'`; the research code keeps them; a library holds no later photos, so L-Q1 should refuse a span that starts after the library day (not measured here) |
| Cost | first call 468 ms (import and rule compilation), later calls 1.6 to 1.8 ms per sentence; own rules alone 0.3 ms: warm it once at startup and call it off the event loop, as INTERFACE section 3 says |

The confidence L-Q1 takes: accept a `search_dates` phrase only when it is at least 4 letters or digits, holds a
digit, a month name or one of `ago`, `yesterday`, `today`, `tomorrow`, `last`, `next`, and no time of day
(`am`, `pm`, `hh:mm`, `noon`, `midnight`, `morning`, `afternoon`, `evening`, `night`); trim little words from both
ends; take its span from the period; own-rule dates win on overlap; settings `languages=['en']` (from the words
file, never auto-detect), `RELATIVE_BASE` the library day at noon, `PREFER_DATES_FROM='past'`. Strings above are
vendor behaviour measured here, not a general claim.

### Arm B (the model)

Run 2026-11-29 in RQ2's model window, as the "Arm B of run RQ1" section of
[question_model_eval.md](question_model_eval.md) registers it: the `rule_system` path of
`src/services/library/memories/from_prompt.py` with the catalogue default (rank 100), the sentence as typed (no
placeholder, no person or place field), `response_format: json_object`, greedy, 100 requests per set, no request
failed. The reply is read as the product reads it (`validate_rule`, no grounding), a refused or empty reply shows no
chip, and the model's chips stand alone (not merged with the parser). Scored with
`score.py sentences` in RQ1's terms; recomputed here from the stored requests and replies (same content as the
stored `score_*_sentences_*.json`). Arm B is reference only: the registration gives it no bar. Raw outputs:
`artifacts_local/research/ch10_RQ2/` (`replies_*_sentences_*.jsonl`, `score_*_sentences_*.json`).

| Set | Arm | Fully right | Wilson 95 percent | Refused (invalid) | Empty | Accepted replies that grounding would refuse | Sentences with a silent drop |
|---|---|---|---|---|---|---|---|
| tune | A (rules + dateparser, kind order) | 100 of 100 | 0.963 to 1.0 | not applicable | not applicable | not applicable | 0 |
| tune | B (the model) | 5 of 100 | 0.022 to 0.112 | 0 | 0 | 36 | not defined for a model |
| held-out | A | 100 of 100 | 0.963 to 1.0 | not applicable | not applicable | not applicable | 0 |
| held-out | B | 2 of 100 | 0.006 to 0.070 | 2 | 0 | 30 | not defined for a model |

Per kind, arm B on the held-out set (expected chips, chips found, true positives, precision, recall; arm A is 1.0 and
1.0 for every kind, above):

| Kind | Expected | Found | True positives | Precision | Recall |
|---|---|---|---|---|---|
| date | 41 | 34 | 18 | 0.53 | 0.44 |
| class | 18 | 17 | 3 | 0.18 | 0.17 |
| keyword | 12 | 9 | 1 | 0.11 | 0.08 |
| `rule` any | 2 | 18 | 0 | 0.00 | 0.00 |
| `rule` none | 3 | 1 | 0 | 0.00 | 0.00 |
| `rule` all (no expected chip of this kind) | 0 | 3 | 0 | 0.00 | not defined |
| `text` (no expected chip of this kind) | 0 | 145 | 0 | 0.00 | not defined |
| person, place, album, camera make, camera model, meaning, `person_any` | 33, 37, 6, 16, 9, 17, 2 | 0 | 0 | not defined | 0.00 |

On the tune set the same pattern: date precision 0.49 and recall 0.44 (22 of 50), class 0.17 and 0.28 (5 of 18),
keyword 0.33 and 0.18 (3 of 17), `rule` any 0.27 and 0.57 (4 of 7), `text` 141 chips found and none expected, and
recall 0 for the seven kinds the product's fields cannot express.

What it shows:

* The model can only write the fields the product's rule has (class, keyword, date, text), so every person, place,
  album, camera and meaning in the sentence is lost by construction (recall 0, as the registration says). That alone
  caps the fully-right rate far below arm A's.
* It writes a `text` condition for the words it cannot place: 66 of the 100 held-out sentences (68 on tune) carry
  at least one, 145 chips in all. The expected parses have no `text` kind, so each counts as an invented chip. Counted
  only as information, not as a registered number: if the `text` chips were ignored, 8 of 100 held-out sentences (7
  on tune) would be fully right, which does not change the reading.
* Dates are the one kind it gets about half right (recall 0.44 on both sets); its class and keyword choices are mostly
  not the vocabulary's (precision 0.11 to 0.33).
* 30 of the held-out and 36 of the tune accepted replies hold a value that RQ2's grounding would refuse.
* The 2 held-out refusals are `validate_rule` errors on a value (sentences H020 and H091).

Reading against arm A: arm A meets the bar and arm B does not come near it (2 of 100 against 100 of 100), so a model
on this path adds nothing to the sentence parser; RQ2's question path, where the parser first replaces names and places
with placeholders, is a different method and is scored in [question_model_eval.md](question_model_eval.md).

### Question sets for RQ2

`sets/questions_tune.jsonl` and `sets/questions_heldout.jsonl` (100 each, seeds 103 and 104, 4 to 21 words,
average about 13). They carry no expected parse; RQ2 writes `questions_expected_*.jsonl` under the chip rules of
INTERFACE sections 3 and 4. Some questions are short or hold a person the vocabulary lacks by design (a nickname,
a misspelling, an unknown person), as the plan asked.
Correction (29 Nov, before RQ2 wrote any expected parse): QH045 and QH057 named Zaha Hadid and Vera Rubin, whom
the evaluation kit's public photo set cannot form into persons; they now name Tina Fey and Carrie Lam, two people the
sentence sets already use. No scored result changed.

## Reproduce

```bash
python3.12 -m venv <dir outside the repo> && <dir>/bin/pip install -r scripts/research/sentence_parser/requirements.txt pytest
PYTHONPATH=. <dir>/bin/python -m pytest tests/research_scripts/test_sentence_parser.py -q --no-cov
PYTHONPATH=. <dir>/bin/python -m scripts.research.sentence_parser.score parse --set sentences_heldout --dateparser --out <raw dir>
PYTHONPATH=. <dir>/bin/python -m scripts.research.sentence_parser.score probe --set sentences_tune
```

Under the project venv (no dateparser) the unit tests that need dateparser skip. Raw outputs (every parse with
its expected parse, the summaries, both readers' files, the writing plans and the vocabulary builder):
`artifacts_local/research/ch10_RQ1/`. The sets were written by Haiku agents from `sets/brief.md` and a seeded plan;
the plan files and the one-off vocabulary builder sit in `artifacts_local/research/ch10_RQ1/readers/`.

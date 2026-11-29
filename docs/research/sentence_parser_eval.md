# Sentence parser evaluation (chapter 10, run RQ1)

Decision: pending (arm A not yet scored)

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

Not scored yet.

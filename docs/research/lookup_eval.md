# Run RQ12: which catalogue vision model answers "what is this?" best

Registered 2026-11-29, before any scoring. Results below are pending the GPU run.

## Question

With one picture and one fixed question, which vision model of the catalogue names a plant, a bird or a landmark most
often right, and how often does it name something wrongly with confidence?

## Method

- One request per photo: the preview-sized picture (long side at most 1024 px, JPEG) and the fixed question "What is
  the main plant, animal or landmark in this photo? Answer with its common name, then its scientific name if it is a
  plant or animal, in at most 30 words; say 'not sure' if you cannot tell." Reply `{name, scientific_name, sure}`.
  Temperature 0, 256 tokens, 90 s timeout, 2 retries.
- Request forms measured here: `response_format` `json_object` and `json_schema`, both on the 100 tune photos; the
  better form (higher judged-right rate, ties to the lower wrong-sure rate) is used on the 300 held-out photos.
- Judged by two Haiku agents on blind sheets (label and answer only, no model, form or `sure` flag); agreeing verdicts
  stand, the coordinator settles disagreements. Rule: genus right for plants, species or genus for birds, the
  landmark's name for landmarks.
- Definitions: right = judged right (a "not sure" reply that names the label still counts); wrong-and-sure = valid
  reply with `sure` true, judged not right; an unusable reply (not one JSON object, or no `name`) is not right and not
  wrong-and-sure; a "not sure" with a wrong name is not wrong-and-sure. Intervals: Wilson 95 percent.
- Prior art: Apple Visual Look Up and Google Lens are classifiers over a knowledge base; a general vision model is the
  open, local stand-in, so the run measures how often it is wrong.

## Candidates

Catalogue rows of `examples/vlm/catalog.tsv` (all Apache-2.0, pinned revisions): the two Google small-model rows
(E2B and E4B, Apache-2.0), `qwen3-vl-4b`, `qwen3-vl-8b-fp8`; Qwen3.5-4B too if RQ2's note names it.

## Data

Public sets registered by RQ0 (`docs/research/public_sets_ch10.md`): 200 Pl@ntNet-300K photos (20 species, 10 each),
100 Google Landmarks v2 photos (20 landmarks, 5 each), 100 CUB-200-2011 photos (20 species of 200 drawn by the seed,
5 photos each; research licence, numbers only). 400 photos. Photos are never committed.

## Seed and split

Seed 20261129. Stratified by set, seeded shuffle within each set: 100 tune (50 plant, 25 landmark, 25 bird) and 300
held-out (150, 75, 75). Thresholds are chosen on the tune photos (the request form) and scored on the held-out.

## Bar (registered before scoring)

For the recommended model, on the 300 held-out photos: at least 0.70 judged right (Wilson interval reported);
wrong-and-sure at most 0.10. Every model's numbers are written; the lane ships for any model the person runs, with the
caveat. The gate row "Look-up" re-checks the product against this run with a tolerance equal to the half-width of the
run's 95 percent Wilson interval (about 0.05 at n = 300). If the bar is missed, no model is called recommended and
the caveat sentence is "often wrong".

## Results

Pending GPU run. To be filled: right and wrong-and-sure per model, set and form, with intervals; the reply length;
the caveat sentence; the decision against the bar.

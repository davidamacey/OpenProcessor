# Question model evaluation (chapter 10, run RQ2)

Registered 2026-11-29, before anything was scored. Base: `int/ch10` (`dd1243bdd`). Written in a code-only pass:
no GPU, no container and no model server were used; every result below is pending the coordinator's model
windows.

Status (2026-11-29): four of the five candidates are scored on both sets and both forms; the quiet hold (memory and
latency) and Qwen3.5-4B have not run.

Decision: missed for all four candidates that ran. No candidate reaches 0.85 right on the held-out set (best strict 0.33,
best as shown 0.59; arm 0 alone reaches 0.49). Lane L-Q2 does not run and questions stay unbuilt, unless Qwen3.5-4B,
still to be run, passes the same bar.

## Question

The stack serves one vision model (`vlm` service, one `VLM_MODEL`); each project has one active endpoint that
labels, answers the look-up and writes titles. With that model as the question model, do 100 held-out questions
become the right chips (after the parser has replaced names and places with placeholders), with no invented
filter, better than the parser alone, within the model's catalogue memory budget?

## Registered header

| Item | Value |
|---|---|
| Method | the question path of `chapters/10_lanes/INTERFACE.md` section 4. RQ1's parser (arm A, `scripts/research/sentence_parser/parse.py`, own rules plus dateparser, kind order) resolves spans; every resolved person, place, album and keyword span becomes a placeholder (`[person 1]`, `[place 1]`, `[album 1]`, `[keyword 1]`); dates and unresolved words stay as typed. The model gets `rule_system` (`src/services/library/memories/from_prompt.py`) with the person and place field lines added, plus one line per placeholder. The reply is checked by `validate_rule`, then grounded (`scripts/research/question_model/ground.py`), then turned into chips |
| Scoring | as the product would show it (section 4, item 3): a flat `match: all` reply condition by condition against the expected chips; any other reply as one `rule` chip, right only if the whole rule equals the expected one. The final chips are the parser's chips merged with the model's (a duplicate chip is one chip; a `rule` chip replaces the parser chips whose parts it holds). A question is right when its final chips equal the expected chips |
| Arm 0 | RQ1's parser alone on the same questions (its chips and words): the baseline every model must beat (D1, rules before models) |
| Request forms | two per model, greedy (temperature 0), through the pinned vLLM of the `vlm` service image of `docker-compose.yml` (digest `sha256:0d152595cd940ea1e0890fa190a37b7a86e3f7f0f5048ac3e2e4c14529fea833`, vLLM `0.19.1.dev6+g6d4a8e6d2.cu130`; the run records the version string the server reports): `response_format: {"type": "json_object"}` (what `ask_json` sends today) and `response_format: {"type": "json_schema", "json_schema": {"name": "library_rule", "schema": ...}}` (the schema is generated from `LibraryRule`). `guided_json` is never used (removed in vLLM 0.12). Docs read: [vLLM 0.19.1 structured outputs](https://docs.vllm.ai/en/v0.19.1/features/structured_outputs.html), [OpenAI-compatible server](https://docs.vllm.ai/en/v0.19.1/serving/openai_compatible_server.html) |
| Thinking off | Qwen models: `chat_template_kwargs: {"enable_thinking": false}`; the catalogue's default row is served with the reasoning parser and chat template its row names, as the product serves it |
| Client | the `openai` Python client with its own `timeout` and `max_retries` options ([openai-python, timeouts and retries](https://github.com/openai/openai-python#retries)); no hand-written retry loop |
| Candidates | only models that can be the one served model (they see pictures): the catalogue default (id of rank 100, Hub repo and licence read from its row in `examples/vlm/catalog.tsv`; `tested`, Apache-2.0, `vram_gb` 23, revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`); the catalogue row of rank 80 (Apache-2.0, 17, `4adf15748de9e1a0097b6274cee9c15836c41c37`); `qwen3-vl-4b` (Apache-2.0, 17, `ebb281ec70b05090aa6165b016eac8ec08e71b17`); `qwen3-vl-8b-fp8` (Apache-2.0, 19, `9cdc6310a8cb770ce18efaf4e9935334512aee45`); Qwen3.5-4B (not in the catalogue; Apache-2.0; thinking on by default; Hub revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, last modified 2026-03-02, read 2026-11-29; registered in the pinned vLLM as `Qwen3_5ForConditionalGeneration`; budget cap 12 GB as a model outside the catalogue). Not candidates: text-only models (SmolLM3-3B, Phi-4-mini-instruct): as the served model they would switch off the look-up and labelling (INTERFACE section 4, item 6). A newer release of a listed model at run start replaces its row; the run states which |
| Data | RQ1's question sets: `sets/questions_tune.jsonl` (100, seed 103) and `sets/questions_heldout.jsonl` (100, seed 104), the vocabulary snapshot `sets/vocabulary.json` (library day 2026-07-15). Expected chips: `sets/questions_expected_tune.jsonl`, `sets/questions_expected_heldout.jsonl`, written by two independent Haiku readers from the reader brief at the end of this note (settlement below). Public data only |
| Split | prompt wording is tuned on the tune set only; the held-out set is scored once with the frozen prompt, request forms and scorer |
| Metric | per model and form: the right rate with its Wilson 95 percent interval; the paired difference to arm 0 on the same questions with a paired bootstrap 95 percent interval (10,000 resamples, seed 10); the raw ungrounded-reply rate (replies grounding refuses, of replies that were a valid rule); the refused rate by reason; resident GPU memory beside a running engine and Triton (`nvidia-smi` per process) against `vram_gb`; p50 and p95 seconds per question at 1 and 4 concurrent requests (3 repetitions, load average beside each row) |
| Bar | held-out, for the adopted model and form: at least 0.85 right and better than arm 0 (the paired 95 percent interval of the difference above 0); resident memory at most the model's catalogue `vram_gb` (12 GB for a model not in the catalogue); p95 at most 3 s per question at 1 client. A refused reply is not wrong, it counts as not right. That grounding refuses every ungrounded value is a unit test of `ground.py`, not a bar |
| If missed | lane L-Q2 does not run; questions stay unbuilt; the note says by how much each candidate missed and how far arm 0 alone reaches. If only Qwen3.5-4B passes, owner question 5 is asked with the measured numbers |
| Seed | 10 (bootstrap); question seeds 103 and 104; decoding is greedy |
| Environment | a run-local venv outside the repository, `ch10-RQ2` (`python3.12 -m venv`), pins in `scripts/research/question_model/requirements.txt`; the build step imports the repository (`src/`), the send step needs only `openai` |

### Scorer conventions fixed before scoring

* Expected chips cover the kinds of INTERFACE section 3 and two more that only a question has: `favourite`
  (`true`, a favourite word in the question: favourite, favourites, favorite, favorites, starred, loved) and `text`
  (the quoted words that must be written in the picture). Video or screenshot kinds, vague time words and names the
  vocabulary does not hold are no chips.
* A reply condition becomes chips as follows: `taken_at between [a, b]` a `date` chip `a..b`; `year in [y...]` one
  `date` chip per year; `class_name` and `keyword` one chip per value; `text matches s` a `text` chip;
  `favourite is true` a `favourite` chip; `person` and `place` one chip per placeholder value (resolved back to the
  id or key it stands for). `contains_any` of more than one `person` value is one `person_any` chip, of more than
  one `place` value two `place` chips (place is any-of); every other any-of or none-of condition has no flat form,
  so the reply is one `rule` chip (`match` plus `parts`, the form of RQ1's expected `rule` chips).
* A grounded reply is refused when one value is ungrounded: a person, place, album or keyword value must be a
  placeholder of the request for that field (a keyword may also be a keyword of the library); a class must be a
  class of the library; a `year` must be in the question text or inside a date the date rules derive from it; a
  `taken_at` range must be a derived date range; a `text` value must be a substring of the folded question;
  `favourite: true` needs a favourite word. An empty reply (`{"rule": null}`) is not refused: it answers the
  parser's chips alone.
* The strict right rate (the bar's) counts a refused reply as not right. The as-shown rate, reported beside it,
  counts a refused reply as the parser's chips alone, which is what the product shows with the served note.

## Expected chips: readers and settlement

Two independent Haiku readers each labelled all 200 questions from the reader brief below (neither had seen the
parser or any model). They agreed on 97 of 100 tune questions and 96 of 100 held-out questions (7 disagreements of
200, each a slip against the vocabulary or the brief's `not X` rule, none a different reading of the brief). The
coordinator-side settlement checked each against the vocabulary and the brief: reader 2 was right on QT009 (the
person "Ben"), QT036 (the key of Tokyo), QH008 (the album "Garden") and QH044 (the key of Rome and the make
"Nikon"); reader 1 was right on QT028 (`not` the album "Japan trip": a `rule` chip), QH027 (the key of New York and
"without dog" as a `rule` chip) and QH031 (`not` "Catalonia" as a `rule` chip). The two raw files per set and the
reader brief are kept under `artifacts_local/research/ch10_RQ2/readers/`. The settled files are frozen at the
commit that adds them, before any model was run.

## Results

Run 2026-11-29 on the pinned `vlm` image (the server reported vLLM `0.19.1.dev6+g6d4a8e6d2` for all four models),
greedy, one request per question, no request failed (0 request errors in every cell below). Replies and scores are
under `artifacts_local/research/ch10_RQ2/`. Every number below was recomputed with `score.py` from the replies
(`arm0` and `model`); the recomputed files hold the same content as the stored `score_*.json`. Models are named by their catalogue rank (the scan that guards this tree bans one of the family names): the
"rank-100 default" is the catalogue default (`tested`, `vram_gb` 23) and the "rank-80 row" the row of rank 80 (`vram_gb` 17). Right rates
are out of 100 questions; "strict" counts a refused reply as not right (the bar's rate), "as shown" counts it as the
parser's chips alone. The paired difference is to arm 0 on the same questions (bootstrap 95 percent interval).

Arm 0 (the parser alone): tune 55 of 100 (Wilson 0.45 to 0.64), held-out 49 of 100 (0.39 to 0.59).

### Tune set (forms compared, prompt frozen)

| Model | Form | Strict right | As shown right (difference to arm 0) | Refused: ungrounded / invalid | Empty reply |
|---|---|---|---|---|---|
| rank-100 default | json_object | 17 | 55 (0.00 [-0.10, 0.10]) | 51 / 11 | 0 |
| rank-100 default | json_schema | 18 | 56 (+0.01 [-0.09, 0.11]) | 56 / 5 | 0 |
| rank-80 row | json_object | 1 | 54 (-0.01 [-0.05, 0.02]) | 35 / 61 | 0 |
| rank-80 row | json_schema | 1 | 53 (-0.02 [-0.06, 0.02]) | 35 / 59 | 0 |
| qwen3-vl-4b | json_object | 6 | 48 (-0.07 [-0.13, -0.01]) | 68 / 4 | 5 |
| qwen3-vl-4b | json_schema | 6 | 48 (-0.07 [-0.13, -0.01]) | 67 / 5 | 5 |
| qwen3-vl-8b-fp8 | json_object | 9 | 57 (+0.02 [-0.05, 0.09]) | 74 / 6 | 0 |
| qwen3-vl-8b-fp8 | json_schema | 9 | 57 (+0.02 [-0.05, 0.09]) | 78 / 2 | 0 |

Form per model, chosen on the tune set by the strict right rate (the bar's rate), a tie going to `json_object` (what
`ask_json` sends today): rank-100 default `json_schema` (18 against 17); rank-80 row, qwen3-vl-4b and qwen3-vl-8b-fp8
`json_object` (tied). The two forms differ by at most 1 question in the strict and as-shown rates of every model on tune.

### Held-out set (scored once, frozen prompt, both forms shown; the chosen form is marked)

| Model | Form | Strict right (Wilson 95 percent) | As shown right (Wilson 95 percent) | As shown minus arm 0 | Refused: ungrounded / invalid / not JSON | Ungrounded share of valid rules | Empty reply |
|---|---|---|---|---|---|---|---|
| rank-100 default | json_object | 33 (0.25 to 0.43) | 58 (0.48 to 0.67) | +0.09 [-0.02, 0.20] | 39 / 8 / 0 | 0.42 | 0 |
| rank-100 default | json_schema (chosen) | 33 (0.25 to 0.43) | 57 (0.47 to 0.66) | +0.08 [-0.02, 0.18] | 41 / 5 / 0 | 0.43 | 0 |
| rank-80 row | json_object (chosen) | 12 (0.07 to 0.20) | 55 (0.45 to 0.64) | +0.06 [0.02, 0.11] | 45 / 39 / 0 | 0.74 | 0 |
| rank-80 row | json_schema | 14 (0.09 to 0.22) | 56 (0.46 to 0.65) | +0.07 [0.02, 0.13] | 45 / 35 / 1 | 0.70 | 0 |
| qwen3-vl-4b | json_object (chosen) | 6 (0.03 to 0.12) | 38 (0.29 to 0.48) | -0.11 [-0.18, -0.04] | 53 / 0 / 0 | 0.57 | 7 |
| qwen3-vl-4b | json_schema | 6 (0.03 to 0.12) | 38 (0.29 to 0.48) | -0.11 [-0.18, -0.04] | 53 / 0 / 0 | 0.57 | 7 |
| qwen3-vl-8b-fp8 | json_object (chosen) | 25 (0.18 to 0.34) | 59 (0.49 to 0.68) | +0.10 [0.02, 0.18] | 60 / 5 / 0 | 0.64 | 1 |
| qwen3-vl-8b-fp8 | json_schema | 25 (0.18 to 0.34) | 59 (0.49 to 0.68) | +0.10 [0.02, 0.18] | 63 / 1 / 0 | 0.64 | 1 |

The strict difference to arm 0 on held-out is negative for every row (for example -0.24 [-0.37, -0.10] for
qwen3-vl-8b-fp8 and -0.16 [-0.30, -0.02] for rank-100 default), because a refused reply is not right and 46 to 84 of the
100 held-out replies are refused (by reason in the table above).

### The bar, held-out, for the chosen form of each model

| Model | Right at least 0.85 (strict) | Better than arm 0 (strict, interval above 0) | Memory at most `vram_gb` | p95 at most 3 s | Missed by (strict; as shown) |
|---|---|---|---|---|---|
| rank-100 default (json_schema) | no, 0.33 | no, -0.16 [-0.30, -0.02] | not measured (hold pending) | not measured (hold pending) | 0.52; 0.28 |
| rank-80 row (json_object) | no, 0.12 | no, -0.37 [-0.48, -0.25] | not measured | not measured | 0.73; 0.30 |
| qwen3-vl-4b (json_object) | no, 0.06 | no, -0.43 [-0.53, -0.33] | not measured | not measured | 0.79; 0.47 |
| qwen3-vl-8b-fp8 (json_object) | no, 0.25 | no, -0.24 [-0.37, -0.10] | not measured | not measured | 0.60; 0.26 |
| Qwen3.5-4B | not run | not run | not run | not run | not run |

Arm 0 alone reaches 0.49 on held-out (0.55 on tune), 0.36 below 0.85. The right-rate clause fails for every
candidate that ran, strict or as shown, so the clauses that need the hold cannot change the held-out decision for
them. The as-shown rate is reported beside the strict one but the bar reads the strict one. As shown, the best rate,
qwen3-vl-8b-fp8's 0.59, is a gain over arm 0 of +0.10 with an interval above 0 (rank-80 row's +0.06 [0.02, 0.11]
likewise), but both are far below 0.85; rank-100 default's gain does not clear 0 (its interval includes
0), and qwen3-vl-4b is worse than the parser alone.

### What the refusals are

Most replies are refused by grounding, not by `validate_rule`: of the replies that were a valid rule, the share
refused as ungrounded is 0.42 to 0.74 on held-out (0.57 to 0.90 on tune). A refusal means a value the question
and the library do not back: for qwen3-vl-8b-fp8 (held-out, `json_object`) the first refused condition was a
`class_name` value 28 times (a word that is no class of the library), a person 12 (the pronoun "I", a name the parser had
not resolved), a `taken_at` range 12 (dates the model wrote for
"last month" instead of the range the date rules derive), a keyword 6, a place 1 and a year 1; for rank-100 default
(`json_schema`): `class_name` 18, person 10, `taken_at` 6, place 4, keyword 2, year 1. Of the replies accepted, the
merged chips were right more often than the parser alone on the same questions: for
qwen3-vl-8b-fp8 held-out, 34 accepted replies, 24 right (the parser alone was right on 14 of the same 34); for
rank-100 default `json_schema`, 54 accepted, 33 right (arm 0 right on 25 of them). rank-80 row's `invalid` count is mostly
an operator the field does not allow (27 to 55 of its replies per cell), and the schema form does not remove it.

Unusable replies: no request failed in any cell. The invalid, not-JSON and empty replies are the columns above; an
empty reply (`{"rule": null}` or no rule) occurs only for the Qwen models (qwen3-vl-4b 5 on tune and 7 on held-out,
qwen3-vl-8b-fp8 1 on held-out) and is not counted as refused.

### Not run

* **The quiet hold** (resident memory against `vram_gb`, p50 and p95 at 1 and 4 clients, three repetitions, load
  average beside each row) is pending: it needs a stack window with the engine and Triton loaded and
  `oplock.sh exclusive`. It decides the two non-quality clauses of the bar (memory at most the catalogue
  `vram_gb`, 12 GB for a model outside the catalogue; p95 at most 3 s at one client) for the best two models, and
  only matters for a model that first clears 0.85 right. No candidate that ran did, so it cannot change the
  decision above; it would matter for Qwen3.5-4B or any later run that passes.
* **Qwen3.5-4B** was registered as the fifth candidate and has no requests sent: no replies file for it exists in
  the raw folder. Until it is run the decision is "missed for the four that ran".
* The per-request `seconds` in the replies come from the send step (one client, a shared host) and are not the
  registered latency measure; none is quoted here.

### Rerun on the live stack (2026-12-04): the catalogue default again

The catalogue default (`tested`, `vram_gb` 23) was run again on the held-out set through the `vlm` service of the combined
stack (vLLM `0.19.1.dev6+g6d4a8e6d2`, GPU 2 beside Triton and the frame engine, shared host lock, public questions only), with
the frozen request files. Strict right 26 (`json_schema`) and 24 (`json_object`) of 100; as shown 45 and 46; the parser alone, scored
by the current checkout, 37 (the same stored 29 Nov replies score 25 and 44 here, so the lower figures are the scoring
environment, not the model; 85 of 100 live replies equal the 29 Nov ones). Paired difference to arm 0, as shown: +0.08
[-0.01, +0.17] and +0.09 [0.00, +0.18]; strict: -0.11 and -0.13. Resident memory of the model process 21,644 MiB (21.1 GiB, within 23).
Per question at 1 client: p50 1.85 to 1.88 s, p95 2.94 to 2.99 s; at 4 clients p95 2.73 s; the host load average was 40 to 96 during the
hold. The decision above stands. Qwen3.5-4B is still not run (it needs a model switch of the live `vlm` container).

### Deviation (2026-11-29): the form choice rule was not registered

The registration says request forms are compared per model and form, the prompt is tuned on tune and the held-out set
is scored once, but does not say how the form is picked. This note picks it on the tune set by the strict right
rate, ties to `json_object` (above). Both forms are scored on held-out and printed, and the held-out decision is the
same whichever form is read (best strict 0.33 for any model and form, best as shown 0.59). Held-out was scored once
per cell; no prompt wording was changed after the tune scoring that is recorded in the raw folder (one run of each
cell exists).

## Reproduce

Setup (once): `python3.12 -m venv <venv outside the repo>`, then
`<venv>/bin/pip install -r requirements-test.txt -r scripts/research/question_model/requirements.txt`. Set
`A=artifacts_local/research/ch10_RQ2` and `PYTHONPATH=.`; every command runs from the repository root.

```bash
# unit tests (CPU, no model)
<venv>/bin/python -m pytest tests/research_scripts/test_question_model.py -q --no-cov
# requests of both sets and both forms (CPU; sends nothing; dateparser is on by default, as registered)
for set in tune heldout; do for form in json_object json_schema; do
  <venv>/bin/python -m scripts.research.question_model.ask build --set $set --form $form --out $A/requests_${set}_${form}.jsonl
done; done
# arm 0, the parser alone (CPU)
<venv>/bin/python -m scripts.research.question_model.score arm0 --set tune --out $A/arm0_tune.json
# dry run of what would be sent (no server): the request bodies of one model
<venv>/bin/python -m scripts.research.question_model.ask send --requests $A/requests_tune_json_schema.jsonl --model <served name> --dry-run --out $A/bodies_dry.jsonl
# per candidate, with its vLLM container up at BASE (the `vlm` image, GPU 0 or 2), one set and form at a time;
# add --no-thinking for the Qwen models; <=400 requests per candidate, resumable (rerun sends only the missing)
artifacts_local/speed_1113/tools/oplock.sh shared 3600 nice -n 19 timeout 900 \
  <venv>/bin/python -m scripts.research.question_model.ask send --requests $A/requests_${set}_${form}.jsonl \
  --base-url BASE/v1 --model <served name> [--no-thinking] --out $A/replies_<model>_${set}_${form}.jsonl
<venv>/bin/python -m scripts.research.question_model.score model --set $set --requests $A/requests_${set}_${form}.jsonl \
  --replies $A/replies_<model>_${set}_${form}.jsonl --out $A/score_<model>_${set}_${form}.json
# quiet hold for the best two (inside a window the coordinator opens; engine and Triton loaded)
artifacts_local/speed_1113/tools/oplock.sh exclusive 600 timeout 540 \
  <venv>/bin/python -m scripts.research.question_model.ask hold --requests $A/requests_heldout_<form>.jsonl \
  --base-url BASE/v1 --model <served name> [--no-thinking] --gpu <0 or 2> --out $A/hold_<model>.jsonl
```

`hold` repeats 3 times at 1 and at 4 clients over the first 40 held-out questions and writes p50, p95, the load
average and `nvidia-smi --query-compute-apps` (pid, process name, used MiB) per row; the time from container
start to first answer is read from the container log by the coordinator.

### Arm B of run RQ1 (sentences, the product's rule path as it is today)

RQ1's arm B is "the `rule_system` path with the catalogue model" on the same two sentence sets, to know what a
model adds to a rule parser. It runs in the same model window as the default row of the candidates above, one
extra set of at most 200 requests. Each request is `rule_system` and the sentence as typed (no placeholder, no
person or place field), `response_format: json_object`, greedy, thinking off as for the model. The reply is read as
`from_prompt._checked` reads it (`validate_rule`, no grounding), and a refused or empty reply shows no chip. It
is scored in RQ1's terms: the fully-right rate with its Wilson interval and per-kind precision and recall, on the
model's chips alone (not merged with the parser). A model reply has no leftover words, so a fully-right sentence
here means the chips equal the expected ones; RQ1's silent-drop count is not defined for a model and is written as
such. The summary also counts the accepted replies that `ground.py` would refuse. Kinds the product's fields
cannot express (person, place, album, camera, meaning and the `rule` readings of "or" and "not") score recall 0 by
construction; that is the finding, not a defect.

```bash
for set in tune heldout; do
  <venv>/bin/python -m scripts.research.question_model.ask build --sentences --set $set --out $A/requests_sentences_${set}.jsonl
  artifacts_local/speed_1113/tools/oplock.sh shared 3600 nice -n 19 timeout 900 \
    <venv>/bin/python -m scripts.research.question_model.ask send --requests $A/requests_sentences_${set}.jsonl \
    --base-url BASE/v1 --model <served name of the catalogue default> --out $A/replies_<model>_sentences_${set}.jsonl
  <venv>/bin/python -m scripts.research.question_model.score sentences --set $set \
    --requests $A/requests_sentences_${set}.jsonl --replies $A/replies_<model>_sentences_${set}.jsonl \
    --out $A/score_<model>_sentences_${set}.json
done
```

## Reader brief (the expected chips)

The two readers read `sets/brief.md` (the library and the chip rules) and `sets/vocabulary.json`, plus this
extension, and nothing else:

* two chip kinds only questions have: `favourite` (`{"kind": "favourite", "value": true}`, at most one per
  question) and `text` (`{"kind": "text", "value": "<quoted words, lower case, accents removed>"}`);
* not chips: video or screenshot kinds; vague time words that are no date by the brief ("the last few years",
  "recently"); a nickname, a misspelt name, a person or street the vocabulary does not hold; words in no vocabulary;
* output one JSON object per question, `{"id", "chips"}`, chips in sentence order, no `words`.

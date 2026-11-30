# Run RQ6: does a caption written for each photo at idle time add search recall worth its GPU time?

Registered 2026-11-29, before any scoring. Results below are pending the GPU run. Hardware of the code pass: CPU
only, no GPU, no database, no model server.

Status (2026-11-29): partial. The caption step ran for all three sources; the embed, load, rank, score and hold steps are
pending a stack window. No decision yet.

## Question

If a small local model writes one short caption per photo while the server is idle, and the search fuses a words
list over those captions with today's lists, does recall at 10 rise by enough to pay for the GPU hours?

## Registered header

| Item | Value |
|---|---|
| Method | Today's search: the words list over `photo_search` (`websearch_to_tsquery`, an AND form, ranked by `ts_rank_cd`, `src/db/repos/library_search_reads.py`) and the meaning list, fused by reciprocal rank with constant 60, by the product's own function `fuse_ranked` (`src/services/library/search.py`, imported, not copied; [Cormack, Clarke and Buettcher, SIGIR 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf), the method run R3 confirmed in `docs/research/hybrid_search_eval.md`). Compared with the same plus generated captions in two shapes (below). Words lists are made in the research PostgreSQL 18 ([text search controls](https://www.postgresql.org/docs/18/textsearch-controls.html)) with the product's text search configuration `op_simple` (`src/db/search_config.py`: `simple`, no stemming, behind `unaccent`; created by the product's migration `0022_search_unaccent`, so the research database must be the product's own, migrated; the load's first statement checks the configuration exists and stops if not) |
| Shape 1 | a separate words list over the captions, fused as one more ranked list: `rrf[baseline words, caption words, meaning]` |
| Shape 2 | the caption appended to the photo's search text in one list. In the product's `photo_search.doc` every word has the default weight D already (PostgreSQL: unlabelled lexemes are weight D), so appending the caption "at D" is the same weight as the existing text. Two builds are therefore measured: **2-low** (the baseline text set to weight A, the caption at D: the caption counts less than the existing words, which is the card's "low weight") and **2-equal** (caption appended unweighted). L-CAP builds the shape that passes, preferring shape 2 when both do; of the two shape-2 builds the one that passes with the higher gain is the one meant |
| Candidates | Florence-2-base (0.23 B, MIT, [model card](https://huggingface.co/microsoft/Florence-2-base)), tasks `<CAPTION>` and `<DETAILED_CAPTION>`, beam search of 3, 1024 new tokens at most, run in process with the native transformers class `Florence2ForConditionalGeneration` ([transformers Florence-2 page](https://huggingface.co/docs/transformers/model_doc/florence2)); the catalogue row of `examples/vlm/catalog.tsv` whose `hf_repo` ends `E2B-it` (rank 80, Apache-2.0; read the row id at run time, `caption.py write --tag <id>`) served by the `op-ch10-vlm` container, one fixed prompt, temperature 0, 64 tokens at most. Three caption sources in all: Florence caption, Florence detailed caption, the catalogue row |
| Caption prompt (catalogue row) | `Describe this photo in one short sentence of at most 20 words. Name the main objects, the setting and what is happening.` |
| Photo size | the preview the product sends a vision model: JPEG, long side at most 1024 px, quality 85 (`preview_jpeg` of `scripts/research/lookup/ask.py`, reused) |
| Data | XM3600 (RQ0, `docs/research/public_sets_ch10.md`): 3,600 pinned, **3,319 present** (92.2 percent); the 281 photos missing from Flickr (HTTP 429) are listed in the pin, never substituted and never given a caption or a query; every number covers the 3,319 photos. Captions CC BY 4.0, pictures CC BY 2.0 |
| Queries | **(a)** the leftover words of the 100 held-out sentences of RQ1 (`scripts/research/sentence_parser/sets/sentences_heldout.jsonl`, field `words`; a sentence with no leftover word gives no query), run against the XM3600 photos where they apply: a photo is a right answer to such a query when one of its human English captions holds every leftover word; a query with no right photo among the 3,319 does not apply and is dropped, its count reported. **(b)** one short noun phrase of 2 to 4 words per present photo, cut from one human XM3600 English caption of that photo (the caption and the phrase drawn with the seed); the photo is the one right answer. A generated caption is never the source of a query. A phrase is a run of 2 or more consecutive words between function words (articles, prepositions, pronouns, auxiliaries, conjunctions) of that caption, no tagger, a run longer than 4 words cut to its first 4; the caption of a photo is drawn among its captions that hold such a run; a photo whose chosen caption has no such run is skipped for (b) and counted |
| Baseline | "as the product has it": the XM3600 photos ingested through the product in the research database, so `photo_search` holds their classes and read text. If that ingest is not done, the note says "meaning list only" for the baseline and that the words list is missing from it (the run then reads `--baseline-docs` absent) |
| Meaning lists | the frame vectors of both encoders, PE-Core L14 336 (`pe_core_l14_336@1`) and MobileCLIP2-S2 (`mobileclip2_s2@2`), each its own run; exact cosine ranking in numpy over the 3,319 photos (3,319 vectors need no approximate index), the query text embedded by the same encoder's text tower |
| Depth | each list is cut at 100 before fusion (the product reads 500; the bar reads recall at 10) |
| Metric | recall at 1, 5 and 10: the share of queries that have a right photo in the first k of the answer, with its Wilson 95 percent interval and n; for (b) this is the hit rate of the one right photo. Reported for (a), for (b) and pooled |
| Gain | recall at 10 of an arm minus recall at 10 of today's fusion, same queries, same encoder; interval by paired bootstrap, 10,000 resamples, [`scipy.stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) with `paired=True`, `method='percentile'`, 95 percent, seed 20261129 (BCa cannot run on two equal systems, whose differences are all zero) |
| Bar | recall at 10 up by at least 0.05 with the paired 95 percent interval above 0 (lower end greater than 0), **on each encoder**, on the pooled queries (a) and (b); the cost is stated in GPU hours per 100,000 photos (no cap: the owner reads the number). Each caption source and each shape is reported; the bar is read for each (source, shape) pair |
| If missed | no lane L-CAP; the note records the gain and the cost. The bar is not moved |
| Seed | 20261129 (which caption and which phrase of a photo, and the bootstrap) |
| Cost | quiet hold: photos per second per source on one A6000 at the preview size above, three repetitions with the load average beside each, `oplock.sh exclusive`, at most 10 minutes in all; GPU hours per 100,000 photos = 100,000 / (photos per second) / 3,600; card memory in use before and after (`nvidia-smi`) and the process's resident memory |
| Licences | Florence-2-base MIT; the catalogue row Apache-2.0 (its row); XM3600 as above. The captions are numbers only: no caption of a photo is committed |
| Environment | a venv outside the repository (`python3.12 -m venv /path/ch10-rq6`), exact pins in `scripts/research/idle_captions/requirements.txt`; GPU 0 or 2 only, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, under `oplock.sh shared` (captions) and `exclusive` (the hold); never GPU 1 |

### Decisions the card left open, stated before scoring

- **What a right photo is for queries (a).** The card names no truth for the leftover words of RQ1's sentences
  (they were written for a synthetic library). The right photos are those whose human English captions contain every
  word: independent of every generated caption, and the baseline holds no human caption, so the baseline can only
  reach them through classes, read text and the meaning list. With several right photos recall counts one in the
  first k.
- **Pooling.** The bar reads (a) and (b) together; (b) has about 3,300 queries and (a) a few dozen, so (b) decides
  the number and (a) is reported to show whether the product-shaped leftover words behave alike.
- **Florence weights.** The card names `microsoft/Florence-2-base`; the run uses the native transformers class on the
  `florence-community/Florence-2-base` conversion (no remote code is executed), pinned by revision at run time
  (`--revision`). If it cannot be loaded the run stops and the note says so (no remote code is run instead).
- **Query counts, read from the pin and the sentences before any score** (dry run of `score.py prepare`): 3,319
  present photos (281 missing, none faked). Set (a): of the 100 held-out sentences 43 have no leftover word and 38 have
  leftover words that no present photo's human captions hold, so only **19 queries** apply; set (a) is therefore too
  small to carry a bar and is reported next to the pooled number. Set (b): 3,274 queries (45 photos have no phrase of
  two or more content words in their human captions).
- **Meaning list floor.** The product drops meaning hits below the library's search floor; this run does not (a floor
  needs the library's model calibration), which changes the baseline and the arms alike.

## Results

Nothing has been scored: no recall, gain or cost number exists yet, and no decision is taken.

### Progress (2026-11-29): the caption step

The caption step ran for the three registered sources over the 3,319 present photos (the 281 missing photos have no
caption and no query, as registered). Raw files, one record per photo: `artifacts_local/research/ch10_RQ6/captions_*.jsonl`
(private; the captions are numbers only here and none is committed). Counts and lengths below come from those
files (a caption is the cleaned first non-empty line of the reply, as `caption.py` writes it).

| Source | Photos | With a caption | Failed or empty | Words per caption: median (5th to 95th percentile), min to max |
|---|---|---|---|---|
| Florence-2-base `<CAPTION>` | 3,319 | 3,319 (100 percent) | 0 | 10 (8 to 13), 4 to 22 |
| Florence-2-base `<DETAILED_CAPTION>` | 3,319 | 3,319 (100 percent) | 0 | 37 (22 to 60), 8 to 97 |
| catalogue row of rank 80 (served by `vlm`, prompt as registered) | 3,319 | 3,222 (97.1 percent) | 97 (2.9 percent), `empty reply` | 21 (2 to 23), 1 to 37 |

The rank-80 row returned an empty reply on 102 photos in the first pass and again on 97 of those in the retry (5 were
captioned the second time); the 97 are empty twice and have no caption. No request failed for another cause. The send
step's seconds per photo are in the raw records but are not the registered cost measure (that is the quiet hold, pending).

**The rank-80 captions are mostly not captions.** Of its 3,222 non-empty captions, 1,760 (54.6 percent) begin "This is
a request" and restate the prompt (for example "This is a request to describe a photo in one short sentence (max 20
words), identifying main objects, setting, and action."; one wording alone is 1,553 of them), 255 (7.9 percent) are the
single line "Thinking Process:", and 6 more restate the request ("The user wants ..."): 2,021 of 3,222 (62.7 percent) say
nothing about the photo. Only the remaining 1,201 are descriptions (for example "This is an image of a large evergreen
tree against a clear blue sky."). The raw replies were not kept beyond the first line, so the cause was not verified then; it is
explained in the Deviation of 30 Nov below (the model's visible preamble, not its thinking, cut at the 64-token
limit with the answer never reached). Scoring this source as it stands would measure a preamble, not a caption, so
the caption step for this source is rerun as that Deviation says; the two Florence sources look sound (10 and 37
words, one line).

### Deviation (2026-11-29): the registration does not say how a failed or empty caption is treated

The registration says a missing photo gets "no caption and no query" but is silent about a photo whose caption step
failed. Recorded before any scoring: **an empty or failed reply is scored as a missing caption.** The photo stays in
every denominator (all queries, all 3,319 photos), shape 1 holds no caption-list entry for it, and shape 2 indexes it
with its baseline text alone. `load_captions` already drops an error or empty record, which gives
shape 1. The code does not yet give shape 2: `words_sql` joins the caption table with an inner join for the two
shape-2 lists, so a photo with no caption would drop out of those lists altogether and lose its baseline words too.
The scoring step must use a left join before the load, or the 97 photos would bias shape 2 down. No code is changed in
this commit. The bar and the gain are not moved by this.

### Deviation (2026-11-30): the E2B row is asked for a JSON object

Measured on 30 Nov against the served E2B row of the catalogue (vLLM, its catalogue chat template): for a free-text
request the model plans out loud in the reply ("This is a request to describe a photo ...\n\n1. **Analyze the
image:** ...") and reaches `max_tokens` before it answers, whatever `chat_template_kwargs.enable_thinking` says and
with or without a system line. The script keeps the first line, so the stored caption was the preamble. With
`response_format` `json_object` and the prompt ending `Reply with a JSON object {"caption": "..."}.` every reply was a
clean one-key object of 21 to 27 tokens (5 of 5 photos). The E2B caption files of 29 and 30 Nov are therefore void and
are kept aside, not scored. The request now adds that JSON suffix and `json_object`, the form RQ12 measured; the
registered prompt text is otherwise unchanged, and the raw reply is stored in each row (`raw`). A reply that is not one
JSON object with a non-empty string `caption` is an `unusable reply` error row, asked again on the next run. Florence
is unchanged. The scoring rule for a failed caption (Deviation of 29 Nov) holds.

### Progress (2026-11-30): the E2B captions after the JSON rerun

The E2B caption file written after the JSON change has 3,319 rows, one per present photo. A read-only check found 0
error rows, 0 empty captions and 0 captions that start with planning text. The median caption is 15 words (range 8
to 25). The two void runs (thinking on, and the preamble rerun) stay kept aside as named files and are not scored.

### Pending (needs a stack window)

Vectors per encoder, the load into the research database, ranking, the scores and the gains for each (source, shape)
pair and encoder, the baseline ingest ("meaning list only" if it is not done), and the quiet hold (photos per second,
GPU hours per 100,000 photos, memory). The decision is taken after those.

## Reproduce (the commands the coordinator runs later)

```bash
# 1. queries and photo list (CPU): the 3,319 present photos, query sets (a) and (b)
.venv/bin/python -m scripts.research.idle_captions.score prepare --manifest <xm3600.json> \
  --captions-zip <captions.zip> --sentences scripts/research/sentence_parser/sets/sentences_heldout.jsonl --out <dir>
# 2. captions per source (GPU 0 or 2, shared lock, resumable): see caption.py write --help
# 3. vectors per encoder, load into the research database, rank, score: see score.py --help
# 4. the quiet hold (exclusive lock, 10 minutes at most): see caption.py hold --help
.venv/bin/python -m pytest tests/research_scripts/test_idle_captions.py -q --no-cov
```

# Hybrid search evaluation: text search and vector search together (run R3)

Decision: the registered bar is met (fused minus vector-only recall at 10 = -0.006, paired 95% interval [-0.022, +0.008], includes 0; 50 of 50 unknown-word queries answer with the vector list), but fusion adds nothing measurable on this data: lane L-A6 ships vector search with the exact filters, and text search (the AND form) may be added as a fused second list for exact words only if the lane wants it; the OR-terms form is worse (-0.246) and is not to be used.

Status: scored 20 November 2026. The registration below was committed before anything was scored and is not edited; results follow it. No product code changed.

## Registration (fixed before any score was computed)

- **Question.** Is a search that combines PostgreSQL text search with vector search at least as good as vector
  search alone, and does it still answer words the text index does not know? Feeds lane L-A6 (places and search).
- **Method.** Exact filters first (none in this run). Text search (`websearch_to_tsquery('english', ...)`, ranked by
  `ts_rank_cd`) and vector search each give a ranked list of 100; the lists are fused by reciprocal rank,
  `score(d) = sum over lists 1 / (60 + rank)` (Cormack, Clarke, Buettcher, SIGIR 2009). A query with no text hit
  returns the vector list alone. A secondary arm (not bar-bearing) ORs the query terms instead of ANDing them, because
  `websearch_to_tsquery` ANDs every word and a long caption rarely matches one photo's other captions; it is reported
  next to the main arm and decides nothing.
- **Data.** `coco_val2017` (5,000 photos, public, registry identity
  `4139c13607c7470210971b49a57f8c476537ec68110819fee22553673fa7ef1b`) with its captions from the pinned
  `annotations_trainval2017.zip` (`captions_val2017.json`, CC BY 4.0). Set P and the owner's library are not used.
- **Split.** Seed 20261119. 500 photos are drawn; one caption of each (drawn with the same seed) is the query and
  the photo is its one right answer. The searchable text of a photo is its other captions (the query caption is
  removed from its photo's text). Every other photo keeps all its captions. 50 unknown-word queries are real English
  words checked to occur in no caption of the 5,000 photos. Nothing is fitted (reciprocal rank constant 60 is fixed
  by the card), so there is no train part.
- **Vectors.** Frame vectors of the 5,000 photos and text vectors of the 550 queries from the running product
  (`POST /embed/image`, `POST /embed/text`: PE-Core-L14-336, 1024-d, L2-normalised). Stored as `halfvec(1024)`,
  HNSW `m 16`, `ef_construction 128`, `halfvec_ip_ops`, `hnsw.ef_search 160` (the value chapter 2's design
  uses as its starting value, `chapters/2_lanes/S3_vectors_search.md:132`; the sweep at
  `vector_store__results.md:188-200` shows recall 0.987 for images and 0.936 for text at 160). Text half: a
  `tsvector` column with a GIN index. Research database: the product's PostgreSQL 18 with pgvector, compose project
  `op-research`.
- **Metric.** Recall at 1, 5 and 10 (one right answer per query, so recall at k is the hit rate) for vector only,
  text only and fused. The difference fused minus vector-only at 10 has a paired bootstrap 95% interval (10,000
  resamples, seed 20261119); each rate has a Wilson 95% interval (n = 500).
- **Bar.** Fused recall at 10 is not below vector-only (the paired interval of the difference includes or is above
  0), and every one of the 50 unknown-word queries answers with exactly the vector list.
- **If the bar is missed.** Lane L-A6 ships vector search alone with the exact filters and adds no text search; this
  note records by how much the fusion fell short. The bar is not moved.

## Results

Run: seed 20261119, 500 caption queries, 50 unknown-word queries, `ef_search` 160, depth 100, RRF constant 60, one
run (deterministic). Raw output: `artifacts_local/research/R3/results.json` and `db_run.log`. Vectors: today's
PE-Core-L14-336 frame and text vectors from the product API (no cache reused; none matched today's encoder).
Recall with Wilson 95% interval (n = 500):

| Arm | Recall at 1 | Recall at 5 | Recall at 10 | Queries with no hit |
|---|---|---|---|---|
| Vector only | 0.524 [0.480, 0.567] | 0.790 [0.752, 0.823] | 0.866 [0.833, 0.893] | 0 |
| Text only (AND, `websearch_to_tsquery`) | 0.062 [0.044, 0.087] | 0.076 [0.056, 0.103] | 0.086 [0.064, 0.114] | 378 |
| Fused (AND text + vector, bar-bearing) | 0.518 [0.474, 0.561] | 0.788 [0.750, 0.822] | 0.860 [0.827, 0.888] | 0 |
| Text only (OR terms, secondary) | 0.092 [0.070, 0.121] | 0.242 [0.207, 0.281] | 0.346 [0.306, 0.389] | 0 |
| Fused (OR terms, secondary) | 0.252 [0.216, 0.292] | 0.488 [0.444, 0.532] | 0.620 [0.577, 0.661] | 0 |

Paired bootstrap (10,000 resamples) of recall at 10, fused minus vector-only: AND form -0.006 [-0.022, +0.008]; OR
form -0.246 [-0.288, -0.206].

Unknown words: 50 of 50 answered, 50 of 50 identical to the vector list, none had a text hit.

## Findings

- Bar met as registered: the AND-form interval includes 0, and every unknown-word query answers with the vector list.
- The bar only asks "not worse". Fusion also does not help: 378 of 500 caption queries had no text hit (the AND form
  needs every word of a full caption in one photo's other captions), and when there is a hit the text list is
  right at rank 1 only 6.2% of the time, which matches the small loss at 1 (-0.006).
- Loosening to OR terms makes the text list noisy and cuts fused recall at 10 by 0.246; reciprocal rank gives a
  weak list as much weight as the strong one. Not to be used with this fusion.
- Limit of this test: long natural-language captions of the same photo are a poor case for exact-word search. Short
  keyword queries (a name, a place, a class word) were not measured here; any claim for them needs its own run.

## Where the decision is applied

Text search runs in the AND form only: `src/db/repos/library_search_reads.py` (`ranked_words_sql`) and `src/db/queries/library_filter/text.py` call `websearch_to_tsquery`, reached from `src/services/library/search.py`, where `fuse_ranked` fuses the word list with the meaning list by reciprocal rank (read to `SEARCH_DEPTH = 500`, paged by cursor). The exact filters run inside the vector search (`src/services/vector_index/search.py`, `choose_path`; `src/db/queries/library_filter/`). No OR-form text query exists in the library search code; `tests/library/test_search_text_form.py` fails if one is added with `to_tsquery` or OR-joined terms.

## Reproduce

Scripts in `scripts/research/hybrid_search/` (pins in `requirements.txt`), run in this order: `queries.py` (the 500 seeded COCO val2017 caption queries and 50 unknown-word queries), `load_postgres.py embed` (vectors from a running product API), `load_postgres.py load` (the `r3` schema of the research PostgreSQL), `score.py` (recall of vector only, text only and fused; each has `--help`). Tests: `tests/research_scripts/test_hybrid_search.py`. Dataset: public COCO val2017 images and captions.

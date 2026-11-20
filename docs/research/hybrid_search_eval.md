# Hybrid search evaluation: text search and vector search together (run R3)

Decision: pending (the run has not been scored; filled in after the run against the bar below).

Status: **registration committed before anything was scored.** Results are added in a later commit; the
registration below is not edited after it. No product code changed.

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

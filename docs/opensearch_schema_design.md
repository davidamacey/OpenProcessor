# OpenSearch Schema Design

OpenSearch holds the **global visual-search indexes** written by the inference API
(`/ingest`, `/search`, `/clusters`, `/query`). A curation project owns no index: its data is in the
PostgreSQL record (section 2). The project guard refuses any index request made while a project is
bound (see [ARCHITECTURE.md](ARCHITECTURE.md#projects-and-isolation)).

Every index here is created with one shard and no replicas (single-node
default). k-NN fields use the FAISS HNSW engine with cosine similarity.

---

## 1. Global visual-search indexes

Names come from `IndexName` in `src/clients/opensearch/names.py`. The indexes are
created on first use by the API.

| Index | One document per | Embedding | HNSW (`ef_construction`, `m`) |
|---|---|---|---|
| `visual_search_global` | image | `global_embedding`, 512-d | 512, 16 |
| `visual_search_vehicles` | vehicle detection (car, truck, motorcycle, bus, boat) | `embedding`, 512-d | 256, 12 |
| `visual_search_people` | person detection | `embedding`, 512-d | 512, 16 |
| `visual_search_faces` | face | `embedding`, 512-d (ArcFace) | 1024, 32 |
| `visual_search_ocr` | text line | none (text search) | n/a |

### Fields

**`visual_search_global`**: `image_id` (keyword), `image_path` (keyword),
`global_embedding`, `cluster_id` (integer), `cluster_distance` (float), `width`,
`height`, `metadata` (object), `indexed_at`, `clustered_at` (dates), duplicate
detection fields `imohash` (keyword), `file_size_bytes` (long),
`duplicate_group_id` (keyword), `is_duplicate_primary` (boolean) and
`duplicate_score` (float).

**`visual_search_vehicles`**: `detection_id`, `image_id`, `image_path`,
`embedding`, `cluster_id`, `cluster_distance`, `box` (float, `[x1, y1, x2, y2]`
normalized), `class_id`, `class_name`, `confidence`, `metadata`, `indexed_at`,
`clustered_at`.

**`visual_search_people`**: as vehicles without `class_*`, plus `has_face`
(boolean) and `face_id` (keyword).

**`visual_search_faces`**: `face_id`, `image_id`, `image_path`,
`person_detection_id`, `embedding`, `cluster_id`, `cluster_distance`, `box`,
`landmarks` (object with `left_eye`, `right_eye`, `nose`, `left_mouth`,
`right_mouth`), `confidence`, `quality_score`, `person_id`, `person_name`,
`is_reference`, `metadata`, `indexed_at`, `clustered_at`, `named_at`,
`merged_at`, `merged_from`, `cluster_assigned_at`, `thumbnail_b64` (stored, not
indexed). A face with `named_at` or `merged_at` is locked: person clustering
never rewrites its `person_id` or `person_name`.

**`visual_search_ocr`**: `ocr_id`, `image_id`, `image_path`, `text` (text with a
2-4 character n-gram analyzer for fuzzy matching, standard search analyzer),
`text_raw` (keyword), `box` (8 floats, the quadrilateral), `box_normalized`
(4 floats), `det_score`, `rec_score`, `language`, `metadata`, `indexed_at`.

### Ingest routing

`POST /ingest` writes the whole-image embedding to `visual_search_global`,
vehicle detections to `visual_search_vehicles`, person detections to
`visual_search_people`, faces to `visual_search_faces` and OCR lines to
`visual_search_ocr`. Detections of other classes are covered by the global
embedding only. `GET /query/stats` returns counts for every index and
`DELETE /query/image/{id}` removes an image from all of them.

### Search

| Route | Index searched |
|---|---|
| `POST /search/image`, `POST /search/text` | `visual_search_global` |
| `POST /search/object` | `visual_search_vehicles` or `visual_search_people`; a box of any other class is refused with `422 object_class_not_indexed` (the global index holds whole-image vectors) |
| `POST /search/face`, `POST /faces/search`, `POST /faces/identify` | `visual_search_faces` |
| `POST /search/ocr` | `visual_search_ocr` |

A class or cluster filter on a legacy visual-search query sits inside the `knn` clause
(`knn[field].filter`), so the k nearest are taken from the matching documents and a
restrictive filter still returns `k` hits. Wrapped in `bool.filter` beside the `knn` clause,
the filter runs after the k nearest are chosen and returns fewer
([filtering in k-NN search](https://docs.opensearch.org/latest/vector-search/filter-search-knn/)).

### FAISS IVF clustering

The four embedding indexes (`global`, `vehicles`, `people`, `faces`) can be
clustered with FAISS IVF. Training learns centroids from a sample of stored
vectors; assignment of a new vector is then a nearest-centroid lookup, so
ingest does not need to re-cluster. Each document stores `cluster_id` and
`cluster_distance`. Clusters are the basis of the auto-generated albums.

Defaults (`src/services/visual_search/clustering_models.py`):

| Index | `n_clusters` | `nprobe` | Rebalance threshold |
|---|---:|---:|---:|
| `global` | 1024 | 32 | 0.5 |
| `vehicles` | 512 | 24 | 0.5 |
| `people` | 512 | 24 | 0.5 |
| `faces` | 2048 | 64 | 0.5 |

When `n_clusters` is not given, the trainer picks the default if it lies between
`sqrt(n)` and `n/10` for `n` vectors (minimum 16), otherwise the nearest bound,
and never more than `n`.

| Route | Purpose |
|---|---|
| `POST /clusters/train/{index}` | Train an index (`n_clusters` 16-8192 and `max_samples` are optional query parameters) |
| `POST /clusters/assign/{index}` | Assign vectors to clusters |
| `GET /clusters/stats/{index}` | Sizes and counts |
| `GET /clusters/{index}/{cluster_id}` | Members of one cluster |
| `GET /clusters/balance/{index}` | Whether a rebalance is recommended |
| `POST /clusters/rebalance/{index}` | Retrain from current data |
| `GET /clusters/albums` | Clusters of the global index as albums (`min_size`, default 5) |

A rebalance is recommended when the largest non-empty cluster is more than 10
times the smallest, more than 10% of clusters are empty, or the vectors added
since training exceed the rebalance threshold fraction of the training set.
With `OP_FACES_ENABLED=false` ingest writes no faces and the face, person and `faces` cluster routes answer `400 faces_disabled`. Face identities have their own routes under `/persons` (every face gets a person and re-runs keep ids stable; see [FACE_RECOGNITION_IMPLEMENTATION.md](FACE_RECOGNITION_IMPLEMENTATION.md)) (`POST /persons/cluster`,
`GET /persons`, `GET /persons/{person_id}`, `PUT /persons/{person_id}/name`,
`POST /persons/merge`, `DELETE /persons/{person_id}`).

Duplicate groups (`imohash` for exact, CLIP similarity for near duplicates) are
read with `GET /query/duplicates`, `GET /query/duplicates/stats` and
`GET /query/duplicates/{group_id}`.

---

## 2. The curation record (not in OpenSearch)

A curation project has no search index. Its photos, items, boxes, claims, current state, vectors and
summaries are PostgreSQL tables; the tables, the claim log, the fold and the vector tables are
described in the developer page
[The storage record](../docs-site/docs/developer-guide/storage-record.mdx) and in the design
`docs/design/v070_rebuild/15a_storage_schema.md`. Indexes that an install made before chapter 2
still holds (`{prefix}{slug}__images` and `{prefix}{slug}__items`, default prefix `op_prj_`) are not
read; the user page [Storage and sizing](../docs-site/docs/operations/storage.mdx) says how to
delete them.

### The class registry

The class registry is two PostgreSQL tables per deployment, `class_registries` (one row per project:
the id counter and a revision) and `project_classes` (the classes). See
[02a](design/v070_rebuild/02a_postgres_schema.md) section 3. Ids come from `next_class_id` and are
never reused; `ensure_class` is idempotent by name and is what the automated writers (import,
combine, the VLM and open-vocabulary passes) call; `add_class` keeps the route's 409 on a duplicate
name. `class_registry.json` is only an export snapshot and the training pin.

---

## 3. Operations

```bash
make opensearch-status          # cluster health
make opensearch-indices         # list indexes
```

`make opensearch-reset` sends a delete-all-indexes request straight to OpenSearch: it removes
**every** index, the global visual-search indexes included. It bypasses the project guard because it
does not go through the API.

`index.knn` is a final setting: turning it on for an existing index needs a
reindex.

---

## Appendix. Measured with per-project indexes (before chapter 2)

These numbers were measured on OpenSearch 3.6.0 with the per-project `items` mapping that chapter 2
removed. They are kept as measured and are not a statement about the current code.

- Derived source kept (no `knn.derived_source.enabled` override): a vector was stored twice (HNSW
  graph and flat copy, about 8.4 KB at 1024-d) and not a third time as JSON text in `_source` (about
  25 KB). 8.4 KB per vector for `pe_embedding` and for each nested box vector. With derived source
  off the same vector cost 20.5 KB stored instead of 4.2 KB.
- k-NN issue 3623 (<https://github.com/opensearch-project/k-NN/issues/3623>, fixed by PR 3624 for
  3.10, not released at the time; every 3.x was affected): with derived source for vectors, a parent
  document with 150 or more nested Lucene documents was read back with another document's nested
  vectors. At 74 boxes (148 nested documents) none of 200 items was wrong; at 75 boxes (150) 96% were.
- Two resamplers (the engine route and the API CPU route) differed in about 3% of letterbox pixels by
  one level, measured on 1,680 public photos.

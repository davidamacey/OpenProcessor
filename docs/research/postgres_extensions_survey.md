# PostgreSQL extensions survey (27 Nov 2026)

Owner direction 27 Nov 2026: adopt-soon items go in where possible; measure-first items get their bench rows.

What we checked: which extensions popular in open-source Postgres deployments would help OpenProcessor
with text, vectors, geo, graph, time and operations, and which plain-Postgres changes (no new
extension) would make the queries we already run faster or simpler. This is research only. Nothing
here is code, an install or a stack run. Vectors are covered by the VectorChord study
(`docs/research/vector_index_vectorchord.md`, written separately) and are not repeated here.

The code was read at `int/ch6` (28befe3eb). Line numbers refer to that tree.
Baseline: `pgvector/pgvector:0.8.7-pg18-trixie` (`docker-compose.yml:589`), extensions `btree_gin`,
`pg_trgm` and `vector` (`engine/crates/op_db/schema/head.sql:48,62,76`, created by `src/db/roles.py:161`).
The server takes only `max_connections`, `shared_buffers`, `password_encryption` and `random_page_cost`
(`docker-compose.yml:604-616`). There is no `shared_preload_libraries`.

The versions below were checked against the PGDG apt index for `trixie-pgdg` on 27 Nov 2026
(`https://apt.postgresql.org/pub/repos/apt/dists/trixie-pgdg/main/binary-amd64/Packages.gz`).
"PGDG" means `apt-get install postgresql-18-<name>` works on top of our base image, because the
official `postgres:18-trixie` image already has the PGDG repository configured.

## Summary table

| Area | Candidate | Licence | PG18 package | Verdict | One line |
|---|---|---|---|---|---|
| Ops | `pg_stat_statements` (contrib) | PostgreSQL | in image | **ADOPT SOON** | Per-query totals in production. Our plan tests only cover the queries we thought of. |
| Ops | `auto_explain` (contrib) | PostgreSQL | in image | **ADOPT SOON** | Logs the plan of any statement slower than N ms. Plans only, no `log_analyze`. |
| Text | `unaccent` (contrib) + a custom text search config | PostgreSQL | in image | **ADOPT SOON** | "Sao Paulo" finds "São Paulo". `photo_search` is derived, so a rebuild is cheap. |
| Text | `pg_textsearch` (BM25, Tiger Data) | PostgreSQL | PGDG 1.6.0 | **MEASURE FIRST** | BM25 ranking instead of `ts_rank_cd`. Corpus statistics leak across RLS. Needs a preload. |
| Text | ParadeDB `pg_search` | AGPL-3.0 | GitHub .deb 0.27.1 (not PGDG) | NO (for now) | Heavy (Tantivy + DataFusion). Overlaps with `pg_textsearch`, which has the simpler licence. |
| Text | `pg_bigm` | PostgreSQL | not PGDG (Pigsty repo) | LATER | Only if CJK text from OCR becomes a goal (1- and 2-character queries). |
| Text | `rum` | PostgreSQL | PGDG 1.3.15 | NO | Ranked GIN. `pg_textsearch` covers the same need if BM25 wins. |
| Geo | PostGIS | GPL-2.0-or-later | PGDG 3.7.0 | LATER (map/tracks chapter) | Geography, `ST_Subdivide`, `ST_AsMVT`, track simplification. Large image delta. |
| Geo | `h3-pg` | Apache-2.0 | PGDG 4.2.3 | NO (try the plain tile key first) | Hex map clusters. A web-mercator tile key column does what our map needs with no extension. |
| Geo | `cube` + `earthdistance` (contrib, used by Immich) | PostgreSQL | in image | NO | Our planar k-NN plus great-circle re-rank already gives the right answer. |
| Graph | Apache AGE | Apache-2.0 | PGDG 1.8.0~rc0 | NO | Every graph walk we have is a bounded recursive CTE on a primary key. The PG18 package is still an rc. |
| Time | `pg_partman` | PostgreSQL | PGDG 5.5.1 | LATER | Only if more than one table needs time partitions. Native partitioning covers `events`. |
| Time | TimescaleDB | Apache-2.0 core + TSL (source-available) | PGDG 2.32.0 (`+dfsg`, Apache-only build) | NO | Our time series are small `date_trunc` counts. The useful features are TSL. |
| Sched | `pg_cron` | PostgreSQL | PGDG 1.6.8 | NO | Celery beat already schedules, with `expires` and leases. Adding it means two schedulers. |
| Maint | `pg_repack` / `pg_squeeze` | BSD-3 / BSD-style | PGDG 1.5.3 / 1.9.6 | LATER (ops runbook) | Only if bloat is measured. Hot tables already run fillfactor 50-90 with tight autovacuum. |
| Dev | `hypopg` | PostgreSQL | PGDG 1.4.5 | NO in the product image (optional in the test image) | Hypothetical indexes for plan tests. A dev aid. |
| Ops | `pg_wait_sampling`, `pg_stat_kcache`, `pg_qualstats` | PostgreSQL / BSD | PGDG | LATER (monitoring profile) | Useful once `pg_stat_statements` is in place and a question needs them. |
| Vector | VectorChord (`vchord`) | AGPL-3.0 or ELv2 | GitHub .deb (not PGDG) | see the vchord study | Needs `shared_preload_libraries=vchord`, which affects the preload list here. |

Licence check for an AGPL-3.0 project that ships these in a container image:

- PostgreSQL, BSD and Apache-2.0 are compatible.
- GPL-2.0-or-later (PostGIS) is compatible through the "or later" clause to GPL-3.0, and GPL-3.0 §13 is compatible with AGPL-3.0.
- AGPL-3.0 (pg_search, VectorChord) matches our own licence.
- TimescaleDB's TSL is not an OSI licence. Do not ship the TSL build.

---

## 1. What the product does in Postgres today

**Word search.** `photo_search.doc` is a `tsvector` built from title, caption, keyword names and
whole-photo OCR text with config `simple` (`src/db/repos/search_copy.py:29-50`, to_tsvector at :33). It is
indexed by a plain GIN on `doc` (`head.sql:7517`). It is queried with `websearch_to_tsquery('simple', …)` and ranked by
`ts_rank_cd` (`src/db/repos/library_search_reads.py:33-39`), and the OCR route ranks with `ts_rank(…, 32)`
(`src/db/repos/core_reads.py:78-107`). The best line per photo is found by computing `to_tsvector` on each
`text_lines` row of a page (`core_reads.py:110-117`).

**Region/OCR fragment search.** `txt.*` functions use `LIKE '%frag%'` and `pg_trgm` `<%` against
`folds`/`words`. They are served by `gin (project_id, … gin_trgm_ops)` through btree_gin (`head.sql:480-512,
7972,7979`; `src/db/sql/txt_search.sql:81,105,140`). Folding (NFKD, combining marks dropped, confusables)
is done in Python (`src/domain/region_text.py:37-47`).

**Suggestions.** Prefix `ILIKE :prefix%` on `entity_state.path` (keywords, :61), album names (:70),
people names (:84), `project_classes.name` (:106), `geo_places.name/ascii_name` (:113) and `admin1_name`
(:121) in `src/db/repos/library_search_reads.py` (the pattern is built at :132-134). None of these
columns has a text index. The `entity_state` ones walk `ix_entity_state_list` (`head.sql:6775`) in
member_count order. `geo_places` (GeoNames `cities500`, `scripts/library/fetch_geonames.py:44`,
roughly 200k rows) has only the GiST point index.

**Geo.** Built-in geometric types, no PostGIS.
- Nearest town: k-NN over `point(lon,lat) <-> point` on GiST `ix_geo_places_point`, 8 candidates
  re-ranked by haversine (`src/db/repos/library_places.py:5-10,51-70`). The antimeridian is not wrapped.
- Country fallback: `box(outline)` GiST plus exact `polygon @> point` (`library_places.py:76-90`,
  `head.sql:2296-2306,6929`).
- Viewport filters: `point <@ box` / `<@ polygon` (`src/db/queries/item_filter/photos.py:92-107`,
  `src/db/queries/library_filter/location.py:48-62`, `src/db/repos/library_track_reads.py:224`) on the partial
  GiST indexes `ix_photo_capture_location` / `ix_photo_state_location` (`head.sql:7398,7566`).
- Map clusters: web-mercator tile x/y computed per row with `ln/tan/cos`, then `GROUP BY`
  (`src/db/repos/photo_reads.py:459-478`, reused by `src/db/repos/library_map_reads.py`).
- Tracks: `tstzrange` GiST (`head.sql:7258`), `simplified jsonb` (`head.sql:2891`).

**Time.** Timeline buckets are `date_trunc` + `GROUP BY` over `photo_state`
(`src/db/queries/library_filter/time.py:128-136`), and event days come from `src/db/repos/library_event_reads.py:186-191`.
Both are served by `ix_photo_state_taken (project_id, taken_local DESC, photo_key DESC)` (`head.sql:7573`).
The one BRIN index is `ix_photos_created_brin` (`head.sql:7587`).

**Graph.** Bounded `WITH RECURSIVE` walks over primary keys:
- merge chains (`library_people_reads.py:96-103`, `library_photo_reads.py:120-125`, both capped by `MERGE_CHAIN_MAX`)
- keyword subtrees (`library_keywords.py:40`, `entities.py:30`)
- erasure closure (`erasure.py:612,683`)
- class trees (`label_op_reads.py:32`)

**Jobs.** Celery beat (`src/tasks/beat_schedule.py`, applied in `src/tasks/app.py:16,34`). Leases and OCC
live in Postgres.

**Big append-only tables.** `claims` (`head.sql:1206-1239`, insert-tuned autovacuum, no retention) and
`events` (`head.sql:2088-2099`, payload ≤ 7000 bytes). Retention on `events` is a batched
`DELETE … WHERE created_at < now() - age` (`src/db/repos/events.py:221-232`) through `ix_events_created`.
No table is partitioned.

**Maintenance.** Per-table fillfactor and autovacuum on the hot state tables (`head.sql:986,2629,2754,
3425,3748…`).

**Monitoring.** None in the database. There is no `pg_stat_statements` and no preload.

---

## 2. Candidates

### pg_stat_statements + auto_explain: ADOPT SOON
- Docs: https://www.postgresql.org/docs/18/pgstatstatements.html, https://www.postgresql.org/docs/18/auto-explain.html.
  Both are contrib, already in our image, PostgreSQL licence.
- What changes: `docker-compose.yml:604-616` gains
  `-c shared_preload_libraries=pg_stat_statements,auto_explain` (plus `vchord` if the vchord study adopts it),
  `-c auto_explain.log_min_duration=500ms` (an initial value; tune), and `-c track_io_timing=on`.
  One `CREATE EXTENSION pg_stat_statements` is added next to the others (`head.sql`, `src/db/roles.py:161`).
- Gain: it covers the gap the plan tests (`tests/db/*_plans.py`) cannot. It records the real calls,
  mean/max time and rows of every statement in production, including the f-string-built filter
  statements. Overhead per the docs is small. Keep `auto_explain.log_analyze` off, because ANALYZE timing
  is the expensive part.
- Cost: one restart. The privilege needed to read other roles' query text is `pg_read_all_stats`
  (grant it to the monitoring role only).

### unaccent search config: ADOPT SOON
- Docs: https://www.postgresql.org/docs/18/unaccent.html ("unaccent as a text search dictionary").
  Contrib, PostgreSQL licence.
- What changes:
  - Create `CREATE TEXT SEARCH CONFIGURATION op_simple (COPY = simple); ALTER … ALTER MAPPING FOR
    hword, hword_part, word WITH unaccent, simple;`.
  - Swap `'simple'` for `'op_simple'` in `search_copy.py:33`, `library_search_reads.py:37-38`,
    `core_reads.py:78-79,116-117`, and the domain mirror `src/domain/text_query.py`.
  - Rebuild `photo_search`. It is derived and has one writer, so the rebuild is a re-run of `refresh`.
- Gain: a correctness gain for accented names, places and captions. It keeps the "no stemming, names
  and plates as written" rule in the `search_copy.py` docstring. The region-text path already folds
  accents in Python (`region_text.py:37`), so the two search paths become consistent.
- Cost: none in the image. The plan test for `ix_photo_search_doc` must be re-run.

### pg_textsearch (BM25): MEASURE FIRST
- Repo: https://github.com/timescale/pg_textsearch. v1.6.0, PG 17/18/19, PostgreSQL licence, PGDG
  `postgresql-18-pg-textsearch` 1.6.0. GA notice: https://www.postgresql.org/about/news/pg_textsearch-v10-3264/.
- What changes: `CREATE INDEX … USING bm25(…)` on the search text. `ORDER BY ts_rank_cd(...)`
  (`library_search_reads.py:38`) and `ts_rank(…,32)` (`core_reads.py:90-106`) become `ORDER BY doc_text <@> to_bm25query(…)`.
- Caveats from its README:
  - It needs `shared_preload_libraries`.
  - The index works on text, not on our stored `tsvector`, so `photo_search` would need a text column.
  - With RLS, corpus statistics include hidden rows. Our per-project isolation would leak IDF across
    projects unless the index is partial per project or the table is partitioned by project.
  - Other filters are post-filters after scoring, and `photo_state` view conjuncts are joined in.
- Bench row to run: **retrieval quality and latency on COCO captions plus OCR text, 100k and 1M
  photos.** Compare `ts_rank_cd` against BM25 on nDCG@10 and p95 latency, with the `simple`/`op_simple`
  config. Adopt only if ranking quality improves measurably. Our docs are short (title, caption,
  keywords, OCR), so BM25 length normalisation may matter less than it does for articles.

### ParadeDB pg_search: NO (for now)
- https://www.paradedb.com/docs/operate/deploy/self-hosted/extension.md: v0.27.1, PG 15+ including 18,
  trixie `.deb` on GitHub releases, needs a preload and pgvector. AGPL-3.0 (compatible with us).
- Why not: it is a second search engine inside Postgres (Tantivy + DataFusion), it is not in PGDG,
  and it is much bigger than `pg_textsearch` for the same BM25 need. Revisit only if the BM25 bench
  shows `pg_textsearch` falls short on facets or aggregations.

### pg_bigm: LATER
- https://github.com/pgbigm/pg_bigm: 1.2-20250903, PG18 supported, PostgreSQL licence. Not in PGDG;
  packaged by Pigsty or built from source.
- It would help only 1- and 2-character queries (CJK OCR), where `pg_trgm` needs 3 characters. Pick it
  up if OCR of CJK scripts enters scope.

### PostGIS: LATER (the map / video-on-map chapter)
- https://postgis.net/ (GPL-2.0-or-later), PGDG `postgresql-18-postgis-3` 3.7.0.
- What it would replace:
  - `library_places.py:51-90`: `geography` k-NN (`<->` on geography is spheroidal and handles the
    antimeridian). `ST_Subdivide` on `geo_country_shapes.outline` turns the vertex-heavy
    `polygon @> point` test into small GiST-indexed pieces.
  - `photo_reads.py:459-478`: `ST_AsMVT` vector tiles if the map moves to tiles.
  - `media_tracks.simplified` (`head.sql:2891`): `ST_Simplify` in the database instead of in code.
- Why later: the current built-in types answer correctly for today's features, and every geo path
  has a plan test. PostGIS pulls GEOS, PROJ and GDAL into the image (several hundred MB; measure with
  a build before deciding). Decide with the map/tracks chapter, not before.

### h3-pg: NO (plain tile key first)
- https://github.com/zachasme/h3-pg (Apache-2.0), PGDG 4.2.3.
- A stored H3 cell plus `h3_cell_to_parent` would make the map clusters index-only. But the map is
  web-mercator tiles, and a stored tile key does the same with no extension (see §3.4).

### cube + earthdistance: NO
- https://www.postgresql.org/docs/18/earthdistance.html. Immich uses them
  (`immich/server/src/schema/migrations/1744910873969-InitialMigration.ts` creates `cube`,
  `earthdistance`, `pg_trgm`, `unaccent`, `uuid-ossp` and the vector extension).
- For us, the GiST `point` k-NN plus great-circle re-rank already gives the right town. No gain.

### Apache AGE: NO
- https://github.com/apache/age (Apache-2.0). PG18 releases: 1.7.0 (Jan 2026) and 1.8.0. PGDG still
  ships `1.8.0~rc0`.
- All our graph walks are short and bounded, primary-key recursive CTEs (§1). Cypher would add a
  second query language and a graph copy of data we already hold relationally.

### pg_partman: LATER; TimescaleDB: NO
- pg_partman: https://github.com/pgpartman/pg_partman (PostgreSQL licence), PGDG 5.5.1. It adds value
  only when several tables need rolling time partitions. Today only `events` has time-based retention,
  and native partitioning plus a small Celery beat task covers that (§3.5).
- TimescaleDB: https://github.com/timescale/timescaledb. The core is Apache-2.0. Compression, continuous
  aggregates and retention policies are TSL (source-available, not OSI). PGDG ships the `+dfsg`
  Apache-only build. Our time queries are cheap `date_trunc` groups on an indexed column, so there is no
  workload for it.

### pg_cron: NO
- https://github.com/citusdata/pg_cron (PostgreSQL licence), PGDG 1.6.8.
- `src/tasks/beat_schedule.py` already schedules every periodic job, with `expires` and job leases. A
  second scheduler inside the database would split the job inventory and its observability.

### pg_repack / pg_squeeze: LATER (operator runbook)
- pg_repack https://github.com/reorg/pg_repack (BSD-3), PGDG 1.5.3. pg_squeeze
  https://github.com/cybertec-postgresql/pg_squeeze, PGDG 1.9.6.
- They rebuild bloated tables online. Use them only if `pgstattuple` (contrib) shows bloat on
  `box_state`, `item_state` or `jobs` after a soak. The fillfactor and autovacuum settings there were
  chosen to prevent bloat. A `.deb` can be added to the image later without touching data.

### hypopg: NO (product image); optional in the test image
- https://github.com/HypoPG/hypopg (PostgreSQL licence), PGDG 1.4.5.
- It lets a plan test ask "would this index be used" without building it. That makes it a dev tool,
  not a product dependency.

---

## 3. Query and storage improvements without a new extension

Each item needs a plan test, per the database rules ("an index and a query-plan test for every
query").

### 3.1 Composite GIN for word search (btree_gin is already installed): ADOPT SOON
- Before: `ix_photo_search_doc ON photo_search USING gin (doc)` (`head.sql:7517`). Queries filter
  `ps.project_id = :project` after the GIN match (`core_reads.py:93,105`; `library_search_reads.py:37`
  through `photo_state` conjuncts). With several projects, a common word returns other projects' rows,
  which RLS and the filter then discard.
- After: `gin (project_id, doc)` (the same pattern as `ix_item_box_text_trgm`, `head.sql:7972`).
  Drop the plain one in the same migration.
- Files: the migration and `head.sql`. The queries stay the same.

### 3.2 Trigram index for place suggestions: MEASURE FIRST
- Before: `geo_places g WHERE (g.ascii_name ILIKE :p OR g.name ILIKE :p) AND EXISTS(photo_places…)`
  (`library_search_reads.py:110-116`) and `admin1_name ILIKE` (:118-124). There is no text index on
  roughly 200k rows, and these run on every keystroke.
- After: `gin (name gin_trgm_ops)`, `gin (ascii_name gin_trgm_ops)` and `gin (admin1_name gin_trgm_ops)`
  (pg_trgm supports `LIKE`/`ILIKE`: https://www.postgresql.org/docs/18/pgtrgm.html#PGTRGM-INDEX).
  Alternatively, drive the query from `photo_places` (only the places the project has) and keep no
  index. Measure both with a plan test.
- The `entity_state` suggestions (:56-90) are per project and walked in `ix_entity_state_list` order.
  Leave them unless a large-library plan shows a scan.

### 3.3 One `to_tsvector` per OCR line: small, ADOPT with 3.1
- Before: `core_reads.py:116-117` computes `to_tsvector('simple', tl.text)` twice per line (once in
  WHERE, once in ORDER BY).
- After: `CROSS JOIN LATERAL (SELECT to_tsvector(…) AS v) l` and use `l.v` in both places. The output
  is the same and the query is simpler. It is bounded by the page keys either way.

### 3.4 Stored map tile key: MEASURE FIRST
- Before: `photo_reads.py:473-475` computes the tile x/y with `ln/tan/cos/radians` for every located
  photo in the viewport and then aggregates. At world zoom that is every located photo of the library,
  on every pan.
- After: add a stored column on `photo_state` / `photo_capture` holding the interleaved web-mercator
  tile key at a fixed maximum zoom (for example z=20). It is maintained by the `photo_state` writer that
  already writes `lat/lon`. Index it as `(project_id, tile_key)`. Cell at zoom z is
  `tile_key >> (2*(20-z))`, and the `GROUP BY` can then use the index. The viewport becomes a key-range
  union instead of `point <@ box`.
  - PG18 virtual generated columns cannot be indexed, so the column must be `STORED`
    (https://www.postgresql.org/docs/18/ddl-generated-columns.html).
- Bench row: **map grid p95 at zooms 2/8/14 on 500k located photos.** Compare the current statement
  with the tile key.

### 3.5 Partition `events` by month: LATER (after a measurement)
- Before: retention is a batched DELETE loop (`events.py:221-232`) through `ix_events_created`. That
  produces dead tuples and needs a vacuum on a busy append table.
- After: `PARTITION BY RANGE (created_at)` monthly. Retention becomes `DROP`/`DETACH PARTITION`, and
  partitions are created ahead by the existing beat reaper.
  - The primary key must include `created_at`.
  - The cursor index `(project_id, xid, id)` (`head.sql:6838`) becomes a partitioned index.
  - Docs: https://www.postgresql.org/docs/18/ddl-partitioning.html.
- Measure the events insert rate and DELETE cost in a soak first. At a few million rows the DELETE
  loop is fine.
- `claims` has no retention, so do not partition it.

### 3.6 Server settings missing from the production compose: ADOPT SOON (values by measurement)
`docker-compose.yml:604-616` sets none of the following. The vector bench compose already sets them
(`docker/bench/vectordb/compose.yml:63-65`).
- `maintenance_work_mem` and `max_parallel_maintenance_workers`: pgvector's README says HNSW build
  speed depends on these, and builds are far slower when the graph does not fit.
- `effective_cache_size`.
- `max_wal_size`: Immich ships 5GB in `postgresql.ssd.conf`. Ours is the 1GB default, which means
  frequent checkpoints during ingest.
- `wal_compression`.
- `work_mem`.

Expose them as `OP_PG_*` variables like `OP_PG_SHARED_BUFFERS`. Bench row: **ingest 100k plus an HNSW
rebuild, defaults vs tuned.**

### 3.7 TOAST compression lz4: MEASURE FIRST
- `default_toast_compression=lz4` (https://www.postgresql.org/docs/18/runtime-config-client.html) for
  the jsonb columns `claims.payload`, `events.payload` and `media_tracks.simplified`. The Debian build
  has lz4. It only affects newly written values.
- Bench row: storage size and write time of a 100k ingest (the existing `storage_sizing_and_ingest_baselines.md` method).

### 3.8 Already right, leave as is
- The timeline/event-day buckets are served by `ix_photo_state_taken`.
- The `txt.*` trigram indexes are already composite with `project_id`.
- The merge-chain CTEs are bounded and keyed on primary keys.
- `ix_photos_created_brin` is the right index for an append-ordered column.

---

## 4. What this means for the image

- **Now (ADOPT SOON):** no image change. `pg_stat_statements`, `auto_explain` and `unaccent` are contrib
  and already ship in `pgvector/pgvector:0.8.7-pg18-trixie`. The change is compose flags plus a
  migration.
- **If any extension that is not in contrib is chosen** (`vchord`, `pg_textsearch`, later PostGIS),
  use one recipe. It is the one Immich uses (https://github.com/immich-app/base-images/blob/main/postgres/Dockerfile:
  `FROM pgvector/pgvector:<tag>-pg<major>` plus the VectorChord `.deb` from GitHub releases, with
  `shared_preload_libraries = 'vchord.so'` in its `postgresql.ssd.conf`):

  ```dockerfile
  FROM pgvector/pgvector:0.8.7-pg18-trixie@sha256:<pinned>
  # PGDG is already configured in the base image; pin exact versions
  RUN apt-get update && apt-get install -y --no-install-recommends \
        postgresql-18-pg-textsearch=1.6.0-1.pgdg13+1 \
      && rm -rf /var/lib/apt/lists/*
  # VectorChord is not in PGDG: its release .deb, checksum-verified (see the vchord study)
  ```

  - Use `docker/postgres/Dockerfile`, published as `davidamacey/openprocessor-postgres:<pg>-<pgvector>-<vchord>`,
    Trivy-scanned and non-root as the official image already is.
  - Set `shared_preload_libraries` once on the compose command line. The final list would be
    `vchord,pg_textsearch,pg_stat_statements,auto_explain` (only the ones adopted).
  - Avoid `paradedb/paradedb` and `postgis/postgis` as bases. Each carries only part of the set, and a
    PGDG package on our base is simpler to pin.
- **PostGIS later:** the same Dockerfile plus `postgresql-18-postgis-3`. Measure the image-size delta at
  that point.

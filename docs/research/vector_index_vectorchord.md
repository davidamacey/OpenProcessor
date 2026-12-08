# VectorChord as the vector index: sources, our numbers, and what a switch changes

Owner direction 27 Nov 2026: researched for many-vector libraries with no per-machine size limit; adoption waits for the gate B arm at 1M/10M/100M (section 10.5).

**Decision: adopted, lane c-vchord (5 Dec 2026, owner decision re-confirmed).** Every space's index is a
`vchordrq` index of the maintained fork pgsty/vchord 1.5.0 on the product's own image (`docker/postgres`):
`halfvec_cosine_ops`, `residual_quantization`, `rerank_in_table`, `spherical_centroids`, lists by Immich's rule
from the row count, probes a share of the lists (`OP_VECTOR_PROBES_PERCENT`, default 12.5), a prefiltered
subplan for the middle filter path, a `relist` run when a space outgrows its lists, and revision
`0054_vchord_indexes` for installed libraries. The bars of section 10.5 are measured by
`scripts/bench/vectordb/vchord_product.py` on real vectors of both encoders in the wave; its result tunes the
defaults (section 3's 957k round is the starting evidence).

| Field | Value |
|---|---|
| Date | 2026-11-26 (sources read that day; dates of each source below) |
| Kind | literature and source review plus a re-read of our first-round measurements; nothing was run for this note |
| Code read | `int/ch6` at `28befe3eb` (`src/db/vector_ddl.py`, `src/services/vector_index/`, `src/db/repos/vector_search.py`, `src/db/roles.py`, `docker-compose.yml`) |
| Our numbers | gate B first round, 2026-11-14, 957,196 public COCO vectors (PE, 1,024 dimensions), shared host: Xeon E5-2680 v3 (Haswell, AVX2, no AVX-512), 48 threads, 503 GB RAM; one repetition. Raw rows: `artifacts_local/speed_1113/vector_store/results/step3/{pgvector,vchord}.jsonl`; tables: `artifacts_local/plan_hub/reference/ch2_storage/results/vector_store__results.md` sections 3a to 3e |
| Decision it feeds | [15_storage_plan.md](../design/v070_rebuild/15_storage_plan.md) section 7, gate B |

"Vendor" marks a figure published by the project's makers (TensorChord, or PGSTY for the fork).
"Ours" marks our measurement. "Derived" marks arithmetic on a number, not a measurement.

## 1. What it is

- A PostgreSQL extension written in Rust (pgrx) that adds two index access methods on pgvector's
  types: `vchordrq` (IVF lists plus RaBitQ-quantised codes, reranked with the full vectors) and
  `vchordg` (a disk-oriented graph index, DiskANN-style, RaBitQ codes; the docs say "This feature is
  in preview"). It needs pgvector: `vchord.control` has `requires = 'vector'` and
  `superuser = true`, the library must be in `shared_preload_libraries`, and it is installed with
  `CREATE EXTENSION vchord CASCADE` ([TensorChord README](https://github.com/tensorchord/VectorChord),
  [vchord.control](https://github.com/tensorchord/VectorChord/blob/main/vchord.control)).
- It uses pgvector's operators (`<->`, `<#>`, `<=>`) and has operator classes for `vector`, `halfvec`
  and its own `rabitq8`/`rabitq4` types, including `halfvec_cosine_ops`
  ([Indexing](https://vchord.pgsty.com/docs/vchord/usage/indexing/), page modified 2026-11-24).
- The index pages are WAL-logged through PostgreSQL's generic WAL (`GenericXLogStart` /
  `GenericXLogFinish` in [`src/index/storage.rs`](https://github.com/tensorchord/VectorChord/blob/main/src/index/storage.rs)),
  so physical replicas and point-in-time recovery carry the index. A secondary site claims "no
  WAL-based index"; the source says otherwise (that claim fits its predecessor pgvecto.rs, not checked).

### 1.1 Who maintains it (changed in November 2026)

| | TensorChord `tensorchord/VectorChord` | PGSTY fork `pgsty/vchord` |
|---|---|---|
| Latest release | 1.1.1, 2026-02-28 (1.1.0 2026-02-11, 1.0.0 2025-11-12) | 1.5.0, 2026-11-24 (1.2.0 2026-11-05, 1.3.0 2026-11-10) |
| Last commit on `main` | 2026-04-23 | 2026-11-24 |
| Status | "This repo isn't actively maintained anymore, so https://github.com/pgsty/vchord is where VectorChord development continues ... Immich will use this repo going forward" (an Immich maintainer, [issue #464](https://github.com/tensorchord/VectorChord/issues/464), 2026-11-21; "a drop-in replacement with no code changes needed") | created 2026-11-02; "the first release of the PGSTY-maintained vchord, based on VectorChord 1.1.1" ([1.2.0 notes](https://github.com/pgsty/vchord/releases/tag/1.2.0)); the same Immich maintainer commits to it |
| Licence | AGPLv3 **or** Elastic License v2, user's choice ([LICENSE](https://github.com/tensorchord/VectorChord/blob/main/LICENSE)); commercial terms by e-mail | AGPL-3.0 only ([LICENSE](https://github.com/pgsty/vchord/blob/main/LICENSE), 1.2.0 notes: "distributed under AGPL-3.0-only") |
| PostgreSQL | 1.1.x ships `.deb` for 14 to 18 | 1.5.0: 15 to 19, x86_64 and aarch64 `.deb`/`.zip` with `.sha256` files ([README](https://github.com/pgsty/vchord)) |
| Docker image | `tensorchord/vchord-postgres:pg18-v1.1.1`; it ships PostgreSQL 18.3, behind the November security release ([issue #484](https://github.com/tensorchord/VectorChord/issues/484), 2026-11-15) | none yet: the docs mark the TensorChord images "Obsolete — pending updates" ([Installation](https://vchord.pgsty.com/docs/vchord/getting-started/installation/)) |
| Index format | | 1.2.0 to 1.5.0 read older indexes in place; 1.4.0 adds a keyed format (`1003`) for indexes with filter-key columns ([1.4.0](https://github.com/pgsty/vchord/blob/main/docs/release-notes/1.4.0.md), [1.5.0](https://github.com/pgsty/vchord/blob/main/docs/release-notes/1.5.0.md)) |

Features only in the fork: filter-key columns inside a `vchordrq` index with equality, range and
NULL conditions, and probe expansion when a pushed-down key runs out of candidates (1.4.0);
prefilter of nonvolatile `EXISTS` / `IN (SELECT ...)` subplans (1.5.0); a fix for `halfvec`
indexes built on CPUs with FP16 SIMD (1.2.0: recall fell to 0.13 on large-magnitude values; our host
has no AVX-512, and unit vectors are small-magnitude).

## 2. The owner's summary, checked

| Claim | Verdict | Source |
|---|---|---|
| A PostgreSQL extension in Rust | true | README, `Cargo.toml` |
| IVF plus RaBitQ quantisation | true for `vchordrq`; `vchordg` is a graph, in preview | Indexing, Graph Index docs |
| Disk-friendly | vendor only. By default the index stores the full vectors as well as the codes: ours, 957k float32 vectors, index 5.44 GB against pgvector HNSW on `halfvec` 2.61 GB. With `rerank_in_table = true` the index is 0.204 GB (ours), the docs warn "query latency will increase significantly" ([Rerank in Table](https://vchord.pgsty.com/docs/vchord/usage/rerank-in-table/)); ours at 957k on a warm cache: 0.997 recall at 8.1 ms against 0.996 at 8.7 ms without it | ours; docs |
| Hundreds of millions to 1B vectors on one machine | vendor only. 100M × 768 on a 4 vCPU / 32 GB / 937 GB SSD machine: 16.2 QPS single-thread at recall@10 0.95 (tested 2024-12-05); LAION 100M × 768 built in 18 min, 6 GiB peak memory, 120 QPS at 0.949 (16 vCPU, 128 GiB); DEEP 1B is **96 dimensions**, built in 107 min, 64 GiB peak, 68 QPS at 0.951. No independent 100M+ check found except section 4 | [Performance](https://vchord.pgsty.com/docs/vchord/benchmark/performance/), [Partitioning Tuning](https://vchord.pgsty.com/docs/vchord/usage/partitioning-tuning/) |
| Low RAM | vendor only for serving. Our build peaks (22.65 GB vs 37.42 GB) are cgroup peaks dominated by page cache and the 24 GB `shared_buffers` (anonymous memory 38 MB and 30 MB): they do **not** show the RAM either needs | ours (`mem_peak`, `anon`, `file` in the build rows) |
| Faster builds than HNSW | true at 957k: 206 CPU-s against 1,914 CPU-s for pgvector HNSW (9.3×, ours). Vendor: 16× on GIST 1M | ours; [vs pgvector](https://vchord.pgsty.com/docs/vchord/benchmark/pgvector/) |
| Faster inserts than HNSW | vendor only: 1,565 inserts/s against 246 (pgvector) on LAION 5M; "14 times" on GIST 1M; not measured by us | [vs pgvectorscale](https://vchord.pgsty.com/docs/vchord/benchmark/pgvectorscale/) |
| Better filtered search | **not shown on our data.** At a 0.26 % filter (filter columns in the vector row, prefilter on): 0.996 recall at 40.9 ms needed 256 probes, pgvector 0.997 at 35.2 ms; Milvus 0.997 at 8.0 ms, Qdrant 1.000 at 4.8 ms (ours, one repetition, mean ms on a shared host). Vendor: prefilter about +200 % QPS at 1 % selectivity, +5 % at 10 % (LAION 5M) | ours; [Prefilter](https://vchord.pgsty.com/docs/vchord/usage/prefilter/) |
| Reuses pgvector types and operators | true (requires pgvector; Immich: pgvector `>= 0.7, < 0.9`, so 0.8.7 fits) | README; [Immich standalone Postgres](https://github.com/immich-app/immich/blob/main/docs/docs/administration/postgres-standalone.md) |
| Licence AGPLv3 / commercial | TensorChord: AGPLv3 or ELv2 (ELv2 is source-available, not open source), commercial by inquiry. The maintained fork: AGPL-3.0 only | LICENSE files |
| Milvus wins only for sharding, very high QPS, GPU search, Apache licence | mostly; but on our data Milvus and Qdrant were also 5 to 8× faster on the selective filter, because they hold the filter fields in the vector record (an update cost we have not measured). Read scaling for PostgreSQL is replicas: the vendor reached 10,000 QPS with 2 replicas at 100M ([Scalability](https://vchord.pgsty.com/docs/vchord/admin/scalability/)) | ours; vendor |

## 3. Our first round at 957,196 vectors (ours)

Settings: pgvector 0.8.x HNSW m 16, ef_construction 128, `halfvec`; VectorChord 1.1.1 `vchordrq` on a
**float32** column, `residual_quantization = true`, `lists = [1024]`, `spherical_centroids = true`,
`build_threads = 6`, epsilon 1.9; same PostgreSQL 18 settings. Recall@10 against exact float32 top-10.

| | pgvector HNSW (`halfvec`) | `vchordrq` (float32) | `vchordrq`, rerank in table |
|---|---|---|---|
| Table + index on disk | 2.73 + 2.61 GB | 5.37 + 5.44 GB | 5.37 + 0.204 GB |
| Index build | 1,914 CPU-s | 206 CPU-s | 175 CPU-s |
| Image query, no filter | 0.987 / 5.2 ms (ef 160); 0.992 / 13.4 ms (ef 640) | 0.988 / 4.7 ms (32 probes); 0.996 / 8.7 ms (64) | 0.997 / 8.1 ms (64) |
| Image query, 0.26 % filter | 0.997 / 35.2 ms (ef 40) | 0.949 / 18.2 ms (64); 0.996 / 40.9 ms (256) | 0.996 / 37.3 ms (256) |
| Text query, no filter | 0.959 / 8.9 ms (ef 320); 0.983 / 19.5 ms (ef 1000) | 0.978 / 34.3 ms (256); 0.985 / 56.6 ms (512) | 0.986 / 57.9 ms (512) |

Not measured for VectorChord: latency percentiles and concurrency, inserts while searching, update
cost, restart, bulk read, `halfvec` column. The `halfvec` column matters: our table and the
float32 table differ 2× in size, and rerank reads them.

Derived sizes for 1,024-dimension `halfvec` (linear in rows, from the bytes per row above):

| Rows | pgvector table + HNSW index | `halfvec` table + `vchordrq` codes only (rerank in table) | `halfvec` table + default `vchordrq` index |
|---|---|---|---|
| 10M | 28.5 + 27.3 = 55.8 GB | 28.5 + 2.1 GB | 28.5 + about 23 GB (estimate: 2 KB vector + codes per row; unmeasured) |
| 100M | 285 + 273 = 558 GB | 285 + 21 GB | 285 + about 230 GB |

## 4. Independent benchmarks

- **Ours** (section 3): the only one at our dimension, filter shape and recall target.
- **Sean Pedersen, 2025-10-08** ([post](https://seanpedersen.github.io/posts/vector-databases/)):
  100K vectors (CLIP Matryoshka, 1,024/512/256 dimensions), no versions or hardware stated, no
  pgvector HNSW row, no filtered run. `vchordrq` 96 to 97 % recall@100 at 18 to 25 ms at 1,024
  dimensions; pgvectorscale DiskANN builds 13× slower. Conclusion "VectorChord is a good choice"
  (pre-filtering, defaults). Too small to inform 10M+.
- **UBASE paper (ByteDance), arXiv 2608.30607 v3, 2026-10-16** ([HTML](https://arxiv.org/html/2608.30607v3)):
  baselines Milvus 2.5, Elasticsearch 8.18, PostgreSQL 17 + VectorChord 1.0, "comparable resource
  budgets", Xeon Platinum 8457C. 100M × 2,048 in memory at about 90 % recall@10: PostgreSQL +
  VectorChord 3,929 QPS, Milvus 2,262; on disk only: PostgreSQL 13 QPS, Milvus 40. Cohere 113M ×
  1,024: UBASE 3.5× PostgreSQL and 11.7× Milvus. Third party, but the authors' own system is the
  winner; recall 90 % is below our bar.
- VectorDBBench supports a VectorChord client; its published standard results do not include it
  ([README](https://github.com/zilliztech/VectorDBBench)). No ann-benchmarks entry found.
- Vendor numbers were measured on AVX-512 class CPUs where stated; our host is AVX2 only, so expect
  different ratios.

## 5. How Immich uses it (extends `artifacts_local/plan_hub/research/immich_study_2026-11-26.md` 3.1)

Read at Immich v3.4.2 (2026-11-18):

- **Image.** The shipped compose still pins `ghcr.io/immich-app/postgres:14-vectorchord0.4.3-pgvectors0.2.0`
  (`docker/docker-compose.yml`). The image repo builds PostgreSQL 14 to 18 images as
  `FROM pgvector/pgvector:<0.8.7>-pg<major>` plus TensorChord's `.deb` for VectorChord 1.1.1
  ([immich-app/base-images `postgres/Dockerfile`, `versions.yaml`](https://github.com/immich-app/base-images/tree/main/postgres)),
  with an `-upgrade` variant that upgrades the major on start. Accepted range: VectorChord
  `>= 0.3, < 2`, PostgreSQL `>= 14` (`server/src/constants.ts`).
- **Index** (`server/src/utils/database.ts` `vectorIndexQuery`): `vchordrq (embedding vector_cosine_ops)`
  on float32 `vector`, `residual_quantization = false`, `lists = [n]`, `spherical_centroids = true`,
  `build_threads = 4`, `sampling_factor = 1024`. pgvector HNSW (m 16, ef_construction 300) stays as
  the fallback extension.
- **Lists by row count** (`server/src/repositories/database.repository.ts` `targetListCount`): 1 list
  below 128,000 rows; below 2,048,000 the next power of two above rows/1,000; above it
  `2^(bit length of sqrt(rows) + 1)`. So 1M rows → 1,024, 10M → 8,192, 100M → 32,768. The docs
  advise more: N/500 below 2M, 4√N to 8√N from 2M to 50M (12,649 to 25,298 at 10M), 8√N to 16√N above.
- **Probes**: `ceil(lists / 8)`, set with `SET LOCAL vchordrq.probes` in each search transaction
  (`search.repository.ts`); `ALTER DATABASE ... SET vchordrq.probes = 1` as the default.
- **Reindex job**: at start, `reindexVectorsIfNeeded` reads `lists` from `pg_indexes.indexdef` and
  rebuilds (drop and create in one transaction) when the target list count for the current row
  count differs, with a slack factor of 1.2 so a count near a boundary does not flap. It calls
  `vchordrq_prewarm` on the indexes. A user updating VectorChord runs `ALTER EXTENSION vchord UPDATE`
  and `REINDEX` by hand (standalone Postgres docs).
- **pgvecto.rs** support was removed in v3.0; the automatic migration re-embeds nothing, it re-creates
  the indexes from the stored vectors.

## 6. Milvus, for the record

Apache-2.0 ([repo](https://github.com/milvus-io/milvus)), latest v3.0.6 (2026-11-11). A separate
service set: coordinator, streaming, query and data nodes, etcd, object storage (MinIO or S3) and a
WAL layer ([architecture](https://milvus.io/docs/architecture_overview.md)); DiskANN wants NVMe
([disk index](https://milvus.io/docs/disk_index.md)); GPU indexes include CAGRA, which can be built on
GPU and searched on CPU ([GPU_CAGRA](https://milvus.io/docs/gpu-cagra.md)). Ours at 957k: 0.997 at
8.0 ms on the 0.26 % filter, 1,320 CPU-s build, 11.93 GB local plus 51.42 GB in MinIO (unexplained).
Its filters need the filter fields copied into the collection, the cost plan 15 rule R6 avoids.

## 7. Licence verdict

OpenProcessor is AGPL-3.0-or-later (`pyproject.toml`). Shipping a container image that contains
vchord is compatible:

- With the fork, vchord is AGPL-3.0-only; with TensorChord's builds we elect the AGPLv3 option (ELv2
  is not needed and would add its service restrictions). An "or later" work and a "v3 only" part
  combine under AGPL-3.0.
- Conveying the image is conveying object code (AGPL section 6): ship or offer the corresponding
  source of the exact vchord version (the upstream tag plus our Dockerfile; any patch we make),
  keep the licence notices, and add vchord to `ATTRIBUTION.md` beside pgvector (PostgreSQL License).
  Section 13 (network users get the source) binds us only if we modify vchord.
- This is a reading of the licence texts, not legal advice.

## 8. Operations

- **PostgreSQL 18**: supported by TensorChord 1.1.x and by the fork (15 to 19).
- **Image**: no maintained upstream image. Do what Immich does: build `FROM` the pinned
  `pgvector/pgvector:0.8.7-pg18-trixie` digest and install the fork's
  `postgresql-18-vchord_<ver>-1_<arch>.deb` after checking its `.sha256` (built on Ubuntu 22.04,
  needs glibc 2.35+; trixie has 2.41). The TensorChord image is not an option: it is unmaintained and
  behind on PostgreSQL security fixes.
- **Extension version upgrades**: install the new package, restart, `ALTER EXTENSION vchord UPDATE`
  per database; the fork keeps index formats readable from 0.5.3 on, and asks for `REINDEX` only for
  named bugs; a downgrade after 1.4.0 keyed indexes needs a catalog restore (1.4.0 notes).
- **Backups and replicas**: index WAL-logged (section 1); `pg_dump` stores the `CREATE INDEX`, so a
  restore rebuilds it (time grows with rows).
- **IVF lists are fixed at build.** New rows join the nearest existing list; as a space grows the
  lists should be rebuilt for the new size (Immich does this by row count). Deletes leave pages that
  `REINDEX INDEX CONCURRENTLY` reclaims, plain `VACUUM` does not (Indexing docs).
- **Recall monitoring in the database**: `vchordrq_evaluate_query_recall(query, exact_search => true)`
  and opt-in query sampling (`vchordrq.query_sampling_*`, sampled vectors visible only to superuser
  or `pg_read_all_stats`) ([Measure Recall](https://vchord.pgsty.com/docs/vchord/usage/measure-recall/)).
- **External build**: centroids can be computed outside PostgreSQL (any k-means, GPU included) and
  passed as a schema-qualified table; the centroid table's column must be `vector`, `halfvec` "not
  yet supported" ([External Build](https://vchord.pgsty.com/docs/vchord/usage/external-build/)).
- **Order**: results come back approximately ordered (epsilon); `halfvec_cosine_ops` can swap rows
  whose distances differ by about 0.0001; re-sort when strict order matters (Indexing docs).

## 9. Risks

1. **Governance.** The original project stopped; the fork is three weeks old, mainly one maintainer
   plus Immich's, four releases in three weeks, no image. Immich adopting it is the strongest signal
   of durability; a pin per release and our own image limit the exposure.
2. **Filtered search is the open question for us**, not raw speed: our filters live in other tables
   (section 10.3), and the fork's filter keys only help for columns inside the index.
3. **IVF on synthetic vectors**: the 10M bench row (`scripts/bench/final/vectors_10m.py`) uses
   synthetic vectors made from a real base. k-means lists on synthetic data can make IVF look better
   or worse than on real data; a recall or latency claim for `vchordrq` needs a real or public set.
4. `vchordg` is preview; the fork's graph VACUUM fixes in 1.3.0 and 1.5.0 show it is still moving.
5. A managed PostgreSQL offering must list the extension (it needs `shared_preload_libraries` and a
   superuser); not checked per provider.
6. Side finding: issue #484 cites CVE-2026-6460, fixed in PostgreSQL 18.7. Our pinned
   `pgvector/pgvector:0.8.7-pg18-trixie` digest was built 2026-11-12 (01_package_pins.md); whether
   it holds 18.7 was not checked here.

## 10. What it would change in OpenProcessor

No install runs this code yet (owner, 2026-11-27), so a switch is a direct code change: no upgrade
path, no period with both index types, no compatibility code.

### 10.1 Image, extension, installer, compose

- New `docker/postgres/Dockerfile`: `FROM pgvector/pgvector:0.8.7-pg18-trixie@<digest>`, install the
  fork's `.deb` for the target arch after a `sha256sum -c`, nothing else (no build tools in the
  image). Pin it in `docs/design/v070_rebuild/01_package_pins.md`; publish it with the release
  images; Trivy scan as for the others.
- `docker-compose.yml` service `postgres`: the new image, and `-c shared_preload_libraries=vchord`
  in `command:`. The same image in `docker/test/compose.yml`, `tests/fixtures/postgres.py`
  (`POSTGRES_IMAGE`), `engine/crates/op_db/src/testing.rs` (`POSTGRES_IMAGE`) and the CI service in
  `.github/workflows/ci.yml` (a CI service container cannot build, so the image must be published
  first or CI starts PostgreSQL as a step after building it).
- `src/db/roles.py` `_REQUIRED_EXTENSIONS`: add `('vchord', 'the vector indexes')` after `vector`;
  the bootstrap already runs as the superuser the control file asks for. The bootstrap check in
  `src/db/migrations/schema_0010/security.py` names `vchord` beside `vector` (no install exists,
  so the check is edited in place), and `contracts/json/fold_oracle/0010_storage_record.sql` is
  regenerated.
- The installer needs no new step: it starts the compose `postgres` service; the image tag is the
  only change it sees.
- `ATTRIBUTION.md`: vchord, AGPL-3.0, with the source offer of section 7.

### 10.2 The index DDL

`src/db/vector_ddl.py` keeps the table as it is (`halfvec(dim)`, `SET STORAGE PLAIN`, row security
forced, the project policy); it makes no index. The index statement lives in
`src/services/vector_index/statements.py` and its settings in `VectorIndexSpec`
(`src/domain/embedding_spaces.py`):

```sql
CREATE INDEX CONCURRENTLY rq_<table>_<digest> ON vec.<table>
USING vchordrq (embedding halfvec_cosine_ops) WITH (options = $$
residual_quantization = true
[build.internal]
lists = [<from the row count>]
spherical_centroids = true
build_threads = <n>
$$)
```

- `halfvec_cosine_ops` is the documented class for `halfvec` with `<=>`; `residual_quantization` and
  `spherical_centroids` are what the docs recommend for cosine data (Indexing). Immich runs
  `residual_quantization = false`; gate B measures both.
- `VectorIndexSpec`: `method` becomes `vchordrq`; `m` and `ef_construction` are replaced by `lists`
  (a list of ints, empty for small tables), `residual_quantization`, `spherical_centroids`,
  `build_threads`, `sampling_factor` and `rerank_in_table`. The TOML block is built only from these
  validated fields, never from text.
- Lists come from the row count at build (docs table, or Immich's rule, chosen by gate B), so the
  build job (`src/services/vector_index/build.py`) also rebuilds with `REINDEX INDEX CONCURRENTLY`
  when the count passes the next size with a slack (Immich uses 1.2). `CREATE INDEX CONCURRENTLY`
  is a PostgreSQL feature for any access method; the docs name `REINDEX ... CONCURRENTLY` for
  vchordrq; a test proves the concurrent build on vchordrq.
- **Row security.** The policy `(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())`
  is a qual on the vector scan. VectorChord's prefilter evaluates "the executor's qual inside the
  index scan, and the executor evaluates it again on returned rows", and skips quals with volatile
  functions ([`src/index/vchordrq/am/mod.rs`](https://github.com/pgsty/vchord/blob/main/src/index/vchordrq/am/mod.rs),
  `prefilter_safe`). Both policy functions are `STABLE` (`src/db/migrations/schema_0001/security.py`)
  and sit in `(SELECT ...)` init plans, so the policy does not block prefilter; a test must still
  show a scoped search never returns another project's row with prefilter on and off.

### 10.3 The three filter paths of section 7

Our filters (class, excluded, holdout, cluster, library fields) live in `item_state`, `box_state`,
`photo_state` and `cluster_memberships`; the vector table holds only `subject_key`, `project_id`,
`input_rev`, `embedding`. That decides what VectorChord can do:

- **Filter keys (fork 1.4.0+) do not apply**: they are columns inside the index, i.e. in the vector
  row. Copying class or cluster into the vector row would rewrite the 2 kB row on every label
  change, the cost rule R6 exists to avoid.
- **Prefilter can apply** only when the filter is a qual on the vector table's scan node. A join (what
  `search_indexed` writes today) is evaluated above the scan, so it stays a post-filter. Two
  rewritable shapes put it on the scan: `v.subject_key = ANY (ARRAY(SELECT ... FROM item_state s
  WHERE <filter>))` (an InitPlan run once) or a correlated `EXISTS` the planner keeps as a subplan
  (fork 1.5.0 prefilters "eligible nonvolatile" subplans). Whether either beats the exact path is
  unmeasured; this is inference from the docs and must be benchmarked.
- So prefilter would not replace the three paths; it would change the middle one. Exact over the
  filtered rows stays for small filters; the middle path becomes "`vchordrq.prefilter = on`, filter
  as a scan qual, probes raised"; the plain path is an index scan with the default probes.
  `src/services/vector_index/paths.py` keeps `choose_path`; `ScanSettings` becomes
  `vchordrq.probes`, `vchordrq.epsilon`, `vchordrq.prefilter`, `vchordrq.max_scan_tuples` (no cap by
  default), set with `set_config(..., true)` in `apply_scan_settings`
  (`src/db/repos/vector_search.py`), and the search keeps its re-sort (approximate order).
  `knn_frame_sql` and `knn_item_sql` take the probes setting the same way. The two thresholds are
  re-measured for `vchordrq`.

### 10.4 Tests to change or add

Change: `tests/storage/test_vector_index_statements.py`, `tests/storage/test_vector_index_paths.py`,
`tests/db/test_vector_search.py` (the plan names the vchordrq index for the indexed paths),
`tests/embedding_spaces/` (spec fields), `tests/storage/test_bootstrap_offline.py` (required
extensions), `tests/compose/test_control_plane_services.py` (image pin), `tests/bench/test_final_bench.py`.
Add: prefilter under row security (no cross-project row); concurrent build and the rebuild on
growth; recall against exact on a small public set at the chosen probes; the image's `vchord`
version matches the pin.

### 10.5 The bench row

Add a `vchordrq` arm to `scripts/bench/vectordb/` (the adapter being written) and to
`scripts/bench/final/vectors_10m.py`, on the image of 10.1 (the fork, PostgreSQL 18, the product's
base), not on `tensorchord/vchord-postgres:pg18-v1.1.1`.

| Size | Data | Arms |
|---|---|---|
| 1M | our 957,196 PE vectors (real) | pgvector HNSW; `vchordrq` `halfvec` with rerank in table off and on; residual quantisation on and off |
| 10M | a real or public 10M set for recall (synthetic only for latency, labelled) | the same; lists by the docs rule and by Immich's rule |
| 100M | a public set (LAION 100M × 768 lets us compare with the vendor's figures) | `vchordrq` with rerank in table; pgvector HNSW only if it fits: about 420 GB derived at 768 dimensions against 351 GB free on the test volume today, so "does not fit" is itself a result |

Measure, per arm: build wall time and CPU, resident (anonymous) memory and page cache separately,
size on disk; recall@10 against exact (unfiltered, 3 %, 0.3 %) with each filter as the real join,
as the `= ANY(ARRAY(...))` qual and as `EXISTS`; p50/p99 at 1, 8 and 32 clients; inserts per second
while searching, and recall after 20 % growth without a rebuild; `REINDEX CONCURRENTLY` time;
restart to first answer with and without `vchordrq_prewarm`; latency with `shared_buffers` smaller
than the index (the disk claim). Three repetitions on an exclusive host.

Proposed bars for `vchordrq` to become the default:

1. At 10M real or public vectors, recall@10 at least pgvector's at every filter, within the
   run-to-run spread, at a p99 no worse than pgvector's at 8 clients.
2. Build at least 3× faster, and serving memory at target recall at most half of pgvector's.
3. At 100M, recall@10 ≥ 0.95 and single-client p99 under 100 ms on this host with
   `shared_buffers` well below the index size.
4. The fork has shipped at least one more release without an index format break, and Immich ships
   it in a release.

### 10.6 The 1M row, measured 6 December 2026

**Setup.** Commit `be3aefb5d` (w34b product image `op-local/openprocessor-postgres:w34b-dcc720208`, PostgreSQL 18 +
pgsty/vchord 1.5.0, pgvector 0.8.7), a throwaway server on loopback (`shared_buffers` 8 GB,
`maintenance_work_mem` 8 GB, 8 parallel maintenance workers). 957,196 real 1024-d PE vectors from public
COCO train2017 (838,910 crops and 118,286 frames), the last 300 rows held out as image queries; single client,
warm. One run in an exclusive CPU window (03:15-03:30, host load under 15); a run on the shared host just before
gave the same picture (recall within 0.006, p95 within 2 ms). Raw output:
`artifacts_local/bench/vchord_1m_w34b/` (and `shared_host_0258/`).

| Arm | Filter share | Probes % | Recall@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| HNSW | 0 | | 0.986 | 4.0 | 5.9 |
| HNSW | 0.0026 | | 1.000 | 17.1 | 20.6 |
| HNSW | 0.03 | | 0.982 | 6.5 | 11.8 |
| vchordrq | 0 | 3 / 6.25 / 12.5 / 25 | 0.992 / 0.996 / 0.998 / 0.998 | 3.2 / 5.2 / 8.6 / 18.8 | 5.3 / 6.5 / 10.1 / 23.2 |
| vchordrq | 0.0026 | 3 / 6.25 / 12.5 / 25 | 1.000 at each | 16.7 to 17.1 | 18.8 / 19.0 / 21.3 / 20.8 |
| vchordrq | 0.03 | 3 / 6.25 / 12.5 / 25 | 0.975 / 0.992 / 0.996 / 0.998 | 3.8 / 6.2 / 10.7 / 18.5 | 5.0 / 7.9 / 13.3 / 21.9 |

Build: HNSW 263 s and 2.613 GB; vchordrq 24 s and 0.202 GB (bars "3x faster" and "half the size" met).

**Findings.**

- No single probe share meets both per-filter bars (recall within 0.005 of HNSW, p95 no worse): 3 % misses recall
  at the 3 % filter (0.975 against 0.977), 6.25 % misses p95 unfiltered by 0.6 ms (6.5 against 5.9).
- The shipped default, 12.5 %, has the best recall but is the slowest choice for image queries (p95 10.1 ms
  unfiltered, 1.7x HNSW). 6.25 % keeps recall@10 at 0.992 or better at every filter with p95 under 8 ms.
- These are image-to-image queries only. Section 3 measured text queries at 0.978 recall even at 25 % of the
  lists, which is why the default stays at 12.5 % until a text-query row is measured; the likely outcome is
  a probe share per query kind (image lower, text higher).
- The 0.26 % filter keeps about 2,500 rows, which the product reads exactly (`EXACT_MAX_ROWS`), not through the
  index.

**Reproduce.** On an idle host, from the repo root: start the product image as a throwaway server with
`docker run -d --rm --name opbench-vchord -p 127.0.0.1:56432:5432 -e POSTGRES_USER=op_super
-e POSTGRES_PASSWORD=PW -e POSTGRES_DB=bench --shm-size=8g IMAGE -c shared_preload_libraries=vchord
-c shared_buffers=8GB -c maintenance_work_mem=8GB -c max_parallel_maintenance_workers=8
-c max_worker_processes=16`, then run `.venv/bin/python scripts/bench/vectordb/vchord_product.py
--dsn postgresql://op_super:PW@127.0.0.1:56432/bench --vectors pe=VECTORS.f32.npy
--out-dir artifacts_local/bench/vchord_1m_TAG`, and `docker rm -f opbench-vchord` afterwards (the
anonymous data volume goes with it). `VECTORS.f32.npy` is one N x 1024 float32 array: the COCO PE vectors that
`scripts/bench/vectordb/export_embeddings.py` writes.

## 11. Recommendation

Do not switch the default yet; make `vchordrq` (fork 1.5.0 or later, on our own image built from the
pinned pgvector image) a gate B arm now. Our 957k round already shows the build advantage (9×
less CPU) and similar unfiltered recall, but not a filtered-search advantage, and the selective
filter is what our screens run. If the 10M and 100M rows meet the bars of 10.5, switch every space
to `vchordrq` in one change (one index type, lists from the row count, the rebuild on growth) and
drop the HNSW settings in the same change.

Milvus stays out unless a measured need appears: several machines for one library (sharding), GPU
search, a non-AGPL distribution, or a filtered-search latency the in-database paths cannot reach
after the prefilter shapes above are measured. None of these is a current requirement.

## Sources (read 2026-11-26)

- TensorChord: [README and LICENSE](https://github.com/tensorchord/VectorChord), [releases](https://github.com/tensorchord/VectorChord/releases), [issue #464](https://github.com/tensorchord/VectorChord/issues/464), [issue #484](https://github.com/tensorchord/VectorChord/issues/484)
- PGSTY fork: [repo, README, LICENSE](https://github.com/pgsty/vchord), [releases 1.2.0 to 1.5.0](https://github.com/pgsty/vchord/releases), docs at [vchord.pgsty.com](https://vchord.pgsty.com/docs/vchord/) (Indexing, Prefilter, Partitioning Tuning, External Build, Rerank in Table, Graph Index, Measure Recall, Installation, Scalability, Benchmarks; pages modified 2026-11-24). docs.vectorchord.ai did not answer from this host (as on 2026-11-14).
- Immich v3.4.2: [immich-app/immich](https://github.com/immich-app/immich) (`server/src/utils/database.ts`, `server/src/repositories/database.repository.ts`, `server/src/repositories/search.repository.ts`, `server/src/constants.ts`, `docker/docker-compose.yml`, `docs/docs/administration/postgres-standalone.md`), [immich-app/base-images](https://github.com/immich-app/base-images/tree/main/postgres)
- Independent: [Sean Pedersen](https://seanpedersen.github.io/posts/vector-databases/), [UBASE, arXiv 2608.30607](https://arxiv.org/abs/2608.30607), [VectorDBBench](https://github.com/zilliztech/VectorDBBench)
- Milvus: [repo](https://github.com/milvus-io/milvus), [architecture](https://milvus.io/docs/architecture_overview.md), [DiskANN](https://milvus.io/docs/disk_index.md), [GPU_CAGRA](https://milvus.io/docs/gpu-cagra.md)
- pgvector: [README](https://github.com/pgvector/pgvector) ("Filtering", "Iterative Index Scans", "Half-Precision Vectors")

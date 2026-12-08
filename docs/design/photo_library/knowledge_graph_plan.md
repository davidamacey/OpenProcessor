# Memories knowledge graph: plan

Status: plan of lane c-graphplan, 4 December 2026. Waves 1 to 4 are built and merged; the section 14 measurement
and the section 16 owner questions are still open. A fresh implementation agent
can carry out what is left from this file alone. Order of work: section 13 (lanes), then section 14 (measurement),
then section 16 (owner questions, which can be answered while wave 1 is being coded).

Primary source: the private Apple Photos schema and graph study (section 3 maps every concept in it to
this design). Other inputs: [memories curation research](../memories_curation_research.md), the
[feature research](01_feature_research.md), the [create phase spec](30_p2c_create.md) section 4, and the
code as it stands on `int/consolidate` at `2d3ce911b`. The private files are cited by path only. No
Apple text, label, threshold or value appears in this file, and no name, face, place or date from the
owner's library does either: the numbers about that library are aggregates.

**Owner answers to the first batch of questions (4 December 2026; the plan's recommendations were taken).**

* Q1: the library may know which person is the owner, as an optional setting (`me_person`).
* Q2: a position may be estimated from nearby GPS photos or a GPX track, for memories only (never written
  to `photo_state`).
* Q3: standout days without evidence of travel do not become trips.

Q4 to Q6 (section 16, batch 2) are still open; their recommended answers stand until the owner says
otherwise.

---------------------------------------------------------------------------------------------------

## 1. The user's job: what the owner gets

The owner opens the library and gets **a few memories that are clearly worth watching**. They are
fewer and better rounded than Apple Photos', and every one of them can say why it exists:

1. **Trips are found even when the camera wrote no GPS.** A run of days shot in another time zone is a
   trip. So is a run of days that a GPX track, or a few located photos, puts far from home. A trip is
   named after a place only when there is evidence for that place.
2. **People come back into the story.** "Together again" appears when someone important is
   photographed after a long gap. On the anniversary of the last time someone was seen, a quiet "the
   last time with ..." memory appears.
3. **Groups, not only single people.** The same three or four people photographed together on many
   days are treated as a group. A day where the group is together stands out, and once the group spans
   enough days it gets its own "over the years" memory.
4. **Firsts.** The first time in a country, or in a town far from home, lifts that day above the bar
   when the place is known.
5. **Holidays and birthdays mean something.** A day on a public holiday or on a named person's
   birthday, with the right people in it, stands out, and the title can say so.
6. **Still only what stands out.** Every graph signal is a term of the existing standout bar
   (`src/domain/event_standout.py`). It never adds a daily slot. The monthly cap of event memories and
   the three daily picks stay as they are. Section 14 sets a measured bar: memories a month must not
   rise.
7. **Privacy holds.** A person excluded from search never reaches the graph's facts: not as a group
   member, not as an "often with", not in a title, not as a trigger. The locked folder never feeds the
   graph. A forgotten person's relations vanish in the same transaction that deletes the person.

The owner also sees the graph's facts on the screens where they help, served by the backend: "often
with" and "groups" on a person's page, "why this memory" on a memory, and "we think home is ..., confirm?"
in settings (section 12).

## 2. Where we start (facts from the code)

| Piece | Where | What it does today |
|---|---|---|
| Entities and edges | `src/db/models/gallery.py` (`entities`, `entity_edges`, `entity_state`, `membership_state`, `face_state`) | `ENTITY_KINDS` = person, place, event, trip, album, keyword, memory, meaning. `place` is in the list but nothing writes it. `entity_edges` links an entity to a **subject** of kind `photo`, `face` or `item` (primary key `entity_key, subject_kind, subject_key, analyser_id`, a `weight`). No entity-to-entity edge exists. |
| Events and trips | `src/domain/library_events.py`, `src/services/library/events.py`, `event_details` in `src/db/models/library_advanced.py` | Adaptive-gap segmentation with a same-day outing merge. An event more than `TRIP_KM` (100 km) from home is away. A run of away events over 2 or more days is a trip (`event_details.parent_trip_key`). Home is the `home_place` setting, else `home_place_suggestion` (the night-time place). **No position means no away flag and no trip.** |
| Standout bar | `src/domain/event_standout.py`, `src/services/library/event_standout.py`, `StandoutBar` in `src/schemas/curation/memories_profile.py` | Terms `away, span, volume, place, people`, weighted sum against `threshold` 0.8. `event_runs` joins consecutive standout days. `cap_per_month` keeps at most N runs a month. |
| Memories | `src/services/library/memories/` (`candidates.py` `PRODUCERS`, `kinds_more.py`, `traditions.py`, `rediscover.py`, `titles.py`, `job.py`), `src/domain/memory_*.py` | Kinds `on_this_day, trip, event, person, holiday, birthday, calendar, theme, prompt, period, rediscover, tradition` (`MEMORY_KINDS`). Twins are settled by `CATALOGUE_ORDER`. The nightly build runs at local hour 3 (`src/services/periodic/library_memories.py`). Titles are filled templates (`src/domain/memory_titles.py`, `examples/memory_titles/<lang>.json`; the variants already include `person`, `group`, `place`, `home`). |
| Meanings | `meaning_details`, `event_meanings` (event to meaning, `score`, `share`) | Zero-shot themes, event kinds and settings from the frame embedding. Built at local hour 1. |
| Places | `photo_places` (geonames locality, admin1, country, `point_gers_id`), shared `geo_places` | Reverse geocoding of the effective position. The place key format is `country:PT`, `admin1:PT.14`, `locality:<geonames_id>` (`src/services/library/settings.py`). |
| Positions | `photo_state.lat/lon/location_source` (`exif`, `user`, `gpx`, `track`), GPX geotagging `src/services/library/metadata/geotag.py` | `taken_utc` is set only when the file carries a real offset (`src/domain/capture_metadata.py`), so `taken_local - taken_utc` is a real time-zone offset whenever it exists. |
| Exclusion | `exclusion_rules` (subject kinds include `person`, `place`; levels `show_less`, `block`, `hide`), `src/domain/library_visibility.py`, `src/services/library/memories/eligibility.py` | Block and hide keep photos out of created outputs and fail closed on unprocessed faces while a person rule exists. |
| Erasure | `src/services/erasure/catalogue.py` (+ `tests/storage/test_erasure_catalogue.py`) | Every table holding a subject key is listed. Entity cascades are declared there. |
| Jobs | Celery job kinds in `src/config/job_kinds/`, `register_job` in `src/tasks/`, beat ticks in `src/services/periodic/` + `src/tasks/periodic.py` | One run per project per `exclusive_group` (the lease). Idempotency keys carry the day or slot. |
| Plan tests | `tests/db/_app_plan.py` (`as_app`, `app_explain`, `scanned`) | Plans are explained as the application role under row-level security. |

The private reference library (aggregates): about 4,300 photos, 92 persons, 212 events, 33 meanings,
17 memories. Edge counts: person to face 4,701, event to photo 4,384, meaning to photo 1,888, memory to
photo 390. **5 photos carry their own GPS. GPX tracks place about 228 more.** Today's research run
measured 1.7 event memories a month after the standout bar
([research](../memories_curation_research.md) section 4). That is the number that must not rise.

## 3. The Apple Photos graph, concept by concept, and what we do with it

The study (private: `artifacts_local/plan_hub/reference/ch4_5_gallery/apple_photos_study_PRIVATE/`,
files `00_CLIFF_NOTES.md`, `01_schema_report.md` section 2, `02_keys_vectors_graph.md` section 3,
`05_why_sqlite_is_enough.md`, `09_openprocessor_face_design.md`, `14_knowledge_graph_for_openprocessor.md`,
`15_open_source_graph_projects.md`, `16_user_knowledge_and_labels.md`, and the 4 December class-name
list `18_graph_class_names_2026-12-04.md`; the memory engine deep dive at
`.claude/work/memories_tuning/apple_memories_deep_dive_PRIVATE.md`) decoded the graph store, its node and
edge types, the memory records and the triggers. The table names concepts only.

**Adopt** means we build it as the study describes it. **Adapt** means we build the idea in our own
form. **Skip** means we do not build it now; the reason says why.

### 3.1 The store itself

| Apple concept | Our design | Decision and reason |
|---|---|---|
| The graph is derived data, rebuilt from the library whenever an algorithm version changes; user decisions live elsewhere and are replayed | Every graph row is a machine row with an `analyser_id` (one analyser per build stage, versioned). Human facts stay where they are today: claims, settings (`home_place`), exclusion rules. A rebuild never touches them. | **Adopt.** This is the study's most important rule. Our claim log already follows it. |
| Embedded property graph: every node has a domain plus a type, typed edges, bitset adjacency for set algebra | Typed Postgres tables: `entities` (node, `kind`), `entity_relations` (typed entity-to-entity edge), the existing `entity_edges` (entity to photo or face). B-tree indexes do the adjacency. | **Adapt.** Same model, plain tables. Our graph is events-scale (hundreds to about 130,000 events per million photos), so B-tree index range scans are enough. Bitmaps are a measured follow-up only (section 5). |
| Typed key/value properties stored as EAV rows with abbreviated names | Typed columns on the relation row (`weight`, `n_events`, `n_days`, `n_photos`, `first_at`, `last_at`, `support`, `basis`) and small detail tables per node kind | **Skip EAV.** We know our properties, so typed columns with check constraints are stricter and index-friendly. |
| A transaction log of changed node and edge ids, with a per-consumer cursor and tombstones | The nightly build recomputes each stage from grouped statements and writes only the difference (section 6.5). The events job, erasure and settings changes start a build. | **Skip for now.** We have one consumer (memories) and a small graph, and the full recompute is a handful of grouped statements. If the scale bench (section 14.4) shows the build is too slow, a change log keyed on `xid8` (study `15` section 4.4) is the documented next step. |
| A full rebuild into a construction copy that is swapped in when a version changes | A version bump of a stage's analyser rewrites that stage's rows through the same diff, in chunked transactions. Readers see old or new rows, never a half-built row set for one source entity. | **Adapt.** Postgres transactions give the swap per chunk. A second schema is not needed at this size. |
| A small persisted slice of the graph in the main library database, for the UI | None needed: the graph lives in the same database as the library. Served facts read it directly (section 12). | **Adapt.** One database. |
| Per-algorithm version attributes | `analysers` rows of the new kind `graph`, one per stage (`graph.presence`, `graph.copresence`, `graph.places`, `graph.groups`, `graph.holidays`) with version and parameters | **Adopt.** |

### 3.2 Time: moments, highlights, dates

| Apple concept | Our design | Decision and reason |
|---|---|---|
| Moment: photos close in time and place, the base node of the graph | Our **event** (`entities` kind `event` + `event_details`): adaptive-gap segmentation plus the same-day outing merge | **Adopt.** It already exists. The graph is built on events, not photos, so its size grows with events. |
| Day, month and year highlight tree with asset tiers | None | **Skip.** `event_runs` joins consecutive days, and the `period` memories cover months and years. A highlight tree would duplicate them. |
| A "next" edge chaining moments in time | `ix_event_details_range` gives the time order | **Skip.** It is derivable from an index, so there is nothing to store. |
| Date facet nodes (date, month-day, weekday, weekend, season, part of day, calendar units) | Computed from `start_local` in the domain functions that need them | **Skip as nodes.** They are pure functions of a timestamp. Storing them would add rows and no information. |
| Holiday node; moment "celebrating" holiday; date "holiday" edge | `entities` kind `holiday` + `holiday_details`; relation `event celebrates holiday` | **Adopt.** It lets "the same holiday over the years" and the `occasion` standout term read an index. Holidays come from the `holidays` package already pinned (`src/domain/holidays.py`). |
| Birthday and anniversary edges from contacts | Relation `event birthday_of person`, from `person_details` birth dates | **Adapt.** Our birthdays come from the person's own data, not contacts. Contact anniversaries: **skip** (no contacts source). |
| "Over the years" concept node | No node; over-the-years memory kinds (`tradition`, and the new `group` kind) span years in their producers | **Skip as node.** |

### 3.3 Place

| Apple concept | Our design | Decision and reason |
|---|---|---|
| Place hierarchy nodes from address and street up through city, county, state, country, continent | `entities` kind `place` + `place_details` at three levels, **locality, admin1, country**, keyed by our place key; relation `place within place` | **Adapt.** Geonames gives these three levels offline. Street and address: **skip**. We have no street geocoder, and the reference library has almost no positions. |
| Areas, regions of interest, business and point-of-interest categories | None in the graph (landmarks exist as `photo_places.point_gers_id`) | **Skip now.** This needs a POI import and enough positions to be worth it. It is a later lane once positions are common. |
| Home and work node with an "is home/work" edge; frequent location node with "at" and "in" edges | `entities` kind `frequent_place` + `place_details.place_kind` in (`home`, `work`, `frequent`), **time-ranged** (`active_from`, `active_to`); relation `event at frequent_place`; relation `frequent_place within place` (locality) | **Adopt**, plus time ranges, as Ente does, so a move of house works. The human `home_place` setting always wins. |
| Location disambiguation processor | None | **Skip.** Geonames gives one locality per position. |
| "Me" node and an author edge | Optional library setting `me_person` (owner question Q1) | **Adapt.** The owner is mostly behind the camera, so "you and them" phrasing only makes sense once the owner names himself. |
| Remote address edges | None | **Skip.** |

### 3.4 People

| Apple concept | Our design | Decision and reason |
|---|---|---|
| Person node; person present in a photo (face) | Existing `entities` kind `person`, `faces`, `face_state` | **Adopt** (exists). |
| Person present over a whole moment (consolidated presence) | Relation `person present_at event` (weight = share of the event's photos the person is in) | **Adopt.** Every people trigger reads this. |
| Person proximity and "around" (present but out of frame) | None | **Skip.** It needs body or track identity that the photo pipeline does not have. |
| Person-to-person relationship edges (friend, family, partner) carrying hand-made features | Relation `person with person`: decayed, down-weighted co-presence plus raw counts. No relationship label. | **Adapt.** We keep the evidence and skip the label (owner question Q4). The study found these labels start at low confidence and wait for evidence; a wrong "partner" in a title is worse than none. |
| Relationship tags and storytelling relationships for titles | None | **Skip** with the labels. |
| Social group node; person belongs to group; moment features a group | `entities` kind `social_group` + `group_details`; relation `social_group member person`; relation `social_group gathered_at event` | **Adopt**, with seeded Leiden community detection and id carry-over (section 7.6). |
| Pet nodes and pet presence | None | **Skip.** There is no pet identity pipeline. |
| Age category and biological sex of persons | None | **Skip.** It is not needed for any trigger in this plan. The owner's placeholder-names rule already covers names. |

### 3.5 Content: scenes, meanings, mobility, sensitive moments

| Apple concept | Our design | Decision and reason |
|---|---|---|
| Scene concept nodes with evidence edges from moments (how many photos, at what confidence, dominance) | Existing meanings of kind `setting` and `theme` (`meaning_details`), with evidence per event in `event_meanings` (`score`, `share`) | **Adapt; no new `scene` kind.** Meanings already are our scene vocabulary: zero-shot by text on the frame embedding, as the owner asked ("the Apple way"). A separate scene node would duplicate them. |
| Meaning nodes (an event is a dinner, a celebration, ...) with a submeaning hierarchy | Existing meanings of kind `event_kind`, gated by share (research rows 11 and 12) | **Adopt** (exists). The graph reads `event_meanings`; it does not copy it. |
| Mobility node (walking, driving, ...) gating nature meanings | None now | **Skip now.** GPX speed could supply it later. It is noted for the meanings plan (the "camp for a scenic drive" failure). |
| Sensitive-moment marker that keeps moments out of memories by threshold | Existing exclusion rules (`date_range`, `annual_date`, `place`, `person`) and the `utility` meanings | **Adapt.** No automatic sensitive detection now (owner question Q6). |
| Public events (concerts, games) from an external source | None | **Skip.** It needs an external events feed. |
| Trip as a moment feature | `entities` kind `trip` (exists) + `event_details.away_evidence` (new) | **Adopt**, with evidence tiers that work without GPS (section 7.4). |

### 3.6 Memories

| Apple concept | Our design | Decision and reason |
|---|---|---|
| Memory node; "contains assets from" moments; "memory features" edges (the why, and what a person may block) | Existing `memory` entity + `memory_details`, `memory_member_details`; new relation `memory about X` (X = person, social_group, place, frequent_place, trip, holiday, event) | **Adopt.** The about relations carry the why, and they are what lets a person rule reach a memory (section 11). |
| Deterministic memory ids from kind plus anchor nodes; regeneration reuses ids | Existing candidate `subject` strings + supersession (`src/domain/memory_catalogue.py`) | **Adapt** (exists). The new kinds get subjects `group:<entity_key>` and `last_seen:<person_key>:<event_key>`. |
| Trigger nominates, a per-category configuration gates (minimum moments, assets, spread, span) | Producers + `memories_profile.minimums` | **Adopt** (exists). New minimums for the new kinds (section 8.2). |
| Trigger families: look-back, recent content, holiday, people dates, over-time people and groups, breakout of routine | Existing kinds plus the graph terms and kinds of section 8 | **Adapt.** Section 8 lists each trigger and where it lands. |
| Election of a few memories a day; collision filter; avoid-list; user feedback filter | Existing daily pick (`src/services/library/memories/surfacing.py`), twins (`CATALOGUE_ORDER`), `memory_surfaced` | **Adopt** (exists, unchanged). |
| Feedback "feature less of this person or place" | Exclusion rules at level `show_less` or `block` on a person or place; about relations let them reach memories | **Adapt.** |
| Notification quality tiers | None | **Skip.** We do not notify. |
| Mood as a sum of vectors | Existing `src/domain/memory_mood.py` | Unchanged. |

## 4. Design rules taken from the study

1. **Derived and rebuildable.** Graph rows are machine output, written by stages with versioned
   analysers. Human facts are never written by the graph build.
2. **Events, not photos, are the nodes.** Photos reach the graph only through `entity_edges`.
3. **Evidence on edges, thresholds late.** A relation stores counts, dates and a weight. The standout
   bar and the producers decide what is enough, and their numbers are `memories_profile` fields, so a
   tuning run can sweep them.
4. **Low confidence until proven.** No relationship labels. A trip or place is claimed only with its
   evidence tier recorded (`basis`, `away_evidence`).
5. **Stable identity.** Groups and frequent places carry their entity over between builds by member or
   distance overlap, the way `match_kept` does for events. That keeps memory subjects and claims stable.
6. **Fail closed.** A person rule that cannot be read, or an unbound project, means no graph facts are
   served and no graph trigger fires.

## 5. Where the graph lives: plain tables, not a graph extension

**Recommendation: plain Postgres tables and B-tree indexes, with recursive CTEs only for the place
hierarchy. No Apache AGE, no bitmap extension.**

| Option | For | Against | Verdict |
|---|---|---|---|
| Plain tables (`entities`, `entity_relations`, detail tables) | One database, one backup, one transaction with faces and events; row-level security and the `op_bind_scope` binding work as they do for every other table; plan tests as `op_app` work unchanged; no new extension in the image | Multi-hop patterns are written as joins | **Chosen.** Our queries are one to two hops plus grouping ("persons present at events of the last 30 days", "members of groups gathered at event E"). That is SQL territory. |
| Recursive CTE (`WITH RECURSIVE ... CYCLE ...`) over `entity_relations` | Standard SQL; `SEARCH` and `CYCLE` clauses since PostgreSQL 14 ([PostgreSQL 18, WITH queries](https://www.postgresql.org/docs/18/queries-with.html), [SELECT](https://www.postgresql.org/docs/18/sql-select.html)) | Useless for shallow fixed-depth joins | **Used for one thing:** a place's ancestors (frequent place, then locality, admin1, country), depth at most 4, with a `CYCLE` guard. |
| Apache AGE (openCypher inside Postgres) | Cypher for exploration; v1.8.0 supports PG18 ([apache/age](https://github.com/apache/age), [releases](https://github.com/apache/age/releases)) | It is not in our `pgvector/pgvector:0.8.7-pg18` image, so it needs a custom image plus `shared_preload_libraries` or `LOAD 'age'`, and `ag_catalog` on the search path. Its graphs live in their own schema outside our RLS and plan-test conventions (RLS support only arrived in 1.7.0). An open-source consumer blocked AGE 1.8 over backend crashes (study `15` section 5). It duplicates rows we must keep in plain tables anyway for the memories engine. | **Rejected.** Revisit only for ad-hoc exploration on an export, never on the request path. |
| `pg_roaringbitmap` (Apple-style set algebra) | Very fast set intersections | A new extension. Our sets are small (a person's events, an event's persons), and arrays plus B-tree joins answer them within the plan-test bounds. | **Not now.** It is a measured follow-up if section 14.4 shows set queries dominate. |
| A separate graph database (Neo4j and others) | Tooling | A second store to keep in sync for deletes, merges and exclusions, which is exactly where leaks happen | **Rejected.** |

## 6. Graph model

### 6.1 Node kinds

`ENTITY_KINDS` (`src/db/models/gallery.py`) gains **`frequent_place`, `social_group`, `holiday`**. The
kinds `place` and `trip` already exist: `place` gets its first writer, and `trip` keeps its writer (the
events job). There is no `scene` kind (section 3.5).

| Kind | Made by | Identity across builds | Detail table |
|---|---|---|---|
| `place` | stage `places` | the place key (`country:XX`, `admin1:XX.NN`, `locality:<geonames_id>`), unique per project | `place_details` |
| `frequent_place` | stage `places` | carried over when the new cluster centre lies within 1.5 km of a stored one of the same project (closest first, one to one) | `place_details` |
| `social_group` | stage `groups` | carried over when member Jaccard is at least 0.5 (best first, one to one) | `group_details` |
| `holiday` | stage `holidays` | the holiday key `holiday:<country>[-<subdivision>]:<folded name>`, unique per project | `holiday_details` |

Every new entity row has `analyser_id` = the stage's analyser and `machine_name` = a neutral machine
label (a place's name, "Group of 3", a holiday's name). A person can rename a group or a frequent place
through the existing entity name claim (`entity_state.name`). The fold already prefers the human name.

### 6.2 The relation table `entity_relations`

One typed entity-to-entity edge per row, written only by the graph build (and by the memories build for
`about`). Columns:

| Column | Type | Meaning |
|---|---|---|
| `project_id` | uuid, not null | `PROJECT` column with the forced RLS policy of `schema_0010` |
| `src_key` | bigint, not null, FK `entities` ON DELETE CASCADE | source entity |
| `relation` | text, not null, CHECK in `RELATIONS` | edge type |
| `dst_key` | bigint, not null, FK `entities` ON DELETE CASCADE | target entity |
| `weight` | real, not null | the relation's strength (meaning per relation below) |
| `basis` | text, null, CHECK in `('located','estimated','timezone','inferred','setting')` | how a place or home fact was known; null for people relations |
| `n_events` | integer, not null, default 0 | supporting events |
| `n_days` | integer, not null, default 0 | distinct local days of the supporting events |
| `n_photos` | integer, not null, default 0 | supporting photos (meaning per relation) |
| `first_at` | timestamp without time zone, null | local start of the earliest supporting event |
| `last_at` | timestamp without time zone, null | local end of the latest supporting event |
| `support` | bigint[], not null, default `'{}'` | sorted keys of the supporting events (the incremental-delete set; the study's support-set pattern without a bitmap extension) |
| `analyser_id` | integer, not null, FK `analysers` | stage and version that wrote it |
| `built_on` | date, not null | the day the weight's time decay was computed for |

Constraints: primary key `(src_key, relation, dst_key)`; `CHECK (src_key <> dst_key)`;
`CHECK (n_events >= 0 AND n_days >= 0 AND n_photos >= 0)`; `CHECK (weight >= 0)`.

Indexes:

* `ix_entity_relations_src (project_id, relation, src_key, last_at DESC)`: the diff read of a stage (one
  relation, keyset on `src_key`), the top relations of one source (a person's latest events, a group's
  gatherings), and the reunion read (two latest `present_at` per person).
* `ix_entity_relations_dst (dst_key, relation, last_at DESC)`: reverse reads (the groups of a person, the
  events at a place, the memories about an entity) and the FK cascade from `dst_key`. The primary key
  leads with `src_key`, which serves the cascade from `src_key`.
* `ix_entity_relations_support` GIN on `support` (`array_ops`): the relations a changed or deleted event
  supported ([GIN array operators](https://www.postgresql.org/docs/18/gin.html#GIN-BUILTIN-OPCLASSES)).

`RELATIONS` (a tuple in `src/domain/graph_model.py`, copied frozen into the migration). Symmetric
relations are stored **in both directions** (two rows), so every read is a prefix scan of one index:

| Relation | Source kind | Target kind | `weight` | Counts and dates | Writer stage |
|---|---|---|---|---|---|
| `present_at` | person | event (or trip) | share of the event's shown photos with an owning face of the person (0 to 1) | `n_photos` = those photos; `first_at`/`last_at` = event span; `support` = `{event}` | presence |
| `with` (symmetric) | person | person | decayed co-presence (section 7.5) | `n_events`, `n_days` shared; `n_photos` = photos where both faces appear; dates of the first and last shared event; `support` = shared events | copresence |
| `at` | event or trip | place or frequent_place | share of the event's located or estimated evidence at that place | `n_photos` = located photos behind it (0 for estimated); `basis` | places |
| `within` | place or frequent_place | place | 1 | none | places |
| `member` | social_group | person | the member's share of the group's gatherings | `n_events`, `n_days` of the member at gatherings | groups |
| `gathered_at` | social_group | event | share of members present | `n_photos` = event photos with at least 2 members | groups |
| `celebrates` | event | holiday | 1 on the day; 0.5 on the day before or after when the event spans it | none | holidays |
| `birthday_of` | event | person | 1 | none | holidays |
| `about` | memory | person, social_group, place, frequent_place, trip, holiday, event | the subject's share in the memory's pool | none | memories build |

The existing edges are reused, not copied: event to photo and person to face (`entity_edges`), event to
trip (`event_details.parent_trip_key`), event to meaning (`event_meanings`).

### 6.3 Detail tables

All three have `project_id` with the forced RLS policy, `entity_key` as primary key (FK `entities` ON
DELETE CASCADE), and `analyser_id` (FK `analysers`).

`place_details`:

| Column | Type | Notes |
|---|---|---|
| `place_kind` | text, not null, CHECK in `('locality','admin1','country','home','work','frequent')` | |
| `place_key` | text, null | the place key for the three gazetteer kinds; null for frequent kinds |
| `centre_lat`, `centre_lon` | double precision, null | gazetteer centre or cluster centre (rounded under `store_coarse`) |
| `radius_m` | real, null | cluster radius (frequent kinds) |
| `first_seen`, `last_seen` | date, null | local dates of the first and last event at the place |
| `visit_days` | integer, not null, default 0 | distinct local days with an event at the place |
| `active_from`, `active_to` | date, null | the time range of a home or work place (null for others) |
| `source` | text, not null, CHECK in `('gazetteer','inferred','setting')` | `setting` = derived from the human `home_place` |

Indexes: `uq_place_details_key (project_id, place_key) UNIQUE WHERE place_key IS NOT NULL`;
`ix_place_details_kind (project_id, place_kind, entity_key)`.

`group_details`: `member_count smallint not null`, `n_gatherings integer not null`, `n_days integer not
null`, `first_at date`, `last_at date`, `level smallint not null` (the Leiden hierarchy level the group was
cut at). Index `ix_group_details_list (project_id, n_days DESC, entity_key DESC)` (the groups list, keyset).

`holiday_details`: `holiday_key text not null`, `country_code char(2) not null`, `subdivision text null`.
Index `uq_holiday_details_key (project_id, holiday_key) UNIQUE`.

`event_details` gains `away_evidence text NULL CHECK (away_evidence IN ('located','estimated','timezone'))`.
It records why an event or trip counts as away, and is null when the event is not away.

`photo_state` gains the partial index `ix_photo_state_located_taken (project_id, taken_local, photo_key)
WHERE lat IS NOT NULL`, which serves the interpolation read (statement G6).

### 6.4 Migration

One revision, written by lane 1 only (no later lane writes a migration):
`src/db/migrations/versions/0051_knowledge_graph.py` with `src/db/migrations/schema_0051/`
(`tables.py`, `changes.py`, `apply.py`), following `schema_0047`. Check the head first
(`.venv/bin/alembic heads`). If another revision has merged since `0050_ingest_source_errors_index`,
number it next and set `down_revision` to the head.

* New tables `entity_relations`, `place_details`, `group_details`, `holiday_details` with the
  `schema_0010.ddl` `Table`, `PROJECT`, `pk`, `ck` helpers. The RLS policy comes from the same DDL.
* Replace the check constraints: `entities.kind` (add the three kinds), `analysers.kind` (add `graph`),
  `memory_details.kind` (add `group`, `last_seen`, which lane 7 produces). For each one,
  `ALTER TABLE ... DROP CONSTRAINT ...; ALTER TABLE ... ADD CONSTRAINT ... NOT VALID; ALTER TABLE ...
  VALIDATE CONSTRAINT ...` ([ALTER TABLE](https://www.postgresql.org/docs/18/sql-altertable.html)). Every
  existing row passes, because the lists only grow.
* `event_details.away_evidence` (`ADD COLUMN`, nullable, no default).
* Indexes as above. Build `ix_photo_state_located_taken` without blocking writes through
  `src/db/migrations/concurrent.py`, as `0050` does.
* Downgrade drops the tables, the column and the indexes, and puts the old check lists back. Rows of the
  new kinds are deleted first.

The models go in a new module `src/db/models/library_graph.py` (the four tables), and the column and
kind lists in the existing models. Register the module where `src/db/models/__init__.py` lists models.

### 6.5 How the graph is rebuilt incrementally

The build is a sequence of **stages**, each a pure computation over grouped reads, followed by a
**diff write**:

1. **Read** the stage's inputs with grouped, keyset-chunked statements (section 9). A chunk is 2,000
   events, keyset on `event_details.entity_key`, never `OFFSET`.
2. **Compute** the wanted rows in a pure domain function (`src/domain/graph_*.py`, no database).
3. **Diff** against the stored rows of that relation (statement G2, the same keyset). Insert the new rows,
   update a changed row only when a column `IS DISTINCT FROM` the stored value, and delete the rows that
   are gone. Each statement is a set write over `unnest` arrays (statement G3), one per chunk.
4. **Commit per chunk.** Every stage is idempotent, so a killed build resumes by running the stage again
   (`auto_resume`).

The work is incremental in what it writes. Event identity survives re-cutting (`match_kept`,
`carve_segmentation`), so an unchanged event keeps its relations untouched. A deleted event takes its
relations with it by cascade. The `support` arrays name the relations a changed event touched: when the
presence stage finds the persons of events E1..En changed, the copresence stage recomputes only pairs
whose `support && {E1..En}` or that involve a changed person (statement G4). A version bump of a stage's
analyser marks every row of that stage as changed (the analyser differs), so the diff rewrites them all.

The decay of `with` depends on the day. The copresence stage recomputes all weights once per local day
(`built_on`). That is cheap, because the pairs are already in memory from the counts.

## 7. Inference that works with sparse GPS

### 7.1 Location evidence for an event (the ladder)

Each event gets at most one **location fact**, taken from the first rung that applies. The rung is
stored as `basis`.

1. **located**: the event holds photos with `photo_state.lat` (any `location_source`: `exif`, `user`,
   `gpx`, `track`). Centre = the existing event centre. Place = the majority locality of
   `photo_places` among those photos.
2. **estimated**: no located photo, but located photos exist on both sides in time within 36 hours and
   less than 100 km apart (PhotoPrism's interpolation rule, as noted in study `15` section 3.1). The
   estimate is the nearer of the two positions, or their midpoint when both are within 6 hours. This is
   **never written to `photo_state`**, so real GPS always wins and nothing appears on the map. The
   estimate only feeds `at` relations with `basis = 'estimated'`, half the weight of `located`.
3. **none**: no place fact. The event is "somewhere", never "home" by default.

A GPX track recorded for a walk places its photos at rung 1 through the existing geotagging. That is how
the reference library gets its 228 located photos, and through rung 2 their neighbours.

### 7.2 Home and frequent places

Inputs: located photos only (rung 1), as visits = (local date, cluster). Starting values are fields of
a new `graph` section of the `memories_profile` (section 8.4), so the measurement can sweep them.

1. Read the located photos grouped by local date and a roughly 100 m cell (statement G5:
   `GROUP BY taken_local::date, round(lat::numeric, 3), round(lon::numeric, 3)`). That bounds the rows
   whatever the library size.
2. Cluster the cells with scikit-learn `DBSCAN(eps=0.6 km / earth radius, min_samples=1,
   metric='haversine', algorithm='ball_tree')`
   ([DBSCAN](https://scikit-learn.org/1.9/modules/generated/sklearn.cluster.DBSCAN.html); scikit-learn
   1.9.1 is pinned), then merge clusters whose centres are within 1.5 km. These are Ente's base radii
   (`rust/crates/photos/src/memories/trips/bases.rs`: `BASE_RADIUS_KM` 0.6, `BASE_MERGE_RADIUS_KM` 1.5).
3. A cluster is a **frequent place** when it has at least `frequent_min_days` = 3 distinct visit days
   spanning at least `frequent_min_span_days` = 14 days.
4. A frequent place is a **residence** (`home`) when it has the most visit days, at least
   `home_min_days` = 4 spanning at least `home_min_span_days` = 30, and its night share (photos at
   19:00 to 08:00 local, counted by distinct days) is the highest of the qualifying clusters. This is
   the night-time rule of the home-detection literature: Pappalardo et al. 2021 compare such rules on
   ground truth ([EPJ Data Science 10:29](https://doi.org/10.1140/epjds/s13688-021-00284-9)), and the
   2023 comparison on smartphone GPS finds temporal continuity matters more than volume
   ([EPJ Data Science, 2023](https://epjdatascience.springeropen.com/articles/10.1140/epjds/s13688-023-00447-w)).
   Our thresholds are lower than Ente's (`MIN_BASE_ACTIVE_DAYS` 10) because our libraries have sparse GPS.
   Section 14 measures how low they can go on public streams with GPS hidden.
5. **Work**: a frequent place, not the residence, with at least 60% of its visit days on weekdays and
   its photos mostly at 08:00 to 19:00. This is the split described in trackintel's OSNA method,
   counting days, not durations (study `15` section 3.4).
6. **Time ranges**: each qualifying visit day extends the place's active range by plus or minus 60 days
   (Ente), giving `active_from` and `active_to`. A later residence in another cluster makes a second
   `home` entity with its own range, so a move of house works.
7. **The human setting wins.** When `home_place` is set, the `home` entity is the inferred residence
   inside that place if one exists (its centre and range), else a `home` entity with `source =
   'setting'` at the place's centre with no range limit. An inferred residence outside the set place is
   kept as `frequent`, never `home`.
8. With no qualifying cluster and no setting there is no home. The away rule then relies on the time
   zone alone (7.3), and the `first` term on gazetteer places only.

The resulting **home model** is handed to the events job (fixed interface `HomeModel` in
`src/domain/graph_model.py`, section 13.1): a tuple of `(centre, active_from, active_to)` residences,
the home time zone name (the `time_zone` setting), and the home country code. The events job asks
`home.at(day)` for the residence centre valid on a day. When the stored home model changes (a hash of
its residences), the graph build starts `library_events_build` with `scope = 'full'` so trips are cut
again with the new home.

### 7.3 Away without GPS: the time zone

`photo_state.taken_utc` is set only when the file carried a real offset. For every shot with both
times, offset = `taken_local - taken_utc` in minutes. The home offset at the same instant comes from the
`time_zone` setting through `zoneinfo`, which handles daylight saving
([zoneinfo](https://docs.python.org/3.12/library/zoneinfo.html)). An event is **away by time zone** when
at least 60% of its shots with an offset differ from the home offset by 60 minutes or more, and at least
3 shots carry an offset. A camera that never changes its clock gives no offset difference, so the
result is "not known to be away", never a false trip.

### 7.4 Trips

The existing trip rule (`_trips` in `src/domain/library_events.py`: a run of away events over at least
2 local days, cut at `TRIP_MAX_GAP` and `TRIP_MAX_DAYS`) is kept. **What changes is how an event becomes
away.** `Segment.away_from_home` becomes true when any of these holds, and `away_evidence` records the
first that held:

1. `located`: the centre (rung 1) is more than `TRIP_KM` from the residence valid on that day;
2. `estimated`: the rung 2 position is more than `TRIP_KM` from it;
3. `timezone`: the event is away by time zone (7.3).

Events with no evidence stay **neutral**: they neither break nor join a run. That is today's behaviour
for events "with no position between them", extended to the time zone.

**Consecutive-day patterns without any away evidence are not minted as trips.** They are already one
memory through `event_runs` (the research's row 4), and a trip entity for them could name no place and
would be the twin of that run (owner question Q3).

A trip's title place comes from its events' `at` relations: the place holding more than half of the
trip's located and estimated events, else two places that together hold more than half (Ente's naming
rule, study `15` section 3.5), else the country of a time zone that maps to one country, else no place
(neutral date title).

### 7.5 Presence and co-presence

**Presence** (`present_at`): for each event, the persons with an owning face (`face_state.person_state
IN ('assigned','confirmed')`) in at least `people_min_photos` of its shown photos (the existing
`StandoutBar.people_min_photos`; shown means `visibility_clause` passes, so no trashed, hidden, archived
or locked photo). Persons under a `block` or `hide` person rule are left out (section 11).

**Co-presence** (`with`) for persons a and b over the events E(a,b) where both are present:

```
w(a, b) = sum over e in E(a,b) of  2^(-age_days(e) / half_life_days) * 1 / log2(1 + n_people(e)) * (1 + together_bonus * [a and b in one photo of e])
```

* `half_life_days` = 730. Old company still counts, recent company counts more.
* `1 / log2(1 + n_people)`: a gathering of 30 people does not fuse everyone into one group (study `15`
  section 3.7, the same down-weight GraphRAG-style pipelines use).
* `together_bonus` = 0.5: being in the same photo is stronger evidence than being at the same event.
* A person under a `show_less` rule has their terms multiplied by `show_less_weight`
  (`src/domain/library_visibility.py`).

The raw counts (`n_events`, `n_days`, `n_photos`, first and last date) are stored beside the weight.
Triggers read counts; groups read weights.

**Importance of a person** (used by triggers): `n_days` of `present_at` at least `person_min_days` = 3,
or the person is named. These are the same people the `person` kind already treats as important
(`library_memory_person_reads.important_people`). The two rules are unified in lane 2.

### 7.6 Social groups

1. Graph = persons with at least `group_min_person_days` = 3 presence days, edges = `with` weights.
   Excluded persons are never nodes.
2. Run seeded hierarchical Leiden ([Traag, Waltman and van Eck 2019, "From Louvain to Leiden",
   Scientific Reports 9:5233](https://doi.org/10.1038/s41598-019-41695-z)): Leiden guarantees connected
   communities, which Louvain does not. Use **`graspologic-native`** (MIT, abi3 wheels, depends only on
   numpy and scipy, which are already pinned; the engine behind graspologic's `hierarchical_leiden`,
   [graspologic partition docs](https://graspologic-org.github.io/graspologic/reference/reference/partition.html))
   with `max_cluster_size` = 8, a fixed `seed`, and `resolution` = 1.0. `leidenalg` is GPL-3.0 and is not
   used. NetworkX 3.6's `leiden_communities` only dispatches to backends (checked: it raises
   `NotImplementedError` on the default backend).
3. Keep the final clusters of 2 to 8 members that **gathered** (an event where at least two thirds of the
   members are present, never fewer than 2) on at least `group_min_days` = 3 distinct days spanning at
   least `group_min_span_days` = 60 days.
4. Identity carry-over: match each kept cluster to a stored group by member Jaccard of at least 0.5, best
   first, one to one (study `15` section 3.7). Unmatched clusters become new `social_group` entities.
   Unmatched stored groups that no person touched (no claim on them) are deleted. A group a person
   renamed is kept as long as at least 2 of its members are still present persons.
5. A Leiden partition puts each person in one group at a level. Real circles overlap (family and
   friends). The hierarchy gives nested groups, and section 14.2 compares the partition with an
   overlapping baseline (maximal co-present sets) before the defaults are frozen.
6. Social-relationship discovery from consumer photos works on co-occurrence evidence of exactly this
   kind (Singla, Kautz, Luo and Gallagher, "Discovery of social relationships in consumer photo
   collections using Markov logic", CVPRW 2008,
   [doi:10.1109/CVPRW.2008.4563047](https://doi.org/10.1109/CVPRW.2008.4563047)). We stop at groups and
   counts and do not label relationships (Q4).

### 7.7 Holidays and birthdays

* Holidays: for the library's `holiday_country` and `holiday_subdivision` settings, every holiday of the
  years the events span (`src/domain/holidays.py`, `holidays` 0.109). An event that starts, ends or
  spans the day gets `celebrates` weight 1. The day before or after gets 0.5 (an eve). One `holiday`
  entity exists per holiday key seen.
* Birthdays: an event on a person's birthday (`person_details.birth_month/birth_day`, plus or minus one
  day) gets `birthday_of` when the person is present, or when the event matches a meaning of kind
  `event_kind` that the meanings document flags as a celebration. A celebration meaning never alone
  names whose birthday it is.

## 8. Graph-driven triggers, the standout bar and titles

### 8.1 New standout terms

`TERMS` in `src/domain/event_standout.py` becomes
`('away', 'span', 'volume', 'place', 'people', 'first', 'reunion', 'group', 'occasion')`. `EventFacts`
gains the fields below. `src/services/library/event_standout.py` reads them in grouped statements
(G8 to G11), one per source, never one per event.

| Term | Fact on `EventFacts` | Value | Starting weight |
|---|---|---|---|
| `away` | `away_from_home` (now also true by time zone or estimate) | as today | 1.0 (unchanged) |
| `first` | `first_place: float` | 1.0 when the event is the first ever `at` a country other than home's (basis located or estimated); 0.6 when it is the first at a locality more than `TRIP_KM` from home; else 0 | 0.5 |
| `reunion` | `reunion: float` | 1.0 when an important person, or a group, is present after a gap of at least `max(reunion_gap_days, 3 * that person's median gap between presence days)`; `reunion_gap_days` = 365 | 0.5 |
| `group` | `group_present: float` | `clamp(members present / 3)` for the strongest group gathered at the event | 0.3 |
| `occasion` | `occasion: float` | 1.0 for `celebrates` weight 1 or `birthday_of`; 0.5 for an eve | 0.3 |

**Fewer memories.** These terms can only raise scores. To keep the owner's "only what stands out" rule,
lane 6 also sets `weight_people` from 0.5 to 0.3, because part of what the people term rewarded is now
`group` and `reunion`. Section 14 then measures memories a month and the judged "special" share with the
new terms, and the bar is accepted only if memories a month do not rise above today's 1.7 (plus 0.3
noise allowance) and the judged share of special days does not fall. If they do rise, the measurement
lane raises `threshold`, never adds a cap. `cap_per_month`, the daily pick and `CATALOGUE_ORDER` are
unchanged.

### 8.2 New memory kinds

Two kinds join `MEMORY_KINDS` (`src/db/models/library_advanced.py`), `MemoryKind`
(`src/schemas/curation/library_create.py`) and `PRODUCERS` (`src/services/library/memories/candidates.py`,
new module `src/services/library/memories/kinds_graph.py`). Both are added after `person`, so twins with
the occasion kinds keep resolving as today. Neither gets a daily slot of its own: they compete in the
existing pick.

| Kind | Trigger | Pool | Minimums (`memories_profile.minimums`) | Subject |
|---|---|---|---|---|
| `group` ("over the years" for a social group) | a group with at least `group_days` = 5 gathering days spanning at least 180 days, none of its members excluded | the eligible photos of its gatherings that show at least 2 members, spread across gatherings (the existing selection) | `group` = 12 photos | `group:<entity_key>` |
| `last_seen` ("the last time with ...") | an important, not excluded person whose latest `present_at` ended at least 365 days ago, today within 7 days of that event's anniversary (Ente's `LastTimeYouSawThem`: `LONG_AGO_DAYS` 365, `LAST_MET_WINDOW_DAYS` 7, `rust/crates/photos/src/memories/people.rs`) | that last event's eligible photos with the person | `last_seen` = 4 photos | `last_seen:<person_key>:<event_key>` |

These triggers are **standout terms, not kinds**:

* "Together again" (a reunion) lifts the reunion event above the bar. Its title then uses the
  reunion facts (8.3).
* First visits lift the event.
* Group days lift the event.
* Holidays lift the event. The `holiday` kind already makes the holiday memory, and the twin rule keeps
  one.
* Trips found by time zone flow through the existing `trip` producer.

The memory twin of a `person` memory: a `last_seen` memory's subject is one event, and the person
memory spans years, so the existing overlap test (`max_overlap`) decides.

### 8.3 Titles and the why

Template rows are added to every `examples/memory_titles/<lang>.json` (the existing table format and
chain; the variants `group`, `person`, `place`, `home` already exist). Facts are filled only from
evidence:

* `group` kind: variant `group` with `{people}` (named members joined, "A, B and 2 more"), else plain
  ("Together over the years").
* `last_seen`: variant `person` with `{person}` (named), else no title row matches and the memory is
  dropped. A `last_seen` memory needs a name.
* Event or trip with a `reunion` fact: variant `person` or `group` "Together again", with names when they
  are named.
* `first_place`: variant `place` "First time in `{place}`", only with basis `located` or `estimated` and
  a place name.
* A trip found by time zone with no place: plain date title.

Every title claim needs a fact. A missing fact moves down the chain, never to a guess (the existing rule
of `fill_title`).

The memories build writes `about` relations for each stored memory: its person, group, trip, event,
holiday, and the places of its `at` relations with basis located. The `memory_details.reasons` JSON gains
the trigger terms that fired (`first`, `reunion`, `group`, `occasion`), with their values, for the
served "why".

### 8.4 Profile fields

`src/schemas/curation/memories_profile.py`:

* `StandoutBar` gains `weight_first` (0.5), `weight_reunion` (0.5), `weight_group` (0.3),
  `weight_occasion` (0.3), `reunion_gap_days` (365, ge 30). `weight_people` default goes to 0.3.
* `minimums` gains `group` (12), `group_days` (5), `last_seen` (4).
* A new section `graph: GraphProfile` holds `half_life_days` (730), `together_bonus` (0.5),
  `frequent_min_days` (3), `frequent_min_span_days` (14), `home_min_days` (4), `home_min_span_days` (30),
  `group_min_person_days` (3), `group_min_days` (3), `group_min_span_days` (60), `group_max_size` (8),
  `person_min_days` (3), `interpolate_hours` (36), `interpolate_km` (100).

Every field has `ge`/`gt` bounds and a description, like the existing fields. Run `make contracts` in
the lane that changes it.

## 9. Repositories, statements, indexes and plan tests

All SQL lives in new repository modules. Each function takes a session already inside `project_tx`.
Reads are by set (`= ANY(:keys)`), never one statement per row. Job reads are keyset-chunked. Request
reads are bounded pages. Each statement has a plan test in a new `tests/db/test_graph_plans.py` with a seed
module `tests/db/_graph_plan.py` (pattern: `tests/db/_memory_event_plan.py`), run through `app_explain`
as `op_app` under RLS.

| Id | Repository function | Statement shape | Index used | Plan test asserts |
|---|---|---|---|---|
| G1 | `graph_reads.presence_chunk(session, project, after_key, limit)` | event keys from `event_details` by keyset; per (event, person) `count(DISTINCT photo)` with an owning face in shown photos: `membership_state` (event, photo) PK prefix, `faces` `ix_faces_photo_key`, `face_state` PK, `photo_state` PK | `event_details` PK, `membership_state` PK, `ix_faces_photo_key` | one statement per chunk; no seq scan of `faces` or `membership_state`; rows read at most 20 times the chunk's photos |
| G2 | `graph_relations.stored_chunk(session, project, relation, after_src, limit)` | `entity_relations WHERE project_id = :p AND relation = :r AND src_key > :after ORDER BY src_key, dst_key LIMIT :n` | `ix_entity_relations_src` | index scan, `scanned()` at most `limit` |
| G3 | `graph_relations.write_diff(session, project, relation, upserts, deletes)` | `INSERT ... SELECT * FROM unnest(...) ON CONFLICT (src_key, relation, dst_key) DO UPDATE SET ... WHERE (entity_relations.*) IS DISTINCT FROM (excluded.*)`; `DELETE ... WHERE (src_key, dst_key) IN (SELECT * FROM unnest(:src, :dst)) AND relation = :r` | PK | the delete uses the PK; no seq scan |
| G4 | `graph_relations.touched_by_events(session, project, relation, event_keys)` | `WHERE relation = :r AND support && :keys` | `ix_entity_relations_support` (GIN) | bitmap index scan on the GIN index |
| G5 | `graph_reads.located_cells(session, project)` | `photo_state WHERE project_id = :p AND lat IS NOT NULL` grouped by local date and 3-decimal cell, with photo count and night count | `ix_photo_state_located_taken` (partial) | with a 1% located seed, an index or bitmap scan of the partial index, not a seq scan of `photo_state` |
| G6 | `graph_reads.neighbours_in_time(session, project, events)` | per event of a chunk with no located photo: `LATERAL` previous and next located photo by `taken_local` within the window | `ix_photo_state_located_taken` | two bounded index probes per event, `scanned()` at most 4 times the chunk |
| G7 | `graph_reads.event_places_chunk(session, project, after_key, limit)` | per event: located photo count and majority `photo_places` locality, admin1, country | `membership_state` PK, `photo_places` PK | no seq scan of `photo_places` |
| G8 | `graph_reads.first_places(session, project, event_keys)` | for the events' `at` places, `place_details.first_seen` | `ix_entity_relations_src`, `place_details` PK | bounded by the keys |
| G9 | `graph_reads.reunions(session, project, event_keys, gap_days)` | per person present at the events: the previous `present_at` before each event (`LATERAL ... ORDER BY last_at DESC LIMIT 1` with `last_at < event start`) | `ix_entity_relations_src` | one probe per (event, person), `scanned()` bounded |
| G10 | `graph_reads.groups_at(session, project, event_keys)` | `gathered_at` relations to the events, with `group_details` | `ix_entity_relations_dst` | bounded by the keys |
| G11 | `graph_reads.occasions_at(session, project, event_keys)` | `celebrates` and `birthday_of` from the events | PK prefix (src = event) | bounded by the keys |
| G12 | `graph_reads.last_seen_candidates(session, project, today, window_days, long_ago_days)` | per important person: the latest `present_at` (`LATERAL ... LIMIT 1`), kept when it ended at least `long_ago_days` ago and its anniversary is within the window | `ix_entity_relations_src`, `ix_entity_state_list` | one probe per person |
| G13 | `graph_reads.often_with(session, project, person_key, limit)` | `with` from the person, top by weight | `ix_entity_relations_src` | rows read at most the person's degree (at most the project's persons) |
| G14 | `graph_reads.groups_of_person(session, project, person_key)` | `member` relations to the person, with `group_details`, groups with an excluded member dropped | `ix_entity_relations_dst` | bounded by the person's groups |
| G15 | `graph_reads.about_of_memories(session, project, memory_keys)` | `about` relations of the memories | PK prefix | bounded |
| G16 | `graph_reads.groups_page(session, project, cursor, limit)` (only if Q5 = yes) | `group_details` keyset `(n_days DESC, entity_key DESC)` | `ix_group_details_list` | `scanned()` at most `limit + 1` |
| G17 | `graph_entities.place_entities(session, project, keys)` / `.frequent_places(session, project)` / `.groups(session, project)` / `.holidays(session, project)` | the stage's stored entities with details | `uq_place_details_key`, `ix_place_details_kind`, `ix_group_details_list`, `uq_holiday_details_key` | index scans |
| G18 | `graph_reads.excluded_persons(session, project)` | the person rules at level `block` or `hide` (reuses `rules_of` from `src/db/queries/library_filter/exclusions.py`; at most 200 rules) | `uq_exclusion_rules_rule_id` | tiny |

Job-wide statements (G1, G5, G7) are also timed on the scale seed (section 14.4) and must stay a single
statement per chunk with no per-row subplan. Request-path statements (G13 to G16) must pass `app_explain`
with no JIT section.

Repository modules (new): `src/db/repos/graph_relations.py` (G2 to G4), `src/db/repos/graph_reads.py`
(G1, G5 to G16, G18), `src/db/repos/graph_entities.py` (G17 and the entity writes through
`gallery_state.create_machine_entities`). The layering ratchet (`scripts/codegen/`) keeps services from
importing SQL.

## 10. Jobs and leases

* **Job kind** `library_graph_build` in `src/config/job_kinds/library_graph.py`: `task_name =
  'op.library_graph.run'`, `queue = TaskQueues.LIBRARY`, `project_scope = 'project'`, `soft_limit_s =
  30 * 60`, `hard_limit_s = 35 * 60`, `max_queue_wait_s = 3600`, `exclusive_group = 'library_graph'` (the
  lease: one build per project at a time), `auto_resume = True`. Route in
  `src/config/task_routes/library_graph.py`, registered in `src/config/task_routes/__init__.py`.
  Registration: `src/tasks/library_graph.py` (`register_job('library_graph_build', job.run_graph_job)`),
  listed in `src/tasks/app.py`.
* **Params**: `scope` = `full` (every stage) or `people` (presence, copresence, groups; started by people
  edits and erasure).
* **Stages** in order, registered in `src/services/library/graph/stages.py` as
  `STAGES: tuple[tuple[str, Stage], ...]`, the same pattern as `PRODUCERS`: `presence`, `copresence`,
  `places`, `groups`, `holidays`. Each stage commits per chunk and checks `ctx.cancelled()` between
  chunks. A cancelled build stops after the current chunk, and the next run redoes the stage.
* **Nightly tick** `op.periodic.library_graph` in `src/services/periodic/library_graph.py` (modelled on
  `library_memories.py`), local hour **2**: after the meanings (1), before the memories build (3). It
  runs for every library project (people facts serve the people screens even with memories off).
  Idempotency key `library_graph:<slug>:<local date>`, advisory lock `LIBRARY_GRAPH_NIGHTLY` in
  `src/config/advisory_locks.py`, beat entry in `src/tasks/periodic.py`, route in
  `src/config/task_routes/periodic.py`.
* **Other starts** (all through `start_job_or_busy`, idempotent):
  * the events job, when a run changed any edge, with key `library_graph:<slug>:events:<30-minute slot>`;
  * a person merge, split, forget or face confirm/reject batch, with `scope = 'people'` and the same
    slot key;
  * the erasure runner after a chunk that deleted faces or photos, with `scope = 'people'`;
  * a settings patch of `home_place`, `time_zone`, `holiday_country` or `holiday_subdivision`, with
    `scope = 'full'`.
* **Memories build**: reads whatever graph is committed. With no graph yet, the new terms are 0 and the
  new kinds produce nothing, which is exactly today's behaviour. No hard dependency, no wait.
* **Re-cut of trips**: the `places` stage compares the stored home-model hash (kept in the analyser
  params of the stage's run row, not a new table) and starts `library_events_build` `scope = 'full'` when
  it changed.

## 11. Erasure and exclusion

**Exclusion (fail closed).**

1. **At build**: persons under a `block` or `hide` rule (G18) are not presence nodes. They get no
   `present_at`, no `with`, no `member`, and they are never a group seed. If G18 fails, the people stages
   write nothing and the build fails (no partial graph without the filter).
2. **At read**: every served read that returns a person or a group anti-joins the excluded persons as
   they are now, because a rule may be added after the build. A group with any excluded member is not
   served and is not a trigger. "Often with" never lists an excluded person. If the rules cannot be read,
   the read refuses (the existing `EligibilityError` path), and no partial list is served.
3. **Memories**: the producers and the daily pick skip a memory with an `about` relation to an excluded
   person, or to a group with one. This is a single anti-join added to the memories list and surfacing
   statements. Photos are already filtered by `created_clauses`.
4. **Titles**: names come only from persons that pass rule 2, so an excluded person's name cannot appear
   in a title built after the rule. A stored title that names them is not served, because of rule 3.
5. **Hidden and locked photos**: `visibility_clause` limits presence to shown photos. The locked folder
   never contributes, so "last seen" and "reunion" never count a locked photo.
6. **Location policy** `drop`: the `places` stage writes nothing and deletes its rows. There are no
   `at`, home, first-visit or estimated facts, and the away rule uses the time zone only. `store_coarse`:
   centres rounded with `COARSE_DECIMALS`.
7. **Shares**: no sharing service reads graph repositories. Lane 8 adds a layering assertion to
   `scripts/codegen/` (`src/services/sharing/` must not import `src.db.repos.graph_*`).

**Erasure.**

* `src/services/erasure/catalogue.py` gains the cascades from `entities`: `entity_relations` (both
  `src_key` and `dst_key`), `place_details`, `group_details`, `holiday_details`. Then
  `tests/storage/test_erasure_catalogue.py` passes.
* **Forget a person**: deleting the entity cascades every relation at either end in the same
  transaction. Groups left with fewer than 2 live members are not served (the read counts live members)
  and are deleted by the build the forget starts.
* **Photo erasure**: relations hold event keys and counts, never photo keys. The erasure runner starts
  the graph build (`scope = 'people'`) when a chunk deleted faces, and the build recomputes the touched
  events through G4. A test proves that after erasure plus build, no relation counts the erased photo.
* **Event deletion**: cascade.

## 12. API, wire and frontend

Facts served by the backend. The frontend renders them and decides nothing.

| Change | Route | Wire model | Notes |
|---|---|---|---|
| A person's "often with" and "groups" | `GET /curation/projects/{project}/library/people/{person_id}` (exists) | `Person` in `src/schemas/curation/library_people.py` gains `often_with: list[PersonRelationFact]` (person id, name, `n_days`, last date; top 6) and `groups: list[GroupFact]` (group id, member ids and names, `n_days`) | G13, G14; excluded persons never appear |
| Why this memory | `GET /curation/projects/{project}/library/memories/{memory_id}` (exists) | `Memory` in `src/schemas/curation/library_create.py` gains `about: list[MemoryAboutFact]` (kind, id, label) and `why: list[str]` (served sentences from the template table) | G15 |
| Home suggestion | `GET /curation/projects/{project}/library/settings` (exists) | `LibrarySettings` gains `home_inferred: PlaceRef \| None` and `home_inferred_since: date \| None` | read-only; confirming uses the existing `PATCH` of `home_place` |
| New kinds | memories routes (exist) | `MemoryKind` gains `group`, `last_seen` | |
| Profile | `memories_profiles` routes (exist) | section 8.4 | |
| Groups list (only if Q5 = yes) | `GET /curation/projects/{project}/library/groups` (new) | cursor page of `GroupFact` | G16 |

After any wire change: `make contracts`, and commit `contracts/` in the same commit. Docs: update
[CURATION.md](../../CURATION.md) only where it lists memory kinds. The docs-vs-code check keeps names
honest.

**Frontend (Cropwright, lane 9):** the person page
(`frontend/src/routes/p/[project]/library/people/[personId]/+page.svelte`) gets an "Often with" row of
person chips and a "Groups" row. The memory page (`frontend/src/lib/components/library/memories/MemoryPage.svelte`)
gets a "Why this memory" line with chips that link to the person, group or place. The library settings
page gets a "We think home is ... Confirm" card when `home_inferred` is set and `home_place` is not.
Lucide icons, design tokens, no emoji. Check it in a browser at desktop width and 430 px, with full-page
screenshots viewed.

## 13. Lanes, in order, with fixed interfaces

Every lane works in its own worktree (`artifacts_local/plan_hub/tools/lane_worktree.sh add <lane> <base>`)
on its own branch, commits with hooks on (one commit per concern), and runs **light checks only**: the
unit and contract tests it touches (red first, then green), and pre-commit on its touched files. The
`tests/db` plan tests a lane writes are listed in its report as "pending wave run". The coordinator runs
them in the wave sweep, because they need the database. No lane runs compose, GPU, e2e or a full suite.

Every brief carries the lane checklist (memory "lane brief corner-cut checklist"):
* names come from the code;
* list the files to keep and the files you touch;
* ask before deviating;
* read the official docs of every package you touch and cite the pages;
* no dead code and no shims;
* run `make contracts` after a wire change;
* no wait loops;
* end with a cleanup pass.

### 13.1 Fixed interfaces (written by lane 1, never changed by later lanes)

`src/domain/graph_model.py` (pure, imports only `datetime`, `dataclasses`, `typing`):

```python
RELATIONS: Final = ('present_at', 'with', 'at', 'within', 'member', 'gathered_at', 'celebrates', 'birthday_of', 'about')
SYMMETRIC: Final = frozenset({'with'})
BASES: Final = ('located', 'estimated', 'timezone', 'inferred', 'setting')
PLACE_KINDS: Final = ('locality', 'admin1', 'country', 'home', 'work', 'frequent')
AWAY_EVIDENCE: Final = ('located', 'estimated', 'timezone')

@dataclass(frozen=True)
class Relation:            # one wanted row of entity_relations
    src_key: int; relation: str; dst_key: int; weight: float
    basis: str | None = None; n_events: int = 0; n_days: int = 0; n_photos: int = 0
    first_at: datetime | None = None; last_at: datetime | None = None
    support: tuple[int, ...] = ()

@dataclass(frozen=True)
class Residence:
    centre: tuple[float, float]; active_from: date | None; active_to: date | None

@dataclass(frozen=True)
class HomeModel:
    residences: tuple[Residence, ...]; time_zone: str | None; country_code: str | None
    def at(self, day: date) -> tuple[float, float] | None: ...   # the residence valid on the day (latest active_from first)
    def fingerprint(self) -> str: ...                             # stable hash of the residences

@dataclass(frozen=True)
class StageResult:
    written: int; deleted: int; unchanged: int
```

`src/services/library/graph/stages.py`:
`Stage = Callable[[StageContext], Awaitable[StageResult]]`, where `StageContext(project, analyser_id,
profile: GraphProfile, today: date, excluded: frozenset[int], cancelled: Callable[[], bool])`.
`STAGES` starts empty in lane 1, and each later lane appends its one entry.

`src/db/repos/graph_relations.py`: `stored_chunk`, `write_diff(session, project, relation,
analyser_id, built_on, wanted: Sequence[Relation], stored_keys: Sequence[tuple[int, int]]) -> StageResult`
(G2, G3), `touched_by_events` (G4). Each stage uses `write_diff` and never writes the table another way.

### 13.2 The lanes

Waves: **W1** = lane 1. **W2** = lanes 2, 3, 5 in parallel. **W3** = lanes 4 and 6 in parallel
(lane 4 needs lane 3's home model; lane 6 needs lane 2's co-presence). **W4** = lane 7, then lane 8.
**W5** = lane 9. **Measurement wave** = section 14, run by the coordinator. Lanes with "high" next to
the model get `effort: high`.

**Lane 1, `c-kg-schema`: schema, models, interfaces, job frame (Sonnet, high).**
Files:
* `src/db/migrations/versions/0051_knowledge_graph.py` and `src/db/migrations/schema_0051/*`;
* `src/db/models/library_graph.py`; `src/db/models/gallery.py` (`ENTITY_KINDS`);
  `src/db/models/analysis.py` (`ANALYSER_KINDS` + `graph`); `src/db/models/library_advanced.py`
  (`MEMORY_KINDS` + `group`, `last_seen`; `EventDetail.away_evidence`); `src/db/models/__init__.py`;
* `src/domain/graph_model.py`; `src/db/repos/graph_relations.py`;
* `src/services/library/graph/__init__.py`, `stages.py`, `job.py` (`run_graph_job`: bind project, read
  profile and excluded persons, run `STAGES` in order, report counts with `ctx.progress`);
* `src/config/job_kinds/library_graph.py`, `src/config/task_routes/library_graph.py`,
  `src/tasks/library_graph.py`, `src/tasks/app.py`;
* the nightly tick (`src/services/periodic/library_graph.py`, `src/tasks/periodic.py`,
  `src/config/task_routes/periodic.py`, `src/config/advisory_locks.py`);
* `src/services/erasure/catalogue.py`; `src/schemas/curation/memories_profile.py` (`GraphProfile`
  section only, with all of section 8.4's `graph` fields).

Tests, red first:
* `tests/test_graph_model.py`: `HomeModel.at` picks the right residence across ranges, `fingerprint`
  is stable, `Relation` defaults;
* `tests/test_graph_job_frame.py`: an empty `STAGES` runs and reports zeros, and a cancelled context
  stops between stages;
* a migration upgrade and downgrade test `tests/db/test_knowledge_graph_upgrade.py` (pending wave run,
  pattern `test_colour_strengths_upgrade.py`);
* G2 to G4 plan tests in `tests/db/test_graph_plans.py` with seed `tests/db/_graph_plan.py` (pending
  wave run);
* `tests/storage/test_erasure_catalogue.py` must pass.

Then `make contracts`, because the profile schema changed.

**Lane 2, `c-kg-people`: presence and co-presence (Sonnet).**
Files:
* `src/domain/graph_people.py` (pure: presence rows to `present_at` relations; the co-presence formula of
  7.5; importance);
* `src/db/repos/graph_reads.py` (G1, G9, G12, G13, G18);
* `src/services/library/graph/people.py` (stages `presence`, `copresence`, registered in `stages.py`);
* `src/db/repos/library_memory_person_reads.py` (`important_people` reads the shared importance rule).

Tests, red first:
* `tests/test_graph_people.py`: the decay halves at `half_life_days`, a 30-person event weighs less than
  a 3-person one, the same-photo bonus applies, symmetric rows come in pairs, and a `show_less` person is
  down-weighted;
* `tests/test_graph_people_exclusion.py`: excluded keys produce no rows;
* plan tests G1, G9, G12, G13, G18 (pending wave run).

**Lane 3, `c-kg-places`: places, location ladder, homes (Sonnet, high).**
Files:
* `src/domain/graph_places.py` (pure: the ladder of 7.1, interpolation, cell clustering input and
  output, frequent, home and work rules, time ranges, the human-setting override, place carry-over,
  `first_seen`);
* `src/db/repos/graph_reads.py` (G5, G6, G7, G8);
* `src/db/repos/graph_entities.py` (G17, place entity writes);
* `src/services/library/graph/places.py` (stage `places`; DBSCAN from scikit-learn; starts the events
  re-cut on a changed fingerprint);
* `src/services/library/settings.py` (serves `home_inferred` to lane 8 through a service function only;
  no wire change here).

Tests, red first:
* `tests/test_graph_places.py`: interpolation within 36 h and 100 km only; the estimate never beats a
  located photo; a residence needs night share and span; work by weekday share; a move of house gives
  two ranged homes; the setting wins over inference; `drop` gives nothing;
* plan tests G5 to G8 (pending wave run).

**Lane 5, `c-kg-holidays`: holidays and birthdays (Haiku, mechanical; parallel in W2).**
Files: `src/domain/graph_occasions.py`, `src/services/library/graph/holidays.py` (stage `holidays`),
`src/db/repos/graph_reads.py` (G11), `src/db/repos/graph_entities.py` (holiday entities).
Tests: `tests/test_graph_occasions.py` (an eve counts 0.5; birthday needs presence or a celebration
meaning; holiday keys are stable across years), plan test G11.

**Lane 4, `c-kg-trips`: away evidence and trips without GPS (Sonnet, high; W3).**
Files:
* `src/domain/library_events.py` (`segment` and `carve_segmentation` take `home: HomeModel | None`
  instead of a centre; the time-zone rule of 7.3; `Segment.away_evidence`; `SEGMENTER_VERSION` to `'3'`);
* `src/services/library/events.py` (`_home_centre` replaced by `home_model(session, project, policy)`,
  which reads `place_details` through G17; writes `away_evidence`; starts the graph build after a run
  that changed edges);
* the trip title place rule in `src/services/library/memories/candidates.py` (`trips`) reading `at`
  relations.

Tests, red first:
* `tests/test_library_events_away.py`: a run of 3 days shot 5 hours off home time is a trip with
  `timezone` evidence; a camera with home time stays no trip; located beats time zone in
  `away_evidence`; neutral events neither join nor break a run;
* the existing `tests/test_library_events*.py` stay green. The version bump is expected: update only
  the version assertions.

Note: re-cutting the owner's library is a full events run after merge (coordinator, measurement wave).

**Lane 6, `c-kg-groups`: social groups (Sonnet, high; W3).**
Files:
* `requirements.txt`, `requirements-test.txt`, `pyproject.toml` (`graspologic-native==1.3.1`, with a
  comment line naming its use, as the files do);
* `src/domain/graph_groups.py` (pure: graph input, gathering rule, keep rule, Jaccard carry-over);
* `src/services/library/graph/groups.py` (stage `groups`; calls `graspologic_native.hierarchical_leiden`
  with a fixed seed);
* `src/db/repos/graph_reads.py` (G10, G14, G16 if Q5);
* `src/db/repos/graph_entities.py` (group entities).

Read the graspologic-native README and the graspologic `hierarchical_leiden` docs for the exact
signature and cite them in the module docstring. The coordinator installs the new pin into the shared
`.venv` before the lane starts (memory "install new deps before a lane").

Tests, red first:
* `tests/test_graph_groups.py`: two disjoint triangles give two groups; a wedding-sized event does not
  merge them; carry-over keeps the entity at Jaccard 0.6 and makes a new one at 0.3; a group with an
  excluded member is not kept; the same seed gives the same result;
* plan tests G10, G14 (pending wave run).

**Lane 7, `c-kg-triggers`: standout terms, new kinds, titles, about relations (Sonnet, high; W4, after
W3 merged).**
Files:
* `src/domain/event_standout.py` (`TERMS`, `EventFacts` fields, `_terms`);
* `src/services/library/event_standout.py` (reads G8 to G11 for the judged events, one statement each);
* `src/schemas/curation/memories_profile.py` (`StandoutBar` fields, `minimums` fields, `weight_people`
  default);
* `src/services/library/memories/kinds_graph.py` (producers `group`, `last_seen`) and `candidates.py`
  (`PRODUCERS` entries);
* `src/schemas/curation/library_create.py` (`MemoryKind`);
* `src/services/library/memories/builder.py` (writes `about` relations through `write_diff`; `reasons`
  gains the fired terms);
* the excluded-subject anti-join in `src/db/repos/library_memory_reads.py` and
  `src/db/repos/memory_surfaced.py` (or wherever the pick and list statements live; names from the code);
* `src/domain/memory_titles.py` only if a new placeholder is needed; `examples/memory_titles/*.json`
  rows.

Tests, red first:
* `tests/test_event_standout.py`: each new term, and the lower people weight;
* `tests/test_memory_kinds_graph.py`: `last_seen` needs a name and a 365-day gap; `group` needs the
  span; an excluded member drops the group memory;
* `tests/test_memory_titles.py`: "First time in" only with a basis, "Together again" with names;
* plan tests for the changed list and pick statements (pending wave run).

Then `make contracts`.

**Lane 8, `c-kg-api`: served facts (Sonnet; W4 after lane 7).**
Files: `src/schemas/curation/library_people.py`, `src/schemas/curation/library_create.py`, the people and
memories detail services (`src/services/library/people/listing.py`, `src/services/library/memories/detail.py`),
`src/services/library/settings.py` (`home_inferred`), and the layering assertion of 11.7 in
`scripts/codegen/`; the groups route only if Q5 = yes (`src/routers/curation/` library module, thin
handler).
Tests: router contract tests for the new fields, excluded persons absent, and `make contracts` +
`make contracts-check`.

**Lane 9, `c-kg-ui`: frontend surfaces (Sonnet; W5).**
Files: the three pages of section 12, `frontend/src/lib/api_libraryPeople.ts` and
`frontend/src/lib/api_libraryMemories.ts` (types generated from the contract), and component tests next
to them.
Checks: `npm run check`, `npm run build`, the component tests, then the browser check of section 12
(screenshots viewed by the lane, desktop and 430 px).

**Never in a lane:** the owner-library rebuild, the public measurements, the scale bench, the vision
judging. They belong to section 14.

### 13.3 What lane 1 built, and where it differs from the text above

Written by the lane that built it (4 December 2026). The sections above stay the design; this lists the places where the
code differs, so a later lane starts from the code. The relation writer (`graph_relations.py`, G2 to G4) and `HomeModel`
(with `SYMMETRIC` and `Relation` of `graph_model.py`) are written and tested but not yet in the tree: the unused-code
guard needs a caller or a reviewed whitelist entry first. Until they land, `graph_model.py` holds the vocabulary and
`StageResult` only.

* **Migration number.** `0051_knowledge_graph` (the head was `0050_ingest_source_errors_index`, as the plan expected).
* **The GIN index and G4.** Array overlap (`&&`) is not leakproof, so under the forced row-level security of the
  application role the planner cannot use a GIN index through a plain qual (the reason revision 0024 has its definer
  functions). `ix_entity_relations_support` is therefore `GIN (project_id, relation, support)` (the uuid and text operator
  classes of `btree_gin`), and G4 is the definer function `op_relations_touching(relation text, events bigint[])`, which
  reads the bound project and returns `(src_key, dst_key)`. `touched_by_events(session, relation, event_keys)` takes no
  project: the function reads the transaction's own binding.
* **G2 pages whole sources.** `stored_chunk(session, project, relation, after_src, limit)` returns the stored keys of the
  next `limit` source keys after `after_src`, so a source is never split between two pages; continue from the last source of
  a page, an empty page is the end. A stage that chunks by event reads its stored rows through G4 instead.
* **The excluded persons (G18)** are read by `src/services/library/graph/exclusion.py::excluded_persons(session,
  project)`, from the library scope the memories' eligibility reads (the enabled person rules of level `block` or `hide`,
  the live end of the merge chain). It adds no SQL of its own; lane 2 does not write a second G18.
* **Stage versions.** `stages.VERSIONS` is a tuple of `(name, version)` (a module-level dict is per-process state the
  guards refuse; `stages.version_of(name)` reads it); a stage with no version stops the build. The analyser of a stage is `graph.<stage>` with that version and the profile's `graph` numbers, so a version bump
  or a tuned number rewrites that stage's rows. A stage module registers by adding its `(name, stage)` to `stages.STAGES`
  and its `(name, version)` to `stages.VERSIONS`.
* **Scope `people`** runs the stages named in `stages.PEOPLE_STAGES` (`presence`, `copresence`, `groups`).
* **The nightly tick** runs hourly at minute 10 and starts the day's build once the library's local hour is 2 or later
  (the same rule as the memories tick: an evening tick starts the day's build for the library's own date). Advisory lock
  number 68.
* **Test locations.** Unit tests sit with their kind: `tests/domain/test_graph_model.py`,
  `tests/library/test_graph_job_frame.py`, `tests/library/test_graph_profile.py`, `tests/library/test_graph_tick.py`;
  the offline render and plan of the revision are `tests/storage/test_knowledge_graph_offline.py` with the hand-written
  expectations in `tests/db/_graph_schema_plan.py`.
* **Job kind and route files.** `library_graph_build` and its route are in `src/config/job_kinds/library_memories.py` and
  `src/config/task_routes/library_memories.py`, not in files of their own: a new module in both aggregators makes the two
  import lists a clone of 100 tokens, which the duplication ratchet refuses. The task registration is
  `src/tasks/library_graph.py`, as planned.
* **One nightly tick shape.** `src/services/periodic/nightly.py::tick_nightly` is the tick every nightly library job
  shares (the statistics tick uses it too); `library_graph.py` only names the lock, task, job kind, key prefix and hour.

* **Lane 5 (holidays).** The `holidays` stage writes `celebrates` and `birthday_of` through `graph_relations.write_diff`
  (the merged writer). A holiday's key has no year (`graph_occasions.holiday_key`). A celebration meaning does not name a
  person: `birthday_of` needs the person present and a day within one day of the birthday, because no meanings document
  flags a celebration. The eve weight follows 7.7 (the day before or after, 0.5). A holiday entity is created for each key
  seen and is not removed when the settings change: after a change of holiday country or region the old holiday entities
  stay as orphans with no relations. Accepted for now; a later cleanup may remove them. Excluded persons get no
  `birthday_of` rows (fail closed). `occasions_at` (G11) lands with lane 7, its caller.

**Lane 3 (`c-kg-places`) differences.**

* **Places stage.** `src/services/library/graph/places.py` (stage `places`, version `1`); the pure rules are in
  `src/domain/graph_places.py`; `HomeModel` and `Residence` are in `graph_model.py` and the stage builds the model to
  compare its fingerprint with the stored one (a change starts `library_events_build` with `scope = 'full'`; a full events build records the fingerprint it started with as the settings key `home_model_cut` (`graph/home_cut.py`, a machine key that does not move the revision), and every graph build compares the home it wrote with that record, so a start that found the events job busy, or a build that failed, is made again by the next build; the idempotency key carries the day).
* **Residence rule.** A residence needs `home_min_days`, `home_min_span_days` and a share of at least 0.2
  (`RESIDENCE_NIGHT_SHARE`) of its visit days holding a night photo; candidates rank by distinct night days, then visit
  days; a second residence is kept only when its range overlaps the chosen ones by less than half of the shorter range;
  a home's range runs to the day before the next home begins, the first home is open at its start and the last at its end (an owner was at home before the first photo there and is after the last), so the 60 day rule of 7.2 step 6 only gives the order of homes; work places carry the plus or minus 60 day range.
* **Gazetteer place centres** are the mean position of the events located or estimated at the place, not the gazetteer's
  own coordinates (one statement fewer); a place with no event has no centre.
* **At and within.** An event gets `at` to its majority gazetteer place (finest level, weight the share of its located
  photos; estimated: 0.5) and to the frequent place whose circle holds its centre. Trips get no `at` (their title place
  reads the events'). `within`: locality to region to country from the events, and a frequent place to its own place.
* **Statements.** G5 also groups by the photo's place (`photo_places` by key); G6 takes its window bounds as bound
  values (interval arithmetic keeps a qual from an index under row-level security); G8 and `home_inferred` wait for
  their callers (lanes 6 and 8): the unused-code guard refuses code with none.

**Lane 6 (`c-kg-groups`) differences.**

* **Stage.** `src/services/library/graph/groups.py` (stage `groups`, version `1`), registered right after `copresence`
  (so the order is `presence`, `copresence`, `groups`, `holidays`, `places`); the pure rules are in
  `src/domain/graph_groups.py`. Reads, then the Leiden run in a thread (`asyncio.to_thread`), then every write in one
  transaction. `graspologic-native==1.3.1` is pinned in `requirements.txt`, `requirements-test.txt` and `pyproject.toml`
  (MIT; `ATTRIBUTION.md` has its entry, which is a file the card did not list).
* **`max_cluster_size`.** The function isolates and splits again a cluster with `>= max_cluster_size` members (its own
  docstring), so the call gets `group_max_size + 1`: a group of exactly 8 is final. The seed is the constant `SEED`
  (20261204); the edges are sorted, and the same graph gives the same result across processes.
* **New reads (the plan's table has none for them).** G19 `presence_days` (per person, distinct local days of `present_at`:
  the count `important_people` reads), G20 `with_page` (the stored `with` rows by whole sources, keyset) and G21
  `presence_of` (the `present_at` rows of a set of persons), all in `graph_reads.py` with plan tests in
  `tests/db/test_graph_groups_plans.py`; G17 for groups is `graph_entities.groups` (stored groups with their members),
  with `create_groups` and `write_group_details`. The stage needs no G10, G14 or G16 (Q5 is not asked): G10 (lane 7) and
  G14 (lane 8) are written and parked with their plan tests in `artifacts_local/PARKED_WORK/c-kg-groups-pending/` and land
  with their callers; G16 is not written.
* **Gathered rows.** `gathered_at.n_photos` is 0: the stored graph holds no photo of a gathering (a lane that needs the
  count adds a photo read). `member.n_photos` is 0 too. A gathering counts the members only (an outsider present does not
  count toward the two thirds and is not in `present`).
* **Persons that make the graph.** Those present on at least `group_min_person_days` days (G19) and not excluded; the
  edges are the stored `with` weights between them. A pair stored in both directions is one edge.
* **A stored group nothing continues** is deleted, unless a person's claim or note keeps it (`pinned_among`, as the
  places stage does). A kept one with at least two present members is rebuilt from the members that are still present
  persons (its gatherings are counted, but the days and span rules are not applied to it); with fewer, it stays as an
  entity with no `member` or `gathered_at` rows and is never continued by a later cluster. The machine label
  ("Group of N") is set when the group is made and is not rewritten when its size changes.
* **Test locations.** `tests/domain/test_graph_groups.py` (rules), `tests/library/test_graph_groups_stage.py` (Leiden and
  the stage with its reads and writers replaced).

**Lane 4 (`c-kg-trips`) differences.**

* **Segmenter.** `SEGMENTER_VERSION` is `'3'`. `segment` and `carve_segmentation` take `home: HomeModel | None` and
  `interpolation: Interpolation | None` (`hours`, `km`; `None`: no estimate). `Shot` gains `offset_min` (the clock
  offset in minutes, set by `shots_of` only where the photo has a UTC time). `Segment` holds `away_evidence` and
  `neutral` (no position, no estimate, fewer than 3 offsets); `away_from_home` is a property of the evidence. A
  `TripSpan` holds the strongest evidence of its events (`located`, then `estimated`, then `timezone`); a trip carved
  from a pinned one takes it from the events that hold its photos. The estimate of a location-less event is the rule of
  7.1 (`library_events.interpolated`, which the places stage's ladder now calls too, so the rule is written once); it
  reads local times like the stage does, and never becomes the event's centre. The time-zone rule is the plan's (3
  shots, 60%, 60 minutes, the home offset read with `zoneinfo` at the photo's own instant). The three numbers and
  the midpoint hours are in `SEGMENTER_PARAMS`. A located centre at home with a clock far from home counts as
  `timezone` (the plan's "any of these holds"); if false trips from a wrong clock show up in the
  measurement, let position decide first.
* **The estimate's numbers** are the `graph` profile's `interpolate_hours` and `interpolate_km`: the events job reads
  them (`events.current_analyser`), they are parameters of the `events` analyser, and the periodic tick asks the same
  function, so a tuned number is a new analyser and every photo is a candidate for a new run.
* **Home model.** `events.home_model(session, project, policy)` replaces `_home_centre`: the residences are the `home`
  rows of G17 (a human `home_place` already won in the places stage), the zone is the `time_zone` setting, `None`
  under `drop`. **`country_code`** is resolved here: the country of the `home_place` setting when it names a country or
  region, else the country of the town (`library_events.town_country`, a primary-key read of `geo_places`) for a
  `locality:` key, else the country of the gazetteer place of the residence that started last. Before the first graph
  build the model has no residence, so only the clock can say an event is away; the places stage finds the residences
  and the events are cut again when they change. The night-place heuristic and its `home_place_suggestion` write are
  gone (`night_place`, the segmenter's night hours): the stored suggestion is still served; lane 8 replaces it with
  `home_inferred`.
* **The graph build** starts after a run (full or incremental) that changed edges and was not cancelled, as
  `library_graph_build` with the scope `full`, keyed by the events job's id and parented to it.
* **Trip title place.** `domain/graph_trips.py` (`title_place`) and G22 `graph_reads.trip_places` (per trip, the
  gazetteer places its events are `at` and how many). The denominator is the trip's events that are at a gazetteer
  place. The "else the country of a time zone that maps to one country" step of 7.4 is **not built**: the graph keeps no
  zone name or offset per event, and an offset alone maps to several countries; a trip with no majority place gets a
  date title. Ask the owner whether it is worth a stored offset.

**Lane 7 (`c-kg-triggers`) differences.**

* **Where the reads are.** G8 to G12, G15, G23 and G25 are in a new module `src/db/repos/graph_trigger_reads.py` (not
  `graph_reads.py`, which holds the stage reads and is long): one module for what the triggers and the memories ask of the
  stored relations. G26 `group_photos` and G27 `person_photos_at` (the pools of the two new kinds) are in
  `library_memory_person_reads.py`, beside `person_photos`. Plan tests: `tests/db/test_graph_trigger_plans.py` (G8 to G12,
  G15, G23, G25) and two steps in `tests/db/test_memory_plans.py` (G26, G27).
* **The reads differ from the table.** G8 `event_places` returns, for each event, the places it is `at` and up to two
  places above each (`within`: a recursive step over the same primary key), each as a `PlaceSight` with its name, its first
  day and its centre, so the first-visit rule can name the country of a town. G9 `reunions` and G23 `gap_medians` take the
  relation (`present_at` for a person, `gathered_at` for a group): the reunion rule of 8.1 reads the previous row and the
  median gap of the same source in both cases. G10 `groups_at` and G11 `occasions_at` drop a group with an excluded member
  and a birthday of an excluded person (section 11, rule 2). G12 also returns the event's start. G15 `about_of_memories`
  is used by lane 7 (the diff of a memory's `about` rows reads the stored ones) and is the read lane 8 serves "about" from.
  New: G23 (median days between a person's or group's days together, `percentile_cont`), G25 `group_candidates`
  (`group_details` by days and span, members, no excluded member, at least two), G26, G27.
* **Standout terms.** `standouts_of(session, project, profile, excluded)` takes the profile and the excluded persons (the
  Events list reads them from its library scope, the producers from `Eligibility.excluded_persons`). The facts are read in
  `services/library/event_graph_facts.py` (one chunk of 2,000 events at a time, one statement per kind of fact) and judged by
  the pure rules of `domain/graph_triggers.py`. `Judged.graph` carries them per event. A trip has no graph facts (no `at`,
  `present_at` or `gathered_at` row points at a trip). The first-visit rule needs a home (`HomeModel`, as the events job
  builds it) and claims nothing without one: a country other than home's needs the home's country, a town needs a residence
  valid on the day; the first day is the event's start day against `place_details.first_seen`; a position known only by the
  camera's clock is no first visit. "Important" is `important_people` (named, or present on `graph.person_min_days` days,
  with `minimums.person_photos` photos); a group is a trigger only through `groups_at`.
* **Numbers.** `minimums.group_span_days` (180) is a field (the plan wrote the number into the text); the last-seen gap of 365
  days and window of 7 days are constants of `domain/graph_triggers.py` (the numbers of Ente's `LastTimeYouSawThem`).
  `weight_people` is 0.3.
* **Kinds.** `group` and `last_seen` are added to `MemoryKind`, the mood, ranking-noun and list-label tables and the title
  table (`why`, rows); the pool of each is read by its producer (`Candidate.photo_keys`, as the rediscovered photos are), and
  `Candidate` gains `group_key`, `members`, `about_event`, `about_persons`, `holiday_key` and `graph`. Neither is in
  `CATALOGUE_ORDER`: the pick's overlap rule (`max_overlap`) decides between them and an event memory of the same photos.
* **Titles.** "Together again" and "First time in" are three new variants (`reunion`, `reunion_people`, `first_place`) of the
  `event` row, not the `person` and `group` variants of the plan: those variants are chosen for any event whose photos
  show a named person, and a title claim needs its own fact. They are chosen only from the event's graph facts; for them the
  meaning's own title row is dropped, because the row of an event kind would hide the claim. A reunion names the important
  persons who are together again when they are named; without a name it is "Together again". A group memory is titled by its
  named members (the plain "Together over the years" without one); a last-seen memory by the person ("The last time with ...",
  its plain row is the date and is never used: the producer needs a name).
* **About.** The build writes the `about` rows in the transaction that stores the memory (`store.write_about`, through
  `write_diff`; the stored rows are read by G15, the subjects are locked first and an erased one is left out). Subjects: the
  memory's person, group (`group_key`), event or trip (and the events of a stay), the event of a last-seen memory, the
  holiday (through `graph_occasions.holiday_key`), a birthday's person, and the places an event is `at` with basis `located`.
  A trip has no place subject (its events' places are not read for it). The weight is the subject's share of the pool's photos
  (a group's: the photos that show two of its members), 1 for an entity the memory is made of. `memory_details.reasons` gains
  `terms` (the graph terms that fired, with their values) when any fired. `GENERATOR_VERSION` is `memories/4`.
* **Excluded subjects.** `Eligibility.excluded_persons` (from the library scope, as the rules stand now) reaches
  `list_page`, `total`, `kind_counts` and the pick's `candidate_page` as one anti-join (`NOT_ABOUT_EXCLUDED`): a memory with an
  `about` row to an excluded person, or to a group with one among its members, is not served. A memory by its id
  (`memory_row`: the detail, the render, the music) is not filtered; lane 8 decides whether the detail refuses it.
* **Not done.** Section 16 Q4 to Q6 are unasked, so no relationship labels, no groups screen and no sensitive-day detection.
  A reunion needs presence, which only events have: a trip is never "Together again".

**Lane 8 (`c-kg-api`) differences.**

* **Reads.** G13, G14 and the two reads the served facts need (`group_members`, `entity_labels`) are in a new module
  `src/db/repos/graph_fact_reads.py` (not `graph_reads.py` or `graph_trigger_reads.py`: one module for what the person and
  memory pages ask of the stored relations). G13 `often_with` returns the other person's wire id, name, days and last day
  (it joins `entities` and `entity_state`, so there is no second read for names) and drops merged and hidden persons as
  well as excluded ones; G14 `groups_of_person` returns the group's wire id and days (top 10, `ORDER BY n_days DESC`), and
  a group left with fewer than two live, visible members is dropped by the service (`people/relations.py`). The bounds are
  in `src/domain/graph_served.py` (`OFTEN_WITH_MAX` 6, `GROUPS_MAX` 10, `ABOUT_MAX` 12), which the wire models read.
  Plan tests: `tests/db/test_graph_fact_plans.py` (pending the wave run).
* **Person.** `often_with` and `groups` are on every `Person` answer (the page and the answers of the person's writes), each
  `[]` before the first graph build. A group serves every live member, the person of the page too, as a `GroupMemberFact`
  (`person_id`, `name`); the plan wrote "member ids and names". The group has no name on the wire (the machine label is
  "Group of N"), and there is no groups route (Q5) and no relationship label (Q4).
* **Memory.** `about` is `MemoryAboutFact` (`kind` person, group, event, trip, holiday or place; `id`; `label`) from G15, the
  subjects strongest first, at most 12. A subject with no name to say is left out (an unnamed person); a group is labelled by
  its named members, an event or trip by the title the events lists serve, a holiday and a place by the name a machine gave
  it. `why` is the sentence of the kind and then one sentence per graph term stored in `reasons.terms`, from a new table key
  `why_terms` of `examples/memory_titles/<lang>.json` (`why_lines` in `domain/memory_titles.py`). Both are on the detail only,
  not on the card.
* **Settings.** `home_inferred` and `home_inferred_since` replace `home_place_suggestion`, which is deleted from the wire,
  `LibraryValues` and the docs (a stored key in an old settings row is never read). `home_inferred` (`settings.py`) reads the
  inferred `home` rows of G17 and the one valid on the library's day; a home from the `home_place` setting is not offered
  back. The existing settings card reads `home_inferred`; the wording "We think home is ... Confirm" is lane 9's.
* **A memory by its id.** `memory_row` (both the card read of `library_memory_views` and the timeline read of
  `memory_timeline_reads`) takes the excluded persons and appends `NOT_ABOUT_EXCLUDED`, so one rule serves the lists and the
  id reads. Every caller reads it through the eligibility's `excluded_persons`, or through `memories/served_row.py` where it
  has none: the page, the candidates, the timeline, the render, the music, the prints, the edits, the refresh and the phone
  title drafts all answer 404 (a write is refused before it is made).
* **Layering.** Rule 10 of `check_layering.py`: `src/services/sharing/` imports no `src.db.repos.graph_*`. The scan also
  reads `from src.db.repos import graph_x` (`_SUBMODULE_PACKAGES`), which the old module-only scan could not see.

## 14. Measurement

Run by the coordinator after W4 is merged and the wave sweep is green. Each check records the host load
(CPU and RAM) and the commit, and is not repeated without a code change.

### 14.1 Public data: homes and trips under sparse GPS

* Data: YFCC100M metadata (Creative Commons Flickr photos; the metadata only, no images). Use 50 users
  with at least 2,000 geotagged photos over at least 2 years. Fetch it with a script under
  `scripts/research/` into a gitignored directory. Commit only the manifest and aggregates.
* Oracle: the home and trip rules run on full GPS.
* Test: hide GPS on 99%, 95% and 90% of photos (uniformly by photo, and by whole days), then run the
  ladder and rules.
* Measures: home found within 2 km of the oracle (share of users); trip recall and precision against
  oracle trips (day-overlap matching); false trips per user-year.
* Bars to adopt the defaults: at 95% hidden, home found for at least 70% of users who have one, trip
  precision at least 0.9 (a false trip is worse than a missed one), and false trips at most 0.2 per
  user-year. If a bar fails, the sweep over the `graph` profile fields picks values that pass. Otherwise
  report it to the owner.

### 14.2 Public data: groups

* Data: PIPA (People In Photo Albums, Flickr albums with identity labels; research use). Identity labels
  stand in for perfect faces, and albums stand in for events.
* Measures: stability (Jaccard of groups across 5 seeds and across a 10% event drop), coverage (share of
  multi-person photos whose people are inside one group), the partition compared with maximal co-present
  sets, and a vision-judge pass on group contact sheets ("do these photos show the same circle of people
  together?").
* Bar: stability at least 0.8, and judged "same circle" at least 4 of 5 on 80% of groups.

### 14.3 The owner's library (aggregates only, private notes)

On the gate stack, with the owner's library re-cut by the new events version, then the graph build and
the memories build:

* **Counts**: nodes per kind; relations per kind; trips by `away_evidence` tier; homes found (count
  only); groups and their size histogram; share of photos with `taken_utc` (the time-zone signal's
  reach); triggers fired per term.
* **Memories**: memories a month before and after (bar: no more than 1.7 + 0.3 event memories a
  month); new memories by kind; share of memories with a graph reason; zero memories about an excluded
  person (a test rule set with one placeholder person excluded, then removed).
* **Contact-sheet review**: blind sheets of every memory that a graph term or kind created or changed,
  shuffled with an equal number of unchanged ones. Two vision models judge them with the research
  rubric (`../memories_curation_research.md` section 1, item 3). Bars: judged "special" at least 3.5 for
  85% of graph-created memories; zero wrong people or place claims in titles; "together again" judged
  right in at least 4 of 5.
* **Owner rating sheet** for the final set, in the existing sheet format under
  `.claude/work/memories_tuning/sheets/` (private).
* **Time**: graph build at most 60 s on this library.

### 14.4 Scale

On the scale seed of the plan tests (the memories plan seeds under `tests/db/`), extended to 130,000
events and 1,000,000 faces: graph build within the job's soft limit (30 minutes), G1, G5 and G7 per
chunk under 500 ms, and request reads G13 to G16 under 20 ms. If the copresence stage dominates, the
`xid8` change-log follow-up (section 3.1) is planned then, not before.

## 15. Standards: how each one is checked

| Standard | Applies how | Checked by |
|---|---|---|
| Integer keys inside, UUIDs outside | Relations join by `entity_key`; the wire serves `entity_id` (person id, group id) | contract tests; layering ratchet |
| SQL only in repositories | `graph_relations.py`, `graph_reads.py`, `graph_entities.py` | `scripts/codegen/` layering ratchet |
| No query per row | grouped, chunked, `unnest` writes; `LATERAL` probes within one statement | plan tests (one statement per chunk) |
| Cursor paging, never OFFSET | keyset on `entity_key`; groups page keyset | plan tests; review |
| An index and a plan test for every statement | section 9 | `tests/db/test_graph_plans.py` as `op_app` |
| RLS and project scoping | `PROJECT` column and the forced policy on every new table | upgrade test; `as_app` plans |
| Bounded pool, one session per request | services reuse `project_tx` | review |
| Thin handlers, long work in jobs | the graph build is a Celery job with a lease | review; job kind tests |
| No dead code, no shims | `_home_centre` is replaced, not kept; no unused stage stubs | `vulture` ratchet; review |
| Library before hand-rolling | DBSCAN (scikit-learn), Leiden (graspologic-native), holidays (`holidays`), zoneinfo | briefs cite the docs |
| Fail closed | excluded-person reads refuse on error; no graph means terms of 0 | tests in lanes 2, 7, 8 |
| Wire contract | `make contracts` in lanes 1, 7, 8 | contract-drift hook |

## 16. Questions for the owner

Each question has a recommendation, and the plan follows it unless the owner says otherwise. They come
in two small batches.

**Batch 1 (affects lanes 3, 4, 6; answer before W2 starts if possible)**

* **Q1. Should the library know which person is you?** Recommendation: **yes, as an optional
  setting**. Most of your photos are taken by you, so you rarely appear in them. With the setting,
  titles can say "You and A", and your own face is left out of groups. Without it, nothing breaks. If
  yes, lane 8 adds `me_person` to `LibrarySettings` and lane 6 removes that person from the group graph.
* **Q2. When the camera wrote no GPS, may a position be estimated from nearby GPS photos or a GPX
  track?** The estimate uses photos within 36 hours and 100 km. Recommendation: **yes, for memories
  only**. It is never shown on the map, never written to the photo, and a real position always wins.
* **Q3. Should a run of standout days with no evidence of travel count as a trip?** Recommendation:
  **no**. It is already one memory through the consecutive-days rule. A trip with no place would be a
  twin with a vaguer title.

**Batch 2 (affects lanes 7, 8, 9; answer before W4)**

* **Q4. Should the app label relationships (partner, family, friend)?** Recommendation: **not now**. The
  evidence is weak on a library where you are behind the camera, and a wrong label in a title is worse
  than none. The co-presence counts are kept, so labels can come later as suggestions you confirm.
* **Q5. Do you want a Groups screen, or only groups on the person page and in memories?**
  Recommendation: **only on the person page and in memories for now**. A groups screen (with the
  `GET .../library/groups` route) can follow once you have seen the groups on your library.
* **Q6. Should the app keep sensitive days (hospital, funeral) out of memories automatically?**
  Recommendation: **not automatically yet**. Your exclusion rules (date, place, person) already do it on
  request. Automatic detection needs a measured classifier first and is listed as research.

## 17. References

Official documentation:
* PostgreSQL 18:
  * [WITH queries (recursive, SEARCH, CYCLE)](https://www.postgresql.org/docs/18/queries-with.html);
  * [SELECT](https://www.postgresql.org/docs/18/sql-select.html);
  * [GIN built-in operator classes](https://www.postgresql.org/docs/18/gin.html#GIN-BUILTIN-OPCLASSES);
  * [ALTER TABLE](https://www.postgresql.org/docs/18/sql-altertable.html);
  * [partial indexes](https://www.postgresql.org/docs/18/indexes-partial.html);
  * [row security](https://www.postgresql.org/docs/18/ddl-rowsecurity.html).
* [scikit-learn 1.9 DBSCAN](https://scikit-learn.org/1.9/modules/generated/sklearn.cluster.DBSCAN.html);
  [Python zoneinfo](https://docs.python.org/3.12/library/zoneinfo.html);
  [graspologic partition (hierarchical Leiden)](https://graspologic-org.github.io/graspologic/reference/reference/partition.html).
* Apache AGE: [repository and supported versions](https://github.com/apache/age),
  [releases](https://github.com/apache/age/releases).

Patents (Apple's public filings on the graph):
* [US10324973B2](https://patents.google.com/patent/US10324973B2/en), "Knowledge graph metadata network
  based on notable moments". It covers moment nodes, metadata nodes, and edges kept when confidence and
  relevance weights pass thresholds.
* Related filings: US20170357644 "Notable moments in a collection of digital assets"; US20170357672
  "Relating digital assets using notable moments"; US20200372064 "Mood determination of a collection of
  media content items" (social group nodes linked to moments).

Open-source code:
* Ente memories, `rust/crates/photos/src/memories` in
  [ente-io/ente](https://github.com/ente-io/ente/tree/main/rust/crates/photos/src/memories):
  * `people.rs` (spotlight, you and them, last time you saw them, cooldowns);
  * `trips/bases.rs` (home bases: 0.6 km clusters merged at 1.5 km, activity thresholds, current base);
  * `trips/` (trip detection and surfacing).

Papers:
* Traag, Waltman and van Eck, "From Louvain to Leiden: guaranteeing well-connected communities",
  Scientific Reports 9:5233 (2019), [doi:10.1038/s41598-019-41695-z](https://doi.org/10.1038/s41598-019-41695-z).
* Singla, Kautz, Luo and Gallagher, "Discovery of social relationships in consumer photo collections
  using Markov logic", CVPR Workshops 2008, [doi:10.1109/CVPRW.2008.4563047](https://doi.org/10.1109/CVPRW.2008.4563047).
* Pappalardo, Ferres, Sacasa, Cattuto and Bravo, "Evaluation of home detection algorithms on mobile phone
  data using individual-level ground truth", EPJ Data Science 10:29 (2021),
  [doi:10.1140/epjds/s13688-021-00284-9](https://doi.org/10.1140/epjds/s13688-021-00284-9).
* "Comparison of home detection algorithms using smartphone GPS data", EPJ Data Science (2023),
  [article](https://epjdatascience.springeropen.com/articles/10.1140/epjds/s13688-023-00447-w).
* Platt, Czerwinski and Field, PhotoTOC (2003), and Cooper, Foote, Girgensohn and Wilcox (2005), both
  already cited in `src/domain/library_events.py`.

Private (by path only): the Apple Photos study folder and the memories deep dive named in section 3.

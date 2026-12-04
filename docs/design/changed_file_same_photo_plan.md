# A file edited in place stays the same photo

Plan, 3 Dec 2026. Branch base: `int/consolidate` (3d620c82c). Nothing here is built yet. A lane executes
this file on its own; it needs no other conversation.

## 1. The user's job and the defect

A person keeps their photos in folders that OpenProcessor watches. They fix a photo in another app (a crop,
an exposure change) and save it over the same file. The library must still hold **one** photo for that file:
the same photo, with its albums, favourite, people names and the rest of their state kept, and its derived
data (thumbnails, embeddings, faces, colours, text, place) computed again from the new pixels.

What happens today (found by lane c9-fix6, live on the ch9 health row on w10: two image ids on one path):

- The folder scan keys a file by path and `"<mtime_ns>:<size>"`
  (`src/services/curation/bulk_ingest/folder_scan.py:90`, `source_queue.py:7-11`). An edit gives a new key, so
  the next run sends the file to ingest again.
- Ingest dedup looks only at the content (`src/services/curation/ingest_dedup.py:60-82`, unique index
  `uq_photos_sha256`). New bytes are new content, so a **second photo** is inserted at the same `storage_key`.
- `photos.storage_key` is not unique (`ix_photos_storage_key`). Nothing in `src` updates a photo for a changed
  file at a known path: no statement writes `photos.image_id` or the content columns after insert.
- The old photo's bytes are gone from disk, so the health job's hash check opens a `checksum_mismatch` finding
  for it that never closes (`src/services/library/health_report.py:368-387`). It resolves only when the hash
  matches again (`:393-396`).

## 2. Prior art and the docs read

### Immich (upstream immich-app/immich, commit a51a43856, read only)

- **Detection is by mtime only.** `changeOnDisk` returns `Refresh` when `fileModifiedAt` differs
  (`server/src/services/library.service.ts:42-48`). For external assets the checksum is a hash of the path
  (`sha1Path`, `library.service.ts:518-519`), not of the content.
- **It keeps the asset id.** A refresh queues the post-sync jobs on the existing asset id
  (`library.service.ts:535-541`, `:635-637`). The metadata job updates the same row
  (`services/metadata.service.ts` ~375-385). Uniqueness is `(ownerId, libraryId, checksum)`; there is no
  unique index on `originalPath` (`schema/tables/asset.table.ts:37-47`, `:57-60`).
- **Everything derived runs again:** sidecar, then metadata, then thumbnails, then CLIP, faces and OCR, then
  duplicate detection (`services/job.service.ts:105-120`, `:166-185`, `:249-253`). Each job overwrites its
  output.
- **Faces:** a new detection with IoU > 0.5 against an existing face keeps that face row, with its id and
  person. Unmatched machine faces are deleted. Manual and EXIF faces are never deleted
  (`services/person.service.ts:486-521`).
- **User state is kept** because the row is kept: albums, favourite, archive, stack, tags. User-locked EXIF
  fields are not overwritten (`lockedPropertiesBehavior: 'skip'`, `repositories/asset.repository.ts:143`).
- **Moves are not linked.** A moved file is a new asset, and the old one goes offline
  (`library.service.ts:91-100`). There is no replace-asset path for uploads in the current tree.
- **Stale browser caches are handled with a cache key.** Thumbnail and preview URLs carry
  `c=<thumbhash>` (`web/src/lib/utils.ts:203-238`), so a stable id can serve new bytes.

### This repo

- **The wire id.** `image_id` is the photo's wire id, derived from the content at first ingest
  (`src/db/models/photos.py:3-5`). It is `sha256(imohash)[:32]`, or SHA-256 based when another photo already
  holds that id (`src/services/near_duplicates/content_key.py:25-28`, `ingest_dedup.py:6-11`, `:76-81`). The
  wire rules make it the id the frontend sees: `artifacts_local/plan_hub/chapters/LANE_RULES.md:97-99`.
- **Derived files are named by it.** The key is `projects/<project key>/derived/<kind>/<image id>/<name>`
  (`src/domain/derived_keys.py:1-10`; ch1 `artifacts_local/plan_hub/chapters/1_lanes/INTERFACE.md:483-497`).
  The engine writes a derived file **only when the key is missing**
  (`native/frame_engine/src/photo/derived_files.rs:121-134`). The preview and face thumbnails are served
  `immutable` for a year (`src/routers/curation/library_photos.py:49-52`,
  `src/routers/curation/library_people.py:81`). Grid thumbnails are served `max-age=3600`
  (`src/routers/curation/images.py:71`).
- **Ids derived from it.** A face id is `uuid5(image_id, 'face:<index>')`
  (`src/services/curation/ingest_library.py:185-189`). A crop id is `sha256(image_id|bbox)[:32]`
  (`src/services/detection/geometry.py:44-60`).
- **Re-runs keep what a person decided.** `attach` matches a photo's item and box claims to the objects a run
  found, so a touched item keeps its id across runs (`src/services/record/attach.py:1-23`). A re-run removes
  the output it replaces first (`src/services/curation/ingest_rerun.py:27-55`).
- **The lock rule.** Automation never overwrites human- or import-validated state
  (`src/clients/occ_locks.py`; the SQL twin for re-runs is `src/db/queries/rerun_locks.py`). The claim log is
  append only (`src/db/models/claims.py:1-5`, trigger `claims_append_only`).
- **Follow-on work runs from the analysis ledger.** Any re-run's work list is "no row, another analyser, or
  not `done`" (`src/db/models/analysis.py:1-6`, `src/db/repos/analysers.py:375-397`). The library stages
  (places, meanings, people) take open rows (`src/db/repos/library_stage_runs.py:1-5`).
- **Face grouping.** It assigns faces to persons and reads a person's decisions first
  (`src/services/face_identity/grouping.py:1-18`, `:195-220`). Names live on the person entity.
- **Moves already work.** The `library_source_scan` job repoints a photo whose bytes appear at a new path
  (`src/services/library/source_scan.py:1-25`).
- **Bit rot versus edits.** The ch9 eval kit models bit rot as a byte flip that **keeps the mtime**. Its
  docstring names this defect: "a rewrite with a new time would be read as an edit and ingested as a second
  photo at the same path" (`scripts/bench/_eval_sets_ch9.py:371-388`).
- **Every table keyed by a photo** is listed in the erasure catalogue (`src/services/erasure/catalogue.py:38-208`).
  `tests/storage/test_erasure_catalogue.py` guards that list.
  `native/op_db/schema/head.sql` is stale: its last change is 37c3cda08 on 29 Nov, and it lacks the ch9 to
  ch16 tables. Use the catalogue and `src/db/models/` as the list.
- **Edited copies are not this case.** An edit saved as a **new** file is stacked with its original (ch9 lane
  L-EC, `artifacts_local/plan_hub/chapters/9_lanes/L-EC_edited_copies.md`).
- **The phone feed.** Phone sync marks are keyed by `photo_key`. Their upsert never rewrites the wire columns
  (`src/db/phone_marks.py:82-85`). `photos` has a delete trigger only (`:395-405`).

Standards consulted:

- PostgreSQL 18 `CREATE INDEX CONCURRENTLY`: https://www.postgresql.org/docs/18/sql-createindex.html. The
  repo helper is `src/db/migrations/concurrent.py`.
- RFC 9111 (HTTP caching) and RFC 8246 (`immutable`): a changed resource behind an immutable response needs a
  new URL. Immich's cache key above is the same pattern.

## 3. The rule

**A file in a folder source is identified by its source and relative path.** That is `photos.storage_key`,
`source/<root name>/<relative path>` (`src/clients/photo_path_keys.py:63-70`). An ingest of such a key that
brings **new content** and **edit evidence** refreshes the photo already at that key. The photo keeps its
`photo_key` and `image_id`; the content columns and everything derived from the pixels are computed again.

**Edit evidence.** The incoming file version (`"<mtime_ns>:<size>"`, the queue key's version part) differs
from the version the photo's current content came from (new column `photos.source_version`). This
distinguishes the two cases the folder scan already separates:

- An **edit** writes a new mtime or size, so it is queued and refreshed.
- **Bit rot** keeps both, so it is never queued (`folder_scan.py:1-9`) and stays a `checksum_mismatch`
  finding. Without this check, any re-send of an unchanged version (`requeue_all`, `retry_dead`, a direct API
  call) would refresh a corrupted file and hide the corruption the health report exists to find.

The decision is one pure function, `decide_path_identity`, in the new module `src/domain/photo_refresh.py`.
`key_is_folder` means the key starts with `source/` and not `source/project_state/`. Its inputs are:

| name | what it is |
|---|---|
| `held` | the photo holding this SHA-256 |
| `at_key` | the photo at this `storage_key` |
| `V` | the incoming version |

| Case | Outcome | Result on the wire |
|---|---|---|
| `held` is `at_key` (same bytes, same path) and `V` differs from `at_key.source_version` | **touched**: `source_version = V`, nothing derived again, no engine call | `duplicate` of that photo |
| `held` exists and is not `at_key` (the file now holds another photo's bytes) | **conflict**: nothing changes; the path's photo keeps its open finding, now naming the other photo (section 7) | `duplicate` of `held` (today's behaviour) |
| `held` exists, no photo at the key | today: `duplicate` (a copy, or a move the source scan repoints) | `duplicate` |
| no `held`, `at_key` exists, `key_is_folder`, `V` given and `V != at_key.source_version` (NULL counts as different) | **refresh** `at_key` | `success`, `refreshed: true` |
| no `held`, `at_key` exists, and `V` missing or equal | **refused**: nothing changes (an unversioned send, or bit rot) | `failed`, `error_kind='content_changed_in_place'` (terminal) |
| no `held`, `at_key` exists, key not a folder key | cannot happen (store keys are content addressed) | `failed`, `content_changed_in_place` |
| no `held`, no `at_key` | **new** photo with `source_version = V` | `success` (today) |
| `at_key.media_kind = 'video'` | refused: videos are registered by the metadata scan, not this path | `failed`, `content_changed_in_place` |

Other sources:

- **Moved file** (new path, same bytes): the source scan already repoints the photo
  (`source_scan.py:11-16`), and the ingest of the new path answers `duplicate`. This is unchanged.
- **Moved and edited** (new path, new bytes): there is nothing to link by, so it is a new photo, and the old
  photo becomes `missing` through the source scan. This is the same as Immich (`library.service.ts:91-100`).
- **Upload, combine and dataset-import copies:** the key is a content-addressed store original
  (`store/projects/<key>/originals/<xx>/<sha256>`) or a project-state copy. The path has no meaning, so these
  never refresh. Immich has no replace path either.
- **S3 object sources:** the object is kept as a content-addressed original, and a new ETag is a new
  photo. The old photo keeps its bytes, so there is no finding. Applying the rule to objects (same bucket and
  key, new ETag) is a **follow-up**, not this plan. The coordinator files it as an issue when this merges.

## 4. Identity

| Field | After a refresh | Why |
|---|---|---|
| `photo_key` | **kept** | Every user-state row joins on it (catalogue) |
| `image_id` (the wire id) | **kept** | The brief requires it, and Immich and Apple Photos keep the asset id. It keeps every link, the phone's id, `ingest_source_files.image_id`, claims on crop and face ids, and `photo_provenance.origin_image_id` in other projects valid |
| `imohash`, `content_sha256`, `size_bytes`, `width`, `height`, `frame`, `decode_route` | **new** | These are the content |
| `source_version` (new) | **new** | The edit evidence |
| `source_state` | `present` | The file is there |
| `ingest_run_tag`, `ingest_job_id`, `ingest_request_id` | the refreshing run's | Run follow-ups find the photo by run |
| `storage_key`, `source`, `source_identifier`, `created_at`, `client_metadata`, `media_kind` | **kept** | |

**What changes because `image_id` no longer names the bytes, and how each is handled:**

1. **Derived files under the same key.** The engine skips existing keys (`derived_files.rs:129-131`). So before
   the engine call of a refresh, the stage calls
   `get_photo_path_client().forget_derived(project_key, [image_id])` (`src/clients/photo_path.py:480`, the call
   erasure uses at `src/services/erasure/files.py:333`). The engine then writes new thumbnails and crops, and
   previews are re-rendered lazily from the file, which already holds the new bytes. If the refresh fails
   after this point, the photo shows the new pixels with its old record until the retry; the queue retries
   non-terminal failures.
2. **Browser caches.** Every served URL of a photo's original or derived files carries
   `c=<content cache key>`. The key is the first 12 hex digits of `content_sha256`, else of `imohash` (that
   column may be NULL). The helper is `cache_key()` in `src/domain/derived_keys.py`. Face thumbnail URLs
   carry the key of their photo. The routes accept and ignore `c`. The immutable headers stay correct because
   the URL changes with the bytes.
3. **Face ids.** A new face on a refreshed photo that is not matched to a kept face gets
   `uuid5(image_id, f'face:{content_sha256[:16]}:{index}')`, never `face:{index}`, which a kept face may hold.
   The same bytes still give the same ids.
4. **Old bytes coming back.** If a later file has the photo's old bytes, `content_image_id(old imohash)` is
   still taken by this photo. The existing rule then derives the new photo's id from SHA-256
   (`ingest_dedup.py:78-79`, `ingest_index.py:478-481`), so there is no collision.
5. **`by_content`.** `GET .../library/photos/by_content/{image_id}` must answer "held" only when the photo
   still holds the bytes that id names: `content_image_id(imohash) == image_id` or
   `content_image_id(sha256) == image_id`. Change it in its route handler
   (`src/routers/curation/library_photos.py:58-75`, through its service).
6. **The phone.** A `photos` UPDATE trigger, fired when the content changes, marks the photo, and the feed's
   `photo.v1` row carries `content_key`, so the app fetches the files again (lane P).

**Considered and rejected: give the photo the new content's id.** It keeps the content-derived invariant, but
it breaks the brief and Immich's practice, and it costs more:

- A tombstone or `replaces` line in the phone protocol, since marks are keyed by `photo_key`.
- A table of retired ids, so that old bytes coming back do not take crop and face ids still held by kept
  human items.
- Rewriting `ingest_source_files`.
- Every link to the photo would break.

**Doc updates (lane C):**

- `src/db/models/photos.py:3`, `content_key.py:26-27`, the comment at `library_photos.py:50-51` and
  `docs/ARCHITECTURE.md` (the near-duplicates section). Each says: "`image_id` is derived from the content at
  first ingest and stays the photo's id when a folder file is edited in place; the content is
  `content_sha256`."
- `docs/design/photo_library/02_current_system_gap.md:59`, `:258`: cross-project joins by `image_id` hold for
  photos that were never refreshed; `by_content` checks the content (item 5 above).

## 5. Per-table decisions

Every table of `CATALOGUE` (`src/services/erasure/catalogue.py`) gets a decision. The data lives in
`REFRESH_POLICY: Mapping[str, Literal['keep', 'refresh', 'rederive', 'follow', 'na']]` in
`src/domain/photo_refresh.py`. A new offline test, `tests/storage/test_refresh_policy_covers_catalogue.py`,
fails when a catalogue table has no entry, so a later table must be decided too. The codes are:

- `keep`: unchanged.
- `refresh`: updated in place.
- `rederive`: the machine rows are deleted and written again.
- `follow`: decided by the step named.
- `na`: never a folder photo.

| Table / artefact | Decision | How |
|---|---|---|
| `photos` | refresh | `update_photo_content` (section 4 columns) under the photo lock |
| `photo_state` | keep + re-fold | User columns (favourite, pick, hidden, archived, trash, title, caption, stack pick, locked) are kept. The capture-derived columns are re-folded by `attach(..., capture=...)` (`ingest_index.py:837-845`), and claims win (`capture_corrected`, `text_set`) |
| `claims` | keep | Append only. Claims on faces and items that vanish go dormant, as after any detector re-run (`src/services/record/human.py:613-615`) |
| `photo_capture` | rederive | The new capture read, `capture_row` (`ingest_index.py:609`), through attach |
| `photo_derivatives` | rederive | The upsert in `_photo_rows` (`ingest_index.py:588-612`) |
| derived files (thumbs, crops, face crops, previews) | rederive | `forget_derived` before the engine call (section 4.1) |
| RAW preview file (`raw_previews/<sha>`) | rederive | The new SHA gives a new file. After commit, forget the old path (`_raw_preview`, `src/services/erasure/files.py:92`) |
| `photo_signals` | rederive | The upsert in `store_library` |
| `text_lines` (whole photo, `item_key IS NULL`) | rederive | Delete them first: `put_photo_text` replaces only when there are new lines (`src/db/repos/text_search.py:220-240`). Then the in-transaction write |
| `text_lines` (item), `txt.item_box_text`, `txt.item_line_text`, `box_texts` | follow items | Machine text follows its item or box. A person's `box_text_set` claims are kept |
| `photo_search` | rederive | `refresh_search_copy` (already in `store_library`) |
| `faces`, `face_state`, face vectors | follow the face rule | See below |
| `items`, `item_state`, `detections`, `region_boxes`, `box_state`, `class_opinions`, `item_region_results`, `probe_predictions`, `item_scores`, `item_projections`, `assist_answers`, `item_notes`, `cluster_memberships`, `job_items`, `holdout_near_dup_moves` | follow attach | Delete the photo's machine `detections` (`import_id IS NULL`; imported rows are import-validated and not rebuildable, `src/db/repos/results.py:1-12`) before attach, as the re-run path does (`ingest_rerun.py:39-55`). Attach keeps claim-held items and drops vanished ones with their vectors (`attach.py:15-18`) |
| item vectors | follow attach | Matched items get the run's vector. Kept items that no found object matched keep their vector when the geometry is kept, and lose it (with a gap, `record_gaps`, `src/db/repos/vectors.py:330`) when it changed, so a vector of other pixels is never served |
| `analysis_ledger` | rederive | Delete every row of the photo, then the in-transaction writes add exactly the rows a new photo gets (the detector `done` row, `pending_face_work` rows, text, signals). Every follow-on job then sees the photo as new |
| `photo_places` | rederive | Delete; the geocoder writes it again from the ledger |
| `meaning_keep_out` | rederive | Delete; meanings write it again from the ledger |
| `exclusion_candidates` | rederive | Delete; the exclusion sweep runs again from the ledger |
| `photo_exclusions` | keep + re-fold | Human `exclusion_forced` and `exclusion_released` claims win; the sweep re-decides the rest |
| `entity_edges` (photo subject) | split | Delete the edges written by **pixel-derived** analysers (meanings, things, text votes); keep the time- and place-based ones (events, places). Lane D lists the kinds with `rg -n "entity_edges" src --type py` and records them as `PIXEL_EDGE_KINDS` in `src/domain/photo_refresh.py` |
| `membership_state` (albums, keywords) | keep | |
| `memory_member_details`, `memory_details`, `memory_chapters`, `memory_timelines`, `memory_surfaced` | keep | The memories job may re-select from its ledger |
| `photo_provenance`, `photo_files`, `photo_exposure`, `featured_log`, `smart_album_overrides`, `library_import_items`, `automation_runs`, `share_link_photos`, `share_activity`, `share_contributions`, `entity_state.cover_photo_key`, `dataset_export_photos`, `dataset_import_images` | keep | User state and history |
| `render_members`, `print_members` | keep | Documents made from the old pixels stay as made. A print re-export renders from the current pixels |
| `photo_counts`, `sum_deltas` | follow | Maintained by the fold |
| `library_health_findings` | refresh | `resolve_for_photos(session, project, ['missing_original', 'checksum_mismatch'], [photo_key])` and `mark_checked` in the refresh transaction (`src/db/repos/library_health.py:219`, `:320`) |
| `near_dup_members`, `near_dup_edges`, `near_dup_pending`, `near_dup_groups.auto_top_key` | rederive | `enqueue_pending(session, project, 'image', [image_id], 'added')` in the transaction, as for new photos (`ingest_index.py:876-879`). Human `duplicate_verdict` claims are kept |
| photo-subject vectors in every space (frame and others), `vector_gaps` of the photo | rederive | Delete the photo's photo-subject vectors and gaps in every space (`list_spaces`, `delete_vectors`), then the in-transaction frame vector insert. Other spaces (the second encoder) refill from their ledger kind. The lane confirms which job and cites it |
| `ingest_source_files` | keep | `image_id` is unchanged. The new version's row is marked `done` as today |
| `claims.subject_pair_id` | keep | |
| `phone_sync_marks` | mark | Lane P |
| `library_videos`, `video_*`, `media_tracks`, `media_track_points`, `video_playables`, `video_caption_text`, `motion_clips` | na | Videos are refused (section 3). A Live photo's motion clip is a separate file in `photo_files` |
| `storage_tree_links` | na | Uploads only |
| `erasure_jobs` | na | |

**Geometry kept.** `geometry_kept(old, new)` is true when `frame` is equal and the aspect ratio
`width / height` differs by at most 0.5 %. When it holds, normalised boxes still point at the same content.
When it does not (a crop or a rotation), nothing is matched by box.

**The face rule** runs in `store_library`, after `lock_faces`, rank 7 (`ingest_library.py:330-373`).

1. Faces of a person's or an import's making (analyser kinds `face_drawn`, `face_region_import`) are **kept**
   untouched, per the lock rule. If the geometry changed, their vectors are deleted (with a gap), so a vector
   of other pixels is never served.
2. Machine faces (`face_detector`), when the geometry is kept: each new face is matched to an old machine
   face. The match uses `iou >= LABEL_IOU_MATCH` (`src/domain/box_overlap.py:11-21`; it is the same 0.5 as
   Immich) and is greedy, best IoU first, one to one. A matched new face **takes the old `face_id`**: the
   `faces` upsert on `(project_id, face_id)` (`results.py:68`) updates the row, so `face_key`, `face_state`
   and every claim on that face (confirmed, rejected) stay. Its vector is replaced (`replace_vectors`).
3. Unmatched old machine faces are deleted, with their face vectors (no foreign key) and `face_state` (by
   cascade). Unmatched new faces are inserted with the refresh face id (section 4.3). If the geometry
   changed, all old machine faces are deleted.
4. `store_face_states` runs over every face of the photo. The `face_grouping` ledger row is `pending`, so
   `library_people_group` places the new faces by its own rules. It reads persons' decisions first and
   compares new faces to persons' reference faces. A person's name is on the person entity, so a re-detected
   face lands in the named person by the same rules as any new face.

**Manual edits that may no longer fit the new pixels** are human-owned: boxes, drawn faces, region boxes,
`geometry_set`, `item_drawn`. The refresh **never moves or deletes them** (the lock rule; automation may not
undo a person's work). When the geometry changed, the result reports
`human_geometry_kept: <count>` and the photo's machine output is still fully re-derived. Fixing a box is the
person's call. This residual is named in section 11.

- **Rotation:** there is no rotation claim kind (`src/domain/claim_kinds.py:45-101`). Orientation is
  `photos.frame`, refreshed from the file.
- **Captions and titles:** human `text_set` claims win in the fold. The file's own title and caption are
  re-read.
- **Trash, lock and erase:** these are kept as user state. A file whose new bytes were erased before stays
  erased (`src/routers/curation/ingest.py:184-196`, ruling M13), so there is no refresh. A photo under
  erasure is gone when the refresh's re-read under the lock finds no row; that attempt fails and a retry
  stores a new photo.

## 6. The job path (reuse the ingest, no second pipeline)

```
folder scan (new mtime:size -> new queue key; unchanged)
  -> bulk run claims rows -> HttpBatchSender POST .../ingest/batch, now with items[].version
  -> route: fingerprint (Rust front) -> service.ingest_batch(files, paths, versions)
  -> resolve_stored_contents(files, versions): one read by SHA-256, one by storage key  (decide_path_identity)
       touched  -> set_source_versions, answer duplicate
       refused  -> answer failed content_changed_in_place
       refresh  -> PhotoJob.resolved.refreshes = StoredAtKey(...); image_id = the stored one; created = True
  -> stage_engine: refresh -> forget_derived([image_id]) then the normal engine call + capture read
  -> commit_group (ONE transaction): imohash locks (rank 3), SHA check, original-hash locks,
       refresh rows: lock photo (rank 5), re-read (same storage_key, same old content_sha256 and
       source_version, else fail "changed meanwhile; retry"), clear machine rows (section 5),
       update_photo_content, resolve findings, mark as inserted+refreshed
       -> attach (rank 5-6) -> vectors -> store_library (faces rank 7, face rule) -> ledger -> near-dup marks
  -> after commit: forget the old RAW preview path (when the route was RAW)
```

- **Interfaces fixed by this plan.** Lanes code against these exactly.
  - In `src/db/repos/photos.py`:
    - `@dataclass(frozen=True) class StoredAtKey: photo_key: int; image_id: str; content_sha256: bytes | None; source_version: str | None; width: int; height: int; frame: int; media_kind: str`
    - `photos_at_keys(session, project_id, keys: Sequence[str]) -> dict[str, StoredAtKey]`
    - `set_source_versions(session, project_id, rows: Sequence[tuple[int, str]]) -> int`
    - `NewPhoto.source_version: str | None = None`
  - New `src/db/repos/photo_refresh.py`:
    - `update_photo_content(session, project_id, photo_key, content: PhotoContent) -> None`
    - `clear_refreshed(session, project_id, photo_keys: Sequence[int], pixel_edge_kinds: Sequence[str]) -> None`
      deletes machine detections, whole-photo text lines, `photo_places`, `meaning_keep_out`,
      `exclusion_candidates`, pixel-derived photo-subject `entity_edges` and all `analysis_ledger` rows.
    - `machine_faces(session, project_id, photo_keys) -> list[OldFace]`
    - `PhotoContent` holds the section 4 columns.
  - `src/services/curation/ingest_dedup.py`: `Resolved` gains `refreshes: StoredAtKey | None = None`,
    `touched: int | None = None` (a photo key) and `refused: bool = False`.
  - `src/domain/photo_refresh.py`: `decide_path_identity`, `geometry_kept`, `match_faces`,
    `refreshed_face_id`, `REFRESH_POLICY`, `PIXEL_EDGE_KINDS`.
  - Wire:
    - `IngestBatchItem.version: str | None`, pattern `^[0-9]+:[0-9]+$`, documented "the folder file's
      `mtime_ns:size`; given by folder runs; without it a changed file at a known path is refused".
    - `IngestResult` and its two wire twins (`src/services/curation/ingest_models.py:92`,
      `src/routers/curation/_common_models.py:31`, `src/schemas/curation/internal_ingest.py:102`) gain
      `refreshed: bool = False` and `human_geometry_kept: int = 0`.
    - Error kind `content_changed_in_place` is added to `TERMINAL_ERROR_KINDS`
      (`src/services/curation/bulk_ingest/source_queue.py:44-55`).
- **Who sends the version.**
  - The sender adds `'version': version_of(file_key)` per item (`sender.py:139`; `version_of` is at
    `source_queue.py:87`; the claimed rows carry `file_key`, `ledger.py:54`).
  - `POST /ingest/directory` (`src/routers/ingest/directory.py`) computes it from `stat`, with a helper
    `file_version(stat)` moved out of `folder_scan.py:90` so the two cannot drift.
  - A single-file `POST /ingest` passes none.
- **Concurrency.**
  - **Two versions of one path in flight.** Both resolve to the same photo. The first commits; the second's
    re-read under the photo lock sees another `content_sha256` and fails with a retryable kind. Its retry
    resolves again: either `duplicate` (same bytes) or a refresh against the new state.
  - **Two never-seen versions of a new path.** The new unique index `uq_photos_storage_key` makes the second
    insert fail. The group falls back photo by photo (`ingest_index.py:902-933`), that photo fails
    retryably, and its retry refreshes.
  - No in-process locks are used (memory: multi-user, ~30 workers). All locks are the existing ranked
    advisory and row locks (`commit_group` docstring, `ingest_index.py:1-36`). The bulk run is already under
    its job lease (`src/clients/job_lease.py`). The refresh adds no job and no lease.
- **Size ratchet.** `ingest_index.py` is 982 lines, so the refresh step lives in the new
  `src/services/curation/ingest_refresh.py`. `ingest_index.py` only routes refresh rows to it and adds
  `group.refreshed`. `store_new_photos` gains a `refreshing` argument so the imohash locks stay one sorted
  call.
- **Guard test.** `tests/library/test_library_photo_writers.py` pins the writers of library photos. Add
  `update_photo_content` to it, as the one writer that changes a photo's content.

## 7. Health findings

- **Refresh.** The refresh transaction resolves the photo's `checksum_mismatch` and `missing_original`
  findings and stamps `checked_at` (section 5), so the edit closes them at once. A later health run hashes the
  new content as sound and would resolve them anyway (`health_report.py:393-396`).
- **Bit rot** (same mtime and size): there is no refresh, and the finding stays open. This is correct and
  matches the eval kit.
- **Conflict** (the file now holds another photo's bytes): nothing is merged and nothing is trashed. A merge
  needs a person (ch9 decision 6, `9_library_completeness.md:243`). The finding stays open, and its detail
  names the other photo: `_check_content` looks up `photos_by_sha256` for the found hash and adds
  `DETAIL_SAME_AS` with `health_words.file_name` of that photo (`health_report.py:378-387`,
  `src/domain/health_words.py`). The person trashes one photo or dismisses the finding.
- **An edit that kept both mtime and size** looks like bit rot and stays a finding. This is a named residual,
  and Immich has the same limit.

## 8. Migration

There is one revision, the next free number at merge, for example
`src/db/migrations/versions/0045_photo_source_identity.py`. Models change in `src/db/models/photos.py`.

1. Add the column `photos.source_version text NULL`.
2. Backfill `source_version` for folder photos from the latest `done` `ingest_source_files` row with the
   photo's `image_id`, using `split_part(file_key, E'\x1f', 2)`. One set statement; rows with none stay NULL,
   which counts as "different" (section 3).
3. Count the groups with more than one photo per `(project_id, storage_key)`. If there are any, **fail closed**
   with the count per project and the instruction to run
   `scripts/curation/repair_same_path_photos.py --project <slug>`. On test data the alternative is to wipe
   the project and ingest again (owner rule: wipe and re-ingest beats a complicated migration).
4. Create `CREATE UNIQUE INDEX CONCURRENTLY uq_photos_storage_key ON photos (project_id, storage_key) INCLUDE
   (photo_key)` through `src/db/migrations/concurrent.py`, then drop `ix_photos_storage_key`, which is
   redundant. Prefix range scans by the source scan still use the new index.
5. The downgrade drops the index and the column.

**Production.** No released version has the `photos` table: v0.6.0 is the last tag and 0.7.0 is not cut. A
fresh install gets the index from the head schema. Dev installs with defect rows, like the owner's library on
w10, need the repair. `scripts/curation/repair_same_path_photos.py` (lane H) works as follows:

- `--dry-run` (the default) lists each group with its photo keys and the human-claim count per photo.
- `--apply` keeps the **oldest** photo in each group (it holds the user state from before the edit). It
  erases the newer ones through the existing erasure job (`erase_photos`,
  `src/services/erasure/runner.py:406`; erasure is the one path that may delete claims). It then sends the
  path once through the ingest with its current version, so the kept photo is refreshed.
- A group whose newer photos carry human claims is **refused** unless `--include-claimed` is given.

`head.sql` is regenerated by the coordinator with `scripts/codegen/dump_schema.py` in the wave; it needs a
database.

## 9. Tests

Each test is seen red before the fix.

**Offline (in lanes):**

- `tests/domain/test_photo_refresh.py`
  - `decide_path_identity`: every row of the section 3 table, one case each.
  - `geometry_kept`: equal, a 0.4 % and a 0.6 % aspect change, a frame change.
  - `match_faces`: one to one, IoU 0.5 matches and 0.49 does not, best first, drawn faces never matched.
  - `refreshed_face_id`: deterministic, and never equal to `face_id_of(image_id, i)`.
- `tests/storage/test_refresh_policy_covers_catalogue.py`: every `CATALOGUE` table has a `REFRESH_POLICY`
  entry.
- `tests/curation/test_ingest_version_wire.py`
  - `IngestBatchItem.version` pattern.
  - The sender puts `version_of(key)` per item.
  - `file_version` equals the folder scan's key part.
- `tests/curation/test_cache_key_urls.py`
  - `thumbnail_url`, `file_url`, the preview URLs, `face_thumbnail_url` and the crop thumbnail `v` all carry
    the content key.
  - The routes accept `c`.
- Frontend (`npm run check`, vitest): the photo strip and grid helpers use the served URLs
  (`frontend/src/lib/library/photoViewerState.svelte.ts:41`, `frontend/src/lib/api_libraryMetadata.ts:129`,
  `frontend/src/lib/api_images.ts:92`).
- `tests/phone/test_marks_cover_view_tables.py` passes with the new trigger. A unit test checks that
  `photo_row` carries `content_key`.

**Database (pending wave run; lanes write them and do not run them):**

- `tests/db/test_photos_at_keys_plan.py`: the plan of `photos_at_keys` as `op_app` uses
  `uq_photos_storage_key` (`tests/db/_app_plan.py`).
- `tests/db/test_photo_source_identity_migration.py`
  - Duplicates make the revision refuse with the message.
  - Without duplicates, the index exists and `source_version` is backfilled.
- `tests/library/test_changed_file_same_photo.py`, with Postgres and the engine fake (`tests/_engine_fake.py`):
  - **The exact scenario.** Ingest `a.jpg` from a folder source through `scan_folder` and a bulk run.
    Favourite it, add it to an album, confirm its face to a named person and set a title. Rewrite `a.jpg` in
    place with other bytes and a new mtime (`os.utime` forward), scan again and run again.
    - There is exactly one `photos` row at the key, with the same `photo_key` and `image_id`, and a new
      `content_sha256`, `size_bytes` and `source_version`.
    - `photo_derivatives.thumbhash`, `photo_capture` and the faces are refreshed, and the frame vector
      changed.
    - The favourite, album membership, title, person name and confirmed face are kept (geometry kept, IoU
      match).
    - The ledger equals a new photo's.
    - No open `checksum_mismatch` or `missing_original` finding.
    - The engine fake saw a `forget_derived` for the image id before the engine call.
  - **Pure touch.** Same bytes, new mtime: the new queue row is `done` with the same image id, the result is
    `duplicate`, the engine fake got no call, `source_version` holds the new version and nothing else
    changed.
  - **Bit rot.** One flipped byte with the mtime kept (`write_keeping_mtime`): nothing is queued, and a forced
    re-send of the same version answers `content_changed_in_place`. The photo is unchanged and the health
    check's finding is open.
  - **Conflict.** `a.jpg` is overwritten with `b.jpg`'s bytes: `duplicate` of b. `a`'s photo is unchanged and
    its finding names b.
  - **Crop edit** (aspect changes): all old machine faces are replaced, a drawn face is kept, and
    `human_geometry_kept` counts the kept human boxes.
  - **Race.** Two refresh attempts of one photo: one wins and the other's retry is `duplicate`. Two inserts of
    a never-seen path: one photo.
- **Live check row.** `scripts/bench/_eval_sets_ch9.py` gets a fourth fault, `edited`: a rewrite of another
  photo with new bytes and a **new** mtime. The health row's checker
  (`rg -n "checksum_mismatch" scripts/bench`) expects exactly one photo at that path, the same image id,
  `refreshed`, and no finding. The `flipped` row's expectation is unchanged. Update the docstring at `:374-376`
  to say an edit is refreshed in place. The coordinator runs the row on w10 in the wave and records it in the
  ch9 eval ledger.

## 10. Lanes

All lanes are Sonnet. Each works in its own worktree under `.claude/worktrees/<name>`, follows
`artifacts_local/plan_hub/chapters/LANE_RULES.md`, commits one concern per commit with hooks on, and runs only
the light checks: offline tests of the touched area, pre-commit on touched files, and `make contracts` when
the wire changes. No database, compose or GPU runs. Each brief cites the docs read for the packages touched
(SQLAlchemy 2 Core, PostgreSQL 18, FastAPI query parameters).

| Lane | Effort | Files (exact) | Depends on |
|---|---|---|---|
| **S** schema and repos | high | `src/db/migrations/versions/<next>_photo_source_identity.py`, `src/db/models/photos.py`, `src/db/repos/photos.py` (`StoredAtKey`, `photos_at_keys`, `set_source_versions`, `NewPhoto.source_version`, insert values), `src/db/repos/photo_refresh.py` (new), `tests/db/test_photos_at_keys_plan.py`, `tests/db/test_photo_source_identity_migration.py` | none |
| **D** domain rules | medium | `src/domain/photo_refresh.py` (new), `tests/domain/test_photo_refresh.py`, `tests/storage/test_refresh_policy_covers_catalogue.py` | none |
| **C** cache keys and URLs | medium | `src/domain/derived_keys.py` (`cache_key`); `src/services/curation/image_facts.py` (`thumbnail_url` and `file_url` take the key; mypy then finds every caller; update each one and its read to select `content_sha256`, `imohash`); `src/services/library/timelines.py:179`, `src/services/library/photo_detail.py:175`, `:325`, `src/services/library/tiles.py:103`, `src/services/library/people/listing.py:49-51` and its callers; `src/services/curation/wire_record.py:442`; `src/routers/curation/images.py:89-97`, `:250-256` (ETag on the content key, not `image_path`); routes `library_photos.py` (preview, `by_content` check), `images.py` (thumbnail, file), `library_people.py` (face thumbnail) accept `c`; the docs in section 4; `frontend/src/lib/api_libraryMetadata.ts`, `frontend/src/lib/api_images.ts`, `frontend/src/lib/library/photoViewerState.svelte.ts`; `contracts/`; `tests/curation/test_cache_key_urls.py` | none |
| **B1** resolution and wire | high | `src/services/curation/ingest_dedup.py`, `src/services/curation/ingest.py` (identity, `PhotoJob` and `ImageContext` gain `refreshes` and `version`), `src/services/curation/ingest_batch.py`, `src/routers/curation/ingest.py` (`IngestBatchItem.version`), `src/routers/ingest/directory.py`, `src/services/curation/bulk_ingest/sender.py`, `src/services/curation/bulk_ingest/folder_scan.py` (`file_version`), `src/services/curation/bulk_ingest/source_queue.py` (terminal kind), `src/services/curation/ingest_models.py`, `src/routers/curation/_common_models.py`, `src/schemas/curation/internal_ingest.py`, `src/services/curation/dataset_import/already_stored.py` (passes no versions: imports never refresh), `contracts/`, `tests/curation/test_ingest_version_wire.py` | S and D interfaces (section 6) |
| **B2** the refresh commit | high | `src/services/curation/ingest_refresh.py` (new), `src/services/curation/ingest_index.py` (route refresh rows, `group.refreshed`, frame vector replace, ledger, findings), `src/services/curation/ingest_stage.py` (`forget_derived` before the engine), `src/services/curation/ingest_library.py` (face rule, `refreshed_face_id`), `tests/library/test_library_photo_writers.py`, `tests/library/test_changed_file_same_photo.py` (pending wave) | B1's first commit (the dataclasses), S, D |
| **P** phone marks | medium | `src/db/phone_marks.py` (a `('photos', 'update')` trigger fired only when `content_sha256` changes; the photo-mark upsert also sets `wire1`), its migration (same revision family as S or the next number), `src/services/phone/feed.py` (`photo_row` adds `content_key`), the phone wire schema it serialises, `contracts/`, `tests/phone/test_marks_cover_view_tables.py` | S (column) |
| **H** health, eval kit, repair, docs | medium | `src/services/library/health_report.py` (`DETAIL_SAME_AS`), `src/domain/health_words.py`, `scripts/bench/_eval_sets_ch9.py` and the health row checker, `scripts/curation/repair_same_path_photos.py` (new; header, `--help`, dry run by default), `docs/ARCHITECTURE.md`, `docs/CURATION.md` (folder sources: edits are refreshed), the docs-site library page on folder sources, `CHANGELOG.md` (Fixed) | B2 merged (expectations) |

**Order:** S, D, C and P start together. B1 starts once S's and D's first commits exist; B2 starts on B1's
first commit. H goes last. The coordinator merges all of them into `int/consolidate` with `--no-ff` and runs
**one** wave:

- `.venv/bin/pre-commit run --all-files`, plus pre-push.
- The offline suite: `.venv/bin/python -m pytest tests/ -q --no-cov -m 'not live and not families'`.
- The database tests above.
- `make contracts-check`.
- `cd frontend && npm run check && npm run build`.
- `scripts/codegen/dump_schema.py` to regenerate `head.sql`.
- `.venv/bin/python scripts/docs/check_docs_vs_code.py`.
- The ch9 health row on w10, with the new `edited` fault.

Reds go back to one lane.

**Standards check per lane** (the reviewer asks each):

- Integer keys inside, wire ids outside: `StoredAtKey` stays inside the services.
- SQL only in `src/db/repos/`.
- No query per row: every new read is one set statement.
- An index and a plan test for `photos_at_keys`.
- The lock order kept as in section 6.
- No new in-process locks.
- Contracts regenerated in the same commit as the wire change.
- No dead code: `ix_photos_storage_key` is dropped, and the docstring at `_eval_sets_ch9.py:374-376` is
  updated.

## 11. Decisions, owner questions and residual risks

**Owner decisions needed: none.** Every choice follows cited prior art (Immich keeps the asset id and re-runs
everything derived; it matches faces at IoU 0.5; it cache-keys URLs) and the repo's own rules (the lock rule,
the append-only claim log, ledger-driven re-runs, the bit-rot model of the ch9 eval kit). Two touchpoints for
the coordinator:

1. **The phone app** must re-download a photo whose `content_key` changed. The app code belongs to the phone
   session, so tell it when lane P merges.
2. **Running the repair `--apply` on the owner's library** erases the newer duplicate rows through the erasure
   job. It runs only when the owner asks, per his rule on deletes; `--dry-run` shows what it would do.

**Residual risks:**

- After a crop or rotation, kept human boxes and drawn faces point at other pixels. The refresh reports
  `human_geometry_kept` but does not move them (the lock rule).
- An edit that keeps both mtime and size is treated as bit rot and stays a finding. Immich has the same limit.
- If a refresh fails after the derived-file purge, the photo shows the new pixels with its old record until
  the queue's retry.
- Cross-project `by_content` gives a false "not held" when a workspace holds the edited bytes under their
  own id. Its false "held" for the old bytes is fixed (section 4.5).
- S3 object sources keep one photo per object version until the follow-up lands.
- Renders and print documents made before an edit keep the old pixels.
- Lane D must list the analysers that write photo-subject `entity_edges` (`PIXEL_EDGE_KINDS`, found with
  `rg`) before it commits. An unlisted kind defaults to **keep**, which can leave a stale meaning until its
  job re-runs.

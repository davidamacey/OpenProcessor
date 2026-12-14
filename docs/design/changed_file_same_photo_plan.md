# A file edited in place stays the same photo

Status: **built and merged, lane H included** (checked 14 Dec 2026, `int/v080` at `b426208575`): the refresh rules (`src/domain/photo_refresh.py`), the job kind `library_path_repair` (`src/tasks/library_path_repair.py`), the repair script (`scripts/curation/repair_same_path_photos.py`) and the user text (`docs-site/docs/guides/ingest-sources.mdx`). Open: the repair `--apply` on the owner's library waits for his word.

Plan, 3 Dec 2026, revised after an independent review the same day (answers in section 12). Branch base:
`int/consolidate`. A lane executes this file on its own; it needs no other
conversation. Coordinator decision: the photo keeps its `image_id`.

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
- `photos.storage_key` is not unique (`ix_photos_storage_key`, `src/db/models/photos.py:106`). Nothing in `src`
  updates a photo's content columns after insert.
- The old photo's bytes are gone from disk, so the health job opens a `checksum_mismatch` finding for it that
  never closes (`src/services/library/health_report.py:368-387`). It resolves only when the hash matches again
  (`:393-396`).

## 2. Prior art and the docs read

### Immich (a local clone, HEAD a51a43856, read only)

- **Detection is by mtime only.** `changeOnDisk` returns `Refresh` when `fileModifiedAt` differs
  (`server/src/services/library.service.ts:42-48`). For external assets the checksum is a hash of the path
  (`library.service.ts:518-519`).
- **It keeps the asset id.** A refresh queues the post-sync jobs on the existing id (`library.service.ts:535-541`,
  `:635-637`). The metadata job updates the same row (`services/metadata.service.ts` ~375-385).
- **Everything derived runs again:** sidecar, then metadata, then thumbnails, then CLIP, faces and OCR, then
  duplicates (`services/job.service.ts:105-120`, `:166-185`, `:249-253`).
- **Faces:** a new detection with IoU > 0.5 against an existing face keeps that face row, with its id and
  person. Unmatched machine faces are deleted. Manual and EXIF faces are never deleted
  (`services/person.service.ts:486-521`).
- **User state stays** because the row stays. User-locked EXIF fields are not overwritten
  (`repositories/asset.repository.ts:143`).
- **Moves are not linked** (`library.service.ts:91-100`), and there is no unique index on `originalPath`
  (`schema/tables/asset.table.ts:37-47`, `:57-60`).
- **Stale browser caches** are handled by a cache key in thumbnail and preview URLs, `c=<thumbhash>`
  (`web/src/lib/utils.ts:203-238`).

### This repo

- **The wire id.** `image_id` is the photo's wire id, derived from the content at first ingest
  (`src/db/models/photos.py:3-5`; `src/services/near_duplicates/content_etag.py:25-28`). When another photo
  already holds that id, the id is derived from SHA-256 instead (`ingest_dedup.py:76-81`).
- **Derived files are named by it** (`src/domain/derived_keys.py:1-10`). The engine writes a derived file only
  when the key is missing (`engine/crates/frame_engine/src/photo/derived_files.rs:121-134`). Preview and face
  thumbnails are served `immutable` for a year (`src/routers/curation/library_photos.py:49-52`,
  `src/routers/curation/library_people.py:81`).
- **Ids derived from it:** face ids (`src/services/curation/ingest_library.py:185-189`) and crop ids
  (`src/services/detection/geometry.py:44-60`).
- **Re-runs keep what a person decided.**
  - `attach` matches a photo's item and box claims to the objects a run found (`src/services/record/attach.py:1-23`).
  - A re-run first removes the output it replaces (`src/services/curation/ingest_rerun.py:27-55`).
  - The lock rule is the shape of the data: a machine write cannot change what a claim decides
    (`src/domain/fold_locks.py:1-7`). Its SQL twin for re-runs is `src/db/queries/rerun_locks.py`.
  - Claims are append only (`src/db/models/claims.py:1-5`).
- **Follow-on work runs from the analysis ledger.** A re-run's work list is "no row, another analyser, or not
  `done`" (`src/db/models/analysis.py:1-6`; `src/db/repos/analysers.py:375-397`;
  `src/db/repos/library_stage_runs.py:1-5`).
- **Face grouping** reads persons' decisions first. Names live on the person entity
  (`src/services/face_identity/grouping.py:1-18`, `:195-220`).
- **Moves.** The `library_source_scan` job repoints a photo whose bytes appear at a new path, and flips a
  `missing` photo back to `present` when its key is listed again (`src/services/library/source_scan.py:1-25`,
  `:137-147`).
- **In-place refresh with a stable id already exists for videos.** The metadata scan updates a known video's
  row (`src/services/library/video/register.py:13-14`).
- **Bit rot versus edits.** The ch9 eval kit models bit rot as a byte flip that keeps the mtime, and names
  this defect (`scripts/bench/_eval_sets_ch9.py:371-388`).
- **Every table keyed by a photo** is in the erasure catalogue (`src/services/erasure/catalogue.py:38-208`, 84
  tables, guarded by `tests/storage/test_erasure_catalogue.py`). `engine/crates/op_db/schema/head.sql` is stale (last
  change 29 Nov).
- **Erasure.** A photo whose original sits in a source folder leaves a tombstone, and with `quarantine` on its
  file is moved aside (`src/services/erasure/runner.py:204-212`). `ImportPhotos` and `ClipPhotos` skip both
  (`runner.py:297`). `ClipPhotos` (`runner.py:126-130`) is the precedent for removing a photo whose file
  stays. An erasure row names a running `jobs` row (`src/services/library/video/register.py:190-201`).
- **Single-run claims** are the `jobs` fencing token (`src/db/repos/jobs.py:9-14`). CLAUDE.md's
  `src/clients/job_lease.py` does not exist in this tree; that is a doc fix for lane H.
- **Combine** copies a folder photo with the same key (`src/services/projects/combine/storage.py:150-151`) and
  its `image_id` (`record_copy.py:186-191`). It fails a photo whose id the target holds for other bytes
  (`page_plan.py:80-81`).
- **Edited copies are not this case.** An edit saved as a **new** file is stacked with its original (ch9 lane
  L-EC).

Standards consulted:

- PostgreSQL 18 `CREATE INDEX` (https://www.postgresql.org/docs/18/sql-createindex.html): a unique index is
  checked row by row and only constraints can be `DEFERRABLE`, so a partial unique index cannot be deferred.
- Explicit locking (https://www.postgresql.org/docs/18/explicit-locking.html): transaction-level advisory
  locks.
- RFC 9111 (HTTP caching) and RFC 8246 (`immutable`): new bytes behind an immutable response need a new URL.

## 3. The rule

**A file in a folder source is identified by its key**, `source/<root name>/<relative path>`
(`src/clients/photo_path_keys.py:63-70`; not `source/project_state/...`). When an ingest of such a key brings
new content **and edit evidence**, it refreshes the **present** photo at that key. The photo keeps `photo_key`
and `image_id`; its content columns and everything derived from the pixels are computed again.

**The version.** `V = "<mtime_ns>:<size>"` of the file the Rust front hashed: the fingerprint answer gains
`mtime_ns` (lane R). The version therefore belongs to the bytes that were hashed, and no client sends it.
Each photo records the version its current content came from in the new column `photos.source_version`.

**Edit evidence** is either of:

- `source_version` is set and `V != source_version`;
- `source_version` is NULL and V's `mtime_ns` is later than `photos.created_at`. An edit after ingest has a
  newer mtime; bit rot keeps the original, older mtime.

NULL alone is never evidence. Bit rot keeps mtime and size (the eval kit's model), so it is refused and stays
a finding. This holds for every re-send: `requeue_all`, `retry_dead` and direct API calls.

**`decide_path_identity`** in the new module `src/domain/photo_refresh.py` is pure, and its **first match
wins**. It takes three inputs:

| name | what it is |
|---|---|
| `held` | the photo holding the file's SHA-256 |
| `present_at_key` | the photos at the key with `source_state = 'present'`; `missing` ones are ignored |
| `V` | the incoming version, or none for an upload or a store original |

1. **Not a folder key.** The answer is today's: `duplicate` when `held` exists, else `new`.
2. **More than one present photo at the key** (legacy duplicates, or a combine target): `refused`
   (`path_held_twice`, terminal) when `held` is not one of them, else `duplicate`. The repair fixes these
   (section 8).
3. **The photo at the key is a video:** `refused` (`content_changed_in_place`). Videos are refreshed by the
   metadata scan, not here.
4. **`held` is the photo at the key:**
   - with V and edit evidence: `touched` (`source_version = V`, answer `duplicate`, no engine call);
   - otherwise: `duplicate`, nothing written.
5. **`held` exists elsewhere:** `conflict`. Answer `duplicate` of `held` (today's behaviour). The photo at the
   key keeps its finding, which now names `held` (section 7).
6. **A photo at the key with V and edit evidence:** `refresh`.
7. **A photo at the key otherwise:** `refused` (`content_changed_in_place`, terminal). Nothing changes.
8. **Nothing at the key:** `new`, with `source_version = V`.

Case notes:

- **`content_sha256` NULL** (allowed, `photos.py:72`): `held` never matches such a photo, so its first touch
  becomes one full refresh. This is harmless (user state is kept), it happens once, and it is accepted.
- **Moved file** (new path, same bytes): the source scan repoints the photo, and the ingest of the new path is
  case 5 or `duplicate`.
- **Moved and edited:** a new photo, and the old one becomes `missing`, as in Immich.
- **Deleted file, then an unrelated photo saved under the same name:** the old photo is `missing`, so it is
  not in `present_at_key`, and the new file is a new photo (case 8).
  - Today the source scan would flip the old photo back to `present` because its key is listed again.
  - Lane M changes that rule: a missing photo is "back" only when the file at its key fingerprints to its own
    `content_sha256`.
  - Without that change, a person's favourite and names would move onto an unrelated picture.
- **Uploads, combine copies, dataset imports:** these never refresh (rule 1, or no V).
- **S3 object sources:** a new ETag is a new photo with its own kept original. A refresh for S3 is a follow-up
  issue, not this plan.

**One present photo per folder key** is enforced by ingest, not by a unique index (section 8). Ingest takes a
transaction advisory lock on each folder key it writes, together with the imohash locks and sorted with them.
Under those locks it re-reads the key and turns a raced `new` into the transient kind `changed_meanwhile`; the
retry resolves it as a refresh.

## 4. Identity

| Field | After a refresh |
|---|---|
| `photo_key`, `image_id`, `storage_key`, `source`, `source_identifier`, `created_at`, `client_metadata`, `media_kind` | kept |
| `imohash`, `content_sha256`, `size_bytes`, `width`, `height`, `frame`, `decode_route`, `source_version` | new |
| `source_state` | `present` |
| `ingest_run_tag`, `ingest_job_id`, `ingest_request_id` | the refreshing run's |

What follows from `image_id` no longer naming the bytes:

1. **Derived files.** These are deleted only after the engine has answered successfully, and before the
   commit.
   - The stage worker calls `forget_derived(project_key, [image_id])` (`src/clients/photo_path.py:480`, the
     call erasure uses at `src/services/erasure/files.py:333`) right after a successful engine answer for a
     refresh.
   - Everything under the id is then rendered again lazily from the file, which holds the new bytes.
   - A failed engine call deletes nothing, so the old record keeps its thumbnails.
   - The remaining window (a commit that fails after the delete) shows the file's real pixels with the old
     record until the retry. `changed_meanwhile` and `database_busy` are transient.
   - No Rust write-with-replace is needed.
2. **Cache key on every URL.** The key is `cache_key(content_sha256, imohash)`: the first 12 hex digits of
   `content_sha256`, else of `imohash`, defined in `src/domain/derived_keys.py`.
   - One module, `src/services/curation/image_facts.py`, builds **every** URL of a photo's files and crops
     (thumbnail, preview, file, face thumbnail, crop thumbnail, share pictures, near-duplicate member
     thumbnails), always with `c=<key>`.
   - A ratchet test, `tests/codegen/test_photo_url_builders.py`, fails on any other f-string in `src/` that
     ends in `/thumbnail`, `/preview` or `/file` for a photo, face or crop route. Its allow list is only
     `image_facts.py`, plus the route decorators and the render, export and print files, which are not photo
     files.
   - The routes accept and ignore `c`. The frontend uses only served URLs; it may add size parameters to a
     served URL, but it never builds one from an id.
   - The crop preview and region thumbnail ETags hash the content key, not `image_path`
     (`src/routers/curation/images.py:89-97`, `:250-256`).
3. **Face ids.** An unmatched new face on a refreshed photo gets
   `uuid5(image_id, f'face:{content_sha256[:16]}:{index}')`. That can never equal a kept `face:{index}` id, and
   the same bytes still give the same ids.
4. **Old bytes coming back.** `content_image_id(old imohash)` is still taken by this photo, so the existing rule
   derives the newcomer's id from SHA-256 (`ingest_dedup.py:78-79`, `ingest_index.py:478-481`).
5. **Questions about content asked by id.** `GET .../library/photos/by_content/{image_id}` answers "held" only
   when `content_image_id(imohash) == image_id` or `content_image_id(sha256) == image_id`. The change goes in
   `reads.image_present` (`src/db/repos/photo_reads.py`) through `library_holds`
   (`src/services/library/photo_detail.py:337`).
   - Questions about identity by id stay as they are; they are correct because the id is stable. Example:
     the phone member upload's `of` (`src/services/phone/upload_admission.py:74-81`).
6. **Combine.** When the target holds the incoming photo's `image_id` for other bytes, the photo gets the
   SHA-256 id (`content_image_id(sha256_hex)`) instead of failing (`page_plan.py:80-81`). The source's id is
   kept as `photo_provenance.origin_image_id`.
   - Every copied id derived from the image id (crop ids, face ids) is derived again from the new id.
   - If the SHA-256 id is taken too, the photo still fails.
7. **The phone.** `photo_derivatives` already marks a photo when `thumbhash` or `aspect` changes
   (`src/db/phone_marks.py:128-135`). A new `('photos', 'update')` trigger covers the rest, firing only when
   `content_sha256` changes. The `photo.v2` row carries `content_etag` so the app downloads the files again.
   `wire1` needs no update, since `image_id` does not change.

**Doc updates (lane H).**

- The invariant sentence becomes: "`image_id` is derived from the content at first ingest and stays the
  photo's id when a folder file is edited in place; the content is `content_sha256`." It goes in
  `src/db/models/photos.py:3`, `content_etag.py:26-27`, `library_photos.py:50-51`, `docs/ARCHITECTURE.md`
  (near-duplicates) and `docs/design/photo_library/02_current_system_gap.md:59`, `:258`.
- CLAUDE.md's `src/clients/occ_locks.py` and `job_lease.py` lines are corrected to `src/domain/fold_locks.py`,
  `src/db/queries/rerun_locks.py` and the `jobs` fencing token.

## 5. Per-table decisions

`REFRESH_POLICY: Mapping[str, Literal['keep', 'refresh', 'rederive', 'follow', 'na']]` in
`src/domain/photo_refresh.py` holds one entry for each of the 84 catalogue tables, plus `PIXEL_EDGE_KINDS`. The
domain module does not import `services`. The test `tests/storage/test_refresh_policy_covers_catalogue.py`
compares its keys with `{e.table for e in CATALOGUE}` and fails on any difference.

| Tables | Decision | How |
|---|---|---|
| `photos` | refresh | `update_photo_content` under the photo lock (section 6) |
| `photo_state` | follow (re-fold) | User columns are kept. The capture-derived columns are re-folded by `attach(..., capture=...)` (`ingest_index.py:837-845`), and claims win (`capture_corrected`, `text_set`) |
| `claims` | keep | Append only. Claims on faces and items that vanish go dormant, as after a detector re-run (`src/services/record/human.py:613-615`) |
| `photo_capture` | rederive | The new capture read, through attach (`ingest_index.py:609`) |
| `photo_derivatives` | rederive | Upsert of `thumbhash`, `aspect` and `grid_key` (`ingest_index.py:588-612`; these are all its value columns, `src/db/models/gallery.py:342-348`) |
| `photo_signals` | rederive | Upsert in `store_library` (sharpness, exposure, colours) |
| `photo_search` | rederive | `refresh_search_copy` |
| `text_lines` | rederive (whole photo) / follow (item) | Whole-photo lines (`item_key IS NULL`) are deleted first, because `put_photo_text` replaces only when new lines exist (`src/db/repos/text_search.py:220-240`). Item lines follow their item |
| `box_texts` | follow | Machine text follows its box. Human `box_text_set` claims are kept |
| `faces`, `face_state` | follow (face rule) | See below |
| `items`, `item_state`, `detections`, `region_boxes`, `box_state`, `class_opinions`, `item_region_results`, `probe_predictions`, `item_scores`, `item_projections`, `assist_answers`, `item_notes`, `cluster_memberships`, `job_items`, `holdout_near_dup_moves` | follow attach | Machine `detections` (`import_id IS NULL`) are deleted before attach, as the re-run path does (`ingest_rerun.py:39-55`). Attach keeps claim-held and locked items and drops vanished ones with their vectors (`attach.py:15-18`) |
| `analysis_ledger` | rederive | Delete every row of the photo; the transaction then writes the rows a new photo gets |
| `photo_places`, `meaning_keep_out`, `exclusion_candidates` | rederive | Delete; the geocoder, meanings and exclusion sweep write them again from the ledger |
| `entity_edges` | rederive (pixel kinds) / keep (others) | Photo-subject edges of the analyser kinds in `PIXEL_EDGE_KINDS` are deleted. Lane D builds that list with `rg -n "entity_edges" src --type py`. Edges from time and place (events, places) are kept |
| `photo_exclusions` | follow (re-fold) | Human `exclusion_forced` and `exclusion_released` claims win; the sweep re-decides the rest |
| `near_dup_members`, `near_dup_edges`, `near_dup_pending`, `near_dup_groups` | rederive | `enqueue_pending(session, project, 'image', [image_id], 'added')` in the transaction (`ingest_index.py:876-879`). Human `duplicate_verdict` claims are kept |
| `vector_gaps` | rederive | The photo's photo-subject vectors and gaps are deleted in every space, then the frame vector is inserted in the transaction. Ingest writes only the primary space, so a space that is not primary has no vector for the photo until the beat's backfill (`op.periodic.embedding_backfill`, `OP_EMBEDDING_BACKFILL_S`) finds the missing row and embeds it from the new pixels; the same backfill fills the box vectors of the items a claim holds that the run did not find again (`clear_held_box_vectors` deletes them in the refresh transaction) |
| `photo_files` | follow (metadata scan) | Bundle members (sidecar, RAW, motion, edited copy) are separate files the library metadata scan keeps current (`gallery.py:311-336`). The primary file's refresh does not touch them, except the `motion` row of a clip the front derived from an Android motion photo (decision of 5 Dec 2026, section 13): `clear_derived_motion` deletes it, and the motion job writes it again when the new file still is one. An Apple Live Photo's clip is a member file with its own key and stays |
| `library_health_findings` | refresh | `resolve_for_photos(..., ['missing_original', 'checksum_mismatch'], [photo_key])` and `mark_checked` in the transaction |
| `photo_provenance`, `photo_exposure`, `featured_log`, `smart_album_overrides`, `library_import_items`, `automation_runs`, `share_link_photos`, `share_activity`, `share_contributions`, `entity_state`, `dataset_export_photos`, `dataset_import_images`, `membership_state`, `memory_member_details`, `memory_details`, `memory_chapters`, `memory_timelines`, `memory_surfaced`, `render_members`, `print_members`, `ingest_source_files` | keep | User state, history and documents made earlier. `ingest_source_files.image_id` is unchanged |
| `entities`, `event_details`, `event_meanings`, `meaning_details`, `person_details`, `person_links`, `person_share_optouts`, `album_shares` | keep | Keyed by entity, not by photo content |
| `photo_counts`, `sum_deltas` | follow | Maintained by the fold |
| `phone_sync_marks` | follow | Triggers (section 4.7) |
| `library_videos`, `video_frames`, `video_object_tracks`, `video_face_tracks`, `video_captions`, `video_highlights`, `video_caption_text`, `video_playables`, `media_tracks`, `media_track_points`, `motion_clips` | na | Videos are refused (rule 3). A Live photo's clip is its own file; the facts row of a derived Android clip goes with its `photo_files` row (`clear_derived_motion`) |
| `storage_tree_links`, `erasure_jobs` | na | Uploads only, and the job's own row |

Files that are not rows:

- Derived files: section 4.1.
- The old RAW preview (`raw_previews/<sha>`): forgotten after commit (`src/services/erasure/files.py:92`).
- The exported sidecar is keyed by the storage key and holds user edits: follow. Lane D checks whether its
  writer is ledger-driven (`rg -n "sidecar" src/services/library --type py`) and records the answer in the
  policy module.

**Geometry kept.** `geometry_kept(old, new)` is true when `frame` is equal and the aspect ratio differs by at
most 0.5 %. When it is false (a crop or a rotation), nothing is matched by box.

**The face rule** runs in `store_library` after `lock_faces`, rank 7 (`ingest_library.py:330-373`). Lane D
writes the pure planner `match_faces(old, new, geometry_kept) -> FacePlan(keep_ids, delete_keys, insert)`;
lane B applies it.

1. Drawn and imported faces (analyser kinds `face_drawn`, `face_region_import`) are kept untouched. If the
   geometry changed, their vectors are deleted, with a gap.
2. Machine faces, when the geometry is kept: each new face is matched to an old machine face with
   `iou >= LABEL_IOU_MATCH` (`src/domain/box_overlap.py:11-21`), greedily, best match first, one to one.
   - A matched face takes the old `face_id`, so the `faces` upsert on `(project_id, face_id)`
     (`src/db/repos/results.py:68`) keeps `face_key`, `face_state` and its claims.
   - Its vector is replaced with `replace_vectors`.
3. Unmatched old machine faces are deleted, with their face vectors and (by cascade) `face_state`. Unmatched
   new faces get the refresh id (section 4.3). If the geometry changed, every old machine face is deleted.
4. `store_face_states` runs over all the photo's faces. The pending `face_grouping` ledger row lets
   `library_people_group` place new faces by its own rules into the named persons.

**Human geometry is never moved or deleted** (the lock rule). When the geometry changed, the result reports
`human_geometry_kept: <count>`.

- There is no rotation claim kind (`src/domain/claim_kinds.py:45-101`). Orientation is `photos.frame`, which
  is refreshed.
- Title and caption claims win in the fold.
- Trash and lock stay.
- New bytes that were erased before stay erased (`src/routers/curation/ingest.py:184-196`, ruling M13).

## 6. The job path

```
folder scan (new mtime:size -> new queue key; unchanged)
  -> bulk run -> POST .../ingest/batch (paths only; unchanged)
  -> route: fingerprint (Rust front; now with mtime_ns) -> service.ingest_batch(files, paths)
  -> resolve_files(files): one read by SHA-256, one read by storage key -> decide_path_identity
       touched -> set_source_versions, answer duplicate      refused -> answer failed
       conflict -> answer duplicate of held                   refresh -> identity keeps the stored image_id
  -> stage_engine: capture read + engine call as for a new photo; on success, forget_derived([image_id])
  -> commit_group (ONE transaction):
       imohash locks + folder-key locks (rank 3, one sorted call), SHA check, original-hash locks
       refresh rows: lock the photo (rank 5); re-read it (same key, still present, same content_sha256 and
         source_version as resolved, else changed_meanwhile); clear_refreshed; update_photo_content;
         resolve findings; mark it inserted and refreshed
       -> attach (rank 5-6) -> vectors -> store_library (faces rank 7, face rule) -> ledger -> near-dup marks
  -> after commit: forget the old RAW preview path
```

**Interfaces fixed by this plan.** Lanes code against these exactly.

- `src/domain/content_ref.py`: `ContentRef.mtime_ns: int | None = None` (lane R).
- `src/domain/photo_refresh.py` (lane D):
  - `class PathIdentity(StrEnum)`: `NEW`, `DUPLICATE`, `TOUCHED`, `CONFLICT`, `REFRESH`, `REFUSED`.
  - `file_version(mtime_ns: int, size: int) -> str`, also used at `folder_scan.py:90`.
  - `has_edit_evidence(version: str | None, mtime_ns: int | None, stored_version: str | None, stored_created_at: dt.datetime) -> bool`.
  - `decide_path_identity(*, folder_key: bool, held_key: int | None, at_key: Sequence[AtKeyFacts], version: str | None, mtime_ns: int | None) -> Decision(identity, photo_key, refusal_kind)`.
    `AtKeyFacts` holds `photo_key`, `source_state`, `media_kind`, `source_version` and `created_at`.
  - `geometry_kept`, `match_faces`, `refreshed_face_id`, `REFRESH_POLICY`, `PIXEL_EDGE_KINDS`.
- `src/db/repos/library_files.py` (lane S): the existing `photos_by_storage_key` (`:67-78`) becomes
  `stored_at_keys(session, project_id, keys) -> dict[str, list[StoredAtKey]]`.
  - `StoredAtKey` holds `photo_key`, `image_id`, `content_sha256`, `source_version`, `source_state`,
    `media_kind`, `width`, `height`, `frame` and `created_at`.
  - Its four callers in `src/services/library/metadata/bundles.py` (`:293`, `:299`, `:371`, `:378`) take
    `min(photo_key)` of the present rows. The tests that name the old function are updated.
  - This avoids a duplicate reader.
- `src/db/repos/photos.py` (lane S):
  - `NewPhoto.source_version: str | None = None`.
  - `lock_storage_keys(session, project_id, keys)`, in the style of `lock_imohashes` (`:258-292`).
  - `set_source_versions(session, project_id, rows: Sequence[tuple[int, str]]) -> int`.
- `src/db/repos/photo_refresh.py`, new (lane S):
  - `@dataclass(frozen=True) class PhotoContent`, holding the section 4 "new" columns and the run fields.
  - `reread_for_refresh(session, project_id, photo_key) -> StoredAtKey | None`, under the caller's photo lock.
  - `update_photo_content(session, project_id, photo_key, content: PhotoContent) -> None`.
  - `clear_refreshed(session, project_id, photo_keys, pixel_edge_kinds) -> None`: machine detections,
    whole-photo text lines, `photo_places`, `meaning_keep_out`, `exclusion_candidates`, pixel-kind
    photo-subject `entity_edges`, and every `analysis_ledger` row. Each delete is one set statement.
  - `machine_faces(session, project_id, photo_keys) -> list[OldFace]`.
- `src/db/repos/library_health.py` (lane S), for section 7:
  - `upsert_findings_if_current(session, project, job_id, findings, expected: Mapping[int, bytes])`;
  - `mark_checked_if_current(session, project, expected: Mapping[int, bytes])`.
- `src/services/curation/ingest_dedup.py` (lane B):
  - `resolve_stored_contents(contents)` stays unchanged for dataset imports
    (`src/services/curation/dataset_import/already_stored.py:36`).
  - A new `resolve_files(files: Sequence[PhotoFile]) -> list[Resolved]` adds the path identity.
  - `Resolved` gains `identity: PathIdentity = PathIdentity.NEW`, `at_key: StoredAtKey | None = None` and
    `version: str | None = None`.
  - The mixin's `resolve_contents` is replaced by `resolve_files` at its callers (`ingest_batch.py:210`,
    `:240`; `ingest.py:189-191`).
- Wire (lane W, the only owner of `contracts/`):
  - `refreshed: bool = False` and `human_geometry_kept: int = 0` on `IngestResult` and its twins
    (`src/services/curation/ingest_models.py:92`, `src/routers/curation/_common_models.py:31`,
    `src/schemas/curation/internal_ingest.py:102`);
  - the optional `c` query parameter on every photo, face, crop and share picture route;
  - `thumbnail_url` on the neighbours answer the photo viewer reads (lane W finds it from
    `frontend/src/lib/library/viewerContext.ts`, `neighboursQuery`);
  - `content_etag` on the phone `photo.v2` row;
  - a line each for `refreshed`, `content_changed_in_place`, `path_held_twice` and `changed_meanwhile` in
    `docs/design/curation_api_contract.md`.
- Error kinds (lane B, `src/services/curation/ingest_models.py`):
  - `content_changed_in_place` and `path_held_twice` go in `TERMINAL_ERROR_KINDS`
    (`bulk_ingest/source_queue.py:44-55`);
  - `changed_meanwhile` goes in `TRANSIENT_ERROR_KINDS` (`ingest_models.py:43-49`).

**What a refresh does at each `ctx.created` gate.** A refresh has `created = True` plus `ctx.refresh: StoredAtKey`
(`ImageContext`, `ingest_index.py:144`). It is not the re-run case, because a re-run writes no faces, text,
derivatives, capture or frame vector.

| Gate | Behaviour for a refresh |
|---|---|
| whole-frame vector (`ingest_index.py:294`) | computed |
| capture read (`ingest_stage.py:97`, `new_photo=True`) and location policy (`ingest_index.py:908`) | read and applied |
| `_insert_new` (`:522`) | refresh rows go to `refresh_rows()` in the new `src/services/curation/ingest_refresh.py` inside `store_new_photos(..., refreshing=...)`, so the locks stay one sorted call |
| `_find_stored` (`:572`) | not used |
| the result | `success`, `refreshed=True` |

`identify` (`ingest.py:160-202`) turns `touched`, `refused` and `conflict` into results before the engine. The
runner already sends each path once per batch (`runner.py:402-408`), so one path is one job.

**Concurrency.**

- Two versions of one path in flight: the second's re-read under the photo lock fails `changed_meanwhile`
  (transient), and its retry resolves again.
- Two new versions of a never-seen path: the folder-key lock serialises them. The second finds the first
  photo, fails `changed_meanwhile`, and refreshes on retry.
- No in-process locks are used. The bulk run is a job under its fencing token. The refresh adds no job.

**Size.** `ingest_index.py` is 982 lines, so the refresh logic lives in `ingest_refresh.py`.
`tests/library/test_library_photo_writers.py` adds `update_photo_content` as the one content writer.

## 7. Health findings

- **Refresh.** The transaction resolves `checksum_mismatch` and `missing_original` for the photo and stamps
  `checked_at`.
- **Health job race.** The job reads a batch's hashes, fingerprints the files, then writes. A refresh can
  commit in between. The job therefore writes its findings and `checked_at` only for photos whose
  `content_sha256` still equals what the batch read. Lane H calls the conditional statements from section 6
  in `_check_content` (`health_report.py:355-402`). A photo that changed is left for the next run.
- **Bit rot:** no refresh, and the finding stays open (correct).
- **Conflict:** nothing is merged or trashed, because a merge needs a person (ch9 decision 6). The finding's
  detail names the other photo. This is new code: `_check_content` calls `photos_by_sha256` on the found hash
  and adds a new detail key `DETAIL_SAME_AS` in `src/domain/health_words.py`.
- **An edit that kept mtime and size** stays a finding. It is a residual, and Immich has the same limit.

## 8. Migration, uniqueness and repair

**No unique index on `(project_id, storage_key)`.** This is decided by correctness:

- **A full unique index** fails a repoint onto a key a `missing` photo still holds (a delete, then a rename),
  and a combine of two versions of one shared folder key (`storage.py:150-151`).
- **A partial unique index on present rows** fixes the first case but still fails the combine case. Because it
  cannot be `DEFERRABLE`, it also fails a statement that swaps two keys, such as `_REPOINT`
  (`src/db/repos/photos.py:484-496`).
- **Ingest is the one writer that creates folder photos from files.** It enforces one present photo per folder
  key under the folder-key advisory lock and the photo lock (sections 3 and 6). Repoints and combine keep
  their present meaning.
- Legacy duplicates are refused by rule 2 until repaired.

**Revision `0045_photo_source_version`** (lane S; `versions/` ends at 0044):

- It adds `photos.source_version text NULL` and nothing else. It needs no data step and no `CONCURRENTLY`
  build.
- `ix_photos_storage_key` and `ix_photos_storage_key_c` stay.
- The downgrade drops the column.

**Backfill by path** (lane S): a third step, `source_version`, in the `source_backfill` job
(`src/services/source_backfill/job.py:1-40`). It is sliced and pausable like the other steps.

- For the project's folder sources it pages through the `done` `ingest_source_files` rows. It maps each path to
  its key in Python with `file_key(path_of(file_key))` (`src/clients/photo_path_keys.py:63`).
- It sets `source_version = version_of(file_key)` on the photo whose `storage_key` is that key **and** whose
  `image_id` is the row's `image_id`. Both must match, so a copy of the same bytes at another path donates
  nothing.
- Rows that stay unmatched keep NULL, which is governed by the mtime rule in section 3.
- The step starts with the existing source-backfill start path (`params['steps'] = ['source_version']`).

**Repair of legacy duplicates** (lane H): a job kind `library_path_repair`
(`src/config/job_kinds/library_path_repair.py`, `src/tasks/library_path_repair.py`, handler
`src/services/library/path_repair.py`). It is started by `scripts/curation/repair_same_path_photos.py
--project <slug> [--apply] [--include-claimed]`. Without `--apply` it is a dry run.

- **Groups:** present photos with one folder key, more than one per key. Groups that hold a combine copy
  (`photo_provenance.kind = 'combine'`) are listed as "combine copies, left alone" and never touched.
- **The dry run** lists, per group, the photo keys, their `created_at`, the human-claim count per photo, and
  what `--apply` would do. It says plainly that the claims of an erased photo are erased with it.
- **`--apply`:**
  1. It keeps the **oldest** photo, which holds the user's state from before the edit.
  2. It removes the others with a new erasure subject, `SupersededPhotos(PhotoKeys)`, in
     `src/services/erasure/runner.py`. The subject joins `ImportPhotos | ClipPhotos` in the `tombstone=False`
     test at `:297`, so it writes **no tombstone**. It also gets **no quarantine** (`:211`), so the live
     source file is never moved. `reach_copies=False`. Only rows and derived files go, and the user's file
     is not touched (`src/services/erasure/files.py:18-21`).
  3. It then ingests the path once, in process, through the ingest service. The kept photo is refreshed:
     the file's mtime is later than its `created_at`, so the NULL rule gives edit evidence.
- **The claim guard:** a group whose newer photos hold human claims is refused unless `--include-claimed` is
  given.
- **Schema:** it runs on the new schema, because the revision adds a column only and never fails on
  duplicates.
- **On the owner's library** it runs only on his word: `--apply` erases rows.

## 9. Tests

Each test is seen red before the fix. Lanes run only the offline tests. Database tests are written by the
lanes and run in the wave.

**Offline:**

- `tests/domain/test_photo_refresh.py` (lane D):
  - one case per numbered rule in section 3, plus the NULL-version mtime cases (newer accepts, older refuses);
  - `geometry_kept` at 0.4 % and 0.6 % aspect change and at a frame change;
  - `match_faces` keep, delete and insert lists: IoU 0.5 matches, 0.49 does not, best first, drawn faces
    excluded, geometry changed means delete all machine faces;
  - `refreshed_face_id` is deterministic and differs from `face_id_of`;
  - `file_version` equals the folder scan's key part.
- `tests/storage/test_refresh_policy_covers_catalogue.py` (lane D).
- `engine/crates/op_api/tests/front/photo_fingerprint.rs` and `tests/clients/test_photo_path_fingerprint_mtime.py` (lane R):
  the answer carries `mtime_ns`, and the Python parse fills `ContentRef.mtime_ns`.
- `tests/curation/test_ingest_refresh_offline.py` (lane B), with the repo fakes and `tests/_engine_fake.py`:
  - `identify` maps each `PathIdentity` to its result;
  - a refresh calls `forget_derived` only after a successful engine answer, and never after a failed one;
  - `refresh_rows` calls, in order: photo lock, re-read, `clear_refreshed`, `update_photo_content`, the
    findings writes;
  - `store_library`'s refresh branch applies a `FacePlan` (`keep_ids` upserted with old ids, deletes, new
    ids);
  - the `changed_meanwhile` mapping.
- `tests/codegen/test_photo_url_builders.py` (lane C): the ratchet, plus every builder in `image_facts.py`
  carrying `c`.
- `tests/library/test_source_scan.py` (lane M): a missing photo whose key reappears with other bytes stays
  missing, and one whose own bytes return is back.
- `tests/projects/combine/` (lane K): a taken id with other bytes gets the SHA-256 id, re-derived crop
  ids and origin provenance.
- `tests/phone/test_marks_cover_view_tables.py` (lane P) passes with the new trigger, and `photo_row` carries
  `content_etag`.
- Frontend (lane F): `npm run check`, plus vitest for the helpers that take served URLs.

**Database (wave):**

- Plan tests as `op_app` (`tests/db/_app_plan.py`), one per new statement:
  - `stored_at_keys`;
  - each `clear_refreshed` delete;
  - `machine_faces`;
  - `set_source_versions`;
  - `update_photo_content`;
  - the two conditional health statements;
  - the backfill page;
  - the repair group query.

  All are in `tests/db/test_photo_refresh_plans.py` (lane S).
- `tests/library/test_changed_file_same_photo.py` (lane B), with Postgres and the engine fake:
  - **The exact scenario.** Ingest `a.jpg` through `scan_folder` and a bulk run. Favourite it, add it to an
    album, confirm its face to a named person and set a title. Rewrite it in place with other bytes and a
    newer mtime, then scan and run again.
    - One photo row at the key, with the same `photo_key` and `image_id`, and a new `content_sha256`,
      `size_bytes` and `source_version`.
    - `thumbhash`, capture and faces are refreshed, and the frame vector has changed.
    - The favourite, album, title, person name and confirmed face (IoU match) are kept.
    - The ledger equals a new photo's.
    - No open `checksum_mismatch` or `missing_original` finding.
  - **Pure touch** (same bytes, new mtime): `duplicate`, no engine call, `source_version` updated, nothing
    else changed.
  - **Bit rot** (byte flipped, mtime kept with `write_keeping_mtime`): nothing is queued. A forced re-send
    answers `content_changed_in_place`. The finding stays open.
  - **NULL version:** a legacy photo with a rotted file and an old mtime is refused; one with an edited file
    and a newer mtime is refreshed.
  - **Conflict:** the photo is unchanged and its finding names the other photo.
  - **Deleted, then an unrelated file under the same name:** a new photo; the old one stays missing with its
    state.
  - **Crop edit:** machine faces are replaced, drawn faces kept, and `human_geometry_kept` counted.
  - **Races:** two versions of one photo, and two never-seen versions of one path, each end with one photo.
  - **Health race:** health read, then refresh commit, then health write: no stale finding.
- `tests/library/test_path_repair.py` (lane H):
  - a dry run lists the groups;
  - `--apply` with quarantine on and a tombstone-free subject keeps the user's file in place, writes no
    `erased_originals` row, and refreshes the kept photo;
  - combine groups are left alone;
  - a group with claims is refused without `--include-claimed`.
- **Live check row.** `scripts/bench/_eval_sets_ch9.py` gets a fourth fault, `edited`: a rewrite with new
  bytes and a newer mtime. The health row's checker (`rg -n "checksum_mismatch" scripts/bench`) expects one
  photo at that path, the same image id, `refreshed`, and no finding. `flipped` is unchanged. The docstring at
  `:374-376` is updated. The coordinator runs the row on w10 in the wave.

## 10. Lanes

Lanes are Sonnet, each in its own worktree under `.claude/worktrees/<name>`, and follow
`artifacts_local/plan_hub/chapters/LANE_RULES.md`. They commit one concern per commit, with hooks on, and run
only light checks: the touched area's offline tests and pre-commit on touched files. **Each file has exactly
one owning lane**; a lane that starts from another lane's commit owns only its own files.

- **Contracts.** `contracts/` is owned only by lane W. Other lanes change no wire model, so the contract hooks
  stay green.
- **Migrations.** Lane S owns `0045`; lane P owns `0046`.
- **Docs.** Each brief cites the official pages read for the packages touched (SQLAlchemy 2 Core,
  PostgreSQL 18, FastAPI query parameters, tokio and axum for R).

| Lane | Effort | Owns (exact files) | Starts after |
|---|---|---|---|
| **W** wire | medium | the wire models named in section 6 (`ingest_models.py` result fields, `_common_models.py`, `internal_ingest.py`, the `c` parameter on routes in `src/routers/curation/library_photos.py`, `images.py`, `library_people.py`, `phone.py`, `sharing/link.py`, `sharing/recipient.py`, the neighbours answer schema, the phone `photo.v2` schema), `contracts/`, `docs/design/curation_api_contract.md` | none |
| **R** fingerprint mtime | high | the Rust front's fingerprint handler in `engine/crates/op_api` (find it from `engine/crates/op_api/tests/front/photo_fingerprint.rs`), that test, `src/clients/photo_path.py` and `src/clients/photo_path_answers.py` (parse), `src/domain/content_ref.py`, `tests/clients/test_photo_path_fingerprint_mtime.py` | none |
| **D** domain rules | medium | `src/domain/photo_refresh.py`, `src/services/curation/bulk_ingest/folder_scan.py` (`file_version` at `:90`), `tests/domain/test_photo_refresh.py`, `tests/storage/test_refresh_policy_covers_catalogue.py` | none |
| **S** schema and repos | high | `src/db/migrations/versions/0045_photo_source_version.py`, `src/db/models/photos.py`, `src/db/repos/photos.py`, `src/db/repos/library_files.py`, `src/services/library/metadata/bundles.py` (call sites), `src/db/repos/photo_refresh.py`, `src/db/repos/library_health.py`, `src/services/source_backfill/` (new step), the tests naming `photos_by_storage_key`, `tests/db/test_photo_refresh_plans.py` | none |
| **M** source-scan back rule | medium | `src/services/library/source_scan.py`, `tests/library/test_source_scan.py` | none |
| **K** combine ids | medium | `src/services/projects/combine/page_plan.py`, `record_copy.py`, and the combine modules that copy crop or face ids (`rg -n "image_id" src/services/projects/combine`), plus their tests | none |
| **B** ingest refresh | high | `src/services/curation/ingest_dedup.py`, `ingest.py`, `ingest_batch.py`, `ingest_finish.py`, `ingest_index.py`, `ingest_refresh.py` (new), `ingest_stage.py`, `ingest_library.py`, `ingest_models.py` (kinds only), `bulk_ingest/source_queue.py` (terminal kinds), `tests/curation/test_ingest_refresh_offline.py`, `tests/library/test_library_photo_writers.py`, `tests/library/test_changed_file_same_photo.py` | W, R, D, S |
| **C** URL builders | medium | `src/domain/derived_keys.py` (`cache_key`), `src/services/curation/image_facts.py`, every builder caller: `src/services/curation/{identity_text_groups,image_detail,image_view,map_cells,region_fp_clusters,wire,wire_record}.py`, `src/services/library/{albums,event_lists,exclusion_review,exclusions,place_list,photo_detail,search,smart_albums,tiles,timelines}.py`, `src/services/library/{meanings/browse,memories/detail,people/faces,people/listing,prints/served,video/people}.py`, `src/services/near_duplicates/{member_views,status}.py`, `src/services/sharing/{views,activity,people}.py`, plus the reads they need widened (one join for `content_sha256` and `imohash` in each shared read, never one query per tile); the route bodies' ETags in `src/routers/curation/images.py`; `src/db/repos/photo_reads.py` (`image_present`); `tests/codegen/test_photo_url_builders.py` | W |
| **F** frontend | medium | `frontend/src/lib/api_images.ts`, `api_libraryMetadata.ts`, `api_cropRead.ts`, `api_libraryPeople.ts`, `annotations/servedRegionSlot.ts`, `library/photoViewerState.svelte.ts` and the components that call those helpers (`rg -l "getImageThumbUrl\|getImageFileUrl\|photoThumbnailUrl\|getThumbUrl\|getPreviewUrl" frontend/src`); the helpers take a served URL plus size parameters; no id-built photo URL is left | W |
| **P** phone | medium | `src/db/phone_marks.py`, `src/db/migrations/versions/0046_phone_marks_photo_content.py`, `src/services/phone/feed.py` (`photo_row` sets `content_etag`), `tests/phone/` | W, S |
| **H** health, repair, docs | medium | `src/services/library/health_report.py`, `src/domain/health_words.py`, `src/services/erasure/runner.py` (`SupersededPhotos`), the repair job (`src/config/job_kinds/library_path_repair.py`, `src/tasks/library_path_repair.py`, `src/services/library/path_repair.py`), `scripts/curation/repair_same_path_photos.py`, `scripts/bench/_eval_sets_ch9.py` and the health row checker, `tests/library/test_path_repair.py`, the docs in section 4, `CLAUDE.md` (the stale module lines), `docs/CURATION.md`, the docs-site page on folder sources, `CHANGELOG.md` | B, S |

**Order.**

1. W, R, D, S, M and K start together.
2. C, F and P start when W is merged (P also needs S's revision number, which is fixed as 0045).
3. B starts when W, R, D and S are merged.
4. H goes last.

**The wave.** The coordinator merges with `--no-ff` into `int/consolidate` and runs one wave:

- `.venv/bin/pre-commit run --all-files`, plus pre-push.
- The offline suite.
- The database tests above.
- `make contracts-check`.
- `npm run check` and `npm run build`.
- `scripts/codegen/dump_schema.py` (`head.sql`).
- `scripts/docs/check_docs_vs_code.py`.
- The ch9 health row on w10 with the `edited` fault.

Reds go back to one lane.

**Standards each reviewer checks:**

- Integer keys inside, wire ids outside.
- SQL only in `src/db/repos/`.
- One set statement per read, never one per row.
- A plan test for every new statement.
- The lock order of section 6, and no in-process locks.
- One owner per file, `contracts/` only in W.
- No dead code: `photos_by_storage_key` is replaced, not kept beside `stored_at_keys`, and no id-built photo
  URL is left in the frontend.
- The domain module imports no services.

## 11. Decisions, owner questions and residual risks

**Owner decisions needed: none.** The choices are the usual ones of a photo library (keep the id, re-run everything derived, faces at
IoU 0.5, cache-keyed URLs), the repo's own rules (the lock rule, append-only claims, ledger re-runs, the eval
kit's bit-rot model, the `ClipPhotos` erase precedent) and PostgreSQL's index semantics. Two touchpoints:

1. **The phone session** must make the app re-download a photo whose `content_etag` changed. Tell it when lane
   P merges.
2. **The repair's `--apply`** on the owner's library runs only on his word.

**Residual risks:**

- After a crop or rotation, kept human boxes and drawn faces point at other pixels. They are counted, never
  moved.
- An edit that keeps mtime and size stays a finding.
- A commit that fails after the derived delete shows the file's pixels with the old record until the
  transient retry. A viewer holding the old `c` in that window caches the file's real pixels.
- `by_content` gives a false "not held" for a workspace image whose bytes equal an edited library photo.
- Two files that swap names give two conflict findings naming each other. The source scan does not detect
  swaps today. The person decides.
- S3 objects keep one photo per version until the follow-up.
- Renders and prints made before an edit keep the old pixels.
- An analyser kind missing from `PIXEL_EDGE_KINDS` keeps a stale edge until its job re-runs.

## 12. Review answers

The independent review of 3 Dec raised findings 1 to 22.

1. Fixed (section 8): repair uses a new `SupersededPhotos` subject, with no tombstone and no quarantine,
   following `ClipPhotos` (`runner.py:126-130`, `:297`). Combine groups are left alone, and the dry run states
   that claims are erased.
2. Fixed by design (section 8): no unique index. Repoints and swaps are untouched. One present photo per
   folder key is enforced under a folder-key advisory lock. Missing photos are ignored at the key, and lane M
   stops path-only "back" flips.
3. Fixed (sections 4.6 and 8): no index, so shared keys in combine targets insert as today. A taken id with
   other bytes gets the SHA-256 id (lane K). The repair skips combine groups.
4. Fixed (section 4.2, lanes W, C and F): one builder module, a ratchet test, served URLs everywhere
   (neighbours included), all listed callers, the sharing and near-duplicate builders, and share routes that
   accept `c`.
5. Fixed differently: the version now comes from the Rust fingerprint (lane R). The runner, sender and routes
   send nothing new.
6. Fixed: rule 3 considers present photos only, and lane M changes the "back" rule.
7. Fixed: NULL is never evidence by itself, and the mtime-after-`created_at` rule applies. The backfill
   matches by path **and** image id, through the source-backfill job.
8. Fixed: a numbered first-match list with the video rule early, the "same photo, no V" case, and NULL
   `content_sha256` stated.
9. Fixed: all 84 tables are named, `photo_files` is `follow`, and the test reads `CATALOGUE`. Disagree on
   `photo_derivatives`: it has no `years` or `opened_at` column in this tree (`gallery.py:342-348`; the
   reviewer's `:376-385` is `PhotoSignal` and `PhotoPlace`).
10. Fixed: the conditional health writes (section 7), plus a race test.
11. Fixed: the citations now name `fold_locks.py`, `rerun_locks.py` and the `jobs` fencing token. `PhotoJob`
    is in `ingest_finish.py` and `ImageContext` in `ingest_index.py`, both owned by lane B.
    `photos_by_storage_key` is extended into `stored_at_keys`. `DETAIL_SAME_AS` is marked new.
12. Fixed: a per-gate table. It keeps `created = True`, because a re-run writes no faces, text, derivatives,
    capture or frame vector. `identify` produces the early results.
13. Fixed: delete only after a successful engine answer, before commit, so no Rust replace flag is needed.
    The window is listed as a residual.
14. Fixed: `changed_meanwhile` is transient. There is no unique-index violation left to map.
15. Fixed: W alone owns `contracts/`, S owns 0045 and P owns 0046. B owns all the ingest files.
16. Fixed: B has offline red tests, and every new statement has a plan test.
17. Agree: `wire1` clause dropped. Lane W checks whether `photo.v1` is frozen before adding `content_etag`.
18. Moot: no unique index, so `ix_photos_storage_key` and `_c` stay, and the revision only adds a column. The
    repair runs on the new schema.
19. Agree: the video prior art is cited.
20. Agree: RAW preview after commit. Lane D classifies the sidecar writer.
21. Disagree: `upload_admission.py:74-81` resolves the photo a member belongs to by its wire id, which is
    identity, not content. A stable id makes that answer right.
22. Agree: the API contract lines are in lane W.


## 13. Owner decisions of 5 Dec 2026

**A photo that stops being a motion photo after an edit (task 110).** The photo keeps its `image_id`, so it keeps its
derived folder name. The refresh already erased the folder through the front's `forget_derived(image_ids)` (the clip
`projects/<key>/derived/thumbs/<image id>/motion.mp4` is inside it), but the `photo_files` `motion` row and the
`motion_clips` row stayed, so the photo kept its Live flag and a clip route that could not answer. `refresh_rows` now calls
`clear_derived_motion` after `clear_refreshed`: two set deletes that match the exact derived key
(`storage_keys.motion_clip_key`), so an Apple Live Photo's member `.mov` is never touched. The refresh also clears the
analysis ledger, so `library_motion_photos` reads the photo again and writes both rows back when the edited file is
still a motion photo.

**Edits on a source nobody runs.** A source with the watch and the schedule off never saw an edit in place: the health
check only flags `checksum_mismatch`, and the version comparison above ran only inside an ingest run (found on the
combined library, source `ek14-set-v`, photo `069382...`). The hourly `library_source_scan` and the health run share
`scan_sources`, which already lists every file of each folder source. After its own work it now reads each listed
present photo's file version (one `stat`), applies `has_edit_evidence` against the stored `source_version` and `created_at`
(so bit rot that keeps the old time is still no edit), and puts the edited files in the source's queue as the watcher
does (`src/services/library/source_edits.py`). It then starts the source's one runner with `start_source_run(scan=False)`
while rows are pending. The refresh itself is the ingest's (`decide_path_identity`, `refresh_rows`, `clear_refreshed`):
no new pipeline. Bounds: at most 1,000 new queue rows per scan; a file changed in the last 5 seconds waits for the next
scan; the queue row is idempotent by path and version, so a refused edit is not queued again and starts no run; a run
that cannot start because another holds the project is tried again by the next scan while rows are pending. The result of the
job gains `edited`, `edits_queued` and `edit_runs`.

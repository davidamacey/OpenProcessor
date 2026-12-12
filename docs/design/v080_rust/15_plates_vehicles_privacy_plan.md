# Plan 15: plate reading as a task on photos and videos, the vehicles analyst view, "is a vehicle following me", and one privacy display setting for faces and plates

Status: **plan only; nothing here is built.** Written 12 Dec 2026 against `int/v080` at `6bef0dc7a3` (worktree
`.claude/worktrees/int-v080`), from the owner's ask of 12 Dec. A fresh implementation agent executes one card of
section 8 from this file plus the files that card names. Paths are from the repository root. Marks: **[E]** read in
the code at `6bef0dc7a3` (file given), **[P]** this plan's design, **[U]** unknown until the lane reads it (the lane
reads it with the `rg` given and stops if the answer changes the card). Lane codes PV0 to PV9 are local to this file.

Rules this plan keeps (from `.claude/tmp/v8_wave7_common.md` and `docs/VISION_AND_GOALS.md`): no special plate
storage, class identity by name, fail closed, no shims and no dead code, thin frontend (the backend decides and serves;
the frontend draws), keyset paging and a plan test as `op_app` for every new query, official docs first. Plate and
licence-plate words are not secret; only the owner's trained detector weights are private and are never named.

---

## 0. The user's job

A person points the app at photos and videos (phone photos, and dashcam clips from a front and a rear camera, each with
a GPS track). The detector already finds the vehicles; the plate detector finds plates on them and the readers read the
text. What the person wants from that:

1. **Plate reading is a task like face recognition.** One switch. When it is on, plates are found and read in new
   photos *and* new videos without anything else to do, the viewer shows them, search finds them, and the docs say how.
   When it is off, nothing is read, shown or searched and what was stored is removed.
2. **Privacy is a display setting**, the same for faces and plates: show them, blur them, or hide them, separately for
   what the person sees in the app, what a share shows and what an export writes, or turn the feature off. The backend
   decides what each surface gets and serves it; the frontend only draws what it is given.
3. **A vehicles analyst view.** One entry per plate: every time it was seen, in photos and in video, with a thumbnail and
   its box, the time, the video time and the place; sorted by latest, first seen, most sightings or confidence; found by
   the exact plate, part of it, or a near plate (OCR confusions 0/O, 8/B, 1/I, one missing character), all done by the
   server. Any sighting opens in the viewer at the right moment. With GPS: the sightings on the map, the plate's path over
   time, plates seen together with it, and vehicles seen at the same places.
4. **"Is a vehicle following me?"** In GPS video, a vehicle seen again and again over a span of time and distance driven
   is flagged. It is matched by its plate when the plate is readable, else by the look of the car (the crop vector),
   with the same rule. The thresholds are settings with sensible defaults.

The owner's own words: the processing exists; this is now mostly database and configuration. The audit below confirms
that for photos and shows the three real gaps: video plates are not built, the library folds plate text with no
confusion map, and there is no display (blur or hide) setting at all.

---

## 1. Audit: what exists [E]

### 1.1 Storage: plates are ordinary detections, readings are general rows

| What | Where | Plate-specific? |
|---|---|---|
| A vehicle in a photo | `items` + `item_state` (`src/db/models/items.py`, `src/db/models/item_state.py`); `item_state.detector_class_name` in `VEHICLE_CLASSES` (`src/config/library_plates.py`) | no |
| A plate box | `region_boxes` (machine box, `detector = 'plate_detector'`) folded into `box_state` (`src/db/models/boxes.py`, `item_state.py`) on the vehicle's item | no |
| A reading | `box_texts` (PK `box_key, reader`; readers `ocr`, `line_reader`, `vote`, `vlm`), folded into `box_state.text`, `text_fold`, `text_tier`, `text_choice`, `text_disagreement` | no |
| Search copy | `txt.item_box_text` (`folds`, `del_keys`, GIN trigram and GIN deletion keys; `src/db/sql/txt_search.sql`) | no |
| Video stills and their boxes | `video_frames` (`still_key`, `still_sha256`), `video_still_boxes` (sources `object`, `pose`, `open_vocab`; migration 0077; `src/db/models/library_video.py`) | no |
| Video object tracks | `video_object_tracks` (PK `photo_key, track_no`; `class_name`, `start_s`, `end_s`, `best_t_s`, `best_box`) | no |
| GPS | photos: `photo_capture.lat/lon` (GiST `ix_photo_capture_location` on `point(lon, lat)`, `src/db/models/photos.py`); videos: `media_tracks` + `media_track_points` (`t_utc`, `lat`, `lon`, `t_media_s`; GiST `ix_media_tracks_span`; `src/db/models/library.py`), timeline rules in `src/domain/video_track_time.py` | no |
| Crop vectors | `vec.v<lock>_<code>_<space>` per embedding space (`src/db/vector_ddl.py`; targets `item`, `box`, `frame`, `item_text`, `face`, `video_frame` in `src/domain/embedding_spaces.py`) | no |
| The policy | `plate_text_policies` (one row per project: `mode` `off`/`raw`, `raw_retention_days`, `revision`; renamed from `identity_text_policies` by 0074; model in `src/db/models/library_advanced.py`, repo `src/db/repos/plate_text_policies.py`) | **the only plate-named table** |

So the owner's point 1 holds for photos: there is no plate table, and the one plate-named table is a settings row.
This plan turns that row into the general privacy row (section 4.2).

### 1.2 Processing today

- **Photos (library):** the job `library_plate_text` (`src/services/library/plate_job.py`, `plate_pass.py`) runs after
  each photo run, from the analysis ledger: kinds `plate_boxes` then `plate_read`. It runs only while the effective
  mode is not `off`, `detect` is on and the plate detector is installed. Profile `LIBRARY_PLATE_PROFILE`
  (`src/config/library_plates.py`). It is a *linked switch* on the Processing page, not a stage
  (`FEATURE_NEEDS['plates'] = ('detect',)` in `src/domain/processing_choice.py`).
- **Photos (workspace):** the region stage with a region profile that marks plate text (`DetectionProfile.plate_text`).
- **Video:** not built. Plan 13 section 4.8 designed it (per vehicle track, best still, follow-up job) and left it for
  the owner's yes; the video stages are `detect, faces, embed_frame, ocr, pose, open_vocab`
  (`src/domain/video_choice.py`). The engine already sends each still with its tracked objects and their `track_no`
  (`engine/video_engine/proto/video_engine_v1.proto`, `Still.objects`, `TrackEnded.best_t_s/best_box`).
- **Faces as the model to copy:** the `faces` stage is governed by a switch, never stored in the choice document:
  `StageFamily.faces_stage` and `faces_allowed` in `src/domain/stage_choice.py`; the library switch is
  `LibraryValues.faces_enabled` (`src/services/library/settings.py`) met with `OP_FACES_ENABLED` in
  `src/services/library/people/face_switch.py:faces_on`.

### 1.3 Search today

- Exact (fold equality on `ix_box_state_text (project_id, text_fold)`), fragment (`txt.fragment_items`, pg_trgm
  `LIKE`), fuzzy up to two edits (SymSpell deletion keys `txt.deletion_keys` + `levenshtein_less_equal`,
  `txt.near_folds`). Resolution in `src/services/library/plate_text_filter.py`, rules in `src/domain/region_text.py`.
- **Gap:** the library folds with `fold_profile` = the active region profile, else a neutral profile **with no
  confusable map** (`plate_text_filter.fold_profile`), and `LIBRARY_PLATE_PROFILE` has no `text_confusables`. So `0`/`O`
  and `8`/`B` are two edits apart, and "two confusions plus a missing character" is not found. No shipped profile
  carries a confusable map (`rg confus examples config_templates` finds none).

### 1.4 Views today

- **Library Vehicles** (`frontend/src/routes/p/[project]/library/vehicles/`, `VehiclesScreen.svelte`; routes
  `GET {L}/vehicles`, `{L}/vehicles/{vehicle_id}`, `{L}/vehicles/{vehicle_id}/photos` in
  `src/routers/curation/library_vehicles.py`; service `src/services/library/vehicles.py`; repo
  `src/db/repos/library_vehicle_reads.py`): one card per folded plate, cover, photo count, first/last seen, sort
  `count`/`last_seen`, match `exact`/`fragment`/`fuzzy`. Photos only; no video, no map, no timeline, no confidence sort.
- **Project plate text** (`frontend/src/routes/p/[project]/plate_text/`: Groups, Search, Privacy; routes
  `GET {P}/plate_text/groups`, `{P}/plate_text/words`, `{P}/plate_text/policy` GET/PUT in
  `src/routers/curation/plate_text.py`, `plate_text_policy.py`).
- **Viewer:** `PlateTextInPhoto.svelte`, `PlateBoxes.svelte`; readings route `GET {L}/photos/{image_id}/plate_text`
  (`src/routers/curation/library_plate_text.py`).
- **Map:** `PlacesMap.svelte`, `TrackMap.svelte`, `MapView.svelte`; viewer opens a video at `?t=`
  (`frontend/src/lib/library/viewerContext.ts`).

### 1.5 Privacy today

- Plates: `mode` `off`/`raw` and the ceiling `OP_PLATE_TEXT_MAX_MODE` (`src/config/plate_text.py`); purge
  (`src/services/curation/plate_text_purge.py`, `src/db/repos/plate_text_purge.py`, sinks S1 to S5), retention
  (`src/services/periodic/plate_text_retention.py`), erasure subject `plate_text` (`src/services/erasure/runner.py`),
  share switch `include_plate_text` on `album_shares`, `share_links`, `partner_shares` (`src/db/models/sharing.py`;
  read in `src/services/sharing/guard.py`), export key `include_plate_text` (default `false`,
  `src/routers/curation/_export_models.py:112`), search weight C hidden while off (migrations 0067, 0068).
- Faces: on/off only (`faces_enabled` + `OP_FACES_ENABLED`). **No blur and no hide** anywhere, for either.
- Location: the location policy (`drop` or kept; `privacy-and-location.mdx`) already gates positions in tiles
  (`src/services/library/tiles.py`, `serves_positions = scope.location_policy != 'drop'`).

---

## 2. Documented patterns and libraries this plan uses

Each lane re-reads the pages for the versions it touches and cites them in its commit bodies.

| Need | Choice | Why, and what the repo already does |
|---|---|---|
| Partial plate search | **pg_trgm** (PostgreSQL 18, https://www.postgresql.org/docs/18/pgtrgm.html), GIN `gin_trgm_ops` | Already installed and used (`txt.fragment_items`); `btree_gin` lets the GIN lead with `project_id` |
| Near plate search (edits) | **fuzzystrmatch** `levenshtein_less_equal` (https://www.postgresql.org/docs/18/fuzzystrmatch.html) behind SymSpell deletion keys (https://github.com/wolfgarbe/SymSpell) | Already used (`txt.near_folds`); `levenshtein` has no index support, the deletion keys give it one |
| OCR confusions | **The confusable fold already in the code** (`DetectionProfile.text_confusables`, `region_text.fold`, validated idempotent by `confusables_issue`), given a plate map | No new mechanism: the gap is only that the library has no map (section 4.6) |
| Ranking near matches | **rapidfuzz 3.14** `Levenshtein.distance` (https://rapidfuzz.github.io/RapidFuzz/Usage/distance/Levenshtein.html) | Already a pinned dependency (`requirements.txt:61`) |
| Generated search keys on video readings | PostgreSQL generated columns (https://www.postgresql.org/docs/18/ddl-generated-columns.html) over the IMMUTABLE `txt.deletion_keys` | Same keys as `txt.item_box_text`, written by the database, never out of step |
| Places and distance | **Plain lat/lon with a GiST index on `point(lon, lat)`**, planar candidates re-checked by haversine (`src/db/repos/library_places.py`, `src/domain/library_events.py:haversine_km`); PostgreSQL geometric operators `<@`, `<->` (https://www.postgresql.org/docs/18/functions-geometry.html, https://www.postgresql.org/docs/18/gist-builtin-opclasses.html) | The repo's existing spatial approach. **PostGIS is not added**: `ST_DWithin` on geography (https://postgis.net/docs/ST_DWithin.html) is more exact, but radii here are 50 m to a few km where the degree box plus haversine re-check is exact enough, and a new extension is a new image and upgrade dependency |
| Position at a video moment | `src/domain/video_track_time.py` (`media_times`, `split_segments`, `best_covering`) | Already serves video-on-map; interpolate only inside one segment |
| Crop similarity | pgvector `halfvec` cosine distance `<=>` (pgvector README, version as pinned [U: `rg pgvector requirements.txt docker`]) over the library's crop space | Same vectors the photo items get from `embed_crops` |
| Burned-in blur for shares and exports | **Pillow 13.0** `ImageFilter.GaussianBlur`, `Image.crop`/`paste` (https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html, https://pillow.readthedocs.io/en/stable/reference/Image.html) | Pinned (`requirements.txt:28`); runs in a worker job, never in a request handler |
| Blur in the app | CSS `backdrop-filter: blur()` over served boxes (MDN, https://developer.mozilla.org/en-US/docs/Web/CSS/backdrop-filter) | The frontend draws from served boxes (owner rule: backend data, frontend render) |
| Periodic sweep | The repo's beat schedule and job rows (Celery periodic tasks, https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html) | Same pattern as `plate_text_retention` and `plate_text_purge` ticks |

---

## 3. What is decided here, in one table [P]

| Topic | Decision |
|---|---|
| Plate storage | None of its own. Photos keep today's rows. Video plates are `video_still_boxes` rows of a new source `region` (a box found inside an object's box) with `parent_still_box_key`, readings in a general `still_box_texts` table (any reader, any text-bearing object). |
| Plates as a task | A `plates` stage in the photo family (library) and the video family, governed by the plate switch exactly as `faces` is by the face switch; never stored in a choice document. |
| The privacy row | `plate_text_policies` becomes `privacy_policies` (one row per project): the plate mode and retention as today, plus a display action per subject and surface. |
| Display actions | `show`, `blur`, `hide` per subject (`face`, `plate`) per surface (`in_app`, `shares`, `exports`). Defaults = today's behaviour (section 4.2). |
| Who blurs | In the app: the backend serves `redact` boxes, the frontend draws the blur. Shares and exports: the backend burns the blur into the bytes it serves or writes (data leaves the system). |
| Sightings | Not a table. A photo sighting is a vehicle item with a reading (today's rows); a video sighting is a vehicle track with its best still, its time and place on new columns of `video_object_tracks`. |
| Analyst view | The library Vehicles screen grows into the analyst (photos + video, timeline, map, together, nearby, four sorts, closest-first for near search); the project Groups tab gets the same list and timeline for photos. |
| Following | A domain rule over a window of video sightings, run by a periodic sweep; results in `following_alerts` (+ members, + known vehicles). Thresholds are library settings with defaults. |

---

## 4. Design [P]

### 4.1 Plates as a task, like faces

**Stage core.** `src/domain/stage_choice.py` generalises `faces_stage: S | None` into
`switched: Mapping[S, Switch]` with `Switch = Literal['faces', 'plates']`, and every `faces_allowed: bool` parameter
becomes `switches_on: frozenset[Switch]`. Rules, the same for both switches:

- the stored document never holds a switched stage; a read adds it while its switch is on and its `requires` are met;
- a stage set naming it while its switch is off is refused: `faces_disabled` (unchanged) or `plates_disabled` (new);
- a preset means its stages less the switched stages whose switch is off.

`ChoiceErrorReason` gains `plates_disabled` and `no_vehicle_class`. Every caller of `faces_allowed`
(`rg -n "faces_allowed" src` lists 15 sites at `6bef0dc7a3`, in `src/services/curation/processing_*.py`,
`stage_rows.py`, `src/services/library/video/{analyse_choice,upload_choice,detail}.py`) passes the set instead. The
plate switch is on when the effective plate mode is not `off` (`src/config/plate_text.py:effective_mode` over the
privacy row). No compatibility wrapper keeps the old parameter.

**Photo family.** `ProcessingStage` gains `plates`, `STAGE_REQUIRES['plates'] = ('detect',)`, library only
(`KIND_ALLOWED['workspace']` unchanged: a workspace reads plates through its region profile). `_FULL_LIBRARY` gains
`plates`; `like_immich` does not. `plates` is not an engine branch (it gates the follow-up job, like `region`), so
`_STAGE_BRANCHES` does not list it. `FEATURE_NEEDS['plates']` becomes `('plates',)`. The job `library_plate_text`
(`plate_job.py`) runs when the choice runs `plates` (replacing its own mode and `detect` checks; the installed-detector
check stays).

**Video family.** `VideoStage` gains `plates`; `requires['plates'] = ('detect',)`; `full` gains it. It is effective
only when the video's detector has at least one class in `VEHICLE_CLASSES` and `classes` (when narrowed) keeps one;
otherwise a write naming it is refused `no_vehicle_class` and a stored choice reads it as not runnable with the served
sentence "Plates need a detector that finds cars, trucks, buses or motorcycles." Feature `video_plates` needs `plates`
(sentence: "Plates in newly analyzed videos are not read, so they cannot be searched or followed."). `still_branches`
does not change (plates are read by the follow-up, section 4.4). Re-analysis: adding `plates` is additive (no loss); a
video analysed without it gets plates through the existing "Analyze again"; the Processing page serves the count of
analysed videos without plates [U: the count lives where plan 13's `analysed_stages` counts are served,
`rg analysed_stages src/services/curation/processing_view_video.py`]. Turning the switch off is not a re-analysis loss:
the purge removes the readings (section 4.7).

### 4.2 The privacy row and the display actions

**Table** (migration 0078, PV0): `ALTER TABLE plate_text_policies RENAME TO privacy_policies` with its constraints,
trigger and row policy renamed (follow `src/db/migrations/schema_0074/apply.py`, which did the last rename);
`mode` renamed `plate_mode` (values `off`, `raw` unchanged; check renamed); new columns, each
`text NOT NULL DEFAULT ...` with `CHECK (... IN ('show','blur','hide'))`:

| Column | Default | Why that default |
|---|---|---|
| `face_in_app` | `show` | today |
| `face_shares` | `show` | today |
| `face_exports` | `show` | today |
| `plate_in_app` | `show` | today |
| `plate_shares` | `hide` | today a share carries no plate text unless its own switch says so, and pixels are not blurred |
| `plate_exports` | `hide` | today's export default `include_plate_text = false` |

A project with no row reads as plate mode `raw` and these defaults (today: no row reads as `raw`). Faces on/off stays
the library setting `faces_enabled` (one reader, `face_switch.faces_on`); the privacy route serves and sets it in the
same transaction through `src/services/library/settings.py` (owner question 3).

**What each action means** (pure rules in `src/domain/privacy_display.py`, PV0):

| Action | In the app | Shares | Exports |
|---|---|---|---|
| `show` | boxes and text drawn as today | boxes and text served (the share's own `include_plate_text` may still narrow plate text to `hide`) | boxes and text written |
| `blur` | the served payload carries `redact` boxes; the frontend draws a blur over each; text not drawn on the photo | served images are redacted derivatives (blur burned in); text not served | written images have the blur burned in; text not written |
| `hide` | no box, no text on the photo; the People page and the Vehicles analyst stay (opening them is a deliberate act) | no box, no text; pixels as they are | no box, no text; pixels as they are |
| feature off | `faces_enabled` false / `plate_mode` `off`: nothing read, shown or searched, stored data purged | same | same |

`effective_action(values, subject, surface, *, share_switch: bool | None) -> Action` is the one function every reader
calls; a share's switch can only narrow (`show` to `hide`), never widen. The deployment ceiling
`OP_PLATE_TEXT_MAX_MODE` keeps its meaning (feature off for every project). Fail closed: a row that does not parse, or an
action outside the list, raises; no reader guesses `show`.

**Fail-closed redaction.** A surface whose action is `blur` serves a photo only when the analysis that would find its
boxes has run: faces `face_detector` ledger row done (or faces off), plates `plate_read` done or settled `no_vehicle`
(or plates off). Otherwise the share image route answers 503 `redaction_pending` (Retry-After) and the in-app tile
carries `redact_pending: true` so the frontend draws a placeholder; the unredacted bytes are never served on a blurred
surface.

**Video under `blur`.** Posters, stills and storyboard sheets are redacted from the boxes stored for their frames
(faces with `video_frame_key`; plates as `region` still boxes). Playback cannot be redacted (only kept stills have
boxes): in a share whose action is `blur` for a subject the video holds, the playback, HLS and file routes answer
409 `video_not_redactable` with a served sentence (owner question 2). In the app, playback is served (the person owns
the video) and the player shows the served notice.

### 4.3 Video plates: storage

All in migration 0078 (PV0). Names are final; PV4 and PV5 write and read them.

**`video_still_boxes`** (existing):
- source check gains `region` (`STILL_BOX_SOURCES = ('object', 'pose', 'open_vocab', 'region')`; drop and re-add the
  check `NOT VALID` then `VALIDATE`, as 0074 did for its lists);
- `parent_still_box_key bigint NULL REFERENCES video_still_boxes(still_box_key) ON DELETE CASCADE`, with
  `CHECK ((source = 'region') = (parent_still_box_key IS NOT NULL))`; index `ix_video_still_boxes_parent
  (parent_still_box_key) WHERE parent_still_box_key IS NOT NULL` (the cascade, and the plates of one vehicle box);
- folded reading columns, mirroring `box_state`: `text`, `text_fold`, `text_tier` (check `TEXT_TIERS`),
  `text_choice`, `text_disagreement boolean`, `text_reader`, `text_conf_char_min real`, with
  `CHECK (text IS NULL OR source = 'region')` and `CHECK ((text IS NULL) = (text_fold IS NULL))`;
- `text_del_keys text[] GENERATED ALWAYS AS (txt.deletion_keys(text_fold, 2)) STORED` [U: a generated column may call
  an IMMUTABLE function of another schema; `op_app` needs `EXECUTE` on it; the lane checks with the migration test and
  falls back to a column written by the writer if the bootstrap's grants refuse it];
- indexes, each for a named query of section 4.5:
  `ix_video_still_boxes_text (project_id, text_fold) WHERE text_fold IS NOT NULL` (Q1, Q2, Q10),
  `ix_video_still_boxes_text_trgm USING gin (project_id, text_fold gin_trgm_ops) WHERE text_fold IS NOT NULL` (Q1
  fragment), `ix_video_still_boxes_del_keys USING gin (project_id, text_del_keys) WHERE text_fold IS NOT NULL` (Q1
  near).

**`still_box_texts`** (new; the per-reader readings of a still box, general like `box_texts`):
`still_box_key bigint REFERENCES video_still_boxes ON DELETE CASCADE`, `reader text CHECK (reader IN ('ocr',
'line_reader'))`, PK `(still_box_key, reader)`; `project_id` (`project_column()`, forced row security as every
project table of 0077); `analyser_id` FK `analysers`; `text`, `text_raw`, `confidence real`, `conf_char_min real`,
`tier` (check), `read_at timestamptz NOT NULL DEFAULT now()` (retention). `fk_index` on `project_id`; index
`ix_still_box_texts_read (project_id, read_at)` (retention sweep).

**`video_object_tracks`** (existing; where and when a tracked object was seen, for any class):
`start_utc`, `end_utc timestamptz NULL`; `start_lat`, `start_lon`, `end_lat`, `end_lon double precision NULL` (pair
checks as `photo_capture.position_pair`); `path_m real NULL CHECK (path_m >= 0)` (the camera's distance travelled while
the track lasted); `best_still_box_key bigint NULL REFERENCES video_still_boxes ON DELETE SET NULL` (the object's box in
the kept still that was read and embedded). Indexes: `ix_video_object_tracks_seen (project_id, start_utc, photo_key,
track_no) WHERE start_utc IS NOT NULL` (Q6), `ix_video_object_tracks_place USING gist (point(start_lon, start_lat))
WHERE start_lat IS NOT NULL` (Q5), `ix_video_object_tracks_best (best_still_box_key) WHERE best_still_box_key IS NOT
NULL` (the `SET NULL`).

**Vectors.** `Target.STILL_BOX = 'still_box'` (`src/domain/embedding_spaces.py`), code `s` in
`src/db/vector_ddl.py:TARGET_CODES`, the `embedding_spaces.target` check gains it [U: `rg "target" src/db/models/embeddings.py`].
A library's still-box space uses the same encoder and version as its item crop space, so a video vehicle and a photo
vehicle are comparable; the space is created with the library's other spaces and, for existing libraries, on first use
by PV4 through the space registry [U: `rg "def add_space|def ensure" src/services/embedding_spaces/spaces.py`].

**Ledger.** Analyser kind `video_object_reads` added to the closed list in `src/db/models/analysis.py` and its check:
the follow-up's ledger row per video, so a changed reader or encoder reads again and a finished video is not.

### 4.4 Video plates: processing

**Keeping the best still per vehicle track** (`src/services/library/video/analyse_window.py`, PV4). While the choice
runs `plates` (or following needs vectors, section 4.8), the window assembly keeps, for each open track whose class is in
`VEHICLE_CLASSES`, the still where that track's box is highest in native pixels (ties: higher score). It is a third pick
beside the face and poster picks, in the same `Carry`: the still is kept with its vehicle boxes written as
`video_still_boxes` rows (`source = 'object'`, `track_no`), and a pick a better still replaces is deleted after the
commit unless another reason holds it (the existing `deletable` rule) [U: whether a replaced pick's frame row has
`still_key` set back to `NULL` and its `object` rows deleted; `rg "deletable|to_delete" analyse_window.py analyse_job.py`;
the lane makes both happen in the same commit as the file delete]. A resumed analysis starts a new carry; at worst it
keeps one extra still per track.

**The follow-up job `library_video_objects`** (new kind in `src/config/job_kinds/library_video_objects.py`, task in
`src/tasks/library_video_objects.py`, service `src/services/library/video/objects_job.py`; queued after the analysis
next to the prompt job in `analyse_ports.py` (`FOLLOW_UP_KINDS`), when the choice runs `plates` or following is on;
exclusive group `region_text_write` with project scope, shared with the purge and the re-read, so no purge runs beside a
writer of readings). Per video, three steps, each gated by its switch, no transaction open across an engine call:

1. **Time and place of every vehicle track** (pure rules in new `src/domain/track_place.py`): `start_utc =
   library_videos.start_utc + start_s` (NULL when the video has no clock), the positions at `start_s` and `end_s` from
   the video's own track points (`t_media_s`), else the media track covering that UTC moment (`best_covering`),
   interpolated only inside one segment, NULL outside; `path_m` = haversine sum along the points between the two
   times. Positions are written as the location policy stored them (a `drop` library has no points, so no positions).
2. **Plates** (when the choice runs `plates` and the plate switch is on): the best kept still of each vehicle track; one
   photo-engine call per still with branch `region` and `boxes` = the vehicle boxes of the tracks whose best still it is
   (the engine reads supplied boxes: `engine/crates/frame_engine/src/pipeline.rs`, `boxes: Option<...>`), profile
   `LIBRARY_PLATE_PROFILE` (same floor, at most `BOXES_PER_VEHICLE` per vehicle). Plate boxes become `region` rows with
   `parent_still_box_key`; the ones at least `PLATE_READ_MIN_PX` high are read by the pair readers as the photo pass reads
   them [U: `rg "def read_item" src/services/curation/region_text_reread.py`], stored in `still_box_texts`, and folded
   onto the row with the same two-reader rule as photos (`src/domain/text_consensus.py`) and the library fold profile
   (section 4.6).
3. **Crop vectors** (when following is on): the `embed_crops` branch in the same engine call, same boxes; vectors into
   the still-box space keyed by the vehicle box's `still_box_key`.

It then sets `best_still_box_key` and records the ledger row `video_object_reads`. An engine that is down raises and the
job retries; it never records "nothing found" it did not look for. Counts and codes only in logs; no reading is logged.

### 4.5 The analyst: queries, routes and wire models

**A sighting** (no table): `photo` = a vehicle item of a visible library photo holding a live plate reading (today's
join `photo_state` -> `items` -> `box_state`, time and place from `photo_capture`); `video` = a vehicle track whose best
still holds a `region` row with a reading (`video_still_boxes r` -> parent box -> `video_object_tracks`, time and place
from the new columns). An identity is a folded plate text (`vehicle_id`, as today). Wire ids are built from public ids
only: `p.<crop_id>.<box_id>` and `v.<image_id>.<track_no>`.

**Queries** (all in the repository layer; every one has a plan test as `op_app` with `tests/db/_app_plan.py`, at the
size named, failing on a sequential scan of `box_state`, `items`, `video_still_boxes` or `video_object_tracks`):

| Id | Query | Index | Bound | Plan-test size |
|---|---|---|---|---|
| Q1 | Identity list: photo part grouped by `bx.text_fold` (today's `vehicles_sql`) `UNION ALL` video part grouped by `r.text_fold`, regrouped; sorts `count` (sightings), `last_seen`, `first_seen`, `confidence` (best clearness rank, then `text_conf_char_min`), keyset on the aggregate, ties by fold | `ix_box_state_text`, `ix_video_still_boxes_text`; text narrowing by the folds the search resolved | page <= `MAX_PAGE` | 1M plate boxes, 50k folds |
| Q1n | Near search, `closest` sort: candidate folds from photo deletion keys (`txt.near_folds`) and video deletion keys (`ix_video_still_boxes_del_keys`, one probe per key as `near_folds` does), ranked in Python by rapidfuzz distance; pages walk that ranked list (cursor = last `(distance, fold)`), stats for the page's folds by Q1 with `fold = ANY(:folds)` | as Q1 | candidates <= 200 (else 400 `plate_text_too_many`, as today) | as Q1 |
| Q2 | Sightings of one identity, newest or oldest first, keyset `(seen_utc, kind, ref)` | `ix_box_state_text`, `ix_video_still_boxes_text`, PKs of `items`, `photo_capture`, `video_object_tracks` | 20k rows read per identity; beyond, 400 `vehicle_too_many_sightings` with the sentence to narrow by time (query params `from`, `to`) | identity with 20k sightings |
| Q3 | Map of one identity: positioned sightings in time order, thinned server-side to <= 2,000 points, split where the gap exceeds 30 min | as Q2 | 2,000 points | as Q2 |
| Q4 | Seen together: other folds in the same photo, or in the same video with track times overlapping within `window_s` (default 60, max 600), for the identity's latest 500 sightings; grouped, ordered by count, keyset | `ix_items_photo_key` + `uq_box_state_item_box`; `ix_video_still_boxes_photo_frame` | 500 sightings, page bound | 1M plate boxes |
| Q5 | Seen nearby: for each of the identity's latest 200 positioned sightings, a degree box of `radius_m` (default 100, max 2,000) on `ix_photo_capture_location` and `ix_video_object_tracks_place` (`<@ box(...)`), re-checked by haversine, other folds grouped by number of shared places, keyset | the two GiST indexes | 200 probes x 50 rows | 1M positions |
| Q6 | Following window: tracks of followable classes with `start_utc` in a window, their region readings and best boxes | `ix_video_object_tracks_seen`, `ix_video_still_boxes_parent` | 20k tracks per window (larger windows are split) | 200k tracks |
| Q7 | Alerts list, newest first, optionally open only, keyset `(last_utc, alert_key)` | `ix_following_alerts_recent`, `ix_following_alerts_open` | page | 10k alerts |
| Q8 | Members of one alert | PK of `following_alert_sightings` | 2,000 | as Q7 |
| Q9 | Purge and retention of video readings | `fk_index still_box_texts(project_id)`, `ix_still_box_texts_read`, `ix_video_still_boxes_text` | chunks of `CHUNK` | 1M readings |
| Q10 | Plate filter of the library lists, videos included: `s.photo_key IN (... video_still_boxes r ... text_fold = ANY(:folds))` beside today's photo branch | `ix_video_still_boxes_text` | as today | 1M |
| Q11 | Redact boxes of a page of photos: faces by `photo_key = ANY`, plate boxes by `items.photo_key = ANY` | `faces` photo index [U: `rg "Index\|fk_index" src/db/models/items.py` near `class Face`], `ix_items_photo_key` | page | 1M faces |

If a plan test of Q1 at 1M boxes exceeds the request budget of the list routes [U: the budget the existing vehicle plan
test uses, `rg -l vehicles tests/db`], the lane reports it as a measured finding; a derived per-identity summary is then
a separate card (new speed mechanisms only on measured evidence).

**Routes** (library `{L}` = `/curation/projects/{project}/library`; workspace `{P}` = `/curation/projects/{project}`).
All refuse 400 `plate_text_off` while the plate switch is off, as today.

| Route | Change | Wire model (in `src/schemas/curation/library_vehicles.py` unless noted) |
|---|---|---|
| `GET {L}/vehicles` | sorts `count`, `last_seen`, `first_seen`, `confidence`, `closest` (only with `match=fuzzy`); counts photos and videos | `Vehicle` gains `sighting_count`, `photo_count` (kept), `video_count`, `clearness` (served word), `has_places`, `cover_kind` |
| `GET {L}/vehicles/{vehicle_id}` | photos + videos | `Vehicle` |
| `GET {L}/vehicles/{vehicle_id}/sightings` | **replaces** `/vehicles/{vehicle_id}/photos` (deleted in the same change, with `VehiclePhoto`, `VehiclePhotos`) | `VehicleSighting {sighting_id, kind, image_id, thumbnail_url, box, seen_at, seen_utc, video_t_s, video_end_s, place: {lat, lon, name} or null, reading: PlateTextReading, open: {image_id, t}}`, `VehicleSightings {vehicle_id, sightings, next_cursor}`; query `order` (`newest`/`oldest`), `from`, `to`, `cursor`, `limit` |
| `GET {L}/vehicles/{vehicle_id}/map` | new | `VehicleMap {segments: [[{lat, lon, seen_utc, sighting_id}]], thinned: bool}`; empty with a served sentence while positions are not served (location policy `drop`) |
| `GET {L}/vehicles/{vehicle_id}/together` | new | `VehicleTogether {vehicles: [{vehicle_id, text, together_count, last_together}], next_cursor}`; query `window_s` |
| `GET {L}/vehicles/{vehicle_id}/nearby` | new | `VehicleNearby {vehicles: [{vehicle_id, text, shared_places, nearest_m}], next_cursor}`; query `radius_m` |
| `GET {L}/videos/{image_id}/plates` | new: the plates read in one video, by track, for the video detail panel (seek to `start_s`) | `VideoPlates {tracks: [{track_no, class_name, start_s, end_s, reading, still_url, box}]}` in `src/schemas/curation/library_video_plates.py` |
| `GET {L}/videos/{image_id}/stills/{t_ms}` | new: a kept still as a JPEG (the thumbnail of a video sighting; redacted on a blurred share, section 4.7) | bytes |
| `GET {P}/plate_text/groups` | sorts as the library list (workspace photos); the group carries `sighting_count`, `first_seen`, `last_seen`, `clearness` | `PlateTextGroups` (in `src/schemas/curation/library_plate_text.py`) |
| `GET {P}/plate_text/groups/{fold_id}/sightings`, `/map` | new, workspace photos only | the same `VehicleSighting`, `VehicleMap` |

`seen_at` is local time from the library's time zone (`src/domain/library_day.py`), as `first_seen` is today. Place
names come from `photo_places` / the nearest `geo_places` as the places screen names them [U: `rg "def place_name|PlaceRef" src/services/library`].

### 4.6 Aligned plate search: the plate confusable map

`src/config/library_plates.py` gains `PLATE_CONFUSABLES: Final = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'Z': '2',
'S': '5', 'G': '6', 'B': '8'}` (letters fold to digits; idempotent: no value is a key; validated by
`confusables_issue` against `[A-Z0-9]`), and `LIBRARY_PLATE_PROFILE.text_confusables = PLATE_CONFUSABLES`. Every fold of
a library reading goes through one function, `library_fold_profile()` returning `LIBRARY_PLATE_PROFILE` (a library has
no region profile): the writer's refold (`apply`, `store_states`), the search (`plate_text_filter.fold_profile`) and the
video writer. [U: every place that picks the confusables at fold time, `rg -n "text_confusables" src` lists 10 files;
the lane routes each library path through the one function and leaves workspace paths on the active profile.]
The shipped template `examples/region_profiles/license_plate.json` and the plate templates of
`src/services/config_store/templates.py` gain the same map for new workspaces; a workspace's stored profile is the
person's document and is not changed.

Migration **0079** (PV0, data only): every library's `box_state.text_fold` becomes `translate(text_fold, 'OQDIZSGB',
'00012568')` (exact, because the old fold is the neutral fold and the map is applied after it) and
`txt.item_box_text.folds`, `del_keys` are made again for the same items, in key ranges as the owner role (the pattern of
0072). The downgrade recomputes the neutral fold from `text` with the SQL twin of `region_text.normalize`
(`upper(unaccent(regexp_replace(text, '[^[:alnum:]]', '', 'g')))`), proven equal to the Python function on the test
fixtures. Effect the person sees: plate entries that differed only by a confusion merge into one (owner question 4).

Near search then needs no new mechanism: exact equality on the fold already matches every 0/O, 8/B, 1/I confusion, and
the two-edit deletion keys add a missing, extra or wrong character.

### 4.7 Privacy closure: purge, retention, erasure, search, shares, exports

- **Purge** (`plate_text_purge`, PV1): adds a sink for video readings: `still_box_texts` rows go, the `region` rows'
  text columns go (the boxes stay, as photo boxes do), `following_alerts` with `identity_kind = 'text'` and
  `following_known` rows go. Counts per sink as today.
- **Retention** (`plate_text_retention`, PV1): video readings older than `raw_retention_days` by `read_at` go with the
  photo readings (Q9).
- **Erasure** subject `plate_text` (PV1): the video readings of that fold and the alerts naming it.
- **Search** (PV5): the library plate filter and the typed search include videos (Q10); the word search weight C rule of
  0067 is unchanged (videos are found by plate through the filter, not the word document).
- **Shares and exports** (PV7): served and written images follow section 4.2; `include_plate_text` on a share narrows
  only.

### 4.8 "Is a vehicle following me": the rule, its storage and its sweep

**Tables** (migration 0078, PV0):

- `following_alerts`: `alert_key bigint identity PK`; `alert_id uuid NOT NULL DEFAULT uuidv7() UNIQUE` (the wire id;
  use the repo's `UUIDV7` server default); `project_id`; `identity_kind text CHECK IN ('text','look')`;
  `identity_key text NOT NULL` (the fold, or for `look` the smallest member `still_box_key` as text; internal, never
  served); `text_shown text NULL`; `cover_still_box_key bigint NULL REFERENCES video_still_boxes ON DELETE SET NULL`;
  `first_utc`, `last_utc timestamptz NOT NULL`; `span_s real`, `path_m real`, `n_sightings int`, `n_episodes int`,
  `n_places int`, `n_turns int`; `rule_digest text NOT NULL`; `state text NOT NULL DEFAULT 'open' CHECK IN
  ('open','dismissed')`; `reviewed_at`, `reviewed_by_user_key` (`user_key_column()`); `detected_at`, `updated_at`.
  `UNIQUE (project_id, identity_kind, identity_key, first_utc)` (the idempotent upsert). Indexes
  `ix_following_alerts_recent (project_id, last_utc DESC, alert_key DESC)` and `ix_following_alerts_open (project_id,
  last_utc DESC, alert_key DESC) WHERE state = 'open'` (Q7); `fk_index` on `cover_still_box_key` partial.
- `following_alert_sightings`: `alert_key` FK `ON DELETE CASCADE`, `photo_key bigint`, `track_no int`, `project_id`,
  PK `(alert_key, photo_key, track_no)`, FK `(photo_key, track_no) REFERENCES video_object_tracks ON DELETE CASCADE`,
  index `ix_following_alert_sightings_track (photo_key, track_no)` (the cascade).
- `following_known`: `project_id`, `text_fold`, PK `(project_id, text_fold)`, `added_at`, `added_by_user_key`. A known
  vehicle (the family's own car) never alerts.

All three with forced row security under the project, as every project table.

**The rule** (pure, `src/domain/following.py`, PV6). Input: the window's sightings (track ref, folded text or none,
vector ref, `start_utc`, `end_utc`, start and end positions), the camera's own path in the window (time, lat, lon,
heading; thinned to one point a second), the vector similarities the service computed for the window's pairs, and
`FollowingRule`:

| Setting (library settings key) | Default | Meaning |
|---|---|---|
| `following_enabled` | `true` | run the sweep and the vectors for this library |
| `following_min_minutes` | 10 | span from the first sighting's start to the last one's end |
| `following_min_km` | 5 | distance the camera drove in that span |
| `following_min_episodes` | 3 | separate sightings; sightings closer than the gap below are one episode (a track split by an occlusion, or the front and rear camera at the same moment) |
| `following_episode_gap_s` | 120 | |
| `following_min_places` | 3 | episodes whose start positions are at least `following_place_separation_m` apart |
| `following_place_separation_m` | 500 | |
| `following_min_turns` | 2 | turns of the camera's own path (heading change >= 60 degrees within 30 s) between the first and last episode with the vehicle seen after each; `0` disables the turn test |
| `following_look_similarity` | 0.90 | cosine similarity for a look match (to calibrate, owed row W3) |
| `following_text_max_edits` | 1 | two readings of 5+ characters within this many edits are one plate (a misread) |
| `following_window_minutes` | 120 | the longest span one alert covers |

Steps: (1) group sightings by identity with union-find: an edge for equal folds or folds within
`following_text_max_edits` (rapidfuzz); an edge for a look similarity at or above the setting when at least one side has
no reading; a cannot-link between two confident different readings, so two same-model white cars with different plates
never merge; (2) split each group into episodes by the gap; (3) measure span, the camera's path distance over the span,
places and turns; (4) flag when span, distance and places pass and either episodes or turns pass; (5) skip known
vehicles. The served `why` is a list of sentences built in `src/domain/following_words.py`, for example "Seen 4 times
over 23 minutes while you drove 14 km, after 3 turns." A look-only alert says "Matched by how the car looks, not by its
plate." Settings are validated with bounds in `src/services/library/settings.py` (`_checked`).

**The sweep** (PV6): a beat tick every 10 minutes (`src/services/periodic/following_tick.py`) starts the job
`library_following_sweep` (kind in `src/config/job_kinds/library_following.py`, exclusive per project) for each library
with `following_enabled` and tracks newer than its watermark (machine key `following_swept_to` in the library settings,
never patched or served, like `home_model_cut`). The job reads the window [new tracks' earliest start minus the window,
their latest end plus the window] by Q6, the camera's points from the media tracks covering it, the vectors of the
window's best boxes (one `<=>` statement over `subject_key = ANY(:keys)`), runs the rule, and upserts alerts and
members in one transaction: a `dismissed` alert keeps its state and review fields (a person's decision is never
overwritten by a machine result); its counts may grow. Then it advances the watermark.

**Routes** (`src/routers/curation/library_following.py`, wire in `src/schemas/curation/library_following.py`):
`GET {L}/following` (keyset, `state=open|all`), `GET {L}/following/{alert_id}` (alert + members as `VehicleSighting` +
the camera's path for the map), `PUT {L}/following/{alert_id}/review` (`{state: open|dismissed}`, `expected` updated_at
for optimistic concurrency), `GET {L}/following/known`, `PUT {L}/following/known/{vehicle_id}`,
`DELETE {L}/following/known/{vehicle_id}`. `FollowingAlert {alert_id, identity, vehicle_id or null, text or null,
cover_url, first_seen, last_seen, span_s, path_km, sightings, episodes, places, turns, state, why}`.

### 4.9 Redaction serving

**In the app** (PV2): `src/services/privacy/redact_boxes.py` collects the boxes of a set of photos by Q11 (faces
boxes; plate boxes of live, non-rejected plate rows; for a video tile, the boxes on its poster frame) and the action per
subject for the surface. `PhotoTile` (`src/schemas/curation/library_organise.py`) gains `redact: list[RedactBox]` and
`redact_pending: bool`, filled by `keyed_tiles_for` (`src/services/library/tiles.py`) in one batched read per page,
only while an in-app action is `blur`. The viewer payload [U: `rg "class PhotoDetail|class ViewerPhoto"
src/schemas/curation`] gains the same; with `hide`, the face boxes of `GET {L}/photos/{image_id}/faces`
(`src/routers/curation/library_people.py:336`) and the plate readings of `GET {L}/photos/{image_id}/plate_text` are
not served for the viewer overlay (each answers an empty list with `hidden: true` and the served sentence).
`RedactBox {kind: 'face'|'plate', box: [x1, y1, x2, y2]}` normalised, the box grown by 10% each side.

**Shares and exports** (PV7): `src/domain/redaction.py` (pure: the pixel rectangles of the boxes, the digest of
boxes + actions + `REDACTION_VERSION`) and `src/services/privacy/redaction_render.py` (Pillow: Gaussian blur of each
rectangle, radius `max(8, 0.15 * min(w, h))` of the rectangle; JPEG quality as the derived files). A redacted derivative
is a derived file keyed by the photo's content key and the digest [U: `rg "def cache_key|derived" src/domain/derived_keys.py src/services/curation/derived_files.py`],
rendered by the job `privacy_redact` (queue of the library worker; idempotency key = photo + digest), queued on demand by
a share image request (which answers 503 `redaction_pending` until it exists) and in bulk when a share is created or its
photos change. The share-scoped image routes (thumbnail, preview, original, video poster, stills, storyboard sheets
[U: `rg "share" src/routers/curation/images*.py src/services/sharing/views.py`]) serve only the redacted derivative
while the share action is `blur`; video playback follows section 4.2. Export writers burn the blur in at write time:
library zip (`src/services/library/zip_writer.py`), share zip, print export, dataset export
(`src/services/curation/export_single_class*.py`) [U: `rg "include_plate_text" src/services` lists the writers].

---

## 5. Frontend (Cropwright) [P]

Svelte 5 + TypeScript, types from `contracts/`, `$lib`/`$components` aliases, Lucide icons, no emoji, served words
only (no frontend wording of a decision).

- **Privacy** (PV8): one Privacy section in library Settings (replacing the mode part of `PlateTextSettings.svelte`)
  and the project's Privacy tab (`frontend/src/routes/p/[project]/plate_text/privacy/`): a small table, rows Faces and
  Plates, columns In the app, Shares, Exports, each a `Segmented` of Show/Blur/Hide, plus each feature's on/off switch,
  the retention days and the deployment ceiling notice, all from `GET {P}/privacy`; `PUT` with `expected_revision`.
  `policyController.svelte.ts` and `PrivacyMode.svelte` move to the new route (no copy kept).
- **Blur drawing** (PV8): `PhotoTile.svelte`, the viewer (`PhotoViewer.svelte`) and the share viewer draw one
  absolutely positioned element per served `redact` box with `backdrop-filter: blur(...)`; `redact_pending` draws the
  placeholder. No frontend reads the privacy row to decide.
- **Processing** (PV8): the Plates row for photos and videos is served like the Faces row; nothing new to decide.
- **Vehicles analyst** (PV9): `VehiclesScreen.svelte` gains the sorts (served list), `closest` when the match is near;
  the detail (`library/vehicles/[vehicleId]`) gets tabs Timeline (sightings, photo or video still with its box drawn,
  seen time, video time, place, reading; a row opens the viewer at `?t=`), Map (`MapView` with the segments in time
  order and numbered points), Seen together, Nearby. A shared component serves the project Groups tab
  (`GroupsList.svelte`) with Timeline and Map.
- **Video detail** (PV9): a Plates panel beside `VideoPeoplePanel.svelte` from `GET {L}/videos/{image_id}/plates`.
- **Following** (PV9): a Following screen in the library sidebar: alert cards (cover, plate or "looks like", why
  sentences, span, distance), a detail with the camera's path and the sightings on the map, Dismiss and "Known vehicle"
  actions; the settings section for the thresholds.
- Each screen is opened in a browser at desktop and 430 px by the coordinator's wave (full-page screenshots, viewed).

---

## 6. Standards this plan applies, and how each is checked

| Standard | Applies to | Checked by |
|---|---|---|
| Integer keys inside, public ids outside | all new tables and wire ids (`alert_id` UUID; sighting ids from `crop_id`, `image_id`) | wire-model tests reject integer-key fields; review question |
| SQL only in repositories; no query per row | Q1 to Q11 | layering ratchet (`scripts/codegen/check_layering.py`); review |
| Keyset paging, never `OFFSET` | every list route | tests on cursor round-trips; `rg OFFSET` in the new repos is empty |
| An index and a plan test as `op_app` per query | Q1 to Q11 | `tests/db/test_*_plans.py` (DB tier, coordinator's wave) |
| Fail closed | privacy actions, redaction pending, stage switches, engine down | red-first unit tests for each refusal |
| Lock rule: a person's decision is never overwritten | dismissed alerts, known vehicles, typed photo readings | sweep upsert test |
| No shims, no dead code | `/vehicles/{id}/photos`, `plate_text/policy` routes, `faces_allowed` parameter, `plate_text_policies` names | `scripts/codegen` unused-code ratchet; `rg` in review |
| Class identity by name | `VEHICLE_CLASSES` names, `class_name` columns | existing guards |
| Handlers never block; long work to jobs | redaction render, video follow-up, sweep | review; no Pillow import under `src/routers` |
| Contract from code | every route change | `make contracts` + `make contracts-check` exit code |
| Format, lint, type gates | every touched file | hooks on touched files; `npm run check` + vitest for frontend |
| Docs vs code | every new route and setting | `scripts/docs/check_docs_vs_code.py` |

---

## 7. Migrations

One schema revision and one data revision, both in PV0, so every later lane codes against fixed names. Numbers are the
next free ones after the head at merge time (`0078`, `0079` at `6bef0dc7a3`); the coordinator renumbers if a parallel
lane took them. No other lane adds a migration: a lane that finds a missing column stops and reports.

- `0078_privacy_and_video_reads`: section 4.2 (rename + display columns), 4.3 (still boxes, `still_box_texts`, track
  columns, vector target, ledger kind), 4.8 (following tables). Downgrade reverses each step (the rename back as 0074's
  downgrade does).
- `0079_plate_fold_confusables`: section 4.6.

---

## 8. Lanes

Waves: **A** (PV0) merges first; **B** (PV1 to PV6, six lanes in parallel, each starting from A's merge); **C** (PV7
to PV9, after B is merged and `make contracts` regenerated on the integration branch). Each lane works in its own
worktree under `.claude/worktrees/<lane>` on `lane/<lane>`, under the wave-7 common rules (light checks only; DB tier,
compose, e2e and GPU rows are owed to the coordinator). Every card's first step: read this plan's sections it names,
and check every name it uses with `rg` before coding; a name that does not match stops the lane.

Shared-file note: `contracts/` is regenerated by the coordinator after each merge (every backend lane runs
`make contracts` and commits its own; conflicts there are resolved by regenerating). The one source file two lanes
edit is `src/schemas/curation/library_plate_text.py`: PV1 deletes the policy models, PV5 edits `PlateTextGroup(s)`;
separate hunks. `src/config/task_routes/` [U: one file per family or one shared file]: PV4 and PV6 each add their own
entry; separate hunks.

### PV0 `v8-pv-schema` (wave A): the schema, the fold map, the privacy decision core

- **Model, effort:** Sonnet, high.
- **Start:** now, from `int/v080`.
- **Files:** `src/db/migrations/versions/0078_privacy_and_video_reads.py` + `schema_0078/`, `0079_plate_fold_confusables.py`
  + `schema_0079/`; models in `src/db/models/library_advanced.py` (`PrivacyPolicy` replaces `PlateTextPolicy`),
  `library_video.py`, new `src/db/models/following.py`, `analysis.py` (kind), `embeddings.py` (target check),
  `src/db/models/__init__.py`; `src/domain/embedding_spaces.py`, `src/db/vector_ddl.py`; `src/db/repos/privacy_policies.py`
  (replaces `plate_text_policies.py`: read and write of the row, same statements renamed) with mechanical call-site
  updates (`rg plate_text_policies src tests`); new `src/domain/privacy_display.py` (`PrivacyValues`, `Action`,
  `Subject`, `Surface`, `effective_action`, the row parser); `src/domain/video_choice.py` (only `'plates'` added to
  `VideoStage`, **not** to `built`); `src/config/library_plates.py` (`PLATE_CONFUSABLES`, profile map,
  `library_fold_profile`) and the library fold call sites of section 4.6; `examples/region_profiles/license_plate.json`
  and the plate templates.
- **Red first:** `tests/domain/test_privacy_display.py` (every subject x surface x action; share switch narrows only;
  unknown action raises); `tests/domain/test_plate_confusables.py` (map is valid; `fold('A8C-1O2') == fold('ABC102')`;
  a library refold produces the confusable fold); `tests/storage/test_privacy_names_offline.py` (no
  `plate_text_policies` name left outside migrations); `tests/db/test_migration_0078.py` and `test_migration_0079.py`
  (upgrade, downgrade, one head; the 0079 SQL twin equals `region_text.normalize` on fixtures) **pending wave run**.
- **Checks:** ruff, mypy, hooks on touched files; `tests/db/test_migrations.py` one-head check offline if it runs
  without a database [U].
- **Owed:** migration up/down on a copy of a live-sized database (coordinator); the refold row count on the owner's
  library.
- **Docs:** `docs-site/docs/developer-guide/plate-text-dev.mdx`: storage section (no plate table; video readings;
  the fold map).

### PV1 `v8-pv-privacy` (wave B): the privacy routes and the privacy closure

- **Model, effort:** Sonnet, high (privacy surface).
- **Start:** after PV0 merges.
- **Files:** `src/services/curation/privacy_policy.py` (from `plate_text_policy.py`: get, change, the purge on a turn
  to `off`, setting `faces_enabled` through `src/services/library/settings.py`'s public setter [U: name]),
  `src/routers/curation/privacy.py` (from `plate_text_policy.py`; `GET`/`PUT {P}/privacy`; the old routes deleted),
  `src/schemas/curation/privacy.py` (`PrivacySettings`, `PrivacyUpdate`, `PrivacyErrorDetail`; old models deleted from
  `library_plate_text.py`), new `src/domain/privacy_words.py`, `src/services/curation/plate_text_mode.py` (reads the new
  row), `src/services/curation/plate_text_purge.py` + `src/db/repos/plate_text_purge.py` (video sink),
  `src/services/periodic/plate_text_retention.py` (video readings), `src/services/erasure/runner.py` (subject
  `plate_text` covers video readings and alerts), `src/routers/curation/__init__.py` (router module list).
- **Red first:** `tests/services/test_privacy_policy.py` (defaults with no row; revision conflict; above-ceiling
  refusal; faces toggle lands in settings in the same transaction); `tests/curation/test_privacy_routes.py`;
  `tests/services/test_plate_text_purge.py` gains the video sink case; `tests/periodic/test_plate_text_retention_tick.py`
  gains video readings; `tests/db/test_plate_text_purge_db.py` video case **pending wave run**.
- **Owed:** purge on a library with video readings (DB tier); the privacy page e2e after PV8.
- **Docs:** `docs-site/docs/guides/privacy-and-location.mdx` (faces and plates display), developer section in the
  same page.

### PV2 `v8-pv-redact-app` (wave B): redact boxes in the app

- **Model, effort:** Sonnet, medium.
- **Start:** after PV0 merges.
- **Files:** new `src/services/privacy/__init__.py`, `src/services/privacy/redact_boxes.py`,
  `src/db/repos/redact_box_reads.py` (Q11); `src/services/library/tiles.py`; `src/schemas/curation/library_organise.py`
  (`PhotoTile.redact`, `redact_pending`, `RedactBox`); the viewer payload schema and service [U, section 4.9]; the hide
  answers of the faces overlay and plate readings routes (`src/services/library/people/` [U: the service behind
  `library_people.py:336`], `src/services/library/plate_readings.py`).
- **Red first:** `tests/services/test_redact_boxes.py` (blur serves boxes grown 10%; show serves none; pending when the
  ledger is not done; a video tile uses its poster frame); `tests/library/test_tiles_redact.py`;
  `tests/db/test_redact_box_plans.py` **pending wave run**.
- **Owed:** viewer and grid screenshots after PV8.
- **Docs:** `docs-site/docs/developer-guide/redaction.mdx` (new): what the app serves.

### PV3 `v8-pv-plates-task` (wave B): `plates` as a stage, switch-governed like faces

- **Model, effort:** Sonnet, high (choice core).
- **Start:** after PV0 merges.
- **Files:** `src/domain/stage_choice.py`, `processing_choice.py`, `video_choice.py` (built, requires, effects, the
  vehicle-class rule), `processing_words.py`; `src/services/curation/processing_store.py`, `processing_view.py`,
  `processing_view_video.py`, `processing_video.py`, `stage_rows.py`; `src/services/library/video/analyse_choice.py`,
  `upload_choice.py`, `detail.py`; `src/services/library/plate_job.py` (runs on the stage).
- **Red first:** `tests/domain/test_stage_choice_switches.py` (a switched stage is never stored; on with its switch;
  `plates_disabled`; requires `detect`); `tests/domain/test_video_choice_plates.py` (`no_vehicle_class`; classes
  narrowed without a vehicle); the existing photo and video choice tests pass unchanged apart from the renamed
  parameter (their expectations do not move); `tests/library/test_plate_text_job.py` gains "stage off, job does
  nothing".
- **Owed:** none beyond the wave suite.
- **Docs:** `docs-site/docs/guides/processing.mdx` (the Plates row for photos and videos).

### PV4 `v8-pv-video-plates` (wave B): video plates, track places, crop vectors

- **Model, effort:** Sonnet, high.
- **Start:** after PV0 merges (uses the `'plates'` literal PV0 added; PV3 makes it runnable; the lane tests with a
  choice built directly).
- **Files:** `src/services/library/video/analyse_window.py` (vehicle pick), `analyse_job.py` and `analyse_ports.py`
  (queue the follow-up), new `src/services/library/video/objects_job.py`, new `src/domain/track_place.py`,
  `src/db/repos/video_still_boxes.py` (region rows), new `src/db/repos/still_box_texts.py`, new
  `src/db/repos/video_track_places.py`, new `src/config/job_kinds/library_video_objects.py`, new
  `src/tasks/library_video_objects.py`, its task route, the still-box space creation [U, section 4.3].
- **Red first:** `tests/domain/test_track_place.py` (interpolation inside a segment only; NULL outside; path sum;
  no clock gives NULL time); `tests/library/video/test_vehicle_pick.py` (best still per track kept, replaced pick
  deleted and its frame and rows updated); `tests/library/video/test_objects_job.py` with a stubbed engine (one call per
  best still with region + embed_crops and the boxes; readings folded with the plate map; engine down raises; plates off
  skips step 2; ledger row written); `tests/db/test_video_reads_plans.py` **pending wave run**.
- **Owed:** GPU 1 short row through `oplock.sh`: a public COCO street photo used as a still, region + embed_crops with
  two vehicle boxes, plate boxes and two vectors returned (coordinator if the engine needs the stack); live row W1
  (section 9).
- **Docs:** `docs-site/docs/developer-guide/plate-text-dev.mdx` video section (after PV0's storage section; separate
  heading).

### PV5 `v8-pv-analyst-api` (wave B): the analyst queries and routes

- **Model, effort:** Sonnet, high (queries at scale).
- **Start:** after PV0 merges.
- **Files:** `src/db/repos/library_vehicle_reads.py` (Q1, Q1n stats, Q4, Q5), new `src/db/repos/sighting_reads.py`
  (Q2, Q3), `src/services/library/vehicles.py`, new `src/services/library/sightings.py`,
  `src/routers/curation/library_vehicles.py`, `src/schemas/curation/library_vehicles.py`; new
  `src/routers/curation/library_video_plates.py` + `src/schemas/curation/library_video_plates.py` (video plates panel and
  stills route); workspace: `src/routers/curation/plate_text.py`, `src/services/curation/plate_text_groups.py`,
  `src/db/repos/plate_text_groups.py`, `src/schemas/curation/library_plate_text.py` (groups hunk only);
  `src/db/queries/library_filter/plate_text.py` and `src/services/library/plate_text_filter.py` (videos, Q10).
- **Red first:** `tests/library/test_vehicles_sightings.py` (photo and video sightings merged and ordered; ids from
  public ids only; place omitted under `drop`); `tests/library/test_vehicles_sorts.py` (four sorts + closest, keyset
  round trip); `tests/library/test_vehicles_together_nearby.py`; `tests/library/test_plate_filter_videos.py`;
  `tests/db/test_vehicle_analyst_plans.py` (Q1 to Q5, Q10 at the sizes of section 4.5) **pending wave run**.
- **Owed:** the plan tests at size (DB tier); W2.
- **Docs:** `docs-site/docs/guides/plate-text.mdx` (the analyst: search kinds, sorts, timeline, map, together, nearby).

### PV6 `v8-pv-following` (wave B): the following rule, sweep and routes

- **Model, effort:** Sonnet, high (rule) .
- **Start:** after PV0 merges.
- **Files:** new `src/domain/following.py`, `src/domain/following_words.py`, `src/db/repos/following_alerts.py`
  (Q6 to Q8, upsert, known), `src/services/library/following/{sweep,alerts}.py`, `src/services/periodic/following_tick.py`
  + its beat entry [U: `rg "plate_text_retention" src/tasks` shows where ticks are scheduled],
  `src/config/job_kinds/library_following.py`, `src/tasks/library_following.py`, its task route,
  `src/routers/curation/library_following.py`, `src/schemas/curation/library_following.py`,
  `src/services/library/settings.py` (the `following_*` keys, bounds, the machine key) and the settings patch schema
  [U: `rg "class LibrarySettingsPatch" src/schemas`].
- **Red first:** `tests/domain/test_following.py`: a staged synthetic drive (the camera's points on a road with three
  turns; one car seen in 4 episodes over 20 min and 12 km is flagged; a car beside you on a highway for 15 min with no
  turn and 1 episode is flagged only when `following_min_turns` is 0; two different confident plates with similar
  vectors never merge; a misread within one edit merges; a look-only group is flagged with the look sentence; a known
  plate never flags); `tests/library/test_following_sweep.py` (dismissed state kept on re-run; watermark advances; window
  split above 20k tracks); `tests/db/test_following_plans.py` **pending wave run**. (Synthetic data is fine here: the
  rule is geometry and counting, not a quality claim; the quality claim is W3.)
- **Owed:** W3 (calibration of the look similarity on real video).
- **Docs:** `docs-site/docs/guides/following.mdx` (new), with the settings table.

### PV7 `v8-pv-redact-out` (wave C): burned-in redaction for shares and exports

- **Model, effort:** Sonnet, high (privacy surface).
- **Start:** after PV1 and PV2 merge.
- **Files:** new `src/domain/redaction.py`, `src/services/privacy/redaction_render.py`, new job kind
  `src/config/job_kinds/privacy_redact.py` + `src/tasks/privacy_redact.py` + task route; the share-scoped image routes
  and the video playback refusal [U, section 4.9]; the export writers [U, section 4.9]; share create/update hooks in
  `src/services/sharing/{links,albums,partners}.py` (bulk render).
- **Red first:** `tests/domain/test_redaction.py` (rectangles, digest changes with boxes or action);
  `tests/services/test_redaction_render.py` (pixels inside the rectangle change, outside are byte-equal on a public COCO
  image fixture); `tests/sharing/test_share_redaction.py` (pending answer; never the original; video playback 409);
  `tests/library/test_zip_redaction.py`.
- **Owed:** share viewer screenshots; a shared album opened by a second account in the e2e wave.
- **Docs:** `docs-site/docs/developer-guide/redaction.mdx` (the outbound section, after PV2's).

### PV8 `v8-pv-ui-privacy` (wave C): privacy page, Processing rows, blur drawing

- **Model, effort:** Sonnet, medium.
- **Start:** after B merges and contracts are regenerated.
- **Files:** `frontend/src/lib/components/library/settings/PlateTextSettings.svelte` (mode part out),
  new `frontend/src/lib/components/privacy/PrivacyTable.svelte`, `frontend/src/lib/privacy/privacyController.svelte.ts`
  (replaces `lib/plateText/policyController.svelte.ts`), `frontend/src/routes/p/[project]/plate_text/privacy/+page.svelte`,
  `frontend/src/lib/components/plateText/PrivacyMode.svelte` (removed), `PhotoTile.svelte`, the viewer, the share viewer
  (`frontend/src/routes/s/`), new `frontend/src/lib/components/privacy/RedactLayer.svelte`, the API module
  `frontend/src/lib/api_privacy.ts` (replaces the policy calls in `api_plateText.ts`).
- **Red first:** vitest for `RedactLayer` (one element per served box; pending placeholder) and `PrivacyTable` (served
  choices only; revision conflict shows the served sentence); `npm run check`.
- **Owed:** browser check desktop + 430 px (coordinator's wave).

### PV9 `v8-pv-ui-analyst` (wave C): vehicles analyst, video plates panel, following

- **Model, effort:** Sonnet, medium.
- **Start:** after B merges and contracts are regenerated.
- **Files:** `frontend/src/lib/components/library/vehicles/*` (list sorts, detail tabs; `VehiclePhotos.svelte` replaced
  by `VehicleTimeline.svelte`), new `VehicleMap.svelte`, `VehicleTogether.svelte`, `VehicleNearby.svelte`,
  `frontend/src/lib/api_libraryVehicles.ts`, `frontend/src/lib/library/vehiclesView.ts`;
  `frontend/src/lib/components/plateText/GroupsList.svelte` and `TextPhotos.svelte` (shared timeline);
  new `frontend/src/lib/components/library/video/VideoPlatesPanel.svelte`; new
  `frontend/src/routes/p/[project]/library/following/` + `frontend/src/lib/components/library/following/*`,
  `frontend/src/lib/api_libraryFollowing.ts`, the sidebar entry (`LibrarySidebar.svelte`), the following settings
  section.
- **Red first:** vitest for the timeline (a video row opens `?t=`), map segments, following card (served `why` shown
  verbatim); `npm run check`.
- **Owed:** browser check desktop + 430 px; the e2e of a sighting opening in the viewer at its time.

---

## 9. The coordinator's test round and owed rows

One wave after B, one after C (full offline suite, DB tier with every plan test above, `--all-files` pre-commit and
pre-push, contracts check, docs check, frontend check and build). Rows that need the stack, GPU or real data:

| Row | What | Data | Where |
|---|---|---|---|
| W1 | A GPS dashcam clip (front) and its rear clip analysed with `plates` on: plates read per vehicle track, positions filled, the Plates panel and the analyst show them, a sighting opens at its time | the owner's own dashcam clips (not committed, not named in docs) | GPU 1 via `oplock.sh`, `-p` test stack |
| W2 | Analyst queries at size: Q1 to Q5, Q10 plans and timings on 1M plate boxes | `tests/db/_plate_text_world.py` scaled | DB tier |
| W3 | Look similarity calibration: share of same-car and different-car pairs above 0.80 to 0.95 on vehicle crops from real drives; the default is set from it | owner's dashcam clips; public COCO vehicle crops as a negative set | GPU 1 |
| W4 | A staged follow: a second car follows for 15 min with turns; it is flagged; ordinary traffic on the same drive is not | owner question 7 | GPU 1 |
| W5 | Share with plates and faces on `blur`: thumbnails, previews, original, poster and stills are redacted; playback is refused; a zip export is redacted | COCO images with faces and cars | e2e |
| W6 | Screens at desktop and 430 px: Privacy, Vehicles analyst (each tab), Following, Plates panel | as W1, W5 | e2e, viewed |
| W7 | Timing of the follow-up per video and of the sweep per window (owed, no lane claims a number) | W1 | coordinator |

---

## 10. Verification: done when

1. No plate-named table exists (`privacy_policies` is the settings row); video plates are `region` still boxes with
   general readings; `rg -n "plate_text_policies" src` finds only migrations.
2. The Processing page shows Plates for photos and videos, governed by the one switch; new videos get plates with no
   other step.
3. The Privacy table sets show/blur/hide per subject and surface; every surface obeys it, and a blurred share never
   serves unredacted bytes (W5).
4. The analyst lists, sorts, searches (exact, part, near, with confusions) photos and videos server-side, and opens any
   sighting at its moment (W1, W6); map, together and nearby answer within the plan-test bounds (W2).
5. A staged follow is flagged with served reasons, and a dismissed alert stays dismissed (W4).
6. Purge, retention and erasure remove video readings and plate alerts; the offline guards and plan tests are green.
7. Docs pages listed in the cards exist and pass `check_docs_vs_code.py`.

---

## 11. Owner questions, each with a recommendation

1. **Display defaults.** Keep today's behaviour as the default (faces show everywhere; plates show in the app, text
   hidden in shares and exports, pixels not blurred), with Blur one click away on the Privacy table? Or blur plates in
   shares by default? **Recommend: today's behaviour as the default**, so nothing changes silently for an existing
   library; the Privacy page says what each choice does.
2. **Videos in a blurred share.** Playback cannot be blurred until per-frame boxes exist. **Recommend: refuse playback
   in a share whose action is Blur for a subject the video holds** (poster and stills stay, redacted), with a served
   sentence; per-frame blur is a later plan.
3. **Where the face on/off switch lives.** **Recommend: keep `faces_enabled` in the library settings** (its one reader
   stays) and let the Privacy route show and set it, rather than moving it into the privacy row.
4. **The plate confusable map and the refold.** Map O, Q, D to 0; I to 1; Z to 2; S to 5; G to 6; B to 8, and refold
   every library's stored readings, so plate entries differing only by a confusion merge into one? **Recommend yes.**
   Workspaces keep their own profiles; new workspaces get the map from the template.
5. **Following defaults.** 10 minutes, 5 km, 3 separate sightings at 3 places 500 m apart, and 2 turns, per library,
   adjustable on its settings page; alerts from GPS video only (photos later). **Recommend yes**, with the look
   similarity default set from row W3.
6. **Matching by look.** Use the library's existing crop vectors now, label look-only alerts "matched by how the car
   looks", and move to a vehicle re-identification model when plan 14's appearance model lands. **Recommend yes.**
7. **A staged test drive.** Row W4 needs one drive with a known follower (a second car you arrange, 15 minutes with
   turns, front and rear camera). **Recommend** you record one when convenient; until then the rule is proven on the
   synthetic drive of PV6 and the quality claim waits.
8. **Live camera streams.** "Feeds" here means dashcam files (folder, upload, phone). A live RTSP stream is a separate
   ingest path. **Recommend a later plan** after v0.8.0.

---

## 12. Sources

Code read at `6bef0dc7a3` (section 1 gives each path). Plans: `docs/design/v080_rust/13_video_stage_choice_plan.md`
sections 3, 4.1, 4.8, 9 (question 9); `docs/design/v080_rust/14_tracker_reid_plan.md` section 0. Documentation (each
lane re-reads for the pinned version and cites it): PostgreSQL 18 pg_trgm, fuzzystrmatch, geometric functions and
operators, GiST built-in operator classes, generated columns, row security, ALTER TABLE, string functions
(`translate`), unaccent; PostGIS `ST_DWithin` (considered, not adopted); pgvector README; Pillow 13 `ImageFilter` and
`Image`; rapidfuzz 3.14 Levenshtein; SymSpell; MDN `backdrop-filter`; Celery periodic tasks. URLs in section 2.

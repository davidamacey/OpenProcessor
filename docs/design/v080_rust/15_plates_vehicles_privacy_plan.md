# Plan 15: plate reading as a task on photos and videos, the vehicles analyst view, "is a vehicle following me", and one privacy display setting for faces and plates

**Scope of vehicle following ("is a vehicle following me": PV6, the Following screen of PV9, the following halves
of PV7, the `following_*` settings): pending after 0.8.0.** Dropped from 0.8.0 on 13 Dec 2026, put back on 14 Dec, and
held again the same day by the owner's answer to plan 21's question OQ11: following ships only together with the
owner's staged follow drive (row W4), which comes after the release. It stays below as the plan of a later release;
every mention of following, `library_following`, `following_alerts` or PV6 in this file describes that later work.
The lane cards written for the 0.8.0 finish (F10 and F11 of plan 23) are kept whole in section 14, so nothing is lost.
The tables of 4.8 exist from PV0's migration but nothing writes them; they stay (plan 24 card Q6 keeps them).

Status: **plates and vehicles built and merged; vehicle following pending after 0.8.0** (PV6 and the following halves of PV7 and PV9; their lane cards are in section 14). Written 12 Dec 2026 against `int/v080` at `6bef0dc7a3` (worktree
`.claude/worktrees/int-v080`), from the owner's ask of 12 Dec; fix pass the same day after the independent review
and the owner's answers (section 11), names re-checked at `5071fba776` (no `src/` change since `6bef0dc7a3`). Second
amendment the same day from the owner's answers on shares and video (section 11, rows 9 and 10): everything that goes to
a person outside the owner's account is a server-made copy with the blur or cover burned in (section 4.10), video
burn-in is in 0.8.0 as a segment-only GPU job (section 4.11), and shares play video (section 4.12); names re-checked
at `8584f17d16` (no `src/` or `docker/` change since `6bef0dc7a3`). A fresh
implementation agent executes one card of section 8 from this file plus the files that card names. Paths are from the
repository root. Marks: **[E]** read in the code (file given), **[P]** this plan's design, **[U]** unknown until the
lane reads it (the lane reads it with the `rg` given and stops if the answer changes the card). Lane codes PV0 to PV14
are local to this file.

Rules this plan keeps (from `.claude/tmp/v8_wave7_common.md` and `docs/VISION_AND_GOALS.md`): no special plate
storage, class identity by name, fail closed, no shims and no dead code, thin frontend (the backend decides and serves;
the frontend draws), keyset paging and a plan test as `op_app` for every new query, official docs first. Plate and
licence-plate words are not secret; only the owner's trained detector weights are private and are never named.

---

## 0. The user's job

A person points the app at photos and videos (phone photos, and dashcam clips from a front and a rear camera, each with
a GPS track). The app is a library analysed after the fact: files come in by folder, upload or phone, and are analysed
once they are stored. There are no live camera feeds. The detector already finds the vehicles; the plate detector finds
plates on them and the readers read the text. What the person wants from that:

1. **Plate reading is a task like face recognition, and it is on.** One switch, on by default. While it is on, plates
   are found and read in new photos *and* new videos without anything else to do, the viewer shows them, search finds
   them, and the docs say how. When it is turned off, plates are not read in new photos and videos and the plate feature (Vehicles, plate search and
   sort, groups) is off; what was stored is removed by the purge (owner question 1 of plan 15b). Copy text is whole-photo
   text and stays searchable (plan 15b).
2. **Privacy is a display setting**, the same for faces and plates: show them, blur them, or hide (cover) them,
   separately for what the person sees in the app, what a share shows and what an export writes, or turn the feature
   off. Every action starts at Show. In the person's own app, blur and cover are drawn at display time (photos, and
   videos while they play) from boxes the backend serves. Anything that goes to a person outside the account (a share's
   pictures, its video, its downloads and zips) and every file that leaves the app (a library zip, a print export) is a
   server-made copy with the blur or cover burned in; until that copy is ready the share shows a placeholder, never the
   original (owner, 12 Dec).
3. **A vehicles analyst view.** One entry per plate: every time it was seen, in photos and in video, with a thumbnail and
   its box, the time, the video time and the place; sorted by latest, first seen, most sightings or confidence; found by
   the exact plate, part of it, or a near plate. Look-alike characters (O, Q, D and 0; I and 1; Z and 2; S and 5; G and 6;
   B and 8) count as equal **when searching**, and one missing or wrong character is still found; two different plates
   stay two entries. All of it is done by the server. Any sighting opens in the viewer at the right moment. With GPS:
   the sightings on the map, the plate's path over time, plates seen together with it, and vehicles seen at the same
   places.
4. **"Is a vehicle following me?"** (dropped from 0.8.0, 13 Dec: kept as a later plan.) In GPS video, a vehicle seen again and again over a span of time and distance driven,
   and after turns, is flagged. It is matched by its plate when the plate is readable, else by its look (the appearance
   vector the tracker stores per track, plan 14), with the same rule. The thresholds are settings with the defaults the
   owner accepted; the person can mark a vehicle as known (the family's own car) so it never alerts.

The owner's own words: the processing exists; this is now mostly database and configuration. The audit below confirms
that for photos and shows the real gaps: video plates are not built, plate search treats look-alike characters as
different, and there is no blur or cover setting at all.

---

## 1. Audit: what exists [E]

### 1.1 Storage: plates are ordinary detections, readings are general rows

| What | Where | Plate-specific? |
|---|---|---|
| A vehicle in a photo | `items` + `item_state` (`src/db/models/items.py`, `src/db/models/item_state.py`); `item_state.detector_class_name` in `VEHICLE_CLASSES` (`src/config/library_plates.py`) | no |
| A plate box | `region_boxes` (machine box, `detector = 'plate_detector'`) folded into `box_state` (`src/db/models/boxes.py`, `item_state.py`) on the vehicle's item | no |
| A reading | `box_texts` (PK `box_key, reader`; readers `ocr`, `line_reader`, `vote`, `vlm`), folded into `box_state.text`, `text_fold`, `text_tier` (`confident`, `partial`, `none`: `TEXT_TIERS`, `src/db/models/boxes.py:27`), `text_choice`, `text_disagreement` | no |
| Search copy | `txt.item_box_text` (`folds`, `del_keys`, GIN trigram and GIN deletion keys; `src/db/sql/txt_search.sql`), written only by `txt.put_box_text` from `string_agg(box_state.text_fold)` (`src/db/repos/text_search.py:38`); owned by `op_text_owner` | no |
| Video frames | `video_frames`: one row per sampled frame (every `SAMPLE_EVERY_S` = 2 s, `src/domain/video_analysis.py:21`; at most `MAX_FRAMES_PER_VIDEO` = 900), `still_key` set when the still is kept (a face, a poster candidate, the fallback, or every boxed still while `keep_stills` is on; `keep_stills` defaults to off, `video_choice.py:394`) | no |
| Video still boxes | `video_still_boxes` (sources `object`, `pose`, `open_vocab`; migration 0079; `src/db/models/library_video.py`), only on kept stills | no |
| Video object tracks | `video_object_tracks` (PK `photo_key, track_no`; `class_name`, `start_s`, `end_s`, `best_t_s`, `best_box`, `score`, `n_frames`; written from `TrackWrite`, `src/db/repos/video_frames.py:165`). One box per track (the best); no box per sample | no |
| Video faces | `faces` rows with `video_frame_key` (index `fk_index('faces', 'video_frame_key', partial=True)`, `items.py:277`) on every sampled frame that held a face (the face pick keeps that still) | no |
| GPS | photos: `photo_capture.lat/lon` (GiST `ix_photo_capture_location` on `point(lon, lat)`, `src/db/models/photos.py`); videos: `media_tracks` (one per video's own GPS track, GiST `ix_media_tracks_span` on its time range) + `media_track_points` (`t_utc`, `lat`, `lon`, `t_media_s`, `heading_deg`, `speed_mps`; index `ix_media_track_points_time (track_key, t_utc)`; `src/db/models/library.py`), timeline rules in `src/domain/video_track_time.py` | no |
| Vectors | `vec.v<lock>_<code>_<space>` per embedding space (`src/db/vector_ddl.py`; targets in `src/domain/embedding_spaces.py`). Plan 14 TK11a adds the `video_track` target and `src/db/repos/video_track_vectors.py`: one appearance vector per object track in the crop encoder's space (plan 14 section 4.8) | no |
| The analysis ledger | `analysis_ledger` (PK `photo_key, kind`; `state`, `reason`, `updated_at` moved on every change, `src/db/repos/analysers.py:365,435`); closed kind list `ANALYSER_KINDS` (`src/db/models/analysis.py:22`; `video_objects` already names the engine's object boxes) | no |
| The policy | `plate_text_policies` (one row per project: `mode` `off`/`raw`, `raw_retention_days`, `revision`; renamed from `identity_text_policies` by 0076; model in `src/db/models/library_advanced.py`, repo `src/db/repos/plate_text_policies.py`) | **the only plate-named table** |

So the owner's point holds for photos: there is no plate table, and the one plate-named table is a settings row.
This plan turns that row into the general privacy row (section 4.2).

### 1.2 Processing today

- **Photos (library):** the job kind `library_plates` (`src/config/job_kinds/region_text.py:53`, `JOB_KIND` in
  `src/services/library/plate_job.py`; service `plate_pass.py`) walks the analysis ledger after each photo run
  (`plate_job.start_after_run`, chained in `src/tasks/jobs_c.py:199` and `jobs_a.py`): kinds `plate_boxes` then
  `plate_read`. `wants_run` needs the effective mode not `off`, `processing_store.runs_stage(..., 'detect')` and the
  plate detector installed. It is in the project-wide exclusive group `region_text_write` with `plate_text_purge`; a
  start that finds the group busy is not an error, because the running job walks the same ledger. Profile
  `LIBRARY_PLATE_PROFILE`. It is a *linked feature* on the Processing page, not a stage (`FEATURE_NEEDS['plates'] =
  ('detect',)` in `src/domain/processing_choice.py`).
- **How the photo pass reads:** `plate_pass._search_photo` calls `RegionDetector.detect_batch_multi(photo, boxes)`
  (`src/services/detection/cascade_detect/region_detector.py:87`; `photo` is `bytes | PhotoFile`) on the whole photo and
  each large vehicle cut; `read_item` (`src/services/curation/region_text_reread.py:175`) reads plate boxes from cuts made
  by `ItemCuts` over a `DerivedPhoto(image_id, storage_key)`. A kept video still is cut the same way when it is named as a
  photo with `storage_key = still_key` (`src/services/library/people/faces.py:face_source`, which does exactly that for
  video faces); `crop_store_keys` refuses only a box of a `media_kind = 'video'` photo.
- **Photos (workspace):** the region stage with a region profile that marks plate text (`DetectionProfile.plate_text`).
- **Video:** plates not built. The video stages are `detect, faces, embed_frame, ocr, pose, open_vocab`
  (`src/domain/video_choice.py`). The engine sends each sampled still with its tracked objects and their `track_no`
  (`engine/video_engine/proto/video_engine_v1.proto`, `Still.objects`, `TrackEnded.best_t_s/best_box`). The prompt job
  (`src/services/library/video/prompts_job.py`) is the model of a follow-up that reads kept stills from the store
  (`build_rooted_store(...).open_read(still_key)`).
- **Faces as the model to copy:** the `faces` stage is governed by a switch, never stored in the choice document:
  `StageFamily.faces_stage`, `faces_allowed` (the deployment ceiling) and `library_faces` (the library's setting) in
  `src/domain/stage_choice.py:254-283`; the library switch is `LibraryValues.faces_enabled`
  (`src/services/library/settings.py`), met with `OP_FACES_ENABLED` in
  `src/services/library/people/face_switch.py:faces_on`. `rg -c faces_allowed` counts 71 lines in 12 source files and
  about 105 lines in 13 test files.
- **Kept-still picks:** `Carry` (`src/services/library/video/analyse_window.py:115`) holds the poster, pending and
  fallback picks; `Carry.deletable` returns a superseded pick's key unless a face, a box (`boxed`) or another pick holds
  it; `analyse_job.py` deletes those files after the window's commit. The frame row's `still_key` is written at pick time
  (`video_frames.py`, frame upsert) and nothing clears it when the file is deleted: a superseded poster candidate leaves
  a frame row naming a deleted file (a latent gap PV4b closes).

### 1.3 Search today

- Exact (fold equality, `src/db/queries/item_filter/boxes.py:32` `text_fold = ANY(...)`, index `ix_box_state_text
  (project_id, text_fold)`), fragment (`txt.fragment_items`, pg_trgm `LIKE`), fuzzy up to two edits (SymSpell deletion
  keys `txt.deletion_keys` + `levenshtein_less_equal`, `txt.near_folds`). Resolution in
  `src/services/library/plate_text_filter.py`, rules in `src/domain/region_text.py` (`normalize`, `fold`,
  `box_text_query`).
- **Gap:** the library folds with `fold_profile` = the active region profile, else a neutral profile with no confusable
  map, and `LIBRARY_PLATE_PROFILE` has no `text_confusables`. So `0`/`O` and `8`/`B` are two edits apart, and "two
  look-alikes plus a missing character" is not found. No shipped profile carries a confusable map.

### 1.4 Views today

- **Library Vehicles** (`frontend/src/routes/p/[project]/library/vehicles/`, `VehiclesScreen.svelte`; routes
  `GET {L}/vehicles`, `{L}/vehicles/{vehicle_id}`, `{L}/vehicles/{vehicle_id}/photos` in
  `src/routers/curation/library_vehicles.py`; service `src/services/library/vehicles.py`; repo
  `src/db/repos/library_vehicle_reads.py`, `vehicles_sql`): one card per folded plate, cover, photo count, first/last
  seen, sort `count`/`last_seen`, match `exact`/`fragment`/`fuzzy`. Photos only.
- **Project plate text** (`frontend/src/routes/p/[project]/plate_text/`: Groups, Search, Privacy; routes
  `GET {P}/plate_text/groups`, `{P}/plate_text/words`, `{P}/plate_text/policy` GET/PUT in
  `src/routers/curation/plate_text.py`, `plate_text_policy.py`). Unchanged by this plan except the policy routes.
- **Viewer:** the photo payload is `PhotoDetail` (`src/schemas/curation/library_organise.py:567`, built in
  `src/services/library/photo_detail.py`): it already carries `plate_text`, `people` and `faces` (the face boxes of the
  overlay). Readings route `GET {L}/photos/{image_id}/plate_text` (`src/routers/curation/library_plate_text.py`).
  `PlateTextInPhoto.svelte`, `PlateBoxes.svelte`.
- **Video detail:** per-video analysis routes live in `src/routers/curation/library_video_analysis.py` (`/people`,
  `/face_tracks`, ...), playback in `library_video_playback.py` (`/playback`, `/preview`, `/hls/...`), files and
  storyboard in `library_videos.py`.
- **Map:** `PlacesMap.svelte`, `TrackMap.svelte`, `frontend/src/lib/components/map/MapView.svelte`; viewer opens a video
  at `?t=` (`frontend/src/lib/library/viewerContext.ts`).

### 1.5 Privacy and sharing today

- Plates: `mode` `off`/`raw` and the ceiling `OP_PLATE_TEXT_MAX_MODE` (`src/config/plate_text.py`); purge
  (`src/services/curation/plate_text_purge.py`, `src/db/repos/plate_text_purge.py`, sinks S1 to S5), retention
  (`src/services/periodic/plate_text_retention.py`; due check `retention_due` -> `plate_text_purge.has_run_before`, which
  looks at photo reading runs only), the erasure subject `plate_text` (`src/services/erasure/runner.py:597`
  `erase_plate_text`: deletes every row of each table in `catalogue.PLATE_TEXT_TABLES`, `catalogue.py:237`, which is
  empty today), share switch `include_plate_text` on `album_shares`, `share_links`, `partner_shares`
  (`src/db/models/sharing.py`; `src/services/sharing/views.py:shared_plate_text` serves readings only when it is true and
  the mode is not `off`), the workspace dataset export key `include_plate_text` (default `false`,
  `src/routers/curation/_export_models.py:112`, `export_single_class.py`), search weight C hidden while off
  (migrations 0067, 0068; removed by plan 15b, lane PV0b).
- Faces: on/off only (`faces_enabled` + `OP_FACES_ENABLED`, set by `PATCH {L}/settings`,
  `settings.patch_settings`). Turning faces off does not purge: the purge is its own action,
  `POST {L}/people/purge` (`src/routers/curation/library_people.py:165`, `face_purge.py`). **No blur and no cover**
  anywhere, for either.
- Shares: the share routes serve photos only: list, detail, `thumbnail`, `preview`, `full`, `download` and the share zip
  (`src/routers/curation/sharing/link.py`, `recipient.py`, helpers `_pictures.py`). **No share serves a video**: links,
  partners and the share zip leave every video out (`src/services/sharing/links.py:300`, `partners.py:9`,
  `share_zip.py:7`).
- Location: the location policy (`drop` or kept) already gates positions in tiles (`src/services/library/tiles.py`,
  `serves_positions = scope.location_policy != 'drop'`).

---

## 2. Documented patterns and libraries this plan uses

Each lane re-reads the pages for the versions it touches and cites them in its commit bodies.

| Need | Choice | Why, and what the repo already does |
|---|---|---|
| Partial plate search | **pg_trgm** (PostgreSQL 18, https://www.postgresql.org/docs/18/pgtrgm.html), GIN `gin_trgm_ops` | Already installed and used (`txt.fragment_items`); `btree_gin` lets the GIN lead with `project_id` |
| Near plate search (edits) | **fuzzystrmatch** `levenshtein_less_equal` (https://www.postgresql.org/docs/18/fuzzystrmatch.html) behind SymSpell deletion keys (https://github.com/wolfgarbe/SymSpell) | Already used (`txt.near_folds`); `levenshtein` has no index support, the deletion keys give it one |
| Look-alike characters at search time | PostgreSQL `translate` (https://www.postgresql.org/docs/18/functions-string.html) in one IMMUTABLE SQL function, an expression index on it (https://www.postgresql.org/docs/18/indexes-expressional.html), and Python `str.translate` with the same map | Byte-equal on both sides because the map touches eight ASCII letters of an already-folded string; no fold changes, no entry merges (section 4.6) |
| Ranking near matches | **rapidfuzz 3.14** `Levenshtein.distance` (https://rapidfuzz.github.io/RapidFuzz/Usage/distance/Levenshtein.html) | Pinned (`requirements.txt:61`) |
| Generated search keys on video readings | PostgreSQL generated columns (https://www.postgresql.org/docs/18/ddl-generated-columns.html) over IMMUTABLE `txt` functions | Same keys as `txt.item_box_text`, written by the database |
| Places and distance | **Plain lat/lon with a GiST index on `point(lon, lat)`**, planar candidates re-checked by haversine (`src/db/repos/library_places.py`, `src/domain/library_events.py:haversine_km`); geometric operators `<@` (https://www.postgresql.org/docs/18/functions-geometry.html, https://www.postgresql.org/docs/18/gist-builtin-opclasses.html) | The repo's spatial approach. **PostGIS is not added**: radii here are 50 m to a few km, where the degree box plus haversine re-check is exact enough |
| Position at a video moment | `src/domain/video_track_time.py` (`media_times`, `split_segments`, `best_covering`) | Already serves video-on-map; interpolate only inside one segment |
| Grouping sightings into one vehicle | **SciPy 1.18 `scipy.cluster.hierarchy.DisjointSet`** (https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.DisjointSet.html) | Pinned (`requirements.txt:32`); the cannot-link check is a dictionary per root beside it, not a hand-written union-find |
| Look similarity | NumPy 2.5 matrix product of L2-normalised vectors (https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) over one batch read from plan 14's `video_track_vectors` | Pinned (`requirements.txt:31`); plan 14 sends the vectors L2-normalised |
| Burned-in blur for pictures that are shared or leave | **Pillow 13.0** `ImageFilter.GaussianBlur` (its `radius` is the standard deviation), `ImageDraw.rectangle`, `Image.thumbnail`, `Image.save` without `exif` (https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html, https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html, https://pillow.readthedocs.io/en/stable/reference/Image.html) | Pinned (`requirements.txt:28`); runs in a worker job, never in a request handler |
| Segment-only video burn-in: cutting and joining | **FFmpeg 8.1** (the pinned jellyfin-ffmpeg build of the product): the **segment muxer** ("Every segment starts with a keyframe of the selected reference stream"; a split time just before a keyframe starts the segment at that keyframe), **stream copy** (`-c copy`), the **concat demuxer** ("All files must have the same streams (same codecs, same time base, etc.)"; "The duration of each file is used to adjust the timestamps of the next file"; its `inpoint`/`outpoint` directives are *not* used because "for non-intra frame codecs you will usually get additional packets"), the bitstream filter **`h264_mp4toannexb`** (length-prefixed to start-code form, parameter sets in band) (https://ffmpeg.org/ffmpeg-formats.html#concat-1, https://ffmpeg.org/ffmpeg-formats.html#segment_002c-stream_005fsegment_002c-ssegment, https://ffmpeg.org/ffmpeg-bitstream-filters.html#h264_005fmp4toannexb, https://ffmpeg.org/ffmpeg.html#Stream-copy, https://trac.ffmpeg.org/wiki/Concatenate) | The only documented way to join stream-copied and re-encoded parts without re-encoding the copied ones; the requirement that every part carry the same codec, time base and frame size is what section 4.11's conditions enforce |
| Reading packets and keyframes | **ffprobe** `-show_packets` (`pts`, `dts`, `duration`, `flags`, `pos`, `size`), `-show_streams`, `-show_data_hash sha256` ("Show a hash of payload data, for packets with -show_packets and for codec extradata with -show_streams"), `-select_streams v:0` (https://ffmpeg.org/ffprobe.html) | ffprobe is dropped from the image today ("nothing calls ffprobe", `scripts/release/build_ffmpeg_base.sh:120`); PV11 keeps it, from the same pinned build, because the burn-in needs packet timestamps and keyframe flags that no stored fact holds |
| H.264 cut points and parameter sets | ITU-T H.264 section 7.3.1 and 7.4.1.2 (NAL unit types; an IDR picture (type 5) starts a coded video sequence and is the only place a new sequence parameter set may take effect) and ISO/IEC 14496-15 (length-prefixed samples; the `avc1` sample entry keeps the parameter sets in the sample description, the `avc3` sample entry also allows them in the samples) | A re-encoded part has the encoder's own SPS/PPS; written in band at its IDR (`avc3`) and with the source's sets in band at the next copied IDR, each part decodes with its own sets. A cut is legal only at an IDR with no leading picture |
| Encoding the re-encoded parts | **NVENC** through FFmpeg (`h264_nvenc`): `-profile:v`, `-level`, `-coder` (`cabac`/`cavlc`), `-bf`, `-refs`, `-forced-idr`, `-no-scenecut`, `-rc vbr -cq` (https://ffmpeg.org/ffmpeg-codecs.html#nvenc; NVIDIA, "Using FFmpeg with NVIDIA GPU Hardware Acceleration", https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/ffmpeg-with-nvidia-gpu/index.html) | `src/services/library/video/gpu_media.py` is the one place NVENC arguments live (guard `tests/library/test_gpu_media_guard.py`); PV11 adds `burn_args` there |
| Drawing the blur into video frames | FFmpeg filters `crop`, `gblur`, `overlay` (per-frame `x`, `y` with `eval=frame`; timeline `enable`), `drawbox` (`t=fill`, timeline `enable`), `sendcmd` (time-scheduled parameter changes) (https://ffmpeg.org/ffmpeg-filters.html#crop, #gblur, #overlay-1, #drawbox, #sendcmd_002c-asendcmd, "Timeline editing") | The documented region-blur pattern (crop, blur, overlay back); frames are decoded on NVDEC and handed to the filter graph in system memory, as the memory render does (`gpu_media.plan_decode(..., frames='system')`) |
| Checking a joined file plays | Playwright (Chromium, Firefox, WebKit), the `HTMLMediaElement` `error` event and `currentTime` (https://playwright.dev/python/docs/browsers, https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/error_event) | The e2e harness already drives the three engines; row W10 |
| Blur and cover at display | CSS `backdrop-filter: blur()` (https://developer.mozilla.org/en-US/docs/Web/CSS/backdrop-filter) and an opaque element over served boxes; for video, the same elements over the `<video>` element switched by its `timeupdate` / `requestVideoFrameCallback` (https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback) | The frontend draws from served boxes (owner rule: backend data, frontend render) |
| Periodic sweep | The repo's beat schedule and job rows (Celery periodic tasks, https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html) | Same pattern as the `plate_text_retention` and `plate_text_purge` ticks (`src/tasks/periodic.py`, `beat_schedule.py`) |

---

## 3. What is decided here, in one table [P]

| Topic | Decision |
|---|---|
| Plate storage | None of its own. Photos keep today's rows. Video plates are `video_still_boxes` rows of a new source `region` (a box found inside an object's box) with `parent_still_box_key`, readings in a general `still_box_texts` table. |
| Plates as a task | A `plates` stage in the photo family (library) and the video family, governed by the plate switch exactly as `faces` is by the face switch; never stored in a choice document; on by default. |
| The privacy row | `plate_text_policies` becomes `privacy_policies`: the plate mode and retention as today, plus a display action per subject and surface, every one defaulting to `show`. |
| Display actions | `show`, `blur`, `hide` (an opaque cover) per subject (`face`, `plate`) per surface (`in_app`, `shares`, `exports`). Shares and exports keep their own `include_plate_text` switches as the text gate. Workspace dataset exports are never touched. |
| Who blurs | **In the owner's own app:** display time; the backend serves `redact` boxes (photos) and a redaction track (video playback); the frontend draws. **Everything a person outside the account receives** (share pictures, share video, share downloads, share zips) **and every file that leaves** (library zip, print export): a server-made copy with the blur or cover burned in, made by a worker job; a share item whose copy is not ready is a placeholder or a 409 `redaction_pending`, never the original (section 4.10). |
| Burned copies | Rows of a new table `outbound_copies`, files under `derived/exports/outbound/<image id>/<copy id>/`, keyed by (photo or video, privacy-setting revision, styles, box revision = a digest of the boxes and the content); a change of either makes a new key, a sweep removes the old copies (section 4.10). |
| Video burn-in | In 0.8.0. Segment-only: only the GOPs that hold a redacted box are decoded on NVDEC, blurred and re-encoded on NVENC with the source's codec parameters; every other GOP is stream-copied; the parts are joined with the concat demuxer. A source where matching is impossible gets one full NVENC re-encode, recorded with a closed reason. A job on the `media_transcode` worker (section 4.11). |
| Share video | Shares play video by byte range: the burned copy when a redaction applies, else the original when the share's details allow it, else a metadata-free share copy; share and library zips pack videos the same way (section 4.12). |
| Look-alike characters | Applied to search keys and queries only; stored folds and entries never change. |
| Sightings | Not a table. A photo sighting is a vehicle item with a reading (today's rows); a video sighting is a vehicle track with its best still, time and place on new columns of `video_object_tracks`. |
| Analyst view | The library Vehicles screen grows into the analyst (photos + video, timeline, map, together, nearby, four sorts, closest-first for near search). The workspace Groups tab is unchanged. |
| Look vectors | Plan 14's `video_track` vectors (one per track, crop encoder space), read through `src/db/repos/video_track_vectors.py`. This plan adds no vector target. |
| Following | **Not in 0.8.0 (13 Dec).** A domain rule over a window of video sightings, run by a sweep driven by the analysis ledger; results in `following_alerts` (+ members) and `following_known`; no plate text stored in alerts. Thresholds are library settings with the accepted defaults; on by default. |

---

## 4. Design [P]

### 4.1 Plates as a task, like faces

**Stage core** (`src/domain/stage_choice.py`, PV3). `StageFamily.faces_stage: S | None` becomes
`switched: Mapping[S, Switch]` with `Switch = Literal['faces', 'plates']`. The two inputs faces has today are kept, as
sets: `faces_allowed: bool` (the deployment ceiling) becomes `allowed: frozenset[Switch]`, and `library_faces: bool`
(the project's own setting, used by `stored_stages`) becomes `on: frozenset[Switch]` (always a subset of `allowed`).
Rules, the same for both switches:

- the stored document never holds a switched stage (`stored_keys` leaves out every switched stage);
- a read adds a switched stage while its switch is in `on` **and its `requires` are in the read set**; a switched stage
  whose needs are unmet is simply not added (never a `missing_dependency` refusal of a stored document);
- a stage set naming a switched stage whose switch is not in `allowed` is refused: `faces_disabled` (unchanged) or
  `plates_disabled` (new);
- a preset means its stages less the switched stages not in `allowed`;
- **naming a preset ignores switched stages** (`preset_named` compares both sets with every switched stage removed), so
  a library whose plate switch is on still reads `detect_and_label`, `full`, `photo_library`, `label_objects` or
  `find_in_videos`, not `custom`. A guard test proves no two presets of a family are equal once switched stages are
  removed (true today: photo presets and video presets differ by more than `faces`). Existing tests whose expected
  `custom` came only from `faces` being added on read change to the preset name, each listed in the commit body with
  this rule as the reason.

`ChoiceErrorReason` gains `plates_disabled` and `no_vehicle_class` (wire reasons: `make contracts` in the same commit).

**How the switches reach the pure functions.** The domain functions stay synchronous. A new service function
`src/services/curation/stage_switches.py:switches(session, project, values) -> Switches` (`Switches(allowed, on)`)
reads, inside the caller's `project_tx`, the deployment ceilings (`OP_FACES_ENABLED` through
`face_switch.faces_on`'s rule, `OP_PLATE_TEXT_MAX_MODE` through `src/config/plate_text.py:effective_mode`), the
library's `faces_enabled` from the `LibraryValues` the caller already holds, and the plate mode from the privacy row
(`src/db/repos/privacy_policies.py`, one read). Every caller calls it once per request or job and passes the sets down.
The callers, all edited by PV3 (`rg -n "faces_allowed|library_faces" src` lists them): `src/domain/processing_choice.py`,
`src/domain/video_choice.py`, `src/services/curation/processing_store.py`, `processing_video.py`, `processing_view.py`,
`processing_view_video.py`, `stage_rows.py`, `src/services/library/video/analyse_choice.py`, `detail.py`,
`reanalyse.py`, `upload_choice.py`. No wrapper keeps the old parameters.

**Photo family.** `ProcessingStage` gains `plates`; `STAGE_REQUIRES['plates'] = ('detect',)`; library only (it is not in
`KIND_ALLOWED['workspace']`: a workspace reads plates through its region profile). No preset lists `plates` (it is
switch-driven). `plates` is not an engine branch (it gates the follow-up job), so `_STAGE_BRANCHES` does not list it.
`FEATURE_NEEDS['plates']` becomes `('plates',)`. The stored-stage reader at `processing_choice.py:315` raises for
`plates` as it does for `faces`. `plate_job.wants_run` asks `processing_store.runs_stage(..., 'plates')` (switch-aware)
instead of the mode and `detect` checks; the installed-detector and OCR checks stay.

**Video family.** `VideoStage` gains `plates` in PV3 together with the switch mechanism (adding the literal alone would
make every stored document `stored_malformed`, because `stored_keys` lists every non-switched stage); `requires['plates']
= ('detect',)`; `built` keeps every stage; no preset lists it. It is effective only when the video's detector has at
least one class in `VEHICLE_CLASSES` and `classes` (when narrowed) keeps one; otherwise a write naming it is refused
`no_vehicle_class`, and a read does not add it (the Processing page serves the sentence "Plates need a detector that finds
cars, trucks, buses or motorcycles."). `plates` is **not** in `NEEDS_KEPT_STILLS`: the analysis keeps one still per
vehicle track for it, as it keeps a still per face (section 4.4), whatever `keep_stills` says. `still_branches` does not
change. Features (words in `src/domain/processing_words.py`):

- `video_plates` needs `('plates',)`: "Plates in newly analyzed videos are not read, so they cannot be found in plate search or
  followed."
- `video_following` needs `('detect',)`: "Vehicles in newly analyzed videos are not tracked, so following cannot be
  checked."
- The Plates row's served help says the sampling limit: a vehicle is read from the best of the stills sampled every
  `sample_every_s` seconds while it is tracked, so a vehicle seen for less than one interval may never be read.

Re-analysis: adding `plates` is additive (no loss); a video analysed without it gets plates through the existing
"Analyze again". The Processing page serves the count of analysed videos without plates [U: where plan 13's analysed
stage counts are served, `rg -n analysed_stages src/services/curation/processing_view_video.py`].

### 4.2 The privacy row and the display actions

**Table** (migration 0080, PV0): `ALTER TABLE plate_text_policies RENAME TO privacy_policies` with its constraints,
trigger and row policy renamed (follow `src/db/migrations/schema_0076/apply.py` and `changes.rename_table_block`);
`mode` renamed `plate_mode` (values `off`, `raw` unchanged; check renamed); new columns, each
`text NOT NULL DEFAULT 'show'` with `CHECK (... IN ('show','blur','hide'))`: `face_in_app`, `face_shares`,
`face_exports`, `plate_in_app`, `plate_shares`, `plate_exports`.

Defaults (owner, 12 Dec: everything on): a project with no row reads as plate mode `raw` and every action `show`, which
is exactly today's behaviour. Nothing changes for an existing share or export: their own `include_plate_text`
switches still decide whether text is served or written.

**Faces on/off** stays the library setting `faces_enabled` (one reader, `face_switch.faces_on`). The privacy route serves
it read-only beside the actions; the Privacy page's Faces switch sets it through the existing `PATCH {L}/settings`
(each row keeps its own revision; no transaction spans two rows). Turning faces off stops finding and showing faces; what
was found stays until the person runs Purge faces (`POST {L}/people/purge`, which needs faces off), and the Privacy page
says so and links the action. Turning plates off purges at once, as today (owner question 1 of plan 15b may change this to the faces rule).

**What each action means** (pure rules in `src/domain/privacy_display.py`, PV0). Order: `show` < `blur` < `hide`.

| Action | Pixels | Overlays and text on the photo or video |
|---|---|---|
| `show` | untouched | boxes and text drawn as today (shares and exports: text still only when their own `include_plate_text` is true) |
| `blur` | every box of the subject is blurred (display: a blur element over the served box; a file that leaves: blur burned in) | no box outline, no text, no names for that subject on that surface |
| `hide` | every box of the subject is covered by an opaque fill (same paths as `blur`) | as `blur` |
| feature off | `faces_enabled` false: nothing found or shown (purge is its own action); `plate_mode` `off`: no plate read in new photos and videos; the plate feature is off; stored readings purged (plan 15b question 1); copy text and the word search unchanged | none |

**Surfaces.** `in_app`: the person's own screens (grid tiles, viewer, video player, posters, the analyst's thumbnails,
the following screen). `shares`: what a share recipient's viewer shows (share list and detail, `thumbnail`, `preview`,
`full`, and the share video of section 4.12), always served as a burned copy when its action is not `show` (section
4.10). `exports`: files that leave the app: the library zip (`src/services/library/zip_writer.py`), the print export
(job kind `library_print_export`), and, through a share, the share `download` and the share zip; a file that leaves
through a share takes the stricter of `shares` and `exports`. **Workspace dataset exports** (`export_single_class*.py`)
are training data for the person's own classes and are never blurred, covered or stripped of boxes; they keep their own
`include_plate_text` key unchanged.

**Text gate.** `effective_action(values, subject, surface) -> Action` is the one function every reader calls; a second
pure function `text_served(action, switch: bool | None) -> bool` returns true only for `show` and, on a share or export,
only when that share's or request's `include_plate_text` is true. Plate text in the analyst, the plate filter, the plate
part of the typed search and the groups is the plate feature: it is governed by the plate mode, not by the display
action (an `in_app` `hide` covers plate pixels and drops the overlay text on photos, and the analyst still lists the
plates; to remove the text, turn the feature off). The general word search and copy text are governed by neither (plan
15b): a copy-text line on a plate box is served and searchable under every action; `blur` and `hide` cover pixels and
drop the plate reading overlay only.
`OP_PLATE_TEXT_MAX_MODE` keeps its meaning (feature off for every project). Fail closed: a row that does not parse, or an
action outside the list, raises; no reader guesses `show`.

**Display redaction, fail closed.** A surface whose action for a subject is not `show` serves a photo or video with
`redact` boxes only when the analysis that finds those boxes has run: faces' `face_detector` ledger row `done` (or faces
off); a photo's `plate_read` `done` or settled (`no_vehicle`, `no_plate`, `below_read_floor`) (or plates off); a
video's `video_object_reads` `done` (or plates off). Otherwise the tile or video carries `redact_pending: true` and the
frontend draws a placeholder instead of the picture (and does not start playback); the person still owns the bytes, but
a covered surface never draws them uncovered. On the `shares` surface the same rule decides whether a burned copy can be
made at all: while the analysis is not settled the share item is pending (section 4.10) and no copy is started.

**Video.** The backend serves a **redaction track** per video (section 4.9): for each subject whose action is not `show`,
time spans with a box and a style, built from the boxes stored per sampled frame (faces on their frames; vehicles from
the new per-track sample boxes, with the plate's place inside the vehicle box taken from the track's best still).
The player draws them while the video plays. Posters are drawn with the boxes of the poster frame. Storyboard sheets and a
Live photo's motion clip have no boxes per picture, so on a surface whose action for a subject is not `show` they are not
served (the scrubber shows no thumbnails; `motion_url` is `null` with the served reason). Shares play video from a
burned copy (sections 4.11, 4.12), never with a redaction track: the recipient's browser never receives the uncovered
bytes.

**Limits the docs state** (owner, 12 Dec): in the owner's own app the picture or video bytes are the stored ones and the
blur is drawn over them (the owner owns the bytes); everything a share sends and every file that leaves has the blur or
cover in its pixels, so a recipient who saves a share picture or video gets it covered. A face or plate that appears for
less than one sampling interval in a video may have no box and is not covered; the burn-in pads each box in time
(section 4.11) but cannot cover what was never sampled.

### 4.3 Video plates: storage

All in migration 0080 (PV0). Names are final; PV4a, PV4b and PV5 write and read them. The tables 0079 created are
unreleased and small, so a column added with a stored generated expression rewrites them cheaply; the migration sets
`SET LOCAL lock_timeout` as `schema_0079/apply.py` does.

**`video_still_boxes`** (existing):
- source check gains `region` (`STILL_BOX_SOURCES = ('object', 'pose', 'open_vocab', 'region')`; drop and re-add the
  check `NOT VALID` then `VALIDATE`, as 0076 did for its lists);
- `parent_still_box_key bigint NULL REFERENCES video_still_boxes(still_box_key) ON DELETE CASCADE`, with
  `CHECK ((source = 'region') = (parent_still_box_key IS NOT NULL))`; index `ix_video_still_boxes_parent
  (parent_still_box_key) WHERE parent_still_box_key IS NOT NULL`;
- folded reading columns, mirroring `box_state`: `text`, `text_fold`, `text_tier` (check `TEXT_TIERS`),
  `text_choice`, `text_disagreement boolean`, `text_reader`, `text_conf_char_min real`, with
  `CHECK (text IS NULL OR source = 'region')` and `CHECK ((text IS NULL) = (text_fold IS NULL))`;
- `text_key text GENERATED ALWAYS AS (txt.lookalike_key(text_fold)) STORED` and `text_del_keys text[] GENERATED ALWAYS
  AS (txt.deletion_keys(txt.lookalike_key(text_fold), 2)) STORED` (a generated column cannot read another one, so the
  key expression is repeated). `op_app` already has `EXECUTE` on `txt.deletion_keys(text, integer)`
  (`src/db/roles.py:282`); PV0 adds `txt.lookalike_key(text)` to the same grant list;
- indexes, each for a named query of section 4.5: `ix_video_still_boxes_text (project_id, text_fold) WHERE text_fold IS
  NOT NULL` (entries: Q1, Q2, Q4), `ix_video_still_boxes_key (project_id, text_key) WHERE text_key IS NOT NULL` (exact
  search: Q1, Q10), `ix_video_still_boxes_key_trgm USING gin (project_id, text_key gin_trgm_ops) WHERE text_key IS NOT
  NULL` (fragment), `ix_video_still_boxes_del_keys USING gin (project_id, text_del_keys) WHERE text_key IS NOT NULL`
  (near).

**`still_box_texts`** (new; the per-reader readings of a still box, general like `box_texts`):
`still_box_key bigint REFERENCES video_still_boxes ON DELETE CASCADE`, `reader text CHECK (reader IN ('ocr',
'line_reader'))`, PK `(still_box_key, reader)`; `project_id` (`project_column()`, forced row security as every project
table of 0079); `analyser_id` FK `analysers`; `text`, `text_raw`, `confidence real`, `conf_char_min real`, `tier`
(check), `read_at timestamptz NOT NULL DEFAULT now()` (retention). `fk_index` on `project_id`; index
`ix_still_box_texts_read (project_id, read_at)` (retention).

**`video_object_tracks`** (existing; where and when a tracked object was seen, for any class):
- `start_utc`, `end_utc timestamptz NULL`; `start_lat`, `start_lon`, `end_lat`, `end_lon`, `best_lat`, `best_lon double
  precision NULL` (pair checks as `photo_capture.position_pair`; `best_*` is the position at `best_t_s`);
  `path_m real NULL CHECK (path_m >= 0)` (the camera's distance travelled while the track lasted);
- `sample_boxes real[] NULL` with `CHECK (sample_boxes IS NULL OR cardinality(sample_boxes) % 5 = 0)`: flat
  `t_s, x1, y1, x2, y2` for every sampled still where the track had a box, in time order, at most
  `MAX_FRAMES_PER_VIDEO` samples (what the redaction track and the poster boxes read);
- `best_still_box_key bigint NULL REFERENCES video_still_boxes ON DELETE SET NULL` (the object's box on the kept still
  that is read for plates);
- indexes: `ix_video_object_tracks_seen (project_id, start_utc, photo_key, track_no) WHERE start_utc IS NOT NULL` (Q6),
  `ix_video_object_tracks_place USING gist (point(best_lon, best_lat)) WHERE best_lat IS NOT NULL` (Q5),
  `ix_video_object_tracks_best (best_still_box_key) WHERE best_still_box_key IS NOT NULL` (the `SET NULL`).

**Ledger.** Analyser kinds `video_track_places` (times and places of a video's tracks) and `video_object_reads` (plates
read on a video's tracks) added to `ANALYSER_KINDS` and its check (`src/db/models/analysis.py`). Index
`ix_analysis_ledger_video_done (project_id, updated_at, photo_key) WHERE kind IN ('video_track_places',
'video_object_reads') AND state = 'done'` (the sweep's work list, Q12).

**Vectors.** None added here. Look matching reads plan 14's `video_track` space through
`src/db/repos/video_track_vectors.py` (plan 14 section 4.8, cards TK11a and TK11b), which owns the target, the table per
space, the write, the erasure with the video and the re-analysis on an encoder switch. A track has a vector only when
its class group in the active tracker profile makes one (plan 14 4.8; plan 14's TK9 sets the defaults); a track without
one is matched by its plate only.

### 4.4 Video plates: processing

Two follow-up concerns, each with its own ledger kind, run by one project-wide job that walks the ledger like
`library_plates` does.

**Per-sample track boxes** (`analyse_window.py`, PV4a). `Carry` gains, per open track, the boxes of that track on each
sampled still (from `Still.objects` with their `track_no`, every class), appended as `t_s, x1, y1, x2, y2`; when the
engine ends the track, `TrackWrite` (`src/db/repos/video_frames.py:165`) carries them and the window's transaction writes
`video_object_tracks.sample_boxes`. Memory is bounded by the open tracks times `MAX_FRAMES_PER_VIDEO`. Plan 14's TK11a
also extends `TrackWrite` (the appearance vector), so PV4a starts after TK11a merges.

**The best still per vehicle track** (`analyse_window.py`, PV4b). While the choice runs `plates`, `Carry` keeps, for each
open track whose class is in `VEHICLE_CLASSES`, a `VehiclePick` (still time, key, box, native pixel height, score): the
sampled still where that track's box is tallest in native pixels (ties: higher score). The still is written and its frame
row's `still_key` set when it becomes the best, as a poster candidate is. `Carry.deletable` treats the keys of every
open vehicle pick as held. A pick a better still replaces is deleted after the commit unless something else holds it,
**and its frame row's `still_key` is set back to `NULL` in the same window transaction** (a new statement in
`src/db/repos/video_frames.py`, applied to every superseded pick: this also closes the poster candidates' latent gap of
section 1.2). When the engine ends the track, its pick is final: the window's transaction upserts the `object` row of
the track's box on that frame (`uq_video_still_boxes_frame_source`, the ordinal from the still's answer; with
`keep_stills` on the row already exists) and sets `video_object_tracks.best_still_box_key`. A resumed analysis starts a
new carry; at worst one extra still is kept per track.

**The follow-up job `library_video_objects`** (kind added to `src/config/job_kinds/library_video.py` beside
`library_video_open_vocab`, task `op.library_video.objects` in `src/tasks/library_video.py`, route in
`src/config/task_routes/library_video.py` on `TaskQueues.LIBRARY` as `library_plates`; service
`src/services/library/video/objects_job.py`). It is in the exclusive group `region_text_write` with project scope, shared
with `library_plates` and `plate_text_purge`, so no purge runs beside a writer of readings. It is a project pass, not a
per-video job: `objects_job.start_after_run(project_id, run_id)` is called when a video analysis ends (beside
`analyse_ports._follow_ups`); a start that finds the group busy is not an error, because when `library_plates` or
`library_video_objects` finishes it starts the other when that one has work waiting (`wants_run`), and each pass
re-checks its work list before it ends (`waiting`, as `plate_pass.waiting`). Turning plate mode from `off` back on
(PV1) starts both. The work list is the ledger (`photos_needing`, `src/db/repos/analysers.py:484`): analysed videos whose
`video_track_places` or (while the choice runs `plates`) `video_object_reads` row is not `done` for the current analyser.
No transaction is open across an engine call. Per video:

1. **Time and place of every track** (PV4a; pure rules in new `src/domain/track_place.py`): `start_utc =
   library_videos.start_utc + start_s`, `end_utc` likewise (NULL when the video has no clock); positions at `start_s`,
   `end_s` and `best_t_s` from the video's own track points (`t_media_s`), else the media track covering that UTC moment
   (`best_covering`), interpolated only inside one segment, NULL outside; `path_m` = haversine sum along the points
   between the two times. Positions are written as the location policy stored them (a `drop` library has no points, so
   no positions). Ledger row `video_track_places` `done`.
2. **Plates** (PV4b; when the choice runs `plates` and the plate switch is on): for each vehicle track with a
   `best_still_box_key`, the still's bytes are read from the store (`prompts_job`'s `read_still` pattern) and the plate
   detector runs through `RegionDetector.detect_batch_multi(still_bytes, boxes)` with the vehicle boxes whose best still
   it is, plus the whole still, under `LIBRARY_PLATE_PROFILE`, exactly as the photo pass searches a photo. The pure
   steps of the photo pass (`cut_out`, `keep_plates`, `clipped`, `holder_of`, `merge_finds`, `_in_photo` in
   `src/services/library/plate_pass.py`) move to `src/domain/plate_finds.py`, generic over the vehicle's key, and both
   passes call them (no copy). Kept plates become `region` rows with `parent_still_box_key`; those at least
   `PLATE_READ_MIN_PX` high are read with `read_item` on a `ReadableItem` whose `image_id` is the video's, whose
   `storage_key` is the still's `still_key` and whose `bbox` is the vehicle box (a kept still is cut as a photo, as
   `face_source` does), stored in `still_box_texts` (new repo `src/db/repos/still_box_texts.py`), and folded onto the
   row with the two-reader rule of photos (`src/domain/text_consensus.py`) under the library fold (unchanged; section
   4.6). Before the page's write, the transaction reads the privacy row `FOR SHARE` and writes no reading when the
   mode is `off`. Ledger row `video_object_reads` `done`, or settled with the photo pass's reasons (`no_vehicle`,
   `no_plate`, `below_read_floor`).

An engine that is down raises and the job retries; it never records "nothing found" it did not look for. Counts and
codes only in logs; no reading is logged.

### 4.4a Re-analysis and erasure keep the follow-ups honest

- **"Analyze again"** (`reset_for_analysis`, `src/db/repos/video_frames.py:522`, which runs `_DROP_TRACKS` and
  `_DROP_STILL_BOXES`): in the same transaction it forgets the video's `video_track_places` and `video_object_reads`
  ledger rows (`forget_ledger`, `analysers.py:374`). The new track columns, region rows and readings go with the rows;
  `following_alert_sightings` of the old tracks go by their foreign key; the next analysis starts the follow-up again and
  its ledger rows move the sweep's cursor (section 4.8).
- **A window that rewrites `object` rows** (`replace_still_boxes`, `src/db/repos/video_still_boxes.py:55`): the delete
  cascades to the `region` rows and their readings through `parent_still_box_key`; the function forgets the video's
  `video_object_reads` ledger row in the same transaction, so the follow-up reads that video again. The forget lives in
  the repository functions themselves, so no caller can skip it.
- **Alerts whose members vanish:** an alert left with no member is deleted (`delete_memberless_alerts` in
  `src/db/repos/following_alerts.py`, called at the start of every sweep and by the erasure runner after it deletes
  photos). An alert that still has members is recomputed by the next sweep from its remaining tracks (the merge rule of
  section 4.8 matches it by shared members, so a `dismissed` alert keeps its state). A dismissed alert whose every member
  was in a re-analysed or erased video goes with them; the re-analysis help sentence says so.
- Red tests for each path: a re-analysed video is read again (ledger forgotten, follow-up runs); a rewritten window
  forgets the ledger; an erased video leaves no memberless alert; a dismissed alert with members in another video stays
  dismissed.

### 4.5 The analyst: queries, routes and wire models

**A sighting** (no table): `photo` = a vehicle item of a visible library photo holding a live plate reading (today's
join `photo_state` -> `items` -> `box_state`, time and place from `photo_capture`); `video` = a vehicle track whose best
still holds a `region` row with a reading (`video_still_boxes r` -> parent box -> `video_object_tracks`, time and place
from the new columns, place = the `best_*` position). An identity (an entry) is a strict folded plate text
(`vehicle_id`, as today); look-alike keys narrow a search but never merge entries. Wire ids are built from public ids
only: `p.<crop_id>.<box_id>` and `v.<image_id>.<track_no>`.

**Queries** (all in the repository layer; every one has a plan test as `op_app` with `tests/db/_app_plan.py`, at the
size named, failing on a sequential scan of `box_state`, `items`, `video_still_boxes` or `video_object_tracks`):

| Id | Query | Index | Bound | Plan-test size |
|---|---|---|---|---|
| Q1 | Identity list: photo part grouped by `bx.text_fold` (today's `vehicles_sql`) `UNION ALL` video part grouped by `r.text_fold`, regrouped; sorts `count` (sightings), `last_seen`, `first_seen`, `confidence` (best tier rank, then `text_conf_char_min`), keyset on the aggregate, ties by fold; a search narrows by look-alike keys first | `ix_box_state_text`, `ix_box_state_text_key` (0081), `ix_video_still_boxes_text`, `ix_video_still_boxes_key` | page <= `MAX_PAGE`; budget: the first page in under 1 s as `op_app` at the size given (row W2a decides the shape, below) | 1M plate boxes, 50k folds |
| Q1n | Near search, `closest` sort: candidate keys from photo deletion keys (`txt.near_folds`) and video deletion keys (`ix_video_still_boxes_del_keys`, one probe per key as `near_folds` does), the entries holding them, ranked in Python by rapidfuzz distance between keys, then between strict folds, then fold; pages walk that ranked list (cursor = last `(key distance, fold distance, fold)`), stats for the page's folds by Q1 with `fold = ANY(:folds)` | as Q1 | candidates <= 200 (else 400 `plate_text_too_many`, as today) | as Q1 |
| Q2 | Sightings of one identity, newest or oldest first, keyset `(seen_utc, kind, ref)` | `ix_box_state_text`, `ix_video_still_boxes_text`, PKs of `items`, `photo_capture`, `video_object_tracks` | 20k rows read per identity; beyond, 400 `vehicle_too_many_sightings` with the sentence to narrow by time (query params `from`, `to`) | identity with 20k sightings |
| Q3 | Map of one identity: positioned sightings in time order, thinned server-side to <= 2,000 points, split where the gap exceeds 30 min | as Q2 | 2,000 points | as Q2 |
| Q4 | Seen together: other folds in the same photo, or in the same video with track times overlapping within `window_s` (default 60, max 600), for the identity's latest 500 sightings; grouped, ordered by count, keyset | `ix_items_photo_key` + `uq_box_state_item_box`; `ix_video_still_boxes_photo_frame` | 500 sightings, page bound | 1M plate boxes |
| Q5 | Seen nearby: for each of the identity's latest 200 positioned sightings (photo position, or a track's `best_*` position), a degree box of `radius_m` (default 100, max 2,000) on `ix_photo_capture_location` and `ix_video_object_tracks_place` (`<@ box(...)`), re-checked by haversine, other folds grouped by number of shared places, keyset | the two GiST indexes | 200 probes x 50 rows | 1M positions |
| Q6 | Following window: tracks of `VEHICLE_CLASSES` with `start_utc` in a window, their region readings, best boxes and track refs | `ix_video_object_tracks_seen`, `ix_video_still_boxes_parent` | 20k tracks per window (larger windows are split) | 200k tracks |
| Q6v | Vectors of a window's look candidates: one statement over plan 14's `video_track` table keyed `(photo_key, track_no) = ANY` (a batch reader PV6 adds to `src/db/repos/video_track_vectors.py`) | the table's primary key (plan 14) | 3,000 tracks | 3,000 |
| Q7 | Alerts list, newest first, optionally open only, keyset `(last_utc, alert_key)` | `ix_following_alerts_recent`, `ix_following_alerts_open` | page | 10k alerts |
| Q8 | Members of one alert | PK of `following_alert_sightings` | 2,000 | as Q7 |
| Q9 | Purge and retention of video readings and text alerts | `fk_index still_box_texts(project_id)`, `ix_still_box_texts_read`, `ix_video_still_boxes_text`, `ix_following_alerts_text` | chunks of `CHUNK` | 1M readings |
| Q10 | Plate filter of the library lists, videos included: `s.photo_key IN (... video_still_boxes r ... text_key = ANY(:keys))` beside today's photo branch, which now compares `txt.lookalike_key(text_fold)` | `ix_video_still_boxes_key`, `ix_box_state_text_key` | as today | 1M |
| Q11 | Redact boxes of a page of photos: faces by `photo_key = ANY`, plate boxes by `items.photo_key = ANY`; for video tiles the poster frame's faces (`video_frame_key`) and the tracks' `sample_boxes` at `poster_t_s` | `fk_index('faces', 'photo_key')`, `fk_index('faces', 'video_frame_key')`, `ix_items_photo_key`, PK of `video_object_tracks` | page | 1M faces |
| Q12 | The sweep's work list: ledger rows of kind `video_track_places` or `video_object_reads`, `done`, with `(updated_at, photo_key)` after the cursor | `ix_analysis_ledger_video_done` | 500 videos per sweep step | 100k videos |
| Q13 | A video's redaction track: its face boxes per frame and its vehicle tracks' `sample_boxes` with their best still's `region` boxes, in a time range | `fk_index('faces', 'video_frame_key')` + `uq_video_frames_time`, PK of `video_object_tracks`, `ix_video_still_boxes_parent` | 900 frames; 20,000 spans per answer (else page by `from_s`, `to_s`) | the longest video at 900 frames |
| Q14 | One burned copy by its key: `(project_id, photo_key, part, privacy_revision, styles, box_digest, recipe)`, read or inserted `ON CONFLICT DO NOTHING` then read (section 4.10) | `uq_outbound_copies_key` | 1 row | 1M copies |
| Q15 | Copies of an older privacy revision, keyset `(privacy_revision, copy_key)` (the sweep) | `ix_outbound_copies_revision` | chunks of `CHUNK` | 1M copies |
| Q16 | Copies not served for `OUTBOUND_KEEP_UNUSED_DAYS`, and failed copies older than a day, keyset `(used_at, copy_key)` (the sweep) | `ix_outbound_copies_used` | chunks of `CHUNK` | 1M copies |
| Q17 | The copy state of a page of share or zip items: `photo_key = ANY(:keys)` with the page's styles and current revision; boxes of the page by Q11 | `uq_outbound_copies_key` (leads with `project_id, photo_key`), Q11's indexes | page, or `ZIP_MAX_PHOTOS` in slices of 500 | 1M copies, page of 200 |
| Q18 | A video's ledger stamp: its `analysis_ledger` rows (`kind`, `analyser_id`, `state`, `updated_at`), digested in Python | PK `(photo_key, kind)` of `analysis_ledger` | one video's rows | 100k videos |
| Q19 | The share lists with videos (links, partners, shared albums): today's share list statements with the video exclusion removed and `media_kind`, `duration_s` read | today's share list indexes [U: `rg -n "media_kind" src/db/repos/share_reads.py src/services/sharing/links.py src/services/sharing/partners.py`] | page | today's plan-test sizes |

**Q1's shape is measured before PV5 starts** (row W2a, coordinator, DB tier, runs while PV0 codes): today's
`vehicles_sql` with the `count` sort on `tests/db/_plate_text_world.py` scaled to 1M plate boxes and 50k folds, first
page, as `op_app`. Within 1 s: PV5 writes the four aggregate sorts as above. Over 1 s: PV5 serves the unnarrowed list in
`fold` order only (keyset on `ix_box_state_text` and `ix_video_still_boxes_text`, which needs no aggregate), and offers
the aggregate sorts only on a narrowed list (a search, <= 200 entries, or a time range); the served sort list says which
sorts the list allows. Neither needs a migration, so PV0 does not wait for W2a; a per-identity summary table would be a
later card on the owner's yes.

**Routes** (library `{L}` = `/curation/projects/{project}/library`; workspace `{P}` = `/curation/projects/{project}`).
All refuse 400 `plate_text_off` while the plate switch is off, as today.

| Route | Change | Wire model (in `src/schemas/curation/library_vehicles.py` unless noted) |
|---|---|---|
| `GET {L}/vehicles` | sorts `count`, `last_seen`, `first_seen`, `confidence`, `closest` (only with `match=fuzzy`), as W2a allows; counts photos and videos | `Vehicle` gains `sighting_count`, `photo_count` (kept), `video_count`, `clearness` (served word), `has_places`, `cover_kind`; `Vehicles` gains `sorts` (the served list of sorts the list allows) |
| `GET {L}/vehicles/{vehicle_id}` | photos + videos | `Vehicle` |
| `GET {L}/vehicles/{vehicle_id}/sightings` | **replaces** `/vehicles/{vehicle_id}/photos` (deleted in the same change, with `VehiclePhoto`, `VehiclePhotos`) | `VehicleSighting {sighting_id, kind, image_id, thumbnail_url, box, seen_at, seen_utc, video_t_s, video_end_s, place: {lat, lon, name} or null, reading: PlateTextReading, open: {image_id, t}}`, `VehicleSightings {vehicle_id, sightings, next_cursor}`; query `order` (`newest`/`oldest`), `from`, `to`, `cursor`, `limit` |
| `GET {L}/vehicles/{vehicle_id}/map` | new | `VehicleMap {segments: [[{lat, lon, seen_utc, sighting_id}]], thinned: bool}`; empty with a served sentence while positions are not served (location policy `drop`) |
| `GET {L}/vehicles/{vehicle_id}/together` | new | `VehicleTogether {vehicles: [{vehicle_id, text, together_count, last_together}], next_cursor}`; query `window_s` |
| `GET {L}/vehicles/{vehicle_id}/nearby` | new | `VehicleNearby {vehicles: [{vehicle_id, text, shared_places, nearest_m}], next_cursor}`; query `radius_m` |
| `GET {L}/videos/{image_id}/plates` | new, in `src/routers/curation/library_video_analysis.py`: the plates read in one video, by track, for the video detail panel (seek to `start_s`) | `VideoPlates {tracks: [{track_no, class_name, start_s, end_s, reading, still_url, box}]}` in `src/schemas/curation/library_video_plates.py` |
| `GET {L}/videos/{image_id}/still` | new, same router: a kept still as a JPEG, query `t_ms` (the frame's time; the thumbnail of a video sighting) | bytes; 404 when the frame has no kept still |
| `GET {L}/videos/{image_id}/redaction` | new, in `src/routers/curation/library_video_playback.py` (PV2): the redaction track of section 4.9 for the in-app surface | `VideoRedaction` in `src/schemas/curation/privacy_display.py` |

`seen_at` is local time from the library's time zone (`src/domain/library_day.py`), as `first_seen` is today. Place
names are the photo's `PlaceRef` (`src/schemas/curation/library_organise.py:386`) as the places screen names it [U: the
reader, `rg -n "PlaceRef\(" src/services/library`]; a video sighting takes the nearest named place of its `best_*`
position the same way.

### 4.6 Look-alike characters: search keys, not entry merges

The owner's rule (12 Dec): look-alike characters improve search; two different real plates stay two entries.

- `src/config/library_plates.py` gains `PLATE_LOOKALIKES: Final = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'Z': '2',
  'S': '5', 'G': '6', 'B': '8'}` (letters to digits; idempotent: no value is a key). `src/domain/region_text.py` gains
  `lookalike_key(fold: str) -> str` (`fold.translate(...)` with that map).
- **Stored folds do not change.** `box_state.text_fold`, the video `text_fold`, the region profiles and the fold call
  sites stay as they are; `LIBRARY_PLATE_PROFILE` gets no `text_confusables`. The word search document
  (`src/db/repos/search_copy.py:81`, `concat_ws(' ', bs.text, bs.text_fold)`) therefore needs no rebuild.
- **SQL twin.** `txt.lookalike_key(fold text) RETURNS text LANGUAGE sql IMMUTABLE PARALLEL SAFE` =
  `translate($1, 'OQDIZSGB', '00012568')`, created by 0081 as `op_text_owner` beside `txt.deletion_keys`. Both sides
  apply the same eight one-letter replacements to a string the fold already produced, so the twin is equal to
  `lookalike_key` on every input (the migration test asserts it per row on the fixtures and on generated strings).
- **The search copy holds keys.** `_PUT_BOX_TEXT` (`src/db/repos/text_search.py:38`) aggregates
  `txt.lookalike_key(b.text_fold)` instead of `b.text_fold`, so `txt.item_box_text.folds` and `del_keys` are keys for
  every project (workspaces too: the same query mapping makes it consistent, and only recall grows). 0081 refreshes the
  existing copies in key ranges, as `op_text_owner` with `SET ROLE` in a chunked `DO` block with `COMMIT` per chunk,
  following `src/db/migrations/schema_0058/changes.py:100-135` (`backfill_sql`). Its downgrade rebuilds them from the
  unchanged `box_state.text_fold`, so the downgrade is exact.
- **Exact search uses an expression index.** 0081 adds `ix_box_state_text_key ON box_state (project_id,
  txt.lookalike_key(text_fold)) WHERE text_fold IS NOT NULL`, built `CONCURRENTLY` as `schema_0051/changes.py` builds
  its indexes. Every query that compares a searched text with stored folds compares keys instead:
  `src/db/queries/item_filter/boxes.py:32`, `src/db/queries/library_filter/plate_text.py`,
  `src/services/library/plate_text_filter.py` (`resolve`, `typed_folds`), `src/services/curation/region_text_search.py`
  (near), and the video side (`text_key`). Entry lookups by `vehicle_id` (`library_vehicle_reads.py:92`,
  `plate_text_groups.py:48`) keep the strict fold.
- **Ranking.** A strict match ranks before a look-alike match; `closest` ranks by key distance, then strict distance.
- **Following** treats readings with equal keys, or keys within `following_text_max_edits`, as one plate, unless both
  readings are `confident` and their strict folds differ (cannot-link), so `ABD123` and `AB0123` read clearly stay two
  vehicles (section 4.8).

### 4.7 Privacy closure: purge, retention, erasure, search, shares, exports

- **Purge** (`plate_text_purge`, PV1): a new sink for video plates: `still_box_texts` rows go, the `region` rows' text
  columns are set to `NULL` (the boxes stay, as photo boxes do; the generated keys follow), `following_alerts` with
  `identity_kind = 'text'` go, and `following_known` rows go. Counts per sink as today. Sink S5 (copy-text lines on a box) was removed by PV0b; the purge never
  deletes a copy-text line.
- **Retention** (`plate_text_retention`, PV1): video readings older than `raw_retention_days` by `read_at` go with the
  photo readings (Q9), and so do text alerts whose `updated_at` is older. The due check gains the video readings:
  `retention_due` is due when `has_run_before` or a new `video_reads_before(session, project, days)` (one probe of
  `ix_still_box_texts_read`) says so. `following_known` is the person's own list and is not aged out.
- **Erasure** subject `plate_text` (PV1): `catalogue.PLATE_TEXT_TABLES` gains `still_box_texts` and `following_known`
  (every row of the project goes); `erase_plate_text` gains two steps after the table entries, each chunked and counted:
  delete the project's `video_still_boxes` rows with `source = 'region'` (their readings go by cascade) and delete
  `following_alerts` with `identity_kind = 'text'`. Erasure of a photo or video (the photo subjects) removes tracks,
  region rows, readings and members by cascade, then calls `delete_memberless_alerts`. The new tables are registered in
  `src/services/erasure/catalogue.py` (`CATALOGUE`, `tests/storage/test_erasure_catalogue.py`) by PV0.
- **Search** (PV5): the library plate filter and the typed search include videos (Q10); the word search reads every text with no plate
  argument (plan 15b, revision `0086_copy_text_searchable`).
- **Shares and exports** (PV7, PV8, PV11 to PV13): display and files follow sections 4.2 and 4.10 to 4.12;
  `include_plate_text` gates text as today.
- **Burned copies** (PV0, PV8, PV11): `outbound_copies` rows go with their photo or video (`ON DELETE CASCADE`) and are
  registered in `CATALOGUE` as photo-subject rows; their files go through a new erasure entry `outbound:<image id>`
  (the prefix `derived/exports/outbound/<image id>/`), written by the photo chunk beside `derived:`; a project delete
  removes them with every derived file. A change of the privacy row or of the boxes makes a new key, so an old copy is
  never served again, and the sweep deletes it (Q15, Q16). A copy holds no plate text, no names, no EXIF and no video
  metadata or GPS track; purging faces or plate text therefore leaves only copies that cover more than is now stored,
  which the sweep ages out.

### 4.8 "Is a vehicle following me": the rule, its storage and its sweep

**Not in 0.8.0 (owner, 13 Dec 2026): this section is the plan for a later release.**

**Tables** (migration 0080, PV0). No plate text is stored in an alert; the text shown is read from the members'
readings when the alert is served, so purge, retention and erasure of readings take it away.

- `following_alerts`: `alert_key bigint identity PK`; `alert_id uuid NOT NULL UNIQUE` (server default `UUIDV7`,
  `src/db/types.py:12`; the wire id); `project_id`; `identity_kind text CHECK IN ('text','look')`;
  `cover_still_box_key bigint NULL REFERENCES video_still_boxes ON DELETE SET NULL`; `first_utc`, `last_utc timestamptz
  NOT NULL`; `span_s real`, `path_m real`, `n_sightings int`, `n_episodes int`, `n_places int`, `n_turns int`;
  `rule_digest text NOT NULL`; `state text NOT NULL DEFAULT 'open' CHECK IN ('open','dismissed')`; `reviewed_at`,
  `reviewed_by_user_key` (`user_key_column()`); `detected_at`, `updated_at`. Indexes `ix_following_alerts_recent
  (project_id, last_utc DESC, alert_key DESC)`, `ix_following_alerts_open (project_id, last_utc DESC, alert_key DESC)
  WHERE state = 'open'` (Q7), `ix_following_alerts_text (project_id, updated_at) WHERE identity_kind = 'text'` (Q9);
  `fk_index` on `cover_still_box_key` partial.
- `following_alert_sightings`: `alert_key` FK `ON DELETE CASCADE`, `photo_key bigint`, `track_no int`, `project_id`,
  PK `(alert_key, photo_key, track_no)`, FK `(photo_key, track_no) REFERENCES video_object_tracks ON DELETE CASCADE`,
  `UNIQUE (project_id, photo_key, track_no)` (a track belongs to one alert; also the cascade's index).
- `following_known`: `project_id`, `text_fold`, PK `(project_id, text_fold)`, `added_at`, `added_by_user_key`. A known
  vehicle (the family's own car) never alerts; matched by look-alike key.

All three with forced row security under the project, as every project table. `src/db/repos/following_alerts.py` is
created by PV0 with `delete_memberless_alerts(session, project)` (one statement, plan test) so PV1 and PV6 share it.

**The rule** (pure, `src/domain/following.py`, PV6). Input: the window's sightings (track ref, folded text and tier or
none, look-alike key, has-vector, `start_utc`, `end_utc`, start and end positions), the camera's drives in the window
(below), the look edges the service computed (below), and `FollowingRule` from the settings:

| Setting (library settings key) | Default | Meaning |
|---|---|---|
| `following_enabled` | `true` | run the sweep for this library |
| `following_min_minutes` | 10 | span from the first sighting's start to the last one's end |
| `following_min_km` | 5 | distance the camera drove in that span |
| `following_min_episodes` | 3 | separate sightings; sightings closer than the gap below are one episode (a track split by an occlusion, or the front and rear camera at the same moment) |
| `following_episode_gap_s` | 120 | |
| `following_min_places` | 3 | episodes whose start positions are at least `following_place_separation_m` apart |
| `following_place_separation_m` | 500 | |
| `following_min_turns` | 2 | turns of the camera's own path (heading change >= 60 degrees within 30 s) between the first and last episode with the vehicle seen after each; `0` disables the turn test |
| `following_look_similarity` | 0.90 | cosine similarity for a look match (to calibrate, owed row W3) |
| `following_text_max_edits` | 1 | two readings of 5+ characters whose look-alike keys are within this many edits are one plate (a misread) |
| `following_window_minutes` | 120 | the longest span one alert covers |

Alerts come from GPS video only (photos later). Steps: (1) group sightings with `DisjointSet`: an edge for equal keys or
keys within `following_text_max_edits` (rapidfuzz); an edge for a look similarity at or above the setting when at least
one side has no `confident` reading; a merge is refused when both roots hold a `confident` reading and their strict
folds differ (a dictionary of confident folds per root), so two same-model white cars with different plates never
merge; (2) split each group into episodes by the gap; (3) measure span, the drive's path distance over the span, places
and turns; (4) flag when span, distance and places pass and either episodes or turns pass; (5) skip groups whose key
matches a known vehicle. The served `why` is a list of sentences built in `src/domain/following_words.py`, for example
"Seen 4 times over 23 minutes while you drove 14 km, after 3 turns." A look-only alert says "Matched by how the car
looks, not by its plate." Settings are validated with bounds in `src/services/library/settings.py` (`_checked`).

**The camera's drives** (S10). A window's camera path comes from the media tracks of its videos. Videos whose recording
times overlap and whose positions at a shared moment are within 200 m are one drive (the front and rear clip of one car);
a drive's path is their points merged in time order and thinned to one point per second (the median of the points in that
second), so `path_m` counts each second once. The rule runs per drive; a sighting belongs to the drive of its video.

**Look edges at scale.** Candidates are the window's tracks of `VEHICLE_CLASSES` that have a `video_track` vector,
newest first, capped at 3,000 (beyond: the oldest are left out and counted as `look_candidates_capped` in the job's
counts). Their vectors are read in one statement (Q6v); the service computes the similarity matrix with one NumPy matrix
product (3,000 x 3,000) and keeps the pairs at or above the setting whose tracks are in different episodes and where at
least one side has no confident reading. No per-track query, no ANN probe per row.

**The sweep** (PV6): a beat tick every 10 minutes (`src/services/periodic/following_tick.py`, scheduled in
`src/tasks/beat_schedule.py`, task in `src/tasks/periodic.py`, route in `src/config/task_routes/periodic.py`) starts the
job `library_following_sweep` (kind in new `src/config/job_kinds/library_following.py`, exclusive group
`library_following` per project) for each library with `following_enabled` and work after its cursor. **The work list is
the ledger, not event time** (Q12): videos whose `video_track_places` or `video_object_reads` row became `done` after the
cursor `(updated_at, photo_key)`, kept as the machine key `following_swept_to` in the library settings (never patched or
served, like `home_model_cut`). So a dashcam week imported today but recorded last month is swept, and so are plates read
later. For each such video, the window is [its tracks' earliest `start_utc` minus `following_window_minutes`, their
latest `end_utc` plus it]; overlapping windows merge; each is read by Q6 (split above 20k tracks). The job first calls
`delete_memberless_alerts`, then runs the rule per window and writes alerts and members in one transaction per window,
then advances the cursor.

**Merge, so alerts are stable** (S9). A flagged group matches an existing alert when they share at least one member
track (`UNIQUE (project_id, photo_key, track_no)` finds it in one statement). One match: the alert is widened in place
(members are the union, counts and times recomputed, `state` and review fields kept: a person's decision is never
overwritten by a machine result). Several matches: they are merged into the oldest, which is `dismissed` if any of them
was. No match: a new alert. A matched alert whose group no longer passes the rule is deleted when `open` and kept when
`dismissed`. Red tests: two sweeps over the same drive give one alert; late footage that extends a group earlier in time
widens the same alert; a dismissed alert stays dismissed when it grows.

**Routes** (`src/routers/curation/library_following.py`, wire in `src/schemas/curation/library_following.py`):
`GET {L}/following` (keyset, `state=open|all`), `GET {L}/following/{alert_id}` (alert + members as `VehicleSighting` +
the drive's path for the map), `PUT {L}/following/{alert_id}/review` (`{state: open|dismissed}`, `expected` updated_at
for optimistic concurrency), `GET {L}/following/known`, `PUT {L}/following/known/{vehicle_id}`,
`DELETE {L}/following/known/{vehicle_id}`. `FollowingAlert {alert_id, identity, vehicle_id or null, text or null,
cover_url, first_seen, last_seen, span_s, path_km, sightings, episodes, places, turns, state, why}`; `text` and
`vehicle_id` come from the members' readings at read time and are `null` for a look alert or while plates are off.

### 4.9 Redaction serving

**Photos in the app** (PV2): `src/services/privacy/redact_boxes.py` collects the boxes of a page of photos by Q11 (face
boxes; plate boxes of live, non-rejected plate rows; for a video tile, its poster frame's face boxes and its tracks'
sample boxes at `poster_t_s` with the plate's place inside them) and the action per subject for the surface.
`PhotoTile` (`src/schemas/curation/library_organise.py:333`) gains `redact: list[RedactBox]` and `redact_pending: bool`,
filled by `keyed_tiles_for` (`src/services/library/tiles.py:122`) in one batched read per page, only while an in-app
action is not `show`; `motion_url` is `null` on that surface. `PhotoDetail` (built in
`src/services/library/photo_detail.py`) gains the same two fields; for a subject not on `show`, its overlay data is not
served: `faces` and `people` are empty with `faces_hidden: true` (faces), and `plate_text` carries no readings with
`hidden: true` (plates), and `GET {L}/photos/{image_id}/plate_text` (`src/services/library/plate_readings.py`) answers
the same. `RedactBox {kind: 'face'|'plate', style: 'blur'|'cover', box: [x1, y1, x2, y2]}` normalised, grown by 10% each
side; models in `src/schemas/curation/privacy_display.py` (PV0 creates `RedactBox`, `VideoRedaction`).

**Video playback in the app** (PV2): `GET {L}/videos/{image_id}/redaction` (Q13) serves `VideoRedaction {interval_s,
spans: [{kind, style, t0_s, t1_s, box}], pending: bool, next_from_s}` for the subjects whose `in_app` action is not
`show`. Spans are made server-side so the player only switches elements on and off:

- a face: each sampled frame's face box (faces on that frame) spans `[t_i, t_{i+1})` where `t_{i+1}` is the next sample;
  the served box is the bounding union of the face's box at `t_i` and at `t_{i+1}` (matched by `video_face_tracks` when
  known, else the box at `t_i` alone grown by 25%), so a face moving linearly between samples stays inside it;
- a plate: for each vehicle track, its `sample_boxes`; when the track's best still has a `region` plate box, the plate's
  place inside the vehicle box is mapped onto each sample's vehicle box (grown by 50%) and spans are built as for faces;
  a track whose best still was too small to look for a plate (under `PLATE_VEHICLE_MIN_PX`) is covered by its whole
  vehicle box; a track searched at full size with no plate found is not covered;
- `pending: true` while the rule of section 4.2 says the boxes are not all there; the player then shows the poster and
  the served sentence and does not start.

**Shares and files that leave the app** (PV8 pictures, PV11 video, PV12 zips, PV13 share video): burned copies,
section 4.10. Workspace dataset exports are not touched.

**Shares on display** (PV7 the text, PV13 the lists): a share's pictures are burned copies, so the share viewer draws no
boxes and the share wire models carry no `redact` list. `shared_plate_text` (`src/services/sharing/views.py`) serves text
only when `text_served(effective_action(..., 'shares'), scope.include_plate_text)`; `motion_url` is `null` on a share
whose action is not `show`; the share list and detail carry `picture_pending` per item (Q17) so the viewer draws a
placeholder without asking for a picture that is not ready. **The analyst and following** (PV7): `VehicleSighting`,
`Vehicle` (cover) and `FollowingAlert` (cover) gain `redact` and `redact_pending` for the `in_app` surface.

### 4.10 Burned copies for everything that leaves the account [P]

The owner's rule (12 Dec): anything sent to a person outside the owner's account is a server-made copy with the blur or
cover baked in; the owner's own viewing keeps display-time blur. This section is the one mechanism for photos (PV8) and
videos (PV11); zips (PV12) and share video (PV13) use it.

**Styles of a send.** `styles(values, sends) -> Styles` (pure, `src/domain/redaction.py`, PV8) gives one style per
subject, `show`, `blur` or `hide`, for what is being sent: a share picture or share video playback takes the `shares`
action; a share download or share zip takes the stricter of `shares` and `exports`; a library zip or print export takes
`exports`. Its canonical text is `face=<style>;plate=<style>` (nine values). **A redaction applies** when a style is not
`show` and the item holds at least one box of that subject (Q11 for pictures, Q13 for a video); a settled item with no
such box is sent as today (pictures) or by the rules of section 4.12 (video), with no copy. An item whose analysis is
not settled under the rule of section 4.2 is pending with reason `waiting_for_analysis` and no copy is started.

**Table** (migration 0080, PV0). `outbound_copies`: `copy_key bigint` identity PK; `copy_id uuid NOT NULL UNIQUE`
(server default `UUIDV7`, the wire id of a share video file); `project_id` (`project_column()`, forced row security);
`photo_key bigint NOT NULL REFERENCES photos ON DELETE CASCADE`; `part text NOT NULL CHECK (part IN ('pictures',
'video'))` (a video has both: its burned poster pictures and its burned file); `privacy_revision integer NOT NULL`;
`styles text NOT NULL` (check: the nine canonical values); `box_digest text NOT NULL CHECK (box_digest ~
'^[0-9a-f]{64}$')`; `recipe smallint NOT NULL` (`REDACTION_VERSION` for pictures, `BURN_RECIPE` for video: raised with
any change of what a copy holds); `ledger_stamp text NULL` with `CHECK ((part = 'video') = (ledger_stamp IS NOT NULL))`;
`state text NOT NULL DEFAULT 'pending' CHECK IN ('pending','ready','failed')`; `reason text NULL` with `CHECK ((state =
'failed') = (reason IS NOT NULL))`; `method text NULL CHECK IN ('picture','copy','segments','full')`; `fallback text
NULL` (section 4.11's closed list, only with `method = 'full'`); `bytes bigint NULL`; `job_id uuid NULL`; `made_at
timestamptz NULL`; `used_at timestamptz NOT NULL DEFAULT now()`; `created_at`. Indexes: `uq_outbound_copies_key UNIQUE
(project_id, photo_key, part, privacy_revision, styles, box_digest, recipe)` (Q14, Q17), `ix_outbound_copies_revision
(project_id, privacy_revision, copy_key)` (Q15), `ix_outbound_copies_used (project_id, used_at, copy_key)` (Q16),
`fk_index('outbound_copies', 'photo_key')` (the cascade).

**Cache key** (owner: keyed by the item, the privacy-setting revision and the box revision). The key is `(photo_key,
part, privacy_revision, styles, box_digest, recipe)`. `privacy_revision` is `privacy_policies.revision` when the copy was
asked for; `styles` follows from it. The **box revision** is `box_digest` = SHA-256 of the canonical JSON of the
photo's content identity (`photos.content_sha256`, else the file facts the refresh rule compares [U: `rg -n
"content_sha256|def " src/domain/photo_refresh.py`]; so a file edited in place makes a new key), the styles, the recipe
and the boxes the styles cover: for pictures the `redact` boxes of Q11 (kind, box rounded to 1e-4), sorted; for a video
the per-sample track boxes of Q13 that section 4.11 burns, in time order. A video copy also records its `ledger_stamp`:
the digest of the video's `analysis_ledger` rows (Q18). The files live at `store/projects/<key>/derived/exports/
outbound/<image id>/<copy id>/` (`store_kind_key(..., 'exports', 'outbound', ...)`, a writable kind already sent by the
Rust front; helper `src/domain/outbound_keys.py`, PV8): `thumb_256.jpg`, `thumb_512.jpg`, `preview_1600.jpg`,
`full.jpg` for `pictures`, `video.mp4` for `video`.

**Invalidation.** A change of the privacy row moves `revision`, and a change of a box or of the content moves the
digest; either way the next request computes a new key, so an old copy is never served again. Nothing is rewritten in
place. Serving a picture recomputes the digest from that one photo's boxes (Q11 for one photo; exact). Serving a video
computes the digest once per playback open (Q13, at most 900 frames) and names the copy's `copy_id` in the file URL;
each byte-range request then checks only that the row is `ready`, that its `privacy_revision` is the current one and
that its `ledger_stamp` equals the video's current stamp (Q18, one PK range read). That check is sound because every
writer that can **add** a box to a video is a ledger-tracked pass (the analysis, the face pass, `library_video_objects`;
re-analysis forgets the ledger rows, section 4.4a); a box that is only removed (a purge, a person erased) leaves a copy
that covers more than is stored, never less. A guard test lists the writers of `faces.video_frame_key`,
`video_object_tracks.sample_boxes` and `region` rows and fails on a writer outside those passes.

**Serving, fail closed** (`src/services/privacy/outbound.py`, PV8, the one function every send calls:
`copy_for(session, project, item, sends) -> Copy`), in this order: (1) every style is `show`: the caller sends as
today; (2) the analysis is not settled (section 4.2): `pending(waiting_for_analysis)`, checked **before** the boxes,
because an unsettled item may simply have no boxes yet; (3) no box of a styled subject: the caller sends as today;
(4) Q14: `ready` -> the copy (and `used_at` moved, at most once an hour per row,
by an `UPDATE ... WHERE used_at < now() - interval '1 hour'`); missing -> the row is inserted `pending` and the job
started with idempotency key `outbound:<copy id>` (`privacy_redact` for pictures, `privacy_video_burn` for video);
`pending` -> pending; `failed` -> `failed(<reason>)`, and started again when the row failed more than an hour ago. A
share picture route answers **409 `redaction_pending`** (or `redaction_failed`) with a served sentence and `Retry-After`;
a share list item says `picture_pending: true`. No path sends the original or an unburned rendition while a redaction
applies: the share `keep` download (`_pictures.send_download`, which today sends the original for `keep` with location
policy `store`) sends the burned `full.jpg` named `photo-<n>.jpg` instead. Every share picture route goes through
`_pictures.send_picture` or `send_download` [E] (`src/routers/curation/sharing/link.py`, `recipient.py`, and the phone
app's shared-album routes `GET /curation/projects/{project}/library/phone/shared/{share_id}/photos/{image_id}/thumbnail`,
`.../preview`, `.../download` in `src/routers/curation/phone.py`), so the check sits in those two functions and a test
calls every share picture route of the contract with a redacted photo and expects no original byte.

**The picture job** (`privacy_redact`, PV8; kind in new `src/config/job_kinds/privacy_redact.py`, task in new
`src/tasks/privacy_redact.py`, route on `TaskQueues.LIBRARY`, `writes_store=True` as `library_zip`): params are up to 200 copy keys (one share page asks
once, idempotency key = digest of the page's copy keys; a single picture request asks for one). Per copy it re-reads the
boxes, recomputes the digest and ends the row `superseded` (deleted) when it no longer matches; else it reads the whole
frame the engine makes for a share `full` (`whole_frame_store_key(photo, min(long side, 8192))`, never the original, so
RAW and HEIC are handled), blurs each `blur` rectangle (Pillow `GaussianBlur`, radius `max(8, 0.15 * min(w, h))` of the
rectangle), fills each `hide` rectangle opaque, saves `full.jpg`, then the 1600, 512 and 256 renditions from the burned
frame (`Image.thumbnail`, the qualities of `RENDITIONS`), all **without EXIF**, writes them, and sets the row `ready`
with `method = 'picture'`. A video's `pictures` part is the same job on the poster frame with the poster boxes of Q11.

**The sweep** (`outbound_sweep`, PV8; LIBRARY queue, project scope, `maintenance`, `auto_resume`): deletes, files
before rows, the copies of an older privacy revision (Q15) and the copies not served for `OUTBOUND_KEEP_UNUSED_DAYS`
(30) or failed for more than a day (Q16). Started by a daily beat tick and by a privacy change that moves an action.

### 4.11 Segment-only video burn-in [P]

The owner's words: "I hope we do not have to re-transcode the whole video if it's just a segment that we can slice,
blur and re-slice quickly." Design: only the GOPs that hold a redacted box are decoded on NVDEC, blurred and re-encoded
on NVENC with the source's codec parameters; every other GOP is stream-copied; the parts are joined into one file.
Where the source makes that impossible, one full NVENC re-encode with the same boxes, recorded with a reason. Code:
pure rules in new `src/domain/video_burn.py` (the plan, the conditions, the per-frame boxes) and
`src/domain/h264_nal.py` (the length-prefixed NAL walker); I/O in new `src/services/privacy/video_burn/`
(`probe.py`, `run.py`, `job.py`); NVENC arguments in `gpu_media.burn_args`; input builders in
`src/services/library/video/ffmpeg.py`. All PV11.

**Boxes per frame** (`video_burn.frame_boxes`). Input: the per-sample boxes PV2 collects for the redaction track
(`src/domain/redaction_track.py:track_samples`: faces per sampled frame matched by `video_face_tracks`, each vehicle
track's `sample_boxes` with the plate's place inside it, the whole vehicle box for a track too small to search; PV2
builds its display spans from the same samples), the styles, the sampling interval `interval_s` and the frame times
from the probe. For each track and each frame time `t`: between two samples `t_i <= t < t_{i+1}` of the same track no
more than `2 * interval_s` apart, the box is the linear interpolation of the two sample boxes; it is then padded in time
(the union of the interpolated boxes over `[t - BURN_PAD_S, t + BURN_PAD_S]`, `BURN_PAD_S = 0.5`) and grown (faces 25%,
plates 50% each side, as section 4.9). Before a track's first sample and after its last, its end box is held for
`interval_s` and grown by a further 50% (`BURN_EDGE_GROW`), because the object may have been in view for up to one
interval unsampled. Output: per frame index, the pixel rectangles to blur or cover (clipped to the frame). A frame is
**dirty** when it has a rectangle.

**Probe** (`probe.py`): `ffprobe` through the hardened runner (`FFPROBE` beside `FFMPEG` in `ffmpeg.py`, the same input
rules as `input_args`: `-protocol_whitelist file -f mov`): the video stream's codec, profile, level, `pix_fmt`,
`field_order`, width, height, `time_base`, `r_frame_rate`, `avg_frame_rate`, `has_b_frames`, rotation side data and the
extradata hash; every video packet's `pts`, `dts`, `duration`, `flags`, `pos`, `size`. The edit lists come from the
tracks reader that writes `library_videos.start_offset_s` (migration 0061) [U: the reader, `rg -n "start_offset_s|tracks@"
src/services src/clients`]. For each keyframe packet the sample is read at `pos`, `size` and walked by `h264_nal` (the
length size from the avcC) to find an IDR (NAL type 5).

**The plan** (`video_burn.decide(facts, packets, edits, frames) -> SegmentPlan | FullPlan`). A GOP is the packets from
one IDR to the next in decode order; a GOP is dirty when one of its frames is dirty; adjacent dirty GOPs merge into a
run. The segment plan is chosen only when **every** condition holds; otherwise `FullPlan(fallback)` with the first
failing reason of this closed list (`BurnFallback`, also the `outbound_copies.fallback` check):

| Reason | Condition that fails | Why matching is impossible |
|---|---|---|
| `codec_not_h264` | the source is H.264 (`avc1`, `avc3`) | HEVC, AV1, VP9 and ProRes cannot be matched: the product encodes H.264 only (`TRANSCODE_TARGET_FAMILY`, `src/domain/video_codec.py`; the A6000 has no AV1 NVENC), and a re-encoded H.264 GOP cannot join an HEVC stream |
| `profile_unsupported` | 8-bit 4:2:0, profile Constrained Baseline, Main or High, and NVDEC decodes it (`gpu_media.hardware_decodable`) | NVENC cannot produce High 10, 4:2:2 or 4:4:4 H.264 |
| `interlaced` | `field_order` is progressive | field and MBAFF coding cannot be matched by NVENC's progressive output |
| `variable_frame_rate` | every packet `duration` equals the first within one tick | the concat demuxer offsets each part by its duration; a part whose frames are not evenly spaced moves every later timestamp |
| `rotated` | no rotation side data | the boxes are in display orientation and a stream-copied GOP keeps the coded orientation; mixing the two in one file is not attempted |
| `edit_list` | no edit list, or a single entry that only offsets the composition delay of B-frames | other edits (empty edits, several entries) shift presentation in ways a joined file does not keep |
| `parameter_change` | one sample description and one frame size throughout | the parts must share codec, frame size and time base (concat demuxer) |
| `open_gop` | each cut keyframe is an IDR (NAL type 5) and no packet after it in decode order has a smaller `pts` (no leading picture) | a non-IDR keyframe or an open GOP references pictures before the cut, which the re-encoded part replaced; B-frame reordering across a cut is exactly this case |
| `dirty_majority` | dirty frames are at most 60% of the frames (`BURN_SEGMENT_MAX_DIRTY`) | not impossible, but a full re-encode is then about as fast and has fewer joins |
| `join_check_failed` | the post-check below passes | the joined file did not keep the source's timestamps or packets |

**Segment path** (`run.py`). (1) **Split** by stream copy at the run boundaries with the segment muxer: input through
`input_args` (the mov demuxer only), `-map 0:v:0 -c copy -bsf:v h264_mp4toannexb -f segment -segment_times <each
boundary keyframe's time minus half a frame> -segment_format mp4 -reset_timestamps 1`, written with the `avc3` tag so
the source's SPS and PPS are in band at the first IDR of every part. (2) **Burn** each dirty run: `-hwaccel cuda` from
`gpu_media.plan_decode(facts, nvdec, frames='system')`, `-ss <run start>` before the input (a keyframe, so the seek is
exact), `-frames:v <frames in the run>`, the filter graph from `frame_boxes` (crop, `gblur` with `sigma = max(8, 0.15 *
min(w, h))` and overlay back for `blur`; `drawbox t=fill` for `hide`; positions per frame by `overlay` expressions with
`eval=frame` or a `sendcmd` schedule, the lane's choice; a unit test evaluates the schedule in Python at every frame
time and proves it covers `frame_boxes`), encoded with `gpu_media.burn_args(source)`: `h264_nvenc`, `-profile:v` and
`-level` of the source, `-coder` of the source's entropy mode (`cavlc` for Baseline), `-pix_fmt yuv420p`, one IDR at the
start (`-forced-idr 1`, `-g` = the run's frame count, `-no-scenecut 1`), `-bf 0` when the source has no B-frames, else
the source's B-frame count with `-b_ref_mode disabled`, `-rc vbr -cq 19` with the transcode rate bound, `-fps_mode
passthrough` and the source's timescale (`-video_track_timescale`), written as an `avc3` part with its own SPS and PPS
in band. (3) **Join**: the concat demuxer over a list file the job writes, naming only the job's part files
(`ffmpeg.concat_input_args(list_path)`: `-f concat -safe 1 -protocol_whitelist file`; it refuses a list that names
anything outside the job's scratch folder, so no library file is ever read by the concat demuxer, which
`src/services/library/video/ffmpeg.py` forbids today for that reason), `-c copy`, a second input of the source through
`input_args` for audio (`-map 0:v:0 -map 1:a:0?`; audio is copied when its codec is in `BROWSER_AUDIO`, else encoded to
AAC once for the whole track, never per part), `-map_metadata -1 -map_chapters -1` and no data streams (no GPS track,
no metadata leaves), `-tag:v avc3 -movflags +faststart`. (4) **Post-check** (pure, `video_burn.check_join`, over the
probes of the source and the output) before anything is committed: the same frame count and every video `pts` equal to
the source's (after one constant shift); `dts` strictly increasing; every packet of a copied GOP holds the source
packet's VCL and SEI NAL units unchanged (by hash) and, on its IDR, only parameter sets equal to the source's avcC
sets; audio packets equal the source's when copied; both stream durations equal the source's within one frame and one
audio frame. A failure throws the parts away and runs the full path with `join_check_failed`.

**Full path.** One NVDEC decode, the same filter graph over every frame, one NVENC encode (`gpu_media.burn_args` with
the transcode rate bound), the source's resolution up to H.264 NVENC's 4096 limit (scaled down to fit above it), HDR
tone-mapped to SDR as every transcode (`transcode.video_filter`), audio and metadata as in the join. **No boxes** (a
share copy of section 4.12 with nothing to cover): a matchable source is a pure stream copy into a metadata-free MP4
(`method = 'copy'`); any other is the full path with its reason.

**The job** (`privacy_video_burn`, kind in PV8's `src/config/job_kinds/privacy_redact.py`, task in
`src/tasks/privacy_redact.py`, route `TaskQueues.MEDIA_TRANSCODE`: the `media-transcode-worker`, which owns NVDEC and
NVENC on `MEDIA_GPU_ID`). Project scope, `soft_limit_s` 2 h and `hard_limit_s` 2 h 5 min as `library_video_transcode`,
`max_queue_wait_s` 2 h 10 min, `exclusive_group='privacy_video_burn'`, `exclusive_scope='image_id'`,
`gpu_affinity='none'`, `writes_store=True`, `auto_resume=True`; NVENC only (`gpu_media.NVENC_ONLY`: a worker without
NVENC is not offered the job; a run that cannot open the encoder ends the row `failed(encoder_unavailable)`). Idempotency
key `outbound:<copy id>`. Steps: read the row and the boxes (Q13), recompute the digest and the ledger stamp (Q18), and
end `superseded` (row deleted) when either differs from the row; probe; plan; run; check; commit `video.mp4` whole
(`reserve_path` then `commit`, as the clip job does); set the row `ready` with `method`, `fallback` and `bytes`; the job
result carries `gpu_media.record('burn', ...)` (encoder, decoder, CPU fallback reasons) and the timings per step. No
database transaction is open across an ffmpeg run. **Resume:** finished parts are staged in the store under
`.../<copy id>/parts/` and listed in the job's checkpoint with their SHA-256 (`src/db/repos/jobs.py:checkpoint`); a
re-delivered job reuses every listed part whose hash matches and makes only the rest; the parts folder is deleted after
the commit. Counts and codes only in logs.

**Verification** (owed rows W8, W9; the tests are written by PV11 and run by the coordinator on GPU 0 or 1). Public
video only: video set V (`scripts/datasets/video_set_v.py`, manifest `manifests/video_set_v.json`): its `phone_h264`
clips (libx264 defaults: B-frames, long GOPs), `phone_hevc`, `rot90`, `fps60`, and three derives PV11 adds to
`scripts/datasets/_video_set_v_ffmpeg.py` and `_video_set_v_derive.py`: `dashcam_h264` (60 s, 1920x1080, 30 fps, Main,
no B-frames, closed 2 s GOPs, AAC), `open_gop_h264` (x264 `open-gop=1`) and `vfr_h264` (irregular frame times).
Synthetic track rows put redacted boxes on chosen frames, so the clips need no real face or plate.
- `tests/live/test_video_burn_pixels.py`: decodes the source and the output frame by frame (rawvideo through the
  hardened runner, NumPy); in every frame inside a redacted span, every `hide` rectangle equals the fill (within YUV
  rounding) and every `blur` rectangle differs from the source and keeps at most 20% of the source's Laplacian
  variance; outside the rectangles in re-encoded GOPs PSNR >= 35 dB; in copied GOPs the decoded frames are bit-equal;
  the frame count is equal. Run on every clip, so each fallback output is checked too.
- `tests/live/test_video_burn_packets.py`: ffprobe with `-show_data_hash sha256` on both files; every non-key packet of
  a copied GOP has the source packet's hash, `pts` and `dts` (after the constant shift); every key packet of a copied GOP
  equals the source's once its in-band SPS and PPS (equal to the source's avcC sets) are removed.
- `tests/live/test_video_burn_sync.py`: the video and audio durations equal the source's within one frame and one audio
  frame; the first `pts` of each stream keeps the source's offset; copied audio packets keep their hashes.
- `tests/live/test_video_burn_fallbacks.py`: `phone_hevc` gives `full`/`codec_not_h264`, `rot90` `rotated`, `vfr_h264`
  `variable_frame_rate`, `open_gop_h264` `open_gop`; `dashcam_h264` gives `segments`; `phone_h264` gives `segments` or
  `full`/`join_check_failed`, recorded.
- `tests/live/test_video_burn_resume.py`: a job stopped after its first part and re-delivered reuses that part and writes
  the same bytes as an uninterrupted run.

**Speed bar** (registered here, before any measurement; row W9). On `dashcam_h264` with one synthetic face track whose
samples span 5 s: the segment path's wall time from probe to commit is at most **0.35** of the full path's on the same
clip and boxes (medians of 3 runs each, same card, same session); on a 10-minute derive of the same encode with the same
5 s span, at most **0.10**. Both outputs must pass the pixel, packet and sync tests. The `phone_h264` ratio is recorded
with no bar. A miss is reported with the per-step timings of the job result; the bars are not moved after the run.

**Browser playback of a joined file** (row W10). The `avc3` output plays in Chromium, Firefox and WebKit through a
junction (no `error` event; `currentTime` passes each part boundary; the last frame is reached). Rule registered now: if
an engine refuses `avc3`, the join is repeated with the `avc1` tag and the parameter sets still in band; if that also
fails, share **playback** uses the full path (`fallback = 'browser_join'`, added to the list then) and the segment path
stays for downloads and zips; the docs say which.

### 4.12 Share video playback and videos in zips [P]

Shares serve no video today (section 1.5). PV13 adds it to links, partner shares and shared albums; PV12 adds videos
to share zips and library zips. Services in new `src/services/sharing/videos.py`; route helpers in new
`src/routers/curation/sharing/_videos.py` (beside `_pictures.py`, the same share rule first: `files.shared_source`, the
one 404).

**Which file a share sends** (`videos.share_file(scope, image_id, sends) -> ShareFile`):
1. a redaction applies (section 4.10) -> the burned copy (`part = 'video'`), or pending, or failed;
2. else the original, only when the share's details choice is `keep`, the library's location policy is `store` and the
   in-app playback decision is `direct` (`src/services/library/video/playback.py`) (the same rule as a `keep` photo
   download);
3. else a **share copy**: the same job with no boxes (`styles = 'face=show;plate=show'`), a metadata-free stream copy or
   full encode, so no GPS track, no embedded metadata and no format the browser cannot open leaves.

Playback takes the `shares` styles; a download takes the stricter of `shares` and `exports`.

**Routes** (wire in new `src/schemas/curation/shared_video.py`; each refuses with the share's own 404 rules):

| Route | Answer |
|---|---|
| `GET /curation/s/{link_id}/videos/{image_id}/playback`, `GET /curation/shared/albums/{share_id}/videos/{image_id}/playback`, `GET /curation/shared/partners/{partner_id}/videos/{image_id}/playback` | `SharedVideoPlayback {state, file_url, poster_url, duration_s, width, height, mime, words, retry_after_s}` with `state` one of `ready`, `preparing`, `failed`; `file_url` names the copy by `copy_id` (or `original`) |
| `GET .../videos/{image_id}/file` (same three prefixes), query `copy` | the file through `store_response` (the Rust front honours one byte range, `src/core/store_response.py`); 409 `redaction_pending` with `Retry-After` when the named copy is not `ready`, not of the current revision or not of the current ledger stamp (section 4.10) |
| `GET .../videos/{image_id}/download` (same three prefixes) | as `file` with the download styles and `Content-Disposition: attachment; filename="video-<n>.mp4"`; 404 `download_off` when the share does not allow downloads |

The share lists (Q19: `src/services/sharing/links.py`, `partners.py`, the shared-album reads) include videos under the
same share rule as photos; the item wire gains `media_kind`, `duration_s` and `picture_pending`; a video's thumbnail and
preview are its burned poster (`part = 'pictures'`) through `_pictures.send_picture` when a redaction applies. The
phone app's shared-album routes keep serving pictures only (section 11, open question 1).

**Zips** (PV12). The share zip (`src/services/sharing/share_zip.py`) and the library zip (`src/services/library/zip_job.py`)
pack videos instead of leaving them out: a video entry is the file rule above with the zip's styles (share zip: the
download styles; library zip: `exports`; with no redaction, the library zip packs the original for `keep` and the share
copy for any other details choice, since a video copy carries no position at all). Photos in either zip are the burned
`full.jpg` when a redaction applies. The zip **start** routes (`POST /curation/s/{link_id}/zip`, `POST
/curation/projects/{project}/library/exports/zip`) read the copy state of every item that needs one (Q17, in slices):
missing picture copies are made inside the zip job (the picture job's function, rows written so later sends reuse
them); a video whose copy is not ready answers **409 `zip_redaction_pending`** with `Retry-After`, starts the burns and
serves "Some videos are still being prepared with faces and plates covered. Try again in a few minutes." No zip job
waits on another job. The zip job re-checks at its start and leaves out, counted in the manifest as
`video_redaction_pending`, a video whose copy is not ready then; nothing is packed unburned. The print export takes
photos only, burned when a redaction applies.

---

## 5. Frontend (Cropwright) [P]

Svelte 5 + TypeScript, types from `contracts/`, `$lib`/`$components` aliases, Lucide icons, no emoji, served words
only (no frontend wording of a decision).

- **Vehicles analyst** (PV9): `VehiclesScreen.svelte` shows the served sorts, `closest` when the match is near; the detail
  (`library/vehicles/[vehicleId]`) gets tabs Timeline (sightings, photo or video still with its box drawn, seen time,
  video time, place, reading; a row opens the viewer at `?t=`), Map (`MapView` with the segments in time order and
  numbered points), Seen together, Nearby. The workspace Groups tab is not changed.
- **Video detail** (PV9): a Plates panel beside `VideoPeoplePanel.svelte` from `GET {L}/videos/{image_id}/plates`.
- **Following** (dropped from 0.8.0 with PV6; later plan): a Following screen in the library sidebar: alert cards (cover, plate or "looks like", why
  sentences, span, distance), a detail with the drive's path and the sightings on the map, Dismiss and "Known vehicle"
  actions; the settings section for the thresholds.
- **Privacy** (PV10): one Privacy section in library Settings (replacing the mode part of `PlateTextSettings.svelte`)
  and the project's Privacy tab (`frontend/src/routes/p/[project]/plate_text/privacy/`): a small table, rows Faces and
  Plates, columns In the app, Shares, Exports, each a `Segmented` of Show/Blur/Hide, plus each feature's on/off switch
  (Faces through `PATCH {L}/settings`), the retention days, the Purge faces link and the deployment ceiling notice, all
  from `GET {P}/privacy`; `PUT` with `expected_revision`. `policyController.svelte.ts` and `PrivacyMode.svelte` move to
  the new route (no copy kept).
- **Blur and cover drawing** (PV10): `RedactLayer.svelte` draws one absolutely positioned element per served `redact`
  box (`backdrop-filter: blur(...)` for `blur`, an opaque fill for `cover`) over `PhotoTile.svelte`, the viewer
  (`PhotoViewer.svelte`), the analyst timeline, the following cards, and over the in-app video player from the served
  redaction track (spans switched on `requestVideoFrameCallback`, with `timeupdate` as the fallback); `redact_pending`
  draws the placeholder. The share viewers draw nothing over pictures: they receive burned copies. No frontend reads the
  privacy row to decide.
- **Share video and pending pictures** (PV14): the share viewers (`frontend/src/routes/s/`, the shared-album and partner
  screens) show video tiles with their poster and duration, play a video from `GET .../videos/{image_id}/playback` in a
  plain `<video>` element over `file_url`, show the served words and retry after `retry_after_s` while `preparing`, draw
  a placeholder for an item with `picture_pending` (and for a picture answer 409 `redaction_pending`), offer the video
  download when allowed, and show the served sentence of a 409 `zip_redaction_pending`.
- **Processing** (PV10): the Plates row for photos and videos is served like the Faces row; nothing new to decide.
- Each screen is opened in a browser at desktop and 430 px by the coordinator's wave (full-page screenshots, viewed).

---

## 6. Standards this plan applies, and how each is checked

| Standard | Applies to | Checked by |
|---|---|---|
| Integer keys inside, public ids outside | all new tables and wire ids (`alert_id` UUID; sighting ids from `crop_id`, `image_id`; still by `t_ms`) | wire-model tests reject integer-key fields; review question |
| SQL only in repositories; no query per row | Q1 to Q19; look edges from one batch; copy state per page (Q17) | layering ratchet (`scripts/codegen/check_layering.py`); review |
| Keyset paging, never `OFFSET` | every list route and sweep | tests on cursor round-trips; `rg OFFSET` in the new repos is empty |
| An index and a plan test as `op_app` per query | Q1 to Q19 | `tests/db/test_*_plans.py` (DB tier, coordinator's wave) |
| Fail closed | privacy actions, redaction pending, burned copy not ready or failed, unchecked join, stage switches, engine down, purge race | red-first unit tests for each refusal; the share-route sweep test of section 4.10 (no original byte from any share route while a redaction applies) |
| Untrusted files through ffmpeg | the burn-in's probe, split, burn and join | inputs only through `input_args` and `concat_input_args` (a list naming only the job's own parts); the existing ffmpeg guard tests extended; NVENC arguments only in `gpu_media` (`test_gpu_media_guard.py`) |
| Lock rule: a person's decision is never overwritten | dismissed alerts (merge keeps state), known vehicles, typed photo readings | sweep merge tests |
| No shims, no dead code | `/vehicles/{id}/photos`, `plate_text/policy` routes, `faces_allowed`/`library_faces` parameters, `plate_text_policies` names | unused-code ratchet; caller sweep with an `rg` zero check per removed name (section 8) |
| Class identity by name | `VEHICLE_CLASSES` names, `class_name` columns | existing guards |
| Handlers never block; long work to jobs | picture render, video burn-in, video follow-up, sweeps; zip start answers 409 instead of waiting | review; no Pillow import and no ffmpeg run under `src/routers`; no job waits on another job |
| Contract from code | every route and wire change | `make contracts` + `make contracts-check` exit code |
| Format, lint, type gates | every touched file | hooks on touched files; `npm run check` + vitest for frontend |
| Docs vs code | every new route and setting | `scripts/docs/check_docs_vs_code.py` |

---

## 7. Migrations

One schema revision and one data revision, both in PV0, so every later lane codes against fixed names. Numbers are the
next free ones after the head at merge time (`0080`, `0081` at `5071fba776`); plan 14's TK11a adds its own revision for
the `video_track` target, and the coordinator renumbers whichever merges second (one head, `tests/db/test_migrations.py`).
No other lane of this plan adds a migration: a lane that finds a missing column stops and reports.

- `0080_privacy_and_video_reads`: section 4.2 (rename + display columns), 4.3 (still boxes, `still_box_texts`, track
  columns, ledger kinds and index), 4.8 (following tables), 4.10 (`outbound_copies` with its checks and indexes). `SET LOCAL lock_timeout` as 0079. Downgrade reverses each
  step (the rename back as 0076's downgrade does).
- `0081_plate_lookalike_keys`: section 4.6 (`txt.lookalike_key`, the grant, `ix_box_state_text_key` built
  `CONCURRENTLY`, the chunked refresh of `txt.item_box_text`). Downgrade drops the index and rebuilds the copies from the
  strict folds.

---

## 8. Lanes

Each lane works in its own worktree under `.claude/worktrees/<lane>` on `lane/<lane>`, under the wave-7 common rules
(light checks only; DB tier, compose, e2e and GPU rows are owed to the coordinator). Every card's first step: read this
plan's sections it names, and check every name it uses with `rg` before coding; a name that does not match stops the
lane. Every lane cites the docs pages it read (with version) in its commit bodies.

**Waves and start conditions.**

| Wave | Lane | Start |
|---|---|---|
| A | PV0 `v8-pv-schema` | now, from `int/v080`; the coordinator runs row W2a meanwhile |
| A2 | PV0b `v8-pv-ocr-open` (plan 15b) | PV0 merged |
| B | PV1 `v8-pv-privacy` | PV0 and PV0b merged |
| B | PV2 `v8-pv-redact-app` | PV0 merged |
| B | PV3 `v8-pv-plates-task` | PV0 merged |
| B | PV4a `v8-pv-video-places` | PV0 and plan 14 TK11a merged |
| B | PV5 `v8-pv-analyst-api` | PV0 and PV0b merged and W2a reported |
| B | PV6 `v8-pv-following` | **dropped from 0.8.0 (owner, 13 Dec); not run, kept as a local plan for later** |
| B2 | PV4b `v8-pv-video-plates` | PV3 and PV4a merged |
| B2 | PV8 `v8-pv-redact-files` (burned copies, pictures) | PV0, PV1 and PV2 merged |
| C | PV7 `v8-pv-redact-surfaces` | waves B and B2 merged, contracts regenerated |
| C | PV9 `v8-pv-ui-analyst` | waves B and B2 merged, contracts regenerated |
| C | PV11 `v8-pv-video-burn` (segment-only burn-in) | PV2 and PV8 merged |
| D | PV10 `v8-pv-ui-privacy` | wave C merged, contracts regenerated |
| D | PV12 `v8-pv-outbound-zips` | PV8 and PV11 merged |
| D | PV13 `v8-pv-share-video` | PV7, PV8 and PV11 merged, contracts regenerated |
| E | PV14 `v8-pv-ui-share-video` | PV12 and PV13 merged, contracts regenerated |

The coordinator rebuilds the `ffmpeg-base` image with PV11's ffprobe change (`make ffmpeg-base`) once PV11 merges, before
rows W8 to W10; no lane builds an image.

**Shared files and who owns them** (S16). Each hotspot has one writer per wave; the others do not touch it.

| File | Owner in its wave | How the others stay out |
|---|---|---|
| `src/tasks/app.py`, `src/config/job_kinds/__init__.py`, `src/config/task_routes/__init__.py` | B: PV6 (new `library_following` modules); B2: PV8 (new `privacy_redact` modules, which hold `privacy_redact`, `outbound_sweep` and, from PV11, `privacy_video_burn`) | PV4a adds its kind to the existing `job_kinds/library_video.py`, `task_routes/library_video.py` and `src/tasks/library_video.py`, so it touches no list; PV11 adds its kind and route inside PV8's modules |
| `src/tasks/periodic.py`, `beat_schedule.py`, `task_routes/periodic.py` | B: PV6; B2: PV8 (the daily `outbound_sweep` tick) | PV1 changes only the retention service |
| `src/services/curation/privacy_policy.py` | B: PV1; B2: PV8 (starts `outbound_sweep` when an action changes) | |
| `src/routers/curation/sharing/_pictures.py` | B2: PV8 | PV13 puts video in new `_videos.py` |
| `src/services/sharing/views.py`, share list services and share wire models | C: PV7 (text gate, `motion_url`); D: PV13 (videos in the lists, `media_kind`, `picture_pending`) | |
| `src/services/library/video/gpu_media.py`, `ffmpeg.py` | C: PV11 | |
| `src/services/sharing/share_zip.py`, `src/services/library/zip_job.py`, `zip_writer.py`, `zip_export.py` | D: PV12 | PV8 changes no zip; PV13 changes no zip |
| `src/routers/curation/__init__.py` | B: PV1 replaces the `plate_text_policy` import line (line 54) with `privacy`; PV6 adds `library_following` among the `library_*` imports (lines 87-106) | separate hunks more than 30 lines apart; PV2 and PV5 put their routes in existing routers |
| `src/services/library/settings.py`, `src/schemas/curation/library_create.py` | B: PV6 (the `following_*` keys, bounds and machine key; `LibrarySettings`, `LibrarySettingsPatch`; it also replaces `PUT {P}/plate_text/policy` with `PUT {P}/privacy` in the `plate_text_mode` description, line 374) | PV1 sets no setting (faces go through `PATCH {L}/settings`) |
| `src/schemas/curation/library_organise.py`, `src/services/library/tiles.py`, `photo_detail.py` | B: PV2 | PV5 uses its own schema module |
| `src/schemas/curation/library_vehicles.py` | B: PV5; C: PV7 (adds `redact`) | |
| `src/schemas/curation/library_plate_text.py` | B: PV1 (deletes the policy models) | PV5 does not touch the workspace groups |
| `src/domain/video_choice.py`, `processing_choice.py`, `stage_choice.py`, `processing_words.py`, `plate_job.py` | B: PV3; B2: PV4b adds the chain start in `plate_job.py` | PV4a and PV4b take the `plates` decision from `VideoChoice.runs` |
| `analyse_window.py`, `analyse_job.py`, `analyse_ports.py`, `video_frames.py`, `video_still_boxes.py` | B: PV4a; B2: PV4b | plan 14 TK11a merges before PV4a |
| `src/services/erasure/catalogue.py` | A: PV0 (new tables); B: PV1 (`PLATE_TEXT_TABLES`) | |
| `tests/curation/cross_project_leak/_route_bodies.py` | B: PV1 (the `('PUT', '/plate_text/policy')` body at line 303 becomes `('PUT', '/privacy')`); PV6 (the `alert_id` path parameter in `route_params`, near line 74) | separate hunks; PV5's still route takes `t_ms` as a query parameter, so it adds no path parameter |
| `docs-site/sidebars.ts` | B: PV2 (`developer-guide/redaction` in the developer category); PV6 (`guides/following` after `guides/plate-text`, line 33) | separate hunks |
| docs pages | PV0, PV0b, PV4a, PV4b: `plate-text-dev.mdx` (separate headings, sequential lanes); PV0b (one sentence), then PV1: `privacy-and-location.mdx`; PV2, then PV8, then PV11: `developer-guide/redaction.mdx` (separate headings, sequential waves); PV0b, then PV5, then PV7: `guides/plate-text.mdx` (including the user text of PV3's Plates row); PV6: `guides/following.mdx`; PV13 then PV12: `guides/library-albums-and-sharing.mdx` (same wave D: PV13 writes the share sections, PV12 adds one zip paragraph under its own heading) | `guides/processing.mdx` and `cropwright/user-guide/*` belong to the `v8-release-docs` lane (plan 14 section 9): PV3, PV9 and PV10 hand their sentences to it in their reports |
| `contracts/` | every backend lane runs `make contracts` and commits its own | a conflict is resolved by regenerating on the integration branch (coordinator) |

**Caller sweeps** (S5): a lane that removes or renames a name lists every caller below, edits it, and ends with an
`rg` zero check per removed name (the check's command and empty output go in the commit body).

### PV0 `v8-pv-schema` (wave A): the schema, the search keys, the privacy decision core, the registries

- **Model, effort:** Sonnet, high.
- **Files:** `src/db/migrations/versions/0080_privacy_and_video_reads.py` + `schema_0080/`,
  `0081_plate_lookalike_keys.py` + `schema_0081/`; models in `src/db/models/library_advanced.py` (`PrivacyPolicy`
  replaces `PlateTextPolicy`), `library_video.py` (still box and track columns, `StillBoxText`), new
  `src/db/models/following.py`, new `src/db/models/outbound.py` (`OutboundCopy`, section 4.10, with the closed lists
  `COPY_PARTS`, `COPY_STATES`, `COPY_METHODS`, `BURN_FALLBACKS` and the nine canonical `COPY_STYLES` that the checks
  use), `analysis.py` (kinds, index), `src/db/models/__init__.py`; `src/db/roles.py` (grant on
  `txt.lookalike_key`); `src/db/sql/txt_search.sql` (the function, for a fresh bootstrap) [U: whether bootstrap reads
  this file or only migrations, `rg -n txt_search.sql src/db`]; `src/db/repos/text_search.py` (`_PUT_BOX_TEXT` aggregates
  keys); `src/db/repos/privacy_policies.py` (replaces `plate_text_policies.py`: same statements renamed); new
  `src/db/repos/following_alerts.py` (`delete_memberless_alerts` only); new `src/domain/privacy_display.py`
  (`PrivacyValues`, `Action`, `Subject`, `Surface`, `effective_action`, `text_served`, the row parser); new
  `src/schemas/curation/privacy_display.py` (`RedactBox`, `VideoRedaction`); `src/config/library_plates.py`
  (`PLATE_LOOKALIKES`); `src/domain/region_text.py` (`lookalike_key`).
- **Registries** (S6): `src/services/erasure/catalogue.py` (`CATALOGUE` entries for `still_box_texts`,
  `following_alerts`, `following_alert_sightings`, `following_known`, `outbound_copies`), `src/db/phone_marks.py:206
  READ_TIME_ONLY`, `src/domain/photo_refresh.py:321` (`_NA` / `_FOLLOW` of `REFRESH_POLICY`; `outbound_copies` needs no
  action on a refresh because its digest holds the content hash, so the lane picks the bucket that says so [U: the
  buckets' meaning, `rg -n "_NA|_FOLLOW" src/domain/photo_refresh.py`]), `src/db/table_use.py`,
  `tests/db/_schema_head.py`, `tests/db/test_schema_matches_plan.py`,
  `tests/curation/cross_project_leak/_pg_rows.py`, `tests/storage/_released_names.py` (`privacy_policies` beside the
  released name of `plate_text_policies`).
- **Caller sweep (table, model and repo rename):** `rg -n "plate_text_policies|PlateTextPolicy" src tests scripts docs
  docs-site`: `src/db/table_use.py:468`, `src/db/repos/item_records.py:34`, `tests/storage/test_item_records_offline.py`,
  `tests/parity/ledger/plate-names.tsv`, `scripts/validation/ch5_plan_tests.txt`,
  `docs-site/docs/developer-guide/data-model.mdx`, every importer of `src/db/repos/plate_text_policies.py`. Zero check:
  the names appear only under `src/db/migrations/`, in `_released_names.py` and in the 0076 tests.
- **Red first:** `tests/domain/test_privacy_display.py` (every subject x surface x action; `text_served` needs `show`
  and the switch; a file through a share takes the stricter action; unknown action raises);
  `tests/domain/test_lookalike_key.py` (map valid and idempotent; `lookalike_key(fold('A8C-1O2')) ==
  lookalike_key(fold('ABC102'))`; `fold` itself unchanged); `tests/storage/test_plate_text_names_offline.py` gains the
  privacy names (no `plate_text_policies` outside the allow-list above); `tests/db/test_migration_0080.py` and
  `test_migration_0081.py` (upgrade, downgrade, one head; the twin equals `lookalike_key` per row; the refresh leaves
  `box_state` untouched; `outbound_copies` refuses a style, part, method or fallback outside its list, a failed row
  without a reason and a video row without a ledger stamp, and goes with its photo) **pending wave run**.
- **Checks:** ruff, mypy, hooks on touched files; `tests/db/test_migrations.py` one-head check if it runs offline [U].
- **Owed:** migration up/down on a copy of a live-sized database (coordinator); the refresh's duration on the owner's
  library (timing row, no lane number).
- **Docs:** `docs-site/docs/developer-guide/plate-text-dev.mdx`: storage section (no plate table; video readings; search
  keys and why entries never merge).

### PV1 `v8-pv-privacy` (wave B): the privacy routes and the privacy closure

- **Model, effort:** Sonnet, high (privacy surface).
- **Files:** `src/services/curation/privacy_policy.py` (from `plate_text_policy.py`: get, change, the purge on a turn to
  `off`, both plate passes started on a turn back on, `clone_policy` copying the new columns, `PURGE_KIND`),
  `src/routers/curation/privacy.py` (from `plate_text_policy.py`; `GET`/`PUT {P}/privacy`; the old routes deleted),
  `src/schemas/curation/privacy.py` (`PrivacySettings` with the actions, the plate mode and retention, and `faces_enabled`
  read-only for a library (`null` for a workspace); `PrivacyUpdate`; `PrivacyErrorDetail`; old models deleted from
  `library_plate_text.py`), new `src/domain/privacy_words.py`, `src/services/curation/plate_text_mode.py` (reads the new
  row), `src/services/curation/plate_text_purge.py` + `src/db/repos/plate_text_purge.py` (video sink, text alerts,
  known; `video_reads_before`), `src/services/periodic/plate_text_retention.py` (video readings, text alerts, due
  check), `src/services/erasure/runner.py` + `catalogue.py` (`PLATE_TEXT_TABLES`, the two extra steps,
  `delete_memberless_alerts` after photo erasure), `src/routers/curation/__init__.py` (line 54 only); the plate words move to `src/domain/privacy_words.py` with these
  meanings: `off` help "Plates are not read in new photos and videos, and the Vehicles screen and plate search are off.
  Text read from the whole photo stays searchable."; the switch help says plates are read by default and can be turned
  off for new imports; the turn-off help follows the answer to plan 15b question 1 (frontend fixtures
  `frontend/src/lib/plateText/wordsFixture.ts`, `frontend/e2e/fixtures/wire.py` and `PlateTextSettings.test.ts` follow
  in PV10).
- **Caller sweep (routes and module):** `src/routers/curation/_library_routes.py:36` (`/privacy` replaces
  `/plate_text/policy` on the library allow-list), `src/services/projects/clone_settings.py`,
  `src/services/library/plate_text_remove.py` (`PURGE_KIND` import), `tests/curation/cross_project_leak/_route_bodies.py:303`,
  `tests/projects/test_clone_settings_real_flow.py`, `tests/scripts/test_plate_text_eval.py`,
  `scripts/bench/library_eval_plate_text.py:385`, `docs/CURATION.md:614`, `docs/design/curation_api_contract.md:3283-3284`,
  `docs/design/v080_rust/10_selectable_pipeline_plan.md:82,182`. The frontend and its e2e stubs move in PV10. Zero
  check: `rg -n "plate_text/policy|plate_text_policy" src tests scripts docs` is empty.
- **Red first:** `tests/services/test_privacy_policy.py` (defaults with no row are all `show` and `raw`; revision
  conflict; above-ceiling refusal; a turn back on starts both passes); `tests/curation/test_privacy_routes.py`;
  `tests/services/test_plate_text_purge.py` gains the video sink, text alerts and known; 
  `tests/periodic/test_plate_text_retention_tick.py` gains a library with only video readings (due) and text alerts;
  `tests/storage/test_erasure_catalogue.py` and an erasure runner test gain the region rows and text alerts;
  `tests/db/test_plate_text_purge_db.py` video case **pending wave run**.
- **Owed:** purge and erasure on a library with video readings (DB tier); the privacy page e2e after PV10.
- **Docs:** `docs-site/docs/guides/privacy-and-location.mdx` (faces and plates display, the limits of section 4.2, the
  Purge faces action), developer section in the same page.

### PV2 `v8-pv-redact-app` (wave B): redaction in the app, photos and video

- **Model, effort:** Sonnet, high (privacy surface).
- **Files:** new `src/services/privacy/__init__.py`, `src/services/privacy/redact_boxes.py` (photos, poster frames, the
  video redaction track; it takes the styles as a parameter, so PV8 and PV11 call it for the `shares` and `exports`
  styles), new `src/domain/redaction_track.py` (pure: `track_samples`, the per-sample boxes of each face track and
  vehicle track with the plate's place mapped inside the vehicle box, and the display spans built from them; PV11 adds
  `frame_boxes` beside them in `src/domain/video_burn.py`, reading the same samples), new
  `src/db/repos/redact_box_reads.py` (Q11, Q13); `src/services/library/tiles.py`;
  `src/schemas/curation/library_organise.py` (`PhotoTile.redact`, `redact_pending`; `PhotoDetail` the same plus
  `faces_hidden`); `src/services/library/photo_detail.py`; `src/services/library/plate_readings.py` (`hidden`);
  `src/routers/curation/library_video_playback.py` (`GET {L}/videos/{image_id}/redaction`); the storyboard routes in
  `src/routers/curation/library_videos.py` (not served while an in-app action is not `show`).
- **Red first:** `tests/services/test_redact_boxes.py` (`show` serves none; `blur` and `hide` serve grown boxes with
  their style; pending while a ledger row is not done; a video tile uses its poster frame and the plate's place inside the
  vehicle sample box); `tests/services/test_video_redaction.py` (span unions cover a linear move; a small vehicle is
  covered whole; a searched vehicle with no plate is not; pending stops playback; paging by `from_s`);
  `tests/library/test_tiles_redact.py` (motion clip not served under `blur`); `tests/db/test_redact_box_plans.py`
  (Q11, Q13) **pending wave run**.
- **Owed:** viewer, grid and player screenshots after PV10.
- **Docs:** `docs-site/docs/developer-guide/redaction.mdx` (new, with its sidebar entry): what the app serves and why.

### PV3 `v8-pv-plates-task` (wave B): `plates` as a stage, switch-governed like faces

- **Model, effort:** Sonnet, high (choice core).
- **Files:** `src/domain/stage_choice.py`, `processing_choice.py`, `video_choice.py` (the `plates` literal, requires,
  the vehicle-class rule, features), `processing_words.py`; new `src/services/curation/stage_switches.py`;
  `src/services/curation/processing_store.py`, `processing_view.py`, `processing_view_video.py`, `processing_video.py`,
  `stage_rows.py`; `src/services/library/video/analyse_choice.py`, `upload_choice.py`, `detail.py`, `reanalyse.py`;
  `src/services/library/plate_job.py` (`wants_run` on the stage). Tests that change with the renamed parameters:
  `tests/test_video_choice.py`, `tests/test_stage_choice.py`, `tests/curation/test_video_processing_routes.py`,
  `tests/library/test_video_analyse_choice.py`, `test_video_choice_requests.py`, `test_video_reanalyse.py`,
  `test_video_recheck.py`, `test_video_reopen.py`, `test_video_run_choice.py`, `test_video_still_boxes.py`,
  `test_video_stills_pool.py`, `test_video_upload_choice.py`, `_video_analyse_fakes.py`.
- **Caller sweep:** `rg -n "faces_allowed|library_faces|faces_stage" src tests` is empty at the end.
- **Red first:** `tests/domain/test_stage_choice_switches.py` (a switched stage is never stored; added on read only with
  its switch and its requires; `plates_disabled`; preset naming ignores switched stages; no two presets equal once
  switched stages are removed); `tests/domain/test_video_choice_plates.py` (`no_vehicle_class`; classes narrowed without
  a vehicle; a stored document without a `plates` key still reads); `tests/library/test_plate_text_job.py` gains "stage
  off, job does nothing". Expectations that move are only the `custom` -> preset names the naming rule changes, listed
  in the commit body.
- **Checks:** `make contracts` (new reasons) and its exit code.
- **Docs:** the served sentences; the Processing page text goes to the `v8-release-docs` lane in the report.

### PV4a `v8-pv-video-places` (wave B): per-sample track boxes, track places, the follow-up pass

- **Model, effort:** Sonnet, high.
- **Files:** `src/services/library/video/analyse_window.py` (`Carry` collects per-track sample boxes),
  `analyse_job.py`, `src/db/repos/video_frames.py` (`TrackWrite.sample_boxes`; `reset_for_analysis` forgets both ledger
  rows), `src/db/repos/video_still_boxes.py` (`replace_still_boxes` forgets `video_object_reads`), new
  `src/domain/track_place.py`, new `src/db/repos/video_track_places.py`, new
  `src/services/library/video/objects_job.py` (the pass with step 1, `wants_run`, `waiting`, `start_after_run`, its end
  starting `library_plates` when it waits), `analyse_ports.py` (start the pass when an analysis ends),
  `src/config/job_kinds/library_video.py`, `src/config/task_routes/library_video.py`, `src/tasks/library_video.py`.
- **Red first:** `tests/domain/test_track_place.py` (interpolation inside a segment only; NULL outside; path sum; no
  clock gives NULL time; best position); `tests/library/test_video_track_samples.py` (each still's box appended per
  track; capped; written on track end); `tests/library/test_video_objects_places.py` (ledger row written; busy start is
  not an error; the pass re-checks its work list); `tests/library/test_video_reanalysis_ledger.py` (a re-analysis and a
  window rewrite forget the ledger rows); `tests/db/test_video_places_plans.py` **pending wave run**.
- **Owed:** live row W1 (with PV4b).
- **Docs:** `docs-site/docs/developer-guide/plate-text-dev.mdx`, section "Video tracks: time and place".

### PV4b `v8-pv-video-plates` (wave B2): the best still per vehicle track and plates on stills

- **Model, effort:** Sonnet, high.
- **Files:** `analyse_window.py` (`VehiclePick` in `Carry`, held keys, final pick on track end), `analyse_job.py`,
  `src/db/repos/video_frames.py` (clear `still_key` of superseded picks; set `best_still_box_key`),
  `src/db/repos/video_still_boxes.py` (`region` rows, the track's `object` row upsert), new
  `src/db/repos/still_box_texts.py`, `objects_job.py` (step 2, the `FOR SHARE` mode check), new
  `src/domain/plate_finds.py` with the pure steps moved out of `src/services/library/plate_pass.py`,
  `src/services/library/plate_job.py` (its end starts `library_video_objects` when it waits).
- **Red first:** `tests/library/test_vehicle_pick.py` (tallest still per track kept; a superseded pick's file deleted and
  its `still_key` cleared; a superseded poster candidate's `still_key` cleared too; the pick written on track end);
  `tests/library/test_video_objects_plates.py` with a stubbed detector and reader (one detector call per still with the
  vehicle boxes and the whole still; reads made from the still's key; readings folded; engine down raises; plates off
  skips step 2; mode turned off during the engine call writes no reading; ledger reasons as photos);
  `tests/domain/test_plate_finds.py` (the moved rules, same expectations as before the move);
  `tests/db/test_video_reads_plans.py` **pending wave run**.
- **Owed:** a GPU 1 short row through `oplock.sh` (card output): a public COCO street photo stored as a still, the
  detector and reader called with two vehicle boxes, the answers aligned with the boxes (the row proves the call path,
  not reading quality); live row W1.
- **Docs:** `plate-text-dev.mdx`, section "Video plates".

### PV5 `v8-pv-analyst-api` (wave B): the analyst queries and routes, and search by look-alike keys

- **Model, effort:** Sonnet, high (queries at scale).
- **Files:** `src/db/repos/library_vehicle_reads.py` (Q1, Q1n stats, Q4, Q5, shaped by W2a), new
  `src/db/repos/sighting_reads.py` (Q2, Q3), `src/services/library/vehicles.py`, new
  `src/services/library/sightings.py`, `src/routers/curation/library_vehicles.py`,
  `src/schemas/curation/library_vehicles.py`; `src/routers/curation/library_video_analysis.py` (plates panel and still
  routes) + new `src/schemas/curation/library_video_plates.py`; the look-alike query side:
  `src/db/queries/item_filter/boxes.py`, `src/db/queries/library_filter/plate_text.py` (videos, Q10),
  `src/services/library/plate_text_filter.py`, `src/services/curation/region_text_search.py`, `src/domain/region_text.py`
  (`box_text_query` returns keys).
- **Caller sweep (`/vehicles/{vehicle_id}/photos`, `VehiclePhoto`, `VehiclePhotos`):** `tests/library/test_vehicles.py`,
  `docs/design/plate_reading_plan.md:571`; the frontend callers move in PV9. Zero check in `src tests docs`.
- **Red first:** `tests/library/test_vehicles_sightings.py` (photo and video sightings merged and ordered; ids from public
  ids only; place omitted under `drop`); `tests/library/test_vehicles_sorts.py` (the sorts W2a allows, keyset round
  trip, the served `sorts`); `tests/library/test_vehicles_together_nearby.py`; `tests/library/test_plate_filter_videos.py`;
  `tests/library/test_lookalike_search.py` (`AB0123` finds `ABD123` and `AB0I23`; both stay two entries; strict match
  first); `tests/db/test_vehicle_analyst_plans.py` (Q1 to Q5, Q10 at the sizes of section 4.5) **pending wave run**.
- **Owed:** the plan tests at size (DB tier); W2.
- **Docs:** `docs-site/docs/guides/plate-text.mdx` (plate reading as a task on photos and videos, the analyst, search
  kinds with look-alikes, sorts, timeline, map, together, nearby, the sampling limit).

### PV6 `v8-pv-following` (wave B): the following rule, sweep, routes and settings

**Dropped from 0.8.0 by the owner on 13 Dec 2026; this card is not run. It is kept as the local plan for a later release.**

- **Model, effort:** Sonnet, high (rule).
- **Files:** new `src/domain/following.py`, `src/domain/following_words.py`, `src/db/repos/following_alerts.py` (Q6 to
  Q8, Q12, the merge, known; beside PV0's function), `src/db/repos/video_track_vectors.py` (adds the batch reader Q6v to
  plan 14's module), `src/services/library/following/{sweep,alerts,drives}.py`,
  `src/services/periodic/following_tick.py`, `src/tasks/periodic.py`, `src/tasks/beat_schedule.py`,
  `src/config/task_routes/periodic.py`, new `src/config/job_kinds/library_following.py`, new
  `src/tasks/library_following.py`, `src/tasks/app.py`, `src/config/job_kinds/__init__.py`,
  `src/config/task_routes/__init__.py`, `src/routers/curation/library_following.py`, `src/routers/curation/__init__.py`
  (one import line), `src/schemas/curation/library_following.py`, `src/services/library/settings.py` (the `following_*`
  keys, bounds, the machine key `following_swept_to`), `src/schemas/curation/library_create.py`
  (`LibrarySettings`, `LibrarySettingsPatch`; the line-374 route name), `tests/curation/cross_project_leak/_route_bodies.py`
  (`alert_id`), `docs-site/sidebars.ts`.
- **Red first:** `tests/domain/test_following.py`: a staged synthetic drive (the camera's points on a road with three
  turns; one car seen in 4 episodes over 20 min and 12 km is flagged; a car beside you on a highway for 15 min with no turn
  and 1 episode is flagged only when `following_min_turns` is 0; two confident different plates with similar vectors never
  merge; `ABD123` and `AB0123` both confident stay apart; a misread within one edit merges; a look-only group is flagged
  with the look sentence; a known plate never flags; front and rear clips form one drive and `path_m` counts each second
  once); `tests/library/test_following_sweep.py` (a video analysed later but recorded before the cursor is swept; plates
  read later re-sweep; dismissed state kept on re-run and when the alert grows; two sweeps give one alert; memberless
  alerts deleted; window split above 20k tracks; look candidates capped and counted); `tests/db/test_following_plans.py`
  (Q6, Q6v, Q7, Q8, Q12) **pending wave run**. (Synthetic data is fine here: the rule is geometry and counting, not a
  quality claim; the quality claim is W3.)
- **Owed:** W3 (calibration of the look similarity on real video, on plan 14's vectors); W4 (owner, later).
- **Docs:** `docs-site/docs/guides/following.mdx` (new, sidebar entry), with the settings table and the limits (GPS video
  only; look matching only where the tracker stores a vector).

### PV7 `v8-pv-redact-surfaces` (wave C): the share text gate, the analyst and following

- **Model, effort:** Sonnet, high (privacy surface).
- **Files:** `src/services/sharing/views.py` (the text gate through `text_served`; `motion_url` `null` on a share whose
  action is not `show`; no `redact` list: share pictures are burned copies, section 4.10);
  `src/schemas/curation/library_vehicles.py`, `src/services/library/sightings.py`, `vehicles.py` (`redact` on sightings
  and covers); `src/schemas/curation/library_following.py`, `src/services/library/following/alerts.py` (cover and
  member redaction).
- **Red first:** `tests/sharing/test_share_text_gate.py` (share with `include_plate_text = true` and the default row
  still serves text; `blur` or `hide` serves no text; motion clip not served); `tests/library/test_sightings_redact.py`;
  `tests/library/test_following_redact.py`.
- **Owed:** analyst and following screenshots in W6.
- **Docs:** `docs-site/docs/guides/plate-text.mdx` (a short note: the analyst's thumbnails follow the in-app action).

### PV8 `v8-pv-redact-files` (wave B2): burned copies, the picture half

- **Model, effort:** Sonnet, high (privacy surface; fail-closed serving).
- **Read first:** section 4.10; Pillow 13 `ImageFilter`, `ImageDraw`, `Image` pages; Celery periodic tasks; the clip
  job (`src/services/library/video/clip_job.py`) as the model of a keyed file in the `exports` kind.
- **Files:** new `src/domain/redaction.py` (`Styles`, `styles(values, sends)`, the canonical text, `box_digest`, the
  pixel rectangles, `REDACTION_VERSION`), new `src/domain/outbound_keys.py`, new `src/db/repos/outbound_copies.py` (Q14 to
  Q17, state changes, `used_at` touch), new `src/services/privacy/outbound.py` (`copy_for`, job start, retry of failed
  rows), new `src/services/privacy/redaction_render.py` (Pillow), new `src/services/privacy/outbound_sweep.py`, new
  `src/services/periodic/outbound_tick.py`; new `src/config/job_kinds/privacy_redact.py` (`privacy_redact`,
  `outbound_sweep`), new `src/tasks/privacy_redact.py`, new `src/config/task_routes/privacy_redact.py`,
  `src/tasks/app.py`, `src/config/job_kinds/__init__.py`, `src/config/task_routes/__init__.py`, `src/tasks/periodic.py`,
  `src/tasks/beat_schedule.py`, `src/config/task_routes/periodic.py`; `src/routers/curation/sharing/_pictures.py`
  (`send_picture`, `send_download`: `copy_for` first; the `keep` download sends the burned `full.jpg`; the new 409 is
  raised outside `_share_answer`, which turns a sender's 409 into the one 404);
  `src/services/erasure/files.py` (entry `outbound:<image id>`) and the photo chunk of `src/services/erasure/runner.py`
  that writes it; `src/services/curation/privacy_policy.py` (start the sweep when an action changes).
- **Red first:** `tests/domain/test_redaction.py` (styles per send, the stricter rule; the digest changes with a box, a
  style, the content hash or the recipe and not with the retention days); `tests/services/test_outbound_copy_for.py` (no
  redaction: no copy; analysis not settled: pending, no job; missing: one row and one job, a second call joins it;
  failed: retried only after an hour; ready: `used_at` moved at most once an hour); `tests/services/test_redaction_render.py`
  (pixels inside a `blur` rectangle change, inside a `hide` rectangle are the fill, outside are equal on a public COCO
  image fixture; the 1600, 512 and 256 renditions come from the burned frame; no EXIF); `tests/sharing/test_share_pictures_burned.py`
  (every share picture route of the contract, the phone shared-album routes included, answers 409 `redaction_pending`
  with `Retry-After` while the copy is pending and the burned bytes when ready, never an original or unburned byte; the
  `keep` download sends the burned file; a change of the privacy row or of a box gives a new copy);
  `tests/services/test_outbound_sweep.py`; an erasure test for the `outbound:` entry; a dataset export test proving
  `export_single_class` output is unchanged under every action; `tests/db/test_outbound_plans.py` (Q14 to Q17) **pending
  wave run**.
- **Owed:** W5 (pictures).
- **Docs:** `docs-site/docs/developer-guide/redaction.mdx` (section "Burned copies", after PV2's).

### PV9 `v8-pv-ui-analyst` (wave C): vehicles analyst, video plates panel, following

- **Model, effort:** Sonnet, medium.
- **Files:** `frontend/src/lib/components/library/vehicles/*` (list sorts, detail tabs; `VehiclePhotos.svelte` replaced
  by `VehicleTimeline.svelte`), new `VehicleMap.svelte`, `VehicleTogether.svelte`, `VehicleNearby.svelte`,
  `frontend/src/lib/api_libraryVehicles.ts`, `frontend/src/lib/library/vehiclesView.ts`,
  `frontend/src/routes/p/[project]/library/vehicles/[vehicleId]/+page.svelte`; new
  `frontend/src/lib/components/library/video/VideoPlatesPanel.svelte`; new `frontend/src/routes/p/[project]/library/following/`
  + `frontend/src/lib/components/library/following/*`, `frontend/src/lib/api_libraryFollowing.ts`, the sidebar entry
  (`LibrarySidebar.svelte`), the following settings section; `frontend/src/lib/domainNeutral.scan.test.ts` (allow-list
  entries for the new vehicle and following components); the e2e stub of the vehicles photos route [U: `rg -ln
  "vehicles/.*photos" frontend/e2e`].
- **Red first:** vitest for the timeline (a video row opens `?t=`), map segments, following card (served `why` shown
  verbatim), the served sort list; `npm run check`.
- **Owed:** browser check desktop + 430 px; the e2e of a sighting opening in the viewer at its time.

### PV10 `v8-pv-ui-privacy` (wave D): privacy page, Processing rows, blur and cover drawing

- **Model, effort:** Sonnet, medium.
- **Files:** `frontend/src/lib/components/library/settings/PlateTextSettings.svelte` (mode part out), new
  `frontend/src/lib/components/privacy/PrivacyTable.svelte`, `frontend/src/lib/privacy/privacyController.svelte.ts`
  (replaces `lib/plateText/policyController.svelte.ts`), `frontend/src/routes/p/[project]/plate_text/privacy/+page.svelte`,
  `frontend/src/routes/p/[project]/plate_text/+layout.svelte`, `frontend/src/lib/components/plateText/ModeGate.svelte`,
  `frontend/src/lib/components/plateText/PrivacyMode.svelte` (removed), the API module `frontend/src/lib/api_privacy.ts`
  (replaces the policy calls and their tests in `api_plateText.ts`), new `frontend/src/lib/components/privacy/RedactLayer.svelte`
  used by `PhotoTile.svelte`, `PhotoViewer.svelte`, the in-app video player, the analyst timeline and the following
  cards (not by the share viewers, which receive burned copies); the e2e stubs `frontend/e2e/stubbed/library/{plate_text,calendar,tidy}_stub.py`,
  `frontend/e2e/stubbed/test_plate_text.py`, `frontend/e2e/fixtures/wire.py`, `frontend/e2e/audit/plate_text_views.py`.
- **Caller sweep:** `rg -n "plate_text/policy|policyController|PrivacyMode" frontend` is empty at the end.
- **Red first:** vitest for `RedactLayer` (one element per served box, the style drawn, pending placeholder, a video span
  shown only inside its times) and `PrivacyTable` (served choices only; revision conflict shows the served sentence);
  `npm run check`.
- **Owed:** browser check desktop + 430 px (coordinator's wave).

### PV11 `v8-pv-video-burn` (wave C): the segment-only video burn-in engine and job

- **Model, effort:** Opus, high (a new media engine whose mistakes leak pixels; GPU, containers and timestamps).
- **Start:** PV2 and PV8 merged (it reads PV2's `track_samples` and Q13, and PV8's table repository, `copy_for` and job
  modules).
- **Read first, and cite in the commit bodies:** section 4.11 and the section 2 rows on the burn-in: FFmpeg 8.1
  ffmpeg-formats (concat demuxer, segment muxer, mov/mp4 muxer `movflags`), ffmpeg-bitstream-filters
  (`h264_mp4toannexb`), ffmpeg (stream copy, `-ss`, `-frames`, `-fps_mode`), ffmpeg-codecs (NVENC), ffmpeg-filters
  (`crop`, `gblur`, `overlay`, `drawbox`, `sendcmd`, timeline editing), ffprobe; NVIDIA's FFmpeg guide for the Video
  Codec SDK 13.0; ITU-T H.264 7.3.1 and 7.4.1.2; ISO/IEC 14496-15 (AVC sample entries, length-prefixed samples).
- **Files:** new `src/domain/video_burn.py` (`frame_boxes`, `decide`, `BurnFallback`, `check_join`, `BURN_PAD_S`,
  `BURN_EDGE_GROW`, `BURN_SEGMENT_MAX_DIRTY`, `BURN_RECIPE`), new `src/domain/h264_nal.py`, new
  `src/services/privacy/video_burn/{__init__,probe,run,job}.py`; `src/services/library/video/ffmpeg.py` (`FFPROBE`, the
  probe argv, `concat_input_args`); `src/services/library/video/gpu_media.py` (`burn_args`);
  `src/config/job_kinds/privacy_redact.py`, `src/config/task_routes/privacy_redact.py`, `src/tasks/privacy_redact.py`
  (the `privacy_video_burn` kind, route and registration, beside PV8's); `src/services/privacy/outbound.py` (the `video`
  part: digest from Q13, ledger stamp, the byte-range check); `src/db/repos/outbound_copies.py` (Q18);
  `scripts/release/build_ffmpeg_base.sh` (keep `ffprobe` beside `ffmpeg`, with the reason) and `Dockerfile` (copy
  `ffprobe` next to the `ffmpeg` copy at line 569, and the comment at line 379); `scripts/datasets/_video_set_v_ffmpeg.py`
  and `_video_set_v_derive.py` (`dashcam_h264`, a 10-minute `dashcam_h264_long`, `open_gop_h264`, `vfr_h264`); new
  `tests/privacy/test_video_box_writers.py` (the guard of section 4.10).
- **Red first (offline):** `tests/domain/test_video_burn_frames.py` (a linearly moving box is covered at every frame;
  the time pad and the edge hold; no interpolation across a gap longer than two intervals; plate place mapped and grown);
  `tests/domain/test_video_burn_plan.py` (GOPs and dirty runs from synthetic packet lists; each row of the fallback table
  gives its reason, in the table's order; a stream with no dirty frame plans `copy`); `tests/domain/test_h264_nal.py`
  (length-prefixed walk, IDR found, a malformed length refused, parameter sets stripped); `tests/domain/test_video_burn_check.py`
  (a shifted `pts`, a backwards `dts`, a changed copied packet and a lost audio packet each fail the check);
  `tests/library/test_burn_argv.py` (inputs only through `input_args` and `concat_input_args`; a list naming a path
  outside the scratch folder is refused; `-map_metadata -1`, no data stream; NVENC arguments only from `gpu_media`, guard
  extended); `tests/privacy/test_video_burn_job.py` with a stubbed runner (segment path commits; a failed check falls back
  to `full` with `join_check_failed`; a changed digest or ledger stamp ends `superseded`; a re-delivered job reuses its
  checkpointed parts; no NVENC ends `failed(encoder_unavailable)`; nothing is committed before the check);
  `tests/privacy/test_video_box_writers.py`. **Pending wave run (GPU):** the five `tests/live/test_video_burn_*.py` files
  of section 4.11.
- **Checks:** ruff, mypy, hooks on touched files; `shellcheck` through the hooks on the build script.
- **Owed:** W8, W9, W10 (coordinator, GPU 0 or 1 through `oplock.sh`, after the `ffmpeg-base` rebuild and the video set
  V derive of the new clips).
- **Docs:** `docs-site/docs/developer-guide/redaction.mdx` (section "Video burn-in": the segment path, the fallback
  table, the verification and the speed bar).

### PV12 `v8-pv-outbound-zips` (wave D): burned photos and videos in share and library zips

- **Model, effort:** Sonnet, high (privacy surface).
- **Files:** `src/services/sharing/share_zip.py`, `src/services/library/zip_job.py`, `zip_writer.py`, `zip_export.py`
  (the start check and its 409), the print export writer [U: `rg -l library_print_export src/tasks src/services`],
  `src/domain/export_words.py` (the manifest count `video_redaction_pending`, the 409 sentence); whether the library zip
  packs videos today [U: `rg -n "media_kind" src/services/library/query.py src/db/repos/library_zip.py`]: either way the
  rule of section 4.12 replaces it.
- **Red first:** `tests/library/test_zip_redaction.py` (photo entries are the burned `full.jpg` when a redaction applies;
  a video entry follows the file rule; the start answers 409 `zip_redaction_pending` with `Retry-After` and starts the
  burns once; a video not ready at the job's start is left out and counted; no entry is ever unburned);
  `tests/sharing/test_share_zip_videos.py` (videos packed under the share rule; the download styles used).
- **Owed:** W5 (zips).
- **Docs:** `guides/library-albums-and-sharing.mdx` (one paragraph under its own heading, after PV13's sections).

### PV13 `v8-pv-share-video` (wave D): video in shares

- **Model, effort:** Sonnet, high (a new share surface).
- **Files:** new `src/services/sharing/videos.py` (`share_file`), new `src/routers/curation/sharing/_videos.py`,
  `src/routers/curation/sharing/link.py` and `recipient.py` (the nine routes of section 4.12), new
  `src/schemas/curation/shared_video.py`; `src/services/sharing/links.py` (`_chosen_photos` keeps videos),
  `partners.py`, the shared-album reads (Q19), `src/services/sharing/views.py` and the share item wire models
  (`media_kind`, `duration_s`, `picture_pending` from Q17); `src/routers/_access.py` (it lists every share route, lines
  324 and 339 [E]: the new routes beside them); `tests/curation/cross_project_leak/_route_bodies.py` (the new routes).
- **Red first:** `tests/sharing/test_share_video_file.py` (the three cases of the file rule; the file answer names the
  store key for the front; 409 when the named copy is not ready, of an older revision or of an older ledger stamp;
  `download_off`); `tests/sharing/test_share_lists_videos.py` (videos listed under the share rule; a hidden or trashed
  video is not; `picture_pending` true while a poster copy is pending); `tests/sharing/test_share_video_scope.py` (another
  share's video is the one 404); `tests/db/test_share_list_plans.py` gains the Q19 statements **pending wave run**.
- **Owed:** W11.
- **Docs:** `docs-site/docs/guides/library-albums-and-sharing.mdx` (shared videos; what a recipient receives under Blur
  and Hide: burned copies; the sampling limit).

### PV14 `v8-pv-ui-share-video` (wave E): share viewers play video and show pending items

- **Model, effort:** Sonnet, medium.
- **Files:** `frontend/src/routes/s/+page.svelte`, `frontend/src/routes/s/[slug]/+page.svelte`, the shared-album and
  partner screens [U: `rg -ln "api_sharingRecipient" frontend/src/routes frontend/src/lib/components`], new
  `frontend/src/lib/components/sharing/SharedVideo.svelte`, `frontend/src/lib/api_sharingRecipient.ts` and the link API
  module [U: `rg -ln "/s/" frontend/src/lib/api_*.ts`], `frontend/src/lib/test/fixtures/sharing.ts`, the share e2e stubs.
- **Red first:** vitest for `SharedVideo` (preparing shows the served words and asks again after `retry_after_s`;
  `failed` shows the served words and no player; the download button only when allowed) and for the grid
  (`picture_pending` draws the placeholder; a 409 picture answer draws it too); `npm run check`.
- **Owed:** W6 (share screens) and W11.

---

## 9. The coordinator's test round and owed rows

One wave after B (with B2): full offline suite, DB tier with every plan test of PV0 to PV6 and PV8, `--all-files`
pre-commit and pre-push, contracts check, docs check. One GPU window after C: the `ffmpeg-base` rebuild, the video set V
derive of PV11's clips, then W8, W9 and W10 in one sitting on one card. Frontend checks (`npm run check`, vitest, build),
the DB tier for Q19 and e2e run once in the wave after E, because the backend waves change wire types the frontend only
follows in waves C to E. Rows that need the stack, GPU or real data:

| Row | What | Data | Where |
|---|---|---|---|
| W2a | Today's `vehicles_sql` (`count`) first page at 1M plate boxes, 50k folds, as `op_app`: decides Q1's shape (section 4.5) | `tests/db/_plate_text_world.py` scaled | DB tier, while PV0 codes |
| W1 | A GPS dashcam clip (front) and its rear clip analysed with plates on: plates read per vehicle track, positions filled, the Plates panel and the analyst show them, a sighting opens at its time, the in-app redaction track covers faces and plates while playing | the owner's own dashcam clips (not committed, not named in docs) | GPU 1 via `oplock.sh`, `-p` test stack |
| W2 | Analyst queries at size: Q1 to Q5, Q10 plans and timings on 1M plate boxes | as W2a | DB tier |
| W3 | Look similarity calibration on plan 14's `video_track` vectors: share of same-car and different-car pairs above 0.80 to 0.95 on vehicle tracks from real drives; the default is set from it | owner's dashcam clips; public COCO vehicle crops as a negative set | GPU 1, after plan 14 TK11b |
| W4 | A staged follow: a second car follows for 15 min with turns; it is flagged; ordinary traffic on the same drive is not | owner question 7 (later) | GPU 1 |
| W5 | Faces and plates on Blur and on Hide: grid, viewer, poster and playback drawn covered in the app; a share's pictures (thumbnail, preview, full), its download and its zip, and a library zip carry burned-in pixels and no EXIF; the browser of a second account never receives an unburned share picture (network log); a pending copy shows the placeholder; a dataset export is unchanged | COCO images with faces and cars | e2e |
| W6 | Screens at desktop and 430 px: Privacy, Vehicles analyst (each tab), Following, Plates panel, a covered video playing in the app, a share with a pending item, a shared video playing | as W1, W5 | e2e, viewed |
| W7 | Timing of the follow-up per video, of the sweep per window and of 0081's refresh (owed, no lane claims a number) | W1 | coordinator |
| W8 | The burn-in verification of section 4.11: pixels, copied packets, A/V sync, fallbacks, resume | video set V (`phone_h264`, `phone_hevc`, `rot90`, `fps60`, PV11's `dashcam_h264`, `open_gop_h264`, `vfr_h264`) with synthetic track rows | GPU 0 or 1 via `oplock.sh`, `-p` test stack, `MEDIA_GPU_ID` set to that card |
| W9 | The speed bar of section 4.11 (registered there): segment path at most 0.35 of the full path on the 1-minute clip, at most 0.10 on the 10-minute clip, medians of 3 | `dashcam_h264`, `dashcam_h264_long`; `phone_h264` recorded with no bar | as W8, exclusive card for the timings |
| W10 | A joined `avc3` file plays through its junctions in Chromium, Firefox and WebKit; the registered rule of section 4.11 if one refuses | W8's outputs | e2e (Playwright), after W8 |
| W11 | Share video end to end: a link and a shared album with a video on Blur play the burned copy (preparing first, then ready), the download is burned, the share zip packs it; with Show and details `keep` the original plays; the network log holds no original byte while a redaction applies | video set V clip with seeded face rows | e2e, GPU 0 or 1 for the burn |

---

## 10. Verification: done when

1. No plate-named table exists (`privacy_policies` is the settings row); video plates are `region` still boxes with
   general readings; `rg -n "plate_text_policies" src` finds only migrations.
2. The Processing page shows Plates for photos and videos, on by default, governed by the one switch; new videos get
   plates with no other step; presets keep their names.
3. The Privacy table sets show/blur/hide per subject and surface, every one starting at Show; every surface obeys it; a
   covered surface never draws uncovered pixels; everything a share sends and every file that leaves is a burned copy,
   and a share item whose copy is not ready is a placeholder or a 409, never the original (W5, W11); dataset exports are
   unchanged.
4. The analyst lists, sorts and searches (exact, part, near, with look-alikes) photos and videos server-side; two different
   plates stay two entries; any sighting opens at its moment (W1, W6); map, together and nearby answer within the
   plan-test bounds (W2).
5. A staged follow is flagged with served reasons, late footage is swept, and a dismissed alert stays dismissed (W4 and
   the sweep tests).
6. Purge, retention and erasure remove video readings and plate alerts; re-analysis reads a video again; the offline
   guards and plan tests are green.
7. Docs pages listed in the cards exist and pass `check_docs_vs_code.py`.
8. Video burn-in re-encodes only the dirty GOPs of a matchable source, stream-copies the rest byte for byte, keeps
   A/V sync, and records a closed reason whenever it re-encodes the whole video (W8); it meets its registered speed bar
   or the miss is reported with its timings (W9); joined files play in the three browser engines (W10).
9. Shares play video and share and library zips pack videos under the rules of section 4.12 (W11).

---

## 11. Owner questions: answers of 12 Dec, and what is still open

| Question | Owner's answer | Where it lands |
|---|---|---|
| 1. Display defaults | Everything on: plate reading on, `following_enabled` on, every display action `show`; shares and exports keep their text switches as the gate | 4.2, 4.8 |
| 2. Videos and blur | Blur is a display and playback matter in the owner's own app: videos play with the blur drawn from served boxes, never refused; photos blur at display; never on workspace dataset exports. Narrowed by answer 9: what a share sends is burned in | 4.2, 4.9 |
| 3. Where faces on/off lives | Accepted as written (12 Dec, second answer): `faces_enabled` stays in the library settings; the privacy route shows it and the Privacy page sets it through `PATCH {L}/settings` (each row keeps its own revision) | 4.2, PV1, PV10 |
| 4. Look-alike characters | They improve search; applied to query and search keys; distinct stored plates stay distinct; the refold becomes a search-key refresh | 4.6, 7 |
| 5. Following defaults | Accepted: 10 min, 5 km, 3 sightings at 3 places, 2 turns, GPS video only | 4.8 |
| 6. Matching by look | Use the crop-space vectors; read plan 14's per-track store, plan none here | 4.3, 4.8 |
| 7. A staged test drive | Owner test row for later | W4 |
| 8. Live camera streams | No live feeds: a static post-analysis library | 0 |
| 9. Share pictures and the display-time blur | **Shares are burned in.** Anything sent to a person outside the owner's account is a server-made copy with the blur or cover baked in: share display pictures, share downloads, share zips. The owner's own viewing keeps display-time blur. Fail closed: a share picture whose copy is not ready is a placeholder or a 409 with a served reason, never the original | 3, 4.2, 4.10, PV8, PV12, PV13 |
| 10. Video in files that leave, and share video | **Video burn-in is in 0.8.0, with share video playback.** "I hope we do not have to re-transcode the whole video if it's just a segment that we can slice, blur and re-slice quickly." Segment-only burn-in on the GPU, full re-encode only where matching is impossible (recorded with a reason); a job on the GPU video worker; output keyed by video, privacy revision and box revision; verified frame by frame, by copied packets and by A/V sync; shares play video; zips pack burned videos; a registered speed bar | 4.11, 4.12, PV11 to PV14, W8 to W11 |
| 11. OCR and plates | 12 Dec: every model runs by default; switches act on future processing; copy text is whole-photo text, always stored and searchable; plate settings govern only the plate feature and display; burned-in share blur stays | plan 15b, lane PV0b, S1 to S11 |

Self-answered by this amendment (standards and the owner's earlier rules; no owner input needed): the burned copy keeps
the source resolution up to H.264 NVENC's limit and tone-maps HDR to SDR as every transcode does; a video copy carries no
metadata or GPS track, whatever the share's details choice, unless the original itself is sent (details `keep`, location
policy `store`, no redaction); the cache key holds the privacy revision as asked, so an edit of the privacy row that
changes no action (the retention days) makes shared items be burned again, which is rare and costs only time.

Still open (with a fail-closed default, so no lane waits on it):

1. **Video in the phone app's shared albums.** The phone app's shared-album routes serve pictures (burned under this
   plan, since they go through `_pictures`). No phone route serves a shared video, because the phone app has no player
   for it in this plan. Recommendation: leave it to the phone app's own plan, which adds the route through
   `src/services/sharing/videos.py:share_file` with no new rule; until then a shared video shows its burned poster there
   and does not play.

---

## 12. Sources

Code read at `6bef0dc7a3`, re-checked at `5071fba776` (section 1 gives each path). Plans:
`docs/design/v080_rust/13_video_stage_choice_plan.md` sections 3, 4.1, 4.8, 9 (question 9);
`docs/design/v080_rust/14_tracker_reid_plan.md` sections 0, 4.8 and cards TK11a, TK11b, TK9. Review:
the independent review of 12 Dec (private coordinator file). Documentation (each lane re-reads for the pinned version
and cites it): PostgreSQL 18 pg_trgm, fuzzystrmatch, string functions (`translate`), indexes on expressions, CREATE INDEX
(`CONCURRENTLY`), geometric functions and operators, GiST built-in operator classes, generated columns, row security,
ALTER TABLE, PL/pgSQL transaction management; PostGIS `ST_DWithin` (considered, not adopted); SciPy 1.18 `DisjointSet`;
NumPy 2.5 `matmul`; Pillow 13 `ImageFilter`, `ImageDraw`, `Image`; rapidfuzz 3.14 Levenshtein; SymSpell; MDN
`backdrop-filter` and `requestVideoFrameCallback`; Celery periodic tasks. Second amendment (12 Dec): FFmpeg 8.1
ffmpeg-formats (concat demuxer, segment muxer), ffmpeg-bitstream-filters (`h264_mp4toannexb`, `dump_extra`,
`h264_metadata`), ffmpeg (stream copy), ffmpeg-codecs (NVENC private options), ffmpeg-filters (`crop`, `gblur`,
`overlay`, `drawbox`, `sendcmd`, timeline editing), ffprobe (`-show_packets`, `-show_data_hash`); the FFmpeg wiki
"Concatenate"; NVIDIA's FFmpeg guide for Video Codec SDK 13.0; ITU-T H.264 (NAL unit types, IDR and parameter set
activation); ISO/IEC 14496-15 (`avc1` and `avc3` sample entries); MDN `HTMLMediaElement` `error` event and the codecs
parameter page; Playwright browsers. Code re-read at `8584f17d16` for it: `src/services/library/video/gpu_media.py`,
`ffmpeg.py`, `clip_job.py`, `transcode.py`; `src/config/job_kinds/library_video.py`, `library_video_clip.py`,
`library_render.py`; `src/config/queue.py`; the `media-transcode-worker` service of `docker-compose.yml`;
`src/domain/video_codec.py`, `video_keys.py`, `storage_keys.py`, `derived_keys.py`;
`src/routers/curation/sharing/_pictures.py`, `link.py`, `recipient.py`, `src/routers/curation/phone.py`,
`src/routers/_access.py`; `src/services/sharing/share_zip.py`, `links.py`, `partners.py`;
`src/services/library/zip_job.py`, `zip_export.py`; `src/core/store_response.py`; `src/services/erasure/files.py`,
`media.py`; `src/db/repos/jobs.py` (checkpoint); `scripts/release/build_ffmpeg_base.sh`; `Dockerfile`; video set V
(`scripts/datasets/video_set_v.py`, `_video_set_v_ffmpeg.py`). URLs in section 2.

---

## 13. Review resolution

| Item | Change | Where |
|---|---|---|
| B1 sweep misses late footage | Work list is the analysis ledger (`video_track_places`, `video_object_reads` rows `done` after the cursor `(updated_at, photo_key)`), index `ix_analysis_ledger_video_done`; red test for footage recorded before the cursor | 4.3 Ledger, 4.8 The sweep, Q12, PV6 |
| B2 default actions contradict today | Every action defaults to `show`; `text_served` keeps the share/export switches as the text gate; red test with `include_plate_text = true` | 4.2, PV0, PV7 |
| B3 plate text left in new tables | Alerts store no text (read from members); purge, retention (text alerts by `updated_at`, video due check) and erasure (`PLATE_TEXT_TABLES` + region rows + text alerts) cover every new table; memberless alerts deleted after photo erasure | 4.7, 4.8 Tables, PV1 |
| B4 still-box vectors without erasure | `still_box` target dropped; look matching reads plan 14's `video_track` store, which owns erasure and re-analysis | 3, 4.3 Vectors, 4.8 Look edges |
| B5 re-analysis cascades | New section: ledger rows forgotten in `reset_for_analysis` and `replace_still_boxes`; memberless alerts deleted, the rest recomputed by member merge; red tests | 4.4a, PV4a |
| B6 PV0 breaks stored choices | `plates` enters `VideoStage` and `ProcessingStage` in PV3 with the switch mechanism; PV4b starts after PV3 | 4.1, 8 PV3, PV4b |
| S1 presets read `custom` | Preset naming ignores switched stages; guard that presets stay distinct; moved expectations listed | 4.1, PV3 |
| S2 kept stills and sampling | `plates` keeps its own still per vehicle track (not in `NEEDS_KEPT_STILLS`); `video_following` feature; sampling limit stated in served help and docs | 4.1, 4.4, PV5 docs |
| S3 `faces_allowed` footprint | Counts corrected; `reanalyse.py` and the 13 test files in PV3; `stage_switches.switches` carries both inputs as sets to the sync functions | 1.2, 4.1, PV3 |
| S4 wrong names | `library_plates`; `PhotoDetail` (no faces GET route); `ix_media_tracks_span` and `ix_media_track_points_time` described correctly; erasure subject described as project-wide | 1.1, 1.2, 1.4, 4.7, 4.9 |
| S5 callers missing | Caller sweeps with `rg` zero checks in PV0, PV1, PV3, PV5, PV9, PV10, with the review's list split by owner | 8 |
| S6 registries | Catalogue, phone marks, refresh policy, table use, schema head and plan, leak sweep rows (PV0); route params (PV1, PV6); domain-neutral scan (PV9) | 8 PV0, PV1, PV6, PV9 |
| S7 dataset exports | Never blurred or stripped; `exports` = library zip, print export, share download and zip; test that dataset export output is unchanged | 4.2 Surfaces, 4.9, PV8 |
| S8 meaning of `hide`, analyst, faces purge | `hide` = opaque cover, both `blur` and `hide` drop overlays and text; analyst covered pixels with text kept (feature governs text); faces off does not purge, Purge faces linked | 4.2, 4.9, PV7, PV10 |
| S9 unstable alert key | No identity key; merge by shared member track (`UNIQUE (project_id, photo_key, track_no)`), state kept, several matches merged into the oldest; red tests | 4.8 Merge |
| S10 look matching at scale, camera path | Candidates capped at 3,000, one batch read (Q6v), one NumPy product; drives merge front and rear clips, one point per second | 4.8 Look edges, The camera's drives |
| S11 Q1 at scale | Budget 1 s first page at 1M; W2a measures today's query while PV0 codes and decides between aggregate sorts and fold-order paging (no migration either way) | 4.5, 9 W2a, PV5 start |
| S12 PV4 too large | Split into PV4a (samples, places, follow-up pass, re-analysis) and PV4b (best still, plates); unknowns resolved from code (cuts of a kept still via `face_source`, `detect_batch_multi` on bytes, superseded pick handling); GPU row is a PV4b output | 1.2, 4.4, PV4a, PV4b |
| S13 the refold | No refold: strict folds stay, look-alike keys only on the search side (`txt.lookalike_key`, expression index, search copy refresh as `op_text_owner` in chunks per `schema_0058`), exact downgrade from `box_state.text_fold`; word document untouched | 4.6, 7 |
| S14 scope | Kept per owner: following rule, known vehicles, turns. Dropped: workspace Groups timeline and map, Groups routes and sort changes, the new vector target | 3, 4.5, 5 |
| S15 RAW/HEIC, EXIF, motion clips | Burn-in from the whole frame the engine makes (never the original) as JPEG without EXIF (amended by O9: whole frame rather than the largest rendition, so share `full` and downloads are burned too); motion clips and storyboards not served on a non-`show` surface; in-app video previews play with the redaction track; share video comes from burned copies (O10) | 4.2 Video, 4.9, 4.10 |
| S16 lane overlaps | Hotspot owner table; registrations placed so wave B lanes never edit the same list; PV4b and PV7 start conditions; docs page owners, including the `v8-release-docs` lane's pages | 8 |
| O9 shares burned in (owner answer 9) | Everything a share sends is a burned copy: table `outbound_copies` keyed by item, privacy revision, styles and box revision; files under the `exports` kind; serving through `_pictures.send_picture`/`send_download` answers 409 `redaction_pending` (never the original, the `keep` download included); invalidation by key; sweep; erasure entry; share viewers draw nothing; PV8 moves to wave B2 and grows the picture half; PV7 keeps only the text gate and the in-app analyst | 0, 3, 4.2, 4.7, 4.9, 4.10, Q14 to Q17, PV0, PV7, PV8 |
| O10 video burn-in and share video (owner answer 10) | Segment-only burn-in (split by the segment muxer at IDRs, dirty GOPs burned on NVDEC/NVENC with the source's parameters, concat demuxer over the job's own parts, `avc3` with in-band parameter sets), closed fallback list for full re-encode, per-frame boxes interpolated and padded in time, job `privacy_video_burn` on the `media_transcode` worker with idempotency and resume, keyed copy in the store, post-check before commit, verification and speed bar registered; share video routes and file rule; videos in share and library zips | 2, 3, 4.11, 4.12, Q18, Q19, PV11 to PV14, W8 to W11 |
| O3 faces on/off (owner answer 3) | Accepted as written; no change | 4.2, 11 |

---

## 14. Pending after 0.8.0: the following lane cards (F10, F11)

Written for the 0.8.0 finish in plan 23 on 14 Dec 2026 at `7df2d2306e` and moved here unchanged the same day when the
owner held following (plan 21, OQ11). When following is picked up: re-check every name with `rg` (they were read at
`7df2d2306e`), take the next free migration revision, rebase the files the cards own on the release that picks them up
(F10 owned `scripts/codegen/export_api_contracts.py`, `src/routers/curation/__init__.py` and
`src/services/library/settings.py`, which other lanes may have changed since), and run the owner's staged follow drive
(W4) together with W1, W3 and W7 before the feature ships. The lane rules of plan 23 section 2 apply.

### 14.1 F10 Vehicle following: the rule, the sweep, routes and settings [PV6 and PV7's following half, `vf-following`] (Sonnet, effort high; Opus review before merge: new job, privacy, rule)

Design: [15_plates_vehicles_privacy_plan.md](15_plates_vehicles_privacy_plan.md)
section 4.8 (tables, the rule, the camera's drives, look edges at scale, the sweep, the merge, routes) and card PV6;
the redaction of alert covers and members from card PV7. The tables `following_alerts`, `following_alert_sightings`
and `following_known` exist (migration `0082_privacy_and_video_reads`, models in `src/db/models/following.py`), with
`ix_following_alerts_recent`, `ix_following_alerts_open`, `ix_following_alerts_text`, `ix_analysis_ledger_video_done`
and `ix_video_object_tracks_seen` (`(project_id, start_utc, photo_key, track_no) WHERE start_utc IS NOT NULL`) [E,
`engine/crates/op_db/schema/head.sql`]. Only `ix_video_still_boxes_parent`, which plan 15's Q6 also names, is not in
`head.sql` [E]: the lane writes Q6, reads its plan, and adds that index in a migration (next free revision) only if the
plan test needs it. It never re-adds an index that exists.

- **Files it owns:** new `src/domain/following.py`, `src/domain/following_words.py`; `src/db/repos/following_alerts.py`
  (Q6 to Q8, Q12, the merge, known; beside `delete_memberless_alerts`); `src/db/repos/video_track_vectors.py` (the
  batch reader Q6v); new `src/services/library/following/{sweep,alerts,drives}.py`; new
  `src/services/periodic/following_tick.py`; `src/tasks/periodic.py`, `src/tasks/beat_schedule.py`,
  `src/config/task_routes/periodic.py` (the tick, queue `periodic`); new `src/config/job_kinds/library_following.py`,
  new `src/tasks/library_following.py`, new `src/config/task_routes/library_following.py` (the sweep task routed to
  `TaskQueues.JOBS`, consumed by `jobs-worker` in every layout; the lane checks the queue lists of
  `docker-compose.yml`, `docker-compose.home.yml` and `deploy/helm/openprocessor/templates/workers.yaml` and changes
  none unless one lacks `jobs`), `src/tasks/app.py`, `src/config/job_kinds/__init__.py`,
  `src/config/task_routes/__init__.py`; `scripts/codegen/export_api_contracts.py` (`LIBRARY_MODEL_MODULES` gains the
  new schema module, so `contracts/ts/libraryWire.ts` carries the following types for F11); new `src/routers/curation/library_following.py`,
  `src/routers/curation/__init__.py` (one import line); new `src/schemas/curation/library_following.py`;
  `src/services/library/settings.py` (the `following_*` keys, bounds in `_checked`, the machine key
  `following_swept_to`); `src/schemas/curation/library_create.py` (`LibrarySettings`, `LibrarySettingsPatch`);
  `tests/curation/cross_project_leak/_route_bodies.py` (`alert_id`); the registries a new route and job touch
  [U: `src/db/table_use.py` writer names, the endpoint catalogue, the access table in `src/routers/_access.py`];
  the migration if Q6 needs one; `contracts/`; `docs-site/docs/guides/following.mdx` (new) and its entry in
  `docs-site/sidebars.ts`.
- **Names:** settings `following_enabled`, `following_min_minutes`, `following_min_km`, `following_min_episodes`,
  `following_episode_gap_s`, `following_min_places`, `following_place_separation_m`, `following_min_turns`,
  `following_look_similarity`, `following_text_max_edits`, `following_window_minutes`; job
  `library_following_sweep`, exclusive group `library_following`; `VEHICLE_CLASSES` (`src/config/library_plates.py`);
  `scipy.cluster.hierarchy.DisjointSet` (SciPy is pinned in `requirements.txt`); routes `GET {L}/following`,
  `GET {L}/following/{alert_id}`, `PUT {L}/following/{alert_id}/review`, `GET {L}/following/known`,
  `PUT {L}/following/known/{vehicle_id}`, `DELETE {L}/following/known/{vehicle_id}`; wire `FollowingAlert`;
  `delete_memberless_alerts`, `VehicleSighting`.
- **Read first and cite:** Celery beat docs (https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html); SciPy
  `DisjointSet` (https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.DisjointSet.html); the
  rapidfuzz `Levenshtein.distance` docs; NumPy `matmul` docs (the one 3,000 x 3,000 similarity product); PostgreSQL
  docs on keyset paging (https://www.postgresql.org/docs/18/queries-limit.html).
- **Red first:** plan 15 card PV6's `tests/domain/test_following.py` list (staged synthetic drive flagged; highway
  neighbour without turns flagged only at `following_min_turns = 0`; two confident different plates never merge;
  `ABD123` and `AB0123` both confident stay apart; a one-edit misread merges; a look-only group gets the look sentence;
  a known plate never flags; front and rear clips form one drive and `path_m` counts each second once);
  `tests/library/test_following_sweep.py` (late footage before the cursor is swept; plates read later re-sweep; a
  dismissed alert stays dismissed when it grows; two sweeps give one alert; memberless alerts deleted; window split
  above 20k tracks; look candidates capped at 3,000 and counted); redaction: an alert's cover and members follow the
  in-app privacy action (no text while plates are hidden; `text` and `vehicle_id` null for a look alert);
  `tests/db/test_following_plans.py` (Q6, Q6v, Q7, Q8, Q12) **pending wave run**. Synthetic data is right here: the rule
  is geometry and counting; the quality claim is row W3.
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, hooks on touched files.
- **Standards:** the sweep is a Celery job on its routed queue (no `queue=` on the decorator), one transaction per
  window, the cursor advanced after the write; settings bounded; a person's review state is never overwritten by the
  sweep (lock rule); keyset lists; no per-track query (one statement per window, one matrix product).
- **Done when:** tests green; the Opus review has no blocking finding.
- **Pending wave run:** the DB plan tests; W1 (a GPS dashcam clip pair with plates on, owner's own clips, not
  committed); W3 (look-similarity calibration on real vehicle tracks; the default `following_look_similarity` is set
  from it); W7 timings. W4 (the owner's staged follow drive) comes first: following ships with it (plan 21, OQ11).

### 14.2 F11 Vehicle following screen and settings section [PV9's following half, `vf-ui`] (Sonnet, effort medium; after F10 merges)

- **Files it owns:** a Following screen in the library sidebar, a new route beside the vehicles analyst screen
  `frontend/src/routes/p/[project]/library/vehicles/+page.svelte` [U: the lane finds the sidebar list from that
  route's entry]: alert cards (cover, plate or "looks like", the
  served `why` sentences, span, distance), the detail with the drive's path and sightings (reusing
  `frontend/src/lib/components/library/vehicles/VehicleMap.svelte`), Dismiss and
  "Known vehicle" actions; the settings section for the thresholds in library Settings [U: beside the other library
  settings sections]; the client calls; vitest and stubbed e2e tests.
- **Rules:** types from `contracts/ts/libraryWire.ts` (F10 adds them); served words and served bounds only; Lucide
  icons, no emoji; `frontend/src/lib/components/privacy/RedactLayer.svelte` draws the served `redact` boxes on covers as on every other surface.
- **Red first:** the list pages by the served cursor; Dismiss sends `expected` and shows the 409 sentence on a race;
  a look alert shows no plate text; the settings form refuses out-of-bounds values with the server's words.
- **Light checks:** `npm run check`, lint, vitest on touched files, the stubbed e2e files it adds.
- **Pending wave run:** plan 15 row W6 (screens at desktop and 430 px, viewed) for Following.

## 15. Open: outbound covers are off in 0.8.0, burn quality misses to fix before they return

`OUTBOUND_COVERS_ENABLED` is `False` in `src/domain/redaction.py` (owner decision 13 Dec 2026, reconfirmed 18 Dec:
keep it disabled, no fixing in 0.8.0). The round tier `py-live-burn` (the video burn-in tests, marker `live_burn`)
depends on that flag (`feature:outbound-covers` in `scripts/test/tiers.toml`): while it is off the round reports it NOT
RUN with the reason and the verdict lists it as `EXCLUDED`; the tests are unchanged and run again the moment the flag
is `True`.

Measured in round RR12 (`artifacts_local/rounds/v080-RR12/py-live-burn.log`): 22 of 26 burn tests failed on real
quality bars. The release that turns the feature on fixes these first:

- cover deviation: `cover_max_dev` 5 against a bar of 3;
- picture quality: `psnr_min` 33.8 against a bar of at least 35;
- blur not strong enough: `blur_kept_max` 0.68 against a bar of at most 0.2;
- one `unsupported_input` `BurnRunError` (a source the burn refuses).

Done when `py-live-burn` passes with the flag on and the exclusion is removed with the flag.

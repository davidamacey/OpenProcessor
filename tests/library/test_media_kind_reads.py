"""Every statement that lists photos has a rule for videos (chapter 14, INTERFACE fact 17; lane L-VI1c).

A video is one ``photos`` row (``media_kind = 'video'``). A statement that reads ``photos`` or ``photo_state``
therefore sees videos unless it says otherwise, and a work list that hands a video's file to the photo engine
records failures for ever. So each statement of ``src/db/repos`` and ``src/db/queries`` is classified here, with a one-line reason:

* ``photo_only``: the statement is a work list or a read of the still-picture path and keeps
  ``media_kind = 'photo'`` (this test reads the statement's own text for it);
* ``both``: it serves photos and videos alike, on purpose (a library list, a read by key, a purge, an erasure);
* ``video_aware``: another lane owns what it says about videos (the reason names the lane).

The scan fails on a statement over ``photos`` or ``photo_state`` that is not listed, on a listed one that no
longer exists, and on a ``photo_only`` one that lost its predicate. The statements chapters 11 to 13 add are
classified here at the ``int/ch14`` cut.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from _scan import parsed, sources, text as source_text


ROOT = Path(__file__).resolve().parents[2]
SCANNED = ('src/db/repos', 'src/db/queries')

#: A statement reads ``photos`` or ``photo_state``: SQL text, or an ORM ``select``/``join`` over their classes.
_SQL = re.compile(
    r"(?i)\b(?:from|join)\s+(?:public\.)?(?:photos|photo_state)\b|['\"](?:photos|photo_state) [a-z]{1,3}['\"]"
)
_ORM = re.compile(
    r'\bselect\([^)]*\b(?:Photo|PhotoState)\b|\.(?:outer)?join\(\s*(?:Photo|PhotoState)\b'
    r'|\bselect\(\s*\n?\s*(?:Photo|PhotoState)\b'
)
#: What a ``photo_only`` statement carries, in SQL or as an ORM expression.
_STILLS_ONLY = re.compile(r"media_kind\s*(?:=|==)\s*['\"]photo['\"]")

KINDS = ('photo_only', 'both', 'video_aware')

MEDIA_KIND_READS: dict[tuple[str, str], tuple[str, str]] = {}
#: ``photo_only`` statements whose predicate sits in a sibling unit of the same module (the unit named).
PREDICATE_IN: dict[tuple[str, str], str] = {}


def _put(path: str, kind: str, reason: str, *units: str) -> None:
    for unit in units:
        key = (path, unit)
        assert key not in MEDIA_KIND_READS, f'{key} is listed twice'
        MEDIA_KIND_READS[key] = (kind, reason)


def _repo(name: str) -> str:
    return f'src/db/repos/{name}.py'


def _query(name: str) -> str:
    return f'src/db/queries/{name}.py'


# --- photo_only: the work lists and reads of the still-picture path -----------------------------------------------

_put(
    _repo('analysers'),
    'photo_only',
    'the work list of an analyzer kind: a video has its own analysis job, never the photo engine (fact 17)',
    '_OPEN_OF_IMAGES',
    '_WORK_LIST',
    '_WORK_LIST_DETECTED',
    'newest_waiting_sql',
    '_RUN_WITHOUT_LEDGER',
)
_put(
    _repo('library_plate_estimate'),
    'photo_only',
    'the turn-on estimate counts the still photos the library plate pass would read: it reads photos only',
    'PHOTOS_WITH_VEHICLES_SQL',
)
_put(
    _repo('path_repair'),
    'photo_only',
    'the same-path repair lists still photos at one key: a video is refreshed by the metadata scan, never here',
    'GROUPS_SQL',
)
_put(
    _repo('rerun_reads'),
    'photo_only',
    'the re-run lists of the photo engine (by image id, every photo, by ledger state)',
    'photos_by_image_ids',
    'photos_page',
    'photos_in_ledger_states',
    'NOT_RUN_PAGE',
    'STAGE_OFF_PAGE',
)
_put(
    _repo('reindex_reads'),
    'photo_only',
    'the frame-space re-index embeds a still from its file; a video poster vector comes from its analysis',
    '_FRAME_SELECT',
)
PREDICATE_IN[(_repo('reindex_reads'), '_FRAME_SELECT')] = '_FRAME_STILL'
_put(
    _repo('region_eval_reads'),
    'photo_only',
    'the frames a region evaluation runs the detector on are stills',
    'frames_statement',
)
_put(
    _repo('face_regions'),
    'photo_only',
    'the face-region backfill lists the stills the photo engine has not read for faces',
    'PHOTOS_PAGE',
)
_put(
    _repo('photo_machine_captions'),
    'photo_only',
    'the caption job lists the present stills with no machine caption yet; a video is captioned by its own job (video_captions)',
    '_ELIGIBLE',
)
_put(
    _repo('combine_reads'),
    'photo_only',
    'a combine copies a photo with its items and vectors; a video row has frames and tracks it does not copy',
    'source_photos_statement',
    'source_photos_of_keys_statement',
)
_put(
    _repo('export_reads'),
    'photo_only',
    'a negative frame of a training export is a still',
    '_NEGATIVE_FRAMES',
)
_put(
    _repo('ingest_sources'),
    'photo_only',
    "the settle read of an ingest run's stills (the same list as run_photos_without_ledger)",
    '_STORED_BY_RUN',
)
_put(
    _repo('near_dup'),
    'photo_only',
    'near-duplicate stacks and bursts are for stills; a video gets no pending mark (fact 15)',
    'without_vector_sql',
)
_put(
    _repo('library_edited_copies'),
    'photo_only',
    'an edited copy pairs two stills of one camera; a video of the same minute is not its original',
    'EDIT_KEYS_SQL',
    'CANDIDATES_SQL',
)
_put(
    _repo('library_raw_pairs'),
    'photo_only',
    'a RAW and its JPEG are two stills of one shot; a video of the same second is neither',
    'RAW_KEYS_SQL',
    'CANDIDATES_SQL',
    'FACTS_SQL',
)
_put(
    _repo('library_culling'),
    'photo_only',
    'the blur cull is a pick-and-reject pass over stills; a video poster sharpness is not a still blur',
    'blurry_page',
)

_put(
    _repo('print_documents'),
    'photo_only',
    'a printed book, calendar or print places stills; a video cannot fill a photo slot (chapters 12 and 14 joined)',
    'CANDIDATES_SQL_HEAD',
)

# --- both, the statements of chapters 11 and 16 (classified at the line join) -------------------------------------

_put(
    _repo('library_view_reads'),
    'both',
    'whether the library holds a locked, hidden or trashed photo: a video is one of them as much as a still (SQC2a, moved from exclusion_filters)',
    '_ANY_LOCKED',
    '_ANY_UNLISTED',
)
_put(
    _repo('library_timeline_reads'),
    'both',
    'the largest photo key of the library is the watermark of a selection: a video is a key like a still (SQC2a, moved from query.py)',
    '_MAX_PHOTO_KEY',
)
_put(
    _repo('camera_clocks'),
    'both',
    "a camera body's clock is off for the videos it took as much as for its stills (plan 17 card CQ12)",
    '_OWN_TIME',
    '_PHOTO',
    '_TIMES',
)
_put(
    _repo('backup_databases'),
    'both',
    "a backup copies and checks every stored original, a video's file as much as a photo's (chapter 11)",
    'ORIGINALS_AFTER_SQL',
    'SAMPLE_ORIGINALS_SQL',
)
_put(
    _repo('backup_runs'),
    'both',
    "the manifest and the presence check of a backup cover every stored original, a video's too (chapter 11)",
    'KEYS_HELD_SQL',
    'ORIGINALS_SQL',
)
_put(
    _repo('backup_rules'),
    'both',
    'a rule hides a video as it hides a photo, so a restore keeps both away',
    'covered_photo_pages',
)
_put(
    _repo('phone_devices'),
    'both',
    'a phone backs up its videos as well as its photos: the presence and verify reads take either (chapter 16)',
    'PRESENT_SQL',
    'VERIFY_SQL',
    'VERIFY_MEMBERS_SQL',
)
_put(
    _repo('phone_sync'),
    'both',
    'the phone feed serves a video as a photo line with media `video` (chapter 16): its marks, its extras and '
    'the rule-change cover read take either',
    'MARK_PHOTOS',
    'S10_COVERED',
    'S2_EXTRAS',
)

# --- both, the statements of chapter 13 (classified at the line join) --------------------------------------------

_put(
    _repo('gallery_state'),
    'both',
    "a person's photo count reads the photos that hold the person's faces; a video's faces are in its tracks, "
    'never in `faces`, so the count is the same for either kind (chapter 13 adds the locked-folder rule)',
    '_RECOUNT',
    '_RECOUNT_ALL',
    '_RECOUNT_OF_PHOTOS',
)
_put(
    _repo('library_people_reads'),
    'both',
    'whether a person is only in the locked folder, over the photos that hold their faces (chapter 13)',
    'ONLY_IN_LOCKED_SQL',
)
_put(
    _repo('library_photo_reads'),
    'both',
    'a presence probe by image id outside the locked folder (chapter 13): a video is found as a photo is',
    'IMAGE_PRESENT_UNLOCKED_SQL',
)
_put(
    _repo('photo_reads'),
    'both',
    "the columns of a photo read by key, with its locked flag (chapter 13): a video's row answers too",
    '_PHOTO_COLUMNS',
)
_put(
    _repo('photo_reads'),
    'both',
    'a few photos by public id for the compare view (plan 17 section 5): the row carries `media_kind`, and the '
    'service refuses a video',
    'PHOTO_SOURCES_SQL',
)
_put(
    _repo('photo_reads'),
    'both',
    "the photos of a batch of burned copies by key (plan 15 card PV8): a video's poster is copied as a photo is",
    'PHOTO_SOURCES_BY_KEY_SQL',
)
_put(
    _repo('outbound_copies'),
    'both',
    'the sweep of burned copies made under an older privacy revision or left unused (plan 15 card PV8): a '
    "video's poster copy is swept as a photo's is",
    'OLDER_REVISION_SQL',
    'IDLE_SQL',
)
_put(
    _repo('absent_analysis'),
    'photo_only',
    'the photos an analysis never ran on, for the expressions and focus backfills (plan 17 card CQ7): a video '
    'has its own analysis job, never the photo engine',
    '_page',
)
_put(
    _repo('face_scores'),
    'both',
    'the stored still faces of a backfill chunk (plan 17 card CQ7): the keys come from the photo-only page and a '
    "video frame's face is left out by `video_frame_key IS NULL`",
    'STORED_FACES',
)
_put(
    _repo('library_compare_reads'),
    'both',
    "the folded time and the signals of the compare view's photos, read by their keys after the photo read "
    'has refused a video',
    'COMPARE_STATE_SQL',
)

# --- video_aware: another lane owns what the statement says about videos ------------------------------------------

_put(
    _repo('library_tiles'),
    'video_aware',
    'L-VI1a: the tile carries media_kind, the duration and the preview (W14b names)',
    'TILES_SQL',
)
_put(
    _repo('video_reanalysis_reads'),
    'video_aware',
    'L-VI2, plan 13 VC6: the re-analysis reads the videos only (the library_videos row is the table each statement starts from '
    'or joins by its unique photo key); the photos row gives the public id',
    '_CHOICES_OF',
    '_MISSING_STAGE',
    '_REOPEN',
)
_put(
    _repo('video_dispatch_reads'),
    'video_aware',
    'L-VI2: the analysis work lists and counts read the videos only (the media kind of the state row or the '
    "video row's own join), the nightly check's lists (analyzed videos to refuse again or to analyze again, by "
    "the library_videos row), and a video's analysis facts",
    'FRESH_SQL',
    'BACKLOG_SQL',
    'UNDATED_SQL',
    'REFUSABLE_DONE_SQL',
    'OUTDATED_SQL',
    'COUNTS_SQL',
    'ANALYSIS_SQL',
)
_put(
    _repo('video_plate_reads'),
    'video_aware',
    "the video follow-up pass reads one video's vehicle tracks by the tracks' photo key (a key the pass took from "
    'the analyzed videos of library_videos); the photos row gives the video public id the plate cuts are filed under '
    '(L-PV4B)',
    '_VEHICLES',
)
_put(
    _repo('video_prepare_reads'),
    'video_aware',
    'L-TP: the lists of the videos the app is about to show, and the nightly list of analyzed videos with no '
    'storyboard, join library_videos, so a photo is never listed',
    'TODAYS_PICK_SQL',
    'BEST_HIGHLIGHTS_SQL',
    'OUTDATED_STORYBOARD_SQL',
)
_put(
    _repo('video_still_reads'),
    'video_aware',
    "lane L-VC7 (plan 13 VC7): a send reads the kept stills of the selected videos (the frame rows of the video's photo key; "
    'the photos row gives the video public id), and splits the videos from the photos among the keys of a selection '
    "by the media kind it asks for ('video')",
    '_STILLS',
    '_VIDEOS_AMONG',
)
_put(
    _repo('video_prepare_reads'),
    'photo_only',
    "F2a: the clips of today's Live photos: a still with a stored clip, never a video (media_kind = 'photo')",
    'TODAYS_LIVE_SQL',
)
_put(
    _repo('video_frames'),
    'video_aware',
    'L-VI2: the analysis job reads a registered video through its library_videos row',
    '_FACTS',
)
_put(
    _repo('library_photo_reads'),
    'video_aware',
    'L-VI1a: PhotoDetail.media_kind (W14b) is read here',
    'BASE_SQL',
)
_put(
    _repo('library_photo_reads'),
    'photo_only',
    "the face coverage counts the open ledger rows of photos only: a video's rows wait for the video analysis, "
    'which the jobs page counts apart (video_backlog)',
    'LEDGER_OPEN_SQL',
)
# --- video_aware, the share statements of chapter 15: the share rule is the photo-only predicate ----------------

_put(
    _repo('share_reads'),
    'video_aware',
    'ch15, lane L-PV13: the caller binds the share rule: eligibility.media_where (photos and videos) for the '
    "share lists and video routes, eligibility.shared_where (last conjunct PHOTO_ONLY, s.media_kind = 'photo') for "
    'the surfaces that serve photos only',
    '_LINK_PAGE',
    '_LINK_COUNT',
    '_NOT_SHARED',
    '_PHOTO_IN_SHARE',
)
_put(
    _repo('person_links'),
    'video_aware',
    'ch15: the persons and the cover photo of an album share read under the share rule (shared_where), whose '
    "last conjunct is PHOTO_ONLY, s.media_kind = 'photo'",
    '_IN_ALBUMS',
    '_PHOTO_OF',
)
_put(
    _repo('person_links'),
    'video_aware',
    'ch15: the persons and the cover photo of a partner share (the whole library) read under the share rule '
    "(shared_where), whose last conjunct is PHOTO_ONLY, s.media_kind = 'photo'",
    '_IN_LIBRARY',
    '_PHOTO_OF_IN_LIBRARY',
)
_put(
    _repo('album_shares'),
    'video_aware',
    'ch15: the album members a person may take out are those that pass the share rule (shared_where, PHOTO_ONLY '
    'included): a video is never shown in a share, so it is never removed through one',
    '_REMOVABLE',
)
_put(
    _repo('share_activity'),
    'video_aware',
    'ch15: a comment, a like or an added-photos line about a photo reads only while the photo passes the share '
    "rule (shared_where, PHOTO_ONLY included): a share's activity names no video",
    '_ACTIVITY',
    '_ADDED',
)
_put(
    _repo('share_links'),
    'video_aware',
    'ch15: the counts of a link or an album share, and how many photos are still shared, are counted under the '
    "share rule (shared_where), whose last conjunct is PHOTO_ONLY, s.media_kind = 'photo'",
    '_ALBUM_COUNTS',
    '_PHOTO_COUNTS',
    '_STILL_SHARED',
)
_put(
    _query('library_filter/exclusions'),
    'video_aware',
    'ch15: the candidates of the months a partner share leaves out are the rule-covered photos, the open face '
    'work and every video, on purpose: the caller keeps the ones the share rule fails (media_where for a partner '
    'share, which serves videos: a video passes it and is not left out)',
    'shared_left_out_keys_sql',
)
_put(
    _repo('notifications'),
    'video_aware',
    "ch15: the count of an album's photos and videos that pass the share rule: the caller passes where_media (no "
    'PHOTO_ONLY), so a video in the digest counts',
    'count_shared',
)
_put(
    _repo('share_reads'),
    'both',
    "a read by the photo's key after the share rule let it through (the tile facts, the file name): the key "
    'names one row, a photo or a video',
    '_FILE_NAME',
    '_TILES',
)

_put(
    _repo('photo_state'),
    'video_aware',
    'B14: the fold input carries photos.media_kind into photo_state',
    '_inputs',
)
_put(
    _repo('vector_search'),
    'video_aware',
    'B14: a video frame space is searched where the video is not in the trash',
    '_VIDEO_FRAME_FROM',
)
_put(
    _repo('vector_search'),
    'video_aware',
    'B14: a video track space is searched where the video is not in the trash',
    '_VIDEO_TRACK_FROM',
)
_put(
    _repo('video_track_vectors'),
    'video_aware',
    'B14: the nearest tracks are those of videos that are not in the trash',
    'nearest_sql',
)
_put(
    _repo('erasure'),
    'video_aware',
    'L-VP: the faces that share a track with an erased exemplar are read through video_face_tracks, so only a video',
    '_TRACK_MATES',
)
_put(
    _repo('person_faces'),
    'video_aware',
    'L-VP: the pending face-grouping list leaves out a video whose face tracks are not yet made',
    '_PENDING',
)
_put(
    _repo('video_captions'),
    'video_aware',
    "L-VC: the wire ids of the videos among a set of keys: the statement keeps media_kind = 'video'",
    'IMAGE_IDS_SQL',
)
_put(
    _repo('video_moment_reads'),
    'video_aware',
    "L-VSR: the moment search keeps a candidate video by a primary-key probe of its state row, over the library's filter",
    'keeps',
)
_put(
    _repo('video_transcripts'),
    'video_aware',
    'L-OT: the transcript sweeps and the job read the videos only, through their library_videos row',
    '_VIDEO',
    'WAITING_SQL',
    'TO_SEND_SQL',
    'UNSENT_BELOW_SQL',
    'TO_RETRY_SQL',
    'HELD_SQL',
    'TO_REFRESH_SQL',
)
_put(
    _repo('photo_refresh'),
    'video_aware',
    'L-VI1a: a refresh re-reads by primary key the photos it resolved and locked; the path rule refused videos before',
    'reread_statement',
)
_put(
    _repo('library_files'),
    'video_aware',
    'L-VI1a: the scan registers videos through the photo writer and reads the stored files by key',
    'stored_at_keys_statement',
    'photos_after',
)
_put(
    _repo('library_trash'),
    'video_aware',
    'L-VI1b: the trash list and its expiry serve videos with the photos (V16)',
    'trashed_at_of',
    '_COUNTS',
    '_EXPIRED',
)
_put(
    _repo('library_statistics'),
    'video_aware',
    'L-VI1b and L-ST: the statistics count video files and their bytes (V15)',
    'PHOTO_BYTES_SQL',
    'ADDED_DAYS_SQL',
)

_put(
    _repo('library_storage_use'),
    'both',
    'L-ST: the storage bars count the originals of photos and videos apart, by the media kind itself',
    'ORIGINALS_SQL',
)

_VIDEO_OF_PHOTO = (
    'L-VI1b: a video is its photo row; this read takes its trash and kind from the state row'
)
_put(
    _repo('library_cleanup'),
    'video_aware',
    "L-VI1b: the large-video list of the cleanup page reads a video's trash from its photo",
    '_VIDEOS',
)
_put(
    _repo('library_media_trash'),
    'video_aware',
    'L-VI1b: the trash counts and the video choice of a trash action key a video by media_kind on its photo',
    '_COUNTS',
    '_VIDEO_KEYS',
)
_put(
    _repo('library_metadata'),
    'video_aware',
    "L-VI1b: the covering track of a time and a track's span skip the tracks of a trashed video (its photo state)",
    '_COVERING_TRACK',
    '_TRACK_SPAN',
)
_put(
    _repo('library_photo_reads'),
    'video_aware',
    'L-VI1b: the photo page counts the videos and tracks it can show beside the photo, by their photo state',
    'TRACK_SQL',
    'VIDEO_TRACK_SQL',
)
_put(
    _repo('library_report'),
    'video_aware',
    'L-VI1b: the capture report counts the tracks and the video cameras of videos that are not trashed',
    '_TRACKS',
    '_VIDEO_COLUMNS',
)
_put(
    _repo('library_statistics'),
    'video_aware',
    'L-VI1b: the statistics count the videos and their bytes, and the videos shown, from the photo state (V15)',
    'SHOWN_VIDEOS_SQL',
    'VIDEOS_SQL',
)
_put(
    _repo('library_track_reads'),
    'video_aware',
    _VIDEO_OF_PHOTO + " (the map's tracks and the videos list)",
    'LOCATED_TRACKS',
    '_JOIN_VIDEO',
    'video_total',
    'videos_page',
)
_put(
    _repo('library_video_reads'),
    'video_aware',
    _VIDEO_OF_PHOTO
    + ' (the one resolver of a video by its image id, and the videos along a track)',
    'video_by_image_id',
    'videos_along',
    'videos_along_total',
)
_put(
    _repo('photo_reads'),
    'video_aware',
    'L-VI1a: the media kind of a pinned set of photos, read by their primary keys',
    'pin_media_kinds',
)
_put(
    _repo('video_playables'),
    'both',
    'F2a: a prepared copy belongs to a photo: a video, or a Live still with a stored clip (motion_clips); the '
    'statement answers for both and for no other photo',
    '_FOLDER_ROW',
    '_VIEW_BY_PHOTO',
    '_WITHOUT_ROW',
)
_put(
    _repo('playable_sources'),
    'both',
    "F2a: the source of a copy is a video's file or a Live still's clip, the two arms of one read by photo key",
    'JOB_SOURCE_SQL',
)

# --- both: the statement serves photos and videos on purpose ------------------------------------------------------

_LIBRARY_LIST = 'a library list over photo_state: a video is a row of it, its tile says media_kind'
_put(
    _query('library_filter/__init__'),
    'both',
    _LIBRARY_LIST + '; the media_kind term narrows it',
    'facet_sql',
    '_count_and_cover',
    'page_sql',
    'row_sql',
    'capped_count_sql',
    'exact_count_sql',
)
_put(
    _query('library_filter/time'),
    'both',
    'timeline buckets count every dated row, videos included (the timeline shows both)',
    'grouped_buckets_sql',
    'bucket_bounds_sql',
)
_put(
    _query('library_filter/exclusions'),
    'both',
    'the visibility and exclusion rules apply to every row alike: a video is covered by the photo rules',
    'tests_sql',
    'subset_sql',
    '_annual_keys',
    '_place_keys',
    '_rule_keys',
    '_hidden_rows',
)
_put(
    _query('library_filter/folders'),
    'both',
    'a folder filter keeps the rows under a storage prefix, videos included',
    'condition',
)
_put(
    _query('library_filter/size'),
    'both',
    'a size filter reads size_bytes of any row',
    '_within',
)
_put(
    _query('library_filter/stacks'),
    'both',
    'a collapsed list leaves out stack members; a video is in no stack, so it stays in the list',
    'condition',
    '_spare',
    '_other_top',
    '_top_or_gone',
)
_put(
    _query('item_filter/photos'),
    'both',
    'the item filter asks about the photo an item stands on; a video holds no item',
    'photo_clauses',
)

_ITEM_READS = 'reads items, boxes or faces of a photo: a video has none (its detections are video_frames rows)'
_put(_repo('region_text_reread'), 'both', _ITEM_READS, 'ITEMS_SQL')
_put(_repo('library_text_box_reads'), 'both', _ITEM_READS, 'VEHICLES_SQL', 'TEXT_BOXES_SQL')
_put(_repo('region_results'), 'both', _ITEM_READS, 'pending_region_statement')
_put(_repo('score_reads'), 'both', _ITEM_READS, '_CANDIDATES', '_POINTS')
_put(_repo('cluster_card_reads'), 'both', _ITEM_READS, '_REPRESENTATIVES')
_put(_repo('vector_search'), 'both', _ITEM_READS, 'subject_of')
_put(_repo('rerun_reads'), 'both', _ITEM_READS, 'photos_of_items', 'photos_of_where')
_put(_repo('reindex_reads'), 'both', _ITEM_READS, '_ITEM_SELECT', '_BOX_SELECT')
_put(
    _repo('reindex_reads'),
    'both',
    'the revision guard of a write: it reads the keys the page returned',
    'revisions_sql',
)
_put(_repo('export_reads'), 'both', _ITEM_READS, '_manifest_statement')
_put(_repo('vote_results'), 'both', _ITEM_READS, 'READINGS')
_put(_repo('stats_reads'), 'both', _ITEM_READS, '_FILTERED_ITEMS')
_put(_repo('state'), 'both', _ITEM_READS, 'tally_context')
_put(
    _repo('library_people_reads'),
    'both',
    'reads the faces of a person; a video face is read with its photo row',
    '_OWNED_FACE',
    '_COVER',
    '_FACE_FOR_CROP',
    '_people_where',
    '_PHOTO_COUNTS',
    'on_kept_photo',
    'faces_page_statement',
)
_put(
    _repo('erasure_purges'),
    'both',
    'an erasure reaches every row of a person, videos included',
    '_LOCK_FIRST_FACES',
)

_BY_KEY = 'a read by photo key or image id for a caller that already holds the key: any row, video included'
_put(
    _repo('photo_reads'),
    'both',
    'the project photo list and its reads by key: the labeling workspace lists what the project holds',
    '_from',
    'page_statement',
    'count_photos',
    '_LOCATE_FROM',
    'locate_photo',
    '_DETAIL_SQL',
    'pin_image_ids',
    'PIN_PICTURES_SQL',
    'PICTURES_BY_ID_SQL',
    'CROP_PICTURES_SQL',
    'count_matching_photos',
    'photo_source',
    '_CROP_SOURCES_SQL',
    'photo_storage_keys',
    'crops_of_photos',
)
_put(
    _repo('photos'),
    'both',
    _BY_KEY,
    'photo_keys_by_image_id_statement',
    'photos_by_sha256_statement',
    'load_photos',
    'photo_names',
    'photo_page_statement',
    'ingest_summary_sources_statement',
    'known_source_identifiers_statement',
    'known_storage_keys_statement',
    'keys_still_held',
)
_put(
    _repo('photo_locks'),
    'both',
    'locks the rows of the keys given, whatever they are',
    'lock_photos',
    'hold_photos',
)
_put(_repo('core_ingest_reads'), 'both', _BY_KEY, 'PHOTOS_BY_ID', 'PHOTOS_BY_KEY')
_put(_repo('combine_reads'), 'both', _BY_KEY, 'effective_statement')
_put(_repo('library_trash'), 'both', _BY_KEY, 'hidden_of')
_put(
    _repo('combine_reads'),
    'both',
    'the highest photo key of the project: the combine pins its walk',
    'PIN_PHOTO_SQL',
)
_put(_repo('face_regions'), 'both', _BY_KEY, 'SIZES')
_put(
    _repo('library_photo_reads'),
    'both',
    _LIBRARY_LIST + ' (a count, a presence probe)',
    'FAVOURITES_SQL',
    'IMAGE_PRESENT_SQL',
    'place_count_where',
)
_put(_repo('photo_state'), 'both', _BY_KEY, 'photo_revisions')
_put(
    _repo('core_reads'),
    'both',
    _BY_KEY,
    'PHOTO_KEY_SQL',
    'PHOTOS_SQL',
    '_ocr_hits_sql',
    '_ocr_total_sql',
)
_put(_repo('library_annotations'), 'both', _BY_KEY, 'marks_statement')
_put(
    _repo('library_imports'),
    'both',
    'what an import served for each photo key: any row',
    '_PAGE',
    'SERVED_SQL',
)
_put(
    _repo('library_sidecars'),
    'both',
    'the sidecar export writes the rows of the keys the person selected',
    '_ROWS',
)
_put(
    _repo('library_zip'),
    'both',
    "the zip takes the original file of each selected row: a video's original, never a cut thumbnail",
    '_TOTALS',
    '_ORDER',
    '_FILES',
)
_put(_repo('near_dup_export'), 'both', _BY_KEY, 'dedup_seats')
_put(
    _repo('near_dup'),
    'both',
    'groups hold stills only (their candidates skip videos); these read by key',
    'member_wire_ids',
    '_ITEM_FACTS_SQL',
    '_PHOTO_FACTS_SQL',
    'member_photo_keys',
)
_put(
    _repo('near_dup_visibility'),
    'both',
    'the group of a key: a video is in none, so none is served',
    '_IMAGE_GROUPS_SQL',
    '_ITEM_GROUPS_SQL',
)
_put(
    _repo('library_stacks'),
    'both',
    'a stack holds stills only (its candidates skip videos); these read its members',
    'stack_page',
    'count_stacks',
    'shown_tops',
    'member_facts',
    'members_revision',
    'picked_photos',
)
_put(
    _repo('fold_load'),
    'both',
    'the fold input of an item reads the photo it stands on',
    'load_item_inputs',
)
_put(
    _repo('storage_tree_links'),
    'both',
    'the storage tree links every uploaded file, a video file too',
    'FACTS_SQL',
    'UPSERT_SQL',
    'UPLOADS_COUNT_SQL',
)
_put(
    _repo('search_copy'),
    'both',
    'the search document of every photo row (its writer and the purge count): title, caption, keywords and text',
    '_DOC_SQL',
    '_RELEASED_REBUILD_SQL',
)
_put(
    _repo('sum_compact'),
    'both',
    'the summaries count every row by its own facts',
    'SPECS',
    '_upsert',
)
_put(
    _repo('plate_text_purge'),
    'both',
    'a purge of a name reads every photo row so none keeps it',
    'PHOTO_PAGE',
)
_put(
    _repo('library_health'),
    'both',
    "the file check (exists, size, hash) reads the stored file of any row: a video's original is checked too",
    'H1_NEXT_TO_CHECK_SQL',
    'H1_COUNT_SQL',
    'H1_CHECKED_SINCE_SQL',
    'H2_OPEN_SQL',
    'H2B_CLOSED_SQL',
    'H4_UPLOADED_SQL',
    'H3_UPSERT_IF_CURRENT_SQL',
)
_put(
    _repo('automation_runs'),
    'both',
    "a rule's actions apply to videos; its trigger waits on the ledger row the video analysis writes",
    'candidate_statement',
    'preview_statement',
    'KEYS_AFTER_SQL',
    'LEDGER_AFTER_SQL',
)
for _unit in ('erasure', 'erasure_kept', 'erased_originals'):
    _put(
        _repo(_unit),
        'both',
        'an erasure and its originals reach every row, videos included',
        *{
            'erasure': (
                '_TRASHED_PAGE',
                '_STILL_TRASHED',
                '_LOCK_PHOTOS',
                '_CHUNK_ROWS',
                '_DELETE_PHOTOS',
                '_ROWS_NAMING_ORIGINAL',
                '_FIND_COPIES',
                '_PERSON_FACES',
            ),
            'erasure_kept': (
                '_KEPT_COUNTS',
                '_TRASH_SEED',
                '_KEYS_SEED',
                '_KEPT_ROOTS_OF_KEYS',
                '_SOURCE_KEYS_HELD',
            ),
            'erased_originals': ('_PHOTO_SOURCES', '_QUARANTINABLE_TRASHED'),
        }[_unit],
    )
_put(
    _repo('erasure_redrive'),
    'both',
    "an erasure keeps what the project holds again: a video's row holds its id, key and hash as a photo's does",
    '_HELD_AGAIN',
)
_put(
    _repo('photo_provenance'),
    'both',
    'a send withdraws the photos its own run wrote, by key; they are the stills of videos',
    'photos_only_of_origins',
)
_put(
    _repo('exclusion_body_link'),
    'both',
    'the exclusion rules apply to every row alike',
    'TARGET_WHERE',
)
_put(_repo('exclusion_review'), 'both', 'the exclusion rules apply to every row alike', '_WAITING')
_put(
    _repo('exclusion_sweep'),
    'both',
    'the exclusion rules apply to every row alike',
    '_CONTEXT_LINKED',
)

_put(
    _repo('calendar_albums'),
    'both',
    _LIBRARY_LIST,
    'counts_sql',
    'pin_photos',
    'candidate_marks_sql',
)
_put(
    _repo('calendar_matches'), 'both', _LIBRARY_LIST, 'shares_statement', 'people_present_statement'
)
_put(
    _repo('featured_reads'),
    'both',
    'the eligible photos a memory may feature: a video poster is eligible (fact 15)',
    'candidate_photos',
)
_put(
    _repo('library_albums'),
    'both',
    _LIBRARY_LIST,
    '_ROWS',
    '_VISIBLE_MEMBERS',
    '_rows_sql',
    '_listed',
)
_put(
    _repo('library_cleanup'),
    'both',
    'the cleanup categories count the rows a list keeps and their bytes, videos included (L-VI1b: trash readers)',
    'category_totals',
    '_DUPLICATES',
    'near_copy_groups',
    'keys_kept',
    '_MARKS',
    '_CHANGED_AFTER',
)
_put(
    _repo('library_colours'),
    'both',
    'counts the photo_signals rows with no colors: the poster signals row of a video is one (fact 15)',
    'WITHOUT_COLOURS_SQL',
)
_put(
    _repo('library_culling'),
    'both',
    'the groups and marks of the cull read rows by key',
    'free_in_view',
    'members_of_groups',
)
_put(
    _repo('library_event_reads'),
    'both',
    _LIBRARY_LIST,
    '_VISIBLE_MEMBER',
    'member_summaries',
    'day_counts',
)
_put(
    _repo('graph_reads'),
    'both',
    'the knowledge graph reads the events and the shown, located photos of the library, a video poster included: '
    'the visibility rule is the only filter',
    'PRESENCE_SQL',
    'CELLS_SQL',
    'NEIGHBOURS_SQL',
    'EVENT_PLACES_SQL',
)
_put(
    _repo('face_cut_reads'),
    'both',
    'a face tile is cut from its photo, or from the kept still of the video frame it was found in',
    '_FACES_TO_CUT',
)
_put(
    _repo('library_events'),
    'both',
    'the event builder groups every dated row by time and place',
    '_SHOTS',
    '_SPAN',
    '_AREA_CENTRE',
)
_put(_repo('library_folders'), 'both', _LIBRARY_LIST, 'CHILD_NAMES', 'CHILD_COUNTS')
_put(
    _repo('library_hidden'),
    'both',
    'the hide rules cover every row alike',
    '_IMAGE_HIDDEN_KEYS_SQL',
    '_ITEM_HIDDEN_KEYS_SQL',
    '_IMAGE_HIDDEN_IDS_SQL',
    '_ITEM_HIDDEN_IDS_SQL',
)
_put(_repo('library_keywords'), 'both', _LIBRARY_LIST, 'subtree_counts')
_put(_repo('library_map_reads'), 'both', _LIBRARY_LIST, 'counts_sql')
_put(
    _repo('library_memory_facts'),
    'both',
    'the eligible photos of a memory (one eligibility builder)',
    'days_of_range',
    'top_people',
)
_put(
    _repo('library_memory_person_reads'),
    'both',
    'the eligible photos of a memory (one eligibility builder)',
    'person_photos',
    'person_photos_at',
    'group_photos',
)
_put(
    _repo('library_memory_reads'),
    'both',
    'the eligible photos of a memory (one eligibility builder)',
    'photo_weights',
    '_member_counts',  # behind eligible_counts and utility_counts: the caller's conjuncts decide the rows
    'eligible_among',
    'eligible_render_members',
    'eligible_members',
    'photos_in_ranges',
    'arrived_after',
    'month_counts',
    'taken_bounds',
    'taken_years',
    'photo_facts',
)
_put(
    _repo('library_memory_title_facts'),
    'both',
    'the eligible photos of a memory (one eligibility builder)',
    '_MEMBERS',
    'places_sql',
)
_put(
    _repo('library_memory_views'),
    'both',
    'the eligible photos of a memory (one eligibility builder)',
    '_served',
    'member_page',
    'eligible_covers',
    'added_count',
    'member_days',
    'candidate_page',
)
_put(
    _repo('memory_subject_reads'),
    'both',
    'the eligible photos of a memory (one eligibility builder)',
    'SIZES_SQL',
)
_put(
    _repo('memory_surfaced'),
    'both',
    'the eligible photos of a memory (one eligibility builder)',
    'candidate_sql',
)
_put(
    _repo('memory_timeline_reads'),
    'both',
    'the eligible photos of a memory (one eligibility builder)',
    'MEMBERS_SQL',
)
_put(
    _repo('library_metadata'),
    'both',
    'the metadata edits read the rows a person selected; a video has a time, a place and a title like a photo',
    '_EFFECTIVE',
    '_DETAIL',
    '_SAMPLE_STATES',
    '_UNLOCATED_IN_SPAN',
    '_FIXES_AROUND',
)
_put(_repo('library_occasion_reads'), 'both', _LIBRARY_LIST, 'range_counts')
_put(_repo('library_place_reads'), 'both', _LIBRARY_LIST, 'places_sql')
_put(
    _repo('library_places'),
    'both',
    'the place job looks up a position (lat, lon of the state row), not a file: a video with a position has a place',
    '_POSITIONS',
    '_SEED',
    '_MAX_PHOTO_KEY',
)
_put(
    _repo('library_report'),
    'both',
    'the capture report groups every capture row (L-VI1b: trashed readers)',
    'photo_groups',
)
_put(
    _repo('library_search_reads'),
    'both',
    _LIBRARY_LIST,
    'ranked_words_sql',
    'ranked_plates_sql',
    'ALBUM_IN_VIEW',
    'PERSON_IN_VIEW',
    'PLACE_IN_VIEW',
)
_put(_repo('library_track_reads'), 'both', _LIBRARY_LIST, 'photos_along')
_put(
    _repo('library_vehicle_reads'),
    'both',
    'the vehicles of the library group the plate boxes of photo items and the plates read on the vehicle tracks of '
    "videos (a video's own photo_state row carries the library's visibility); a video's plates are its own rows",
    '_PHOTO_JOIN',
    '_VIDEO_JOIN',
    'fold_page_sql',
    'stats_sql',
    'nearby_photos_sql',
    'nearby_videos_sql',
)
_put(
    _repo('sighting_reads'),
    'both',
    'the sightings of a vehicle are the plate boxes of photos and the plates read in videos, each under the '
    "library's visibility of its own photo_state row",
    '_PHOTO_FROM',
    '_VIDEO_FROM',
)
_put(_repo('library_vocabulary_reads'), 'both', _LIBRARY_LIST, '_CAMERAS_IN_VIEW')
_put(
    _repo('meaning_reads'),
    'both',
    'the meanings of the poster frame of a video (fact 15)',
    'counts_under_rules',
    'cover_photos',
    'top_photos_of_meaning',
)
_put(
    _repo('theme_reads'),
    'both',
    'the meanings of the poster frame of a video (fact 15)',
    '_MEANING_PHOTOS',
)
_put(_repo('photo_exposure'), 'both', 'what the person has already been shown: any row', '_UNSEEN')
_put(_repo('policy_preview_reads'), 'both', _LIBRARY_LIST, '_ORDER')
_put(
    _repo('vector_stream'),
    'both',
    'the frame stream serves both: stills_only keeps the poster vector of a video out of the near-duplicate candidates, the meanings rebuild reads it',
    'frame_stream_sql',
)
_put(
    _repo('vector_search'),
    'both',
    'a face is searched where its photo is not in the trash; a frame by its state row, a video poster included',
    '_FACE_FROM',
    '_FRAME_FROM',
)
_put(
    _repo('memory_clip_reads'),
    'video_aware',
    'L-MV: a memory clip is read from the videos only (media_kind video and a known container)',
    'VIDEOS_SQL',
)
_put(
    _repo('video_trim_reads'),
    'video_aware',
    'L-VTR: the folded trim of a video, read by its key',
    'TRIM_SQL',
)
_put(
    _repo('phone_sync'),
    'both',
    "a read by key: a keep share's file name comes from a photo's or a video's source alike (chapter 17)",
    'S6_FILE_NAMES',
)
_put(
    _repo('share_reads'),
    'both',
    "an album share serves its photos and videos alike, under the share's own rule (chapter 17)",
    '_PHOTOS_IN_ALBUM',
)
_put(
    _repo('share_uploads'),
    'both',
    "a shared album's rule passes a video as it passes a photo (chapter 15)",
    '_PASSING',
)


def _units(path: Path) -> dict[str, str]:
    """``{unit name: its source}`` of the top-level functions, methods and assignments of a module."""
    source = source_text(path)
    lines = source.splitlines()

    def text_of(node: ast.stmt) -> str:
        return '\n'.join(lines[node.lineno - 1 : node.end_lineno])

    found: dict[str, str] = {}
    for node in parsed(path).body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            found[node.name] = text_of(node)
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef):
                    found[f'{node.name}.{member.name}'] = text_of(member)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name):
                found[target.id] = text_of(node)
    return found


def _modules(root: Path) -> list[Path]:
    paths: list[Path] = []
    for entry in SCANNED:
        target = root / entry
        if not target.exists():
            continue
        paths.extend(sources(target) if target.is_dir() else [target])
    return paths


def statements(root: Path = ROOT) -> dict[tuple[str, str], str]:
    """Every unit under the scanned paths that reads ``photos`` or ``photo_state``, by ``(path, unit)``."""
    found: dict[tuple[str, str], str] = {}
    for path in _modules(root):
        rel = path.relative_to(root).as_posix()
        for name, text in _units(path).items():
            if _SQL.search(text) or _ORM.search(text):
                found[(rel, name)] = text
    return found


def problems(
    found: dict[tuple[str, str], str],
    inventory: dict[tuple[str, str], tuple[str, str]],
    predicate_in: dict[tuple[str, str], str],
    root: Path = ROOT,
) -> list[str]:
    """What is wrong between the statements found and the inventory, one line each."""
    out = [
        f'{key}: not classified in MEDIA_KIND_READS'
        for key in sorted(found.keys() - inventory.keys())
    ]
    out += [
        f'{key}: listed but no such statement' for key in sorted(inventory.keys() - found.keys())
    ]
    for key in sorted(found.keys() & inventory.keys()):
        kind, reason = inventory[key]
        if kind not in KINDS or not reason.strip():
            out.append(f'{key}: needs a kind of {KINDS} and a reason')
        elif kind == 'video_aware' and not re.search(r'\b(?:L-[A-Z0-9]+|B14|W14|ch15)', reason):
            out.append(f'{key}: video_aware names the lane that owns it')
        elif kind == 'photo_only':
            text = found[key]
            via = predicate_in.get(key)
            if via is not None:
                text += _units(root / key[0]).get(via, '')
            if not _STILLS_ONLY.search(text):
                out.append(f"{key}: photo_only but its text has no media_kind = 'photo'")
    return out


def test_every_statement_over_photos_is_classified_and_every_photo_only_one_keeps_its_predicate() -> (
    None
):
    assert problems(statements(), MEDIA_KIND_READS, PREDICATE_IN) == []


def test_the_guard_fails_on_a_planted_unlisted_statement(tmp_path: Path) -> None:
    repos = tmp_path / 'src/db/repos'
    repos.mkdir(parents=True)
    (repos / 'planted.py').write_text(
        'from sqlalchemy import text\n'
        "LIST_ALL = text('SELECT p.photo_key FROM photos p WHERE p.project_id = :project')\n"
        'ONLY = text("SELECT s.photo_key FROM photo_state s WHERE s.media_kind = \'photo\'")\n'
        'def unrelated():\n    return 1\n',
        encoding='utf-8',
    )
    found = statements(tmp_path)
    assert set(found) == {
        ('src/db/repos/planted.py', 'LIST_ALL'),
        ('src/db/repos/planted.py', 'ONLY'),
    }
    assert len(problems(found, {}, {}, tmp_path)) == 2
    listed = {
        ('src/db/repos/planted.py', 'LIST_ALL'): ('photo_only', 'a work list'),
        ('src/db/repos/planted.py', 'ONLY'): ('photo_only', 'a work list'),
    }
    assert problems(found, listed, {}, tmp_path) == [
        "('src/db/repos/planted.py', 'LIST_ALL'): photo_only but its text has no media_kind = 'photo'"
    ]
    both = {**listed, ('src/db/repos/planted.py', 'LIST_ALL'): ('both', 'a list of both')}
    assert problems(found, both, {}, tmp_path) == []


def test_a_listed_statement_that_is_gone_fails_the_guard(tmp_path: Path) -> None:
    (tmp_path / 'src/db/repos').mkdir(parents=True)
    (tmp_path / 'src/db/repos/empty.py').write_text('X = 1\n', encoding='utf-8')
    stale = {('src/db/repos/empty.py', 'GONE'): ('both', 'a list')}
    assert problems({}, stale, {}, tmp_path) == [
        "('src/db/repos/empty.py', 'GONE'): listed but no such statement"
    ]


def test_a_video_aware_entry_names_its_lane() -> None:
    key = ('p.py', 'X')
    found = {key: 'SELECT 1 FROM photos p'}
    assert problems(found, {key: ('video_aware', 'someone')}, {}) == [
        "('p.py', 'X'): video_aware names the lane that owns it"
    ]
    assert problems(found, {key: ('video_aware', 'L-VI1a: the tile')}, {}) == []


@pytest.mark.parametrize(
    ('module', 'unit'),
    [
        ('src/db/repos/analysers.py', '_WORK_LIST'),
        ('src/db/repos/analysers.py', '_WORK_LIST_DETECTED'),
        ('src/db/repos/analysers.py', '_RUN_WITHOUT_LEDGER'),
        ('src/db/repos/analysers.py', '_OPEN_OF_IMAGES'),
        ('src/db/repos/face_regions.py', 'PHOTOS_PAGE'),
        ('src/db/repos/library_edited_copies.py', 'EDIT_KEYS_SQL'),
    ],
)
def test_the_work_lists_of_the_photo_analysers_leave_videos_out(module: str, unit: str) -> None:
    """A video row with no ledger rows is in no ``photos_needing`` page of any kind (the card's red)."""
    assert _STILLS_ONLY.search(statements()[(module, unit)])

"""Where a subject's rows live: erasure's catalogue of (table, key column) (15a section 8).

Erasure is the one path that deletes claims (R3). It reaches every row of a photo through this data:
the root delete, the tables that follow by ``ON DELETE CASCADE`` (listed so a test can prove the
chain), the tables that hold a key with no foreign key by design (deleted explicitly, by subject
key), the per-space vector tables (found through ``embedding_spaces``), and the files. The schema test
``tests/storage/test_erasure_catalogue.py`` fails when a table with a subject-key column is missing
here, and when a listed cascade is not one in the models.

This module is data and two string builders: it opens no session. The job that runs it (storage step 3)
sets the transaction-local guard ``op.erasure_job`` and deletes in chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.db.vector_ddl import qualified


Reach = Literal['root', 'cascade', 'set_null', 'explicit']


@dataclass(frozen=True)
class Entry:
    table: str
    column: str
    reach: Reach
    via: str = 'photos'
    """The table the cascade or the delete is reached from (a photo, an item, a face)."""


def _entries(reach: Reach, via: str, column: str, *tables: str) -> tuple[Entry, ...]:
    return tuple(Entry(t, column, reach, via) for t in tables)


CATALOGUE: tuple[Entry, ...] = (
    Entry('photos', 'photo_key', 'root', 'photos'),
    # GPX tracks (lane L-V4): one more root; an embedded track and a video's prepared playback follow
    # the video's ``library_videos`` row, which goes with its photo (chapter 14: a video is a photo), and
    # a track's points follow the track (all ON DELETE CASCADE)
    Entry('media_tracks', 'track_key', 'root', 'media_tracks'),
    Entry('media_tracks', 'video_key', 'cascade', 'library_videos'),
    # a prepared copy is keyed by its photo: a video's, or a Live still's clip (``motion_clips`` holds the clip's facts)
    Entry('video_playables', 'photo_key', 'cascade', 'photos'),
    Entry('motion_clips', 'photo_key', 'cascade', 'photos'),
    Entry('media_track_points', 'track_key', 'cascade', 'media_tracks'),
    # chapter 14: a video is a photo, so its stream facts and what its analysis found go with the photo (a
    # frame's faces and text lines follow their frame as well as their photo)
    Entry('library_videos', 'photo_key', 'cascade', 'photos'),
    *_entries(
        'cascade',
        'photos',
        'photo_key',
        'video_frames',
        'video_object_tracks',
        'video_still_boxes',
        'video_face_tracks',
        'video_captions',
        'video_highlights',
    ),
    Entry('video_caption_text', 'caption_key', 'cascade', 'video_captions'),
    Entry('video_still_boxes', 'video_frame_key', 'cascade', 'video_frames'),
    # plan 15: a plate's readings go with their still box; a followed vehicle's sightings with the video's track; an
    # alert's cover box is nulled and an alert left with no sighting is deleted by the repository; a known vehicle
    # holds only the plate text the person chose (no key to a photo, removed with the plate text); a burned copy
    # goes with its photo and its files with the erasure entry ``outbound:<image id>``
    Entry('still_box_texts', 'still_box_key', 'cascade', 'video_still_boxes'),
    Entry('following_alert_sightings', 'photo_key', 'cascade', 'video_object_tracks'),
    Entry('following_alerts', 'cover_still_box_key', 'set_null', 'video_still_boxes'),
    Entry('following_known', 'text_fold', 'explicit'),
    Entry('outbound_copies', 'photo_key', 'cascade', 'photos'),
    Entry('faces', 'video_frame_key', 'cascade', 'video_frames'),
    Entry('text_lines', 'video_frame_key', 'cascade', 'video_frames'),
    Entry('video_face_tracks', 'exemplar_face_key', 'cascade', 'faces'),
    # photo_key, ON DELETE CASCADE
    *_entries(
        'cascade',
        'photos',
        'photo_key',
        'photo_provenance',
        'analysis_ledger',
        'photo_capture',
        'items',
        'detections',
        'text_lines',
        'faces',
        'claims',
        'photo_state',
        'photo_files',
        'photo_derivatives',
        'photo_signals',
        'photo_face_traits',
        'photo_focus_grids',
        'photo_machine_captions',
        'photo_colours',
        'photo_places',
        'photo_search',
        'photo_counts',
        'dataset_export_photos',
    ),
    # item_key, ON DELETE CASCADE from items
    *_entries(
        'cascade',
        'items',
        'item_key',
        'class_opinions',
        'item_region_results',
        'region_boxes',
        'probe_predictions',
        'item_scores',
        'item_projections',
        'assist_answers',
        'item_notes',
        'item_state',
        'box_state',
    ),
    Entry('box_texts', 'box_key', 'cascade', 'region_boxes'),
    Entry('face_state', 'face_key', 'cascade', 'faces'),
    # a person: its entity row and what cascades from it; the photos stay
    Entry('entities', 'entity_key', 'root', 'entities'),
    *_entries(
        'cascade', 'entities', 'entity_key', 'entity_state', 'entity_edges', 'membership_state'
    ),
    Entry('claims', 'subject_entity_key', 'cascade', 'entities'),
    # chapter 5: a photo's decisions, candidates, memberships, featured days and render members
    *_entries(
        'cascade',
        'photos',
        'photo_key',
        'photo_exclusions',
        'exclusion_candidates',
        'memory_member_details',
        'featured_log',
        'render_members',
        'meaning_keep_out',
    ),
    Entry('exclusion_candidates', 'face_key', 'cascade', 'faces'),
    # chapter 5: what hangs on an entity (an event, a memory, a meaning); the photos stay
    *_entries(
        'cascade',
        'entities',
        'entity_key',
        'event_details',
        'memory_details',
        'memory_chapters',
        'memory_member_details',
        'memory_timelines',
        'meaning_details',
        'event_meanings',
        'meaning_keep_out',
    ),
    # the memories knowledge graph: a relation goes with either of its two entities (a forgotten person takes
    # every relation at both ends in the same transaction), a place, group or holiday's details with their
    # entity; relations hold event keys and counts, never photo keys
    Entry('entity_relations', 'src_key', 'cascade', 'entities'),
    Entry('entity_relations', 'dst_key', 'cascade', 'entities'),
    *_entries(
        'cascade', 'entities', 'entity_key', 'place_details', 'group_details', 'holiday_details'
    ),
    # chapter 8: a person's birth date and a memory's surfacing log follow their entity (a note is the
    # ``entity_state.note`` column and goes with ``entity_state``); the photos stay
    *_entries('cascade', 'entities', 'entity_key', 'person_details', 'memory_surfaced'),
    # chapter 8: a photo's views and a calendar album's overrides naming it
    *_entries('cascade', 'photos', 'photo_key', 'photo_exposure', 'smart_album_overrides'),
    # chapter 9: a photo's health findings, imported items, rule runs and tree link (the link's file is
    # removed by lane L-ST's erasure file step first; the row follows by this cascade); a person's imported
    # items follow their entity. Cursors and statistics hold no subject key (a cursor goes with its rule's
    # document), the photos stay.
    *_entries(
        'cascade',
        'photos',
        'photo_key',
        'library_health_findings',
        'library_import_items',
        'automation_runs',
        'storage_tree_links',
    ),
    Entry('library_import_items', 'entity_key', 'cascade', 'entities'),
    # chapter 12: a photo's rows in the print documents that hold it (a document with fewer rows than its
    # n_photos is stale); the documents and their outputs hold no photo key, and the outputs' files are
    # removed by lane L-PX's sweep
    Entry('print_members', 'photo_key', 'cascade', 'photos'),
    # chapter 15: a photo's place in a link, its comments and likes, and who added it to a shared album; an
    # erased album or person takes its share (with its grants, links, visitors and activity), a person link of
    # the recipient and an opt-out with it
    *_entries(
        'cascade',
        'photos',
        'photo_key',
        'share_link_photos',
        'share_activity',
        'share_contributions',
    ),
    Entry('album_shares', 'album_entity_key', 'cascade', 'entities'),
    Entry('person_links', 'person_entity_key', 'cascade', 'entities'),
    Entry('person_share_optouts', 'person_entity_key', 'cascade', 'entities'),
    # the job that erases keeps its row and its counts; its subject columns are nulled at done
    Entry('erasure_jobs', 'entity_key', 'explicit'),
    # ON DELETE SET NULL: the row stays, the key goes
    Entry('entity_state', 'cover_photo_key', 'set_null', 'photos'),
    Entry('dataset_import_images', 'photo_key', 'set_null', 'photos'),
    Entry('near_dup_groups', 'auto_top_key', 'set_null', 'photos'),
    # no foreign key by design (the key is a text id, or a table that must not cascade): deleted by key
    Entry('vector_gaps', 'subject_key', 'explicit'),
    # pending per-photo count deltas: listed so the catalogue test knows the table; the runner
    # writes no statement on it, they leave through the compactor (sum_compact.compact_batch drops
    # the deltas of a photo that is gone)
    Entry('sum_deltas', 'photo_key', 'explicit'),
    Entry('entity_edges', 'subject_key', 'explicit'),
    Entry('membership_state', 'subject_key', 'explicit'),
    Entry('cluster_memberships', 'subject_key', 'explicit', 'items'),
    Entry('near_dup_members', 'member_id', 'explicit'),
    Entry('near_dup_edges', 'a_id', 'explicit'),
    Entry('near_dup_edges', 'b_id', 'explicit'),
    Entry('holdout_near_dup_moves', 'item_id', 'explicit', 'items'),
    Entry('near_dup_pending', 'member_id', 'explicit'),
    Entry('ingest_source_files', 'image_id', 'explicit'),
    Entry('job_items', 'item_id', 'explicit'),
    # a claim that names a photo only through a wire id (a duplicate verdict's second member)
    Entry('claims', 'subject_pair_id', 'explicit'),
    # chapter 16: a phone's tombstone of an erased photo (kind 1, key1 = photo_key) holds only wire ids and
    # is pruned by retention (OP_PHONE_TOMBSTONE_DAYS); the runner writes no statement on it, so the phone
    # hears of the erasure
    Entry('phone_sync_marks', 'key1', 'explicit'),
    # chapter 17: what phones read in a photo goes with the photo, and a phone's drafted title with its memory
    Entry('phone_hints', 'photo_key', 'cascade', 'photos'),
    Entry('memory_title_drafts', 'memory_entity_key', 'cascade', 'entities'),
    # an upload a phone handed over names its photo only by the wire id the hook answered (the photo does not exist
    # until the job stores it); a refused upload's row goes when its photo is erased, a live one finishes
    Entry('phone_uploads', 'image_id', 'explicit'),
)

# Files a subject owns that are not rows (15a section 8). The runner removes the first two after
# the rows commit: derived files, face crops and sidecar copies through forget_derived, an uploaded
# original through forget_originals under the original's lock, a dataset-import or combine copy
# through RootedStore.delete_upload. The last three exist only in a workspace (a library exports no
# dataset, freezes no holdout and trains no model): the rows naming the photo go, the files outlive
# it and are not rewritten (owner question 2: remove such an export whole in a later lane).
FILES = (
    'the original and bundle members when the project owns them (uploads); a source root read in place is never written',
    'derived files: thumbnails, previews, face crops and sidecar copies',
    'exports (dataset_exports): the file stays, its dataset_export_photos rows go',
    'the holdout snapshot (holdout_freezes.snapshot_storage_key): not rewritten',
    'training data copies under each run artifact_prefix: not rewritten',
)

# Plate text (chapter 5): tables whose every row of a project goes when the project's
# plate text is purged, as (table, key column) with the key the chunks are taken in. Plan 15 lists the readings of video
# still boxes and the person's known vehicles (their plate text). The runner also deletes the project's ``region`` still
# boxes and its alerts found by plate text (``runner.erase_plate_text``), which no listed table holds by key alone.
PLATE_TEXT_TABLES: tuple[Entry, ...] = (
    Entry('still_box_texts', 'still_box_key', 'explicit', 'projects'),
    Entry('following_known', 'text_fold', 'explicit', 'projects'),
)


def tables() -> frozenset[str]:
    return frozenset(e.table for e in CATALOGUE)


# A cascade reached from a photo goes through the photo, its items, its faces or its region boxes.
_PHOTO_CHAIN = frozenset(
    {
        'photos',
        'items',
        'faces',
        'region_boxes',
        'library_videos',
        'media_tracks',
        'video_frames',
        'video_captions',
        'video_object_tracks',
        'video_still_boxes',
    }
)


def cascade_tables() -> frozenset[str]:
    """The tables a delete of a photo row removes by cascade, the photo itself included."""
    return frozenset(
        e.table for e in CATALOGUE if e.reach in ('root', 'cascade') and e.via in _PHOTO_CHAIN
    )


_FRAME_KEYS = '(SELECT video_frame_key FROM video_frames WHERE photo_key = ANY(:keys))'


def video_frame_vector_delete_statement(lock_key: int, space_key: str) -> str:
    """The delete of the vectors of every sampled frame of the videos among the photos in ``:keys``,
    run before the photo delete: a video has thousands of frames, so the subject keys are read from
    ``video_frames`` (``uq_video_frames_time``) in the statement and never carried as a list."""
    return f'DELETE FROM {qualified(lock_key, "video_frame", space_key)} WHERE subject_key IN {_FRAME_KEYS}'  # nosec B608  validated names


_TRACK_KEYS = '(SELECT track_key FROM video_object_tracks WHERE photo_key = ANY(:keys))'


def video_track_vector_delete_statement(lock_key: int, space_key: str) -> str:
    """The delete of the vectors of every object track of the videos among the photos in ``:keys``, run before the
    photo delete: the track keys are read from ``video_object_tracks`` (``pk_video_object_tracks``, which
    ``photo_key`` leads) in the statement and never carried as a list."""
    return f'DELETE FROM {qualified(lock_key, "video_track", space_key)} WHERE subject_key IN {_TRACK_KEYS}'  # nosec B608  validated names


def vector_delete_statement(lock_key: int, target: str, space_key: str) -> str:
    """The delete of a subject's vectors, run before the photo delete: a vector table has no foreign
    key to its subject (the template cannot know which table the key points to)."""
    return f'DELETE FROM {qualified(lock_key, target, space_key)} WHERE subject_key = ANY(:keys)'  # nosec B608  validated names

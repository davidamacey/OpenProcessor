"""A file edited in place stays the same photo: the pure rules (docs/design/changed_file_same_photo_plan.md).

:func:`decide_path_identity` says what an ingest of a folder file is to the photo already at its key (section 3,
first match wins), and :func:`file_version` names a file's version, one rule for the folder scan and the Rust front.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final, Literal


if TYPE_CHECKING:
    from collections.abc import Sequence

_EPOCH: Final = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_NS_PER_US: Final = 1000
TOUCHED_REFUSAL: Final = 'content_changed_in_place'
PATH_HELD_TWICE: Final = 'path_held_twice'

PIXEL_EDGE_KINDS: Final = ('meanings',)
"""Analyser kinds whose photo-subject ``entity_edges`` come from the pixels and are deleted on a refresh.

Built from the writers of photo edges: ``meanings`` matches the embedding to a meaning; ``events`` links a
photo by its time and place and the capture reader's keywords are replaced by the capture re-read, so both
are kept; ``face_grouping`` edges are on faces, not photos."""


class PathIdentity(StrEnum):
    NEW = 'new'
    DUPLICATE = 'duplicate'
    TOUCHED = 'touched'
    CONFLICT = 'conflict'
    REFRESH = 'refresh'
    REFUSED = 'refused'


@dataclass(frozen=True)
class AtKeyFacts:
    """What the rules need to know about one photo stored at a file's key."""

    photo_key: int
    source_state: str
    media_kind: str
    source_version: str | None
    created_at: dt.datetime


@dataclass(frozen=True)
class Decision:
    identity: PathIdentity
    photo_key: int | None = None
    """The photo the answer concerns: the holder (duplicate, conflict) or the photo at the key."""
    refusal_kind: str | None = None


def file_version(mtime_ns: int, size: int) -> str:
    """The version of a file: ``"<mtime_ns>:<size>"``, the folder scan's queue key part."""
    return f'{mtime_ns}:{size}'


def _created_ns(created_at: dt.datetime) -> int:
    aware = created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=dt.UTC)
    return (aware - _EPOCH) // dt.timedelta(microseconds=1) * _NS_PER_US


def has_edit_evidence(
    version: str | None,
    mtime_ns: int | None,
    stored_version: str | None,
    stored_created_at: dt.datetime,
) -> bool:
    """Whether the incoming version shows an edit, not a touch alone and not bit rot (section 3).

    A stored version that differs is evidence. A NULL stored version is evidence only when the file's
    mtime is later than the photo's ``created_at``: bit rot keeps the original, older mtime.
    """
    if version is None:
        return False
    if stored_version is not None:
        return version != stored_version
    return mtime_ns is not None and mtime_ns > _created_ns(stored_created_at)


def decide_path_identity(
    *,
    folder_key: bool,
    held_key: int | None,
    at_key: Sequence[AtKeyFacts],
    version: str | None,
    mtime_ns: int | None,
) -> Decision:
    """What an ingest of a file is to the photos holding its bytes and its key; the first match wins."""
    if not folder_key:
        return _held_or_new(held_key)
    present = [a for a in at_key if a.source_state == 'present']
    if len(present) > 1:
        return _held_twice(held_key, present)
    return _one_or_none_at_key(held_key, present[0] if present else None, version, mtime_ns)


def _held_twice(held_key: int | None, present: Sequence[AtKeyFacts]) -> Decision:
    if held_key is not None and any(a.photo_key == held_key for a in present):
        return Decision(PathIdentity.DUPLICATE, held_key)
    return Decision(PathIdentity.REFUSED, refusal_kind=PATH_HELD_TWICE)


def _one_or_none_at_key(
    held_key: int | None, here: AtKeyFacts | None, version: str | None, mtime_ns: int | None
) -> Decision:
    if here is not None and here.media_kind == 'video':
        return Decision(PathIdentity.REFUSED, here.photo_key, TOUCHED_REFUSAL)
    evidence = here is not None and has_edit_evidence(
        version, mtime_ns, here.source_version, here.created_at
    )
    if here is not None and held_key == here.photo_key:
        return Decision(PathIdentity.TOUCHED if evidence else PathIdentity.DUPLICATE, held_key)
    if held_key is not None:
        return Decision(PathIdentity.CONFLICT, held_key)
    if here is None:
        return Decision(PathIdentity.NEW)
    if evidence:
        return Decision(PathIdentity.REFRESH, here.photo_key)
    return Decision(PathIdentity.REFUSED, here.photo_key, TOUCHED_REFUSAL)


def _held_or_new(held_key: int | None) -> Decision:
    if held_key is None:
        return Decision(PathIdentity.NEW)
    return Decision(PathIdentity.DUPLICATE, held_key)


# ---- per-table policy

RefreshDecision = Literal['keep', 'refresh', 'rederive', 'follow', 'na']

_KEEP: Final = (
    # user state, history and documents made earlier
    'claims', 'photo_provenance', 'photo_exposure', 'featured_log', 'smart_album_overrides',
    'library_import_items', 'automation_runs', 'share_link_photos', 'share_activity',
    'share_contributions', 'entity_state', 'dataset_export_photos', 'dataset_import_images',
    'membership_state', 'memory_member_details', 'memory_details', 'memory_chapters',
    'memory_timelines', 'memory_surfaced', 'render_members', 'print_members', 'ingest_source_files',
    # keyed by entity, not by photo content
    'entities', 'event_details', 'event_meanings', 'meaning_details', 'person_details',
    'person_links', 'person_share_optouts', 'album_shares',
)  # fmt: skip
_REFRESH: Final = ('photos', 'library_health_findings')
_REDERIVE: Final = (
    'photo_capture', 'photo_derivatives', 'photo_signals', 'photo_search', 'analysis_ledger',
    'photo_places', 'meaning_keep_out', 'exclusion_candidates', 'entity_edges',
    'near_dup_members', 'near_dup_edges', 'near_dup_pending', 'near_dup_groups', 'vector_gaps',
    'text_lines',
)  # fmt: skip
_FOLLOW: Final = (
    # re-folded from the new capture, claims win
    'photo_state', 'photo_exclusions',
    # follow attach (machine rows replaced, claim-held rows kept)
    'box_texts', 'faces', 'face_state', 'items', 'item_state', 'detections', 'region_boxes',
    'box_state', 'class_opinions', 'item_region_results', 'probe_predictions', 'item_scores',
    'item_projections', 'assist_answers', 'item_notes', 'cluster_memberships', 'job_items',
    'holdout_near_dup_moves',
    # bundle members are kept current by the metadata scan; the fold and the phone triggers maintain these
    'photo_files', 'photo_counts', 'sum_deltas', 'phone_sync_marks',
)  # fmt: skip
_NA: Final = (
    # videos are refused by the path rule; a Live photo's clip is its own file
    'library_videos', 'video_frames', 'video_object_tracks', 'video_face_tracks', 'video_captions',
    'video_highlights', 'video_caption_text', 'video_playables', 'media_tracks',
    'media_track_points', 'motion_clips',
    # uploads only, and the erasure job's own row
    'storage_tree_links', 'erasure_jobs',
)  # fmt: skip

REFRESH_POLICY: Final[dict[str, RefreshDecision]] = {
    **dict.fromkeys(_KEEP, 'keep'),
    **dict.fromkeys(_REFRESH, 'refresh'),
    **dict.fromkeys(_REDERIVE, 'rederive'),
    **dict.fromkeys(_FOLLOW, 'follow'),
    **dict.fromkeys(_NA, 'na'),
}
"""One decision for each table of the erasure catalogue, keyed by table name (section 5).

``text_lines`` is rederived for the whole photo (``item_key IS NULL``) and follows its item otherwise;
``entity_edges`` is rederived for :data:`PIXEL_EDGE_KINDS` and kept for the others; a table with two
meanings holds the stronger one here and the split in the plan's section 5 table."""

REDERIVE_TABLES: Final = frozenset(t for t, d in REFRESH_POLICY.items() if d == 'rederive')
"""The tables a refresh makes again from the new pixels."""

REDERIVE_BY_STAGE: Final = frozenset(
    {
        'photo_capture',  # ``attach(..., capture=...)``: the capture re-read, upserted by photo
        'photo_derivatives',  # the ``renditions`` rows ``attach`` writes (``thumbhash``, ``aspect``, ``grid_key``)
        'photo_signals',  # ``store_library``: sharpness, exposure, colours, upserted by photo
        'photo_search',  # ``store_library``: ``refresh_search_copy``
        'near_dup_members',  # ``enqueue_pending(..., 'image', ids, 'added')``: the near-duplicate service
        'near_dup_edges',  # decides the photo again from the new vector
        'near_dup_pending',
        'near_dup_groups',
        'vector_gaps',  # the vector stage: the frame vector replaced, a gap written where it has none
    }
)  # fmt: skip
"""The ``rederive`` tables the ingest stages of a refresh write again, each by the writer named; a refresh
deletes none of their rows. Every other ``rederive`` table is deleted by ``clear_refreshed``."""

FOLLOW_CLEARED: Final = frozenset({'detections'})
"""A ``follow`` table whose machine rows a refresh deletes before ``attach`` (``import_id IS NULL``: a dataset
import's stay), as a re-run does; ``attach`` then keeps the claim-held items and drops the vanished ones."""

CLEARED_TABLES: Final = (REDERIVE_TABLES - REDERIVE_BY_STAGE) | FOLLOW_CLEARED
"""The tables ``clear_refreshed`` deletes from: what the policy rederives and no stage rewrites, and the machine
detections."""

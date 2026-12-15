"""A file edited in place stays the same photo: the pure rules (docs/design/changed_file_same_photo_plan.md).

Four rules live here and nothing else:

- :func:`decide_path_identity` says what an ingest of a folder file is to the photo already at its key
  (section 3, first match wins);
- :func:`geometry_kept` and :func:`match_faces` plan which faces of a refreshed photo keep their rows
  (section 5, the face rule);
- :data:`REFRESH_POLICY` holds one decision for each table of the erasure catalogue, and
  :data:`PIXEL_EDGE_KINDS` the analysers whose photo edges are derived from pixels (section 5);
- :func:`file_version` names a file's version, one rule for the folder scan and the Rust front.

The exported XMP sidecar is keyed by the storage key and holds what a person edited; its writer
(``library_sidecars.edited_photo_keys``) selects photos by claims and keyword edits, not by the analysis
ledger, so a refresh needs no sidecar step and the next export writes the photo's current values: follow.
"""

from __future__ import annotations

import datetime as dt
import math
import uuid
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final, Literal

from src.domain.box_overlap import LABEL_IOU_MATCH, iou
from src.domain.person_identity import AUTO_COSINE
from src.domain.wire_ids import to_uuid


if TYPE_CHECKING:
    from collections.abc import Sequence

_EPOCH: Final = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_NS_PER_US: Final = 1000
ASPECT_TOLERANCE: Final = 0.005
"""A refreshed photo keeps its boxes when its aspect ratio moved by at most this share (0.5 %)."""

TOUCHED_REFUSAL: Final = 'content_changed_in_place'
PATH_HELD_TWICE: Final = 'path_held_twice'

DRAWN_FACE_KINDS: Final = ('face_drawn', 'face_region_import')
"""Analyser kinds of faces a person drew or imported: never moved or deleted by a refresh."""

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


# ---- geometry and faces


@dataclass(frozen=True)
class Geometry:
    frame: int
    width: int
    height: int


Box = tuple[float, float, float, float]


def geometry_kept(old: Geometry, new: Geometry) -> bool:
    """True when the frame is equal and the aspect ratio differs by at most 0.5 %: boxes still fit."""
    if old.frame != new.frame:
        return False
    old_aspect = old.width / old.height
    new_aspect = new.width / new.height
    return abs(new_aspect - old_aspect) <= ASPECT_TOLERANCE * old_aspect


@dataclass(frozen=True)
class OldFace:
    face_key: int
    face_id: uuid.UUID
    box: Box
    analyser_kind: str
    vector: tuple[float, ...] | None = None
    """The face's embedding (a unit vector), read only when the geometry changed."""


@dataclass(frozen=True)
class NewFace:
    index: int
    """The face's place in the engine's answer."""
    box: Box
    vector: tuple[float, ...] | None = None
    """The face's embedding (a unit vector) as the engine answered it."""


@dataclass(frozen=True)
class KeptFace:
    index: int
    """The new face (its place in the answer) that takes ``face_id``."""
    face_id: uuid.UUID


@dataclass(frozen=True)
class FacePlan:
    keep: tuple[KeptFace, ...]
    """New faces that take an old machine face's id: the upsert keeps its row, state and claims."""
    delete_keys: tuple[int, ...]
    """Old machine faces with no match; their vectors and state go with them."""
    insert: tuple[int, ...]
    """New faces with no match, to be stored under :func:`refreshed_face_id`."""
    drop_vector_keys: tuple[int, ...] = ()
    """Drawn or imported faces whose vector is deleted, with a gap, because the geometry changed."""


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """The cosine of two vectors (0 when either has no length)."""
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return 0.0 if norm == 0 else sum(x * y for x, y in zip(a, b, strict=True)) / norm


def _likeness(old: OldFace, new: NewFace, geometry_is_kept: bool) -> float | None:
    """How much the new face is the old one, or ``None`` when it is not (below the bar of its kind)."""
    if geometry_is_kept:
        score = iou(old.box, new.box)
        return score if score >= LABEL_IOU_MATCH else None
    if old.vector is None or new.vector is None:
        return None
    score = cosine(old.vector, new.vector)
    return score if score >= AUTO_COSINE else None


def match_faces(old: Sequence[OldFace], new: Sequence[NewFace], geometry_is_kept: bool) -> FacePlan:
    """Which faces of a refreshed photo keep their row (section 5, the face rule).

    Drawn and imported faces are never matched or deleted. Machine faces match one to one, best first. While the
    geometry is kept they match by overlap, at ``LABEL_IOU_MATCH`` or better. After a crop or rotation the boxes no
    longer fit, so they match by what the face is: the cosine of their embeddings at ``AUTO_COSINE`` or better, the
    threshold that assigns a face to a person; the matched face keeps its row, state and claims (confirmed, rejected,
    named) and takes the new box and vector. A face with no vector on either side is not matched. An old machine
    face with no match is deleted and a new one with none is inserted.
    """
    drawn = [f for f in old if f.analyser_kind in DRAWN_FACE_KINDS]
    machine = [f for f in old if f.analyser_kind not in DRAWN_FACE_KINDS]
    drop = () if geometry_is_kept else tuple(f.face_key for f in drawn)
    pairs = sorted(
        (-score, oi, ni)
        for oi, o in enumerate(machine)
        for ni, n in enumerate(new)
        if (score := _likeness(o, n, geometry_is_kept)) is not None
    )
    used_old: set[int] = set()
    used_new: set[int] = set()
    kept: list[KeptFace] = []
    for _, oi, ni in pairs:
        if oi in used_old or ni in used_new:
            continue
        used_old.add(oi)
        used_new.add(ni)
        kept.append(KeptFace(new[ni].index, machine[oi].face_id))
    return FacePlan(
        keep=tuple(sorted(kept, key=lambda k: k.index)),
        delete_keys=tuple(o.face_key for i, o in enumerate(machine) if i not in used_old),
        insert=tuple(n.index for i, n in enumerate(new) if i not in used_new),
        drop_vector_keys=drop,
    )


def refreshed_face_id(image_id: str, content_sha256: str, index: int) -> uuid.UUID:
    """The id of an unmatched new face on a refreshed photo.

    Carries the content's SHA-256 so it never equals a kept ``face:{index}`` id, and the same bytes give
    the same ids on a retry.
    """
    return uuid.uuid5(to_uuid(image_id), f'face:{content_sha256[:16]}:{index}')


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
    'person_links', 'person_share_optouts', 'album_shares', 'memory_title_drafts',
    'entity_relations', 'place_details', 'group_details', 'holiday_details',
    # a phone's reading of a photo (chapter 17): a second opinion beside the server's values, replaced by
    # the phone's next reading of the photo (one row per photo and kind)
    'phone_hints',
    # the person's own list of vehicles that never alert
    'following_known',
    # a burned copy's key holds the photo's content digest, so an edited file makes a new key and the old copy is
    # never served again (the sweep ages it out): the rows are left as they are
    'outbound_copies',
)  # fmt: skip
_REFRESH: Final = ('photos', 'library_health_findings')
_REDERIVE: Final = (
    'photo_capture', 'photo_derivatives', 'photo_signals', 'photo_search', 'analysis_ledger',
    'photo_places', 'meaning_keep_out', 'exclusion_candidates', 'entity_edges',
    'near_dup_members', 'near_dup_edges', 'near_dup_pending', 'near_dup_groups', 'vector_gaps',
    'text_lines', 'photo_colours', 'photo_face_traits', 'photo_focus_grids',
    'photo_machine_captions',
)  # fmt: skip
_FOLLOW: Final = (
    # re-folded from the new capture, claims win
    'photo_state', 'photo_exclusions',
    # follow attach (machine rows replaced, claim-held rows kept)
    'box_texts', 'faces', 'face_state', 'items', 'item_state', 'detections', 'region_boxes',
    'box_state', 'class_opinions', 'item_region_results', 'probe_predictions', 'item_scores',
    'item_projections', 'assist_answers', 'item_notes', 'cluster_memberships', 'job_items',
    'holdout_near_dup_moves',
    # bundle members are kept current by the metadata scan (the rows of a clip the front derived from an Android
    # motion photo are deleted by a refresh, ``clear_derived_motion``, and made again by the motion job); the fold and
    # the phone triggers maintain the rest
    'photo_files', 'photo_counts', 'sum_deltas', 'phone_sync_marks',
)  # fmt: skip
_NA: Final = (
    # videos are refused by the path rule; a Live photo's clip is its own file
    'library_videos', 'video_frames', 'video_object_tracks', 'video_still_boxes', 'video_face_tracks',
    'video_captions',
    'still_box_texts', 'following_alerts', 'following_alert_sightings',
    'video_highlights', 'video_caption_text', 'video_playables', 'media_tracks',
    'media_track_points', 'motion_clips',
    # uploads only, and the erasure job's own row
    'storage_tree_links', 'erasure_jobs', 'phone_uploads',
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
        'photo_colours',  # ``store_library``: ``replace_colours`` replaces the photo's colours as a set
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

CLEAR_CONDITION: Final = {
    # Boxes of the analysers that run again are replaced by the run's own (``delete_replaced``, as a re-run does), so
    # only a photo whose geometry changed (a crop or rotation) has its unclaimed machine boxes of every analyser
    # deleted: they stand on other pixels. A claim-held or import-validated item is never deleted.
    'detections': 'geometry_changed',
    # Replaced in the same transaction by ``put_photo_text`` when the new answer carries text; a photo whose OCR did
    # not run or failed keeps its lines (the ledger row says what happened).
    'text_lines': 'text_written',
    # Rebuilt by the job that owns the table from the ledger rows the refresh deletes.
    'photo_places': 'ledger',
    'meaning_keep_out': 'ledger',
    'exclusion_candidates': 'ledger',
    'entity_edges': 'ledger',
    # Written again by the expressions and signals stages of the refresh; a refresh with faces off leaves no old row.
    'photo_face_traits': 'ledger',
    'photo_focus_grids': 'ledger',
    # A caption describes the old pixels: it goes with them and the ``library_captions`` job writes the photo's next
    # one (a photo with no caption row is the job's work), so the photo never keeps a text about a picture it no
    # longer is.
    'photo_machine_captions': 'ledger',
    'analysis_ledger': 'ledger',
}
"""When each cleared table is cleared for a photo: ``ledger`` always (the table is rebuilt from the ledger, and the
ledger is written again by the same transaction), ``text_written`` only when the new answer carries the photo's text,
``geometry_changed`` only when the frame or aspect changed. A table is cleared only when its replacement is written in
the same transaction or the ledger will rebuild it."""

CLEARED_TABLES: Final = (REDERIVE_TABLES - REDERIVE_BY_STAGE) | FOLLOW_CLEARED
"""The tables ``clear_refreshed`` deletes from: what the policy rederives and no stage rewrites, and the machine
detections."""

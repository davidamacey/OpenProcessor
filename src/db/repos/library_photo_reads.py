"""The library home's counts and one photo's detail, each read one statement by key or by summary.

Summary counts read ``sum_timeline_now`` and ``sum_photos_now`` (never a scan of ``photo_state``), the
favourites partial index, the video and track recency indexes, ``ix_entity_state_list``,
``ix_photo_places_filter`` and ``ix_analysis_ledger_open`` (open rows only). The detail statements each
load by the photo's key. The statements are module constants so the plan test reads the very text the
code sends. Every function runs inside the caller's ``project_tx``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.library_filter.visibility import visibility_clause
from src.db.repos.library_albums import LIVE_ALBUMS
from src.db.repos.line_on_box import LINE_ON_BOX, LINE_OVERLAP
from src.domain.client_names import CLIENT_NAME_KEY
from src.domain.library_visibility import SHOWN
from src.domain.tallies import UNDATED_BUCKET


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy import Result
    from sqlalchemy.ext.asyncio import AsyncSession

SHOWN_SQL = text(
    'SELECT COALESCE(sum(n), 0)::bigint AS total, '
    'COALESCE(sum(n) FILTER (WHERE bucket = :undated), 0)::bigint AS undated '
    'FROM sum_timeline_now WHERE project_id = :project AND vis = :shown'
)
STORED_SQL = text(
    'SELECT COALESCE(sum(n), 0)::bigint FROM sum_photos_now WHERE project_id = :project'
)
VIDEO_TRACK_SQL = text(
    'SELECT (SELECT count(*) FROM library_videos v JOIN photo_state vs ON vs.photo_key = v.photo_key '
    'WHERE v.project_id = :project AND vs.trashed_at IS NULL)::bigint, '
    '(SELECT count(*) FROM media_tracks t LEFT JOIN library_videos v ON v.video_key = t.video_key '
    'LEFT JOIN photo_state vs ON vs.photo_key = v.photo_key '
    'WHERE t.project_id = :project AND t.trashed_at IS NULL AND vs.trashed_at IS NULL)::bigint'
)
FAVOURITES_SQL = text(
    'SELECT count(*) FROM photo_state s WHERE s.project_id = :project '  # nosec B608  constant fragment; value is bound
    f'AND {visibility_clause("favourites")}'
)
ALBUMS_SQL = text(
    f'SELECT count(*) FROM entity_state es WHERE {LIVE_ALBUMS}'  # nosec B608  constant fragment; value is bound
)
PLACES_SQL = text(
    'SELECT count(DISTINCT geonames_id) FROM photo_places '
    'WHERE project_id = :project AND geonames_id IS NOT NULL'
)
LEDGER_OPEN_SQL = text(
    'SELECT l.kind, l.state, count(*)::bigint AS n FROM analysis_ledger l '
    "WHERE l.project_id = :project AND l.kind = ANY(:kinds) AND l.state IN ('pending', 'failed') "
    'AND EXISTS (SELECT 1 FROM photos p WHERE p.photo_key = l.photo_key '
    "AND p.media_kind = 'photo') "
    'GROUP BY l.kind, l.state'
)
"""The open ledger rows of the photos only: a video's face rows wait for the video analysis, which the jobs
page counts (``video_backlog``), so they are no work of a photo analyser (``ix_analysis_ledger_open``, then
the photo's primary key)."""
VIDEO_ROWS_SQL = text('SELECT count(*)::bigint FROM library_videos WHERE project_id = :project')
"""Every registered video of the project, trashed included, as ``sum_photos_now`` counts the photo row of each
(``ix_library_videos_size``, index only: its first column is the project)."""

BASE_SQL = text(
    'SELECT p.image_id, p.content_sha256, p.imohash, p.source_identifier, '
    'p.client_metadata ->> :name_key AS client_name, p.storage_key, p.source_state, '
    'p.width, p.height, p.size_bytes, p.media_kind, '
    'c.analyser_id AS capture_analyser, c.exif_status, c.taken_local AS read_local, '
    'c.time_source AS read_time_source, c.offset_source AS read_offset_source, '
    'c.time_precision, c.camera_make, c.camera_model, c.lens_model, c.focal_length_mm, '
    'c.focal_length_35mm, c.orientation, c.has_location, c.altitude_m, c.location_accuracy_m, '
    'c.heading_deg, c.camera_serial, c.software, c.title AS read_title, c.caption AS read_caption, '
    'c.keywords_read, c.gps_speed_mps, c.gps_direction_ref, c.gps_datum, c.projection, c.hdr_kind, '
    's.taken_local, s.taken_utc, s.time_source, s.lat, s.lon, s.location_source, '
    's.favourite, s.pick, s.hidden, s.archived, s.locked, s.trashed_at, s.title, s.caption '
    'FROM photos p LEFT JOIN photo_capture c ON c.photo_key = p.photo_key '
    'LEFT JOIN photo_state s ON s.photo_key = p.photo_key '
    'WHERE p.photo_key = :key AND p.project_id = :project'
)
OBJECTS_SQL = text(
    'SELECT COALESCE(pc.name, s.detector_class_name) AS class_name, count(*)::int AS n '
    'FROM item_state s LEFT JOIN project_classes pc '
    'ON pc.project_id = s.project_id AND pc.class_id = s.class_id '
    'WHERE s.photo_key = :key AND s.project_id = :project AND NOT s.excluded '
    'AND COALESCE(pc.name, s.detector_class_name) IS NOT NULL '
    'GROUP BY 1 ORDER BY n DESC, class_name'
)
# CT1: the photo's whole-photo lines with their boxes by ``ix_text_lines_photo_key``, in reading order,
# at most :cap. While plate text is off for the marked regions (:hide) a line at least half
# inside a region box is left out (the S5 rule of ``plate_text_purge``, as a read: ``items`` by
# ``ix_items_photo_key``, ``box_state`` by ``uq_box_state_item_box``).
TEXT_LINES_SQL = text(
    'SELECT tl.seq, tl.text, tl.box_norm, tl.polygon, tl.rec_score FROM text_lines tl '  # nosec B608 constant fragments only
    'WHERE tl.photo_key = :key AND tl.project_id = :project AND tl.item_key IS NULL '
    'AND NOT (CAST(:hide AS boolean) AND EXISTS (SELECT 1 FROM items i JOIN box_state b '
    'ON b.item_key = i.item_key WHERE i.photo_key = tl.photo_key AND i.project_id = :project '
    f'AND b.project_id = :project AND {LINE_ON_BOX})) '
    'ORDER BY tl.seq LIMIT :cap'
)
TEXT_READ_SQL = text(
    "SELECT state, reason FROM analysis_ledger WHERE photo_key = :key AND kind = 'text_reader'"
)
MOTION_REASON_SQL = text(
    "SELECT reason FROM analysis_ledger WHERE photo_key = :key AND kind = 'motion_photo' "
    "AND state = 'done'"
)
COLLECTIONS_SQL = text(
    'SELECT es.kind, es.name, es.path, e.entity_id FROM membership_state m '
    'JOIN entity_state es ON es.entity_key = m.entity_key '
    'JOIN entities e ON e.entity_key = m.entity_key '
    "WHERE m.project_id = :project AND m.subject_kind = 'photo' AND m.subject_key = :key "
    "AND es.kind IN ('keyword', 'album') AND es.merged_into IS NULL AND es.state = 'active' "
    'ORDER BY es.kind, es.path, es.name, e.entity_id'
)
SIGNALS_SQL = text(
    'SELECT analyser_id, sharpness, exposure FROM photo_signals WHERE photo_key = :key'
)
TRACK_SQL = text(
    'SELECT t.track_id FROM public.op_tracks_spanning(CAST(:t AS timestamptz)) AS k(track_key) '
    'JOIN media_tracks t ON t.track_key = k.track_key '
    'LEFT JOIN library_videos v ON v.video_key = t.video_key '
    'LEFT JOIN photo_state vs ON vs.photo_key = v.photo_key '
    'WHERE t.project_id = :project AND t.trashed_at IS NULL AND vs.trashed_at IS NULL '
    'ORDER BY t.start_utc DESC, t.track_key DESC LIMIT 1'
)
PLACE_SQL = text(
    'SELECT pp.country_code, pp.admin1, pp.locality, pp.geonames_id, g.admin1_name, pp.point_gers_id, '
    'gp.name AS point_name FROM photo_places pp '
    'LEFT JOIN geo_places g ON g.geonames_id = pp.geonames_id '
    'LEFT JOIN geo_points gp ON gp.gers_id = pp.point_gers_id WHERE pp.photo_key = :key'
)
FACES_SQL = text(
    'SELECT f.face_id, f.bbox, fs.person_state, fs.person_entity_key '
    'FROM faces f LEFT JOIN face_state fs ON fs.face_key = f.face_key '
    'WHERE f.photo_key = :key AND f.project_id = :project ORDER BY f.face_key'
)
MERGE_ENDS_SQL = text(
    'WITH RECURSIVE chain(start_key, entity_key, depth) AS ('
    'SELECT entity_key, entity_key, 0 FROM entity_state '
    'WHERE entity_key = ANY(:keys) AND project_id = :project '
    'UNION ALL SELECT c.start_key, es.merged_into, c.depth + 1 FROM chain c '
    'JOIN entity_state es ON es.entity_key = c.entity_key '
    'WHERE es.merged_into IS NOT NULL AND c.depth < :max_depth), '
    'ends AS (SELECT DISTINCT ON (start_key) start_key, entity_key FROM chain '
    'ORDER BY start_key, depth DESC) '
    'SELECT ends.start_key, e.entity_id, es.name FROM ends '
    'JOIN entities e ON e.entity_key = ends.entity_key '
    'JOIN entity_state es ON es.entity_key = ends.entity_key'
)
FILES_SQL = text(
    'SELECT role, storage_key, size_bytes FROM photo_files WHERE photo_key = :key '
    'AND project_id = :project ORDER BY role, storage_key'
)

ROLE_FILES_SQL = text(
    'SELECT storage_key FROM photo_files WHERE photo_key = :key AND project_id = :project '
    'AND role = :role ORDER BY storage_key'
)


# The id a photo derives from content (``content_image_id`` in ``src/services/near_duplicates/content_key.py``):
# the first 32 hex digits of the SHA-256 of the hex of the imohash, or of the SHA-256 after a collision. A photo
# edited in place keeps its id but not its bytes, so the id names the content only when it still equals one of
# these two derivations of the stored bytes.
def _id_of(column: str) -> str:
    return f"CAST(substr(encode(sha256(convert_to(encode(p.{column}, 'hex'), 'UTF8')), 'hex'), 1, 32) AS uuid)"


_NAMES_CONTENT = f'(p.image_id = {_id_of("imohash")} OR p.image_id = {_id_of("content_sha256")})'
IMAGE_PRESENT_SQL = text(
    'SELECT 1 FROM photos p WHERE p.project_id = :project AND p.image_id = :image_id '  # nosec B608  constant fragments; values are bound
    f'AND {_NAMES_CONTENT}'
)
IMAGE_PRESENT_UNLOCKED_SQL = text(
    'SELECT 1 FROM photos p WHERE p.project_id = :project AND p.image_id = :image_id '  # nosec B608  constant fragments; values are bound
    f'AND {_NAMES_CONTENT} '
    'AND NOT EXISTS (SELECT 1 FROM photo_state s WHERE s.photo_key = p.photo_key AND s.locked)'
)

MERGE_CHAIN_MAX = 16
"""How many ``merged_into`` hops are followed; the writer refuses a cycle, this bounds a damaged one."""


def _first(result: Result[Any]) -> dict[str, Any] | None:
    row = result.mappings().first()
    return None if row is None else dict(row)


@dataclass(frozen=True)
class ShownPhotoCounts:
    """Photos of the default list: all, and the ones with no date (``sum_timeline_now``)."""

    total: int
    undated: int


async def shown_photo_counts(session: AsyncSession, project_id: uuid.UUID) -> ShownPhotoCounts:
    """The default list's total and undated count: the sums the timeline's own totals are."""
    row = (
        await session.execute(
            SHOWN_SQL, {'project': project_id, 'undated': UNDATED_BUCKET, 'shown': SHOWN}
        )
    ).one()
    return ShownPhotoCounts(int(row.total), int(row.undated))


async def stored_photo_total(session: AsyncSession, project_id: uuid.UUID) -> int:
    """Every stored photo row of the project, trashed and hidden included, and every video's (``sum_photos_now``);
    take :func:`video_row_total` off for the photos."""
    return int((await session.execute(STORED_SQL, {'project': project_id})).scalar_one())


async def count_videos_and_tracks(session: AsyncSession, project_id: uuid.UUID) -> tuple[int, int]:
    """``(videos, tracks)`` of the project, one statement of two index-only counts."""
    row = (await session.execute(VIDEO_TRACK_SQL, {'project': project_id})).one()
    return int(row[0]), int(row[1])


async def favourites_count(session: AsyncSession, project_id: uuid.UUID) -> int:
    """The photos the Favourites list holds, exact, over ``ix_photo_state_favourite``."""
    return int((await session.execute(FAVOURITES_SQL, {'project': project_id})).scalar_one())


async def album_count(session: AsyncSession, project_id: uuid.UUID) -> int:
    """The albums the album list shows before a view: live, not hidden (a deleted album is hidden) and not
    merged into another (``ix_entity_state_list``)."""
    return int((await session.execute(ALBUMS_SQL, {'project': project_id})).scalar_one())


async def place_count(session: AsyncSession, project_id: uuid.UUID) -> int:
    """The distinct places of the project's photos (``ix_photo_places_filter``)."""
    return int((await session.execute(PLACES_SQL, {'project': project_id})).scalar_one())


async def place_count_where(
    session: AsyncSession,
    project_id: uuid.UUID,
    where: Sequence[str],
    params: Mapping[str, Any],
) -> int:
    """The distinct places of the project's photos that ``where`` keeps (the exclusion rules'
    conjuncts over ``photo_state s``, by its primary key; ``ix_photo_places_filter``)."""
    tests = ' AND '.join(where)
    statement = text(
        f'{PLACES_SQL.text} AND EXISTS (SELECT 1 FROM photo_state s '  # nosec B608  constant fragments; values are bound
        f'WHERE s.photo_key = photo_places.photo_key AND {tests})'
    )
    return int((await session.execute(statement, {**params, 'project': project_id})).scalar_one())


async def open_ledger_counts(
    session: AsyncSession, project_id: uuid.UUID, kinds: Sequence[str]
) -> Mapping[tuple[str, str], int]:
    """``(kind, state) -> rows`` of the pending and failed ledger rows of the photos for ``kinds``: one grouped
    read of ``ix_analysis_ledger_open``, which holds only the rows that are not done."""
    rows = await session.execute(LEDGER_OPEN_SQL, {'project': project_id, 'kinds': list(kinds)})
    return {(r.kind, r.state): int(r.n) for r in rows}


async def video_row_total(session: AsyncSession, project_id: uuid.UUID) -> int:
    """Every registered video of the project, trashed included: the part of :func:`stored_photo_total`
    that is no photo."""
    return int((await session.execute(VIDEO_ROWS_SQL, {'project': project_id})).scalar_one())


# --- one photo's detail: each statement loads by the photo's key -------------------------------------


async def photo_base(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int
) -> Mapping[str, Any] | None:
    """The photo with its read capture and its folded state: three primary-key lookups."""
    result = await session.execute(
        BASE_SQL, {'key': photo_key, 'project': project_id, 'name_key': CLIENT_NAME_KEY}
    )
    return _first(result)


async def object_counts(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int
) -> list[tuple[str, int]]:
    """``(class name, items)`` of the photo's kept items, most first; an item with no class of its
    own counts under the detector's name (``ix_item_state_photo_rank``, ``project_classes_pkey``)."""
    rows = await session.execute(OBJECTS_SQL, {'key': photo_key, 'project': project_id})
    return [(r.class_name, r.n) for r in rows]


async def photo_text_lines(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_key: int,
    *,
    hide_marked: bool,
    cap: int,
) -> list[Mapping[str, Any]]:
    """The whole-photo lines of a photo in reading order (CT1), at most ``cap``; ``hide_marked`` leaves
    out a line that lies on a box of a region marked as plate text."""
    rows = await session.execute(
        TEXT_LINES_SQL,
        {
            'key': photo_key,
            'project': project_id,
            'hide': hide_marked,
            'share': LINE_OVERLAP,
            'cap': cap,
        },
    )
    return [dict(r) for r in rows.mappings()]


async def motion_reason(session: AsyncSession, photo_key: int) -> str | None:
    """The code the motion-photo check ended with for the photo (``analysis_ledger`` primary key
    ``(photo_key, kind)``); ``None`` when it has not run or kept a clip."""
    result = await session.execute(MOTION_REASON_SQL, {'key': photo_key})
    return result.scalar_one_or_none()


async def text_read(session: AsyncSession, photo_key: int) -> tuple[str | None, str | None]:
    """``(state, reason)`` of the photo's text-reader ledger row (primary key ``(photo_key, kind)``); both ``None``
    for a photo that has no row."""
    row = (await session.execute(TEXT_READ_SQL, {'key': photo_key})).one_or_none()
    return (None, None) if row is None else (row.state, row.reason)


async def photo_collections(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int
) -> list[Mapping[str, Any]]:
    """The photo's keywords and albums, one statement: kind, name, path and wire id of each entity
    the photo is a member of (``ix_membership_state_subject``, then the entity's primary keys)."""
    rows = await session.execute(COLLECTIONS_SQL, {'key': photo_key, 'project': project_id})
    return [dict(r) for r in rows.mappings()]


async def photo_signal_row(session: AsyncSession, photo_key: int) -> Mapping[str, Any] | None:
    """The photo's scores (``photo_signals`` primary key)."""
    return _first(await session.execute(SIGNALS_SQL, {'key': photo_key}))


async def covering_track(
    session: AsyncSession, project_id: uuid.UUID, taken_utc: dt.datetime
) -> uuid.UUID | None:
    """The latest-starting track whose time range holds ``taken_utc``: exact, through
    ``ix_media_tracks_span`` (read for the bound project by ``op_tracks_spanning``: ``@>`` is not
    leakproof)."""
    result = await session.execute(TRACK_SQL, {'project': project_id, 't': taken_utc})
    return result.scalar_one_or_none()


async def place_row(session: AsyncSession, photo_key: int) -> Mapping[str, Any] | None:
    """The photo's place with the first-level name of its place and the name of its landmark
    (``photo_places`` primary key, then the ``geo_places`` and ``geo_points`` primary keys)."""
    return _first(await session.execute(PLACE_SQL, {'key': photo_key}))


async def photo_faces(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int
) -> list[Mapping[str, Any]]:
    """The photo's faces with the person each was given (``ix_faces_photo_key``, ``face_state`` primary key)."""
    rows = await session.execute(FACES_SQL, {'key': photo_key, 'project': project_id})
    return [dict(r) for r in rows.mappings()]


async def merged_person_ends(
    session: AsyncSession, project_id: uuid.UUID, entity_keys: Sequence[int]
) -> dict[int, tuple[uuid.UUID, str | None]]:
    """``entity key -> (wire id, name)`` of the person each key ends in after following
    ``merged_into``: one recursive statement over ``entity_state``'s primary key for all keys."""
    if not entity_keys:
        return {}
    rows = await session.execute(
        MERGE_ENDS_SQL,
        {'keys': sorted(set(entity_keys)), 'project': project_id, 'max_depth': MERGE_CHAIN_MAX},
    )
    return {r.start_key: (r.entity_id, r.name) for r in rows}


async def photo_member_files(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int
) -> list[tuple[str, str, int]]:
    """``(role, storage_key, size_bytes)`` of the photo's other files in ``(role, storage_key)``
    order (``photo_files`` primary key)."""
    rows = await session.execute(FILES_SQL, {'key': photo_key, 'project': project_id})
    return [(r.role, r.storage_key, r.size_bytes) for r in rows]


async def role_file_keys(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int, role: str
) -> list[str]:
    """The storage keys of the photo's files of one role in key order (``photo_files`` primary key)."""
    rows = await session.execute(
        ROLE_FILES_SQL, {'key': photo_key, 'project': project_id, 'role': role}
    )
    return [r.storage_key for r in rows]


async def image_present(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID, *, include_locked: bool
) -> bool:
    """Whether the project holds a photo whose bytes this content-derived id names (``uq_photos_image_id``); a
    photo edited in place keeps its id, so it is not held under it any more. A photo in the locked folder only
    with ``include_locked`` (the request's session has the folder open)."""
    statement = IMAGE_PRESENT_SQL if include_locked else IMAGE_PRESENT_UNLOCKED_SQL
    result = await session.execute(statement, {'project': project_id, 'image_id': image_id})
    return result.first() is not None

"""The statements that take plate text out of the stored rows (sinks S1, S2 and S4 of
chapter 5; the claims of S3 are in :mod:`src.db.repos.plate_text_claims`, the count of the word-search
document in :mod:`src.db.repos.search_copy`).

They serve the purge, one chunk of photos at a time: the page of photos, the items of the purge's scope,
the items that hold a reading, the delete of their ``box_texts`` rows and crop lines, and the count of
every sink. The whole-photo copy-text lines are not plate text and no statement here touches them.
Every statement names the project and runs in the caller's session; none commits. ``readings_left`` is the cheap
project-wide question of the periodic check. The plate text of videos (readings of still boxes, the folded text of their
boxes, alerts found by plate text and the known vehicles) has its own statements at the end, taken a limited number of
rows at a time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import BigInteger, Text, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY

from src.db.repos.plate_text_claims import IN_SCOPE, TEXT_CLAIM
from src.db.repos.search_copy import photos_holding_object_text
from src.db.repos.text_search import count_box_text, put_line_text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())

# The next photos of the project above the cursor: ix_photos_project_photo, in key order, bounded.
PHOTO_PAGE: Final = text(
    'SELECT photo_key FROM photos WHERE project_id = :project AND photo_key > :after '
    'ORDER BY photo_key LIMIT :limit'
)

# The items of the photos (ix_items_photo_key) in the purge's scope: every item when no class is
# named, else an item whose class name (pk_item_state, project_classes) or detector proposal name
# (uq_detections_item_analyser) is one of the lower-case ``classes``, or that a claim ever named so
# (ix_claims_photo; a class set and then moved away from, withdrawn ones too): the items the region
# stage reads (``in_parent_classes``), whose boxes are the plate text the profile marks, and
# whose readings outlive a relabel. Each test is a scalar sub-query with ``LIMIT 1``, which
# PostgreSQL plans per outer item and never hashes: an ``EXISTS`` inside an ``OR`` may become a
# hashed sub-plan that reads every item of the project in the classes (a quarter of a library) on
# each chunk, where the chunk's own keys bound this form. The arrays are cast: an empty list
# reaches the server with no type, and ``cardinality`` of an untyped parameter is a polymorphic
# position PostgreSQL cannot resolve.
SCOPED_ITEMS: Final = text(
    'SELECT i.item_key FROM items i WHERE i.project_id = :project '  # nosec B608
    'AND i.photo_key = ANY(CAST(:photos AS bigint[])) '
    'AND (cardinality(CAST(:classes AS text[])) = 0 '
    'OR (SELECT 1 FROM item_state s JOIN project_classes k '
    'ON k.project_id = s.project_id AND k.class_id = s.class_id '
    'WHERE s.project_id = :project AND s.item_key = i.item_key '
    'AND lower(k.name) = ANY(CAST(:classes AS text[])) LIMIT 1) IS NOT NULL '
    'OR (SELECT 1 FROM detections d WHERE d.project_id = :project '
    'AND d.item_key = i.item_key AND lower(d.proposal_name) = ANY(CAST(:classes AS text[])) '
    'LIMIT 1) IS NOT NULL '
    'OR (SELECT 1 FROM claims c WHERE c.project_id = :project AND c.photo_key = i.photo_key '
    'AND c.subject_crop_id = i.crop_id '
    "AND lower(c.payload ->> 'class_name') = ANY(CAST(:classes AS text[])) LIMIT 1) IS NOT NULL) "
    'ORDER BY i.item_key'
).bindparams(bindparam('photos', type_=_KEYS), bindparam('classes', type_=ARRAY(Text())))

_TEXT_STATE = '(b.text IS NOT NULL OR b.text_fold IS NOT NULL OR b.text_frame IS NOT NULL)'

# The claims of the photos in scope (:data:`~src.db.repos.plate_text_claims.IN_SCOPE`: those of an
# item that no longer exists too), by ix_claims_photo; the caller adds the kind and the reading.
_HOLDING_CLAIMS = (
    'FROM claims c '
    "WHERE c.project_id = :project AND c.subject_kind = 'box' "
    f'AND c.photo_key = ANY(CAST(:photos AS bigint[])) AND {IN_SCOPE}'
)

# The given items (the primary key) that hold a reading in any sink the purge reaches: a box_texts
# row (uq_region_boxes_item_box, then the primary key), a box_state row (uq_box_state_item_box), a
# crop line (ix_text_lines_item_key) or a box claim with text (ix_claims_photo).
AFFECTED_ITEMS: Final = text(
    'SELECT i.item_key FROM items i WHERE i.project_id = :project AND i.item_key = ANY(:items) '  # nosec B608
    'AND (EXISTS (SELECT 1 FROM region_boxes rb JOIN box_texts bt ON bt.box_key = rb.box_key '
    'WHERE rb.project_id = :project AND rb.item_key = i.item_key) '
    f'OR EXISTS (SELECT 1 FROM box_state b WHERE b.project_id = :project '
    f'AND b.item_key = i.item_key AND {_TEXT_STATE}) '
    'OR EXISTS (SELECT 1 FROM text_lines tl WHERE tl.project_id = :project '
    'AND tl.item_key = i.item_key) '
    'OR EXISTS (SELECT 1 FROM claims c WHERE c.project_id = :project AND c.photo_key = i.photo_key '
    f"AND c.subject_crop_id = i.crop_id AND c.subject_kind = 'box' AND {TEXT_CLAIM})) "
    'ORDER BY i.item_key'
).bindparams(bindparam('items', type_=_KEYS))

# Every reading of every item (any reader, the vote rows too): by the box keys of the items.
DELETE_BOX_TEXTS: Final = text(
    'DELETE FROM box_texts WHERE project_id = :project AND box_key IN '
    '(SELECT box_key FROM region_boxes WHERE project_id = :project AND item_key = ANY(:items)) '
    'RETURNING box_key'
).bindparams(bindparam('items', type_=_KEYS))

# The crop OCR lines of the items (ix_text_lines_item_key); the word copy goes with them.
DELETE_CROP_LINES: Final = text(
    'DELETE FROM text_lines WHERE project_id = :project AND item_key = ANY(:items) '
    'RETURNING item_key'
).bindparams(bindparam('items', type_=_KEYS))

# What the chunk still holds, per sink: the items' box_texts rows, box_state rows with text, claims
# with a reading and crop lines.
CHUNK_COUNTS: Final = text(
    'SELECT (SELECT count(*) FROM box_texts bt JOIN region_boxes rb ON rb.box_key = bt.box_key '  # nosec B608
    'WHERE bt.project_id = :project AND rb.project_id = :project AND rb.item_key = ANY(:items)) '
    'AS box_texts, '
    '(SELECT count(*) FROM box_state b WHERE b.project_id = :project AND b.item_key = ANY(:items) '
    f'AND {_TEXT_STATE}) AS box_state, '
    f"(SELECT count(*) {_HOLDING_CLAIMS} AND c.kind = 'box_text_set' AND {TEXT_CLAIM}) "
    'AS claims_text_set, '
    f"(SELECT count(*) {_HOLDING_CLAIMS} AND c.kind = 'box_created' AND {TEXT_CLAIM}) "
    'AS claims_created_with_text, '
    '(SELECT count(*) FROM text_lines tl WHERE tl.project_id = :project '
    'AND tl.item_key = ANY(:items)) AS crop_lines'
).bindparams(bindparam('items', type_=_KEYS), bindparam('photos', type_=_KEYS))

_ROW_SINKS: Final = (
    'box_texts',
    'box_state',
    'claims_text_set',
    'claims_created_with_text',
    'crop_lines',
)
SINKS: Final = (*_ROW_SINKS, 'txt', 'photo_search')
"""The counted sinks: those of ``CHUNK_COUNTS``, in its order, then the scoped items that still have a row in the
fragment copy ``txt.item_box_text`` (S4, :func:`~src.db.repos.text_search.count_box_text`, the one function of the
copy that counts), then the photos whose word-search document still holds a reading
(:func:`~src.db.repos.search_copy.photos_holding_object_text`)."""


# Whether the project holds a reading in the two stores every reading of a library passes through, each a LIMIT 1
# probe by an index that starts with the project: ix_box_texts_project_id here, the text-search copy through
# ``txt.box_text_count``. A project that holds none reads an empty index range, however big its neighbours are. Not
# the purge's own count: that one rebuilds the search document of every photo to compare it, which the periodic
# check cannot do for a library of millions.
READINGS_LEFT: Final = text(
    'SELECT count(*) AS box_texts FROM (SELECT 1 FROM box_texts WHERE project_id = :project LIMIT 1) b'  # nosec B608
)


async def readings_left(session: AsyncSession, project: uuid.UUID) -> dict[str, int]:
    """Whether the project still holds a reading, per store (0 or 1 each): ``box_texts``, the fragment
    copy ``txt`` and the plate text of videos (:data:`VIDEO_SINKS`). Read only, cheap at any size; the periodic purge
    check asks it of a library that is ``off``.
    The readings of a library are in ``box_texts`` and the copy is built from the folded text of its boxes, so a
    reading that is gone from both has no other trace than a stale search document, which only the purge job
    counts."""
    row = (await session.execute(READINGS_LEFT, {'project': project})).one()
    return {
        'box_texts': int(row.box_texts),
        'txt': await count_box_text(session, None, 1),
        **await video_left(session, project),
    }


# Whether the project has a text-reading run that started more than :days ago: the range of ix_region_text_runs_project
# (project, started_at DESC) below the cutoff, one row. The daily retention tick asks it before starting a job, so a
# project with no old run costs one index probe.
RUN_BEFORE: Final = text(
    'SELECT EXISTS (SELECT 1 FROM region_text_runs WHERE project_id = :project '  # nosec B608
    'AND started_at < now() - make_interval(days => :days)) AS found'
)

# The given items (the primary key) whose readings are all older than :days and that hold at least one: the age of a
# reading is the start of its run (box_texts.run_id, the primary key of region_text_runs). An item with one newer
# reading stays whole, a reading with no run (a vote row) does not decide. Both tests walk the item's boxes by
# uq_region_boxes_item_box and the readings by the primary key of box_texts.
ITEMS_READ_BEFORE: Final = text(
    'SELECT i.item_key FROM items i WHERE i.project_id = :project AND i.item_key = ANY(:items) '  # nosec B608
    'AND EXISTS (SELECT 1 FROM region_boxes rb JOIN box_texts bt ON bt.box_key = rb.box_key '
    'JOIN region_text_runs r ON r.id = bt.run_id AND r.project_id = bt.project_id '
    'WHERE rb.project_id = :project AND rb.item_key = i.item_key '
    'AND r.started_at < now() - make_interval(days => :days)) '
    'AND NOT EXISTS (SELECT 1 FROM region_boxes rb JOIN box_texts bt ON bt.box_key = rb.box_key '
    'JOIN region_text_runs r ON r.id = bt.run_id AND r.project_id = bt.project_id '
    'WHERE rb.project_id = :project AND rb.item_key = i.item_key '
    'AND r.started_at >= now() - make_interval(days => :days)) '
    'ORDER BY i.item_key'
).bindparams(bindparam('items', type_=_KEYS))


async def has_run_before(session: AsyncSession, project: uuid.UUID, days: int) -> bool:
    """Whether the project has a reading run older than ``days`` days (the cheap check of the retention tick)."""
    return bool(
        (await session.execute(RUN_BEFORE, {'project': project, 'days': days})).scalar_one()
    )


async def items_read_before(
    session: AsyncSession, project: uuid.UUID, items: Sequence[int], days: int
) -> list[int]:
    """The ``items`` whose readings are all older than ``days`` days and that hold one, ascending."""
    if not items:
        return []
    rows = await session.execute(
        ITEMS_READ_BEFORE, {'project': project, 'items': list(items), 'days': days}
    )
    return [r.item_key for r in rows]


async def photo_page(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[int]:
    """The next ``limit`` photo keys of the project above ``after``, ascending."""
    rows = await session.execute(PHOTO_PAGE, {'project': project, 'after': after, 'limit': limit})
    return [r.photo_key for r in rows]


async def scoped_items(
    session: AsyncSession, project: uuid.UUID, photos: Sequence[int], classes: Sequence[str]
) -> list[int]:
    """The items of ``photos`` in the purge's scope (every item when ``classes`` is empty), ascending."""
    rows = await session.execute(
        SCOPED_ITEMS, {'project': project, 'photos': list(photos), 'classes': list(classes)}
    )
    return [r.item_key for r in rows]


async def affected_items(
    session: AsyncSession, project: uuid.UUID, items: Sequence[int]
) -> list[int]:
    """The ``items`` that hold a reading in a sink the purge reaches, ascending."""
    if not items:
        return []
    rows = await session.execute(AFFECTED_ITEMS, {'project': project, 'items': list(items)})
    return [r.item_key for r in rows]


async def delete_box_texts(session: AsyncSession, project: uuid.UUID, items: Sequence[int]) -> int:
    """Delete every ``box_texts`` row of the items' boxes; how many went."""
    if not items:
        return 0
    rows = await session.execute(DELETE_BOX_TEXTS, {'project': project, 'items': list(items)})
    return len(rows.all())


async def delete_crop_lines(session: AsyncSession, project: uuid.UUID, items: Sequence[int]) -> int:
    """Delete the crop OCR lines of the items and the word copy built from them; how many lines went."""
    if not items:
        return 0
    rows = await session.execute(DELETE_CROP_LINES, {'project': project, 'items': list(items)})
    gone = [r.item_key for r in rows]
    await put_line_text(session, dict.fromkeys(set(gone)))
    return len(gone)


async def chunk_counts(
    session: AsyncSession, project: uuid.UUID, photos: Sequence[int], items: Sequence[int]
) -> dict[str, int]:
    """What the scoped ``items`` hold per sink (:data:`SINKS`), the claims of the ``photos`` that
    hold a reading and are in scope (those of an item that no longer exists too), the ``items`` that
    still have a fragment-copy row and the ``photos`` whose word-search document holds the text of a
    scoped item's box."""
    row = (
        await session.execute(
            CHUNK_COUNTS,
            {'project': project, 'photos': list(photos), 'items': list(items)},
        )
    ).one()
    found = {name: int(getattr(row, name)) for name in _ROW_SINKS}
    found['txt'] = await count_box_text(session, items) if items else 0
    found['photo_search'] = await photos_holding_object_text(session, project, photos, items)
    return found


# --- the plate text of videos, libraries only (plan 15 section 4.7) ----------------------------------------------
# Readings sit in ``still_box_texts`` (one per still box and reader) and are folded onto the ``region`` row of
# ``video_still_boxes``; the box stays, as a photo's box does, and loses its text columns (the generated keys follow).
# Statements take ``:limit`` rows at a time so a chunk is one short transaction.

VIDEO_SINKS: Final = ('still_box_texts', 'video_box_text', 'text_alerts', 'known_vehicles')
"""The counted video sinks: readings, boxes that hold a folded text, alerts found by plate text, and the person's own
list of known vehicles (their plate text)."""

_CLEAR_BOX_TEXT = (
    'UPDATE video_still_boxes SET text = NULL, text_fold = NULL, text_tier = NULL, text_choice = NULL, '
    'text_disagreement = NULL, text_reader = NULL, text_conf_char_min = NULL '
)

# The first readings of the project by its index ``ix_still_box_texts_project_id``, deleted by the primary key.
DELETE_VIDEO_READINGS: Final = text(
    'DELETE FROM still_box_texts WHERE project_id = :project AND still_box_key IN '  # nosec B608
    '(SELECT still_box_key FROM still_box_texts WHERE project_id = :project LIMIT :limit) '
    'RETURNING still_box_key'
)

# The boxes whose readings are all older than :days: the oldest readings by ``ix_still_box_texts_read`` (project, read_at)
# with no newer reading of the same box (the primary key). A box with one newer reading stays whole.
VIDEO_BOXES_READ_BEFORE: Final = text(
    'SELECT t.still_box_key FROM still_box_texts t WHERE t.project_id = :project '  # nosec B608
    'AND t.read_at < now() - make_interval(days => :days) '
    'AND NOT EXISTS (SELECT 1 FROM still_box_texts n WHERE n.still_box_key = t.still_box_key '
    'AND n.read_at >= now() - make_interval(days => :days)) '
    'ORDER BY t.read_at LIMIT :limit'
)

DELETE_READINGS_OF: Final = text(
    'DELETE FROM still_box_texts WHERE project_id = :project AND still_box_key = ANY(:keys) '  # nosec B608
    'RETURNING still_box_key'
).bindparams(bindparam('keys', type_=_KEYS))

CLEAR_BOX_TEXT: Final = text(
    f'{_CLEAR_BOX_TEXT}WHERE project_id = :project AND still_box_key = ANY(:keys) '  # nosec B608
    'AND text_fold IS NOT NULL RETURNING still_box_key'
).bindparams(bindparam('keys', type_=_KEYS))

# Boxes that hold a folded text with no reading behind it, by ``ix_video_still_boxes_text``.
CLEAR_TEXT_BOXES: Final = text(
    f'{_CLEAR_BOX_TEXT}WHERE still_box_key IN (SELECT still_box_key FROM video_still_boxes '  # nosec B608
    'WHERE project_id = :project AND text_fold IS NOT NULL ORDER BY text_fold LIMIT :limit) '
    'RETURNING still_box_key'
)

# Alerts found by plate text, by ``ix_following_alerts_text`` (project, updated_at); their sightings go by cascade.
DELETE_TEXT_ALERTS: Final = text(
    'DELETE FROM following_alerts WHERE project_id = :project AND alert_key IN '  # nosec B608
    "(SELECT alert_key FROM following_alerts WHERE project_id = :project AND identity_kind = 'text' "
    'LIMIT :limit) RETURNING alert_key'
)
DELETE_TEXT_ALERTS_BEFORE: Final = text(
    'DELETE FROM following_alerts WHERE project_id = :project AND alert_key IN '  # nosec B608
    "(SELECT alert_key FROM following_alerts WHERE project_id = :project AND identity_kind = 'text' "
    'AND updated_at < now() - make_interval(days => :days) ORDER BY updated_at LIMIT :limit) '
    'RETURNING alert_key'
)

# The person's known vehicles, by the primary key (project, text_fold).
DELETE_KNOWN: Final = text(
    'DELETE FROM following_known WHERE project_id = :project AND text_fold IN '  # nosec B608
    '(SELECT text_fold FROM following_known WHERE project_id = :project LIMIT :limit) '
    'RETURNING text_fold'
)

VIDEO_COUNTS: Final = text(
    'SELECT (SELECT count(*) FROM still_box_texts WHERE project_id = :project) AS still_box_texts, '  # nosec B608
    '(SELECT count(*) FROM video_still_boxes WHERE project_id = :project AND text_fold IS NOT NULL) '
    'AS video_box_text, '
    "(SELECT count(*) FROM following_alerts WHERE project_id = :project AND identity_kind = 'text') "
    'AS text_alerts, '
    '(SELECT count(*) FROM following_known WHERE project_id = :project) AS known_vehicles'
)

# Whether a video holds plate text, one ``LIMIT 1`` probe per store, each by an index that starts with the project:
# ``ix_still_box_texts_project_id``, ``ix_video_still_boxes_text``, ``ix_following_alerts_text``, ``pk_following_known``.
VIDEO_LEFT: Final = text(
    'SELECT (SELECT count(*) FROM (SELECT 1 FROM still_box_texts WHERE project_id = :project LIMIT 1) a) '  # nosec B608
    'AS still_box_texts, '
    '(SELECT count(*) FROM (SELECT 1 FROM video_still_boxes WHERE project_id = :project '
    'AND text_fold IS NOT NULL LIMIT 1) b) AS video_box_text, '
    "(SELECT count(*) FROM (SELECT 1 FROM following_alerts WHERE project_id = :project AND identity_kind = 'text' "
    'LIMIT 1) c) AS text_alerts, '
    '(SELECT count(*) FROM (SELECT 1 FROM following_known WHERE project_id = :project LIMIT 1) d) '
    'AS known_vehicles'
)

# Whether the project has a video reading, or a text alert, last touched more than :days ago: one row of the range of
# ``ix_still_box_texts_read`` and of ``ix_following_alerts_text`` below the cutoff (the retention tick's cheap question).
VIDEO_BEFORE: Final = text(
    'SELECT EXISTS (SELECT 1 FROM still_box_texts WHERE project_id = :project '  # nosec B608
    'AND read_at < now() - make_interval(days => :days)) '
    "OR EXISTS (SELECT 1 FROM following_alerts WHERE project_id = :project AND identity_kind = 'text' "
    'AND updated_at < now() - make_interval(days => :days)) AS found'
)


async def video_left(session: AsyncSession, project: uuid.UUID) -> dict[str, int]:
    """Whether the project's videos still hold plate text, per store (0 or 1 each). Read only, cheap at any size."""
    row = (await session.execute(VIDEO_LEFT, {'project': project})).one()
    return {name: int(getattr(row, name)) for name in VIDEO_SINKS}


async def video_counts(session: AsyncSession, project: uuid.UUID) -> dict[str, int]:
    """What the project's videos hold per sink (:data:`VIDEO_SINKS`); read only, for the dry run."""
    row = (await session.execute(VIDEO_COUNTS, {'project': project})).one()
    return {name: int(getattr(row, name)) for name in VIDEO_SINKS}


async def video_before(session: AsyncSession, project: uuid.UUID, days: int) -> bool:
    """Whether a video reading or a text alert is older than ``days`` days (the retention tick's check)."""
    return bool(
        (await session.execute(VIDEO_BEFORE, {'project': project, 'days': days})).scalar_one()
    )


async def delete_video_readings(session: AsyncSession, project: uuid.UUID, limit: int) -> list[int]:
    """Delete up to ``limit`` readings of the project's still boxes; the box keys they belonged to."""
    rows = await session.execute(DELETE_VIDEO_READINGS, {'project': project, 'limit': limit})
    return [r.still_box_key for r in rows]


async def boxes_read_before(
    session: AsyncSession, project: uuid.UUID, days: int, limit: int
) -> list[int]:
    """Up to ``limit`` still boxes whose readings are all older than ``days`` days, oldest first."""
    rows = await session.execute(
        VIDEO_BOXES_READ_BEFORE, {'project': project, 'days': days, 'limit': limit}
    )
    return sorted({r.still_box_key for r in rows})


async def delete_readings_of(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> int:
    """Delete every reading of the still boxes; how many went."""
    if not keys:
        return 0
    rows = await session.execute(DELETE_READINGS_OF, {'project': project, 'keys': list(keys)})
    return len(rows.all())


async def clear_box_text(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> int:
    """Clear the folded text of the still boxes (the boxes stay); how many held one."""
    if not keys:
        return 0
    rows = await session.execute(CLEAR_BOX_TEXT, {'project': project, 'keys': list(keys)})
    return len(rows.all())


async def clear_text_boxes(session: AsyncSession, project: uuid.UUID, limit: int) -> int:
    """Clear the folded text of up to ``limit`` still boxes that still hold one; how many went."""
    rows = await session.execute(CLEAR_TEXT_BOXES, {'project': project, 'limit': limit})
    return len(rows.all())


async def delete_text_alerts(
    session: AsyncSession, project: uuid.UUID, limit: int, days: int | None = None
) -> int:
    """Delete up to ``limit`` alerts found by plate text (with ``days``, those last touched more than that long ago);
    how many went."""
    if days is None:
        rows = await session.execute(DELETE_TEXT_ALERTS, {'project': project, 'limit': limit})
    else:
        rows = await session.execute(
            DELETE_TEXT_ALERTS_BEFORE, {'project': project, 'limit': limit, 'days': days}
        )
    return len(rows.all())


async def delete_known(session: AsyncSession, project: uuid.UUID, limit: int) -> int:
    """Delete up to ``limit`` of the person's known vehicles; how many went."""
    rows = await session.execute(DELETE_KNOWN, {'project': project, 'limit': limit})
    return len(rows.all())

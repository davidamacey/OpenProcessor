"""The statements that take text on an object out of the stored rows (sinks S1, S2, S4 and S5 of
chapter 5; the claims of S3 are in :mod:`src.db.repos.identity_text_claims`, the count of the word-search
document in :mod:`src.db.repos.search_copy`).

``drop_overlapping_lines`` is the scrub of S5: the whole-photo OCR lines that sit at least half inside
a box of the given items are deleted, and the photos that lost a line are returned for the search
copy's refresh. The rest serves the purge, one chunk of photos at a time: the page of photos, the items
of the purge's scope, the items that hold a reading, the delete of their ``box_texts`` rows and crop
lines, and the count of every sink. Every statement names the project and runs in the caller's session;
none commits. ``readings_left`` is the cheap project-wide question of the periodic check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import BigInteger, Text, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY

from src.db.repos.identity_text_claims import IN_SCOPE, TEXT_CLAIM
from src.db.repos.search_copy import photos_holding_object_text
from src.db.repos.text_search import count_box_text, put_line_text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

LINE_OVERLAP: Final = 0.5
"""The share of a whole-photo line that lies inside a box for the line to count as text on it."""

_KEYS = ARRAY(BigInteger())

# A line and a box are ``[x1, y1, x2, y2]`` in the photo's frame (``text_lines.box_norm``,
# ``box_state.bbox``; SQL arrays count from 1). The line goes when the area it shares with one box is
# at least LINE_OVERLAP of its own area. Boxes of any state count: a rejected plate box still marks
# where the text is. ix_text_lines_photo_key (photo), the items' primary key, uq_box_state_item_box.
LINE_ON_BOX = (
    'greatest(0, least(tl.box_norm[3], b.bbox[3]) - greatest(tl.box_norm[1], b.bbox[1])) '
    '* greatest(0, least(tl.box_norm[4], b.bbox[4]) - greatest(tl.box_norm[2], b.bbox[2])) '
    '>= :share * (tl.box_norm[3] - tl.box_norm[1]) * (tl.box_norm[4] - tl.box_norm[2]) '
    'AND (tl.box_norm[3] - tl.box_norm[1]) * (tl.box_norm[4] - tl.box_norm[2]) > 0'
)
DROP_OVERLAPPING_LINES: Final = text(
    'DELETE FROM text_lines tl USING items i, box_state b '  # nosec B608 constant fragments only
    'WHERE i.project_id = :project AND i.item_key = ANY(:items) AND b.item_key = i.item_key '
    'AND b.project_id = :project AND tl.project_id = :project AND tl.photo_key = i.photo_key '
    f'AND tl.item_key IS NULL AND {LINE_ON_BOX} RETURNING tl.photo_key'
).bindparams(bindparam('items', type_=_KEYS))


async def drop_overlapping_lines(
    session: AsyncSession, project: uuid.UUID, item_keys: Iterable[int]
) -> list[int]:
    """Delete the whole-photo lines at least half inside a box of ``item_keys``; the photo key of
    each line deleted, ascending (a photo that lost two lines is named twice). Idempotent: a second
    call finds nothing."""
    keys = sorted(set(item_keys))
    if not keys:
        return []
    rows = await session.execute(
        DROP_OVERLAPPING_LINES, {'items': keys, 'project': project, 'share': LINE_OVERLAP}
    )
    return sorted(r.photo_key for r in rows)


# The next photos of the project above the cursor: ix_photos_project_photo, in key order, bounded.
PHOTO_PAGE: Final = text(
    'SELECT photo_key FROM photos WHERE project_id = :project AND photo_key > :after '
    'ORDER BY photo_key LIMIT :limit'
)

# The items of the photos (ix_items_photo_key) in the purge's scope: every item when no class is
# named, else an item whose class name (pk_item_state, project_classes) or detector proposal name
# (uq_detections_item_analyser) is one of the lower-case ``classes``, or that a claim ever named so
# (ix_claims_photo; a class set and then moved away from, withdrawn ones too): the items the region
# stage reads (``in_parent_classes``), whose boxes are the identity text the profile marks, and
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

# The claims of the photos in scope (:data:`~src.db.repos.identity_text_claims.IN_SCOPE`: those of an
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
# with a reading, crop lines, and the whole-photo lines on a box (the scrub's own predicate).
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
    'AND tl.item_key = ANY(:items)) AS crop_lines, '
    '(SELECT count(DISTINCT tl.line_key) FROM text_lines tl JOIN items i ON i.photo_key = tl.photo_key '
    'JOIN box_state b ON b.item_key = i.item_key '
    'WHERE tl.project_id = :project AND i.project_id = :project AND b.project_id = :project '
    'AND tl.item_key IS NULL AND i.item_key = ANY(:items) '
    f'AND {LINE_ON_BOX}) AS lines'
).bindparams(bindparam('items', type_=_KEYS), bindparam('photos', type_=_KEYS))

_ROW_SINKS: Final = (
    'box_texts',
    'box_state',
    'claims_text_set',
    'claims_created_with_text',
    'crop_lines',
    'lines',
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
    """Whether the project still holds a reading, per store (0 or 1 each): ``box_texts`` and the fragment
    copy ``txt``. Read only, cheap at any size; the periodic purge check asks it of a library that is ``off``.
    The readings of a library are in ``box_texts`` and the copy is built from the folded text of its boxes, so a
    reading that is gone from both has no other trace than a stale search document, which only the purge job
    counts."""
    row = (await session.execute(READINGS_LEFT, {'project': project})).one()
    return {
        'box_texts': int(row.box_texts),
        'txt': await count_box_text(session, None, 1),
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
            {
                'project': project,
                'photos': list(photos),
                'items': list(items),
                'share': LINE_OVERLAP,
            },
        )
    ).one()
    found = {name: int(getattr(row, name)) for name in _ROW_SINKS}
    found['txt'] = await count_box_text(session, items) if items else 0
    found['photo_search'] = await photos_holding_object_text(session, project, photos, items)
    return found

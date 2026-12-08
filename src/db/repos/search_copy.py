"""The word-search copy of a photo: ``photo_search.doc`` from its title, caption, keywords, text and the
text read on its objects (a registration plate).

``photo_search`` is derived: it is rebuilt from the record, and this is its one writer. The
``photo_state`` writer (:func:`src.db.repos.photo_state.store_photo_states`) runs :func:`refresh` in
its own transaction for every photo it inserts or whose title or caption changes, so acts, undo, the
metadata re-read and ingest all keep it current; a keyword rename runs it for the keyword's photos,
and ingest after a photo's text lines are stored. Text search configuration ``op_simple``
(:mod:`src.db.search_config`: no stemming, so a name or a plate matches as written, and accent-blind):
PostgreSQL 18, "Controlling Text Search". :func:`rebuild_sql` is the same statement over every photo, for
the revision that changes the configuration.

The text read on objects is the plate text of a library. It is stored in the document under the tsvector
weight :data:`IDENTITY_TEXT_WEIGHT` (``setweight``: PostgreSQL 18, "Manipulating Documents"), every other text under
the default weight, so one document and one GIN index serve both questions of the word search: with plate text
(the library's mode is ``raw``) and without it (``off`` by the policy row or the deployment ceiling, whatever
readings an earlier ``raw`` period left in the document). The weight is the word search's own marker; the
query side drops it (``public.op_search_query`` and ``public.op_search_doc``, revision
``0067_plate_search_weight``), so turning a library ``off`` hides its plate text from search at once, with no
rebuild, and the purge job removes it from the documents afterwards. A whole-photo line that lies on a stored box
(:mod:`src.db.repos.line_on_box`) is plate text read a second time as ordinary text: it is left out of the document in
every mode (revision ``0068_plate_line_search`` made the stored documents again), so the plate reaches the search only
through the box reading and its weight.
"""

from __future__ import annotations

from itertools import batched
from typing import TYPE_CHECKING, Final

from sqlalchemy import text

from src.db.repos.line_on_box import LINE_OVERLAP, line_on_box
from src.db.search_config import SEARCH_CONFIG


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

CHUNK = 1000
IDENTITY_TEXT_WEIGHT: Final = 'C'
"""The tsvector weight label of text read on objects. The query side keeps ``ABD`` while plate text is hidden
(``0067_plate_search_weight``); the two must agree, which ``tests/db/test_plate_search_mode_db.py`` proves."""

# A whole-photo line that lies on a stored box (src.db.repos.line_on_box, a box of any state) is plate text, and plate
# text reaches the document only through the box reading under IDENTITY_TEXT_WEIGHT: the line is left out in every
# mode, so a library that turns plate reading off cannot find the plate by the copy text that read the same
# characters (the plate-reading plan, section 2.5). ix_items_photo_key, then uq_box_state_item_box.
_LINE_ON_STORED_BOX = (
    'EXISTS (SELECT 1 FROM items li JOIN box_state b ON b.item_key = li.item_key '  # nosec B608  constants
    f'WHERE li.photo_key = tl.photo_key AND {line_on_box(str(LINE_OVERLAP))})'
)

# keyword names: membership_state rows of the photo whose entity is a keyword (ix_membership_state_subject);
# whole-photo text: the text_lines with no item (ix_text_lines_photo_key); text on an object: the folded
# box_state text of the photo's items (ix_items_photo_key, then uq_box_state_item_box), a rejected box
# excluded, the reading and its fold both so a plate matches as read and as folded. A photo with no
# photo_state row gets the text only. The row policy of the transaction scopes every table to the bound project.
_DOC_SQL = """
    SELECT p.photo_key, p.project_id,
           to_tsvector('{config}', concat_ws(' ', ps.title, ps.caption, kw.names, tx.body))
           || setweight(to_tsvector('{config}', coalesce(bx.body, '')), '{weight}') AS doc
    FROM photos p
    LEFT JOIN photo_state ps ON ps.photo_key = p.photo_key
    LEFT JOIN LATERAL (
        SELECT string_agg(es.name, ' ') AS names
        FROM membership_state ms
        JOIN entity_state es ON es.entity_key = ms.entity_key AND es.kind = 'keyword'
        WHERE ms.project_id = p.project_id AND ms.subject_kind = 'photo'
          AND ms.subject_key = p.photo_key
    ) kw ON true
    LEFT JOIN LATERAL (
        SELECT string_agg(tl.text, ' ' ORDER BY tl.seq) AS body
        FROM text_lines tl
        WHERE tl.photo_key = p.photo_key AND tl.item_key IS NULL AND NOT {line_on_box}
    ) tx ON true
    LEFT JOIN LATERAL (
        SELECT string_agg(concat_ws(' ', bs.text, bs.text_fold), ' ' ORDER BY bs.item_key, bs.ordinal) AS body
        FROM items it
        JOIN box_state bs ON bs.item_key = it.item_key
        WHERE it.photo_key = p.photo_key AND bs.text IS NOT NULL AND bs.state <> 'rejected'{boxes}
    ) bx ON true
    {scope}
    """.replace('{line_on_box}', _LINE_ON_STORED_BOX)  # nosec B608  constant fragments; no braces in the fragment, so .format stays safe
_REFRESH_SQL = (
    'INSERT INTO photo_search (photo_key, project_id, doc)'  # nosec B608  constant fragments
    + _DOC_SQL
    + 'ON CONFLICT (photo_key) DO UPDATE SET doc = EXCLUDED.doc '  # nosec B608  constant fragments
    'WHERE photo_search.doc IS DISTINCT FROM EXCLUDED.doc'
)
_KEYS_SCOPE = 'WHERE p.photo_key = ANY(CAST(:keys AS bigint[]))'
_REFRESH = text(  # nosec B608  constant fragments; the keys are bound
    _REFRESH_SQL.format(
        config=SEARCH_CONFIG,
        weight=IDENTITY_TEXT_WEIGHT,
        scope=_KEYS_SCOPE,
        boxes='',
        line_on_box=_LINE_ON_STORED_BOX,
    )
)

# The photos of the keys whose stored document is not the one their record makes without the text read
# on the boxes of ``items``: a document that still holds such a reading (or is stale, which the purge's
# rebuild also mends). The keys bound the read: pk_photo_search, then the refresh's own indexes. With
# no item named it is the document without any text on objects. The purge's count of this sink.
HOLDING_OBJECT_TEXT = text(
    'SELECT count(*) AS n FROM photo_search s JOIN ('  # nosec B608  constant fragments; keys bound
    + _DOC_SQL.format(
        config=SEARCH_CONFIG,
        weight=IDENTITY_TEXT_WEIGHT,
        scope=f'{_KEYS_SCOPE} AND p.project_id = :project',
        boxes=' AND it.item_key <> ALL(CAST(:items AS bigint[]))',
        line_on_box=_LINE_ON_STORED_BOX,
    )
    + ') d ON d.photo_key = s.photo_key '
    'WHERE s.project_id = :project AND s.doc IS DISTINCT FROM d.doc'
)


WHERE_LINE_ON_BOX: Final = (
    'WHERE EXISTS (SELECT 1 FROM text_lines tl WHERE tl.photo_key = p.photo_key AND tl.item_key IS NULL '
    f'AND {_LINE_ON_STORED_BOX})'  # nosec B608  constant fragments only
)
"""The scope of a rebuild that only the documents that once held a line on a box need (ix_text_lines_photo_key, then
the box lookup of the line rule): revision ``0068_plate_line_search``."""

WHERE_OBJECT_TEXT: Final = (
    'WHERE EXISTS (SELECT 1 FROM items xi JOIN box_state xb ON xb.item_key = xi.item_key '
    'WHERE xi.photo_key = p.photo_key AND xb.text IS NOT NULL)'
)
"""The scope of a rebuild that only the documents holding text read on an object need (ix_items_photo_key, then
uq_box_state_item_box): revision ``0067_plate_search_weight`` gives that text its weight."""


def rebuild_sql(config: str, *, scope: str = 'WHERE true') -> str:
    """The statement that makes the document of every photo ``scope`` keeps again with text search
    configuration ``config``, in one pass; a row that would not change is not written. For a revision that
    changes the configuration or the weights, run by the owner role, which bypasses row security. The default
    scope ``WHERE true`` keeps the parser from reading the ``ON CONFLICT`` as part of the last join's ``ON``."""
    return _REFRESH_SQL.format(
        config=config,
        weight=IDENTITY_TEXT_WEIGHT,
        scope=scope,
        boxes='',
        line_on_box=_LINE_ON_STORED_BOX,
    )  # nosec B608  the caller's constants


async def refresh(session: AsyncSession, photo_keys: Iterable[int]) -> None:
    """Rebuild the search document of each photo, in the caller's transaction.

    One statement per ``CHUNK`` keys, never one per photo; a row that would not change is not written.
    """
    for chunk in batched(sorted(set(photo_keys)), CHUNK):
        await session.execute(_REFRESH, {'keys': list(chunk)})


async def photos_holding_object_text(
    session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int], item_keys: Iterable[int]
) -> int:
    """How many of the photos have a stored document that is not the one their record makes without
    the text read on the boxes of ``item_keys`` (:data:`HOLDING_OBJECT_TEXT`); read only, one
    statement per ``CHUNK`` photos."""
    items = sorted(set(item_keys))
    found = 0
    for chunk in batched(sorted(set(photo_keys)), CHUNK):
        row = await session.execute(
            HOLDING_OBJECT_TEXT, {'keys': list(chunk), 'items': items, 'project': project}
        )
        found += int(row.scalar_one())
    return found

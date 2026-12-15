"""The word-search copy of a photo: ``photo_search.doc`` from its title, caption, keywords, text and the
text read on its objects (a registration plate).

``photo_search`` is derived: it is rebuilt from the record, and this is its one writer. The
``photo_state`` writer (:func:`src.db.repos.photo_state.store_photo_states`) runs :func:`refresh` in
its own transaction for every photo it inserts or whose title or caption changes, so acts, undo, the
metadata re-read and ingest all keep it current; a keyword rename runs it for the keyword's photos,
and ingest after a photo's text lines are stored. Text search configuration ``op_simple``
(:mod:`src.db.search_config`: no stemming, so a name or a plate matches as written, and accent-blind):
PostgreSQL 18, "Controlling Text Search". :func:`rebuild_documents_sql` is the same statement over every photo, for
the revision that changes the configuration.

The text read on objects (a registration plate) and every whole-photo copy-text line are in the document as
ordinary text under one weight, with no plate argument anywhere: the word search reads every text of the photo
(plan 15b, revision ``0086_copy_text_searchable``). A plate setting never narrows it; the plate feature (the
Vehicles screen, the plate filter) has its own gates. The plate-text purge removes the readings from the document
by rebuilding it from the record without them, and never a copy-text line.
"""

from __future__ import annotations

from itertools import batched
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.search_config import SEARCH_CONFIG


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

CHUNK = 1000

# keyword names: membership_state rows of the photo whose entity is a keyword (ix_membership_state_subject);
# whole-photo text: the text_lines with no item (ix_text_lines_photo_key); text read on objects: the folded
# box_state text of the photo's items (ix_items_photo_key, then uq_box_state_item_box), a rejected box
# excluded, the reading and its fold both so a plate matches as read and as folded. A photo with no
# photo_state row gets the text only. The row policy of the transaction scopes every table to the bound project.
_DOC_SQL = """
    SELECT p.photo_key, p.project_id,
           to_tsvector('{config}', concat_ws(' ', ps.title, ps.caption, kw.names, tx.body, bx.body{captions_text})) AS doc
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
        WHERE tl.photo_key = p.photo_key AND tl.item_key IS NULL
    ) tx ON true
    LEFT JOIN LATERAL (
        SELECT string_agg(concat_ws(' ', bs.text, bs.text_fold), ' ' ORDER BY bs.item_key, bs.ordinal) AS body
        FROM items it
        JOIN box_state bs ON bs.item_key = it.item_key
        WHERE it.photo_key = p.photo_key AND bs.text IS NOT NULL AND bs.state <> 'rejected'{boxes}
    ) bx ON true
    {captions_join}
    {scope}
    """
# The machine caption of the photo (plan 23 card F18a), read only while the library's ``machine_captions`` switch is not
# off. A revision that rebuilds documents before ``0102_photo_machine_captions`` made the table passes ``captions=False``.
_CAPTIONS_TEXT = ', mc.body'
_CAPTIONS_JOIN = """LEFT JOIN LATERAL (
        SELECT mcap.text AS body
        FROM photo_machine_captions mcap
        WHERE mcap.project_id = p.project_id AND mcap.photo_key = p.photo_key
          AND NOT EXISTS (
              SELECT 1 FROM project_settings st WHERE st.project_id = p.project_id
                AND st.library ->> 'machine_captions' = 'false')
    ) mc ON true"""
# upsert kept as written: already guarded by IS DISTINCT FROM on the document, which is computed in SQL (INSERT ... SELECT)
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
        scope=_KEYS_SCOPE,
        boxes='',
        captions_text=_CAPTIONS_TEXT,
        captions_join=_CAPTIONS_JOIN,
    )
)

# The photos of the keys whose stored document is not the one their record makes without the text read
# on the boxes of ``items``: a document that still holds such a reading (or is stale, which the purge's
# rebuild also mends). The keys bound the read: pk_photo_search, then the refresh's own indexes. With
# no item named it is the document without any plate text. The purge's count of this sink.
HOLDING_OBJECT_TEXT = text(
    'SELECT count(*) AS n FROM photo_search s JOIN ('  # nosec B608  constant fragments; keys bound
    + _DOC_SQL.format(
        config=SEARCH_CONFIG,
        scope=f'{_KEYS_SCOPE} AND p.project_id = :project',
        boxes=' AND it.item_key <> ALL(CAST(:items AS bigint[]))',
        captions_text=_CAPTIONS_TEXT,
        captions_join=_CAPTIONS_JOIN,
    )
    + ') d ON d.photo_key = s.photo_key '
    'WHERE s.project_id = :project AND s.doc IS DISTINCT FROM d.doc'
)


def rebuild_documents_sql(config: str, *, scope: str = 'WHERE true', captions: bool = True) -> str:
    """The statement that makes the document of every photo ``scope`` keeps again with text search
    configuration ``config``, in one pass; a row that would not change is not written. For a revision that
    changes the configuration, run by the owner role, which bypasses row security. The default
    scope ``WHERE true`` keeps the parser from reading the ``ON CONFLICT`` as part of the last join's ``ON``.
    ``captions=False`` leaves the machine caption out: the form a revision older than ``0102_photo_machine_captions``
    runs, when the table is not there yet."""
    return _REFRESH_SQL.format(
        config=config,
        scope=scope,
        boxes='',
        captions_text=_CAPTIONS_TEXT if captions else '',
        captions_join=_CAPTIONS_JOIN if captions else '',
    )  # nosec B608  the caller's constants


# The statement revisions 0022, 0067 and 0068 ran in v0.7.0: the plate weight ``C`` on text read on objects and
# no whole-photo line that lies on a stored box (the half-overlap rule, written out). Those revisions are
# released and their files never change, so an upgrade from nothing must run this text and not the writer's
# current one (:func:`rebuild_documents_sql`); ``0086_copy_text_searchable`` then moves the documents to the
# current statement.
# upsert kept as written: the statement a released revision ran: it never changes
_RELEASED_REBUILD_SQL = (
    'INSERT INTO photo_search (photo_key, project_id, doc)\n'
    '    SELECT p.photo_key, p.project_id,\n'
    "           to_tsvector('{config}', concat_ws(' ', ps.title, ps.caption, kw.names, tx.body))\n"
    "           || setweight(to_tsvector('{config}', coalesce(bx.body, '')), 'C') AS doc\n"
    '    FROM photos p\n'
    '    LEFT JOIN photo_state ps ON ps.photo_key = p.photo_key\n'
    '    LEFT JOIN LATERAL (\n'
    "        SELECT string_agg(es.name, ' ') AS names\n"
    '        FROM membership_state ms\n'
    "        JOIN entity_state es ON es.entity_key = ms.entity_key AND es.kind = 'keyword'\n"
    "        WHERE ms.project_id = p.project_id AND ms.subject_kind = 'photo'\n"
    '          AND ms.subject_key = p.photo_key\n'
    '    ) kw ON true\n'
    '    LEFT JOIN LATERAL (\n'
    "        SELECT string_agg(tl.text, ' ' ORDER BY tl.seq) AS body\n"
    '        FROM text_lines tl\n'
    '        WHERE tl.photo_key = p.photo_key AND tl.item_key IS NULL AND NOT '
    'EXISTS (SELECT 1 FROM items li JOIN box_state b ON b.item_key = li.item_key '
    'WHERE li.photo_key = tl.photo_key AND greatest(0, least(tl.box_norm[3], b.bbox[3]) - '
    'greatest(tl.box_norm[1], b.bbox[1])) * greatest(0, least(tl.box_norm[4], b.bbox[4]) - '
    'greatest(tl.box_norm[2], b.bbox[2])) >= 0.5 * (tl.box_norm[3] - tl.box_norm[1]) * '
    '(tl.box_norm[4] - tl.box_norm[2]) AND (tl.box_norm[3] - tl.box_norm[1]) * '
    '(tl.box_norm[4] - tl.box_norm[2]) > 0)\n'
    '    ) tx ON true\n'
    '    LEFT JOIN LATERAL (\n'
    "        SELECT string_agg(concat_ws(' ', bs.text, bs.text_fold), ' ' ORDER BY bs.item_key, bs.ordinal) AS body\n"
    '        FROM items it\n'
    '        JOIN box_state bs ON bs.item_key = it.item_key\n'
    "        WHERE it.photo_key = p.photo_key AND bs.text IS NOT NULL AND bs.state <> 'rejected'\n"
    '    ) bx ON true\n'
    '    {scope}\n'
    '    ON CONFLICT (photo_key) DO UPDATE SET doc = EXCLUDED.doc WHERE photo_search.doc IS DISTINCT FROM EXCLUDED.doc'
)


def rebuild_sql(config: str, *, scope: str = 'WHERE true') -> str:
    """The statement revisions 0022, 0067 and 0068 run, as v0.7.0 shipped it (weighted plate text, a line on a
    box left out). Never changes; every other caller uses :func:`rebuild_documents_sql`."""
    return _RELEASED_REBUILD_SQL.format(config=config, scope=scope)  # nosec B608  the caller's constants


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

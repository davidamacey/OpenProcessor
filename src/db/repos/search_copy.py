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
"""

from __future__ import annotations

from itertools import batched
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.search_config import SEARCH_CONFIG


if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

CHUNK = 1000

# keyword names: membership_state rows of the photo whose entity is a keyword (ix_membership_state_subject);
# whole-photo text: the text_lines with no item (ix_text_lines_photo_key); text on an object: the folded
# box_state text of the photo's items (ix_items_photo_key, then uq_box_state_item_box), a rejected box
# excluded, the reading and its fold both so a plate matches as read and as folded. A photo with no
# photo_state row gets the text only. The row policy of the transaction scopes every table to the bound project.
_REFRESH_SQL = """
    INSERT INTO photo_search (photo_key, project_id, doc)
    SELECT p.photo_key, p.project_id,
           to_tsvector('{config}', concat_ws(' ', ps.title, ps.caption, kw.names, tx.body, bx.body))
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
        WHERE it.photo_key = p.photo_key AND bs.text IS NOT NULL AND bs.state <> 'rejected'
    ) bx ON true
    {scope}
    ON CONFLICT (photo_key) DO UPDATE SET doc = EXCLUDED.doc
    WHERE photo_search.doc IS DISTINCT FROM EXCLUDED.doc
    """
_REFRESH = text(  # nosec B608  constant fragments; the keys are bound
    _REFRESH_SQL.format(
        config=SEARCH_CONFIG, scope='WHERE p.photo_key = ANY(CAST(:keys AS bigint[]))'
    )
)


def rebuild_sql(config: str) -> str:
    """The statement that makes the document of every photo again with text search configuration
    ``config``, in one pass; a row that would not change is not written. For a revision that changes
    the configuration, run by the owner role, which bypasses row security. ``WHERE true`` keeps the parser
    from reading the ``ON CONFLICT`` as part of the last join's ``ON``."""
    return _REFRESH_SQL.format(config=config, scope='WHERE true')  # nosec B608  the caller's constant name


async def refresh(session: AsyncSession, photo_keys: Iterable[int]) -> None:
    """Rebuild the search document of each photo, in the caller's transaction.

    One statement per ``CHUNK`` keys, never one per photo; a row that would not change is not written.
    """
    for chunk in batched(sorted(set(photo_keys)), CHUNK):
        await session.execute(_REFRESH, {'keys': list(chunk)})

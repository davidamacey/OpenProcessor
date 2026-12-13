"""The statement that makes the word-search documents again, as v0.7.0 had it (revisions 0022, 0067 and 0068).

``photo_search.doc`` is built from a photo's title, caption, keywords, text and the text read on its objects. A
released revision runs the statement of the release, not today's ``src/db/repos/search_copy.py``, which changes
with the search (a revision that needs the newer statement carries its own). Text search configuration
``op_simple`` is created by revision ``0022_search_unaccent``; the plate text keeps the tsvector weight ``C``.
"""

from __future__ import annotations

from typing import Final


SEARCH_CONFIG: Final = 'op_simple'
IDENTITY_TEXT_WEIGHT: Final = 'C'
_LINE_ON_BOX: Final = 'greatest(0, least(tl.box_norm[3], b.bbox[3]) - greatest(tl.box_norm[1], b.bbox[1])) * greatest(0, least(tl.box_norm[4], b.bbox[4]) - greatest(tl.box_norm[2], b.bbox[2])) >= 0.5 * (tl.box_norm[3] - tl.box_norm[1]) * (tl.box_norm[4] - tl.box_norm[2]) AND (tl.box_norm[3] - tl.box_norm[1]) * (tl.box_norm[4] - tl.box_norm[2]) > 0'

_LINE_ON_STORED_BOX = (
    'EXISTS (SELECT 1 FROM items li JOIN box_state b ON b.item_key = li.item_key '  # nosec B608  constants
    f'WHERE li.photo_key = tl.photo_key AND {_LINE_ON_BOX})'
)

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

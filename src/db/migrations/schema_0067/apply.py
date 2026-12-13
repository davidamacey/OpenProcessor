"""The steps of revision 0067 (the revision file only calls them): plate text in the word search is a weight.

``photo_search.doc`` keeps text read on objects (a plate) under the tsvector weight ``C``
(``src.db.repos.search_copy.IDENTITY_TEXT_WEIGHT``); this revision gives the query side the way to leave it out:

* ``public.op_search_query(query, plates)``: with ``plates`` the query as it is, without it the same query with
  every lexeme restricted to the weights ``A``, ``B`` and ``D`` (tsquery weight labels,
  https://www.postgresql.org/docs/18/datatype-textsearch.html: ``'word':ABD`` matches only a lexeme position
  that carries one of them). ``websearch_to_tsquery``, ``phraseto_tsquery`` and ``plainto_tsquery`` make no
  labels and no prefix marks; ``to_tsquery`` of a typed word may, so the labels a person typed are replaced and
  a prefix mark (``*``) is kept. A weight-restricted lexeme is rechecked against the heap row by the GIN index
  (PostgreSQL 18, "GIN Extensibility": a query with weights is lossy), so negation and phrases keep their meaning
  and no document is touched. An operator, a negation or a phrase is unchanged: only the quoted lexemes are.
* ``public.op_search_doc(doc, plates)``: the document without its ``C`` positions (``ts_filter``), what a rank
  must be computed over while plate text is hidden.
* ``public.op_photos_matching(query, plates)``: the definer read of ``ix_photo_search_doc`` of revision 0024, now
  asking for the restricted query; the one-argument form is dropped (a caller that does not say whether plate
  text is searchable does not compile). Its body is otherwise the one of 0024.

The documents that hold plate text are made again with the weight (the writer's own statement, owner role,
only the photos with a reading on a box). Every statement is idempotent (``CREATE OR REPLACE``, ``DROP ... IF
EXISTS``, a rebuild that writes only a changed document), as the installed-database catch-up replays it.
The downgrade restores the one-argument function and drops the two helpers; the weights stay in the documents,
which the old function reads as ordinary text.

Official documentation read: PostgreSQL 18 "Text Search Types" (tsquery weights and prefix, ``setweight``),
"Text Search Functions and Operators" (``ts_filter``, ``setweight``), "Preferred Index Types for Text Search"
and "GIN Extensibility", CREATE FUNCTION (``SECURITY DEFINER``, volatility).
"""

from __future__ import annotations

from typing import Final

from alembic import op

from src.db.migrations.schema_0024.definer_reads import FUNCTION_HEAD
from src.db.repos.search_copy import rebuild_sql
from src.db.search_config import SEARCH_CONFIG


WHERE_OBJECT_TEXT: Final = (
    'WHERE EXISTS (SELECT 1 FROM items xi JOIN box_state xb ON xb.item_key = xi.item_key '
    'WHERE xi.photo_key = p.photo_key AND xb.text IS NOT NULL)'
)
"""The scope of the rebuild this revision runs: the documents holding text read on an object
(ix_items_photo_key, then uq_box_state_item_box). The text is kept here as released."""

VISIBLE_WEIGHTS: Final = 'ABD'
"""Every weight label but the plate weight ``C``."""

# A lexeme is a quoted string (a quote inside it doubled), then optionally ``:`` with weight letters and a prefix
# star. One pass over every lexeme, left to right: a second pass would find a closing quote as an opening one.
_LEXEME: Final = r"""('(?:[^']|'')*')(?::[A-Da-d]*(\*)?[A-Da-d]*)?"""

QUERY_FUNCTION: Final = f"""
CREATE OR REPLACE FUNCTION public.op_search_query(q_query tsquery, q_plates boolean) RETURNS tsquery
  LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $f$
  SELECT CASE WHEN q_plates THEN q_query
         ELSE regexp_replace(q_query::text, $r${_LEXEME}$r$, '\\1:\\2{VISIBLE_WEIGHTS}', 'g')::tsquery END
$f$
"""

DOC_FUNCTION: Final = f"""
CREATE OR REPLACE FUNCTION public.op_search_doc(q_doc tsvector, q_plates boolean) RETURNS tsvector
  LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $f$
  SELECT CASE WHEN q_plates THEN q_doc
         ELSE ts_filter(q_doc, ARRAY{[c.lower() for c in VISIBLE_WEIGHTS]}::"char"[]) END
$f$
"""

MATCHING_ARGS: Final = 'q_query tsquery, q_plates boolean'
MATCHING_BODY: Final = (
    'SELECT ps.photo_key FROM public.photo_search AS ps '
    'WHERE ps.project_id = v_project AND ps.doc @@ public.op_search_query(q_query, q_plates)'
)
OLD_MATCHING_BODY: Final = (
    'SELECT ps.photo_key FROM public.photo_search AS ps '
    'WHERE ps.project_id = v_project AND ps.doc @@ q_query'
)
NEW_SIGNATURE: Final = 'public.op_photos_matching(tsquery, boolean)'
OLD_SIGNATURE: Final = 'public.op_photos_matching(tsquery)'


def _matching(args: str, body: str) -> str:
    return FUNCTION_HEAD.format(
        name='op_photos_matching', args=args, returns='SETOF bigint', body=body
    )


def create_functions() -> None:
    """The two helpers and the two-argument ``op_photos_matching``, with its revoke: the function steps of this
    revision. Revision 0085 runs them again on its downgrade."""
    op.execute(QUERY_FUNCTION)
    op.execute(DOC_FUNCTION)
    op.execute(_matching(MATCHING_ARGS, MATCHING_BODY))
    op.execute(f'REVOKE ALL ON FUNCTION {NEW_SIGNATURE} FROM PUBLIC')


def upgrade_all() -> None:
    create_functions()
    op.execute(rebuild_sql(SEARCH_CONFIG, scope=WHERE_OBJECT_TEXT))
    op.execute(f'DROP FUNCTION IF EXISTS {OLD_SIGNATURE}')


def downgrade_all() -> None:
    op.execute(_matching('q_query tsquery', OLD_MATCHING_BODY))
    op.execute(f'REVOKE ALL ON FUNCTION {OLD_SIGNATURE} FROM PUBLIC')
    op.execute(f'DROP FUNCTION IF EXISTS {NEW_SIGNATURE}')
    op.execute('DROP FUNCTION IF EXISTS public.op_search_doc(tsvector, boolean)')
    op.execute('DROP FUNCTION IF EXISTS public.op_search_query(tsquery, boolean)')

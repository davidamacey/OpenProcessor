"""The word search ignores accents: text search configuration ``op_simple`` and a rebuilt ``photo_search``.

Revision ID: 0022_search_unaccent
Revises: 0021_playable_store_failure

``photo_search.doc`` was built with the ``simple`` configuration, so "Sao Paulo" did not find "São Paulo" and
the other way round. ``op_simple`` is a copy of ``simple`` whose mapping for every token type that can hold a
non-ASCII letter (``word``, ``numword``, ``hword``, ``numhword``, ``hword_part``, ``hword_numpart``) passes the
token through the ``unaccent`` dictionary first and then ``simple``: the same lower-casing and no stemming, so
a name or a plate still matches as written, minus its accents. The ASCII token types need no change
(PostgreSQL 18, "unaccent as a text search dictionary": https://www.postgresql.org/docs/18/unaccent.html;
"Configuration Example" and the token types of "Parsers":
https://www.postgresql.org/docs/18/textsearch-configuration.html,
https://www.postgresql.org/docs/18/textsearch-parsers.html). The extension is the bootstrap's
(``src/db/roles.py``), created in ``public`` where this configuration lives.

A document and the query that reads it must use the same configuration, so ``photo_search`` is made again
with the one statement its writer uses (``schema_0022/search_copy.py``, ``rebuild_sql``; the table is derived, one writer, and a
row that would not change is not written). A database with no photo has nothing to rebuild and the statement
is not run. ``db-migrate`` runs while the previous ``api`` still serves with ``simple``: a photo it writes in
that window is searchable by its unaccented words only until it is next refreshed; re-running the revision's
statement (``rebuild_sql('op_simple')``) repairs it. The owner role bypasses row security, so the rebuild
reads every project.

The downgrade makes the documents with ``simple`` again, then drops the configuration.
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

from src.db.migrations.schema_0022.search_copy import rebuild_sql


revision = '0022_search_unaccent'
down_revision = '0021_playable_store_failure'
branch_labels = None
depends_on = None

_NON_ASCII_TOKENS = 'word, numword, hword, numhword, hword_part, hword_numpart'


def _rebuild(config: str) -> None:
    if op.get_bind().execute(text('SELECT EXISTS (SELECT 1 FROM photos)')).scalar_one():
        op.execute(rebuild_sql(config))


def upgrade() -> None:
    op.execute('CREATE TEXT SEARCH CONFIGURATION public.op_simple (COPY = pg_catalog.simple)')
    op.execute(
        'ALTER TEXT SEARCH CONFIGURATION public.op_simple '
        f'ALTER MAPPING FOR {_NON_ASCII_TOKENS} WITH public.unaccent, pg_catalog.simple'
    )
    _rebuild('op_simple')


def downgrade() -> None:
    _rebuild('simple')
    op.execute('DROP TEXT SEARCH CONFIGURATION public.op_simple')

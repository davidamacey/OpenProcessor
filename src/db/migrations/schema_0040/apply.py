"""The catch-up of revision 0040: each step reads the catalogue and runs the defining revision's own statements
only when its object is missing, so a fresh database at ``0039_phone_sync`` is left as it is.

Three changes reached the revisions at or before ``0039_phone_sync`` after an install had applied them:

* ``membership_state.position`` became ``double precision`` (``schema_0010/state.py``, was ``numeric``);
* ``0037_library_video`` gained the moment search's two word indexes and two definer key readers
  (``schema_0037/moment_search.py``);
* ``0038_sharing`` was put before ``0039_phone_sync``, so a database already at 0039 never ran it.

Every definition is read from the revision that owns it; nothing here repeats one.
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

from src.db.migrations.concurrent import build_index
from src.db.migrations.schema_0010.state import MEMBERSHIP_STATE
from src.db.migrations.schema_0037 import moment_search
from src.db.migrations.schema_0038 import apply as sharing


SHARING_PROBE = 'public.album_shares'
"""The first table ``0038_sharing`` creates; its absence means the revision never ran (it runs in one
transaction, so it is all there or none of it)."""


def _scalar(statement: str, **params: object) -> object:
    return op.get_bind().execute(text(statement), params).scalar()


def _position_type() -> str:
    column = next(c for c in MEMBERSHIP_STATE.columns if c.startswith('position '))
    return column.removeprefix('position ').removesuffix(' NULL')


def _catch_up_position() -> None:
    wanted = _position_type()
    found = _scalar(
        'SELECT format_type(atttypid, atttypmod) FROM pg_attribute '
        "WHERE attrelid = 'public.membership_state'::regclass AND attname = 'position' "
        'AND NOT attisdropped'
    )
    if found != wanted:
        op.execute(
            f'ALTER TABLE membership_state ALTER COLUMN position TYPE {wanted} '
            f'USING position::{wanted}'
        )


def _catch_up_sharing() -> None:
    if _scalar('SELECT to_regclass(:name) IS NULL', name=SHARING_PROBE):
        sharing.upgrade_all()


def _catch_up_moment_readers() -> None:
    missing = [
        s
        for s in moment_search.SIGNATURES
        if _scalar('SELECT to_regprocedure(:sig) IS NULL', sig=f'public.{s}')
    ]
    if missing:
        for statement in moment_search.CREATE_STATEMENTS:  # CREATE OR REPLACE: both are made again
            op.execute(statement)
        op.execute(moment_search.REVOKE_STATEMENT)


def _catch_up_moment_indexes() -> None:
    """``text_lines`` of an install is filled, so a missing index is built ``CONCURRENTLY``
    (``concurrent.py``); an INVALID leftover of a failed build is rebuilt, a valid index is kept."""
    for statement in moment_search.INDEXES:
        name = statement.split()[2]
        valid = _scalar(
            'SELECT i.indisvalid FROM pg_index i WHERE i.indexrelid = to_regclass(:name)',
            name=f'public.{name}',
        )
        if valid is not True:
            build_index(name, statement.replace('CREATE INDEX ', 'CREATE INDEX CONCURRENTLY ', 1))


def upgrade_all() -> None:
    """The transactional steps first; the index builds last, because an autocommit block commits what ran
    before it (Alembic ``MigrationContext.autocommit_block``). Each step is safe to run again, so a failed
    upgrade is re-run as it is."""
    _catch_up_sharing()
    _catch_up_position()
    _catch_up_moment_readers()
    _catch_up_moment_indexes()

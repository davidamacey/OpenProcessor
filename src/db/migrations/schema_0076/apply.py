"""The steps of revision 0076 (the revision file only calls them): the identity text feature is plate text.

All moves are idempotent, so the installed-database catch-up may replay them. The ledger is one row per stored
photo and kind, so it moves in key ranges of :data:`BATCH` photos, each its own statement, as the owner role (the
precedent of ``0074_processing_from_policy``). The analysers table is immutable by trigger and the config
revisions are append-only by trigger; the owner role disables each for its statements and enables it again before
the transaction ends (``0012_ingest_cutover``, ``0071_retire_detector_output``).
"""

from __future__ import annotations

import json
from typing import Final, Literal

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0076 import changes
from src.db.repos.config_base import body_sha256


BATCH: Final = 50_000

Direction = Literal['up', 'down']


def _flip(pairs: tuple[tuple[str, str], ...], direction: Direction) -> tuple[tuple[str, str], ...]:
    return pairs if direction == 'up' else tuple((new, old) for old, new in pairs)


def _closed_lists(direction: Direction) -> None:
    conn = op.get_bind()
    op.execute('ALTER TABLE analysers DISABLE TRIGGER analysers_immutable')
    for table, name, column, old_list, new_list, renames in changes.CLOSED_LISTS:
        target = new_list if direction == 'up' else old_list
        drop, update, add, validate = changes.closed_list_statements(table, name, column, target)
        op.execute(drop)
        for old, new in _flip(renames, direction):
            conn.execute(sa.text(update), {'old': old, 'new': new})
        op.execute(add)
        op.execute(validate)
    old, new = _flip((changes.READ_ANALYSER_NAME,), direction)[0]
    conn.execute(sa.text(changes.ANALYSER_NAME), {'old': old, 'new': new})
    op.execute('ALTER TABLE analysers ENABLE TRIGGER analysers_immutable')


def _ledger(direction: Direction) -> None:
    conn = op.get_bind()
    for old, new in _flip(changes.KIND_RENAMES, direction):
        low, high = conn.execute(sa.text(changes.LEDGER_BOUNDS), {'old': old}).one()
        if low is None:
            continue
        for start in range(int(low), int(high) + 1, BATCH):
            conn.execute(
                sa.text(changes.LEDGER_MOVE),
                {'old': old, 'new': new, 'lo': start, 'hi': start + BATCH - 1},
            )


def _jobs(direction: Direction) -> None:
    conn = op.get_bind()
    for old, new in _flip(changes.JOB_KIND_RENAMES, direction):
        conn.execute(sa.text(changes.JOB_KIND), {'old': old, 'new': new})
    old, new = _flip((changes.PARAMS_KEY,), direction)[0]
    conn.execute(sa.text(changes.JOB_PARAMS), {'old': old, 'new': new})


def _profiles(direction: Direction) -> None:
    conn = op.get_bind()
    pairs = _flip(changes.PROFILE_KEYS, direction)
    updates = []
    for config_id, revision, body in conn.execute(sa.text(changes.PROFILE_SELECT)):
        new = changes.rename_keys(body, pairs)
        if new is not None:
            updates.append(
                {
                    'config_id': config_id,
                    'revision': revision,
                    'body': json.dumps(new),
                    'sha': body_sha256(new),
                }
            )
    if not updates:
        return
    op.execute('ALTER TABLE config_revisions DISABLE TRIGGER config_revisions_immutable')
    conn.execute(sa.text(changes.PROFILE_UPDATE), updates)
    op.execute('ALTER TABLE config_revisions ENABLE TRIGGER config_revisions_immutable')


def upgrade_all() -> None:
    op.execute(changes.rename_table_block(up=True))
    _closed_lists('up')
    _ledger('up')
    _jobs('up')
    _profiles('up')


def downgrade_all() -> None:
    """Every name back. The rows written since by the new code move back with it."""
    _profiles('down')
    _jobs('down')
    _ledger('down')
    _closed_lists('down')
    op.execute(changes.rename_table_block(up=False))

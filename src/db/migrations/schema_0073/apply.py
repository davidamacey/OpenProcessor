"""The steps of revision 0073 (the revision file only calls them): the plate models change their stored names.

All moves are idempotent, so the installed-database catch-up may replay them. The box tables are large (one row
per stored box), so they move in ranges of :data:`BATCH` photos, each its own statement, as the owner role; the
analysers table is immutable by trigger, which the owner role disables for the statements and enables again
before the transaction ends (the precedent of ``0012_ingest_cutover``); a config revision is append-only by the
trigger ``config_revisions_immutable``, handled the same way (``0069_retire_detector_output``).
"""

from __future__ import annotations

import json
from typing import Final, Literal

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0073 import changes
from src.db.repos.config_base import body_sha256


BATCH: Final = 50_000

Direction = Literal['up', 'down']


def pairs(direction: Direction) -> tuple[tuple[str, str], ...]:
    """The (old, new) pairs of one direction: the downgrade is the upgrade with each pair reversed."""
    if direction == 'up':
        return changes.RENAMED
    return tuple((new, old) for old, new in changes.RENAMED)


def hashes(direction: Direction) -> tuple[str, str]:
    """The (old, new) hash of the library's reading analyser in one direction."""
    if direction == 'up':
        return changes.OLD_READ_SHA, changes.NEW_READ_SHA
    return changes.NEW_READ_SHA, changes.OLD_READ_SHA


def _analysers(direction: Direction) -> None:
    conn = op.get_bind()
    op.execute('ALTER TABLE analysers DISABLE TRIGGER analysers_immutable')
    for old, new in pairs(direction):
        conn.execute(sa.text(changes.ANALYSER_NAMES), {'old': old, 'new': new})
    old_sha, new_sha = hashes(direction)
    conn.execute(
        sa.text(changes.ANALYSER_READ_HASH),
        {'kind': changes.READ_KIND, 'old_sha': old_sha, 'new_sha': new_sha},
    )
    op.execute('ALTER TABLE analysers ENABLE TRIGGER analysers_immutable')


def _ranged(old: str, new: str) -> None:
    conn = op.get_bind()
    for table, sql in changes.RANGED:
        low, high = conn.execute(
            sa.text(changes.RANGE_BOUNDS.format(table=table)),  # nosec B608  fixed table names, values are bound
            {'old': old},
        ).one()
        if low is None:
            continue
        for start in range(int(low), int(high) + 1, BATCH):
            conn.execute(
                sa.text(sql), {'old': old, 'new': new, 'lo': start, 'hi': start + BATCH - 1}
            )


def _config_bodies(direction: Direction) -> None:
    conn = op.get_bind()
    renames = pairs(direction)
    rows = conn.execute(
        sa.text(changes.CONFIG_SELECT),
        {'like_detector': f'%{renames[0][0]}%', 'like_reader': f'%{renames[1][0]}%'},
    )
    updates = []
    for config_id, revision, body in rows:
        new = changes.rename_values(body, renames)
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
    conn.execute(sa.text(changes.CONFIG_UPDATE), updates)
    op.execute('ALTER TABLE config_revisions ENABLE TRIGGER config_revisions_immutable')


def _move(direction: Direction) -> None:
    conn = op.get_bind()
    _analysers(direction)
    for old, new in pairs(direction):
        _ranged(old, new)
        conn.execute(sa.text(changes.SUM_BOX), {'old': old, 'new': new})
        conn.execute(sa.text(changes.SUM_DELTAS), {'old': old, 'new': new})
        conn.execute(sa.text(changes.SETTINGS), {'old': old, 'new': new})
        conn.execute(sa.text(changes.SERVING_UPDATE), {'old': old, 'new': new})
        conn.execute(sa.text(changes.SERVING_DELETE), {'old': old})
    _config_bodies(direction)


def upgrade_all() -> None:
    _move('up')


def downgrade_all() -> None:
    _move('down')

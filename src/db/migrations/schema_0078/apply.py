"""The steps of revision 0078 (the revision file only calls them): the key-point column, the two stages of the
photo choice, and ``run_on_ingest`` leaving the open-vocabulary sets.

Every step is idempotent, so the installed-database catch-up may replay it. Config revisions are append-only by the
trigger ``config_revisions_immutable``; as in ``0071_retire_detector_output`` and ``0076_plate_text_names`` the owner
role disables it for the statement and enables it again before the transaction ends, and ``body_sha256`` is
recomputed with the function the config repository uses (``src.db.repos.config_base.body_sha256``). A stored copy of
a body's hash is compared with it nowhere else (the digest is a column of the revision row only), so the new hash of
an active set revision needs no second write. A nullable column and a ``CHECK`` added ``NOT VALID`` change a big
table without a rewrite or a scan; the ``ADD CONSTRAINT`` holds ``ACCESS EXCLUSIVE`` until its transaction ends, so
the ``VALIDATE CONSTRAINT`` (``SHARE UPDATE EXCLUSIVE``: reads and writes go on) runs in an ``autocommit_block`` after
the DDL committed (https://www.postgresql.org/docs/18/sql-altertable.html). ``lock_timeout`` bounds every wait, as in
:mod:`src.db.migrations.concurrent`.

The downgrade says ``run_on_ingest`` again first (``true`` on the active set revision of each project whose choice has
``open_vocab`` on, ``false`` on every other body, the hash recomputed the same way), then drops the two keys, then the
check and the column.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0078 import changes
from src.db.repos.config_base import body_sha256


def _rewrite(select: str, rewrite: Callable[[Any, Any, Any], dict[str, Any] | None]) -> None:
    """Rewrite each body ``select`` reads with ``rewrite(config_id, revision, body)`` (``None``: leave it), the hash
    recomputed, with the immutability trigger off only around the update."""
    conn = op.get_bind()
    updates = []
    for config_id, revision, body in conn.execute(sa.text(select)):
        new = rewrite(config_id, revision, body)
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
    conn.execute(sa.text(changes.UPDATE_BODY), updates)
    op.execute('ALTER TABLE config_revisions ENABLE TRIGGER config_revisions_immutable')


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in changes.ADD_KEYPOINTS:
        op.execute(statement)
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{changes.LOCK_TIMEOUT}'")
        try:
            op.execute(changes.VALIDATE_KEYPOINTS)
        finally:
            op.execute('RESET lock_timeout')
    # the settings read the bodies' flag, so they move first; a crash between the two steps replays cleanly
    op.execute(changes.STAGES_UP)
    _rewrite(changes.BODIES_WITH_KEY, lambda _c, _r, body: changes.without_run_on_ingest(body))


def downgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    conn = op.get_bind()
    active_on = {(c, r) for c, r in conn.execute(sa.text(changes.ACTIVE_ON))}
    _rewrite(
        changes.ALL_BODIES,
        lambda config_id, revision, body: changes.with_run_on_ingest(
            body, (config_id, revision) in active_on
        ),
    )
    op.execute(changes.STAGES_DOWN)
    for statement in changes.DROP_KEYPOINTS:
        op.execute(statement)

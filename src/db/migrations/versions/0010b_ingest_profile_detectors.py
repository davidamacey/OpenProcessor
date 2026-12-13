"""Stored ingest profiles hold a list of detectors: ``{"primary": A, "secondary": B}`` becomes
``{"detectors": [A, B]}``.

Revision ID: 0010b_ingest_profile_detectors
Revises: 0010_storage_record

A data revision, no DDL. Every ``config_revisions`` row of a document of kind ``ingest_profile``
that still has the pair is rewritten in place in this one transaction: the former secondary gets
``"output": "raw"`` written out (the default of the new field is ``fused``, and a secondary always
served the raw tensor), and ``body_sha256`` is recomputed with the function the config repository
used at v0.7.0 (written out here), so the digest of a row matches its body. A body already in the new shape is left alone, so a
rerun changes nothing. Forward only: ``downgrade`` leaves the data as it is, because no reader of
the old pair exists any more.

Revisions are append-only by the trigger ``config_revisions_immutable``
(``src/db/migrations/schema_0001/security.py``). The owner role runs this revision and owns the
table, so the trigger is disabled for the statement and enabled again before the transaction ends;
``ALTER TABLE ... DISABLE TRIGGER`` of a user trigger needs table ownership, not a superuser
(PostgreSQL 18, ALTER TABLE: https://www.postgresql.org/docs/18/sql-altertable.html). The owner
has ``BYPASSRLS`` (``src/db/roles.py``), so the project policies do not hide any row from it.
Alembic ``op.get_bind`` and ``Connection.execute(text(...), [params])``
(https://alembic.sqlalchemy.org/en/latest/ops.html#alembic.operations.Operations.get_bind).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import sqlalchemy as sa
from alembic import op


def body_sha256(body: Any) -> str:
    """The digest stored with every revision, as v0.7.0 computed it: sha256 of the canonical JSON (sorted keys, no spaces)."""
    canonical = json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


revision = '0010b_ingest_profile_detectors'
down_revision = '0010_storage_record'
branch_labels = None
depends_on = None

_SELECT = sa.text(
    'SELECT r.config_id, r.revision, r.body FROM config_revisions r '
    "JOIN config_documents d ON d.id = r.config_id WHERE d.kind = 'ingest_profile'"
)
_UPDATE = sa.text(
    'UPDATE config_revisions SET body = CAST(:body AS jsonb), body_sha256 = :sha '
    'WHERE config_id = :config_id AND revision = :revision'
)


def reshape(body: Any) -> dict[str, Any] | None:
    """The new body of an old ``{"primary", "secondary"?}`` body; ``None`` when the body is
    not in the old shape (already a list, or not a document this revision knows)."""
    if not isinstance(body, dict) or 'primary' not in body or 'detectors' in body:
        return None
    rest = {k: v for k, v in body.items() if k not in ('primary', 'secondary')}
    detectors = [body['primary']]
    if body.get('secondary') is not None:
        detectors.append({**body['secondary'], 'output': 'raw'})
    return {**rest, 'detectors': detectors}


def upgrade() -> None:
    conn = op.get_bind()
    changed = []
    for config_id, rev, body in conn.execute(_SELECT):
        new = reshape(body)
        if new is not None:
            changed.append(
                {
                    'config_id': config_id,
                    'revision': rev,
                    'body': json.dumps(new),
                    'sha': body_sha256(new),
                }
            )
    if not changed:
        return
    op.execute('ALTER TABLE config_revisions DISABLE TRIGGER config_revisions_immutable')
    conn.execute(_UPDATE, changed)
    op.execute('ALTER TABLE config_revisions ENABLE TRIGGER config_revisions_immutable')


def downgrade() -> None:
    """Forward only: the list shape stays; nothing reads the old pair."""

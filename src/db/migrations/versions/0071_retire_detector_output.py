"""Stored ingest profiles lose the detector ``output`` field: ``"output": "fused"`` is removed from every detector.

Revision ID: 0071_retire_detector_output
Revises: 0070_transcript_link_key

Every detector of the engine now answers fused rows, with the suppression inside the model's own program, so the
field that chose between ``fused`` and ``raw`` rows is gone from the profile (``IngestDetectorSpec`` forbids it).
A stored detector that wrote ``"output": "fused"`` said what is now the only way, so the key is removed and the
profile reads as before. A stored ``"output": "raw"`` is NOT mapped: that detector expected boxes that need
suppression, which no model serves any more, and the profile refuses to load naming the field until its owner
saves a new revision without it. Forward only, a data revision with no DDL.

Revisions are append-only by the trigger ``config_revisions_immutable``; as in ``0010b_ingest_profile_detectors``
the owner role disables it for the statement and enables it again before the transaction ends, and
``body_sha256`` is recomputed with the function the config repository uses. A body with nothing to remove is left
alone, so a rerun changes nothing.

Official documentation read: PostgreSQL 18 ALTER TABLE (``DISABLE TRIGGER``,
https://www.postgresql.org/docs/18/sql-altertable.html); Alembic ``op.get_bind`` and ``Connection.execute``
(https://alembic.sqlalchemy.org/en/latest/ops.html#alembic.operations.Operations.get_bind).
"""

from __future__ import annotations

import json
from typing import Any

import sqlalchemy as sa
from alembic import op

from src.db.repos.config_base import body_sha256


revision = '0071_retire_detector_output'
down_revision = '0070_transcript_link_key'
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


def without_fused_output(body: Any) -> dict[str, Any] | None:
    """``body`` with ``"output": "fused"`` removed from each detector; ``None`` when there is nothing to remove.

    A detector with another value (``raw``, or one nobody knows) keeps its key, so the profile is refused when it
    is read instead of being read as something it did not say.
    """
    if not isinstance(body, dict) or not isinstance(body.get('detectors'), list):
        return None
    changed = False
    detectors = []
    for entry in body['detectors']:
        if isinstance(entry, dict) and entry.get('output') == 'fused':
            detectors.append({k: v for k, v in entry.items() if k != 'output'})
            changed = True
        else:
            detectors.append(entry)
    return {**body, 'detectors': detectors} if changed else None


def upgrade() -> None:
    conn = op.get_bind()
    changed = []
    for config_id, rev, body in conn.execute(_SELECT):
        new = without_fused_output(body)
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
    """Forward only: the profile of an older release names no output, which the older reader reads as fused."""

"""Stored ingest profiles lose the detector ``"output": "raw"`` too, and each revision it changed says so.

Revision ID: 0093_raw_detector_output
Revises: 0090_export_template_kind

``0071_retire_detector_output`` removed ``"output": "fused"`` and left ``"raw"`` for the reader to refuse, so a 0.7.0
profile whose later detector said ``raw`` (set in the editor, or written by ``0010b_ingest_profile_detectors`` on the
second detector of an older main-plus-second profile) could not be read, listed as valid or used for ingest after the
upgrade until its owner saved it again. ``raw`` meant "this model serves boxes that still need suppression; suppress
them after the call". In 0.8.0 every detector runs its suppression inside the model's own program, with the
suppression settings of the model (``model_suppression_settings``, revision ``0072``), so the boxes that detector gives
are already the suppressed boxes ``raw`` asked for: the key has one meaning left and is removed. Nothing is chosen
for the owner that the profile did not say.

Each rewritten revision gets a sentence appended to its ``description`` (served with the revision history,
``GET .../ingest_profiles/{name}/revisions``) naming the detectors that lost the key, so the change is on record where
the owner reads the profile's history. A body with no ``raw`` output is left alone, so a rerun changes nothing. A
value that is neither ``fused`` nor ``raw`` could not be stored by 0.7.0 and stays for the reader to refuse.

Revisions are append-only by the trigger ``config_revisions_immutable``; as in ``0071`` the owner role disables it for
the statement and enables it again before the transaction ends, and ``body_sha256`` is recomputed with the function
the config repository uses. Forward only, a data revision with no DDL. The number leaves room for the revisions other
lanes add after ``0090``; the coordinator re-chains it at merge.

Documents read: the ``DISABLE TRIGGER`` and ``ENABLE TRIGGER`` forms of ALTER TABLE in PostgreSQL 18
(https://www.postgresql.org/docs/18/sql-altertable.html), and Alembic's operation reference for ``op.get_bind`` and
``op.execute`` (https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from json import dumps
from typing import Any

from alembic import op
from sqlalchemy import text

from src.db.repos.config_base import body_sha256


revision = '0093_raw_detector_output'
down_revision = '0090_export_template_kind'
branch_labels = None
depends_on = None

RAW = 'raw'
WHY = 'every detector now answers boxes suppressed inside the model, with the suppression settings of the model.'

# One statement reads every ingest profile revision with its description; the rewrite keys on the primary key.
_PROFILE_REVISIONS = text(
    'SELECT rev.config_id, rev.revision, rev.body, rev.description '
    'FROM config_revisions AS rev, config_documents AS doc '
    "WHERE doc.id = rev.config_id AND doc.kind = 'ingest_profile'"
)
_REWRITE = text(
    'UPDATE config_revisions SET body = CAST(:body AS jsonb), body_sha256 = :sha, description = :description '
    'WHERE (config_id, revision) = (:config_id, :revision)'
)
_TRIGGER_OFF = 'ALTER TABLE config_revisions DISABLE TRIGGER config_revisions_immutable'
_TRIGGER_ON = 'ALTER TABLE config_revisions ENABLE TRIGGER config_revisions_immutable'


def without_raw_output(body: Any) -> tuple[dict[str, Any], list[int]] | None:
    """``body`` with ``"output": "raw"`` removed from each detector and the 1-based numbers of those detectors;
    ``None`` when no detector says ``raw``."""
    detectors = body.get('detectors') if isinstance(body, dict) else None
    if not isinstance(detectors, list):
        return None
    numbers = [
        n
        for n, d in enumerate(detectors, start=1)
        if isinstance(d, dict) and d.get('output') == RAW
    ]
    if not numbers:
        return None
    kept = [
        {k: v for k, v in d.items() if k != 'output'} if n in numbers else d
        for n, d in enumerate(detectors, start=1)
    ]
    return {**body, 'detectors': kept}, numbers


def noted(description: str | None, numbers: list[int]) -> str:
    """The revision's description with the upgrade's sentence appended (``detector 2``, ``detectors 2 and 3``)."""
    if len(numbers) == 1:
        where = f'detector {numbers[0]}'
    else:
        where = f'detectors {", ".join(str(n) for n in numbers[:-1])} and {numbers[-1]}'
    note = f'0.8.0 upgrade: "output": "raw" removed from {where}; {WHY}'
    return f'{description} {note}' if description else note


def rewritten(
    config_id: Any, rev: int, body: Any, description: str | None
) -> dict[str, Any] | None:
    """The bound parameters of one revision's rewrite, or ``None`` when it has no ``raw`` output."""
    result = without_raw_output(body)
    if result is None:
        return None
    new, numbers = result
    return {
        'config_id': config_id,
        'revision': rev,
        'body': dumps(new),
        'sha': body_sha256(new),
        'description': noted(description, numbers),
    }


def upgrade() -> None:
    conn = op.get_bind()
    rows = [
        row for found in conn.execute(_PROFILE_REVISIONS) if (row := rewritten(*found)) is not None
    ]
    if rows:
        op.execute(_TRIGGER_OFF)
        conn.execute(_REWRITE, rows)
        op.execute(_TRIGGER_ON)


def downgrade() -> None:
    """Forward only: a profile of an older release that names no output reads as fused, which is what it now does."""

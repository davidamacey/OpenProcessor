"""The reads behind a job's resume blockers: a project's pause and the latest VLM endpoint probes.

Functions take the caller's sync session and never commit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    from sqlalchemy.orm import Session


def project_is_paused(session: Session, project_id: object) -> bool:
    row = session.execute(
        text('SELECT paused_at IS NOT NULL FROM projects WHERE id = :id'), {'id': project_id}
    ).scalar_one_or_none()
    return bool(row)


def latest_probe_ok(session: Session) -> object:
    """``bool_or`` of the latest probe of each endpoint config; ``None`` when none was probed."""
    return session.execute(
        text(
            'SELECT bool_or(ok) FROM (SELECT DISTINCT ON (config_id) ok FROM vlm_endpoint_probes '
            'ORDER BY config_id, revision DESC) latest'
        )
    ).scalar_one_or_none()

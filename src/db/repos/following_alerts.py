"""The alerts of "is a vehicle following me" (plan 15 section 4.8): what the privacy closure and the sweep share.

Every function takes a session already inside ``project_tx`` and never commits. An alert is its members: a track of a
video that is re-analysed or erased takes its sighting with it (``ON DELETE CASCADE``), and an alert left with none is
deleted here. The sweep calls :func:`delete_memberless_alerts` first and the erasure runner calls it after it deletes
photos, so no alert outlives the footage it was found in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import delete, false, func, select, true

from src.db.models.following import FollowingAlert, FollowingAlertSighting


if TYPE_CHECKING:
    import uuid
    from typing import Any

    from sqlalchemy import Delete
    from sqlalchemy.ext.asyncio import AsyncSession


def delete_memberless_statement(project_id: uuid.UUID) -> Delete:
    """The one delete: the project's alerts that no sighting names. It reads the project's alerts by
    ``ix_following_alerts_recent`` and probes the members by the leading column of ``pk_following_alert_sightings``.

    The probe is a correlated scalar subquery with a ``LIMIT``, which the planner runs once per alert: written as
    ``NOT EXISTS`` it becomes an anti join, and over a project of a few thousand alerts it hashes a sequential scan of
    every project's sightings."""
    member = (
        select(true())
        .where(FollowingAlertSighting.alert_key == FollowingAlert.alert_key)
        .limit(1)
        .scalar_subquery()
    )
    return delete(FollowingAlert).where(
        FollowingAlert.project_id == project_id, func.coalesce(member, false()).is_(false())
    )


async def delete_memberless_alerts(session: AsyncSession, project_id: uuid.UUID) -> int:
    """Delete the project's alerts that have no member; the number deleted."""
    result: Any = await session.execute(delete_memberless_statement(project_id))
    return int(result.rowcount)
